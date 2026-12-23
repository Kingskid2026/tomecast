"""Check that a voice actually spoke every word of a chunk, by listening back to it.

Ming-3.0-tts (#11) sometimes skips a few words in the middle of a chunk ("it occurred to her
that she ought to have wondered" comes out as "it occurred to have wondered"). The audio has a
normal length and level, so :func:`tomecast.convert.audio_problem` can't see it. This module is
the listen-back check from docs/architecture.md ("Core guarantee", point 5), designed in
docs/spoken-check.md:

* a speech recogniser (behind the small :class:`Transcriber` interface) writes down what was said,
* :func:`compare` lines the heard words up with the chunk's words and finds the gaps,
* :class:`SkipRule` fails audio with any word missing, or with words nobody wrote at its end,
* :func:`speak_checked` regenerates (new seeds, then smaller pieces) until every piece passes.
  When the smallest pieces still fail, it hands :class:`WordsSkippedError` to an
  ``on_unfixable`` strategy: :func:`stop` (the default) raises it, :class:`UseOtherVoice`
  voices the chunk with another voice and says so. Audio missing words is never kept silently.

Nothing here touches audio or the network directly: synthesis and transcription are passed in,
so the decisions are unit-tested with plain text.
"""

from __future__ import annotations

import itertools
import math
import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from difflib import SequenceMatcher
from fractions import Fraction
from functools import cache, lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Protocol

from tomecast import textprep_en
from tomecast.chunking import split_long, split_sentences
from tomecast.convert import MissingAudioError


class Transcriber(Protocol):
    """Anything that turns a WAV file into the words it heard (audio.cpp, whisper.cpp, …)."""

    def transcribe(self, wav: Path) -> str:
        """Return the transcript of ``wav`` as plain text."""
        ...


class UncheckableTextError(ValueError):
    """The text is in a script the check can't compare yet (only Latin-script words can).

    Raised before anything is voiced, so a check that can't work never passes by default.
    """


# --- Normalising words -----------------------------------------------------------------------

_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'"})
# Latin letters that Unicode doesn't decompose into a base letter plus an accent.
_FOLDS = str.maketrans(
    {"\u00e6": "ae", "\u0153": "oe", "\u00f8": "o", "\u0142": "l", "\u0111": "d",
     "\u00f0": "d", "\u00fe": "th", "\u0131": "i"}
)  # fmt: skip
_SPLITTERS = re.compile("[\\-\u2010-\u2015/_]+")  # hyphens, dashes and slashes join words
_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")  # letters and digits of any script
_LATIN = re.compile(r"[a-z0-9]+")
_INITIALISM = re.compile(r"(?<![^\W_])(?:[^\W\d_]\.)+[^\W\d_](?![^\W_])\.?")  # e.g. U.S.A.
_FOREIGN = "*"  # stands for a word in another script: it must be heard as *something*

# Spellings that mean the same spoken words, mapped to one form on both sides. Text prep
# writes "p.m." as "pee em" and "e.g." as "for example"; recognisers write "pm", "PM",
# "p.m.", "E.g." or "eg". Matching both sides to the same form keeps correct audio passing.
_SAME: dict[tuple[str, ...], str] = {
    ("pee", "em"): "pm", ("eh", "em"): "am", ("ay", "em"): "am", ("bee", "see"): "bc",
    ("bee", "see", "ee"): "bce", ("eh", "dee"): "ad", ("ay", "dee"): "ad", ("see", "ee"): "ce",
    ("for", "example"): "eg", ("et", "cetera"): "etc", ("also", "known", "as"): "aka",
    ("versus",): "vs", ("approximately",): "approx", ("okay",): "ok",
    ("mister",): "mr", ("missus",): "mrs", ("mizz",): "ms", ("doctor",): "dr",
    ("professor",): "prof", ("saint",): "st", ("street",): "st", ("mount",): "mt",
    ("per", "cent"): "percent", ("miles", "per", "hour"): "mph",
    ("kilogram",): "kg", ("kilograms",): "kg", ("kilometre",): "km", ("kilometres",): "km",
    ("kilometer",): "km", ("kilometers",): "km", ("centimetre",): "cm", ("centimetres",): "cm",
    ("centimeter",): "cm", ("centimeters",): "cm", ("millimetre",): "mm",
    ("millimetres",): "mm", ("millimeter",): "mm", ("millimeters",): "mm",
    ("pound",): "lb", ("pounds",): "lb", ("lbs",): "lb", ("ounce",): "oz", ("ounces",): "oz",
}  # fmt: skip
_SAME_LONGEST = max(len(key) for key in _SAME)

# Number words. A gap where both sides are only numbers may be the same number written two
# ways ("three fifteen" heard as "315", "two point five" as "two and a half"): their values
# decide (see "Number values" below).
_NUMBERS = frozenset(
    {
        "zero", "nought", "one", "two", "three", "four", "five", "six", "seven", "eight",
        "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty",
        "seventy", "eighty", "ninety", "hundred", "thousand", "million", "billion", "trillion",
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
        "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth",
        "seventeenth", "eighteenth", "nineteenth", "twentieth", "thirtieth", "fortieth",
        "fiftieth", "sixtieth", "seventieth", "eightieth", "ninetieth", "hundredth",
        "thousandth", "millionth", "half", "halves", "quarter", "quarters",
    }
)  # fmt: skip
_NUMBER_FILLERS = frozenset({"and", "a", "point", "oh", "oclock"})
_DIGITS = re.compile(r"\d+(?:st|nd|rd|th|s)?")

# Words that turn a sentence into its opposite. One that isn't heard as some negation is always
# a lost word, even when another word was heard in its place ("didn't" heard as "did").
_NEGATIONS = frozenset(
    {
        "not", "no", "never", "nor", "neither", "none", "nothing", "nobody", "nowhere", "cannot",
        "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "aint", "hasnt", "havent",
        "hadnt", "wont", "wouldnt", "cant", "couldnt", "shant", "shouldnt", "mustnt", "neednt",
        "mightnt", "oughtnt", "darent",
    }
)  # fmt: skip
# What a recogniser may write for one: "no", "not", "won't" (or "as was his wont").
_SOUNDS_NEGATIVE = _NEGATIONS | {"know", "knot", "nought", "naught", "want"}

# Characters that are never read out. Any other mark ("√", "™", "*", "=") or a digit may be
# spoken as a word or a few that the text doesn't have, so words heard for it aren't invented.
_SILENT_MARKS = frozenset(
    ".,;:!?'\"()[]{}-\u2010\u2011\u2012\u2013\u2014\u2015\u2018\u2019\u201a\u201c\u201d\u201e\u2026"
    "\u2032\u2033\u00ab\u00bb\u00a1\u00bf\u00b7\u02bc"
)
_WORDS_PER_MARK = 3  # "square root of"


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in decomposed if not unicodedata.combining(c))
    text = text.casefold().translate(_FOLDS).translate(_APOSTROPHES)
    return _SPLITTERS.sub(" ", text)


def _raw_words(text: str) -> list[str]:
    words = []
    folded = _INITIALISM.sub(lambda match: match.group(0).replace(".", ""), _fold(text))
    for token in _TOKEN.findall(folded):
        token = token.replace("'", "")
        latin = "".join(_LATIN.findall(token))
        words.append(latin if latin == token else (latin or _FOREIGN))
    return words


def _same_forms(words: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(words):
        for size in range(min(_SAME_LONGEST, len(words) - i), 0, -1):
            form = _SAME.get(tuple(words[i : i + size]))
            if form is not None:
                out.append(form)
                i += size
                break
        else:
            out.append(words[i])
            i += 1
    return out


def spoken_words(text: str) -> list[str]:
    """The words of ``text`` in a form that can be compared with a transcript.

    Lowercase, accents removed (``Namárië`` and ``Namarie`` match), apostrophes dropped
    (``Alice's`` and ``Alices``), hyphens, dashes and slashes split words (``daisy-chain`` is
    ``daisy chain``), initialisms joined (``U.S.A.`` and ``USA``), and spellings that say the
    same thing made the same (``pee em`` and ``pm``, ``for example`` and ``e.g.``,
    ``kilograms`` and ``kg``). A word in another script becomes ``*``: it must be heard as
    something, but can't be compared letter by letter.
    """
    return _same_forms(_raw_words(text))


def uncheckable(text: str) -> str:
    """Why the check can't compare ``text``, or "" if it can.

    Only Latin-script words can be compared for now. Text with no such words, or where words
    in other scripts outnumber them, can't be checked, rather than passing by default.
    """
    words = _raw_words(text)
    foreign = words.count(_FOREIGN)
    if foreign and foreign >= len(words) - foreign:
        return f"the listen-back check only reads Latin-script text so far ({text[:40]!r})"
    return ""


def _letters(words: Sequence[str]) -> str:
    return "".join(words)


def _similar(a: str, b: str) -> bool:
    """Close enough to be the same spoken word, misheard or spelled differently."""
    if a == b or _FOREIGN in (a, b):
        return True
    if (a in _NEGATIONS) != (b in _NEGATIONS):
        return False  # "couldn't" and "could", "never" and "ever"
    shorter = min(len(a), len(b))
    if shorter < 4 or abs(len(a) - len(b)) > max(2, shorter // 3):
        # Short words must match exactly, and a much longer word is a different word
        # ("stairs" in "downstairs"), which the gap-level letter check handles.
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.75


def _edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b))
            )
        previous = current
    return previous[-1]


def _joined(a: str, b: str) -> bool:
    """The same letters written as one word or several: ``down stairs`` and ``downstairs``.

    Only a join or split, with at most one letter different per ten (``Lot Lorien`` for
    ``Lothlorien``). Missing letters beyond that are missing words, so ``downstairs as I``
    heard as ``down stairs`` is not a join. Nor is anything with another script's word in it,
    whose letters aren't known."""
    if not a or not b or _FOREIGN in a or _FOREIGN in b:
        return False
    allowed = max(1, max(len(a), len(b)) // 10)
    return abs(len(a) - len(b)) <= allowed and _edit_distance(a, b) <= allowed


def _numbers_only(words: Sequence[str]) -> bool:
    core = False
    for word in words:
        if word in _NUMBERS or _DIGITS.fullmatch(word):
            core = True
        elif word not in _NUMBER_FILLERS:
            return False
    return core


# --- Number values ----------------------------------------------------------------------------
# A gap where both sides are only numbers passes only when they are the same number: "eighteen
# sixty five", "one thousand eight hundred sixty five", "1865" and "eighteen hundred and sixty
# five" all say 1865, but "eighteen" for any of them is a skip. Each side is read as a list
# of values (a list, because a stretch can hold several numbers: "three fifteen" is a time).
# Every reading a voice or a recogniser may use counts: cardinal (with or without "and"),
# year or clock style, digit by digit, "point" decimals, and "and a half".

_SMALL_VALUES = {
    word: value for value in range(100) if " " not in (word := textprep_en.cardinal(value))
    and "-" not in word
}  # fmt: skip
_SMALL_VALUES.update({"nought": 0})
_ORDINAL_VALUES = {
    word: value for value in range(1, 100) if "-" not in (word := textprep_en.ordinal(value))
}  # fmt: skip
_SCALE_VALUES = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
_SCALE_VALUES.update({word + "th": value for word, value in list(_SCALE_VALUES.items())})
_HUNDREDS = frozenset({"hundred", "hundredth"})
_DIGIT_WORDS = {**{word: str(value) for word, value in _SMALL_VALUES.items() if value < 10},
                "oh": "0", "o": "0"}  # fmt: skip
_FRACTION_WORDS = {"half": 2, "halves": 2, "quarter": 4, "quarters": 4}
_PLAIN_DIGITS = re.compile(r"\d+")
_LONGEST_NUMBER = 12  # words in one number ("nine hundred ninety nine thousand nine hundred …")
_LONGEST_RUN = 40  # longer stretches of numbers aren't compared, so they never pass as one


def _digits_of(word: str) -> str | None:
    """The digits of a recogniser's number ("1865", "21st", "1860s"), or None."""
    match = _DIGITS.fullmatch(word)
    return re.sub(r"\D", "", word) if match else None


def _whole_value(words: Sequence[str]) -> int | None:
    """A whole number said in words (or a recogniser's mix, "2 million"), or None if the words
    aren't one number: "eighteen sixty five" is two."""
    total, current, last_scale = 0, None, 10**18
    tens_last = False  # the last word was "twenty", "thirty" …: a unit may follow
    for index, word in enumerate(words):
        following = words[index + 1] if index + 1 < len(words) else ""
        digits = _digits_of(word)
        if digits is not None and len(digits) > 18:
            return None  # a recogniser's long string of digits is no one number
        if word == "and":
            if index == 0 or not following:
                return None
            continue
        if word == "a":  # "a hundred", "a thousand"
            if current is not None or not _starts_with_a(following):
                return None
            current, tens_last = 1, False
        elif word in _HUNDREDS:
            if current is None:
                current = 100
            elif 1 <= current < 100:
                current *= 100
            else:
                return None
            tens_last = False
        elif word in _SCALE_VALUES:
            scale = _SCALE_VALUES[word]
            if scale >= last_scale:
                return None
            total += (1 if current is None else current) * scale
            current, last_scale, tens_last = None, scale, False
        else:
            value = (
                int(digits) if digits is not None
                else _SMALL_VALUES.get(word, _ORDINAL_VALUES.get(word))
            )  # fmt: skip
            if value is None:
                return None
            if current is None:
                current = value
            elif _follows(current, value, tens_last):
                current += value
            else:
                return None
            tens_last = digits is None and value >= 20 and value % 10 == 0 and value < 100
    if current is None and last_scale == 10**18:
        return None
    return total + (current or 0)


def _starts_with_a(word: str) -> bool:
    """Whether "a" before ``word`` means one: "a hundred", "a thousand", "a half"."""
    return word in _HUNDREDS or word in _SCALE_VALUES or word in ("half", "quarter")


def _follows(current: int, value: int, tens_last: bool) -> bool:
    """Whether ``value`` can come next in a number: "sixty" after "one hundred", "five" after
    "sixty", but not "five" after "five"."""
    after_hundreds = value < 100 and current >= 100 and current % 100 == 0
    return after_hundreds or (tens_last and 1 <= value <= 9)


def _with_fraction(words: Sequence[str]) -> Fraction | None:
    """A number with "and a half", "three quarters" or "a quarter" at the end, or a whole one."""
    if not words or words[-1] not in _FRACTION_WORDS:
        whole = _whole_value(words)
        return None if whole is None else Fraction(whole)
    denominator = _FRACTION_WORDS[words[-1]]
    if len(words) == 1:
        return Fraction(1, denominator) if words[-1] in ("half", "quarter") else None
    count = 1 if words[-2] == "a" else _SMALL_VALUES.get(words[-2])
    if count is None or not 1 <= count < denominator:
        return None
    rest = list(words[:-2])
    if not rest:
        return Fraction(count, denominator)
    if rest[-1] != "and" or len(rest) < 2:
        return None
    whole = _whole_value(rest[:-1])
    return None if whole is None else whole + Fraction(count, denominator)


def _number(value: Fraction | Decimal) -> str:
    """One way to write a value, so equal values compare equal: "1865", "2.5"."""
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return str(value.numerator)
        value = Decimal(value.numerator) / Decimal(value.denominator)
    return format(value.normalize(), "f")


def _decimal(whole: str | int, fraction: str) -> str:
    """A decimal with its digits after the point as said: "85.0" is not "85", and "5.50" is
    not "5.5" (a spoken "zero" left out is a word lost). :func:`_value_of` compares values."""
    return f"{int(whole)}.{fraction}"


def _value_of(number: str) -> str:
    """The value alone: trailing zeros after the point don't change it ("5.50" is "5.5")."""
    if "." not in number:
        return number
    return number.rstrip("0").rstrip(".")


def _point_value(words: Sequence[str]) -> str | None:
    """ "two point five", "point five", "one point five million"."""
    at = list(words).index("point")
    whole = Fraction(0) if at == 0 else _with_fraction(words[:at])
    after = list(words[at + 1 :])
    scale = 1
    if after and after[-1] in _SCALE_VALUES:
        scale = _SCALE_VALUES[after.pop()]
    digits = []
    for word in after:
        digit = _DIGIT_WORDS.get(word) or (word if _PLAIN_DIGITS.fullmatch(word) else None)
        if digit is None:
            return None
        digits.append(digit)
    if whole is None or whole.denominator != 1 or not digits:
        return None
    if scale == 1:
        return _decimal(whole.numerator, "".join(digits))
    return _number(Decimal(f"{whole.numerator}.{''.join(digits)}") * scale)


def _year_values(words: Sequence[str]) -> set[str]:
    """Year and clock style: "eighteen sixty five" is 1865 (or 18.65, a time written "18.65"),
    "nineteen oh five" 1905, "three fifteen" 315 or 3.15."""
    values = set()
    for cut in (1, 2):
        first, second = words[:cut], words[cut:]
        lead = _whole_value(first) if "and" not in first else None
        if lead is None or not 1 <= lead <= 99 or not second:
            continue
        if len(second) == 2 and second[0] in ("oh", "o", "zero", "nought"):
            last = _SMALL_VALUES.get(second[1])
            if last is not None and 1 <= last <= 9:
                values |= {str(lead * 100 + last), _decimal(lead, f"0{last}")}
        elif len(second) <= 2 and "and" not in second and second[0] not in _HUNDREDS:
            last = _whole_value(second)
            if last is not None and 10 <= last <= 99:
                values |= {str(lead * 100 + last), _decimal(lead, str(last))}
    return values


@lru_cache(maxsize=4096)
def _segment_values(words: tuple[str, ...]) -> frozenset[str]:
    """Every value one stretch of number words (or digits) may stand for, as one number."""
    values: set[str] = set()
    if words == ("and",):
        return frozenset({"and"})  # "five and six": the "and" must be heard too
    digits = [_digits_of(word) for word in words]
    if all(digit is not None for digit in digits):
        found = [digit for digit in digits if digit is not None]
        if len(found) == 1:
            values.add(found[0])  # "007" stays "007": said "zero zero seven"
        else:
            # A recogniser's "2,500" or "3.5" comes here as two tokens: "2 500", "3 5".
            if len(found[0]) <= 3 and all(len(part) == 3 for part in found[1:]):
                values.add("".join(found))
            if len(found) == 2:
                values.add(_decimal(found[0], found[1]))
        return frozenset(values)
    if "point" in words:
        value = _point_value(words)
        return frozenset({value} if value else ())
    amount = _with_fraction(words)
    if amount is not None:
        values.add(_number(amount))
    values |= _year_values(words)
    if len(words) >= 2 and all(word in _DIGIT_WORDS for word in words):
        values.add("".join(_DIGIT_WORDS[word] for word in words))  # "three oh five", "007"
    return frozenset(values)


def _same_values(expected: Sequence[str], heard: Sequence[str], *, exact: bool = True) -> bool:
    """Whether both stretches say the same numbers, in the same order.

    ``exact``: decimals must have the same digits after the point ("eighty five point zero"
    is not "85"). Without it only the values must match ("5.50" and "5.5").

    A whole number written in words is never split in two to match: "two thousand three
    hundred fifty eight" heard as "two thousand three fifty eight" has lost "hundred", though
    "two thousand" and a clock-style "three fifty eight" (358) would give the same digits.
    A clock or year reading of the whole number still counts ("four fifty" for "four hundred
    fifty")."""
    said = tuple(word for word in expected if word != "oclock")
    got = tuple(word for word in heard if word != "oclock")
    if not said or not got or len(said) > _LONGEST_RUN or len(got) > _LONGEST_RUN:
        return False
    key = (lambda value: value) if exact else _value_of

    def alike(these: frozenset[str], those: frozenset[str]) -> bool:
        return not {key(value) for value in these}.isdisjoint(key(value) for value in those)

    @cache
    def matches(i: int, j: int) -> bool:
        if i == len(said) or j == len(got):
            return i == len(said) and j == len(got)
        for i_end in range(i + 1, min(len(said), i + _LONGEST_NUMBER) + 1):
            these = _segment_values(said[i:i_end])
            if not these or _cut_short(said, i, i_end):
                continue
            for j_end in range(j + 1, min(len(got), j + _LONGEST_NUMBER) + 1):
                if alike(these, _segment_values(got[j:j_end])) and matches(i_end, j_end):
                    return True
        return False

    return matches(0, 0)


@lru_cache(maxsize=4096)
def _cardinal(words: tuple[str, ...]) -> bool:
    return _whole_value(words) is not None


def _cut_short(words: tuple[str, ...], start: int, end: int) -> bool:
    """Whether ``words[start:end]`` is a whole number that the words after it carry on:
    "two thousand" in "two thousand three hundred fifty eight". Such a stretch is part of
    one number, not a number of its own."""
    if not _cardinal(words[start:end]):
        return False
    last = min(len(words), start + _LONGEST_NUMBER)
    return any(_cardinal(words[start:longer]) for longer in range(end + 1, last + 1))


def _number_word(word: str) -> bool:
    return word in _NUMBERS or word in _NUMBER_FILLERS or _DIGITS.fullmatch(word) is not None


def _number_run(words: Sequence[str], start: int, end: int) -> tuple[int, int]:
    """Widen ``words[start:end]`` to the whole number it is part of: a gap is only the part
    of a number that didn't line up ("eighteen" against "one thousand eight hundred" in
    "… sixty five"), so its value can only be read with the rest."""
    first, last = start, end
    while first > 0 and _number_word(words[first - 1]):
        first -= 1
    while last < len(words) and _number_word(words[last]):
        last += 1
    # Joining words met on the way out belong to the sentence ("five and the", "oh, five").
    while first < start and _joining(words, first):
        first += 1
    while last > end and words[last - 1] in ("and", "point", "a", "oh"):
        last -= 1
    return first, last


def _joining(words: Sequence[str], index: int) -> bool:
    word = words[index]
    if word == "a":  # "a hundred", "a half" start a number
        return not _starts_with_a(words[index + 1] if index + 1 < len(words) else "")
    return word in ("and", "point", "oclock", "oh")


def _spoken_count(words: Sequence[str]) -> int:
    """How many words these take to say: a recogniser's "1865" is three ("eighteen sixty
    five"), so "eighteen" heard for it has lost two. "3,000" comes as "3 000": two words."""
    count, index = 0, 0
    while index < len(words):
        digits = _digits_of(words[index])
        index += 1
        if digits is None:
            count += 1
            continue
        while (
            len(digits) <= 15
            and index < len(words)
            and _PLAIN_DIGITS.fullmatch(words[index])
            and len(words[index]) == 3
        ):  # thousands written with commas
            digits += words[index]
            index += 1
        if digits.startswith("0") or len(digits) > 15:
            count += len(digits)
        else:
            value = int(digits)
            said = [textprep_en.cardinal(value), textprep_en.year(value)]
            count += min(len(_SPLITTERS.sub(" ", text).split()) for text in said)
    return count


# --- Aligning ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Gap:
    """A stretch of the chunk's words that weren't heard as written."""

    start: int  # index of the first expected word in the gap
    expected: tuple[str, ...]  # the chunk's words here
    heard: tuple[str, ...]  # what the recogniser heard in their place (may be empty)
    respelled: int = 0  # expected words that are a respelling or another script's word
    respelled_runs: int = 0  # how many separate respellings those words make up
    # Numbers only on both sides: whether they are the same numbers by value, read whole
    # (the gap widened to the numbers around it). None when either side has other words, or
    # nothing was heard and that changed the number.
    same_number: bool | None = None
    # Words of a number are missing and its value changed, though part of it was heard
    # ("one thousand miles" heard as "one miles"). A skip even when only one word is lost.
    number_cut: bool = False

    @property
    def negation_lost(self) -> bool:
        """A "not", "no", "never" (or "didn't" …) wasn't heard as any kind of negation."""
        if _letters(self.expected) == _letters(self.heard):
            return False  # "none the less" and "nonetheless"
        written = sum(word in _NEGATIONS for word in self.expected)
        return written > sum(word in _SOUNDS_NEGATIVE for word in self.heard)

    @property
    def same_words(self) -> bool:
        """The heard words say the same thing another way: a join or split, or the same
        number written differently."""
        if self.negation_lost:
            return False  # "never" and "ever" are a letter apart
        if _joined(_letters(self.expected), _letters(self.heard)):
            return True
        return bool(self.same_number)

    def _counts(self) -> tuple[int, int]:
        """How many words were written and heard. When both sides are numbers that differ,
        a recogniser's digits count as the words they take to say ("1865" is three)."""
        if self.same_number is False:
            return _spoken_count(self.expected), _spoken_count(self.heard)
        return len(self.expected), len(self.heard)

    @property
    def lost(self) -> int:
        """How many words are missing, net of what was heard in their place.

        A misheard word (``Lothlorien`` heard as ``Lothlorian``) loses nothing, and neither does
        a joined or split spelling or the same number written differently. ``to her that she
        ought`` heard as nothing loses 5, and so does ``one thousand eight hundred sixty five``
        heard as ``eighteen``. A respelled name counts as heard when *something* was heard
        in its place (the recogniser writes the name, not the respelling), and is lost in full
        when nothing was. A negation is lost unless some negation was heard: ``didn't`` heard as
        ``did`` loses 1.
        """
        if self.same_words:
            return 0
        expected, heard = self._counts()
        written = expected - self.respelled
        spare = max(0, heard - self.respelled_runs)
        lost = max(0, written - spare)
        unheard_runs = max(0, self.respelled_runs - heard)
        if unheard_runs:
            lost += math.ceil(self.respelled * unheard_runs / self.respelled_runs)
        return max(lost, 1) if self.negation_lost else lost

    @property
    def unclear(self) -> int:
        """Words heard as something else entirely: two or more written words whose letters
        don't match what was heard in their place (Ming slurring *sitting by her* into
        *Sidemiver's*). Returns how many, or 0."""
        written = self._counts()[0] - self.respelled
        if written < 2 or not self.heard or self.same_words:
            return 0  # nothing heard is counted by ``lost``
        return written


@dataclass(frozen=True, slots=True)
class Comparison:
    """The chunk's words lined up with what was heard."""

    expected: tuple[str, ...]
    heard: tuple[str, ...]
    gaps: tuple[Gap, ...]
    missing_sentences: tuple[str, ...] = ()  # sentences of which no word was heard
    invented: tuple[str, ...] = ()  # stretches of words heard that nobody wrote (see _invented)

    @property
    def words_lost(self) -> int:
        return sum(gap.lost for gap in self.gaps)

    @property
    def largest_gap(self) -> int:
        return max((gap.lost for gap in self.gaps), default=0)

    @property
    def most_unclear(self) -> int:
        return max((gap.unclear for gap in self.gaps), default=0)

    @property
    def nothing_heard(self) -> bool:
        return bool(self.expected) and not self.heard

    @property
    def numbers_cut(self) -> int:
        """How many numbers lost words and changed value (see :attr:`Gap.number_cut`)."""
        return sum(gap.number_cut and not gap.same_words for gap in self.gaps)

    def describe(self) -> str:
        """A short human-readable list of the missing words, for errors and logs."""
        if self.nothing_heard:
            return "nothing was heard"
        parts = [f"the sentence {sentence!r} (not heard)" for sentence in self.missing_sentences]
        for gap in self.gaps:
            if gap.lost or gap.unclear:
                heard = " ".join(gap.heard) or "nothing"
                parts.append(f'"{" ".join(gap.expected)}" (heard {heard})')
        parts.extend(f'"{words}" (heard, but not in the text)' for words in self.invented)
        return "; ".join(parts)


def _align(expected: Sequence[str], heard: Sequence[str]) -> list[tuple[int, int, int, int]]:
    """Minimum-edit alignment; returns the non-matching spans as (a0, a1, b0, b1).

    Plain dynamic programming rather than difflib's longest-block heuristic. Matching words
    cost 0, a substitution, insertion or deletion 1. Among the cheapest alignments, the one
    with the most matches wins, then the one with the fewest gaps: "to look forward to, to
    watch" heard as "to look forward to" is one gap of two words ("to watch"), never two gaps
    of one either side of the repeated "to". Chunks are at most a few dozen words, so the
    O(n·m) table is tiny.
    """
    n, m = len(expected), len(heard)
    same = [[_similar(a, b) for b in heard] for a in expected]
    # Costs are (edits, substitutions, gaps), so a tuple comparison is the order above. Two
    # tables: the best alignment of the first i and j words that ends in a match (``closed``),
    # and the best that ends inside a gap (``opened``).
    never = (n + m + 1, 0, 0)
    closed = [[never] * (m + 1) for _ in range(n + 1)]
    opened = [[never] * (m + 1) for _ in range(n + 1)]
    closed[0][0] = (0, 0, 0)

    def widen(i: int, j: int, substituted: int) -> tuple[int, int, int]:
        """The cheapest alignment up to (i, j) with one more edit after it."""
        edits, subs, gaps = opened[i][j]
        new_edits, new_subs, new_gaps = closed[i][j]
        carried_on = (edits + 1, subs + substituted, gaps)
        return min(carried_on, (new_edits + 1, new_subs + substituted, new_gaps + 1))

    for i in range(n + 1):
        for j in range(m + 1):
            if i and j and same[i - 1][j - 1]:
                closed[i][j] = min(closed[i - 1][j - 1], opened[i - 1][j - 1])
            opened[i][j] = min(
                widen(i - 1, j - 1, 1) if i and j else never,
                widen(i - 1, j, 0) if i else never,
                widen(i, j - 1, 0) if j else never,
            )
    # Walk back from the end, taking a match whenever it is on a cheapest path. So when Ming
    # jumps from one copy of a word to a later one, the matches stay with the later copy and
    # the gap is reported at the earlier one, where the jump began.
    pairs: list[tuple[int, int]] = []
    i, j = n, m
    in_gap = opened[n][m] < closed[n][m]
    while i > 0 or j > 0:
        if not in_gap:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
            in_gap = opened[i][j] < closed[i][j]
            continue
        here = opened[i][j]
        for back_i, back_j, substituted in ((i - 1, j, 0), (i, j - 1, 0), (i - 1, j - 1, 1)):
            if back_i < 0 or back_j < 0 or widen(back_i, back_j, substituted) != here:
                continue
            i, j = back_i, back_j
            edits, subs, gaps = closed[i][j]
            in_gap = (edits + 1, subs + substituted, gaps + 1) != here
            break
    pairs.reverse()
    pairs = _without_joins(pairs, expected, heard)
    spans = []
    a = b = 0
    for pa, pb in [*pairs, (n, m)]:
        if pa > a or pb > b:
            spans.append((a, pa, b, pb))
        a, b = pa + 1, pb + 1
    return spans


def _without_joins(
    pairs: list[tuple[int, int]], expected: Sequence[str], heard: Sequence[str]
) -> list[tuple[int, int]]:
    """``pairs`` without the matches that only look like one: "morrow" matched with "tomorrow"
    in "to-morrow", which leaves "to" looking lost. When a word that isn't the same as the one
    heard makes a join or split (:func:`_joined`) with the gap beside it, it belongs in that
    gap, which then loses nothing: "all ways" and "always", "a while" and "awhile"."""
    kept: list[tuple[int, int]] = []
    ends = [*pairs, (len(expected), len(heard))]
    last_a = last_b = -1  # the match before this one, or the join it became part of
    for index, (pa, pb) in enumerate(pairs):
        next_a, next_b = ends[index + 1]
        before = (last_a + 1, pa + 1, last_b + 1, pb + 1)
        after = (pa, next_a, pb, next_b)
        gap_before = pa > last_a + 1 or pb > last_b + 1
        gap_after = next_a > pa + 1 or next_b > pb + 1
        last_a, last_b = pa, pb
        if expected[pa] != heard[pb] and gap_before != gap_after:
            a0, a1, b0, b1 = before if gap_before else after
            if _joined(_letters(expected[a0:a1]), _letters(heard[b0:b1])):
                continue
        kept.append((pa, pb))
    return kept


def _words_by_sentence(text: str) -> tuple[list[str], list[tuple[int, int, str]]]:
    """The words of ``text`` and, for each sentence, its word range and text."""
    words: list[str] = []
    sentences: list[tuple[int, int, str]] = []
    for sentence in split_sentences(text):
        start = len(words)
        words.extend(spoken_words(sentence))
        if len(words) > start:
            sentences.append((start, len(words), sentence))
    return words, sentences


def _respelled(expected: Sequence[str], respellings: Iterable[str]) -> list[bool]:
    """Which of the expected words belong to a respelling (or are another script's word)."""
    marks = [word == _FOREIGN for word in expected]
    for respelling in respellings:
        words = spoken_words(respelling)
        size = len(words)
        if not size:
            continue
        for start in range(len(expected) - size + 1):
            if list(expected[start : start + size]) == words:
                marks[start : start + size] = [True] * size
    return marks


def _runs(marks: Sequence[bool]) -> int:
    return sum(1 for i, mark in enumerate(marks) if mark and (i == 0 or not marks[i - 1]))


def _sentence_missing(start: int, end: int, gaps: Sequence[Gap], marks: Sequence[bool]) -> bool:
    covering = [g for g in gaps if g.start < end and g.start + len(g.expected) > start]
    covered = sum(min(end, g.start + len(g.expected)) - max(start, g.start) for g in covering)
    if covered < end - start:
        return False  # at least one of its words was heard as written
    if any(g.same_words for g in covering):
        return False
    heard = [word for g in covering for word in g.heard]
    if not heard:
        return True
    if all(marks[start:end]):
        return False  # a respelled name heard as some other spelling of it
    written = [g.expected[i - g.start] for g in covering for i in range(start, end)
               if g.start <= i < g.start + len(g.expected)]  # fmt: skip
    ratio = SequenceMatcher(None, _letters(written), _letters(heard), autojunk=False).ratio()
    return ratio < 0.5  # "Yes." heard as "Yeah" is misheard; heard as "the the" it's missing


def compare(
    expected_text: str,
    heard_text: str,
    *,
    prepare_heard: Callable[[str], str] | None = None,
    respellings: Iterable[str] = (),
) -> Comparison:
    """Line up the chunk's text with a transcript and find the words that weren't spoken.

    ``expected_text`` is the text that was sent to the voice (after text prep, so numbers are
    already words). Recognisers write numbers as digits ("1865", "$5.50"), so the transcript
    goes through ``prepare_heard`` first: pass Tomecast's own text prep for the book's language
    (``TextPrep.for_language(lang).body``), and digits come out as the same words the voice was
    given. Numbers that still differ match when their values do (``three fifteen`` and
    ``three hundred fifteen``, ``eighteen sixty five`` and ``one thousand eight hundred sixty
    five``); ``eighteen`` heard for either is a skip. When the prepared transcript loses
    words, the transcript as heard is tried too, and the closer of the two is kept: text prep
    may change what the voice was given unchanged (a chunk sent as "V", heard as "V.", which
    text prep makes "five."), and a word heard as written was spoken. Its digits are compared
    by value too, so "19" heard for *nineteen sixty five* still loses *sixty five*.

    ``respellings`` are the spoken sides of the book's pronunciation lists (``noo zee-lund``
    for *New Zealand*). The voice was given the respelling but the recogniser writes the
    name, so those words count as heard when anything was heard in their place.

    Raises :class:`UncheckableTextError` for text the check can't compare (another script).
    """
    reason = uncheckable(expected_text)
    if reason:
        raise UncheckableTextError(reason)
    marks = _respelled(_words_by_sentence(expected_text)[0], respellings)
    if prepare_heard is None:
        return _compared(expected_text, heard_text, marks)
    prepared = _compared(expected_text, prepare_heard(heard_text), marks)
    if not _loses_anything(prepared):
        return prepared
    as_heard = _compared(expected_text, heard_text, marks)
    return min(prepared, as_heard, key=_losses)  # the prepared one when they tie


def _losses(comparison: Comparison) -> tuple[int, ...]:
    """How bad a comparison is: compare two with ``<``, and all zeros is a clean one."""
    return (
        comparison.nothing_heard,
        len(comparison.missing_sentences),
        comparison.numbers_cut,
        comparison.words_lost,
        comparison.largest_gap,
        comparison.most_unclear,
        sum(len(words.split()) for words in comparison.invented),
    )


def _loses_anything(comparison: Comparison) -> bool:
    return any(_losses(comparison))


def _number_gap(
    expected: Sequence[str], heard: Sequence[str], span: tuple[int, int, int, int]
) -> tuple[bool | None, bool]:
    """For a gap of number words, ``(same_number, cut)``, each read with the numbers around
    the gap. ``same_number`` (None unless both sides are only numbers): the same values, or
    words left out that don't change them ("two hundred and five", which a recogniser writes
    as "205" and text prep makes "two hundred five"). ``cut``: part of the number was heard,
    but words of it are missing and its value changed ("one thousand miles" heard as "one
    miles")."""
    a0, a1, b0, b1 = span
    written, said = expected[a0:a1], heard[b0:b1]
    inside = _numbers_only(written) or _joins_a_number(expected, a0, a1)
    if not inside or (said and not _numbers_only(said)):
        return None, False
    whole_written = expected[slice(*_number_run(expected, a0, a1))]
    whole_heard = heard[slice(*_number_run(heard, b0, b1))]
    same = _same_values(whole_written, whole_heard)
    # A cut changes the value: "five point five zero" heard as "5.5" lost a word, not a value.
    same_value = same or _same_values(whole_written, whole_heard, exact=False)
    cut = not same_value and bool(whole_heard) and _spoken_count(written) > _spoken_count(said)
    return (same if said or same else None), cut


def _joins_a_number(words: Sequence[str], start: int, end: int) -> bool:
    """Whether ``words[start:end]`` is only "point", "oh" or "and" between two number words, so
    part of the number: "ten oh six" heard as "ten six", "two point five" as "two five"."""
    if start == 0 or end >= len(words):
        return False
    if any(word not in ("point", "oh", "and") for word in words[start:end]):
        return False
    return all(_numbers_only([words[index]]) for index in (start - 1, end))


def _compared(expected_text: str, heard_text: str, marks: list[bool]) -> Comparison:
    expected_words, sentences = _words_by_sentence(expected_text)
    expected = tuple(expected_words)
    heard = tuple(
        word for sentence in split_sentences(heard_text) for word in spoken_words(sentence)
    )
    spans = _align(expected, heard)
    gaps = tuple(
        Gap(
            start=a0,
            expected=expected[a0:a1],
            heard=heard[b0:b1],
            respelled=sum(marks[a0:a1]),
            respelled_runs=_runs(marks[a0:a1]),
            same_number=same_number,
            number_cut=cut,
        )
        for a0, a1, b0, b1 in spans
        for same_number, cut in [_number_gap(expected, heard, (a0, a1, b0, b1))]
        if a1 > a0  # words heard that weren't written (a repeated word, a filler) lose nothing
    )
    missing = tuple(
        text for start, end, text in sentences if _sentence_missing(start, end, gaps, marks)
    )
    return Comparison(
        expected=expected,
        heard=heard,
        gaps=gaps,
        missing_sentences=missing,
        invented=_invented(expected_text, expected, heard, spans),
    )


def _invented(
    text: str,
    expected: Sequence[str],
    heard: Sequence[str],
    spans: Sequence[tuple[int, int, int, int]],
) -> tuple[str, ...]:
    """The words heard that nobody wrote, where they can only be the voice's own.

    A recogniser often splits a word it doesn't know ("Simonetto" heard as "some a neto") or
    adds a short one in the middle ("lace overlaid and with"), so a few extra words there say
    nothing. But it adds none after the last word: in 3,693 pieces of the premium voice, every
    word heard past the end was one the voice had made up ("the life of the" said as "the life
    of the pies"). So these count:

    * any word after the last written one, when that one was heard;
    * a burst of three words or more anywhere, heard for nothing or for far fewer letters.

    A mark that may be read out ("√", "™", "* * *") allows a few words more for each.
    """
    marks = sum(not (c.isalpha() or c.isspace() or c in _SILENT_MARKS)
                and not unicodedata.combining(c) for c in text)  # fmt: skip
    allowed = marks * _WORDS_PER_MARK
    found = []
    for a0, a1, b0, b1 in spans:
        written, said = expected[a0:a1], heard[b0:b1]
        if not written:
            limit = 0 if a0 == len(expected) else 2
        elif len(_letters(said)) > 2 * len(_letters(written)) + 5 and not _numbers_only(written):
            limit = len(written) + 2
        else:
            continue
        if len(said) > limit + allowed:
            found.append(" ".join(said))
    return tuple(found)


# --- Deciding ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SkipRule:
    """When audio fails, and how badly.

    Audio fails (:meth:`failed`) when any word is missing, however short (``every_word``), or
    when words nobody wrote were heard (``invented``, see :func:`_invented`). One missing word
    is sometimes the recogniser's own slip, but in whole books read by the premium voice most
    were real ("keeps her so [still]", "for our [child's] sake"), and nothing in the transcript
    tells the two apart. So it is tried again, never passed.

    Audio has *skipped* (:meth:`skipped`) when more than a word is gone. That depends on the
    text, so new seeds seldom help (:class:`RetryPlan`). Measured in docs/spoken-check.md on
    376 Ming and Kokoro chunks:

    * nothing at all was heard (always, whatever the settings),
    * a whole sentence wasn't heard, however short (``whole_sentences``): "Yes." matters,
    * a number lost a word and so changed value, though the rest of it was heard
      (``cut_numbers``): "one thousand miles" heard as "one miles", "ten million" as "10",
    * one gap lost ``min_gap`` words or more,
    * the audio lost ``min_total`` words in all (single words adding up),
    * or ``min_unclear`` written words in a row were heard as something else entirely.
    """

    min_gap: int = 2
    min_total: int = 3
    min_unclear: int = 2
    whole_sentences: bool = True
    cut_numbers: bool = True
    every_word: bool = True
    invented: bool = True

    def failed(self, comparison: Comparison) -> bool:
        """Whether the audio can't be used as it is."""
        if self.every_word and comparison.words_lost:
            return True
        return bool(self.invented and comparison.invented) or self.skipped(comparison)

    def skipped(self, comparison: Comparison) -> bool:
        """Whether more than a word is gone."""
        if comparison.nothing_heard:
            return True
        if self.whole_sentences and comparison.missing_sentences:
            return True
        if self.cut_numbers and comparison.numbers_cut:
            return True
        return (
            comparison.largest_gap >= self.min_gap
            or comparison.words_lost >= self.min_total
            or comparison.most_unclear >= self.min_unclear
        )


DEFAULT_RULE = SkipRule()


def check(
    expected_text: str,
    heard_text: str,
    *,
    rule: SkipRule = DEFAULT_RULE,
    prepare_heard: Callable[[str], str] | None = None,
    respellings: Iterable[str] = (),
) -> tuple[bool, Comparison]:
    """``(passed, comparison)`` for one chunk's text and its transcript."""
    comparison = compare(
        expected_text, heard_text, prepare_heard=prepare_heard, respellings=respellings
    )
    return not rule.failed(comparison), comparison


# --- Regenerating -----------------------------------------------------------------------------


class WordsSkippedError(MissingAudioError):
    """A chunk still misses words after every retry. Never ship such audio silently.

    A :class:`~tomecast.convert.MissingAudioError`, so the command line and the window handle
    it like any other chunk without usable audio (the audio made so far is kept).
    """

    def __init__(
        self, chunk_id: str, chunk_text: str, text: str, comparison: Comparison, tries: int
    ) -> None:
        self.chunk_id = chunk_id
        self.chunk_text = chunk_text  # the whole chunk
        self.text = text  # the smallest piece that kept failing
        self.comparison = comparison
        self.tries = tries  # how many times these words were voiced
        super().__init__(
            f"no usable audio for {chunk_id} ({text[:80]!r}): words were missing or unclear in all "
            f"{tries} tries, in the best of them: {comparison.describe()}"
        )


@dataclass(frozen=True, slots=True)
class RetryPlan:
    """What to try, in order, when a piece of text loses words.

    Measured on Ming (docs/spoken-check.md): skips depend on the text, so the same text with a
    new seed is fixed only about a quarter of the time, while the same words in smaller pieces
    almost always come out whole. So: one new seed (keeps the sentence's prosody), then split
    at ``split_sizes`` characters, each piece checked on its own with fresh seeds. A single
    missing word is different: a new seed usually brings it back, so while the best try has
    lost no more than that, up to ``word_reseeds`` new seeds are tried before splitting.
    """

    reseeds: int = 1
    word_reseeds: int = 3
    split_sizes: tuple[int, ...] = (80, 40)
    seed_step: int = 1_000_003  # spreads retry seeds out; a seed is never used twice per chunk

    def __post_init__(self) -> None:
        if self.reseeds < 0 or self.word_reseeds < 0:
            raise ValueError("reseeds can't be negative")
        if self.seed_step < 1:
            raise ValueError("seed_step must be positive")
        sizes = self.split_sizes
        if any(size < 1 for size in sizes) or any(a <= b for a, b in pairwise(sizes)):
            raise ValueError("split_sizes must be positive and get smaller")


DEFAULT_PLAN = RetryPlan()


@dataclass(frozen=True, slots=True)
class SpokenPiece:
    """A piece of the chunk's audio, in reading order."""

    text: str
    wav: Path
    seed: int | None
    comparison: Comparison | None
    voice: str | None = None  # another voice used instead, by an ``on_unfixable`` strategy


@dataclass(slots=True)
class CheckedChunk:
    """The pieces that make up a chunk's audio (one, unless it had to be split)."""

    pieces: list[SpokenPiece] = field(default_factory=list)
    attempts: int = 0  # synthesis calls made, retries included
    fallback: WordsSkippedError | None = None  # set when ``on_unfixable`` voiced it instead
    seeds: set[int] = field(default_factory=set)

    @property
    def split(self) -> bool:
        return len(self.pieces) > 1

    @property
    def words_lost(self) -> int:
        return sum(p.comparison.words_lost for p in self.pieces if p.comparison is not None)


Synthesize = Callable[[str, int], Path]  # (text, seed) -> WAV path
OnUnfixable = Callable[[WordsSkippedError], Sequence[SpokenPiece]]
_SEEDS = 2**31 - 1  # keep seeds in a signed 32-bit range


@dataclass(frozen=True, slots=True)
class Listener:
    """Everything needed to judge a piece of audio: the recogniser and how to compare."""

    transcriber: Transcriber
    rule: SkipRule = DEFAULT_RULE
    prepare_heard: Callable[[str], str] | None = None  # the book's text prep, for digits
    respellings: tuple[str, ...] = ()  # spoken sides of the pronunciation lists

    def check(self, text: str, wav: Path) -> tuple[bool, Comparison]:
        return check(
            text,
            self.transcriber.transcribe(wav),
            rule=self.rule,
            prepare_heard=self.prepare_heard,
            respellings=self.respellings,
        )


def stop(error: WordsSkippedError) -> Sequence[SpokenPiece]:
    """The plainest ``on_unfixable``: stop the conversion with the error. (A conversion's
    default is to have Kokoro read the chunk instead: :mod:`tomecast.listen_back`.)"""
    raise error


@dataclass(frozen=True, slots=True)
class UseOtherVoice:
    """An ``on_unfixable`` strategy: voice the whole chunk with another voice (Kokoro).

    The caller must tell the user (``CheckedChunk.fallback`` is set). With a ``listener``,
    the other voice's audio is checked too, and the original error is raised if it fails.
    A conversion passes none for Kokoro, which doesn't skip words: its audio gets the same
    length check as every Kokoro chunk, so a recogniser that keeps mishearing a name can't
    stop the book.
    """

    synthesize: Callable[[str], Path]
    voice: str
    listener: Listener | None = None

    def __call__(self, error: WordsSkippedError) -> Sequence[SpokenPiece]:
        wav = self.synthesize(error.chunk_text)
        comparison = None
        if self.listener is not None:
            passed, comparison = self.listener.check(error.chunk_text, wav)
            if not passed:
                raise error
        return [SpokenPiece(error.chunk_text, wav, None, comparison, voice=self.voice)]


@dataclass(frozen=True, slots=True)
class _Run:
    chunk_id: str
    chunk_text: str
    synthesize: Synthesize
    listener: Listener
    plan: RetryPlan
    result: CheckedChunk

    def fresh_seed(self, candidate: int) -> int:
        seed = candidate % _SEEDS
        while seed in self.result.seeds:
            seed = (seed + 1) % _SEEDS
        self.result.seeds.add(seed)
        return seed


def speak_checked(
    chunk_id: str,
    text: str,
    synthesize: Synthesize,
    listener: Listener,
    *,
    seed: int,
    plan: RetryPlan = DEFAULT_PLAN,
    on_unfixable: OnUnfixable = stop,
) -> CheckedChunk:
    """Voice ``text`` and make sure every word was spoken, regenerating if not.

    Tries the whole text with ``seed`` and then new seeds (:class:`RetryPlan` says how many),
    ending at once on a clean try. If words are still missing, splits it at
    ``plan.split_sizes[0]`` characters (with :func:`split_long`, the same splitter as chunking,
    so no text is lost, but never right after a word like "the" or "of" when another cut fits)
    and checks each piece the same way, splitting a failing piece further at the next size. No
    seed is used twice. When the smallest pieces still fail, or a split would leave a piece the
    check can't read on its own (a quote in another script), ``on_unfixable`` decides: by
    default :func:`stop` raises :class:`WordsSkippedError`. Raises
    :class:`UncheckableTextError` before voicing anything if the text can't be checked.
    """
    reason = uncheckable(text)
    if reason:
        raise UncheckableTextError(reason)
    result = CheckedChunk()
    run = _Run(chunk_id, text, synthesize, listener, plan, result)
    try:
        _speak(run, text, seed, 0, 0)
    except WordsSkippedError as error:
        result.pieces = list(on_unfixable(error))
        result.fallback = error
    return result


def _speak(run: _Run, text: str, seed: int, level: int, tries_before: int) -> None:
    plan, result = run.plan, run.result
    best: Comparison | None = None
    for attempt in itertools.count():
        attempt_seed = run.fresh_seed(seed + attempt * plan.seed_step)
        wav = run.synthesize(text, attempt_seed)
        result.attempts += 1
        passed, comparison = run.listener.check(text, wav)
        if passed:
            result.pieces.append(SpokenPiece(text, wav, attempt_seed, comparison))
            return
        best = comparison if best is None else min(best, comparison, key=_losses)
        nearly = not run.listener.rule.skipped(best)  # no more than a word is wrong
        if attempt >= (max(plan.reseeds, plan.word_reseeds) if nearly else plan.reseeds):
            break
    assert best is not None  # there was at least one attempt
    tries = tries_before + attempt + 1
    for index in range(level, len(plan.split_sizes)):
        pieces = split_long(text, plan.split_sizes[index], whole_phrases=True)
        if len(pieces) > 1:
            break
    else:  # already as small as the plan goes
        raise WordsSkippedError(run.chunk_id, run.chunk_text, text, best, tries)
    if any(uncheckable(piece) for piece in pieces):
        # A piece the check can't read on its own (a quote in another script, split off from
        # the English around it) could never pass: nothing smaller can be tried, so the chunk
        # is unfixable and goes to ``on_unfixable`` (Kokoro reads all of it), never unchecked.
        raise WordsSkippedError(run.chunk_id, run.chunk_text, text, best, tries)
    for number, piece in enumerate(pieces, start=1):
        piece_seed = seed + (index + 1) * 7919 + number * plan.seed_step
        _speak(run, piece, piece_seed, index + 1, tries)


def not_the_builds_fault(error: BaseException) -> bool:
    """True for failures that belong to the voice and this check, never to the engine build:
    words the voice kept leaving out (:class:`WordsSkippedError`) and text the check can't
    read (:class:`UncheckableTextError`), however they reach the caller (a conversion's
    :class:`~tomecast.convert.MissingAudioError` keeps them as its cause). A run that ends
    with one never rolls a build back or counts against it."""
    seen: BaseException | None = error
    while seen is not None:
        if isinstance(seen, WordsSkippedError | UncheckableTextError):
            return True
        seen = seen.__cause__
    return False
