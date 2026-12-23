"""English rules for :mod:`tomecast.textprep`: say numbers, dates, abbreviations and so on.

Everything here is deterministic and works on one paragraph (or heading) at a time. Each rule
only ever *replaces* a match with words that say the same thing, so no word of the book can
disappear; :func:`tomecast.textprep.words_lost` checks that as a safety net.

Other languages plug in by providing their own object with the same two methods
(``heading`` and ``body``); see :data:`tomecast.textprep.RULES`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterator
from fractions import Fraction
from functools import cache
from itertools import pairwise
from math import gcd
from typing import NamedTuple

# --- Number words ---------------------------------------------------------------------------

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = ("_ _ twenty thirty forty fifty sixty seventy eighty ninety").split()
_SCALES = ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (10**3, "thousand"))
_ORDINAL_WORDS = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
    "nine": "ninth", "twelve": "twelfth",
}  # fmt: skip
# Bigger numbers than this are read digit by digit.
_MAX_CARDINAL = 10**15


def cardinal(number: int) -> str:
    """``123`` -> ``"one hundred twenty-three"``. Works up to a quadrillion."""
    if number < 0:
        return "minus " + cardinal(-number)
    if number < 20:
        return _ONES[number]
    if number < 100:
        tens, ones = divmod(number, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    if number < 1000:
        hundreds, rest = divmod(number, 100)
        return f"{_ONES[hundreds]} hundred" + (f" {cardinal(rest)}" if rest else "")
    for size, name in _SCALES:
        if number >= size:
            count, rest = divmod(number, size)
            return f"{cardinal(count)} {name}" + (f" {cardinal(rest)}" if rest else "")
    raise AssertionError("unreachable")  # pragma: no cover


def ordinal_word(word: str) -> str:
    """``"two"`` -> ``"second"``, ``"twenty"`` -> ``"twentieth"``, ``"four"`` -> ``"fourth"``."""
    if word in _ORDINAL_WORDS:
        return _ORDINAL_WORDS[word]
    if word.endswith("y"):
        return word[:-1] + "ieth"
    return word + "th"


def ordinal(number: int) -> str:
    """``21`` -> ``"twenty-first"``."""
    text = cardinal(number)
    cut = max(text.rfind(" "), text.rfind("-")) + 1
    return text[:cut] + ordinal_word(text[cut:])


def digit_words(digits: str) -> str:
    """``"305"`` -> ``"three zero five"``: each digit on its own."""
    return " ".join(_ONES[int(d)] for d in digits if d.isdigit())


def spoken_number(whole: str, fraction: str | None = None) -> str:
    """Say a number written with digits: ``("1,250", "5")`` -> "one thousand two hundred fifty
    point five". Leading zeros ("007") and huge numbers are read digit by digit."""
    digits = whole.replace(",", "")
    leading_zero = len(digits) > 1 and digits.startswith("0")
    if leading_zero or len(digits) >= len(str(_MAX_CARDINAL)):
        words = digit_words(digits)
    else:
        words = cardinal(int(digits))
    if fraction:
        words += " point " + digit_words(fraction)
    return words


def year(number: int) -> str:
    """Say a year: 1865 -> "eighteen sixty-five", 1905 -> "nineteen oh five", 1900 ->
    "nineteen hundred", 2005 -> "two thousand five", 2019 -> "twenty nineteen"."""
    if number == 1000 or 2000 <= number <= 2009:
        return cardinal(number)
    if 1001 <= number <= 2099:
        first, last = divmod(number, 100)
        if last == 0:
            return f"{cardinal(first)} hundred"
        if last < 10:
            return f"{cardinal(first)} oh {_ONES[last]}"
        return f"{cardinal(first)} {cardinal(last)}"
    return cardinal(number)


def _plural_tens(number: int) -> str:
    """``60`` -> ``"sixties"``, ``10`` -> ``"tens"``."""
    word = cardinal(number)
    return word[:-1] + "ies" if word.endswith("y") else word + "s"


# --- Roman numerals -------------------------------------------------------------------------

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
# Only well-formed numerals count: "IIII" and "VX" are not numbers.
ROMAN_PATTERN = r"(?=[IVXLCDM])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"


def roman_value(numeral: str) -> int:
    """``"XIV"`` -> 14."""
    total = 0
    for index, letter in enumerate(numeral):
        value = _ROMAN_VALUES[letter]
        if index + 1 < len(numeral) and value < _ROMAN_VALUES[numeral[index + 1]]:
            total -= value
        else:
            total += value
    return total


# --- Helpers --------------------------------------------------------------------------------

_CLOSERS = "\"')]\u201d\u2019»"
_OPENERS = "\"'([\u201c\u2018«"
# Grouped in thousands ("1,250,000"), the Indian way ("1,00,000" is a lakh: one hundred
# thousand), or not at all.
_NUMBER = r"\d{1,3}(?:,\d{3})+(?!\d)|\d{1,2}(?:,\d{2}){1,5},\d{3}(?!\d)|\d+"
# A letter, a currency sign, a slash or "1." directly before a number means it isn't a
# free-standing one (it is part of a word, a price, a fraction or a decimal).
_NOT_AFTER = r"(?<![\w$£€¥/])(?<!\d\.)"

MONTHS = (
    "January February March April May June July August September October November December"
).split()
_MONTH_ABBREVIATIONS = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "Jun": 6, "Jul": 7, "Aug": 8, "Sep": 9, "Sept": 9,
    "Oct": 10, "Nov": 11, "Dec": 12,
}  # fmt: skip
_MONTH_FULL = "|".join(MONTHS)
_MONTH_SHORT = "|".join(sorted(_MONTH_ABBREVIATIONS, key=len, reverse=True))
# Quantities: "in 1500 men" is a number, not a year.
_QUANTITY_WORDS = frozenset(
    (
        "years year men women people dollars pounds miles feet words times days hours minutes "
        "seconds units kilometers meters percent soldiers copies pages votes cases members "
        "students children dead killed acres tons "
        # the units below, said in full
        "inches yards ounces hundredweight dozen gallons quarts pints teaspoons tablespoons "
        "kilometres centimetres millimetres kilograms milligrams millilitres horsepower"
    ).split()
)


def _month_number(name: str) -> int:
    name = name.rstrip(".")
    if name in MONTHS:
        return MONTHS.index(name) + 1
    return _MONTH_ABBREVIATIONS[name]


def _match_case(original: str, spoken: str) -> str:
    """Say ``spoken`` in capitals if the abbreviation it replaces was in capitals."""
    return spoken.upper() if len(original) > 1 and original.isupper() else spoken


def _after_is_capital(text: str, end: int) -> bool:
    """True if the next word after ``end`` starts with a capital letter."""
    rest = text[end:].lstrip()
    rest = rest.lstrip(_OPENERS)
    return bool(rest) and rest[0].isupper()


def _before_word(text: str, start: int) -> str:
    """The word right before ``start`` ("" if none), without surrounding punctuation."""
    found = re.search(r"([^\W\d_]+)[^\w]*$", text[:start])
    return found.group(1) if found else ""


def _sentence_end_period(text: str, end: int) -> str:
    """``"."`` if an abbreviation whose own period ended at ``end`` also ends a sentence.

    "He left at 3 p.m." must keep its full stop once "p.m." is spelled out, or the chunker
    would run this sentence into the next one.
    """
    index = end
    while index < len(text) and text[index] in _CLOSERS:
        index += 1
    if index >= len(text):
        return "."
    if not text[index].isspace():
        return ""
    while index < len(text) and (text[index].isspace() or text[index] in _OPENERS):
        index += 1
    if index >= len(text):
        return "."
    return "." if text[index].isupper() else ""


def _valid_day(day: int) -> bool:
    return 1 <= day <= 31


def _year_text(value: str) -> str:
    return year(int(value))


# --- Dates and times ------------------------------------------------------------------------

_ISO_DATE = re.compile(rf"{_NOT_AFTER}(\d{{4}})-(\d{{2}})-(\d{{2}})(?![\w-])")
_MONTH_FIRST = re.compile(
    rf"\b(?P<month>{_MONTH_FULL}|(?:{_MONTH_SHORT})\b\.?)\s+(?P<day>\d{{1,2}})"
    rf"(?:st|nd|rd|th)?\b(?![:\d]|[.,]\d)(?:,?\s+(?P<year>\d{{4}})\b(?![,.]\d))?"
)
# Two days right after their month: "July 1-3, 1863", "June 5\u20136", "July 1 to 3". The dash may
# be an em dash, which is how a typed "--" gets here ("Sept. 19--20, 1881").
_MONTH_DAY_RANGE = re.compile(
    rf"\b(?P<month>{_MONTH_FULL}|(?:{_MONTH_SHORT})\b\.?)\s+(?P<first>\d{{1,2}})(?:st|nd|rd|th)?"
    r"(?P<join>\s?[-\u2013\u2014]\s?|\s+(?:to|through|till|until|and|or|&)\s+)"
    r"(?P<last>\d{1,2})(?:st|nd|rd|th)?\b(?![/\d]|[.,:]\d|\s?[-\u2013\u2014]\s?\d)"
    r"(?P<year_part>,?\s+(?P<year>1\d{3}|20\d\d)\b(?![,.]\d|[:/]))?"
)
# With no year, what shows that the second number of "July 1 - 3" or "July 1 to 3" is a day too:
# the end, punctuation, or one of these words after it ("July 1 to 3 the fleet").
_NOTHING_COUNTED = re.compile(
    r"\s*(?:$|[.,;:!?)\]\"'\u201d\u2019](?!\d))"
    r"|\s+(?:the|he|she|it|they|we|you|was|were|is|are|had|has|when|while|at|by|on|inclusive)\b"
)
_COUNTED = re.compile(r"\s?[%\u00b0$\u00a3\u20ac]")
# Older books put a comma between them: "In July, 1776".
_MONTH_YEAR = re.compile(
    rf"\b(?P<month>{_MONTH_FULL}|(?:{_MONTH_SHORT})\b\.?)(?P<gap>,?\s+)(?P<year>\d{{4}})\b"
    r"(?![,.]\d)"
)
# Days listed before the last one: "2nd, 3rd and 4th May", "2 or 3 May", "3-4 May". At most
# six, so a long run of small numbers (an index, a table) costs the same at every number.
_LISTED_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_DAY_SEPARATOR = r"\s*,\s*(?:(?:and|or|&)\s+)?|\s+(?:and|or|&)\s+|\s?[-\u2013]\s?"
_DAY_FIRST = re.compile(
    rf"{_NOT_AFTER}(?P<days>(?:{_LISTED_DAY}(?:{_DAY_SEPARATOR})){{0,6}})"
    rf"(?P<day>\d{{1,2}})(?P<suffix>st|nd|rd|th)?(?:\s+of)?\s+"
    rf"(?P<month>{_MONTH_FULL}|(?:{_MONTH_SHORT})\b\.?)(?:,?\s+(?P<year>\d{{4}})\b(?![,.]\d))?"
)
_DAY_LIST_ITEM = re.compile(r"(\d{1,2}(?:st|nd|rd|th)?)")
_FIRST_LISTED_DAY = re.compile(r"\d{1,2}(?:st|nd|rd|th)?\D*")  # the day and its separator
# A month right before a list of days: in "April 2 - 3 May" the 2 is April's.
_MONTH_BEFORE = re.compile(rf"\b(?:{_MONTH_FULL}|(?:{_MONTH_SHORT})\b\.?)\s+$")
# A short month with its full stop and no day or year, after a word that says a month follows:
# "It snowed in Nov. The snow lay deep." Without such a word it may be something else ("Dec.
# Brutus" is Decimus, "John Smith, Jun." a junior), so it stays as written. The lead is a word
# that comes before a time, not a person or a place: "to", "of", "by", "from", "before" and
# "after" come before a name just as often ("cruel to Jan.", "the Earl of Mar.", "a letter to
# Aug. Hare"). The short months that are also a name or a book are left out for the same reason:
# "Jan" (a given name), "Mar" (the earldom), "Aug." (Augustus, Augustine) and "Sep."/"Sept."
# (Septimus, the Septuagint: "the reading of Sept.").
# "Jun" and "Dec" are given names too ("Jun." is also short for junior, and "Dec" for Declan),
# and "in", "through", "since", "until", "till" and "late" come before a person as well as a
# time: "She confided in Jun.", "I put my trust in Dec.", "the late Dec.". So these two are
# months only after a lead no person comes after (_TIME_ONLY_LEADS): "every Dec.", "last Jun.".
_BARE_MONTH_SHORT = "|".join(
    sorted(set(_MONTH_ABBREVIATIONS) - {"Jan", "Mar", "Aug", "Sep", "Sept"}, key=len, reverse=True)
)
_BARE_MONTH = re.compile(
    r"\b(?P<lead>(?i:in|since|until|till|during|through|throughout|early|late|mid|last|next"
    rf"|this|each|every)(?:\s+|-))(?P<month>{_BARE_MONTH_SHORT})\.(?!\w)"
)
_NAME_MONTHS = frozenset(("Jun", "Dec"))
_TIME_ONLY_LEADS = frozenset(
    "during throughout early mid last next each every".split()
)  # fmt: skip
# The word after a short month's full stop, past closing quotes, spaces and opening quotes.
_NEXT_TOKEN = re.compile(rf"[{re.escape(_CLOSERS)}]*(?:$|\s+[{re.escape(_OPENERS)}]*(?P<word>\S*))")
_DASHES = ("-", "\u2013")
# Words that already give "21 May" its article, so it gets no "the" of its own: "a 4th of July
# picnic" is "a fourth of July picnic". After any other word it still gets one, as before:
# "that" ("he said that 21 May was fine"), "her" ("I told her 21 May") and "last" in "at last"
# are often not determiners there.
_DATE_DETERMINERS = frozenset(
    "the a an any another no every each this next last same my your his our their its".split()
)
_WORDS_BEFORE = re.compile(r"(?:\b(?P<previous>[^\W\d_]+)\s+)?\b(?P<word>[^\W\d_]+)\s+$")
# What comes before a word that starts a sentence: nothing, a full stop and a space, or an
# opening quote or bracket.
_SENTENCE_START_BEFORE = re.compile(
    rf"(?:^|[.!?][{re.escape(_CLOSERS)}]*\s|[{re.escape(_OPENERS)}])[\s{re.escape(_OPENERS)}]*$"
)


def _has_determiner(text: str, start: int) -> bool:
    """True if the word right before ``start`` already gives a date its article."""
    found = _WORDS_BEFORE.search(text, max(0, start - 40), start)
    if found is None:
        return False
    word, previous = found["word"].lower(), (found["previous"] or "").lower()
    if word not in _DATE_DETERMINERS:
        return False
    if found["word"] == "A":  # "Plan A 4 May": a capital A inside a sentence is a label
        word_start = found.start("word")
        return _SENTENCE_START_BEFORE.search(text, max(0, word_start - 40), word_start) is not None
    return not (word == "last" and previous in {"at", "long"})


def ordinary_words() -> frozenset[str]:
    """The name finder's list of ordinary English words, in lowercase
    (:func:`tomecast.names.common_words`)."""
    from tomecast.names import common_words  # the name finder imports these rules

    return common_words()


@cache
def _number_words() -> frozenset[str]:
    return frozenset(_ONES) | frozenset(_TENS) | {"hundred", "thousand"}


def _bare_month_ends_sentence(match: re.Match[str]) -> bool:
    """True if the full stop of a short month on its own (:data:`_BARE_MONTH`) clearly ends a
    sentence too: the paragraph ends there, or an ordinary word with a capital follows ("in
    Nov. The snow", "every Dec. Nobody came"), and the month doesn't open the sentence.

    Anything else may go on with the sentence, so the month is left as written: a name or a
    year after it ("in Nov. Anni Domino 1861", "in Dec. A.D. 1861", "in Dec. Eighteen
    hundred"), a small letter ("in Feb. we left"), or a month that opens the
    sentence ("In Dec. Smith left for London"). So is a month that is also a name after a
    lead that may come before a person ("She confided in Jun. He listened.")."""
    text, start = match.string, match.start()
    lead = match["lead"].strip().rstrip("-").lower()
    if match["month"] in _NAME_MONTHS and lead not in _TIME_ONLY_LEADS:
        return False
    if _SENTENCE_START_BEFORE.search(text, max(0, start - 40), start) is not None:
        return False
    following = _NEXT_TOKEN.match(text, match.end())
    if following is None:
        return False  # more marks, as in "Dec.," or "Dec..."
    if following["word"] is None:
        return True  # the end of the paragraph
    word = following["word"].rstrip(_CLOSERS + ",;:.!?")
    return (
        word[:1].isupper()
        and word.isalpha()
        and word.lower() in ordinary_words()
        and word.lower() not in _number_words()
    )


def _spoken_day_list(days: str, last: int, last_suffixed: bool) -> str | None:
    """The days listed before the last one, said as ordinals: ``"2nd and "`` -> ``"second and
    "``, ``"3-"`` -> ``"third to "``. ``None`` if they aren't a list of days, as in "of the
    12, 4 May have gone"."""
    if not days:
        return ""
    parts = _DAY_LIST_ITEM.split(days)
    items, separators = parts[1::2], parts[2::2]
    numbers = [int(item.rstrip("stndrh")) for item in items]
    if not all(_valid_day(number) for number in numbers):
        return None
    dashed = [separator.strip() in _DASHES for separator in separators]
    if any(dashed):
        if len(items) != 1 or numbers[0] >= last:
            return None  # a range is two days, the first one earlier: "3-4 May"
    else:
        suffixed = [not item.isdigit() for item in items] + [last_suffixed]
        joined = any(
            word in {"and", "or", "&"}
            for separator in separators
            for word in separator.replace(",", " ").split()
        )
        # "2nd, 3rd May" and "2 and 3 May" are lists; "12, 4 May" is a count and a date.
        if not (all(suffixed) or (joined and not any(suffixed))):
            return None
    spoken = []
    for number, separator, dash in zip(numbers, separators, dashed, strict=True):
        spoken.append(ordinal(number) + (" to " if dash else separator))
    return "".join(spoken)


def _is_day_range(match: re.Match[str], *, dated: bool) -> bool:
    """Whether the two numbers after a month (:data:`_MONTH_DAY_RANGE`) are both days: "July
    1-3". ``dated`` says a year follows them, and then they are if they can be. Without one, a
    count or a time may come after the first day ("On May 1 - 3 men came", "July 1-3 p.m."),
    and "July 1 and 2" and "July 1\u20142" may be more than a date, so those are left alone."""
    if not 1 <= int(match["first"]) < int(match["last"]) <= 31:
        return False
    if dated:
        return True
    text, end = match.string, match.end("last")
    if match["join"] in _DASHES:  # joined to both: only a count or a time isn't a day
        return not (
            _next_word(text, end) in _QUANTITY_WORDS
            or _MERIDIEM_AFTER.match(text, end)
            or _COUNTED.match(text, end)
            or (
                (unit := _ABBREVIATED_UNIT_AFTER.match(text, end)) is not None
                and _is_unit(unit, match["last"], match.start("last"))
            )
        )
    join = match["join"].strip()
    return join not in ("\u2014", "and", "or", "&") and (
        _NOTHING_COUNTED.match(text, end) is not None
    )


def _iso_dates(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        y, m, d = (int(g) for g in match.groups())
        if not (1 <= m <= 12 and _valid_day(d)):
            # No date, so plain numbers: in "2020-13-45", "13-45" is no range.
            return ", ".join(spoken_number(group) for group in match.groups())
        return f"{MONTHS[m - 1]} {ordinal(d)}, {year(y)}"

    return _ISO_DATE.sub(replace, text)


def _dates(text: str) -> str:
    def month_range(match: re.Match[str]) -> str:
        # "July 1-3, 1500 men": the number after the days is a count, not their year.
        counted = _next_word(match.string, match.end()) in _QUANTITY_WORDS
        dated = match["year"] is not None and not counted
        if not _is_day_range(match, dated=dated):
            return match.group(0)  # "May 40-50": read as before, by the rules below
        month = MONTHS[_month_number(match["month"]) - 1]
        join = match["join"]
        join = join if any(c.isalnum() or c == "&" for c in join) else " to "
        spoken = f"{month} {ordinal(int(match['first']))}{join}{ordinal(int(match['last']))}"
        if dated:
            return f"{spoken}, {_year_text(match['year'])}"
        return spoken + (match["year_part"] or "")

    def month_first(match: re.Match[str]) -> str:
        day = int(match["day"])
        if not _valid_day(day):
            return match.group(0)
        month = MONTHS[_month_number(match["month"]) - 1]
        spoken = f"{month} {ordinal(day)}"
        return spoken + (f", {_year_text(match['year'])}" if match["year"] else "")

    def month_year(match: re.Match[str]) -> str:
        if _next_word(match.string, match.end()) in _QUANTITY_WORDS:
            return match.group(0)  # "In May, 1500 men marched": a count
        month = MONTHS[_month_number(match["month"]) - 1]
        gap = ", " if "," in match["gap"] else " "
        return f"{month}{gap}{_year_text(match['year'])}"

    def day_first(match: re.Match[str]) -> str:
        day = int(match["day"])
        if not _valid_day(day):
            return match.group(0)
        if match["month"] in _MONTH_ABBREVIATIONS and not match["year"]:
            return match.group(0)  # a short month needs its full stop or a year: "1 Jan 1900"
        kept, days, start = "", match["days"], match.start()
        first = _FIRST_LISTED_DAY.match(days)
        if first and _MONTH_BEFORE.search(match.string, max(0, start - 20), start):
            # "April 2 - 3 May", "May 3 and 4 June": the first day goes with the month before
            # it, which says it, and only the days after it are listed before this month.
            kept, days, start = first.group(0), days[first.end() :], start + first.end()
        listed = _spoken_day_list(days, day, bool(match["suffix"]))
        if listed is None:  # only the last day is part of the date
            kept, listed, start = match["days"], "", match.start("day")
        month = MONTHS[_month_number(match["month"]) - 1]
        spoken = f"{listed}{ordinal(day)} of {month}"
        # "21 May" and "21st of May" are said "the twenty-first of May", but "the 21 May"
        # and "every 4th of July" already have their article.
        if not _has_determiner(match.string, start):
            spoken = "the " + spoken
        if match["year"]:
            return kept + spoken + f", {_year_text(match['year'])}"
        if match["month"].endswith("."):  # "3 Jan. The next day": the full stop ends it too
            return kept + spoken + _sentence_end_period(match.string, match.end())
        return kept + spoken

    def bare_month(match: re.Match[str]) -> str:
        # Only where its full stop also ends the sentence, and it keeps it, so the chunker
        # still ends the sentence there: eSpeak reads "Dec." as "dek", and the chunker takes it
        # for an abbreviation that ends no sentence.
        if not _bare_month_ends_sentence(match):
            return match.group(0)
        return f"{match['lead']}{MONTHS[_month_number(match['month']) - 1]}."

    text = _DAY_FIRST.sub(day_first, text)
    text = _MONTH_DAY_RANGE.sub(month_range, text)
    text = _MONTH_FIRST.sub(month_first, text)
    text = _MONTH_YEAR.sub(month_year, text)
    return _BARE_MONTH.sub(bare_month, text)


# A number after a currency sign is money, and after a minus sign it is below zero, so it is
# never a time: "$8.00 in the morning" is what was earned, "-2.30 in the morning" how cold it
# was. The sign is a minus where the number step reads it as one (_MINUS).
_NOT_MONEY_OR_NEGATIVE = r"(?<![$£€¥])(?<![$£€¥]\s)(?<!(?<![\w)\].,])[-\u2212])"
# "8.45 p.m." is a time too: British books write the minutes after a full stop.
_CLOCK_WITH_MERIDIEM = re.compile(
    rf"(?<![\w:.]){_NOT_MONEY_OR_NEGATIVE}(?P<h>\d{{1,2}})(?:[:.](?P<m>\d{{2}}))?"
    r"\s?(?P<ap>[ap])\.?\s?m\b(?P<dot>\.?)",
    re.I,
)
_CLOCK = re.compile(r"(?<![\w:.])(?P<h>[01]?\d|2[0-3]|24(?=:00)):(?P<m>[0-5]\d)(?![\w:]|\.\d)")
# Without "p.m.", "8.45" is only a time where the words around it say so: "at 8.45", "9.30 in
# the morning". Anywhere else it is a decimal. A range or list of them ("at 8.45 or 9.00",
# "at 5.25 to 5.50 per barrel", "8.45-9.30", "at 8.45, 9.30 and 10.15") is decided as one, by
# the words around the whole of it, so its numbers are all times or all decimals. A whole
# number joins one only as a range's end ("at 5.25 to 6 per barrel").
_NUMBER_END = r"(?!\w|[.,]\d|\s*%)"
_RANGE_JOIN = r"\s*[-\u2013\u2014]\s*|\s+(?:to|till|until)\s+"
_DOTTED_RUN = re.compile(
    rf"(?<![\w:.,]){_NOT_MONEY_OR_NEGATIVE}\d+\.\d+{_NUMBER_END}"
    rf"(?:(?:{_RANGE_JOIN})\d+(?:\.\d+)?{_NUMBER_END}"
    rf"|(?:,?\s+(?:and|or)\s+|,\s*)\d+\.\d+{_NUMBER_END})*"
)
_RUN_NUMBER = re.compile(r"\d+(?:\.(?P<m>\d+))?")
# A dotted time with half a minute or so printed after it: "at 9.30½" (O. Henry). It's a time
# only where a plain "9.30" would be one (_is_dotted_time).
_DOTTED_TIME_AND_FRACTION = re.compile(
    rf"(?<![\w:.,]){_NOT_MONEY_OR_NEGATIVE}(?P<h>\d{{1,2}})\.(?P<m>[0-5]\d)"
    r"(?P<v>[\u00bc-\u00be\u2150-\u215e])(?!\w|[.,]\d)"  # the vulgar fractions
)
_DASH_JOIN = re.compile(r"\s*[-\u2013\u2014]\s*")
_HOUR_AND_MINUTES = re.compile(r"(?:1\d|2[0-3]|[1-9])\.[0-5]\d")
_MERIDIEM_AFTER = re.compile(r"\s?[ap]\.?\s?m\b", re.I)
# The end of a range that starts with a time and "a.m." or "p.m.": "from 8.45 p.m. to 9.30".
_MERIDIEM_RANGE_BEFORE = re.compile(rf"\d\s?[ap]\.?\s?m\b\.?(?:{_RANGE_JOIN})$", re.I)
_AT_BEFORE = re.compile(r"\b[Aa]t\s+(?:(?:about|around|exactly|precisely)\s+)?$")
# Words before "at" that make it about a thing or a price, not a time: "look at 3.14 and you
# see", "sold at 5.25.".
_NOT_A_TIME_AT = frozenset(
    (
        "look looks looked looking glance glances glanced glancing stare stares stared staring "
        "gaze gazes gazed gazing sell sells sold selling buy buys bought buying quoted priced "
        "valued assessed taxed"
    ).split()
)
_CLOCK_WORDS_AFTER = re.compile(
    r"\s*(?:(?P<oclock>o['\u2019]clock)|in\s+the\s+(?:morning|afternoon|evening)|at\s+night)\b"
)
# After "at 8.45", the words that can follow a time: "at 8.45 he left", "at 8.45 the train
# left", "at 8.45 sharp", "at 9.30 next morning". Any other word is more likely what an amount
# counts ("at 4.20 metres", "at 1.25 apiece", "at 2.30 degrees", "at 3.50 per cent"), and then
# it is a decimal. Function words are a closed class, so this list is short and stays short;
# a list of units and nouns never would.
_AFTER_A_TIME = frozenset(
    (
        "a an the i he she it they we you his her its our their my your this that these those "
        "there here then but and or nor so yet if when while as where whereupon after before "
        "once since until till though although because now soon later perhaps on in at by "
        "from with for to of into upon over past precisely sharp exactly punctually promptly "
        "tomorrow today tonight yesterday next every last"
    ).split()
)
# "at 1.50 a yard" is a price: "a" or "an" before one of these.
_RATE_NOUNS = frozenset(
    (
        "yard pound bushel head dozen piece share ton barrel gallon quart pint ounce foot mile "
        "acre hundred thousand box pair copy week month year day hour"
    ).split()
)
_TWO_WORDS_AFTER = re.compile(r"\s*([^\W\d_]+)(?:\s+([^\W\d_]+))?")
_DIGIT_AFTER = re.compile(r"\s*\d")
# Letters said as their names. eSpeak reads "ay" as "eye", so A is "eh", which it reads as the
# letter's name (measured with Tomecast's eSpeak NG 1.52; tests/test_espeak_marks.py).
_AM, _PM = "eh em", "pee em"


def _minutes(minute: int) -> str:
    return f"oh {_ONES[minute]}" if minute < 10 else cardinal(minute)


def _could_be_a_time(number: str) -> bool:
    """True for "8.45" and "14.30" (an hour and its minutes), and for "9" (an hour)."""
    if "." in number:
        return _HOUR_AND_MINUTES.fullmatch(number) is not None
    return 1 <= int(number) <= 24


def _is_dotted_time(text: str, start: int, end: int) -> bool:
    """True if the dotted number, or range or list of them, from ``start`` to ``end`` is a
    clock time: "at 8.45", "8.45 o'clock", "9.30 in the morning", "at 8.45 or 9.00."."""
    if _CLOCK_WORDS_AFTER.match(text, end) or _MERIDIEM_AFTER.match(text, end):
        return True  # "9.30 in the morning", and "8.45 to 9.30 p.m."
    if _MERIDIEM_RANGE_BEFORE.search(text, max(0, start - 30), start):
        return True  # "8.45 p.m. to 9.30", which is read as one range
    at = _AT_BEFORE.search(text, max(0, start - 30), start)
    if at is None or _word_before(text, at.start()) in _NOT_A_TIME_AT:
        return False
    unit = _ABBREVIATED_UNIT_AFTER.match(text, end)
    if unit and _is_unit(unit, text[start:end], start):
        return False
    words = _TWO_WORDS_AFTER.match(text, end)
    if words is None:
        # Punctuation or the end ("They met at 8.45.", "at about 9.15, he"), or a number,
        # as in a list of amounts.
        return not _DIGIT_AFTER.match(text, end)
    if words[1][0].isupper():
        return True  # "at 8.45 Fogg left"
    first = words[1].lower()
    if first in {"a", "an"}:
        return (words[2] or "").lower() not in _RATE_NOUNS
    return first in _AFTER_A_TIME


_A_DIGIT = re.compile(r"\d")


def _times(text: str) -> str:
    if _A_DIGIT.search(text) is None:
        return text  # most paragraphs have no number, and every time has one

    def with_meridiem(match: re.Match[str]) -> str:
        hour = int(match["h"])
        minute = int(match["m"]) if match["m"] else 0
        if not (1 <= hour <= 12 and minute < 60):
            return match.group(0)
        spoken = cardinal(hour)
        if minute:
            spoken += " " + _minutes(minute)
        spoken += " " + (_AM if match["ap"].lower() == "a" else _PM)
        ending = _sentence_end_period(match.string, match.end()) if match["dot"] else ""
        return _before_a_word(match, spoken + ending)

    def clock(hour: int, minute: int) -> str:
        if minute == 0:
            return f"{cardinal(hour)} o'clock" if hour <= 12 else f"{cardinal(hour)} hundred"
        return f"{cardinal(hour)} {_minutes(minute)}"

    def plain(match: re.Match[str]) -> str:
        return clock(int(match["h"]), int(match["m"]))

    def dotted(match: re.Match[str]) -> str:
        run, text, end = match.group(0), match.string, match.end()
        numbers = list(_RUN_NUMBER.finditer(run))
        if not all(_could_be_a_time(number.group(0)) for number in numbers):
            return run
        if not _is_dotted_time(text, match.start(), end):
            return run
        oclock = _CLOCK_WORDS_AFTER.match(text, end)
        meridiem = _MERIDIEM_AFTER.match(text, end) is not None
        spoken, last = [], 0
        for number in numbers:
            join = run[last : number.start()]
            spoken.append(" to " if _DASH_JOIN.fullmatch(join) else join)  # "8.45-9.30"
            last = number.end()
            written = number.group(0)
            if number["m"] is None or (last == len(run) and meridiem):
                # An hour is said by the number step; "9.30 p.m." by the step above, below.
                spoken.append(written)
                continue
            hour, minute = (int(part) for part in written.split("."))
            if last == len(run) and oclock and oclock["oclock"] and minute == 0:
                spoken.append(cardinal(hour))  # "8.00 o'clock": no second "o'clock"
            else:
                spoken.append(clock(hour, minute))
        return "".join(spoken)

    def with_fraction(match: re.Match[str]) -> str:
        hour, minute = int(match["h"]), int(match["m"])
        if not _could_be_a_time(f"{hour}.{match['m']}"):
            return match.group(0)
        if not _is_dotted_time(match.string, match.start(), match.end()):
            return match.group(0)
        return f"{clock(hour, minute)} and {_and_a_fraction(*_vulgar_value(match['v']))}"

    text = _DOTTED_TIME_AND_FRACTION.sub(with_fraction, text)
    # Dotted times first, so that "8.45 to 9.30 p.m." is read as one range; the "9.30 p.m."
    # at its end is then left for the step after.
    text = _DOTTED_RUN.sub(dotted, text)
    return _CLOCK.sub(plain, _CLOCK_WITH_MERIDIEM.sub(with_meridiem, text))


# --- Money and percentages ------------------------------------------------------------------

# symbol: (one, many, one cent, many cents); the last two are None where there are no cents
_CURRENCIES = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
    "€": ("euro", "euros", "cent", "cents"),
    "¥": ("yen", "yen", None, None),
}
# The vulgar fractions: ¼ ½ ¾, and the Number Forms block (⅐ to ⅞).
_VULGAR_CHARS = "\u00bc-\u00be\u2150-\u215e"
# The scales newspapers glue to an amount: "$5m", "$10k", "£2bn", "$1.5tn", and finance's
# "$5mm" (a million). A single letter can also come after a space: "$5 m".
_SCALE_LETTERS = {
    "k": "thousand", "m": "million", "mn": "million", "mm": "million", "b": "billion",
    "bn": "billion", "tn": "trillion",
}  # fmt: skip
_SCALE_VALUES = {"hundred": 100, "thousand": 10**3, "million": 10**6, "billion": 10**9,
                 "trillion": 10**12}  # fmt: skip


def _amount(name: str) -> str:
    """The pattern for an amount after a currency sign, with its groups named ``name_...``:
    "5", "1,250.50", ".50" (no whole part), "1½", and a scale ("3.5 million", "5m", "2bn",
    "5mm", "5 m")."""
    return (
        rf"(?=\.?\d)(?P<{name}_whole>{_NUMBER})?"
        rf"(?:\.(?P<{name}_frac>\d+)|\s?(?P<{name}_vulgar>[{_VULGAR_CHARS}]))?"
        rf"(?:\s?(?P<{name}_scale>(?i:{'|'.join(_SCALE_VALUES)}))\b"
        rf"|\s?(?P<{name}_short>mn|bn|Bn|BN|tn|mm|MM)(?!\w)|(?P<{name}_letter>[kKmMbB])(?!\w)"
        # Not a capital that is an initial: "$5 M. Poirot".
        rf"|\s(?P<{name}_spaced>[km]|[KM](?!\.\s+[A-Z]))(?![\w'\u2019&-]|\.\w))?"
    )


# One amount, or a range of two: "$5", "$3.5M", "$5-10", "$5-$10", "£2-3bn".
_CURRENCY = re.compile(
    rf"(?<![\w$£€¥])(?P<sym>[$£€¥])\s?(?P<a>{_amount('a')})"
    rf"(?:(?P<dash>\s?[-\u2013]\s?(?:(?P=sym)\s?)?)(?P<b>{_amount('b')})(?![\w-]|[.,]\d|\s?%))?"
)
_PERCENT = re.compile(
    rf"(?<![\w.,/])(?:(?P<whole>{_NUMBER})(?:\.(?P<frac>\d+))?|\.(?P<lead>\d+))\s?%"
)


def _vulgar_value(character: str) -> tuple[int, int]:
    """``"½"`` -> ``(1, 2)``, ``"⅜"`` -> ``(3, 8)``."""
    value = Fraction(unicodedata.numeric(character)).limit_denominator(16)
    return value.numerator, value.denominator


def _and_a_fraction(numerator: int, denominator: int) -> str:
    """The fraction after a whole number and "and": "a half", "a quarter", "three eighths"."""
    return {(1, 2): "a half", (1, 4): "a quarter"}.get(
        (numerator, denominator), _fraction_words(numerator, denominator)
    )


def _point(digits: str) -> str:
    """``"50"`` (written ".50") -> ``"point five zero"``."""
    return "point " + digit_words(digits)


class _Amount(NamedTuple):
    """One amount of money as written, its scale said in full ("m" is "million")."""

    whole: str | None
    fraction: str | None
    vulgar: str | None
    scale: str | None

    @classmethod
    def found(cls, match: re.Match[str], name: str) -> _Amount | None:
        if match[name] is None:
            return None
        scale = match[f"{name}_scale"]
        short = match[f"{name}_short"] or match[f"{name}_letter"] or match[f"{name}_spaced"]
        if short:
            scale = _SCALE_LETTERS[short.lower()]
        return cls(
            match[f"{name}_whole"],
            match[f"{name}_frac"],
            match[f"{name}_vulgar"],
            scale.lower() if scale else None,
        )

    @property
    def digits(self) -> str:
        return (self.whole or "0").replace(",", "")

    def number(self) -> str:
        """The amount without its unit: "three point five", "one and a half"."""
        if self.vulgar:
            fraction = _and_a_fraction(*_vulgar_value(self.vulgar))
            return f"{spoken_number(self.digits)} and {fraction}"
        if self.whole is None:
            return _point(self.fraction or "")
        return spoken_number(self.whole, self.fraction)

    def value(self, scale: str | None) -> Fraction:
        value = Fraction(int(self.digits))
        if self.fraction:
            value += Fraction(int(self.fraction), 10 ** len(self.fraction))
        if self.vulgar:
            value += Fraction(*_vulgar_value(self.vulgar))
        return value * _SCALE_VALUES.get(self.scale or scale or "", 1)

    def has_cents(self, symbol: str) -> bool:
        """True if it is said in units and cents: "$5.50", "$.50"."""
        return (
            self.fraction is not None
            and len(self.fraction) <= 2
            and not self.scale
            and _CURRENCIES[symbol][2] is not None
            and len(self.digits) < 15
        )

    def said(self, symbol: str, describes: bool = False) -> str:
        """The amount with its unit. ``describes``: it describes the next word, so it takes
        the singular ("a five million dollar deal", "an eight-dollar flat")."""
        one, many, cent_one, cent_many = _CURRENCIES[symbol]
        if self.has_cents(symbol):
            cents, units = int((self.fraction or "").ljust(2, "0")), int(self.digits)
            parts = []
            if units or not cents:
                parts.append(f"{cardinal(units)} {one if units == 1 else many}")
            if cents:
                parts.append(f"{cardinal(cents)} {cent_one if cents == 1 else cent_many}")
            return " and ".join(parts)
        if describes and self.whole and not (self.fraction or self.vulgar or self.scale):
            return f"{spoken_number(self.whole)}-{one}"
        scale = f" {self.scale}" if self.scale else ""
        is_one = self.digits == "1" and not (self.fraction or self.vulgar or self.scale)
        return f"{self.number()}{scale} {one if is_one or describes else many}"


# "an $8 flat" is "an eight-dollar flat": after a/an, a whole amount describing the next
# word takes the singular, hyphenated form. These next words mean it's a plain amount instead.
_NOT_A_NOUN = frozenset(
    "a an the and or but per each for to of in on at by from with than so if as is was were "
    "be been are this that it".split()
)
_ARTICLE_BEFORE = re.compile(r"\b(?:a|an)\s+$", re.IGNORECASE)


def _describes_next_word(text: str, match: re.Match[str]) -> bool:
    # Only a little way back, so a paragraph of prices takes time in proportion to its length.
    if not _ARTICLE_BEFORE.search(text, max(0, match.start() - 20), match.start()):
        return False
    after = _WORD_AFTER.match(text, match.end())
    return after is not None and after.group(1).lower() not in _NOT_A_NOUN


def _money_range(symbol: str, first: _Amount, second: _Amount, describes: bool) -> str | None:
    """A range of money: ``"$5-10"`` -> "five to ten dollars", ``"$5m-$10m"`` -> "five to ten
    million dollars". ``None`` if the second amount isn't bigger, so it isn't a range
    ("$10-5")."""
    if first.value(second.scale) >= second.value(None):
        return None
    if first.has_cents(symbol) or second.has_cents(symbol):
        return f"{first.said(symbol)} to {second.said(symbol)}"
    one, many = _CURRENCIES[symbol][:2]
    differs = first.scale and first.scale != second.scale
    lead = first.number() + (f" {first.scale}" if differs else "")
    tail = second.number() + (f" {second.scale}" if second.scale else "")
    return f"{lead} to {tail} {one if describes else many}"


def _currency(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        symbol = match["sym"]
        first, second = _Amount.found(match, "a"), _Amount.found(match, "b")
        assert first is not None  # the pattern always has a first amount
        describes = _describes_next_word(text, match)
        spoken = None
        if second is not None:
            spoken = _money_range(symbol, first, second, describes)
            if spoken is None:  # "$10-$5": two amounts, not a range
                spoken = first.said(symbol) + match["dash"].replace(symbol, "")
                spoken += second.said(symbol) if symbol in match["dash"] else match["b"]
        if spoken is None:
            spoken = first.said(symbol, describes)
        # "$5apiece" is "five dollars apiece", not "five dollarsapiece".
        following = match.string[match.end() : match.end() + 1]
        return spoken + " " if following.isalpha() else spoken

    return _CURRENCY.sub(replace, text)


def _percentages(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        lead = match["lead"]
        number = _point(lead) if lead else spoken_number(match["whole"], match["frac"])
        return _before_a_word(match, f"{number} percent")

    return _PERCENT.sub(replace, text)


# --- Pre-decimal British money ----------------------------------------------------------------

# Twelve pence to the shilling and twenty shillings to the pound: "£3 10s. 6d." is "three
# pounds ten shillings and sixpence". "s" and "d" are only read as money where the text says so:
# after a £ or each other, with a fraction ("1½d."), or with a money signal (_money_signal).

# Pence: "6", "1½", "7 1/3" or "½".
_PENCE = rf"\d{{1,3}}(?:\s?[{_VULGAR_CHARS}]|\s\d{{1,2}}/\d{{1,2}})?|[{_VULGAR_CHARS}]"
_PENCE_PARTS = re.compile(rf"(?P<w>\d+)?\s?(?:(?P<v>[{_VULGAR_CHARS}])|(?P<n>\d+)/(?P<d>\d+))?")
# Not part of a bigger number ("1,000s", "1.5d"), a word ("B-52s"), or a price in another
# currency.
_NOT_IN_A_NUMBER = r"(?<![\w$£€¥./'\u2019-])(?<!\d,)"
# "£3 10s. 6d.", "£3. 10s.", "£ 2:10s.", "3l. 10s. 6d.", "10s. 6d.", "6s:3d.", "1s, 6d.", "20s".
_SHILLINGS = re.compile(
    rf"{_NOT_IN_A_NUMBER}"
    rf"(?:£\s?(?P<pounds>{_NUMBER})(?:\s*[,:]\s*|\.?\s+)|(?P<l>{_NUMBER})\s?l\.\s*)?"
    rf"(?P<shillings>\d{{1,3}})s\b(?P<s_dot>\.?)"
    rf"(?:\s?[,:]?\s?(?P<pence>{_PENCE})d\b(?P<d_dot>\.?))?"
)
# Pounds, shillings and pence with colons: "£ 3:17:10½", "£ 1:18:3½d.", "£5,375,027:17 10d.".
_POUNDS_COLONS = re.compile(
    rf"(?<![\w$£€¥])£\s?(?P<pounds>{_NUMBER})\s?:\s?(?P<shillings>\d{{1,2}})(?!\d)"
    rf"(?:\s?:\s?(?P<pence>{_PENCE})(?:d\b(?P<d_dot>\.?)|(?![\w/]))"
    rf"|\s(?P<spaced_pence>{_PENCE})d\b(?P<spaced_dot>\.?))?"
)
_PENCE_ALONE = re.compile(rf"{_NOT_IN_A_NUMBER}(?P<pence>{_PENCE})d\b(?P<d_dot>\.?)")
# "2/6" is two shillings and sixpence, said "two and six"; "2/-" is two shillings.
_SLASHED_MONEY = re.compile(r"(?<![\w./£$-])(?P<s>\d{1,2})/(?P<d>\d{1,2}|-)(?![\w/]|\.\d)")
# Words right before a price: "cost 2s.", "Average cost, 1s. 3d.", "worth 9d".
# "at" and "for" aren't among them: "at 7/2" is odds and "for 30s" is often seconds, and nor
# is "spent": "She spent 30s on it" is seconds too.
_PRICE_WORDS = frozenset(
    (
        "cost costs costing price priced prices paid pay pays paying worth earn earns earned "
        "earning fetch fetches fetched sold sell sells charge charges charged owe owes owed "
        "lent wages wage salary rent fee fees fare fine fined bounty duty tax value valued bill "
        "sum sums toll penalty"
    ).split()
)
# Words anywhere earlier in the sentence that make an amount with its full stop a price:
# "Average cost for this quantity, 2s.", "The bill was 30s.". Only words that are nearly always
# about money, in small letters ("Bill ran it in 30s." is a name): "worth noting", "heart
# rate", "in charge", "its value", "sold out" and "a fine day" are about something else.
_SENTENCE_PRICE_WORDS = frozenset(
    (
        "cost costs costing price priced prices paid earn earns earned earning wages salary "
        "fee fees fare bounty bill sum"
    ).split()
)
# "at the rate of 12s.", "a rate of 5s. a week", but not "a heart rate of 50s.".
_RATE_OF_BEFORE = re.compile(r"\b(?:at|the|a)\s+rate\s+of\s+$", re.IGNORECASE)
# A full stop, question or exclamation mark that ends a sentence: a capital comes next.
_SENTENCE_BREAK = re.compile(r"[.!?][\"')\]\u201d\u2019]*\s+(?=[\"'(\[\u201c\u2018]*[A-Z])")
# What a price is given per, right after it: "20s a week", "5s. a-week", "at 4s. the
# bushel", "2s. in the pound", "28s. for the quarter", "6d. each".
_RATE_UNITS = (
    "week day year month quarter hour night head piece pound lb yard ton load bushel peck "
    "gallon quart pint dozen hundred hundredweight cwt score acre mile man ounce oz"
).split()
# In small letters: in "The data are 1d. Each row is a sample." the sentence has ended.
_RATE_AFTER = re.compile(
    r"\s+(?:per|each|apiece|a-piece"
    rf"|(?:(?:in|for|by)\s+)?(?:a|an|the|every)[\s-]+(?:{'|'.join(_RATE_UNITS)}))\b"
)
# A pound amount joined to this one: "£1 and 10/6", "£50, 30s.". (£ alone isn't enough:
# "He paid £5 and we met on 10/6.")
_POUNDS_BEFORE = re.compile(rf"£\s?(?:{_NUMBER})(?:\s*,\s*|\.?\s+)(?:(?:and|or|plus)\s+)?$")
# Words that make "20s" a decade or an age: "the 20s", "her early 30s", "his mid-40s".
_DECADE_WORDS = frozenset(
    "the his her their my your our its whose early mid late roaring low high upper lower".split()
)
# Words that count the "6s" after them, so they are sixes: "He rolled two 6s."
_COUNT_WORDS = frozenset(
    "two three four five six seven eight nine ten eleven twelve twenty hundred dozen several "
    "few many both pair".split()
)
# Words that often come after a price: "paid 3d for it", "3d a pound", "cost 3d more".
_PRICE_FOLLOWERS = frozenset(
    "for to and or a an the each per apiece more less than in on at of was were is are only too "
    "extra".split()
)
# Words before "10/6" that make it a date, not ten and six: "we met on 10/6".
_DATE_WORDS = frozenset("on since until till dated date".split())
# A decade listed before this one: "the 50s and 60s", "the 1920s, 30s".
_LISTED_DECADE = re.compile(
    r"(?P<item>(?:1\d|20)?\d0s|['\u2019]\d0s|\d0['\u2019]s)"
    r"(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or|to|through|&)\s+|\s?[-\u2013]\s?)$"
)
# Words that make an old ordinal ("the 3d of May", "June 22d") rather than pence.
_ORDINAL_DETERMINERS = frozenset("the this that his her its their our my your".split())
# "He came 2d", "She finished 3d."
_PLACING_VERBS = frozenset("came come comes finished finish finishes placed ranked stood".split())
# Words "2d" and "3d" are always the ordinal of, as nothing three-dimensional is one: "the 2d
# corps", "the 3d infantry", "2d edition", "the 3d inst.".
_ORDINAL_NOUNS = frozenset(
    (
        "corps division divisions brigade brigades regiment regiments battalion battalions "
        "infantry cavalry artillery dragoons army armies company companies squadron battery "
        "batteries district ward precinct lieutenant lieut sergeant edition ed session congress "
        "inst ult instant ultimo prox proximo day days time year week month century generation "
        "son daughter wife husband grade floor story storey reading birthday anniversary"
    ).split()
)
# Words "the 2d" and "the 3d" are the ordinal of, but "a 3d part" is three-dimensional: "the 2d
# part", "the 3d chapter".
_ORDINAL_NOUNS_AFTER_THE = _ORDINAL_NOUNS | frozenset(
    "part book chapter verse volume vol place class degree person".split()
)
# Words after "the 2d" that show it stands alone, as a date usually does: "On the 2d the
# expedition started", "the 2d he renewed his attack", "the 3d and fourth regiments".
_WORDS_AFTER_A_DATE = frozenset(
    (
        "the a an he she it they we i you his her its their our and or but nor of in at on to "
        "by with from for was were is had has have will would did when where which who that "
        "this there then about after before until till since as not so"
    ).split()
)
# Ordinals listed together: "the 2d and 3d Corps", "June 2d, 3d and 4th".
_ORDINAL_LINK = r"(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or|to|&)\s+|\s?[-\u2013]\s?)"
_LISTED_ORDINAL = r"(?<!\d)\d{1,3}(?:st|nd|rd|th|d)"
_ORDINAL_LISTED_BEFORE = re.compile(rf"{_LISTED_ORDINAL}{_ORDINAL_LINK}$")
_ORDINAL_LISTED_AFTER = re.compile(rf"{_ORDINAL_LINK}{_LISTED_ORDINAL}\b")
# What follows "the 3d" when it is "the third": the end of a clause ("on the 3d."), "of", a
# capitalised word ("the 2d Regiment") or one of the words above.
_AFTER_OLD_ORDINAL = re.compile(r"(?P<end>\s*(?:[.,;:!?()\]\u201d]|--|$))|\s+(?P<word>[^\W\d_]+)")
# Words a number labels, besides "Chapter", "Section" and the other keywords for Roman
# numerals: "No. 3d" and "Section 2d" are labels, not "the third" or threepence.
_LABEL_WORDS = frozenset(
    (
        "no nos number page pages p pp paragraph para art item clause line note exercise "
        "question problem room box row seat platform gate route"
    ).split()
)
# "a 3d model" is three-dimensional, not "a third model", and so is "the 3d Model".
_DIMENSION_WORDS = frozenset(
    (
        "model models modelling modeling printer printers printing printed print prints "
        "graphics glasses movie movies film films animation animations game games array arrays "
        "image images scan scans scanner scanners rendering renderings render effect effects "
        "space plane shape shapes view views grid grids vector vectors world worlds art artwork"
    ).split()
)
# Things sold for a few pence, which "a 3d." is the price of: "a 3d. stamp", "a 6d. loaf". Only
# with the full stop and after "a" or "an": "a 4d. hypercube" stays four-dimensional.
_PENNY_GOODS = frozenset(
    (
        "stamp stamps loaf loaves bun buns cake cakes pie pies tart tarts piece pieces bit bits "
        "coin coins tin tins packet packets bottle bottles bag bags cup cups pint pints ticket "
        "tickets fare ride rides cigar cigars paper papers newspaper newspapers magazine novel "
        "novels dinner dinners meal meals telegram telegrams"
    ).split()
)
# A full stop with a word right after it, whose first letter says whether a sentence ends there.
_STOP_BEFORE_WORD = re.compile(r"\.\s+(?P<word>[^\W\d_]+)")
# "Dec. 3d." and "the 3d." are dates; the full stop of a month's abbreviation is allowed.
_WORD_RIGHT_BEFORE = re.compile(r"\b([^\W\d_]+\.?)\s+$")
# What a number before them counts, so "21/2 hours" isn't "twenty-one and two" (shillings), and
# nor is "from 11/2 to 2 hours".
_MEASURES = _QUANTITY_WORDS | frozenset(
    (
        "hour minute day week weeks month months mile foot inch inches yard yards lb lbs oz "
        "ounce ounces pint pints quart quarts gallon gallons bushel bushels peck pecks cwt "
        "dozen"
    ).split()
)
# The other end of a range after "11/2", up to what it counts: " to 2 hours", "-2 hours".
_RANGE_END = re.compile(
    r"(?:\s?[-\u2013]\s?|\s+(?:to|or|and)\s+)"
    rf"(?:\d+(?:[.,/]\d+)*(?:\s?[{_VULGAR_CHARS}])?|[{_VULGAR_CHARS}])"
)
_PENCE_FRACTIONS = {(1, 2): "a halfpenny", (1, 4): "a farthing", (3, 4): "three farthings"}


def _pence_words(written: str) -> str | None:
    """``"6"`` -> "sixpence", ``"1½"`` -> "one and a half pence", ``"½"`` -> "a halfpenny".
    "" for no pence; ``None`` if it isn't an amount of pence ("6 9/0")."""
    parts = _PENCE_PARTS.fullmatch(written)
    if parts is None:
        return None
    whole = int(parts["w"]) if parts["w"] else 0
    fraction = None
    if parts["v"]:
        fraction = _vulgar_value(parts["v"])
    elif parts["n"]:
        fraction = (int(parts["n"]), int(parts["d"]))
        if not 0 < fraction[0] < fraction[1]:
            return None
    if fraction is None:
        if whole == 0:
            return ""
        if whole == 1:
            return "one penny"
        # "sixpence" and "elevenpence" are one word; eSpeak says "twelvepence" oddly.
        return f"{cardinal(whole)}pence" if whole < 12 else f"{cardinal(whole)} pence"
    if whole == 0:
        return _PENCE_FRACTIONS.get(fraction) or f"{_fraction_words(*fraction)} of a penny"
    return f"{cardinal(whole)} and {_and_a_fraction(*fraction)} pence"


def _old_money_words(pounds: str | None, shillings: str | None, pence: str | None) -> str | None:
    """``("3", "10", "6")`` -> "three pounds ten shillings and sixpence". ``None`` if the pence
    aren't an amount."""
    parts = []
    if pounds is not None and int(pounds.replace(",", "")):
        parts.append(f"{spoken_number(pounds)} {'pound' if pounds == '1' else 'pounds'}")
    if shillings is not None and int(shillings):
        parts.append(f"{cardinal(int(shillings))} shilling{'' if shillings == '1' else 's'}")
    said_pence = _pence_words(pence) if pence is not None else ""
    if said_pence is None:
        return None
    if said_pence:
        return f"{' '.join(parts)} and {said_pence}" if parts else said_pence
    if parts:
        return " ".join(parts)
    return "zero pounds" if pounds is not None else "zero shillings"  # "£0 0s. 0d."


def _is_decade(text: str, start: int) -> bool:
    """True if the "20s" at ``start`` is a decade or an age: "the 20s", "her early 30s",
    "the 50s and 60s". It looks back through at most six listed before it, so a long run of
    them costs the same at every one, and a longer list than that is of decades or ages
    ("in their 10s, 20s, 30s, 40s, 50s, 60s and 70s")."""
    for _ in range(6):
        listed = _LISTED_DECADE.search(text, max(0, start - 20), start)
        if listed is None:
            return _word_before(text, start).lower() in _DECADE_WORDS
        item = listed["item"]
        if not item[0].isdigit() or not item[-2].isdigit() or len(item) == 5:
            return True  # "the '50s and 60s", "the 1950s and 60s"
        start = listed.start()
    return True


def _is_label(word: str) -> bool:
    """True for a word a number labels: "Section 2d", "No. 3d", "Article 2d"."""
    word = word.lower()
    if word in _LABEL_WORDS:
        return True
    return re.fullmatch(_CARDINAL_KEYWORDS, word, re.IGNORECASE) is not None


def _word_after_stop(text: str, end: int) -> str | None:
    """The word after the full stop at ``end`` if it starts with a small letter, so the stop is
    an abbreviation's and no sentence ends there: "he" in "On the 3d. he left", "stamp" in "a
    3d. stamp". ``None`` before a capital, a number or the end of the paragraph ("It cost 3d.
    He left.")."""
    after = _STOP_BEFORE_WORD.match(text, end)
    if after is None or not after["word"][0].islower():
        return None
    return after["word"]


def _is_old_ordinal_number(number: int) -> bool:
    """True if ``number`` was written "2d", "3d", "22d" in old American books (not 12 or 13)."""
    return number % 10 in (2, 3) and number % 100 not in (12, 13)


def _old_ordinal_lead(text: str, start: int) -> str | None:
    """What comes right before "3d" that can make it an old ordinal: ``"month"`` ("Dec.
    3d"), ``"placing"`` ("He came 2d"), ``"determiner"`` ("on the 3d.") or ``"sentence"``,
    the start of one, as in a numbered list ("1st. Against the Moors. 2d. Against...").
    ``None`` for anything else ("Average cost, 1d. each; 2d.", "in 3d.")."""
    right_before = _WORD_RIGHT_BEFORE.search(text, max(0, start - 40), start)
    word = right_before.group(1).rstrip(".") if right_before else ""
    if word in MONTHS or word in _MONTH_ABBREVIATIONS:
        return "month"  # before the sentence check: "Aug. 3d" isn't a sentence's start
    if _SENTENCE_START_BEFORE.search(text, max(0, start - 40), start):
        return "sentence"
    if word.lower() in _PLACING_VERBS:
        return "placing"
    if word.lower() in _ORDINAL_DETERMINERS:
        return "determiner"
    return None


def _ordinal_list(text: str, start: int, end: int) -> tuple[int, int]:
    """Where the list of ordinals with the one at ``start``-``end`` in it begins and ends:
    all of "2d and 3d" in "the 2d and 3d Corps". At most six on each side, so a long run of
    them costs the same at every one."""
    for _ in range(6):
        listed = _ORDINAL_LISTED_BEFORE.search(text, max(0, start - 20), start)
        if listed is None:
            break
        start = listed.start()
    for _ in range(6):
        listed = _ORDINAL_LISTED_AFTER.match(text, end)
        if listed is None:
            break
        end = listed.end()
    return start, end


def _says_old_ordinal(text: str, start: int, end: int) -> bool:
    """True if the "2d" or "3d" at ``start``-``end`` is "second" or "third", not two- or
    three-dimensional. That needs a sign it is an ordinal:

    - a month or a placing before it ("June 2d", "Aug. 3d", "He came 2d"), or a numbered list
      ("1st. Against the Moors. 2d. Against...");
    - a capitalised word after it ("the 2d Regiment", "2d Pennsylvania Reserves", "of 3d
      July"), or a word nothing three-dimensional is ("the 2d corps", "2d edition");
    - *the* (or *his*...) before it and, after it, the end of a clause ("on the 3d."), a word
      like *part* ("the 2d part"), or a word that shows it stands alone, as a date does ("the
      3d of May", "On the 2d the expedition started").

    A list is read together ("the 2d and 3d Corps"). Anything else stays as written: "a 2d
    plot", "in 3d.", "the 3d world", "Both 2d and 3d games"."""
    head, tail = _ordinal_list(text, start, end)
    lead = _old_ordinal_lead(text, head)
    if lead in ("month", "placing"):
        return True
    if lead == "sentence" and head == start and tail == end and text.startswith(".", end):
        return True
    after = _AFTER_OLD_ORDINAL.match(text, tail)
    if after is None:
        return False
    word = after["word"]
    if word is None:  # the end of a clause
        return lead == "determiner"
    if word[0].isupper():
        # Not "the 3d Model" or "a 3d Blender model".
        return not {word.lower(), _next_word(text, after.end())} & _DIMENSION_WORDS
    if word in _ORDINAL_NOUNS:
        return True
    if lead == "sentence":
        return word in _ORDINAL_NOUNS_AFTER_THE  # "Hebraica. 3d part"
    if lead == "determiner":
        return word in _ORDINAL_NOUNS_AFTER_THE or word in _WORDS_AFTER_A_DATE
    return False


def _is_price(text: str, match: re.Match[str]) -> bool:
    """True if a word right next to ``match`` says it is a price: "cost 2s", "20s a week", "at
    4s. the bushel"."""
    if _word_before(text, match.start()).lower() in _PRICE_WORDS:
        return True
    return _RATE_AFTER.match(text, match.end()) is not None


def _price_in_sentence(text: str, start: int) -> bool:
    """True if a price word comes earlier in the sentence, not far back: "Average cost for
    this quantity, 2s.", "It cost him 3d.", "The bill was 30s.", or a rate right before it:
    "at the rate of 12s."."""
    if _RATE_OF_BEFORE.search(text, max(0, start - 20), start):
        return True
    window = max(0, start - 100)
    sentence_start = window == 0
    for found in _SENTENCE_BREAK.finditer(text, window, start):
        window, sentence_start = found.end(), True
    words = re.findall(r"[^\W\d_]+", text[window:start])
    if sentence_start and words and words[0] != "Bill":  # "Wages were 20s a week."
        words[0] = words[0].lower()
    return any(word in _SENTENCE_PRICE_WORDS for word in words)


def _money_signal(text: str, match: re.Match[str], dotted: bool, old_money: bool) -> bool:
    """True if something says the shillings or pence at ``match`` are money:

    - a price word right before them ("cost 5s", "worth 9d");
    - with their full stop, any one of: a rate after them ("at 4s. the bushel", "6d. each"),
      a price word earlier in the sentence ("The bill was 30s."), a pound amount joined to
      them ("£50 and 30s."), or other old money in the paragraph (``old_money``);
    - without it, a rate after them and one of the others ("Wages were 20s a week"). A rate
      alone isn't enough: "He rolled 6s each time", "Highs hit 70s each day"."""
    start = match.start()
    if _word_before(text, start).lower() in _PRICE_WORDS:
        return True
    rate = _RATE_AFTER.match(text, match.end()) is not None
    if dotted and rate:
        return True
    if not (dotted or rate):
        return False
    return old_money or _after_pounds(text, start) or _price_in_sentence(text, start)


def _after_pounds(text: str, start: int) -> bool:
    """True if a pound amount is joined to the money at ``start``: "£1 and 10/6"."""
    return _POUNDS_BEFORE.search(text, max(0, start - 40), start) is not None


def _has_old_money(text: str) -> bool:
    """True if ``text`` has money only old British books write: pounds with shillings or pence
    ("£3 10s.", "£ 3:17:10"), shillings with pence ("1s. 3d."), "3l. 10s.", "2/-", pence with
    a fraction ("1½d.", "½d.") or pence with a money signal of their own ("cost 6d."). A £ on
    its own isn't, as modern books use it too, and nor is "4d." on its own: "Spacetime is 4d."
    is four-dimensional."""
    if _POUNDS_COLONS.search(text):
        return True
    for match in _SHILLINGS.finditer(text):
        if (match["pounds"] or match["l"] or match["pence"]) and _is_shillings(match, False):
            return True
    if any(match["d"] == "-" for match in _SLASHED_MONEY.finditer(text)):
        return True
    return any(_is_pence(match, False) for match in _PENCE_ALONE.finditer(text))


def _is_shillings(match: re.Match[str], old_money: bool) -> bool:
    """True if a :data:`_SHILLINGS` match is money. With pounds it always is, and with pence
    ("10s 6d") unless it is a decade and neither has a full stop ("the 90s 3d movies").

    "30s" on its own needs a money signal (:func:`_money_signal`): "cost 5s", "He earned 20s a
    week", "The bill was 30s.", "1s. 3d. or 30s.". It isn't "0s", three digits ("747s."), a
    decade ("the 20s"), or after a word that counts it ("two 6s."). Without a sign it is a
    plural, as before: "1s and 0s.", "Temperatures reached 90s.", "Hold it for 30s."."""
    text, start = match.string, match.start()
    number = int(match["shillings"])
    if match["pounds"] or match["l"]:
        return True
    is_decade = number % 10 == 0 and number < 100 and _is_decade(text, start)
    if match["pence"] is not None:
        return bool(match["s_dot"] or match["d_dot"]) or not is_decade
    if not 0 < number < 100 or is_decade:
        return False
    if _word_before(text, start).lower() in _COUNT_WORDS:
        return False
    return _money_signal(text, match, bool(match["s_dot"]), old_money)


def _is_pence(match: re.Match[str], old_money: bool) -> bool:
    """True if a :data:`_PENCE_ALONE` match is money. With a fraction it always is ("1½d.",
    "½d."). A whole number needs a money signal (:func:`_money_signal`), as "d" is also a
    dimension or days ("Spacetime is 4d.", "lasts 30d."), and it isn't a label ("Section 2d").
    "2d" and "3d" aren't pence before a word they describe ("They paid 3d artists"), and "2d."
    and "3d." aren't after a word that makes them old ordinals ("on the 3d.", "He came 2d.")
    unless a price word or a rate is right next to them."""
    text, written, dotted = match.string, match["pence"], bool(match["d_dot"])
    if not written.isdigit():
        return True
    start = match.start()
    if _is_label(_word_before(text, start)):
        return False
    if not dotted and written in ("2", "3") and not _price_follows(text, match.end()):
        return False
    if (
        dotted
        and _word_before(text, start) in ("a", "an")
        and _word_after_stop(text, match.end() - 1) in _PENNY_GOODS
    ):
        return True  # "a 3d. stamp"; not "a 4d. hypercube"
    if not _money_signal(text, match, dotted, old_money):
        return False
    return not (
        dotted
        and _is_old_ordinal_number(int(written))
        and not _is_price(text, match)
        and _old_ordinal_lead(text, start) is not None
    )


def _price_follows(text: str, end: int) -> bool:
    """True if what follows "3d" lets it be threepence: a word that often comes after a price
    ("cost 3d for it", "3d a pound") or no word at all ("worth 3d,"). Not a word it can
    describe: "They paid 3d artists"."""
    after = _NEXT_WORD.match(text, end)
    if after is None:
        return True
    word = after.group(1)
    return not word[0].islower() or word in _PRICE_FOLLOWERS


# A number starting the next sentence: "The fare was 6d. 20 men paid it.". Not a fraction,
# which goes on with the amount: "3d. 4/5ths".
_NUMBER_STARTS_NEXT_SENTENCE = re.compile(
    rf"[{re.escape(_CLOSERS)}]*\s+[{re.escape(_OPENERS)}]*\d+(?![\d/])"
)


def _old_money(text: str) -> str:
    found_money = _has_old_money(text)

    def ending(match: re.Match[str], dot: str | None) -> str:
        """Keep the full stop of "6d." if it also ends the sentence, and a space before a
        letter right after it."""
        text, end = match.string, match.end()
        if text[end : end + 1].isalpha():
            return " "
        if not dot:
            return ""
        if _NUMBER_STARTS_NEXT_SENTENCE.match(text, end):
            return "."  # "The fare was 6d. 20 men paid it.": the next sentence starts there
        return _sentence_end_period(text, end)

    def shillings(match: re.Match[str]) -> str:
        nonlocal found_money
        pounds = match["pounds"] or match["l"]
        if not _is_shillings(match, found_money):
            return match.group(0)  # "1s and 0s.", "the 20s", "reached 90s."
        spoken = _old_money_words(pounds, match["shillings"], match["pence"])
        if spoken is None:
            return match.group(0)
        found_money = True
        return spoken + ending(match, match["d_dot"] if match["pence"] else match["s_dot"])

    def colons(match: re.Match[str]) -> str:
        nonlocal found_money
        pence, dot = match["pence"], match["d_dot"]
        if match["spaced_pence"]:
            pence, dot = match["spaced_pence"], match["spaced_dot"]
        spoken = _old_money_words(match["pounds"], match["shillings"], pence)
        if spoken is None:
            return match.group(0)
        found_money = True
        return spoken + ending(match, dot)

    def pence(match: re.Match[str]) -> str:
        nonlocal found_money
        if not _is_pence(match, found_money):
            return match.group(0)  # "Spacetime is 4d.", "the 2d Regiment", "Section 2d"
        spoken = _pence_words(match["pence"])
        if not spoken:
            return match.group(0)
        found_money = True
        return spoken + ending(match, match["d_dot"])

    def slashed(match: re.Match[str]) -> str:
        nonlocal found_money
        count = int(match["s"])
        if match["d"] == "-":
            found_money = True
            return f"{cardinal(count)} shilling{'' if count == 1 else 's'}"
        pence = int(match["d"])
        if not (count and pence < 12):
            return match.group(0)
        text = match.string
        previous = _word_before(text, match.start()).lower()
        following = _next_word(text, match.end())
        # What it counts, after the other end of a range: "from 11/2 to 2 hours".
        range_end = _RANGE_END.match(text, match.end())
        counted = following if range_end is None else _next_word(text, range_end.end())
        if counted in _MEASURES:
            return match.group(0)  # "for 21/2 hours" is a broken "2 1/2"
        if previous in _DATE_WORDS:
            return match.group(0)  # "we met on 10/6" is a date
        # "1/2" and "3/4" are fractions unless a price word says otherwise; "2/6" isn't one.
        is_fraction = count < pence and gcd(count, pence) == 1
        if previous in _PRICE_WORDS:
            is_money = following not in {"of", "as", "more", "less", "than", "times"}
        elif is_fraction or count > 20:
            is_money = False  # "24/7": more than a pound is written in pounds
        else:
            # "2/6 a yard", or other old money nearby: "He paid 2/- for it and 10/6 for the
            # hat", "£1 and 10/6". Not "at 7/2" (odds) or "on 10/6" on their own.
            is_money = (
                _RATE_AFTER.match(text, match.end()) is not None
                or found_money
                or _after_pounds(text, match.start())
            )
        if not is_money:
            return match.group(0)
        found_money = True
        if pence == 0:
            return f"{cardinal(count)} shilling{'' if count == 1 else 's'}"
        return f"{cardinal(count)} and {cardinal(pence)}"

    text = _SHILLINGS.sub(shillings, text)
    text = _POUNDS_COLONS.sub(colons, text)
    text = _PENCE_ALONE.sub(pence, text)
    return _SLASHED_MONEY.sub(slashed, text)


# --- Abbreviations --------------------------------------------------------------------------

_TITLES = {
    "Mr": "Mister", "Mrs": "Missus", "Ms": "Mizz", "Dr": "Doctor", "Prof": "Professor",
    "Rev": "Reverend", "Hon": "Honorable", "Gen": "General", "Col": "Colonel",
    "Capt": "Captain", "Lt": "Lieutenant", "Sgt": "Sergeant", "Cpl": "Corporal",
    "Pvt": "Private", "Maj": "Major", "Gov": "Governor", "Sen": "Senator",
    "Rep": "Representative", "Cmdr": "Commander", "Adm": "Admiral", "Supt": "Superintendent",
    "Fr": "Father", "Msgr": "Monsignor", "Mt": "Mount", "Ft": "Fort",
    "Mme": "Madame", "Mmes": "Mesdames", "Mlle": "Mademoiselle", "Mlles": "Mesdemoiselles",
    "Messrs": "Messieurs",
}  # fmt: skip
_ALWAYS_TITLES = frozenset({"Mr", "Mrs", "Ms", "Dr"})  # read as titles even before a lowercase word
# French titles, which English books often write without a full stop ("Mme Bovary"). eSpeak
# spells them out ("M M E Bovary", "Emle Dupont"). No English word is spelled like one, so they
# are said in full wherever they stand, with a full stop or without one: before a name, before
# a particle ("Mme. de Staël", "Mme. d'Aiguillon", "Mme. la marquise") or on their own ("the
# Mme. said").
_FRENCH_TITLES = frozenset({"Mme", "Mmes", "Mlle", "Mlles", "Messrs"})
# "MME" in capitals is also a dose, in morphine milligram equivalents: "50 MME A DAY", "THE TOTAL
# MME DOSE", "OVER 90 MME. PATIENTS". So it is "Madame" only with its full stop before a long word
# in capitals, and not after a number ("MME. BOVARY"), or before a particle ("MME DE STA\u00cbL").
_PARTICLE = r"(?:(?:DE|DU|DES|LA|LE|LES) |[DL]['\u2019])"
_MADAMES_NAME = rf" {_PARTICLE}{{0,3}}[^\W\d_a-z]{{4}}"
_TITLE = re.compile(
    rf"\b(?P<abbr>{'|'.join(_TITLES)}"
    rf"|{'|'.join(a.upper() for a in _TITLES if a not in ('Mme', 'Mmes'))}"
    rf"|(?<!\d )MMES?(?=\.{_MADAMES_NAME}))\."
)
# Without a full stop: before a space or punctuation ("Mme Bovary", "Mme, said he"), or a
# possessive's "s" ("Mme's hat"). In capitals only before a word in capitals, and "MME" only
# before a particle.
_FRENCH_TITLE_WITHOUT_STOP = re.compile(
    rf"\b(?P<abbr>{'|'.join(sorted(_FRENCH_TITLES))})(?:(?![\w'\u2019.-])|(?=['\u2019]s\b))"
    rf"|(?<!\d )\b(?P<capitals>MMES?(?= {_PARTICLE}[^\W\d_a-z])"
    r"|(?:MLLES?|MESSRS)(?= [^\W\d_a-z]['\u2019.]?[^\W\d_a-z]))"
)
_STREETS = {"Ave": "Avenue", "Blvd": "Boulevard", "Rd": "Road", "Hwy": "Highway", "Ln": "Lane"}
_STREET = re.compile(rf"\b(?P<abbr>{'|'.join(_STREETS)})\.")
_SAINT = re.compile(r"\b(?P<abbr>St|ST)\.")
_SUFFIX = re.compile(r"\b(?P<abbr>Jr|Sr|Inc|Ltd|Corp)\.")
_SUFFIXES = {"Jr": "Junior", "Sr": "Senior", "Inc": "Incorporated", "Ltd": "Limited",
             "Corp": "Corporation"}  # fmt: skip
_CAPITAL_WORD_BEFORE = re.compile(r"(?:[A-Z][a-z]+|\d+(?:st|nd|rd|th))\s*$")
# Words that often start a sentence and are never a saint's or a doctor's name. After "Baker
# St." or "Elm Dr." one of them means the street's full stop also ends the sentence.
_SENTENCE_OPENERS = frozenset(
    (
        "a the i he she it they we you his her its our their my your this that these those "
        "there here then but and or so yet if when while as after before once since until "
        "though although because now soon later perhaps in on at by from with for to of"
    ).split()
)
# Words that follow a street's name in a bigger name ("Wall St. Journal", "Bow St. Runners")
# and are never a saint's. A short list on purpose: many saints' names are ordinary words too
# (St. Louis, St. Mark, St. Cloud, St. Bride, St. Just), so "Hotel St. Louis" stays a saint.
_AFTER_A_STREET_NAME = frozenset(
    (
        "journal gazette station railway line subway tube bridge market exchange bank church "
        "chapel school college theatre theater hall club hotel hospital mission police "
        "runners irregulars gang wharf pier ferry tunnel arcade post office"
    ).split()
)
# "Dr." with one of these before it is the word "doctor", not a title before a name.
_DOCTOR_DETERMINERS = frozenset("the a an my your his her our their".split())
_WORD_AFTER_ABBREVIATION = re.compile(rf"\s*[{re.escape(_OPENERS)}]*([^\W\d_]+)")


def _word_after(text: str, end: int) -> str:
    """The word right after ``end``, past spaces and opening quotes, in lowercase."""
    found = _WORD_AFTER_ABBREVIATION.match(text, end)
    return found.group(1).lower() if found else ""


_WORD_BEFORE_ABBREVIATION = re.compile(r"([^\W\d_]+)\W*$")


def _word_before(text: str, start: int) -> str:
    """The word right before ``start``, in lowercase, looking back at most 40 characters."""
    found = _WORD_BEFORE_ABBREVIATION.search(text, max(0, start - 40), start)
    return found.group(1).lower() if found else ""


def _sentence_opener_after(text: str, end: int) -> bool:
    """True if the word right after ``end`` is one that often starts a sentence ("He", "The").

    Not an initial ("A." in "Dr. A. B. Smith") and not the start of a hyphenated word
    ("So-and-so").
    """
    found = _WORD_AFTER_ABBREVIATION.match(text, end)
    if found is None or found.group(1).lower() not in _SENTENCE_OPENERS:
        return False
    after = text[found.end() : found.end() + 1]
    return after != "-" and not (len(found.group(1)) == 1 and after == ".")


def _street_before_capital(match: re.Match[str], *, before_name_word: bool) -> str | None:
    """How a street's "St." or "Dr." ends when a capitalised word follows it, or None if it
    isn't a street's ("St. Paul", "Dr. Watson").

    It is a street's after a capitalised name ("Baker St.", "Elm Dr.") when the word after it
    starts sentences ("He", "The"): then it ends one, and keeps its full stop. With
    ``before_name_word``, a word that follows streets' names in bigger names ("Wall St.
    Journal", "Bow St. Runners") makes it a street's too, in the middle of the name.
    """
    text = match.string
    if _CAPITAL_WORD_BEFORE.search(text[: match.start()]) is None:
        return None
    if _sentence_opener_after(text, match.end()):
        return _sentence_end_period(text, match.end())
    if before_name_word and _word_after(text, match.end()) in _AFTER_A_STREET_NAME:
        return ""
    return None


def _before_a_word(match: re.Match[str], spoken: str) -> str:
    """``spoken``, what an abbreviation or a sign is said as, with a space after it where a letter
    or a number comes right after: "Mr.Smith", "St.Paul", "approx.50", "5%of". Joined, the two
    would be one word that the safety net doesn't know, and it would leave the whole sentence as
    written."""
    joined = spoken != match.group(0) and match.string[match.end() : match.end() + 1].isalnum()
    return f"{spoken} " if joined else spoken


# "MS." and "Ms." are also "manuscript", in notes and older books ("the Bannatyne MS., the
# Auchinleck MS.", "a Ms. of Mirchond"), and "MSS." and "Mss." "manuscripts". In capitals it is
# the title only before a name in capitals ("MS. SMITH"). What isn't clearly either stays as
# written in capitals ("She has MS. It is": a disease), and the title in small letters, as before.
_MANUSCRIPT = re.compile(r"\b(?P<abbr>MSS|Mss|MS|Ms)\.")
_AFTER_MANUSCRIPT = re.compile(
    rf"(?P<gap>\s*[{re.escape(_OPENERS)}]*)(?P<word>[^\W\d_]+(?:['\u2019-][^\W\d_]+)*)(?P<dot>\.?)"
)
# The words of its own phrase before it: "the", "a Vatican", "the original", "the same".
_ITS_PHRASE = re.compile(
    r"\b(?P<lead>(?i:the|an?|this|that|these|those|his|her|my|your|our|their|its|some|any|no|every"
    r"|each|another|one|two))\s+(?P<between>(?:[^\W\d_][\w'\u2019-]*\s+){0,2})$"
)
_POSSESSIVES = frozenset("his her my your our their".split())
# Words that show those aren't one phrase ("the effects of MS.", "a Miss or Ms.") or that "Ms."
# is spoken of as a title ("the title Ms.").
_NOT_IN_ITS_PHRASE = frozenset(
    (
        "of in on at to by for from with without and or nor but is was are were has have had "
        "title titles word words prefix honorific form term abbreviation called miss mrs mr dr"
    ).split()
)
# Words that come after "Ms." for a manuscript and not for a woman: "Ms. history", "MS. Found in a
# Bottle".
_MANUSCRIPT_WORDS = frozenset(
    (
        "of found written preserved belonging containing "
        "account annals book books catalogue chronicle chronicles codex collection collections "
        "copies copy description diary extract extracts fragment fragments history journal "
        "journals leaf leaves letter letters life lives note notes page pages poem poems "
        "reading readings record records sermon sermons statutes text texts treatise treatises "
        "translation translations version volume volumes"
    ).split()
)
# And ones that do after "the" or "in" too: "a Ms. in the Vatican", "still extant in Ms. at".
_AFTER_THE_MS = frozenset(
    (
        "in at from by is was are were has had which that where the as to with under now still "
        "being may might must can could will would should"
    ).split()
)
# "Ms. de Sta\u00ebl", "Ms. van Dyke".
_NAME_PARTICLES = frozenset(
    "de du des la le van von der den di da del della ten ter el al bin bint ibn af av zu".split()
)
# Names in capitals that no name is: "THE MS. WAS LOST", "MS. FOUND IN A BOTTLE".
_NOT_A_NAME_IN_CAPITALS = _MANUSCRIPT_WORDS | _AFTER_THE_MS | _SENTENCE_OPENERS
# In the same paragraph, words that show a manuscript is meant, and ones that show "MS" is the
# disease, a degree or a company.
_ABOUT_WRITING = re.compile(
    r"\b(?:(?i:manuscripts?|codex|codices|palimpsests?|parchments?|vellum|authors?|editors?"
    r"|publish\w*|print(?:ed|ers?)|transcri\w+|read|wrote|written|writing|poems?|poets?|novels?"
    r"|typewrit\w+|typed)|M[Ss][Ss])\b"
)
_ANOTHER_MS = re.compile(
    r"\b(?:(?i:diseases?|diagnos\w+|sclerosis|symptoms?|patients?|doctors?|nurses?|treatments?"
    r"|medications?|neurolog\w+|wheelchair|relaps\w+|lesions?|degrees?|software)|Mrs|Miss|MSS?(?!\.))\b"
)
# A shelf mark after it: "MS. Harley 2253", "MS. Bodl. 264", "MS. Cotton Vitellius A. xv".
_SHELF_MARK = re.compile(r"\s+[A-Z][^\W\d_]*\.?(?:\s+[A-Z][^\W\d_]*\.?){0,2},?\s+(?:\d|[ivxlc]+\b)")
_A_NAME_IN_CAPITALS = re.compile(
    r"\s*(?:[^\W\d_a-z]\.\s?){0,3}(?P<name>[^\W\d_a-z][^\W\d_a-z'\u2019-]+)\b"
)


def _is_name_in_capitals(match: re.Match[str]) -> bool:
    """Whether "MS." is the title of a name in capitals: "ASKED MS. SMITH", "MS. J. SMITH:". Not
    after a word in small letters ("in MS. BODLEY 264"), unless it starts a sentence, or after
    "THE"."""
    text, start, end = match.string, match.start(), match.end()
    found = _A_NAME_IN_CAPITALS.match(text, end)
    if found is None or found["name"].lower() in _NOT_A_NAME_IN_CAPITALS:
        return False
    if _DIGIT_AFTER.match(text, found.end()):
        return False
    if _SENTENCE_START_BEFORE.search(text, max(0, start - 40), start) is not None:
        return True
    found = _WORD_BEFORE_ABBREVIATION.search(text, max(0, start - 40), start)
    before = found.group(1) if found else ""
    return before == before.upper() and before not in ("THE", "THIS", "THAT", "A", "AN")


def _manuscript_phrase(text: str, start: int) -> re.Match[str] | None:
    """The words before an "MS." that starts at ``start``, if they show it is a thing: "the",
    "a Vatican", "this curious"."""
    found = _ITS_PHRASE.search(text, max(0, start - 60), start)
    if found is None:
        return None
    between = found["between"].lower().split()
    return None if _NOT_IN_ITS_PHRASE.intersection(between) else found


def _ends_after_manuscript(text: str, end: int) -> str:
    """The full stop of an "MS." that ends at ``end``, where it ends its sentence too: at the
    end, or before an ordinary word with a capital ("your MS. It is good"), but not before a
    name or a shelf mark ("the MS. Harley 2253")."""
    stop = _sentence_end_period(text, end)
    word = _AFTER_MANUSCRIPT.match(text, end)
    if not stop or word is None:
        return stop
    if _SHELF_MARK.match(text, end) and not _sentence_opener_after(text, end):
        return ""
    return "." if word["word"].lower() in ordinary_words() else ""


def _manuscripts(text: str) -> str:
    """ "MS." and "Ms." as "manuscript" where they clearly are, and "MSS." as "manuscripts". A
    title is left for :func:`_titles`, and so is an "MS." that isn't clear, which stays as it is."""

    def replace(match: re.Match[str]) -> str:
        abbr = match["abbr"]
        end = match.end()
        if abbr.upper() == "MSS":
            # Always, but where its full stop may be the sentence's and "MSS" is an acronym here.
            clear = not text[end : end + 1].isalnum() and not (
                acronym and _sentence_end_period(text, end)
            )
        else:
            clear = _is_manuscript(match, writing=writing, another=another)
        if not clear:
            return match.group(0)
        spoken = "manuscripts" if abbr.upper() == "MSS" else "manuscript"
        if _SENTENCE_START_BEFORE.search(text, max(0, match.start() - 40), match.start()):
            spoken = spoken.capitalize()  # "MS. Found in a Bottle"
        found = _AFTER_MANUSCRIPT.match(text, end)
        if found is not None and found["word"].lower() in _MANUSCRIPT_WORDS:
            return spoken  # "the Ms. Chronicle of Tabary": no sentence ends there
        return spoken + _ends_after_manuscript(text, end)

    if _MANUSCRIPT.search(text) is None:
        return text
    # Once for the paragraph, however many it has.
    writing = _ABOUT_WRITING.search(text) is not None
    another = _ANOTHER_MS.search(text) is not None
    acronym = re.search(r"\bMSS\b(?!\.)", text) is not None
    return _MANUSCRIPT.sub(replace, text)


def _is_manuscript(match: re.Match[str], *, writing: bool, another: bool) -> bool:
    """Whether "MS." or "Ms." is clearly "manuscript". ``writing`` says the paragraph is about
    writing (:data:`_ABOUT_WRITING`), and ``another`` that "MS" may be something else in it
    (:data:`_ANOTHER_MS`)."""
    text, start, end = match.string, match.start(), match.end()
    before = text[max(0, start - 12) : start].rstrip(" ")
    capitals = match["abbr"] == "MS"
    if text[end : end + 1].isalnum() or text[end : end + 1] in tuple("-\u2010\u2011."):
        return False
    if before[-1:].isdigit() or _word_before(text, start) == "an":
        return False  # "5 MS." (milliseconds), "an MS." (said as letters)
    if capitals and _is_name_in_capitals(match):
        return False
    phrase = _manuscript_phrase(text, start)
    found = _AFTER_MANUSCRIPT.match(text, end)
    if capitals and before[-1:] == "," and phrase is None:
        return False  # "Jackson, MS. 39201", "M.A., MS."
    if _DIGIT_AFTER.match(text, end):
        return capitals or phrase is not None  # "See MS. 12."
    # "the Florentine Ms. (l. ii": a bracket is punctuation, whatever is in it.
    word = found["word"] if found is not None and "(" not in found["gap"] else ""
    if word and word[0].islower():
        if capitals:
            return word != "degree"
        if word in _NAME_PARTICLES or word.startswith(("d'", "d\u2019", "l'", "l\u2019")):
            return False
        if word in _MANUSCRIPT_WORDS:
            return True  # "Ms. history"
        if phrase is None:
            return word in _AFTER_THE_MS and before.endswith(" in")  # "extant in Ms. at"
        if word in {"and", "or", "but"}:  # not "the Ms. and Mr. Jones"
            return not _after_is_capital(text, found.end() if found else end)
        return word in _AFTER_THE_MS or word.endswith(("ed", "s"))  # not "a Ms. magazine"
    if not word and not _sentence_end_period(text, end):
        # Punctuation: "a MS., and", "the Florentine Ms. (l. ii"; not "(MS.)" or "Mrs., Ms., or".
        return phrase is not None or (capitals and before[-1:] != "(")
    # Its full stop may end the sentence, or a name or a title may come after it.
    if word.lower() in _MANUSCRIPT_WORDS:
        opens = _SENTENCE_START_BEFORE.search(text, max(0, start - 40), start) is not None
        return phrase is not None or (capitals and opens)
    if capitals and _SHELF_MARK.match(text, end) and not _sentence_opener_after(text, end):
        return word.lower() not in ordinary_words() or phrase is not None
    if another:
        return False
    if word and not _sentence_opener_after(text, end):
        return capitals and writing  # "the Wardour MS. Letters lay": no opener, so be sure
    if phrase is None:
        return capitals and writing
    return writing or (
        phrase["lead"].lower() not in _POSSESSIVES and word.lower() not in {"an", "so"}
    )


def _titles(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        if match["abbr"] == "MS" and not _is_name_in_capitals(match):
            return match.group(0)  # "She has MS. It is": letters, and no title
        return _before_a_word(match, title(match))

    def title(match: re.Match[str]) -> str:
        abbr = match["abbr"]
        key = abbr.capitalize()
        following_capital = _after_is_capital(match.string, match.end())
        if key == "Dr":
            # "Elm Dr." is a street: with no capital after it, or with one that starts a
            # sentence ("Elm Dr. The house"). Before a name ("Dr. Watson", even "Elm Dr.
            # Smith") it is a doctor. Doctors are often called Hall or Church, so the words
            # that make "Wall St. Journal" a street's name don't count for "Dr.".
            ending: str | None = None
            if following_capital:
                ending = _street_before_capital(match, before_name_word=False)
            elif _CAPITAL_WORD_BEFORE.search(match.string[: match.start()]):
                ending = _sentence_end_period(match.string, match.end())
            if ending is not None:
                return _match_case(abbr, "Drive") + ending
            if (
                following_capital
                and _word_before(match.string, match.start()) in _DOCTOR_DETERMINERS
                and _sentence_opener_after(match.string, match.end())
            ):
                # "I saw the Dr. He was kind.": the word "doctor", at the end of a sentence.
                # Without "the" or "my" before it, it is a title before a name, even one that
                # starts sentences ("Dr. So-and-so", "Dr. Now").
                return _match_case(abbr, "Doctor") + _sentence_end_period(match.string, match.end())
        if key in _FRENCH_TITLES and (
            not following_capital
            or (
                _word_before(match.string, match.start()) in _DOCTOR_DETERMINERS
                and _sentence_opener_after(match.string, match.end())
            )
        ):
            # "Mme. de Staël", "the Mme. said": said in full, and the full stop is kept where
            # it also ends the sentence ("He bowed to the Mme.", "to the Mme. Then he left.").
            ending = _sentence_end_period(match.string, match.end())
            return _match_case(abbr, _TITLES[key]) + ending
        if key not in _ALWAYS_TITLES and not following_capital:
            return match.group(0)
        return _match_case(abbr, _TITLES[key])

    def french(match: re.Match[str]) -> str:
        if match["capitals"]:
            return _TITLES[match["capitals"].capitalize()].upper()
        return _TITLES[match["abbr"]]

    text = _TITLE.sub(replace, text)
    if "M" in text:
        text = _FRENCH_TITLE_WITHOUT_STOP.sub(french, text)
    return text


def _streets_and_saints(text: str) -> str:
    def saint_or_street(match: re.Match[str]) -> str:
        abbr = match["abbr"]
        before = match.string[: match.start()]
        if _after_is_capital(match.string, match.end()):
            ending = _street_before_capital(match, before_name_word=True)
            if ending is not None:  # "Baker St. He was", "Wall St. Journal"
                return _match_case(abbr, "Street") + ending
            return _match_case(abbr, "Saint")
        if _CAPITAL_WORD_BEFORE.search(before):
            return _match_case(abbr, "Street") + _sentence_end_period(match.string, match.end())
        return match.group(0)

    def street(match: re.Match[str]) -> str:
        if not _CAPITAL_WORD_BEFORE.search(match.string[: match.start()]):
            return match.group(0)
        spoken = _STREETS[match["abbr"]]
        return spoken + _sentence_end_period(match.string, match.end())

    def suffix(match: re.Match[str]) -> str:
        key = match["abbr"]
        if not _CAPITAL_WORD_BEFORE.search(match.string[: match.start()].rstrip(", ")):
            return match.group(0)
        return _SUFFIXES[key] + _sentence_end_period(match.string, match.end())

    text = _SAINT.sub(lambda match: _before_a_word(match, saint_or_street(match)), text)
    text = _STREET.sub(lambda match: _before_a_word(match, street(match)), text)
    return _SUFFIX.sub(lambda match: _before_a_word(match, suffix(match)), text)


# (pattern, replacement, whether the abbreviation's period may end a sentence)
_LATIN: tuple[tuple[re.Pattern[str], str, bool], ...] = (
    (re.compile(r"(?<![\w.])e\.g\."), "for example", False),
    (re.compile(r"(?<![\w.])i\.e\."), "that is", False),
    (re.compile(r"(?<![\w.])etc\."), "et cetera", True),
    (re.compile(r"(?<![\w&])&c\b\.?"), "et cetera", True),  # the old way of writing "etc."
    (re.compile(r"(?<![\w.])et al\."), "and others", True),
    (re.compile(r"(?<![\w.])cf\."), "compare", False),
    (re.compile(r"(?<![\w.])viz\."), "namely", False),
    (re.compile(r"(?<![\w.])N\.B\."), "note well", False),
    (re.compile(r"(?<![\w.])a\.k\.a\."), "also known as", False),
    (re.compile(r"(?<![\w.])approx\."), "approximately", False),
    (re.compile(r"(?<![\w.])vs\.?(?![\w])"), "versus", False),
    (re.compile(r"(?<![\w.])(?:B\.C\.E\.|B\.C\.)"), "bee see", True),
    (re.compile(r"(?<![\w.])(?:A\.D\.)"), "eh dee", True),
    (re.compile(r"(?<![\w.])C\.E\."), "see ee", True),
)
_REFERENCES = (
    (re.compile(r"\bNos\.\s?(?=\d)"), "numbers "),
    (re.compile(r"\bNo\.\s?(?=\d)"), "number "),
    (re.compile(r"\bpp\.\s?(?=\d)"), "pages "),
    (re.compile(r"(?<![\w.])p\.\s?(?=\d)"), "page "),
    (re.compile(r"\b[Ff]igs\.\s?(?=\d)"), "figures "),
    (re.compile(r"\b[Ff]ig\.\s?(?=\d)"), "figure "),
    (re.compile(r"\b[Vv]ols\.\s?(?=\d)"), "volumes "),
    (re.compile(r"\b[Vv]ol\.\s?(?=\d)"), "volume "),
    (re.compile(r"\b[Cc]hap\.\s?(?=\d)"), "chapter "),
    (re.compile(r"(?<![\w.])ch\.\s?(?=\d)"), "chapter "),
    (re.compile(r"(?<![\w.])ca\.\s?(?=\d{3,4}\b)"), "circa "),
)
# "c." before a number is "circa" where the number may be a year ("c. 1850", "(c. 800)"), and
# stays as written where it cites a chapter ("l. ii. c. 117", "19 & 20 Vict. c. 120"). No chapter
# has four digits, so only three can be one. Not after "&": "legacies, &c. 2744" is "et cetera".
_CIRCA = re.compile(r"(?<![\w.&])(?<!&\s)c\.\s?(?=(?P<number>\d{3,4})\b)")
_AN_ERA_AFTER = re.compile(
    r"\d{3}(?:\s?[-\u2013\u2014]\s?\d{1,4})?,?\s?(?:B\.?\s?C|A\.?\s?D|C\.?\s?E)\b"
)
# A citation goes on, or closes its bracket after a mark: "c. 131, p. 355", "c. 106, 107.)",
# "(c. 281.)", "c. 192, &c.".
_CITATION_AFTER = re.compile(
    r"\d{3}(?:\s?[-\u2013\u2014]\s?\d{1,3})?(?:[.,;]+\)|[,;]\s*(?:\d{1,3}\b(?!,\d)|pp?\.|&c))"
)
# What cites comes before it: a numeral with its full stop, or a small one ("i. c. 289", "book ii,
# c. 104"), an abbreviation ("Vict.", "Orat. Parent.", "lib."), or a number and a mark ("l. 12, c.
# 104"). Not "b.", "d.", "fl." and "r.", which come before a year (_BEFORE_A_YEAR).
_CITATION_BEFORE = re.compile(
    r"(?:(?<![^\W\d_])(?P<small>[ivxl]+)[.,]*|(?<![^\W\d_])(?P<word>[^\W\d_]+)\.,?"
    r"|(?<![\d,])\d{1,3}[.,])\s*$"
)
_BEFORE_A_YEAR = frozenset("b d fl r m bur bap ob est".split())
_REIGNS = frozenset("vict geo will wm ann anne car jac eliz hen edw ric phil mar".split())
# An author named after a quotation, or on a line of its own: "the past.\u201d--Petronius, c. 128."
_AUTHOR_BEFORE = re.compile(
    rf"(?:^|--|\u2014|[{re.escape(_CLOSERS)}]\s|[.!?]\s)\s*[A-Z][^\W\d_]+,\s*$"
)
_NOTHING_AFTER_THREE_DIGITS = re.compile(rf"\d{{3}}[.\s{re.escape(_CLOSERS)}]*$")


def _circa(match: re.Match[str]) -> str:
    text, start = match.string, match.start()
    at = match.end()  # where the number starts
    if len(match["number"]) == 4 or _AN_ERA_AFTER.match(text, at):
        return "circa "
    if _CITATION_AFTER.match(text, at) or (
        _NOTHING_AFTER_THREE_DIGITS.match(text, at)
        and _AUTHOR_BEFORE.search(text, max(0, start - 40), start)
    ):
        return match.group(0)
    before = _CITATION_BEFORE.search(text, max(0, start - 40), start)
    if before is None:
        return "circa "
    if before["small"]:
        return match.group(0)
    if before["word"] is None:  # "group 12, c. 300 people" is no citation
        return "circa " if _NEXT_WORD.match(text, at + 3) else match.group(0)
    word = before["word"].lower()
    if word in _BEFORE_A_YEAR:
        return "circa "
    numeral = before["word"].isupper() and _ROMAN_WORD.fullmatch(before["word"]) is not None
    if numeral or word in _REIGNS or word in NOT_SENTENCE_ENDS:
        return match.group(0)
    # A full stop after an ordinary word ends a sentence, and cites nothing.
    return "circa " if len(word) > 2 and word in ordinary_words() else match.group(0)


def _latin_and_references(text: str) -> str:
    text = _CIRCA.sub(_circa, text)  # first, while what it stands beside is as written: "p. 5"
    for pattern, spoken in _REFERENCES:
        text = pattern.sub(spoken, text)
    for pattern, spoken, can_end in _LATIN:

        def replace(match: re.Match[str], spoken: str = spoken, can_end: bool = can_end) -> str:
            if not match.group(0).endswith("."):
                return spoken
            ending = _sentence_end_period(match.string, match.end()) if can_end else ""
            return _before_a_word(match, spoken + ending)

        text = pattern.sub(replace, text)
    return text


# Asterisks around words for emphasis, as in plain-text books: "a *very* good thing",
# "**Note**". Both go, so neither is read out.
_EMPHASIS_STARS = re.compile(
    r"(?<![\w*])(?P<stars>\*{1,3})(?=[^\W_])(?P<words>[^*\n]*?)(?<=[^\W_]|[.,;:!?'\u2019])"
    r"(?P=stars)(?![\w*])"
)
# A footnote marker: asterisks right after a word or its punctuation ("king*", "dead.*"), or
# starting a note, as a paragraph or after a sentence ("* The king died", "in 1066. * Note:
# ..."). Not a "* * *" scene break, and not "5 * 3". Asterisks that stand for the hidden
# letters of a name go the same way, so its letters are read: "the Rue M***** on" is "the Rue
# M on", and "Marquis de Sass****" is "Marquis de Sass".
_FOOTNOTE_STAR = re.compile(
    r"(?<=[^\W_])\*+(?![\w*])"
    rf"|(?<=[.,;:!?{re.escape(_CLOSERS)}])\*+(?=\s|$)"
    rf"|(?:^\s*|(?<=[.!?]\s)|(?<=[.!?][{re.escape(_CLOSERS)}]\s))\*+\s*(?=[^\W_])"
)
# Asterisks that stand for all of a name, after its title: "Mme. *** was there".
_HIDDEN_NAME = re.compile(rf"\b(?P<title>{'|'.join(_TITLES.values())}) \*{{2,}}(?![\w*])")


# A root sign before a bracket, which eSpeak doesn't say as a root: "\u221a(x + 1)" was
# "square x plus one", "\u221b(x + 1)" "cube x plus one". The fourth root's sign it doesn't
# say at all ("\u221c16" was "sixteen"). Before a number or a letter the other two are fine
# ("\u221a2" is "square root two"). A small number before the sign, or one in brackets after it,
# says which root it is ("\u00b3\u221a(8)", "\u221a[3](8)"): powers are words by now.
_ROOT_SIGN = re.compile(
    r"(?<![^\s(\[{=+\-\u2212\u00d7\u00b7/])(?P<raised>[\u00b2\u00b3\u2074-\u2079])\u221a\s?(?=[(\[{\w])"
    r"|\u221a\[(?P<index>[2-9a-z])\](?=[({\w])"
    r"|(?P<sign>[\u221a\u221b\u221c])\s?(?=[(\[{])|(?P<fourth>\u221c)\s?(?=[\w\u2212])"
)
_ROOT_WORDS = {
    "\u221a": "square", "2": "square", "\u221b": "cube", "3": "cube",
    "\u221c": "fourth", "4": "fourth",
}  # fmt: skip
_BEFORE_A_NOUN = frozenset({"the", "a", "an", "this", "its", "each", "every"})


def _root(match: re.Match[str]) -> str:
    index = unicodedata.normalize("NFKC", match[match.lastgroup or 0])
    root = f"{_ROOT_WORDS[index]} root of " if index in _ROOT_WORDS else f"root {index} of "
    before = match.string[match.start() - 1 : match.start()] if match.start() else ""
    if before.isspace() and _word_before(match.string, match.start()) in _BEFORE_A_NOUN:
        return root  # "take the \u221a(x + 1)"
    if not before or before.isspace() or before in _OPENERS:
        return f"the {root}" if index in _ROOT_WORDS else root  # "root n of x"
    # Right after a number or a letter ("2\u221a(3)"): "two square root of three".
    return f" {root}"


# The hyperbolic functions. eSpeak reads "sinh" and "tanh" as "sin" and "tan", which are other
# functions, and "csch" as "seesh". Only in lowercase: "Sinh" and "Tanh" are names too. "sinh" is
# also a Lao skirt, and a Vietnamese word ("sinh t\u1ed1" is a fruit shake, "h\u1ecdc sinh" a
# student), so the paragraph has to show that it means the function (_has_functions). Then every
# name in it is said in full, so that no formula mixes two names for one thing. The others stay as
# written on their own: eSpeak says "cosh" and "coth" as mathematicians do, and a "cosh" is also a
# club, "sech" is dialect for "such", and "coth" may be a misprinted "cloth".
_HYPERBOLIC_NAMES = {
    "sinh": "sine", "cosh": "cosine", "tanh": "tangent", "sech": "secant",
    "csch": "cosecant", "cosech": "cosecant", "coth": "cotangent",
}  # fmt: skip
_SAID_RIGHT_ALREADY = frozenset({"cosh", "sech", "coth", "cosech"})
_NAMES = "|".join(_HYPERBOLIC_NAMES)
# Raised digits are "\w" to a pattern, so "sinh\u00b2" has no "\b" after its "h". So are fractions
# and plain digits, which a formula joins to the name: "3sinh x", "\u00bdsinh 2x", "2cosh\u00b2 x".
# Only a letter joined to it makes it another word ("disinherit", "arcsinh x").
_RAISED = "\u2070\u00b9\u00b2\u00b3\u2074-\u2079"
_ONE_HALF_ETC = "\u00bc-\u00be\u2150-\u215e\u2189"
_JOINED_NUMBER = rf"\d{_ONE_HALF_ETC}{_RAISED}"
A_LETTER = rf"[^\W_{_JOINED_NUMBER}]"
_HYPERBOLIC = re.compile(rf"(?<!{A_LETTER})(?P<name>{_NAMES})(?:(?P<power>[{_RAISED}]++)|(?!\w))")
_FUNCTIONS = f"{_NAMES}|sin|cos|tan|cot|sec|csc|log|ln|exp"
_LONG_WORD = rf"(?<!{A_LETTER})(?!(?:{_FUNCTIONS})\b){A_LETTER}{{3}}"
# What a function takes, after a space or a minus. "sinh" may be Vietnamese there, whose accents are
# gone by now, so none of these is a word of it: a number with a point, a fraction or a letter in
# it ("sinh 2x", "sinh 1\u20442 u"), but no date, a letter on its own ("sinh x"), two that make no
# word ("mx", "iy"), another function ("tanh cos 2x"), or a bracket of maths, and not of words or a
# note's number ("sinh (2x + 1)", "tanh (x)", but not "sinh (to be born)", "(v.)" or "(12)").
# "ka" and "qa" are no words of it either, and no word has a Greek letter ("tanh \u03baa").
_NO_DATE = r"(?!\d{1,2}[-./]\d{1,2}[-./]\d)"
_A_NUMBER_TAKEN = (
    rf"{_NO_DATE}(?:\d*\.\d+|\d*\s?[{_ONE_HALF_ETC}]|\d+\u2044\d+|\d+(?=[a-z\u03b1-\u03c9]))"
)
_A_VARIABLE = r"[b-df-np-xz\u0391-\u03c9\u2206\u221e]"
_TWO_VARIABLES = (
    r"(?:(?![abhklmstuv]y\b)(?:[a-z\u03b1-\u03c9][xyz]|[b-df-hj-np-tv-z\u03b1-\u03c9]{2})"
    r"|[kq]a|[\u0394\u2206\u03b1-\u03c9][A-Za-z])"
)
_AN_OPERATOR = r"[+\-\u2212\u00b1\u00d7\u00b7/\u2044^=\u221a-\u221c\u2202\u2206]"
_IN_A_FORMULAS_BRACKET = (
    rf"(?!(?<![A-Za-z])(?!(?:{_FUNCTIONS})\b)[A-Za-z]{{3}}|[A-Za-z]\.(?!\d))"
    rf"(?:{_AN_OPERATOR}|[A-Za-z\u0391-\u03c9{_JOINED_NUMBER}\s.,*\u2032-\u2034\u2080-\u2089])"
)
_A_BRACKET_TAKEN = (
    rf"[(\[{{]{{1,3}}(?:(?=[^()]{{0,40}}(?:{_AN_OPERATOR}|\d\s?[a-z\u0391-\u03c9]|\())"
    rf"(?:{_IN_A_FORMULAS_BRACKET}|\((?:{_IN_A_FORMULAS_BRACKET}){{1,20}}\)){{2,40}}"
    rf"|[f-hj-mo-uw-z\u0391-\u03c9][{_JOINED_NUMBER}\u2032-\u2034\u2080-\u2089]{{0,2}}"
    rf"|{_TWO_VARIABLES}|\d*\.\d+|(?:{_FUNCTIONS})\s[A-Za-z\u0391-\u03c9])[)\]}}]"
)
_NOT_IN_A_WORD = rf"(?!{A_LETTER}|['\u2019]|[-\u2010\u2011]{A_LETTER}|\.\s?[a-z])"
_VARIABLES = rf"(?:{_A_VARIABLE}|{_TWO_VARIABLES}){_NOT_IN_A_WORD}"
_ARGUMENT = (
    rf"(?:\s?\u2212\s?|\s)(?:{_A_NUMBER_TAKEN}|{_A_BRACKET_TAKEN}|{_VARIABLES}"
    rf"|(?:{_FUNCTIONS})(?:[(^\u2212\u207b{_RAISED}]|\s(?:\(|{_A_NUMBER_TAKEN}|{_VARIABLES})))"
)
# Or a bracket or a power joined to its name ("sinh(2t)", "sinh^2 x", "tanh\u207b\u00b9 y", but not
# a note's "[1]"), or a power in words.
_TAKES_AN_ARGUMENT = re.compile(
    rf"[({{^\u207b]|\[(?!\d+\])|[-\u2212]1(?!\d)|{_ARGUMENT}|\sof{_ARGUMENT}"
    r"|\s(?:squared|cubed|to the power)\b"
)
# What it may take too, but Vietnamese may have there as well: a whole number ("sinh 2 con", had two
# children), but no year, and any other letter ("sinh \u1edf Hu\u1ebf", born in Hue, "h\u1ecdc sinh
# A", student A). It counts only with no word beside it but a small English one ("of sinh 2 is"),
# or an exercise's verb before it ("Find sinh 2"). "ay", "ky" and the like ("h\u1ecdc sinh \u1ea5y",
# that student) need an operator ("sinh ky = 0").
_SMALL_WORDS = "and|as|at|by|for|from|if|in|is|of|on|or|so|than|that|the|then|to|when|where|with"
_MAY_TAKE = re.compile(
    rf"(?:\s?\u2212\s?|\s)(?:{_NO_DATE}(?!(?:1[5-9]|20)\d\d\b)\d+(?:/\d+)?(?![\w/]|[.,]\d)"
    rf"|[aeoyA-HJ-Z]{_NOT_IN_A_WORD}|[abhklmstuv]y(?=\s?[=+\u2212\u00d7\u00b7^/]))"
    rf"(?=\s?(?:[^\w\s]|$)|\s(?:{_SMALL_WORDS}|{_FUNCTIONS}|{_A_VARIABLE})\b)"
)
_NO_WORD_BEFORE = re.compile(
    rf"(?:^|[^\w\s]\s?|\d\s?|(?<![^\W\d_])(?:{_SMALL_WORDS}|[A-HJ-Zb-z]"
    r"|[Ff]ind|[Ee]valuate|[Cc]alculate|[Cc]ompute)\s)$"
)
# What shows that raised digits after a name are its power, and not a note's mark: a letter joined
# to them ("sinh\u00b2x"), or an equation ("tanh\u00b2 + sech\u00b2 = 1").
_AFTER_A_POWER = re.compile(r"[^\W\d_]|\s?[=+\u2212\u00d7\u00b7]")
_A_FACTOR_BEFORE = re.compile(r"[=+\u2212\u00d7\u00b7]\s?[A-HJ-Zb-z]\s$")  # "y = m sinh mu"
# Another function beside one shows what it is too ("tables of cos and tanh", "sin ax sinh ay",
# "tanh-sinh quadrature").
_BESIDE = (
    r"(?:\s?[-,/&=+\u2212\u00d7\u00b7]\s?|,?\s(?:and|or)\s|\s(?:(?:less|greater) than\s){1,2})"
    r"(?:the\s)?"
)
_BESIDE_A_FUNCTION = re.compile(
    rf"\b(?P<other>{_FUNCTIONS}){_BESIDE}(?!(?P=other)\b)(?:{_NAMES})\b"
    rf"|\b(?P<name>{_NAMES}){_BESIDE}(?!(?P=name)\b)(?:{_FUNCTIONS})\b"
    rf"|\b(?:{_FUNCTIONS})\s\d{{0,2}}[a-z]?[b-df-hj-np-tv-z\u03b1-\u03c9]\s(?:{_NAMES})\b"
)
# In plain prose a name takes nothing ("the graph of sinh"). There a paragraph is about functions
# with a word that means nothing else, or a formula ("e^x", "x\u00b3"), but not with the bare word
# "function": "the sinh also functions as a belt".
_ABOUT_FUNCTIONS = re.compile(
    r"\b(?:hyperbolic|trigonometric|cosines?|inverse|(?:power|Taylor|Maclaurin) series)\b"
    rf"|\bfunctions?,?\s(?:(?:called|named|like|such as|is|are)\s)?(?:{_NAMES})\b"
    rf"|\b(?:{_NAMES})(?:\sfunction|-Gordon)\b"
    rf"|\b(?:(?:graph|curve|slope|derivative|integral)s?\sof\s|arc[\s-])(?:{_NAMES})\b"
    rf"|(?<!{A_LETTER})(?:e\^|[xyz][\^\u00b2\u00b3])"
)
# And there a word right beside a name shows that it is no function: one that may be Vietnamese,
# whose words are one syllable ("h\u1ecdc sinh", "sinh vi\u00ean", "m\u00f9i tanh"), but for the
# small English words of that shape, or one that comes before "than", which "tanh" may be a slip
# for ("more tanh five").
_A_SYLLABLE = (
    rf"(?!(?:{_SMALL_WORDS}|a|an|be|but|can|deep|each|it|let|may|no|non|not|say|see|set|such|they"
    rf"|too|via|{_FUNCTIONS})\b)(?:ngh?|[cgknpt]h|gi|qu|tr|[bcdghklmnprstvx\u0111])?"
    r"[aeiouy\u00e0-\u00fd\u0103\u0129\u0169]{1,3}(?:ch|n[gh]|[cmnpt])?"
)
_ANOTHER_WORD_BEFORE = re.compile(
    rf"(?<!{A_LETTER})(?:{_A_SYLLABLE}|more|less|rather|better|greater|longer|later|older|younger)"
    r"[\s-]$",
    re.IGNORECASE,
)
_ANOTHER_WORD_AFTER = re.compile(rf"[\s-]\(?{_A_SYLLABLE}(?!{A_LETTER}|-)", re.IGNORECASE)


def _has_functions(text: str) -> bool:
    """Whether the hyperbolic names in ``text`` are functions, and need saying. "sinh" and "tanh"
    are if another of the names is in the paragraph, or a function stands beside one, or one takes
    something ("sinh 2x"), or has a power or a factor in a formula ("tanh\u00b2 + 1", "y = m sinh
    mu"). In plain prose they are if no word that they may belong to stands beside them, and
    "sinh" only in a paragraph about functions. "tanh" needs none: it is no other word of an
    English book, and those on neural networks are full of it ("the output of a tanh unit")."""
    found = list(_HYPERBOLIC.finditer(text))
    names = {match["name"] for match in found}
    if names <= _SAID_RIGHT_ALREADY:
        return False
    if names - {"sinh", "tanh"} or _BESIDE_A_FUNCTION.search(text) is not None:
        return True
    if any(
        _TAKES_AN_ARGUMENT.match(text, match.end()) is not None
        or (
            _MAY_TAKE.match(text, match.end()) is not None
            and _NO_WORD_BEFORE.search(text, max(0, match.start() - 12), match.start()) is not None
        )
        or (match["power"] and _is_a_power(text, match.end()))
        or _A_FACTOR_BEFORE.search(text, max(0, match.start() - 4), match.start()) is not None
        for match in found
    ):
        return True
    if any(
        _ANOTHER_WORD_BEFORE.search(text, max(0, match.start() - 12), match.start()) is not None
        or _ANOTHER_WORD_AFTER.match(text, match.end()) is not None
        for match in found
    ):
        return False
    return "tanh" in names or _ABOUT_FUNCTIONS.search(text) is not None


def _is_a_power(text: str, end: int) -> bool:
    """Whether the raised digits after a function's name, which end at ``end``, are its power
    ("cosh\u00b2 x"), and not a note's mark ("struck with a cosh\u00b2 and")."""
    return (
        _TAKES_AN_ARGUMENT.match(text, end) is not None
        or _MAY_TAKE.match(text, end) is not None
        or _AFTER_A_POWER.match(text, end) is not None
    )


def _hyperbolic_functions(text: str) -> str:
    """Hyperbolic functions in words: "sinh 2x" -> "hyperbolic sine 2x", "cosh\u00b2 x \u2212
    sinh\u00b2 x" -> "hyperbolic cosine squared x \u2212 hyperbolic sine squared x". An early step,
    so what they take is still as written."""

    def replace(match: re.Match[str]) -> str:
        before = match.string[match.start() - 1 : match.start()] if match.start() else ""
        following = match.string[match.end() : match.end() + 1]
        apart = " " if before.isalnum() or before in tuple(")]}") else ""  # "3sinh x"
        power = (match["power"] or "").translate(_FROM_SUPERSCRIPT)
        if power == "1":
            raised = match["power"]  # a note's mark
        else:
            raised = f" {_power_words(power, minus=False)}" if power else ""
        space = " " if following and (following in "([{" or following.isalnum()) else ""
        return f"{apart}hyperbolic {_HYPERBOLIC_NAMES[match['name']]}{raised}{space}"

    if "h" not in text or not _has_functions(text):
        return text
    return _HYPERBOLIC.sub(replace, text)


# "nth", which eSpeak spells out ("N T H"): "the nth time" is "the enth time". Not "sev'nth",
# and not "Nth" before a capitalised word, which may be "North" ("Nth Wales").
_NTH = re.compile(r"(?<![\w'\u2019])(?P<n>[nN])th\b")
# The words above said as other words, wherever they stand (BARE_ABBREVIATIONS).
_MATHS_WORDS = frozenset({*_HYPERBOLIC_NAMES, "nth"})


def _nth(match: re.Match[str]) -> str:
    if match["n"] == "n":
        return "enth"
    end = match.end()
    if match.string[end : end + 1] == ".":
        end += 1  # "Nth. Shields"
    if _after_is_capital(match.string, end):
        return match.group(0)  # "Nth Wales": North, or a title in capitals
    return "Enth"


def _maths_words(text: str) -> str:
    """Roots and "nth" in words (comparisons and hyperbolic functions are steps of their own)."""
    if "\u221a" in text or "\u221b" in text or "\u221c" in text:
        text = _ROOT_SIGN.sub(_root, text)
    return _NTH.sub(_nth, text)


def _symbols(text: str) -> str:
    text = _maths_words(text)
    if "*" in text:  # the two patterns are slow to look for, and most paragraphs have none
        text = _EMPHASIS_STARS.sub(r"\g<words>", text)
        text = _HIDDEN_NAME.sub(r"\g<title>", text)
        text = _FOOTNOTE_STAR.sub("", text)
    text = re.sub(r"(?<=\s)&(?=\s)", "and", text)
    if "~" in text:
        text = re.sub(r"(?<![\w~])~\s?(?=\d)", "about ", text)  # "~5 miles"
    if "#" in text:
        text = re.sub(r"(?<![\w#&])#\s?(?=\d)", "number ", text)  # "#1 hit"
    text = re.sub(r"§§\s?(?=\d)", "sections ", text)
    return re.sub(r"§\s?(?=\d)", "section ", text)


# --- Roman numerals -------------------------------------------------------------------------

# Words that number their sections: a numeral after them is a chapter-style number.
_STRUCTURE_KEYWORDS = (
    "Chapter|Chap\\.?|Ch\\.|Book|Part|Act|Scene|Volume|Vol\\.?|Section|Appendix|Canto|Article|"
    "Psalm|Plate|Table|Figure|Fig\\.?|Epilogue|Prologue"
)
# The sections of other kinds of book number the same way: "Stave II" (A Christmas Carol) is
# "Stave two", like "Chapter two", and never the regnal "Stave the second".
_SECTION_KEYWORDS = (
    "Stave|Letter|Sonnet|Lecture|Essay|Fable|Day|Ode|Song|Hymn|Sermon|Lesson|Stanza|Elegy|"
    "Epistle|Eclogue|Satire|Note|Proposition|Theorem|Lemma|Corollary|Example|Exercise|"
    "Question|Problem"
)
_NUMBERING_KEYWORDS = f"{_STRUCTURE_KEYWORDS}|{_SECTION_KEYWORDS}"
# Words that sometimes take a numeral ("World War II", "Type I", "Apollo XI"); only
# unambiguous ones count.
_LABEL_KEYWORDS = (
    "War|Bowl|Level|Phase|Stage|Class|Type|Grade|Group|Round|Step|Rule|Unit|Division|"
    "Series|Season|Episode|Apollo|Gemini|Vatican|Mark"
)
_CARDINAL_KEYWORDS = f"{_NUMBERING_KEYWORDS}|{_LABEL_KEYWORDS}"
_KEYWORD_EXPANSIONS = {"chap": "chapter", "chap.": "chapter", "ch.": "chapter", "vol": "volume",
                       "vol.": "volume", "fig": "figure", "fig.": "figure"}  # fmt: skip
# Sections that run long enough to reach L and C ("Chapter L" is fifty). After the other
# keywords those letters are labels: "Appendix C", "Plate L".
_LONG_RUNS = "Chapter|Chap\\.?|Ch\\.|Psalm"
# A numeral is a whole word: "L'vov" and "I'm" start with a numeral's letter but are not one,
# while "Henry V's" (a possessive) is. The lookbehind stops the numeral from shrinking to
# nothing instead.
_NOT_A_CONTRACTION = r"(?<=[IVXLCDMivxlcdm])(?!['\u2019](?!s\b)[^\W\d_])"
_AFTER_KEYWORD = re.compile(
    rf"\b(?P<kw>(?i:{_CARDINAL_KEYWORDS}))\s+(?P<num>{ROMAN_PATTERN})\b" + _NOT_A_CONTRACTION
)
# Older books number in lowercase too ("vol. iii. p. 45", "Act iii, Scene ii"), and a
# numeral's own full stop goes with it.
_LOWER_AFTER_KEYWORD = re.compile(
    rf"\b(?P<kw>(?i:{_NUMBERING_KEYWORDS}))\s+(?P<num>{ROMAN_PATTERN.lower()})\b"
    + _NOT_A_CONTRACTION
    + r"(?P<dot>\.(?!\d))?"
)
# Words that make the keyword after them a common noun, so an "I" after it is the pronoun:
# "the War I fought in", "The Book I Never Wrote".
_DETERMINERS = frozenset(
    "the a an this that these those my your his her its our their every each which what whose "
    "no any some".split()
)
# Lowercase words that a numbered "I" is listed with ("Part I and Act III", "Act I to V").
_LISTING_WORDS = frozenset({"and", "or", "to"})
# Words that cite a place in a book, so a numbered "I" can come before them when a number
# follows them: "Book I chapter 3", "Vol. I p. 45" (by then "page 45"). "note", "act" and
# "figure" aren't here, since "I note", "I act" and "I figure" are the pronoun.
_CITATION_WORDS = frozenset(
    (
        "chapter chapters page pages scene scenes verse verses line lines section sections "
        "canto cantos stanza stanzas article articles paragraph paragraphs volume volumes"
    ).split()
)
# A number after a citation word, or after a short abbreviation's full stop ("sc. 2", "l.
# iv"). Not a lone "I", which may be the pronoun again ("In Part I am. I said so").
_CITED = r"(?:\d|[ivxlcdm]+\b|(?!I\b)[IVXLCDM]+\b)"
_CITED_NUMBER = re.compile(rf"\.?\s*{_CITED}")
# A comparison, which is in words by the time numerals are read (_comparisons). It is no word
# after a numeral, but a sign: "Stage I <3 cm" is "Stage one less than three centimetres".
_COMPARED_WITH = r"(?:less|greater) than\b"
# The lowercase words a numbered "I" can come before, as a regular expression: "of", a
# listing word, a citation and its number ("chapter 3", "sc. 2") or a comparison. The
# no-word-lost check (tomecast.textprep) doesn't take an "I" before them for the pronoun.
NUMBERED_I_BEFORE = (
    rf"(?:{'|'.join(sorted({'of', *_LISTING_WORDS}))})\b"
    rf"|(?:{'|'.join(sorted(_CITATION_WORDS))})\.?\s*{_CITED}"
    rf"|[a-z]{{1,4}}\.\s*{_CITED}|{_COMPARED_WITH}"
)
# The word after a numeral, or after an amount of money (_describes_next_word).
_WORD_AFTER = re.compile(rf"\s+(?!(?:(?:much|not) )?{_COMPARED_WITH})([^\W\d_]+)")
# A hyphen into a word. A one-letter numeral joined to a word like this is a letter of that
# word, not a number: "X-ray", "V-shaped", "T-shirt", a respelling "Book i-vahn".
_HYPHEN_INTO_WORD = re.compile(r"[-\u2010\u2011][^\W\d_]")
_ROYALS = frozenset(
    (
        "Henry Louis Edward George Richard Charles Elizabeth Victoria William James John Philip "
        "Peter Catherine Napoleon Ferdinand Alexander Frederick Pius Leo Paul Gregory Benedict "
        "Innocent Clement Urban Nicholas Alfonso Carlos Juan Ivan Mary Anne Edwin"
    ).split()
)
_AFTER_NAME = re.compile(
    rf"\b(?P<name>[A-Z][a-z]+|[A-Z]{{2,}})\s+(?P<num>{ROMAN_PATTERN})\b(?!\.\d)"
    + _NOT_A_CONTRACTION
)
_ROMAN_WORD = re.compile(ROMAN_PATTERN)
# Words that are no name, so a numeral after them is no regnal number: "An IV drip", "PARTS
# I AND II". (Keywords aren't names either: "Stave II" is "Stave two".)
_NOT_NAMES = frozenset(
    "a an and as at but by for from in into is nor not of on or than the to was with".split()
)
# A word in capitals is a name before a numeral only if it's a ruler's name ("KING RICHARD
# III", "LOUIS XIV") or comes after one of these titles ("POPE URBAN II", "TSAR BORIS III").
# Headings in capitals are full of other words ("MEDITATION II", "ADVENTURE II.", "NATO II").
_RULER_TITLES = frozenset(
    (
        "KING QUEEN POPE EMPEROR EMPRESS PRINCE PRINCESS DUKE DUCHESS TSAR CZAR TSARINA CZARINA "
        "KAISER SULTAN SHAH PHARAOH"
    ).split()
)
_HEADING_ROMAN = re.compile(
    rf"^(?P<lead>\s*)(?P<num>{ROMAN_PATTERN})(?P<rest>(?:[.:)\u2014\u2013-].*)?)$"
)
_STARTS_WITH_NUMERAL = re.compile(rf"(?:{ROMAN_PATTERN})\b" + _NOT_A_CONTRACTION)


def starts_with_numeral(text: str) -> bool:
    """True if ``text`` starts with a whole-word Roman numeral, which the rules below may
    read as a number: "V vee" ("George V vee" is "George the fifth vee") and "I-vahn", but
    not "Ivan", "Mix-ee" or "D'ar". (A one letter numeral joined to a word by a hyphen is
    left alone now, but a respelling that starts with one keeps its small letter anyway.)"""
    return _STARTS_WITH_NUMERAL.match(text) is not None


# What makes a heading's first letter a word or a name, not a chapter number: a hyphen into a
# word ("X-Rays and Radium", "V-E Day") or more initials ("V. I. Lenin", "I. M. Pei").
_HEADING_WORD = re.compile(r"-[^\W\d_]|\.\s*[^\W\d_]\.")


def _after_determiner(text: str, keyword_start: int) -> bool:
    """Whether the keyword at ``keyword_start`` has a determiner before it, which makes it a
    common noun: "the War", "THE LETTER"."""
    before = text[max(0, keyword_start - 40) : keyword_start]  # a window: linear time
    return _before_word(before, len(before)).lower() in _DETERMINERS


# "World War I" is a war's name, so its I is a number before a word too: "World War I began".
_WORLD_WAR_BEFORE = re.compile(
    r"(?:(?P<before>[\w'\u2019]+)\s+)?\b(?:World\s+[Ww]ar|WORLD\s+WAR)\s+$"
)
# Before these the war is "the First World War" or "the last World War", and the I the pronoun:
# "In the First World War I served in France".
_WAR_NAMED_ALREADY = frozenset(
    (
        "first second third fourth 1st 2nd 2d 3rd 3d 4th last late next great previous recent "
        "present new another whole entire same"
    ).split()
)
# After "the" either may be meant, since the first one was "the World War" until the second:
# "After the World War I returned home", "the World War I veterans". There it is a number before
# what the war's name describes, or in a list with the second.
_THE_WORLD_WAR = frozenset("the this that these those which what whose every each any".split())
_WORLD_WAR_THINGS = re.compile(
    r"\s+(?:(?:and|or)\s+(?:World\s+War\s+)?II\b|(?i:"
    r"aces?|air|aircraft|airmen|airplanes?|allies|ambulances?|armies|armistice|army|artillery|"
    r"battles?|battlefields?|battleships?|bombs?|bonds?|bunkers?|campaigns?|casualties|"
    r"cemeter(?:y|ies)|centenary|centennial|cruisers?|dead|diar(?:y|ies)|doughboys?|draft|"
    r"effort|era|exhibits?|fighters?|films?|front|gas|generals?|generation|guns?|helmets?|"
    r"hero(?:es)?|histor(?:y|ies|ian|ians)|letters|medals?|memorials?|military|monuments?|"
    r"museum|navy|nurses?|officers?|period|pilots?|planes?|poems?|poets?|poetry|posters?|"
    r"propaganda|recruits?|rifles?|service|shells?|ships?|soldiers?|song|songs|submarines?|"
    r"tanks?|trench(?:es)?|troops|uniforms?|veterans?|weapons?|years)\b)"
)


def names_world_war_i(text: str, start: int) -> bool:
    """Whether the "I" at ``start``, before a word, is the number of "World War I". The pronoun
    comes there only after "the" or a war that is named already ("In the First World War I
    served"). The no-word-lost check (tomecast.textprep) asks this too."""
    before = _WORLD_WAR_BEFORE.search(text, max(0, start - 40), start)
    if before is None or text[start : start + 1] != "I":
        return False
    end = start + 1
    if _HYPHEN_INTO_WORD.match(text, end):
        return True  # "World War I-era"
    following = _WORD_AFTER.match(text, end)
    if following is None:
        return False  # for the rules below: "World War I." is a number like "Part I."
    if following[1] in ("am", "have"):
        return False  # "Ever since World War I have": a war "has"
    word = (before["before"] or "").lower()
    if word in _THE_WORLD_WAR:
        return _WORLD_WAR_THINGS.match(text, end) is not None
    return word not in _WAR_NAMED_ALREADY


def _numbered_i(text: str, keyword_start: int, end: int) -> bool:
    """Whether the "I" ending at ``end``, right after the keyword at ``keyword_start``, is a
    number rather than the pronoun, which is left alone.

    Before punctuation, a number or nothing it is a number ("Part I.", "Act I, Scene 2"), and
    so it is before "of" ("Book I of the Iliad"). Before any other lowercase word it is in the
    pronoun's place ("The War I fought in", "Part I understand"), unless it is listed ("Part I
    and Act III") or cited ("Book I chapter 3", "Act I sc. 2") after a keyword with no
    determiner. A capitalised word after it starts a title ("PART I THE BEGINNING"), again
    unless the keyword has a determiner ("The War I Knew").
    """
    following = _WORD_AFTER.match(text, end)
    if following is None:
        return True
    word = following.group(1)
    determiner = _after_determiner(text, keyword_start)
    if word[0].isupper():
        return not determiner
    if word == "of":
        return True
    if determiner:
        return False
    if word in _LISTING_WORDS:
        return True
    abbreviation = len(word) <= 4 and text.startswith(".", following.end())
    cited = word in _CITATION_WORDS or abbreviation
    return cited and _CITED_NUMBER.match(text, following.end()) is not None


def _single_letter_numeral(keyword: str, letter: str) -> bool:
    """Whether a one-letter numeral (in capitals) after ``keyword`` is a number: I, V and X
    after a section word ("Part V", "Stave I"), L and C only after Chapter and Psalm, and only
    I after a label ("Phase I.", but "Group C"). Other letters are labels: "Appendix C",
    "Plate D", "Section D"."""
    if re.fullmatch(_NUMBERING_KEYWORDS, keyword, re.IGNORECASE) is None:
        return letter == "I"
    if letter in "IVX":
        return True
    return letter in "LC" and re.fullmatch(_LONG_RUNS, keyword, re.IGNORECASE) is not None


def _single_letter_kept(match: re.Match[str], keyword: str, numeral: str) -> bool:
    """Whether a one-letter numeral after ``keyword`` stays as written: joined to a word by a
    hyphen, in running prose after a lowercase keyword, as a lettered label, or as the
    pronoun "I".

    A section word is a common noun too ("One Day I and my Man Friday", "The Letter X is
    rare", "ONE DAY I MET HER"), so one letter after it is a number only where it labels a
    section: before punctuation, a number or the end ("Stave I.", "Letter V", "Day X:"), and
    not after a determiner.
    """
    text, end = match.string, match.end("num")
    if names_world_war_i(text, match.start("num")):
        return False  # "World War I began", "World War I-era"
    if _HYPHEN_INTO_WORD.match(text, end):
        return True  # "Letter V-shaped", "Day x-ray", a respelling "Book i-vahn"
    if not (keyword[:1].isupper() or keyword.endswith(".")):
        return True  # "act I" and "the letter x" in running prose; "vol. v." is a volume
    if not _single_letter_numeral(keyword, numeral.upper()):
        return True
    if re.fullmatch(_SECTION_KEYWORDS, keyword, re.IGNORECASE):
        return _WORD_AFTER.match(text, end) is not None or _after_determiner(text, match.start())
    return numeral in "Ii" and not _numbered_i(text, match.start(), end)


def _spoken_keyword(keyword: str) -> str:
    """The keyword as said: "Vol." is "Volume" and "chap." is "chapter"; others as written."""
    spoken = _KEYWORD_EXPANSIONS.get(keyword.lower(), keyword)
    if spoken != keyword and keyword[:1].isupper():
        return spoken.capitalize()
    return spoken


def _numeral_full_stop(text: str, end: int) -> str:
    """What the full stop after a lowercase numeral (ending at ``end``) becomes: a full stop
    where the sentence ends ("Act iii, Scene ii."), a comma before a word ("vol. iii. p. 45"
    -> "volume three, page forty-five") and nothing before other punctuation ("iv.,")."""
    if _sentence_end_period(text, end):
        return "."
    return "," if end < len(text) and text[end].isspace() else ""


def _roman_numerals(text: str) -> str:
    def after_keyword(match: re.Match[str]) -> str:
        keyword, numeral = match["kw"], match["num"]
        value = roman_value(numeral)
        if len(numeral) == 1 and _single_letter_kept(match, keyword, numeral):
            return match.group(0)
        if len(numeral) == 2 and value > 200:
            return match.group(0)  # "CD", "MD" and "DC" are abbreviations
        return f"{_spoken_keyword(keyword)} {cardinal(value)}"

    def lower_after_keyword(match: re.Match[str]) -> str:
        keyword, numeral = match["kw"], match["num"]
        value = roman_value(numeral.upper())
        if value > 200:
            return match.group(0)  # "mix", "cd" and "mm" are words
        if len(numeral) == 1 and _single_letter_kept(match, keyword, numeral):
            return match.group(0)
        spoken = f"{_spoken_keyword(keyword)} {cardinal(value)}"
        return spoken + (_numeral_full_stop(match.string, match.end()) if match["dot"] else "")

    def after_name(match: re.Match[str]) -> str:
        name, numeral = match["name"], match["num"]
        if (
            name.lower() in _NOT_NAMES
            or re.fullmatch(_CARDINAL_KEYWORDS, name, re.IGNORECASE)
            or _ROMAN_WORD.fullmatch(name)
        ):
            return match.group(0)
        if name.isupper() and not (
            name.capitalize() in _ROYALS
            or _before_word(match.string, match.start()) in _RULER_TITLES
        ):
            return match.group(0)  # "MEDITATION II" and "NATO II" are no rulers
        if len(numeral) == 1 and _HYPHEN_INTO_WORD.match(match.string, match.end("num")):
            return match.group(0)  # "George V-vee-an" is one word
        value = roman_value(numeral)
        if len(numeral) < 2 and not (numeral == "V" and name.capitalize() in _ROYALS):
            return match.group(0)  # "Malcolm X", "Vitamin C" and the pronoun "I" stay as written
        if value < 2 or value > 25:
            return match.group(0)
        return f"{name} the {ordinal(value)}"  # "KING RICHARD III" too: "KING RICHARD the third"

    text = _AFTER_KEYWORD.sub(after_keyword, text)
    text = _LOWER_AFTER_KEYWORD.sub(lower_after_keyword, text)
    return _AFTER_NAME.sub(after_name, text)


# A paragraph or heading that is only a numeral, perhaps with a full stop: a section number
# on a line of its own ("II.", "VII.") or a page number ("iv", "xxv"). eSpeak says "Roman
# two" for "II.". Lowercase only with i, v and x, so "mm", "cc", "mix" and "di" are words.
_LONE_NUMERAL = re.compile(
    rf"(?P<lead>\s*)(?P<num>{ROMAN_PATTERN}|[ivx]+)(?P<dot>\.)?(?P<trail>\s*)"
)


def _lone_numeral(text: str) -> str:
    """ "II." -> "two.", "xxv" -> "twenty-five". Only the whole text, never a numeral in a
    sentence. Conservative where a numeral is also a letter, a word or an abbreviation: one
    capital needs its full stop and is only I, V or X ("I" is the pronoun, "C." an index's
    letter), and so does a two-letter numeral with an L or a C ("XL", "CV"); one small
    letter is never a number ("v." is "versus" in a case's caption), "vi" needs its full
    stop (Latin, and an editor), and only x's ("xx", "xxx") are kisses at a letter's end;
    and up to two hundred only ("MD.", "MIX" stay)."""
    match = _LONE_NUMERAL.fullmatch(text)
    if match is None:
        return text
    numeral, stop = match["num"], match["dot"] is not None
    upper = numeral.upper()
    if _ROMAN_WORD.fullmatch(upper) is None or roman_value(upper) > 200:
        return text
    if numeral.isupper():
        if len(numeral) == 1 and not (stop and numeral in "IVX"):
            return text
        if len(numeral) == 2 and set(numeral) & set("LC") and not stop:
            return text
    elif len(numeral) == 1 or set(numeral) == {"x"} or (numeral == "vi" and not stop):
        return text
    spoken = cardinal(roman_value(upper)) + ("." if stop else "")
    return f"{match['lead']}{spoken}{match['trail']}"


# A title that is only a year, from 1000 to 2099, as in a diary or a history: "1914". (In a
# book whose sections are numbered, it is a number: see :func:`tomecast.textprep.titled_by_number`.)
_YEAR_HEADING = re.compile(r"(?P<lead>\s*)(?P<y>1\d{3}|20\d{2})(?P<rest>\s*)")


def _roman_heading(text: str) -> str:
    """A heading that is just a numeral ("XIV", "XIV. The Return") starts with the number.

    One letter is a number only if it is I, V or X: "C" and "L" are a dictionary's letters,
    and "L. Frank Baum" starts with an initial. (In a book whose sections are all titled by
    letter, I, V and X are letters too: see :func:`tomecast.textprep.titled_by_letter`.)
    """
    match = _HEADING_ROMAN.match(text)
    if match is None:
        return text
    numeral = match["num"]
    if len(numeral) == 1 and (numeral not in "IVX" or _HEADING_WORD.match(match["rest"])):
        return text  # a longer numeral is never a letter: "II-The Return", "IV. A.D. 476"
    value = roman_value(numeral)
    if value > 200:
        return text  # "MIX" and "CD" are words, not chapter numbers
    return f"{match['lead']}{cardinal(value)}{match['rest']}"


# A numeral that opens a paragraph, numbering a section of the running text: "II. The second
# period of the Decline and Fall..." (Gibbon), "VII. BY THIS TIME..." (Mrs Beeton). eSpeak
# says "roman two". Only II to XXXIX, written with I, V and X, before a full stop, a space
# and a capital (or an opening quote and one): a lone "I" may be the pronoun, and "V." or
# "X." an initial.
_SECTION_NUMERAL = re.compile(
    r"(?P<lead>\s*)(?P<num>(?=[IVX]{2})X{0,3}(?:IX|IV|V?I{0,3}))\."
    rf"(?=\s+[{re.escape(_OPENERS)}]?(?P<next>[^\W\d_]))"
)


def _section_numeral(text: str) -> str:
    """ "II. The second part" -> "two. The second part"."""
    match = _SECTION_NUMERAL.match(text)
    if match is None or not match["next"].isupper():
        return text
    return f"{match['lead']}{cardinal(roman_value(match['num']))}{text[match.end('num') :]}"


# --- Numbers --------------------------------------------------------------------------------

_DECADE = re.compile(r"(?<![\w.,/$])(?P<century>1\d|20)(?P<decade>\d)0['\u2019]?s\b")
_SHORT_DECADE = re.compile(r"(?<![\w.,/$])['\u2019]?(?P<decade>[1-9])0['\u2019]?s\b")
# "2d" and "3d" are old American ordinals: "the 2d Regiment", "the 43d of Elizabeth".
_ORDINAL = re.compile(rf"{_NOT_AFTER}(?P<n>{_NUMBER})(?:(?i:st|nd|rd|th)|(?P<old>d))\b")
_YEAR_RANGE = re.compile(
    rf"{_NOT_AFTER}(?P<a>1\d\d\d|20\d\d)\s?[\u2013-]\s?(?P<b>\d{{4}}|\d{{2}})(?![\w]|[.,]\d)"
)
_YEAR = re.compile(rf"{_NOT_AFTER}(?P<y>1\d\d\d|20\d\d)(?![\w%]|[.,]\d|/)")
_YEAR_BEFORE = frozenset(
    (
        "in since until till by from during before after circa year early late mid between "
        "through throughout"
    ).split()
)
_YEAR_AFTER_OF = frozenset(
    (
        "war panic summer winter spring autumn fall class treaty battle revolution edict act year "
        "election elections census edition editions campaign compromise rebellion uprising "
        "riots plague famine earthquake exhibition exposition armistice"
    ).split()
)
_YEAR_LINKS = frozenset({"to", "and", "through", "until", "till", "or", "\u2013", "-"})
# An era after the year, or AD before it ("A.D. 1066", "AD 1066"). By now the Latin step has
# said "B.C." and "A.D." as letters ("bee see", "ay dee" or "eh dee").
_ERA_AFTER = re.compile(
    r"\s*(?:B\.?C\.?E?|A\.?D\.?|C\.?E\.?|BCE|CE|AD|BC|bee see|(?:ay|eh) dee|see ee)\b"
)
_ERA_BEFORE = re.compile(r"(?:\bA\.?D\b\.?|\b(?:ay|eh) dee|\b(?i:anno\s+domini))\s*$")
# A title page's year, with or without a comma: "Copyright 1894", "Copyright, 1894, by",
# "Published 1894", "Dated 1850", "© 1894" (\u00a9 is the copyright sign).
_PUBLISHED_BEFORE = re.compile(
    r"(?:\b(?i:copyright(?:ed)?|published|dated)\b[\s,:]*(?:(?:\u00a9|\([Cc]\))\s*)?|\u00a9\s*)$"
)
# A dateline that closes a letter or a preface: "London, 1888." A capitalised word and a
# comma before the year, and nothing but a full stop or a closing bracket after it.
_DATELINE_BEFORE = re.compile(r"(?<![^\W\d_])[A-Z][^\W\d_]*\.?,\s*$")
_DATELINE_AFTER = re.compile(rf"[.\s{re.escape(_CLOSERS)}]*")
_A_NUMBER = re.compile(r"\d")
# After "the", a year names the one thing after it ("the 1860 election", "In the 1914 war"),
# while a count comes before more than one ("the 1500 horses") or before words like these
# ("the 1500 who stayed", "the 1500 or so"). Only before a lowercase word: in an index,
# "Almond, the 1219 Bitter 1220" are page numbers.
_THE_BEFORE = re.compile(r"\b(?i:the)\s+$")
_NOT_NAMED_BY_A_YEAR = _NOT_A_NOUN | frozenset(
    (
        "who whom whose which what we you they he she i had have has did do will would could "
        "should may might must can shall more odd strong head horse foot infantry cavalry "
        "wounded remaining left missing"
    ).split()
)
# Words for more than one thing without an "s", which a count comes before too: "the 1234
# sheep", "In 1850, 1900 cattle died".
_PLURAL_WITHOUT_S = frozenset(
    "sheep deer swine cattle kine oxen geese mice lice teeth brethren poultry livestock".split()
)
# Words that end in "s" but are no plural: "Copyright 1894 was renewed", "In 1860, 1861 has".
_NOT_PLURAL = frozenset(
    (
        "as has was his its does goes says yes hers ours yours theirs always perhaps towards "
        "afterwards besides sometimes whereas"
    ).split()
)
_NEXT_WORD = re.compile(r"\s+([^\W\d_]+)")
_PHONE = re.compile(
    r"(?<![\w-])(?:\+?1[-. ])?(?:\(\d{3}\)\s?|\d{3}[-. ])\d{3}[-. ]\d{4}(?![\w-])"
    r"|(?<![\w-])(?P<local>\d{3}-\d{4})(?![\w-])"
)
# 555-1234 is a phone number after a word like these ("Call 555-1234", "Tel. 555-1234", "his
# number was 555-1234", "call me at 555-1234"), after "me at" or "us at" ("Reach me at
# 555-1234") or after another phone number ("(555) 123-4567 or 555-1234"); anywhere else, or
# before a word like "men" ("Their number was 500-1000 men"), it's a range: "500-1000 feet",
# "the Viking age, 793-1066".
_PHONE_BEFORE = re.compile(
    r"(?:\b(?i:call(?:ed|ing|s)?|dial(?:l?ed|l?ing|s)?|(?:tele)?phon(?:e[ds]?|ing)|tel|fax|"
    r"ring|rang|cell|mobile|ext|extension|number)\b\.?|\b(?i:me|us)\s+(?i:at)\b"
    r"|\(\d{3}\)\s?\d{3}-\d{4}|\d{3}[-. ]\d{3}[-. ]\d{4})"
    r"(?:[\s:,#()]+(?:(?i:me|us|him|her|them|at|on|is|was|or|and|number|no)\b\.?|\d{3}-\d{4}))"
    r"{0,3}[\s:,#()]*$"
)
# The space between a whole number and its fraction can be a hyphen, as Project Gutenberg
# often writes them: "1-1/2 oz." is "one and a half". A number right after "^" is an exponent
# ("p^3/27" is p cubed over 27, as the PDF reader writes p³/27), so it starts no fraction.
_MIXED_FRACTION = re.compile(
    r"(?<![\w./^])(?P<w>\d+)[\s-](?P<n>\d+)/(?P<d>\d+)(?P<suffix>(?:st|nd|rd|th)s?)?"
    r"(?![\w/]|\.\d)"
)
_FRACTION = re.compile(
    r"(?<![\w./^])(?P<n>\d+)/(?P<d>\d+)(?P<suffix>(?:st|nd|rd|th)s?)?(?![\w/]|\.\d)"
)
# Denominators up to this are fractions wherever they are: "3/4", "5/8". Bigger ones, up to
# _MAX_DENOMINATOR, also make dates (5/12 is May 12th too), so they need context
# (_is_fraction_here); in a mixed number ("6 9/13") or with an ending ("2/3rds") they are
# always fractions.
_ALWAYS_A_FRACTION = 10
_MAX_DENOMINATOR = 64
# Inch and drill sizes: a 3/16 on its own is a fraction, not March 16th.
_INCH_DENOMINATORS = frozenset({16, 32, 64})
# Only before a unit or "of": "1/100 of a second". 1/125 (a shutter speed) stays as written.
_DECIMAL_DENOMINATORS = frozenset({100, 1000})
# After a/b, these make it a fraction: "7/16 inch", "a 7/16-inch hole", "5/12 of the land".
_FRACTION_UNITS = frozenset(
    (
        "of inch inches foot feet ft yard yards yd yds mile miles league leagues rod rods pole "
        "poles perch chain chains furlong furlongs fathom fathoms span spans hand hands mm cm "
        "km millimetre millimetres millimeter millimeters centimetre centimetres centimeter "
        "centimeters metre metres meter meters kilometre kilometres kilometer kilometers cup "
        "cups cupful cupfuls teaspoon teaspoons teaspoonful teaspoonfuls tsp tablespoon "
        "tablespoons tablespoonful tablespoonfuls tbsp spoonful spoonfuls pint pints quart "
        "quarts gallon gallons gill gills bushel bushels peck pecks dram drams drachm drachms "
        "ounce ounces oz lb lbs pound pounds ton tons tonne tonnes gram grams gramme grammes "
        "kg grain grains scruple scruples cwt acre acres hectare hectares second seconds "
        "minute minutes hour hours part parts share shares cent cents percent thick wide long "
        "deep high broad diameter"
    ).split()
)
# Before a/b, these make it a fraction ("about 5/12", "a 3/16 bit"). Words that often come
# before a date too ("than", "around", "over", "under", "just": "no later than 11/30") aren't
# here: after them, "of" or a unit still makes a fraction ("more than 5/12 of the land").
_FRACTION_BEFORE = frozenset(
    (
        "a an about nearly almost only roughly approximately some exactly barely fully nigh "
        "another times plus minus"
    ).split()
)
# ...and these a date: "on 3/16", "Monday, 3/16", "On 12/25 of that year", "Born 11/16".
# Only a unit after it makes it a fraction anyway: "on 3/16 inch plywood".
_DATE_BEFORE = frozenset(
    (
        "on dated date since until till til born died monday tuesday wednesday thursday "
        "friday saturday sunday mon tue tues wed thu thur thurs fri sat sun"
    ).split()
)
_UNIT_AFTER = re.compile(r"(?:\s+|-)(?P<word>[^\W\d_]+)(?P<dot>\.)?")
_WORD_JUST_BEFORE = re.compile(r"(?<![^\W\d_])(?P<word>[^\W\d_]+)\.?,?\s+$")
# = + times divide minus *, and "<=" and ">=", which are words by now.
_OPERATOR_BEFORE = re.compile(r"(?:[=+\u00d7\u00f7\u2212*]|\bor equal to)\s*$")
_VULGAR = {
    "½": (1, 2), "⅓": (1, 3), "⅔": (2, 3), "¼": (1, 4), "¾": (3, 4),
    "⅕": (1, 5), "⅖": (2, 5), "⅗": (3, 5), "⅘": (4, 5), "⅙": (1, 6), "⅚": (5, 6),
    "⅐": (1, 7), "⅛": (1, 8), "⅜": (3, 8), "⅝": (5, 8), "⅞": (7, 8), "⅑": (1, 9),
    "⅒": (1, 10), "↉": (0, 3),
}  # fmt: skip
_VULGAR_CHARACTERS = "".join(_VULGAR)
# An ordinal ending after it is dropped, as after a/b: "⅘ths" is "four fifths".
_VULGAR_FRACTION = re.compile(
    rf"(?:(?<![\w.,/])(?P<w>{_NUMBER})\s?)?(?P<f>[{_VULGAR_CHARACTERS}])"
    r"(?:(?:st|nd|rd|th)s?(?!\w))?"
)
# A fraction written with the fraction slash (U+2044), "3⁄2" or "11⁄16": the PDF reader writes
# a stacked fraction that way, and so do some ebooks. That slash only ever makes a fraction,
# so it is one whatever its numbers, never a date: "x = 3⁄2" is "three halves", not "March
# second". A whole number and a space before it make a mixed number ("3 1⁄2"), unless it is
# part of a bigger number ("10 000"), an amount of money ("$3", left to the money rule), an
# exponent ("x^2 1⁄2") or after a letter and a minus ("cos-1 11⁄16", an inverse cosine), or
# the fraction is stuck to a letter ("27 1⁄2x³", half of x cubed). An ordinal ending after it
# is dropped, even after a space ("1⁄30 th").
_FRACTION_SLASH = re.compile(
    r"(?:(?<![\w.,/\u2044^$£€¥])(?<!\d[ \u00a0])(?<![^\W\d_][-\u2212])"
    r"(?P<w>\d+)[ \u00a0](?=\d+\u2044\d+(?![^\W\d_]|\u2044)))?"
    r"(?<![\d.,\u2044])(?P<n>\d+)\u2044(?P<d>\d+)(?:\s?(?:st|nd|rd|th)s?(?!\w))?"
)
_SLASHED = re.compile(r"(?<![\w/.$])(?P<a>\d+)/(?P<b>\d+)(?:/(?P<c>\d+))?(?![\w/]|\.\d)")
_RANGE = re.compile(
    rf"{_NOT_AFTER}(?P<a>{_NUMBER})\s?[\u2013-]\s?(?P<b>{_NUMBER})(?![\w]|[.,]\d|-\d)"
)
_MINUS = re.compile(r"(?<![\w)\].,])[-\u2212](?=\d)")
_PLAIN_NUMBER = re.compile(
    rf"{_NOT_AFTER}(?:(?P<whole>{_NUMBER})(?:\.(?P<frac>\d+))?|(?<!\.)\.(?P<lead>\d+))"
)
# ".22 rifle", "a .38." and "hit .300" are said "twenty-two", "thirty-eight" and "three
# hundred", not "point two two".
_CALIBER_WORDS = frozenset(
    (
        "caliber calibre cal rifle rifles pistol pistols revolver revolvers automatic magnum "
        "special bullet bullets cartridge cartridges round rounds shell shells slug slugs colt"
    ).split()
)
_BATTING_WORDS = frozenset({"hit", "hits", "hitting", "batted", "batting"})
# Words after a three-digit average: "a .300 hitter", "a .500 season".
_BATTING_AFTER = frozenset({"hitter", "hitters", "batter", "batters", "season"})
# Calibers said on their own, after "a" or "the": "He drew a .38.", but "I'd give it a .75."
# is "point seven five".
_CALIBERS = frozenset(
    "22 25 30 32 36 38 40 41 44 45 50 58 69 223 243 270 303 308 357 380 410 454".split()
)
# Words before "32d" that make it need the same sign as "2d" to be an old ordinal: a span of
# time, where "d" is days ("Valid for 32d only", "within 22d"; after it, "ago" does: "Updated
# 32d ago"), and "a", which an ordinal hardly ever has ("a 32d embedding").
_NOT_ON_ITS_OWN = frozenset(
    "for within every after over past last next in about around a an".split()
)


def _decades(text: str) -> str:
    def full(match: re.Match[str]) -> str:
        century, decade = int(match["century"]), int(match["decade"])
        if decade == 0:
            return "two thousands" if century == 20 else f"{cardinal(century)} hundreds"
        return f"{cardinal(century)} {_plural_tens(decade * 10)}"

    def short(match: re.Match[str]) -> str:
        return _plural_tens(int(match["decade"]) * 10)

    text = _DECADE.sub(full, text)
    return _SHORT_DECADE.sub(short, text)


def _next_word(text: str, end: int) -> str:
    found = _NEXT_WORD.match(text, end)
    return found.group(1).lower() if found else ""


def _is_plural(word: str) -> bool:
    """True for "horses", "articles" and "sheep", which a count comes before; not "census",
    "crisis" or "was"."""
    if word in _PLURAL_WITHOUT_S:
        return True
    return word.endswith("s") and not word.endswith(("ss", "us", "is")) and word not in _NOT_PLURAL


def _names_the_next_word(text: str, match: re.Match[str]) -> bool:
    """True for "the 1860 election": after "the", before one thing, in lowercase."""
    start = match.start()
    if _THE_BEFORE.search(text, max(0, start - 10), start) is None:
        return False
    found = _NEXT_WORD.match(text, match.end())
    word = found.group(1) if found else ""
    return word.islower() and not _is_plural(word) and word not in _NOT_NAMED_BY_A_YEAR


def _is_dateline(text: str, match: re.Match[str]) -> bool:
    """True for "London, 1888." closing a letter or a preface: the year ends the paragraph,
    after a capitalised word and a comma, and it is the paragraph's only number (an index's
    "Zest, 1234" ends a run of page numbers)."""
    start = match.start()
    return (
        _DATELINE_BEFORE.search(text, max(0, start - 40), start) is not None
        and _DATELINE_AFTER.fullmatch(text, match.end()) is not None
        and _A_NUMBER.search(text, 0, start) is None
    )


def _is_year_context(text: str, match: re.Match[str]) -> bool:
    start, end = match.start(), match.end()
    # Only a little way back, so a paragraph full of numbers (an index) takes time in
    # proportion to its length.
    before = text[max(0, start - 40) : start]
    previous = _before_word(before, len(before))
    spaced = before.endswith(" ") or start == 0
    if _next_word(text, end) in _QUANTITY_WORDS:
        return False
    if _ERA_AFTER.match(text, end) or _ERA_BEFORE.search(text, max(0, start - 20), start):
        return True
    if _PUBLISHED_BEFORE.search(text, max(0, start - 30), start):
        return not _is_plural(_next_word(text, end))  # but "He published 1236 articles"
    if _is_dateline(text, match) or _names_the_next_word(text, match):
        return True
    if not spaced:
        return False
    if previous.lower() in _YEAR_BEFORE and re.search(r"[^\W\d_]\s*$", before):
        return True
    of_context = re.search(r"([^\W\d_]+)\s+of\s*$", before)
    return bool(of_context and of_context.group(1).lower() in _YEAR_AFTER_OF)


def _linked_year(text: str, match: re.Match[str], last_end: int, last_year: int) -> bool:
    """True if the year at ``match`` is linked to the year before it, which ended at
    ``last_end``: "1914 and 1918", "1860, 1861, and 1872". A comma alone links only a later
    year that counts nothing, so "in 1860, 1500 horses", "in 1860, 1870 men" and "In 1850,
    1900 sheep" are counts."""
    if match.start() - last_end > 12:
        return False
    between = text[last_end : match.start()]
    words = between.replace(",", " ").split()
    if words:
        return len(words) == 1 and words[0].lower() in _YEAR_LINKS
    next_word = _next_word(text, match.end())
    counted = next_word in _QUANTITY_WORDS or _is_plural(next_word)
    return "," in between and int(match["y"]) > last_year and not counted


def _years(text: str) -> str:
    def year_range(match: re.Match[str]) -> str:
        first = int(match["a"])
        second_text = match["b"]
        if _next_word(match.string, match.end()) in _QUANTITY_WORDS:
            return match.group(0)
        if len(second_text) == 4:
            second = int(second_text)
            if not (1000 <= second <= 2099 and second > first):
                return match.group(0)
            return f"{year(first)} to {year(second)}"
        short = int(second_text)
        if short <= first % 100:
            return match.group(0)
        spoken = f"oh {_ONES[short]}" if short < 10 else cardinal(short)
        return f"{year(first)} to {spoken}"

    text = _YEAR_RANGE.sub(year_range, text)

    # Single years, left to right: the second year of "between 1914 and 1918" counts too, and
    # so does every later year of "in 1860, 1861, and 1872".
    pieces: list[str] = []
    cursor = 0
    last_year_end, last_year = -1, 0
    for match in _YEAR.finditer(text):
        linked = last_year_end >= 0 and _linked_year(text, match, last_year_end, last_year)
        if linked or _is_year_context(text, match):
            pieces.append(text[cursor : match.start()])
            pieces.append(year(int(match["y"])))
            cursor = match.end()
            last_year_end, last_year = match.end(), int(match["y"])
    pieces.append(text[cursor:])
    return "".join(pieces)


def _is_old_ordinal(match: re.Match[str], number: int) -> bool:
    """True if "2d", "3d" or "22d" is an ordinal, as in old American books ("the 2d
    Regiment"). Not a label ("Section 2d") or three-dimensional ("a 3d model"). "22d" and
    "43d" are ordinals unless a word next to them gives a span of time ("Valid for 32d only",
    "32d ago", where "d" is days), "a" comes before them ("a 32d embedding") or a "#" is
    glued to them ("#22d"); then, like "2d" and "3d" always, they need a sign
    (:func:`_says_old_ordinal`). Pence ("cost 3d.") were said before this."""
    text, start, end = match.string, match.start(), match.end()
    previous = _word_before(text, start)
    if not _is_old_ordinal_number(number) or _is_label(previous):
        return False
    following = _next_word(text, end)
    if following in _DIMENSION_WORDS or following == "ago":
        return False
    # "22d" is an ordinal on its own, except after a word like "for" or "a", or glued to a "#"
    # ("#22d" is a colour).
    if number > 3 and previous.lower() not in _NOT_ON_ITS_OWN and text[start - 1 : start] != "#":
        return True
    return _says_old_ordinal(text, start, end)


def _ordinals(text: str) -> str:
    pieces: list[str] = []
    cursor = 0
    for match in _ORDINAL.finditer(text):
        number = int(match["n"].replace(",", ""))
        if match["old"] and not _is_old_ordinal(match, number):
            continue
        pieces.append(text[cursor : match.start()])
        pieces.append(ordinal(number))
        cursor = match.end()
        # "On the 3d. he left" is "On the third he left": the full stop of "3d." ends no
        # sentence when a small letter comes next, so it goes. Before a capital or at the end
        # of the paragraph it stays ("We met on the 3d.").
        if match["old"] and _word_after_stop(text, cursor) is not None:
            cursor += 1
    pieces.append(text[cursor:])
    return "".join(pieces)


def _fraction_words(numerator: int, denominator: int) -> str:
    if denominator == 2:
        return "one half" if numerator == 1 else f"{cardinal(numerator)} halves"
    if denominator == 4:
        return f"{cardinal(numerator)} {'quarter' if numerator == 1 else 'quarters'}"
    return f"{cardinal(numerator)} {ordinal(denominator)}{'' if numerator == 1 else 's'}"


def _is_fraction_here(text: str, match: re.Match[str], numerator: int, denominator: int) -> bool:
    """True if ``a/b``, whose denominator is too big to be a fraction everywhere, is one here
    rather than a date: before a unit ("7/16 inch"), before "of" or after a word like "about"
    or "a" ("5/12 of the land", "a 3/16 bit") unless a word like "on" comes before it, or with
    an inch-size denominator and no word like "on" before it ("3/16"). Otherwise "on 12/25",
    "On 12/25 of that year" and "5/12 was" stay dates."""
    after = _UNIT_AFTER.match(text, match.end())
    word_after = after["word"].lower() if after is not None else ""
    if word_after in _FRACTION_UNITS and word_after != "of":
        return True
    if word_after == "in" and after is not None and after["dot"]:  # "7/16 in."
        return True
    before = text[max(0, match.start() - 24) : match.start()]
    found = _WORD_JUST_BEFORE.search(before)
    previous = found["word"].lower() if found else ""
    if previous in _DATE_BEFORE and numerator <= 12 and _valid_day(denominator):
        return False  # "On 12/25 of that year": a word like "on" outweighs "of"
    if word_after == "of":
        return True
    if denominator > _MAX_DENOMINATOR:
        return False
    if previous in _FRACTION_BEFORE or _OPERATOR_BEFORE.search(before):
        return True
    return denominator in _INCH_DENOMINATORS


def _apart(text: str, start: int, end: int, spoken: str) -> str:
    """``spoken`` as a word of its own where it replaces ``text[start:end]``: "R2½" is "R2 one
    half", not "R2one half". A character before it that is replaced too ("½½", "①②") gets
    its own space after."""
    previous = text[start - 1] if start > 0 else ""
    if previous.isalnum() and previous not in _VULGAR and previous not in _ENCLOSED:
        spoken = " " + spoken
    if end < len(text) and text[end].isalnum():
        spoken += " "
    return spoken


def _fraction_slashes(text: str) -> str:
    """Fractions written with the fraction slash, in words: "3⁄2" is "three halves", "11⁄16"
    "eleven sixteenths", "1⁄30" "one thirtieth" and "3 1⁄2" "three and a half". With a
    denominator of 0, 1 or more than 100 (but 1000), or a numerator of 10 or more that is
    bigger than it, "over" reads better: "355⁄113" is "three hundred fifty-five over one
    hundred thirteen", "200⁄4" "two hundred over four". This runs first, so no other rule
    reads part of one as something else (a date, a year, a number grouped with spaces)."""

    def replace(match: re.Match[str]) -> str:
        numerator, denominator = int(match["n"]), int(match["d"])
        if (
            denominator < 2
            or (denominator > 100 and denominator not in _DECIMAL_DENOMINATORS)
            or numerator >= max(10, denominator + 1)
        ):
            spoken = f"{spoken_number(match['n'])} over {spoken_number(match['d'])}"
        else:
            spoken = _fraction_words(numerator, denominator)
        if match["w"] and 0 < numerator < denominator:
            joined = "a half" if (numerator, denominator) == (1, 2) else spoken
            spoken = f"{spoken_number(match['w'])} and {joined}"
        elif match["w"]:
            spoken = f"{spoken_number(match['w'])} {spoken}"
        return _apart(match.string, match.start(), match.end(), spoken)

    return _FRACTION_SLASH.sub(replace, text)


def _fractions(text: str) -> str:
    def vulgar(match: re.Match[str]) -> str:
        numerator, denominator = _VULGAR[match["f"]]
        spoken = _fraction_words(numerator, denominator)
        if match["w"]:
            joined = "a half" if (numerator, denominator) == (1, 2) else spoken
            spoken = f"{spoken_number(match['w'])} and {joined}"
        return _apart(match.string, match.start(), match.end(), spoken)

    def mixed(match: re.Match[str]) -> str:
        numerator, denominator = int(match["n"]), int(match["d"])
        if not (0 < numerator < denominator <= _MAX_DENOMINATOR):
            return match.group(0)
        joined = (
            "a half"
            if (numerator, denominator) == (1, 2)
            else _fraction_words(numerator, denominator)
        )
        return f"{spoken_number(match['w'])} and {joined}"

    def simple(match: re.Match[str]) -> str:
        numerator, denominator = int(match["n"]), int(match["d"])
        if not 0 < numerator < denominator:
            return match.group(0)
        possible = denominator <= _MAX_DENOMINATOR or denominator in _DECIMAL_DENOMINATORS
        if (
            denominator <= _ALWAYS_A_FRACTION
            or (possible and match["suffix"])  # "2/3rds", "1/16th"
            or (possible and _is_fraction_here(match.string, match, numerator, denominator))
        ):
            return _fraction_words(numerator, denominator)
        return match.group(0)

    text = _VULGAR_FRACTION.sub(vulgar, text)
    text = _MIXED_FRACTION.sub(mixed, text)
    return _FRACTION.sub(simple, text)


# After "^", a root as written or in words (_root), or a hyperbolic function, or in a function's
# bracket ("cosh(3/2)"). Not "at the root of 9/11".
_IN_A_FORMULA = re.compile(
    r"(?:\^|[\u221a-\u221c]\s?|\b(?:square|cube|fourth) root of |\broot \w of "
    r"|\bhyperbolic (?:co)?(?:sine|tangent|secant) )[(\[{]?[-\u2212]?$"
    rf"|(?<!{A_LETTER})(?:{_FUNCTIONS})[(\[{{][-\u2212]?$"
)


def _slashed_numbers(text: str) -> str:
    """12/25 and 12/25/2020 are dates (month first); any other ``a/b`` says "a slash b", and
    so does one in a power ("p^3/27", p cubed over 27; "x^-3/2", "x^(3/2)"), under a root
    ("\u221a3/2", "\u221a(3/2)") or after a hyperbolic function ("sinh(3/2)")."""

    def replace(match: re.Match[str]) -> str:
        first, second, third = match["a"], match["b"], match["c"]
        month, day = int(first), int(second)
        before = match.string[max(0, match.start() - 24) : match.start()]
        in_a_formula = _IN_A_FORMULA.search(before) is not None
        is_date = (
            not in_a_formula
            and len(first) <= 2
            and len(second) <= 2
            and 1 <= month <= 12
            and _valid_day(day)
        )
        if is_date and third is None:
            return f"{MONTHS[month - 1]} {ordinal(day)}"
        if is_date and third is not None and len(third) == 4:
            return f"{MONTHS[month - 1]} {ordinal(day)}, {year(int(third))}"
        parts = [spoken_number(part) for part in (first, second, third) if part is not None]
        return " slash ".join(parts)

    return _SLASHED.sub(replace, text)


def _phone_numbers(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        local = match["local"]
        if local is not None:
            # A range never starts a number with 0; a phone number may: 555-0123.
            leading_zero = "0" in (local[0], local[4])
            before = match.string[max(0, match.start() - 40) : match.start()]
            after = _NEXT_WORD.match(match.string, match.end())
            counted = after is not None and after.group(1).lower() in _QUANTITY_WORDS
            if not leading_zero and (counted or _PHONE_BEFORE.search(before) is None):
                return local  # a range, for _ranges: "500-1000 feet", "number was 500-1000 men"
        groups = re.findall(r"\d+", match.group(0))
        return ", ".join(digit_words(group) for group in groups)

    return _PHONE.sub(replace, text)


def _ranges(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        first, second = match["a"], match["b"]
        if first.startswith("0") or second.startswith("0"):
            return match.group(0)
        start, end, string = match.start(), match.end(), match.string
        if _DASH_BEFORE.search(string, max(0, start - 4), start) or _DASH_AFTER.match(string, end):
            return match.group(0)  # "1-2-3" is no range: its numbers are said one by one
        if int(first.replace(",", "")) >= int(second.replace(",", "")):
            return match.group(0)
        return f"{spoken_number(first)} to {spoken_number(second)}"

    return _RANGE.sub(replace, text)


def _leading_point(match: re.Match[str]) -> str:
    """``".5"`` -> "point five". A caliber or a batting average is said as a whole number:
    ".22 rifle" -> "twenty-two rifle", "a .357." -> "a three fifty-seven.", "a .300 hitter" ->
    "a three hundred hitter"."""
    digits = match["lead"]
    following = _next_word(match.string, match.end())
    previous = _word_before(match.string, match.start()).lower()
    caliber = (
        following in _CALIBER_WORDS
        or previous in _BATTING_WORDS
        or (len(digits) == 3 and following in _BATTING_AFTER)
        # "He drew a .38.", but not "I'd give it a .75.".
        or (
            previous in _ORDINAL_DETERMINERS | {"a", "an"} and not following and digits in _CALIBERS
        )
    )
    if not caliber or len(digits) not in (2, 3) or digits.startswith("0"):
        return _point(digits)
    if len(digits) == 3:
        hundreds, rest = int(digits[0]), int(digits[1:])
        return f"{_ONES[hundreds]} " + ("hundred" if rest == 0 else _minutes(rest))
    return cardinal(int(digits))


def _numbers(text: str) -> str:
    text = _MINUS.sub("minus ", text)

    def replace(match: re.Match[str]) -> str:
        if match["lead"]:
            spoken = _leading_point(match)
        else:
            spoken = spoken_number(match["whole"], match["frac"])
        following = match.string[match.end() : match.end() + 1]
        # "5km" is "five km", not "fivekm".
        return spoken + " " if following.isalpha() else spoken

    return _PLAIN_NUMBER.sub(replace, text)


# --- Numbers written in other ways ----------------------------------------------------------

# Thousands grouped with spaces ("10 000"), ordinary, thin or no-break ones, up to the
# trillions. A longer run of three-digit groups is a table of numbers, not one number.
_GROUP_SPACES = "\u00a0\u2007\u2009\u202f"  # no-break, figure, thin and narrow no-break
_SPACE_GROUPED = re.compile(
    rf"(?<![\w.,/{_GROUP_SPACES}])(?<!\d[ {_GROUP_SPACES}])"
    rf"\d{{1,3}}(?:[ {_GROUP_SPACES}]\d{{3}}){{1,4}}"
    rf"(?![\w/]|-[^\W\d_]|[.,]\d|[ {_GROUP_SPACES}]\d)"
)
# What may come right before a number grouped with ordinary spaces: a word, a currency sign,
# one of these, or nothing. In "...the Roman roads. 89 891 The use" (a footnote mark, then the
# note's number), 89 891 isn't eighty-nine thousand.
_BEFORE_SPACE_GROUPS = ",;:([\u2014\u2013$£€¥\"'\u201c\u2018-\u2212+~"
# Ranges: "86-96 243-248" is two page ranges, but "10 000-20 000" is one range of grouped
# numbers. A number grouped with ordinary spaces next to a range's dash is one only if the
# number on the dash's other side is grouped too.
_GROUPED = rf"\d{{1,3}}(?:[ {_GROUP_SPACES}]\d{{3}})+"
_DASH_BEFORE = re.compile(r"\d\s?[-\u2013]\s?$")
_GROUPED_DASH_BEFORE = re.compile(rf"(?<![\d{_GROUP_SPACES}]){_GROUPED}\s?[-\u2013]\s?$")
_DASH_AFTER = re.compile(r"\s?[-\u2013]\s?\d")
_GROUPED_DASH_AFTER = re.compile(rf"\s?[-\u2013]\s?{_GROUPED}(?!\d)")


def _is_one_spaced_number(text: str, match: re.Match[str]) -> bool:
    """True if the digits grouped with ordinary spaces at ``match`` are one number ("The
    10 000 men") rather than several that happen to have spaces between them: after a full
    stop, a day and a year after a month ("his accession, June 16 632"), next to a range of
    numbers that aren't grouped ("p. 86-96 243-248"), a footnote mark and its note's number
    ("Jerusalem, 3 311 they", "Othman: 42 421 he"), or numbers counted one by one ("Rooms
    101 102 103")."""
    start, end = match.start(), match.end()
    index = start
    while index > 0 and text[index - 1].isspace():
        index -= 1
    previous = text[index - 1] if index > 0 else ""
    if previous and not (previous.isalpha() or previous in _BEFORE_SPACE_GROUPS):
        return False
    groups = re.split(rf"[ {_GROUP_SPACES}]", match.group(0))
    window = max(0, start - 24)
    if (
        len(groups) == 2
        and _valid_day(int(groups[0]))
        and not groups[1].startswith("0")  # no year does: "In May 10 000 men marched"
        and _MONTH_BEFORE.search(text, window, start)
    ):
        return False  # a day and a year
    if _DASH_BEFORE.search(text, max(0, start - 3), start) and not _GROUPED_DASH_BEFORE.search(
        text, window, start
    ):
        return False
    if _DASH_AFTER.match(text, end) and not _GROUPED_DASH_AFTER.match(text, end):
        return False
    # A footnote mark and its note's number, as Milman's edition of Gibbon prints them.
    if len(groups) == 2 and groups[1].startswith(groups[0]):
        return False
    values = [int(group) for group in groups]
    return not (len(groups[0]) == 3 and all(b == a + 1 for a, b in pairwise(values)))


def _grouped_numbers(text: str) -> str:
    """Thousands grouped with spaces: "10 000" -> "10,000", which _numbers says."""

    def replace(match: re.Match[str]) -> str:
        number = match.group(0)
        if " " in number and not _is_one_spaced_number(match.string, match):
            return number
        return re.sub(rf"[ {_GROUP_SPACES}]", ",", number)

    return _SPACE_GROUPED.sub(replace, text)


# Three or more numbers joined by full stops. With three digits in every group after the first
# they are thousands, grouped the European way ("1.000.000" -> "one million"); otherwise a
# version or a section number, said with "point" ("2.3.4" -> "two point three point four").
# Four numbers from 0 to 255 with no leading zero are a network address, said with "point"
# too ("192.168.100.200"): a group of thousands is "000" or "050" as often as not.
_DOTTED_CHAIN = re.compile(rf"{_NOT_AFTER}\d+(?:\.\d+){{2,}}(?![\w]|[.,]\d)")
_ADDRESS_PART = re.compile(r"0|[1-9]\d{0,2}")


def _is_network_address(groups: list[str]) -> bool:
    return len(groups) == 4 and all(
        _ADDRESS_PART.fullmatch(group) and int(group) <= 255 for group in groups
    )


def _dotted_numbers(text: str) -> str:
    """ "Version 2.3.4" -> "Version two point three point four", "1.000.000" -> "one million"."""

    def replace(match: re.Match[str]) -> str:
        groups = match.group(0).split(".")
        thousands = len(groups[0]) <= 3 and all(len(group) == 3 for group in groups[1:])
        if thousands and not _is_network_address(groups):
            return spoken_number(",".join(groups))
        return " point ".join(spoken_number(group) for group in groups)

    return _DOTTED_CHAIN.sub(replace, text)


_DEGREE_SIGNS = {"\u2103": "degrees Celsius", "\u2109": "degrees Fahrenheit"}  # ℃ ℉
_DEGREE_SIGN = re.compile(f"[{''.join(_DEGREE_SIGNS)}]")
# A prime (U+2032) or double prime (U+2033) after a number: feet and inches, or minutes and
# seconds of arc after degrees. eSpeak says neither mark, so 5 feet 10 inches was "five ten".
# The second number of a size like 3″x5″ may follow its "x".
_PRIME = re.compile(
    r"(?:(?<![\w.,/])|(?<=[\u2032\u2033][xX]))"
    rf"(?P<n>\d+(?:[.,/]\d+)*[{_VULGAR_CHARACTERS}]?|[{_VULGAR_CHARACTERS}])"
    r"\s?(?P<mark>[\u2032\u2033])"
)
_PROPER_FRACTION = re.compile(r"(?P<n>\d+)/(?P<d>\d+)")
# Right after a degree, or a degree and minutes, primes are an angle's.
_ANGLE_BEFORE = re.compile(r"°\s*(?:\d+(?:\.\d+)?\s?['\u2032]\s*)?$")
_PRIME_UNITS = {
    ("\u2032", False): ("foot", "feet"),
    ("\u2033", False): ("inch", "inches"),
    ("\u2032", True): ("minute", "minutes"),
    ("\u2033", True): ("second", "seconds"),
}
# A prime (U+2032) after a letter, as in f-prime-of-x ("f\u2032(x)"), "y\u2032 = 2x" and the
# points "P\u2032" and "OQ\u2032", is read "prime": eSpeak says nothing for it, so "f\u2032(x)"
# was "f x". Two primes (U+2033) are "double prime" and three (U+2034) "triple prime". Only
# after a lone letter or two or three capitals, not after a longer word ("the boys\u2032
# toys"), and not before a letter, where the mark is an apostrophe ("O\u2032Brien"), unless
# that letter has a prime of its own ("P\u2032T\u2032"). Not after a lone "o", "i" or "I"
# either, which verse elides that way ("o\u2032 the"), and not after a letter that opens with a
# prime, which is a quotation mark there ("\u2032n\u2032", "the letter \u2032x\u2032"). An "a"
# is primed: in maths "a\u2032 is greater than c\u2032" is common, and Scots "a\u2032 the" rare.
_PRIMES = "\u2032\u2033\u2034"
_LETTER_PRIME = re.compile(
    rf"(?<![^\W\d_'\u2019])(?P<base>[^\W\d_]|[A-Z]{{2,3}})(?P<marks>[{_PRIMES}]{{1,3}})"
    rf"(?=[^\W\d_][{_PRIMES}]|(?![^\W\d_]|[{_PRIMES}]))"
)
_PRIME_COUNTS = {"\u2032": 1, "\u2033": 2, "\u2034": 3}
_PRIME_NAMES = {1: "prime", 2: "double prime", 3: "triple prime"}
_NOT_PRIMED = frozenset({"o", "i", "I"})


def _letter_prime(match: re.Match[str]) -> str:
    base = match["base"]
    count = sum(_PRIME_COUNTS[mark] for mark in match["marks"])
    if not base.isalpha() or base in _NOT_PRIMED or count not in _PRIME_NAMES:
        return match.group(0)
    start = match.start()
    if (
        start
        and match.string[start - 1] in _PRIMES
        and not match.string[start - 2 : start - 1].isalpha()
    ):
        return match.group(0)  # a quotation mark: "rock \u2032n\u2032 roll"
    following = match.string[match.end() : match.end() + 1]
    space = " " if following.isalnum() or (following and following in _OPENERS) else ""
    return f"{base} {_PRIME_NAMES[count]}{space}"


def _degrees_and_primes(text: str) -> str:
    """Say the signs eSpeak skips: "5℃" -> "5 degrees Celsius", a prime or double prime
    after a number as feet and inches, or after degrees as minutes and seconds, and one after
    a letter as "prime": "f\u2032(x)" -> "f prime (x)"."""

    def prime(match: re.Match[str]) -> str:
        following = match.string[match.end() : match.end() + 1]
        if match["mark"] == "\u2032" and following.isalpha():
            return match.group(0)  # an apostrophe: "the 1860\u2032s"
        before = match.string[max(0, match.start() - 16) : match.start()]
        angle = _ANGLE_BEFORE.search(before) is not None
        one, many = _PRIME_UNITS[match["mark"], angle]
        number = match["n"]
        fraction = _PROPER_FRACTION.fullmatch(number)
        # One, or less than one: "1″" is "1 inch", and so are "5/16″" and "½″"
        # ("five sixteenths inch"); "1½″" is "inches".
        single = number == "1" or number in _VULGAR
        if fraction is not None and int(fraction["n"]) < int(fraction["d"]):
            single = True
        spoken = f"{number} {one if single else many}"
        return _apart(match.string, match.start(), match.end(), spoken)

    def degrees(match: re.Match[str]) -> str:
        spoken = _DEGREE_SIGNS[match.group(0)]
        return _apart(match.string, match.start(), match.end(), spoken)

    text = _PRIME.sub(prime, text)
    if any(mark in text for mark in _PRIMES):
        text = _LETTER_PRIME.sub(_letter_prime, text)
    return _DEGREE_SIGN.sub(degrees, text)


# --- Powers ---------------------------------------------------------------------------------

# Superscript digits, as some books write a power ("10⁶", "x²"), and the superscript minus of a
# negative one ("10⁻⁶"). eSpeak reads the digits as a number of their own ("ten six"), and says
# nothing for the minus or for the digits after it: "10⁻⁶" was just "ten".
_SUPERSCRIPT_DIGITS = "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
_FROM_SUPERSCRIPT = str.maketrans(_SUPERSCRIPT_DIGITS, "0123456789")
# A power right after what it raises: "^" and a whole number, as the PDF reader writes an
# exponent ("10^6", "x^2", "(a + b)^2", "cos^2 x"), or superscript digits ("10⁶", "x²"). Not
# before a slash ("p^3/27", "x^1/2", "3¹/³"), where the power may or may not take in the
# fraction, so those read as before; not before a decimal point; and not superscripts before
# a sign, which is an ion's charge ("O²⁻"), or before subscripts, a fraction's ("⁹⁄₁₃").
# The guards look past the whole exponent: a digit is not allowed after it either, so the
# match can't give back digits to dodge them ("x^13/2" is never "x to the power of one" and
# "3/2"). Superscripts don't start in the middle of a run of them.
# A caret may also follow a full stop: the PDF reader keeps "3 m.² more" as "3 m.^2 more".
# _can_be_raised takes it only after a unit (_UNIT_AND_FULL_STOP), not "Mr.^2" or "etc.^2".
_CARET_POWER = re.compile(
    r"(?:(?<=[^\W_]|[)\]}])|(?<=[^\W\d_]\.))"
    r"\^(?P<minus>[-\u2212])?(?P<n>\d+)(?![\d/\u2044]|[.,]\d)"
)
_RAISED_POWER = re.compile(
    rf"(?<![{_SUPERSCRIPT_DIGITS}])(?<=[^\W_]|[)\]}}])(?P<minus>\u207b)?"
    rf"(?P<n>[{_SUPERSCRIPT_DIGITS}]+)"
    rf"(?![{_SUPERSCRIPT_DIGITS}\u207a\u207b/\u2044\u2080-\u2089]|[.,]\d)"
)
_A_POWER = re.compile(rf"\^|[{_SUPERSCRIPT_DIGITS}]")
# An abbreviated unit of length and its full stop, the only ones the PDF reader raises to a
# power ("3 m.^2 more", "40 in.^2,").
_UNIT_AND_FULL_STOP = re.compile(r"(?<![\w.])(?i:mm|cm|dm|km|ft|yd|mi|nm|in|m|[\u00b5\u03bc]m)\.$")
# A year right before a raised number, or a year in brackets: "1905¹" or the PDF reader's
# "1905^1" is a year and its note in a book whose notes are at the back, so it reads as before,
# a number too many.
_YEAR_BEFORE_A_POWER = re.compile(r"(?<![\d.,])(?:1\d{3}|20\d{2})[)\]]?$")
# Where a letter before superscript digits is a word of its own, not a letter of one: after
# these, "it's¹", "U.S¹" and "e-mail¹" end in a word and its note marker.
_IN_A_WORD = "'\u2019.-\u2010\u2011"


_CLOSING_BRACKETS = {")": "(", "]": "[", "}": "{"}
# A word in brackets: three letters in a row ("(in his diary)", "(see above)"), more than a
# letter or two of maths ("(a + b)", "(2πr)") has.
_A_WORD = re.compile(r"[^\W\d_]{3}")


def _words_in_brackets(text: str, close: int) -> bool:
    """Whether the brackets that close at ``close`` hold a word, or can't be matched within
    a line's length. Either way a superscript after them reads as a note marker."""
    opening, depth = _CLOSING_BRACKETS[text[close]], 0
    for index in range(close - 1, max(-1, close - 81), -1):
        character = text[index]
        if character == text[close]:
            depth += 1
        elif character == opening:
            if depth == 0:
                return _A_WORD.search(text, index + 1, close) is not None
            depth -= 1
    return True


def _can_be_raised(text: str, start: int, digits: str, *, caret: bool, minus: bool) -> bool:
    """Whether what ends at ``start`` can be raised to the power there: a number ("10⁶"),
    a closing bracket ("(a + b)²") or a letter, but not a year ("1905¹", "(1905)¹").

    Before "^", which the PDF reader writes only for an exponent, any letter ("cos^2 x") or a
    unit's full stop ("3 m.^2"), but a power of one only after a lone letter ("x^1"): after a
    word, "USA^1", it is a note. After any other full stop ("Mr.^2", "etc.^2") it reads as
    before.
    Before superscript digits, only a letter on its own ("x²", "2x²"): after a word they are
    a note marker ("Paris¹"), and so after the pronoun "I" and the "s" of "1990s¹". A
    superscript one is a marker too ("page 45¹"): a power of one is seldom written that way.
    So are superscripts after brackets with a word in them ("(in his diary)²"), unlike
    "(a + b)²". A minus is never a marker's, so with one, anything is raised ("ms⁻¹",
    "10⁻⁶")."""
    if caret and text[start - 1] == ".":
        return _UNIT_AND_FULL_STOP.search(text, max(0, start - 4), start) is not None
    if minus:
        return True
    if _YEAR_BEFORE_A_POWER.search(text, max(0, start - 6), start) is not None:
        return False
    if not caret and digits == "1":
        return False
    before = text[start - 1]
    if before in ")]}":
        return caret or not _words_in_brackets(text, start - 1)
    if before.isdecimal():
        return True
    if not before.isalpha():
        return False
    previous = text[start - 2] if start > 1 else ""
    if caret:
        return digits != "1" or not previous.isalpha()
    if previous.isalpha() or (previous and previous in _IN_A_WORD) or before == "I":
        return False
    return not (previous.isdecimal() and before in "sd")  # "1990s¹", "the 2d¹"


# A hyperbolic function that stays as written (_has_functions), whose power is still said.
_A_NAME_BEFORE = re.compile(rf"(?<!{A_LETTER})(?:{'|'.join(sorted(_SAID_RIGHT_ALREADY))})$")


def _power_words(digits: str, minus: bool) -> str:
    """ "2" -> "squared", "3" -> "cubed", "6" -> "to the power of six"."""
    if not minus and digits == "2":
        return "squared"
    if not minus and digits == "3":
        return "cubed"
    return "to the power of " + ("minus " if minus else "") + spoken_number(digits)


def _powers(text: str) -> str:
    """Say a power: "x^2" -> "x squared", "10^6" -> "10 to the power of six", "10⁻⁶" -> "10
    to the power of minus six", "(a + b)²" -> "(a + b) squared". The power is said in words
    here, so no later rule reads its number as a date, a fraction or part of a range."""
    if _A_POWER.search(text) is None:
        return text  # most paragraphs
    text = _UNIT_POWER.sub(_unit_power, text)

    def replace(match: re.Match[str], caret: bool) -> str:
        minus = match["minus"] is not None
        digits = match["n"].translate(_FROM_SUPERSCRIPT)
        text, start = match.string, match.start()
        if not _can_be_raised(text, start, digits, caret=caret, minus=minus) and (
            digits == "1"
            or _A_NAME_BEFORE.search(text, max(0, start - 7), start) is None
            or not _is_a_power(text, match.end())
        ):
            return match.group(0)
        following = match.string[match.end() : match.end() + 1]
        space = " " if following.isalnum() or (following and following in _OPENERS) else ""
        return f" {_power_words(digits, minus)}{space}"

    text = _CARET_POWER.sub(lambda match: replace(match, caret=True), text)
    return _RAISED_POWER.sub(lambda match: replace(match, caret=False), text)


# Numbers in a circle or brackets, or with a full stop, as one character: ① ⑴ ⒈ ❶ ➀ ➊ ⓫ ⓵ ⓿
# ㉑ ㊱. eSpeak says none of them. They become plain digits, which _ranges and _numbers say.
_ENCLOSED_RANGES = (
    (0x2460, 0x249B),  # ①-⑳, ⑴-⒇, ⒈-⒛
    (0x24EA, 0x24FF),  # ⓪, ⓫-⓴, ⓵-⓾, ⓿
    (0x2776, 0x2793),  # ❶-❿, ➀-➉, ➊-➓
    (0x3251, 0x325F),  # ㉑-㉟
    (0x32B1, 0x32BF),  # ㊱-㊿
)
_ENCLOSED = {
    chr(code): str(int(unicodedata.numeric(chr(code))))
    for first, last in _ENCLOSED_RANGES
    for code in range(first, last + 1)
}
_ENCLOSED_NUMBER = re.compile(f"[{''.join(_ENCLOSED)}]")


def _enclosed_numbers(text: str) -> str:
    """Enclosed numbers as digits: "step ①" -> "step 1", "⑴⑵" -> "1 2"."""

    def replace(match: re.Match[str]) -> str:
        digits = _ENCLOSED[match.group(0)]
        return _apart(match.string, match.start(), match.end(), digits)

    return _ENCLOSED_NUMBER.sub(replace, text)


# --- Units ----------------------------------------------------------------------------------

# Unit abbreviations said in full after a number: abbreviation -> (one, more than one). "in"
# only with its full stop ("5 in.") or before a power ("40 in²"), since in "5 in the house" it
# is the word "in". "mi" likewise ("3 mi.", "3 mi²"), and "m" only before a power ("5 m³"),
# since "5 m" may be minutes or millions too, and not where it is a letter in algebra, as in
# "2m² + 3m" and "9 m² = 81" (_m_is_a_letter). "st." is
# stone ("9 st. 4 lb."), only with a space and its full stop, since "1st." is an ordinal.
_UNITS = {
    "ft": ("foot", "feet"), "in": ("inch", "inches"), "yd": ("yard", "yards"),
    "yds": ("yard", "yards"), "oz": ("ounce", "ounces"), "lb": ("pound", "pounds"),
    "lbs": ("pound", "pounds"), "cwt": ("hundredweight", "hundredweight"),
    "doz": ("dozen", "dozen"), "gal": ("gallon", "gallons"), "qt": ("quart", "quarts"),
    "pt": ("pint", "pints"),
    "tsp": ("teaspoon", "teaspoons"), "tbsp": ("tablespoon", "tablespoons"),
    "km": ("kilometre", "kilometres"), "cm": ("centimetre", "centimetres"),
    "mm": ("millimetre", "millimetres"), "kg": ("kilogram", "kilograms"),
    "mg": ("milligram", "milligrams"), "ml": ("millilitre", "millilitres"),
    "mph": ("mile per hour", "miles per hour"),
    "kph": ("kilometre per hour", "kilometres per hour"),
    "km/h": ("kilometre per hour", "kilometres per hour"), "hp": ("horsepower", "horsepower"),
    "st": ("stone", "stone"), "mi": ("mile", "miles"), "m": ("metre", "metres"),
}  # fmt: skip
_UNIT_NAMES = "|".join(re.escape(unit) for unit in sorted(_UNITS, key=len, reverse=True))
_ABBREVIATED_UNIT_AFTER = re.compile(rf"\s?(?P<unit>{_UNIT_NAMES})(?P<dot>\.?)(?![\w/])")
_FRACTION_CHARACTERS = "".join(_VULGAR)
# "5", "1,250", "2.5", "1½", "1 1/2", "½" and "3/4": an amount, before a unit.
_AMOUNT = (
    rf"(?<![\w.,/])(?P<amount>(?P<whole>{_NUMBER})(?:\.\d+)?"
    rf"(?:[\s-]?(?:[{_FRACTION_CHARACTERS}]|\d+/\d+))?|[{_FRACTION_CHARACTERS}]|\d+/\d+)"
)
_AMOUNT_AND_UNIT = re.compile(_AMOUNT + _ABBREVIATED_UNIT_AFTER.pattern)


# Units of length that are squared or cubed for an area or a volume: "5 cm\u00b3", "12
# m\u00b2", "6 in.\u00b2", "5 cm^2". eSpeak spells them out ("five C M three"), and "m" is
# "metres" only here, since "5 m" on its own may be minutes or a million. "in" may have its
# full stop or not: before a power it is no word.
_LENGTH_UNITS = {
    unit: _UNITS[unit] for unit in ("cm", "mm", "km", "in", "ft", "yd", "yds", "m", "mi")
}
_LENGTH_UNIT_NAMES = "|".join(sorted(_LENGTH_UNITS, key=len, reverse=True))
_UNIT_POWER = re.compile(
    rf"{_AMOUNT}\s?(?P<unit>{_LENGTH_UNIT_NAMES})\.?"
    r"(?:\^(?P<caret>[23])|(?P<raised>[\u00b2\u00b3]))(?![\d\u00b2\u00b3\u00b9\u2070-\u207b/\u2044]|[.,]\d)"
)
_SQUARE = {"2": "squared", "3": "cubed", "\u00b2": "squared", "\u00b3": "cubed"}
# "sq." before a unit of length: "3 sq. ft." is "three square feet", "per sq. mi." "per square
# mile", and so is "1,200 sqft" in one word (_SQUARED_IN_ONE_WORD). eSpeak spells out "sq" ("S
# Q").
_SQUARE_UNIT = re.compile(
    rf"(?:{_AMOUNT}\s?)?(?<!{A_LETTER})sq(?P<sq_dot>\.)?\s?(?P<unit>{_LENGTH_UNIT_NAMES})"
    r"(?P<dot>\.?)(?![\w/\u00b2\u00b3^])"
)
# "sq." before a unit written in full: "5 sq. miles" is "5 square miles". Only "sq" goes.
_SQ_BEFORE_A_UNIT = re.compile(
    rf"(?<!{A_LETTER})sq(?:\.\s?|\s)(?=(?:inch(?:es)?|f(?:oo|ee)t|yards?|miles?|"
    r"(?:centi|milli|kilo)?met(?:re|er)s?|leagues?|rods?|perch(?:es)?|chains?)\b)"
)
# "sqft", "sqm" and the like. No English word is spelled like one, so the safety net lets them go
# wherever they stand, as it does "sq".
_SQUARED_IN_ONE_WORD = frozenset(f"sq{unit}" for unit in _LENGTH_UNITS)
# Words after which "sq. ft." with no amount is one unit: "per sq. ft.", "a sq. mi.".
_ONE_UNIT_AFTER = frozenset({"per", "a", "each", "every"})


def _one_unit(match: re.Match[str]) -> bool:
    """Whether the amount before a unit is one, or a fraction of one, or describes the word
    after it ("a 12 in. ruler"), so the unit is said in the singular."""
    start = match.start()
    return (
        match["amount"] == "1"
        or match["whole"] is None
        or _A_BEFORE_AMOUNT.search(match.string, max(0, start - 60), start) is not None
    )


# Signs of a formula, where an "m" joined to a number is a variable ("2m\u00b2 + 3m", "(4m\u00b2)").
_FORMULA_SIGNS = frozenset("+-\u2212=\u00d7\u00b7*/^()[]<>\u2264\u2265")


def _in_a_formula(text: str, start: int, end: int) -> bool:
    """Whether a formula's signs stand next to ``text[start:end]``, past spaces, on either
    side."""
    before = text[max(0, start - 3) : start].strip()[-1:]
    after = text[end : end + 3].strip()[:1]
    return bool(before and before in _FORMULA_SIGNS) or bool(after and after in _FORMULA_SIGNS)


# An "m" after a number with no power, in a formula: the "4 m +" of "2 m^2 - 4 m + 4".
_BARE_M = re.compile(r"\d\s?m(?![\w^\u00b2\u00b3.])\s*[-+\u2212=\u00d7\u00b7*/)]")
# A sign after a power: "m" before it is a letter in algebra ("9 m² = 81", "4 m² - 1"). "<" and
# ">" are words by then (_comparisons), which are a sign only before a number, a letter on its
# own or a bracket: "9 m² less than 10", not "9 m² less than the first".
_SIGN_AFTER = re.compile(
    r"\s*[-+=<>*/\u00d7\u00f7\u2212\u2264\u2265\u2260]"
    r"|\s*(?:less|greater) than (?:or equal to )?"
    r"(?:[-\u2212]?[\d.(\[{]|(?![aAI]\b)[^\W\d_](?![\w'\u2019]))"
)
# A sign before the amount: "+ 3 m²" in "2 m² + 3 m²" is algebra too. Not a hyphen or a dash,
# which join a range ("10-12 m²") or set off words. "<" and ">" in words count only after a
# letter on its own, a bracket or a power: "n less than 3 m²", not "a floor of less than 3 m²".
_SIGN_BEFORE = re.compile(
    r"(?:[+=<>*/\u00d7\u00f7\u2212\u2264\u2265\u2260]"
    r"|(?:(?<![^\W\d_'\u2019])(?![aAI]\b)[^\W\d_]|[)\]}\u00b2\u00b3]|\^[23]|squared|cubed)"
    r" (?:less|greater) than(?: or equal to)?)\s*$"
)


def _m_is_a_letter(match: re.Match[str], start: int, end: int) -> bool:
    """Whether the "m" of ``match``, whose amount starts at ``start`` and whose power ends at
    ``end``, is a letter in algebra and not metres. It is with a sign after the power ("9 m² =
    81") or before the amount, so both powers in "2 m² + 3 m²" read alike. So it is beside a
    bracket or another sign of a formula, when it is joined to its number ("(4m²)") or there is
    an "m" with no power near it too. With a full stop it is always metres ("3 m.² = ...")."""
    text = match.string
    if text[match.end("unit")] == ".":
        return False
    if (
        _SIGN_AFTER.match(text, end) is not None
        or _SIGN_BEFORE.search(text, max(0, start - 40), start) is not None
    ):
        return True
    joined = not text[match.start("unit") - 1].isspace()
    if not _in_a_formula(text, start, end):
        return False
    # Capped, so a long run of "(2 m²)" takes linear time.
    return joined or _BARE_M.search(text, max(0, start - 200), end + 200) is not None


# A year, which a unit's power can't follow: "in 1905 in² the morning" is a year and its
# footnote marker, which the PDF reader kept as a power.
_A_YEAR = re.compile(r"1\d{3}|20\d{2}")
# The words that show it before superscript digits ("in 1859 in\u00b3"), which no rule says if
# they are left: fewer than _YEAR_BEFORE, so "by 1500 in\u00b2" keeps its power.
_YEAR_BEFORE_A_RAISED_NUMBER = frozenset({"in", "since", "until", "till", "circa"})


def _is_a_year(text: str, amount: str, start: int, words: frozenset[str] = _YEAR_BEFORE) -> bool:
    """Whether ``amount``, which starts at ``start``, is a year after "in", "by" and the like."""
    return _A_YEAR.fullmatch(amount) is not None and _word_before(text, start) in words


# Money before an amount, where "m" is millions ("£2m\u00b2") and "in" is the word.
_MONEY_SIGNS = frozenset("$\u00a3\u20ac\u00a5")


def _unit_power(match: re.Match[str]) -> str:
    """ "5 cm\u00b3" -> "5 centimetres cubed", "12 m\u00b2" -> "12 metres squared"."""
    text = match.string
    if match["unit"] in ("m", "in") and text[match.start() - 1 : match.start()] in _MONEY_SIGNS:
        return match.group(0)  # "£2m\u00b2": millions, which _currency says
    if match["unit"] == "m" and _m_is_a_letter(match, match.start(), match.end()):
        return match.group(0)  # "2m\u00b2 + 3m": the power rule says "m squared"
    years = _YEAR_BEFORE_A_RAISED_NUMBER if match["raised"] else _YEAR_BEFORE
    if (
        match["unit"] == "in"
        and text[match.end("unit")] != "."
        and (
            (match["raised"] and _after_is_capital(text, match.end()))
            or _is_a_year(text, match["amount"], match.start(), years)
        )
    ):
        # "born in 1859 in\u00b3 London", "in 1859 in\u00b3 a small town": the word "in" and a
        # note's mark.
        return match.group(0)
    one, many = _LENGTH_UNITS[match["unit"]]
    power = _SQUARE[match["caret"] or match["raised"]]
    following = match.string[match.end() : match.end() + 1]
    space = " " if following.isalnum() or (following and following in _OPENERS) else ""
    return f"{match['amount']} {one if _one_unit(match) else many} {power}{space}"


def _unit_in_after_sq(text: str, end: int) -> bool:
    """Whether an "in" after "sq" with no full stop, which ends at ``end``, is inches: only
    before punctuation or the end ("100 sq in, or"), never before a space and a word. "sq."
    is also "sequens" ("p. 120 sq. in the second edition"), and then "in" is the word."""
    following = text[end : end + 1]
    return not following or not (following.isspace() or following.isalnum())


def _square_unit(match: re.Match[str]) -> str:
    """ "3 sq. ft." -> "3 square feet", "per sq. mi." -> "per square mile"."""
    in_as_a_word = not _unit_in_after_sq(match.string, match.end())
    in_as_a_word &= not match.string[match.start("unit") - 1].isalpha()  # "100 sqin of tin"
    if match["unit"] == "in" and not match["dot"] and in_as_a_word:
        return match.group(0)  # "p. 120 sq. in the second edition": "sq." is sequens
    one, many = _LENGTH_UNITS[match["unit"]]
    if match["amount"] is not None:
        singular = _one_unit(match)
        spoken = f"{match['amount']} square {one if singular else many}"
    else:
        singular = _word_before(match.string, match.start()) in _ONE_UNIT_AFTER
        spoken = f"square {one if singular else many}"
    return spoken + (_sentence_end_period(match.string, match.end()) if match["dot"] else "")


# "21 st." or "1 st." is an ordinal with a space in it (as scanned books have), not stone.
_ORDINAL_ST_BEFORE = re.compile(r"(?<!1)1\s$")
# Pounds after stone, which make it stone even without its full stop: "9 st 4 lbs", "12st 7lb".
_POUNDS_AFTER = re.compile(rf"\s*(?:{_NUMBER})(?:\.\d+)?(?:\s?[{_FRACTION_CHARACTERS}])?\s?lbs?\b")
# A number that takes "st" as an ordinal: "1st", "21st", "101st", but not "11st".
_TAKES_ST = re.compile(r"(?<!1)1$")


# A power after a unit, as _powers says it: "40 in²" is "40 in squared" by then.
_POWER_AFTER_UNIT = re.compile(r" (?:squared|cubed)\b")


def _is_unit(match: re.Match[str], amount: str, start: int) -> bool:
    """Whether ``match`` (a unit right after ``amount``, which starts at ``start``) is a unit.

    False for "in" written without its full stop: that is the word "in". "st" is stone
    after a space and with its full stop ("9 st."), or before a number of pounds ("9 st 4
    lbs", "12st 7lb"), and never after a number that takes "st" ("21 st.", "the 1st 4 lbs").
    "in" and "mi" need their full stop or a power after them, and "m" a power, a space before
    it and no sign of algebra beside it (_m_is_a_letter). _unit_power has said the powers it
    reads, so what is left here is one written in words ("40 in squared") or one it left alone,
    which stays so. Not after a year that follows "in", "by" and the like ("in 1905 in^2 the
    morning")."""
    unit = match["unit"]
    if unit in ("in", "mi", "m"):
        power = _POWER_AFTER_UNIT.match(match.string, match.end())
        if power is None:
            return unit != "m" and bool(match["dot"])
        if unit == "m" and (
            not match.string[match.start("unit") - 1].isspace()
            or _m_is_a_letter(match, start, power.end())
        ):
            return False
        return not _is_a_year(match.string, amount, start)
    if unit == "st":
        start = match.start("unit")
        before = match.string[max(0, start - 3) : start]
        if match["dot"] and before[-1:].isspace() and not _ORDINAL_ST_BEFORE.search(before):
            return True
        return (
            _POUNDS_AFTER.match(match.string, match.end()) is not None
            and _TAKES_ST.search(amount) is None
        )
    return True


# "pt." before one of these is a printer's point, not a pint: "a 12 pt. font" is a "twelve point
# font" (said in the singular, like "a twelve-inch ruler").
_TYPE_WORDS = frozenset("type font fonts typeface print letters letter text size leading".split())
# After "a" or "an", the amount describes the word after it, and the unit is said in the
# singular: "a 12 in. ruler" is "a twelve inch ruler", "a 5 ft. 10 in. man" "a five foot ten
# inch man". So it is at the end of a range: "a 5-10 lb. bag", "a 2 to 3 ft. drop", "a 10 x 12
# ft. room".
_A_BEFORE_AMOUNT = re.compile(
    rf"(?<![\w'.])[Aa]n?\s+(?:[\d{_FRACTION_CHARACTERS}][^\s\-\u2013\u2014]*?"
    rf"(?:\s?(?:{_UNIT_NAMES})\.?)?(?:\s*[-\u2013\u2014]\s*|\s+(?:to|or|by|x)\s+|\s+))*$"
)


_AMOUNT_START = re.compile(rf"[\d{_FRACTION_CHARACTERS}]")


def _units(text: str) -> str:
    """ "5 ft. 10 in." -> "5 feet 10 inches": the number is said by the steps after this one."""
    if "sq" in text:
        text = _SQUARE_UNIT.sub(_square_unit, text)
        text = _SQ_BEFORE_A_UNIT.sub("square ", text)
    if _AMOUNT_START.search(text) is None:
        return text  # no amount, so no unit: most paragraphs

    def replace(match: re.Match[str]) -> str:
        if not _is_unit(match, match["amount"], match.start()):
            return match.group(0)
        if match["unit"] == "pt" and _next_word(match.string, match.end()) in _TYPE_WORDS:
            return f"{match['amount']} point"
        one, many = _UNITS[match["unit"]]
        # One, or a fraction of one: "1 lb.", "½ lb." ("one half pound") and "3/4 lb.". Or
        # after "a": "a 12 in. ruler".
        spoken = f"{match['amount']} {one if _one_unit(match) else many}"
        return spoken + (_sentence_end_period(match.string, match.end()) if match["dot"] else "")

    return _AMOUNT_AND_UNIT.sub(replace, text)


# --- Comparisons ----------------------------------------------------------------------------
#
# eSpeak says nothing for "<" and ">": "x > 5" was "x five", and "children aged <3 years" lost the
# word that says which side of three they are on. But books and letters write the same two signs
# for other things too: the mark before a quoted line, a step on a menu, a prompt, a tag, a link's
# arrow. That list has no end, and "greater than" in the middle of any of them garbles a sentence
# that silence leaves whole. What a comparison has, and they don't, is an amount. So a sign is said
# only with a number right after it, or a formula's letters beside it (_compares), and not where
# one of those other things stands by a number (_brackets, _quote_marks, _is_a_step, _is_a_heart).
# Between two words, or beside nothing, it stays as written, and as silent as eSpeak leaves it: a
# sentence of words alone never gains a "greater than".
#
# The other comparison signs mean nothing else, so they are always said: eSpeak says only "less"
# for "\u2264" after a bracket ("(\u22645 mg)"), and nothing for "\u2a7d" or "\u226f".
_COMPARISON_WORDS = {
    "<": "less than", ">": "greater than",
    **dict.fromkeys(("<=", "=<", "\u2264", "\u2266", "\u2a7d"), "less than or equal to"),
    **dict.fromkeys((">=", "\u2265", "\u2267", "\u2a7e"), "greater than or equal to"),
    "\u226e": "not less than", "\u226f": "not greater than",
    "\u2270": "not less than or equal to", "\u2271": "not greater than or equal to",
    "\u2272": "less than or about", "\u2273": "greater than or about",
    "\u226a": "much less than", "\u226b": "much greater than",
}  # fmt: skip
# The signs that mean nothing else. The sentence starts know them too (tomecast.textprep).
COMPARISON_SIGNS = "\u2264\u2266\u2a7d\u2265\u2267\u2a7e\u226e\u226f\u2270\u2271\u2272\u2273"
_ALWAYS_SAID = frozenset({*COMPARISON_SIGNS, "<=", ">="})
# A sign that isn't part of an arrow ("->", "<-", "=>", "<=>"), of a longer sign ("<<", ">>>",
# "<>") or of a tag ("</b>"), nor the "d" of a scanned "an<l". "<-" right before a number is
# "less than minus" ("<-20 \u00b0C"), and ">" between a dash and a number may end a range
# ("<1\u2013>10 cm").
_ANY_DASH = r"\-\u2010-\u2015\u2212"
_NO_NUMBER_NEXT = rf"(?![$\u00a3\u20ac\u00a5]?\.?[{_JOINED_NUMBER}])"
_COMPARISON = re.compile(
    rf"[{COMPARISON_SIGNS}\u226a\u226b]"
    rf"|(?<![<>=])(?:<=|=<|<(?![!?/]|(?<=[a-z]{{2}}<)l|[{_ANY_DASH}]{_NO_NUMBER_NEXT}))(?![<>=])"
    rf"|(?<![<>=~{_ANY_DASH}])>=?(?![<>=]|[{_ANY_DASH}](?![\w$\u00a3\u20ac\u00a5.(]))"
    rf"|(?<=\w[{_ANY_DASH}])>(?=\d)"
)
# "p\uff1c0.05", as journals set in East Asia print it.
_WIDE_SIGNS = str.maketrans("\uff1c\uff1e\ufe64\ufe65", "<><>")

# A number right after a sign, past a sign drawn twice ("sinh u > > tanh u") and an opening bracket
# or quotation mark: "5", ".05", "-2", "\u2212 2", "$5", "\u00bd", "(5", "~5", "\u221a2", and the
# numeral of "class >II". Not a name that starts with one ("Settings > 3D view", "Security >
# 2-Step Verification").
_AGAIN = r"[\s<>]{0,4}[(\[{\"'\u201c\u2018*_]{0,3}"
_AN_AMOUNT = (
    r"(?:(?:-(?=\S)|\u2013(?=\d)|[+\u2212\u00b1~\u2248\u221a\u221b\u221c])\s?){0,3}"
    rf"(?:[A-Z]{{0,3}}[$\u00a3\u20ac\u00a5]\s?)?-?\.?(?!(?:[234]-?D|2FA|2-Step)\b)[{_JOINED_NUMBER}]"
)
_NUMERAL = r"(?:I{2,3}|IV|VI{1,3}|IX|XI{1,3})(?![\w'\u2019]|\.\s)"
_NUMBER_AFTER = re.compile(rf"{_AGAIN}(?:{_AN_AMOUNT}|{_NUMERAL})")
# What only a formula starts with: a letter with a number, a prime or a power ("k2", "x\u00b2"),
# with a minus or a root ("\u2212x"), or in bars ("|b|"), a Greek one, "\u2206", "\u221e", or a
# function of something ("P(r)", "sin x").
_GREEK = "\u0391-\u03a9\u03b1-\u03c9\u03d1\u03d5\u03d6\u03f1\u03f5"
_RAISED_OR_PRIMED = rf"{_RAISED}\u2080-\u2089\u2032-\u2034"
_FORMULA_AFTER = re.compile(
    rf"{_AGAIN}(?:-?(?:[a-z][\d{_RAISED_OR_PRIMED}]|[B-HJ-NP-Z][{_RAISED_OR_PRIMED}]|[{_GREEK}])"
    rf"(?![-'\u2019\u2010\u2011]?{A_LETTER})"
    rf"|(?:[\u2212\u00b1\u221a-\u221c]\s?|-)[B-HJ-Zb-z](?!{A_LETTER}|['\u2019])"
    rf"|\|[^\s|](?:(?!{_LONG_WORD})[^|]){{0,30}}\||[\u2206\u221e]"
    rf"|[B-Zb-z{_GREEK}]\((?:(?!{A_LETTER}{{2}})[^()]){{1,30}}\)"
    rf"|(?:{_FUNCTIONS}|max|min)(?:[(^{_RAISED}]|\s(?![aAI]\b){A_LETTER}\b))"
)
# A letter on its own after a sign ("x < n"), no part of a word or an initial ("x-ray", "p. 45").
_LETTER_AFTER = re.compile(
    rf"{_AGAIN}(?P<letter>[A-Za-z])\d{{0,2}}"
    rf"(?!{A_LETTER}|['\u2019]{A_LETTER}|[-\u2010\u2011]{A_LETTER}{{2}}|\.\s?(?:{A_LETTER}\b|\d))"
)
# What shows that such a letter is a formula's, and not the word "a" or "I", or the "b)" or "X" that
# starts a quoted line: an operator, or punctuation, "and", "or" or "then".
_OPERATOR_NEXT = re.compile(r"\s*[=+\u2212\u00d7\u00b7^<>\u2264\u2265]|\s-\s?\d")
_STANDS_ALONE = re.compile(
    rf"{_OPERATOR_NEXT.pattern}|[(]|-[\d(]|\s*(?:$|[,;:?!|\]}}]|\.\s*$)|\s(?:and|or|then)\b"
    r"|\)(?!\s(?!(?:and|or|then|is|are)\b)[^\W_])"
)
# An amount before a sign: a number, or a letter on its own.
_AMOUNT_BEFORE = re.compile(rf"(?:[{_JOINED_NUMBER}%]|(?<!{A_LETTER})[A-Za-z])[\"'\u201d\u2019]?$")


def _is_a_letter_after(text: str, start: int, end: int, before: str) -> bool:
    """Whether a formula's letter comes right after the sign at ``text[start:end]``, which
    ``before`` comes before."""
    after = _LETTER_AFTER.match(text, end)
    if after is None:
        return False
    letter, amount_before = after["letter"], _AMOUNT_BEFORE.search(before) is not None
    # After a word, ">" may mark a quoted line, which may start with a letter too: "> b) the next".
    in_doubt = letter in "aiouAIO" or (text[start:end] == ">" and not amount_before)
    if in_doubt and not amount_before and (letter in "iou" or letter.isupper()):
        return _OPERATOR_NEXT.match(text, after.end()) is not None  # "> I, for one, do"
    return not in_doubt or _STANDS_ALONE.match(text, after.end()) is not None


# Before a sign, past the same marks: anything a letter after it can be compared with.
_PASSED_OVER = "<> \u00a0\n\t\x1f*_"
_NEAR = 60  # how far back a formula is looked for
_SOMETHING_BEFORE = re.compile(
    rf"(?:[^\W_]|[)\]}}|%\u00b0\u2206\u221e'\"\u2019\u201d\u2032-\u2034\u00b7\u2026(\[{{]|\.{{3}}"
    rf"|(?<!{A_LETTER}){A_LETTER}!)$"
)
# The end of a formula, which a sign compares whatever comes after it ("x > the mean"): a small
# letter that is no word, a letter with a power or a prime, a power, a function's or a formula's
# bracket ("f(x)", "(a + b)"), "|z|", "\u2206", and the dots of a chain ("a < b < ... < l").
_IN_BRACKETS = rf"(?:(?!{_LONG_WORD})[^()|])"
_FORMULA_BEFORE = re.compile(
    rf"(?:(?:(?<![\w'\u2019.&/@\\{_ANY_DASH}])|(?<=\d)(?=[nxyz]))"
    r"[b-hj-np-tv-z\u03b1-\u03c9\u03d1\u03d5\u03d6]\d{0,3}"
    rf"|(?<![^\W\d])[A-Za-z{_GREEK}]\d{{0,2}}[{_RAISED_OR_PRIMED}]{{1,4}}"
    rf"|[\w)\]}}]\^(?:-?\w{{1,6}}|[({{][^(){{}}]{{1,12}}[)}}])"
    rf"|(?<!{A_LETTER}){A_LETTER}[\d{_RAISED_OR_PRIMED}]{{0,2}}\({_IN_BRACKETS}{{1,30}}\)"
    rf"|\((?=[^()]*[+=\u2212\u00d7\u00b7^]){_IN_BRACKETS}{{3,40}}\)"
    rf"|\|(?=\S)(?:(?!{_LONG_WORD})[^|]){{1,30}}(?<=\S)\||[\u0394\u2206][A-Za-z{_GREEK}]?|\u221e"
    r"|\u00b7\s?\u00b7|[<>]\s?(?:\.{3}|\. \. \.|\u2026))$"
)
_IS = re.compile(r"\s(?:is|are|was|were|be)$")  # "BC is > BH"
# What compares only together: two lines or two functions ("BG + GH > BH", "cosh > sinh"), a
# capital letter and its symbol ("T > Tc"), and one that a sentence brings in and a small word ("if
# T > room temperature"). Not a label's and a word ("Appendix B > see below").
_ONLY_TOGETHER = (
    (
        re.compile(rf"(?<![^\W_])(?:[A-Z]{{2}}|{_NAMES})$"),
        re.compile(rf"{_AGAIN}(?:[A-Z]{{2}}|{_NAMES})(?![^\W_]|['\u2019-])"),
    ),
    (
        re.compile(r"(?<![\w'\u2019.&/-])[B-HJ-NP-Z]$"),
        re.compile(rf"\s?[B-HJ-NP-Z][b-df-hj-np-tv-z](?!{A_LETTER}|\.)"),
    ),
    (
        re.compile(
            r"(?:[,;:(=]\s?|\b(?:if|when|where|while|since|then|that|for|at|and|or|with)\s)"
            r"[B-HJ-NP-Z]$"
        ),
        re.compile(rf"\s?[a-z]{A_LETTER}"),
    ),
)
# A chain whose middle is words or dots: "0 < BMI < 20", "1 < ... < n". Its other sign has an
# amount after it.
_REST_OF_A_CHAIN = re.compile(
    rf"\s?(?:(?:{A_LETTER}[\w'\u2019%/-]{{0,20}}\s?){{1,3}}"
    r"|(?:\u00b7\s?\u00b7\s?\u00b7|\u2026|\.{3}|\. \. \.)\s?,?\s?)(?P<sign>[<>])=?\s?"
    rf"(?:{_AN_AMOUNT}|[B-HJ-NP-Zb-hj-np-tv-z{_GREEK}](?!{A_LETTER}))"
)
# A sound in a history of words, where ">" is "became": "*p > f, *t > th".
_A_SOUND = re.compile(r"(?<![\w*])\*[^\W\d_AIa][hw\u02b0\u02b7]?(?![\w*])")
_ENDS_WITH_A_DASH = re.compile(rf"[{_ANY_DASH}]$")
_A_LIMIT_AND_A_DASH = re.compile(rf"<\s?\.?\d[\d.,]*\s?(?:{A_LETTER}{{1,3}}\s?)?[{_ANY_DASH}]$")


def _compares(text: str, start: int, end: int) -> bool:
    """Whether the sign at ``text[start:end]`` has an amount beside it to compare, if it isn't one
    of the other things that may stand by an amount (_comparisons)."""
    sign, near = text[start:end], text[max(0, start - _NEAR) : start]
    if sign == ">" and _ENDS_WITH_A_DASH.search(near) is not None:
        return _A_LIMIT_AND_A_DASH.search(near) is not None  # not an arrow, "5->10"
    before = _IS.sub("", near.rstrip(_PASSED_OVER)).rstrip(_PASSED_OVER)
    something = _SOMETHING_BEFORE.search(before) is not None
    if _NUMBER_AFTER.match(text, end) is not None:
        return something or sign in ("<", ">")
    if _A_SOUND.search(text, max(0, start - _NEAR), end + 5) is not None:
        return False
    if _FORMULA_BEFORE.search(before) is not None:
        return True
    if something and (
        _FORMULA_AFTER.match(text, end) is not None
        or _is_a_letter_after(text, start, end, before)
        or any(left.search(before) and right.match(text, end) for left, right in _ONLY_TOGETHER)
    ):
        return True
    chain = _REST_OF_A_CHAIN.match(text, end)
    return chain is not None and chain["sign"] == sign and bool(_AMOUNT_BEFORE.search(before))


# The other things a sign may be beside an amount. First, angle brackets: "<" with no space after
# it and a ">" with none before it.
_ANGLE_BRACKETS = re.compile(rf"<(?P<inside>[^<>\s=](?:[^<>]{{0,500}}[^<>\s(\[{{={_ANY_DASH}])?)>")
# What they hold whatever stands around them: a tag, with any attributes ("<b>bold</b>", "<font
# size=2>5"), an address, or a number or a list of them ("<12>", "Sep<11>2014", "<1, 2, 3>").
_IN_ANGLE_BRACKETS = re.compile(
    rf"/?{A_LETTER}[\w:.-]*(?:\s+[\w:.-]+\s*=.*)?\s*/?|(?:https?:|www\.|mailto:)\S+"
    r"|[\w.+-]{1,40}@\S*|[-\u2212]?\d[\d. ]*(?:,\s?[-\u2212]?\d[\d. ]*)*",
    re.DOTALL,
)
_TYPES = re.compile(r"\w+(?:\s?,\s?\w+)+")  # "Map<Text, Page> m"
_NUMBER_IN_SPACES = re.compile(r"(?<!\S)<\s\d[\d., ]{0,40}\s>(?!\S)")  # "page < 5 > of ten"
_GUILLEMETS = re.compile(r"\u226a[^\u226a\u226b]{1,500}\u226b")  # "\u226a14 juillet\u226b"
_JOINED_BY_AND = re.compile(r"\s(?:and|or)\s")


def _are_angle_brackets(match: re.Match[str]) -> bool:
    """Whether a match of _ANGLE_BRACKETS is something in brackets ("<your name>", "<5 March
    1999>"), and not two comparisons ("x<5 and y>3", "sizes <5 cm and depths> 7")."""
    text, end, inside = match.string, match.end(), match["inside"]
    if _IN_ANGLE_BRACKETS.fullmatch(inside) is not None:
        return True
    before, after = text[max(0, match.start() - _NEAR) : match.start()], text[end : end + 1]
    number_after = _NUMBER_AFTER.match(text, end) is not None
    if after.isalnum() or (number_after and not after.isspace()):
        return False
    if before[-1:].isalnum() or _FORMULA_BEFORE.search(before) is not None:
        return _TYPES.fullmatch(inside) is not None and before[-2:].isalpha() and not number_after
    if _NUMBER_AFTER.match(inside) is None:
        return True
    return len(inside) <= 60 and not number_after and _JOINED_BY_AND.search(inside) is None


def _brackets(text: str) -> Iterator[int]:
    """Where the signs of ``text`` that are angle brackets or guillemets stand."""
    pairs = [match for match in _ANGLE_BRACKETS.finditer(text) if _are_angle_brackets(match)]
    for match in _NUMBER_IN_SPACES.finditer(text):
        if _NUMBER_AFTER.match(text, match.end()) is None:
            pairs.append(match)
    for match in _GUILLEMETS.finditer(text):
        before = text[max(0, match.start() - 4) : match.start()].rstrip()
        if _AMOUNT_BEFORE.search(before) is None:
            pairs.append(match)
    for pair in pairs:
        yield pair.start()
        yield pair.end() - 1


# A ">" that marks a quoted line, as plain-text letters start each one. The TXT reader takes the
# marks off, where it still sees the lines; another reader joins them ("> the ship had > 5 men
# aboard"). A paragraph has them if it starts with a mark and a letter, where nothing stands before
# the sign to compare. Or if it starts, or goes on after a sentence or a colon, with a mark and a
# word, or the number of a verse or a list and a capital ("> 3:16 For God"). Or, but not
# after a colon, with a mark, a count and a sentence ("> 5 men were lost.", but the limits "> 65
# years" and "> 90% of them recovered."). Or if any comes after "he wrote:".
_CLOSING, _OPENING = re.escape(_CLOSERS), re.escape(_OPENERS)
_AFTER_A_SENTENCE = rf"(?:^\s*|(?:(?<=\w\w)|(?<=[{_CLOSING}]))[.!?][{_CLOSING}]*\s)"
_MARKS = r"(?:>\s?)*>(?P<space>\s?)"
_QUOTED_LINES = (
    re.compile(rf"^\s*{_MARKS}[{_OPENING}]*{A_LETTER}"),
    re.compile(
        rf"(?:{_AFTER_A_SENTENCE}|:\s){_MARKS}"
        r"(?:(?:\d{1,3}:\d{1,3}|[(\[]?(?:\d{1,4}|[a-z])[.)\]])\s+"
        rf"(?=[{_OPENING}]*[A-Z]))?[{_OPENING}]*(?:{A_LETTER}['\u2019-]?{A_LETTER}|[AIOa]\b)"
    ),
    re.compile(
        rf"{_AFTER_A_SENTENCE}{_MARKS}(?<=\s)"
        r"[$\u00a3\u20ac]?\d[^\s%]*+(?!\s?%)(?:\s[^\s.!?]+){3}[^.!?]*[.!?]"
    ),
    re.compile(
        r"\b(?:wrote|writes|said|says|asked|asks|replied|replies|answered|answers|added|adds)"
        rf"\s?:\s{_MARKS}"
    ),
)
_A_LINES_MARK = re.compile(r"(?<![^\s>])>")
_MEASURE_BEFORE = re.compile(rf"(?<!{A_LETTER})[A-Z]{{2,4}}\s?$")  # "BMI > 30"


def _quote_marks(text: str) -> Iterator[int]:
    """Where the marks of quoted lines stand in ``text``, if it has any: each ">" with a space
    before it that is written like the ones that show it, with or without a space after it. Not
    one between a formula or a measure and an amount ("> If x > 5 then", "> men with BMI > 30")."""
    spaced = {mark["space"] != "" for lines in _QUOTED_LINES for mark in lines.finditer(text)}
    if not spaced:
        return
    for start in (mark.start() for mark in _A_LINES_MARK.finditer(text)):
        end, before = start + 1, text[max(0, start - _NEAR) : start].rstrip()
        measured = _FORMULA_BEFORE.search(before) or _MEASURE_BEFORE.search(before)
        compares = measured is not None and (
            _NUMBER_AFTER.match(text, end) is not None
            or _FORMULA_AFTER.match(text, end) is not None
            or _is_a_letter_after(text, start, end, "")
        )
        if text[end : end + 1].isspace() in spaced and not compares:
            yield start


# A step on a menu or a page's path, which may be a number after another step ("View > Zoom >
# 200%") or before one ("Home > 2024 > March").
_ENDS_A_STEP = r"(?:\u2026|\.{3})?[\"'\u201d\u2019]?\s?"
_AFTER_A_STEP = re.compile(
    rf"{A_LETTER}{{2}}{_ENDS_A_STEP}>\s?[\"'\u201c\u2018]?[A-Z][\w-]+(?:\s[A-Z][\w'\u2019-]*){{0,3}}"
    rf"{_ENDS_A_STEP}$"
)
_A_WORD_BEFORE = re.compile(rf"{A_LETTER}{{2}}{_ENDS_A_STEP}$")
_A_NUMBER_AND_A_STEP = re.compile(r"\s?\d{1,4}\s?>\s?[\"'\u201c\u2018]?[A-Z][a-z]")


def _is_a_step(text: str, start: int, end: int) -> bool:
    """Whether the ">" at ``text[start:end]`` leads to a number that is a step on a menu."""
    before = text[max(0, start - 80) : start]
    return _AFTER_A_STEP.search(before) is not None or (
        _A_WORD_BEFORE.search(before) is not None
        and _A_NUMBER_AND_A_STEP.match(text, end) is not None
    )


# "<3" is a heart only where no limit can stand: between "I", "we" or "they" and what they love
# ("I <3 you", "We <3 London"), or after "love you" and the like with nothing after it. Anywhere
# else it is "less than three" ("aged <3 years", "pH <3", "(<3)"), and so it is after a
# numeral ("Stage I <3 CM").
_WHO_LOVES = re.compile(r"(?<![\w'\u2019])(?:I|[Ww]e|[Tt]hey)\s?$")
_NUMERAL_I_BEFORE = re.compile(rf"\b(?i:{_CARDINAL_KEYWORDS})\s+I\s?$")
_WHAT_THEY_LOVE = re.compile(
    r"3+\s[A-Z][\w.]|\s?3+\s(?:you|u|ya|it|this|that|them|him|her|my|your|our)\b"
)
_LOVE_BEFORE = re.compile(
    r"(?<![\w'\u2019])(?:[Yy]ou|[Yy]a|[Ll]oves?|[Ll]uv|[Xx][Oo](?:[Xx][Oo])?|[Hh]ugs|[Kk]isses"
    r"|[Tt]hanks|[Gg]ood ?(?:night|bye)|[Bb]ye|him|her|me)[!.,]*\s?(?:<3+\s?){0,5}$"
)
_NOTHING_AFTER_THE_HEART = re.compile(r"\s?3+(?:\s?<3+)*\s*(?:$|[.,;:!?)\]\"'\u201d\u2019])(?!\d)")


def _is_a_heart(text: str, start: int, end: int) -> bool:
    """Whether the "<" and the "3" after it are a heart ("I <3 you", "Love you <3")."""
    if _WHO_LOVES.search(text, max(0, start - 8), start) is not None:
        numeral = _NUMERAL_I_BEFORE.search(text, max(0, start - 20), start)
        if numeral is not None and not _after_determiner(text, numeral.start()):
            return False  # "Stage I <3 CM", but "Every Day I <3 You"
        return _WHAT_THEY_LOVE.match(text, end) is not None
    if _LOVE_BEFORE.search(text, max(0, start - 40), start) is None:
        return False
    joined = text[start - 1].isalpha() and text[end : end + 1] == "3"  # "you<3 and"
    return joined or _NOTHING_AFTER_THE_HEART.match(text, end) is not None


_MAY_TOUCH_BEFORE = re.compile(r"(?:^|\s|[(\[{\u201c\u2018\u00ab]|(?<![\w.])[\"'])$")
_MAY_TOUCH_AFTER = re.compile(r"$|\s|[.,;:!?)\]}\u201d\u2019\u00bb\"'](?!\w)")


# A fraction beside a sign, which the later rules would read as a date: "x > 3/2", "5/12 < x". Not
# one with a unit after it or a whole number before it, which is no date to them ("> 5/16 in.",
# "> 5/16\"", "1-1/2 < x").
_LIKE_A_DATE = r"(?<![\w/.$])(?<!\d[\s-])(?:[1-9]|1[0-2])(?P<slash>/)(?:[1-9]|[12]\d|3[01])"
_FRACTION_BEFORE_A_SIGN = re.compile(rf"{_LIKE_A_DATE}[)\]}}]?\s?$")
_FRACTION_AFTER_A_SIGN = re.compile(
    rf"\s?[(\[{{\-\u2212]{{0,2}}{_LIKE_A_DATE}(?![\w/]|\.\d|\s?[\"'\u2032\u2033])"
)
_DATE_BEFORE_A_SIGN = _DATE_BEFORE - {"since"}  # "on 3/2 < 10 men came", but "since 3/2 > 1"
# A minus before a fraction, which the number rules don't see: "x > -1/2", "y < -2\u00bd".
_MINUS_A_FRACTION = re.compile(rf"\s?[-\u2212](?=(?:\d+[\s-])?\d+/\d|\d*\s?[{_VULGAR_CHARACTERS}])")


def _slashes_beside(text: str, start: int, end: int) -> Iterator[int]:
    """Where the slash of a fraction that looks like a date stands, before and after the sign at
    ``start``."""
    before = _FRACTION_BEFORE_A_SIGN.search(text, max(0, start - 8), start)
    if (
        before is not None
        and _word_before(text, before.start()).lower() not in _DATE_BEFORE_A_SIGN
        and _IN_A_FORMULA.search(text, max(0, before.start() - 3), before.start()) is None
    ):
        yield before.start("slash")
    after = _FRACTION_AFTER_A_SIGN.match(text, end)
    if after is not None:
        unit = _UNIT_AFTER.match(text, after.end())
        word = "" if unit is None else unit["word"].lower()
        if word not in _FRACTION_UNITS and not (unit and word == "in" and unit["dot"]):
            yield after.start("slash")


def _comparisons(text: str) -> str:
    """Comparisons in words: "x > 5" -> "x greater than 5". The first step, so what stands on
    each side is still as written: "x\u00b2 < 4" and "x > $5", not "x squared" and "5 dollars"."""
    signs = text.translate(_WIDE_SIGNS)
    if _COMPARISON.search(signs) is None:
        return text  # most paragraphs
    others = frozenset((*_brackets(signs), *_quote_marks(signs)))

    def is_said(match: re.Match[str]) -> bool:
        sign, start, end = match.group(), match.start(), match.end()
        if sign in _ALWAYS_SAID:
            return True
        if start in others or end - 1 in others:
            return False
        if (sign == "<" and _is_a_heart(signs, start, end)) or (
            sign == ">" and _is_a_step(signs, start, end)
        ):
            return False
        return _compares(signs, start, end)

    said = [match for match in _COMPARISON.finditer(signs) if is_said(match)]
    # With the fraction slash, no later rule takes a fraction for a date.
    slashes = {at for sign in said for at in _slashes_beside(text, sign.start(), sign.end())}
    written = "".join("\u2044" if at in slashes else char for at, char in enumerate(text))
    pieces, cursor = [], 0
    for sign in said:
        start, end = sign.span()
        # A space where a word or a mark touches the sign: "x<5", "p <.05", "5'<6'", but not
        # after an opening mark or before a closing one: "(<5)", "\u201c<5 mg\u201d".
        lead = "" if _MAY_TOUCH_BEFORE.search(text, max(0, start - 2), start) is not None else " "
        gap = "" if _MAY_TOUCH_AFTER.match(text, end) is not None else " "
        minus = _MINUS_A_FRACTION.match(text, end)
        if minus is not None:
            gap, end = " minus ", minus.end()
        pieces += [written[cursor:start], lead, _COMPARISON_WORDS[sign.group()], gap]
        cursor = end
    return "".join([*pieces, written[cursor:]])


# A number of a thousand digits or more ("\u03c0 to 5,000 places"), which is said digit by digit as
# every very long one is, but before any rule reads it: Python won't turn more than 4,300 digits
# into a number, and that stopped the whole book.
_HUGE_NUMBER = re.compile(r"(?:(?P<point>(?<=\d)\.)|(?<!\d)(?<!\d,))(?P<digits>\d(?:,?\d){999,})")


def _huge_numbers(text: str) -> str:
    def digits(match: re.Match[str]) -> str:
        spoken = ("point " if match["point"] else "") + digit_words(match["digits"])
        return _apart(match.string, match.start(), match.end(), spoken)

    return _HUGE_NUMBER.sub(digits, text)


# A dash typed as two hyphens, as plain-text books type one, right before a number and stuck to
# the word, number or closing mark before it: "half-pennies--421 pennies", "Time.--50 minutes",
# "May 5, 1864--8 P.M.". The number step (_MINUS) took its second hyphen for a minus sign.
# Everywhere else a hyphen before a number may be its sign, so it reads as before: after a space
# or an opening bracket ("at --5", "(--5)"), and in a longer run ("---5").
_TYPED_DASH = re.compile(r"(?<=[\w.,;:!?\u2026)\]}\"'\u2019\u201d\u00bb])--(?=\d)")
_SIGN_IN_A_SUM = r"[=+<>*^\u00d7\u00f7\u2264\u2265\u2248]"
# Before the hyphens, what makes the second one a minus: something in a sum ("x = 3--5"), a
# lone small letter ("x--5"), a quote that opens ('"--5'), or a number below zero or in degrees
# Celsius or Fahrenheit, which may start a range of temperatures ("-20--5", "20 \u00b0C--5").
_MINUS_AFTER = re.compile(
    rf"(?:{_SIGN_IN_A_SUM}\s?(?:{A_LETTER}|\d[\d.,]*)|(?<![\w'\u2019.])[b-z]"
    r"|(?:^|[\s(\[{])[\"']|(?<![\w)\].,-])[-\u2212]\d[\d.,]*|\u00b0\s?[CF])$"
)
# After the number, the rest of a sum ("3--5 = 8"), or its degrees. After a bigger number, those
# may be a fall below zero ("20--5 \u00b0C"); after a smaller one they're a range ("60--70\u00b0").
_NUMBER_AT_END = re.compile(r"(?<![\d.,])\d[\d,]*(?:\.\d+)?$")
_SUM_AFTER = re.compile(rf"\d[\d.,]*\s?{_SIGN_IN_A_SUM}")
_DEGREES_AFTER = re.compile(r"(?P<n>\d[\d,]*(?:\.\d+)?)\s?(?:[\u00b0\u2103\u2109]|deg(?:rees?)?\b)")


def _value(number: str) -> float:
    return float(number.replace(",", ""))


def _typed_dashes(text: str) -> str:
    """Write a dash typed as two hyphens before a number as a dash, so no rule takes its second
    hyphen for a minus sign: "half-pennies--421 pennies" -> "half-pennies\u2014421 pennies"."""

    def replace(match: re.Match[str]) -> str:
        before = match.string[max(0, match.start() - 24) : match.start()]
        first = _NUMBER_AT_END.search(before)
        degrees = _DEGREES_AFTER.match(match.string, match.end())
        may_be_a_minus = (
            _MINUS_AFTER.search(before) is not None
            or _SUM_AFTER.match(match.string, match.end()) is not None
            or (
                first is not None
                and degrees is not None
                and _value(first[0]) >= _value(degrees["n"])
            )
        )
        return match.group(0) if may_be_a_minus else "\u2014"

    return _TYPED_DASH.sub(replace, text)


_STEPS: tuple[Callable[[str], str], ...] = (
    _huge_numbers,
    _typed_dashes,  # before any rule reads a number or its sign
    _comparisons,  # early, while each side of the sign is as written: "x\u00b2 < 4", "p < 5%"
    _hyperbolic_functions,  # before the numbers, while what they take is: "sinh 1\u20442 u"
    _powers,  # before the rest, so none reads an exponent's number as something else
    _section_numeral,  # before "A.D." and the like become words: "IV. A.D. 476"
    _fraction_slashes,
    _grouped_numbers,
    _iso_dates,
    _dates,
    _old_money,
    _times,
    _currency,
    _percentages,
    _units,
    _manuscripts,  # before the titles, which say what is left of "Ms." as one
    _titles,
    _streets_and_saints,
    _latin_and_references,
    _symbols,
    _degrees_and_primes,
    _lone_numeral,
    _roman_numerals,
    _decades,
    _years,
    _ordinals,
    _fractions,
    _slashed_numbers,
    _phone_numbers,
    _enclosed_numbers,
    _ranges,
    _dotted_numbers,
    _numbers,
)

# The one-word abbreviations the rules above can say in full when they're written with a full
# stop, in lowercase: "Mr." is "Mister", "St." is "Saint" or "Street", "Vol. 2" is "volume
# two". The name finder asks the rules where they do, and doesn't count those (tomecast.names).
EXPANDED_ABBREVIATIONS = frozenset(
    {key.lower() for key in (*_TITLES, *_STREETS, *_SUFFIXES)}
    | {a.lower() for a in _MONTH_ABBREVIATIONS}
    | {
        "st", "etc", "cf", "viz", "approx", "vs", "c", "p", "pp", "no", "nos", "fig", "figs",
        "vol", "vols", "ch", "chap", "ca", "mss",
    }
)  # fmt: skip

# Lowercase letter-runs that the rules above legitimately turn into other words, so the
# "no word is lost" check doesn't flag them: the abbreviations, the letters of ones like
# "e.g.", "p.m." and "A.D.", the endings of "1st", "2d", "1990s" and "2/3rds", the letters of
# money ("$5bn", "£3 10s. 6d.", "3l."), and units ("ft", "km/h").
CONSUMED_WORDS = EXPANDED_ABBREVIATIONS | frozenset(
    {
        "nd", "rd", "th", "e", "g", "i", "et", "al", "n", "b", "a", "k", "d", "m", "am", "pm",
        "ad", "bc", "ce", "bce", "s", "nds", "rds", "ths", "l", "bn", "mn", "mm", "tn", "h",
    }
    | {unit for unit in (*_UNITS, "sq", *_SQUARED_IN_ONE_WORD) if unit.isalpha()}
    | _MATHS_WORDS
)  # fmt: skip

# The consumed words the rules above also say in full without a full stop, where no number
# comes before them: a month before its day ("Sep 11"), a section word before its numeral
# ("vol ii", "chap 3") and "vs". The safety net lets these go wherever they stand; every other
# consumed word only right after a number or with its full stop (tomecast.textprep.words_lost).
BARE_ABBREVIATIONS = frozenset(
    {a.lower() for a in _MONTH_ABBREVIATIONS}
    | {keyword for keyword in _KEYWORD_EXPANSIONS if keyword.isalpha()}
    | {"vs", "sq", *_SQUARED_IN_ONE_WORD}
    | {title.lower() for title in _FRENCH_TITLES}
    | _MATHS_WORDS
)


# Words a full stop after is no clear sentence end (tomecast.textprep._mark_sentence_starts),
# though they may be on the common-word list: lowercase abbreviations a number may follow,
# besides chunking.ABBREVIATIONS and the ones these rules say in full (CONSUMED_WORDS). Some are
# on the list because books write them in lowercase often ("sect", "chaps", "mos"), and some
# are words too ("art", "long", "per", "apt").
NOT_SENTENCE_ENDS = frozenset(
    (
        # parts of a book and references: "art. 5", "lib. 33", "frag. 18", "chaps. 3"
        "art arts sec secs sect sects para paras par pars cap caps chaps ver vers ref refs fol "
        "fols lib tom div lect serm hom epist schol prop lem cor def obs exp app appx suppl "
        "supp illus tab cols lin frag fragm inscr ibid cit loc seq ser trans transl repr orig "
        "comp vid conf init hist "
        # time, and life dates: "3 yrs. 6 mos.", "bef. 1880", "aet. 40"
        "yrs mos mins bef abt circ aet aetat bap bapt bur dau res "
        # measures and amounts: "pop. 5,000", "max. 300", "alt. 3,000 ft.", "per cent. 20"
        "deg degs lat long lon alt elev max min avg aver pop gals fath cent cents per dol dols "
        # addresses, firms and the army: "apt. 5", "ext. 245", "regt. 3"
        "apt ext tel govt assn bros univ coll soc inst hosp natl regt batt inf cav lieut secr "
        # dictionaries and prescriptions: "adj. 2", "obs. 3", "Vinegar, camp. 381"
        "adj adv pron conj prep fem masc neut plur esp incl misc abbr camp "
        # a law in a code, cited before its number: "Codex Theodos. l. xiii. tit. iv. leg. 1"
        "leg "
        # words that don't end a sentence, so a full stop after one is a slip: "from. 1 to 2"
        "the and nor than from"
    ).split()
)


class EnglishRules:
    """Text prep for English books."""

    language = "en"
    consumed_words = CONSUMED_WORDS
    bare_abbreviations = BARE_ABBREVIATIONS

    def heading(self, text: str) -> str:
        """Prepare a chapter title: a bare numeral becomes a number, a bare year a year
        ("1914"), then the usual rules."""
        year_only = _YEAR_HEADING.fullmatch(text)
        if year_only is not None:
            return f"{year_only['lead']}{year(int(year_only['y']))}{year_only['rest']}"
        return self.body(_roman_heading(text))

    def body(self, text: str) -> str:
        """Prepare running text."""
        for step in _STEPS:
            text = step(text)
        return text
