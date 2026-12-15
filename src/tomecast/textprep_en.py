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
from collections.abc import Callable
from itertools import pairwise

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
    if leading_zero or int(digits) >= _MAX_CARDINAL:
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
_MONTH_YEAR = re.compile(
    rf"\b(?P<month>{_MONTH_FULL}|(?:{_MONTH_SHORT})\b\.?)\s+(?P<year>\d{{4}})\b"
)
# Days listed before the last one: "2nd, 3rd and 4th May", "2 or 3 May", "3-4 May". At most
# six, so a long run of small numbers (an index, a table) costs the same at every number.
_LISTED_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_DAY_SEPARATOR = r"\s*,\s*(?:(?:and|or|&)\s+)?|\s+(?:and|or|&)\s+|\s?[-\u2013]\s?"
_DAY_FIRST = re.compile(
    rf"{_NOT_AFTER}(?P<days>(?:{_LISTED_DAY}(?:{_DAY_SEPARATOR})){{0,6}})"
    rf"(?P<day>\d{{1,2}})(?P<suffix>st|nd|rd|th)?(?:\s+of)?\s+"
    rf"(?P<month>{_MONTH_FULL}|(?:{_MONTH_SHORT})\.)(?:,?\s+(?P<year>\d{{4}})\b(?![,.]\d))?"
)
_DAY_LIST_ITEM = re.compile(r"(\d{1,2}(?:st|nd|rd|th)?)")
_FIRST_LISTED_DAY = re.compile(r"\d{1,2}(?:st|nd|rd|th)?\D*")  # the day and its separator
# A month right before a list of days: in "April 2 - 3 May" the 2 is April's.
_MONTH_BEFORE = re.compile(rf"\b(?:{_MONTH_FULL}|(?:{_MONTH_SHORT})\b\.?)\s+$")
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


def _iso_dates(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        y, m, d = (int(g) for g in match.groups())
        if not (1 <= m <= 12 and _valid_day(d)):
            return match.group(0)
        return f"{MONTHS[m - 1]} {ordinal(d)}, {year(y)}"

    return _ISO_DATE.sub(replace, text)


def _dates(text: str) -> str:
    def month_first(match: re.Match[str]) -> str:
        day = int(match["day"])
        if not _valid_day(day):
            return match.group(0)
        month = MONTHS[_month_number(match["month"]) - 1]
        spoken = f"{month} {ordinal(day)}"
        return spoken + (f", {_year_text(match['year'])}" if match["year"] else "")

    def month_year(match: re.Match[str]) -> str:
        month = MONTHS[_month_number(match["month"]) - 1]
        return f"{month} {_year_text(match['year'])}"

    def day_first(match: re.Match[str]) -> str:
        day = int(match["day"])
        if not _valid_day(day):
            return match.group(0)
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
        return kept + spoken + (f", {_year_text(match['year'])}" if match["year"] else "")

    text = _DAY_FIRST.sub(day_first, text)
    text = _MONTH_FIRST.sub(month_first, text)
    return _MONTH_YEAR.sub(month_year, text)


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
_CLOCK = re.compile(r"(?<![\w:.])(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)(?![\w:]|\.\d)")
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
    if unit and _is_unit(unit):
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
        return spoken + (_sentence_end_period(match.string, match.end()) if match["dot"] else "")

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
_CURRENCY = re.compile(
    rf"(?<![\w$£€¥])(?P<sym>[$£€¥])\s?(?P<whole>{_NUMBER})"
    r"(?:\.(?P<frac>\d+))?(?:\s?(?P<scale>(?i:hundred|thousand|million|billion|trillion))\b)?"
)
_PERCENT = re.compile(rf"(?<![\w.,/])(?P<whole>{_NUMBER})(?:\.(?P<frac>\d+))?\s?%")


# "an $8 flat" is "an eight-dollar flat": after a/an, a whole amount describing the next
# word takes the singular, hyphenated form. These next words mean it's a plain amount instead.
_NOT_A_NOUN = frozenset(
    "a an the and or but per each for to of in on at by from with than so if as is was were "
    "be been are this that it".split()
)
_ARTICLE_BEFORE = re.compile(r"\b(?:a|an)\s+$", re.IGNORECASE)
_WORD_AFTER = re.compile(r"\s+([a-z][a-z'\u2019-]*)")  # \u2019: a curly apostrophe


def _describes_next_word(text: str, match: re.Match[str]) -> bool:
    if not _ARTICLE_BEFORE.search(text[: match.start()]):
        return False
    after = _WORD_AFTER.match(text, match.end())
    return after is not None and after.group(1).lower() not in _NOT_A_NOUN


def _currency(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        one, many, cent_one, cent_many = _CURRENCIES[match["sym"]]
        whole, fraction, scale = match["whole"], match["frac"], match["scale"]
        if not scale and not fraction and _describes_next_word(text, match):
            return f"{spoken_number(whole)}-{one}"
        if scale:
            return f"{spoken_number(whole, fraction)} {scale.lower()} {many}"
        digits = whole.replace(",", "")
        if fraction and len(fraction) <= 2 and cent_one is not None and len(digits) < 15:
            cents = int(fraction.ljust(2, "0"))
            dollars = int(digits)
            parts = []
            if dollars or not cents:
                parts.append(f"{cardinal(dollars)} {one if dollars == 1 else many}")
            if cents:
                parts.append(f"{cardinal(cents)} {cent_one if cents == 1 else cent_many}")
            return " and ".join(parts)
        spoken = spoken_number(whole, fraction)
        is_one = digits == "1" and not fraction
        return f"{spoken} {one if is_one else many}"

    return _CURRENCY.sub(replace, text)


def _percentages(text: str) -> str:
    return _PERCENT.sub(lambda m: spoken_number(m["whole"], m["frac"]) + " percent", text)


# --- Abbreviations --------------------------------------------------------------------------

_TITLES = {
    "Mr": "Mister", "Mrs": "Missus", "Ms": "Mizz", "Dr": "Doctor", "Prof": "Professor",
    "Rev": "Reverend", "Hon": "Honorable", "Gen": "General", "Col": "Colonel",
    "Capt": "Captain", "Lt": "Lieutenant", "Sgt": "Sergeant", "Cpl": "Corporal",
    "Pvt": "Private", "Maj": "Major", "Gov": "Governor", "Sen": "Senator",
    "Rep": "Representative", "Cmdr": "Commander", "Adm": "Admiral", "Supt": "Superintendent",
    "Fr": "Father", "Msgr": "Monsignor", "Mt": "Mount", "Ft": "Fort",
}  # fmt: skip
_ALWAYS_TITLES = frozenset({"Mr", "Mrs", "Ms", "Dr"})  # read as titles even before a lowercase word
_TITLE = re.compile(rf"\b(?P<abbr>{'|'.join(_TITLES)}|{'|'.join(a.upper() for a in _TITLES)})\.")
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


def _titles(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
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
        if key not in _ALWAYS_TITLES and not following_capital:
            return match.group(0)
        return _match_case(abbr, _TITLES[key])

    return _TITLE.sub(replace, text)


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

    text = _SAINT.sub(saint_or_street, text)
    text = _STREET.sub(street, text)
    return _SUFFIX.sub(suffix, text)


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
    (re.compile(r"(?<![\w.])(?:ca|c)\.\s?(?=\d{3,4}\b)"), "circa "),
)


def _latin_and_references(text: str) -> str:
    for pattern, spoken in _REFERENCES:
        text = pattern.sub(spoken, text)
    for pattern, spoken, can_end in _LATIN:

        def replace(match: re.Match[str], spoken: str = spoken, can_end: bool = can_end) -> str:
            if not match.group(0).endswith("."):
                return spoken
            return spoken + (_sentence_end_period(match.string, match.end()) if can_end else "")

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


def _symbols(text: str) -> str:
    if "*" in text:  # the two patterns are slow to look for, and most paragraphs have none
        text = _EMPHASIS_STARS.sub(r"\g<words>", text)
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
# The lowercase words a numbered "I" can come before, as a regular expression: "of", a
# listing word, or a citation and its number ("chapter 3", "sc. 2"). The no-word-lost check
# (tomecast.textprep) doesn't take an "I" before them for the pronoun.
NUMBERED_I_BEFORE = (
    rf"(?:{'|'.join(sorted({'of', *_LISTING_WORDS}))})\b"
    rf"|(?:{'|'.join(sorted(_CITATION_WORDS))})\.?\s*{_CITED}"
    rf"|[a-z]{{1,4}}\.\s*{_CITED}"
)
_WORD_AFTER = re.compile(r"\s+([^\W\d_]+)")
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


# --- Numbers --------------------------------------------------------------------------------

_DECADE = re.compile(r"(?<![\w.,/$])(?P<century>1\d|20)(?P<decade>\d)0['\u2019]?s\b")
_SHORT_DECADE = re.compile(r"(?<![\w.,/$])['\u2019]?(?P<decade>[1-9])0['\u2019]?s\b")
_ORDINAL = re.compile(rf"{_NOT_AFTER}(?P<n>{_NUMBER})(?i:st|nd|rd|th)\b")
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
        "war panic summer winter spring autumn fall class treaty battle revolution edict act year"
    ).split()
)
_YEAR_LINKS = frozenset({"to", "and", "through", "until", "till", "or", "\u2013", "-"})
_ERA_AFTER = re.compile(r"\s*(?:B\.?C\.?E?|A\.?D\.?|C\.?E\.?|BCE|CE|AD|BC)\b")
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
# often writes them: "1-1/2 oz." is "one and a half".
_MIXED_FRACTION = re.compile(
    r"(?<![\w./])(?P<w>\d+)[\s-](?P<n>\d+)/(?P<d>\d+)(?P<suffix>(?:st|nd|rd|th)s?)?"
    r"(?![\w/]|\.\d)"
)
_FRACTION = re.compile(
    r"(?<![\w./])(?P<n>\d+)/(?P<d>\d+)(?P<suffix>(?:st|nd|rd|th)s?)?(?![\w/]|\.\d)"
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
_OPERATOR_BEFORE = re.compile(r"[=+\u00d7\u00f7\u2212*]\s*$")  # = + times divide minus *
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
_SLASHED = re.compile(r"(?<![\w/.$])(?P<a>\d+)/(?P<b>\d+)(?:/(?P<c>\d+))?(?![\w/]|\.\d)")
_RANGE = re.compile(
    rf"{_NOT_AFTER}(?P<a>{_NUMBER})\s?[\u2013-]\s?(?P<b>{_NUMBER})(?![\w]|[.,]\d|-\d)"
)
_MINUS = re.compile(r"(?<![\w)\].,])[-\u2212](?=\d)")
_PLAIN_NUMBER = re.compile(rf"{_NOT_AFTER}(?P<whole>{_NUMBER})(?:\.(?P<frac>\d+))?")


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


def _is_year_context(text: str, match: re.Match[str]) -> bool:
    before = text[: match.start()]
    previous = _before_word(text, match.start())
    spaced = before.endswith(" ") or not before
    if _next_word(text, match.end()) in _QUANTITY_WORDS:
        return False
    if _ERA_AFTER.match(text, match.end()):
        return True
    if not spaced:
        return False
    if previous.lower() in _YEAR_BEFORE and re.search(r"[^\W\d_]\s*$", before):
        return True
    of_context = re.search(r"([^\W\d_]+)\s+of\s*$", before)
    return bool(of_context and of_context.group(1).lower() in _YEAR_AFTER_OF)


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

    # Single years, left to right: the second year of "between 1914 and 1918" counts too.
    pieces: list[str] = []
    cursor = 0
    last_year_end = -1
    for match in _YEAR.finditer(text):
        linked = last_year_end >= 0 and (
            text[last_year_end : match.start()].strip().lower() in _YEAR_LINKS
        )
        if linked or _is_year_context(text, match):
            pieces.append(text[cursor : match.start()])
            pieces.append(year(int(match["y"])))
            cursor = match.end()
            last_year_end = match.end()
    pieces.append(text[cursor:])
    return "".join(pieces)


def _ordinals(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        return ordinal(int(match["n"].replace(",", "")))

    return _ORDINAL.sub(replace, text)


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


def _slashed_numbers(text: str) -> str:
    """12/25 and 12/25/2020 are dates (month first); any other ``a/b`` says "a slash b"."""

    def replace(match: re.Match[str]) -> str:
        first, second, third = match["a"], match["b"], match["c"]
        month, day = int(first), int(second)
        is_date = len(first) <= 2 and len(second) <= 2 and 1 <= month <= 12 and _valid_day(day)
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
        if int(first.replace(",", "")) >= int(second.replace(",", "")):
            return match.group(0)
        return f"{spoken_number(first)} to {spoken_number(second)}"

    return _RANGE.sub(replace, text)


def _numbers(text: str) -> str:
    text = _MINUS.sub("minus ", text)

    def replace(match: re.Match[str]) -> str:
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


def _degrees_and_primes(text: str) -> str:
    """Say the signs eSpeak skips: "5℃" -> "5 degrees Celsius", and a prime or double prime
    after a number as feet and inches, or after degrees as minutes and seconds."""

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
    return _DEGREE_SIGN.sub(degrees, text)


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
# only with its full stop ("5 in."), since in "5 in the house" it is the word "in". "st." is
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
    "st": ("stone", "stone"),
}  # fmt: skip
_UNIT_NAMES = "|".join(re.escape(unit) for unit in sorted(_UNITS, key=len, reverse=True))
_ABBREVIATED_UNIT_AFTER = re.compile(rf"\s?(?P<unit>{_UNIT_NAMES})(?P<dot>\.?)(?![\w/])")
_FRACTION_CHARACTERS = "".join(_VULGAR)
# "5", "1,250", "2.5", "1½", "1 1/2", "½" and "3/4", with the unit after it.
_AMOUNT_AND_UNIT = re.compile(
    rf"(?<![\w.,/])(?P<amount>(?P<whole>{_NUMBER})(?:\.\d+)?"
    rf"(?:[\s-]?(?:[{_FRACTION_CHARACTERS}]|\d+/\d+))?|[{_FRACTION_CHARACTERS}]|\d+/\d+)"
    + _ABBREVIATED_UNIT_AFTER.pattern
)


# "21 st." or "1 st." is an ordinal with a space in it (as scanned books have), not stone.
_ORDINAL_ST_BEFORE = re.compile(r"(?<!1)1\s$")


def _is_unit(match: re.Match[str]) -> bool:
    """False for "in" written without its full stop: that is the word "in". "st" is stone only
    after a space and with its full stop, and not after a number that takes "st" ("21 st.")."""
    unit = match["unit"]
    if unit == "in":
        return bool(match["dot"])
    if unit == "st":
        start = match.start("unit")
        before = match.string[max(0, start - 3) : start]
        return (
            bool(match["dot"]) and before[-1:].isspace() and not _ORDINAL_ST_BEFORE.search(before)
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
    if _AMOUNT_START.search(text) is None:
        return text  # no amount, so no unit: most paragraphs

    def replace(match: re.Match[str]) -> str:
        if not _is_unit(match):
            return match.group(0)
        if match["unit"] == "pt" and _next_word(match.string, match.end()) in _TYPE_WORDS:
            return f"{match['amount']} point"
        one, many = _UNITS[match["unit"]]
        # One, or a fraction of one: "1 lb.", "½ lb." ("one half pound") and "3/4 lb.". Or
        # after "a": "a 12 in. ruler".
        start = match.start()
        singular = (
            match["amount"] == "1"
            or match["whole"] is None
            or _A_BEFORE_AMOUNT.search(match.string, max(0, start - 60), start) is not None
        )
        spoken = f"{match['amount']} {one if singular else many}"
        return spoken + (_sentence_end_period(match.string, match.end()) if match["dot"] else "")

    return _AMOUNT_AND_UNIT.sub(replace, text)


_STEPS: tuple[Callable[[str], str], ...] = (
    _grouped_numbers,
    _iso_dates,
    _dates,
    _times,
    _currency,
    _percentages,
    _units,
    _titles,
    _streets_and_saints,
    _latin_and_references,
    _symbols,
    _degrees_and_primes,
    _roman_numerals,
    _decades,
    _years,
    _ordinals,
    _fractions,
    _slashed_numbers,
    _phone_numbers,
    _enclosed_numbers,
    _ranges,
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
        "vol", "vols", "ch", "chap", "ca",
    }
)  # fmt: skip

# Lowercase letter-runs that the rules above legitimately turn into other words, so the
# "no word is lost" check doesn't flag them: the abbreviations, the letters of ones like
# "e.g.", "p.m." and "A.D.", the endings of "1st", "1990s" and "2/3rds", and units ("ft",
# "km/h").
CONSUMED_WORDS = EXPANDED_ABBREVIATIONS | frozenset(
    {
        "nd", "rd", "th", "e", "g", "i", "et", "al", "n", "b", "a", "k", "d", "m", "am", "pm",
        "ad", "bc", "ce", "bce", "s", "nds", "rds", "ths", "h",
    }
    | {unit for unit in _UNITS if unit.isalpha()}
)  # fmt: skip


class EnglishRules:
    """Text prep for English books."""

    language = "en"
    consumed_words = CONSUMED_WORDS

    def heading(self, text: str) -> str:
        """Prepare a chapter title: a bare numeral becomes a number, then the usual rules."""
        return self.body(_roman_heading(text))

    def body(self, text: str) -> str:
        """Prepare running text."""
        for step in _STEPS:
            text = step(text)
        return text
