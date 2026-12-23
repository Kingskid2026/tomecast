"""How the readers write a formula's parts (MathML's, and Word's own OMML) as text.

A formula's parts are set above, below or beside each other, so written one after another
they run together: a half was read "12" and 10⁶ "106". Here they're written as the rest of
Tomecast writes them, which text prep says in words ("10 to the power of six", "one half"):
``10^6``, ``x_1``, ``½``, ``(a+b)/c``, ``√2``. Where there's no such form (a table's cells, a
sum's limits), the parts are kept apart.

The parts are joined as strings, with marks at the edges where a part must not run into what
is next to it. :func:`settled` turns the marks into a space, a comma or nothing, once the text
on both sides is known. Books can't hold the marks: they're control characters, which the
readers remove (:func:`~tomecast.readers._decoding.readable_text`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from tomecast.book import MARKER_END, MARKER_START
from tomecast.ocr_latex import fraction as _plain_fraction
from tomecast.ocr_latex import plain_text, raised_as_text

MINUS = "\u2212"
# The marks, from the weakest: keeps two numbers apart ("5" and "10^6"); keeps two words or
# numbers apart ("3" and "½"); keeps two items of a list apart (a table's cells), numbers with a
# comma, or "3" and "½" would be three and a half, and "1" and "-2" a sum.
_NUMBERS = "\x01"
_WORDS = "\x02"
_ITEMS = "\x03"
_MARKS = re.compile(rf"[{_NUMBERS}{_WORDS}{_ITEMS}][\s{_NUMBERS}{_WORDS}{_ITEMS}]*")
_CLOSING = frozenset(".,;:!?)]}")
_OPENING = frozenset("([{")
_SIGNS = frozenset("-\u2212")

# A part that needs no brackets as a power, an index or a root: a number, a word.
_PLAIN = re.compile(r"[-\u2212]?(?:\d+(?:[.,]\d+)*|[^\W_]+)")
_NUMBER = re.compile(r"\d")
_ORDINAL_ENDINGS = frozenset({"st", "nd", "rd", "th", "er", "ère", "ème"})
_ENDS_IN_NUMBER_OR_LETTER = re.compile(r"(?:\d|(?<![^\W_])[^\W\d_]|\))$")
# Signs whose raised and lowered parts are limits ("the integral from 0 to 1"), never a power.
_BIG_SIGNS = frozenset("∫∬∭∮∯∰∑∏∐\u22c0\u22c1\u22c2\u22c3⨀⨁⨂⨄⨆")
_LIMIT_BARS = frozenset("|]")  # with both a lowered and a raised part: "[x²] from 0 to 1"
_VULGAR_FRACTIONS = frozenset("½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅐⅛⅜⅝⅞⅑⅒")
_IN_BRACKETS = re.compile(r"\([^()]*\)")
_TEX = re.compile(r"[\\^_{}]")


def settled(text: str) -> str:
    """The text with each mark turned into what its two sides need, if anything."""
    if not _MARKS.search(text):
        return text
    return _MARKS.sub(_gap, text)


def _gap(match: re.Match[str]) -> str:
    marks, text = match[0], match.string
    before = text[match.start() - 1] if match.start() else " "
    after = text[match.end()] if match.end() < len(text) else " "
    spaced = " " if any(char.isspace() for char in marks) else ""
    if before.isspace() or after.isspace():
        return spaced
    if _ITEMS in marks:
        if after in _CLOSING or before in _OPENING:
            return ""
        if (_is_word(before) or before == ")") and after in _SIGNS:
            return ", "
        return ", " if _is_number(before) and _is_number(after) else " "
    if spaced:
        return spaced
    if _WORDS in marks:
        return " " if _is_word(before) and _is_word(after) else ""
    return " " if _is_number(before) and _is_number(after) else ""


def _is_word(char: str) -> bool:
    return char.isalnum() or char in (MARKER_START, MARKER_END)


def _is_number(char: str) -> bool:
    return char.isnumeric()


def _part(text: str) -> str:
    """A part on its own: settled, with nothing around it."""
    return " ".join(settled(text).split())


def _bracketed(text: str) -> str:
    return text if _PLAIN.fullmatch(text) else f"({text})"


def apart(parts: Iterable[str]) -> str:
    """Parts with no better form, kept apart in the order they're written: a table's cells, a
    sum's limits."""
    return "".join(f"{_ITEMS}{part.strip()}" for part in parts) + _ITEMS


def word(text: str) -> str:
    """A name or a formula that isn't to run into the word after it ("sin", then "x")."""
    return f"{text}{_WORDS}"


def fraction(top: str, bottom: str) -> str:
    """ "½", "3⁄32", "a/b", "(a+1)/b"."""
    top, bottom = _part(top), _part(bottom)
    if not top or not bottom:
        return apart((top, bottom))
    return f"{_WORDS}{_plain_fraction(top, bottom)}{_WORDS}"


def power(base: str, raised: str) -> str:
    """ "10^6", "x^(n+1)". A mark or an ordinal's ending stays joined to what it's on
    ("90°", "4th"), and a big sign's raised part is its limit."""
    base, raised = _part(base), _part(raised)
    if not raised:
        return base
    if base[-1:] in _BIG_SIGNS and base:
        return apart((base, raised))
    if not base:  # what it's raised on, if anything, is outside: "10", then an empty base
        return f"{_WORDS if _NUMBER.match(raised) else ''}{raised}{_NUMBERS}"
    if not any(map(_is_word, raised)) or (
        raised in _ORDINAL_ENDINGS and _ENDS_IN_NUMBER_OR_LETTER.search(base)
    ):
        return f"{base}{raised}"
    return f"{_NUMBERS}{_base(base)}^{_bracketed(raised)}{_WORDS}"


def index(base: str, lowered: str) -> str:
    """ "x_1", which the voice says as "x one"."""
    base, lowered = _part(base), _part(lowered)
    if not lowered:
        return base
    if not base or base[-1] in _BIG_SIGNS:
        return apart((base, lowered))
    if not any(map(_is_word, lowered)):
        return f"{base}{lowered}"
    return f"{_NUMBERS}{_base(base)}_{_bracketed(lowered)}{_WORDS}"


def index_and_power(base: str, lowered: str, raised: str) -> str:
    """ "x_1^2", or a big sign and its limits, kept apart."""
    base, lowered, raised = _part(base), _part(lowered), _part(raised)
    if not base or not lowered or not raised:
        return power(index(base, lowered), raised)
    if base[-1] in _BIG_SIGNS | _LIMIT_BARS:
        return apart((base, lowered, raised))
    if not any(map(_is_word, raised)):
        return power(index(base, lowered), raised)
    return f"{_NUMBERS}{_base(base)}_{_bracketed(lowered)}^{_bracketed(raised)}{_WORDS}"


def _base(base: str) -> str:
    """What a power or an index is on. One that's a fraction or a power itself is bracketed."""
    compound = any(char in "/\u2044^" or char in _VULGAR_FRACTIONS for char in base)
    return f"({base})" if compound and not _IN_BRACKETS.fullmatch(base) else base


def root(degree: str, radicand: str) -> str:
    """ "√2", "√(x+1)", "√[4](16)", which text prep says as "the fourth root of sixteen"."""
    degree, radicand = _part(degree), _part(radicand)
    if not radicand:
        return apart((degree, radicand))
    if degree in ("", "2", "3"):
        sign = "∛" if degree == "3" else "√"
        radicand = f"({radicand})" if radicand[0] in _SIGNS else _bracketed(radicand)
        return f"{sign}{radicand}{_WORDS}"
    return f"√[{degree}]({radicand}){_WORDS}"


def fenced(opening: str, parts: Iterable[str], separators: str, closing: str) -> str:
    """ "(x, y)": what's in brackets, with a separator after each part but the last (the last
    separator goes on if there are more parts)."""
    text = ""
    for position, part in enumerate(parts):
        if position:
            separator = separators[min(position, len(separators)) - 1] if separators else ""
            space = " " if separator and separator not in ",;" else ""
            text += f"{space}{separator}{_ITEMS if not separator else ' '}"
        text += _part(part)
    return f"{opening}{text}{closing}"


def in_words(source: str) -> str:
    """A formula's description, or its TeX source, as text, for one with nothing else to read."""
    if _TEX.search(source):
        source = raised_as_text(plain_text(rf"\({source}\)").text)
    return " ".join(source.split())
