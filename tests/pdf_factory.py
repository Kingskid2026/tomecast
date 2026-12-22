"""Build small PDF files for tests, from scratch: text pages, bookmarks, an image, metadata,
turned pages and damaged ones.

Only public-domain text goes into these files (see AGENTS.md). The PDF syntax is written by
hand, so the tests need no PDF library besides the one under test, and every byte is known.

Text uses the standard Times and Helvetica fonts (not embedded; every PDF reader has their
metrics) with WinAnsiEncoding, so text is encoded as Windows-1252, or TeX's symbol font (see
:data:`FONTS`). A line is a list of spans; a span may be raised and smaller, for superscript
footnote markers.

The "typeset" fonts set text the way TeX does, for books typeset with ligatures: see
:data:`TYPESET_FONTS`.
"""

from __future__ import annotations

import math
import re
import textwrap
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

# A 6 x 9 inch page, the usual size of a trade paperback, in points.
PAGE_WIDTH = 432.0
PAGE_HEIGHT = 648.0
MARGIN = 54.0
BODY_SIZE = 11.0
LEADING = 14.0

FONTS = {
    "regular": "Times-Roman",
    "bold": "Times-Bold",
    "italic": "Times-Italic",
    "sans": "Helvetica",
    "mono": "Courier",  # monospaced: every glyph is 0.6 em wide, however narrow its ink
    # Computer Modern's symbol font, as many TeX books embed it: with no ToUnicode map, so its
    # prime, at the code of "0", reads "0". See _TEX_SYMBOL_CODES for its other glyphs.
    "tex-symbols": "CMSY8",
}
# The "tex-symbols" font's other glyphs, which a ToUnicode map gives only these codes (the
# rest, "0" among them, read as WinAnsiEncoding has them): the circle TeX raises for a
# degree, as PDFium reads an embedded CMSY's (a white bullet, U+25E6) or as a ToUnicode map
# may give it (a ring operator, U+2218), and a prime that a map gives as a prime.
_TEX_SYMBOL_CODES = {"\u25e6": 0xF0, "\u2218": 0xF1, "\u2032": 0xF2}

# Type 3 fonts of plain rectangles, set like a TeX book: "ﬀ", "ﬁ", "ﬂ", "ﬃ" and "ﬄ" in a
# span's text are each drawn as one ligature glyph, as wide as Computer Modern's, and spaces
# are gaps between words, not glyphs. Each font's ToUnicode map says what a ligature glyph
# stands for: its letters ("typeset"), the ligature character ("typeset-forms"), or, for ﬁ
# and ﬂ, the private-use code points old Windows fonts gave them, U+F001 and U+F002
# ("typeset-private"). The rest of _TYPESET_GLYPHS are glyphs that share a spot with their
# neighbours, accents drawn as glyphs of their own, characters beyond U+FFFF, and glyphs the
# ToUnicode map gives private-use code points. All other text in these fonts must be
# printable ASCII. "typeset-icons" is "typeset-private" under an icon font's name (Font
# Awesome's, as a web page printed to PDF has it: see _TYPESET_NAMES), so its ﬁ and ﬂ are
# U+F001 and U+F002, which are icons in Font Awesome.
TYPESET_FONTS = {
    "typeset": "letters",
    "typeset-forms": "forms",
    "typeset-private": "private",
    "typeset-icons": "private",
}
_TYPESET_NAMES = {"typeset-icons": "FontAwesome5Free-Solid"}  # their /BaseFont, if any
_TYPESET_LETTER = 500  # a printable ASCII glyph's width, in thousandths of an em
_TYPESET_SPACE = 333  # the gap between words


@dataclass(frozen=True, slots=True)
class _Glyph:
    """A typeset-font glyph besides printable ASCII: its code, its width (how far it moves
    the pen), the left and right edges of its box from the pen, and its ToUnicode text.
    ``kerns`` move the pen before and after the glyph, as TJ numbers do (in thousandths of
    an em; a positive number moves it back), the way accents are placed over a letter."""

    code: int
    width: int
    left: int
    right: int
    text: str
    kerns: tuple[int, int] = (0, 0)


_TYPESET_GLYPHS = {
    "\ufb00": _Glyph(1, 583, 20, 563, "ff"),
    "\ufb01": _Glyph(2, 556, 20, 536, "fi"),
    "\ufb02": _Glyph(3, 556, 20, 536, "fl"),
    "\ufb03": _Glyph(4, 833, 20, 813, "ffi"),
    "\ufb04": _Glyph(5, 833, 20, 813, "ffl"),
    # A combining acute that doesn't move the pen, drawn back over the letter before it.
    "\u0301": _Glyph(6, 0, -400, -100, "\u0301"),
    "\u200b": _Glyph(7, 0, 0, 0, "\u200b"),  # a zero-width space: no width, no ink
    "\u2026": _Glyph(8, 1000, 20, 980, "..."),  # an ellipsis, mapped to three full stops
    "\u00f6": _Glyph(9, 500, 20, 480, "o\u0308"),  # an ö, mapped to o and a combining diaeresis
    # Characters beyond U+FFFF, which PDFium gives as two UTF-16 halves: math italic x and
    # y, math bold A (as Word's and LuaLaTeX's math fonts map them), and an emoji.
    "\U0001d465": _Glyph(0xA4, 500, 20, 480, "\U0001d465"),
    "\U0001d466": _Glyph(0xA5, 500, 20, 480, "\U0001d466"),
    "\U0001d400": _Glyph(0xA6, 500, 20, 480, "\U0001d400"),
    "\U0001f600": _Glyph(0xA7, 1000, 20, 980, "\U0001f600"),
    # Accents drawn as glyphs of their own. TeX draws one before its letter, moving the pen
    # on a little, drawing the accent (half an em wide) and moving back to where the letter
    # starts: its ink is over the letter's. Others draw it after the letter, moving the pen
    # back over the letter and then on again past it. The circumflex is narrower than the
    # acute, so the two stacked on one letter (TeX draws one after the other) aren't one glyph.
    "\u00b4": _Glyph(0xA8, 500, 20, 480, "\u00b4", kerns=(-100, 600)),  # acute
    "\u00b8": _Glyph(0xA9, 500, 20, 480, "\u00b8", kerns=(-100, 600)),  # cedilla
    "\u02c6": _Glyph(0xAA, 500, 60, 440, "\u02c6", kerns=(-100, 600)),  # circumflex
    "\u00a8": _Glyph(0xAB, 333, 20, 313, "\u00a8", kerns=(450, -117)),  # diaeresis, after
    "\u0131": _Glyph(0xAC, 500, 20, 480, "\u0131"),  # a dotless i, for an accent to go on
    # A glyph whose ToUnicode text is a private-use code point that means nothing outside
    # its font (an ornament, a symbol font's letter).
    "\ue000": _Glyph(0xAD, 500, 20, 480, "\ue000"),
    # Old-style figures and small capitals from an Adobe expert font, mapped to Adobe's
    # corporate-use code points: U+F730 to U+F739 for 0 to 9, U+F761 to U+F77A for a to z.
    **{chr(0xF730 + n): _Glyph(0x80 + n, 500, 20, 480, chr(0xF730 + n)) for n in range(10)},
    **{chr(0xF761 + n): _Glyph(0x8A + n, 500, 20, 480, chr(0xF761 + n)) for n in range(26)},
}
_PRIVATE_LIGATURES = {"\ufb01": "\uf001", "\ufb02": "\uf002"}

_FONT_KEYS = {name: f"F{number}" for number, name in enumerate([*FONTS, *TYPESET_FONTS], start=1)}


@dataclass(frozen=True, slots=True)
class Span:
    """A run of text in one font. ``rise`` lifts it above the line, as superscripts are.
    ``word_gap`` is the gap between words in the typeset fonts, in thousandths of an em:
    wider than a space to justify a line (see :func:`justified_line`)."""

    text: str
    size: float = BODY_SIZE
    font: str = "regular"
    rise: float = 0.0
    word_gap: float = _TYPESET_SPACE


@dataclass(frozen=True, slots=True)
class Line:
    """One line of text, drawn from ``(x, y)`` (its baseline) left to right, or turned
    ``angle`` degrees anticlockwise about that point (90: reading upwards). ``stretch`` makes
    it that many times as wide without making it taller, as OCR programs fit a word to its
    picture. ``slant`` leans its letters to the right by that much of their height, as programs
    make an italic of a font that has none."""

    x: float
    y: float
    spans: tuple[Span, ...]
    angle: float = 0
    invisible: bool = False  # drawn in render mode 3, as OCR programs lay text over a scan
    stretch: float = 1.0
    slant: float = 0.0


@dataclass(frozen=True, slots=True)
class Picture:
    """A plain grey image filling a rectangle."""

    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True, slots=True)
class Rule:
    """A thin horizontal line drawn as a filled box, like the short rule over footnotes."""

    x: float
    y: float
    width: float
    thickness: float = 0.4


@dataclass(slots=True)
class PdfPage:
    """One page: lines of text, pictures and rules.

    ``rotate`` is the page's /Rotate: it's shown turned that many degrees clockwise. Its lines,
    pictures, rules and size are given as the page is shown, and drawn turned back, as
    pdflscape makes landscape pages, so text that is upright here reads upright on screen (see
    :meth:`turned_in_viewer` for a page turned with its text left as drawn). ``damaged``
    replaces the page's content stream with Flate data that can't be decoded, as in a broken
    download.
    """

    lines: list[Line] = field(default_factory=list)
    pictures: list[Picture] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)
    width: float = PAGE_WIDTH
    height: float = PAGE_HEIGHT
    rotate: int = 0
    damaged: bool = False

    def drawn(self, x: float, y: float) -> tuple[float, float]:
        """Where a point on the page as shown is drawn, before the page is turned."""
        if self.rotate == 90:
            return self.height - y, x
        if self.rotate == 180:
            return self.width - x, self.height - y
        if self.rotate == 270:
            return y, self.width - x
        return x, y

    @property
    def media_box(self) -> tuple[float, float]:
        """The page's width and height as drawn."""
        if self.rotate in (90, 270):
            return self.height, self.width
        return self.width, self.height

    def turned_in_viewer(self, rotate: int) -> PdfPage:
        """This page (not turned) turned ``rotate`` degrees clockwise in a viewer and saved:
        only its /Rotate changes, so its lines are drawn just as before, upright as drawn and
        turned as shown. Pictures and rules aren't carried over."""
        assert not self.rotate, "only a page that isn't turned yet"
        across = rotate in (90, 270)
        width, height = (self.height, self.width) if across else (self.width, self.height)
        turned = PdfPage(width=width, height=height, rotate=rotate)
        for line in self.lines:  # where each line is shown: the inverse of PdfPage.drawn
            x, y = {
                90: (line.y, height - line.x),
                180: (width - line.x, height - line.y),
                270: (width - line.y, line.x),
            }[rotate]
            angle = (line.angle - rotate) % 360  # drawn turned back by nothing
            turned.lines.append(Line(x, y, line.spans, angle=angle))
        return turned


@dataclass(frozen=True, slots=True)
class Bookmark:
    """An outline entry pointing at the top of a page (0-based), with optional children.

    ``left`` and ``top`` are the point it points at in the page's own space, as drawn (on a
    turned page, see :meth:`PdfPage.drawn`), as hyperref writes them.
    """

    title: str
    page: int
    children: tuple[Bookmark, ...] = ()
    top: float | None = None  # the y the entry points at; None means the page's top
    left: float = 0  # and its x


def spans(text: str, size: float = BODY_SIZE, font: str = "regular") -> tuple[Span, ...]:
    """Split ``text`` into spans, where ``^...^`` marks a superscript (a footnote marker)."""
    parts = text.split("^")
    result: list[Span] = []
    for index, part in enumerate(parts):
        if not part:
            continue
        if index % 2:
            result.append(Span(part, size=round(size * 0.62, 1), font=font, rise=size * 0.36))
        else:
            result.append(Span(part, size=size, font=font))
    return tuple(result)


# What TeX raises from its symbol font: a prime, and the circle of a degree ("45^\\circ"),
# which PDFium reads as a white bullet (U+25E6) or, through a ToUnicode map, a ring operator
# (U+2218).
_TEX_RAISED = re.compile("([\u2032\u25e6\u2218])")


def tex_spans(text: str, *, mapped: bool = False) -> tuple[Span, ...]:
    """``text`` as spans (``^...^`` is raised), with each prime ("\u2032") and circle
    ("\u25e6", "\u2218") raised in TeX's symbol font (``FONTS["tex-symbols"]``), as TeX sets
    "f\u2032(x)" and "45\u25e6". A prime is that font's "0", which reads "0" with no Unicode
    map, or with ``mapped`` a glyph the font's ToUnicode map gives as a prime."""
    small = round(BODY_SIZE * 0.62, 1)
    result: list[Span] = []
    for number, part in enumerate(_TEX_RAISED.split(text)):
        if number % 2:
            glyph = "0" if part == "\u2032" and not mapped else part
            result.append(Span(glyph, size=small, font="tex-symbols", rise=BODY_SIZE * 0.36))
        elif part:
            result += spans(part)
    return tuple(result)


class PageBuilder:
    """Lays text out on a page from the top down, like a typesetter with fixed line breaks.

    Tests give the exact lines, so they know where every line ends. ``x`` and ``width``
    describe the column being filled.
    """

    def __init__(
        self,
        *,
        x: float = MARGIN,
        width: float = PAGE_WIDTH - 2 * MARGIN,
        top: float = PAGE_HEIGHT - MARGIN,
        size: float = BODY_SIZE,
        leading: float = LEADING,
    ) -> None:
        self.page = PdfPage()
        self.x = x
        self.width = width
        self.y = top - size  # the first baseline
        self.size = size
        self.leading = leading

    def column(self, x: float, width: float, top: float) -> PageBuilder:
        """Move to another column; text continues from its top."""
        self.x, self.width, self.y = x, width, top - self.size
        return self

    def line(
        self,
        text: str,
        *,
        indent: float = 0.0,
        size: float | None = None,
        font: str = "regular",
        y: float | None = None,
        x: float | None = None,
    ) -> PageBuilder:
        """One line at the current position (or at ``y``/``x``), then move down a line."""
        size = size if size is not None else self.size
        at_y = y if y is not None else self.y
        at_x = x if x is not None else self.x + indent
        self.page.lines.append(Line(at_x, at_y, spans(text, size, font)))
        if y is None:
            self.y -= self.leading * size / self.size
        return self

    def paragraph(
        self,
        lines: Sequence[str],
        *,
        indent: float = 18.0,
        size: float | None = None,
        font: str = "regular",
    ) -> PageBuilder:
        """A paragraph whose first line is indented (``indent=0`` for a flush start)."""
        for number, text in enumerate(lines):
            self.line(text, indent=indent if number == 0 else 0.0, size=size, font=font)
        return self

    def heading(self, text: str, *, size: float = 18.0, font: str = "bold") -> PageBuilder:
        """A heading line in a bigger font, with space around it."""
        self.y -= size - self.size
        self.line(text, size=size, font=font)
        self.y -= self.leading
        return self

    def gap(self, points: float) -> PageBuilder:
        self.y -= points
        return self

    def running_head(self, number: int, title: str, *, size: float = 9.0) -> PageBuilder:
        """A running header across the top margin in two pieces, as typeset books have it:
        the page number at the outer margin and the title at the other ("12 ... THE GIFT" on
        a left-hand page, "THE GIFT ... 13" on a right-hand one)."""
        y = self.page.height - 32
        right = self.page.width - MARGIN
        label = str(number)
        number_x, title_x = (MARGIN, right - len(title) * size * 0.6)
        if number % 2:  # a right-hand page
            number_x, title_x = right - len(label) * size * 0.5, MARGIN
        self.page.lines.append(Line(number_x, y, spans(label, size)))
        self.page.lines.append(Line(title_x, y, spans(title, size)))
        return self

    def header(self, text: str, *, size: float = 9.0) -> PageBuilder:
        """A running header in the top margin, centred-ish."""
        self.page.lines.append(
            Line(
                self.page.width / 2 - len(text) * size * 0.25,
                self.page.height - 32,
                spans(text, size),
            )
        )
        return self

    def footer(self, text: str, *, size: float = 9.0) -> PageBuilder:
        """A footer (often the page number) in the bottom margin, centred-ish."""
        self.page.lines.append(
            Line(self.page.width / 2 - len(text) * size * 0.25, 30, spans(text, size))
        )
        return self

    def footnotes(self, notes: Sequence[str], *, size: float = 8.5) -> PageBuilder:
        """Footnote lines at the foot of the text block, under the body, in a smaller font."""
        y = MARGIN + 6 + (len(notes) - 1) * size * 1.25
        for text in notes:
            self.page.lines.append(Line(self.x, y, spans(text, size)))
            y -= size * 1.25
        return self

    def picture(self, x: float, y: float, width: float, height: float) -> PageBuilder:
        self.page.pictures.append(Picture(x, y, width, height))
        return self

    def rule(self, y: float, width: float = 144.0, *, x: float | None = None) -> PageBuilder:
        """A rule ``width`` points long at height ``y``, from the column's left edge (or
        ``x``): LaTeX and Word draw a 2-inch one over a page's footnotes."""
        self.page.rules.append(Rule(self.x if x is None else x, y, width))
        return self

    def ink_lines(
        self, count: int, *, y: float, x: float | None = None, marks: int = 30, size: float = 8.0
    ) -> PageBuilder:
        """``count`` lines of printed type as a scan's picture has it, with no text behind
        them (for the OCR pass's checks on the ink): ``marks`` letter-like marks a line, each
        an "L" ``size`` points tall and half as wide, half a mark apart, the first line's foot
        at ``y`` and the rest a line and a half apart below it, from the column's left edge
        (or ``x``). Drawn under any picture, so a page of them has none."""
        left = self.x if x is None else x
        for number in range(count):
            foot = y - number * size * 1.5
            for mark in range(marks):
                at = left + mark * size
                self.page.rules.append(Rule(at, foot, size / 8, size))  # the stem
                self.page.rules.append(Rule(at, foot, size / 2, size / 8))  # the foot
        return self

    def fraction(
        self, before: str, top: str, bottom: str, after: str, *, y: float | None = None
    ) -> PageBuilder:
        """A line with ``before``, a stacked fraction (small ``top`` raised over small
        ``bottom`` lowered, as TeX sets "8/9" in a line of text), then ``after``, at the
        current position (or at ``y``). In the typeset font, whose glyph widths are known, so
        the fraction sits exactly between the words."""
        at_y = y if y is not None else self.y
        small = round(self.size * 0.62, 1)
        x = self.x + typeset_width(f"{before} ", self.size)
        self.page.lines += [
            Line(self.x, at_y, (Span(before, size=self.size, font="typeset"),)),
            Line(x, at_y, (Span(top, size=small, font="typeset", rise=self.size * 0.36),)),
            Line(x, at_y, (Span(bottom, size=small, font="typeset", rise=-self.size * 0.3),)),
            Line(
                x + typeset_width(max(top, bottom, key=len), small) + 0.5,
                at_y,
                (Span(after, size=self.size, font="typeset"),),
            ),
        ]
        if y is None:
            self.y -= self.leading
        return self


@dataclass(frozen=True, slots=True)
class ScanWord:
    """One word of an OCR layer: its type size, how far it's stretched across, and how far its
    baseline is above its line's."""

    text: str
    size: float = BODY_SIZE
    stretch: float = 1.0
    rise: float = 0.0


def ocr_layer(
    lines: Sequence[tuple[float, float, Sequence[ScanWord]]],
    *,
    tilt: float = 0.0,
    rotate: int = 0,
    gap: float = 5.0,
    width: float = PAGE_WIDTH,
    height: float = PAGE_HEIGHT,
) -> PdfPage:
    """A scanned page with the invisible text an OCR program lays over its picture: each word
    drawn on its own, squeezed or stretched to fit. A line is the ``x`` and ``y`` it starts at
    and its words, ``gap`` points apart. ``tilt`` is how far the page was turned on the
    scanner (degrees, anticlockwise, about its middle), and ``rotate`` its /Rotate."""
    page = PdfPage(width=width, height=height, rotate=rotate)
    page.pictures.append(Picture(0, 0, width, height))
    cos, sin = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    for x, y, words in lines:
        for word in words:
            across, up = x - width / 2, y + word.rise - height / 2
            page.lines.append(
                Line(
                    width / 2 + across * cos - up * sin,
                    height / 2 + across * sin + up * cos,
                    (Span(word.text, word.size, "mono"),),
                    angle=tilt,
                    invisible=True,
                    stretch=word.stretch,
                )
            )
            x += 0.6 * word.size * word.stretch * len(word.text) + gap  # Courier's width
    return page


def typeset_width(text: str, size: float = BODY_SIZE) -> float:
    """How wide ``text`` (printable ASCII) is set in a typeset font, from the first letter's
    start to the last one's end, with the usual gaps between words."""
    words = text.split(" ")
    units = _TYPESET_LETTER * sum(map(len, words)) + _TYPESET_SPACE * (len(words) - 1)
    return units / 1000 * size


def justified_line(x: float, y: float, text: str, width: float, size: float = BODY_SIZE) -> Line:
    """A line of ``text`` in the "typeset" font, its word gaps widened so that it fills
    ``width`` exactly, as a justified line does."""
    words = text.split(" ")
    letters = _TYPESET_LETTER * sum(map(len, words))
    gap = (width / size * 1000 - letters) / (len(words) - 1)
    if not _TYPESET_SPACE <= gap < 1000:
        raise ValueError(f"{text!r} can't be justified to {width} points")
    return Line(x, y, (Span(text, size, "typeset", word_gap=gap),))


def wrap(text: str, width: int = 62, *, hyphenate: bool = False) -> list[str]:
    """Break a paragraph into lines of about ``width`` characters (for long sample text).

    With ``hyphenate``, a long word (eight letters or more) that doesn't fit is split over
    two lines with a hyphen, as typesetters do: "Dillingham" becomes "Dillin-" and "gham".
    """
    if not hyphenate:
        return textwrap.wrap(text, width, break_on_hyphens=False)
    lines: list[str] = []
    line = ""
    for word in text.split():
        if not line:
            line = word
        elif len(line) + 1 + len(word) <= width:
            line = f"{line} {word}"
        elif word.isalpha() and len(word) >= 8 and len(line) + 5 <= width:
            cut = min(len(word) - 3, width - len(line) - 2)
            lines.append(f"{line} {word[:cut]}-")
            line = word[cut:]
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


# --- Writing the file ------------------------------------------------------------------------


def _pdf_string(text: str) -> bytes:
    """A PDF text string: Windows-1252 bytes in hex, or UTF-16BE (with a BOM) if needed."""
    try:
        data = text.encode("cp1252")
    except UnicodeEncodeError:
        data = b"\xfe\xff" + text.encode("utf-16-be")
    return b"<" + data.hex().encode() + b">"


def _tex_symbols(text: str, font: str) -> str:
    """``text`` with the "tex-symbols" font's glyphs at their codes (see _TEX_SYMBOL_CODES)."""
    if font != "tex-symbols":
        return text
    return text.translate({ord(char): code for char, code in _TEX_SYMBOL_CODES.items()})


def _typeset_text(text: str, word_gap: float = _TYPESET_SPACE) -> bytes:
    """Text in a typeset font, as a TJ array: a ligature character is its glyph's code, and a
    space is a gap the width of a space (or ``word_gap``), as TeX leaves it. A glyph with
    kerns has them around it."""
    words = []
    for word in text.split(" "):
        parts: list[bytes] = []
        codes = bytearray()
        for character in word:
            glyph = _TYPESET_GLYPHS.get(character)
            if glyph is not None and glyph.kerns != (0, 0):
                before, after = glyph.kerns
                parts += [
                    b"<" + codes.hex().encode() + b">",
                    str(before).encode(),
                    b"<" + bytes([glyph.code]).hex().encode() + b">",
                    str(after).encode(),
                ]
                codes = bytearray()
            elif glyph is not None:
                codes.append(glyph.code)
            elif "!" <= character <= "~":
                codes.append(ord(character))
            else:
                raise ValueError(f"the typeset fonts have no {character!r}")
        parts.append(b"<" + codes.hex().encode() + b">")
        words.append(b" ".join(parts))
    return b"[" + f" -{word_gap:.2f} ".encode().join(words) + b"] TJ"


def _typeset_font(objects: _Objects, ligatures: str, name: str | None = None) -> int:
    """A Type 3 font: printable ASCII, five ligatures and the glyphs of _TYPESET_GLYPHS, each
    a filled rectangle inside its box (or nothing, for an empty box), and a ToUnicode map
    from codes to text. ``name`` is its /BaseFont, which a Type 3 font needn't have."""
    letter = _Glyph(0, _TYPESET_LETTER, 20, _TYPESET_LETTER - 20, "")
    shapes = {code: letter for code in range(ord("!"), ord("~") + 1)}
    shapes.update((glyph.code, glyph) for glyph in _TYPESET_GLYPHS.values())
    procedures: dict[tuple[int, int, int], int] = {}
    for glyph in shapes.values():
        shape = (glyph.width, glyph.left, glyph.right)
        if shape not in procedures:
            width = glyph.right - glyph.left
            ink = f" {glyph.left} 0 {width} 700 re f" if width > 0 else ""
            procedures[shape] = objects.stream(
                f"{glyph.width} 0 {glyph.left} 0 {glyph.right} 700 d1{ink}".encode()
            )
    codes = sorted(shapes)
    first, last = codes[0], codes[-1]
    to_unicode = []
    for character, glyph in _TYPESET_GLYPHS.items():
        text = glyph.text
        if "\ufb00" <= character <= "\ufb06" and ligatures == "forms":
            text = character
        elif ligatures == "private":
            text = _PRIVATE_LIGATURES.get(character, text)
        to_unicode.append(f"<{glyph.code:02X}> <{text.encode('utf-16-be').hex().upper()}>\n")
    cmap = objects.stream(
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        b"/CMapName /Typeset def /CMapType 2 def\n"
        b"1 begincodespacerange <00> <FF> endcodespacerange\n"
        b"1 beginbfrange <21> <7E> <0021> endbfrange\n"
        + f"{len(to_unicode)} beginbfchar\n{''.join(to_unicode)}endbfchar\n".encode()
        + b"endcmap CMapName currentdict /CMap defineresource pop end end"
    )  # fmt: skip
    differences = " ".join(f"{code} /g{code}" for code in codes)
    char_procs = " ".join(
        f"/g{code} {procedures[(shapes[code].width, shapes[code].left, shapes[code].right)]} 0 R"
        for code in codes
    )
    width_list = " ".join(
        str(shapes[code].width if code in shapes else 0) for code in range(first, last + 1)
    )
    base_font = f"/BaseFont /{name} " if name is not None else ""
    return objects.add(
        f"<< /Type /Font /Subtype /Type3 {base_font}/FontBBox [0 0 1000 700] "
        f"/FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << {char_procs} >> "
        f"/Encoding << /Type /Encoding /Differences [{differences}] >> "
        f"/FirstChar {first} /LastChar {last} /Widths [{width_list}] /Resources << >> "
        f"/ToUnicode {cmap} 0 R >>".encode()
    )


_QUARTERS: dict[float, tuple[float, float]] = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}


def _content(page: PdfPage) -> bytes:
    out: list[bytes] = []
    for rule in page.rules:
        x0, y0 = page.drawn(rule.x, rule.y)
        x1, y1 = page.drawn(rule.x + rule.width, rule.y + rule.thickness)
        out.append(
            f"{min(x0, x1):.2f} {min(y0, y1):.2f} {abs(x1 - x0):.2f} {abs(y1 - y0):.2f} re f"
            .encode()
        )  # fmt: skip
    for number, picture in enumerate(page.pictures, start=1):
        x0, y0 = page.drawn(picture.x, picture.y)
        x1, y1 = page.drawn(picture.x + picture.width, picture.y + picture.height)
        out.append(
            f"q {abs(x1 - x0):.2f} 0 0 {abs(y1 - y0):.2f} {min(x0, x1):.2f} {min(y0, y1):.2f} cm "
            f"/Im{number} Do Q".encode()
        )
    for line in page.lines:
        # A text matrix that turns the line by its angle, plus the page's turn undone.
        x, y = page.drawn(line.x, line.y)
        turn = (line.angle + page.rotate) % 360
        cos, sin = _QUARTERS.get(turn) or (
            round(math.cos(math.radians(turn)), 5),
            round(math.sin(math.radians(turn)), 5),
        )
        across, up = cos * line.stretch, sin * line.stretch
        lean, tall = line.slant * cos - sin, line.slant * sin + cos
        mode = "3 Tr " if line.invisible else ""  # invisible, as OCR programs draw text
        parts = [f"BT {mode}{across} {up} {lean} {tall} {x:.2f} {y:.2f} Tm".encode()]
        for span in line.spans:
            parts.append(
                f"/{_FONT_KEYS[span.font]} {span.size:.2f} Tf {span.rise:.2f} Ts ".encode()
                + (
                    _typeset_text(span.text, span.word_gap)
                    if span.font in TYPESET_FONTS
                    else _pdf_string(_tex_symbols(span.text, span.font)) + b" Tj"
                )
            )
        parts.append(b"ET")
        out.append(b" ".join(parts))
    return b"\n".join(out)


class _Objects:
    """PDF objects numbered from 1, written with a cross-reference table."""

    def __init__(self) -> None:
        self.bodies: list[bytes] = []

    def reserve(self) -> int:
        self.bodies.append(b"")
        return len(self.bodies)

    def set(self, number: int, body: bytes) -> None:
        self.bodies[number - 1] = body

    def add(self, body: bytes) -> int:
        number = self.reserve()
        self.set(number, body)
        return number

    def stream(
        self, data: bytes, extra: bytes = b"", *, compress: bool = True, damaged: bool = False
    ) -> int:
        if compress:
            data = zlib.compress(data)
            extra += b" /Filter /FlateDecode"
        if damaged:  # a zlib header, then a block of a type that doesn't exist: undecodable
            data = data[:2] + b"\xff" * (len(data) - 2)
        return self.add(
            b"<< /Length " + str(len(data)).encode() + extra + b" >>\nstream\n" + data
            + b"\nendstream"
        )  # fmt: skip

    def write(self, root: int, info: int | None, encrypt: int | None) -> bytes:
        out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for number, body in enumerate(self.bodies, start=1):
            offsets.append(len(out))
            out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(self.bodies) + 1}\n0000000000 65535 f \n".encode()
        for offset in offsets:
            out += f"{offset:010d} 00000 n \n".encode()
        trailer = f"<< /Size {len(self.bodies) + 1} /Root {root} 0 R".encode()
        if info is not None:
            trailer += f" /Info {info} 0 R".encode()
        if encrypt is not None:
            file_id = b"<" + bytes(range(16)).hex().encode() + b">"
            trailer += f" /Encrypt {encrypt} 0 R /ID [".encode() + file_id + file_id + b"]"
        out += b"trailer\n" + trailer + b" >>\nstartxref\n" + str(xref).encode() + b"\n%%EOF\n"
        return bytes(out)


def build_pdf(
    path: Path,
    pages: Sequence[PdfPage],
    *,
    title: str | None = None,
    author: str | None = None,
    outline: Sequence[Bookmark] = (),
    encrypted: bool = False,
) -> Path:
    """Write ``pages`` to ``path`` as a PDF and return the path.

    ``encrypted=True`` adds a password-security dictionary whose checks fail, so the file
    can't be opened without a password (as a reader sees a password-protected PDF).
    """
    objects = _Objects()
    catalog = objects.reserve()
    page_tree = objects.reserve()
    tex_map = objects.stream(
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        b"/CMapName /TeXSymbols def /CMapType 2 def\n"
        b"1 begincodespacerange <00> <FF> endcodespacerange\n"
        + f"{len(_TEX_SYMBOL_CODES)} beginbfchar\n".encode()
        + "".join(
            f"<{code:02X}> <{ord(char):04X}>\n" for char, code in _TEX_SYMBOL_CODES.items()
        ).encode()
        + b"endbfchar\nendcmap CMapName currentdict /CMap defineresource pop end end"
    )  # fmt: skip
    fonts = {
        name: objects.add(
            f"<< /Type /Font /Subtype /Type1 /BaseFont /{base} /Encoding /WinAnsiEncoding"
            f"{f' /ToUnicode {tex_map} 0 R' if name == 'tex-symbols' else ''} >>".encode()
        )
        for name, base in FONTS.items()
    }  # fmt: skip
    for name, ligatures in TYPESET_FONTS.items():
        fonts[name] = _typeset_font(objects, ligatures, _TYPESET_NAMES.get(name))
    font_resources = " ".join(f"/{_FONT_KEYS[name]} {number} 0 R" for name, number in fonts.items())
    grey = objects.stream(
        bytes([150, 150, 150] * 4),
        b" /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB"
        b" /BitsPerComponent 8",
    )
    page_numbers = []
    for page in pages:
        content = objects.stream(_content(page), damaged=page.damaged)
        images = " ".join(f"/Im{n} {grey} 0 R" for n in range(1, len(page.pictures) + 1))
        width, height = page.media_box
        rotate = f" /Rotate {page.rotate}" if page.rotate else ""
        page_numbers.append(
            objects.add(
                f"<< /Type /Page /Parent {page_tree} 0 R /MediaBox [0 0 {width:.0f} "
                f"{height:.0f}]{rotate} /Resources << /Font << {font_resources} >> "
                f"/XObject << {images} >> >> /Contents {content} 0 R >>".encode()
            )
        )
    kids = " ".join(f"{number} 0 R" for number in page_numbers)
    objects.set(page_tree, f"<< /Type /Pages /Kids [{kids}] /Count {len(page_numbers)} >>".encode())
    catalog_body = f"<< /Type /Catalog /Pages {page_tree} 0 R".encode()
    if outline:
        outlines = _write_outline(objects, outline, page_numbers, pages)
        catalog_body += f" /Outlines {outlines} 0 R /PageMode /UseOutlines".encode()
    objects.set(catalog, catalog_body + b" >>")

    info = None
    if title is not None or author is not None:
        entries = b""
        if title is not None:
            entries += b" /Title " + _pdf_string(title)
        if author is not None:
            entries += b" /Author " + _pdf_string(author)
        info = objects.add(b"<<" + entries + b" >>")
    encrypt = None
    if encrypted:
        junk = b"<" + bytes(range(32)).hex().encode() + b">"
        encrypt = objects.add(
            b"<< /Filter /Standard /V 1 /R 2 /O " + junk + b" /U " + junk + b" /P -4 >>"
        )
    path.write_bytes(objects.write(catalog, info, encrypt))
    return path


def _write_outline(
    objects: _Objects,
    outline: Sequence[Bookmark],
    page_numbers: Sequence[int],
    pages: Sequence[PdfPage],
) -> int:
    root = objects.reserve()

    def write_level(entries: Sequence[Bookmark], parent: int) -> tuple[int, int, int]:
        numbers = [objects.reserve() for _ in entries]
        total = 0
        for index, (entry, number) in enumerate(zip(entries, numbers, strict=True)):
            page = pages[entry.page]
            top = entry.top if entry.top is not None else page.media_box[1]
            body = (
                b"<< /Title " + _pdf_string(entry.title)
                + f" /Parent {parent} 0 R /Dest [{page_numbers[entry.page]} 0 R /XYZ "
                f"{entry.left:.0f} {top:.0f} 0]".encode()
            )  # fmt: skip
            if index > 0:
                body += f" /Prev {numbers[index - 1]} 0 R".encode()
            if index + 1 < len(numbers):
                body += f" /Next {numbers[index + 1]} 0 R".encode()
            if entry.children:
                first, last, count = write_level(entry.children, number)
                body += f" /First {first} 0 R /Last {last} 0 R /Count {count}".encode()
                total += count
            objects.set(number, body + b" >>")
            total += 1
        return numbers[0], numbers[-1], total

    first, last, count = write_level(outline, root)
    objects.set(
        root, f"<< /Type /Outlines /First {first} 0 R /Last {last} 0 R /Count {count} >>".encode()
    )
    return root


# --- A sample book: the opening of "The Gift of the Magi" (O. Henry, 1905, public domain) ----

SAMPLE_TITLE = "The Gift of the Magi"
SAMPLE_AUTHOR = "O. Henry"

# Three made-up section titles over the story's opening paragraphs. ``^1^`` is a footnote
# marker; the note itself is SAMPLE_NOTE.
SAMPLE_CHAPTERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "I. One Dollar and Eighty-Seven Cents",
        (
            "One dollar and eighty-seven cents. That was all. And sixty cents of it was in "
            "pennies. Pennies saved one and two at a time by bulldozing the grocer and the "
            "vegetable man and the butcher until one’s cheeks burned with the silent "
            "imputation of parsimony that such close dealing implied. Three times Della^1^ "
            "counted it. One dollar and eighty-seven cents. And the next day would be "
            "Christmas.",
            "There was clearly nothing to do but flop down on the shabby little couch and howl. "
            "So Della did it. Which instigates the moral reflection that life is made up of "
            "sobs, sniffles, and smiles, with sniffles predominating.",
            "While the mistress of the home is gradually subsiding from the first stage to the "
            "second, take a look at the home. A furnished flat at $8 per week. It did not "
            "exactly beggar description, but it certainly had that word on the lookout for the "
            "mendicancy squad.",
        ),
    ),
    (
        "II. Mr. James Dillingham Young",
        (
            "In the vestibule below was a letter-box into which no letter would go, and an "
            "electric button from which no mortal finger could coax a ring. Also appertaining "
            "thereunto was a card bearing the name “Mr. James Dillingham Young.”",
            "The “Dillingham” had been flung to the breeze during a former period of "
            "prosperity when its possessor was being paid $30 per week. Now, when the income "
            "was shrunk to $20, the letters of “Dillingham” looked blurred, as though "
            "they were thinking seriously of contracting to a modest and unassuming D. But "
            "whenever Mr. James Dillingham Young came home and reached his flat above he was "
            "called “Jim” and greatly hugged by Mrs. James Dillingham Young, already "
            "introduced to you as Della. Which is all very good.",
            "Della finished her cry and attended to her cheeks with the powder rag. She stood "
            "by the window and looked out dully at a gray cat walking a gray fence in a gray "
            "backyard. Tomorrow would be Christmas Day, and she had only $1.87 with which to "
            "buy Jim a present. She had been saving every penny she could for months, with this "
            "result. Twenty dollars a week doesn’t go far. Expenses had been greater than "
            "she had calculated. They always are. Only $1.87 to buy a present for Jim. Her "
            "Jim. Many a happy hour she had spent planning for something nice for him. "
            "Something fine and rare and sterling—something just a little bit near to "
            "being worthy of the honor of being owned by Jim.",
        ),
    ),
    (
        "III. The Pier-Glass",
        (
            "There was a pier-glass between the windows of the room. Perhaps you have seen a "
            "pier-glass in an $8 flat. A very thin and very agile person may, by observing his "
            "reflection in a rapid sequence of longitudinal strips, obtain a fairly accurate "
            "conception of his looks. Della, being slender, had mastered the art.",
            "Suddenly she whirled from the window and stood before the glass. Her eyes were "
            "shining brilliantly, but her face had lost its color within twenty seconds. "
            "Rapidly she pulled down her hair and let it fall to its full length.",
        ),
    ),
)
SAMPLE_NOTE = "^1^ Della is Mrs. James Dillingham Young."
SAMPLE_CAPTION = "Figure 1: The flat at $8 per week."


def plain(text: str) -> str:
    """``text`` without its ``^...^`` footnote markers: what should be spoken."""
    return "".join(part for index, part in enumerate(text.split("^")) if index % 2 == 0)


class Typesetter:
    """Flows paragraphs onto pages: a running header, a page number in the footer, chapter
    headings, a figure, footnotes at the foot of the page where their marker lands, and a
    page set in two columns."""

    def __init__(
        self,
        header: str,
        *,
        first_number: int = 1,
        bottom: float = MARGIN + 30,
        hyphenate: bool = False,
        running_head: bool = False,
    ) -> None:
        self.header = header
        self.bottom = bottom  # text stops here: higher means shorter pages
        self.hyphenate = hyphenate
        # The page number in the header, at the outer margin, instead of in the footer.
        self.running_head = running_head
        self.number = first_number
        self.pages: list[PdfPage] = []
        self.builder: PageBuilder | None = None
        self.notes: list[str] = []  # waiting for the line with their marker

    def new_page(self, *, header: bool = True) -> PageBuilder:
        self.finish_page()
        self.builder = PageBuilder()
        if header and self.running_head:
            self.builder.running_head(self.number, self.header.upper())
        elif header:
            self.builder.header(self.header.upper())
        return self.builder

    def finish_page(self) -> None:
        if self.builder is not None:
            if not self.running_head:
                self.builder.footer(str(self.number))
            self.pages.append(self.builder.page)
            self.number += 1
            self.builder = None

    def room(self, lines: int = 1) -> PageBuilder:
        """The page being filled, or a new one if fewer than ``lines`` lines fit."""
        if self.builder is None or self.builder.y - (lines - 1) * LEADING < self.bottom:
            return self.new_page()
        return self.builder

    def heading(self, text: str) -> None:
        builder = self.room(4)
        builder.gap(12).heading(text, size=16)

    def paragraph(self, text: str, *, width: int = 62) -> None:
        for number, line in enumerate(wrap(text, width, hyphenate=self.hyphenate)):
            builder = self.room()
            builder.line(line, indent=18 if number == 0 else 0)
            if "^" in line and self.notes:
                builder.footnotes(self.notes)
                self.notes = []

    def figure(self, caption: str) -> None:
        builder = self.room(10)
        top = builder.y + BODY_SIZE
        builder.picture(MARGIN + 60, top - 110, 200, 100)
        builder.y = top - 110 - 14
        builder.line(caption, size=9, x=MARGIN + 60)
        builder.gap(8)

    def two_columns(self, text: str) -> None:
        """A page with ``text`` in two columns. Lines are drawn left, right, left, right…,
        so the drawing order isn't the reading order."""
        builder = self.new_page()
        lines = wrap(text, 30)
        half = (len(lines) + 1) // 2
        left, right = lines[:half], lines[half:]
        y = builder.y
        for row in range(half):
            builder.line(left[row], y=y, x=MARGIN + (18 if row == 0 else 0))
            if row < len(right):
                builder.line(right[row], y=y, x=MARGIN + 174)
            y -= LEADING
        builder.y = y
        self.finish_page()


def build_sample_book(
    path: Path,
    *,
    title: str = SAMPLE_TITLE,
    short_pages: bool = False,
    running_head: bool = False,
    editors_notes: Sequence[str] = (),
) -> Path:
    """The sample book: a title page, a short note page, contents, then three chapters with
    page furniture, a footnote, a figure and a two-column page.

    ``short_pages`` sets the chapters on pages of about seven lines with hyphenated line
    ends, so paragraphs, sentences and words are split by many more page breaks.
    ``running_head`` puts the page numbers in the header, at the outer margin across from
    the title, instead of in the footer. ``editors_notes`` are set one to a chapter, in
    turn, each as a line of its own after the chapter's first paragraph ("[Blank Page]"):
    lines the AI cleanup pass may leave out, and cleanup's rules don't.
    """
    title_page = PageBuilder(top=PAGE_HEIGHT - 160)
    title_page.heading(title, size=24).gap(20).line(SAMPLE_AUTHOR, size=14)
    note_page = PageBuilder(top=PAGE_HEIGHT - 200)
    note_page.line("First published in 1905.", indent=0)
    note_page.line("This edition is in the public domain.", indent=0)
    contents = PageBuilder()
    contents.heading("Contents", size=16)
    for number, (heading, _) in enumerate(SAMPLE_CHAPTERS):
        contents.line(f"{heading} ........ {number * 2 + 1}")

    setter = (
        Typesetter(title, bottom=PAGE_HEIGHT - 150, hyphenate=True, running_head=running_head)
        if short_pages
        else Typesetter(title, running_head=running_head)
    )
    setter.notes = [SAMPLE_NOTE]
    for number, (heading, paragraphs) in enumerate(SAMPLE_CHAPTERS):
        setter.new_page()
        setter.heading(heading)
        for index, paragraph in enumerate(paragraphs):
            if number == 1 and index == 2:
                setter.two_columns(paragraph)
                continue
            setter.paragraph(paragraph)
            if index == 0 and number < len(editors_notes):
                setter.paragraph(editors_notes[number])
            if number == 0 and index == 1:
                setter.figure(SAMPLE_CAPTION)
    setter.finish_page()
    pages = [title_page.page, note_page.page, contents.page, *setter.pages]
    return build_pdf(path, pages, title=title, author=SAMPLE_AUTHOR)


def build_repeated_page(path: Path, fan: int, text: str = "Della counted it.") -> Path:
    """A hostile PDF: a page tree whose ``fan`` branches each list one page ``fan`` times, so a
    file of a few kilobytes has ``fan`` squared pages (a million, from 13 KB, for 1,000)."""
    objects = _Objects()
    catalog = objects.reserve()
    root = objects.reserve()
    branch = objects.reserve()
    font = objects.add(
        f"<< /Type /Font /Subtype /Type1 /BaseFont /{FONTS['regular']} "
        "/Encoding /WinAnsiEncoding >>".encode()
    )
    content = objects.stream(_content(PageBuilder().line(text).page))
    page = objects.add(
        f"<< /Type /Page /Parent {branch} 0 R /MediaBox [0 0 {PAGE_WIDTH:.0f} {PAGE_HEIGHT:.0f}] "
        f"/Resources << /Font << /{_FONT_KEYS['regular']} {font} 0 R >> >> "
        f"/Contents {content} 0 R >>".encode()
    )
    leaves = " ".join([f"{page} 0 R"] * fan)
    objects.set(
        branch, f"<< /Type /Pages /Parent {root} 0 R /Kids [{leaves}] /Count {fan} >>".encode()
    )
    branches = " ".join([f"{branch} 0 R"] * fan)
    objects.set(root, f"<< /Type /Pages /Kids [{branches}] /Count {fan * fan} >>".encode())
    objects.set(catalog, f"<< /Type /Catalog /Pages {root} 0 R >>".encode())
    path.write_bytes(objects.write(catalog, None, None))
    return path
