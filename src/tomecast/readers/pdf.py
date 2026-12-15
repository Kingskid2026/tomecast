"""Read PDF books into a :class:`~tomecast.book.Book`, with pypdfium2 (PDFium, as in Chrome).

A PDF has no paragraphs or chapters, only characters placed on pages. This reader rebuilds
the book from where the characters are:

1. **Characters → segments:** characters drawn one after another on the same baseline, close
   together. A wide gap (a column gutter) starts a new segment. A ligature glyph (ﬁ, ﬄ) is one
   character holding all its letters, so it never cuts its word in two. A character beyond
   U+FFFF, which PDFium gives in two halves, is put back together, and an accent drawn as a
   glyph of its own goes on its letter. TeX's prime, which reads "0" from its symbol font
   with no Unicode map, becomes a prime (U+2032), two of them side by side a double prime
   (U+2033), and that font's circle raised right after a digit a degree sign ("45°").
2. **Bands:** a short line on its own at the very top or bottom of a page (a running header,
   a footer, a page number) is kept apart, so cleanup can decide whether it's page furniture.
3. **Columns:** if the page's narrow segments leave a clear vertical gap down the middle, the
   page has two columns. Lines that cross the gap (a title over both columns) split the page
   into bands that are read in turn; within a two-column band the left column comes first.
4. **Lines → blocks:** lines are grouped into blocks (paragraphs) by size changes, wide gaps
   and indents. Small raised characters ("Della¹", "Della[1]") are footnote markers and get
   wrapped in :data:`~tomecast.book.MARKER_START` and :data:`~tomecast.book.MARKER_END`,
   unless they are an exponent ("10⁶" reads "10^6"), the top of a stacked fraction ("8⁄9",
   with the fraction slash, which text prep always reads as a fraction), or a label in round
   brackets ("f⁽ᵏ⁾(x)" reads "f(k)(x)").
5. **Roles:** small text at the foot of a page is a footnote if it shows it: it starts with a
   raised marker, or with a plain label ("1. ") that a raised marker in the page's text or a
   rule drawn above it confirms. Text noticeably larger than the body is a heading; rows of
   three or more aligned cells are a table.
6. **Chapters** come from the PDF's bookmarks (its outline) when it has them. A "Contents"
   heading partway through a bookmarked section starts a section of its own, which ends
   after its last entry when other text follows on the same page, or at the first page
   that isn't mostly entries. Otherwise a heading line starts a chapter: one in a noticeably
   larger font than the body, or one that reads "Chapter N" on its own, except an entry on a
   contents page (many of its lines end in a page number, and so does the line after its own
   title, or the dotted entry under it). Short pages before the first chapter (title page,
   copyright page, contents) become sections of their own, so cleanup can spot them.
7. **Project Gutenberg:** the header and license outside the ``*** START`` and ``*** END``
   markers are dropped, as the TXT and HTML readers do, with the chapters that hold nothing
   else.

The result keeps this layout in ``Book.raw``, and ``Book.chapters`` holds every block of text
as found. :func:`tomecast.cleanup.clean` then removes page numbers, headers, footnotes and the
like, and joins paragraphs split by page and column breaks.

Encrypted and damaged PDFs raise :class:`InvalidEbookError`, and so do scans (pages that are
pictures with no text layer), which need OCR.
"""

from __future__ import annotations

import ctypes
import itertools
import math
import re
import statistics
import struct
import unicodedata
import zlib
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from tomecast.book import (
    MARKER_END,
    MARKER_START,
    Band,
    Block,
    Book,
    Cover,
    RawChapter,
    Role,
)
from tomecast.cleanup import (
    NUMBER_PATTERN,
    CleanupOptions,
    clean,
    is_chapter_heading,
    is_page_number,
    join_lines,
)
from tomecast.readers._markup import GUTENBERG_END, GUTENBERG_START, _repeats
from tomecast.readers.errors import InvalidEbookError

# Lines and gaps are measured in ems (multiples of the font size).
SEGMENT_GAP_EMS = 1.0  # a wider gap between two characters on a line starts a new segment
BAND_SHARE = 0.2  # headers and footers sit in the top or bottom fifth of the page...
BAND_GAP_EMS = 1.8  # ...with at least this much space between them and the text
HEADING_RATIO = 1.15  # text this much larger than the body is a heading
CHAPTER_RATIO = 1.25  # and this much larger starts a chapter
FOOTNOTE_RATIO = 0.9  # footnotes are set smaller than the body
RULE_THICKNESS = 2.0  # points: a path this thin and at least 3 ems wide is a rule
RULE_REACH_EMS = 4.0  # with no text over a footnote, its rule is at most this far above it
FRONT_PAGE_WORDS = 150  # pages this short before the first chapter are sections of their own
COVER_IMAGE_SHARE = 0.5  # the first page is the cover if pictures fill this much of it
COVER_WIDTH = 600  # pixels
SCAN_SHARE = 0.5  # a PDF is a scan if more than this share of its pages are text-less pictures
SIDEWAYS_SHARE = 0.2  # refuse a PDF if more of its text than this is set sideways
OUTLINE_LEVELS = 2  # bookmark levels used as chapters (chapters, and sections in them)
DEST_SLACK_EMS = 0.3  # a bookmark may point this far below the top of its heading's line
PROSE_LINES = 3  # a body-size paragraph this long, after a table of contents, isn't part of it
ENTRY_LOOKAHEAD = 3  # one-line blocks allowed between a "Chapter N" contents line and its entry
PAGE_NUMBER_LIMIT = 999  # a bigger number is a page number only in a PDF with that many pages

# Characters to read as something else, or not at all.
_HYPHEN_CODES = {0x02, 0xFFFE}  # PDFium's marks for a hyphen at the end of a line
_SKIPPED_CODES = {0x00, 0xFFFF}
_LIGATURES = range(0xFB00, 0xFB07)
# Mathematical Alphanumeric Symbols (math italic x, bold A, bold 1, italic alpha) are styled
# letters and digits, read as plain ones, and so is U+210E, the italic h that block leaves out.
_MATH_LETTERS = frozenset((*range(0x1D400, 0x1D800), 0x210E))
# Private-use code points mean nothing outside their font, so they're skipped, except the
# ones old Windows fonts gave the fi and fl ligatures (Microsoft's WGL4 character set listed
# U+F001 and U+F002 as second codes for them), which PDFs made with those fonts still use,
# and Adobe's corporate-use code points for an expert font's old-style figures and small
# capitals (in the Adobe Glyph List, U+F7xx is the small or old-style form of U+00xx: 1905
# set in old-style figures is U+F731 F739 F730 F735).
_PRIVATE_USE_TEXT = {
    0xF001: "fi",
    0xF002: "fl",
    **{code: chr(code - 0xF700) for code in range(0xF730, 0xF73A)},  # 0-9
    **{code: chr(code - 0xF700) for code in range(0xF761, 0xF77B)},  # a-z
    # Latin-1's lowercase accented letters, a with a grave to y with a diaeresis (not the
    # division sign among them)
    **{code: chr(code - 0xF700) for code in range(0xF7E0, 0xF800) if code != 0xF7F7},
    # ! $ & ? and their Spanish and cent-sign kin
    **{code: chr(code - 0xF700) for code in (0xF721, 0xF724, 0xF726, 0xF73F, 0xF7A1, 0xF7A2)},
    0xF7BF: "\u00bf",
}
# Icon fonts put their icons on private-use code points too, among them the ones above: Font
# Awesome's search icon is U+F002 and its temperature-low icon U+F76B (a "k" in an expert
# font). In a font whose name says it's one of them, every private-use character is an icon.
# The name is lowercased, with everything but letters left out.
_ICON_FONT = re.compile(r"awesome|icons|icomoon|fontello|codicon|remixicon|materialsymbols")
# A book's warnings name the pages with at least this many private-use characters, and more
# of them than readable ones: most of their text is lost.
_PRIVATE_NOTE_MIN = 20
# Accents that TeX (in its OT1 encoding) and some typesetting systems draw as glyphs of their
# own, over or under a letter, and the combining marks they stand for.
_SPACING_ACCENTS = {
    "`": "\u0300",  # grave
    "\u00b4": "\u0301",  # acute
    "\u02c6": "\u0302",  # circumflex
    "\u02dc": "\u0303",  # tilde
    "\u00af": "\u0304",  # macron
    "\u02c9": "\u0304",  # macron (the modifier letter)
    "\u02d8": "\u0306",  # breve
    "\u02d9": "\u0307",  # dot above
    "\u00a8": "\u0308",  # diaeresis
    "\u02da": "\u030a",  # ring above
    "\u02dd": "\u030b",  # double acute
    "\u02c7": "\u030c",  # caron
    "\u00b8": "\u0327",  # cedilla
    "\u02db": "\u0328",  # ogonek
}
_DOTLESS = {"\u0131": "i", "\u0237": "j"}  # TeX puts an accent on a dotless i or j
_ACCENT_OVERLAP = 0.5  # an accent is over a letter if this much of its ink is
_WORD_GAP_EMS = 0.25  # a wider gap between two glyphs' ink is a space...
_PEN_GAP_EMS = 0.05  # ...unless the second starts this close to where the first's width ends
# Footnote markers: small raised digits or symbols, a list of them ("1,2") or a letter, alone
# or in square brackets, as browsers print Wikisource and Wikipedia ("Della[1]"). Not in round
# brackets: raised "(k)", "(n)" and "(13)" are a formula's labels ("f⁽ᵏ⁾(x)", "a⁽¹³⁾"), and
# stay text.
_MARKER_BODY = r"[0-9*\u2020\u2021\u00a7\u00b6\u2016#,]+|[a-z]"
_MARKER_TEXT = re.compile(rf"^(?:{_MARKER_BODY}|\[(?:{_MARKER_BODY})\])$")
# TeX's symbol font (Computer Modern's CMSY, and its bold CMBSY) has the prime (U+2032) at
# the code of "0". Embedded with no ToUnicode map, as in many TeX books, PDFium reads f prime
# of x as "f0(x)", the 0 raised like an exponent. The font's name tells the prime from a real
# zero, whose raised "x⁰" is set in a text font (CMR).
_TEX_SYMBOL_FONT = re.compile(r"(?:^|\+)CMB?SY\d")
_PRIME = "\u2032"
# The same font's other glyphs that are read by what comes before them (see _tex_symbol):
# the prime, as "0" or as a prime, and the circle TeX raises for a degree ("45^\circ"),
# which PDFium reads as a white bullet (U+25E6) with no ToUnicode map, or as a ring
# operator (U+2218) with one.
_TEX_SYMBOL_CODES = frozenset({0x30, 0x2032, 0x25E6, 0x2218})
_TEX_CIRCLES = ("\u25e6", "\u2218")
_DEGREE = "\u00b0"
_MORE_PRIMES = {_PRIME: "\u2033", "\u2033": "\u2034"}  # a prime after them: \u2033, then \u2034
_MARKER = re.compile(f"{MARKER_START}([^{MARKER_END}]*){MARKER_END}")
# Around a raised number that could be a footnote marker or an exponent ("x² then", "1905¹
# and"), until the page shows which: a marker if one of its notes has that label, else an
# exponent. In the private-use area like the marker brackets, and never left in a line.
_MAYBE_START = "\ue002"
_MAYBE_END = "\ue003"
_MAYBE = re.compile(f"{_MAYBE_START}([^{_MAYBE_END}]*){_MAYBE_END}")
# Between the top and bottom of a stacked fraction: the fraction slash (U+2044), not "/".
# Text prep reads "3/2" or "11/16" as a date (March 2nd, November 16th) where it can be one,
# but always reads "3⁄2" as a fraction ("three halves").
FRACTION_SLASH = "\u2044"
# Signs after which a raised number is an exponent: equals, plus, minus, times, divided by,
# less and greater than, plus or minus, not equal, approximately, identical, similar.
_OPERATORS = frozenset(
    "=+\u2212\u00d7\u00b7\u00f7/<>\u2264\u2265\u00b1\u2213\u2260\u2248\u2261\u223c"
)
_FUNCTIONS = frozenset(
    ("sin", "cos", "tan", "cot", "sec", "csc", "sinh", "cosh", "tanh", "coth", "sech", "csch",
     "arcsin", "arccos", "arctan", "log", "ln", "exp")
)  # fmt: skip
_TRAILING_LETTERS = re.compile(r"[^\W\d_]+$")
# A footnote's label: a raised marker, or a plain number or symbol ("1.", "12)", "*").
_RAISED_LABEL = re.compile(rf"^\s*{MARKER_START}([^{MARKER_END}]*){MARKER_END}")
_PLAIN_LABEL = re.compile(r"^\s*(\d{1,3}|[*\u2020\u2021\u00a7\u00b6]+)[.)]?\s")
# A block that starts with either label. The AI layout pass (readers/pdf_layout.py) uses it for
# the footnotes its model finds: a note without a label carries on the one before it.
_NOTE_START = re.compile(f"{_RAISED_LABEL.pattern}|{_PLAIN_LABEL.pattern}")
_WORD = re.compile(r"[^\W\d_]{2}")
_SENTENCE_END = re.compile(r"[.!?\u2026:][\"'\u201d\u2019)\]]*$")
# A line of a contents page ends in a page number: "Down the Rabbit-Hole . . . . 1", "Preface xi".
_CONTENTS_LINE = re.compile(r"[^\W\d_].*?(?:\.\s*\.|\s)\s*(?:\d{1,4}|[ivxlc]{1,6})\s*$", re.I)
# A contents entry with dot leaders ends in a page number: "The Gift . . . . 3", "Preface . . .
# v". Stricter than _CONTENTS_LINE, so a line of text ending in "I" or "civil" isn't one.
_DOTTED_ENTRY = re.compile(r"[^\W\d_].*?\.\s*\.\s*(?:\d{1,4}|[ivxlc]{1,6})\s*$", re.I)
# What follows "Chapter N" (_CHAPTER_NUMBER) on a line that is a contents entry: a title and a
# page number ("CHAPTER II. The Watch . . . 7", "CHAPTER IV. The Combs 11") or dot leaders and
# one ("Chapter 3 . . . 9"). The chapter's own number ("CHAPTER 1") isn't a page number.
_ENTRY_REST = re.compile(r"(?:[^\W\d_].*?\s\d{1,4}|\.\s*\.\s*(?:\d{1,4}|[ivxlc]{1,6}))\s*$", re.I)
_CHAPTER_NUMBER = re.compile(
    rf"^\s*(?:chapter|chap\.|part|book|stave)\s+{NUMBER_PATTERN}\b", re.IGNORECASE
)
_LAST_NUMBER = re.compile(r"(\d+)\s*$")
_JUNK_TITLE = re.compile(
    r"^(?:microsoft\s+word\s*-\s*|untitled\b)|\.(?:docx?|pdf|indd|tex|rtf)$", re.I
)
# The line Project Gutenberg puts just before its END marker: "End of the Project Gutenberg
# EBook of …", "End of Project Gutenberg's …".
_GUTENBERG_END_NOTE = re.compile(r"^\W*end\s+of\s+(?:the\s+|this\s+)?project\s+gutenberg", re.I)
# A heading that says it's the table of contents (as cleanup's title check reads it).
_CONTENTS_HEADING = re.compile(r"^\W*(?:table\s+of\s+)?contents\W*$", re.I)
# A line of a table of contents ends in a page number, after dot leaders or a space: "Down
# the Rabbit-Hole . . . . 1", "Preface ix". Roman page numbers count only in lower case and
# up to xxxix, so lines of prose that end in "I" or "civil" don't.
_ENTRY_LINE = re.compile(r"[^\W\d_].*?[\s.](?:\d{1,4}|(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3}))\s*$")
# A chapter's heading set in body type on a line of its own: "CHAPTER I.", "Part Two".
_CHAPTER_LINE = re.compile(rf"^\W*(?:chapter|chap\.|part|book|stave)\s+{NUMBER_PATTERN}\W*$", re.I)
# An analytical contents runs a chapter's topics together: "Square Roots, 1. Cube Roots, 3."
_TOPIC_ENTRY = re.compile(r"[^\W\d_],\s*\d{1,4}\.(?=\s|$)")


class PageLayout(Protocol):
    """Lays out one page from its characters instead of the rules below: the optional AI pass
    (:class:`tomecast.readers.pdf_layout.HeronLayout`). It returns the page's blocks in reading
    order, or None to leave the page to the rules (for example when its own check fails)."""

    def page_blocks(
        self, page: Any, index: int, chars: list[_Char], width: float, height: float
    ) -> list[_PageBlock] | None: ...


def read_pdf(path: Path, layout: PageLayout | None = None) -> Book:
    """Read a PDF book into a :class:`~tomecast.book.Book`.

    ``layout`` is the optional AI pass for page layout. Without it (the default) every page
    is read by the rules in this module.

    Raises:
        InvalidEbookError: if the file isn't a PDF or is damaged, needs a password, is a
            scan with no text layer, or has no readable text.
        OSError: if the file itself can't be opened.
    """
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as error:
        raise InvalidEbookError(_open_error(path, error)) from error
    try:
        return _read_document(document, path, layout)
    finally:
        document.close()


def _open_error(path: Path, error: Any) -> str:
    code = getattr(error, "err_code", None)
    if code == pdfium_c.FPDF_ERR_PASSWORD:
        return f"{path.name} is protected by a password, so it can't be read"
    if code == pdfium_c.FPDF_ERR_SECURITY:
        return f"{path.name} is encrypted in a way Tomecast can't read"
    return f"{path.name} isn't a PDF, or it's damaged"


def _read_document(document: Any, path: Path, layout: PageLayout | None = None) -> Book:
    pages: list[_Page] = []
    for index in range(len(document)):
        try:
            page = document[index]
        except pdfium.PdfiumError as error:
            raise InvalidEbookError(f"page {index + 1} of {path.name} can't be read") from error
        try:
            pages.append(_read_page(page, index, layout))
        finally:
            page.close()

    chars = sum(page.chars for page in pages)
    sideways = sum(page.sideways for page in pages)
    pictures_only = sum(1 for page in pages if page.chars == 0 and page.picture_share > 0.5)
    if (chars == 0 and pictures_only) or (
        pictures_only >= 2 and pictures_only > SCAN_SHARE * len(pages)
    ):
        raise InvalidEbookError(
            f"{path.name} is a scan: its pages are pictures, with no text layer to read. "
            "Reading scanned PDFs (OCR) comes with an add-on"
        )
    if sideways > SIDEWAYS_SHARE * (chars + sideways):
        raise InvalidEbookError(f"{path.name} has text set sideways, which Tomecast can't read yet")
    if chars == 0:
        raise InvalidEbookError(f"{path.name} has no readable text")

    body_size = _body_size(pages)
    blocks = _classify(pages, body_size)
    warnings: list[str] = []
    private_pages = [page.index for page in pages if page.mostly_private]
    if private_pages:
        warnings.append(
            f"Most of the text on {_page_list(private_pages)} is in private-use characters, "
            "which mean something only to the font that draws them, so it's left out."
        )
    starts = _outline_starts(document, pages, blocks) or _heading_starts(
        blocks, body_size, len(pages)
    )
    blocks, starts = _without_gutenberg_boilerplate(blocks, starts)
    raw = _assemble(blocks, starts, pages, body_size)
    title, authors = _metadata(document, path)
    book = Book(
        title=title,
        authors=authors,
        language=None,
        chapters=(),
        cover=_cover(document, pages),
        raw=raw,
        warnings=tuple(warnings),
    )
    # The chapters as found: every block of text, with only the layout repaired.
    as_found = clean(book, CleanupOptions.keep_everything()).book.chapters
    if not as_found:
        raise InvalidEbookError(f"{path.name} has no readable text")
    return Book(book.title, book.authors, None, as_found, book.cover, raw, book.warnings)


def _page_list(indices: Sequence[int]) -> str:
    """Pages (0-based indices) as people number them: "page 3", "pages 3 and 5", "pages 3,
    5\u20138 and 12"."""
    runs: list[list[int]] = []
    for number in sorted({index + 1 for index in indices}):
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    parts: list[str] = []
    for run in runs:  # three or more in a row make a range
        parts.extend([f"{run[0]}\u2013{run[-1]}"] if len(run) > 2 else map(str, run))
    if len(parts) == 1:
        return f"page {parts[0]}" if len(runs[0]) == 1 else f"pages {parts[0]}"
    return f"pages {', '.join(parts[:-1])} and {parts[-1]}"


# --- Characters ------------------------------------------------------------------------------


@dataclass(slots=True)
class _Char:
    text: str
    x0: float  # the glyph's ink, left to right
    x1: float
    baseline: float
    size: float
    space_before: bool
    # Where the pen was when the glyph was drawn (its origin), and where the glyph's width
    # (from its font) takes it, on the same axis as the ink. None if it isn't known (a
    # character made up from another, a drop cap moved to its line, say): then a gap between
    # two glyphs is judged by their ink alone (see _gap).
    pen_x0: float | None = None
    pen_x1: float | None = None


def _page_chars(textpage: Any, *, private: list[str] | None = None) -> tuple[list[_Char], int]:
    """The page's characters in drawing order, and how many were set sideways (skipped).

    A glyph that stands for several characters stays one character with all of them, so a
    ligature never splits its word. PDFium hands such a glyph (ﬁ, ﬄ, or one its font maps to
    "fi" or "...") over as one character per code point, each with the whole glyph's box and
    origin: the "i" of "ﬁ" then seems to start back where the "f" did, an overlap of half an
    em or more, which would start a new segment, and a space ("f inite"). A character beyond
    U+FFFF (a math italic x, an emoji) comes over as the two halves of a UTF-16 surrogate
    pair, which are put back together. An accent drawn as a glyph of its own over a letter
    is put on the letter (see :func:`_combine_accents`).

    Private-use characters that mean nothing outside their font (an ornament, an icon, a
    symbol font's letter) are skipped too. If ``private`` is given, they're added to it.
    """
    chars: list[_Char] = []
    sideways = 0
    count = textpage.count_chars()
    left, right = ctypes.c_double(), ctypes.c_double()
    bottom, top = ctypes.c_double(), ctypes.c_double()
    origin_x, origin_y = ctypes.c_double(), ctypes.c_double()
    matrix = pdfium_c.FS_MATRIX()
    loose = pdfium_c.FS_RECTF()
    space = False
    kept = -1  # PDFium's index of the last character kept
    place: tuple[float, ...] = ()  # and where its glyph is: origin and box
    pair = -1  # PDFium's index of the second half of a surrogate pair, read with the first
    for index in range(count):
        if index == pair:
            continue
        code = int(pdfium_c.FPDFText_GetUnicode(textpage, index))
        last = index  # PDFium's index of the character's last code unit
        if 0xD800 <= code < 0xDC00 and index + 1 < count:
            low = int(pdfium_c.FPDFText_GetUnicode(textpage, index + 1))
            if 0xDC00 <= low < 0xE000:
                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                last = pair = index + 1
        if (0xE000 <= code <= 0xF8FF or code >= 0xF0000) and (
            code not in _PRIVATE_USE_TEXT or _is_icon_font(textpage, index)
        ):
            if private is not None:
                private.append(chr(code))
            continue
        # PDFium's line breaks say nothing about spaces: lines are rebuilt from positions.
        if code in (0x0D, 0x0A) or code in _SKIPPED_CODES:
            continue
        if code in (0x20, 0x09, 0xA0) or (code < 0x20 and code not in _HYPHEN_CODES):
            space = True
            continue
        text = "-" if code in _HYPHEN_CODES else _character(code)
        tex = code in _TEX_SYMBOL_CODES and bool(
            _TEX_SYMBOL_FONT.search(_font_name(textpage, index))
        )
        if tex and code == 0x30:
            text = _PRIME
        if not text or text.isspace():
            space = True
            continue
        angle = float(pdfium_c.FPDFText_GetCharAngle(textpage, index))
        if 0.05 < angle < 2 * math.pi - 0.05:
            sideways += 1
            continue
        if not pdfium_c.FPDFText_GetCharBox(textpage, index, left, right, bottom, top):
            continue
        pdfium_c.FPDFText_GetCharOrigin(textpage, index, origin_x, origin_y)
        here = (origin_x.value, origin_y.value, left.value, right.value, bottom.value, top.value)
        if index == kept + 1 and _same_glyph(here, place):
            chars[-1].text += text  # more of the same glyph: the next letter of a ligature
            kept = last
            continue
        kept, place = last, here
        size = float(pdfium_c.FPDFText_GetFontSize(textpage, index))
        if pdfium_c.FPDFText_GetMatrix(textpage, index, matrix):
            size *= math.sqrt(abs(matrix.a * matrix.d - matrix.b * matrix.c)) or 1.0
        if size <= 0:
            size = max(1.0, top.value - bottom.value)
        # The "loose" box runs from the glyph's origin to where its width (from the font)
        # takes the pen. PDFium falls back to the ink box if the font has no ascent and
        # descent, so the pen then seems to stop where the ink does. Like the ink box, the
        # pen's x is a position on the page as PDFium gives it: whatever moves or turns the
        # ink box (a page's /Rotate) must move these the same way, or _gap compares the ink
        # with pen positions on another axis.
        pen_x1 = None
        if pdfium_c.FPDFText_GetLooseCharBox(textpage, index, loose):
            pen_x1 = float(loose.right)
        char = _Char(
            text,
            left.value,
            right.value,
            origin_y.value,
            size,
            space_before=space,
            pen_x0=origin_x.value,
            pen_x1=pen_x1,
        )
        if not (tex and chars and _tex_symbol(chars[-1], char)):
            chars.append(char)
        space = False
    return _combine_accents(chars), sideways


def _tex_symbol(previous: _Char, char: _Char) -> bool:
    """Read a glyph from TeX's symbol font by the character just before it, with no space
    between. Returns True if ``char`` joined ``previous``, so it isn't a character of its own.

    TeX sets seconds as two primes side by side ("0^{\\prime\\prime}"), and text prep reads a
    prime after a number as feet, but a double prime as inches, or as seconds after degrees
    and minutes. So two primes that touch become one double prime (U+2033), and a third
    makes a triple prime (U+2034): "23°17\u20320\u2032\u2032" reads "23°17\u20320\u2033".
    TeX's degree is a small circle raised after the number ("45^\\circ"), which reads as a
    white bullet or a ring operator (see :data:`_TEX_CIRCLES`). Raised right after a digit,
    it becomes a degree sign, so "23\u25e617\u2032" reads as degrees and minutes, not as "23"
    and a circle and 17 feet. Anywhere else (a bullet, "f \u2218 g") it stays as it is.
    """
    if char.space_before or _gap(previous, char):
        return False
    level = abs(char.baseline - previous.baseline) < 0.2 * char.size
    if char.text == _PRIME and previous.text in _MORE_PRIMES and level:
        previous.text = _MORE_PRIMES[previous.text]
        previous.x1 = max(previous.x1, char.x1)
        previous.pen_x1 = char.pen_x1
        return True
    rise = char.baseline - previous.baseline
    if (
        char.text in _TEX_CIRCLES
        and previous.text[-1:].isdigit()
        and 0.15 * previous.size <= rise <= previous.size
    ):
        char.text = _DEGREE
    return False


def _is_icon_font(textpage: Any, index: int) -> bool:
    """Whether a character is drawn in an icon font (Font Awesome, Bootstrap Icons...), going
    by the font's name, so its private-use code points are icons (see :data:`_ICON_FONT`)."""
    name = re.sub(r"^[A-Z]{6}\+", "", _font_name(textpage, index))  # a subset: "ABCDEF+"
    return _ICON_FONT.search(re.sub(r"[^a-z]", "", name.lower())) is not None


def _combine_accents(chars: list[_Char]) -> list[_Char]:
    """Put each accent drawn as a glyph of its own on the letter it sits over or under.

    TeX's OT1 fonts have no accented letters, so TeX draws an e with an acute as a spacing
    acute (U+00B4) placed over an "e", and some typesetting systems draw a u with a diaeresis
    as "u" with a spacing diaeresis (U+00A8) over it. Read as they come, the words fall apart
    ("M\u00b4ecanique", "fu\u00a8r"). An accent next to a letter in drawing order (before
    it, as TeX draws them, or after it) with at least half its ink over the letter's goes on
    the letter, as one precomposed letter where Unicode has one ("M\u00e9canique"), and the
    letter keeps its own box. Accents drawn one after another next to a letter all go on it,
    the one drawn nearest the letter first: TeX draws an e with a circumflex and an acute
    ("\u1ebf") as an acute, a circumflex and an "e". An accent over nothing (a grave quoting a
    word, a prime after a digit) stays as it is.
    """
    result: list[_Char] = []
    number = 0
    while number < len(chars):
        end = number  # a run of accents, drawn one after another
        while end < len(chars) and chars[end].text in _SPACING_ACCENTS:
            end += 1
        if end == number:
            result.append(chars[number])
            number += 1
            continue
        before = result[-1] if result else None
        after = chars[end] if end < len(chars) else None
        on_before: list[_Char] = []
        on_after: list[_Char] = []
        for accent in chars[number:end]:
            letter = max(
                (c for c in (before, after) if c is not None and _accent_over(accent, c)),
                key=lambda c: _ink_overlap(accent, c),
                default=None,
            )
            if letter is None:
                result.append(accent)
            else:
                (on_before if letter is before else on_after).append(accent)
        if before is not None and on_before:
            _put_accents(before, on_before)
            if after is not None and after.space_before and _next_to(before, after):
                # PDFium puts a space after an accent drawn back over the letter before it,
                # since the pen then jumps on to the next letter ("Vela\u00b4 zquez").
                after.space_before = False
        if after is not None and on_after:
            # A space before an accent is a space before its letter, unless the letter
            # follows the character before the accent with no gap: PDFium puts a space where
            # the pen moves on to centre an accent over a wide letter.
            spaced = after.space_before or any(accent.space_before for accent in on_after)
            glued = before is not None and _next_to(before, after)
            after.space_before = spaced and not glued
            _put_accents(after, on_after[::-1])
        number = end
    return result


def _put_accents(letter: _Char, accents: Sequence[_Char]) -> None:
    """Put accents on a letter, the one nearest the letter first, as one precomposed letter
    where Unicode has one. A dotless i or j under an accent becomes i or j."""
    marks = "".join(_SPACING_ACCENTS[accent.text] for accent in accents)
    letter.text = unicodedata.normalize("NFC", _DOTLESS.get(letter.text, letter.text) + marks)


def _accent_over(accent: _Char, letter: _Char) -> bool:
    """Whether an accent glyph sits over (or under) a letter: most of its ink is within the
    letter's, on about the same line."""
    width = accent.x1 - accent.x0
    size = max(accent.size, letter.size)
    return (
        letter.text[:1].isalpha()
        and all(unicodedata.combining(mark) for mark in letter.text[1:])
        and width > 0
        and _ink_overlap(accent, letter) >= _ACCENT_OVERLAP * width
        and abs(accent.baseline - letter.baseline) < 0.45 * size
    )


def _ink_overlap(accent: _Char, letter: _Char) -> float:
    """How far two characters' ink overlaps across the line (less than 0 if it doesn't)."""
    return min(accent.x1, letter.x1) - max(accent.x0, letter.x0)


def _next_to(char: _Char, following: _Char) -> bool:
    """Whether ``following`` comes straight after ``char`` on its line, with no word gap."""
    size = max(char.size, following.size)
    return (
        abs(following.baseline - char.baseline) < 0.45 * size
        and following.x0 >= char.x0
        and not _gap(char, following)
    )


def _font_name(textpage: Any, index: int) -> str:
    """The name of the font a character is set in ("CMSY8", "ABCDEF+CMR10"), or ""."""
    length = int(pdfium_c.FPDFText_GetFontInfo(textpage, index, None, 0, None))
    if length <= 0:
        return ""
    buffer = ctypes.create_string_buffer(length)
    pdfium_c.FPDFText_GetFontInfo(textpage, index, buffer, length, None)
    return buffer.value.decode("latin-1")


def _same_glyph(here: Sequence[float], place: Sequence[float]) -> bool:
    """Whether two characters share one glyph: the same origin and the same box.

    That is how PDFium gives the pieces of a glyph that stands for several characters (a
    ligature, an Ö mapped to O and a combining diaeresis). Two glyphs drawn one after another
    rarely match: most move the pen on by their width, and a mark that doesn't has a box of
    its own. Some do: zero-width glyphs with the same box, stacked marks, an exact overstrike.
    Taking those as one character is harmless too, since it keeps every code point once and
    in order, and only drops the space their overlap would have put between them.
    """
    return len(here) == len(place) and all(
        abs(a - b) < 0.01 for a, b in zip(here, place, strict=True)
    )


def _character(code: int) -> str:
    try:
        text = chr(code)
    except (ValueError, OverflowError):
        return ""
    if code in _PRIVATE_USE_TEXT:
        return _PRIVATE_USE_TEXT[code]
    if unicodedata.category(text) in ("Cc", "Cs", "Co", "Cn"):
        return ""
    # ﬀ ﬁ ﬂ ﬃ ﬄ ﬅ ﬆ, if PDFium leaves one whole, are their letters, and math letters plain.
    if code in _LIGATURES or code in _MATH_LETTERS:
        return unicodedata.normalize("NFKC", text)
    return text


# --- Segments and lines ----------------------------------------------------------------------


@dataclass(slots=True)
class _Segment:
    chars: list[_Char]
    x0: float = 0.0
    x1: float = 0.0
    baseline: float = 0.0
    size: float = 0.0

    def finish(self) -> _Segment:
        self.x0 = min(char.x0 for char in self.chars)
        self.x1 = max(char.x1 for char in self.chars)
        self.size = _dominant_size(self.chars)
        main = [c.baseline for c in self.chars if c.size >= 0.9 * self.size]
        self.baseline = statistics.median(main) if main else self.chars[0].baseline
        return self


def _dominant_size(chars: Sequence[_Char]) -> float:
    counts = Counter(round(char.size, 1) for char in chars)
    return max(counts.items(), key=lambda item: (item[1], item[0]))[0]


def _segments(chars: Sequence[_Char]) -> list[_Segment]:
    segments: list[_Segment] = []
    current: _Segment | None = None
    for char in chars:
        if current is not None:
            last = current.chars[-1]
            size = max(char.size, last.size)
            gap = char.x0 - last.x1
            if (
                abs(char.baseline - last.baseline) < 0.45 * size
                and -0.5 * size < gap < SEGMENT_GAP_EMS * size
            ):
                current.chars.append(char)
                continue
        current = _Segment([char])
        segments.append(current)
    return [segment.finish() for segment in segments]


@dataclass(slots=True)
class _Line:
    text: str
    x0: float
    x1: float
    baseline: float
    size: float
    segments: list[_Segment] = field(default_factory=list)


def _group_lines(segments: Sequence[_Segment]) -> list[_Line]:
    """Group segments on the same baseline into lines, top to bottom."""
    lines: list[list[_Segment]] = []
    for segment in sorted(segments, key=lambda s: (-s.baseline, s.x0)):
        if lines:
            line = lines[-1]
            size = max(segment.size, max(s.size for s in line))
            if abs(segment.baseline - line[0].baseline) < 0.4 * size:
                line.append(segment)
                continue
        lines.append([segment])
    return [_make_line(sorted(line, key=lambda s: s.x0)) for line in lines]


def _make_line(segments: list[_Segment]) -> _Line:
    chars = [char for segment in segments for char in segment.chars]
    size = _dominant_size(chars)
    main = [c.baseline for c in chars if abs(c.size - size) <= 0.1 * size]
    baseline = statistics.median(main) if main else segments[0].baseline
    return _Line(
        text=_line_text(segments, size, baseline),
        x0=min(s.x0 for s in segments),
        x1=max(s.x1 for s in segments),
        baseline=baseline,
        size=size,
        segments=segments,
    )


def _line_text(segments: Sequence[_Segment], size: float, baseline: float) -> str:
    """The line's text, with spaces where the PDF has them (or leaves a gap).

    A wide gap between two glyphs' ink is a space (see :func:`_gap`), unless the second glyph
    starts right where the first one's width ends: then the gap is inside the glyphs' own
    cells, as in monospaced text, where a narrow glyph sits in the middle of a wide cell
    ("http: //pglaf . org").

    Small raised characters are footnote markers ("Della¹"), wrapped in marker brackets, or
    a number's exponent ("10⁶" reads "10^6", see :func:`_raised`), or the top of a stacked
    fraction (an 8 over a 9 reads "8⁄9", with :data:`FRACTION_SLASH`).
    """
    chars: list[_Char] = []
    spaced: list[bool] = []  # whether a space comes before each character
    previous: _Char | None = None
    for number, segment in enumerate(segments):
        for char in segment.chars:
            spaced.append(previous is not None and (
                char.space_before or _gap(previous, char) or (
                    number > 0 and char is segment.chars[0]
                )
            ))  # fmt: skip
            chars.append(char)
            previous = char

    def raised(char: _Char) -> bool:
        return char.size <= 0.8 * size and char.baseline >= baseline + 0.15 * size

    text = ""
    index = 0
    while index < len(chars):
        space = " " if spaced[index] else ""
        if not raised(chars[index]):
            text += space + chars[index].text
            index += 1
            continue
        end = index + 1  # a run of raised characters, with no space in it
        while end < len(chars) and raised(chars[end]) and not spaced[end]:
            end += 1
        run = "".join(char.text for char in chars[index:end])
        attached = bool(text) and not space
        bottom = _denominator(chars, spaced, index, end, size)
        if bottom is not None and not (attached and not text[-1].isdigit()):
            # A stacked fraction, apart from a whole number before it ("3 1⁄2").
            digits, end = bottom
            text += (space or (" " if attached else "")) + f"{run}{FRACTION_SLASH}{digits}"
        else:
            after = chars[end].text[:1] if end < len(chars) else ""
            # A subscript stacked under the run ("x₁²") touches it, whatever the gap says.
            after_spaced = end < len(chars) and spaced[end] and chars[end].x0 >= chars[end - 1].x1
            text += space + _raised(run, text if attached else "", after, after_spaced)
        index = end
    return text.strip()


def _denominator(
    chars: Sequence[_Char], spaced: Sequence[bool], start: int, end: int, size: float
) -> tuple[str, int] | None:
    """The bottom of a stacked fraction whose top is the raised digits ``chars[start:end]``:
    small digits right after them, set lower and under them. Returns the digits and the index
    after them, or None."""
    top = chars[start:end]
    if not all(char.text.isdigit() for char in top):
        return None
    left, right = min(char.x0 for char in top), max(char.x1 for char in top)
    height = min(char.baseline - 0.3 * char.size for char in top)
    stop = end
    while (
        stop < len(chars)
        and chars[stop].text.isdigit()
        and chars[stop].size <= 0.8 * size
        and chars[stop].baseline <= height
        and (stop == end or not spaced[stop])
    ):
        stop += 1
    below = chars[end:stop]
    if not below or min(c.x0 for c in below) >= right or max(c.x1 for c in below) <= left:
        return None
    return "".join(char.text for char in below), stop


def _raised(run: str, before: str, after: str, after_spaced: bool) -> str:
    """The text for a run of small raised characters: a footnote marker (in marker brackets),
    an exponent ("^6"), or plain text (the "th" of "4th", the "(k)" of "f⁽ᵏ⁾", a prime).

    ``before`` is the line's text up to the run if the run touches it ("" after a space),
    ``after`` the next character ("" at the line's end), and ``after_spaced`` whether a space
    comes first. A number raised right after a number, a closing bracket or a letter is an
    exponent when a sign follows ("x² + 1", "10⁶ = 1,000,000"), when it is stuck to what
    follows ("d²y", "πr²h", "f²(x)", a number), or when no note could have its number (0,
    "02", four digits or more). After a formula ("10", "x", "2x", "AB", "πr", "cos", "(a +
    b)") with words, punctuation or a spaced number next ("10⁶ square inches", "x² then",
    "1885¹ 30 years"), only the page can tell: the run is left for :func:`_settle_raised`.
    Anywhere else, it's a footnote marker ("Paris¹ 30 years").
    """
    if not _MARKER_TEXT.match(run):
        return run
    if run.isalpha():  # a letter: a marker after a word, but not after a number ("2a")
        return run if before[-1:].isdigit() else f"{MARKER_START}{run}{MARKER_END}"
    implausible = run.isdigit() and (run.startswith("0") or len(run) > 3)
    token = before.rsplit(" ", 1)[-1]
    if not run.isdigit() or not token or not (token[-1].isalnum() or token[-1] in ")]}"):
        # Symbols, a list ("1,2"), a number in brackets ("[1]"), or a number after a space
        # or a punctuation mark ("Christmas.¹").
        return run if implausible else f"{MARKER_START}{run}{MARKER_END}"
    formula = _is_formula(token)
    sign = after in _OPERATORS
    # A number after it counts only with no space between: "Paris¹ 30 years" is a marker.
    stuck = not after_spaced and (after.isalnum() or after in ("(", "[", "-"))
    if implausible or sign or stuck:
        return f"^{run}"
    if formula:
        return f"{_MAYBE_START}{run}{_MAYBE_END}"
    return f"{MARKER_START}{run}{MARKER_END}"


def _is_formula(token: str) -> bool:
    """Whether a word can be raised to a power: a number, something in brackets, a lone
    letter ("x", "2x", "y=x"), two or three capitals naming points ("AB", "2AC"), up to three
    letters with a Greek one ("πr"), or a function ("cos"). The word "I" is a word ("I¹
    watched"), not a formula."""
    if token[-1].isdigit() or token[-1] in ")]}":
        return True
    letters = _TRAILING_LETTERS.search(token)
    if letters is None:
        return False
    word = letters.group(0)
    if word == "I" and not any(char.isalnum() for char in token[: letters.start()]):
        return False
    greek = any("\u0370" <= letter <= "\u03ff" for letter in word)
    return len(word) == 1 or (len(word) <= 3 and (word.isupper() or greek)) or word in _FUNCTIONS


def _gap(previous: _Char, char: _Char) -> bool:
    """Whether the gap between two characters on a line is a space between words: their ink
    is more than a quarter of an em apart, and the second doesn't start where the first's
    width (from its font) takes the pen. A second glyph placed somewhere else entirely, well
    before that, doesn't count as abutting: some symbols are drawn back from their origin, and
    the next glyph is placed on its own."""
    em = min(char.size, previous.size)
    if char.x0 - previous.x1 <= _WORD_GAP_EMS * em:
        return False
    if char.pen_x0 is None or previous.pen_x1 is None:  # where the pen went isn't known
        return True
    return abs(char.pen_x0 - previous.pen_x1) > _PEN_GAP_EMS * em


# --- Pages -----------------------------------------------------------------------------------


@dataclass(slots=True)
class _PageBlock:
    lines: list[_Line]
    page: int
    unit: int  # the column (or band of the page) it's in, in reading order
    band: Band | None = None
    continues: bool = False
    role: Role = Role.BODY
    furniture: bool = False  # a layout model marked it as a page header or footer
    document_index: bool = False  # a layout model marked it as a contents list or index

    @property
    def size(self) -> float:
        counts: Counter[float] = Counter()
        for line in self.lines:
            counts[round(line.size, 1)] += len(line.text)
        return max(counts.items(), key=lambda item: (item[1], item[0]))[0]

    @property
    def top(self) -> float:
        return self.lines[0].baseline + self.lines[0].size

    @property
    def text(self) -> str:
        return join_lines(line.text for line in self.lines)


@dataclass(slots=True)
class _Page:
    index: int
    width: float
    height: float
    blocks: list[_PageBlock]
    chars: int
    sideways: int
    picture_share: float
    sizes: Counter[float]
    mostly_private: bool = False  # most of its text is in private-use characters, unread
    rules: tuple[_Rule, ...] = ()  # thin horizontal lines drawn on it
    labelled: bool = False  # laid out by the AI pass (``PageLayout``), not by the rules


@dataclass(frozen=True, slots=True)
class _Rule:
    """A thin horizontal line drawn on a page, like the short rule over its footnotes."""

    x0: float
    x1: float
    y: float


def _read_page(page: Any, index: int, layout: PageLayout | None = None) -> _Page:
    width, height = (float(value) for value in page.get_size())
    textpage = page.get_textpage()
    private: list[str] = []
    try:
        chars, sideways = _page_chars(textpage, private=private)
    finally:
        textpage.close()
    sizes: Counter[float] = Counter(round(char.size, 1) for char in chars)
    blocks = layout.page_blocks(page, index, chars, width, height) if layout and chars else None
    labelled = blocks is not None
    if blocks is None:
        blocks = _page_blocks(_segments(chars), index, width, height)
    readable = sum(len(char.text) for char in chars)
    return _Page(
        index=index,
        width=width,
        height=height,
        blocks=blocks,
        chars=len(chars),
        sideways=sideways,
        rules=_rules(page) if chars and not labelled else (),
        picture_share=_picture_share(page, width, height) if len(chars) < 200 else 0.0,
        sizes=sizes,
        mostly_private=len(private) >= _PRIVATE_NOTE_MIN and len(private) > readable,
        labelled=labelled,
    )


def _rules(page: Any) -> tuple[_Rule, ...]:
    """The page's rules: paths (lines or filled boxes) at most 2 points tall and 10 wide."""
    rules: list[_Rule] = []
    for path in page.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_PATH,), max_depth=3):
        try:
            left, bottom, right, top = (float(value) for value in path.get_bounds())
        except pdfium.PdfiumError:
            continue  # a path with no extent
        if top - bottom <= RULE_THICKNESS and right - left >= 5 * RULE_THICKNESS:
            rules.append(_Rule(left, right, (bottom + top) / 2))
    return tuple(rules)


def _picture_share(page: Any, width: float, height: float) -> float:
    """How much of the page pictures cover (0 to 1, overlaps counted twice)."""
    area = 0.0
    for picture in page.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_IMAGE,), max_depth=3):
        left, bottom, right, top = picture.get_bounds()
        left, right = max(0.0, float(left)), min(width, float(right))
        bottom, top = max(0.0, float(bottom)), min(height, float(top))
        area += max(0.0, right - left) * max(0.0, top - bottom)
    return min(1.0, area / (width * height)) if width > 0 and height > 0 else 0.0


def _page_blocks(
    segments: list[_Segment], page: int, width: float, height: float
) -> list[_PageBlock]:
    """Turn a page's segments into blocks in reading order: header, columns, footer."""
    if not segments:
        return []
    page_lines = _group_lines(segments)
    band_size = statistics.median(line.size for line in page_lines)
    top, bottom = _bands(page_lines, band_size, height)
    banded = {id(s) for line in (top, bottom) if line is not None for s in line.segments}
    rest = [segment for segment in segments if id(segment) not in banded]

    table_rows = _table_rows(rest)
    tabled = {id(s) for row in table_rows for s in row}
    rest = [segment for segment in rest if id(segment) not in tabled]

    blocks: list[_PageBlock] = []
    if top is not None:
        blocks.append(_PageBlock([top], page, 0, Band.TOP))
    units = _reading_units(rest)
    table_unit = _table_unit(units, table_rows)
    for number, unit in enumerate(units, start=1):
        if number == table_unit:
            blocks.append(_table_block(table_rows, page, 0))
        blocks.extend(_unit_blocks(_group_lines(unit), page, number))
    if table_rows and table_unit > len(units):
        blocks.append(_table_block(table_rows, page, 0))
    if bottom is not None:
        blocks.append(_PageBlock([bottom], page, len(units) + 1, Band.BOTTOM))
    return blocks


def _bands(lines: Sequence[_Line], size: float, height: float) -> tuple[_Line | None, _Line | None]:
    """The header line and the footer line, if the page has them."""
    if not lines:
        return None, None
    left = min(line.x0 for line in lines)
    right = max(line.x1 for line in lines)

    def is_band(line: _Line, neighbour: _Line | None, at_edge: bool) -> bool:
        if not at_edge or line.text.startswith(MARKER_START):
            return False
        if is_page_number(line.text):
            gap_ok = neighbour is None or abs(line.baseline - neighbour.baseline) > 1.2 * size
            return gap_ok
        if neighbour is None:
            return False
        isolated = abs(line.baseline - neighbour.baseline) >= BAND_GAP_EMS * max(size, line.size)
        short = line.x1 - line.x0 <= 0.6 * (right - left) or len(lines) < 4
        return isolated and short and line.size <= 1.1 * size

    first, last = lines[0], lines[-1]
    top = first if is_band(first, lines[1] if len(lines) > 1 else None,
                           first.baseline >= (1 - BAND_SHARE) * height) else None  # fmt: skip
    bottom = None
    if last is not first or top is None:
        before = lines[-2] if len(lines) > 1 else None
        if is_band(last, before, last.baseline <= BAND_SHARE * height) and last is not top:
            bottom = last
    return top, bottom


def _reading_units(segments: list[_Segment]) -> list[list[_Segment]]:
    """Split the page body into units read one after another: one column at a time."""
    if not segments:
        return []
    gutter = _gutter(segments)
    if gutter is None:
        return [segments]
    units: list[list[_Segment]] = []
    region: list[_Segment] = []
    region_is_columns: bool | None = None

    def flush() -> None:
        if not region:
            return
        if region_is_columns:
            left = [s for s in region if s.x0 + s.x1 < 2 * gutter]
            right = [s for s in region if s.x0 + s.x1 >= 2 * gutter]
            units.extend(unit for unit in (left, right) if unit)
        else:
            units.append(list(region))

    for segment in sorted(segments, key=lambda s: (-s.baseline, s.x0)):
        crosses = segment.x0 < gutter - 1 and segment.x1 > gutter + 1
        if region_is_columns is None or crosses != region_is_columns:
            region_is_columns = not crosses
            region.append(segment)
            continue
        flush()
        region = [segment]
        region_is_columns = not crosses
    flush()
    return units


def _gutter(segments: Sequence[_Segment]) -> float | None:
    """The x of the gap between two columns, or None for a one-column page.

    Only "narrow" segments (less than 60% of the text width) count, so a title across both
    columns doesn't hide the gap. The gap must be in the middle half of the text, most of the
    page's text must be narrow, and each side must hold a fair share of it.
    """
    left = min(s.x0 for s in segments)
    right = max(s.x1 for s in segments)
    width = right - left
    if width <= 0:
        return None
    narrow = [s for s in segments if s.x1 - s.x0 < 0.6 * width]
    total = sum(len(s.chars) for s in segments)
    narrow_chars = sum(len(s.chars) for s in narrow)
    if len(narrow) < 6 or narrow_chars < 0.5 * total:
        return None
    # Gaps in the union of the narrow segments' spans, in the middle half of the text.
    spans = sorted((s.x0, s.x1) for s in narrow)
    best: tuple[float, float] | None = None
    reach = spans[0][1]
    for start, end in spans[1:]:
        if start > reach:
            low, high = max(reach, left + 0.25 * width), min(start, left + 0.75 * width)
            if high - low > (best[1] - best[0] if best else 0.0):
                best = (low, high)
        reach = max(reach, end)
    size = statistics.median(s.size for s in narrow)
    if best is None or best[1] - best[0] < 0.6 * size:
        return None
    gutter = (best[0] + best[1]) / 2
    left_chars = sum(len(s.chars) for s in narrow if s.x1 <= gutter)
    right_chars = narrow_chars - left_chars
    left_count = sum(1 for s in narrow if s.x1 <= gutter)
    right_count = len(narrow) - left_count
    if min(left_chars, right_chars) < 0.2 * narrow_chars or min(left_count, right_count) < 3:
        return None
    return gutter


def _table_rows(segments: Sequence[_Segment]) -> list[list[_Segment]]:
    """Rows of a table: three or more rows in a row, each with three or more cells that
    start where the cells of the other rows start."""
    rows = [row.segments for row in _group_lines(segments) if len(row.segments) >= 3]
    if len(rows) < 3:
        return []
    table: list[list[_Segment]] = []
    run: list[list[_Segment]] = []

    def aligned(a: list[_Segment], b: list[_Segment]) -> int:
        size = max(s.size for s in (*a, *b))
        return sum(1 for s in a if any(abs(s.x0 - t.x0) < 0.5 * size for t in b))

    for row in rows:
        if (
            run
            and aligned(run[-1], row) >= 3
            and run[-1][0].baseline - row[0].baseline < 3 * row[0].size
        ):
            run.append(row)
            continue
        if len(run) >= 3:
            table.extend(run)
        run = [row]
    if len(run) >= 3:
        table.extend(run)
    return table


def _table_unit(units: Sequence[Sequence[_Segment]], rows: Sequence[Sequence[_Segment]]) -> int:
    """The unit number (1-based) the table goes before, keeping the page's top-down order."""
    if not rows:
        return 0
    table_top = rows[0][0].baseline
    for number, unit in enumerate(units, start=1):
        if max(s.baseline for s in unit) < table_top:
            return number
    return len(units) + 1


def _table_block(rows: Sequence[Sequence[_Segment]], page: int, unit: int) -> _PageBlock:
    lines = [_make_line(list(row)) for row in rows]
    return _PageBlock(lines, page, unit, role=Role.TABLE)


def _unit_blocks(lines: Sequence[_Line], page: int, unit: int) -> list[_PageBlock]:
    """Split one column's lines into blocks (paragraphs, headings, footnotes)."""
    if not lines:
        return []
    left = min(line.x0 for line in lines)
    right = max(line.x1 for line in lines)
    pitches = [
        a.baseline - b.baseline
        for a, b in itertools.pairwise(lines)
        if abs(a.size - b.size) <= 0.1 * a.size and a.baseline > b.baseline
    ]
    pitch = statistics.median(pitches) if pitches else 1.25 * lines[0].size
    blocks: list[_PageBlock] = []
    current: list[_Line] = []
    for line in lines:
        if current and _starts_block(current, line, pitch, left, right):
            blocks.append(_PageBlock(current, page, unit))
            current = []
        current.append(line)
    if current:
        blocks.append(_PageBlock(current, page, unit))
    for number, block in enumerate(blocks):
        first = block.lines[0]
        flush = first.x0 <= left + 0.8 * first.size
        lowercase = _first_letter_is_lowercase(first.text)
        block.continues = flush and (number == 0 or lowercase)
    return blocks


def _starts_block(
    current: Sequence[_Line], line: _Line, pitch: float, left: float, right: float
) -> bool:
    """Whether ``line`` starts a new block after the lines in ``current``."""
    previous = current[-1]
    size = max(previous.size, line.size)
    if abs(previous.size - line.size) > 0.12 * size or line.text.startswith(MARKER_START):
        return True  # a change of type size, or a footnote starting with its marker
    gap = previous.baseline - line.baseline
    if gap > 1.4 * max(pitch, previous.size) + 1 or gap < -0.5 * size:
        return True
    indented = line.x0 > left + 0.8 * size
    if indented and line.x0 > previous.x0 + 0.8 * size:
        return True  # an indented first line after a full one
    if indented and previous.x1 < right - 2.5 * size:
        return True  # an indented line after a short one: one-line paragraphs, dialogue
    # Back to the margin after indented lines that weren't a first-line indent (a quote).
    return len(current) > 1 and line.x0 < previous.x0 - 0.8 * size


def _first_letter_is_lowercase(text: str) -> bool:
    for character in text:
        if character.isalpha():
            return character.islower()
        if character.isdigit():
            return False
    return False


# --- The whole document ----------------------------------------------------------------------


def _body_size(pages: Sequence[_Page]) -> float:
    """The font size most of the text is set in."""
    sizes: Counter[float] = Counter()
    for page in pages:
        sizes.update(page.sizes)
    return max(sizes.items(), key=lambda item: (item[1], -item[0]))[0] if sizes else 10.0


def _classify(pages: Sequence[_Page], body: float) -> list[_PageBlock]:
    """Give every block its role, and return them all in reading order."""
    unfinished_note = False  # the last page's last footnote ran on to this page
    result: list[_PageBlock] = []
    for page in pages:
        if page.labelled:
            # The layout model already found the headers, footers and footnotes.
            unfinished_note = False
        else:
            for block in page.blocks:
                if block.band is not None and block.size > HEADING_RATIO * body:
                    block.band = None  # big text at the top of a page is a heading
            unfinished_note = _mark_footnotes(page, body, unfinished_note)
        for block in page.blocks:
            if block.role is Role.BODY and _is_heading(block, body):
                block.role = Role.HEADING
        _settle_raised(page)
        result.extend(page.blocks)
    return result


def _is_heading(block: _PageBlock, body: float) -> bool:
    if len(block.lines) > 4 or len(block.text) > 200:
        return False
    if block.size >= HEADING_RATIO * body:
        return True
    return len(block.lines) == 1 and is_chapter_heading(block.text)


def _mark_footnotes(page: _Page, body: float, unfinished: bool) -> bool:
    """Mark the footnotes at the foot of each column. Returns whether the page's last
    footnote runs on to the next page.

    The foot of a column is its last blocks in small type, in the lower half of the page.
    Textbooks set exercises and worked examples that way too, so the notes only start at the
    first block that shows it is one: it starts with a raised marker ("¹ Della is…"), or with
    a plain label ("1. ", "* ") that a raised marker with the same label elsewhere on the page
    or a rule drawn over the block confirms (or a raised number that may be an exponent, with
    more evidence: see :func:`_first_note`). After a page whose last note didn't end, a block
    without a label carries that note on if a rule is drawn over it, or if it opens the foot
    and starts in lowercase (mid-sentence). Every block after the first note is a note too.
    """
    last_note: _PageBlock | None = None
    units: dict[int, list[_PageBlock]] = {}
    for block in page.blocks:
        if block.band is None and block.role is Role.BODY:
            units.setdefault(block.unit, []).append(block)
    feet: dict[int, list[_PageBlock]] = {}
    for unit, blocks in units.items():
        size = 0
        for block in reversed(blocks):
            if block.size > FOOTNOTE_RATIO * body or block.top > 0.5 * page.height:
                break
            size += 1
        feet[unit] = blocks[len(blocks) - size :]
    in_feet = {id(block) for foot in feet.values() for block in foot}
    text = [line.text for block in page.blocks if id(block) not in in_feet for line in block.lines]
    # The raised markers in the page's text whose notes aren't labelled with a raised marker,
    # and the raised numbers that may be markers or exponents ("1905¹ and", see _raised).
    raised_labels = {
        label[0]
        for foot in feet.values()
        for block in foot
        if (label := _note_label(block)) is not None and label[1]
    }
    markers = {
        key for line in text for match in _MARKER.finditer(line) for key in _marker_keys(match[1])
    } - raised_labels
    maybes = {match[1] for line in text for match in _MAYBE.finditer(line)} - raised_labels
    for unit, blocks in units.items():
        foot = feet[unit]
        left = min(line.x0 for block in blocks for line in block.lines)
        above = blocks[-len(foot) - 1].lines[-1] if foot and len(foot) < len(blocks) else None
        first = _first_note(foot, above, left, page.rules, (markers, maybes), unfinished)
        for block in foot[first:]:
            block.role = Role.FOOTNOTE
            # A note without its own label carries on the one before it (maybe from the
            # previous page).
            block.continues = _note_label(block) is None
            last_note = block
        unfinished = False
    if last_note is None:
        return False
    return not _SENTENCE_END.search(last_note.lines[-1].text.rstrip())


def _first_note(
    foot: Sequence[_PageBlock],
    above: _Line | None,
    left: float,
    rules: Sequence[_Rule],
    raised: tuple[set[str], set[str]],
    unfinished: bool,
) -> int:
    """Where the notes start in a column's ``foot`` (its length if nowhere); see
    :func:`_mark_footnotes`. ``above`` is the column's line just over the foot, and
    ``raised`` the labels of the page's raised markers and of its raised numbers that may be
    markers or exponents.

    A raised number that may be an exponent ("1905¹ and", but also "AB² is") is weaker
    evidence than a marker, so it confirms a plain label only if every label from there to
    the foot's end has a raised marker or number in the text too: "1 Annalen…" under
    "1905¹ and" is a note, but exercises "1.", "2.", "3." under "AB² is" stay text.
    """
    markers, maybes = raised

    def ruled(index: int) -> bool:
        over = foot[index - 1].lines[-1] if index else above
        return _ruled(foot[index], over, left, rules)

    def pointed_at(label: tuple[str, bool] | None) -> bool:
        return label is None or label[1] or label[0] in markers or label[0] in maybes

    def is_note(index: int) -> bool:
        label = _note_label(foot[index])
        if label is None:
            return False
        if label[1] or label[0] in markers or ruled(index):
            return True
        return label[0] in maybes and all(pointed_at(_note_label(b)) for b in foot[index:])

    for index, block in enumerate(foot):
        if _note_label(block) is not None:
            if is_note(index):
                return index
        elif unfinished and (
            ruled(index) or (index == 0 and _first_letter_is_lowercase(block.lines[0].text))
        ):
            return index
    return len(foot)


def _note_label(block: _PageBlock) -> tuple[str, bool] | None:
    """The label a block starts with, if it could be a footnote's, and whether it's raised:
    ("1", True) for "¹ Della is…", ("1", False) for "1. Della is…". A plain number or symbol
    only counts before words: "2 2 2" is a row of a formula's exponents."""
    text = block.lines[0].text
    raised = _RAISED_LABEL.match(text)
    if raised:
        keys = _marker_keys(raised.group(1))
        return (keys[0] if len(keys) == 1 else raised.group(1)), True
    plain = _PLAIN_LABEL.match(text)
    if plain is None or not _WORD.search(text, plain.end()):
        return None
    return plain.group(1), False


def _marker_keys(marker: str) -> list[str]:
    """The labels a marker points at: "1" for "1" and "[1]", "1" and "2" for "1,2"."""
    return [key for key in marker.strip("[]").split(",") if key]


def _ruled(block: _PageBlock, above: _Line | None, left: float, rules: Sequence[_Rule]) -> bool:
    """Whether a rule is drawn between ``block`` and the line ``above`` it, starting at the
    column's ``left`` edge and at least 3 ems long: the rule that sets footnotes apart.
    Underlines (just under a line) and fraction bars (inside a formula) don't count. With no
    line above it in its column, the rule must be close over it (within ``RULE_REACH_EMS``
    of its first baseline): the rule under a running head, high above, sets off no notes."""
    first = block.lines[0]
    low = first.baseline + 0.7 * first.size
    if above is not None:
        high = above.baseline - 0.3 * above.size
    else:
        high = first.baseline + RULE_REACH_EMS * first.size
    return any(
        low <= rule.y <= high and rule.x0 <= left + first.size and rule.x1 >= left + 3 * first.size
        for rule in rules
    )


def _settle_raised(page: _Page) -> None:
    """Decide the page's raised numbers that could be footnote markers or exponents ("x²
    then", "1905¹ and"): markers if one of the page's notes has that label and no marker in
    its text points at that note already, else exponents."""
    labels = {
        label[0]
        for block in page.blocks
        if block.role is Role.FOOTNOTE and (label := _note_label(block)) is not None
    } - {
        key
        for block in page.blocks
        if block.role is not Role.FOOTNOTE
        for line in block.lines
        for match in _MARKER.finditer(line.text)
        for key in _marker_keys(match.group(1))
    }

    def settle(match: re.Match[str]) -> str:
        run = match.group(1)
        return f"{MARKER_START}{run}{MARKER_END}" if run in labels else f"^{run}"

    for block in page.blocks:
        for line in block.lines:
            if _MAYBE_START in line.text:
                line.text = _MAYBE.sub(settle, line.text)


# --- Chapters --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Start:
    """A chapter starts at ``block`` (an index into the document's blocks)."""

    block: int
    title: str
    title_blocks: int = 0  # how many blocks from ``block`` on make up the title
    from_outline: bool = False


def _outline_starts(
    document: Any, pages: Sequence[_Page], blocks: Sequence[_PageBlock]
) -> list[_Start]:
    """Chapter starts from the PDF's bookmarks, if it has at least two usable ones."""
    first_on_page: dict[int, list[int]] = {}
    for index, block in enumerate(blocks):
        first_on_page.setdefault(block.page, []).append(index)
    starts: list[_Start] = []
    try:
        # The levels are picked here: get_toc(max_depth=...) logs a warning, on the console,
        # for every deeper level it leaves out.
        bookmarks = [b for b in document.get_toc() if b.level < OUTLINE_LEVELS]
    except pdfium.PdfiumError:
        return []
    for bookmark in bookmarks:
        title = " ".join(str(bookmark.get_title() or "").split())
        destination = bookmark.get_dest()
        if not title or destination is None:
            continue
        page = destination.get_index()
        if page is None or not 0 <= int(page) < len(pages):
            continue
        target = _block_at(int(page), _destination_top(destination), first_on_page, blocks)
        if target is not None:
            starts.append(_Start(target, title, from_outline=True))
    if len({start.block for start in starts}) < 2:
        return []
    return sorted(starts, key=lambda start: start.block)  # stable: same block keeps its order


def _destination_top(destination: Any) -> float | None:
    try:
        mode, values = destination.get_view()
    except (pdfium.PdfiumError, ValueError, TypeError):
        return None
    values = list(values)
    if mode == pdfium_c.PDFDEST_VIEW_XYZ and len(values) >= 2:
        return float(values[1]) or None
    if mode in (pdfium_c.PDFDEST_VIEW_FITH, pdfium_c.PDFDEST_VIEW_FITBH) and values:
        return float(values[0]) or None
    return None


def _block_at(
    page: int,
    top: float | None,
    first_on_page: dict[int, list[int]],
    blocks: Sequence[_PageBlock],
) -> int | None:
    """The first block at or below ``top`` on ``page``, else the next page's first block.

    A block's top is its first line's baseline plus the type size, but letters don't reach
    that high: capitals stand about 0.7 em tall, and LaTeX's hyperref points its bookmarks
    there. So a block still counts if it reaches up to 0.3 em above ``top`` (plus 2 points
    for rounding). Otherwise the bookmarked heading would be missed, and read at the end of
    the chapter before.
    """
    for index in first_on_page.get(page, []):
        block = blocks[index]
        if top is None or block.top <= top + 2 + DEST_SLACK_EMS * block.lines[0].size:
            return index
    later = [p for p in first_on_page if p > page]
    return first_on_page[min(later)][0] if later else None


def _ends_in_page_number(pattern: re.Pattern[str], text: str, pages: int) -> bool:
    """Whether ``text`` matches ``pattern``, which ends in a page number, and that number can
    be a page of this PDF of ``pages`` pages: any number up to PAGE_NUMBER_LIMIT, a bigger one
    only if the PDF is that long. So the years ending the rows of a list of dates ("Born at
    Stratford 1564") or a chapter's title ("The Treaty of 1815") aren't page numbers."""
    if not pattern.search(text):
        return False
    number = _LAST_NUMBER.search(text)
    return number is None or int(number.group(1)) <= max(pages, PAGE_NUMBER_LIMIT)


def _contents_pages(blocks: Sequence[_PageBlock], pages: int) -> set[int]:
    """The pages that read like a table of contents: at least three of their lines, and at
    least a third (an entry can take two lines: "CHAPTER I." over "The Gift . . . 3"), end in
    a page number (see _ends_in_page_number)."""
    lines: Counter[int] = Counter()
    entries: Counter[int] = Counter()
    for block in blocks:
        if block.band is not None:
            continue
        for line in block.lines:
            if any(character.isalpha() for character in line.text):
                lines[block.page] += 1
                entries[block.page] += _ends_in_page_number(_CONTENTS_LINE, line.text, pages)
    return {page for page, count in entries.items() if count >= 3 and 3 * count >= lines[page]}


def _is_contents_entry(blocks: Sequence[_PageBlock], index: int, pages: int) -> bool:
    """Whether the "Chapter N" line ``blocks[index]``, on a contents page, is an entry.

    It is if, after its "Chapter N" part, it ends in a page number ("CHAPTER II. The Watch
    . . . 7", "Chapter 3 . . . 9"), or if an entry with dot leaders comes under it ("CHAPTER
    I." over "The Gift . . . 3"), with at most ENTRY_LOOKAHEAD one-line blocks between them
    ("PART I." over "NUMBER AND MAGNITUDE.", a "PAGE" label). So a chapter's heading on a page
    that looks like contents because of a list of dates stays a heading: its own number
    ("CHAPTER 1") isn't a page number, a paragraph under it ends the search, and the rows of
    the list ("Born at Stratford 1564") have no dot leaders. A year isn't a page number either
    (see _ends_in_page_number), so "CHAPTER IV. The Treaty of 1815" is a heading.
    """
    heading = blocks[index]
    rest = _CHAPTER_NUMBER.sub("", heading.text, count=1)
    if _ends_in_page_number(_ENTRY_REST, rest, pages):
        return True
    between = 0
    for block in blocks[index + 1 :]:
        if block.page != heading.page:
            return False
        if block.band is not None:
            continue
        if _ends_in_page_number(_DOTTED_ENTRY, block.lines[-1].text, pages):
            return True
        if len(block.lines) > 1 or between == ENTRY_LOOKAHEAD:
            return False
        between += 1
    return False


def _heading_starts(blocks: Sequence[_PageBlock], body: float, pages: int) -> list[_Start]:
    """Chapter starts at large headings and "Chapter N" lines. A run of headings (with only
    page headers between them) makes one title: "Chapter One. The Gift". A "Chapter N" line
    that is an entry on a contents page ("CHAPTER I." over "The Gift . . . 3") isn't a start.
    ``pages`` is the PDF's number of pages."""
    contents = _contents_pages(blocks, pages)
    starts: list[_Start] = []
    index = 0
    while index < len(blocks):
        block = blocks[index]
        starts_chapter = block.role is Role.HEADING and (
            block.size >= CHAPTER_RATIO * body
            or (
                is_chapter_heading(block.text)
                and not (block.page in contents and _is_contents_entry(blocks, index, pages))
            )
        )
        if not starts_chapter:
            index += 1
            continue
        parts = [block.text]
        end = index + 1
        while (
            end < len(blocks)
            and blocks[end].role is Role.HEADING
            and len(parts) < 3
            and sum(map(len, parts)) < 150
        ):
            parts.append(blocks[end].text)
            end += 1
        starts.append(_Start(index, _join_title(parts), title_blocks=end - index))
        index = end
    return starts


def _join_title(parts: Sequence[str]) -> str:
    title = ""
    for part in parts:
        part = " ".join(part.replace(MARKER_START, "").replace(MARKER_END, "").split())
        if not title:
            title = part
        elif _SENTENCE_END.search(title):
            title = f"{title} {part}"
        else:
            title = f"{title}. {part}"
    return title


_Position = tuple[int, int]  # a line in the document: (block index, line index)


def _gutenberg_bounds(blocks: Sequence[_PageBlock]) -> tuple[_Position, _Position] | None:
    """Where a Project Gutenberg book's own text starts and ends, or None if it has neither
    marker: just after the ``*** START OF THE PROJECT GUTENBERG EBOOK`` line, and at the
    ``*** END`` line, or at the "End of the Project Gutenberg EBook of …" note before it.
    The markers are the TXT and HTML readers' (``GUTENBERG_START`` and ``GUTENBERG_END``)."""
    lines = [
        (b, n, line.text) for b, block in enumerate(blocks) for n, line in enumerate(block.lines)
    ]
    marker = next((i for i, (_, _, text) in enumerate(lines) if GUTENBERG_START.match(text)), None)
    first = marker + 1 if marker is not None else 0
    started = marker is not None
    stop = next(
        (i for i in range(first, len(lines)) if _ends_book(*lines[i][1:], started=started)), None
    )
    if marker is None and stop is None:
        return None
    if stop is not None:
        # The note is the rest of the marker's block before it, or the block before that.
        block, line, _ = lines[stop]
        note_block = block if line > 0 else block - 1
        index = stop - 1
        while index >= first and lines[index][0] >= note_block:
            if _GUTENBERG_END_NOTE.match(lines[index][2]):
                stop = index
            index -= 1
    begin = lines[first][:2] if first < len(lines) else (len(blocks), 0)
    end = lines[stop][:2] if stop is not None else (len(blocks), 0)
    return begin, end


def _ends_book(line: int, text: str, *, started: bool) -> bool:
    """Whether a block's line ends a Project Gutenberg book. The ``*** END`` line does,
    wherever it is. So does the older "End of the Project Gutenberg EBook of …" line that some
    books end at instead, but only after a START line (so the book is Gutenberg's) and only as
    a block's first line, because it counts only where a paragraph starts: a sentence can wrap
    before "End of", and a book that merely mentions the line must lose nothing."""
    if GUTENBERG_END.match(text) is None:
        return False
    return text.lstrip().startswith("*") or (started and line == 0)


def _without_gutenberg_boilerplate(
    blocks: Sequence[_PageBlock], starts: Sequence[_Start]
) -> tuple[list[_PageBlock], list[_Start]]:
    """Drop the Project Gutenberg header and license outside the START and END markers, as
    the TXT and HTML readers do, and the chapters that lie wholly in them ("PG License").

    A chapter that starts in the header but runs on into the book keeps its text after the
    START marker. A chapter that starts on the END marker's page with only headings before
    the marker (the license's own title, 'PROJECT GUTENBERG "SMALL PRINT"') is the license's.
    """
    bounds = _gutenberg_bounds(blocks)
    if bounds is None:
        return list(blocks), list(starts)
    begin, end = bounds
    if end[1] == 0 and end[0] < len(blocks):
        for start in starts:
            before_end = blocks[start.block : end[0]]
            if (
                begin <= (start.block, 0) < end
                and all(b.page == blocks[end[0]].page for b in before_end)
                and all(b.band is not None or b.role is Role.HEADING for b in before_end)
            ):
                end = (start.block, 0)
                break
    kept: list[_PageBlock] = []
    moved_to: list[int] = []  # for each block, the index of the first kept block from it on
    for b, block in enumerate(blocks):
        moved_to.append(len(kept))
        lines = [line for n, line in enumerate(block.lines) if begin <= (b, n) < end]
        if len(lines) == len(block.lines):
            kept.append(block)
        elif lines:  # a marker's block: a paragraph after the START marker starts afresh
            cut_before = lines[0] is not block.lines[0]
            kept.append(replace(block, lines=lines, continues=block.continues and not cut_before))
    moved_to.append(len(kept))
    trimmed: list[_Start] = []
    for number, start in enumerate(starts):
        following = starts[number + 1].block if number + 1 < len(starts) else len(blocks)
        first, last = moved_to[start.block], moved_to[following]
        if first == last and not begin <= (start.block, 0) < end:
            continue  # a chapter of nothing but boilerplate
        title_end = moved_to[min(start.block + start.title_blocks, len(blocks))]
        trimmed.append(replace(start, block=first, title_blocks=title_end - first))
    return kept, trimmed


def _assemble(
    blocks: Sequence[_PageBlock],
    starts: Sequence[_Start],
    pages: Sequence[_Page],
    body_size: float,
) -> tuple[RawChapter, ...]:
    """Cut the document's blocks into chapters at ``starts``."""
    chapters: list[RawChapter] = []
    first = starts[0].block if starts else len(blocks)
    if starts:
        chapters.extend(_front_sections(blocks[:first]))
    else:
        chapters.append(RawChapter("", tuple(_block(b) for b in blocks)))
    for number, start in enumerate(starts):
        end = starts[number + 1].block if number + 1 < len(starts) else len(blocks)
        body = list(blocks[start.block + start.title_blocks : end])
        if not start.from_outline:
            chapters.append(RawChapter(start.title, tuple(_block(b) for b in body)))
            continue
        body = _drop_repeated_headings(body, start.title)
        for title, section in _split_at_contents(start.title, body, body_size):
            chapters.append(RawChapter(title, tuple(_block(b) for b in section)))
    return tuple(chapter for chapter in chapters if chapter.title or chapter.blocks)


def _split_at_contents(
    title: str, body: Sequence[_PageBlock], body_size: float
) -> list[tuple[str, list[_PageBlock]]]:
    """A bookmarked section, cut where a "Contents" heading comes partway through it.

    One bookmark sometimes covers a preface and the contents pages after it. Judged as one
    section, most of its lines end in page numbers, and cleanup would skip the preface with
    the contents. Cut at the heading, each part is judged on its own: the contents part is
    titled by its heading, so cleanup skips it as contents. Whatever follows the contents
    under the same bookmark (an introduction, the first chapter) is a third part, titled by
    the heading it opens with, or by its first line if that reads "CHAPTER I." on its own
    (see :func:`_contents_end` for where the contents end).

    Only the first "Contents" heading cuts, and only if a list of entries follows it, so a
    section is left whole when its "contents" aren't a list.
    """
    heading = next(
        (
            index
            for index, block in enumerate(body)
            if block.band is None
            and block.role is Role.HEADING
            and _CONTENTS_HEADING.match(_join_title([block.text]))
        ),
        None,
    )
    if heading is None or not any(block.band is None for block in body[:heading]):
        return [(title, list(body))]  # no contents, or they open the section anyway
    end = _contents_end(body, heading, body_size)
    contents = list(body[heading + 1 : end])
    if not _mostly_entries(contents):
        return [(title, list(body))]
    rest = list(body[end:])
    text = [block for block in rest if block.band is None]
    if not text:  # only a page header or footer left: it goes with the contents
        contents, rest = contents + rest, []
    sections = [(title, list(body[:heading])), (_join_title([body[heading].text]), contents)]
    if text and _is_title(text[0]):
        sections.append((_join_title([text[0].text]), [b for b in rest if b is not text[0]]))
    elif rest:
        sections.append(("", rest))
    return sections


def _is_title(block: _PageBlock) -> bool:
    """Whether a block can title the section it opens: a heading, or one line in body type
    that reads as a chapter's heading ("CHAPTER I.", which cleanup's stricter line check
    leaves as body text)."""
    if block.role is Role.HEADING:
        return True
    return (
        block.role is Role.BODY
        and len(block.lines) == 1
        and _CHAPTER_LINE.match(block.text) is not None
    )


def _contents_end(body: Sequence[_PageBlock], heading: int, body_size: float) -> int:
    """Where the table of contents headed by ``body[heading]`` ends: an index into ``body``.

    The contents run on page by page while each page is mostly entries (see
    :func:`_continues_contents`). On the contents heading's own page, a paragraph of prose
    ends them just after the last entry above it. On any of their pages, so does other text
    after their last entry (the first chapter's heading, with a few lines of dialogue or a
    short paragraph under it), unless the next page goes on with the contents: then it's
    theirs, such as a part's heading ("PART II.") or an entry's title that carries on over
    the page. When in doubt they end early: a few entries read aloud cost less than the
    book's text skipped with the contents.
    """
    contents_heading = body[heading]
    pages: list[tuple[int, int]] = []  # each page's blocks after the heading, as index ranges
    start = heading + 1
    while start < len(body):
        stop = start
        while stop < len(body) and body[stop].page == body[start].page:
            stop += 1
        pages.append((start, stop))
        start = stop
    end = heading + 1
    for number, (start, stop) in enumerate(pages):
        blocks = body[start:stop]
        later_page = blocks[0].page != contents_heading.page
        if later_page and not _continues_contents(blocks, contents_heading, body_size):
            return start
        for offset, block in enumerate(blocks):
            if _is_prose(block, body_size):
                return end
            if _is_entry(block):
                end = start + offset + 1
        following = body[slice(*pages[number + 1])] if number + 1 < len(pages) else ()
        trailing = any(block.band is None for block in body[end:stop])
        if trailing and not _continues_contents(following, contents_heading, body_size):
            return end  # text after the last entry, and the contents don't go on
        end = stop
    return end


def _continues_contents(
    blocks: Sequence[_PageBlock], contents_heading: _PageBlock, body_size: float
) -> bool:
    """Whether a page after the contents heading's own page goes on with the contents: it
    is mostly entries (see :func:`_mostly_entries`), holds no paragraph of prose, and doesn't
    open with a heading as large as the contents heading. (The contents' own headings, such
    as "CHAPTER IV" at the top of their second page, are set smaller.)"""
    text = [block for block in blocks if block.band is None]
    if not text or any(_is_prose(block, body_size) for block in text):
        return False
    first = text[0]
    if (
        first.role is Role.HEADING
        and first.size >= 0.95 * contents_heading.size
        and not _CONTENTS_HEADING.match(_join_title([first.text]))
    ):
        return False
    return _mostly_entries(text)


def _mostly_entries(blocks: Sequence[_PageBlock]) -> bool:
    """Whether entries of a table of contents (see :func:`_is_entry`) hold at least half the
    lines of ``blocks`` that aren't headings or page headers and footers. A page of
    dialogue with one line that ends in a year isn't a list."""
    text = [block for block in blocks if block.band is None and block.role is not Role.HEADING]
    listed = sum(len(block.lines) for block in text if _is_entry(block))
    return listed > 0 and 2 * listed >= sum(len(block.lines) for block in text)


def _is_prose(block: _PageBlock, body_size: float) -> bool:
    """Whether a block reads as a paragraph of the book's text: body text, set in the body
    size, at least three lines long, most of them not ending in a page number."""
    if block.band is not None or block.role is not Role.BODY or len(block.lines) < PROSE_LINES:
        return False
    if block.size < 0.95 * body_size:
        return False
    entries = sum(1 for line in block.lines if _ENTRY_LINE.search(line.text))
    return 2 * entries < len(block.lines)


def _is_entry(block: _PageBlock) -> bool:
    """Whether a block reads as entries of a table of contents: its last line ends in a page
    number (an entry's title may wrap onto the lines before it), or most of its lines do, or
    it runs topics together with their page numbers. A wrapped line of prose that happens to
    end in a number ("in the year 1850 / that the house was sold.") isn't an entry."""
    if block.band is not None or block.role not in (Role.BODY, Role.TABLE):
        return False
    entries = [bool(_ENTRY_LINE.search(line.text)) for line in block.lines]
    if entries[-1] or 2 * sum(entries) > len(entries):
        return True
    return len(_TOPIC_ENTRY.findall(block.text)) >= 2


def _drop_repeated_headings(body: list[_PageBlock], title: str) -> list[_PageBlock]:
    """Drop the headings at a bookmarked chapter's start that say its title again, since the
    title is read first. Page headers before them stay (cleanup decides about those)."""
    kept: list[_PageBlock] = []
    leading = True
    for block in body:
        if leading and block.band is not None:
            kept.append(block)
            continue
        if leading and block.role is Role.HEADING and _repeats(block.text, title):
            continue
        leading = False
        kept.append(block)
    return kept


def _front_sections(blocks: Sequence[_PageBlock]) -> list[RawChapter]:
    """The pages before the first chapter, as sections.

    While the pages are short (a title page, a copyright page, a dedication), each is a
    section of its own, so cleanup can tell what each one is. From the first long page on,
    pages run together, except that a page opening with a heading ("Contents", "Preface")
    starts a section titled by it. So a long text is never cut up by page.
    """
    by_page: dict[int, list[_PageBlock]] = {}
    for block in blocks:
        by_page.setdefault(block.page, []).append(block)
    sections: list[list[_PageBlock]] = []
    all_short = True
    for page_blocks in by_page.values():
        all_short = all_short and sum(len(b.text.split()) for b in page_blocks) < FRONT_PAGE_WORDS
        content = [block for block in page_blocks if block.band is None]
        opens_with_heading = bool(content) and content[0].role is Role.HEADING
        if all_short or opens_with_heading or not sections:
            sections.append(list(page_blocks))
        else:
            sections[-1].extend(page_blocks)
    chapters: list[RawChapter] = []
    for section in sections:
        content = [block for block in section if block.band is None]
        title = ""
        if content and content[0].role is Role.HEADING:
            title = _join_title([content[0].text])
            section = [block for block in section if block is not content[0]]
        chapters.append(RawChapter(title, tuple(_block(block) for block in section)))
    return chapters


def _block(block: _PageBlock) -> Block:
    return Block(
        lines=tuple(line.text for line in block.lines),
        role=block.role,
        page=block.page,
        band=block.band,
        continues=block.continues,
        furniture=block.furniture,
        document_index=block.document_index,
    )


# --- Metadata and cover ----------------------------------------------------------------------


def _metadata(document: Any, path: Path) -> tuple[str, tuple[str, ...]]:
    try:
        info = document.get_metadata_dict(skip_empty=True)
    except pdfium.PdfiumError:
        info = {}
    title = " ".join(str(info.get("Title", "")).split())
    if _JUNK_TITLE.search(title):
        title = ""
    authors = tuple(
        name for name in (" ".join(part.split()) for part in str(info.get("Author", "")).split(";"))
        if name
    )  # fmt: skip
    return title or path.stem, authors


def _cover(document: Any, pages: Sequence[_Page]) -> Cover | None:
    """The first page, rendered small, if pictures fill most of it."""
    if not pages or pages[0].picture_share < COVER_IMAGE_SHARE:
        return None
    page = document[0]
    try:
        scale = COVER_WIDTH / pages[0].width if pages[0].width > 0 else 1.0
        bitmap = page.render(
            scale=scale, force_bitmap_format=pdfium_c.FPDFBitmap_BGR, rev_byteorder=True
        )
        width, height, stride = int(bitmap.width), int(bitmap.height), int(bitmap.stride)
        data = bytes(bitmap.buffer)
        bitmap.close()
    except pdfium.PdfiumError:
        return None
    finally:
        page.close()
    rows = (data[row * stride : row * stride + width * 3] for row in range(height))
    return Cover(_png(width, height, rows), "image/png")


def _png(width: int, height: int, rows: Iterator[bytes]) -> bytes:
    """Encode rows of RGB pixels as a PNG file."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body
            + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
        )  # fmt: skip

    raw = b"".join(b"\x00" + row for row in rows)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )  # fmt: skip
