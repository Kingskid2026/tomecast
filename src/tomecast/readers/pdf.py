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
   A drop cap (a large initial beside the first lines of a paragraph) joins the first word
   of the first line.
2. **Bands:** a short line on its own at the very top or bottom of a page (a running header,
   a footer, a page number) is kept apart, so cleanup can decide whether it's page furniture.
   A line in pieces with a wide gap between them ("12 ... THE GIFT OF THE MAGI") counts as
   short. Once every page is read, a line there whose words come back page after page in the
   same place is one too, whatever its size or width, and so is a big page number. A bare
   roman numeral at the top of a page that has its number in the footer, and
   that carries on the count of the numerals on lines of their own before it in its chapter
   ("III" after "II"), is a section number, so it's a heading in the chapter instead (or,
   right over a chapter's title, the chapter's number: see 7).
3. **Margins:** line numbers and sidenotes printed in the margin beside the text are kept
   apart from the lines they sit beside: numbers as page furniture, sidenotes as paragraphs
   of their own, read after the paragraph they start beside (always read: they aren't
   footnotes). Words in the margin set on the baselines of the text's lines (a speaker's
   name, a stage direction) are labels, read with the line they're on, and so are numbers
   there that don't count up with the lines (a date or a chronology's years: line numbers
   that skip lines count in fives) or that mostly start entries (a list's numbers). A label
   before a line starts a block.
4. **Columns:** clear vertical gaps that hardly any narrow segment covers split the page into
   columns, two or more. Lines that cross a gap (a title over the columns, a short heading
   centred over the gutter) split the page into bands that are read in turn; within a band
   of columns they're read left to right, each top to bottom.
5. **Lines → blocks:** lines are grouped into blocks (paragraphs) by size changes, wide
   gaps, indents, a flush line after a short one that ended a sentence (where paragraphs
   don't start with an indent), and a flush line after a centred title. A caption keeps just
   the lines its words carry it onto (where it breaks a word, or wraps after "the", "of" or
   "and"), not the verse or text grouped with it: the rest is read, out of place. Text set
   narrower than the column (beside a figure) isn't a run of one-line paragraphs. Small
   raised characters ("Della¹", "Della[1]") are footnote markers and get wrapped in
   :data:`~tomecast.book.MARKER_START` and :data:`~tomecast.book.MARKER_END`, unless they
   are an exponent ("10⁶" reads "10^6"), the top of a stacked fraction ("8⁄9", with the
   fraction slash, which text prep always reads as a fraction), or a label in round
   brackets ("f⁽ᵏ⁾(x)" reads "f(k)(x)").
6. **Roles:** small text at the foot of a page is a footnote if it shows it: it starts with
   a raised marker, or with a plain label ("1. ") that a raised marker in the page's text or
   a rule drawn above it confirms ("1The", run in as LibreOffice sets it, only a raised
   marker). Text noticeably larger than the body, or a centred title in body type, is a
   heading; rows of three or more aligned cells are a table, but never cells of running text
   (the lines of columns that share their baselines).
7. **Chapters** come from the PDF's bookmarks (its outline) when it has them. A "Contents"
   heading partway through a bookmarked section starts a section of its own, which ends
   after its last entry when other text follows on the same page, or at the first page
   that isn't mostly entries. Otherwise a heading line starts a chapter: one in a noticeably
   larger font than the body, or one that reads "Chapter N" on its own, except an entry on a
   contents page (many of its lines end in a page number, and so does the line after its own
   title, or the dotted entry under it). A title that wraps is joined into one, and a note's
   number on a title isn't part of it. A bare numeral right over a chapter's heading opens
   its title ("II. The Comb"). Short pages before the first chapter (title page, copyright
   page, contents) become sections of their own, so cleanup can spot them.
8. **Project Gutenberg:** the header and license outside the ``*** START`` and ``*** END``
   markers are dropped, as the TXT and HTML readers do, with the chapters that hold nothing
   else.

The result keeps this layout in ``Book.raw``, and ``Book.chapters`` holds every block of text
as found. :func:`tomecast.cleanup.clean` then removes page numbers, headers, footnotes and the
like, and joins paragraphs split by page and column breaks.

Pages are read the way their text stands upright: as they're shown, turned by their /Rotate,
so a landscape page made the pdflscape way reads upright, or as they're drawn when more of
their text stands upright that way (a page turned in a viewer and saved). Text set sideways
on the page as it's read is left out, and the pages where it's a real part of the page (not
a stamp up every page's margin, or a figure's labels) are named in ``Book.warnings``.
So is a page that lost its text (nothing on it, with a paragraph running on across it),
which is what a damaged content stream looks like.

Encrypted and damaged PDFs raise :class:`InvalidEbookError`, and so do PDFs whose pages are
mostly set sideways. Scans (pages that are pictures with no text layer) raise
:class:`~tomecast.readers.errors.ScannedPdfError`, unless their pages come already read by the
OCR add-on (``read_pdf(path, scanned=...)``, see :mod:`tomecast.readers.scanned`).
"""

from __future__ import annotations

import bisect
import ctypes
import dataclasses
import functools
import itertools
import math
import re
import statistics
import struct
import unicodedata
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Set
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
    carries_on,
    clean,
    find_furniture,
    is_caption,
    is_chapter_heading,
    is_page_number,
    join_lines,
    matter_by_chapter,
    spoken_by_chapter,
)
from tomecast.downloads import Cancelled, IsCancelled
from tomecast.names import common_words
from tomecast.readers._markup import GUTENBERG_END, GUTENBERG_START, _repeats
from tomecast.readers.errors import InvalidEbookError, ScannedPdfError
from tomecast.textprep_en import ROMAN_PATTERN, roman_value

# Lines and gaps are measured in ems (multiples of the font size).
SEGMENT_GAP_EMS = 1.0  # a wider gap between two characters on a line starts a new segment
BAND_SHARE = 0.2  # headers and footers sit in the top or bottom fifth of the page...
BAND_GAP_EMS = 1.8  # ...with at least this much space between them and the text
BAND_PIECE_GAP_EMS = 2.0  # a line with a gap this wide between two pieces isn't running text
HEAD_PAGES = 3  # words at the edge of this many pages near each other are a running head...
HEAD_PAGE_REACH = 4  # ...each at most this many pages after the one before
HEAD_PLACE_EMS = 1.5  # and each this close to where the others are on their pages
HEAD_NUMBER_GAP_EMS = 1.0  # a page number this far from a running head's words is set apart
HEAD_CARRIED_SHARE = 0.25  # pages under a head that go on with a sentence from the page before
HEADING_RATIO = 1.15  # text this much larger than the body is a heading
CHAPTER_RATIO = 1.25  # and this much larger starts a chapter
FOOTNOTE_RATIO = 0.9  # footnotes are set smaller than the body
RULE_THICKNESS = 2.0  # points: a path this thin and at least 3 ems wide is a rule
RULE_REACH_EMS = 4.0  # with no text over a footnote, its rule is at most this far above it
FRONT_PAGE_WORDS = 150  # pages this short before the first chapter are sections of their own
COVER_IMAGE_SHARE = 0.5  # the first page is the cover if pictures fill this much of it
COVER_WIDTH = 600  # pixels
COVER_ASPECT = 4  # a first page thinner than 1:4 (or wider than 4:1) is no cover, as in the window
COVER_MAX_PIXELS = 2400  # and no side of a cover is drawn bigger than this
MAX_PAGES = 20_000  # a PDF with more pages than this is refused before any page is read
MAX_CHARS = 50_000_000  # and so is one with more characters than this, once they're read
STAMP_LINES = 4  # a stamp on a scanned page ("Generated on ... / Public Domain") is this short,
STAMP_WORDS = 3  # and has this many words, so a page number or "Fig. 3." alone isn't one,
STAMP_SIZE = 8.0  # in small print, no bigger than this (points), unlike a picture book's lines
_FEW_PAGES = 5  # a warning names this many pages (or runs of pages), then says how many more
NEEDS_OCR = "may need OCR."  # how the warnings about picture pages end
SCAN_SHARE = 0.5  # a PDF is a scan if more than this share of its pages are text-less pictures
SIDEWAYS_SHARE = 0.5  # refuse a PDF if more of its pages with text are mostly sideways
SIDEWAYS_NOTE_SHARE = 0.1  # name a page's own sideways text if it's this much of its letters
OUTLINE_LEVELS = 2  # bookmark levels used as chapters (chapters, and sections in them)
DEST_SLACK_EMS = 0.3  # a bookmark may point this far below the top of its heading's line
PROSE_LINES = 3  # a body-size paragraph this long, after a table of contents, isn't part of it
ENTRY_LOOKAHEAD = 3  # one-line blocks allowed between a "Chapter N" contents line and its entry
PAGE_NUMBER_LIMIT = 999  # a bigger number is a page number only in a PDF with that many pages
DROP_CAP_RATIO = 1.6  # an initial this many times the size of the text beside it is a drop cap
DROP_CAP_LOOKS = 50  # lines a page may look at, per segment, to find its drop caps
DROP_CAP_REACH = 0.72  # how much of the lines' height a drop cap set clear of them spans
MARGIN_GAP_EMS = 2.0  # a line number this far from its line's text is in the margin
LABEL_BASELINE_EMS = 0.2  # a label in the margin is this close to a line's baseline
TABLE_WORDS = 2.5  # cells of running text hold this many words or more, on average
PARAGRAPH_LOOKS = 8  # lines under a table's cell that it looks at for the next in its column
MOVE_TRIES = 3  # times the paragraphs' lines on tables' rows are tried in their paragraphs, on
# fewer pages each time, before they all stay in their tables (see _find_chapters)
INDENT_EMS = 5.0  # a paragraph's first line is indented less than this; text set further in
# is set narrower (beside a figure), or a quote
LINE_NUMBER_STEP = 5  # line numbers not on every line come every fifth line (5, 10, 15)
EVERY_LINE_RUN = 3  # line numbers on every line come at least this many in a row
YEAR_LIKE = 1000  # a number this big may be a year, so it's held to more (see _counting_up)
FULL_LINE = 0.8  # a line that reaches this share of the text's width across is a full line
MARGIN_OPEN_RUNS = 64  # a margin with more lines than this within reach of each other at once
# is a table or a page made to be slow, not notes: it's read with the text (see _margin_runs)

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
# Units of length that a raised 2 or 3 squares or cubes ("12 cm²", "40 in²", "3 mi²", "5 m³"):
# there the 2 or 3 is a power, not a footnote marker, even before a word ("12 cm² in all").
# Kept here, apart from text prep's own list of units. In lowercase these are never words, so
# a raised 2 or 3 right after one is a power whatever comes before it ("cm²", "(12 cm²)",
# "per km²"), see _is_unit_power. So is a lone lowercase "m" ("per m²", "kg m²"): it is no
# English word, and as a letter in algebra it takes a power anyway.
_UNIT_ABBREVIATIONS = frozenset(
    ("mm", "cm", "dm", "km", "ft", "yd", "mi", "nm", "m", "\u00b5m", "\u03bcm")
)
# "in" is a word too ("believed in¹ the"), and "Ft" or "Km" with a capital may be a name
# ("Ft.¹ Worth", "Dr. Km¹"): they take a power only after a number ("40 in²", "3½ In²", "30
# Ft²", "12⏎in²" over a line's end) or "sq", "cu" or "per" ("40 sq in²").
_LENGTH_UNITS = _UNIT_ABBREVIATIONS | {"in"}
_BEFORE_A_UNIT = frozenset(("sq", "cu", "per"))
# The last part of a compound unit: "g/cm³", "m/s²", "kg·m²". What comes before the "/" or the
# dot is a number or a short unit of up to three letters ("9.8/s", "kg", "mol"), never a
# longer word, so "author/s¹" and "calm/m¹" keep their markers.
_VULGAR_FRACTIONS = "\u00bc-\u00be\u2150-\u215e"
_UNIT_LETTERS = rf"[^\W\d_{_VULGAR_FRACTIONS}]"  # letters, but not "½", which counts as one
_PER_UNITS = _LENGTH_UNITS | {"s", "sec"}
_COMPOUND_UNIT = re.compile(
    rf"(?:\d|(?<!{_UNIT_LETTERS}){_UNIT_LETTERS}{{1,3}})[/\u00b7\u22c5]({_UNIT_LETTERS}+)$"
)
# A word that ends in a number: "12", "(12", "10-12", "~40", "$5", "3½", "½", "1/2".
_ENDS_IN_NUMBER = re.compile(rf"[\d{_VULGAR_FRACTIONS}]$")
# A number with its unit stuck to it, maybe by a hyphen or an en dash: "12cm", "a 12-cm
# sheet", "3½in".
_GLUED_UNIT = re.compile(rf"[\d{_VULGAR_FRACTIONS}][-\u2010\u2011\u2013]?({_UNIT_LETTERS}+)$")
# A formula's raised number still waiting for the page (see _settle_raised), at a word's end:
# "10³" before "m²" in "1.2 times 10³ m²" is still a number.
_MAYBE_AT_END = re.compile(f"{_MAYBE_START}[^{_MAYBE_END}]*{_MAYBE_END}$")
# Only a lowercase word or punctuation goes on after a unit's full stop and its power ("3 m.²
# more", "3 m.²,"). A capital, a new sentence or the line's end after "300 ft.²" means the
# sentence ended there, and the 2 is its footnote marker.
_GOES_ON = frozenset(",;:)]}")
# A unit with its power after a raised number: the number before them is a number, raised to
# a power too ("10³ m²"), not a word with its footnote marker.
_UNIT_POWER_AFTER = re.compile(
    rf"\s+(?i:{'|'.join(sorted(_LENGTH_UNITS, key=len, reverse=True))})\^[23]"
)
# A raised 2 or 3 at a line's start, after its first word (see _powers_over_line_ends).
_RAISED_AT_START = re.compile(
    f"^([^\\s{MARKER_START}{_MAYBE_START}]+)"
    f"(?:{MARKER_START}([23]){MARKER_END}|{_MAYBE_START}([23]){_MAYBE_END})"
)
# A raised 2 or 3 at a line's end, as a marker or still in doubt: "300 ft.²" or "3 m.²" before
# a line break. The next line's start decides (see _powers_over_line_ends).
_RAISED_AT_END = re.compile(
    f"(?:{MARKER_START}([23]){MARKER_END}|{_MAYBE_START}([23]){_MAYBE_END})$"
)
# A footnote's label: a raised marker, or a plain number or symbol ("1.", "12)", "*"). A
# number may also run straight into the note's first word, as LibreOffice sets a note's own
# label on the baseline with no space after it: a capitalised word ("1The White Rabbit…",
# "1“The…"), or the words "A" and "I" ("1A recent…", "1I have…"). Not another capital
# letter: "3D models", "4K" and "2D figures" are words of their own. A number run into a
# capitalised word may be the text's own too ("3Com", "100Mbit"), so a run-in label counts
# only where a raised marker with its number in the page's text confirms it (see
# _first_note, _mark_footnotes and _settle_raised).
_RAISED_LABEL = re.compile(rf"^\s*{MARKER_START}([^{MARKER_END}]*){MARKER_END}")
_UPPER = "A-Z\u00c0-\u00d6\u00d8-\u00de"
_LOWER = "a-z\u00df-\u00f6\u00f8-\u00ff"
_RUN_IN_WORD = rf"[\"'\u2018\u201c]?[{_UPPER}][{_LOWER}]"
_RUN_IN_LETTER = r"[AI]\s"
_LABEL = r"^\s*(\d{1,3}|[*\u2020\u2021\u00a7\u00b6]+)"
_SET_APART = r"[.)]?\s"  # a stop, a bracket or a space after a label
_PLAIN_LABEL = re.compile(rf"{_LABEL}(?:{_SET_APART}|(?<=\d)(?={_RUN_IN_WORD}|{_RUN_IN_LETTER}))")
# A block that starts with a raised label or a plain one set apart from its words. The AI
# layout pass (readers/pdf_layout.py) uses it for the footnotes its model finds: a note
# without a label carries on the one before it. A label run into its first word doesn't
# count there, as nothing confirms it: "3Com…" carries the note before it on, its number
# kept, rather than lose the number as a label.
_NOTE_START = re.compile(f"{_RAISED_LABEL.pattern}|{_LABEL}{_SET_APART}")
_SENTENCE_END = re.compile(r"[.!?\u2026:][\"'\u201d\u2019)\]]*$")
# A caption's line that ends it: a full stop, "!", "?" or "…" (not a colon, which leads into
# more), maybe in quotes or brackets.
_CAPTION_ENDED = re.compile(r"[.!?\u2026][\"'\u201d\u2019)\]]*$")
_LETTER_RUN = re.compile(r"[^\W\d_]+")  # a run of letters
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
# "II" or "II." on its own: a section's number, or a page's.
_SECTION_NUMBER = re.compile(rf"(?:{ROMAN_PATTERN})\.?")
# Words a caption's line can't end on, so the line under it carries it on: "Figure 2: The
# Duchess, the cook and the" / "Cheshire Cat in the kitchen." Only articles, "of", joining
# words and possessives, in lowercase: a word that can close a phrase ("by", "in", "over":
# "the Rabbit hurrying by") or a label ("Plate A") isn't one.
_CAPTION_GOES_ON = frozenset(
    {"the", "an", "of", "and", "or", "nor", "its", "their", "our", "your", "&"}
)
# Words a line of running text can't end on when the line under it starts in lowercase: those,
# and words that need more after them ("to", "was", "which"). A paragraph's line on a table's
# row that ends in one runs on off the rows (see _paragraph_cells). Not "in" or "a", which can
# end a table's cell ("12 in", "Plate 4 a").
_RUNS_ON = _CAPTION_GOES_ON | frozenset(
    {"to", "at", "by", "for", "with", "from", "into", "upon", "on", "but", "that", "which",
     "who", "whose", "was", "were", "is", "are", "be", "been", "has", "had", "have"}
)  # fmt: skip
# A word broken over a line: a hyphen (or a soft one) right after a letter or digit, so not a
# dash set apart ("The Rabbit -") or typed as two hyphens ("The Rabbit--").
_BROKEN_WORD = re.compile(r"[^\W_][-\u00ad\u2010]$")
# A page number in a running head: digits, or a lowercase roman numeral.
_HEAD_NUMBER = re.compile(rf"\d{{1,5}}|{ROMAN_PATTERN.lower()}")
_MARKER_SPAN = re.compile(f"{MARKER_START}[^{MARKER_END}]*{MARKER_END}")
# An abbreviation's raised letter ("Mr", "St", "No", "XIXe"), not a note's marker: after one
# capital letter (but the words "A" and "I"), an "n" or a roman numeral. Not "a", "b" or "c",
# which label most lettered notes, unless the word goes on after it ("McCoy").
_RAISED_ENDING = re.compile(
    rf"(?<!\S)([\W_]*(?:[B-HJ-Z]|n|[IVXLCDM]{{2,}})){MARKER_START}"
    rf"([d-z](?={MARKER_END})|c(?={MARKER_END}[^\W\d_])){MARKER_END}"
)
# A line that only numbers what's under it: "CHAPTER I.", "II", "Letter 4", "Act I, Scene 2".
_NUMBER_LINE = re.compile(rf"^\W*(?:(?:[^\W\d_]+\.?\s+)?{NUMBER_PATTERN}\b\W*){{1,2}}$", re.I)
_BYLINE = re.compile(r"^\W*(?:By|BY)\s")
# A line that names a part of a book, over a title of its own: "Prologue" over "The Comb".
_PART_LINE = re.compile(
    r"^\W*(?:prologue|epilogue|preface|foreword|introduction|interlude|appendix|afterword)\W*$",
    re.I,
)
_LINE_NUMBER = re.compile(r"^[1-9][0-9]{0,3}$")
_WORD = re.compile(r"[^\W\d_]{2,}")  # a word, not a symbol, a number or a variable
_TITLE_WORD = re.compile(r"[^\W\d_]{3,}")  # a centred title has a word of three letters
_FORMULA = re.compile(r"[=+<>\u2212\u00d7\u00f7\u2264\u2265]")  # a centred formula isn't one
# A word that ends a sentence or clause: "pennies." "all," "Jim!" (not "6:30" or "$1.87").
_CLAUSE_END = re.compile(r"[^\W\d_]{2,}[.,;:!?\u2026][\"'\u201d\u2019)\]]*(?:\s|$)")
_OPENING_QUOTES = "\"'\u201c\u2018"
_JUNK_TITLE = re.compile(
    r"^(?:microsoft\s+word\s*-\s*|untitled\b)|\.(?:docx?|pdf|indd|tex|rtf)$", re.I
)
# The line Project Gutenberg puts just before its END marker: "End of the Project Gutenberg
# EBook of …", "End of Project Gutenberg's …".
_GUTENBERG_END_NOTE = re.compile(r"^\W*end\s+of\s+(?:the\s+|this\s+)?project\s+gutenberg", re.I)
# A heading that says it's the table of contents (as cleanup's title check reads it).
_CONTENTS_HEADING = re.compile(r"^\W*(?:table\s+of\s+)?contents\W*$", re.I)
# A line of a table of contents ends in a page number, after dot leaders or a space: "Down
# the Rabbit-Hole . . . . 1", "Preface ix", or the end of an entry whose leaders ran over to
# a line of their own (". . . . 410"). Roman page numbers count only in lower case and up to
# xxxix, so lines of prose that end in "I" or "civil" don't.
_ENTRY_LINE = re.compile(
    r"(?:[^\W\d_].*?[\s.]|^[\s.]*\.\s*\.\s*)(?:\d{1,4}|(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3}))\s*$"
)
# A chapter's heading set in body type on a line of its own: "CHAPTER I.", "Part Two".
_CHAPTER_LINE = re.compile(rf"^\W*(?:chapter|chap\.|part|book|stave)\s+{NUMBER_PATTERN}\W*$", re.I)
# An analytical contents runs a chapter's topics together: "Square Roots, 1. Cube Roots, 3."
_TOPIC_ENTRY = re.compile(r"[^\W\d_],\s*\d{1,4}\.(?=\s|$)")


class PageLayout(Protocol):
    """Lays out one page from its characters instead of the rules below: the optional AI pass
    (:class:`tomecast.readers.pdf_layout.HeronLayout`). It returns the page's blocks in reading
    order, or None to leave the page to the rules (for example when its own check fails).
    ``left_out`` is what the rules take for captions, tables, footnotes, headers and footers on
    the page (see :func:`_left_out`): the pass may call nothing else a caption, a table or a
    footnote."""

    def page_blocks(
        self,
        page: Any,
        index: int,
        chars: list[_Char],
        width: float,
        height: float,
        left_out: LeftOut,
    ) -> list[_PageBlock] | None: ...


class ScannedPages(Protocol):
    """Pages already read by OCR (:class:`tomecast.readers.scanned.ScannedText`). It returns a
    page's blocks in reading order, or None for a page it doesn't have, which is then read
    from its text layer as usual. Line sizes are relative to the body text (1.0)."""

    def page_blocks(self, index: int, width: float, height: float) -> list[_PageBlock] | None: ...


def read_pdf(
    path: Path,
    layout: PageLayout | None = None,
    scanned: ScannedPages | None = None,
    *,
    cancelled: IsCancelled | None = None,
) -> Book:
    """Read a PDF book into a :class:`~tomecast.book.Book`.

    ``layout`` is the optional AI pass for page layout. Without it (the default) every page
    is read by the rules in this module. With it, the rules read every page first: the pass
    may call a line a caption, a table's or a footnote only where they do (see
    :func:`_left_out`). ``scanned`` holds pages read by the OCR add-on
    (:mod:`tomecast.readers.scanned`): those pages are taken from it instead of their text
    layer, so a scan, or the scanned pages of a mixed PDF, are read like any other page.

    ``cancelled`` is asked before each page is read. Once it says True (the window's Back,
    another book or closing the window), the read stops there and no book is returned.

    Raises:
        ScannedPdfError: if it's a scan with no text layer, or whose only text is a stamp
            (see :func:`_stamp`; the message says OCR comes with an add-on), or, with
            ``scanned``, if any page that is a picture with no text (but a picture cover) isn't
            in it (a stopped OCR job's pages, say): such a page is never skipped silently.
        InvalidEbookError: if the file isn't a PDF or is damaged, needs a password, has no
            readable text, or has more pages or text than Tomecast reads (``MAX_PAGES``,
            ``MAX_CHARS``).
        OSError: if the file itself can't be opened.
        Cancelled: (:class:`~tomecast.downloads.Cancelled`) if ``cancelled`` said so.
    """
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as error:
        raise InvalidEbookError(_open_error(path, error)) from error
    try:
        return _read_document(document, path, layout, scanned, cancelled=cancelled)
    finally:
        document.close()


def _open_error(path: Path, error: Any) -> str:
    code = getattr(error, "err_code", None)
    if code == pdfium_c.FPDF_ERR_PASSWORD:
        return f"{path.name} is protected by a password, so it can't be read"
    if code == pdfium_c.FPDF_ERR_SECURITY:
        return f"{path.name} is encrypted in a way Tomecast can't read"
    return f"{path.name} isn't a PDF, or it's damaged"


def _read_document(
    document: Any,
    path: Path,
    layout: PageLayout | None = None,
    scanned: ScannedPages | None = None,
    *,
    cancelled: IsCancelled | None = None,
) -> Book:
    pages: list[_Page] = []
    # A page tree can list one page over and over: 13 KB can hold a million pages.
    count = len(document)
    if count > MAX_PAGES:
        raise InvalidEbookError(
            f"{path.name} has {count:,} pages, more than Tomecast can read (up to {MAX_PAGES:,})"
        )
    read = 0
    for index in range(count):
        if cancelled is not None and cancelled():
            raise Cancelled  # nothing read so far is kept
        try:
            page = document[index]
        except pdfium.PdfiumError as error:
            raise InvalidEbookError(f"page {index + 1} of {path.name} can't be read") from error
        try:
            pages.append(_read_page(page, index, scanned))
        finally:
            page.close()
        read += pages[-1].chars + pages[-1].sideways
        if read > MAX_CHARS:
            raise InvalidEbookError(
                f"{path.name} has more text than Tomecast can read (up to {MAX_CHARS:,} characters)"
            )

    chars = sum(page.chars for page in pages)
    sideways = sum(page.sideways for page in pages)
    with_text = sum(1 for page in pages if page.chars or page.sideways)
    mostly_sideways = sum(1 for page in pages if page.sideways > page.chars)
    blank, stamped, lone = _picture_pages(pages)
    stamps = sum(pages[index].chars for index in stamped)
    text = chars - stamps  # the book's own text
    # Stamped pages count toward a scan only when the stamps are most of the text, as in a
    # scan with a cover sheet: a running head on an illustrated book's plates is a sliver.
    pictures_only = sorted(blank + stamped) if stamps > text else blank
    cover = _cover(document, pages)  # a picture on the first page, which isn't a page to read
    # With OCR'd pages, every picture page with no text at all (but the cover) must be among
    # them: one left out would be skipped. (A page with only sideways text isn't a scan.)
    missed = [i for i in blank if pages[i].sideways == 0 and (i or cover is None)]
    if scanned is not None and missed:
        raise ScannedPdfError(
            f"{path.name} has scanned pages that weren't read with OCR ({_some_pages(missed)})",
            missed,
            len(pages),
        )
    if (text == 0 and pictures_only) or (
        len(pictures_only) >= 2 and len(pictures_only) > SCAN_SHARE * len(pages)
    ):
        raise ScannedPdfError(
            f"{path.name} is a scan: its pages are pictures, with no text layer to read. "
            "Reading scanned PDFs (OCR) comes with an add-on",
            pictures_only,
            len(pages),
        )
    # One sideways page (a table turned to fit) is left out and named; only a PDF that is
    # mostly sideways is refused.
    if (chars == 0 and sideways) or (
        mostly_sideways >= 2 and mostly_sideways > SIDEWAYS_SHARE * with_text
    ):
        raise InvalidEbookError(f"{path.name} has text set sideways, which Tomecast can't read yet")
    if chars == 0:
        raise InvalidEbookError(f"{path.name} has no readable text")

    body_size = _body_size(pages)
    title, authors = _metadata(document, path)
    _mark_running_heads(pages, body_size, title)
    if layout is not None:
        _use_layout(document, path, pages, body_size, layout, cancelled)
    for page in pages:
        if page.scanned:  # OCR'd lines come sized relative to the body text
            for block in page.blocks:
                for line in block.lines:
                    line.size *= body_size
    raw, lost = _find_chapters(document, pages, body_size, title, authors)
    warnings: list[str] = []
    # Picture pages that aren't a scan are left out, but never silently: they're named,
    # except the first page when it's the cover, and the OCR add-on can read them. Stamped
    # pages get a line of their own, as their few lines are read (unless cleanup takes them
    # for running heads), and so do pages whose lines may be a stamp and are all the PDF's
    # text, the cover too (a one-page scan).
    unread_blank = [index for index in blank if index or cover is None]
    if unread_blank:
        warnings.append(picture_pages_warning(unread_blank))
    unread_stamped = [index for index in stamped if index or cover is None] + lone
    if unread_stamped:
        warnings.append(picture_pages_warning(unread_stamped, stamped=True))
    private_pages = [page.index for page in pages if page.mostly_private]
    if private_pages:
        warnings.append(
            f"Most of the text on {_page_list(private_pages)} is in private-use characters, "
            "which mean something only to the font that draws them, so it's left out."
        )
    sideways_pages = _sideways_pages(pages)
    if sideways_pages:
        warnings.append(
            f"Text set sideways on {_page_list(sideways_pages)} is left out: Tomecast can't "
            "read sideways text yet."
        )
    if lost:
        warnings.append(
            f"{_page_list(lost).capitalize()} of the PDF can't be read (the file seems to be "
            f"damaged there), so {'its' if len(lost) == 1 else 'their'} text is missing."
        )
    book = Book(
        title=title,
        authors=authors,
        language=None,
        chapters=(),
        cover=cover,
        raw=raw,
        warnings=tuple(warnings),
        # The pages named above: the OCR add-on can read them.
        picture_pages=tuple(sorted(unread_blank + unread_stamped)),
    )
    # The chapters as found: every block of text, with only the layout repaired.
    as_found = clean(book, CleanupOptions.keep_everything()).book.chapters
    if not as_found:
        raise InvalidEbookError(f"{path.name} has no readable text")
    return replace(book, chapters=as_found, raw=raw)


def picture_pages_warning(indices: Sequence[int], *, stamped: bool = False) -> str:
    """The book's warning for picture pages (0-based) that weren't read: "Pages 2 and 4 are
    pictures with no text, so they weren't read. They may need OCR.", or for ``stamped``
    pages, "... pictures with only a few lines of text at the edge. ..." (their few lines
    are read). It ends in :data:`NEEDS_OCR`, which is how the window finds it."""
    one = len(indices) == 1
    if stamped:
        what = "is a picture" if one else "are pictures"
        what += " with only a few lines of text at the edge."
    else:
        what = (
            "is a picture with no text, so it wasn't read."
            if one
            else "are pictures with no text, so they weren't read."
        )
    return f"{_some_pages(indices).capitalize()} {what} {'It' if one else 'They'} {NEEDS_OCR}"


def _lost_pages(pages: Sequence[_Page], blocks: Sequence[_PageBlock]) -> list[int]:
    """The pages that lost their text: nothing at all is drawn on them, yet a paragraph runs on
    across them, from the page of text before to the one after.

    A book never leaves a page blank in the middle of a paragraph, so such a page had text that
    can't be read: PDFium shows a content stream it can't decode as an empty page. The
    paragraph isn't joined across the gap either, so the block after it no longer carries on.
    A blank page anywhere else (before a chapter, after the index) is just blank: PDFium can't
    tell it from a damaged one.
    """
    lost: list[int] = []
    previous: _PageBlock | None = None
    for block in blocks:
        if (
            block.band is not None
            or block.role is not Role.BODY
            or block.sidenote
            or block.out_of_place
        ):
            continue  # read apart from the paragraph around it: it doesn't carry one on
        if previous is not None and block.page > previous.page + 1:
            between = range(previous.page + 1, block.page)
            if (
                all(pages[index].objects == 0 for index in between)
                and block.continues
                and carries_on([line.text for line in previous.lines],
                               [line.text for line in block.lines])
            ):  # fmt: skip
                lost.extend(between)
                block.continues = False
        previous = block
    return lost


def _sideways_pages(pages: Sequence[_Page]) -> list[int]:
    """The pages whose sideways text, which is left out, the warnings name: those where it's
    a real part of the page, at least SIDEWAYS_NOTE_SHARE of its letters (a table turned to
    fit). A few labels up a figure's side aren't, and nor is page furniture: words set
    sideways on two pages or more, such as a stamp up every page's margin that says where the
    PDF came from, which is no more the book's text than a running head is. Neither was ever
    read."""
    words = [_LETTER_RUN.findall(page.sideways_text.casefold()) for page in pages]
    on_pages = Counter(word for page_words in words for word in set(page_words))
    named: list[int] = []
    for page, page_words in zip(pages, words, strict=True):
        own = sum(len(word) for word in page_words if on_pages[word] == 1)
        if own and own >= SIDEWAYS_NOTE_SHARE * (sum(map(len, page_words)) + page.letters):
            named.append(page.index)
    return named


def _page_list(indices: Sequence[int]) -> str:
    """Pages (0-based indices) as people number them: "page 3", "pages 3 and 5", "pages 3,
    5\u20138 and 12"."""
    return _some_pages(indices, most=None)


def _some_pages(indices: Sequence[int], *, most: int | None = _FEW_PAGES) -> str:
    """Pages as :func:`_page_list` names them, but only the first ``most`` numbers or ranges,
    and how many pages come after them: "pages 3, 5\u20138 and 4 more"."""
    runs: list[list[int]] = []
    for number in sorted({index + 1 for index in indices}):
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    parts: list[tuple[str, int]] = []  # each number or range, and how many pages it is
    for run in runs:  # three or more in a row make a range
        if len(run) > 2:
            parts.append((f"{run[0]}\u2013{run[-1]}", len(run)))
        else:
            parts.extend((str(number), 1) for number in run)
    names = [name for name, _ in parts[:most]]
    more = sum(count for _, count in parts[len(names) :])
    if more:
        names.append(f"{more} more")
    if len(names) == 1:
        return f"page {names[0]}" if len(runs[0]) == 1 else f"pages {names[0]}"
    return f"pages {', '.join(names[:-1])} and {names[-1]}"


def _picture_pages(pages: Sequence[_Page]) -> tuple[list[int], list[int], list[int]]:
    """The pages (0-based indices) that are pictures with no text of their own, as a scanned
    page of text is: pictures cover more than half of each. First the pages with no text at
    all, then the pages whose only text is a stamp that other such pages have too (see
    :func:`_stamp`), then the pages whose text has a stamp's shape but is on no other page,
    found only when such lines are all the PDF's text (empty otherwise). Pages read by OCR
    are none of these: they're read."""
    stamps = {page.index: stamp for page in pages if (stamp := _stamp(page)) is not None}
    repeats = Counter(stamps.values())
    blank = [
        page.index
        for page in pages
        if page.picture_share > 0.5 and page.chars == 0 and not page.scanned
    ]
    stamped = [index for index, stamp in stamps.items() if repeats[stamp] > 1]
    # Last, the pages whose lines have a stamp's shape but are on no other page, when such
    # lines are all the text the PDF has: a scan of one page, say, or a picture book captioned
    # in small print, which can't be told apart. Their lines are read, and they don't make the
    # PDF a scan, but they're named, so a scan is never read as its stamp alone.
    only_stamps = all(page.index in stamps for page in pages if page.chars)
    lone = [index for index, stamp in stamps.items() if only_stamps and repeats[stamp] == 1]
    return blank, stamped, lone


def _stamp(page: _Page) -> str | None:
    """The page's text, if it could be a stamp on a scanned page, or None.

    HathiTrust and Google stamp each page picture of the scans they hand out with a little
    real text ("Generated on 2026-12-14 / Public Domain, Google-digitized"), so a scan isn't
    a PDF with no text. A stamp is a few short lines (pictures cover more than half the page,
    so there are fewer than 200 characters: see :func:`_read_page`), all in the top or the
    bottom fifth of the page, in small print: a picture book's lines, or a refrain that comes
    back page after page, are set bigger. Numbers in its dates, times and links are given as
    "#" (see :func:`_stamp_text`), so a stamp is the same on every page, but it has words as
    well: a page number, or a caption like "Fig. 3.", isn't a stamp. Only the same text on two
    or more picture pages counts as a stamp: a picture book's captions, or a plate's, differ
    from page to page, and are read. A page read by OCR has no stamp: its text is what the
    OCR model read.
    """
    if not page.chars or page.picture_share <= 0.5 or page.scanned:
        return None
    lines = [line for block in page.blocks for line in block.lines]
    edge = BAND_SHARE * page.height
    if len(lines) > STAMP_LINES or any(
        edge < line.baseline < page.height - edge or round(line.size, 1) > STAMP_SIZE
        for line in lines
    ):
        return None
    stamp = _stamp_text(line.text for line in lines)
    return stamp if len(re.findall(r"[^\W\d_]{2,}", stamp)) >= STAMP_WORDS else None


_WORD_EDGES = "\"'()[]{}.,;:!?\u2018\u2019\u201c\u201d"  # punctuation around a word


def _stamp_text(lines: Iterable[str]) -> str:
    """Lines as one string, to compare with other pages' stamps. A number joined to other
    characters, as in a date, a time or a link ("2026-12-14", "15:32", "uc1.b304"), is given
    as "#", since a stamp's time can change from page to page. A number that is a word of
    its own ("Plate 3.", "10 little kittens") is kept: it's a page's own text, and counts."""
    words = []
    for word in " ".join(lines).split():
        own = word.strip(_WORD_EDGES).isdecimal()
        words.append(word if own else re.sub(r"\d+", "#", word))
    return " ".join(words)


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
    # The space before it isn't in the PDF: PDFium made it up, for the gap after a much
    # bigger letter (see _free_drop_caps).
    space_made: bool = False


def _page_chars(
    textpage: Any,
    rotation: int = 0,
    width: float = 0.0,
    height: float = 0.0,
    *,
    private: list[str] | None = None,
    turned: list[str] | None = None,
) -> tuple[list[_Char], int]:
    """The page's characters in drawing order, and how many were set sideways (skipped).

    ``rotation`` is how far the page is turned to be read (clockwise, in degrees: its /Rotate,
    or 0, see :func:`_reading_turn`), and ``width`` and ``height`` its size as drawn, before
    it's turned. Characters are placed and judged as the page is read: PDFium gives each
    one's angle and box as drawn, so text drawn turned a quarter on a page shown turned back
    (a landscape page made the pdflscape way) is upright, and text drawn upright on that page
    is sideways.

    A glyph that stands for several characters stays one character with all of them, so a
    ligature never splits its word. PDFium hands such a glyph (ﬁ, ﬄ, or one its font maps to
    "fi" or "...") over as one character per code point, each with the whole glyph's box and
    origin: the "i" of "ﬁ" then seems to start back where the "f" did, an overlap of half an
    em or more, which would start a new segment, and a space ("f inite"). A character beyond
    U+FFFF (a math italic x, an emoji) comes over as the two halves of a UTF-16 surrogate
    pair, which are put back together. An accent drawn as a glyph of its own over a letter
    is put on the letter (see :func:`_combine_accents`).

    Private-use characters that mean nothing outside their font (an ornament, an icon, a
    symbol font's letter) are skipped too. If ``private`` is given, they're added to it, and
    if ``turned`` is, the sideways characters are, with a space before each that doesn't
    follow the last right away (after a space, a line break or upright text).
    """
    chars: list[_Char] = []
    sideways = 0
    shown = _shown(rotation, width, height)
    turn = math.radians(rotation)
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
    turned_end = -2  # PDFium's index of the last sideways character's last code unit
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
        # PDFium measures the angle clockwise, as /Rotate turns the page.
        if not _upright(float(pdfium_c.FPDFText_GetCharAngle(textpage, index)) + turn):
            sideways += 1
            if turned is not None:
                turned.append(text if index == turned_end + 1 else " " + text)
                turned_end = last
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
        x0, y0 = shown(left.value, bottom.value)
        x1, y1 = shown(right.value, top.value)
        pen_x0, baseline = shown(origin_x.value, origin_y.value)
        size = float(pdfium_c.FPDFText_GetFontSize(textpage, index))
        if pdfium_c.FPDFText_GetMatrix(textpage, index, matrix):
            size *= math.sqrt(abs(matrix.a * matrix.d - matrix.b * matrix.c)) or 1.0
        if size <= 0:
            size = max(1.0, abs(y1 - y0))
        # The "loose" box runs from the glyph's origin to where its width (from the font)
        # takes the pen. PDFium falls back to the ink box if the font has no ascent and
        # descent, so the pen then seems to stop where the ink does. Like the ink box, it's
        # given as the page is drawn, so it's turned the same way, or _gap would compare the
        # ink with pen positions on another axis: the pen ends at its far side as it's read.
        pen_x1 = None
        if pdfium_c.FPDFText_GetLooseCharBox(textpage, index, loose):
            pen_x1 = max(
                shown(float(loose.left), float(loose.bottom))[0],
                shown(float(loose.right), float(loose.top))[0],
            )
        char = _Char(
            text,
            min(x0, x1),
            max(x0, x1),
            baseline,
            size,
            space_before=space,
            pen_x0=pen_x0,
            pen_x1=pen_x1,
        )
        if space and chars and chars[-1].size >= DROP_CAP_RATIO * size:
            char.space_made = pdfium_c.FPDFText_IsGenerated(textpage, index - 1) == 1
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


def _upright(angle: float) -> bool:
    """Whether a character turned ``angle`` radians (clockwise) stands upright."""
    angle %= 2 * math.pi
    return not 0.05 < angle < 2 * math.pi - 0.05


def _reading_turn(textpage: Any, rotation: int) -> int:
    """How far to turn a page to read it (clockwise, in degrees), given its /Rotate.

    Pages are read as they're shown, turned by /Rotate, when that's how their text stands
    upright: a landscape page made the pdflscape way is turned a quarter and its text drawn
    turned back. But a page turned in a viewer and saved keeps its text drawn upright, as it
    was before, and only its /Rotate changed: its text stands upright as drawn, so it's read
    that way (0). Whichever way more of its characters stand upright wins, so only text that
    is sideways both ways, or set in more than one direction, is left out.
    """
    if not rotation:
        return 0
    turn = math.radians(rotation)
    blank = {0xA0, *_HYPHEN_CODES, *_SKIPPED_CODES}  # and everything up to a space
    as_drawn = as_shown = 0
    for index in range(textpage.count_chars()):
        code = int(pdfium_c.FPDFText_GetUnicode(textpage, index))
        if code <= 0x20 or code in blank:
            continue
        angle = float(pdfium_c.FPDFText_GetCharAngle(textpage, index))
        as_drawn += _upright(angle)
        as_shown += _upright(angle + turn)
    return 0 if as_drawn > as_shown else rotation


def _shown(
    rotation: int, width: float, height: float
) -> Callable[[float, float], tuple[float, float]]:
    """Where a point on a page as drawn ends up when the page is shown turned clockwise by
    ``rotation`` degrees. ``width`` and ``height`` are the page's before it's turned."""
    if rotation == 90:
        return lambda x, y: (y, width - x)
    if rotation == 180:
        return lambda x, y: (width - x, height - y)
    if rotation == 270:
        return lambda x, y: (height - y, x)
    return lambda x, y: (x, y)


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
    label: bool = False  # words in the margin read with the line they're on (see _margin)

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


def _place_drop_caps(segments: Sequence[_Segment]) -> list[_Segment]:
    """The page's segments with each drop cap joined to the first word of its paragraph (see
    :func:`_join_drop_caps`), also one that was merged into a line as it was drawn (see
    :func:`_free_drop_caps`). If one that was set free isn't joined after all, the page is
    read as if none had been."""
    freed, sure = _free_drop_caps(segments)
    if sure:
        joined = _join_drop_caps(freed, sure)
        merged = {id(segment.chars) for segment in freed if id(segment) in sure}
        if not any(id(segment.chars) in merged for segment in joined):
            return joined
    return _join_drop_caps(segments)


def _free_drop_caps(segments: Sequence[_Segment]) -> tuple[list[_Segment], set[int]]:
    """Take the drop caps that were merged into a line of their paragraph out of it.

    Characters drawn one after another are one segment when their baselines are within 0.45
    of the bigger one's size (see :func:`_segments`). A two-line drop cap of the usual size
    is that close to its first line's baseline, and stands on its last line's. So it's
    merged into the first line if it's drawn right before it ("O NE dollar", with "sixty
    cents" left as a paragraph of its own), and into a later one if it's drawn right before
    that ("NE dollar … And O sixty cents").

    Returns the segments, with each such cap as a segment of its own, and the ids of those
    caps. A raised initial, a label or a symbol with a raised number is merged with its line
    the same way, and rightly, so a cap is set free only when the page leaves no doubt. It's
    one capital (an opening quote may come before it), standing on the last of two lines or
    more set beside it, as tall as they are (see :func:`_is_as_tall_as`), and they read as
    its paragraph (see :func:`_starts_paragraph`). A cap merged into a later line may be a
    label or a raised initial on that line, so there one of these must hold too: the line is
    the middle of a sentence, as beside a narrow drop cap (see :func:`_cuts_a_sentence`), or
    the first word lacks its first letter (see :func:`_lacks_a_letter`) and the text goes on
    under the cap.

    A gap after the cap isn't a space, though it's as wide as one: the lines beside a cap
    stand a little clear of it. But when the gap was read as a space and the first word is a
    word without the cap, the space stays unless the two make a word that's known. It stays
    after "A" and "I" even then ("A" + "LONG"): the words can't tell. A space that's in the
    PDF always stays.

    Each look at the page is charged to a budget, as in :func:`_join_drop_caps`.
    """
    result: list[_Segment] = []
    sure: set[int] = set()
    looks = DROP_CAP_LOOKS * len(segments)
    vocabulary = functools.cache(lambda: _page_words(segments))
    for number, segment in enumerate(segments):
        result.append(segment)
        chars = segment.chars
        count = 2 if chars[0].text in _OPENING_QUOTES else 1
        if len(chars) < count + 2 or not chars[count - 1].text.isupper():
            continue
        if min(char.size for char in chars[:count]) < DROP_CAP_RATIO * chars[count].size:
            continue
        cap, line = _Segment(chars[:count]).finish(), _Segment(chars[count:]).finish()
        looks -= 2 * len(segments)
        if looks < 0:
            result.extend(segments[number + 1 :])
            break
        block = [line, *(s for s in segments if s is not segment and _is_beside(cap, s))]
        block.sort(key=lambda s: -s.baseline)
        if (
            not _is_beside(cap, line)
            or not _is_as_tall_as(cap, block)
            or not _tops_level(cap, block[0])
        ):
            continue
        mine = {id(segment), *(id(s) for s in block)}
        others = [s for s in segments if id(s) not in mine]
        drawn_first = block[0] is line
        if not _starts_paragraph(cap, block, others, vocabulary, drawn_first) or not (
            drawn_first
            or _cuts_a_sentence(cap, block, vocabulary)
            or (
                _lacks_a_letter(block[0].chars[:40])
                and _makes_word(cap, block[0].chars[:40], vocabulary)
                and _goes_on_under(cap, block, others)
            )
        ):
            continue
        first, letter = line.chars[0], cap.chars[-1]
        if drawn_first and (not first.space_before or first.space_made):
            word = next(_words(line.chars[:40]), "")
            space = (
                (first.space_before or _gap(letter, first))
                and first.text.isalpha()
                and _is_a_word(word)
                and (letter.text in "AI" or not _makes_word(cap, line.chars[:40], vocabulary))
            )
            line.chars[0] = dataclasses.replace(first, space_before=space)
        result[-1:] = [cap, line]
        sure.add(id(cap))
    return result, sure


def _join_drop_caps(segments: Sequence[_Segment], sure: Set[int] = frozenset()) -> list[_Segment]:
    """Join each drop cap to the first word of its paragraph.

    A drop cap is a large initial (one to three characters, at least DROP_CAP_RATIO times the
    size of the text beside it) whose top is level with the top of the paragraph's first
    line, while its baseline sits on a later line: the "O" of "ONE dollar", beside "NE dollar"
    and "sixty cents". Grouped by baseline it would start the wrong line ("O sixty cents"),
    so it becomes the first character of the first line. The lines beside a drop cap are
    indented to make room for it, so they're moved to start where it does: they aren't new
    paragraphs. They usually start within 1 em of it. A narrow cap in a box made for a wide
    one leaves them further on, as a big label in the margin leaves its item, and then
    they're taken only when the initial, read where it stands, would cut a sentence in two
    (see :func:`_cuts_a_sentence` and :func:`_is_a_paragraph`). ``sure`` has the ids of the
    initials already known to be drop caps (see :func:`_free_drop_caps`).

    A space comes after a drop cap if the PDF has one there, or if the first line starts a
    space further from it than the lines below it do: the cap is a word of its own ("I" +
    "WAS born" reads "I WAS born"). An initial raised on the first line's baseline is joined
    to it too, as it's drawn: it's set like any other letter on the line, so where the pen
    goes says whether a space follows it (see :func:`_gap`).

    When the page shows no space (the lines beside a drop cap all set the same way, a
    raised initial right against its line), the words decide (see :func:`_stands_alone`):
    "I" + "WAS" reads "I WAS", while "I" + "T was", "O" + "NE" and "A" + "LICE" join. A
    space the page shows is always kept.

    Only an initial at least DROP_CAP_RATIO times the size of the page's smallest text can
    be a drop cap, and only the lines whose baselines are within its height are looked at,
    so a page of short cells (a table, a crafted file) costs no more than reading it. The
    search stops on a page once it has looked at DROP_CAP_LOOKS lines for each segment on
    it: the initials not looked at yet are read where they are, as without this step.
    """
    pool = [segment for segment in segments if len(segment.chars) > 1]
    if not pool:
        return list(segments)
    smallest = min(segment.size for segment in pool)
    caps = [
        segment for segment in segments
        if len(text := "".join(char.text for char in segment.chars)) <= 3
        and any(character.isalpha() for character in text)
        and segment.size >= DROP_CAP_RATIO * smallest
    ]  # fmt: skip
    if not caps:
        return list(segments)
    largest = max(cap.size for cap in caps)
    pool = sorted(
        (segment for segment in pool if DROP_CAP_RATIO * segment.size <= largest),
        key=lambda segment: segment.baseline,
    )
    baselines = [segment.baseline for segment in pool]
    now: dict[int, _Segment | None] = {}  # what a segment has become (None: joined to a line)
    joined_ids: set[int] = set()
    looks = DROP_CAP_LOOKS * len(segments)
    vocabulary = functools.cache(lambda: _page_words(segments))
    for cap in caps:
        if id(cap) in joined_ids or id(cap) in now:
            continue
        low = bisect.bisect_left(baselines, cap.baseline - cap.size)
        high = bisect.bisect_right(baselines, cap.baseline + cap.size)
        looks -= high - low
        if looks < 0:
            break
        beside: list[tuple[_Segment, _Segment]] = []  # (as it came, as it is now)
        clear: list[tuple[_Segment, _Segment]] = []  # the same, starting more than 1 em on
        for original in pool[low:high]:
            segment = now.get(id(original), original)
            if segment is not None and segment is not cap and _is_beside(cap, segment):
                near = segment.x0 <= cap.x1 + segment.size
                (beside if near else clear).append((original, segment))
        if clear:
            # A narrow drop cap in a box made for a wide one, or a big label in the margin.
            lines = [*beside, *clear]
            block = sorted((segment for _, segment in lines), key=lambda line: -line.baseline)
            if id(cap) in sure:
                beside = lines
            elif _cuts_a_sentence(cap, block, vocabulary):
                looks -= len(segments)
                mine = {id(cap), *(id(original) for original, _ in lines)}
                if _is_a_paragraph(cap, block, (s for s in segments if id(s) not in mine)):
                    beside = lines
        if not beside:
            continue
        first_original, first = max(beside, key=lambda pair: pair[1].baseline)
        raised = abs(cap.baseline - first.baseline) <= 0.2 * first.size
        if not (raised or _tops_level(cap, first)):
            continue
        below = [pair for pair in beside if pair[1].baseline < first.baseline]
        initial, chars = list(cap.chars), list(first.chars)
        if not raised:
            # The initial moves onto the first line, and ends where the line's text starts,
            # so no space comes between them unless the PDF has one, or the first line
            # starts a space (0.2 to 0.75 em) further from it than the lines below.
            initial = [
                _Char(char.text, char.x0, char.x1, first.baseline, char.size, char.space_before)
                for char in cap.chars
            ]
            initial[-1].x1 = max(initial[-1].x1, first.chars[0].x0)
            further = first.x0 - min((s.x0 for _, s in below), default=first.x0)
            if 0.2 * first.size <= further <= 0.75 * first.size:
                chars[0] = dataclasses.replace(chars[0], space_before=True)
        if not chars[0].space_before and _stands_alone(cap.chars, chars, vocabulary):
            chars[0] = dataclasses.replace(chars[0], space_before=True)
        joined_ids.update((id(cap), id(first_original)))
        now[id(cap)] = None
        now[id(first_original)] = _Segment([*initial, *chars]).finish()
        for original, segment in below:
            now[id(original)] = dataclasses.replace(segment, x0=min(segment.x0, cap.x0))
    result = [now.get(id(segment), segment) for segment in segments]
    return [segment for segment in result if segment is not None]


def _is_beside(cap: _Segment, line: _Segment) -> bool:
    """Whether a line starts beside a big initial, within its height."""
    box = max(cap.x1, cap.x0 + cap.size)  # the room a cap's box takes, at most
    return (
        DROP_CAP_RATIO * line.size <= cap.size
        and cap.x1 - 0.5 * line.size <= line.x0 <= box + line.size
        and line.x0 > 0.5 * (cap.x0 + cap.x1)  # a line can't start in the cap
        and cap.baseline - 0.5 * line.size <= line.baseline < cap.baseline + cap.size
    )


def _tops_level(cap: _Segment, first: _Segment) -> bool:
    """Whether a big initial's top is level with the top of a line."""
    apart = (cap.baseline + 0.7 * cap.size) - (first.baseline + 0.7 * first.size)
    return abs(apart) <= max(first.size, 0.15 * cap.size)


def _is_as_tall_as(cap: _Segment, block: Sequence[_Segment]) -> bool:
    """Whether a big initial stands on the last of the lines beside it (``block``, top to
    bottom), two or more, evenly spaced and lined up (the first may start a space further
    on), and is as tall as they are."""
    top, last = block[0], block[-1]
    size = last.size
    steps = [a.baseline - b.baseline for a, b in itertools.pairwise(block)]
    if not steps or min(steps) < 0.5 * size or max(steps) > 1.25 * min(steps):
        return False
    edge = min(line.x0 for line in block[1:])
    return (
        max(line.x0 for line in block[1:]) - edge <= 0.2 * size
        and -0.2 * size <= top.x0 - edge <= 0.75 * size
        and max(line.size for line in block) <= 1.05 * size  # not a heading over a label's item
        and abs(cap.baseline - last.baseline) <= 0.5 * size
        and 0.7 * cap.size >= DROP_CAP_REACH * (top.baseline + 0.7 * top.size - cap.baseline)
    )


def _makes_word(cap: _Segment, start: Sequence[_Char], vocabulary: Callable[[], Set[str]]) -> bool:
    """Whether a big initial and the first word of a line make a word that's known."""
    joined = (cap.chars[-1].text + next(_words(start), "")).lower()
    return joined in _common_words() or joined in vocabulary()


def _is_a_word(word: str) -> bool:
    """Whether letters are a word on their own: on the common-word list, and with a vowel (the
    list has parts of words too: "ll", "nd")."""
    return word.lower() in _common_words() and any(letter in "aeiouy" for letter in word.lower())


def _lacks_a_letter(start: Sequence[_Char]) -> bool:
    """Whether a line's first word shows that a drop cap comes before it: it isn't a word
    without it ("n the year"), or it's in capitals before lowercase ("NE dollar")."""
    word = next(_words(start), "")
    return not _is_a_word(word) or (word.isupper() and any(char.text.islower() for char in start))


def _goes_on_under(
    cap: _Segment, block: Sequence[_Segment], others: Iterable[_Segment], known: bool = False
) -> bool:
    """Whether the text beside a big initial (``block``, top to bottom) goes on under it: the
    last line beside it doesn't end a sentence, or an item of a list with a semicolon, and
    the next one starts where the initial does, a line lower. It starts in lowercase, unless
    the initial is ``known`` to make a word with the first one. The lines are as long as the
    text goes. An item's text never goes back under its label like that."""
    last = block[-1]
    size = last.size
    step = (block[0].baseline - last.baseline) / (len(block) - 1)
    end = "".join(char.text for char in last.chars[-4:])
    if end.endswith(";") or _SENTENCE_END.search(end):
        return False
    return any(
        abs(under.x0 - cap.x0) <= 0.5 * size
        and 0.5 * step <= last.baseline - under.baseline <= 1.25 * step
        and abs(under.size - size) <= 0.05 * size
        and (known or under.chars[0].text[0].islower())
        and _fills_lines([*block, under], size)
        for under in others
    )


def _starts_paragraph(
    cap: _Segment,
    block: Sequence[_Segment],
    others: Sequence[_Segment],
    vocabulary: Callable[[], Set[str]],
    drawn_first: bool,
) -> bool:
    """Whether the lines beside a big initial (``block``, top to bottom) are a paragraph that
    it's the drop cap of, and not an item of a list that it labels.

    The first word is all in lowercase or all in capitals, and isn't an article or another
    "I" (or the line starts with an apostrophe: "I" + "'VE"). And one of these holds:

    - The text goes on under the initial (see :func:`_goes_on_under`). If the initial was
      ``drawn_first``, right before the first line, and makes a known word with the first
      one, the line under it may start with a capital.
    - The paragraph may end beside the initial. Then the lines must read as a paragraph's
      (see :func:`_is_a_paragraph`), the initial must make a word with the first one, or be a
      word before it ("I" + "WAS"), and the first word must show that it comes after a drop
      cap (see :func:`_lacks_a_letter`).
    """
    start = block[0].chars[:40]  # no first word is longer: a crafted line costs no more to read
    word = next(_words(start), "") if start[0].text.isalpha() else ""
    if word:
        if not (word.islower() or word.isupper()) or word.lower() in ("a", "an", "the", "i"):
            return False
    elif start[0].text not in "'\u2019":
        return False
    known = bool(word) and _makes_word(cap, start, vocabulary)
    return _goes_on_under(cap, block, others, known and drawn_first) or (
        bool(word)
        and _lacks_a_letter(start)
        and (known or _stands_alone(cap.chars, start, vocabulary))
        and _is_a_paragraph(cap, block, others)
    )


def _cuts_a_sentence(
    cap: _Segment, block: Sequence[_Segment], vocabulary: Callable[[], Set[str]]
) -> bool:
    """Whether a big initial, read where it stands, comes in the middle of its own sentence.

    ``block`` is the lines beside it, top to bottom, starting more than 1 em from it. A
    narrow drop cap ("I") in a box made for a wide one is set like that, and so is a big
    label raised on its item's line, under a line set where the item is. Where the lines
    stand can't tell the two apart, but the line the initial stands on can. A label's line
    starts its item, so the label is read right there. A drop cap's line is the middle of a
    sentence that the cap starts, so there it's read wrong: "WAS born in the year 1632, …
    of a good I family". All of this must hold:

    - The initial is one capital, with nothing after it (an opening quote may come before
      it). It stands on the last of two lines or more, evenly spaced and lined up (the
      first may start a space further on), and it's as tall as they are.
    - It goes with the first word, which is all in lowercase or all in capitals and isn't an
      article or another "I": the two make a word ("I" + "T was", "J" + "ust"), or they're
      two words ("I" + "WAS born": see :func:`_stands_alone`).
    - A sentence runs on into its line: that line starts in lowercase, and the one above it
      doesn't end a sentence, or an item of a list with a semicolon.
    """
    letter = "".join(char.text for char in cap.chars).lstrip(_OPENING_QUOTES)
    if len(letter) != 1 or not letter.isupper():
        return False
    if not _is_as_tall_as(cap, block):
        return False
    last = block[-1]
    start = block[0].chars[:40]  # no first word is longer: a crafted line costs no more to read
    word = next(_words(start), "")
    if (
        not start[0].text.isalpha()
        or not (word.islower() or word.isupper())
        or word.lower() in ("a", "an", "the", "i")
    ):
        return False
    if not _makes_word(cap, start, vocabulary) and not _stands_alone(cap.chars, start, vocabulary):
        return False
    above = "".join(char.text for char in block[-2].chars[-4:]).rstrip("\u2014\u2013-")
    ended = above.endswith(";") or _SENTENCE_END.search(above) is not None
    return last.chars[0].text[0].islower() and not ended


def _is_a_paragraph(cap: _Segment, block: Sequence[_Segment], others: Iterable[_Segment]) -> bool:
    """Whether the lines beside a narrow initial are a paragraph of their own, not a labelled
    item with a line above it.

    ``block`` is the lines, top to bottom, and ``others`` everything else on the page. All of
    this must hold:

    - No other initial of about its size stands in its column (joined to its line or not),
      and nothing else stands before its lines. Those are a list's labels.
    - No other line of about their size starts where they do. Those are a list's items, or a
      paragraph that carries on above or below, beside a label in the margin.
    - They run on as a paragraph does, down to a line that ends a sentence or to the line
      under the initial: each is as long as the text goes, so the next one's first word
      wouldn't have fitted on it. A heading, a line leading in to a list, or an item ends
      short.
    """
    top, last = block[0], block[-1]
    size = last.size
    step = (top.baseline - last.baseline) / (len(block) - 1)
    edge = min(line.x0 for line in block[1:])
    right = max(line.x1 for line in block)
    under: _Segment | None = None
    for other in others:
        if cap.x0 - cap.size <= other.x0 < edge:
            title = len(other.chars) > 3 and other.size >= DROP_CAP_RATIO * size
            if not title and abs(other.chars[0].size - cap.size) <= 0.25 * cap.size:
                return False
            if other.x1 <= edge and (
                last.baseline - 0.5 * size <= other.baseline <= top.baseline + 0.5 * size
            ):
                return False
        if abs(other.size - size) > 0.25 * size:
            continue
        if abs(other.x0 - edge) <= 0.2 * size:
            return False
        if other.x0 < edge and other.x1 > cap.x0:
            right = max(right, other.x1)
            if 0 < last.baseline - other.baseline <= 1.25 * step:
                under = other
    lines = list(block)
    if _SENTENCE_END.search("".join(char.text for char in last.chars[-4:])) is None:
        if under is None:
            return False
        lines.append(under)
    return _fills_lines(lines, size, right)


def _fills_lines(lines: Sequence[_Segment], size: float, right: float = 0.0) -> bool:
    """Whether each line is as long as the text goes (to ``right``, or to the end of the
    longest of them), so the next one's first word wouldn't have fitted on it."""
    right = max(right, *(line.x1 for line in lines))
    return all(
        a.x1 + 0.5 * size + _word_width(b.chars[:40]) >= right for a, b in itertools.pairwise(lines)
    )


@functools.cache
def _common_words() -> frozenset[str]:
    return common_words()


def _stands_alone(
    initial: Sequence[_Char], line: Sequence[_Char], vocabulary: Callable[[], Set[str]]
) -> bool:
    """Whether a big initial the page sets right against its line is a word of its own.

    Only a single letter that's a word ("I", "A") can be. It stands alone when the line's
    first word is a word too, and the two joined aren't one: "I" + "WAS" reads "I WAS", and
    "A" + "MAN" reads "A MAN". It starts the word when the two joined are a word ("I" + "T",
    "A" + "LONG", "O" + "NE") or when the rest alone isn't one ("A" + "LICE"). A word is one
    in :func:`tomecast.names.common_words`; the joined form also counts as one when it's
    on the page, in any case, so a name like "ADAM" ("A" + "DAM") that the page names again
    is joined. If in doubt, the letters are joined, as the page draws them: no letter is
    lost either way.
    """
    letters = "".join(char.text for char in initial if char.text.isalpha()).lower()
    if len(letters) != 1 or not line or not line[0].text.isalpha():
        return False
    rest = next(_words(line), "").lower()
    common = _common_words()
    return (
        letters in common
        and rest in common
        and letters + rest not in common
        and letters + rest not in vocabulary()
    )


def _words(chars: Sequence[_Char]) -> Iterator[str]:
    """The words in a run of characters: letters, split where a space or a gap (see
    :func:`_gap`) or anything but a letter comes."""
    word = ""
    for index, char in enumerate(chars):
        if not char.text.isalpha() or (
            index and (char.space_before or _gap(chars[index - 1], char))
        ):
            if word:
                yield word
            word = ""
        if char.text.isalpha():
            word += char.text
    if word:
        yield word


def _page_words(segments: Sequence[_Segment]) -> frozenset[str]:
    """Every word on a page, in lowercase."""
    return frozenset(word.lower() for segment in segments for word in _words(segment.chars))


@dataclass(slots=True)
class _Line:
    text: str
    x0: float  # where the line's text starts and ends, not counting a label in the margin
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
    text = [segment for segment in segments if not segment.label] or segments
    return _Line(
        text=_line_text(segments, size, baseline),
        x0=min(s.x0 for s in text),
        x1=max(s.x1 for s in text),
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
    "02", four digits or more). A raised 2 or 3 after a unit of length is a power too,
    mostly whatever follows ("12 cm² in all", see :func:`_is_unit_power`). After a
    formula ("10", "x", "2x", "AB", "πr", "cos", "(a + b)") with words, punctuation or a
    spaced number next ("10⁶ square inches", "x² then", "1885¹ 30 years"), only the page can
    tell: the run is left for :func:`_settle_raised`.
    Anywhere else, it's a footnote marker ("Paris¹ 30 years").
    """
    if not _MARKER_TEXT.match(run):
        return run
    if run in ("2", "3") and _is_unit_power(before, after):
        return f"^{run}"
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


def _is_unit_power(before: str, after: str = "") -> bool:
    """Whether ``before`` (a line's text up to a raised 2 or 3) ends in a unit of length, so
    the 2 or 3 squares or cubes it (see :data:`_LENGTH_UNITS`). ``after`` is the next
    character, as :func:`_raised` has it:

    - a unit in lowercase that is never a word ("cm", "(cm", "µm", "m"), whatever comes before
      it, so "per km", "in m" and "kg m" too;
    - any unit after a number, in any case ("40 in", "3½ m", "~40 m", "1/2 IN", "30 Ft"), or
      stuck to it ("12cm", "a 12-in", "(3½m"), maybe by an en dash, or after "sq", "cu" or
      "per" ("40 sq in");
    - a compound unit ending in one, or in seconds ("g/cm", "9.8 m/s", "kg·m");
    - with a full stop ("3 m.", "ft."), only when the sentence goes on after the power: a
      lowercase word or punctuation next. "300 ft.² It was" ends a sentence and its marker.

    Not "in" after anything else ("believed in¹ the"), or before a capital ("in 1905 in¹
    London"); not "m" after money, where it means millions ("£2m¹", "$5 m¹"); not a capital
    "M", which is millions, mega or a name, never metres ("3M¹", "5 M¹"); and not a word
    before "/" ("author/s¹"). A number raised after those is still read by :func:`_raised`'s
    other rules."""
    words = before.split()
    if not words:
        return False
    last = words[-1].lstrip("([{")
    word = last.removesuffix(".")
    if word != last and not (after.islower() or after in _GOES_ON):
        return False
    compound = _COMPOUND_UNIT.search(word)
    if compound is not None:
        return compound.group(1).lower() in _PER_UNITS
    glued = _GLUED_UNIT.search(word)
    if glued is not None:
        unit = glued.group(1).lower()
        return (
            unit in _LENGTH_UNITS
            and glued.group(1) != "M"
            and not (unit == "m" and _is_money(word))
        )
    unit = word.lower()
    if unit not in _LENGTH_UNITS or word == "M":
        return False
    previous = _MAYBE_AT_END.sub("", words[-2]) if len(words) > 1 else ""
    if unit == "m" and _is_money(previous):
        return False
    if word in _UNIT_ABBREVIATIONS:
        return True  # "cm", "µm", "m", but not "Ft", "Km" or "MM", which may be names
    if unit == "in" and after.isupper():
        return False  # "in 1905 in¹ London": the word "in", a marker and a name
    return (
        _ENDS_IN_NUMBER.search(previous) is not None
        or previous.lower().removesuffix(".") in _BEFORE_A_UNIT
    )


def _is_money(word: str) -> bool:
    """Whether a word holds a currency sign ("£2m", "$5"): an "m" after it means millions."""
    return any(unicodedata.category(character) == "Sc" for character in word)


def _powers_over_line_ends(page: _Page) -> None:
    """Make a raised 2 or 3 a unit's power when a line breaks in it (see
    :func:`_is_unit_power`). The line may break between a number and its unit ("about
    12⏎in² across"): on its own line the unit had no number before it, so the run was left a
    marker or for :func:`_settle_raised`, which would take it for a note's marker and lose the
    power. Or it may break right after the power, where the next line shows whether the
    sentence goes on ("3 m.²⏎more") or ended with a footnote marker ("300 ft.²⏎It was")."""
    for block in page.blocks:
        for above, line in itertools.pairwise(block.lines):
            _power_over_line_end(above, line)


def _powers_over_block_ends(blocks: Sequence[_PageBlock]) -> None:
    """The same as :func:`_powers_over_line_ends`, where a page, a column or a block of its own
    breaks the paragraph there: "about 14" ends one block and "in² of paper" starts the next.
    Blocks read apart from the text (headers, footers, notes, sidenotes, captions, tables) are
    passed over, as cleanup passes over them when it joins the paragraph. Only for a block that
    starts in lowercase, the page after at most, and not after a number alone in its block,
    which may be a page number. A power at a block's end ("3 m.²", then "more") also needs the
    next block to carry the paragraph on, as a marker often ends one."""
    previous: _PageBlock | None = None
    for block in blocks:
        if block.role is Role.HEADING:
            previous = None
        if (
            block.band is not None
            or block.role is not Role.BODY
            or block.sidenote
            or block.out_of_place
        ):
            continue
        if (
            previous is not None
            and block.page <= previous.page + 1
            and block.lines[0].text[:1].islower()
            and len(previous.text.split()) > 1
        ):
            _power_over_line_end(previous.lines[-1], block.lines[0], ends=block.continues)
        previous = block


def _power_over_line_end(above: _Line, line: _Line, *, ends: bool = True) -> None:
    """Settle a unit's power broken between two lines, ``line`` read right after ``above``
    (see :func:`_powers_over_line_ends`). ``ends`` is whether to look at a power at the end of
    ``above`` too."""
    above_words = above.text.split()
    if not above_words or not line.text:
        return
    match = _RAISED_AT_START.match(line.text)
    if match is not None:
        number = above_words[-1]
        joined = (  # "12-⏎in²" is one word, "12⏎in²" two
            f"{number}{match.group(1)}"
            if number[-1] in "-\u2010\u2011\u2013"
            else f"{number} {match.group(1)}"
        )
        if _is_unit_power(joined, line.text[match.end() :].lstrip()[:1]):
            run = match.group(2) or match.group(3)
            line.text = f"{match.group(1)}^{run}{line.text[match.end() :]}"
    end = _RAISED_AT_END.search(above.text) if ends else None
    if end is not None and _is_unit_power(above.text[: end.start()], line.text[:1]):
        run = end.group(1) or end.group(2)
        above.text = f"{above.text[: end.start()]}^{run}"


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
    furniture: bool = False  # known to be a page header or footer, however few there are
    running: bool = False  # a running head or page number, whatever its size (see _running_heads)
    document_index: bool = False  # a layout model marked it as a contents list or index
    section: bool = False  # a bare numeral that numbers a section (see _number_sections)
    centred: bool = False  # a short centred title over flush text (see _unit_blocks)
    sidenote: bool = False  # a note from the margin, read after its paragraph (see _margin)
    scanned: bool = False  # a line read by OCR (``ScannedPages``), see Block.scanned
    out_of_place: bool = False  # lines a caption's block held past it (see _join_captions)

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
    objects: int = 0  # everything drawn on it: text, pictures, lines and shapes
    rotation: int = 0  # it's read turned this many degrees clockwise (see _reading_turn)
    letters: int = 0  # the letters read
    sideways_text: str = ""  # the text set sideways, left out, with its words apart
    scanned: bool = False  # read by OCR (``ScannedPages``), not from a text layer
    # Lines of a paragraph that are a table's cells, read with their paragraph once the
    # page's blocks have their roles (see _read_lined).
    lined: _Lined = field(default_factory=dict)
    read: list[_Char] = field(default_factory=list)  # its characters, for the AI pass
    # Its lines straight across, top to bottom, before the columns are told apart.
    lines: list[_Line] = field(default_factory=list)

    def shown(self, x: float, y: float) -> tuple[float, float]:
        """Where a point on the page as drawn is on the page as it's read (see :func:`_shown`)."""
        across = self.rotation in (90, 270)
        drawn = (self.height, self.width) if across else (self.width, self.height)
        return _shown(self.rotation, *drawn)(x, y)


@dataclass(frozen=True, slots=True)
class _Rule:
    """A thin horizontal line drawn on a page, like the short rule over its footnotes."""

    x0: float
    x1: float
    y: float


def _read_page(page: Any, index: int, scanned: ScannedPages | None = None) -> _Page:
    width, height = (float(value) for value in page.get_size())  # as shown: turned
    rotation = int(page.get_rotation()) % 360
    drawn = (height, width) if rotation in (90, 270) else (width, height)
    ocr = scanned.page_blocks(index, width, height) if scanned is not None else None
    if ocr is not None:  # read by OCR, from the page as it's shown
        for block in ocr:  # never left out as a caption or a table (see Block.scanned)
            block.scanned = True
        return _Page(
            index=index,
            width=width,
            height=height,
            blocks=ocr,
            chars=sum(len(line.text) for block in ocr for line in block.lines),
            sideways=0,
            # Pictures' bounds are given as the page is drawn, before it's turned.
            picture_share=_picture_share(page, *drawn),
            sizes=Counter(),
            labelled=True,
            objects=int(pdfium_c.FPDFPage_CountObjects(page)),
            rotation=rotation,
            letters=sum(c.isalpha() for block in ocr for line in block.lines for c in line.text),
            scanned=True,
        )
    textpage = page.get_textpage()
    private: list[str] = []
    turned: list[str] = []
    try:
        rotation = _reading_turn(textpage, rotation)
        if not rotation:  # read as drawn
            width, height = drawn
        chars, sideways = _page_chars(textpage, rotation, *drawn, private=private, turned=turned)
    finally:
        textpage.close()
    sizes: Counter[float] = Counter(round(char.size, 1) for char in chars)
    lined: _Lined = {}
    segments = _place_drop_caps(_segments(chars))
    lines = _group_lines(segments)
    blocks = _page_blocks(segments, lines, index, width, height, lined)
    readable = sum(len(char.text) for char in chars)
    return _Page(
        index=index,
        width=width,
        height=height,
        blocks=blocks,
        chars=len(chars),
        sideways=sideways,
        rules=_rules(page, _shown(rotation, *drawn)) if chars else (),
        # Pictures' bounds are given as the page is drawn, before it's turned.
        picture_share=_picture_share(page, *drawn) if len(chars) < 200 else 0.0,
        sizes=sizes,
        mostly_private=len(private) >= _PRIVATE_NOTE_MIN and len(private) > readable,
        objects=int(pdfium_c.FPDFPage_CountObjects(page)),
        rotation=rotation,
        letters=sum(letter.isalpha() for char in chars for letter in char.text),
        sideways_text="".join(turned),
        lined=lined,
        read=chars,
        lines=lines,
    )


# The characters on a page (by id) that aren't the page's text to the rules, each with the
# rules' block it's in: a caption, a table or a footnote (its ``role``), or a header, a footer
# or a line number (its ``band``, with ``furniture`` if cleanup leaves it out).
type LeftOut = Mapping[int, _PageBlock]


def _use_layout(
    document: Any,
    path: Path,
    pages: list[_Page],
    body: float,
    layout: PageLayout,
    cancelled: IsCancelled | None,
) -> None:
    """Lay the pages out again with the AI pass (``layout``), but the pages read by OCR and
    those it leaves to the rules. A page read turned (a pdflscape landscape page) is the
    rules' too: the pass gives its boxes as the page is drawn, and the rules' characters are
    turned with it. The pass sees a page at a time, so it takes a big running head for a
    heading: one found in the whole document (see :func:`_running_heads`) stays one."""
    left_out = _left_out(document, pages, body)
    for page in pages:
        if page.scanned or page.rotation or not page.read:
            continue
        if cancelled is not None and cancelled():
            raise Cancelled
        try:
            drawn = document[page.index]
        except pdfium.PdfiumError as error:
            raise InvalidEbookError(
                f"page {page.index + 1} of {path.name} can't be read"
            ) from error
        try:
            blocks = layout.page_blocks(
                drawn, page.index, page.read, page.width, page.height, left_out[page.index]
            )
        finally:
            drawn.close()
        if blocks is not None:
            for block in blocks:
                chars = [char for ln in block.lines for seg in ln.segments for char in seg.chars]
                heads = [left_out[page.index].get(id(char)) for char in chars]
                head = heads[0] if heads else None
                if head is not None and head.running and all(other is head for other in heads):
                    block.band, block.role, block.running = head.band, Role.BODY, True
            page.blocks, page.labelled, page.rules, page.lined = blocks, True, (), {}


def _left_out(document: Any, pages: Sequence[_Page], body: float) -> Sequence[LeftOut]:
    """What the rules take for captions, tables, footnotes, headers, footers and line numbers
    on each page: the text cleanup leaves out by default, or may. In a box the AI pass's model
    calls a caption, a table or a footnote, only this text is one. The model labels boxes on a
    picture of the page, and now and then it calls a paragraph, a heading or a list of
    equations one, which was then left out without a word. Nor is a page number or a note in
    such a box read as text, since the rules don't.

    The rules give a block its role from the whole document (the text's size, a note carried
    over from the page before, a running head that repeats, a numeral that counts sections),
    so it's done here, on copies, before the pass reads a page. A table's cell that's a line
    of a paragraph (``_Page.lined``) isn't the table's."""
    copies = _copies(pages)
    blocks, _, _ = _numbered(document, copies, body, frozenset())
    for _, number in find_furniture([RawChapter("", tuple(_block(block) for block in blocks))]):
        blocks[number].furniture = True
    result: list[dict[int, _PageBlock]] = [{} for _ in pages]
    for block in blocks:
        if block.role is Role.BODY and not block.furniture and is_caption(block.text):
            block.role = Role.CAPTION  # to cleanup
        if block.band is None and block.role not in (Role.CAPTION, Role.TABLE, Role.FOOTNOTE):
            continue
        lined = copies[block.page].lined
        for line in block.lines:
            for segment in line.segments:
                if id(segment) not in lined:
                    result[block.page].update((id(char), block) for char in segment.chars)
    return result


def _copies(pages: Sequence[_Page]) -> list[_Page]:
    """The pages with blocks and lines of their own, for giving the blocks their roles, which
    changes them, more than once."""
    return [
        replace(
            page,
            blocks=[
                replace(block, lines=[replace(line) for line in block.lines])
                for block in page.blocks
            ],
        )
        for page in pages
    ]


def _rules(page: Any, shown: Callable[[float, float], tuple[float, float]]) -> tuple[_Rule, ...]:
    """The page's rules: paths (lines or filled boxes) at most 2 points tall and 10 wide.

    PDFium gives a path's bounds as the page is drawn, so they're turned with ``shown`` (see
    :func:`_shown`) the way the page's characters are: on a page read turned, a rule is
    across the page as it's read.
    """
    rules: list[_Rule] = []
    for path in page.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_PATH,), max_depth=3):
        try:
            corners = [float(value) for value in path.get_bounds()]
        except pdfium.PdfiumError:
            continue  # a path with no extent
        (x0, y0), (x1, y1) = shown(*corners[:2]), shown(*corners[2:])
        left, right = min(x0, x1), max(x0, x1)
        bottom, top = min(y0, y1), max(y0, y1)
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
    segments: list[_Segment],
    page_lines: list[_Line],
    page: int,
    width: float,
    height: float,
    lined: _Lined,
    running: Set[Band] = frozenset(),
) -> list[_PageBlock]:
    """Turn a page's segments (and its lines straight across) into blocks in reading order:
    header, columns (with the sidenotes after the paragraphs they're beside), line numbers,
    footer. A table's cells that are lines of a paragraph go in ``lined``, and stay in their
    table here (see :func:`_read_lined`). The first and the last line are the header and the
    footer if ``running`` says so, whatever :func:`_bands` makes of them."""
    if not segments:
        return []
    band_size = statistics.median(line.size for line in page_lines)
    top, bottom = _bands(page_lines, band_size, height)
    top = page_lines[0] if Band.TOP in running else top
    bottom = page_lines[-1] if Band.BOTTOM in running else bottom
    banded = {id(s) for line in (top, bottom) if line is not None for s in line.segments}
    margin, rest = _margin([segment for segment in segments if id(segment) not in banded])

    # Tables across the page are found before the columns, so that a table's own columns
    # aren't taken for columns of text. Tables inside a column are found with the column. A
    # paragraph's line that's one of a table's cells stays in the table until the page's
    # blocks have their roles, then moves into its paragraph (see _read_lined).
    table_rows = _table_rows(_group_lines(rest), lined)
    tabled = {id(s) for row in table_rows for s in row}
    rest = [segment for segment in rest if id(segment) not in tabled]

    blocks: list[_PageBlock] = []
    if top is not None:
        after = page_lines[1] if len(page_lines) > 1 else None
        section = _is_section_number(top, after, bottom, band_size)
        blocks.append(_PageBlock([top], page, 0, Band.TOP, section=section))
    units = _reading_units(rest)
    table_unit = _table_unit(units, table_rows)
    for number, unit in enumerate(units, start=1):
        if number == table_unit:
            blocks.append(_table_block(table_rows, page, 0))
        blocks.extend(_column_blocks(unit, page, number, lined))
    if table_rows and table_unit > len(units):
        blocks.append(_table_block(table_rows, page, 0))
    numbers, notes = _margin_blocks(margin, page, len(units) + 1)
    blocks = _place_sidenotes([*blocks, *numbers], notes)
    if bottom is not None:
        blocks.append(_PageBlock([bottom], page, len(units) + 2, Band.BOTTOM))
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
        short = _is_short(line, right - left) or len(lines) < 4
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


def _is_short(line: _Line, width: float) -> bool:
    """Whether a line is short next to the page's text (``width`` wide), as a header is.

    Its width is judged from its segments: a running header often spans the page in pieces,
    the page number at one margin and the title in the middle or at the other margin ("12 ...
    THE GIFT OF THE MAGI"). A gap that wide between two pieces never comes in a line of
    running text, so such a line is as short as its pieces.
    """
    if line.x1 - line.x0 <= 0.6 * width:
        return True
    return any(
        later.x0 - earlier.x1 >= BAND_PIECE_GAP_EMS * line.size
        for earlier, later in itertools.pairwise(line.segments)
    )


def _is_section_number(line: _Line, after: _Line | None, footer: _Line | None, size: float) -> bool:
    """Whether the header ``line``, a bare roman numeral at the top of a page ("II", "II."), may
    number a section rather than the page: the page already has its number in the footer,
    and the numeral is well formed ("IV", not "IIII" or "DID"), in body type (``size``, or
    larger) and with new text after it, not a sentence running on. Whether it does depends on
    the numerals around it (see :func:`_number_sections`)."""
    return (
        footer is not None
        and is_page_number(footer.text)
        and _SECTION_NUMBER.fullmatch(line.text) is not None
        and line.size >= 0.9 * size
        and after is not None
        and after is not footer
        and not _first_letter_is_lowercase(after.text)
    )


# --- Running heads ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _HeadNumber:
    """A number at one end of a line that may be the page's number: the line's other words
    (none, if it's only a number), and what's left when the page's index is taken from it,
    which is the same on every page if it counts the pages."""

    words: str
    offset: int
    first: bool  # it opens the line ("12 THE GIFT"), or ends it ("THE GIFT 13")
    apart: bool  # it's set apart from the words, not a word space from them


@dataclass(frozen=True, slots=True)
class _EdgeLine:
    """The first or the last line of a page, clear of the text: a running head, if its words
    repeat (see :func:`_running_heads`)."""

    page: int
    band: Band  # at the top or the bottom
    line: _Line
    place: float  # how far its baseline is from that edge of the page
    clear: bool  # it's clear of the text, not only of another size and a line's space from it
    heading: bool  # it's a heading if it's not a running head: big, or "CHAPTER I."
    words: str  # its words, to compare
    numbers: tuple[_HeadNumber, ...]


def _mark_running_heads(pages: Sequence[_Page], body: float, title: str) -> None:
    """Make the running heads and page numbers found in the whole document (see
    :func:`_running_heads`) their pages' headers and footers. A page whose head was taken for
    a line of its text (:func:`_bands` sees one page at a time) is laid out again without it,
    so that a paragraph it cut goes on. But if that would read the rest in another order, or
    as a table (a wide head can be all that keeps a short page from looking like two
    columns), the page stays as it was, and only the head comes out."""
    for index, bands in _running_heads(pages, body, title).items():
        page = pages[index]
        for band in bands - {block.band for block in page.blocks}:
            line = page.lines[0 if band is Band.TOP else -1]
            head = {_spot(char) for segment in line.segments for char in segment.chars}
            taken = {b for b in Band if any(block.band is b for block in page.blocks)}
            lined: _Lined = {}
            segments = _place_drop_caps(_segments(page.read))
            lines = _group_lines(segments)
            again = _page_blocks(
                segments, lines, index, page.width, page.height, lined, {band, *taken}
            )
            if _as_read(again, head) == _as_read(page.blocks, head):
                page.blocks, page.lines, page.lined = again, lines, lined
                continue
            for block in page.blocks:
                chars = [char for ln in block.lines for seg in ln.segments for char in seg.chars]
                if {_spot(char) for char in chars} == head:
                    block.band, block.continues = band, False
        for block in page.blocks:
            block.running = block.band in bands


type _Spot = tuple[str, float, float]


def _spot(char: _Char) -> _Spot:
    """What tells a character on a page from the others: what it is and where."""
    return char.text, char.x0, char.baseline


def _as_read(
    blocks: Sequence[_PageBlock], head: Set[_Spot]
) -> list[tuple[_Spot, Role, Band | None, bool]]:
    """A page's characters in the order they're read, but those of its ``head``, each with
    what kind of text it's in."""
    return [
        (_spot(char), block.role, block.band, block.sidenote)
        for block in blocks
        for line in block.lines
        for segment in line.segments
        for char in segment.chars
        if _spot(char) not in head
    ]


def _running_heads(pages: Sequence[_Page], body: float, title: str) -> dict[int, set[Band]]:
    """The pages with a running head, a running foot or a page number at the top or the
    bottom, whatever its size or width, by the page's index.

    One page can't tell: a big line at the top may be a chapter's title, and a wide one may be
    text. So the line has to be clear of the text (see :func:`_edge_lines`) and come back: the
    same words, in the same place and size, on HEAD_PAGES pages or more near each other. A
    page number at one end of it is no part of its words if it counts up with the pages. A
    number alone is a page number if it counts up with them. Anything else is left to
    :func:`_bands` and :func:`_classify`, which go by the page.

    Where it could still be the book's own text, it's kept:

    * "Day 12" on one page and "Day 13" on the next, or a big "12" and "13" at the tops of
      pages, may number a book's parts, one to a page. So a number a word space from its words,
      or alone at the top, counts only if sentences run on from page to page under it (see
      :func:`_carried_pages`), as they never do under a heading.
    * Words set where other pages' text starts are the text's first line.
    * A title can come back too: "Exercises" after each lesson, "Morning" and "Evening", or a
      narrator's name over each of her chapters. So words that repeat need a sign that they
      aren't one (see :func:`_not_titles`).
    * If a big head's words are nowhere else in the book, on a line or lines of their own,
      then the first one is the only title there is, so it stays a heading, unless it cuts a
      sentence. So does the first one after pages with another head in its place, which may be
      over a new chapter. ``title`` is the document's title: a head that gives it is known, but
      on the book's first page.
    """
    edges = [edge for page in pages for edge in _edge_lines(page, body)]
    bare = {(edge.page, edge.band) for edge in edges if is_page_number(edge.line.text)}
    carried = _carried_pages(pages, edges)
    other = {Band.TOP: Band.BOTTOM, Band.BOTTOM: Band.TOP}
    numbered: dict[tuple[Band, str, int], list[_EdgeLine]] = {}
    worded: dict[tuple[Band, str], list[_EdgeLine]] = {}
    for edge in edges:
        elsewhere = (edge.page, other[edge.band]) in bare  # the page has its number there
        for number in edge.numbers:
            if not elsewhere or (edge.band is Band.BOTTOM and not number.words):
                key = (edge.band, number.words, number.offset)
                numbered.setdefault(key, []).append(edge)
        if edge.words and (edge.page, edge.band) not in bare:
            worded.setdefault((edge.band, edge.words), []).append(edge)

    found: dict[int, set[Band]] = {}
    heads: list[tuple[str, list[_EdgeLine]]] = []
    for (band, words, offset), group in numbered.items():
        group = _nearby(group)
        if group and (
            (band is Band.BOTTOM and not words)
            or _set_apart(group, words, offset)
            or _carry_over(group, carried)
        ):
            heads.append((words, group))
    used = {(edge.page, edge.band) for _, group in heads for edge in group}
    unsure: list[tuple[str, list[_EdgeLine]]] = []
    for (_, words), group in worded.items():
        group = _nearby([edge for edge in group if (edge.page, edge.band) not in used])
        if group:
            (heads if _not_titles(group, pages, carried) else unsure).append((words, group))
    # A chapter's head may be on too few pages to tell, but it's set as the others are.
    sure = [group for words, group in heads if words]
    heads += [(words, group) for words, group in unsure if any(_alike(group, g) for g in sure)]
    starts = _text_edges(pages, edges, body)
    heads = [(words, group) for words, group in heads if not words or not _in_text(group, starts)]

    titles = {words: group[0].page for words, group in heads if words and group[0].heading}
    known = _words_elsewhere(pages, titles, heads, body)
    first_page = next((page.index for page in pages if page.chars), 0)
    for words, group in heads:
        steps = [after.page - before.page for before, after in itertools.pairwise(group)]
        step = statistics.median_low(steps) if steps else 0
        for index, edge in enumerate(group):
            if (
                edge.heading
                and words
                and edge.band is Band.TOP
                and (index == 0 or steps[index - 1] > step)
                and words not in known
                and not (words == _head_words(title) and edge.page != first_page)
                and edge.page not in carried
            ):
                continue  # the only title there is
            found.setdefault(edge.page, set()).add(edge.band)
    return found


def _not_titles(group: Sequence[_EdgeLine], pages: Sequence[_Page], carried: Set[int]) -> bool:
    """Whether the lines of ``group``, which say the same, are plainly a running head and not
    titles that repeat ("Exercises" after each lesson). Sentences run on from page to page
    under them, on two pages at least; or some of them, but not most, are apart from a
    bigger title under them; or most are short lines in type no bigger than the text,
    which each page alone shows to be its header or footer (see :func:`_bands`)."""
    if sum(edge.page in carried for edge in group) >= 2 and _carry_over(group, carried):
        return True
    if any(edge.heading for edge in group):
        titled = sum(
            edge.band is Band.TOP
            and edge.clear
            and pages[edge.page].lines[1].size >= 1.05 * edge.line.size
            for edge in group
        )
        return 0 < titled < len(group) / 2
    banded = sum(any(b.band is edge.band for b in pages[edge.page].blocks) for edge in group)
    return banded > len(group) / 2


def _alike(group: Sequence[_EdgeLine], other: Sequence[_EdgeLine]) -> bool:
    """Whether two groups of lines are at the same edge, in the same place and size."""
    size, other_size = (statistics.median(e.line.size for e in g) for g in (group, other))
    place, other_place = (statistics.median(e.place for e in g) for g in (group, other))
    return (
        group[0].band is other[0].band
        and abs(size - other_size) <= 0.1 * other_size
        and abs(place - other_place) <= HEAD_PLACE_EMS * other_size
    )


def _edge_lines(page: _Page, body: float) -> Iterator[_EdgeLine]:
    """The page's first and last lines that are in the top or bottom fifth of it and clear of
    the text: as far from it as a header has to be (BAND_GAP_EMS), and further than the page's
    paragraphs are from each other. Big type is clear of body type a line's space away, as a
    page number is. Over more big type it isn't: "The Adventure of the" is the first line of a
    title that wraps. Such a line is given too, marked as not ``clear``: it's a running head
    only among others that are."""
    lines = page.lines
    if page.scanned or len(lines) < 2:
        return
    size = statistics.median(line.size for line in lines)
    gaps = [above.baseline - below.baseline for above, below in itertools.pairwise(lines)]
    for band, line, beside, gap, others in (
        (Band.TOP, lines[0], lines[1], gaps[0], gaps[1:]),
        (Band.BOTTOM, lines[-1], lines[-2], gaps[-1], gaps[:-1]),
    ):
        place = page.height - line.baseline if band is Band.TOP else line.baseline
        if place > BAND_SHARE * page.height or line.text.startswith(MARKER_START):
            continue
        largest = max(line.size, beside.size)
        big = line.size > HEADING_RATIO * body
        if is_page_number(line.text) or (big and beside.size <= HEADING_RATIO * body):
            clear = gap > 1.2 * size
        elif big and min(line.size, beside.size) >= 0.95 * largest:
            clear = gap >= 2.5 * largest
        else:
            clear = gap >= BAND_GAP_EMS * max(size, largest)
            clear = clear and (big or sum(other >= 0.9 * gap for other in others) < 3)
        if clear or (big and gap > 1.2 * size):
            yield _EdgeLine(
                page.index,
                band,
                line,
                place,
                clear=clear,
                heading=big or is_chapter_heading(line.text),
                words=_head_words(line.text),
                numbers=tuple(_head_numbers(line, page.index)),
            )


def _head_words(text: str) -> str:
    """A line's words, to compare it with others: with no case, punctuation or note numbers,
    but with every other number."""
    return " ".join(re.findall(r"[^\W_]+", _MARKER_SPAN.sub("", text))).casefold()


def _head_numbers(line: _Line, page: int) -> Iterator[_HeadNumber]:
    """The numbers at the ends of a line that may be the page's: digits, or a lowercase roman
    numeral. "12." isn't one: a stop or a bracket after it numbers an entry."""
    if is_page_number(line.text):
        number = _HEAD_NUMBER.search(line.text)
        if number is not None:
            yield _HeadNumber("", _head_value(number.group(0)) - page, first=True, apart=True)
        return
    words = line.text.split()
    chars = [char for segment in line.segments for char in segment.chars]
    for first in (False, True):
        word = words[0 if first else -1]
        rest = _head_words(" ".join(words[1:] if first else words[:-1]))
        if _HEAD_NUMBER.fullmatch(word) is None or not rest:
            continue
        before = chars[len(word) - 1 : len(word) + 1] if first else chars[-len(word) - 1 :][:2]
        gap = before[1].x0 - before[0].x1 if len(before) == 2 else 0.0
        apart = gap >= HEAD_NUMBER_GAP_EMS * line.size
        yield _HeadNumber(rest, _head_value(word) - page, first, apart)


def _head_value(number: str) -> int:
    return int(number) if number.isdecimal() else roman_value(number.upper())


def _nearby(group: Sequence[_EdgeLine]) -> list[_EdgeLine]:
    """The lines of ``group`` (in page order) that are in the same place and size on their
    pages, in runs near each other with HEAD_PAGES or more that are clear of the text. So the
    title page, with the book's title in its own size and place, isn't one, nor is
    "Exercises" at the top of one page in each chapter."""
    if len(group) < HEAD_PAGES:
        return []
    size = statistics.median(edge.line.size for edge in group)
    place = statistics.median(edge.place for edge in group)
    runs: list[list[_EdgeLine]] = []
    for edge in group:
        if (
            abs(edge.line.size - size) > 0.1 * size
            or abs(edge.place - place) > HEAD_PLACE_EMS * size
        ):
            continue
        if runs and edge.page - runs[-1][-1].page <= HEAD_PAGE_REACH:
            runs[-1].append(edge)
        else:
            runs.append([edge])
    return [edge for run in runs if sum(edge.clear for edge in run) >= HEAD_PAGES for edge in run]


def _set_apart(group: Sequence[_EdgeLine], words: str, offset: int) -> bool:
    """Whether the number in a head with ``words`` is plainly the page's: set apart from the
    words on most pages (in a heading's type, "Day    1" may still be a title), or at the left
    on some and at the right on others."""
    numbers = [
        number
        for edge in group
        for number in edge.numbers
        if (number.words, number.offset) == (words, offset)
    ]
    return bool(words) and (
        (
            not any(edge.heading for edge in group)
            and 2 * sum(number.apart for number in numbers) > len(numbers)
        )
        or len({number.first for number in numbers}) == 2
    )


def _carry_over(group: Sequence[_EdgeLine], carried: Set[int]) -> bool:
    """Whether enough pages of ``group`` go on with a sentence from the page before."""
    count = sum(edge.page in carried for edge in group)
    return count >= max(1, HEAD_CARRIED_SHARE * len(group))


def _carried_pages(pages: Sequence[_Page], edges: Sequence[_EdgeLine]) -> set[int]:
    """The pages that go on with a sentence from the page before, by their index. The text of
    the page before, without its header and footer among ``edges``, breaks off in a full line,
    and this page's starts in lowercase.

    A poem with no stops may end like that, and the next one start so. But a page of prose is
    broken off where the page ends, not where the poem does: its text goes as far down as on
    the other pages (within a few lines) and is wider than half the page, its lines are mostly
    full, and the next page's first word wouldn't have fitted on the last of them."""
    apart = {(edge.page, edge.band) for edge in edges}
    texts = [
        page.lines[
            (page.index, Band.TOP) in apart : len(page.lines) - ((page.index, Band.BOTTOM) in apart)
        ]
        for page in pages
    ]
    ends = sorted(lines[-1].baseline for lines in texts if lines)
    carried: set[int] = set()
    for page, before, after in zip(pages[1:], texts, texts[1:], strict=False):
        if not before or not after or not _first_letter_is_lowercase(after[0].text):
            continue
        last = before[-1]
        size = statistics.median(line.size for line in before)
        left, right = min(line.x0 for line in before), max(line.x1 for line in before)
        full = [line.x1 >= left + FULL_LINE * (right - left) for line in before]
        word = _word_width([char for segment in after[0].segments for char in segment.chars])
        if (
            full[-1]
            and 2 * sum(full) >= len(full)
            and last.x1 + 0.5 * size + word >= right
            and last.baseline <= ends[len(ends) // 4] + 4 * size
            and right - left > 0.5 * page.width
            and _SENTENCE_END.search(_MARKER_SPAN.sub("", last.text)) is None
        ):
            carried.add(page.index)
    return carried


def _text_edges(
    pages: Sequence[_Page], edges: Sequence[_EdgeLine], body: float
) -> dict[Band, list[float | None]]:
    """How far from the top and the bottom of each page its text in body type starts and ends,
    or None where a line clear of the text (one of ``edges``) or other type does."""
    clear = {(edge.page, edge.band) for edge in edges}
    result: dict[Band, list[float | None]] = {Band.TOP: [], Band.BOTTOM: []}
    for page in pages:
        for band, places in result.items():
            line = page.lines[0 if band is Band.TOP else -1] if page.lines else None
            if line is None or (page.index, band) in clear or abs(line.size - body) > 0.1 * body:
                places.append(None)
            else:
                places.append(page.height - line.baseline if band is Band.TOP else line.baseline)
    return result


def _in_text(group: Sequence[_EdgeLine], starts: Mapping[Band, Sequence[float | None]]) -> bool:
    """Whether the lines of ``group`` are where the text of other pages starts (or, at the
    bottom, ends), on more than a tenth of the document's pages (see :func:`_text_edges`)."""
    places = starts[group[0].band]
    place = statistics.median(edge.place for edge in group)
    size = group[0].line.size
    there = sum(other is not None and abs(other - place) <= 0.5 * size for other in places)
    return 10 * there > len(places)


def _words_elsewhere(
    pages: Sequence[_Page],
    titles: Mapping[str, int],
    heads: Sequence[tuple[str, Sequence[_EdgeLine]]],
    body: float,
) -> set[str]:
    """Which ``titles`` (big running heads, by their words, with the page each is first on) are
    read somewhere else in the document, on up to four lines one under the other: in big type,
    as on the title page, or near that page, as a chapter's title is. In body type anywhere
    else they may be on a contents page, which cleanup leaves out. The pages' headers and
    footers, ``heads`` and others, don't count either."""
    known: set[str] = set()
    if not titles:
        return known
    apart = {(edge.page, edge.band) for _, group in heads for edge in group}
    for page in pages:
        apart.update(
            (page.index, block.band)
            for block in page.blocks
            if block.band is not None and block.size <= HEADING_RATIO * body
        )
        lines = page.lines[(page.index, Band.TOP) in apart :]
        if (page.index, Band.BOTTOM) in apart:
            lines = lines[:-1]
        texts = [_head_words(line.text) for line in lines]
        for start, line in enumerate(lines):
            words = ""
            for text in texts[start : start + 4]:
                words = f"{words} {text}".strip()
                if words in titles and (
                    line.size > HEADING_RATIO * body or 0 <= titles[words] - page.index <= 2
                ):
                    known.add(words)
    return known


# --- Margins ---------------------------------------------------------------------------------


def _margin(segments: list[_Segment]) -> tuple[list[list[_Segment]], list[_Segment]]:
    """Split off what's printed in the margin beside the text: ``(margin, rest)``, the
    margin as runs (see :func:`_margin_runs`): each line number on its own, and each
    sidenote's lines together.

    Two kinds of thing are, and both are kept out of the lines they sit beside:

    * words or numbers in type smaller than the body's, wholly outside it (left of where
      every line in body type starts, or right of where every one ends) and beside it (not
      above or below it): sidenotes, and line numbers. Numbers are line numbers only if
      they count up with the lines (see :func:`_counting_up`);
    * line numbers printed every few lines beside verse, even where other lines on the page
      reach that far: see :func:`_line_numbers`.

    Only line numbers are ever left out (as page furniture). A sidenote is read, as a
    paragraph of its own after the paragraph it starts beside (see :func:`_place_sidenotes`):
    it isn't a footnote, and what looks like one may be a sidebar, a summary of the
    paragraph or a heading set in the margin. Whatever this step gets wrong about a note
    only changes where its words are read, never whether they are.

    A sidenote is judged as a whole, all its lines together: each must be beside the text
    and narrow (no wider than three tenths of the text). A note's lines may be set flush
    left, flush right or centred (see :func:`_margin_runs`); whatever else in the margin is
    near a note that isn't a sidenote goes with it (see :func:`_near_in_margin`), so no
    note is split. A note that isn't a sidenote (a line too wide, or it runs on below the
    text) is still read whole after the paragraph it's beside, as a sidenote is, not line
    by line in among the lines beside it, unless every line of it is on a line of the text
    (labels: a speaker's name or a stage direction too wide for a sidenote, and the labels
    near it), or every line of it opens a bracket (stage directions, each its own), or it
    starts above the text or is wholly below it: then it's read with the
    text, where it falls (see :func:`_kept_whole`). Such notes count toward the fifth of
    the page below only on their own: if they'd take the margin past it, they're a column
    of small type, read with the text, and the line numbers and sidenotes beside the text
    are still kept apart. A number on a line of its own over a note (a year) that isn't a
    line number is the note's first line.

    Words in the margin set on the baselines of the text's lines are labels, not sidenotes:
    a speaker's name hanging before a speech (in small capitals made by shrinking the type),
    a stage direction set flush right beside a short line of verse. They're read with the
    line they're on. A sidenote that runs over several lines is set closer than the text
    (its type is smaller), so its lines drift off the text's baselines; a note whose every
    line sits on one can't be told from a label, and is read with its lines too. So is a
    number in the margin that isn't a line number (a date beside a history's text), and a
    number hanging before its line's text that isn't one (a chronology's year, a numbered
    list's item number). Whatever is read with the text is marked as a label, so it doesn't
    move where its line starts or ends, and a label before a line (a speaker's name, an
    entry's number) starts a new block.

    Small type outside the text that holds more than a fifth of the page's characters is a
    column of its own, not notes. A margin crowded with more than MARGIN_OPEN_RUNS lines
    within reach of each other (see :func:`_margin_runs`) is a table or a page made to be
    slow: the page has no margin step, and reads as it would without one.
    """
    if len(segments) < 2:
        return [], segments
    size = _dominant_size([char for segment in segments for char in segment.chars])
    body = [segment for segment in segments if segment.size >= 0.95 * size]
    if not body:
        return [], segments
    left = min(segment.x0 for segment in body)
    right = max(segment.x1 for segment in body)
    top = max(segment.baseline for segment in body) + size
    bottom = min(segment.baseline for segment in body) - size
    outside = [
        segment for segment in segments
        if segment.size < 0.95 * size
        and (segment.x1 <= left - 0.5 * size or segment.x0 >= right + 0.5 * size)
        and any(char.text.isalnum() for char in segment.chars)
    ]  # fmt: skip
    runs = _margin_runs(outside)
    if runs is None:
        return [], segments  # too crowded to be notes: read with the text
    in_text = {
        id(run) for run in runs
        if not all(
            bottom <= segment.baseline <= top and segment.x1 - segment.x0 <= 0.3 * (right - left)
            for segment in run
        )
    }  # fmt: skip
    in_text.update(_near_in_margin(runs, in_text, left))
    baselines = sorted(segment.baseline for segment in body)

    def on_a_line(segment: _Segment) -> bool:
        at = bisect.bisect_left(baselines, segment.baseline - LABEL_BASELINE_EMS * size)
        return at < len(baselines) and baselines[at] <= segment.baseline + LABEL_BASELINE_EMS * size

    picked = {id(segment) for segment in outside}
    inside = (
        sorted(
            (s for s in segments if s.size < 0.95 * size and id(s) not in picked),
            key=lambda segment: segment.baseline,
        )
        if in_text
        else []
    )  # small type in the text's own space, looked at only if needed
    inside_baselines = [segment.baseline for segment in inside]

    def labels_near(note: Sequence[_Segment]) -> bool:
        """Whether a note is labels, each read with its line: every line of it is on a line
        of the text, or every line of it opens a bracket, so each is a stage direction of
        its own ("[Aside to Horatio." over "[Exit Polonius."), even one just off its
        line's baseline, not a note whose lines run on."""
        return all(on_a_line(segment) for segment in note) or all(
            _segment_text(segment).lstrip().startswith("[") for segment in note
        )

    def read_in_place(note: Sequence[_Segment]) -> bool:
        """Whether a note that isn't a sidenote is read with the text, where it is: labels
        (see ``labels_near``), read with the text as labels are (a speaker's name too wide
        to be a sidenote, a long stage direction, and the labels near them), or a note that
        may go on in small type inside the text's own space (a line of it that reaches into
        the text), so it isn't read in two pieces."""
        if labels_near(note):
            return True
        for segment in note:
            reach = 1.8 * size  # small type is smaller than the body's
            low = bisect.bisect_left(inside_baselines, segment.baseline - reach)
            high = bisect.bisect_right(inside_baselines, segment.baseline + reach)
            if any(
                _lined_up(other, segment)
                and abs(other.baseline - segment.baseline) <= 1.8 * max(other.size, segment.size)
                for other in inside[low:high]
            ):
                return True
        return False

    # What isn't a sidenote but is beside the text is still kept whole, as a paragraph of its
    # own, not read line by line in among the lines beside it (see _kept_whole).
    wide = [
        note
        for note in _kept_whole([run for run in runs if id(run) in in_text], left, bottom, top)
        if not read_in_place(note)
    ]
    runs = [run for run in runs if id(run) not in in_text]
    beside = [segment for run in runs for segment in run]
    grouped = _group_lines(body)  # top to bottom
    body_lines = [line.baseline for line in grouped]
    body_rows = [line.segments for line in grouped]

    by_height = sorted((baseline, n) for n, baseline in enumerate(body_lines))
    heights = [baseline for baseline, _ in by_height]

    def row(segment: _Segment) -> int:
        """The body line nearest the segment's baseline (the first of those as near), found
        by bisecting, so a margin full of numbers doesn't cost numbers times lines."""
        at = bisect.bisect_left(heights, segment.baseline)
        near = {heights[n] for n in (at - 1, at) if 0 <= n < len(heights)}
        gap = min(abs(height - segment.baseline) for height in near)
        return min(
            by_height[n][1]
            for height in near
            if abs(height - segment.baseline) == gap
            for n in range(
                bisect.bisect_left(heights, height), bisect.bisect_right(heights, height)
            )
        )

    notes: list[list[_Segment]] = []
    numbers: list[_Number] = []
    for run in runs:
        text = _segment_text(run[0])
        if len(run) == 1 and _LINE_NUMBER.match(text):
            at_end, at = run[0].x0 >= right, row(run[0])
            beside_text = body_rows[at][-1 if at_end else 0]
            numbers.append(_number(body_rows, at, at_end, run[0], beside_text))
        elif not text.isdigit() and not all(on_a_line(segment) for segment in run):
            notes.append(run)
    line_numbers = _counting_up(numbers, left, right, _rows_running_on(body_rows))
    kept = {id(segment) for segment in line_numbers}
    _number_notes([n.segment for n in numbers if id(n.segment) not in kept], [*notes, *wide])
    found = [[segment] for segment in line_numbers]
    margin_runs = [*notes, *found]
    page_chars = sum(len(segment.chars) for segment in segments)

    def chars(runs: Sequence[Sequence[_Segment]]) -> int:
        return sum(len(segment.chars) for run in runs for segment in run)

    if chars(margin_runs) > 0.2 * page_chars:
        margin_runs, beside = [], []
    elif chars([*margin_runs, *wide]) <= 0.2 * page_chars:
        margin_runs.extend(wide)
    # else the notes that aren't sidenotes are a column of small type of their own: they're
    # read where they are, as the text is, and the line numbers and sidenotes beside the
    # text are still kept apart from it.
    margin = {id(segment) for run in margin_runs for segment in run}
    # What's left beside the text is read with the line it's on: labels.
    labels = {id(segment) for segment in beside if id(segment) not in margin}
    rows = [line.segments for line in _group_lines([s for s in segments if id(s) not in margin])]
    numbered, hanging = _line_numbers(rows)
    margin.update(id(segment) for segment in numbered)
    margin_runs.extend([segment] for segment in numbered)
    labels.update(id(segment) for segment in hanging)
    return (
        sorted(margin_runs, key=lambda run: (-run[0].baseline, run[0].x0)),
        [
            dataclasses.replace(segment, label=True) if id(segment) in labels else segment
            for segment in segments
            if id(segment) not in margin
        ],
    )


def _kept_whole(
    runs: Sequence[Sequence[_Segment]], left: float, bottom: float, top: float
) -> list[list[_Segment]]:
    """The notes in the margin that aren't sidenotes (see :func:`_margin`) but may still be
    kept apart from the lines beside them, each whole: a note with a line too wide for a
    sidenote (a Tufte-style note), or one that runs on below the text. ``runs`` are those
    notes' runs. Numbers alone are left as they are (line numbers, dates). The others on
    the same side of the text (``left`` is where it starts) a line or less apart, one above
    the other, are one note, as :func:`_near_in_margin` takes them; each note's lines go
    top to bottom. Only notes that start beside the text (between ``bottom`` and ``top``)
    are given: one that starts above the text, or is wholly below it, is read where it
    falls, as before (one that starts above it is read before the text's first lines).

    Kept apart, a note is read as a paragraph of its own after the paragraph it's beside,
    like a sidenote (see :func:`_place_sidenotes`), so it and the text aren't read a line
    of one, then a line of the other."""
    words = [run for run in runs if not _segment_text(run[0]).isdigit()]
    notes: list[list[_Segment]] = []
    for side in (True, False):
        here = sorted(
            (run for run in words if (run[0].x1 <= left) is side),
            key=lambda run: -max(segment.baseline for segment in run),
        )
        note: list[_Segment] = []
        lowest = 0.0
        for run in [*here, None]:
            if run is not None and note:
                reach = 1.8 * max(segment.size for segment in (*note, *run))
                if max(segment.baseline for segment in run) >= lowest - reach:
                    note.extend(run)
                    lowest = min(lowest, *(segment.baseline for segment in run))
                    continue
            if note:
                notes.append(sorted(note, key=lambda s: (-s.baseline, s.x0)))
            if run is not None:
                note, lowest = list(run), min(segment.baseline for segment in run)
    return [note for note in notes if bottom <= note[0].baseline <= top]


def _number_notes(numbers: Sequence[_Segment], notes: list[list[_Segment]]) -> None:
    """Join each number in the margin that isn't a line number, on a line of its own over a
    note, to the note as its first line: a year over the words it dates. The number must be
    lined up with the note's first line (see :func:`_lined_up`) and above it by no more than
    1.8 times the bigger of their type sizes; the first such note, top to bottom, takes it,
    and a note takes one number at most. ``numbers`` go top to bottom.

    Only the notes whose first line is near enough below a number are looked at (found by
    bisecting on the first lines' baselines). A margin has few notes that near each other
    (see :func:`_margin_runs`, which gives up on a margin crowded with more), so a number
    looks at a few notes at most, and a margin full of numbers and notes costs about as
    much as its count, not numbers times notes."""
    if not numbers or not notes:
        return
    order = sorted(range(len(notes)), key=lambda n: (-notes[n][0].baseline, n))
    falling = [-notes[n][0].baseline for n in order]  # first lines' baselines, top down
    biggest = max(note[0].size for note in notes)
    taken: set[int] = set()
    for number in numbers:
        start = bisect.bisect_right(falling, -number.baseline)
        end = bisect.bisect_right(falling, -(number.baseline - 1.8 * max(number.size, biggest) - 1))
        for n in order[start:end]:
            first = notes[n][0]
            if (
                n not in taken
                and _lined_up(number, first)
                and 0 < number.baseline - first.baseline <= 1.8 * max(number.size, first.size)
            ):
                notes[n].insert(0, number)
                taken.add(n)
                break


def _line_numbers(
    rows: Sequence[Sequence[_Segment]],
) -> tuple[list[_Segment], list[_Segment]]:
    """Line numbers beside verse, and the numbers hanging before lines that aren't line
    numbers: ``(line numbers, hanging numbers)``.

    Line numbers are numbers at the very start or end of a line, at least MARGIN_GAP_EMS
    from the line's text, with nothing above or below them on the lines around, lined up
    with each other and counting up down the page about as fast as the lines do (5, 10, 15
    every fifth line; see :func:`_counting_up`). Two such numbers or more are needed. A
    number on a row less than a line from the rows around it isn't one: the numerator or
    denominator of a fraction at the end of a formula sits half a line above or below it.

    The other numbers found at the start of a line, set apart from its text, hang before
    it: a chronology's years, the numbers of a list's items. They're read with their line,
    as labels (see :func:`_margin`).
    """
    candidates: list[_Number] = []
    for index, row in enumerate(rows):
        if len(row) < 2:
            continue
        neighbours = [rows[n] for n in (index - 1, index + 1) if 0 <= n < len(rows)]
        if any(
            abs(other[0].baseline - row[0].baseline) < 0.9 * max(s.size for s in row)
            for other in neighbours
        ):
            continue
        around = [
            segment
            for other in rows[max(0, index - 1) : index + 2]
            if other is not row
            for segment in other
        ]
        for at_end, number, text in ((False, row[0], row[1]), (True, row[-1], row[-2])):
            digits = _segment_text(number)
            gap = max(text.x0 - number.x1, number.x0 - text.x1)
            if (
                _LINE_NUMBER.match(digits)
                and number.size <= 1.05 * text.size
                and gap >= MARGIN_GAP_EMS * text.size
                and all(_overlap(s, number) < 0.5 * (number.x1 - number.x0) for s in around)
            ):
                candidates.append(_number(rows, index, at_end, number, text))
    if not candidates:
        return [], []
    numbers = {id(candidate.segment) for candidate in candidates}
    lines = [segment for row in rows for segment in row if id(segment) not in numbers]
    found = (
        _counting_up(
            candidates, min(s.x0 for s in lines), max(s.x1 for s in lines), _rows_running_on(rows)
        )
        if lines
        else []
    )
    kept = {id(segment) for segment in found}
    hanging = [c.segment for c in candidates if not c.at_end and id(c.segment) not in kept]
    return found, hanging


@dataclass(frozen=True, slots=True)
class _Number:
    """A number beside a line's text that may be a line number (see :func:`_counting_up`)."""

    at_end: bool  # after the line's text (else before it)
    row: int  # the line it's on, counted from the top
    value: int
    segment: _Segment
    starts_entry: bool  # the text beside it starts an entry (see :func:`_starts_entry`)
    runs_on: bool  # the text beside it starts in lowercase: it carries on a sentence
    reach: float  # where the text beside it ends, across the page


def _number(
    rows: Sequence[Sequence[_Segment]], index: int, at_end: bool, number: _Segment, text: _Segment
) -> _Number:
    """The number ``number`` beside ``text``, on row ``index`` of ``rows``."""
    return _Number(
        at_end,
        index,
        int(_segment_text(number)),
        number,
        _starts_entry(rows, index, text),
        _first_letter_is_lowercase(_segment_text(text)),
        text.x1,
    )


def _counting_up(
    candidates: Sequence[_Number], left: float, right: float, running: Sequence[bool]
) -> list[_Segment]:
    """The line numbers among ``candidates`` (top to bottom): two or more in a row on the
    same side, lined up, counting up down the page about as fast as the rows do (5, 10, 15
    every fifth row, or one on every row counting up by one). Numbers that skip rows count
    in fives (LINE_NUMBER_STEP), as line numbers do: a chronology's years (1801, 1803, 1805
    every other line) don't, so they're never line numbers, however their entries end.

    A lone number isn't one, and neither are numbers that don't keep pace with the lines
    (dates in the margin), or numbers that start entries: a chronology's years (1801, 1803,
    1805 every other line) or a list's item numbers, hanging before their text. Line
    numbers fall wherever the count takes them, as often in the middle of a sentence as at
    its start, so a run is line numbers only if at least half of its numbers don't start an
    entry. A run where more than half do is read with its lines, as text: one entry in a
    chronology without its full stop, or an introduction that runs on into the first
    entry, mustn't make its years line numbers.

    A count up by one on every row is held to more than that, because years on lines next
    to each other (1904 and 1905 beside a history's text, 1863, 1864 and 1865 down a
    chronology) and a list's numbers (1 to 8, an item a line) count the same way, and
    entries without full stops don't show that they start anything. So such a run must be
    of three numbers or more (EVERY_LINE_RUN), under 1000 (a bigger one may be a year),
    and more than half of the lines beside them must carry on a sentence, starting in
    lowercase, as most lines of running text do, and more than half must be full lines,
    reaching across the text (FULL_LINE of the way from ``left`` to ``right``, its edges),
    as most lines of running text do and a list's items, short and often in lowercase
    ("two cups of flour", "the loss of the trade;"), don't. Numbers of 1000 or more that skip rows
    must be three or more, each as many rows below the last as it counts up (1010, 1020,
    1030 every tenth line, as in a long poem): dates beside a history's paragraphs rarely
    keep such strict time. Even then, if they're all 1000 or more and any line of the text
    from the first of them down to the last carries on a sentence, starting in lowercase
    (``running``, one for each row), as running prose's lines do, they're years (1800, 1805
    and 1810 every fifth line beside a history's text), not line numbers: years are often
    set beside a paragraph's first line, or a line starting with a name, so the rows they're
    on may all start with capitals, but the lines between them don't. Beside verse, whose
    every line starts with a capital, or with numbers under 1000 in the run (995, 1000,
    1005), they're line numbers. So real line numbers past 1000 beside text with a line
    that starts in lowercase (a prose edition's, or a verse translation that doesn't
    capitalise every line) are read: spoken furniture rather than a history's years lost.
    Numbers that are line numbers but miss these tests are read with their lines, as they
    would be with no margins step at all.
    """
    found: list[_Segment] = []

    def finish(run: Sequence[_Number]) -> None:
        entries = sum(number.starts_entry for number in run)
        if len(run) < 2 or 2 * entries > len(run):
            return
        years = any(number.value >= YEAR_LIKE for number in run)
        if any(later.value - earlier.value == 1 for earlier, later in itertools.pairwise(run)):
            on = sum(number.runs_on for number in run)
            full = sum(number.reach >= left + FULL_LINE * (right - left) for number in run)
            if years or len(run) < EVERY_LINE_RUN or 2 * min(on, full) <= len(run):
                return
        elif years and (
            len(run) < EVERY_LINE_RUN
            or (
                all(number.value >= YEAR_LIKE for number in run)
                and any(running[row] for row in range(run[0].row, run[-1].row + 1))
            )
        ):
            return
        found.extend(number.segment for number in run)

    for side in (False, True):
        run: list[_Number] = []
        for number in candidates:
            if number.at_end is not side:
                continue
            if run:
                last = run[-1]
                here, there = number.segment, last.segment
                lined_up = min(abs(here.x0 - there.x0), abs(here.x1 - there.x1)) < here.size
                step, rows = number.value - last.value, number.row - last.row
                # A count up by one is a number on every line; on every other line it's
                # a list's items, not lines. Line numbers that skip lines count in fives
                # (5, 10, 15, or 10, 20, 30); years don't (1801, 1803, 1805). Above 1000,
                # where years are, they must keep time with the rows exactly.
                in_step = (
                    rows == 1
                    if step == 1
                    else step % LINE_NUMBER_STEP == 0
                    and number.value % LINE_NUMBER_STEP == 0
                    and last.value % LINE_NUMBER_STEP == 0
                    and (
                        rows == step
                        if number.value >= YEAR_LIKE
                        else 0.5 * step <= rows <= 2.5 * step
                    )
                )
                if lined_up and in_step:
                    run.append(number)
                    continue
                finish(run)
            run = [number]
        finish(run)
    return found


def _rows_running_on(rows: Sequence[Sequence[_Segment]]) -> list[bool]:
    """For each of ``rows``, whether its text carries on a sentence: its first segment
    that isn't only a number (a line number beside it) starts in lowercase."""
    return [
        _first_letter_is_lowercase(
            next((t for s in row if not (t := _segment_text(s)).strip().isdigit()), "")
        )
        for row in rows
    ]


def _starts_entry(rows: Sequence[Sequence[_Segment]], index: int, text: _Segment) -> bool:
    """Whether ``text``, on row ``index`` of ``rows`` (top to bottom), starts an entry: it
    doesn't start in lowercase, and the line above it in its column ended a sentence, or
    there's none (nothing within two lines above), or it's a heading over the entry, not a
    line of text that runs on into it (see :func:`_heading_over`)."""
    if _first_letter_is_lowercase(_segment_text(text)):
        return False
    for above in reversed(rows[:index]):
        if min(segment.baseline for segment in above) - text.baseline > 2.2 * text.size:
            break
        column = [segment for segment in above if segment.x0 < text.x1 and segment.x1 > text.x0]
        if column:
            last = max(column, key=lambda s: s.x1)
            if _heading_over(rows, above, last, index, text):
                return True
            end = _MARKER_SPAN.sub("", _segment_text(last))
            return _SENTENCE_END.search(end.rstrip()) is not None
    return True


def _heading_over(
    rows: Sequence[Sequence[_Segment]],
    above: Sequence[_Segment],
    last: _Segment,
    index: int,
    text: _Segment,
) -> bool:
    """Whether the row ``above`` the entry ``text`` (on row ``index`` of ``rows``), whose
    segment over the entry that ends furthest right is ``last``, is a heading over it: in
    other type than the entry ("Chief Events" in bigger type), or centred in the entry's
    type ("CHRONOLOGY" in bold) when the entry's line isn't (in centred verse, every line
    is). Centred is measured between the outermost segments in that type, the hanging
    numbers included. That can take a line of text above for a heading, but the mistake
    only keeps a number as text, never drops one."""
    if abs(last.size - text.size) > 0.05 * text.size:
        return True
    same = [s for row in rows for s in row if abs(s.size - text.size) <= 0.05 * text.size]
    left, right = min(s.x0 for s in same), max(s.x1 for s in same)
    line = [segment for segment in rows[index] if segment.x1 > text.x0]  # not what hangs
    return _is_centred(_make_line(list(above)), left, right) and not _is_centred(
        _make_line(line), left, right
    )


def _margin_runs(segments: Sequence[_Segment]) -> list[list[_Segment]] | None:
    """The margin's segments in runs, top to bottom: each line number on its own, and the
    lines of each note, every one a line or less below the one above it and lined up with
    it (see :func:`_lined_up`): starting where it does, ending where it does (a note set
    flush right, toward the text in the left margin), centred under it, or overlapping it.
    A line of digits alone carries on a note it's under ("Born in" over "1809"), as does a
    line of words under it, but a note doesn't start with one: two numbers a line apart
    are two runs, as line numbers on every line are. (A year on a line of its own over a
    note is joined to it later, once it's known not to be a line number: see
    :func:`_margin`.)

    None if more than MARGIN_OPEN_RUNS runs are open at once (their last lines within reach
    of the next line down): a margin holds a note or two and a line number beside each
    line, and one crowded like that is a table, or a page made to be slow, whose every line
    would be checked against every other. Each line is checked against that many runs at
    most, so the margin costs about as much as its count of lines."""
    if not segments:
        return []
    reach = 1.8 * max(segment.size for segment in segments)
    digits = {id(segment): _segment_text(segment).isdigit() for segment in segments}
    runs: list[list[_Segment]] = []
    open_runs: list[list[_Segment]] = []  # runs the next lines down may still carry on
    for segment in sorted(segments, key=lambda s: (-s.baseline, s.x0)):
        open_runs = [run for run in open_runs if run[-1].baseline - segment.baseline <= reach]
        if len(open_runs) > MARGIN_OPEN_RUNS:
            return None
        for run in reversed(open_runs):
            last = run[-1]
            if (
                not digits[id(run[0])]
                and not (digits[id(segment)] and digits[id(last)])
                and _lined_up(segment, last)
                and 0 < last.baseline - segment.baseline <= 1.8 * max(segment.size, last.size)
            ):
                run.append(segment)
                break
        else:
            runs.append([segment])
            open_runs.append(runs[-1])
    return runs


def _near_in_margin(runs: Sequence[Sequence[_Segment]], in_text: set[int], left: float) -> set[int]:
    """The runs in the margin (by ``id``) near those read with the text (``in_text``),
    which may be the rest of a note set some way the runs didn't follow: on the same side
    of the text (``left`` is where it starts), side by side or a line or less apart, one
    above the other, or so near one that is. They're read with the text too, so no note is
    split between the text and the notes. Numbers alone (line numbers) are left as they
    are, and don't carry the nearness on."""
    near: set[int] = set()
    for side in (True, False):
        words = [
            run for run in runs
            if (run[0].x1 <= left) is side and not _segment_text(run[0]).isdigit()
        ]  # fmt: skip
        if not words:
            continue
        reach = 1.8 * max(segment.size for run in words for segment in run)
        words.sort(key=lambda run: -max(segment.baseline for segment in run))
        group: list[Sequence[_Segment]] = []
        lowest = 0.0
        for run in [*words, None]:
            if run is not None and group and max(s.baseline for s in run) >= lowest - reach:
                group.append(run)
                lowest = min(lowest, *(s.baseline for s in run))
                continue
            if any(id(other) in in_text for other in group):
                near.update(id(other) for other in group)
            if run is not None:
                group, lowest = [run], min(s.baseline for s in run)
    return near


def _lined_up(a: _Segment, b: _Segment) -> bool:
    """Whether two lines in the margin, one over the other, are set as lines of one note:
    they overlap across the page, or start, end or are centred within 2 em of each other
    (a note's lines may be set flush left, flush right or centred)."""
    near = 2 * max(a.size, b.size)
    return _overlap(a, b) > 0 or (
        min(abs(a.x0 - b.x0), abs(a.x1 - b.x1), abs((a.x0 + a.x1) - (b.x0 + b.x1)) / 2) < near
    )


def _margin_blocks(
    runs: Sequence[Sequence[_Segment]], page: int, unit: int
) -> tuple[list[_PageBlock], list[_PageBlock]]:
    """The margin's blocks, ``(line numbers, sidenotes)``: each line number on its own, as
    page furniture (cleanup's page numbers rule), and a paragraph of text for each sidenote,
    top to bottom (see :func:`_margin`). A sidenote that starts with a caption is two
    blocks, the caption and the rest (see :func:`_caption_apart`)."""
    numbers: list[_PageBlock] = []
    notes: list[_PageBlock] = []
    for run in runs:
        lines = [_make_line([segment]) for segment in run]
        if len(lines) == 1 and lines[0].text.isdigit():
            numbers.append(_PageBlock(lines, page, unit, Band.MARGIN))
        else:
            notes.extend(
                _PageBlock(part, page, unit, sidenote=True) for part in _caption_apart(lines)
            )
    return numbers, notes


def _caption_apart(lines: list[_Line]) -> list[list[_Line]]:
    """A margin note's ``lines``, with a caption it starts with ("Figure 2: Della at her
    mirror.") apart from the rest, so cleanup's captions rule, which leaves out the whole
    block a caption starts, leaves out only the caption: a figure's caption set in the
    margin right over a note (the margin of a Tufte-style book holds both) took the note
    with it.

    The caption takes as few lines as :func:`_join_captions` gives a caption in the text:
    as few as cleanup takes for a caption, then the next one at a time only while its own
    words show it isn't finished (see :func:`_goes_on`), and never a line that starts a
    caption of its own. Doubtful lines are read rather than a note lost. A note that
    doesn't start with a caption is one block, as it was, and read whole, even if a line
    inside it looks like one ("Table 2. The prices rose."), and so is one that isn't a
    caption to cleanup as a whole (it's too long), which reads it whole."""
    if not is_caption(join_lines(line.text for line in lines)):
        return [lines]
    start = next(
        size
        for size in range(1, len(lines) + 1)
        if is_caption(join_lines(line.text for line in lines[:size]))
    )
    caption, rest = lines[:start], lines[start:]
    while (
        rest
        and not is_caption(rest[0].text)
        and _goes_on(caption[-1].text)
        and is_caption(join_lines(line.text for line in (*caption, rest[0])))
    ):
        caption.append(rest.pop(0))
    return [caption, rest] if rest else [lines]


def _place_sidenotes(blocks: Sequence[_PageBlock], notes: Sequence[_PageBlock]) -> list[_PageBlock]:
    """The page's ``blocks`` in reading order, with its sidenotes (``notes``, top to bottom)
    among them: each after the paragraph it starts beside, so it's read once that paragraph
    is, never in the middle of it, and before the text further down the page (a chapter
    that starts there).

    The paragraph a note starts beside is the last block of the text beside it, in reading
    order, that starts no lower than half a line below the note's first line (or the first
    block beside it, if they all start lower). The text beside a note in the left margin is
    the page's first column and what's read across the page (whose blocks start within a
    quarter of the text's width of its left edge); in the right margin, the last column
    and what's read across. So on a page of columns a note beside the first column isn't
    read after the last. Notes beside the same paragraph keep their order. A paragraph that
    runs on past a note, into the next column or page, is joined across it by cleanup, and
    the note is read after the whole paragraph (see
    :func:`tomecast.cleanup._join_fragments`). The blocks are swept from the top of the
    page down, so placing the notes costs about as much as their count and the blocks'.
    """
    text = [n for n, block in enumerate(blocks) if block.band is None]
    if not text or not notes:
        return [*blocks, *notes]
    spans: dict[int, tuple[float, float]] = {}  # each unit's (column's) left and right edges
    for n in text:
        block = blocks[n]
        x0 = min(line.x0 for line in block.lines)
        x1 = max(line.x1 for line in block.lines)
        old = spans.get(block.unit, (x0, x1))
        spans[block.unit] = (min(old[0], x0), max(old[1], x1))
    left = min(x0 for x0, _ in spans.values())
    right = max(x1 for _, x1 in spans.values())
    near = 0.25 * (right - left)
    beside = {
        True: [n for n in text if spans[blocks[n].unit][0] <= left + near],  # the left margin's
        False: [n for n in text if spans[blocks[n].unit][1] >= right - near],  # the right's
    }

    def reach(note: _PageBlock) -> float:  # how low a block may start and still be above it
        first = note.lines[0]
        return first.baseline - 0.5 * first.size

    def on_left(note: _PageBlock) -> bool:
        middle = min(line.x0 for line in note.lines) + max(line.x1 for line in note.lines)
        return middle < left + right

    anchors: dict[int, int] = {}  # each note's (by id) paragraph, its index in blocks
    for side, candidates in beside.items():
        tops = sorted(((blocks[n].lines[0].baseline, n) for n in candidates), reverse=True)
        seen = 0
        last = -1  # the last block, in reading order, of those that start above the note
        mine = [note for note in notes if on_left(note) is side]
        for note in sorted(mine, key=reach, reverse=True):
            lowest = reach(note)
            while seen < len(tops) and tops[seen][0] >= lowest:
                last = max(last, tops[seen][1])
                seen += 1
            anchors[id(note)] = last if last >= 0 else candidates[0]
    after: dict[int, list[_PageBlock]] = {}
    for note in notes:
        anchor = anchors[id(note)]
        note.unit = blocks[anchor].unit
        after.setdefault(anchor, []).append(note)
    return [placed for n, block in enumerate(blocks) for placed in (block, *after.get(n, ()))]


def _overlap(a: _Segment, b: _Segment) -> float:
    """How far two segments overlap across the page."""
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))


def _segment_text(segment: _Segment) -> str:
    return _line_text([segment], segment.size, segment.baseline)


# --- Columns ---------------------------------------------------------------------------------


def _reading_units(segments: list[_Segment]) -> list[list[_Segment]]:
    """Split the page body into units read one after another: one column at a time.

    Segments that cross a gutter (see :func:`_spans_gutter`) cut the page into bands, read
    top to bottom; inside a band of columns the columns are read left to right.
    """
    if not segments:
        return []
    gutters = _gutters(segments)
    if not gutters:
        return [segments]
    width = max(s.x1 for s in segments) - min(s.x0 for s in segments)
    units: list[list[_Segment]] = []
    region: list[_Segment] = []
    region_is_columns = True

    def flush() -> None:
        if not region:
            return
        if not region_is_columns:
            units.append(list(region))
            return
        columns: list[list[_Segment]] = [[] for _ in range(len(gutters) + 1)]
        for segment in region:
            columns[bisect.bisect(gutters, (segment.x0 + segment.x1) / 2)].append(segment)
        units.extend(column for column in columns if column)

    above: _Line | None = None  # the line just above, if it was read across the page
    for line in _group_lines(segments):
        across = _read_across(line.segments, gutters, width)
        last = [s for s in line.segments if above is not None and _ends_paragraph(above, s)]
        read_across = {id(segment) for segment in (*across, *last)}
        for segment in line.segments:
            is_columns = id(segment) not in read_across
            if region and is_columns != region_is_columns:
                flush()
                region = []
            region_is_columns = is_columns
            region.append(segment)
        above = _make_line(across) if across else None
    flush()
    return units


def _read_across(
    segments: Sequence[_Segment], gutters: Sequence[float], width: float
) -> list[_Segment]:
    """The segments of a line that are read across the page, not in a column: those that span
    a gutter, and any set just before or after one, with no gutter between (a label, like
    "Figure 1." before its caption)."""
    spanning = [segment for segment in segments if _spans_gutter(segment, gutters, width)]
    return [
        segment
        for segment in segments
        if any(
            segment is span
            or (
                max(segment.x0, span.x0) - min(segment.x1, span.x1)
                < 1.5 * max(segment.size, span.size)
                and not any(
                    min(segment.x1, span.x1) <= gutter <= max(segment.x0, span.x0)
                    for gutter in gutters
                )
            )
            for span in spanning
        )
    ]


def _ends_paragraph(above: _Line, segment: _Segment) -> bool:
    """Whether ``segment`` is the short last line of a paragraph read across the page (a
    caption's), set flush under ``above``, the paragraph's unfinished line before it."""
    size = above.size
    return (
        _SENTENCE_END.search(above.text) is None
        and _SENTENCE_END.search(_segment_text(segment)) is not None
        and abs(segment.x0 - above.x0) < size
        and abs(segment.size - size) <= 0.1 * size
        and 0 < above.baseline - segment.baseline <= 1.6 * size
        and segment.x1 < above.x1
    )


def _spans_gutter(segment: _Segment, gutters: Sequence[float], width: float) -> bool:
    """Whether a segment spans a gutter, so it isn't in a column: a title over the columns
    (60% of the text width or more), or one that reaches well into both sides of a gutter,
    like a short heading centred over it. One that only pokes a little way across (a figure
    label, a caption's last line) is in the column that holds most of it."""
    length = segment.x1 - segment.x0
    for gutter in gutters:
        if segment.x0 < gutter - 1 and segment.x1 > gutter + 1:
            reach = min(gutter - segment.x0, segment.x1 - gutter)
            if length >= 0.6 * width or reach >= 0.25 * length:
                return True
    return False


def _gutters(segments: Sequence[_Segment]) -> list[float]:
    """The x of each gap between columns, left to right; none for a one-column page.

    Only "narrow" segments (less than 60% of the text width) vote, so a title across the
    columns doesn't hide a gap. Sweeping across the page, a gap is a stretch at least 0.6 em
    wide, with text on both sides, that hardly any narrow segment covers: a few may cross it
    (a short heading centred over the gutter, a figure label), so one of them can't hide it
    either. Most of the page's text must be narrow, and each column must be a real column of
    text (see :func:`_fair_columns`).
    """
    left = min(s.x0 for s in segments)
    right = max(s.x1 for s in segments)
    width = right - left
    if width <= 0:
        return []
    narrow = [s for s in segments if s.x1 - s.x0 < 0.6 * width]
    total = sum(len(s.chars) for s in segments)
    narrow_chars = sum(len(s.chars) for s in narrow)
    if len(narrow) < 6 or narrow_chars < 0.5 * total:
        return []
    size = statistics.median(s.size for s in narrow)
    crossing = max(1, len(narrow) // 25)  # the most narrow segments that may cross a gap
    events = sorted([(s.x0, 1) for s in narrow] + [(s.x1, -1) for s in narrow])
    gutters: list[float] = []
    covered = 0  # how many narrow segments cover the stretch from ``position`` on
    position = left
    start: float | None = None  # where the stretch that few cover began
    seen_text = False
    for x, step in events:
        if x > position:
            if covered > crossing:
                if start is not None and position - start >= 0.6 * size:
                    gutters.append((start + position) / 2)
                start, seen_text = None, True
            elif start is None and seen_text:
                start = position
            position = x
        covered += step
    return _fair_columns(gutters, narrow, left, right)


def _fair_columns(
    gutters: list[float], narrow: Sequence[_Segment], left: float, right: float
) -> list[float]:
    """Drop gutters until every column between them is a real column of text. Each must:

    * be at least half an even share of the text's width wide: with two columns, the gutter
      is in the middle half of the text;
    * hold at least 40% of an even share of the narrow segments' characters. Segments that
      span a gutter are read across it (see :func:`_spans_gutter`), not in a column, so they
      don't count;
    * read as lines of text (see :func:`_holds_lines`), not as the symbols, fractions and
      conditions scattered about display formulas.

    A weak column is merged with its smaller neighbour. And a column of labels, each on the
    baseline of a line in the column after it (speakers' names before their speeches, terms
    before their definitions), is read line by line with that column, not on its own.
    """
    width = right - left
    worded = {id(segment) for segment in narrow if _WORD.search(_segment_text(segment))}
    while gutters:
        columns: list[list[_Segment]] = [[] for _ in range(len(gutters) + 1)]
        for segment in narrow:
            if not _spans_gutter(segment, gutters, width):
                columns[bisect.bisect(gutters, (segment.x0 + segment.x1) / 2)].append(segment)
        edges = [left, *gutters, right]
        chars = [sum(len(segment.chars) for segment in column) for column in columns]
        share = 0.4 / len(columns) * sum(chars)
        weak = [
            n for n, column in enumerate(columns)
            if chars[n] < share
            or edges[n + 1] - edges[n] < 0.5 * width / len(columns)
            or not _holds_lines(column, worded)
        ]  # fmt: skip
        if weak:
            weakest = min(weak, key=lambda n: chars[n])
            if weakest == 0:
                del gutters[0]
            elif weakest == len(gutters) or chars[weakest - 1] <= chars[weakest + 1]:
                del gutters[weakest - 1]
            else:
                del gutters[weakest]
            continue
        labels = [n for n in range(len(gutters)) if _labels(columns[n], columns[n + 1])]
        if not labels:
            break
        del gutters[labels[0]]
    return gutters


def _holds_lines(column: Sequence[_Segment], worded: set[int]) -> bool:
    """Whether a column's segments read as lines of text: three lines or more, set a line
    apart (stacked fractions and limits are closer), with a word of two letters or more in
    at least half of them (the ids in ``worded``)."""
    if 2 * sum(1 for segment in column if id(segment) in worded) < len(column):
        return False
    lines = _group_lines(column)
    if len(lines) < 3:
        return False
    gaps = [above.baseline - below.baseline for above, below in itertools.pairwise(lines)]
    return statistics.median(gaps) >= 0.9 * statistics.median(s.size for s in column)


def _labels(column: Sequence[_Segment], after: Sequence[_Segment]) -> bool:
    """Whether ``column`` holds labels for the lines of text in the column ``after`` it:
    short entries beside longer ones (fewer than TABLE_WORDS words each on average, and
    TABLE_WORDS or more), two in three of them or more on the baseline of a line there.
    Columns of short entries side by side (a list of names set in columns) aren't labels."""

    def words(segments: Sequence[_Segment]) -> float:
        return sum(len(_segment_text(s).split()) for s in segments) / len(segments)

    if words(column) >= TABLE_WORDS or words(after) < TABLE_WORDS:
        return False
    beside = sum(
        1
        for segment in column
        if any(abs(entry.baseline - segment.baseline) < 0.4 * entry.size for entry in after)
    )
    return 3 * beside >= 2 * len(column)


# --- Tables ----------------------------------------------------------------------------------


# A table's cells that are lines of a paragraph beside it (see _paragraph_cells), by id: each
# with the line, off the table's rows, that it runs on into.
type _Lined = dict[int, tuple[_Segment, _Segment]]


def _table_rows(lines: Sequence[_Line], lined: _Lined | None = None) -> list[list[_Segment]]:
    """Rows of a table: three or more rows in a row, each with three or more cells that
    start where the cells of the other rows start.

    The lines of columns that share their baselines line up like that too, so the cells of
    a column of running text (see :func:`_is_running_text`) are never part of a table. The
    rest of the cells are a table if they still make one.

    A line of a paragraph beside a table can fall on one of its rows too, and so be one of
    its cells: one that runs on into the paragraph's next line, off the rows ("The House
    met at 6:30 p.m. and was" beside a roll call's first names, over "called to order by
    the Speaker.": see :func:`_paragraph_cells`). If ``lined`` is given, those cells are put
    in it. They're left in the rows, so the page is laid out as it would be without them,
    and are moved to their paragraphs once its blocks have their roles (see
    :func:`_read_lined`).
    """
    rows = [line.segments for line in lines if len(line.segments) >= 3]
    if len(rows) < 3:
        return []
    runs: list[list[list[_Segment]]] = []
    run: list[list[_Segment]] = []
    for row in rows:
        if run and _lines_up(run[-1], row):
            run.append(row)
            continue
        if len(run) >= 3:
            runs.append(run)
        run = [row]
    if len(run) >= 3:
        runs.append(run)
    tabled = (
        {id(cell) for run in runs for row in run for cell in row} if lined is not None else set()
    )
    page = _PageLines(lines) if lined is not None and runs else None  # built once for all runs
    table: list[list[_Segment]] = []
    for run in runs:
        # each cell's text, read once for both looks at it when looking for a paragraph's lines
        texts = (
            {id(cell): _segment_text(cell) for row in run for cell in row}
            if page is not None
            else None
        )
        prose = _running_text_cells(run, texts)
        if not prose:
            if lined is not None and page is not None and texts is not None:
                lined.update(_paragraph_cells(run, page, tabled, texts))
            table.extend(run)
            continue
        cells = [cell for row in run for cell in row if id(cell) not in prose]
        if cells:
            table.extend(_table_rows(_group_lines(cells)))
    return table


def _lines_up(above: Sequence[_Segment], row: Sequence[_Segment]) -> bool:
    """Whether ``row`` carries on a table's rows from the row ``above`` it: three cells of
    ``above`` or more start where cells of ``row`` start, and ``row`` is less than three of
    its ems under it."""
    size = max(s.size for s in (*above, *row))
    aligned = sum(1 for s in above if any(abs(s.x0 - t.x0) < 0.5 * size for t in row))
    return aligned >= 3 and above[0].baseline - row[0].baseline < 3 * row[0].size


def _same_without(run: Sequence[Sequence[_Segment]], cells: Set[int]) -> bool:
    """Whether the run's rows without ``cells`` are still the same table, row for row (see
    :func:`_table_rows`): each keeps three cells or more, each still lines up with the one
    over it, and no column of them reads as running text."""
    rows = [[cell for cell in row if id(cell) not in cells] for row in run]
    return (
        all(len(row) >= 3 for row in rows)
        and all(
            _lines_up(above, row)
            for above, row, was_above, was in zip(rows, rows[1:], run, run[1:], strict=False)
            if len(above) < len(was_above) or len(row) < len(was)
        )
        and not _running_text_cells(rows)
    )


def _table_columns(rows: Sequence[Sequence[_Segment]]) -> list[list[_Segment]]:
    """The columns of ``rows``, left to right: the cells whose spans across the page overlap.
    Two columns never overlap, so their starts and their ends both go up."""
    columns: list[list[_Segment]] = []
    reach = -math.inf
    for cell in sorted((cell for row in rows for cell in row), key=lambda s: s.x0):
        if columns and cell.x0 < reach:
            columns[-1].append(cell)
        else:
            columns.append([cell])
        reach = max(reach, cell.x1)
    return columns


def _running_text_cells(
    rows: Sequence[Sequence[_Segment]], texts: Mapping[int, str] | None = None
) -> set[int]:
    """The cells (their ids) in the columns of ``rows`` (see :func:`_table_columns`) that
    read as running text. ``texts`` may hold the cells' texts, by id, already read."""
    return {
        id(cell)
        for column in _table_columns(rows)
        if _is_running_text(
            [texts[id(cell)] if texts is not None else _segment_text(cell) for cell in column]
        )
        for cell in column
    }


class _PageLines:
    """A page's lines, top to bottom, indexed for :func:`_paragraph_cells` to find the
    lines under a cell. Built once per page and shared by all its table's runs, so the cost
    of a page grows with its lines, not with its runs times its lines."""

    def __init__(self, lines: Sequence[_Line]) -> None:
        self.lines = lines
        self.heights = [-line.baseline for line in lines]  # going up, as lines go down the page
        self._starts: dict[int, list[float]] = {}  # each line's segments' starts, once needed

    def starts(self, at: int) -> list[float]:
        """The starts of the segments of line ``at``, left to right."""
        x0s = self._starts.get(at)
        if x0s is None:
            x0s = self._starts[at] = [segment.x0 for segment in self.lines[at].segments]
        return x0s


def _paragraph_cells(
    run: Sequence[Sequence[_Segment]],
    page: _PageLines,
    tabled: Set[int],
    texts: Mapping[int, str],
) -> _Lined:
    """The cells of a run's rows that are lines of a paragraph beside the table, not cells
    of it, by id, each with the line it runs on into (see :data:`_Lined`). ``page`` holds
    the lines around the run, top to bottom, ``tabled`` the cells of every run among them,
    and ``texts`` the text of each of the run's cells, by id.

    Such a cell runs its sentence on into the next line under it in its column of the run,
    off the rows: the cell ends in a word a sentence can't stop at (see :data:`_RUNS_ON`:
    "The House met at 6:30 p.m. and was") or in a broken word, after another word, and the
    line under it starts in lowercase ("called to order by the Speaker."). The two are set
    as a paragraph's lines are: in the same type, the lower one's baseline 0.4 to 1.6 ems
    under the cell's, their left edges within 1.5 ems (a first line may be indented), with
    no other cell of the column between them, and the line under the cell lies under its
    column of the run alone (a note under a table, or the paragraph a table cuts, lies
    across its columns). And the rest of the run must be the same table without them, row
    for row, so they're found only where the table is plain without them.

    A table's cells are names, numbers, labels and short entries: they don't end in such a
    word with a line in lowercase right under them. One that does is a cell whose words wrap
    onto the line under it, which is read as text anyway: the cell is read with it.
    """
    columns = _table_columns(run)
    starts = [column[0].x0 for column in columns]  # its cells come sorted by x0
    ends = [max(cell.x1 for cell in column) for column in columns]
    lines = page.lines

    def line_under(cell: _Segment, column: int) -> _Segment | None:
        """The first segment, from the left, that reaches into ``column`` in the nearest line
        0.4 to 1.6 ems under ``cell`` with anything there. Only the nearest PARAGRAPH_LOOKS
        lines under it are looked at."""
        size = cell.size
        first = bisect.bisect_left(page.heights, 0.4 * size - cell.baseline)
        for at in range(first, min(len(lines), first + PARAGRAPH_LOOKS)):
            line = lines[at]
            gap = cell.baseline - line.baseline
            if gap > 1.6 * size:
                return None
            if gap <= 0.4 * size:
                continue
            x0s = page.starts(at)
            begin = max(0, bisect.bisect_left(x0s, starts[column]) - 1)
            for segment in line.segments[begin : bisect.bisect_left(x0s, ends[column])]:
                if segment.x1 > starts[column]:
                    return segment
        return None

    def runs_on_into(cell: _Segment, under: _Segment, column: int) -> bool:
        """Whether ``cell`` runs on into ``under`` as a paragraph's lines do, where ``under``
        is off the rows and lies under ``column`` alone."""
        size = cell.size
        return (
            id(under) not in tabled
            and bisect.bisect_right(ends, under.x0) == column  # it reaches into no column before
            and bisect.bisect_left(starts, under.x1) == column + 1  # nor into one after
            and abs(under.size - size) <= 0.1 * size
            and abs(under.x0 - cell.x0) <= 1.5 * size
            and _first_letter_is_lowercase(_segment_text(under))
        )

    lined: _Lined = {}
    for number, column in enumerate(columns):
        for cell in column:
            text = texts[id(cell)]
            if len(text.split()) < 2 or not _runs_on(text):
                continue
            under = line_under(cell, number)
            if under is not None and runs_on_into(cell, under, number):
                lined[id(cell)] = (cell, under)
    return lined if lined and _same_without(run, lined.keys()) else {}


def _read_lined(blocks: list[_PageBlock], lined: _Lined) -> list[_PageBlock]:
    """A page's ``blocks``, once they have their roles, with each cell in ``lined`` (see
    :func:`_paragraph_cells`) moved out of its table, to be read right before the line it
    runs on into. Every other line stays where it was, and every block keeps its role, the
    line it starts with and the line it ends with, so cleanup joins them all as before. What
    cleanup takes a section for can still change: :func:`_find_chapters` checks that.
    Only a raised 2 or 3 in a line by a moved one can change: with its own line back beside
    it, it may be a unit's power (see :func:`_powers_over_line_ends`).

    If that line is in a paragraph, but not its first line, the cell goes into the
    paragraph, between that line and the one before it. If the line starts a paragraph, the
    cell is read as a paragraph of its own right before it, which carries on the text
    before it if the paragraph did, and which the paragraph carries on (cleanup joins
    them). Put first in the paragraph, it would change how cleanup reads it, and the same
    goes for a heading: one that starts in lowercase is text carried on from a line before
    ("called to order by the Speaker."), but one that starts with a capital, with no text
    under it, may be taken for a title page's and left out.

    A heading's lines are never changed: they make a chapter's title, and how long it is and
    its type decide which headings make it (see :func:`_heading_starts`). So if the line is
    a heading's first, the cell is read as a paragraph of its own right before it, unless
    that would open the page or come right after another heading (they may make one title)
    or a bare numeral (it may number the heading): see :func:`_after_text`. Then, and if
    the line is a heading's other line, the cell stays in its table. So it does if its line
    is in a block that isn't the page's text (see :func:`_is_text`), or if it doesn't lie
    between the two lines it would go between.
    """
    if not lined:
        return blocks
    partners: dict[int, list[_Segment]] = {}
    for cell, partner in lined.values():
        partners.setdefault(id(partner), []).append(cell)
    moved: set[int] = set()
    result: list[_PageBlock] = []
    for block in blocks:
        if not _is_text(block) or not any(
            id(segment) in partners for line in block.lines for segment in line.segments
        ):
            result.append(block)
            continue
        heading = block.role is Role.HEADING
        read: list[_Line] = []
        opening: list[_Segment] = []  # cells that run on into the line the block starts with
        for number, line in enumerate(block.lines):
            cells = sorted(
                (cell for segment in line.segments for cell in partners.get(id(segment), ())),
                key=lambda cell: (-cell.baseline, cell.x0),
            )
            if number == 0:
                opening = cells
            elif cells and not heading and block.lines[number - 1].baseline > cells[0].baseline:
                read.extend(_make_line([cell]) for cell in cells)
                moved.update(id(cell) for cell in cells)
            read.append(line)
        if opening and (not heading or _after_text(result)):
            lines = [_make_line([cell]) for cell in opening]
            _power_over_line_end(lines[-1], block.lines[0])  # "12-", then "in² across"
            continues = block.continues and not heading
            result.append(_PageBlock(lines, block.page, block.unit, continues=continues))
            moved.update(id(cell) for cell in opening)
        block.lines = read
        result.append(block)
    for block in result:
        if block.role is Role.TABLE and moved:
            block.lines = [
                _make_line([cell for cell in line.segments if id(cell) not in moved])
                if any(id(cell) in moved for cell in line.segments)
                else line
                for line in block.lines
            ]
    return result


def _is_text(block: _PageBlock) -> bool:
    """Whether a block is the page's text, a paragraph or a heading: not a table, a note, a
    caption, a sidenote, a page header or footer, or text read out of place."""
    return (
        block.role in (Role.BODY, Role.HEADING)
        and block.band is None
        and not block.sidenote
        and not block.out_of_place
        and not block.furniture
    )


def _after_text(before: Sequence[_PageBlock]) -> bool:
    """Whether a paragraph can be read right before a heading after the page's blocks
    ``before``: something other than a page header comes before it on the page, and the
    nearest such block is neither a heading, which might make one title with it, nor a bare
    numeral, which might be its number (see :func:`_numbers_title`)."""
    last = next((block for block in reversed(before) if block.band is None), None)
    return last is not None and last.role is not Role.HEADING and not _is_bare_numeral(last)


def _runs_on(text: str) -> bool:
    """Whether a line of text can't end its sentence: it ends in a word broken over the line,
    or in a word a sentence can't stop at (see :data:`_RUNS_ON`), with nothing after it."""
    text = _MARKER_SPAN.sub("", text).rstrip()
    words = text.split()
    return bool(words) and (_BROKEN_WORD.search(text) is not None or words[-1] in _RUNS_ON)


def _is_running_text(cells: Sequence[str]) -> bool:
    """Whether a column of cells reads as running text rather than a column of a table:
    TABLE_WORDS words a cell or more, and two in five cells or more that end a sentence or
    clause, break a word at the end, or start in lowercase (carrying on the cell above)."""
    if not cells:
        return False
    words = sum(len(cell.split()) for cell in cells) / len(cells)
    running = sum(
        1 for cell in cells
        if _CLAUSE_END.search(cell) or cell.endswith(("-", "­"))
        or _first_letter_is_lowercase(cell)
    )  # fmt: skip
    return words >= TABLE_WORDS and running >= 0.4 * len(cells)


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


# --- Blocks ----------------------------------------------------------------------------------


def _column_blocks(
    segments: Sequence[_Segment], page: int, unit: int, lined: _Lined
) -> list[_PageBlock]:
    """One column's blocks, with a table inside the column (if it has one) in its place. Its
    cells that are lines of a paragraph go in ``lined``, to be moved (see
    :func:`_read_lined`)."""
    lines = _group_lines(segments)
    rows = _table_rows(lines, lined)
    if not rows:
        return _unit_blocks(lines, page, unit)
    tabled = {id(cell) for row in rows for cell in row}
    blocks = _unit_blocks(_group_lines([s for s in segments if id(s) not in tabled]), page, unit)
    table_top = rows[0][0].baseline
    at = next(
        (n for n, block in enumerate(blocks) if block.lines[0].baseline < table_top), len(blocks)
    )
    blocks.insert(at, _table_block(rows, page, unit))
    return blocks


def _unit_blocks(lines: Sequence[_Line], page: int, unit: int) -> list[_PageBlock]:
    """Split one column's lines into blocks (paragraphs, headings, footnotes)."""
    if not lines:
        return []
    # The column's edges are where its text in the main type size starts and ends, so a
    # wider heading or a stray line of small print beside it doesn't move them.
    sizes: Counter[float] = Counter()
    for line in lines:
        sizes[round(line.size, 1)] += len(line.text)
    main_size = max(sizes.items(), key=lambda item: (item[1], item[0]))[0]
    main = [line for line in lines if abs(line.size - main_size) <= 0.1 * main_size]
    left = min(line.x0 for line in main)
    right = max(line.x1 for line in main)
    pitches = [
        a.baseline - b.baseline
        for a, b in itertools.pairwise(lines)
        if abs(a.size - b.size) <= 0.1 * a.size and a.baseline > b.baseline
    ]
    pitch = statistics.median(pitches) if pitches else 1.25 * lines[0].size
    # Justified text: most lines end where the next one does, so a line that ends short
    # ended its paragraph (or was broken on purpose).
    ends = [abs(a.x1 - b.x1) <= 0.5 * a.size for a, b in itertools.pairwise(lines)]
    justified = bool(ends) and sum(ends) >= 0.5 * len(ends)
    # Verse: most lines end where the next line's first word would still have fitted, so
    # they're all broken on purpose, and a short one doesn't end a paragraph (a stanza).
    fitted = [
        a.x1 + 0.3 * a.size + _first_word_width(b) < right
        for a, b in itertools.pairwise(lines)
        if b.x0 <= left + 0.8 * b.size and 0 < a.baseline - b.baseline <= 1.4 * pitch
    ]
    verse = not justified and 2 * sum(fitted) > len(fitted)
    # Paragraphs marked by an indented first line (a full line, with a flush one under it)
    # aren't set flush, so a short line in them doesn't end one.
    indents = any(
        left + 0.8 * a.size < a.x0 < left + INDENT_EMS * a.size
        and a.x1 >= right - 2.5 * a.size
        and b.x0 <= left + 0.8 * b.size
        and abs(a.size - b.size) <= 0.1 * a.size
        and 0 < a.baseline - b.baseline <= 1.4 * pitch
        for a, b in itertools.pairwise(main)
    )
    narrow = _narrower_lines(lines, left, pitch)
    blocks: list[_PageBlock] = []
    current: list[_Line] = []
    for line in lines:
        if current and _starts_block(
            current,
            line,
            pitch,
            left,
            right,
            justified=justified,
            verse=verse,
            flush=not indents,
            narrower=id(line) in narrow,
        ):
            blocks.append(_PageBlock(current, page, unit))
            current = []
        current.append(line)
    if current:
        blocks.append(_PageBlock(current, page, unit))
    blocks = _join_captions(blocks, left, right, main_size)
    for number, block in enumerate(blocks):
        first = block.lines[0]
        flush = first.x0 <= left + 0.8 * first.size
        lowercase = _first_letter_is_lowercase(_text_without_labels(first))
        block.continues = (
            flush
            and not block.out_of_place
            and (lowercase or (number == 0 and not _labelled(first)))
        )
        # A short centred title over flush text (in body type, with no space or indent to
        # set it apart) is a heading; not a caption ("Fig. 3."), a formula, or the end of a
        # centred paragraph (it would start in lowercase). The text under it is in its own
        # type: a centred line over a bigger heading is a running head ("THE FOUR MILLION 1"
        # over "CHAPTER I.").
        following = blocks[number + 1].lines[0] if number + 1 < len(blocks) else None
        text = block.text
        block.centred = (
            following is not None
            and following.x0 <= left + 0.8 * following.size
            and abs(following.size - first.size) <= 0.1 * first.size
            and len(block.lines) <= 3
            and all(_is_centred(line, left, right) for line in block.lines)
            and len(text.split()) <= 12
            and _TITLE_WORD.search(text) is not None
            and _FORMULA.search(text) is None
            and not text.endswith((",", ";"))
            and not lowercase
            and not is_caption(text)
        )
    return blocks


def _starts_block(
    current: Sequence[_Line],
    line: _Line,
    pitch: float,
    left: float,
    right: float,
    *,
    justified: bool,
    verse: bool,
    flush: bool,
    narrower: bool,
) -> bool:
    """Whether ``line`` starts a new block after the lines in ``current``.

    Paragraphs set ``flush``, with no space between them (as browsers print web pages), are
    told apart by their last line: one that ends a sentence well short of the right edge,
    where text is justified, or (in ragged text) short enough that the next line's first
    word would have fitted on it. Not in ``verse``, where every line is broken like that,
    and not where paragraphs start with an indent.

    A line set ``narrower`` than the column (see :func:`_narrower_lines`), as beside a
    figure, ends short of the column's edge, and so does the line above it: that doesn't
    make each one a paragraph.
    """
    previous = current[-1]
    size = max(previous.size, line.size)
    if abs(previous.size - line.size) > 0.12 * size or line.text.startswith(MARKER_START):
        return True  # a change of type size, or a footnote starting with its marker
    if _labelled(line) and not (
        _SENTENCE_END.search(_MARKER_SPAN.sub("", previous.text)) is None
        and _first_letter_is_lowercase(_text_without_labels(line))
    ):
        return True  # a label in the margin before the line, like a speaker's name
    gap = previous.baseline - line.baseline
    if gap > 1.4 * max(pitch, previous.size) + 1 or gap < -0.5 * size:
        return True
    indented = line.x0 > left + 0.8 * size
    if indented and line.x0 > previous.x0 + 0.8 * size:
        return True  # an indented first line after a full one
    if indented and not narrower and previous.x1 < right - 2.5 * size:
        return True  # an indented line after a short one: one-line paragraphs, dialogue
    if not indented and _is_centred(previous, left, right):
        return True  # flush text after a centred title
    # Where the paragraph's lines end: its own, once it has two (so text set narrower beside
    # a figure isn't all short), else the column's.
    edge = max(line.x1, *(before.x1 for before in current)) if len(current) > 1 else right
    if (
        flush
        and not indented
        and previous.x1 < edge - 2.5 * size
        and (justified or (not verse and previous.x1 + 0.3 * size + _first_word_width(line) < edge))
        and _SENTENCE_END.search(_MARKER_SPAN.sub("", previous.text))
    ):
        return True  # paragraphs set flush with no space between them: a short line ends one
    # Back to the margin after indented lines that weren't a first-line indent (a quote).
    return len(current) > 1 and line.x0 < previous.x0 - 0.8 * size


def _narrower_lines(lines: Sequence[_Line], left: float, pitch: float) -> set[int]:
    """The lines (by id) of text set narrower than the column, as beside a figure: three
    lines or more in a row, a line apart and in one size, all starting further in than a
    paragraph's first line is indented (INDENT_EMS) and level with each other (the first
    may be indented from the rest). Centred lines, each starting somewhere else, aren't."""
    narrow: set[int] = set()
    run: list[_Line] = []

    def finish() -> None:
        if len(run) >= 3:
            edge = statistics.median(line.x0 for line in run[1:])
            level = [line for line in run[1:] if abs(line.x0 - edge) <= 0.5 * line.size]
            if len(level) == len(run) - 1:
                narrow.update(id(line) for line in level)

    for line in lines:
        deep = line.x0 >= left + INDENT_EMS * line.size
        follows = bool(run) and (
            abs(run[-1].size - line.size) <= 0.1 * line.size
            and 0 < run[-1].baseline - line.baseline <= 1.4 * pitch
        )
        if deep and follows:
            run.append(line)
            continue
        finish()
        run = [line] if deep else []
    finish()
    return narrow


def _join_captions(
    blocks: Sequence[_PageBlock], left: float, right: float, main_size: float
) -> list[_PageBlock]:
    """Give each caption ("Figure 1: …") a block of its own lines and no more: the captions
    rule in cleanup leaves out the whole block that starts with the label.

    A caption takes the lines after it one at a time, only while its own words show it
    isn't finished (see :func:`_caption_goes_on`): the next line in its block, then the
    first line of the next block (a centred caption's shorter second line is indented from
    its first, so it starts a block of its own). The first line that doesn't carry it on,
    and every line after it, are read, in the block they were in. So lines grouped with a
    caption, like verse set level or flush under it, or text set flush under it, aren't
    left out with it. A block that isn't a caption as a whole (over CAPTION_MAX_WORDS) is
    read whole by cleanup, so it stays as it is.

    The caption starts with as few of its block's lines as cleanup takes for a caption on
    their own: the first, or, for a bracketed "[Illustration: …]" that wraps, every line up
    to the closing bracket (cleanup only takes a bracketed caption whole).

    A caption is out of place in the text (``out_of_place``), and so are the lines it leaves
    when they may be its tail: where it didn't end a sentence ("a jar from one of the
    shelves…" under "Figure 3: Alice … takes"). They don't carry on the paragraph before
    the figure, and a paragraph the figure cut ("…the sides of the well, and" over "noticed
    that…") is joined past them, and they're read after it (the caption only if captions
    are read). The lines under a caption that ended a sentence ("Fig. 26.") aren't its: they
    may carry on the paragraph before it ("…In" over "each of the two triangles…")."""
    edges = (left, right)
    result: list[_PageBlock] = []
    queue = list(reversed(blocks))  # popped from the end: in reading order
    while queue:
        block = queue.pop()
        if not is_caption(block.text):
            result.append(block)
            continue
        # The caption's own lines must be a caption to cleanup, or it would read them: a
        # bracketed "[Illustration: …" is one only with its closing "]".
        start = next(
            size
            for size in range(1, len(block.lines) + 1)
            if is_caption(join_lines(line.text for line in block.lines[:size]))
        )
        caption, rest, holder = block.lines[:start], block.lines[start:], block
        while True:
            while rest and _caption_goes_on(caption, rest[0], edges, main_size, grouped=True):
                caption.append(rest.pop(0))
            if rest or not queue:
                break
            after = queue[-1]
            if not _caption_goes_on(caption, after.lines[0], edges, main_size, grouped=False):
                break
            queue.pop()
            caption.append(after.lines[0])
            rest, holder = after.lines[1:], after
        # The caption is out of place in the text: a paragraph the figure cut is joined
        # past it (see cleanup._join_fragments). So are the lines it leaves, if they may be
        # its tail: it didn't end a sentence.
        result.append(replace(block, lines=caption, out_of_place=True))
        if rest:
            tail = _CAPTION_ENDED.search(_MARKER_SPAN.sub("", caption[-1].text).rstrip()) is None
            queue.append(replace(holder, lines=rest, out_of_place=tail))  # read, as its block
    return result


def _caption_goes_on(
    caption: Sequence[_Line],
    line: _Line,
    edges: tuple[float, float],
    main_size: float,
    *,
    grouped: bool,
) -> bool:
    """Whether ``line`` is the next line of the caption whose lines so far are ``caption``,
    in a column whose text runs between ``edges`` in ``main_size`` type. ``grouped`` is
    whether the caption's last line and ``line`` are in one block.

    Where a line sits can't tell whether it's the caption's: a line set right under a
    caption, in its type, may be the page's own (verse, a motto, the rest of a paragraph a
    figure cut), however the caption ends (a bare label, "Plate IV.", a line across half the
    column or all of it) and whatever the lines' lengths (verse whose lines are about as long
    as each other, as pentameter's are, wraps like a paragraph), and a line joined to a
    caption is left out with it. So only the caption's own words carry it on: its last line
    ends in a word broken in two or in a word that can't end a caption ("the", "of", "and":
    see :func:`_goes_on`). Nothing about the line under it is enough, not even a lowercase
    start (a poem's first line may have one). A caption that wraps anywhere else, even one
    set like a paragraph across the column or in a narrow box beside a figure, has the rest
    read on its own, out of place: doubtful lines read rather than verse or text lost.

    Then a caption set flush with the column's left edge goes on to the line flush under it
    in its block. Any other (a centred caption, or a line the caption's block didn't take)
    goes on only as :func:`_carries_caption` says. A line that starts a caption of its own
    ("Figure 2: …") never carries on the one above, whatever that ends in: it's the next
    caption, and takes its own lines."""
    last = caption[-1]
    if is_caption(line.text) or not _goes_on(last.text):
        return False
    left = edges[0]
    if grouped and last.x0 <= left + 0.8 * last.size:
        return line.x0 <= left + 0.8 * line.size
    return _carries_caption(caption, line, edges, main_size)


def _carries_caption(
    caption: Sequence[_Line], line: _Line, edges: tuple[float, float], main_size: float
) -> bool:
    """Whether ``line``, right under a caption whose lines so far are ``caption`` and whose
    words go on (see :func:`_caption_goes_on`), carries it on, in a column whose text runs
    between ``edges`` in ``main_size`` type, where the caption isn't set flush or ``line``
    isn't in its block.

    The line must be in the caption's type size, right under it (a line apart, no more),
    and clear of the column's left edge (text set flush there is the column's own, even in
    lowercase), and either centred under the caption's last line or under a caption set
    smaller than the text. And the two together must still be a caption to cleanup, or
    cleanup would read the caption too. Only the line joins: the lines after it join only
    while each carries the caption on in turn."""
    left, right = edges
    last = caption[-1]
    size = last.size
    centred = (
        last.x0 > left + 0.8 * size
        and last.x1 < right - 0.8 * size
        and abs((line.x0 + line.x1) - (last.x0 + last.x1)) <= 2 * size
    )
    return (
        is_caption(join_lines(before.text for before in caption))
        and is_caption(join_lines(before.text for before in (*caption, line)))
        and abs(line.size - size) <= 0.1 * size
        and 0 < last.baseline - line.baseline <= 1.6 * size
        and line.x0 > left + 0.8 * line.size
        and (centred or size < 0.95 * main_size)
    )


def _goes_on(text: str) -> bool:
    """Whether a caption's line can't be its last: it ends in a word broken over the line
    (a hyphen right after a letter or digit: not a dash set apart, " -" or "--") or in a
    word that always has more after it ("the", "of", "and": see :data:`_CAPTION_GOES_ON`)."""
    text = _MARKER_SPAN.sub("", text).rstrip()
    if _BROKEN_WORD.search(text):
        return True
    words = text.split()
    return bool(words) and words[-1] in _CAPTION_GOES_ON


def _labelled(line: _Line) -> bool:
    """Whether a line of text starts with a label in the margin (see :func:`_margin`)."""
    return line.segments[0].label and not all(segment.label for segment in line.segments)


def _text_without_labels(line: _Line) -> str:
    """The line's own text, without the labels in the margin beside it."""
    text = [segment for segment in line.segments if not segment.label]
    if not text or len(text) == len(line.segments):
        return line.text
    return _line_text(text, line.size, line.baseline)


def _first_word_width(line: _Line) -> float:
    """How wide the line's first word is (after a label in the margin, if it has one)."""
    return _word_width(next((s for s in line.segments if not s.label), line.segments[0]).chars)


def _word_width(chars: Sequence[_Char]) -> float:
    """How wide the first word in a run of characters is."""
    end = chars[0].x1
    for before, char in itertools.pairwise(chars):
        if char.space_before or _gap(before, char):
            break
        end = char.x1
    return end - chars[0].x0


def _is_centred(line: _Line, left: float, right: float) -> bool:
    """Whether a line is centred between ``left`` and ``right``, well clear of both (more
    than a paragraph indent) and not broken at a hyphen."""
    before, after = line.x0 - left, right - line.x1
    return (
        min(before, after) > 3 * line.size
        and abs(before - after) <= max(1.5 * line.size, 0.05 * (right - left))
        and not line.text.endswith(("-", "\u00ad", "\u2010"))
    )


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


type _Chapters = tuple[RawChapter, ...]


def _find_chapters(
    document: Any, pages: Sequence[_Page], body: float, title: str, authors: tuple[str, ...]
) -> tuple[_Chapters, list[int]]:
    """The document's chapters, and the pages that lost their text (see :func:`_lost_pages`).

    A paragraph's line that is a table's cell is moved to its paragraph (see
    :func:`_read_lined`), but never at the cost of other text. Cleanup judges a section by
    its lines, a table's rows too: with the paragraph's line gone from its end, a row of
    numbers ends like an index's line ("Gerry 69 5 236"), and one such row more can get a
    whole section left out as an index. So the document is also read with every cell left
    in its table, and cleaned both ways. If a chapter loses anything that way (see
    :func:`_chapters_worse_off`), the cells on its pages stay in their tables. If text is
    still lost, or can't be compared, they all do.
    """
    plain = _lay_out(document, pages, body, frozenset())
    moving = {page.index for page in pages if page.lined}
    for _ in range(MOVE_TRIES):
        if not moving:
            break
        moved = _lay_out(document, pages, body, moving)
        if moved == plain:
            break
        worse = _chapters_worse_off(
            *(Book(title, authors, None, (), raw=chapters) for chapters, _ in (plain, moved))
        )
        if worse is None:
            break
        if not worse:
            return moved
        kept = {block.page for index in worse for block in plain[0][index].blocks}
        if moving.isdisjoint(kept):
            break
        moving -= kept
    return plain


def _chapters_worse_off(before: Book, after: Book) -> list[int] | None:
    """The chapters (their indices) of the book as read ``before`` some lines were moved that
    lose something in the book as read ``after``. Either the default cleanup no longer speaks
    all their letters and digits in the same order, or cleanup with every switch off now takes
    them for front or back matter (with a table's rows read, it can judge a chapter otherwise).
    None if the two don't have the same chapters."""
    if [chapter.title for chapter in before.raw] != [chapter.title for chapter in after.raw]:
        return None
    spoken = zip(spoken_by_chapter(before), spoken_by_chapter(after), strict=True)
    everything = CleanupOptions.keep_everything()
    kinds = zip(
        matter_by_chapter(before, everything), matter_by_chapter(after, everything), strict=True
    )
    return [
        index
        for index, ((said, says), (was, now)) in enumerate(zip(spoken, kinds, strict=True))
        if (was is None and now is not None) or not _says_all(says, said)
    ]


def _says_all(text: str, other: str) -> bool:
    """Whether every letter and digit of ``other`` is in ``text``, in the same order."""
    if text == other:
        return True
    letters = filter(str.isalnum, text)
    return all(letter in letters for letter in filter(str.isalnum, other))


def _lay_out(
    document: Any, pages: Sequence[_Page], body: float, moving: Set[int]
) -> tuple[_Chapters, list[int]]:
    """The document's chapters, and the pages that lost their text, with the paragraphs' lines
    on the tables' rows of the pages ``moving`` moved to their paragraphs (see
    :func:`_find_chapters`)."""
    if any(page.lined for page in pages):
        pages = _copies(pages)  # it's laid out more than once
    blocks, bookmarked, contents = _numbered(document, pages, body, moving)
    lost = _lost_pages(pages, blocks)
    starts = _outline_starts(bookmarked, blocks, body)
    starts = starts or _heading_starts(blocks, body, contents, len(pages))
    blocks, starts = _without_gutenberg_boilerplate(blocks, starts)
    return _assemble(blocks, starts, pages, body), lost


def _numbered(
    document: Any, pages: Sequence[_Page], body: float, moving: Set[int]
) -> tuple[list[_PageBlock], list[_Start], set[int]]:
    """The document's blocks with their roles (see :func:`_classify`) and its sections' numbers
    told from its page numbers (see :func:`_number_sections`), with where its bookmarks point
    and which of its pages are contents pages."""
    blocks = _classify(pages, body, moving)
    bookmarked = _bookmark_starts(document, pages, blocks)
    contents = _contents_pages(blocks, len(pages))
    chapter_starts = {start.block for start in bookmarked}
    _number_sections(blocks, body, chapter_starts, contents, len(pages))
    return blocks, bookmarked, contents


def _classify(pages: Sequence[_Page], body: float, moving: Set[int]) -> list[_PageBlock]:
    """Give every block its role, and return them all in reading order. On the pages
    ``moving``, a paragraph's lines that were a table's cells are moved into it only then, so
    every block has the role it would have with them in their table (see
    :func:`_read_lined`)."""
    unfinished_note = False  # the last page's last footnote ran on to this page
    result: list[_PageBlock] = []
    for page in pages:
        _powers_over_line_ends(page)
        if page.labelled:
            # The layout model already found the headers, footers and footnotes.
            unfinished_note = False
        else:
            for block in page.blocks:
                big = block.size > HEADING_RATIO * body
                if block.band is not None and big and not block.running:
                    block.band = None  # big text at the top of a page is a heading
            unfinished_note = _mark_footnotes(page, body, unfinished_note)
        for block in page.blocks:
            if block.sidenote or block.running:
                continue
            if block.role is Role.BODY and _is_heading(block, body):
                block.role = Role.HEADING
        if page.index in moving:
            page.blocks = _read_lined(page.blocks, page.lined)
            _powers_over_line_ends(page)  # again: the lines moved are by other lines now
        _settle_raised(page)
        result.extend(page.blocks)
    _powers_over_block_ends(result)
    if any(block.running for block in result):
        # Cleanup counts a head's copies, and two of three aren't enough for it when the first
        # is read as the title. This one is known to be a head.
        found = find_furniture([RawChapter("", tuple(_block(block) for block in result))])
        numbers = {number for _, number in found}
        for number, block in enumerate(result):
            block.furniture |= block.running and number not in numbers
    return result


def _number_sections(
    blocks: Sequence[_PageBlock],
    body: float,
    chapter_starts: Set[int],
    contents: Set[int],
    pages: int,
) -> None:
    """Make the headers that may be section numbers (see :func:`_is_section_number`) headings
    when they are. ``chapter_starts`` are the blocks bookmarks point at, and ``contents`` and
    ``pages`` tell which headings start chapters (see :func:`_starts_chapter`).

    The bare numerals on lines of their own, wherever on their pages those are, make two
    kinds of count: the chapters' numbers, each set right over its chapter's title ("II" over
    "THE COMB"), which count through the book, and the section numbers inside each chapter,
    which count afresh from each chapter's start (a heading that starts a chapter, by the
    same rule as :func:`_heading_starts`, a chapter's number, or a block a bookmark points
    at). A header numeral counts when it carries on its count ("III" after "II", or "I" to
    start one), neither the numeral before it nor the one after is the same again, and
    another numeral counts with it, before or after it: a run of numbers is two or more, so
    a lone "I" isn't one.

    A section number stays in its chapter as a heading of its own, as one in the middle of a
    page does, and never starts a chapter: a story's sections aren't the book's chapters. A
    numeral that doesn't count stays a header, which cleanup removes as a page number, and
    breaks the count: the letters of an index ("C", "D", "M"), or a running head that repeats
    the chapter's number ("I", "I", "II", "II"), or gives it once in a short chapter ("I" in
    the first chapter, "II" in the second).
    """
    chapter_numbers: list[_PageBlock] = []
    sections: list[list[_PageBlock]] = [[]]  # each chapter's numerals
    opens = [_starts_chapter(blocks, index, body, contents, pages) for index in range(len(blocks))]
    for index, block in enumerate(blocks):
        following = blocks[index + 1] if index + 1 < len(blocks) else None
        numeral = block.section or _is_bare_numeral(block)
        numbers_chapter = numeral and (
            opens[index]
            or (
                following is not None
                and (index + 1 in chapter_starts or opens[index + 1])
                and _over_title(block, following, body)
            )
        )
        if index in chapter_starts or numbers_chapter or opens[index]:
            sections.append([])
        if numbers_chapter:
            chapter_numbers.append(block)
        elif numeral:
            sections[-1].append(block)
    for numerals in (chapter_numbers, *sections):
        _count_numerals(numerals)


def _count_numerals(numerals: Sequence[_PageBlock]) -> None:
    """Make the header numerals in one count headings when they count on (see
    :func:`_number_sections`). The numerals in the text always count."""
    values = [roman_value(block.text.rstrip(".")) for block in numerals]
    counted = [not block.section for block in numerals]
    count = 0  # the last numeral that counted
    for number, (block, value) in enumerate(zip(numerals, values, strict=True)):
        if block.section:
            again = any(
                0 <= other < len(numerals) and values[other] == value
                for other in (number - 1, number + 1)
            )
            if value not in (1, count + 1) or again:
                count = 0
                continue
            counted[number] = True
        count = value

    def runs_on(earlier: int, later: int) -> bool:
        return (
            earlier >= 0
            and later < len(numerals)
            and counted[earlier]
            and counted[later]
            and values[later] == values[earlier] + 1
        )

    for number, block in enumerate(numerals):
        if not block.section:
            continue
        if counted[number] and (runs_on(number - 1, number) or runs_on(number, number + 1)):
            block.band, block.role = None, Role.HEADING
        else:
            block.section = False


def _starts_chapter(
    blocks: Sequence[_PageBlock], index: int, body: float, contents: Set[int], pages: int
) -> bool:
    """Whether ``blocks[index]`` is a heading that starts a chapter in a PDF without bookmarks:
    one in type noticeably larger than the body, or a "Chapter N" line ("CHAPTER I.", even at
    the top of a page in body type), unless that line is an entry on a contents page (one of
    ``contents``, see :func:`_contents_pages` and :func:`_is_contents_entry`). ``pages`` is
    the PDF's number of pages. The section numbers count afresh from the same headings (see
    :func:`_number_sections`), so they agree with the chapters."""
    block = blocks[index]
    return block.role is Role.HEADING and (
        block.size >= CHAPTER_RATIO * body
        or (
            is_chapter_heading(block.text)
            and not (block.page in contents and _is_contents_entry(blocks, index, pages))
        )
    )


def _is_bare_numeral(block: _PageBlock) -> bool:
    """Whether a block in the text (not a page's header or footer) is a bare roman numeral on a
    line of its own ("II", "II."): a section's number, or a chapter's over its title."""
    return (
        block.band is None
        and block.role in (Role.BODY, Role.HEADING)
        and not block.sidenote
        and len(block.lines) == 1
        and _SECTION_NUMBER.fullmatch(block.text) is not None
    )


def _is_heading(block: _PageBlock, body: float) -> bool:
    if len(block.lines) > 4 or len(block.text) > 200:
        return False
    if block.size >= HEADING_RATIO * body or block.centred:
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
    and starts in lowercase (mid-sentence). Every block after the first note is a note too;
    one whose label runs into its first word ("2The…") starts a note of its own only where a
    raised marker with that number confirms it, and otherwise carries on the note before it.
    A confirmed run-in label is put in marker brackets (see :func:`_mark_run_in_label`), so
    cleanup knows it for a label. A sidenote from the margin is never a footnote: it's read
    where it was put (see :func:`_place_sidenotes`).
    """
    last_note: _PageBlock | None = None
    units: dict[int, list[_PageBlock]] = {}
    for block in page.blocks:
        if block.band is None and block.role is Role.BODY and not block.sidenote:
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
            # previous page). So does one whose label runs into its first word, unless a
            # raised marker confirms it: "3Com…" keeps its number, not stripped as a label.
            label = _note_label(block)
            block.continues = label is None or (_run_in(block) and label[0] not in markers)
            if not block.continues and _run_in(block):
                _mark_run_in_label(block)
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

    A label run into its first word (see :func:`_run_in`) is weaker still: it may be a word
    of the text ("3Com sold…", "100Mbit links…", "1A Baker Street", "2I and 2J"). Only a
    raised marker with its number in the text confirms one, as LibreOffice's notes have: a
    rule isn't enough, and a raised number that may be an exponent never is ("2The" under
    "a²"). Without one, the line is read whole, its number too.
    """
    markers, maybes = raised

    def ruled(index: int) -> bool:
        over = foot[index - 1].lines[-1] if index else above
        return _ruled(foot[index], over, left, rules)

    def pointed_at(block: _PageBlock) -> bool:
        label = _note_label(block)
        if label is None or label[1] or label[0] in markers:
            return True
        return label[0] in maybes and not _run_in(block)

    def is_note(index: int) -> bool:
        label = _note_label(foot[index])
        if label is None:
            return False
        if label[1] or label[0] in markers:
            return True
        if _run_in(foot[index]):
            return False  # only a raised marker confirms a label run into its word
        if ruled(index):
            return True
        return label[0] in maybes and all(map(pointed_at, foot[index:]))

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


def _run_in(block: _PageBlock) -> bool:
    """Whether a block's plain label runs straight into its first word ("1The…", "1“The…",
    "1A…": see :data:`_PLAIN_LABEL`), not set apart by a space, a stop or a bracket."""
    plain = _PLAIN_LABEL.match(block.lines[0].text)
    return plain is not None and plain.end() == plain.end(1)


def _mark_run_in_label(block: _PageBlock) -> None:
    """Put a note's own label that runs into its first word ("1The…"), which a raised marker
    in the text confirmed, in marker brackets, as a raised label is. Cleanup takes a number
    run into a word for a label only in them: unmarked, "3Com…" keeps its number."""
    line = block.lines[0]
    plain = _PLAIN_LABEL.match(line.text)
    if plain is None:
        return
    start, end = plain.span(1)
    line.text = f"{line.text[:start]}{MARKER_START}{plain[1]}{MARKER_END}{line.text[end:]}"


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
    its text points at that note already, else exponents. A sidenote isn't a note here: a
    number it opens with ("2 dollars a week") may be its text, and taken for a label it
    would turn "x² then" into "x then". Nor does a label run into its note's first word
    ("2The…") make one a marker: only a raised marker confirms such a label (see
    :func:`_first_note`), so under a note it may be the text's own ("3Com…"), and "a²"
    keeps its exponent.

    A raised letter that ends an abbreviation ("Mʳ Darcy", "XIXᵉ siècle") is part of its word,
    unless one of the page's notes has that label."""
    labels = {
        label[0]
        for block in page.blocks
        if block.role is Role.FOOTNOTE
        and not _run_in(block)
        and (label := _note_label(block)) is not None
    } - {
        key
        for block in page.blocks
        if block.role is not Role.FOOTNOTE
        for line in block.lines
        for match in _MARKER.finditer(line.text)
        for key in _marker_keys(match.group(1))
    }
    notes = _notes(page.blocks)

    def settle(match: re.Match[str]) -> str:
        run = match.group(1)
        if run in labels and _UNIT_POWER_AFTER.match(match.string, match.end()) is None:
            return f"{MARKER_START}{run}{MARKER_END}"
        return f"^{run}"  # also before a unit and its power: "10³ m²"

    def ending(match: re.Match[str]) -> str:
        return match.group(0) if match.group(2) in notes else match.group(1) + match.group(2)

    for block in page.blocks:
        for line in block.lines:
            if MARKER_START in line.text:
                line.text = _RAISED_ENDING.sub(ending, line.text)
            if _MAYBE_START in line.text:
                line.text = _MAYBE.sub(settle, line.text)


def _notes(blocks: Iterable[_PageBlock]) -> set[str]:
    """The labels of the footnotes in ``blocks``."""
    found = (_note_label(block) for block in blocks if block.role is Role.FOOTNOTE)
    return {label[0] for label in found if label is not None}


# --- Chapters --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Start:
    """A chapter starts at ``block`` (an index into the document's blocks)."""

    block: int
    title: str
    title_blocks: int = 0  # how many blocks from ``block`` on make up the title
    from_outline: bool = False
    marked: str = ""  # the title with its notes' markers, if it has any


def _bookmark_starts(
    document: Any, pages: Sequence[_Page], blocks: Sequence[_PageBlock]
) -> list[_Start]:
    """Where the PDF's bookmarks (the top levels) point: the blocks their chapters start at,
    in the bookmarks' order."""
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
        top = _destination_top(destination, pages[int(page)])
        target = _block_at(int(page), top, first_on_page, blocks)
        if target is not None:
            starts.append(_Start(target, title, from_outline=True))
    return starts


def _outline_starts(
    bookmarked: Sequence[_Start], blocks: Sequence[_PageBlock], body: float
) -> list[_Start]:
    """Chapter starts from the PDF's bookmarks (see :func:`_bookmark_starts`), if it has at
    least two usable ones. A chapter's number set right over the point its bookmark gives
    ("II" over "THE COMB", with the bookmark at the title) starts the chapter too, so it isn't
    read in the one before."""
    targets = {start.block for start in bookmarked}
    starts = [
        _Start(start.block - 1, start.title, from_outline=True)
        if start.block > 0
        and start.block - 1 not in targets
        and _numbers_title(blocks[start.block - 1], blocks[start.block], body)
        else start
        for start in bookmarked
    ]
    if len({start.block for start in starts}) < 2:
        return []
    return sorted(starts, key=lambda start: start.block)  # stable: same block keeps its order


def _destination_top(destination: Any, page: _Page) -> float | None:
    """How high up ``page``, as it's shown, a bookmark points, or None for the page's top.

    The destination is a point in the page's own space, as drawn (as the PDF spec has it, and
    as hyperref writes it), so it's turned the way the page is. On a page turned a quarter (a
    pdflscape landscape page) how far down it's shown is the point's x, so a destination that
    gives only a y (FitH) can't say.
    """
    try:
        mode, values = destination.get_view()
    except (pdfium.PdfiumError, ValueError, TypeError):
        return None
    values = list(values)
    x: float | None = None  # 0 is how PDFium gives a null: "keep the current view"
    y: float | None = None
    if mode == pdfium_c.PDFDEST_VIEW_XYZ and len(values) >= 2:
        x, y = float(values[0]) or None, float(values[1]) or None
    elif mode in (pdfium_c.PDFDEST_VIEW_FITH, pdfium_c.PDFDEST_VIEW_FITBH) and values:
        y = float(values[0]) or None
    if (x if page.rotation in (90, 270) else y) is None:
        return None
    return page.shown(x or 0.0, y or 0.0)[1]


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
        if block.sidenote:
            continue  # read after the paragraph it's beside: no chapter starts with one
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


def _heading_starts(
    blocks: Sequence[_PageBlock], body: float, contents: Set[int], pages: int
) -> list[_Start]:
    """Chapter starts at large headings and "Chapter N" lines. A run of headings (with only
    page headers between them) makes one title: "Chapter One. The Gift". A "Chapter N" line
    that is an entry on a contents page ("CHAPTER I." over "The Gift . . . 3") isn't a start.
    A section number ("II") after a title is no part of one: it's read in the chapter. But a
    bare numeral right over the title is the chapter's number, so the chapter starts there
    and the numeral opens the title: "II. The Comb". A title that wraps is one part, not one
    for each line (see :func:`_title_goes_on`). See :func:`_starts_chapter` for ``contents``
    and ``pages``."""
    by_page: dict[int, list[_PageBlock]] = {}
    for block in blocks:
        by_page.setdefault(block.page, []).append(block)
    starts: list[_Start] = []
    index = 0
    end = 0  # where the last chapter's title ends
    while index < len(blocks):
        block = blocks[index]
        if not _starts_chapter(blocks, index, body, contents, pages):
            index += 1
            continue
        first = index
        if index > end and _numbers_title(blocks[index - 1], block, body):
            first = index - 1
        parts = [[b] for b in blocks[first : index + 1]]
        end = index + 1
        while (
            end < len(blocks)
            and blocks[end].role is Role.HEADING
            and not blocks[end].section
            and end - index < 3
            and sum(len(b.text) for b in blocks[first:end]) < 150
        ):
            if _title_goes_on(parts[-1], blocks[end]):
                parts[-1].append(blocks[end])
            else:
                parts.append([blocks[end]])
            end += 1
        texts = [join_lines(ln.text for b in part for ln in b.lines) for part in parts]
        notes = _notes(by_page[block.page])
        title, marked = _join_title(texts, notes), _join_title(texts, notes, marked=True)
        starts.append(_Start(first, title, title_blocks=end - first, marked=marked))
        index = end
    return starts


def _title_goes_on(part: Sequence[_PageBlock], block: _PageBlock) -> bool:
    """Whether the heading ``block`` is the next line of the title in ``part``, which wraps
    ("The Adventure of the" over "Speckled Band"): right under it on the page, a line's space
    away, in the same size, and centred on it or level with its left edge. Unless the line
    above can't end there ("the", "Rabbit-"), the next is no more than a little wider, and in
    capitals only if that one is: "PRAYER" over a line of text is a title of its own. So are
    a chapter's number on its line ("CHAPTER I", "II", "Letter 4"), a part's name ("Prologue"),
    a chapter's heading under another heading, and a byline."""
    above, below = part[-1].lines[-1], block.lines[0]
    size = max(above.size, below.size)
    title = join_lines(ln.text for b in part for ln in b.lines)
    centres = abs((above.x0 + above.x1) - (below.x0 + below.x1)) / 2
    alike = (
        below.x1 - below.x0 <= 1.25 * (above.x1 - above.x0)
        and above.text.isupper() == below.text.isupper()
    )
    return (
        part[-1].page == block.page
        and part[-1].unit == block.unit
        and part[-1].band is None
        and block.band is None
        and abs(above.size - below.size) <= 0.05 * size
        and 0 < above.baseline - below.baseline <= 1.5 * size
        and min(centres, abs(above.x0 - below.x0)) <= size
        and (alike or _runs_on(above.text))
        and _NUMBER_LINE.match(title) is None
        and _PART_LINE.match(title) is None
        and _NUMBER_LINE.match(block.text) is None
        and not is_chapter_heading(block.text)
        and _BYLINE.match(block.text) is None
    )


def _numbers_title(numeral: _PageBlock, title: _PageBlock, body: float) -> bool:
    """Whether ``numeral``, the block right before the chapter title ``title``, is the
    chapter's number set over it ("II" over "THE COMB"): a bare roman numeral on the same
    page, in body type or larger. Set that way, it's not a page number or a section's."""
    return _is_bare_numeral(numeral) and _over_title(numeral, title, body)


def _over_title(numeral: _PageBlock, title: _PageBlock, body: float) -> bool:
    """Whether a numeral right before ``title`` is set over it as its number: on the same page,
    in body type or larger."""
    return numeral.page == title.page and numeral.size >= FOOTNOTE_RATIO * body


def _join_title(
    parts: Sequence[str], notes: Set[str] = frozenset(), *, marked: bool = False
) -> str:
    """One title from its parts, with a stop between them. A note's marker on a part goes with
    its number ("The War of 1812¹" isn't "18121"), unless it's all there is. A raised letter
    with more of its word after it stays ("MᶜCoy"), and so does what none of the page's
    ``notes`` is labelled with, if it can be the title's own: a letter ("Mʳ Hyde"), or a
    number or symbol that isn't at the end ("The Chi² Test") or is in a formula ("E = mc²").
    The notes' markers all stay if it's ``marked``."""

    def kept(match: re.Match[str]) -> str:
        label, text = match.group(1), match.string
        after = text[match.end() :]
        if label.isalpha() and after[:1].isalpha():
            return label
        if any(key in notes for key in _marker_keys(label)):
            return match.group(0)
        return label if label.isalpha() or after.strip() or "=" in text else match.group(0)

    title = ""
    for part in parts:
        part = _MARKER.sub(kept, part)
        if not marked:
            unmarked = _MARKER_SPAN.sub("", part)
            part = unmarked if unmarked.strip() else part
            part = part.replace(MARKER_START, "").replace(MARKER_END, "")
        part = " ".join(part.split())
        if not title:
            title = part
        elif _SENTENCE_END.search(_MARKER_SPAN.sub("", title)):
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
            # Over nothing but the note on it, a title keeps the note's marker, for cleanup to
            # take out: without it, it would be the title of a section of notes, left out.
            notes = bool(body) and all(block.role is Role.FOOTNOTE for block in body)
            title = start.marked if notes else start.title
            chapters.append(RawChapter(title, tuple(_block(b) for b in body)))
            continue
        body, title = _drop_repeated_headings(body, start.title)
        for part_title, section in _split_at_contents(title, body, body_size):
            chapters.append(RawChapter(part_title, tuple(_block(b) for b in section)))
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
    :func:`_continues_contents`, which the headings among their entries so far help judge).
    On the contents heading's own page, a paragraph of prose ends them just after the last
    entry above it. On any of their pages, so does other text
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
        parts = _part_size(body[heading + 1 : end])
        if later_page and not _continues_contents(blocks, contents_heading, parts, body_size):
            return start
        for offset, block in enumerate(blocks):
            if _is_prose(block, body_size):
                return end
            if _is_entry(block):
                end = start + offset + 1
        following = body[slice(*pages[number + 1])] if number + 1 < len(pages) else ()
        trailing = any(block.band is None for block in body[end:stop])
        parts = _part_size(body[heading + 1 : end])
        if trailing and not _continues_contents(following, contents_heading, parts, body_size):
            return end  # text after the last entry, and the contents don't go on
        end = stop
    return end


def _continues_contents(
    blocks: Sequence[_PageBlock], contents_heading: _PageBlock, parts: float, body_size: float
) -> bool:
    """Whether a page after the contents heading's own page goes on with the contents: it
    is mostly entries (see :func:`_mostly_entries`), holds no paragraph of prose, and doesn't
    open with a heading of its own as large as the contents heading. (The contents' own
    headings, such as "CHAPTER IV" at the top of their second page, are set smaller.)

    A heading about as large as one among their entries so far (``parts``, the largest one's
    size: see :func:`_part_size`) is one of theirs, though: a part's heading ("Second
    Period") at the top of a later page, after "First Period" on the first."""
    text = [block for block in blocks if block.band is None]
    if not text or any(_is_prose(block, body_size) for block in text):
        return False
    first = text[0]
    if (
        first.role is Role.HEADING
        and first.size >= 0.95 * contents_heading.size
        and not _CONTENTS_HEADING.match(_join_title([first.text]))
        and parts < 0.95 * first.size
    ):
        return False
    return _mostly_entries(text)


def _part_size(blocks: Sequence[_PageBlock]) -> float:
    """The size of the largest heading among a table of contents' entries (``blocks``), such
    as a part's ("FIRST PERIOD."), or 0 if there's none. The contents heading again at the
    top of a later page isn't one of them."""
    return max(
        (
            block.size
            for block in blocks
            if block.band is None
            and block.role is Role.HEADING
            and not _CONTENTS_HEADING.match(_join_title([block.text]))
        ),
        default=0.0,
    )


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


def _drop_repeated_headings(body: list[_PageBlock], title: str) -> tuple[list[_PageBlock], str]:
    """Drop the headings at a bookmarked chapter's start that say its title again, since the
    title is read first, with the chapter's number if it's set over one on its own ("II",
    then "THE COMB"). Page headers before them stay (cleanup decides about those).

    Returns what's left and the title to read. A number the bookmark's title doesn't give
    opens it ("II. The Comb"), as it does a title found without bookmarks, so the number is
    read whether the PDF has bookmarks or not.
    """
    dropped: set[int] = set()
    numerals: list[int] = []  # bare numerals at the start, over a heading or not
    for number, block in enumerate(body):
        if block.band is not None:
            continue
        if block.role is Role.HEADING and _repeats(block.text, title):
            missing = [body[n].text for n in numerals if not _repeats(body[n].text, title)]
            if missing:
                title = _join_title([*missing, title])
            dropped.update((*numerals, number))
            numerals = []
        elif _is_bare_numeral(block):
            numerals.append(number)
        else:
            break
    return [block for number, block in enumerate(body) if number not in dropped], title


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
        opens_with_heading = bool(content) and _titles(content[0])
        if all_short or opens_with_heading or not sections:
            sections.append(list(page_blocks))
        else:
            sections[-1].extend(page_blocks)
    chapters: list[RawChapter] = []
    for section in sections:
        content = [block for block in section if block.band is None]
        title = ""
        if content and _titles(content[0]):
            title = _join_title([content[0].text])
            section = [block for block in section if block is not content[0]]
        chapters.append(RawChapter(title, tuple(_block(block) for block in section)))
    return chapters


def _titles(block: _PageBlock) -> bool:
    """Whether a block opening a page before the first chapter titles a section of its own: a
    heading, but not a section number, which is read where it is."""
    return block.role is Role.HEADING and not block.section


def _block(block: _PageBlock) -> Block:
    return Block(
        lines=tuple(line.text for line in block.lines),
        role=block.role,
        page=block.page,
        band=block.band,
        continues=block.continues,
        furniture=block.furniture,
        document_index=block.document_index,
        sidenote=block.sidenote,
        scanned=block.scanned,
        out_of_place=block.out_of_place,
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
    """The first page, rendered small, if pictures fill most of it.

    A page thinner than 1:4, or wider than 4:1, is no cover (the window doesn't show such a
    sliver either), and no side of the picture is more than COVER_MAX_PIXELS: drawn 600
    pixels wide, a page 3 points wide and 4,000 tall would take more than a gigabyte.
    """
    if not pages or pages[0].picture_share < COVER_IMAGE_SHARE:
        return None
    page = document[0]
    try:
        shown = [float(value) for value in page.get_size()]  # turned as it's rendered
        if min(shown) <= 0 or max(shown) > COVER_ASPECT * min(shown):
            return None
        scale = min(COVER_WIDTH / shown[0], COVER_MAX_PIXELS / max(shown))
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
