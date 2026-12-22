"""Read scanned PDF pages with OCR: layout first, then one block of text at a time (#14).

A scanned PDF's pages are pictures. Tomecast reads them like this:

1. **Which pages.** :func:`survey` lists the pages that are pictures with no text layer (they
   need OCR), and the pages that are pictures under a hidden text layer left by an earlier
   OCR (most free scans have one), so the window can offer "use the existing text (fast)" or
   "re-read with AI".
2. **Layout first.** A layout model (Docling Heron, :mod:`tomecast.readers.heron`) finds the
   boxes on the page: paragraphs, headings, footnotes, captions, headers and footers. A page
   with no text boxes (a blank page, a plate) never reaches the OCR model, so the model can't
   invent text for it. The boxes are turned to where they are on the page as it's shown, as a
   reader sees it, by its /Rotate (:func:`_page_to_shown`), and stay so from there on. A
   page whose /Rotate turns its print sideways or upside down is read as it's drawn instead
   (:func:`_wrongly_turned`).
3. **What gets read.** A confident header or footer box is page furniture, and a picture has
   no text to read: neither is sent to the model. Every other box is read, in the order of
   :func:`plan_page`: less sure headers, then the text column by column, then footnotes, then
   less sure footers. A box mostly inside another box is read once, with the bigger one,
   which grows to take in the part that stuck out (unless a box beside it holds that part).
   Paragraphs that follow each other closely in a column can be read as one box
   (``merge_area``): fewer, bigger reads. The less sure header and footer lines of a page are
   stacked into one picture and read in one go (:func:`read_together`). Printed lines that lie
   outside every box (:func:`unboxed_text`: a paragraph or heading the layout model missed,
   or text it took for a picture it isn't sure of) are read too, as boxes of their own in
   their place on the page (:func:`_left_out_lines`); a page is flagged only if such a read
   fails. When boxes overlap, as they can on a skewed scan, a line on the boundary that both
   read is kept once (:func:`_without_repeats`).
4. **One block at a time.** Each box is cut from the page drawn at 144 dpi (as MiniCPM-OCR's
   own tools draw PDF pages; a huge page is drawn smaller, :data:`MAX_PAGE_PIXELS`), with a
   little margin, and read by the OCR model (MiniCPM-OCR 1.0 on llama.cpp:
   :mod:`tomecast.llama_ocr`) behind the small :class:`BlockReader` interface.
5. **Loop guard.** The reply is checked as it streams in (:func:`loop_reason`). If the model
   starts repeating itself, or writes more than the box could hold, it's stopped. A reply far
   shorter than the box's printed lines (:func:`fewest_chars`) means the model stopped early:
   the lines are counted and measured from the ink (:func:`printed_lines`), and a reply for a
   box of many lines must get past about the first third of them. An empty reply for a box
   with printed lines (a heading, say) fails too.
   Either way the box is read again at a raised temperature; if that fails too, the box is
   split at its emptiest row and each half is read. If that fails as well, the block keeps
   the most text it got and the page is flagged: :class:`ScannedText` refuses flagged pages
   unless told otherwise.
6. **Cache.** Each page is saved as soon as it's read (:class:`OcrCache`), so a job that was
   stopped carries on where it was.
7. **Joining.** :class:`ScannedText` hands the blocks to the PDF reader
   (``read_pdf(path, scanned=...)``) the way the layout pass hands over a text page, so
   headings, chapters, footnotes and words or paragraphs split across lines, columns and pages
   are handled by the same rules as any PDF. A page number in digits the layout model drew
   inside the first or last paragraph becomes a header or footer line, as on a text page, if
   it carries on the page numbers of the pages near it; any other number there (a citation,
   a section's "II", any roman numeral) is text. So is a capital roman numeral alone in a
   header or footer box the layout model wasn't sure of: it may be a section's number. A
   heading the layout model drew where the running heads go is a header line only if other
   pages have it as a header at that height (:class:`Furniture`): a story's title, set lower
   on its opening page, is spoken. A box the layout model calls a caption or a table is read
   as text, where it stands: the model calls whole paragraphs captions and a play's dialogue
   or a list of equations a table, cleanup leaves captions and tables out, and the words the
   OCR model read can't tell a real one from text. Nor does cleanup leave out a line read by
   OCR for its words alone. A box the layout model called a footnote is a note only if it
   starts with a note's label whose marker is in the page's text, written as only a note's
   marker is (raised, or in marker brackets), or is set right under such a note
   (:func:`_page_notes`); the layout model calls the opening line of a paragraph at a page's
   foot a footnote now and then. Any other is the text's, read where it was printed: no box
   is ever moved. A raised part the model wrote with nothing in its formula to raise
   ("asserted\\(^{1}\\)") is then written as the number or the word it is ("asserted 1 that",
   :func:`~tomecast.ocr_latex.raised_as_text`), never a power and never removed. Every word
   the model returns ends up in the book (tested).
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
import re
import statistics
import time
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from tomecast.book import MARKER_END, MARKER_START, Band, Role
from tomecast.cleanup import carries_on
from tomecast.ocr_latex import plain_text, raised_as_text
from tomecast.readers.errors import InvalidEbookError
from tomecast.readers.pdf import (
    _SECTION_NUMBER,
    BAND_SHARE,
    _first_letter_is_lowercase,
    _Line,
    _PageBlock,
    _picture_share,
    _png,
    _shown,
)
from tomecast.readers.pdf_layout import (
    FURNITURE_SCORE,
    Detector,
    Label,
    Region,
    label_role,
    reading_order,
)
from tomecast.textprep_en import ROMAN_PATTERN, roman_value

RENDER_SCALE = 2.0  # pixels per point (144 dpi), as MiniCPM-OCR's own tools draw PDF pages
# A page is drawn no bigger than this many pixels (48 MB of RGB): a bigger page (a poster, a
# scan saved with a page size of 72 points an inch, or a crafted PDF's 200-inch page) is drawn
# at a lower scale to fit. At 144 dpi this is about A1 paper; a book page is about 2 million.
MAX_PAGE_PIXELS = 16_000_000
CROP_MARGIN = 3.0  # points of page kept around each box: layout boxes are often drawn tight
PICTURE_SHARE = 0.5  # a page is a picture if pictures cover this much of it
NESTED_SHARE = 0.7  # a box this much inside a bigger box to read is read with that one
# Two boxes that each cover this much of the other are twins: one thing the layout model gave
# two labels (a table and a section header drawn over the same rows). They're read once.
TWIN_SHARE = 0.95
STITCH_GAP = 24  # pixels of white between header and footer lines read as one picture
RETRY_TEMPERATURE = 0.4  # a block that looped is read again at this temperature
# The loop guard: the text ends in the same piece repeated at least LOOP_REPEATS times, over
# at least LOOP_CHARS characters (LOOP_CHARS_PUNCTUATION for dots and dashes, as in a table
# of contents), or the same line LINE_REPEATS times in a row.
LOOP_REPEATS = 3
LOOP_CHARS = 80
LOOP_CHARS_PUNCTUATION = 300
LOOP_UNIT = 200  # longest repeated piece looked for
LINE_REPEATS = 3
# A box can't hold more than one character per CHAR_AREA square points (generous: 7-point
# type needs about 25), plus CHAR_SLACK for small boxes.
CHAR_AREA = 18.0
CHAR_SLACK = 200
# A reply is too short if it has fewer than SHORT_SHARE characters per line height of printed
# text (the box's full lines, as printed_lines measures them, times its width, over the lines'
# height): the model stopped early. A box of running text with BODY_LINES printed lines or
# more needs BODY_SHARE: over many lines the count is steady, so a model that stops a third
# of the way down a page column is caught. On the 1906 test book every block came to 0.95 or
# more (about 1 for one line in capitals), and every box of 5 lines or more to 1.59 or more.
# BODY_SHARE stays well under 1 for text in capitals, typewritten (Courier: 0.9 to 1.04,
# measured on drawn pages), or in Chinese or Japanese, which have about one character per
# line height, so it can't be raised much further. Tables and contents lists, with their
# white space, need only SPARSE_SHARE. Boxes shorter than SHORT_MIN line heights (a heading, a
# page number) need only some text: an empty reply fails. Lines thinner than SHORT_LINE points
# (a rule) aren't checked.
SHORT_SHARE = 0.35
BODY_SHARE = 0.6
BODY_LINES = 5
SPARSE_SHARE = 0.1
SHORT_MIN = 12.0
SHORT_LINE = 4.0
MAX_TOKENS = 4096
# Printed lines outside every box (read, picture or furniture) are read as boxes of their own
# (:func:`unboxed_text`, :func:`_left_out_lines`) when they have at least UNBOXED_MARKS marks
# between them, so an ornament, a row of stars or most page numbers ("16", "- 16 -") alone aren't
# read, but a heading ("CHAPTER IV") or a line of text is. Fewer marks are read when they run on
# into a box that's read (below): a word the box clipped off its line. Lines up to UNBOXED_GROUP
# line heights apart are read as one box. Ink within UNBOXED_EDGE of the page's edge (a share of its
# size) is the scan's border; runs of ink taller than UNBOXED_TALLEST points are pictures or
# shadows, and runs more than UNBOXED_SOLID ink are bars and blots, not type. A page whose ink
# threshold is under UNBOXED_INK has dark paper (a cloth cover, a photograph), where ink can't be
# told from the paper's grain, so it isn't checked. Type is drawn in strokes: UNBOXED_STROKES of a
# line's ink or more lies in pieces of rows no longer than STROKE_SHARE of its height (0.94 in the
# middle over 9,056 lines on 9 test scans; a mottled background 0.15 to 0.57). On a 284-page
# Internet Archive scan (1906), Heron left no printed line out but on the back endpaper's library
# label. With each of Heron's boxes on 10 of its pages left out in turn, every paragraph, heading
# and running head was found, and one page number of the ten: "[16]", its brackets printed in
# pieces, is 7 marks. Ink more than UNBOXED_GUTTER line heights apart on a line is in two columns (a
# gutter, not a word space), so it's never one box: reading across the gutter would mix the columns'
# lines. A box of lines that aren't stroked with UNBOXED_DOUBTFUL_MARKS marks or more is held to a
# text box's floor, as stroked lines are (bold, worn or blurred type can look like that): on the 9
# test scans, mottled patches beside the text came to 1 to 3 marks a box, and the one such box of
# real text (a "WIKISOURCE" logo) to 11. Fewer marks than that may read as no text. A left-out line
# level with a box that's read, and no more than UNBOXED_GUTTER line heights from it, runs on into
# it: that box is narrower than its lines, and the page is named if text is read there.
UNBOXED_MARKS = 6
UNBOXED_EDGE = 0.02
UNBOXED_TALLEST = 72.0
UNBOXED_SOLID = 0.6
UNBOXED_INK = 64
UNBOXED_STROKES = 0.6
STROKE_SHARE = 1 / 3
UNBOXED_GROUP = 1.5
UNBOXED_GUTTER = 2.0
UNBOXED_DOUBTFUL_MARKS = 8
# A box the line finder sees as one "line" taller than this (points) holds several lines it
# can't tell apart: a skewed, mottled or faint scan, where every row has ink above the floor,
# or none has. On the 3090s' real reads of 12 test scans, 45 boxes of 17 to 360 words
# measured one line or none, up to 726 rows (363 points) tall; the tallest that may really be
# one line measured 79 rows (40 points: a wide line skewed 3 degrees). Such a box is still
# split, through the ink, and its page named.
TALLEST_LINE = UNBOXED_TALLEST
CUT_THROUGH_LINES = (
    "it was read in parts, cut through printed lines that couldn't be told apart "
    "(a skewed or noisy scan), so a line may be garbled"
)
# A page turned by its /Rotate is read as drawn if its print is sideways or upside down as
# shown in this many places or more, and in TURNED_SHARE times as many as it's upright in (see
# _wrongly_turned).
TURNED_LEAST = 12
TURNED_SHARE = 3
INK_SHARE = 0.6  # a pixel is ink if it's darker than this share of the paper's brightness
LIVE_AFTER = 2  # pages read before the time left comes from this machine's own timing
# Cache key: bump it when reading changes (9: left-out lines, repeats; 10: twin boxes read
# once, MiniCPM-OCR's no-text mark never kept as text; 11: turned pages read as shown).
PIPELINE_VERSION = "11"
# Paragraphs in a column are read as one box up to this many square points: about a million
# pixels at 144 dpi, within the nine tiles of about 448 x 448 MiniCPM-OCR cuts a picture
# into, so the text isn't shrunk. Measured on a 1906 book: the same accuracy as box by box,
# with a third of the reads, 1.6 times faster on the CPU.
MERGE_AREA = 250_000.0

# Seconds to read one page of text (a small book page of about 210 words), measured with
# MiniCPM-OCR 1.0 Q8_0 on llama.cpp b12977 behind Heron (docs/architecture.md, "Scanned PDFs:
# what was measured"), for the time shown before starting. CPU by thread count; GPU through
# Vulkan on an RTX PRO 1000. Replaced by this machine's own timing after LIVE_AFTER pages.
SECONDS_PER_PAGE_CPU: dict[int, float] = {2: 32.0, 4: 18.0, 8: 12.0}
SECONDS_PER_PAGE_GPU = 3.0


class OcrUnavailable(RuntimeError):
    """The OCR add-on isn't installed (its model, or the program that runs it)."""


class OcrProblem(InvalidEbookError):
    """Some pages couldn't be read cleanly (the model kept repeating itself on them, or
    stopped before the end of a box, or a layout box cut its lines short, or it wrote formula
    markup that couldn't be turned into words)."""

    def __init__(self, message: str, pages: Sequence[int]) -> None:
        super().__init__(message)
        self.pages = tuple(pages)


# --- Which pages need OCR --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Survey:
    """What a PDF's pages are, for deciding what to read with OCR. Pages are 0-based."""

    pages: int
    scanned: tuple[int, ...]  # pictures with no text layer: only OCR can read them
    hidden_text: tuple[int, ...]  # pictures under an invisible text layer from an earlier OCR

    @property
    def needs_ocr(self) -> bool:
        return bool(self.scanned)


def survey(document: Any) -> Survey:
    """Find the scanned pages of an open PDF (a ``pypdfium2.PdfDocument``).

    A page is scanned if pictures cover at least half of it and it has no text. It carries an
    earlier OCR's text if pictures cover it and most of its text is drawn invisible (how OCR
    programs lay their text over the picture). Blank pages are neither.
    """
    scanned: list[int] = []
    hidden: list[int] = []
    for index in range(len(document)):
        page = document[index]
        try:
            width, height = (float(value) for value in page.get_size())
            if _picture_share(page, width, height) < PICTURE_SHARE:
                continue
            textpage = page.get_textpage()
            try:
                has_text = bool(textpage.get_text_range().strip())
            finally:
                textpage.close()
            if not has_text:
                scanned.append(index)
            elif _invisible_share(page) > 0.5:
                hidden.append(index)
        finally:
            page.close()
    return Survey(len(document), tuple(scanned), tuple(hidden))


def _invisible_share(page: Any) -> float:
    """The share of the page's text objects that are drawn invisible."""
    objects = list(page.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_TEXT,), max_depth=3))
    if not objects:
        return 0.0
    invisible = sum(
        1
        for obj in objects
        if pdfium_c.FPDFTextObj_GetTextRenderMode(obj.raw) == pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE
    )
    return invisible / len(objects)


# --- Pages as pictures -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Crop:
    """A part of a page drawn as a PNG for the OCR model. ``page`` is 0-based."""

    page: int
    width: int
    height: int
    png: bytes


@dataclass(frozen=True, slots=True)
class PageImage:
    """A page drawn as RGB pixels, row by row (``stride`` bytes a row)."""

    page: int
    width: int
    height: int
    stride: int
    pixels: bytes
    ink: int = 128  # a green value below this is ink
    scale: float = RENDER_SCALE  # pixels per point

    def crop(self, box: tuple[int, int, int, int]) -> Crop:
        """The pixels in ``box`` (x0, y0, x1, y1, y going down) as a PNG."""
        x0, y0, x1, y1 = self.clamp(box)
        rows = (
            self.pixels[row * self.stride + x0 * 3 : row * self.stride + x1 * 3]
            for row in range(y0, y1)
        )
        return Crop(self.page, x1 - x0, y1 - y0, _png(x1 - x0, y1 - y0, rows))

    def clamp(self, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = box
        x0, x1 = max(0, min(x0, self.width - 1)), max(1, min(x1, self.width))
        y0, y1 = max(0, min(y0, self.height - 1)), max(1, min(y1, self.height))
        return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)

    def ink_rows(self, box: tuple[int, int, int, int]) -> list[int]:
        """How many ink pixels each row of ``box`` has."""
        x0, y0, x1, y1 = self.clamp(box)
        table = _ink_table(self.ink)
        counts = []
        for row in range(y0, y1):
            start = row * self.stride + x0 * 3 + 1  # the green channel
            counts.append(
                self.pixels[start : row * self.stride + x1 * 3 : 3].translate(table).count(1)
            )
        return counts


def _ink_table(threshold: int) -> bytes:
    return bytes(1 if value < threshold else 0 for value in range(256))


def page_scale(width: float, height: float, scale: float = RENDER_SCALE) -> float:
    """The scale (pixels per point) to draw a page ``width`` x ``height`` points at: ``scale``,
    or less for a page that would take more than :data:`MAX_PAGE_PIXELS`."""
    area = width * height
    if not area > 0:
        return scale
    return min(scale, math.sqrt(MAX_PAGE_PIXELS / area))


def render_page(page: Any, index: int, scale: float = RENDER_SCALE) -> PageImage:
    """Draw an open page at ``scale`` pixels per point (less for a huge page, see
    :func:`page_scale`: the image's ``scale`` says), as RGB."""
    width, height = (float(value) for value in page.get_size())
    scale = page_scale(width, height, scale)
    bitmap = page.render(
        scale=scale, force_bitmap_format=pdfium_c.FPDFBitmap_BGR, rev_byteorder=True
    )
    try:
        image = PageImage(
            index,
            int(bitmap.width),
            int(bitmap.height),
            int(bitmap.stride),
            bytes(bitmap.buffer),
            scale=scale,
        )
    finally:
        bitmap.close()
    return replace(image, ink=_ink_threshold(image))


def _ink_threshold(image: PageImage) -> int:
    """Ink is darker than INK_SHARE of the paper: the brightness most of the page has."""
    green = image.pixels[1 :: 3 * 7]  # every 7th pixel's green value is plenty
    if not green:
        return 128
    paper = sorted(green)[int(0.9 * (len(green) - 1))]
    return max(16, int(INK_SHARE * paper))


def _wrongly_turned(image: PageImage, rotation: int) -> bool:
    """Whether a page's /Rotate, ``rotation``, leaves its print sideways or upside down.
    ``image`` is the page as it's shown.

    A scan stored upright can carry a wrong /Rotate: a page turned in a viewer and saved, or
    every page of a scan turned for the sake of a few. Read as it's shown, its boxes would be
    in the wrong order. Unless the print clearly says so, the /Rotate is right."""
    if rotation in (90, 270):
        return _printed_sideways(image)
    return rotation == 180 and _printed_upside_down(image)


def _printed_sideways(image: PageImage) -> bool:
    """Whether the lines of print on a page run up or down it, not across.

    The page is cut into squares of an inch. In one with print, going across the lines meets
    a few bands of ink (3 to 7 lines an inch), and going along them meets many (15 to 25
    strokes of letters). So the print runs down the square if its rows go from much ink to
    little twice as often as its columns do. A table's figures still count as running across:
    its columns make more bands than its rows do."""
    cell = max(1, round(72 * image.scale))
    ink = image.pixels.translate(_ink_table(image.ink))
    stride = image.stride
    across = down = 0
    for top in range(0, image.height - cell + 1, cell):
        for left in range(0, image.width - cell + 1, cell):
            first = top * stride + left * 3 + 1  # the green channel
            starts = range(first, first + cell * stride, stride)
            rows = [ink[start : start + cell * 3 : 3].count(1) for start in starts]
            total = sum(rows)
            if not 0.02 * cell * cell <= total <= 0.5 * cell * cell:
                continue  # empty, or a picture
            columns = [
                ink[start : start + cell * stride : stride].count(1)
                for start in range(first, first + cell * 3, 3)
            ]
            down_page, across_page = _bands(rows, total / cell), _bands(columns, total / cell)
            across += across_page >= 2 * down_page
            down += down_page >= 2 * across_page
    return down >= TURNED_LEAST and down >= TURNED_SHARE * across


def _printed_upside_down(image: PageImage) -> bool:
    """Whether the lines of print on a page are upside down.

    Each line is looked at an inch at a time. Between its first and last rows with at least
    half the ink of its fullest row lie the small letters. More ink stands over them (capitals,
    "b", "d", "h", "l", "t") than hangs under them ("g", "p", "y"), so a piece of a line with
    half as much again under them as over them is upside down."""
    cell = max(1, round(72 * image.scale))
    upright = turned = 0
    for left in range(0, image.width - cell + 1, cell):
        rows = image.ink_rows((left, 0, left + cell, image.height))
        start: int | None = None
        for row, count in enumerate([*rows, 0]):
            if count > 1 and start is None:
                start = row
            elif count <= 1 and start is not None:
                line, start = rows[start:row], None
                if not SHORT_LINE * image.scale <= len(line) <= 20 * image.scale:
                    continue
                full = [place for place, ink in enumerate(line) if 2 * ink > max(line)]
                if full[-1] - full[0] < 3:
                    continue  # a rule
                over, under = sum(line[: full[0]]), sum(line[full[-1] + 1 :])
                upright += 2 * over > 3 * under
                turned += 2 * under > 3 * over
    return turned >= TURNED_LEAST and turned >= TURNED_SHARE * upright


def _bands(counts: Sequence[int], mean: float) -> int:
    """How often ``counts`` crosses ``mean``: twice for each band of ink."""
    dark = bytes(count > mean for count in counts)
    return dark.count(b"\0\1") + dark.count(b"\1\0")


def pixel_box(
    to_pixel: Callable[[float, float], tuple[float, float]], region: Region, margin: float
) -> tuple[int, int, int, int]:
    """A region's box (points, y up) in the page picture's pixels, with ``margin`` points."""
    corners = [
        to_pixel(x, y)
        for x in (region.x0 - margin, region.x1 + margin)
        for y in (region.y0 - margin, region.y1 + margin)
    ]
    xs = [x for x, _ in corners]
    ys = [y for _, y in corners]
    return math.floor(min(xs)), math.floor(min(ys)), math.ceil(max(xs)), math.ceil(max(ys))


def _page_to_shown(page: Any) -> Callable[[float, float], tuple[float, float]]:
    """A function from PDF page coordinates, where layout boxes and the page's objects are, to
    points of the page as it's shown: turned by its /Rotate, from the bottom left corner of
    the part its crop box shows, y going up.

    A turned page's own coordinates are the page's before it's turned, so its top is a side
    there. Boxes must be put in order as they're shown, or a title is read after its text.
    On a page that isn't turned, whose crop box starts at 0, the two are the same.
    """
    left, bottom, right, top = (float(value) for value in page.get_bbox())
    turn = _shown(int(page.get_rotation()), right - left, top - bottom)
    return lambda x, y: turn(x - left, y - bottom)


def _shown_region(
    to_shown: Callable[[float, float], tuple[float, float]], region: Region
) -> Region:
    """``region``, a box in PDF page coordinates, where it is on the page as it's shown."""
    ax, ay = to_shown(region.x0, region.y0)
    bx, by = to_shown(region.x1, region.y1)
    return replace(region, x0=min(ax, bx), y0=min(ay, by), x1=max(ax, bx), y1=max(ay, by))


def _page_to_pixel(
    page: Any, width: int, height: int
) -> Callable[[float, float], tuple[float, float]]:
    """A function from points of the page as it's shown (:func:`_page_to_shown`) to pixels of
    the page drawn ``width`` x ``height``, which PDFium draws as it's shown too."""
    page_width, page_height = (float(value) for value in page.get_size())  # as shown

    def transform(x: float, y: float) -> tuple[float, float]:
        u = x / page_width if page_width else 0.0
        v = y / page_height if page_height else 0.0
        return u * width, height - v * height

    return transform


# --- What to read ----------------------------------------------------------------------------

_BANDS = {Label.PAGE_HEADER: Band.TOP, Label.PAGE_FOOTER: Band.BOTTOM}


@dataclass(frozen=True, slots=True)
class Planned:
    """A box to read, with what it is: ``column`` counts the columns of the page in order."""

    region: Region
    role: Role
    band: Band | None
    column: int


def plan_page(
    regions: Sequence[Region], *, merge_area: float = 0.0
) -> tuple[list[Planned], list[Region]]:
    """Which boxes to read, in reading order, and which to leave (furniture and pictures).

    Returns ``(to_read, left)``. A confident header or footer box (score at least
    :data:`~tomecast.readers.pdf_layout.FURNITURE_SCORE`) and a picture are left. Other header
    and footer boxes are read as header and footer lines, which cleanup removes only if they
    are page numbers or repeat, as it does for text PDFs.

    With ``merge_area`` (square points), paragraphs that follow one another in a column are
    read as one box, as long as it stays that small, nothing else lies in it and no gap
    wider than :data:`MERGE_GAP` parts them: fewer, bigger reads.
    """
    left = [r for r in regions if r.label is Label.PICTURE or _is_furniture(r)]
    readable = [r for r in regions if r not in left]
    readable = _without_nested(readable, left)
    headers = sorted((r for r in readable if r.label is Label.PAGE_HEADER), key=lambda r: -r.y1)
    footers = sorted((r for r in readable if r.label is Label.PAGE_FOOTER), key=lambda r: -r.y1)
    notes = [r for r in readable if r.label is Label.FOOTNOTE]
    flow = [r for r in readable if r.label not in _BANDS and r.label is not Label.FOOTNOTE]
    planned: list[Planned] = []
    column = 0
    for region in headers:
        planned.append(Planned(region, Role.BODY, Band.TOP, column))
    for group in (flow, notes):
        for columns in reading_order(group):
            column += 1
            for region in columns:
                planned.append(Planned(region, label_role(region.label), None, column))
    column += 1
    for region in footers:
        planned.append(Planned(region, Role.BODY, Band.BOTTOM, column))
    if merge_area > 0:
        planned = _merged(planned, left, merge_area)
    return planned, left


_MERGEABLE = frozenset({Label.TEXT, Label.LIST_ITEM})
MERGE_GAP = 20.0  # points: paragraphs further apart than this are read apart


def _merged(planned: Sequence[Planned], left: Sequence[Region], limit: float) -> list[Planned]:
    """Join runs of plain paragraphs in one column into single boxes (see :func:`plan_page`)."""
    result: list[Planned] = []
    members: list[list[Region]] = []
    everything = [item.region for item in planned] + list(left)
    for item in planned:
        previous = result[-1] if result else None
        if (
            previous is not None
            and _plain(previous)
            and _plain(item)
            and previous.column == item.column
            and previous.region.y0 - item.region.y1 <= MERGE_GAP
        ):
            union = _union(previous.region, item.region)
            group = [*members[-1], item.region]
            crowded = any(
                _overlap(union, other) > 0
                for other in everything
                if all(other is not m for m in group)
            )
            if union.area <= limit and not crowded:
                result[-1] = Planned(union, Role.BODY, None, item.column)
                members[-1] = group
                continue
        result.append(item)
        members.append([item.region])
    return result


def _plain(item: Planned) -> bool:
    return item.role is Role.BODY and item.band is None and item.region.label in _MERGEABLE


def _union(a: Region, b: Region) -> Region:
    return Region(
        Label.TEXT,
        min(a.score, b.score),
        min(a.x0, b.x0),
        min(a.y0, b.y0),
        max(a.x1, b.x1),
        max(a.y1, b.y1),
    )


def _is_furniture(region: Region) -> bool:
    return region.label in _BANDS and region.score >= FURNITURE_SCORE


def _without_nested(regions: Sequence[Region], left: Sequence[Region] = ()) -> list[Region]:
    """Read a box that lies mostly inside a bigger one with that one, so its lines aren't
    read twice. The bigger box grows to take in the part that stuck out (:func:`_grown`), so
    it's still read. Repeated until no box lies mostly inside another. ``left`` are the boxes
    not read (furniture and pictures): the growth stops at them as at any other box.

    Twins (:data:`TWIN_SHARE`: each covers nearly all of the other, the same box or nearly)
    are read once too, whichever is bigger: the layout model gave one thing two labels, such
    as a table and a section header over the same rows of a table of logarithms, and both
    were read and spoken. The twin kept is the one with the more text-like label
    (:func:`_twin_rank`), grown to take in the other, so it's spoken where it stands."""
    kept = list(regions)
    while True:
        pair = next(
            (
                (inner, outer)
                for inner_number, inner in enumerate(kept)
                for outer_number, outer in enumerate(kept)
                if outer is not inner and _takes_in(outer, inner, outer_number < inner_number)
            ),
            None,
        )
        if pair is None:
            return kept
        inner, outer = pair
        others = [r for r in kept if r is not inner and r is not outer] + list(left)
        grown = _grown(outer, inner, others)
        kept = [grown if region is outer else region for region in kept if region is not inner]


def _takes_in(outer: Region, inner: Region, outer_first: bool) -> bool:
    """Whether ``inner`` is read with ``outer`` (:func:`_without_nested`). ``outer_first``:
    ``outer`` comes first on the page's list of boxes, which settles twins of one rank."""
    shared = _overlap(inner, outer)
    if shared > 0 and shared >= TWIN_SHARE * max(inner.area, outer.area):
        mine, theirs = _twin_rank(outer.label), _twin_rank(inner.label)
        return mine < theirs or (mine == theirs and outer_first)
    return outer.area > inner.area and shared >= NESTED_SHARE * inner.area


# Of two twin boxes, the one whose label comes first here is kept: running text before
# headings, headings before header and footer lines (read as lines of the band) and those
# before the labels a scanned page reads as text anyway (captions, tables). Labels not
# listed come last.
_TWIN_ORDER = (
    Label.TEXT,
    Label.LIST_ITEM,
    Label.ORPHAN,
    Label.SECTION_HEADER,
    Label.TITLE,
    Label.FOOTNOTE,
    Label.PAGE_HEADER,
    Label.PAGE_FOOTER,
    Label.CAPTION,
    Label.TABLE,
    Label.DOCUMENT_INDEX,
    Label.FORMULA,
    Label.CODE,
)


def _twin_rank(label: Label) -> int:
    return _TWIN_ORDER.index(label) if label in _TWIN_ORDER else len(_TWIN_ORDER)


def _grown(outer: Region, inner: Region, others: Sequence[Region]) -> Region:
    """``outer`` grown to the outline of ``outer`` and ``inner``, so the part of ``inner`` that
    stuck out is read with it. On a side where another box holds all of that part (it's level
    with the whole of ``inner``, as a column beside a box drawn across the gutter is), the
    growth stops a crop margin short of that box instead: the part is read with that box, and
    the grown one doesn't take in the edge of its lines."""
    x0, y0 = min(outer.x0, inner.x0), min(outer.y0, inner.y0)
    x1, y1 = max(outer.x1, inner.x1), max(outer.y1, inner.y1)
    for other in others:
        level = other.y0 <= inner.y0 and other.y1 >= inner.y1  # beside all of inner
        under = other.x0 <= inner.x0 and other.x1 >= inner.x1  # above or below all of it
        if level and outer.x1 <= other.x0 < x1:
            x1 = max(outer.x1, other.x0 - CROP_MARGIN)
        if level and x0 < other.x1 <= outer.x0:
            x0 = min(outer.x0, other.x1 + CROP_MARGIN)
        if under and outer.y1 <= other.y0 < y1:
            y1 = max(outer.y1, other.y0 - CROP_MARGIN)
        if under and y0 < other.y1 <= outer.y0:
            y0 = min(outer.y0, other.y1 + CROP_MARGIN)
    return Region(outer.label, outer.score, x0, y0, x1, y1)


def _overlap(a: Region, b: Region) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


# --- Reading a block, with the loop guard ----------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReadResult:
    """What the model wrote for one block, and how long it took."""

    text: str
    seconds: float
    stopped: str | None = None  # why it was cut short (a loop, the token limit), if it was
    prompt_tokens: int = 0
    generated_tokens: int = 0
    # Why the text may be garbled though the read ran to its end (formula markup the reader
    # couldn't turn into words). Reading again wouldn't settle it, and could come back worse
    # with nothing to show it, so the text is kept and its page named.
    problem: str | None = None
    # How many characters the model wrote, if the reader changed its text (it turned formula
    # markup into plain text), else 0. A read is measured against its box's least on what the
    # model wrote (:func:`short_reason`): markup that became fewer words isn't a read that
    # stopped early, which would be read again and could be replaced with nothing to show it.
    written: int = 0


class BlockReader(Protocol):
    """Reads one block (a picture of some text) into plain text, in reading order.

    ``guard`` is called with the text so far as the reply comes in; if it returns a reason,
    the reader stops and returns what it has, with ``stopped`` set to that reason.
    """

    def read(
        self,
        crop: Crop,
        *,
        max_tokens: int,
        temperature: float,
        guard: Callable[[str], str | None],
    ) -> ReadResult: ...


def max_chars(region: Region) -> int:
    """The most characters a box could hold, generously."""
    return int(region.area / CHAR_AREA) + CHAR_SLACK


_SPARSE = frozenset({Label.TABLE, Label.DOCUMENT_INDEX, Label.FORMULA})
# Printed lines the layout model left out (ORPHAN) can be a whole column (a page it took for
# a picture), so they're held to a text box's floor.
_RUNNING = frozenset({Label.TEXT, Label.LIST_ITEM, Label.FOOTNOTE, Label.ORPHAN})


def fewest_chars(region: Region, lines: int, line_height: float, full: float) -> int:
    """The fewest characters a reply for ``region`` should have. ``lines``, ``line_height``
    (points) and ``full`` (full lines) are the box's printed lines as :func:`printed_lines`
    measures them.

    Fewer means the model stopped early and text is missing (see :data:`SHORT_SHARE`). A box
    with printed lines too short to tell how much they hold (a heading, a page number) should
    still have something: 1. A box with none (or only a rule) may have nothing: 0.
    """
    if lines <= 0 or line_height < SHORT_LINE:
        return 0
    span = full * (region.x1 - region.x0) / line_height  # printed text, in line heights
    if span < SHORT_MIN:
        return 1  # an empty reply for printed text means the model read nothing there
    if region.label in _SPARSE:
        share = SPARSE_SHARE
    elif region.label in _RUNNING and lines >= BODY_LINES:
        share = BODY_SHARE
    else:
        share = SHORT_SHARE
    return math.ceil(share * span)


def short_reason(text: str, least: int, written: int = 0) -> str | None:
    """Why ``text`` is too short for a box that should hold ``least`` characters, or ``None``.
    ``written`` is how many characters the model wrote, if the reader changed its text
    (:attr:`ReadResult.written`): that's what's measured, unless no text is left."""
    written = max(len(text.strip()), written) if text.strip() else 0
    if written >= least:
        return None
    if not written:
        return "it read nothing in a box with printed lines"
    return f"it stopped early ({written} characters for a box that should hold {least} or more)"


def loop_reason(text: str, limit: int) -> str | None:
    """Why ``text`` looks like the model is stuck, or ``None``.

    It's stuck if the text is longer than ``limit`` characters, if it ends in one piece
    repeated at least :data:`LOOP_REPEATS` times over :data:`LOOP_CHARS` characters or more
    (dots and dashes need :data:`LOOP_CHARS_PUNCTUATION`), or if one line comes
    :data:`LINE_REPEATS` times in a row.
    """
    if len(text) > limit:
        return f"it wrote more than the box can hold ({limit} characters)"
    stripped = text.rstrip()
    if (unit := repeated_tail(stripped)) is not None:
        return f"it kept repeating {unit.strip()[:40]!r}"
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if len(lines) >= LINE_REPEATS and len(set(lines[-LINE_REPEATS:])) == 1 and len(lines[-1]) > 3:
        return f"it wrote {lines[-1][:40]!r} {LINE_REPEATS} times"
    return None


def repeated_tail(text: str) -> str | None:
    """The piece the end of ``text`` repeats (see :func:`loop_reason`), or ``None``."""
    size = len(text)
    for period in range(1, min(LOOP_UNIT, size // LOOP_REPEATS) + 1):
        unit = text[size - period :]
        repeats = 1
        end = size - period
        while end >= period and text.startswith(unit, end - period):
            repeats += 1
            end -= period
        needed = LOOP_CHARS_PUNCTUATION if not any(c.isalnum() for c in unit) else LOOP_CHARS
        if repeats >= LOOP_REPEATS and repeats * period >= needed:
            return unit
    return None


def trim_loop(text: str) -> str:
    """``text`` with a repeating end cut back to one copy of the repeated piece."""
    stripped = text.rstrip()
    unit = repeated_tail(stripped)
    if unit is None:
        return stripped
    end = len(stripped)
    while stripped.startswith(unit, end - 2 * len(unit)) and end - 2 * len(unit) >= 0:
        end -= len(unit)
    return stripped[:end].rstrip()


@dataclass(frozen=True, slots=True)
class BlockText:
    """One box of a scanned page and what was read in it.

    ``box`` is in points of the page as it's shown (x0, y0, x1, y1, y going up from the bottom
    left corner: see :func:`_page_to_shown`). ``lines`` and ``line_height``
    (points) come from the picture: the printed lines and their usual height.
    """

    label: Label
    score: float
    box: tuple[float, float, float, float]
    role: Role
    band: Band | None
    column: int
    text: str
    lines: int = 0
    line_height: float = 0.0
    seconds: float = 0.0
    attempts: int = 1
    problem: str | None = None  # why the text may be incomplete or garbled


def read_block(
    reader: BlockReader,
    image: PageImage,
    pixels: tuple[int, int, int, int],
    limit: int,
    least: int = 0,
) -> tuple[str, float, int, str | None]:
    """Read one box, retrying if the model loops or stops early: returns (text, seconds,
    attempts, problem).

    A read fails if the loop guard stopped it, or if it has fewer than ``least`` characters
    (:func:`fewest_chars`): the model stopped before the end of the box. MiniCPM-OCR's mark
    for no text is taken out of every reply first (:func:`without_no_text_mark`), so a reply
    that is only the mark is an empty one, and fails as one does. 1. Greedy
    (temperature 0). 2. Again at :data:`RETRY_TEMPERATURE`. 3. The box split in two at its
    emptiest row between two printed lines (:func:`split_box`), each half greedy
    (:func:`_read_halves`): both halves are always read, so a half that loops (a refrain the
    book really repeats) can't lose the other half's text. A half that loops is split once
    more if it holds two lines or more, and each quarter read greedy; a quarter that still
    loops, or a half of one line, is cut back to one copy of what it repeats. Each half must
    hold its share of ``least`` (by its printed lines), and the two together all of it. That's
    at most :data:`MOST_READS` reads (2 whole, 2 halves, 4 quarters). A box of one line isn't
    split. Where :func:`_split` has to cut through the ink (a skewed, noisy or faint
    paragraph, or a few lines with no gap near the middle), ``problem`` names it even if the
    halves read cleanly. If every stage fails, the most text read (a loop cut back to one
    copy, the halves joined in reading order) is kept and ``problem`` says why. A read that
    ran to its end with a doubt its reader names (:attr:`ReadResult.problem`: formula markup
    it couldn't turn into words) isn't a failed read: it's kept, never read again (a second
    read can lose a sign or put numbers out of order with nothing to show it), and
    ``problem`` names the doubt.
    """
    seconds = 0.0
    attempts = 0

    def attempt(box: tuple[int, int, int, int], temperature: float, chars: int) -> ReadResult:
        nonlocal seconds, attempts
        result = reader.read(
            image.crop(box),
            max_tokens=min(MAX_TOKENS, chars // 2 + 64),
            temperature=temperature,
            guard=lambda text: loop_reason(text, chars),
        )
        seconds += result.seconds
        attempts += 1
        return replace(result, text=without_no_text_mark(result.text))

    failed: list[tuple[str, str]] = []  # (text, problem) of each failed read

    def accept(result: ReadResult) -> bool:
        if result.stopped is not None:
            failed.append((trim_loop(result.text), result.stopped))
            return False
        if (short := short_reason(result.text, least, result.written)) is not None:
            failed.append((result.text.strip(), short))
            return False
        return True

    for temperature in (0.0, RETRY_TEMPERATURE):
        result = attempt(pixels, temperature, limit)
        if accept(result):
            # A read that ran to its end is kept, even with a doubt the reader names
            # (``problem``): that's flagged, not read again.
            return result.text.strip(), seconds, attempts, result.problem
    split = _split(image, pixels)
    if split is not None:
        parts = _read_halves(lambda box: attempt(box, 0.0, limit), image, split, least, splits=1)
        if parts.loop is None and parts.short is None:
            # Read in full, unless cut or a half has a doubt.
            return parts.text, seconds, attempts, parts.cut or parts.doubt
        failed.append((parts.text, parts.loop or parts.short or ""))
    text, problem = max(failed, key=lambda item: len(item[0]))
    return text, seconds, attempts, problem


MOST_READS = 8  # the most reads :func:`read_block` makes: 2 whole, 2 halves, 4 quarters

Box = tuple[int, int, int, int]


class Split(NamedTuple):
    """A box split in two (:func:`_split`)."""

    halves: tuple[Box, Box]
    through: bool  # the cut goes through ink the line finder couldn't part into lines


class _Parts(NamedTuple):
    """What :func:`_read_halves` read: the text, and why it may be incomplete or garbled."""

    text: str
    loop: str | None  # the first loop, in reading order
    short: str | None  # a part (or the whole) has fewer characters than its share
    cut: str | None  # a part was cut through printed lines (:data:`CUT_THROUGH_LINES`)
    doubt: str | None = None  # a part read in full has a doubt (:attr:`ReadResult.problem`)
    written: int = 0  # characters the model wrote in the parts (:attr:`ReadResult.written`)


def _read_halves(
    read: Callable[[Box], ReadResult],
    image: PageImage,
    split: Split,
    least: int,
    splits: int,
) -> _Parts:
    """Read both halves of a split box, and join their text in reading order. Both halves are
    always read, whatever the first one does.

    A half the model loops on is split again (up to ``splits`` more times) and its parts read
    the same way; if it can't be split, or its parts got less text, it keeps its own text cut
    back to one copy of the loop. A half that looped stays a loop even if its parts read
    cleanly: parts joined top to bottom aren't always the text in order (a line turned on its
    side reads backwards), so the page is still named. Each half must hold its share of
    ``least`` (by its printed lines), and the two together all of it.
    """
    texts: list[str] = []
    loops: list[str] = []
    shorts: list[str] = []
    cut = CUT_THROUGH_LINES if split.through else None
    doubt: str | None = None
    written: list[int] = []  # each part's characters as the model wrote them
    for half, share in zip(split.halves, _shares(image, split.halves), strict=True):
        part_least = math.ceil(least * share)
        result = read(half)
        measure = 0
        if result.stopped is None:
            text = result.text.strip()
            reason = short_reason(text, part_least, result.written)
            shorts += [reason] if reason else []
            doubt = doubt or result.problem
            measure = result.written
        else:
            text = trim_loop(result.text)
            loops.append(result.stopped)
            again = _split(image, half) if splits > 0 else None
            if again is not None:
                parts = _read_halves(read, image, again, part_least, splits - 1)
                clean = parts.loop is None and parts.short is None
                if clean or len(parts.text) >= len(text):
                    text = parts.text
                    loops += [parts.loop] if parts.loop is not None else []
                    shorts += [parts.short] if parts.short is not None else []
                    cut = cut or parts.cut
                    doubt = doubt or parts.doubt
                    measure = parts.written
        texts.append(text)
        if text:
            written.append(max(len(text), measure))
    joined = "\n".join(text for text in texts if text)
    measured = sum(written) + len(written) - 1 if written else 0
    short = short_reason(joined, least, measured) or (shorts[0] if shorts else None)
    return _Parts(joined, loops[0] if loops else None, short, cut, doubt, measured)


def _shares(image: PageImage, boxes: Sequence[tuple[int, int, int, int]]) -> list[float]:
    """Each box's share of the printed text in them all (its full lines over theirs), for
    giving the halves of a split box their part of its floor."""
    full = [printed_lines(image, box).full for box in boxes]
    total = sum(full)
    return [value / total for value in full] if total > 0 else [1 / len(boxes)] * len(boxes)


def read_together(
    reader: BlockReader,
    image: PageImage,
    boxes: Sequence[tuple[int, int, int, int]],
    least: Sequence[int] = (),
) -> tuple[list[str], float] | None:
    """Read several one-line boxes (a page's header and footer lines) as one picture, stacked
    with white between them: one read instead of several. Returns each box's text and the
    time, or ``None`` if there are fewer than two boxes, a box holds more than one line, or
    the model didn't write exactly one line per box, or a line has fewer characters than
    ``least`` says its box should (then each is read on its own)."""
    if len(boxes) < 2 or any(printed_lines(image, box).lines > 1 for box in boxes):
        return None
    crop = stack(image, boxes)
    limit = CHAR_SLACK * len(boxes)
    result = reader.read(
        crop,
        max_tokens=limit // 2,
        temperature=0.0,
        guard=lambda text: loop_reason(text, limit),
    )
    text = without_no_text_mark(result.text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if result.stopped is not None or result.problem is not None or len(lines) != len(boxes):
        return None  # a doubt goes on the box it's in: each is read on its own
    if any(len(line) < fewest for line, fewest in zip(lines, least, strict=False)):
        return None
    return lines, result.seconds


def stack(image: PageImage, boxes: Sequence[tuple[int, int, int, int]]) -> Crop:
    """The boxes' pixels one under another, left-aligned on white, :data:`STITCH_GAP` apart."""
    clamped = [image.clamp(box) for box in boxes]
    width = max(x1 - x0 for x0, _, x1, _ in clamped)
    white = b"\xff" * (width * 3)
    rows: list[bytes] = []
    for number, (x0, y0, x1, y1) in enumerate(clamped):
        if number:
            rows.extend([white] * STITCH_GAP)
        pad = white[: (width - (x1 - x0)) * 3]
        for row in range(y0, y1):
            start = row * image.stride
            rows.append(image.pixels[start + x0 * 3 : start + x1 * 3] + pad)
    return Crop(image.page, width, len(rows), _png(width, len(rows), iter(rows)))


def split_box(image: PageImage, box: Box) -> tuple[Box, Box] | None:
    """The halves :func:`_split` cuts ``box`` into, or ``None``."""
    split = _split(image, box)
    return None if split is None else split.halves


def _split(image: PageImage, box: Box) -> Split | None:
    """Split a box in two, between two printed lines near the middle if it can.

    The cut lies between two printed lines, as :func:`printed_lines` finds them, so no line is
    cut through its letters: a box of one line (the descenders or the dot of an i under a
    nearly empty row are part of it) isn't split, since strips of its letters could be read as
    other words. In order:

    1. The emptiest row between two lines, a third to two thirds of the way down.
    2. Rows the line finder can't vouch for, in that third: a "line" taller than
       :data:`TALLEST_LINE` is several lines it can't tell apart (a skewed or mottled scan),
       and white taller than that, around or between the lines it found, may hold text too
       faint to count as ink (a faded scan, where a speck of dust is the only "line"; a box
       with no ink found at all is all such white). The cut is at the emptiest such row, and
       ``through`` says so, so the page is named even if both halves read cleanly.
    3. The gap between two lines nearest the middle, a sixth to five sixths of the way down:
       a box of two or three lines whose gaps miss the middle third (a skewed line merged
       with the next).
    4. A box of two lines or more that has none of these is cut at its emptiest row in the
       middle third, and ``through`` says so: the finder sees more than one line, so the box
       isn't one line whose strips could pass for other words, and keeping only a whole read
       cut back at its loop would drop the rest.

    ``None`` if the box is too small to split, or is one line no taller than
    :data:`TALLEST_LINE` with no tall white around it."""
    x0, y0, x1, y1 = image.clamp(box)
    rows = image.ink_rows((x0, y0, x1, y1))
    if len(rows) < 24:
        return None
    lines, _ = _line_spans(rows)
    tallest = TALLEST_LINE * image.scale
    # The white around and between the lines: (first cut row, last cut row), inner or not.
    edges = [0, *(row for begin, end, _ in lines for row in (begin, end)), len(rows)]
    gaps = [
        (edges[index], edges[index + 1], 0 < index < len(edges) - 2)
        for index in range(0, len(edges), 2)
    ]
    between = [(begin, end) for begin, end, inner in gaps if inner and end - begin <= tallest]
    unsure = {
        row for begin, end, _ in gaps if end - begin > tallest for row in range(begin, end + 1)
    } | {row for begin, end, _ in lines if end - begin > tallest for row in range(begin, end)}
    low, high = len(rows) // 3, 2 * len(rows) // 3
    middle = len(rows) // 2

    def cut_at(candidates: Iterable[int], through: bool) -> Split:
        cut = min(candidates, key=lambda row: (rows[row], abs(row - middle)))
        return Split(((x0, y0, x1, y0 + cut), (x0, y0 + cut, x1, y1)), through)

    clean = [row for begin, end in between for row in range(begin, end + 1) if low <= row < high]
    if clean:
        return cut_at(clean, through=False)
    if doubtful := [row for row in range(low, high) if row in unsure]:
        return cut_at(doubtful, through=True)
    wide_low, wide_high = len(rows) // 6, 5 * len(rows) // 6
    near = [(begin, end) for begin, end in between if wide_low <= end and begin < wide_high]
    if near:
        begin, end = min(near, key=lambda gap: abs((gap[0] + gap[1]) / 2 - middle))
        inside = [row for row in range(begin, end + 1) if wide_low <= row < wide_high]
        return cut_at(inside, through=False)
    if len(lines) >= 2:
        return cut_at(range(low, high), through=True)
    return None


class Printed(NamedTuple):
    """A box's printed lines, measured from the ink (:func:`printed_lines`)."""

    lines: int  # how many
    height: float  # their usual height in pixels, from the top of the tall letters
    full: float  # how much they hold, in full lines: a paragraph's short last line adds little


def printed_lines(image: PageImage, box: tuple[int, int, int, int]) -> Printed:
    """The printed lines in a box, from the ink: how many, how tall, and how full.

    A row is inked if it has at least a twentieth of the busiest row's ink. A run of inked
    rows is a line. A run less than half the usual height is a piece of a line (a descender,
    the dot of an i, a faint short line), and goes with the line next to it if it's less than
    half the usual height away: two runs of full height are always two lines. The usual
    height is the median height of the runs, weighted by their ink, so pieces and a tall
    initial letter don't change it. A line holds its ink over a full line's (the median of the
    lines with at least half the most ink), and at most one line.
    """
    rows = image.ink_rows(box)
    lines, usual = _line_spans(rows)
    if not lines:
        return Printed(0, 0.0, 0.0)
    line_ink = [sum(rows[begin:end]) for begin, end, _ in lines]
    most = max(line_ink)
    full_line = statistics.median(value for value in line_ink if 2 * value >= most)
    full = sum(min(1.0, value / full_line) for value in line_ink)
    return Printed(len(lines), float(usual), full)


def _line_spans(rows: Sequence[int]) -> tuple[list[tuple[int, int, bool]], int]:
    """The printed lines in ``rows`` (each row's ink), as :func:`printed_lines` finds them:
    returns each line's (first row, row after the last, full height), and their usual height
    in rows. No lines if there's no ink."""
    busiest = max(rows, default=0)
    if busiest == 0:
        return [], 0
    floor = max(1, busiest // 20)
    runs: list[tuple[int, int, int]] = []  # (first row, row after the last, ink)
    start: int | None = None
    for number, count in enumerate([*rows, 0]):
        if count >= floor and start is None:
            start = number
        elif count < floor and start is not None:
            runs.append((start, number, sum(rows[start:number])))
            start = None
    half_the_ink = sum(ink for _, _, ink in runs) / 2
    counted = 0
    usual = 0
    for height, run_ink in sorted((end - begin, ink) for begin, end, ink in runs):
        counted += run_ink
        usual = height
        if counted >= half_the_ink:
            break
    lines: list[tuple[int, int, bool]] = []  # (first row, row after the last, full height)
    for begin, end, _ in runs:
        tall = 2 * (end - begin) >= usual
        if lines and 2 * (begin - lines[-1][1]) < usual and not (tall and lines[-1][2]):
            lines[-1] = (lines[-1][0], end, tall or lines[-1][2])
        else:
            lines.append((begin, end, tall))
    return lines, usual


# --- Text the layout model left out ----------------------------------------------------------


class Unboxed(NamedTuple):
    """A printed line found outside every box of a page (:func:`unboxed_text`)."""

    box: tuple[int, int, int, int]  # where its ink is, in pixels (x0, y0, x1, y1, y going down)
    marks: int  # the separate marks (letters, or words whose letters touch) in it
    stroked: bool  # its ink is drawn in strokes, as type is (not a mottled background)


def unboxed_text(
    image: PageImage, boxes: Sequence[tuple[int, int, int, int]], scale: float
) -> list[Unboxed]:
    """The printed lines of ``image`` that lie outside every one of ``boxes`` (pixels), top
    to bottom: text the layout model didn't put in a box.

    The ink outside the boxes, and away from the page's edge (:data:`UNBOXED_EDGE`: a scan's
    border or the shadow of its binding), is cut into runs of inked rows. A run is a line if
    it's as tall as a line of type can be (:data:`SHORT_LINE` to :data:`UNBOXED_TALLEST`
    points), and isn't solid (a bar, a blot: more than :data:`UNBOXED_SOLID` of it is ink).
    Its marks are the pieces of ink with white between them, across the run: a word's
    letters, a page number's digits, an ornament's one or two pieces. It's ``stroked`` if at
    least :data:`UNBOXED_STROKES` of its ink lies in pieces of rows no longer than
    :data:`STROKE_SHARE` of its height, as type's ink does; a mottled or stained background
    is drawn in long stretches (and so is bold or typewritten type, now and then: a line
    that isn't stroked may still be text).
    """
    width, height = image.width, image.height
    table = _ink_table(image.ink)
    mask = bytearray(width * height)
    edge_x, edge_y = int(UNBOXED_EDGE * width), int(UNBOXED_EDGE * height)
    for row in range(edge_y, height - edge_y):
        green = row * image.stride + 1
        ink = image.pixels[green : green + width * 3 : 3].translate(table)
        mask[row * width + edge_x : (row + 1) * width - edge_x] = ink[edge_x : width - edge_x]
    clamped = [image.clamp(box) for box in boxes]
    for x0, y0, x1, y1 in clamped:
        empty = bytes(x1 - x0)
        for row in range(y0, y1):
            mask[row * width + x0 : row * width + x1] = empty
    counts = [mask.count(1, row * width, (row + 1) * width) for row in range(height)]
    shortest, tallest = SHORT_LINE * scale, UNBOXED_TALLEST * scale
    found: list[Unboxed] = []
    start: int | None = None
    for row, count in enumerate([*counts, 0]):
        if count and start is None:
            start = row
        elif not count and start is not None:
            top, bottom, start = start, row, None
            if not shortest <= bottom - top <= tallest:
                continue
            across = 0
            longest = max(2, int(STROKE_SHARE * (bottom - top)))
            for inked in range(top, bottom):
                across |= int.from_bytes(bytes(mask[inked * width : (inked + 1) * width]))
            pieces = [match.span() for match in _INK_RUN.finditer(across.to_bytes(width))]
            area = (bottom - top) * sum(end - begin for begin, end in pieces)
            total = sum(counts[top:bottom])
            if area and total <= UNBOXED_SOLID * area:
                for box, marks in _line_parts(mask, width, top, bottom, pieces, clamped):
                    found.append(Unboxed(box, marks, _stroked(mask, width, box, longest)))
    return found


def _stroked(mask: bytearray, width: int, box: tuple[int, int, int, int], longest: int) -> bool:
    """Whether the ink in ``box`` (pixels of ``mask``) is drawn in strokes, as type is: at
    least :data:`UNBOXED_STROKES` of it in pieces of rows no longer than ``longest``. Measured
    for each part of a line on its own, so a stain beside a heading on the same rows doesn't
    make the heading's ink look like a stain's."""
    x0, y0, x1, y1 = box
    ink = stroked = 0
    for row in range(y0, y1):
        line = bytes(mask[row * width + x0 : row * width + x1])
        ink += line.count(1)
        stroked += sum(len(run) for run in _INK_RUN.findall(line) if len(run) <= longest)
    return stroked >= UNBOXED_STROKES * ink


def _line_parts(
    mask: bytearray,
    width: int,
    top: int,
    bottom: int,
    pieces: Sequence[tuple[int, int]],
    boxes: Sequence[tuple[int, int, int, int]],
) -> list[tuple[tuple[int, int, int, int], int]]:
    """A line's pieces of ink (``pieces``: columns, left to right, in rows ``top`` to
    ``bottom`` of ``mask``) as boxes that reach into none of ``boxes``, each with how many
    pieces it holds: a line beside a box, or above its top and beside it, is cut in two
    there, so reading it doesn't read the box's lines again. So is a line with a gap wider
    than :data:`UNBOXED_GUTTER` line heights in it: the gutter between two columns."""
    parts: list[tuple[tuple[int, int, int, int], int]] = []
    gutter = UNBOXED_GUTTER * (bottom - top)
    for begin, end in pieces:
        rows = [
            row for row in range(top, bottom) if 1 in mask[row * width + begin : row * width + end]
        ]
        box = (begin, rows[0], end, rows[-1] + 1)
        if parts:
            (x0, y0, x1, y1), marks = parts[-1]
            joined = (x0, min(y0, box[1]), end, max(y1, box[3]))
            if begin - x1 <= gutter and not any(_crosses(joined, other) for other in boxes):
                parts[-1] = (joined, marks + 1)
                continue
        parts.append((box, 1))
    return parts


_INK_RUN = re.compile(rb"\x01+")


# --- Reading a page --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScannedPage:
    """One scanned page as read: its blocks in reading order, and what was left out."""

    page: int
    blocks: tuple[BlockText, ...]
    left: tuple[tuple[str, float], ...] = ()  # (label, score) of boxes not read
    seconds: float = 0.0
    layout_failed: str | None = None  # the layout model failed: the whole page was one block
    # Printed lines outside every box, not read: pipelines 4 and 5 only. Since 6 they're read
    # (_left_out_lines), and a read that fails is its block's problem.
    missed: str | None = None

    @property
    def problem(self) -> str | None:
        """Why some of the page's text may be missing, if it may be."""
        problems = [block.problem for block in self.blocks if block.problem]
        return problems[0] if problems else self.missed

    def to_json(self) -> dict[str, Any]:
        return {
            "page": self.page,
            "seconds": self.seconds,
            "layout_failed": self.layout_failed,
            "missed": self.missed,
            "left": [list(item) for item in self.left],
            "blocks": [
                {
                    "label": block.label.value,
                    "score": block.score,
                    "box": list(block.box),
                    "role": block.role.value,
                    "band": block.band.value if block.band else None,
                    "column": block.column,
                    "text": block.text,
                    "lines": block.lines,
                    "line_height": block.line_height,
                    "seconds": block.seconds,
                    "attempts": block.attempts,
                    "problem": block.problem,
                }
                for block in self.blocks
            ],
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ScannedPage:
        """Read back :meth:`to_json`'s output.

        Raises:
            ValueError: if it isn't that.
        """
        try:
            blocks = tuple(
                BlockText(
                    label=Label(item["label"]),
                    score=float(item["score"]),
                    box=(
                        float(item["box"][0]),
                        float(item["box"][1]),
                        float(item["box"][2]),
                        float(item["box"][3]),
                    ),
                    role=Role(item["role"]),
                    band=Band(item["band"]) if item["band"] else None,
                    column=int(item["column"]),
                    text=str(item["text"]),
                    lines=int(item["lines"]),
                    line_height=float(item["line_height"]),
                    seconds=float(item["seconds"]),
                    attempts=int(item["attempts"]),
                    problem=str(item["problem"]) if item["problem"] else None,
                )
                for item in data["blocks"]
            )
            return cls(
                page=int(data["page"]),
                blocks=blocks,
                left=tuple((str(label), float(score)) for label, score in data["left"]),
                seconds=float(data["seconds"]),
                layout_failed=str(data["layout_failed"]) if data["layout_failed"] else None,
                # Not in pages saved before pipeline 4 (scripts/ocr_bench.py's old runs).
                missed=str(data["missed"]) if data.get("missed") else None,
            )
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"not a scanned page: {error}") from error


def read_page(
    document: Any,
    index: int,
    detector: Detector,
    reader: BlockReader,
    *,
    scale: float = RENDER_SCALE,
    merge_area: float = MERGE_AREA,
) -> ScannedPage:
    """Lay out and read one scanned page of an open PDF (see the module docstring)."""
    started = time.monotonic()
    page = document[index]
    rotation = int(page.get_rotation())
    try:
        image = render_page(page, index, scale)
        if _wrongly_turned(image, rotation):  # its print is upright as drawn: read it so
            page.set_rotation(0)
            image = render_page(page, index, scale)
        width, height = (float(value) for value in page.get_size())  # as shown: turned
        to_shown = _page_to_shown(page)
        layout_failed = None
        try:
            found_regions = detector.detect(page, width, height)
        except Exception as error:  # the layout model failed: read the whole page as one block
            layout_failed = f"the layout model failed: {error}"
            regions = [Region(Label.TEXT, 0.0, 0.0, 0.0, width, height)]
        else:  # from here on, every box is where it is on the page as it's shown
            regions = [_shown_region(to_shown, region) for region in found_regions]
        planned, left_out = plan_page(regions, merge_area=merge_area)
        to_pixel = _page_to_pixel(page, image.width, image.height)
        drawn = [_shown_region(to_shown, region) for region in _drawn_text(page)]
    finally:
        if page.get_rotation() != rotation:
            page.set_rotation(rotation)  # the open document is left as it was
        page.close()
    scale = image.scale  # lower than asked on a huge page

    # Printed lines the layout model put in no box are read too, as boxes of their own.
    unboxed = _left_out_lines(image, to_pixel, [*regions, *drawn], planned, scale)
    to_page = _pixel_to_page(to_pixel)
    extra = [_page_region(to_page, group.box) for group in unboxed]
    found = {id(region): group for region, group in zip(extra, unboxed, strict=True)}
    if extra:
        planned, left_out = plan_page([*regions, *extra], merge_area=merge_area)
    if not planned:  # nothing to read: the model never sees the page, so it can't invent text
        return ScannedPage(
            index,
            (),
            tuple((r.label.value, r.score) for r in left_out),
            time.monotonic() - started,
            layout_failed,
        )

    # The printed lines of each box (not its margin), to tell a reply that stopped early.
    printed = [printed_lines(image, pixel_box(to_pixel, item.region, 0.0)) for item in planned]
    least = [
        _left_out_least(found[id(item.region)], floor) if id(item.region) in found else floor
        for item, lines in zip(planned, printed, strict=True)
        for floor in [fewest_chars(item.region, lines.lines, lines.height / scale, lines.full)]
    ]
    bands = [number for number, item in enumerate(planned) if item.band is not None]
    together = read_together(
        reader,
        image,
        [pixel_box(to_pixel, planned[number].region, CROP_MARGIN) for number in bands],
        [least[number] for number in bands],
    )
    blocks = []
    for number, item in enumerate(planned):
        region = item.region
        pixels = pixel_box(to_pixel, region, CROP_MARGIN)
        if together is not None and item.band is not None:
            texts, seconds_together = together
            text, seconds, attempts, problem = texts[bands.index(number)], 0.0, 0, None
            if number == bands[0]:
                seconds, attempts = seconds_together, 1
        else:
            text, seconds, attempts, problem = read_block(
                reader, image, pixels, max_chars(region), least[number]
            )
        if (group := found.get(id(region))) is not None:
            text, problem = _left_out_text(text, problem, least[number], group)
        blocks.append(
            BlockText(
                label=region.label,
                score=region.score,
                box=(region.x0, region.y0, region.x1, region.y1),
                role=item.role,
                band=item.band,
                column=item.column,
                text=text,
                lines=printed[number].lines,
                line_height=printed[number].height / scale,
                seconds=seconds,
                attempts=attempts,
                problem=problem,
            )
        )
    return ScannedPage(
        index,
        tuple(_without_repeats(blocks)),
        tuple((r.label.value, r.score) for r in left_out),
        time.monotonic() - started,
        layout_failed,
    )


class LeftOut(NamedTuple):
    """A box of printed lines outside every box of a page, to read (:func:`_left_out_lines`)."""

    box: tuple[int, int, int, int]  # pixels (x0, y0, x1, y1, y going down)
    stroked: bool  # any of its lines is drawn in strokes, as type is
    marks: int  # the marks in its lines
    cut: bool  # one of its lines runs on into a box that is read (:func:`_runs_into`)


# What MiniCPM-OCR writes for a picture with no text in it.
_NO_TEXT = re.compile(r"\s*\[non-text\]\s*", re.IGNORECASE)
# The same mark where it comes with text: on a line of its own, or opening or closing the
# reply ("[Non-Text]\nCHAPTER I. Down the Rabbit-Hole", where the box also holds a rule or an
# ornament).
_NO_TEXT_LINE = re.compile(r"^[ \t]*\[non-text\][ \t]*(?:\n|\Z)", re.IGNORECASE | re.MULTILINE)
_NO_TEXT_START = re.compile(r"\A\s*\[non-text\]\s*", re.IGNORECASE)
_NO_TEXT_END = re.compile(r"\s*\[non-text\]\s*\Z", re.IGNORECASE)


def without_no_text_mark(text: str) -> str:
    """``text`` without MiniCPM-OCR's mark for no text ("[Non-Text]") where the model writes
    it: on a line of its own, or at the start or end of a reply. It's the model's answer,
    not the book's text, so taking it out loses nothing; spoken, it's two words too many.
    The words inside a line of text ("as the label [non-text] says") are kept."""
    text = _NO_TEXT_LINE.sub("", text)
    text = _NO_TEXT_START.sub("", text)
    return _NO_TEXT_END.sub("", text)


def _left_out_least(group: LeftOut, floor: int) -> int:
    """The fewest characters a reply should have for a box of left-out lines, given
    ``floor``, a text box's (:func:`fewest_chars`). Lines drawn in strokes, as type is, are
    held to it. So is ink that isn't, with :data:`UNBOXED_DOUBTFUL_MARKS` marks or more: it's
    too like lines of letters (bold, worn or blurred type on a noisy scan, or a whole page
    of it under a picture the layout model isn't sure of) to let a reply that stopped early
    pass, and an empty reply there fails too. A mottled background or a smudge has fewer
    marks, and the model finding no text there is no failure: 0."""
    if group.stroked or group.marks >= UNBOXED_DOUBTFUL_MARKS:
        return max(1, floor)
    return 0


def _left_out_text(
    text: str, problem: str | None, least: int, group: LeftOut
) -> tuple[str, str | None]:
    """The text read in a box of printed lines the layout model left out, and why it may be
    incomplete. The model's answer for no text ("[Non-Text]") is no text: for lines drawn in
    strokes, as type is, that's a failed read. In ink that isn't (a mottled background, a
    smudge), a reply with fewer than two letters or digits ("i", "-") is the model guessing
    at the ink, and is left out too: a failed read too if the ink has many marks
    (:func:`_left_out_least`).

    A box whose lines run on into a box the layout model drew (:attr:`LeftOut.cut`: that box
    is narrower than its lines) names the page when text is read in it: the lines' ends are
    read apart from their starts, so they may be spoken out of order. (A stain beside a box
    that reads as no text is nothing out of order.)"""
    if _NO_TEXT.fullmatch(text) or (not group.stroked and sum(c.isalnum() for c in text) < 2):
        text = ""
        problem = problem or short_reason(text, least)
    if problem is not None:
        problem = f"printed lines the layout model left out of its boxes: {problem}"
    elif group.cut and text:
        problem = (
            "a box the layout model drew cut its printed lines short, so part of them was "
            "read apart from the rest and may be out of order"
        )
    return text, problem


def _drawn_text(page: Any) -> list[Region]:
    """Where the page's own visible text is (a stamp on a scan, pdf-PDF-14), as boxes in PDF
    page coordinates (as drawn, before the page is turned). The PDF holds it as text, so it
    isn't printed lines of the scan that the layout model left out. (An earlier OCR's text
    layer is drawn invisible, so it's no ink, and isn't counted.)"""
    boxes = []
    for obj in page.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_TEXT,), max_depth=3):
        mode = pdfium_c.FPDFTextObj_GetTextRenderMode(obj.raw)
        if mode == pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE:
            continue
        left, bottom, right, top = (float(value) for value in obj.get_bounds())
        boxes.append(Region(Label.TEXT, 1.0, left, bottom, right, top))
    return boxes


def _left_out_lines(
    image: PageImage,
    to_pixel: Callable[[float, float], tuple[float, float]],
    regions: Sequence[Region],
    planned: Sequence[Planned],
    scale: float,
) -> list[LeftOut]:
    """The page's printed lines outside every box (:func:`unboxed_text`), as the layout model
    leaves out a paragraph or a heading now and then, gathered into boxes to read (pixels),
    top to bottom.

    None unless they have :data:`UNBOXED_MARKS` marks or more between them: an ornament, a
    row of stars or a page number alone isn't read. Fewer marks are read only where they run
    on into a box that's read (:func:`_runs_into`): a box that clips a line's last word
    names the page, never loses the word without a word. Lines no more than
    :data:`UNBOXED_GROUP` line heights apart are one box, unless that box would reach into
    another box. Furniture and pictures count as boxes, except a picture the layout model
    isn't sure of (under :data:`FURNITURE_SCORE`), whatever else the page has: it can take
    faint or decorated text for one, a whole page or the body under a chapter's heading. A
    real picture's ink is mostly too tall or too solid to be taken for printed lines
    (:func:`unboxed_text`). A page with dark paper (its ink threshold under
    :data:`UNBOXED_INK`) isn't checked: there, ink can't be told from the paper's grain."""
    if image.ink < UNBOXED_INK:
        return []
    boxes = [
        pixel_box(to_pixel, region, CROP_MARGIN)
        for region in [*regions, *(item.region for item in planned)]
        if region.label is not Label.PICTURE or region.score >= FURNITURE_SCORE
    ]
    read = [pixel_box(to_pixel, item.region, CROP_MARGIN) for item in planned]
    found = unboxed_text(image, boxes, scale)
    if sum(line.marks for line in found) < UNBOXED_MARKS:
        # Too little to read on its own, unless it runs on into a box that's read: then the
        # box cut a line short by a word or two, and that word is read (naming the page).
        found = [line for line in found if any(_runs_into(line.box, box) for box in read)]
    groups: list[tuple[LeftOut, int]] = []  # (the box so far, its tallest line)
    for line in found:
        x0, y0, x1, y1 = line.box
        cut = any(_runs_into(line.box, box) for box in read)
        for number in range(len(groups) - 1, -1, -1):
            group, tallest = groups[number]
            gx0, gy0, gx1, gy1 = group.box
            tallest = max(tallest, y1 - y0)
            union = (min(gx0, x0), min(gy0, y0), max(gx1, x1), max(gy1, y1))
            apart = max(x0 - gx1, gx0 - x1)  # across: under 0 if they share columns
            if (
                y0 - gy1 <= UNBOXED_GROUP * tallest
                and apart <= UNBOXED_GUTTER * tallest
                and not any(
                    _crosses(union, other)
                    for other in [
                        *boxes,
                        *(group[0].box for index, group in enumerate(groups) if index != number),
                    ]
                )
            ):
                joined = LeftOut(
                    union,
                    group.stroked or line.stroked,
                    group.marks + line.marks,
                    group.cut or cut,
                )
                groups[number] = (joined, tallest)
                break
        else:
            groups.append((LeftOut(line.box, line.stroked, line.marks, cut), y1 - y0))
    return [group for group, _ in groups]


def _runs_into(line: tuple[int, int, int, int], box: tuple[int, int, int, int]) -> bool:
    """Whether the ink of a line left out (pixels) runs on into ``box`` (pixels, with its crop
    margin), as a line does when the layout model drew its box narrower than its lines: the
    two are level (half the line's height or more on the box's rows), and no more than
    :data:`UNBOXED_GUTTER` line heights apart across, as a line's words are. Further apart,
    it's the next column."""
    height = line[3] - line[1]
    level = min(line[3], box[3]) - max(line[1], box[1])
    apart = max(box[0] - line[2], line[0] - box[2])
    return 2 * level >= height and apart <= UNBOXED_GUTTER * height


def _crosses(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _pixel_to_page(
    to_pixel: Callable[[float, float], tuple[float, float]],
) -> Callable[[float, float], tuple[float, float]]:
    """The inverse of ``to_pixel`` (:func:`_page_to_pixel`, an affine map): pixels to points of
    the page as it's shown."""
    ox, oy = to_pixel(0.0, 0.0)
    ax, ay = to_pixel(1.0, 0.0)
    bx, by = to_pixel(0.0, 1.0)
    ax, ay, bx, by = ax - ox, ay - oy, bx - ox, by - oy
    determinant = ax * by - bx * ay

    def transform(x: float, y: float) -> tuple[float, float]:
        dx, dy = x - ox, y - oy
        return (dx * by - bx * dy) / determinant, (ax * dy - dx * ay) / determinant

    return transform


def _page_region(
    to_page: Callable[[float, float], tuple[float, float]], box: tuple[int, int, int, int]
) -> Region:
    """A box of pixels as a box on the page for text no layout box held (:data:`Label.ORPHAN`,
    read as body text, never joined to another box before it's read)."""
    x0, y0, x1, y1 = box
    corners = [to_page(x, y) for x in (x0, x1) for y in (y0, y1)]
    xs = [x for x, _ in corners]
    ys = [y for _, y in corners]
    return Region(Label.ORPHAN, 0.0, min(xs), min(ys), max(xs), max(ys))


# A word read in two overlapping boxes may come out a little different each time ("fan and
# gloves", "fall and grove"). Words are compared with punctuation aside, but not case: one
# printed word read twice comes out in the same case, so "Rolling" and "rolling" are two
# words. A word with REPEAT_LONG letters or more is near another if they start with the same
# letter and REPEAT_WORD of their letters match ("gloves", "grove"); a shorter word only
# loosely, by its first letter ("fan", "fall"). A repeat has its first and last words the same
# or near, no word that's neither, and at most one loose word in REPEAT_UNLIKE. It lies on
# one line of each box's text, and is at least REPEAT_PART words long. A shorter one must be
# the lower box's whole first line, every word the same, starting with a small letter: the
# end of the upper box's sentence ("vanished completely." on a line of its own), not a line
# of its own ("Good night." answering "... Good night.").
REPEAT_WORD = 0.7
REPEAT_LONG = 4
REPEAT_PART = 5
REPEAT_UNLIKE = 4
_WORD = re.compile(r"\S+")
_LETTERS = re.compile(r"[\W_]+")


def _without_repeats(blocks: Sequence[BlockText]) -> list[BlockText]:
    """The blocks with the text two overlapping boxes both read said once.

    On a skewed or noisy scan the layout model's boxes can overlap by a few points, and a
    line on the boundary is read in both. When two boxes in the same column overlap, and the
    words that end the upper box's text are the ones that start the lower box's
    (:func:`_repeat_length`), they're dropped from the lower box. Never more than the strip
    the two pictures share could hold (:data:`CHAR_AREA` square points a character), nor any
    text of boxes that don't overlap: boxes that only touch, or lie a few points apart (a
    heading over its paragraph), can't have read one line twice, so their text's own
    repetition is kept.
    """
    kept = list(blocks)
    for lower_number, lower in enumerate(kept):
        for upper in kept[:lower_number]:
            strip = _shared_strip(upper, lower)
            if strip <= 0:
                continue
            cut = _repeat_length(upper.text, lower.text, int(strip / CHAR_AREA))
            if cut:
                kept[lower_number] = lower = replace(lower, text=lower.text[cut:].lstrip())
                break
    return kept


def _shared_strip(upper: BlockText, lower: BlockText) -> float:
    """How much of the page (square points) the pictures read for ``upper`` and the box
    under it, ``lower``, both hold, if they're in the same column of text, ``upper`` is the
    higher one, and the boxes themselves overlap: 0 otherwise."""
    if (
        upper.column != lower.column
        or upper.band is not None
        or lower.band is not None
        or upper.box[3] <= lower.box[3]  # y goes up: the upper box's top is higher
        or lower.box[3] <= upper.box[1]  # the lower box's top is under the upper's bottom
    ):
        return 0.0
    width = min(upper.box[2], lower.box[2]) - max(upper.box[0], lower.box[0])
    height = lower.box[3] - upper.box[1] + 2 * CROP_MARGIN
    return width * height if width > 0 else 0.0


def _repeat_length(upper: str, lower: str, most: int) -> int:
    """How many characters at the start of ``lower`` repeat the end of ``upper``: the
    longest run of words that ends ``upper`` and starts ``lower``, word for word, allowing a
    few misread words (:func:`_likeness`, :data:`REPEAT_UNLIKE`), no more than ``most``
    characters. 0 if there's none.

    It must lie on one line of each text, and not be the whole of ``upper``'s last line. The
    line read twice is the one on the boundary, the last printed line of the upper box's
    paragraph, so in the upper box it ends a longer line: the model writes each paragraph on
    a line. A line of its own in both is a paragraph answered ("What day would suit you?"
    twice), or a title and the first line under it. Two lines that match ("MISTRESS FORD. /
    What cause of suspicion?" then "MISTRESS PAGE. / What cause of suspicion?") are two
    speakers. It must be :data:`REPEAT_PART` words or more, or the end of a sentence on
    ``lower``'s first line, and the words must be in the same case: "said the Mock
    Turtle." ending one box and "The Mock Turtle sighed" starting the next aren't one line
    read twice. Words that repeat a shorter piece ("twinkle, twinkle, twinkle"), or that
    ``upper`` already has just before them, are the text's own repetition, which can't be
    told from a line read twice: they're kept."""
    tail = [(_LETTERS.sub("", match.group()), match) for match in _WORD.finditer(upper)]
    head = [(_LETTERS.sub("", match.group()), match) for match in _WORD.finditer(lower)]
    tail = [item for item in tail if item[0]]
    head = [item for item in head if item[0]]
    for count in range(min(len(tail), len(head)), 1, -1):
        end = head[count - 1][1].end()
        start = tail[-count][1].start()
        if end > most or "\n" in lower[:end] or "\n" in upper[start:]:
            continue
        if not upper[:start].strip(" \t") or upper[:start].rstrip(" \t").endswith("\n"):
            continue  # the whole of the upper box's last line
        words = [word for word, _ in head[:count]]
        ends = [word for word, _ in tail[-count:]]
        whole_line = lower[end:].lstrip(" \t")[:1] in ("\n", "")
        if count < REPEAT_PART and not (whole_line and ends == words and words[0][0].islower()):
            continue
        likeness = [_likeness(a, b) for a, b in zip(ends, words, strict=True)]
        if likeness[0] < 2 or likeness[-1] < 2 or 0 in likeness:
            continue
        if likeness.count(1) * REPEAT_UNLIKE > count:
            continue
        folded = [word.casefold() for word in words]
        before = [word.casefold() for word, _ in tail[-2 * count : -count]]
        periodic = any(folded[p:] == folded[:-p] for p in range(1, count // 2 + 1))
        if periodic or before == [word.casefold() for word in ends]:
            continue
        return end
    return 0


def _likeness(a: str, b: str) -> int:
    """How alike two words (punctuation left out) are, as one printed word read twice: 3 the
    same, 2 near (a long word misread), 1 loose (a short word misread: the same first
    letter), 0 two words."""
    if a == b:
        return 3
    if a[0] != b[0] or a.casefold() == b.casefold():
        return 0  # not one printed word: in another case, or another word
    near = (
        min(len(a), len(b)) >= REPEAT_LONG
        and a.isupper() == b.isupper()
        and difflib.SequenceMatcher(None, a, b).ratio() >= REPEAT_WORD
    )
    return 2 if near else 1


# --- The job: every page, cached, with the time left -----------------------------------------


class OcrCache:
    """Each read page as a JSON file in ``folder``, so a stopped job resumes.

    ``key`` names what the pages were read with (the PDF, the models, the settings). A folder
    holding pages read some other way is emptied first.

    A page saved by this build is marked as plain text already and loaded as saved: a second
    pass could read the "$" pair an escaped "\\$x\\$" left as math, or find markup the first
    pass's output only looks like. A page saved without the mark, by a build that left the
    model's LaTeX in, goes through :func:`~tomecast.ocr_latex.plain_text` as it's loaded, so
    it's spoken without it, even if that build had the same pipeline version (two changes
    merged with the same number). A block with markup that can't be turned into words keeps
    the rest as plain text and is flagged, as a fresh read of it would be.
    """

    def __init__(self, folder: Path, key: str) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        key_file = folder / "key.txt"
        try:
            old = key_file.read_text()
        except OSError:
            old = None
        if old != key:
            for stale in folder.glob("page-*.json"):
                stale.unlink(missing_ok=True)
            _write_atomic(key_file, key)

    def _path(self, page: int) -> Path:
        return self.folder / f"page-{page + 1:05d}.json"

    def get(self, page: int) -> ScannedPage | None:
        try:
            data = json.loads(self._path(page).read_text("utf-8"))
            result = ScannedPage.from_json(data)
        except (OSError, ValueError):
            return None
        if result.page != page:
            return None
        if isinstance(data, dict) and data.get(_PLAIN_TEXT) is True:
            return result
        return _without_markup(result)

    def put(self, result: ScannedPage) -> None:
        """Save ``result``, whose text the reader already turned into plain text."""
        data = {**result.to_json(), _PLAIN_TEXT: True}
        _write_atomic(self._path(result.page), json.dumps(data, ensure_ascii=False))


# In a cached page saved by a build that turns LaTeX into plain text as it reads.
_PLAIN_TEXT = "plain_text"


def _without_markup(page: ScannedPage) -> ScannedPage:
    """``page`` with any LaTeX left in its text turned into plain text. A block with markup
    that couldn't be turned into words keeps the rest as plain text and is flagged
    (:attr:`~tomecast.ocr_latex.PlainText.problem`), as the reader flags such a read now:
    reading it again could come back worse, with nothing to show it."""
    blocks = []
    for block in page.blocks:
        plain = plain_text(block.text)
        if plain.text != block.text or plain.unresolved:
            block = replace(block, text=plain.text, problem=block.problem or plain.problem)
        blocks.append(block)
    return replace(page, blocks=tuple(blocks))


def cache_key(pdf: Path, settings: Iterable[str]) -> str:
    """The cache key for reading ``pdf`` with ``settings`` (model hashes, scale and so on)."""
    digest = hashlib.sha256()
    with pdf.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return "\n".join([f"pdf={digest.hexdigest()}", f"pipeline={PIPELINE_VERSION}", *settings])


def cache_folder(root: Path, key: str) -> Path:
    """Where the pages read with ``key`` are kept, under Tomecast's data folder ``root``."""
    return root / "cache" / f"ocr-{hashlib.sha256(key.encode()).hexdigest()[:16]}"


def _write_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, "utf-8")
    os.replace(temporary, path)


@dataclass(slots=True)
class TimeLeft:
    """How long the rest of the job should take: the table until :data:`LIVE_AFTER` pages
    with text have been read here, then this machine's own average."""

    per_page: float  # from :func:`seconds_per_page`
    read: list[float] = field(default_factory=list)  # seconds for each page read so far

    def add(self, result: ScannedPage) -> None:
        if result.blocks:
            self.read.append(result.seconds)

    def seconds(self, pages_left: int) -> float:
        if len(self.read) >= LIVE_AFTER:
            return pages_left * statistics.fmean(self.read)
        return pages_left * self.per_page


def seconds_per_page(*, threads: int = 4, gpu: bool = False) -> float:
    """The table's time for a page of text with ``threads`` CPU threads, or on the card.

    Thread counts between the table's use the next smaller one's time, scaled by how many
    more threads there are (reading doesn't speed up fully with threads).
    """
    if gpu:
        return SECONDS_PER_PAGE_GPU
    known = sorted(SECONDS_PER_PAGE_CPU)
    below = [count for count in known if count <= threads]
    base = below[-1] if below else known[0]
    return float(SECONDS_PER_PAGE_CPU[base] * (base / max(1, threads)) ** 0.7)


def estimate_seconds(pages: int, *, threads: int = 4, gpu: bool = False) -> float:
    """How long reading ``pages`` scanned pages should take, before any page is read."""
    return pages * seconds_per_page(threads=threads, gpu=gpu)


Progress = Callable[[int, int, float], None]  # (pages done, pages in all, seconds left)


def ocr_pages(
    path: Path,
    pages: Sequence[int],
    *,
    detector: Detector,
    reader: BlockReader,
    cache: OcrCache | None = None,
    progress: Progress | None = None,
    stop: Callable[[], bool] | None = None,
    time_left: TimeLeft | None = None,
    scale: float = RENDER_SCALE,
    merge_area: float = MERGE_AREA,
    on_page: Callable[[ScannedPage], None] | None = None,
) -> dict[int, ScannedPage]:
    """Read ``pages`` (0-based) of the PDF at ``path``, using the cache where it has them.

    ``on_page`` gets each page as soon as it's read (and cached), then ``progress`` is
    called; ``stop()`` is asked before each page, and if it says so the pages read so far are
    returned (they are cached, so a later run resumes).

    Raises:
        InvalidEbookError: if the PDF can't be opened.
    """
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as error:
        raise InvalidEbookError(f"{path.name} isn't a PDF, or it's damaged") from error
    timer = time_left or TimeLeft(seconds_per_page())
    results: dict[int, ScannedPage] = {}
    try:
        todo = []
        for index in pages:
            cached = cache.get(index) if cache is not None else None
            if cached is not None:
                results[index] = cached
            else:
                todo.append(index)
        for number, index in enumerate(todo):
            if stop is not None and stop():
                break
            result = read_page(
                document, index, detector, reader, scale=scale, merge_area=merge_area
            )
            if cache is not None:
                cache.put(result)
            results[index] = result
            if on_page is not None:
                on_page(result)
            timer.add(result)
            if progress is not None:
                left = len(todo) - number - 1
                progress(len(results), len(pages), timer.seconds(left))
    finally:
        document.close()
    return results


# --- Handing the pages to the PDF reader -----------------------------------------------------

_HYPHEN_END = re.compile("[-\u00ad\u2010\u2011]$")


class ScannedText:
    """OCR'd pages for :func:`tomecast.readers.pdf.read_pdf` (its ``scanned``).

    The reader asks for each page's blocks; pages that aren't here are read from their text
    layer as usual. Line sizes are relative to the body text (1.0), and the reader scales
    them to the body size it finds.

    Raises:
        OcrProblem: if a page couldn't be read cleanly, unless ``accept_problems``.
    """

    def __init__(self, pages: Mapping[int, ScannedPage], *, accept_problems: bool = False) -> None:
        self.pages = dict(pages)
        self._furniture: Furniture | None = None
        flagged = sorted(index for index, page in self.pages.items() if page.problem)
        if flagged and not accept_problems:
            numbers = ", ".join(str(index + 1) for index in flagged[:10])
            more = "" if len(flagged) <= 10 else f" and {len(flagged) - 10} more"
            which = f"page {numbers}" if len(flagged) == 1 else f"pages {numbers}{more}"
            raise OcrProblem(
                f"Some pages couldn't be read cleanly ({which}): the OCR model kept repeating "
                "itself or stopped early, or couldn't read printed lines the layout model left "
                "out, or read part of the lines its box cut short apart from the rest, or wrote "
                "formula markup that couldn't be turned into words, so text may be missing, out "
                "of order or garbled there",
                flagged,
            )

    def __contains__(self, index: object) -> bool:
        return index in self.pages

    def page_blocks(self, index: int, width: float, height: float) -> list[_PageBlock] | None:
        page = self.pages.get(index)
        if page is None:
            return None
        if self._furniture is None:  # once, from every page
            self._furniture = Furniture.of(self.pages.values())
        return page_blocks(page, height, self._furniture)


# A number at the edge of a page is its page number only if it carries on the page numbers
# read in the headers and footers of at least PAGE_NUMBER_PAGES other pages up to this many
# pages before or after it.
PAGE_NUMBER_REACH = 10
PAGE_NUMBER_PAGES = 2
# A heading is a running head the layout model called a heading only if a page up to this many
# pages before it has those words as a header or footer line, or as a heading, already.
RUNNING_HEAD_REACH = 10


@dataclass(frozen=True, slots=True)
class Furniture:
    """The header and footer lines the layout model marked across a scanned book (its page
    headers and footers that were read), for telling page furniture on one page from text
    that looks like it (:func:`page_blocks`). Pages are 0-based.

    ``lines`` maps a band and a line's words (:func:`head_key`: a number at either end, where
    a page number goes in a running head, aside) to where those lines are and what that
    number less the page's index is: (page, y0, y1, offset), the offset ``None`` without
    one. ``numbers`` maps a page to the page numbers in digits in its header and footer lines
    ("24", "[24]"). A header or footer line that's a roman numeral ("IV", "xiv") is in
    neither: it's no evidence (see :meth:`is_page_number`).
    ``seen`` maps a line's words to the pages that have them as a header or footer line or
    as a one-line heading, anywhere on the page (a story's title on its opening page).
    """

    lines: Mapping[tuple[Band, str], tuple[tuple[int, float, float, int | None], ...]] = field(
        default_factory=dict
    )
    numbers: Mapping[int, tuple[int, ...]] = field(default_factory=dict)
    seen: Mapping[str, frozenset[int]] = field(default_factory=dict)

    @classmethod
    def of(cls, pages: Iterable[ScannedPage]) -> Furniture:
        lines: dict[tuple[Band, str], list[tuple[int, float, float, int | None]]] = {}
        numbers: dict[int, list[int]] = {}
        seen: dict[str, set[int]] = {}
        for page in pages:
            for block in page.blocks:
                text = raised_as_text(without_no_text_mark(block.text)).strip()
                if not text or "\n" in text:
                    continue
                key, number = head_key(text)
                if block.band is None:
                    if block.role is Role.HEADING and key:
                        seen.setdefault(key, set()).add(page.page)
                    continue
                if (found := _page_value(text)) is not None:
                    value, roman = found
                    if not roman:
                        numbers.setdefault(page.page, []).append(value)
                elif key:
                    offset = None if number is None else number - page.page
                    where = (page.page, block.box[1], block.box[3], offset)
                    lines.setdefault((block.band, key), []).append(where)
                    seen.setdefault(key, set()).add(page.page)
        return cls(
            {where: tuple(spots) for where, spots in lines.items()},
            {page: tuple(found) for page, found in numbers.items()},
            {key: frozenset(found) for key, found in seen.items()},
        )

    def is_page_number(self, page: int, text: str) -> bool:
        """Whether ``text`` on ``page`` is that page's number: a number in digits ("24",
        "[24]", "Page 24") that carries on the page numbers in digits on at least
        :data:`PAGE_NUMBER_PAGES` pages near it (within :data:`PAGE_NUMBER_REACH`): the
        printed number less the page's index is the same.

        One page isn't enough: a section's number the layout model took for a page header
        (one section a page) would make every other section's number near it fit. A roman
        numeral ("IV", "xiv") never is one this way, wherever it is on the page. Sections
        numbered one a page count up just as page numbers do, so section numerals the layout
        model took for page headers or footers agree with each other and with the rest, and
        nothing on the page tells them apart. A roman page number spoken is noise; a
        section's number left out is a word lost. (Nor is a capital numeral alone in a header
        or footer box the layout model wasn't sure of: it's read as text, see
        :func:`page_blocks`.)"""
        found = _page_value(text)
        if found is None:
            return False
        value, roman = found
        if roman:
            return False
        agree = {
            other
            for other in range(page - PAGE_NUMBER_REACH, page + PAGE_NUMBER_REACH + 1)
            if other != page
            for number in self.numbers.get(other, ())
            if number - other == value - page
        }
        return len(agree) >= PAGE_NUMBER_PAGES

    def runs_at(self, band: Band, text: str, page: int, y0: float, y1: float, slack: float) -> bool:
        """Whether a line with ``text``'s words is a running head: it was marked a header or
        footer line in ``band`` on another page, at this height (y0 to y1, give or take
        ``slack`` points), and a page before this one (within :data:`RUNNING_HEAD_REACH`) has
        those words already.

        The words are compared as :func:`head_key` has them: a number at either end is the
        page's number only if it carries on that line's (the number less the page's index is
        the same), and one line can't have it while the other hasn't. Any other number is
        part of the words, so a numbered heading ("PROP. XII.—Theorem.", "CHAPTER 12") isn't
        the running head of another ("PROP. VI.—Theorem.", "CHAPTER 11 47"). The first page
        with the words is a story's opening page, and they are its title, however near the
        running heads' height it's set: they repeat the title, so they come after it."""
        key, number = head_key(text)
        offset = None if number is None else number - page
        return (
            bool(key)
            and any(
                other != page and low - slack <= y1 and y0 <= high + slack and offset == theirs
                for other, low, high, theirs in self.lines.get((band, key), ())
            )
            and any(page - RUNNING_HEAD_REACH <= other < page for other in self.seen.get(key, ()))
        )


_EDGE_NUMBER = re.compile(r"^\W*(\d{1,5})\b|\b(\d{1,5})\W*$")
_NON_WORD = re.compile(r"[\W_]+")


def head_key(text: str) -> tuple[str, int | None]:
    """A line's words for comparing running heads, and the number at one end of it, if it has
    one there: where a running head's page number goes ("CALCULUS MADE EASY 116" is
    ("calculus made easy", 116)). Case and punctuation are ignored; every other number,
    roman numerals included, is kept ("CH. I] EGYPTIAN" isn't "CH. II] GREEK", and "PROP.
    XII.—Theorem." isn't "PROP. VI.—Theorem."). With a number at both ends, only the first
    is set aside."""
    folded = text.casefold()
    number = None
    match = _EDGE_NUMBER.search(folded)
    if match is not None:
        number = int(match.group(1) or match.group(2))
        folded = folded[: match.start()] + " " + folded[match.end() :]
    return " ".join(_NON_WORD.sub(" ", folded).split()), number


_PAGE_VALUE = re.compile(
    r"^[\s\-\u2013\u2014(\[|]*(?:page\s+)?(?:(\d{1,5})|([ivxlcdm]{1,8}))(?:\s+of\s+\d{1,5})?"
    r"[\s\-\u2013\u2014)\]|]*$",
    re.IGNORECASE,
)
_ROMAN = re.compile(ROMAN_PATTERN)


def _page_value(text: str) -> tuple[int, bool] | None:
    """The number a line that's only a page number gives ("[24]" is 24, "xiv" 14, "Page 3 of
    9" 3), and whether it's in roman numerals, or ``None`` if the line is more than a number
    (as cleanup's ``is_page_number``)."""
    match = _PAGE_VALUE.match(text.strip())
    if match is None:
        return None
    digits, roman = match.groups()
    if digits:
        return int(digits), False
    return (roman_value(roman.upper()), True) if _ROMAN.fullmatch(roman.upper()) else None


# The roles cleanup leaves out by default that a scanned box never keeps: a box the layout
# model calls a caption or a table is read as text, where it stands (see page_blocks).
_READ_AS_TEXT = frozenset({Role.CAPTION, Role.TABLE})


def page_blocks(
    page: ScannedPage, height: float, furniture: Furniture | None = None
) -> list[_PageBlock]:
    """A scanned page's blocks as the PDF reader builds them from a text layer.

    Each box's text becomes one block per paragraph (lines as the model wrote them; blank
    lines split paragraphs). Every paragraph after a box's first ``continues``, so cleanup
    joins it to the one before unless that ended a sentence: a model that kept the printed
    line breaks loses nothing. A box's first paragraph continues if it starts a column or in
    lowercase.

    A box the layout model calls a caption or a table is read as text, where it stands, as a
    paragraph's box is: no block of a scanned page is a caption or a table, so cleanup never
    leaves one out as either. The model's label is a guess from the picture: it calls whole
    paragraphs captions (a proof's "Dem.—Join AD. Since the line BF cuts…"), and it calls
    prose a table (a play's dialogue, a list of equations: "distance x, / velocity v = ẋ,
    / …"). Nor can the words the OCR model read tell them apart: a list of equations reads
    like a table of numbers, and a paragraph's line can start like a caption ("Fig. 21. So,
    draw the line…"). A real caption or table spoken is noise; a line left out is text lost.

    ``furniture`` is what the book's other pages say (:class:`Furniture`; without it, only
    this page). A heading set no bigger than the text, alone on one line in the top or bottom
    fifth of the page, is a running header or footer line only if it's that page's number in
    digits or the words of header or footer lines on other pages at the same height, after a
    page that has them already (:meth:`Furniture.runs_at`; cleanup removes those). Otherwise
    it stays a heading: a story's title its running heads repeat, on its opening page, is the
    story's, and a section's numeral ("VI") is the section's.

    The lines of a header or footer box the layout model wasn't sure of are header or footer
    lines (confident ones aren't read at all), but a capital roman numeral alone on its line
    ("III", "XX") is read as a line of the text, where it stands, as if the model had drawn
    it in the text's box: it may be a section's number, and nothing on the page tells it
    from a roman page number. Whether it counts on from the numerals around it is no test
    either: a line in the section before that's only a numeral ("in the reign of Henry /
    VIII.") breaks the count. A page number spoken is a number too many; a section's number
    left out is a word lost. As any numeral in the text, it stands apart after a sentence's
    end, and is read in a sentence that goes on across it ("The framework into / XX / which
    we wish"), so a page number there doesn't split the sentence (see
    :func:`_numerals_apart`).

    A box the layout model called a footnote is a note only if the page shows it is one
    (:func:`_page_notes`). Any other is a block of the text, read where it was printed, and
    never moved: it carries on the line before it if it starts in lowercase, or if that line
    ends in a word hyphenated over it ("Anglo-" / "Saxon kings"), and starts a paragraph
    otherwise.
    """
    furniture = furniture or Furniture.of((page,))
    body = statistics.median(
        [
            b.line_height
            for b in page.blocks
            if b.role is Role.BODY and b.band is None and b.line_height > 0
        ]
        or [0.0]
    )
    labelled, rests = _page_notes(page)
    # A raised part the OCR LaTeX reader left in marker brackets for the note finder
    # ("asserted\\(^{1}\\)") is plain text from here: spoken as the number it is, never removed.
    page = replace(
        page,
        blocks=tuple(
            replace(block, text=raised_as_text(block.text)) if MARKER_START in block.text else block
            for block in page.blocks
        ),
    )
    blocks: list[_PageBlock] = []
    numerals: list[_PageBlock] = []  # lone capital numerals in header and footer boxes
    column_starts: set[int] = set()  # id() of the first block of each column
    columns_seen: set[int] = set()
    for place, block in enumerate(page.blocks):
        paragraphs = _paragraphs(without_no_text_mark(block.text))
        if not paragraphs:
            continue
        role, band, size = block.role, block.band, 1.0
        if role in _READ_AS_TEXT:
            role = Role.BODY  # read as text, as if it were a paragraph's box
        # A box the layout model called a footnote that isn't a note is the text's.
        from_foot = role is Role.FOOTNOTE and place not in labelled | rests
        if from_foot:
            role = Role.BODY
        if role is Role.HEADING:
            ratio = block.line_height / body if body > 0 and block.line_height > 0 else 1.0
            band = _heading_band(block, ratio, height, page.page, furniture)
            if band is not None:
                role = Role.BODY
            else:
                size = max(1.0, ratio)
        top_of_column = block.column not in columns_seen
        columns_seen.add(block.column)
        x0, y0, x1, y1 = block.box
        total = sum(len(paragraph) for paragraph in paragraphs)
        pitch = (y1 - y0) / max(1, total)
        number = 0
        for paragraph_index, paragraph in enumerate(paragraphs):
            lines = []
            for text in paragraph:
                number += 1
                lines.append(_Line(text, x0, x1, y1 - number * pitch, size))
            built = _PageBlock(lines, page.page, block.column, band=band, role=role)
            built.document_index = block.label is Label.DOCUMENT_INDEX
            first = lines[0].text
            if paragraph_index == 0 and top_of_column:
                column_starts.add(id(built))
            if (
                block.label in _BANDS
                and len(paragraph) == 1
                and _SECTION_NUMBER.fullmatch(first) is not None
            ):
                numerals.append(built)  # read as text, after the page numbers are split off
            elif role is Role.FOOTNOTE:  # a note: its rest carries on the note before it
                built.continues = paragraph_index > 0 or place in rests
                if paragraph_index == 0 and place in labelled:
                    _mark_run_in_label(lines[0])
            elif role is Role.BODY and band is None:
                if from_foot:  # it carries on a word hyphenated over the line above it
                    starts = bool(blocks) and _ends_in_split_word(blocks[-1])
                else:
                    starts = top_of_column
                built.continues = paragraph_index > 0 or starts or _first_letter_is_lowercase(first)
            blocks.append(built)
    _split_page_numbers(blocks, height, page.page, furniture)
    for numeral in numerals:  # a line of the text, as if it were in the text's box
        numeral.band, numeral.continues = None, True
    _numerals_apart(blocks, column_starts)
    return blocks


# --- Footnotes: which of the layout model's footnote boxes are notes ------------------------

_SUPERSCRIPTS = "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
_FROM_SUPERSCRIPT = str.maketrans(_SUPERSCRIPTS, "0123456789")
_TO_SUPERSCRIPT = str.maketrans("0123456789", _SUPERSCRIPTS)
# The note symbols, by their forms: as printed (U+2217 is a text layer's star) or in LaTeX.
_SYMBOLS = {"*": ("*", "\u2217", "\\ast"), "\u2020": ("\u2020", "\\dagger"),
            "\u2021": ("\u2021", "\\ddagger")}  # fmt: skip
_SYMBOL_OF = {form: symbol for symbol, forms in _SYMBOLS.items() for form in forms}
_ANY_SYMBOL = "|".join(re.escape(form) for form in sorted(_SYMBOL_OF, key=len, reverse=True))
# A raised label in LaTeX, as MiniCPM-OCR writes one: "^{1}", "^{a}", "^{\dagger}".
_RAISED = rf"\^\s*\{{?\s*(\d{{1,3}}|[a-z]|{_ANY_SYMBOL})\s*\}}?"
# A number run into a capital ("1See"): see below. Where the page's text has its marker,
# it's put in marker brackets, so cleanup knows it for a label (see _mark_run_in_label).
_RUN_IN_LABEL = re.compile(r"^\s*(\d{1,3})(?=[\"'\u2018\u201c]?[A-Z\u00c0-\u00d6\u00d8-\u00de])")
# A note's label at the start of a box's text, before the note's words: raised in LaTeX
# ("\(^{1}\) See", "$^{a}$ See", "^{2} See") or in marker brackets (as the OCR LaTeX reader
# writes "\(^{1}\)"), a raised number ("¹ See"), a number ("1 See",
# "12. See", "3) See", "[2] See", "(2) See", or run into a capital, "1See", as a text layer
# writes a raised one and the OCR LaTeX reader a raised one that starts a line), or one or
# two symbols ("* See", "†See", "[*] See", "** See"). The group is the label. Symbols
# spaced out or three in a row ("* * *", "***") are a break between sections, not a label.
_LABELS = (
    re.compile(rf"^\s*(?:\\\(|\$)\s*(?:\{{\s*\}})?\s*{_RAISED}\s*(?:\\\)|\$)\s*(?=\S)"),
    re.compile(rf"^\s*{MARKER_START}\s*(\d{{1,3}}|[a-z]|{_ANY_SYMBOL})\s*{MARKER_END}\s*(?=\S)"),
    re.compile(rf"^\s*{_RAISED}\s*(?=\S)"),
    re.compile(rf"^\s*([{_SUPERSCRIPTS}]+)\s*(?=\S)"),
    re.compile(r"^\s*(\d{1,3})[.)]?\s+(?=\S)"),
    re.compile(r"^\s*[\[(]\s*(\d{1,3})\s*[\])]\s*(?=\S)"),
    _RUN_IN_LABEL,
    re.compile(
        rf"^\s*[\[(]?\s*({_ANY_SYMBOL})(?:{_ANY_SYMBOL})?\s*[\])]?\s*(?=\S)(?!{_ANY_SYMBOL})"
    ),
)
# Stars before a quotation mark are an opening quote OCR misread: "**'Tis not me foot".
_QUOTED = re.compile(rf"^\s*(?:{_ANY_SYMBOL})+\s*['\"\u2018\u2019\u201c\u201d]")
_AFTER_TEXT = "[.,;:!?'\"\u2018\u2019\u201c\u201d)\\]]"  # what may come between a word and a marker
# What a raised marker comes after: a word of three letters or more, with any stops, quotes or
# brackets after it ("asserted^1", "EPCA''),¹"), or a stop that ends any word or number, after
# any brackets or quotes ("it.¹", "(1515).¹"). A number raised right after a letter or two, a
# number or a bracket is a power ("x²", "12 m²", "(a + b)²").
_BEFORE_RAISED = (
    rf"(?<![\\\w])[^\W\d_]{{3,}}{_AFTER_TEXT}{{0,4}}"
    rf"|[^\W_][)\]'\"\u2019\u201d]{{0,2}}[.,;:!?]{_AFTER_TEXT}{{0,3}}"
)


def _label(text: str) -> str | None:
    """The note's label a box's text starts with, if it has one (:data:`_LABELS`), on its
    first line or alone on it: a number ("1"), a letter ("a") or a symbol ("*", "†", "‡")."""
    if _QUOTED.match(text):
        return None
    for pattern in _LABELS:
        match = pattern.match(text)
        if match is not None:
            label = match.group(1).translate(_FROM_SUPERSCRIPT)
            return _SYMBOL_OF.get(label, label)
    return None


def _marked(label: str, text: str) -> bool:
    """Whether ``text``, the rest of a page's text, has a marker for a note labelled
    ``label`` (:func:`_label`), written as only a note's marker is written:

    - in marker brackets (:data:`~tomecast.book.MARKER_START`, the label,
      :data:`~tomecast.book.MARKER_END`), as Tomecast's readers mark a note's marker, and as
      the OCR LaTeX reader writes MiniCPM-OCR's "asserted\\(^{1}\\)";
    - raised in a LaTeX group of its own ("\\(^{1}\\)", "$^{1}$"), with nothing to raise;
    - raised ("^1", "^{1}", "¹") after a word of three letters or more, with any stops,
      quotes or brackets after it ("asserted^1", "army¹", "EPCA''),¹"), or after a stop
      that ends any word or number ("it.¹", "(1515).¹");
    - for a symbol, right after a word, a number, a stop, a quote or a bracket ("third*",
      "(1515).*", "algebra.†"), or named in LaTeX ("\\(st^{\\ddagger}\\)").

    Nothing else is proof, because a box proved a note is left out by default. A number on
    the line, not raised ("army1", "said.1"), may be a formula's ("x2", "c1x"), a
    chemical's ("H2O") or a misread letter ("wi1l"). A number raised right after a letter
    or two, a number or a bracket is a power (:data:`_BEFORE_RAISED`; "\\(x^{2}\\)", "ax^2"
    and "\\omega^{2}" too). A star after a space is a name left out ("Lady ***")."""
    forms = _SYMBOLS.get(label, (label,))
    either = "|".join(re.escape(form) for form in forms)
    raised = rf"\^\s*(?:\{{\s*(?:{either})\s*\}}|(?:{either})(?!\w))"  # ^{1}, ^1, not ^{1-k}
    if label.isdigit():  # "¹", but not the start of "¹²"
        raised = rf"(?:{raised}|{label.translate(_TO_SUPERSCRIPT)}(?![{_SUPERSCRIPTS}]))"
    patterns = [
        rf"{MARKER_START}\s*(?:{either})\s*{MARKER_END}",
        rf"(?:\\\(|\$)\s*{raised}\s*(?:\\\)|\$)",  # \(^{1}\)
        rf"(?:{_BEFORE_RAISED})\s*{raised}",  # asserted^1, army¹, it.¹
    ]
    if label in _SYMBOLS:
        printed = "|".join(re.escape(form) for form in forms if not form.startswith("\\"))
        patterns.append(rf"(?:[^\W_]|{_AFTER_TEXT})(?:{printed})")  # third*, (1515).*
        patterns.extend(  # named in LaTeX anywhere: "\\(st^{\\ddagger}\\)"
            rf"{re.escape(form)}(?![A-Za-z])" for form in forms if form.startswith("\\")
        )
    return re.search("|".join(patterns), text) is not None


def _page_notes(page: ScannedPage) -> tuple[frozenset[int], frozenset[int]]:
    """Which of the boxes the layout model called footnotes on ``page`` are notes, as their
    places in the page's boxes: those that start with a note's label (:func:`_label`) whose
    marker is in the page's other text (:func:`_marked`), and the rest of a note: a box set
    right under a note (:func:`_below`) and read after it, the note's next paragraph or a
    note whose marker OCR missed.

    Any other is the text's. The layout model calls the opening line of a paragraph at the
    foot of a page a footnote now and then, and cleanup leaves notes out, so a box is left
    out as a note only on that evidence. A label alone isn't enough: a paragraph may start
    with a number ("3. The third rule", "12 o'clock struck") and OCR may read an opening
    quote as a star. A note whose marker OCR missed is read as text, a doubtful line spoken
    rather than a line of the text lost. Size is no guide either: one line's ink measures
    under 0.9 of the text for a paragraph's opening as often as for a note."""
    text = "\n".join(block.text for block in page.blocks if block.role is not Role.FOOTNOTE)
    labelled: set[int] = set()
    rests: set[int] = set()
    last: int | None = None  # the place of the box before, page furniture aside
    for place, block in enumerate(page.blocks):
        paragraphs = _paragraphs(block.text)
        if block.band is not None or not paragraphs:
            continue
        if block.role is Role.FOOTNOTE:
            label = _label(block.text)
            if label is not None and _marked(label, text):
                labelled.add(place)
            elif last in labelled | rests and _below(block, page.blocks[last]):
                rests.add(place)
        last = place
    return frozenset(labelled), frozenset(rests)


def _mark_run_in_label(line: _Line) -> None:
    """Put a note's own label that runs into its first word ("1See…") in marker brackets.
    Only for a note whose marker is in the page's text (:func:`_page_notes`): cleanup takes
    a number run into a word for a label only in them, so an unmarked "3Com…" keeps its
    number."""
    match = _RUN_IN_LABEL.match(line.text)
    if match is not None:
        start, end = match.span(1)
        line.text = f"{line.text[:start]}{MARKER_START}{match[1]}{MARKER_END}{line.text[end:]}"


def _below(block: BlockText, note: BlockText) -> bool:
    """Whether ``block`` is set right under ``note``: its top within a line of the note's
    foot, and the two share some of their width."""
    x0, y0, x1, top = block.box
    left, foot, right, note_top = note.box
    line = max(block.line_height, note.line_height) or min(top - y0, note_top - foot)
    return abs(foot - top) <= line and min(x1, right) > max(x0, left)


def _ends_in_split_word(block: _PageBlock) -> bool:
    """Whether a block of the text ends in a word hyphenated over its last line ("Anglo-"):
    a letter and a hyphen."""
    if block.role is not Role.BODY or block.band is not None or not block.lines:
        return False
    line = block.lines[-1].text.rstrip()
    return len(line) > 1 and line[-2].isalpha() and _HYPHEN_END.search(line) is not None


def _numerals_apart(blocks: list[_PageBlock], column_starts: Set[int]) -> None:
    """A section's number on a line of its own in the text ("II") isn't run into the line
    after it ("II The night was"), as the rules reader has it: the line after starts a new
    paragraph, unless it starts in lowercase ("designating by K / L / the fraction").

    Only where a section's number can be: right after a heading, first on the page or in its
    column (``column_starts``, the id() of each column's first block), or after a line that
    ended a sentence. A numeral of two letters or more made of I, V and X ("II", "XIV") can
    be one anywhere, so one after verse with no full stop is read apart too. Any other line
    that's only a numeral, in the middle of a sentence, is a formula's or a figure's letter
    ("we may put L = / M / N", "three times / CD."), or the pronoun, and the line after it
    stays in that sentence.

    The numeral itself is cut from the text before it only where that's sure: right after a
    heading, or after a line that ended a sentence ("The first part ends. / II"). Anywhere
    else it stays in the sentence before it, which it often ends: "taller by a head than /
    I.", "in the reign of Henry / VIII.", "under Louis / XIV". There it's put in the block
    of the line before (``blocks`` loses its own), as a text layer has it, so the PDF
    reader never takes it for a section's or a chapter's number on a line of its own: one
    it counted that way broke the count of the section numbers after it. At the top of a
    page or column, the text before it is on another page or in another column, so cleanup
    makes that call: it joins the numeral on only if that text didn't end a sentence
    (``carries_on``). So a section's number after verse with no full stop stays at the
    verse's end ("and the sea II"): out of place, never lost. Nothing here drops a word: it
    only says which lines start paragraphs, and which lines are one."""
    flow: list[tuple[_PageBlock, bool]] = []  # the text, and whether a heading came before
    heading = False
    for block in blocks:
        if block.band is not None:
            continue
        if block.role is Role.BODY:
            flow.append((block, heading))
            heading = False
        elif block.role is Role.HEADING:
            heading = True
    joined: set[int] = set()  # id() of the numerals put in the block before them
    for number, (block, after_heading) in enumerate(flow):
        text = block.lines[0].text.strip()
        if len(block.lines) != 1 or not _SECTION_NUMBER.fullmatch(text):
            continue
        after = flow[number + 1][0] if number + 1 < len(flow) else None
        before = flow[number - 1][0] if number > 0 else None
        top = before is None or id(block) in column_starts
        ended = before is not None and not carries_on([line.text for line in before.lines], [text])
        if before is not None and block.continues and not (top or after_heading or ended):
            # In the sentence before it, on the same page: cleanup would join it on anyway.
            before.lines.append(block.lines[0])
            flow[number] = (before, flow[number - 1][1])
            joined.add(id(block))
        if after is not None and _first_letter_is_lowercase(after.lines[0].text):
            continue  # the sentence goes on after it
        if after_heading or (ended and not top):
            block.continues = False
        if after is not None and (
            after_heading or top or ended or _SMALL_NUMERAL.fullmatch(text) is not None
        ):
            after.continues = False
    blocks[:] = [block for block in blocks if id(block) not in joined]


# A section's number that a formula's or a figure's letters ("M", "CD") or the pronoun ("I")
# seldom are.
_SMALL_NUMERAL = re.compile(r"[IVX]{2,}\.?")


# A page number in square brackets run onto the first or last line: "[24] Della" or
# "pres- [24]". Not in round brackets: a line ending "in the year (1906)" is text.
_RUN_ON_FIRST = re.compile(r"^\s*(\[\d{1,4}\])\s+(\S.*)$")
_RUN_ON_LAST = re.compile(r"^(.*\S)\s+(\[\d{1,4}\])\s*$")


def _split_page_numbers(
    blocks: list[_PageBlock], height: float, page: int, furniture: Furniture
) -> None:
    """Make a page number a header or footer line when the layout model drew it inside the
    first or last box of text, so cleanup removes it as it would any page number. Only body
    text: a heading "IV" at the top of a page is a chapter number. A number in square
    brackets run onto the first or last line ("pres- [24]") is split off too.

    Only the page's own number is split off: one in digits that carries on the page numbers
    of the pages near it (:meth:`Furniture.is_page_number`). Any other number there is text,
    and stays: a citation ending a page ("in their paper [12]"), a reference list's label
    ("[12] Smith, J."), or a roman numeral, at the top or at the foot ("II", "xiv"), which
    may be a section's number."""
    flow = [block for block in blocks if block.band is None]
    if not flow:
        return
    first, last = flow[0], flow[-1]
    line = first.lines[0]
    top = line.baseline >= (1 - BAND_SHARE) * height
    if first.role is Role.BODY and top:
        number, rest = line.text, None
        if (run_on := _RUN_ON_FIRST.match(line.text)) is not None:
            number, rest = run_on.groups()
        if furniture.is_page_number(page, number):
            header = _PageBlock([replace(line, text=number)], first.page, 0, Band.TOP)
            if rest is not None:
                first.lines[0] = replace(line, text=rest)
                blocks.insert(blocks.index(first), header)
            elif len(first.lines) == 1:
                first.band, first.continues = Band.TOP, False
            else:
                first.lines.pop(0)
                blocks.insert(blocks.index(first), header)
    line = last.lines[-1]
    bottom = line.baseline <= BAND_SHARE * height
    if last.band is None and last.role is Role.BODY and bottom:
        number, rest = line.text, None
        if (run_on := _RUN_ON_LAST.match(line.text)) is not None:
            rest, number = run_on.groups()
        if furniture.is_page_number(page, number):
            footer = _PageBlock([replace(line, text=number)], last.page, last.unit + 1, Band.BOTTOM)
            if rest is not None:
                last.lines[-1] = replace(line, text=rest)
                blocks.insert(blocks.index(last) + 1, footer)
            elif len(last.lines) == 1:
                last.band, last.continues = Band.BOTTOM, False
            else:
                last.lines.pop()
                blocks.insert(blocks.index(last) + 1, footer)


def _heading_band(
    block: BlockText, ratio: float, height: float, page: int, furniture: Furniture
) -> Band | None:
    """The band a heading box is really a running header or footer line in, if it is one.

    It must be one line, set no bigger than the text, in the top or bottom fifth of the page
    (as the rules reader's bands are), and then the page's own number in digits, or the
    words of header or footer lines the layout model marked on other pages, at the same
    height give or take a line (:class:`Furniture`). The layout model sometimes calls a
    running head a section header, but the ink is no fair test of size: a title in capitals
    has no ascenders or descenders, so it measures about as tall as lowercase text set
    smaller. A story's title on its opening page (the running heads that repeat it come
    after it), or a numbered heading that differs from them in its number, stays a heading.
    A heading that's a roman numeral ("IV", "xiv") always stays one, at the top or at the
    foot: sections numbered one a page count up just as page numbers do, so other pages'
    numerals can't tell them apart (:meth:`Furniture.is_page_number`), and a page number
    read aloud loses no text."""
    text = block.text.strip()
    if block.lines > 1 or ratio > 1.1 or "\n" in text:
        return None
    _, y0, _, y1 = block.box
    if y0 >= (1 - BAND_SHARE) * height:
        band = Band.TOP
    elif y1 <= BAND_SHARE * height:
        band = Band.BOTTOM
    else:
        return None
    if _SECTION_NUMBER.fullmatch(text):
        return None
    if _page_value(text) is not None:
        return band if furniture.is_page_number(page, text) else None
    slack = block.line_height if block.line_height > 0 else y1 - y0
    return band if furniture.runs_at(band, text, page, y0, y1, slack) else None


def _paragraphs(text: str) -> list[list[str]]:
    """The model's text as paragraphs of lines: blank lines split paragraphs, and a line
    ending in a hyphen stays with the next one (so the hyphenated word is rejoined)."""
    paragraphs: list[list[str]] = [[]]
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if paragraphs[-1]:
                paragraphs.append([])
            continue
        if paragraphs[-1] and not _HYPHEN_END.search(paragraphs[-1][-1]):
            paragraphs.append([])
        paragraphs[-1].append(line)
    return [paragraph for paragraph in paragraphs if paragraph]


def open_pdf(path: Path) -> Any:
    """Open a PDF for :func:`survey`.

    Raises:
        InvalidEbookError: if it isn't a PDF or is damaged.
    """
    try:
        return pdfium.PdfDocument(path)
    except pdfium.PdfiumError as error:
        raise InvalidEbookError(f"{path.name} isn't a PDF, or it's damaged") from error
