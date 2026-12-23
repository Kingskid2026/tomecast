"""The optional AI pass for PDF page layout: a layout model's boxes, the PDF's own words.

A layout model (Docling Heron, :mod:`tomecast.readers.heron`) looks at a picture of the page
and labels boxes on it: page header, page footer, footnote, caption, table, section header,
document index and so on. It never reads the words. Every word comes from the PDF itself
(pypdfium2's characters with their positions, the same ones the rules in
:mod:`tomecast.readers.pdf` use), and is put in the box it sits in:

1. **Words:** the page's characters are cut into words exactly where the rules' line builder
   puts spaces, so a word is never split between two boxes.
2. **Boxes:** each word goes to one box: the text-like box it sits in (the most confident
   one if boxes overlap), else a table, picture or index box, else the nearest box within
   half an em. A word in no box is never dropped: nearby left-over words make a box of their
   own ("orphan" text, as Docling does), read as body text unless it's a lone page number
   at the top or bottom of the page.
3. **Reading order** is our own rule, the same one the rules reader uses for columns: if the
   boxes leave a clear gap down the middle, boxes that cross it cut the page into bands read
   top to bottom, and inside a band the left column comes first (recursively, so three
   columns work too). Headers come first, then the text, then the footnotes, then footers.
4. **Blocks:** each box's words are built into lines and paragraphs by the rules' own line
   and paragraph builder, then given the box's role: headers and footers are page furniture
   (cleanup's "page numbers" switch removes them), footnotes are footnotes (dropped or read
   at the chapter's end, as cleanup's switch says), captions and text on pictures are
   captions, tables are tables, section headers and titles are headings. The first three are
   left out by default, and a label is only the model's guess from a picture, so in such a box
   the rules reader says what each word is: a caption's, a table's, a footnote's, a header's
   or a footer's, or text, read where the box is (:func:`_checked`).
5. **Every word is accounted for:** :func:`check_words` checks that every word of the page
   that isn't a header or footer is in the blocks exactly once. If it isn't, the page is
   read by the rules instead (``HeronLayout.fallbacks`` says which pages and why).
"""

from __future__ import annotations

import statistics
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Protocol

from tomecast.book import MARKER_END, MARKER_START, Band, Role
from tomecast.cleanup import is_page_number
from tomecast.readers.pdf import (
    _MAYBE_END,
    _MAYBE_START,
    _NOTE_START,
    BAND_SHARE,
    FRACTION_SLASH,
    LeftOut,
    _Char,
    _first_letter_is_lowercase,
    _gap,
    _group_lines,
    _PageBlock,
    _reading_units,
    _segments,
    _unit_blocks,
)


class Label(StrEnum):
    """What a layout box holds: Docling's 17 layout classes, in the model's order, plus our
    own label for words no box covered."""

    CAPTION = "caption"
    FOOTNOTE = "footnote"
    FORMULA = "formula"
    LIST_ITEM = "list_item"
    PAGE_FOOTER = "page_footer"
    PAGE_HEADER = "page_header"
    PICTURE = "picture"
    SECTION_HEADER = "section_header"
    TABLE = "table"
    TEXT = "text"
    TITLE = "title"
    DOCUMENT_INDEX = "document_index"
    CODE = "code"
    CHECKBOX_SELECTED = "checkbox_selected"
    CHECKBOX_UNSELECTED = "checkbox_unselected"
    FORM = "form"
    KEY_VALUE_REGION = "key_value_region"
    # Not the model's:
    ORPHAN = "orphan"  # words that no box covered
    # A box the model called a caption, a picture, a table or a footnote, and the rules don't
    # (see _checked).
    DOUBTED = "doubted"


MODEL_LABELS: tuple[Label, ...] = tuple(
    label for label in Label if label not in (Label.ORPHAN, Label.DOUBTED)
)
"""The model's class indices, in order (``MODEL_LABELS[i]`` is class ``i``)."""

# Boxes that hold other things (cells, figures, index entries). A word goes to one of these
# only if no text-like box holds it, so a wrong picture or table box over a paragraph can't
# take the paragraph's words out of the text.
_CONTAINERS = frozenset(
    {Label.TABLE, Label.PICTURE, Label.DOCUMENT_INDEX, Label.FORM, Label.KEY_VALUE_REGION}
)
_FURNITURE = {Label.PAGE_HEADER: Band.TOP, Label.PAGE_FOOTER: Band.BOTTOM}
_ROLES = {
    Label.FOOTNOTE: Role.FOOTNOTE,
    Label.CAPTION: Role.CAPTION,
    Label.PICTURE: Role.CAPTION,  # words drawn on a figure: read only with captions on
    Label.TABLE: Role.TABLE,
    Label.SECTION_HEADER: Role.HEADING,
    Label.TITLE: Role.HEADING,
}
# The roles cleanup leaves out by default: in a box with one, the rules say what each word is
# (see _checked).
_LEFT_OUT = frozenset({Role.FOOTNOTE, Role.CAPTION, Role.TABLE})
SNAP_EMS = 0.5  # a word just outside a box (boxes are often drawn tight) joins the nearest one
ORPHAN_GAP_EMS = 1.5  # left-over words this close together make one orphan box
# A header or footer box at least this sure is page furniture outright. A less sure one (a
# formula line at the foot of a page was called a footer at 0.80) is only a header or footer
# line, which cleanup removes if it's a page number or repeats, like the rules reader's bands.
FURNITURE_SCORE = 0.9
NARROW_SHARE = 0.6  # boxes narrower than this share of the text width can be in a column


@dataclass(frozen=True, slots=True)
class Region:
    """A box the layout model found, in PDF page coordinates (points, y going up). A page is
    laid out with its boxes measured from the corner of the part that's shown, like its
    characters (:meth:`HeronLayout.page_blocks`)."""

    label: Label
    score: float
    x0: float
    y0: float  # bottom
    x1: float
    y1: float  # top

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)


class Detector(Protocol):
    """Finds the layout boxes on one page (Docling Heron, or a fake in tests)."""

    def detect(self, page: Any, width: float, height: float) -> list[Region]: ...


class LayoutMismatch(RuntimeError):
    """The blocks built from the boxes don't hold every word of the page exactly once."""


# --- Words -----------------------------------------------------------------------------------


@dataclass(slots=True)
class _Word:
    chars: list[_Char]

    @property
    def text(self) -> str:
        return "".join(char.text for char in self.chars)

    @property
    def size(self) -> float:
        return max(char.size for char in self.chars)

    def box(self) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1): from just under the baseline to about the cap height."""
        return (
            min(char.x0 for char in self.chars),
            min(char.baseline - 0.2 * char.size for char in self.chars),
            max(char.x1 for char in self.chars),
            max(char.baseline + 0.7 * char.size for char in self.chars),
        )


def page_words(chars: Sequence[_Char]) -> list[_Word]:
    """The page's words, cut exactly where :func:`tomecast.readers.pdf._line_text` puts a
    space: at a segment break, a space character, or a gap between words (see
    :func:`tomecast.readers.pdf._gap`; a gap inside a monospaced glyph's cell isn't one). A
    stacked fraction is the exception: see :func:`check_words`."""
    words: list[_Word] = []
    for segment in _segments(chars):
        previous: _Char | None = None
        for char in segment.chars:
            if previous is None or char.space_before or _gap(previous, char):
                words.append(_Word([char]))
            else:
                words[-1].chars.append(char)
            previous = char
    return words


# What the line builder adds to a line's text: the brackets around a footnote marker and
# around a raised number not yet settled as a marker or an exponent, an exponent's "^"
# ("10⁶" reads "10^6") and a stacked fraction's slash ("8⁄9", see FRACTION_SLASH).
_ADDED = str.maketrans(
    "", "", f"{MARKER_START}{MARKER_END}{_MAYBE_START}{_MAYBE_END}^{FRACTION_SLASH}"
)


def _tokens(text: str) -> list[str]:
    """The words of a built line, or of the page's words, without what the line builder
    adds (see ``_ADDED``), so the two can be compared."""
    return text.translate(_ADDED).split()


# --- Words into boxes ------------------------------------------------------------------------


def _inside(box: tuple[float, float, float, float], region: Region) -> bool:
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    return region.x0 <= x <= region.x1 and region.y0 <= y <= region.y1


def _distance(box: tuple[float, float, float, float], region: Region) -> float:
    dx = max(region.x0 - box[2], box[0] - region.x1, 0.0)
    dy = max(region.y0 - box[3], box[1] - region.y1, 0.0)
    return max(dx, dy)


def _choose(box: tuple[float, float, float, float], size: float, regions: Sequence[Region]) -> int:
    """The index of the region a word goes to, or -1 if none is close enough."""
    holding = [i for i, region in enumerate(regions) if _inside(box, region)]
    if holding:
        # Text-like boxes before containers; then the most confident; then the smallest.
        return min(
            holding,
            key=lambda i: (
                regions[i].label in _CONTAINERS,
                -regions[i].score,
                regions[i].area,
            ),
        )
    near = [(d, i) for i, region in enumerate(regions) if (d := _distance(box, region)) <= (
        SNAP_EMS * size
    )]  # fmt: skip
    return min(near)[1] if near else -1


def _orphan_regions(words: Sequence[_Word], height: float) -> list[tuple[Region, list[_Word]]]:
    """Group left-over words into boxes of their own: words close together share one."""
    boxes = [word.box() for word in words]
    parent = list(range(len(words)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            reach = ORPHAN_GAP_EMS * max(words[i].size, words[j].size)
            dx = max(b[0] - a[2], a[0] - b[2], 0.0)
            dy = max(b[1] - a[3], a[1] - b[3], 0.0)
            if dx <= reach and dy <= reach:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(words)):
        groups.setdefault(find(i), []).append(i)
    result: list[tuple[Region, list[_Word]]] = []
    for members in groups.values():
        group = [words[i] for i in members]
        x0 = min(boxes[i][0] for i in members)
        y0 = min(boxes[i][1] for i in members)
        x1 = max(boxes[i][2] for i in members)
        y1 = max(boxes[i][3] for i in members)
        label = Label.ORPHAN
        # A page number the model missed, alone in the top or bottom fifth of the page.
        if is_page_number(" ".join(word.text for word in group)):
            if y0 >= (1 - BAND_SHARE) * height:
                label = Label.PAGE_HEADER
            elif y1 <= BAND_SHARE * height:
                label = Label.PAGE_FOOTER
        result.append((Region(label, 0.0, x0, y0, x1, y1), group))
    return result


# --- Reading order ---------------------------------------------------------------------------


def _gutter(regions: Sequence[Region]) -> float | None:
    """The x of a clear gap between columns of boxes, or None.

    Only boxes narrower than :data:`NARROW_SHARE` of the text width count, so a title across
    both columns doesn't hide the gap. The gap must be in the middle half of the text, with
    at least one narrow box on each side.
    """
    if len(regions) < 2:
        return None
    left = min(region.x0 for region in regions)
    right = max(region.x1 for region in regions)
    width = right - left
    if width <= 0:
        return None
    narrow = sorted((r for r in regions if r.x1 - r.x0 < NARROW_SHARE * width), key=lambda r: r.x0)
    if len(narrow) < 2:
        return None
    best: tuple[float, float] | None = None
    reach = narrow[0].x1
    for region in narrow[1:]:
        if region.x0 > reach:
            low, high = max(reach, left + 0.25 * width), min(region.x0, left + 0.75 * width)
            if high - low > (best[1] - best[0] if best else 0.0):
                best = (low, high)
        reach = max(reach, region.x1)
    if best is None or best[1] - best[0] < 4.0:  # points: narrower isn't a gutter
        return None
    gutter = (best[0] + best[1]) / 2
    if not any(r.x1 <= gutter for r in narrow) or not any(r.x0 >= gutter for r in narrow):
        return None
    return gutter


def _above_doubted_foot(regions: Sequence[Region]) -> list[Region]:
    """The boxes without the doubted ones that lie under all the others."""
    foot = min((r.y0 for r in regions if r.label is not Label.DOUBTED), default=0.0)
    return [r for r in regions if r.label is not Label.DOUBTED or r.y0 + r.y1 > 2 * foot]


def reading_order(regions: Sequence[Region], depth: int = 0) -> list[list[Region]]:
    """The boxes in reading order, as columns: lists of boxes read one after another.

    Boxes are taken top to bottom. If there's a gutter, a run of boxes that don't cross it
    is read left column first, then right (each side ordered the same way, so a column can
    have columns of its own); a box that crosses the gutter is read where it is.

    If the boxes leave no gutter, the doubted ones under all the others don't count: a narrow
    line centred under two columns is no reason to read across them. Any other doubted box
    counts like the text it is, because without a paragraph the gap may seem to run through it.
    """
    by_top = sorted(regions, key=lambda r: (-r.y1, r.x0))
    gutter = None
    if depth < 3:
        gutter = _gutter(by_top) or _gutter(_above_doubted_foot(by_top))
    if gutter is None:
        return [by_top] if by_top else []
    columns: list[list[Region]] = []
    run: list[Region] = []

    def flush() -> None:
        if not run:
            return
        left = [r for r in run if r.x0 + r.x1 < 2 * gutter]
        right = [r for r in run if r.x0 + r.x1 >= 2 * gutter]
        for side in (left, right):
            columns.extend(reading_order(side, depth + 1))
        run.clear()

    for region in by_top:
        if region.x0 < gutter - 1 and region.x1 > gutter + 1:
            flush()
            columns.append([region])
        else:
            run.append(region)
    flush()
    return columns


def label_role(label: Label) -> Role:
    """The role a box's text gets: footnote, caption (words drawn on a picture too), table,
    heading (section headers and titles), or body (everything else, a document index too).
    Page headers and footers are page furniture rather than a role."""
    return _ROLES.get(label, Role.BODY)


def page_order(regions: Sequence[Region]) -> list[Region]:
    """A page's boxes in the order the AI pass reads them: page headers top to bottom, the
    text in reading order (:func:`reading_order`), the footnotes in the same way, then the
    page footers.

    It needs only the boxes, so it also orders the boxes found on a scanned page that has no
    text layer, for an OCR pass that reads the page box by box.
    """
    headers = [r for r in regions if r.label is Label.PAGE_HEADER]
    footers = [r for r in regions if r.label is Label.PAGE_FOOTER]
    notes = [r for r in regions if r.label is Label.FOOTNOTE]
    flow = [r for r in regions if r.label not in _FURNITURE and r.label is not Label.FOOTNOTE]
    ordered = sorted(headers, key=lambda r: (-r.y1, r.x0))
    for group in (flow, notes):
        ordered.extend(region for column in reading_order(group) for region in column)
    ordered.extend(sorted(footers, key=lambda r: (-r.y1, r.x0)))
    return ordered


# --- Blocks ----------------------------------------------------------------------------------


@dataclass(slots=True)
class PageLayoutResult:
    """One page laid out from its boxes: the blocks, and what went where (for checks)."""

    blocks: list[_PageBlock]
    regions: list[Region]  # every box words went to, orphans included
    furniture_words: list[str] = field(default_factory=list)  # header and footer words
    body_words: list[str] = field(default_factory=list)  # every other word of the page


def layout_page(
    chars: Sequence[_Char],
    regions: Sequence[Region],
    page: int,
    width: float,
    height: float,
    left_out: LeftOut,
) -> PageLayoutResult:
    """Lay out one page from its characters and the model's boxes (see the module docstring).
    ``left_out`` is what the rules take for captions, tables, footnotes, headers and footers
    on the page.

    Raises:
        LayoutMismatch: if the blocks don't hold every non-furniture word exactly once.
    """
    words = page_words(chars)
    regions = list(regions)
    members: list[list[_Word]] = [[] for _ in regions]
    left_over: list[_Word] = []
    for word in words:
        chosen = _choose(word.box(), word.size, regions)
        if chosen < 0:
            left_over.append(word)
        else:
            members[chosen].append(word)
    for region, group in _orphan_regions(left_over, height):
        regions.append(region)
        members.append(group)
    used: list[tuple[Region, list[_Word]]] = []
    for region, group in zip(regions, members, strict=True):
        if group:
            used.extend(_checked(region, group, left_out))

    furniture = [(r, g) for r, g in used if r.label in _FURNITURE]
    body_size = statistics.median(word.size for word in words) if words else 0.0
    banded = {id(r): band for r, g in used if (band := _heading_in_band(r, g, body_size, height))}
    notes = [(r, g) for r, g in used if r.label is Label.FOOTNOTE]
    flow = [
        (r, g)
        for r, g in used
        if r.label not in _FURNITURE and r.label is not Label.FOOTNOTE and id(r) not in banded
    ]
    words_of = {id(region): group for region, group in used}

    blocks: list[_PageBlock] = []
    unit = 0
    for region, group in sorted(
        (item for item in furniture if item[0].label is Label.PAGE_HEADER),
        key=lambda item: (-item[0].y1, item[0].x0),
    ):
        blocks.append(_furniture_block(region, group, page, unit))
    for region, group in used:
        if banded.get(id(region)) is Band.TOP:
            blocks.append(_band_block(group, Band.TOP, page, unit))
    for column in reading_order([region for region, _ in flow]):
        unit += 1
        blocks.extend(_column_blocks(column, words_of, page, unit, left_out))
    for column in reading_order([region for region, _ in notes]):
        unit += 1
        blocks.extend(_column_blocks(column, words_of, page, unit, left_out))
    unit += 1
    for region, group in used:
        if banded.get(id(region)) is Band.BOTTOM:
            blocks.append(_band_block(group, Band.BOTTOM, page, unit))
    for region, group in sorted(
        (item for item in furniture if item[0].label is Label.PAGE_FOOTER),
        key=lambda item: (-item[0].y1, item[0].x0),
    ):
        blocks.append(_furniture_block(region, group, page, unit))

    result = PageLayoutResult(
        blocks=blocks,
        regions=[region for region, _ in used],
        furniture_words=[word.text for r, group in furniture if _outright(r) for word in group],
        body_words=[
            word.text
            for region, group in used
            if not (region.label in _FURNITURE and _outright(region))
            for word in group
        ],
    )
    check_words(words, result)
    return result


def _checked(
    region: Region, words: list[_Word], left_out: LeftOut
) -> list[tuple[Region, list[_Word]]]:
    """A box the model called a caption, a picture, a table or a footnote, with what the rules
    take its words for (``left_out``). Cleanup leaves such text out, and the label is a guess
    from a picture: the model calls paragraphs, headings and lists of equations one now and
    then. So what the rules read is the text's (:data:`Label.DOUBTED`), read where the box is.

    What the rules keep out of the text stays out of it, whatever the model called the box:
    their footnotes make a footnotes' box, one for each column, and each header, footer, page
    number or line number a header's or a footer's box, outright only if cleanup leaves it out
    without the pass too. The rest stays one box, and :func:`_column_blocks` tells a table's
    cells in it from the text."""
    role = label_role(region.label)
    if role not in _LEFT_OUT:
        return [(region, words)]
    text: list[_Word] = []
    notes: dict[int, list[_Word]] = {}  # by column
    bands: dict[int, tuple[_PageBlock, list[_Word]]] = {}  # by the rules' block
    for word in words:
        block = _ruled(word, left_out)
        if block is not None and block.band is not None:
            bands.setdefault(id(block), (block, []))[1].append(word)
        elif block is not None and block.role is Role.FOOTNOTE:
            notes.setdefault(block.unit, []).append(word)
        else:
            text.append(word)
    if role is Role.FOOTNOTE and not text and not bands and len(notes) == 1:
        return [(region, words)]
    result: list[tuple[Region, list[_Word]]] = []
    if text:
        if role is Role.FOOTNOTE and len(text) < len(words):
            region = _around(region.label, region.score, text)  # the notes are read last
        if not any(_agreed(word, role, left_out) for word in text):
            region = replace(region, label=Label.DOUBTED)
        result.append((region, text))
    result += [(_around(Label.FOOTNOTE, region.score, group), group) for group in notes.values()]
    for block, group in bands.values():
        label = Label.PAGE_HEADER if block.band is Band.TOP else Label.PAGE_FOOTER
        result.append((_around(label, 1.0 if block.furniture else 0.0, group), group))
    return result


def _ruled(word: _Word, left_out: LeftOut) -> _PageBlock | None:
    """The rules' block that all of ``word`` is in, if it isn't the page's text to them."""
    blocks = [left_out.get(id(char)) for char in word.chars]
    return blocks[0] if all(block is blocks[0] for block in blocks) else None


def _agreed(word: _Word, role: Role, left_out: LeftOut) -> bool:
    """Whether the rules give all of ``word`` this ``role`` too."""
    block = _ruled(word, left_out)
    return block is not None and block.role is role


def _around(label: Label, score: float, words: Sequence[_Word]) -> Region:
    """The box around ``words``."""
    boxes = [word.box() for word in words]
    return Region(
        label,
        score,
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _heading_in_band(
    region: Region, words: Sequence[_Word], body_size: float, height: float
) -> Band | None:
    """Whether a heading box is more likely a running header or footer: one line in the top
    or bottom fifth of the page, set no bigger than the page's usual text. (Heron sometimes
    calls a running header a section header.) Such a line becomes a header or footer line
    that cleanup removes only if it repeats, like the rules reader's bands, so a real heading
    there is still read."""
    if region.label not in (Label.SECTION_HEADER, Label.TITLE) or not words:
        return None
    if max(word.size for word in words) > 1.1 * body_size:
        return None
    if len(_group_lines(_segments(_chars(words)))) != 1:
        return None
    if region.y0 >= (1 - BAND_SHARE) * height:
        return Band.TOP
    if region.y1 <= BAND_SHARE * height:
        return Band.BOTTOM
    return None


def _band_block(words: list[_Word], band: Band, page: int, unit: int) -> _PageBlock:
    return _PageBlock(_group_lines(_segments(_chars(words))), page, unit, band=band)


def _outright(region: Region) -> bool:
    """Whether a header or footer box is sure enough to be furniture whatever it says."""
    return region.score >= FURNITURE_SCORE


def _furniture_block(region: Region, words: list[_Word], page: int, unit: int) -> _PageBlock:
    lines = _group_lines(_segments(_chars(words)))
    band = _FURNITURE[region.label]
    return _PageBlock(lines, page, unit, band=band, furniture=_outright(region))


def _chars(words: Sequence[_Word]) -> list[_Char]:
    """The words' characters, in the page's drawing order."""
    return [char for word in words for char in word.chars]


def _column_blocks(
    column: Sequence[Region],
    words_of: dict[int, list[_Word]],
    page: int,
    unit: int,
    left_out: LeftOut,
) -> list[_PageBlock]:
    """The blocks of one column of boxes, in order, with their roles and "may carry on"."""
    blocks: list[_PageBlock] = []
    margin = min(
        (char.x0 for region in column for word in words_of[id(region)] for char in word.chars),
        default=0.0,
    )
    for region in column:
        words = words_of[id(region)]
        role = label_role(region.label)
        whole = all(_agreed(word, role, left_out) for word in words)
        doubted = region.label is Label.DOUBTED or (role in _LEFT_OUT and not whole)
        if doubted and any(_agreed(word, Role.TABLE, left_out) for word in words):
            built = _table_blocks(words, page, unit, left_out)
        elif doubted:  # a caption's lines past its own are read too: see _join_captions
            built = _text_blocks(words, page, unit)
        else:
            lines = _group_lines(_segments(_chars(words)))
            if role in (Role.TABLE, Role.HEADING):
                built = [_PageBlock(lines, page, unit)]
            else:
                built = _unit_blocks(lines, page, unit)
            for block in built:
                block.role = role
        for number, block in enumerate(built):
            block.document_index = region.label is Label.DOCUMENT_INDEX
            first = block.lines[0]
            if block.role is Role.FOOTNOTE:
                # A note without its own label carries on the one before it.
                block.continues = not _NOTE_START.match(first.text)
            elif block.role is not Role.BODY:
                block.continues = False
            elif number == 0 or not doubted:  # past the first, _text_blocks says
                flush = first.x0 <= margin + 0.8 * first.size
                top_of_column = not blocks
                block.continues = (
                    flush
                    and not block.out_of_place  # a caption's block's rest: see _join_captions
                    and (top_of_column or _first_letter_is_lowercase(first.text))
                )
            blocks.append(block)
    return blocks


def _table_blocks(
    words: Sequence[_Word], page: int, unit: int, left_out: LeftOut
) -> list[_PageBlock]:
    """A box with a table in it: the cells the rules take for a table's as a table, in its
    place among the rest, which is text (the paragraph over it, or a column of prose beside
    it)."""
    cells = [word for word in words if _agreed(word, Role.TABLE, left_out)]
    rows = _group_lines(_segments(_chars(cells)))
    rest = [word for word in words if not _agreed(word, Role.TABLE, left_out)]
    blocks = _text_blocks(rest, page, unit)
    top = rows[0].baseline
    at = next((n for n, block in enumerate(blocks) if block.lines[0].baseline < top), len(blocks))
    blocks.insert(at, _PageBlock(rows, page, unit, role=Role.TABLE))
    return blocks


def _text_blocks(words: Sequence[_Word], page: int, unit: int) -> list[_PageBlock]:
    """Words the model called a caption's, a table's or a footnote's, but the rules don't, as
    the rules read text: column by column (a table's box may be drawn around two columns of
    text), in paragraphs, each saying whether it may carry on the one before."""
    return [
        block
        for column in _reading_units(_segments(_chars(words)))
        for block in _unit_blocks(_group_lines(column), page, unit)
    ]


def check_words(words: Sequence[_Word], result: PageLayoutResult) -> None:
    """Check that the blocks hold every word of the page that isn't a header or footer,
    exactly once, and that the header and footer words plus those make up the whole page.

    The line builder writes some raised numbers its own way ("10⁶" as "10^6", a stacked 8
    over 9 as "8⁄9", "3 1⁄2" with a space before the fraction), so the words are compared
    without those marks, and words with a digit in them may be cut differently ("8" and
    "9," on the page, "8⁄9," in the line) as long as they hold the same characters.

    Raises:
        LayoutMismatch: naming a few of the words that are missing or doubled.
    """
    page = Counter(word.text for word in words)
    assigned = Counter(result.body_words) + Counter(result.furniture_words)
    if assigned != page:
        raise LayoutMismatch(_difference(page, assigned))
    spoken = Counter(
        token
        for block in result.blocks
        if not block.furniture
        for line in block.lines
        for token in _tokens(line.text)
    )
    expected = Counter(token for word in result.body_words for token in _tokens(word))
    missing, extra = expected - spoken, spoken - expected
    numbers = all(any(char.isdigit() for char in token) for token in missing + extra)
    if (missing or extra) and not (numbers and _characters(missing) == _characters(extra)):
        raise LayoutMismatch(_difference(expected, spoken))


def _characters(words: Counter[str]) -> Counter[str]:
    return Counter(char for word in words.elements() for char in word)


def _difference(expected: Counter[str], got: Counter[str]) -> str:
    missing = list((expected - got).elements())[:5]
    extra = list((got - expected).elements())[:5]
    return f"words missing: {missing}, words extra: {extra}"


# --- The pass --------------------------------------------------------------------------------


@dataclass(slots=True)
class HeronLayout:
    """The AI layout pass for :func:`tomecast.readers.pdf.read_pdf` (its ``layout``).

    Pages whose boxes can't be trusted (the model failed, or :func:`check_words` found a
    word missing or doubled) are left to the rules, and listed in ``fallbacks``.
    """

    detector: Detector
    fallbacks: list[tuple[int, str]] = field(default_factory=list)  # (page, reason)
    pages: list[PageLayoutResult] = field(default_factory=list)
    seconds: float = 0.0  # time spent in the model and the layout, for the speed estimate

    def page_blocks(
        self,
        page: Any,
        index: int,
        chars: list[_Char],
        width: float,
        height: float,
        left_out: LeftOut,
    ) -> list[_PageBlock] | None:
        started = time.perf_counter()
        try:
            left, bottom = (float(value) for value in page.get_bbox()[:2])
            regions = [  # given as drawn, but chars are measured from that corner
                replace(r, x0=r.x0 - left, y0=r.y0 - bottom, x1=r.x1 - left, y1=r.y1 - bottom)
                for r in self.detector.detect(page, width, height)
            ]
            result = layout_page(chars, regions, index, width, height, left_out)
        except LayoutMismatch as error:
            self.fallbacks.append((index, str(error)))
            return None
        except Exception as error:  # the model itself failed on this page: use the rules
            self.fallbacks.append((index, f"layout model failed: {error}"))
            return None
        finally:
            self.seconds += time.perf_counter() - started
        self.pages.append(result)
        return result.blocks
