"""Reading scanned PDF pages: which pages, which boxes, the loop guard, the cache, the joining.

No model runs here: a fake detector hands out layout boxes and a fake reader stands in for
MiniCPM-OCR. Pages are built by ``pdf_factory`` (a scanned page is a full-page picture) or
drawn as pixels by hand. The text is from O. Henry's "The Gift of the Magi" (1905), which is
in the public domain.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pytest
from pdf_factory import (
    PAGE_HEIGHT,
    PAGE_WIDTH,
    Line,
    PageBuilder,
    PdfPage,
    Picture,
    Rule,
    build_pdf,
    spans,
    wrap,
)

from tomecast.book import MARKER_END, MARKER_START, Band, Role
from tomecast.cleanup import CleanupOptions, clean
from tomecast.ocr_latex import plain_text, raised_as_text
from tomecast.readers.errors import InvalidEbookError, ScannedPdfError
from tomecast.readers.pdf import read_pdf
from tomecast.readers.pdf_layout import Label, Region, label_role
from tomecast.readers.scanned import (
    BODY_LINES,
    BODY_SHARE,
    CHAR_SLACK,
    CROP_MARGIN,
    CUT_THROUGH_LINES,
    LIVE_AFTER,
    MAX_PAGE_PIXELS,
    MOST_READS,
    PIPELINE_VERSION,
    RENDER_SCALE,
    RETRY_TEMPERATURE,
    SECONDS_PER_PAGE_CPU,
    SECONDS_PER_PAGE_GPU,
    SHORT_SHARE,
    SPARSE_SHARE,
    STITCH_GAP,
    TALLEST_LINE,
    UNBOXED_MARKS,
    BlockText,
    Crop,
    Furniture,
    OcrCache,
    OcrProblem,
    PageImage,
    Printed,
    ReadResult,
    ScannedPage,
    ScannedText,
    Survey,
    TimeLeft,
    _page_to_pixel,
    _split,
    cache_folder,
    cache_key,
    estimate_seconds,
    fewest_chars,
    head_key,
    loop_reason,
    max_chars,
    ocr_pages,
    page_blocks,
    pixel_box,
    plan_page,
    printed_lines,
    read_block,
    read_page,
    read_together,
    render_page,
    repeated_tail,
    seconds_per_page,
    short_reason,
    split_box,
    stack,
    survey,
    trim_loop,
    unboxed_text,
    without_no_text_mark,
)
from tomecast.textprep import rules_for

LOOP = "and the " * 40  # what a stuck model writes


def _words(text: str) -> list[str]:
    """The words of ``text``, with words hyphenated over a line break put back together."""
    return re.findall(r"[\w']+", re.sub(r"-\s*\n\s*", "", text))


def _scan(builder: PageBuilder | None = None) -> PdfPage:
    """A scanned page: a picture covering the whole page."""
    return (builder or PageBuilder()).picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page


def _image(rows: Sequence[str], page: int = 0) -> PageImage:
    """A picture drawn by hand: ``#`` is ink, anything else is paper."""
    width = len(rows[0])
    pixels = b"".join(
        bytes([0, 0, 0] if char == "#" else [255, 255, 255]) for row in rows for char in row
    )
    return PageImage(page, width, len(rows), width * 3, pixels, ink=128)


def _lines_image(lines: int, *, height: int = 5, gap: int = 4, width: int = 30) -> PageImage:
    """``lines`` printed lines ``height`` rows tall, ``gap`` rows apart, under a gap."""
    rows = ["." * width] * gap
    for _ in range(lines):
        rows += ["#" * (width - 4) + "...."] * height + ["." * width] * gap
    return _image(rows)


def _skewed_lines(lines: int, degrees: float = 2.0, *, width: int = 600) -> PageImage:
    """``lines`` printed lines (14 rows tall, 24 apart, words 7 pixels wide) scanned askew: each
    slopes down ``degrees``. From about 2 degrees every row has ink from one line or the next,
    so the line finder sees a paragraph as one tall "line", as on a skewed real scan."""
    slope = math.tan(math.radians(degrees))
    rows = []
    for y in range(lines * 24 + int(width * slope) + 8):
        offsets = [y - 4 - x * slope for x in range(width)]
        rows.append(
            "".join(
                "#" if off >= 0 and off % 24 < 14 and off // 24 < lines and x % 8 != 7 else "."
                for x, off in enumerate(offsets)
            )
        )
    return _image(rows)


class FakeReader:
    """Hands out scripted replies in order, running the loop guard on each as a model would."""

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[Crop, int, float]] = []

    def read(
        self,
        crop: Crop,
        *,
        max_tokens: int,
        temperature: float,
        guard: Callable[[str], str | None],
    ) -> ReadResult:
        self.calls.append((crop, max_tokens, temperature))
        text = self.replies.pop(0)
        return ReadResult(text, 2.0, stopped=guard(text))


class LatexReader(FakeReader):
    """A :class:`FakeReader` whose replies go through plain_text, as LlamaOcrReader's do:
    markup it can't turn into words is the read's ``problem``."""

    def read(
        self,
        crop: Crop,
        *,
        max_tokens: int,
        temperature: float,
        guard: Callable[[str], str | None],
    ) -> ReadResult:
        result = super().read(crop, max_tokens=max_tokens, temperature=temperature, guard=guard)
        plain = plain_text(result.text)
        written = len(result.text.strip()) if plain.text != result.text else 0
        return replace(result, text=plain.text, problem=plain.problem, written=written)


class FakeDetector:
    """Hands out each page's boxes in turn (or raises, for a page given as an exception)."""

    def __init__(self, pages: Sequence[list[Region] | Exception]) -> None:
        self.pages = list(pages)
        self.calls = 0

    def detect(self, page: Any, width: float, height: float) -> list[Region]:
        self.calls += 1
        boxes = self.pages.pop(0)
        if isinstance(boxes, Exception):
            raise boxes
        return boxes


def _block(
    text: str,
    box: tuple[float, float, float, float] = (54, 80, 378, 594),
    *,
    label: Label = Label.TEXT,
    role: Role = Role.BODY,
    band: Band | None = None,
    column: int = 1,
    lines: int = 0,
    line_height: float = 11.0,
    problem: str | None = None,
) -> BlockText:
    return BlockText(label, 0.8, box, role, band, column, text, lines, line_height, problem=problem)


# --- Which pages need OCR --------------------------------------------------------------------


def test_the_survey_finds_scans_and_hidden_text_layers(tmp_path: Path) -> None:
    hidden = _scan()
    hidden.lines.append(Line(72, 500, spans("One dollar and eighty-seven cents."), invisible=True))
    illustrated = PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).line("A caption.").page
    pages = [
        PageBuilder().line("One dollar and eighty-seven cents.").page,  # text
        _scan(),  # scanned: only OCR can read it
        PdfPage(),  # blank
        PageBuilder().picture(100, 100, 50, 50).page,  # a small logo
        hidden,  # an earlier OCR's invisible text over the picture
        illustrated,  # a full-page plate with visible text: a text page
    ]
    path = build_pdf(tmp_path / "mixed.pdf", pages)
    document = pdfium.PdfDocument(path)
    try:
        found = survey(document)
    finally:
        document.close()
    assert found == Survey(6, (1,), (4,))
    assert found.needs_ocr
    assert not Survey(3, (), (0, 1)).needs_ocr


def test_a_scan_is_still_refused_without_ocr_with_the_same_message(tmp_path: Path) -> None:
    path = build_pdf(
        tmp_path / "scan.pdf", [_scan(), PageBuilder().line("Della.").page, _scan(), _scan()]
    )
    with pytest.raises(ScannedPdfError) as caught:
        read_pdf(path)
    assert str(caught.value) == (
        "scan.pdf is a scan: its pages are pictures, with no text layer to read. "
        "Reading scanned PDFs (OCR) comes with an add-on"
    )
    assert caught.value.pages == (0, 2, 3)
    assert isinstance(caught.value, InvalidEbookError)


# --- Pages as pictures -----------------------------------------------------------------------


def test_a_page_is_drawn_at_the_scale_and_page_points_map_to_its_pixels(tmp_path: Path) -> None:
    document = pdfium.PdfDocument(build_pdf(tmp_path / "scan.pdf", [_scan()]))
    try:
        page = document[0]
        image = render_page(page, 0, scale=1.0)
        to_pixel = _page_to_pixel(page, image.width, image.height)
        page.close()
    finally:
        document.close()
    assert (image.page, image.width, image.height) == (0, PAGE_WIDTH, PAGE_HEIGHT)
    assert len(image.pixels) == image.stride * image.height
    assert image.pixels[:3] == bytes([150, 150, 150])  # the factory's grey picture
    assert image.ink_rows((0, 0, 10, 3)) == [0, 0, 0]  # grey paper isn't ink
    assert to_pixel(0, PAGE_HEIGHT) == pytest.approx((0, 0), abs=0.1)
    assert to_pixel(PAGE_WIDTH, 0) == pytest.approx((PAGE_WIDTH, PAGE_HEIGHT), abs=0.1)
    assert to_pixel(100, 548) == pytest.approx((100, 100), abs=0.1)


def test_a_huge_page_is_drawn_smaller_and_measured_at_the_scale_it_was_drawn(
    tmp_path: Path,
) -> None:
    """A page of 200 by 200 inches (the most a PDF allows), or a scan saved at 72 points an
    inch, would take gigabytes drawn at 144 dpi. It's drawn no bigger than MAX_PAGE_PIXELS,
    and read at that scale: its type still measures its size in points."""
    huge = PdfPage(width=14400, height=14400)
    huge.pictures.append(Picture(0, 0, 14400, 14400))
    scan = PageBuilder()
    scan.page = PdfPage(width=5100, height=6600)  # a letter page scanned at 600 dpi, as points
    scan.ink_lines(10, y=5000, x=600, marks=40, size=60)
    path = build_pdf(tmp_path / "huge.pdf", [huge, scan.page, _scan()])
    document = pdfium.PdfDocument(path)
    column = Region(Label.TEXT, 0.95, 560, 4060, 3060, 5080)
    lines = "\n".join(f"Line {number}: Della counted the pennies again." for number in range(10))
    try:
        page = document[0]
        image = render_page(page, 0)
        page.close()
        read = read_page(document, 1, FakeDetector([[column]]), FakeReader([lines]))
        page = document[2]
        book_page = render_page(page, 2)
        page.close()
    finally:
        document.close()
    assert image.width * image.height <= MAX_PAGE_PIXELS * 1.001
    assert image.scale == pytest.approx(math.sqrt(MAX_PAGE_PIXELS) / 14400)
    assert (book_page.scale, book_page.width) == (RENDER_SCALE, 2 * PAGE_WIDTH)  # as before
    (block,) = read.blocks
    assert block.text == lines and block.problem is None and read.missed is None
    assert block.lines == 10 and block.line_height == pytest.approx(60, abs=2)


def test_a_box_becomes_pixels_with_a_margin() -> None:
    def to_pixel(x: float, y: float) -> tuple[float, float]:
        return 2 * x, 2 * (100 - y)

    region = Region(Label.TEXT, 0.9, 10, 20, 30, 40)
    assert pixel_box(to_pixel, region, 1.0) == (18, 118, 62, 162)
    assert pixel_box(to_pixel, region, 0.0) == (20, 120, 60, 160)


def test_a_crop_is_a_png_of_the_box_kept_on_the_page() -> None:
    image = _lines_image(2)
    crop = image.crop((2, 1, 12, 9))
    assert (crop.width, crop.height) == (10, 8)
    assert crop.png.startswith(b"\x89PNG\r\n\x1a\n")
    edge = image.crop((-5, -5, 1000, 1000))
    assert (edge.width, edge.height) == (image.width, image.height)


def test_printed_lines_are_counted_from_the_ink() -> None:
    assert printed_lines(_lines_image(3), (0, 0, 30, 31)) == Printed(3, 5.0, 3.0)
    assert printed_lines(_lines_image(1, height=7), (0, 0, 30, 15)) == Printed(1, 7.0, 1.0)
    assert printed_lines(_lines_image(0), (0, 0, 30, 4)) == Printed(0, 0.0, 0.0)
    # The dot over an i, a row above its line, belongs to the line.
    dotted = _image(["." * 10, "..#.......", "." * 10, *["#" * 10] * 6, "." * 10])
    assert printed_lines(dotted, (0, 0, 10, 10)).lines == 1


def _book_lines(full: int, short: int = 0) -> PageImage:
    """Lines as a scan shows them: a row of tall letters, the body of the line, two rows with
    almost no ink, then two rows of descenders (g, p, y). A last line ``short`` tenths long
    follows ``full`` full ones."""
    rows = ["." * 100] * 4
    for tenths in [10] * full + ([short] if short else []):
        line = ["#" * (2 * tenths), *["#" * (8 * tenths)] * 6, "#", "#", "#" * 6, "#" * 6]
        rows += [row.ljust(100, ".") for row in line] + ["." * 100] * 7
    return _image(rows)


def test_a_line_s_descenders_are_part_of_it_not_a_line_of_their_own() -> None:
    # A paragraph of the 1906 test book was counted 9 lines for 6, because the descenders
    # under a nearly empty row looked like lines of their own.
    image = _book_lines(5)
    printed = printed_lines(image, (0, 0, image.width, image.height))
    assert (printed.lines, printed.full) == (5, 5.0)
    # The body of the line, from the tall letters down: not the descenders.
    assert printed.height == 7.0
    # A paragraph's short last line counts for what it holds.
    image = _book_lines(4, short=2)
    printed = printed_lines(image, (0, 0, image.width, image.height))
    assert printed.lines == 5
    assert printed.full == pytest.approx(4.2, abs=0.05)


def test_a_box_is_split_on_an_empty_row_near_the_middle() -> None:
    image = _lines_image(4, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    halves = split_box(image, box)
    assert halves is not None
    top, bottom = halves
    cut = top[3]
    assert top[1] == 0 and bottom[3] == image.height and bottom[1] == cut
    assert image.height // 3 <= cut < 2 * image.height // 3
    assert image.ink_rows((0, cut, image.width, cut + 1)) == [0]
    assert split_box(_lines_image(1), (0, 0, 30, 13)) is None  # too small to split


def test_a_box_is_never_split_through_a_printed_line() -> None:
    # One tall line: tall enough to split, but every row near the middle is in the line, so a
    # cut would go through its letters and the model could read the strips as other words.
    one = _lines_image(1, height=30, gap=4)
    assert one.height >= 24 and split_box(one, (0, 0, one.width, one.height)) is None
    # A line with the dot of an i over a nearly empty row near the middle is still one line.
    dotted = _image(
        ["." * 30] * 4 + ["##" + "." * 28] * 4 + ["." * 30] * 3 + ["#" * 26 + "...."] * 20
    )
    assert split_box(dotted, (0, 0, dotted.width, dotted.height)) is None
    # Two lines: cut in the white between them.
    two = _lines_image(2, height=26, gap=4)
    halves = split_box(two, (0, 0, two.width, two.height))
    assert halves is not None
    cut = halves[0][3]
    assert 30 <= cut <= 34 and two.ink_rows((0, cut, two.width, cut + 1)) == [0]
    # Each half is one line, so neither is split again.
    assert [split_box(two, half) for half in halves] == [None, None]


def test_header_and_footer_lines_are_stacked_into_one_picture() -> None:
    image = _lines_image(2, height=5, gap=4)
    crop = stack(image, [(0, 4, 20, 9), (5, 13, 11, 20)])
    assert (crop.width, crop.height) == (20, 5 + STITCH_GAP + 7)
    assert crop.png.startswith(b"\x89PNG")


# --- What to read ----------------------------------------------------------------------------


def _page_regions() -> list[Region]:
    return [
        Region(Label.PAGE_HEADER, 0.95, 100, 610, 330, 622),  # sure: furniture, not read
        Region(Label.PAGE_HEADER, 0.7, 300, 610, 378, 622),  # unsure: read as a header line
        Region(Label.SECTION_HEADER, 0.9, 54, 560, 378, 590),
        Region(Label.TEXT, 0.9, 54, 400, 378, 550),
        Region(Label.TEXT, 0.9, 60, 450, 300, 500),  # inside the box above: read with it
        Region(Label.PICTURE, 0.9, 54, 250, 378, 390),
        Region(Label.CAPTION, 0.9, 54, 230, 378, 245),
        Region(Label.FOOTNOTE, 0.9, 54, 60, 378, 80),
        Region(Label.TEXT, 0.9, 54, 100, 378, 220),
        Region(Label.PAGE_FOOTER, 0.6, 200, 30, 230, 42),
    ]


def test_the_plan_leaves_furniture_and_pictures_and_reads_the_rest_in_order() -> None:
    regions = _page_regions()
    planned, left = plan_page(regions)
    assert left == [regions[0], regions[5]]
    assert [(item.region, item.role, item.band) for item in planned] == [
        (regions[1], Role.BODY, Band.TOP),
        (regions[2], Role.HEADING, None),
        (regions[3], Role.BODY, None),
        (regions[6], Role.CAPTION, None),
        (regions[8], Role.BODY, None),
        (regions[7], Role.FOOTNOTE, None),
        (regions[9], Role.BODY, Band.BOTTOM),
    ]
    columns = [item.column for item in planned]
    assert columns == sorted(columns) and columns[-1] > columns[-2] > columns[1]


def test_a_page_with_only_furniture_and_pictures_has_nothing_to_read() -> None:
    regions = [_page_regions()[0], _page_regions()[5]]
    assert plan_page(regions) == ([], regions)


def test_paragraphs_close_together_in_a_column_can_be_read_as_one_box() -> None:
    first = Region(Label.TEXT, 0.9, 54, 500, 378, 590)
    second = Region(Label.TEXT, 0.8, 54, 400, 370, 490)
    far = Region(Label.LIST_ITEM, 0.9, 54, 300, 378, 370)  # 30 points below: read apart
    heading = Region(Label.SECTION_HEADER, 0.9, 54, 600, 378, 620)
    planned, _ = plan_page([heading, first, second, far], merge_area=1e6)
    assert [item.region for item in planned] == [
        heading,
        Region(Label.TEXT, 0.8, 54, 400, 378, 590),
        far,
    ]
    small, _ = plan_page([first, second], merge_area=10_000)  # the union would be too big
    assert [item.region for item in small] == [first, second]
    alone, _ = plan_page([first, second])  # no merging unless asked
    assert len(alone) == 2


def test_paragraphs_are_not_merged_over_another_box() -> None:
    first = Region(Label.TEXT, 0.9, 54, 500, 200, 590)
    second = Region(Label.TEXT, 0.9, 54, 400, 378, 490)
    picture = Region(Label.PICTURE, 0.9, 250, 520, 378, 590)  # in the union's corner
    planned, _ = plan_page([first, second, picture], merge_area=1e6)
    assert [item.region for item in planned] == [first, second]


def test_a_box_mostly_inside_a_bigger_one_is_read_whole_with_it() -> None:
    big = Region(Label.TEXT, 0.9, 54, 300, 378, 600)
    sticking_out = Region(Label.TEXT, 0.8, 54, 280, 378, 360)  # 75% inside, 20 points below
    planned, _ = plan_page([big, sticking_out])
    # One read, of both boxes' outline: the strip below the big box isn't left out.
    assert [item.region for item in planned] == [Region(Label.TEXT, 0.9, 54, 280, 378, 600)]
    inside = Region(Label.TEXT, 0.9, 60, 450, 300, 500)
    assert [item.region for item in plan_page([big, inside])[0]] == [big]
    # A box below that holds the rest of the part that stuck out stays a box of its own, and
    # the growth stops a crop margin short of it, so its top line isn't read twice.
    below = Region(Label.TEXT, 0.7, 54, 250, 378, 290)
    planned, _ = plan_page([big, sticking_out, below])
    assert [item.region for item in planned] == [
        Region(Label.TEXT, 0.9, 54, 290 + CROP_MARGIN, 378, 600),
        below,
    ]


def test_a_box_grown_over_the_gutter_stops_short_of_the_next_column() -> None:
    first = Region(Label.TEXT, 0.9, 54, 300, 378, 600)
    across = Region(Label.TEXT, 0.6, 290, 400, 410, 450)  # 73% in the first column
    second = Region(Label.TEXT, 0.9, 396, 300, 720, 600)
    planned, _ = plan_page([first, across, second])
    # The second column reads the part that stuck out into it; the first doesn't take in the
    # start of its lines.
    grown = Region(Label.TEXT, 0.9, 54, 300, 396 - CROP_MARGIN, 600)
    assert [item.region for item in planned] == [grown, second]
    # A picture beside it, which isn't read, stops the growth too.
    picture = Region(Label.PICTURE, 0.9, 396, 300, 720, 600)
    planned, left = plan_page([first, across, picture])
    assert [item.region for item in planned] == [grown] and left == [picture]
    # A box beside only some of the part that stuck out doesn't hold all of it: the box grows
    # to the whole outline, so nothing is left unread.
    lower = Region(Label.TEXT, 0.9, 396, 300, 720, 420)
    planned, _ = plan_page([first, across, lower])
    assert planned[0].region == Region(Label.TEXT, 0.9, 54, 300, 410, 600)


# torture-scan.pdf page 5: Heron gave the rows of a table of logarithms two boxes with the
# same outline, a section header and a table, and both were read and spoken.
LOG_TITLE = Region(Label.SECTION_HEADER, 0.79, 75.5, 542.7, 319.8, 555.9)
LOG_HEADER = Region(Label.SECTION_HEADER, 0.54, 72.2, 186.6, 339.4, 528.1)
LOG_TABLE = Region(Label.TABLE, 0.51, 72.2, 186.6, 339.4, 528.1)
LOG_FOOTER = Region(Label.PAGE_FOOTER, 0.65, 195.5, 32.4, 199.9, 40.8)
LOG_ROWS = (
    "10 0000 0043 0086 0128 0170 0212 0253 0294 0334 0374\n"
    "11 0414 0453 0492 0531 0569 0607 0645 0682 0719 0755\n"
    "12 0792 0828 0864 0899 0934 0969 1004 1038 1072 1106"
)


@pytest.mark.parametrize("order", ["header-first", "table-first"])
def test_twin_boxes_are_read_once_as_the_more_text_like_one(order: str) -> None:
    twins = [LOG_HEADER, LOG_TABLE] if order == "header-first" else [LOG_TABLE, LOG_HEADER]
    planned, left = plan_page([LOG_TITLE, *twins, LOG_FOOTER])
    assert left == []
    assert [(item.region, item.role) for item in planned] == [
        (LOG_TITLE, Role.HEADING),
        (LOG_HEADER, Role.HEADING),  # the section header's label, not the table's
        (LOG_FOOTER, Role.BODY),
    ]
    # Two twins of one label are one read too: the first is kept.
    again = Region(Label.TEXT, 0.6, 72.2, 186.6, 339.4, 528.1)
    first = Region(Label.TEXT, 0.7, 72.2, 186.6, 339.4, 528.1)
    assert [item.region for item in plan_page([first, again])[0]] == [first]


def test_nearly_identical_boxes_are_read_once_over_both_outlines() -> None:
    # The table's box is a little bigger on every side: before, it took in the paragraph's
    # box and its label. Now the text box is kept, grown to the table's outline, so no strip
    # is left unread.
    text = Region(Label.TEXT, 0.8, 74, 189, 338, 526)
    table = Region(Label.TABLE, 0.6, 72, 187, 340, 528)
    for regions in ([text, table], [table, text]):
        planned, _ = plan_page(regions)
        assert [(item.region, item.role) for item in planned] == [
            (Region(Label.TEXT, 0.8, 72, 187, 340, 528), Role.BODY)
        ]
    # A caption and a section header over the same line: the header is kept.
    caption = Region(Label.CAPTION, 0.7, 54, 300, 378, 316)
    heading = Region(Label.SECTION_HEADER, 0.5, 54, 300.5, 377, 316)
    assert [item.region.label for item in plan_page([caption, heading])[0]] == [
        Label.SECTION_HEADER
    ]


def test_boxes_that_overlap_but_are_not_twins_are_planned_as_before() -> None:
    upper = Region(Label.TEXT, 0.9, 54, 300, 378, 600)
    lower = Region(Label.TABLE, 0.9, 54, 250, 378, 400)  # 67% inside the text box
    assert [item.region for item in plan_page([upper, lower])[0]] == [upper, lower]
    # A box 90% the size of a bigger one isn't its twin: it's read with the bigger one, with
    # the bigger one's label, as any box mostly inside another is.
    table = Region(Label.TABLE, 0.9, 54, 300, 378, 600)
    inside = Region(Label.TEXT, 0.9, 54, 330, 378, 600)
    assert [item.region for item in plan_page([inside, table])[0]] == [table]


def test_twin_boxes_on_a_scanned_page_are_read_and_spoken_once(tmp_path: Path) -> None:
    path = build_pdf(tmp_path / "logs.pdf", [_scan()])
    reader = FakeReader(["TABLE OF COMMON LOGARITHMS", LOG_ROWS, LOG_ROWS])
    document = pdfium.PdfDocument(path)
    try:
        page = read_page(document, 0, FakeDetector([[LOG_TITLE, LOG_HEADER, LOG_TABLE]]), reader)
    finally:
        document.close()
    assert len(reader.calls) == 2 and page.problem is None
    spoken = _spoken(path, ScannedText({0: page}))
    assert spoken.count("0000 0043 0086") == 1
    assert _words(spoken) == _words("TABLE OF COMMON LOGARITHMS\n" + LOG_ROWS)


# --- The loop guard --------------------------------------------------------------------------


def test_the_loop_guard_spots_repetition_and_overlong_text() -> None:
    text = "One dollar and eighty-seven cents. That was all. And sixty cents of it was in pennies."
    assert loop_reason(text, 1000) is None
    assert loop_reason(text + " " + LOOP, 1000) == "it kept repeating 'and the'"
    assert loop_reason(text, 20) == "it wrote more than the box can hold (20 characters)"
    assert loop_reason("Della.\nSo Della did it.\nSo Della did it.\nSo Della did it.", 999) == (
        "it wrote 'So Della did it.' 3 times"
    )
    # Short repeats are text, and dot leaders in a table of contents need far more.
    assert loop_reason("Ha ha ha ha! Who, who, who?", 999) is None
    assert loop_reason("Chapter I " + "." * 120 + " 1", 999) is None
    assert loop_reason("Chapter I " + "." * 400, 999) is not None


def test_a_loop_is_cut_back_to_one_copy() -> None:
    text = "So Della did it. " + LOOP
    unit = repeated_tail(text.rstrip())
    assert unit is not None and unit.strip() == "and the"
    trimmed = trim_loop(text)
    assert trimmed.startswith("So Della did it.")
    assert loop_reason(trimmed, 999) is None
    assert len(trimmed) < len("So Della did it. ") + 2 * len(unit)
    assert trim_loop("No loop here.  ") == "No loop here."


def test_a_box_can_hold_about_one_character_per_18_square_points() -> None:
    assert max_chars(Region(Label.TEXT, 0.9, 0, 0, 180, 100)) == 1000 + CHAR_SLACK


def test_the_fewest_characters_a_box_should_hold_come_from_its_printed_lines() -> None:
    body = Region(Label.TEXT, 0.9, 54, 400, 378, 550)  # 324 points wide
    few = BODY_LINES - 1
    assert fewest_chars(body, few, 9.0, few) == math.ceil(SHORT_SHARE * few * 324 / 9.0)
    # Many lines of running text hold a steady amount, so they must be read more fully.
    assert fewest_chars(body, 10, 9.0, 10.0) == math.ceil(BODY_SHARE * 10 * 324 / 9.0)
    # Short lines (a paragraph's last, dialogue, verse) count for what they hold.
    assert fewest_chars(body, 10, 9.0, 7.5) == math.ceil(BODY_SHARE * 7.5 * 324 / 9.0)
    table = Region(Label.TABLE, 0.9, 54, 400, 378, 550)
    assert fewest_chars(table, 10, 9.0, 10.0) == math.ceil(SPARSE_SHARE * 10 * 324 / 9.0)
    # Headings may be set in spaced capitals: only the lower share, however many lines.
    title = Region(Label.TITLE, 0.9, 54, 400, 378, 550)
    assert fewest_chars(title, 10, 9.0, 10.0) == math.ceil(SHORT_SHARE * 10 * 324 / 9.0)
    # Boxes of the 1906 test book, as measured, hold far more than the least.
    two_lines = Region(Label.TEXT, 0.97, 21, 311, 319, 343)
    read = "Jim drew a package from his overcoat pocket and threw it upon the table."
    assert 0 < fewest_chars(two_lines, 2, 10.0, 1.42) < len(read) / 2
    header = Region(Label.PAGE_HEADER, 0.79, 79, 543, 258, 554)
    assert 0 < fewest_chars(header, 1, 9.0, 1.0) < len("THE GIFT OF THE MAGI") / 2
    # Too small to tell how much, but printed: a page number or a heading needs some text.
    assert fewest_chars(Region(Label.PAGE_FOOTER, 0.8, 159, 67, 185, 82), 1, 12.5, 1.0) == 1
    heading = Region(Label.SECTION_HEADER, 0.9, 100, 500, 260, 516)  # "CHAPTER IV"
    assert fewest_chars(heading, 1, 14.0, 1.0) == 1
    assert short_reason("", 1) == "it read nothing in a box with printed lines"
    assert short_reason("CHAPTER IV", 1) is None
    # Nothing to read: a rule, a box with no ink.
    assert fewest_chars(body, 1, 1.0, 1.0) == 0
    assert fewest_chars(body, 0, 0.0, 0.0) == 0


def test_a_column_read_only_a_quarter_of_the_way_down_is_too_short() -> None:
    # The ninth test page of the 1906 book read as one box: 27 printed lines (22.2 full ones)
    # 9.5 points tall, 1,134 characters read. Cut after 301 (about 7 lines), it got past the
    # old least of 0.35 characters a line height (296).
    column = Region(Label.TEXT, 0.56, 18.77, 65.44, 316.28, 528.27)
    least = fewest_chars(column, 27, 9.5, 22.2)
    assert short_reason("x" * 1134, least) is None
    assert short_reason("x" * 301, least) is not None
    assert least > 1134 / 3


_COLUMN = (
    "One dollar and eighty-seven cents. That was all. And sixty cents of it was in pennies. "
    "Pennies saved one and two at a time by bulldozing the grocer and the vegetable man and "
    "the butcher until one's cheeks burned with the silent imputation of parsimony that such "
    "close dealing implied. Three times Della counted it. One dollar and eighty-seven cents. "
    "And the next day would be Christmas. There was clearly nothing to do but flop down on "
    "the shabby little couch and howl. So Della did it."
)


@pytest.mark.parametrize(
    ("font", "capitals"),
    [("regular", False), ("sans", False), ("regular", True), ("mono", False), ("mono", True)],
    ids=["book", "sans", "capitals", "typewriter", "typewriter-capitals"],
)
def test_the_floor_lets_a_whole_column_through_in_any_type(
    tmp_path: Path, font: str, capitals: bool
) -> None:
    """The "stopped early" floor for a column of running text, measured from the drawn page
    as a real read is. A whole column passes, even typewritten (Courier: about one character
    per line height, where book type has 1.5 to 2) or in capitals, so the floor can't be
    raised much without failing those. A reply that stopped a third of the way down a column
    of book type is caught."""
    text = _COLUMN.upper() if capitals else _COLUMN
    lines = wrap(text, 52)
    path = build_pdf(tmp_path / "column.pdf", [PageBuilder().paragraph(lines, font=font).page])
    document = pdfium.PdfDocument(path)
    try:
        page = document[0]
        textpage = page.get_textpage()
        boxes = [textpage.get_charbox(i) for i in range(textpage.count_chars())]
        textpage.close()
        column = Region(
            Label.TEXT,
            0.9,
            min(box[0] for box in boxes) - 2,
            min(box[1] for box in boxes) - 2,
            max(box[2] for box in boxes) + 2,
            max(box[3] for box in boxes) + 2,
        )
        image = render_page(page, 0)
        to_pixel = _page_to_pixel(page, image.width, image.height)
        page.close()
    finally:
        document.close()
    printed = printed_lines(image, pixel_box(to_pixel, column, 0.0))
    assert printed.lines == len(lines) >= BODY_LINES
    least = fewest_chars(column, printed.lines, printed.height / 2.0, printed.full)
    whole = " ".join(lines)
    assert short_reason(whole, least) is None
    if font == "regular" and not capitals:
        assert short_reason(whole[: len(whole) // 3], least) is not None


# --- Reading a block -------------------------------------------------------------------------


def test_a_block_read_cleanly_the_first_time_is_read_once() -> None:
    reader = FakeReader(["  So Della did it.\n"])
    image = _lines_image(4)
    assert read_block(reader, image, (0, 0, 30, 40), 500) == ("So Della did it.", 2.0, 1, None)
    _, max_tokens, temperature = reader.calls[0]
    assert temperature == 0.0 and max_tokens == 500 // 2 + 64


def test_a_block_that_loops_is_read_again_warmer() -> None:
    reader = FakeReader([LOOP, "So Della did it."])
    text, seconds, attempts, problem = read_block(reader, _lines_image(4), (0, 0, 30, 40), 500)
    assert (text, seconds, attempts, problem) == ("So Della did it.", 4.0, 2, None)
    assert [call[2] for call in reader.calls] == [0.0, RETRY_TEMPERATURE]


def test_a_block_that_loops_twice_is_read_in_two_halves() -> None:
    reader = FakeReader([LOOP, LOOP, "One dollar and", "eighty-seven cents."])
    image = _lines_image(4, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    assert read_block(reader, image, box, 500) == (
        "One dollar and\neighty-seven cents.",
        8.0,
        4,
        None,
    )
    halves = [call[0].height for call in reader.calls[2:]]
    assert sum(halves) == image.height and [call[2] for call in reader.calls[2:]] == [0.0, 0.0]


def test_a_block_that_keeps_looping_keeps_its_text_and_flags_a_problem() -> None:
    # The most text read is kept: here the first read's, the halves' loops cut back.
    reader = FakeReader(
        ["So Della did it. Which instigates the moral reflection " + LOOP] + [LOOP] * 3
    )
    image = _lines_image(4, height=6, gap=4)
    text, _, attempts, problem = read_block(reader, image, (0, 0, image.width, image.height), 500)
    assert text.startswith("So Della did it.") and loop_reason(text, 500) is None
    assert attempts == 4 and problem == "it kept repeating 'and the'"
    small = FakeReader([LOOP, LOOP])
    assert read_block(small, _lines_image(1), (0, 0, 30, 13), 500)[2:] == (
        2,
        "it kept repeating 'and the'",
    )


# The eighth review of #160: a greedy read with markup left over was read again, warmer and
# then in halves, and the halves' text kept with no flag, though it was worse: Dickson's
# synthetic division came back with minus nine as "-9", said "to nine", the divisor and the label
# moved, and a rule read as a fraction bar. A read with a doubt is kept and named instead.
_GREEDY_TABLE = (
    "(14) \\(\\begin{array}{ccccc}1 & -9 & 24 \\\\ \\Wobbly 0 & -3 & 18\\end{array}\\) "
    "\\(\\begin{array}{c}3 \\\\ (\\text{divisor})\\end{array}\\)"
)
_HALVES_TABLE = ["1 -9 24 3", "(14) (\u22121 6)/(0 \u22123 18) (divisor)"]


def test_a_read_with_markup_left_is_kept_and_flagged_not_read_again() -> None:
    image = _lines_image(4, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    reader = LatexReader([_GREEDY_TABLE, _GREEDY_TABLE, *_HALVES_TABLE])
    text, seconds, attempts, problem = read_block(reader, image, box, 500)
    assert (seconds, attempts) == (2.0, 1) and len(reader.replies) == 3  # read once
    assert text == plain_text(_GREEDY_TABLE).text
    numbers = re.findall(r"[\u2212-]?\d+", text)
    assert numbers == ["14", "1", "\u22129", "24", "0", "\u22123", "18", "3"]  # signs and order
    assert problem == "it wrote formula markup that couldn't be turned into words (\\Wobbly)"
    # On a page, the page is flagged: loud, not silent.
    page = ScannedPage(0, (_block(text, problem=problem),))
    with pytest.raises(OcrProblem, match="formula markup"):
        ScannedText({0: page})


def test_a_doubt_after_a_loop_or_in_a_half_is_named() -> None:
    image = _lines_image(4, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    # The greedy read loops; the warmer one runs to its end with markup left: kept, named.
    reader = LatexReader([LOOP, "So \\(\\Wobble\\) Della did it."])
    text, _, attempts, problem = read_block(reader, image, box, 500)
    assert (text, attempts) == ("So Wobble Della did it.", 2)
    assert problem is not None and "\\Wobble" in problem
    # Both whole reads loop; a half with markup left is kept, and the box named.
    reader = LatexReader([LOOP, LOOP, "One dollar \\(\\Wobble\\) and", "eighty-seven cents."])
    text, _, attempts, problem = read_block(reader, image, box, 500)
    assert (text, attempts) == ("One dollar Wobble and\neighty-seven cents.", 4)
    assert problem is not None and "\\Wobble" in problem


def test_header_and_footer_lines_with_markup_left_are_read_on_their_own() -> None:
    image = _lines_image(3)
    boxes = [(0, 3, 30, 10), (0, 21, 30, 28)]
    assert read_together(LatexReader(["THE \\(\\Wobble\\) MAGI\n[16]"]), image, boxes) is None
    assert read_together(LatexReader(["THE \\(\\gamma\\) MAGI\n[16]"]), image, boxes) == (
        ["THE γ MAGI", "[16]"],
        2.0,
    )


# The ninth review of #160: a read was measured against its box's least on its plain text, not
# on what the model wrote, as main measured it. A box whose markup became fewer words counted
# as "stopped early" and was read again, warmer and then in halves, and a clean second read
# replaced the first with no flag: the eighth review's silent replacement, another way.
_ACCENTS = "\\(\\hat{a}\\) \\(\\hat{e}\\) \\(\\hat{i}\\) \\(\\hat{o}\\) \\(\\hat{u}\\)"


def test_a_read_is_measured_on_what_the_model_wrote() -> None:
    image = _lines_image(4, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    plain = plain_text(_ACCENTS).text
    assert len(plain) < 30 <= len(_ACCENTS)  # short as plain text, not as the model wrote it
    reader = LatexReader([_ACCENTS, "something else", "read", "again"])
    text, _, attempts, problem = read_block(reader, image, box, 500, least=30)
    assert (text, attempts, problem) == (plain, 1, None)  # read once, kept
    # Too short as written too: read again, as on main.
    reader = LatexReader([_ACCENTS, _ACCENTS, _ACCENTS, _ACCENTS])
    *_, attempts, problem = read_block(reader, image, box, 500, least=3 * len(_ACCENTS))
    assert attempts == 4 and problem is not None and "stopped early" in problem
    # Markup that became no text at all is still a read of nothing.
    reader = LatexReader(["\\(\\quad\\)", "So Della did it, and that was all she could do."])
    text, _, attempts, problem = read_block(reader, image, box, 500, least=5)
    assert (text, attempts, problem) == ("So Della did it, and that was all she could do.", 2, None)


def test_halves_are_measured_on_what_the_model_wrote() -> None:
    image = _lines_image(4, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    reader = LatexReader([LOOP, LOOP, _ACCENTS, _ACCENTS])
    text, _, attempts, problem = read_block(reader, image, box, 500, least=2 * len(_ACCENTS))
    assert attempts == 4 and problem is None
    assert text == f"{plain_text(_ACCENTS).text}\n{plain_text(_ACCENTS).text}"


TWINKLE = "Twinkle, twinkle, " * 30  # a refrain the book really repeats: the model loops on it
HATTER = (
    "The Hatter was the first to break the silence. \u201cWhat day of the month is it?\u201d "
    "he said, turning to Alice: he had taken his watch out of his pocket."
)


def test_the_second_half_is_read_when_the_first_half_loops() -> None:
    # Alice, chapter VII: the Dormouse sings "Twinkle, twinkle" over and over, and a normal
    # paragraph follows in the same box. The model loops on the refrain however the box is
    # read whole; the half after it must still be read, not dropped.
    image = _lines_image(4, height=6, gap=4)  # halves too small to split again
    box = (0, 0, image.width, image.height)
    sang = "Here the Dormouse began singing in its sleep " + TWINKLE
    reader = FakeReader([sang, sang, sang, HATTER])
    text, seconds, attempts, problem = read_block(reader, image, box, 2000)
    assert (attempts, seconds) == (4, 8.0)
    assert [call[2] for call in reader.calls] == [0.0, RETRY_TEMPERATURE, 0.0, 0.0]
    assert sum(call[0].height for call in reader.calls[2:]) == image.height
    # The refrain cut back to one copy, then every word of the second half, in order.
    assert text == f"{trim_loop(sang)}\n{HATTER}"
    assert loop_reason(text, 2000) is None
    assert set(_words(HATTER)) <= set(_words(text))
    # Still a page not read in full: the refrain was cut short.
    assert problem is not None and problem == loop_reason(sang, 2000)


def test_both_halves_that_loop_keep_their_text_in_reading_order() -> None:
    image = _lines_image(4, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    first = "Here the Dormouse began singing " + TWINKLE
    second = "and the Hatter laughed: " + "ha, ha, " * 30
    reader = FakeReader([LOOP, LOOP, first, second])
    text, _, attempts, problem = read_block(reader, image, box, 2000)
    assert attempts == 4
    assert text == f"{trim_loop(first)}\n{trim_loop(second)}"
    assert text.index("Dormouse") < text.index("Hatter laughed")
    assert problem is not None and problem == loop_reason(first, 2000)  # the first, in order


def test_a_half_that_loops_is_split_once_more() -> None:
    # A tall box: its halves can be split again. The first half loops, so it's read in
    # quarters: the refrain's quarter still loops, the quarter after it reads cleanly.
    image = _lines_image(12, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    after = "Hush! said the Hatter."
    reader = FakeReader([LOOP, LOOP, TWINKLE, TWINKLE, after, HATTER])
    text, _, attempts, problem = read_block(reader, image, box, 2000)
    assert attempts == 6
    assert text == f"{trim_loop(TWINKLE)}\n{after}\n{HATTER}"
    assert set(_words(after + " " + HATTER)) <= set(_words(text))
    assert problem is not None and problem == loop_reason(TWINKLE, 2000)
    # The first half, then its two quarters, then the second half: the quarters and the
    # second half cover the box, top to bottom, with no row read twice.
    heights = [call[0].height for call in reader.calls[2:]]
    assert heights[1] + heights[2] == heights[0]
    assert heights[0] + heights[3] == image.height


def test_a_one_line_half_that_loops_is_not_cut_through_its_letters() -> None:
    # Two lines: the first (a refrain) loops however it's read. Its half is one line, so it
    # isn't split again: strips cut through its letters could read as other words ("[Non-Text]"
    # for the tops of the tall letters) and hide the loop. It keeps its loop cut back to one
    # copy, the second line is read, and the box is flagged.
    image = _lines_image(2, height=26, gap=4)
    box = (0, 0, image.width, image.height)
    sang = "Twinkle, twinkle, little bat! " + "ha, " * 40
    line = "The Hatter was the first to break the silence that day."
    reader = FakeReader([sang, sang, sang, line, "[Non-Text]", "Twinkle, twinkle"])
    text, _, attempts, problem = read_block(reader, image, box, 2000)
    assert attempts == 4 and len(reader.replies) == 2
    assert text == f"{trim_loop(sang)}\n{line}" and "[Non-Text]" not in text
    assert problem is not None and problem == loop_reason(sang, 2000)


def test_a_one_line_box_that_loops_is_flagged_not_cut() -> None:
    image = _lines_image(1, height=30, gap=4)
    reader = FakeReader([LOOP, LOOP, "[Non-Text]", "and the"])
    text, _, attempts, problem = read_block(reader, image, (0, 0, image.width, image.height), 500)
    assert attempts == 2 and text == trim_loop(LOOP)
    assert problem == "it kept repeating 'and the'"


SKEWED = [f"Line {number} of the paragraph, read in full." for number in range(1, 21)]


def test_a_skewed_paragraph_that_loops_is_still_split_and_named() -> None:
    # torture-scan.pdf page 1, skew3.pdf page 2: on a scan skewed 2 degrees or more, every row
    # has ink above the floor, so the line finder sees a 274 or 360-word paragraph as one
    # "line". Refusing to split it kept only the whole read cut back at its loop: two thirds
    # of the paragraph lost. It's split through the ink, every word is kept, and the page is
    # named, as the cut may garble a line.
    image = _skewed_lines(20)
    box = (0, 0, image.width, image.height)
    printed = printed_lines(image, box)
    assert printed.lines == 1 and printed.height > TALLEST_LINE * image.scale
    looped = "\n".join(SKEWED[:7]) + " " + LOOP
    top, bottom = "\n".join(SKEWED[:10]), "\n".join(SKEWED[10:])
    reader = FakeReader([looped, looped, top, bottom])
    text, _, attempts, problem = read_block(reader, image, box, 4000)
    assert attempts == 4 and text == f"{top}\n{bottom}"
    assert _words(text) == _words("\n".join(SKEWED))
    assert problem == CUT_THROUGH_LINES
    # The halves cover the box, top to bottom, cut near the middle.
    heights = [call[0].height for call in reader.calls[2:]]
    assert sum(heights) == image.height
    assert image.height // 3 <= heights[0] < 2 * image.height // 3
    # At 1 degree the lines are told apart, and the cut goes between two of them: not named.
    straight = _skewed_lines(20, 1.0)
    assert printed_lines(straight, (0, 0, straight.width, straight.height)).lines == 20
    reader = FakeReader([looped, looped, top, bottom])
    whole = (0, 0, straight.width, straight.height)
    assert read_block(reader, straight, whole, 4000)[3] is None


def test_a_skewed_half_that_loops_is_split_again() -> None:
    image = _skewed_lines(20)
    box = (0, 0, image.width, image.height)
    first, second = "\n".join(SKEWED[:5]), "\n".join(SKEWED[5:10])
    rest = "\n".join(SKEWED[10:])
    reader = FakeReader([LOOP, LOOP, SKEWED[0] + " " + LOOP, first, second, rest])
    text, _, attempts, problem = read_block(reader, image, box, 4000)
    assert attempts == 6 and _words(text) == _words("\n".join(SKEWED))
    assert problem is not None and problem.startswith("it kept repeating")


def test_a_skewed_line_or_a_few_lines_are_not_cut() -> None:
    # A real line skewed 3 degrees measured up to 79 rows; three lines at 2 degrees here are
    # 82. Neither is cut: the strips of its letters could read as other words.
    one = _skewed_lines(1, 3.0, width=1000)
    three = _skewed_lines(3)
    for image in (one, three):
        box = (0, 0, image.width, image.height)
        assert printed_lines(image, box).lines == 1 and image.height >= 24
        assert split_box(image, box) is None
    reader = FakeReader([LOOP, LOOP])
    text, _, attempts, problem = read_block(reader, three, (0, 0, three.width, three.height), 500)
    assert attempts == 2 and text == trim_loop(LOOP) and problem is not None


def test_a_faint_paragraph_with_no_ink_found_is_split_and_named() -> None:
    # torture-scan.pdf page 7: faint gray text, lighter than the ink threshold, so no row has
    # ink and no line is found. A box that tall is still split, at the middle, and named.
    image = PageImage(0, 300, 400, 900, b"\xc8" * (300 * 400 * 3), ink=128)
    assert printed_lines(image, (0, 0, 300, 400)).lines == 0
    halves = split_box(image, (0, 0, 300, 400))
    assert halves is not None and halves[0][3] == 200
    reader = FakeReader([LOOP, LOOP, "The first half.", "The second half."])
    text, _, attempts, problem = read_block(reader, image, (0, 0, 300, 400), 4000)
    assert (text, attempts, problem) == ("The first half.\nThe second half.", 4, CUT_THROUGH_LINES)
    # A faint box no taller than a line isn't split.
    small = PageImage(0, 300, 60, 900, b"\xc8" * (300 * 60 * 3), ink=128)
    assert split_box(small, (0, 0, 300, 60)) is None


def _faint_box(*specks: int) -> PageImage:
    """A 300 x 400 box of faint gray text, lighter than the ink threshold, with a 2 x 2 speck
    of dust at each of the rows ``specks``."""
    pixels = bytearray(b"\xc8" * (300 * 400 * 3))
    for row in specks:
        for y in (row, row + 1):
            pixels[(y * 300 + 150) * 3 : (y * 300 + 152) * 3] = b"\x00" * 6
    return PageImage(0, 300, 400, 900, bytes(pixels), ink=128)


def test_a_faint_paragraph_with_a_speck_of_dust_is_still_split_and_named() -> None:
    # torture-scan.pdf page 7 with one speck of dust: the speck is the only "line" the finder
    # sees, so the box wasn't split at all, and a loop dropped the rest of the paragraph. The
    # white under it is taller than a line, so it may hold faint text: cut there, and named.
    # With a speck near the top and one near the bottom, the white between them was taken for
    # the gap between two lines, and a cut through the faint text went unnamed.
    for specks in ((10,), (10, 388)):
        image = _faint_box(*specks)
        box = (0, 0, 300, 400)
        assert printed_lines(image, box).lines == len(specks)
        split = _split(image, box)
        assert split is not None and split.through
        assert 400 // 3 <= split.halves[0][3] < 2 * 400 // 3
        reader = FakeReader([LOOP, LOOP, "The first half.", "The second half."])
        text, _, attempts, problem = read_block(reader, image, box, 4000)
        assert (text, attempts) == ("The first half.\nThe second half.", 4)
        assert problem == CUT_THROUGH_LINES


def _spans_image(spans: Sequence[tuple[int, int, int]], height: int) -> PageImage:
    """A box ``height`` rows tall, with ink from row ``begin`` to ``end`` ``width`` pixels wide
    (of 30) for each (begin, end, width) in ``spans``."""
    rows = ["." * 30] * height
    for begin, end, width in spans:
        rows[begin:end] = ["#" * width + "." * (30 - width)] * (end - begin)
    return _image(rows)


def test_a_box_of_three_lines_with_no_gap_in_the_middle_third_is_split_between_them() -> None:
    # skew-sweep.pdf page 18: a 78-point box of 3 found lines (two printed lines merged into
    # the middle one, 33 points tall), its gaps at 27% and 72% of its height. No gap lay in the
    # middle third and no line was taller than TALLEST_LINE, so it wasn't split, and a whole
    # read that looped a third of the way in lost the other two thirds. It's cut at the gap
    # nearer the middle, between two lines, so the page isn't named.
    image = _spans_image([(10, 50, 26), (56, 140, 26), (146, 190, 26)], 200)
    box = (0, 0, image.width, image.height)
    assert printed_lines(image, box).lines == 3
    split = _split(image, box)
    assert split is not None and not split.through
    cut = split.halves[0][3]
    assert 140 <= cut <= 146 and image.ink_rows((0, cut, image.width, cut + 1)) == [0]
    words = [f"word{number}" for number in range(48)]
    looped = " ".join(words[:16]) + " " + LOOP
    top, bottom = " ".join(words[:32]), " ".join(words[32:])
    reader = FakeReader([looped, looped, top, bottom])
    text, _, attempts, problem = read_block(reader, image, box, 4000)
    assert attempts == 4 and _words(text) == words and problem is None


def test_a_box_of_lines_with_gaps_only_near_its_ends_is_cut_through_and_named() -> None:
    # Three found lines, the middle one sparse and 144 rows tall (no taller than a line can
    # be), with its gaps in the top and bottom sixths. A box the finder sees as more than one
    # line is cut through its middle rather than keep only a whole read cut back at its loop,
    # and the page is named.
    image = _spans_image([(4, 28, 26), (32, 176, 4), (180, 196, 26)], 200)
    box = (0, 0, image.width, image.height)
    assert printed_lines(image, box).lines == 3
    split = _split(image, box)
    assert split is not None and split.through
    assert 200 // 3 <= split.halves[0][3] < 2 * 200 // 3
    reader = FakeReader([LOOP, LOOP, "The first half.", "The second half."])
    text, _, attempts, problem = read_block(reader, image, box, 4000)
    assert (text, attempts) == ("The first half.\nThe second half.", 4)
    assert problem == CUT_THROUGH_LINES


def test_a_half_that_loops_stays_named_when_its_quarters_read_cleanly() -> None:
    # Quarters joined top to bottom aren't always the text in order (a line turned on its side
    # reads backwards, "DERLAND / ES IN WON / ALICE'S ADVENTUR"), so a half that looped keeps
    # its page named, whatever its quarters read.
    image = _lines_image(12, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    reader = FakeReader([LOOP, LOOP, LOOP, "DERLAND", "ES IN WON", "ALICE'S ADVENTUR"])
    text, _, attempts, problem = read_block(reader, image, box, 2000)
    assert attempts == 6 and text == "DERLAND\nES IN WON\nALICE'S ADVENTUR"
    assert problem == loop_reason(LOOP, 2000)


def test_a_box_that_loops_however_it_is_read_takes_at_most_eight_reads() -> None:
    image = _lines_image(24, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    first = "So Della did it. Which instigates the moral reflection that life is made up of sobs "
    reader = FakeReader([first + LOOP] + [LOOP] * 20)
    text, _, attempts, problem = read_block(reader, image, box, 4000)
    assert attempts == len(reader.calls) == MOST_READS == 8
    assert text.startswith("So Della did it.") and loop_reason(text, 4000) is None
    assert problem == "it kept repeating 'and the'"


def test_a_half_that_loops_keeps_its_own_text_if_its_quarters_read_less() -> None:
    image = _lines_image(12, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    sang = "Here the Dormouse began singing in its sleep " + TWINKLE
    reader = FakeReader([LOOP, LOOP, sang, LOOP, LOOP, HATTER])
    text, _, attempts, problem = read_block(reader, image, box, 2000)
    assert attempts == 6
    assert text == f"{trim_loop(sang)}\n{HATTER}"
    assert problem is not None and problem == loop_reason(sang, 2000)


def test_a_short_half_with_no_loop_is_flagged_as_before() -> None:
    # Neither half loops but the first stops early: both are read, the box is flagged short.
    image = _lines_image(10, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    reader = FakeReader(["", "", "And the", _PARAGRAPH[110:210]])
    text, _, attempts, problem = read_block(reader, image, box, 2000, 110)
    assert attempts == 4 and text == f"And the\n{_PARAGRAPH[110:210]}"
    assert problem is not None and problem.startswith("it stopped early")


def test_a_block_whose_reply_stops_early_is_read_again() -> None:
    reader = FakeReader(["One dollar.", "One dollar and eighty-seven cents. That was all."])
    text, _, attempts, problem = read_block(reader, _lines_image(4), (0, 0, 30, 40), 500, 30)
    assert text == "One dollar and eighty-seven cents. That was all."
    assert (attempts, problem) == (2, None)
    assert [call[2] for call in reader.calls] == [0.0, RETRY_TEMPERATURE]
    image = _lines_image(4, height=6, gap=4)
    first, second = "One dollar and eighty-seven cents.", "That was all. And sixty cents."
    halves = FakeReader(["One dollar.", "", first, second])
    assert read_block(halves, image, (0, 0, image.width, image.height), 500, 40) == (
        f"{first}\n{second}",
        8.0,
        4,
        None,
    )


def test_a_half_that_stops_early_is_not_carried_by_the_other() -> None:
    # Ten full lines, split five and five: each half must hold half the box's least. Here the
    # first half is read whole and the second stops after a few words, which together would
    # pass the whole box's least, but the second half is far short of its own.
    image = _lines_image(10, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    whole_half = _PARAGRAPH[:110]
    reader = FakeReader(["", "", whole_half, "And the"])
    _, _, attempts, problem = read_block(reader, image, box, 2000, 110)
    assert attempts == 4
    assert problem is not None and problem.startswith("it stopped early")
    # With the second half read too, the box is taken.
    reader = FakeReader(["", "", whole_half, _PARAGRAPH[110:210]])
    assert read_block(reader, image, box, 2000, 110)[3] is None


def test_a_block_that_keeps_stopping_early_keeps_its_most_text_and_flags_a_problem() -> None:
    image = _lines_image(10, height=6, gap=4)
    box = (0, 0, image.width, image.height)
    reader = FakeReader(["Only the first line.", "", "Only the first line.", "And the next."])
    text, _, attempts, problem = read_block(reader, image, box, 2000, 120)
    assert (text, attempts) == ("Only the first line.\nAnd the next.", 4)
    assert problem == "it stopped early (34 characters for a box that should hold 120 or more)"
    # Nothing at all from a box with printed lines: flagged, not taken as an empty box.
    empty = FakeReader(["", ""])
    assert read_block(empty, _lines_image(1), (0, 0, 30, 13), 500, 40) == (
        "",
        4.0,
        2,
        "it read nothing in a box with printed lines",
    )
    # Without a least (a box with no printed lines), an empty reply is fine.
    assert read_block(FakeReader([""]), _lines_image(1), (0, 0, 30, 13), 500) == ("", 2.0, 1, None)


def test_an_empty_reply_for_a_short_printed_line_is_read_again_then_flagged() -> None:
    """A heading too short for the floor to say how much it holds ("CHAPTER IV") still has
    printed lines: an empty reply is a failed read, read again, and its page flagged, never
    taken as an empty box."""
    heading = Region(Label.SECTION_HEADER, 0.9, 100, 500, 260, 516)
    least = fewest_chars(heading, 1, 14.0, 1.0)
    image = _lines_image(1)  # one printed line, too short to split
    box = (0, 0, image.width, image.height)
    assert read_block(FakeReader(["", "CHAPTER IV"]), image, box, 500, least) == (
        "CHAPTER IV",
        4.0,
        2,
        None,
    )
    text, _, attempts, problem = read_block(FakeReader(["", ""]), image, box, 500, least)
    assert (text, attempts, problem) == ("", 2, "it read nothing in a box with printed lines")


# Real MiniCPM-OCR replies from the December 2026 3090 runs: its mark for no text, then the
# box's text (the box also held a rule or an ornament).
@pytest.mark.parametrize(
    ("reply", "text"),
    [
        ("[Non-Text]\nCHAPTER I. Down the Rabbit-Hole", "CHAPTER I. Down the Rabbit-Hole"),
        ("[Non-Text]\nTHE END", "THE END"),
        ("[Non-Text]\nTABLE OF COMMON LOGARITHMS", "TABLE OF COMMON LOGARITHMS"),
        ("[Non-Text] It did so indeed, and much sooner", "It did so indeed, and much sooner"),
        ("It did so indeed.\n[Non-Text]", "It did so indeed."),
        ("Alice.\n  [non-text]  \nThe Rabbit.", "Alice.\nThe Rabbit."),
        ("[Non-Text]", ""),
        ("[Non-Text]\n[Non-Text]", ""),
        # The words inside a line of the book's text are the book's.
        ("The jar was labelled [non-text] in red.", "The jar was labelled [non-text] in red."),
        ("Not [Non-Text]\nhere", "Not [Non-Text]\nhere"),
    ],
)
def test_the_no_text_mark_is_taken_out_and_nothing_else(reply: str, text: str) -> None:
    assert without_no_text_mark(reply).strip() == text
    assert _words(without_no_text_mark(reply)) == _words(text)


def test_a_reply_with_the_no_text_mark_is_read_without_it() -> None:
    image = _lines_image(1)
    box = (0, 0, image.width, image.height)
    reply = "[Non-Text]\nCHAPTER I. Down the Rabbit-Hole"
    assert read_block(FakeReader([reply]), image, box, 500, 1) == (
        "CHAPTER I. Down the Rabbit-Hole",
        2.0,
        1,
        None,
    )


def test_a_reply_of_only_the_no_text_mark_is_read_again_then_flagged() -> None:
    """In a box with printed lines, the model's "[Non-Text]" alone is an empty reply: read
    again, and its page flagged if it stays empty, never spoken."""
    heading = Region(Label.SECTION_HEADER, 0.9, 100, 500, 260, 516)
    least = fewest_chars(heading, 1, 14.0, 1.0)
    image = _lines_image(1)
    box = (0, 0, image.width, image.height)
    assert read_block(FakeReader(["[Non-Text]", "CHAPTER IV"]), image, box, 500, least) == (
        "CHAPTER IV",
        4.0,
        2,
        None,
    )
    text, _, attempts, problem = read_block(
        FakeReader(["[Non-Text]", " [Non-Text]\n"]), image, box, 500, least
    )
    assert (text, attempts, problem) == ("", 2, "it read nothing in a box with printed lines")


def test_a_text_box_read_only_as_the_no_text_mark_names_its_page(tmp_path: Path) -> None:
    title = "CHAPTER I. Down the Rabbit-Hole"
    path = build_pdf(tmp_path / "printed.pdf", [PageBuilder().paragraph([title], indent=0).page])
    box = Region(Label.TEXT, 0.9, 54, 594 - 14 - 4, 378, 594)
    document = pdfium.PdfDocument(path)
    try:
        flagged = read_page(
            document, 0, FakeDetector([[box]]), FakeReader(["[Non-Text]", "[Non-Text]"])
        )
        read = read_page(document, 0, FakeDetector([[box]]), FakeReader([f"[Non-Text]\n{title}"]))
    finally:
        document.close()
    assert flagged.blocks[0].attempts == 2 and flagged.blocks[0].text == ""
    assert flagged.problem == "it read nothing in a box with printed lines"
    with pytest.raises(OcrProblem, match=r"\(page 1\)"):
        ScannedText({0: flagged})
    assert [block.text for block in read.blocks] == [title] and read.problem is None
    book = clean(read_pdf(path, scanned=ScannedText({0: read}))).book
    spoken = [text for chapter in book.chapters for text in chapter.spoken_paragraphs()]
    assert _words(" ".join(spoken)) == _words(title)


def test_header_and_footer_lines_read_as_the_no_text_mark_are_read_on_their_own() -> None:
    image = _lines_image(2, gap=12)
    boxes = [(0, 0, 30, 10), (0, 12, 30, 24)]
    # Two lines, but one is the mark: not one line for each box, so they're read apart.
    assert read_together(FakeReader(["[Non-Text]\nTHE END"]), image, boxes) is None
    assert read_together(FakeReader(["[Non-Text]\nTHE END\n5"]), image, boxes) == (
        ["THE END", "5"],
        2.0,
    )


def test_a_page_cached_with_the_no_text_mark_speaks_only_its_text() -> None:
    page = ScannedPage(
        0,
        (
            _block("[Non-Text]\nTHE END", (54, 500, 378, 594)),
            _block("[Non-Text]\n5", (190, 30, 210, 42), label=Label.PAGE_FOOTER,
                   band=Band.BOTTOM, column=2),
        ),
    )  # fmt: skip
    blocks = page_blocks(page, PAGE_HEIGHT)
    lines = [line.text for block in blocks for line in block.lines]
    assert lines == ["THE END", "5"]


def test_header_and_footer_lines_are_read_together_when_the_model_keeps_them_apart() -> None:
    image = _lines_image(3)
    boxes = [(0, 3, 30, 10), (0, 21, 30, 28)]
    reader = FakeReader(["THE GIFT OF THE MAGI\n\n[16]\n"])
    assert read_together(reader, image, boxes) == (["THE GIFT OF THE MAGI", "[16]"], 2.0)
    assert reader.calls[0][0].height == 7 + STITCH_GAP + 7
    assert read_together(FakeReader(["THE GIFT OF THE MAGI [16]"]), image, boxes) is None
    assert read_together(FakeReader([]), image, boxes[:1]) is None
    assert read_together(FakeReader([]), image, [(0, 0, 30, 31), boxes[0]]) is None  # 3 lines
    # A line far shorter than its box should hold: each is read on its own, with the check.
    assert read_together(FakeReader(["THE\n[16]"]), image, boxes, [7, 0]) is None
    together = read_together(FakeReader(["THE GIFT OF THE MAGI\n[16]"]), image, boxes, [7, 0])
    assert together == (["THE GIFT OF THE MAGI", "[16]"], 2.0)


# --- Text the layout model left out ----------------------------------------------------------


def _printed(width: int, height: int, lines: Sequence[tuple[int, int, int, int]]) -> list[str]:
    """Rows of a picture (for :func:`_image`) with lines of letter-like marks: each ``(top,
    left, marks, rows)`` is a line ``rows`` tall from ``top``, with ``marks`` marks two
    columns wide and four apart from ``left``. Each mark is an "L", as thin as type is."""
    grid = [["."] * width for _ in range(height)]
    for top, left, marks, rows in lines:
        for mark in range(marks):
            x = left + 6 * mark
            for row in range(top, top + rows):
                grid[row][x] = "#"
            grid[top + rows - 1][x + 1] = "#"
    return ["".join(row) for row in grid]


def _found(image: PageImage, boxes: Sequence[tuple[int, int, int, int]] = ()) -> list[Any]:
    return [(line.box, line.marks, line.stroked) for line in unboxed_text(image, boxes, 1.0)]


def test_printed_lines_outside_every_box_are_found_with_where_they_are() -> None:
    lines = [(5, 10, 8, 6), (15, 80, 2, 6), (45, 10, 8, 6)]  # a line, a page number, a line
    image = _image(_printed(100, 60, lines))
    first = ((10, 5, 54, 11), 8, True)
    number = ((80, 15, 88, 21), 2, True)
    last = ((10, 45, 54, 51), 8, True)
    assert _found(image) == [first, number, last]
    # The boxes' lines are left out: the first line's box, then every one.
    assert _found(image, [(5, 3, 60, 12)]) == [number, last]
    assert _found(image, [(5, 3, 60, 12), (5, 43, 60, 52), (75, 13, 95, 22)]) == []


def test_rules_bars_shadows_and_the_scan_s_border_are_not_printed_lines() -> None:
    grid = [list(row) for row in _printed(100, 120, [(5, 10, 8, 6)])]
    for row in range(120):
        grid[row][0] = grid[row][1] = "#"  # the scan's dark border, at its edge
        if row >= 32:
            grid[row][97] = "#"  # the shadow of the binding: far taller than type
    for column in range(10, 60):
        grid[15][column] = grid[16][column] = "#"  # a rule: thinner than type
        for row in range(20, 26):
            grid[row][column] = "#"  # a bar: solid ink, not type
    image = _image(["".join(row) for row in grid])
    assert _found(image) == [((10, 5, 54, 11), 8, True)]  # only the line of marks


def test_a_line_running_into_a_box_is_cut_where_it_meets_it() -> None:
    """A line left out beside a box, or above its top and beside it, is cut in two there, so
    reading it doesn't read the box's own lines again."""
    image = _image(_printed(100, 40, [(5, 10, 14, 6)]))  # marks from column 10 to 89
    box = (40, 8, 70, 30)  # covers the marks from column 40 to 70, below their tops
    assert _found(image, [box]) == [
        ((10, 5, 36, 11), 5, True),
        ((40, 5, 65, 8), 5, True),  # the tops of the marks above the box
        ((70, 5, 90, 11), 4, True),
    ]


def test_a_mottled_background_is_not_drawn_in_strokes_as_type_is() -> None:
    """Patches of a stained or mottled page, darker than the ink threshold, can make runs of
    rows as tall as type and not solid. Their ink lies in long stretches across the rows, so
    they aren't ``stroked``; the letters beside them are."""
    grid = [list(row) for row in _printed(100, 40, [(5, 10, 8, 9)])]
    for left, top in ((8, 22), (30, 25), (55, 23), (75, 27)):  # staggered streaks
        for row in range(top, top + 3):
            for column in range(left, left + 16):
                grid[row][column] = "#"
    image = _image(["".join(row) for row in grid])
    found = unboxed_text(image, [], 1.0)
    assert [(line.marks, line.stroked) for line in found] == [(8, True), (4, False)]


def test_a_line_with_a_column_gutter_in_it_is_two_parts() -> None:
    """Ink more than two line heights apart on one line is in two columns: each side is a
    part of its own, so reading it never mixes the columns."""
    image = _image(_printed(100, 20, [(5, 5, 5, 6), (5, 60, 5, 6)]))
    assert _found(image) == [((5, 5, 31, 11), 5, True), ((60, 5, 86, 11), 5, True)]
    # A word space (here a mark's gap, under two line heights) stays one part.
    near = _image(_printed(100, 20, [(5, 5, 5, 6), (5, 38, 5, 6)]))
    assert _found(near) == [((5, 5, 64, 11), 10, True)]


def test_a_stain_beside_a_heading_doesn_t_make_it_look_like_a_stain() -> None:
    """A heading and a stain on the same rows, a gutter apart: whether ink is drawn in
    strokes is measured for each part, so the heading still looks like type."""
    grid = [list(row) for row in _printed(100, 20, [(5, 5, 8, 6)])]
    for row in range(6, 9):
        for column in range(70, 95):
            grid[row][column] = "#"
    image = _image(["".join(row) for row in grid])
    assert [(line.marks, line.stroked) for line in unboxed_text(image, [], 1.0)] == [
        (8, True),
        (1, False),
    ]


def _ink_page(tmp_path: Path) -> Path:
    """A page of printed type with no text layer (as a scan's picture has it): a heading at
    the top and a paragraph of ten lines under it."""
    return build_pdf(tmp_path / "ink.pdf", [_ink_page_only()])


HEADING = Region(Label.SECTION_HEADER, 0.9, 145, 555, 275, 577)
PARAGRAPH = Region(Label.TEXT, 0.95, 50, 388, 300, 512)


def test_a_heading_the_layout_model_left_out_is_read_where_it_is(tmp_path: Path) -> None:
    """Printed lines in no box are found, and read as a box of their own, in their place on
    the page: the page isn't named, and no word is lost (ocr-unboxed-lines-named-not-read:
    a part's title over a chapter's heading was found and counted, but never read)."""
    document = pdfium.PdfDocument(_ink_page(tmp_path))
    reader = _two_reads()
    try:
        whole = read_page(document, 0, FakeDetector([[HEADING, PARAGRAPH]]), _two_reads())
        left_out = read_page(document, 0, FakeDetector([[PARAGRAPH]]), reader)
    finally:
        document.close()
    assert whole.problem is None and whole.missed is None
    assert left_out.problem is None and left_out.missed is None
    assert [block.text for block in left_out.blocks] == ["CHAPTER IV", _TEN]
    heading = left_out.blocks[0]
    assert heading.label is Label.ORPHAN and heading.role is Role.BODY
    # The box read is where the heading's ink is: inside its box, on the page.
    x0, y0, x1, y1 = heading.box
    assert HEADING.x0 <= x0 < x1 <= HEADING.x1 and HEADING.y0 <= y0 < y1 <= HEADING.y1
    crop = reader.calls[0][0]
    assert crop.height == pytest.approx(2 * (y1 - y0 + 2 * CROP_MARGIN), abs=3)
    spoken = "\n".join(block.text for block in ScannedText({0: left_out}).pages[0].blocks)
    assert _words(spoken) == _words("CHAPTER IV\n" + _TEN)


def test_a_left_out_line_the_model_can_t_read_flags_its_page(tmp_path: Path) -> None:
    """Only a read that fails names the page: here the model reads nothing in the heading's
    box, however it's asked, so the page is named, and the paragraph is kept."""
    document = pdfium.PdfDocument(_ink_page(tmp_path))
    try:
        page = read_page(document, 0, FakeDetector([[PARAGRAPH]]), FakeReader(["", "", _TEN]))
    finally:
        document.close()
    assert page.problem == (
        "printed lines the layout model left out of its boxes: "
        "it read nothing in a box with printed lines"
    )
    assert [block.text for block in page.blocks] == ["", _TEN]
    with pytest.raises(OcrProblem, match="printed lines the layout model left out"):
        ScannedText({0: page})


_TEN = "\n".join(f"Line {number} of the paragraph." for number in range(1, 11))


def _two_reads() -> FakeReader:
    return FakeReader(["CHAPTER IV", _TEN])


def test_a_page_of_text_taken_for_an_unsure_picture_is_read_not_skipped(
    tmp_path: Path,
) -> None:
    """The layout model can take a faint or decorated page of text for a picture. Its printed
    lines are found and read, so nothing is lost and the page isn't named. A picture it's
    sure of (a plate) is left alone, and so is a page with no ink (a blank page)."""
    path = build_pdf(tmp_path / "pages.pdf", [_ink_page_only(), _scan()])
    document = pdfium.PdfDocument(path)
    whole = Region(Label.PICTURE, 0.6, 0, 0, PAGE_WIDTH, PAGE_HEIGHT)
    sure = replace(whole, score=0.95)
    reader = FakeReader([])
    try:
        unsure_page = read_page(document, 0, FakeDetector([[whole]]), _two_reads())
        plate = read_page(document, 0, FakeDetector([[sure]]), reader)
        blank = read_page(document, 1, FakeDetector([[whole]]), reader)
        no_boxes = read_page(document, 0, FakeDetector([[]]), _two_reads())
    finally:
        document.close()
    for page in (unsure_page, no_boxes):
        assert [block.text for block in page.blocks] == ["CHAPTER IV", _TEN]
        assert page.problem is None
    assert plate.blocks == () and blank.blocks == () and reader.calls == []
    assert plate.problem is None and blank.problem is None


@pytest.mark.parametrize(
    ("heading", "reads"),
    [
        (replace(HEADING, label=Label.PAGE_HEADER, score=0.5), ["CHAPTER IV"]),  # header line
        (HEADING, ["CHAPTER IV"]),  # read as a heading
        (replace(HEADING, label=Label.PAGE_HEADER, score=0.95), []),  # furniture: not read
    ],
    ids=["unsure-header", "heading", "furniture"],
)
def test_text_under_an_unsure_picture_is_read_whatever_else_the_page_has(
    tmp_path: Path, heading: Region, reads: list[str]
) -> None:
    """A chapter's opening page whose body the layout model took for a picture it isn't sure
    of: the heading is read (or left as furniture), and the body's ten lines are read too,
    after it. Under a picture it's sure of (a plate), nothing more is read."""
    document = pdfium.PdfDocument(_ink_page(tmp_path))
    unsure = replace(PARAGRAPH, label=Label.PICTURE, score=0.6)
    sure = replace(unsure, score=0.95)
    try:
        page = read_page(document, 0, FakeDetector([[heading, unsure]]), FakeReader([*reads, _TEN]))
        plate = read_page(document, 0, FakeDetector([[heading, sure]]), FakeReader(reads))
    finally:
        document.close()
    assert [block.text for block in page.blocks] == [*reads, _TEN]
    assert page.problem is None
    assert [block.text for block in plate.blocks] == reads and plate.problem is None


def test_two_columns_under_an_unsure_picture_are_read_column_by_column(
    tmp_path: Path,
) -> None:
    """A two-column page the layout model took for one picture it isn't sure of, with the
    columns' lines level: each column is read as a box of its own, left then right, and
    never one box across the gutter, where the model could read across the columns."""
    builder = PageBuilder().ink_lines(10, y=500, x=50, marks=12)
    builder.ink_lines(10, y=500, x=320, marks=12)
    document = pdfium.PdfDocument(build_pdf(tmp_path / "columns.pdf", [builder.page]))
    whole = Region(Label.PICTURE, 0.6, 0, 0, PAGE_WIDTH, PAGE_HEIGHT)
    left = "\n".join(f"Left line {number}." for number in range(1, 11))
    right = "\n".join(f"Right line {number}." for number in range(1, 11))
    try:
        page = read_page(document, 0, FakeDetector([[whole]]), FakeReader([left, right]))
    finally:
        document.close()
    assert [block.text for block in page.blocks] == [left, right]
    assert page.problem is None
    first, second = (block.box for block in page.blocks)
    assert first[2] < 200 < second[0]  # one box each side of the gutter


def _mottled_page() -> PdfPage:
    """Ten lines of type in :data:`PARAGRAPH`'s box, and under it a band of staggered streaks
    (a stain, a mottled background): as tall as type, not solid, with seven pieces."""
    builder = PageBuilder().ink_lines(10, y=500)
    for number in range(7):
        builder.page.rules.append(Rule(60 + 34 * number, 200 + 1.5 * (number % 3), 24, 2.0))
    return builder.page


@pytest.mark.parametrize(
    ("reply", "kept"),
    [
        ("", ""),
        ("[Non-Text]", ""),  # MiniCPM-OCR's answer for a picture with no text
        ("-", ""),  # guesses at the ink, as on the mottled test page: "-", "i"
        ("i", ""),
        ("THE END", "THE END"),  # bold type: kept
    ],
    ids=["empty", "non-text", "dash", "one-letter", "bold-type"],
)
def test_a_mottled_background_outside_the_boxes_is_not_named(
    tmp_path: Path, reply: str, kept: str
) -> None:
    """Ink outside the boxes that isn't drawn in strokes, as type is (a stained or mottled
    page: ocr-unboxed-lines-named-not-read's false alarm), is still read, in case it's bold
    type, but the model finding no text in it is no failure: the page isn't named. What the
    model reads there is kept, unless it's no text or a guess at the ink."""
    path = build_pdf(tmp_path / "mottled.pdf", [_mottled_page()])
    document = pdfium.PdfDocument(path)
    reader = FakeReader([_TEN, reply])
    try:
        page = read_page(document, 0, FakeDetector([[PARAGRAPH]]), reader)
    finally:
        document.close()
    assert page.problem is None and page.missed is None
    assert [block.text for block in page.blocks] == [_TEN, kept]
    assert len(reader.calls) == 2  # an empty reply there isn't read again
    ScannedText({0: page})  # not refused


def test_a_left_out_heading_the_model_says_has_no_text_flags_its_page(tmp_path: Path) -> None:
    """Lines drawn in strokes, as type is, that the model says hold no text ("[Non-Text]"):
    nothing is spoken for them, they're read again as an empty reply is, and the page is
    named."""
    document = pdfium.PdfDocument(_ink_page(tmp_path))
    try:
        reader = FakeReader(["[Non-Text]", "[Non-Text]", _TEN])
        page = read_page(document, 0, FakeDetector([[PARAGRAPH]]), reader)
    finally:
        document.close()
    assert [(block.text, block.attempts) for block in page.blocks] == [("", 2), (_TEN, 1)]
    assert page.problem == (
        "printed lines the layout model left out of its boxes: "
        "it read nothing in a box with printed lines"
    )


CUT_SHORT = (
    "a box the layout model drew cut its printed lines short, so part of them was read apart "
    "from the rest and may be out of order"
)


def test_a_box_narrower_than_its_lines_names_the_page(tmp_path: Path) -> None:
    """Heron's box ends part of the way along its lines (review of #161). The lines' ends
    outside it are read as a box of their own, so no word is lost, but after the box: every
    line's end would be spoken after all their starts. That page is named, as it was before
    left-out lines were read, never garbled without a word."""
    builder = PageBuilder().ink_lines(10, y=500)  # marks from x = 54 to 294
    narrow = Region(Label.TEXT, 0.95, 50, 388, 200, 512)
    starts = "\n".join(f"The start of line {number} of the paragraph," for number in range(1, 11))
    ends = "\n".join(f"and the end of line {number}." for number in range(1, 11))
    document = pdfium.PdfDocument(build_pdf(tmp_path / "narrow.pdf", [builder.page]))
    try:
        page = read_page(document, 0, FakeDetector([[narrow]]), FakeReader([starts, ends]))
    finally:
        document.close()
    assert [block.text for block in page.blocks] == [starts, ends]  # every word kept
    assert page.blocks[1].label is Label.ORPHAN
    assert page.problem == CUT_SHORT
    with pytest.raises(OcrProblem, match="out of order"):
        ScannedText({0: page})


def test_a_column_left_out_beside_a_box_is_not_cut_short(tmp_path: Path) -> None:
    """A column Heron left out, a gutter from the column it boxed, isn't a box cut short:
    it's read after it, and the page isn't named."""
    builder = PageBuilder().ink_lines(10, y=500, x=50, marks=12)  # x 50 to 146
    builder.ink_lines(10, y=500, x=230, marks=12)  # x 230 to 326: a gutter of 84 points
    left = Region(Label.TEXT, 0.95, 45, 388, 150, 512)
    left_text = "\n".join(f"Left line {number} of the page." for number in range(1, 11))
    right_text = "\n".join(f"Right line {number} of the page." for number in range(1, 11))
    document = pdfium.PdfDocument(build_pdf(tmp_path / "columns.pdf", [builder.page]))
    try:
        page = read_page(document, 0, FakeDetector([[left]]), FakeReader([left_text, right_text]))
    finally:
        document.close()
    assert [block.text for block in page.blocks] == [left_text, right_text]
    assert page.problem is None


def test_a_stain_beside_a_box_that_reads_as_no_text_is_not_named(tmp_path: Path) -> None:
    """Mottled ink level with a box and close to it runs on into it as a line would, but the
    model finds no text there: nothing is out of order, so the page isn't named."""
    builder = PageBuilder().ink_lines(10, y=500)
    for number in range(7):  # streaks just right of the paragraph's box, on its rows
        builder.page.rules.append(Rule(306 + 10 * number, 450 + 1.5 * (number % 3), 8, 2.0))
    document = pdfium.PdfDocument(build_pdf(tmp_path / "stain.pdf", [builder.page]))
    reader = FakeReader([_TEN, "[Non-Text]"])
    try:
        page = read_page(document, 0, FakeDetector([[PARAGRAPH]]), reader)
    finally:
        document.close()
    assert len(reader.calls) == 2  # the stain was read
    assert [block.text for block in page.blocks] == [_TEN, ""]
    assert page.problem is None


class _StopsEarly:
    """A model that reads only the first 30% of whatever lines it's shown, however asked."""

    LINE = "The quick brown fox jumps over the lazy dog again and again and"

    def __init__(self, spacing: float = 12.0, share: float = 0.3) -> None:
        self.calls: list[int] = []
        self.spacing = spacing  # points from one line to the next
        self.share = share  # of the lines it reads

    def read(
        self,
        crop: Crop,
        *,
        max_tokens: int,
        temperature: float,
        guard: Callable[[str], str | None],
    ) -> ReadResult:
        self.calls.append(crop.height)
        lines = max(1, round(crop.height / (2 * self.spacing) * self.share))  # drawn at 2x
        return ReadResult("\n".join([self.LINE] * lines), 0.0)


def test_a_left_out_column_the_model_stops_early_on_names_the_page(tmp_path: Path) -> None:
    """A page of text Heron took for a picture it isn't sure of is read as left-out lines.
    They're held to a text box's floor (review of #161: they had a heading's, 0.35 of the
    line, against 0.6), so a model that stops a third of the way down is asked again, and
    the page is named when it still stops: before, the read passed and most of the page was
    lost without a word."""
    builder = PageBuilder().ink_lines(30, y=600, x=50, marks=40)
    unsure = Region(Label.PICTURE, 0.6, 0, 0, PAGE_WIDTH, PAGE_HEIGHT)
    document = pdfium.PdfDocument(build_pdf(tmp_path / "column.pdf", [builder.page]))
    reader = _StopsEarly()
    try:
        page = read_page(document, 0, FakeDetector([[unsure]]), reader)
    finally:
        document.close()
    assert [block.label for block in page.blocks] == [Label.ORPHAN]
    assert len(reader.calls) == 4  # greedy, warmer, then the two halves
    assert page.problem is not None
    assert page.problem.startswith(
        "printed lines the layout model left out of its boxes: it stopped early"
    )
    box = Region(Label.ORPHAN, 0.0, 50, 250, 370, 610)
    assert fewest_chars(box, 30, 8.0, 30.0) == fewest_chars(
        replace(box, label=Label.TEXT), 30, 8.0, 30.0
    )


def _bold_line(marks: int) -> PdfPage:
    """:func:`_ink_page_only`'s paragraph, and over it a line of ``marks`` heavy marks: each
    a thick bar at the top and the foot and a thin stem, so most of its ink lies in long
    stretches across the rows, as bold type's can on a noisy scan. Not drawn in strokes."""
    builder = PageBuilder().ink_lines(10, y=500)
    for mark in range(marks):
        x = 150 + 8 * mark
        builder.page.rules.append(Rule(x, 556, 6, 1.5))  # the foot
        builder.page.rules.append(Rule(x, 562.5, 6, 1.5))  # the top
        builder.page.rules.append(Rule(x, 556, 1, 8))  # the stem
    return builder.page


@pytest.mark.parametrize(("marks", "named"), [(10, True), (7, False)], ids=["many", "few"])
def test_heavy_ink_with_many_marks_that_reads_as_no_text_names_the_page(
    tmp_path: Path, marks: int, named: bool
) -> None:
    """Ink outside the boxes that isn't drawn in strokes, as type is, but has many marks
    (bold or worn type, a heading on a noisy scan) must read as some text: "[Non-Text]"
    there names the page (review of #161). With few marks (a mottled background's patches)
    it's no failure."""
    path = build_pdf(tmp_path / "bold.pdf", [_bold_line(marks)])
    document = pdfium.PdfDocument(path)
    try:
        image = render_page(document[0], 0)
        to_pixel = _page_to_pixel(document[0], image.width, image.height)
        heading = [
            line for line in unboxed_text(image, [pixel_box(to_pixel, PARAGRAPH, CROP_MARGIN)], 2.0)
        ]
        # With many marks, "[Non-Text]" is a failed read: it's read again first.
        replies = ["[Non-Text]"] * (2 if named else 1) + [_TEN]
        page = read_page(document, 0, FakeDetector([[PARAGRAPH]]), FakeReader(replies))
    finally:
        document.close()
    assert [(line.marks, line.stroked) for line in heading] == [(marks, False)]
    assert [block.text for block in page.blocks] == ["", _TEN]
    expected = (
        "printed lines the layout model left out of its boxes: "
        "it read nothing in a box with printed lines"
    )
    assert page.problem == (expected if named else None)


def test_a_page_of_heavy_type_the_model_stops_early_on_names_the_page(tmp_path: Path) -> None:
    """A whole page of bold, worn or blurred type isn't drawn in strokes, as type usually is.
    When Heron takes it for a picture it isn't sure of, its lines are read as left-out
    lines. With many marks they're held to a text box's floor (review of #161: they had a
    floor of 1 character, so a model that stopped 30% of the way down passed, and most of
    the page was lost without a word). Now the read is tried again and the page is named.
    (The model here reads the first quarter of the page: its lines are longer than these
    30 marks, so 30% of them would be enough characters.)"""
    builder = PageBuilder()
    for number in range(30):
        foot = 650 - number * 18
        for mark in range(30):
            x = 50 + 8 * mark
            builder.page.rules.append(Rule(x, foot, 6, 1.5))  # the foot
            builder.page.rules.append(Rule(x, foot + 6.5, 6, 1.5))  # the top
            builder.page.rules.append(Rule(x, foot, 1, 8))  # the stem
    unsure = Region(Label.PICTURE, 0.6, 0, 0, PAGE_WIDTH, PAGE_HEIGHT)
    document = pdfium.PdfDocument(build_pdf(tmp_path / "heavy.pdf", [builder.page]))
    reader = _StopsEarly(spacing=18.0, share=0.25)
    try:
        image = render_page(document[0], 0)
        lines = unboxed_text(image, [], image.scale)
        page = read_page(document, 0, FakeDetector([[unsure]]), reader)
    finally:
        document.close()
    assert lines and not any(line.stroked for line in lines)  # heavy ink, not strokes
    assert [block.label for block in page.blocks] == [Label.ORPHAN]
    assert len(reader.calls) == 4  # greedy, warmer, then the two halves
    assert page.problem is not None
    assert page.problem.startswith(
        "printed lines the layout model left out of its boxes: it stopped early"
    )


@pytest.mark.parametrize(
    ("overhang", "marks"),
    [(5, 30), (2, 4)],
    ids=["last-line-tail", "one-word"],
)
def test_a_word_a_box_clips_off_its_line_is_read_and_names_the_page(
    tmp_path: Path, overhang: int, marks: int
) -> None:
    """A box that clips a line's last word or two (fewer marks than a left-out line needs
    to be read on its own, :data:`UNBOXED_MARKS`) lost them without a word (review of
    #161). Ink that runs on into a box that's read is read however little it is, and the
    page is named, as for any box cut short."""
    builder = PageBuilder().ink_lines(10, y=500, marks=25)  # x 54 to 254
    # One line goes on ``overhang`` marks past the box's right edge (and its 3-point margin).
    builder.ink_lines(1, y=500 - 2 * 12, x=54 + (25 + overhang - marks) * 8, marks=marks)
    box = Region(Label.TEXT, 0.95, 50, 388, 54 + 25 * 8 + 1, 512)
    document = pdfium.PdfDocument(build_pdf(tmp_path / "clipped.pdf", [builder.page]))
    try:
        image = render_page(document[0], 0)
        to_pixel = _page_to_pixel(document[0], image.width, image.height)
        clipped = unboxed_text(image, [pixel_box(to_pixel, box, CROP_MARGIN)], image.scale)
        page = read_page(document, 0, FakeDetector([[box]]), FakeReader([_TEN, "aboard."]))
    finally:
        document.close()
    assert 0 < sum(line.marks for line in clipped) < UNBOXED_MARKS  # too few on its own
    assert [block.text for block in page.blocks] == [_TEN, "aboard."]  # every word kept
    assert page.blocks[1].label is Label.ORPHAN
    assert page.problem == CUT_SHORT


def test_a_drop_cap_left_out_of_its_paragraph_s_box_is_read_and_names_the_page(
    tmp_path: Path,
) -> None:
    """A drop cap is one mark. Left out of its paragraph's box (as on the torture test's
    page 7 on the RTX 3090 desktop), it was never read: the chapter started "or a minute",
    and nothing was said. Now its letter is read and the page is named."""
    builder = PageBuilder().ink_lines(10, y=500, x=90, marks=25)
    builder.ink_lines(1, y=476, x=50, marks=1, size=30)  # a letter three lines tall
    box = Region(Label.TEXT, 0.95, 86, 388, 300, 512)
    document = pdfium.PdfDocument(build_pdf(tmp_path / "drop.pdf", [builder.page]))
    try:
        page = read_page(document, 0, FakeDetector([[box]]), FakeReader([_TEN, "F"]))
    finally:
        document.close()
    assert sorted(block.text for block in page.blocks) == sorted([_TEN, "F"])
    assert page.problem == CUT_SHORT


def test_a_clipped_word_the_model_can_t_read_names_the_page(tmp_path: Path) -> None:
    """The word a box clipped off its line, read as nothing, still names the page: it's
    drawn in strokes, as type is, so it's text that wasn't read."""
    builder = PageBuilder().ink_lines(10, y=500, marks=25)
    builder.ink_lines(1, y=500 - 2 * 12, x=54 + 25 * 8, marks=2)
    box = Region(Label.TEXT, 0.95, 50, 388, 54 + 25 * 8 + 1, 512)
    document = pdfium.PdfDocument(build_pdf(tmp_path / "clipped.pdf", [builder.page]))
    try:
        reader = FakeReader([_TEN, "[Non-Text]", "[Non-Text]"])  # the word is read twice
        page = read_page(document, 0, FakeDetector([[box]]), reader)
    finally:
        document.close()
    assert page.problem == (
        "printed lines the layout model left out of its boxes: "
        "it read nothing in a box with printed lines"
    )


def _ink_page_only() -> PdfPage:
    heading = PageBuilder().ink_lines(1, y=560, x=150, marks=10, size=12)
    return heading.ink_lines(10, y=500).page


def test_a_stray_page_number_or_ornament_outside_the_boxes_is_not_enough(
    tmp_path: Path,
) -> None:
    builder = PageBuilder().ink_lines(10, y=500).ink_lines(1, y=60, x=290, marks=3)  # "[16]"
    path = build_pdf(tmp_path / "number.pdf", [builder.page])
    document = pdfium.PdfDocument(path)
    try:
        page = read_page(document, 0, FakeDetector([[PARAGRAPH]]), FakeReader([_TEN]))
    finally:
        document.close()
    assert UNBOXED_MARKS > 3 and page.missed is None


def test_a_scan_s_stamp_of_real_text_is_not_a_line_left_out(tmp_path: Path) -> None:
    """HathiTrust and Google stamp scans with a little real text (pdf-PDF-14). The PDF holds
    it as text, not as the scan's ink, so a layout model that leaves it out of its boxes
    doesn't flag every page."""
    builder = PageBuilder().ink_lines(10, y=500)
    builder.line(
        "Generated on 2026-12-14 15:32 GMT / Public Domain, Google-digitized", size=7, y=30
    )
    path = build_pdf(tmp_path / "stamped.pdf", [builder.page])
    document = pdfium.PdfDocument(path)
    try:
        page = read_page(document, 0, FakeDetector([[PARAGRAPH]]), FakeReader([_TEN]))
    finally:
        document.close()
    assert page.missed is None


# --- Reading a page and a book ---------------------------------------------------------------

BODY = Region(Label.TEXT, 0.9, 54, 300, 378, 594)
PLATE = Region(Label.PICTURE, 0.9, 54, 60, 378, 290)
SURE_FOOTER = Region(Label.PAGE_FOOTER, 0.95, 200, 30, 230, 42)


def _three_scans(tmp_path: Path) -> Path:
    return build_pdf(tmp_path / "scan.pdf", [_scan(), _scan(), _scan()])


def test_a_page_is_read_box_by_box_and_a_page_without_text_is_not_read(tmp_path: Path) -> None:
    path = _three_scans(tmp_path)
    document = pdfium.PdfDocument(path)
    reader = FakeReader(["One dollar and eighty-seven cents."])
    try:
        page = read_page(document, 0, FakeDetector([[BODY, PLATE, SURE_FOOTER]]), reader)
        empty = read_page(document, 1, FakeDetector([[PLATE]]), reader)
    finally:
        document.close()
    assert [(block.text, block.label, block.role) for block in page.blocks] == [
        ("One dollar and eighty-seven cents.", Label.TEXT, Role.BODY)
    ]
    assert page.left == (("picture", 0.9), ("page_footer", 0.95))
    assert page.problem is None and page.layout_failed is None
    crop = reader.calls[0][0]
    assert crop.width == pytest.approx(2 * (378 - 54 + 6), abs=2)  # 144 dpi, 3-point margin
    assert empty.blocks == () and empty.left == (("picture", 0.9),)
    assert len(reader.calls) == 1  # the page with only a picture never reached the model


UPPER = Region(Label.TEXT, 0.98, 54, 454, 378, 530)
_ALICE = (
    "Alice was beginning to get very tired of sitting by her sister on the bank, and what "
    "is the use of a book, thought Alice \u201cwithout pictures or conversations?\u201d"
)
_DAISY = (
    "So she was considering in her own mind whether the pleasure of making a daisy-chain "
    "would be worth the trouble of getting up and picking the daisies."
)
_FAN = (
    "She found her way into a tidy little room, and had just finished drinking from a "
    "bottle at the back of the house before she had found the fan and gloves"
)


def _read_two(tmp_path: Path, lower: Region, replies: Sequence[str]) -> list[str]:
    """What two boxes, :data:`UPPER` and ``lower``, read on a scanned page: each box read on
    its own (not merged), with ``replies``."""
    return _read_boxes(tmp_path, [UPPER, lower], replies)


def _read_boxes(tmp_path: Path, boxes: list[Region], replies: Sequence[str]) -> list[str]:
    """What ``boxes`` read on a scanned page: each box read on its own (not merged)."""
    document = pdfium.PdfDocument(build_pdf(tmp_path / "boxes.pdf", [_scan()]))
    try:
        page = read_page(document, 0, FakeDetector([boxes]), FakeReader(replies), merge_area=0.0)
    finally:
        document.close()
    assert page.problem is None
    return [block.text for block in page.blocks]


@pytest.mark.parametrize(
    ("upper", "lower", "kept"),
    [
        (_ALICE, "Alice \u201cwithout pictures or conversations.\n" + _DAISY, _DAISY),
        (_DAISY, "of getting up and picking the daisies. " + _FAN, _FAN),
        # The second copy misread: "fan and gloves" as "fall and grove".
        (_FAN, "of the house before she had found the fall and grove. Then", "Then"),
        # Two words, but a whole line of their own.
        (
            "the little door, had vanished completely.",
            "vanished completely.\nVery soon",
            "Very soon",
        ),
    ],
    ids=["line", "run-on", "misread", "two-word-line"],
)
def test_a_line_read_in_two_overlapping_boxes_is_spoken_once(
    tmp_path: Path, upper: str, lower: str, kept: str
) -> None:
    """On a skewed, noisy scan the layout model's boxes overlap by a few points, and the line
    on the boundary is read in both (ocr-skew-overlap-duplicates). The repeat is dropped
    from the lower box; every other word stays, in order."""
    lower_box = Region(Label.TEXT, 0.98, 56, 380, 380, 459)  # 5 points into UPPER
    texts = _read_two(tmp_path, lower_box, [upper, lower])
    assert texts == [upper, kept]
    assert _words("\n".join(texts)) == _words(upper + "\n" + kept)


_REFRAIN = "Twinkle, twinkle, little bat! How I wonder what you're at!"


@pytest.mark.parametrize(
    ("lower_box", "upper", "lower"),
    [
        # Boxes 20 points apart: a refrain ends one and starts the next, and both are spoken.
        (Region(Label.TEXT, 0.98, 54, 380, 378, 434), "He sang. " + _REFRAIN, _REFRAIN + " Up"),
        (Region(Label.TEXT, 0.98, 54, 380, 378, 434), _REFRAIN + " Down", _REFRAIN + " Up"),
        # Overlapping boxes, but only two words alike: too few to tell from chance.
        (Region(Label.TEXT, 0.98, 54, 380, 378, 459), "ran close by her.", "by her. Then"),
        # A paragraph that starts with the words the one before ended with.
        (
            Region(Label.TEXT, 0.98, 54, 380, 378, 459),
            "said the Mock Turtle.",
            "The Mock Turtle sighed deeply.",
        ),
        # The text's own repetition, which a line read twice can't be told from.
        (
            Region(Label.TEXT, 0.98, 54, 380, 378, 459),
            "singing Twinkle, twinkle, twinkle,",
            "twinkle, twinkle, twinkle, and went on",
        ),
        # Overlapping by a point: more repeated than the shared strip could hold.
        (Region(Label.TEXT, 0.98, 54, 380, 378, 455), "Said: " + _ALICE, _ALICE + " Then"),
        # Side by side: a box in the next column.
        (Region(Label.TEXT, 0.98, 390, 454, 560, 530), "He sang. " + _REFRAIN, _REFRAIN),
    ],
    ids=[
        "apart",
        "both-start",
        "two-words",
        "new-paragraph",
        "the-text-s-own-repetition",
        "longer-than-overlap",
        "next-column",
    ],
)
def test_text_repeated_where_boxes_do_not_share_a_line_is_kept(
    tmp_path: Path, lower_box: Region, upper: str, lower: str
) -> None:
    """Only the overlap's own repeat is dropped: a refrain that ends one paragraph and starts
    the next, in boxes that don't overlap, is spoken twice, as printed."""
    texts = _read_two(tmp_path, lower_box, [upper, lower])
    assert texts == [upper, lower]


_SOUP = "Who for such dainties would not stoop?\nSoup of the evening, beautiful Soup!"


@pytest.mark.parametrize("gap", [0.0, 2.0, 4.0])
def test_boxes_that_touch_or_lie_a_few_points_apart_keep_their_text(
    tmp_path: Path, gap: float
) -> None:
    """Boxes that only touch, or lie a few points apart, don't overlap, so no line was read
    in both: the text's own repetition across them is spoken, and so is the start of a
    paragraph under a heading set just above it (review of #161)."""
    lower_box = Region(Label.TEXT, 0.98, 54, 380, 378, UPPER.y0 - gap)
    lower = "Soup of the evening, beautiful Soup!\nBeau--ootiful Soo--oop!"
    assert _read_two(tmp_path, lower_box, [_SOUP, lower]) == [_SOUP, lower]
    heading = Region(Label.SECTION_HEADER, 0.9, 150, 462, 350, 478)
    body = Region(Label.TEXT, 0.98, 54, 300, 378, 462 - 3 - gap)
    replies = [
        "OF THE WAGES OF LABOUR.",
        "The produce of labour constitutes the natural recompence or wages of labour.",
    ]
    assert _read_boxes(tmp_path, [heading, body], replies) == replies


@pytest.mark.parametrize(
    ("upper", "lower"),
    [
        # Two words that only look alike: a question and its answer.
        (
            "\u201cWell, then, my Bouton-de-Rose-bud, have you seen the White Whale?\u201d",
            "\u201cWhat whale?\u201d\nThe captain shook his head.",
        ),
        ("The end of the chapter.\nCHAPTER IX", "CHAPTER X\nIt was late."),
        # A name in another case: a stage direction, then the speaker.
        ("Music. Enter Lady Capulet.", "LADY CAPULET.\nWhat noise is here?"),
        (
            "Enter Falstaff disguised as an old woman, led by Mistress Page.",
            "MISTRESS PAGE.\nCome, mother Prat; come, give me your hand.",
        ),
        # Lines that match over two lines: two speakers.
        (
            "MISTRESS FORD.\nWhat cause of suspicion?",
            "MISTRESS PAGE.\nWhat cause of suspicion? Out upon you!",
        ),
        (
            "Lord Thaliard from Antiochus is welcome.",
            "THALIARD.\nFrom him I come",
        ),
        # A line of its own in the upper box: a reply, a caption and its paragraph.
        (
            "He said: \u201cAre you going?\u201d\n\u201cWith our train?\u201d",
            "\u201cWith our train.\u201d\nThey left.",
        ),
        ("THE GREY MULLET.", "THE GREY MULLET.--This is quite a different fish."),
        # A short reply that ends the speech before it.
        (
            "\u201cAll right. Tell them I\u2019ll be right there \u2026 Good night.\u201d",
            "\u201cGood night.\u201d\nThe door closed.",
        ),
    ],
    ids=[
        "white-whale",
        "chapter-ix-x",
        "lady-capulet",
        "mistress-page",
        "two-speakers",
        "thaliard",
        "with-our-train",
        "grey-mullet",
        "good-night",
    ],
)
def test_text_that_only_looks_like_a_repeat_is_kept_in_overlapping_boxes(
    tmp_path: Path, upper: str, lower: str
) -> None:
    """Even where the boxes overlap, as on a skewed page, words that differ ("White" and
    "What", "IX" and "X"), names in another case, two lines that match, and a line of its
    own are real text, not a line read twice: every word is spoken (review of #161)."""
    lower_box = Region(Label.TEXT, 0.98, 54, 380, 378, 459)  # 5 points into UPPER
    texts = _read_two(tmp_path, lower_box, [upper, lower])
    assert texts == [upper, lower]


def test_a_page_the_layout_model_fails_on_is_read_whole(tmp_path: Path) -> None:
    document = pdfium.PdfDocument(_three_scans(tmp_path))
    reader = FakeReader(["So Della did it."])
    try:
        page = read_page(document, 2, FakeDetector([RuntimeError("bad input")]), reader)
    finally:
        document.close()
    assert page.layout_failed == "the layout model failed: bad input"
    assert [block.text for block in page.blocks] == ["So Della did it."]
    assert page.blocks[0].box == (0, 0, PAGE_WIDTH, PAGE_HEIGHT)


# --- Pages turned by /Rotate -----------------------------------------------------------------


@dataclass(frozen=True)
class _Layout:
    """A page of printed type as it's shown: its ink, and the boxes the layout model draws."""

    ink: Callable[[PageBuilder], PageBuilder]
    boxes: tuple[Region, ...]
    order: tuple[str, ...]  # their labels, in reading order


def _box(label: Label, score: float, x0: float, top: float, lines: int, marks: int) -> Region:
    """The box around ``ink_lines(lines, y=top - 8, x=x0, marks=marks)``."""
    return Region(label, score, x0 - 2, top - 12 * lines + 2, x0 + 8 * marks, top + 2)


def _type(*blocks: tuple[float, float, int, int]) -> Callable[[PageBuilder], PageBuilder]:
    """Blocks of type: (left edge, top, lines, marks a line)."""

    def ink(builder: PageBuilder) -> PageBuilder:
        for x, top, lines, marks in blocks:
            builder.ink_lines(lines, y=top - 8, x=x, marks=marks)
        return builder

    return ink


_HEAD, _FOOT = (120, 625, 1, 20), (210, 30, 1, 2)  # a running header, a page number
_ONE_COLUMN = _Layout(
    _type(_HEAD, (150, 590, 1, 12), (60, 560, 6, 38), (60, 460, 9, 36), (60, 200, 3, 34), _FOOT),
    (
        _box(Label.FOOTNOTE, 0.8, 60, 200, 3, 34),
        _box(Label.TEXT, 0.95, 60, 460, 9, 36),
        _box(Label.PAGE_FOOTER, 0.7, 210, 30, 1, 2),
        _box(Label.TEXT, 0.9, 60, 560, 6, 38),
        _box(Label.PAGE_HEADER, 0.7, 120, 625, 1, 20),
        _box(Label.SECTION_HEADER, 0.9, 150, 590, 1, 12),
    ),
    ("page_header", "section_header", "text", "text", "footnote", "page_footer"),
)
_TWO_COLUMNS = _Layout(
    _type(
        _HEAD,
        *((40, 580, 8, 20), (40, 460, 12, 20)),
        *((240, 580, 14, 19), (240, 380, 7, 19)),
        *((40, 150, 2, 18), (240, 150, 4, 17)),
        _FOOT,
    ),
    (
        _box(Label.TEXT, 0.95, 240, 380, 7, 19),
        _box(Label.TEXT, 0.94, 40, 460, 12, 20),
        _box(Label.TEXT, 0.93, 240, 580, 14, 19),
        _box(Label.TEXT, 0.92, 40, 580, 8, 20),
        _box(Label.FOOTNOTE, 0.9, 240, 150, 4, 17),
        _box(Label.FOOTNOTE, 0.8, 40, 150, 2, 18),
        _box(Label.PAGE_FOOTER, 0.7, 210, 30, 1, 2),
        _box(Label.PAGE_HEADER, 0.7, 120, 625, 1, 20),
    ),
    ("page_header", *["text"] * 4, *["footnote"] * 2, "page_footer"),
)
_CROP = (16.0, 12.0, 424.0, 640.0)  # the part of the page its crop box shows, as shown


class _TurnedDetector:
    """The layout model on a page stored turned: it finds the boxes where they're shown, and
    gives them in the PDF's own coordinates (the page before it's turned), as Heron does."""

    def __init__(self, page: PdfPage, boxes: Sequence[Region]) -> None:
        self.page = page
        self.boxes = boxes

    def detect(self, page: Any, width: float, height: float) -> list[Region]:
        turned = []
        for box in self.boxes:
            ax, ay = self.page.drawn(box.x0, box.y0)
            bx, by = self.page.drawn(box.x1, box.y1)
            x0, x1 = min(ax, bx), max(ax, bx)
            y0, y1 = min(ay, by), max(ay, by)
            turned.append(replace(box, x0=x0, y0=y0, x1=x1, y1=y1))
        return turned


class _PictureReader:
    """Knows each picture it was given by its pixels: a new one gets the next reply."""

    def __init__(self) -> None:
        self.known: dict[bytes, str] = {}

    def read(
        self,
        crop: Crop,
        *,
        max_tokens: int,
        temperature: float,
        guard: Callable[[str], str | None],
    ) -> ReadResult:
        number = len(self.known) + 1
        lines = "\n".join(f"Picture {number}, line {n}: Della counted it." for n in range(1, 31))
        return ReadResult(self.known.setdefault(crop.png, lines), 1.0)


def _turned(
    tmp_path: Path,
    layout: _Layout,
    rotate: int,
    *,
    crop: tuple[float, float, float, float] | None = None,
) -> tuple[Path, PdfPage]:
    """``layout`` as a one-page PDF stored turned, with a /Rotate that shows it upright, and
    a crop box that shows only ``crop`` of it (as shown)."""
    page = layout.ink(PageBuilder()).page
    page.rotate = rotate
    path = build_pdf(tmp_path / f"turned-{rotate}.pdf", [page])
    if crop is None:
        return path, page
    ax, ay = page.drawn(crop[0], crop[1])
    bx, by = page.drawn(crop[2], crop[3])
    document = pdfium.PdfDocument(path)
    document[0].set_cropbox(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
    cropped = path.with_name(f"cropped-{rotate}.pdf")
    document.save(cropped)
    document.close()
    return cropped, page


def _read_turned(path: Path, detector: Any, reader: Any) -> ScannedPage:
    document = pdfium.PdfDocument(path)
    try:
        page = read_page(document, 0, detector, reader)
    finally:
        document.close()
    return replace(page, seconds=0.0)


@pytest.mark.parametrize("crop", [None, _CROP], ids=["whole", "cropped"])
@pytest.mark.parametrize("left_out", [False, True], ids=["boxed", "heading-in-no-box"])
@pytest.mark.parametrize("layout", [_ONE_COLUMN, _TWO_COLUMNS], ids=["one-column", "two-columns"])
def test_a_page_turned_by_rotate_is_read_as_it_is_shown(
    tmp_path: Path,
    layout: _Layout,
    left_out: bool,
    crop: tuple[float, float, float, float] | None,
) -> None:
    """The same page stored upright, sideways and upside down, with the /Rotate that shows it
    upright, gives the same pictures to read, the same blocks and the same order. The boxes
    come in the coordinates of the page before it's turned, and were put in order there: a
    title was read after its text, and dialogue shuffled, with no warning."""
    boxes = layout.boxes
    if left_out:  # printed lines in no box: the second block read, a heading or a paragraph
        second = max(
            (box for box in boxes if box.label is not Label.PAGE_HEADER),
            key=lambda box: (box.y1, -box.x0),
        )
        boxes = tuple(box for box in boxes if box is not second)
    reader = _PictureReader()
    pages = {}
    for rotate in (0, 90, 180, 270):
        path, page = _turned(tmp_path, layout, rotate, crop=crop)
        pages[rotate] = _read_turned(path, _TurnedDetector(page, boxes), reader)
        if rotate == 0:
            pictures = len(reader.known)
    assert len(reader.known) == pictures  # a turned page's pictures have the same pixels
    upright = pages[0]
    labels = [block.label.value for block in upright.blocks]
    expected = list(layout.order)
    if left_out:
        expected[1] = "orphan"
    assert labels == expected
    # The boxes are where they are on the part of the page that's shown.
    x, y = crop[:2] if crop is not None else (0.0, 0.0)
    header = next(box for box in boxes if box.label is Label.PAGE_HEADER)
    at = (header.x0 - x, header.y0 - y, header.x1 - x, header.y1 - y)
    assert upright.blocks[0].box == pytest.approx(at, abs=0.01)
    for rotate in (90, 180, 270):
        turned = pages[rotate]
        for one, other in zip(turned.blocks, upright.blocks, strict=True):
            assert one.box == pytest.approx(other.box, abs=0.6)
            assert one.line_height == pytest.approx(other.line_height, abs=0.6)
            assert replace(one, box=other.box, line_height=other.line_height) == other
        assert turned.problem == upright.problem and turned.left == upright.left


def _strokes(x: float, top: float, lines: int, width: float) -> list[Rule]:
    """Lines of type set as close as a book's: a stroke every 3 points, a line every 12, and
    every third stroke stands taller, as an "l" does."""
    return [
        Rule(x + 3 * stroke, top - 8 - 12 * line, 1, 5 if stroke % 3 else 8)
        for line in range(lines)
        for stroke in range(int(width / 3))
    ]


def test_the_layout_model_failing_on_a_turned_page_reads_all_of_it(tmp_path: Path) -> None:
    """The whole page is one box, as big as the page is shown, whichever way it's stored and
    wherever its crop box starts."""
    reader = _PictureReader()
    for rotate in (0, 90, 180, 270):
        path, _ = _turned(tmp_path, _ONE_COLUMN, rotate, crop=_CROP)
        page = _read_turned(path, FakeDetector([RuntimeError("bad input")]), reader)
        assert page.layout_failed == "the layout model failed: bad input"
        assert [block.box for block in page.blocks] == [(0, 0, 408, 628)]
    assert len(reader.known) == 1


@pytest.mark.parametrize("rotate", [90, 180, 270])
def test_a_scan_that_a_wrong_rotate_turns_is_read_as_it_is_drawn(
    tmp_path: Path, rotate: int
) -> None:
    """A scan stored upright, then turned in a viewer and saved, is shown sideways or upside
    down. Its print is upright as drawn, so it's read that way, as a text page is: put in
    order as shown, a title would come after its text."""
    builder = PageBuilder()
    builder.page.rules += _strokes(150, 590, 1, 120) + _strokes(60, 560, 20, 300)
    title = Region(Label.SECTION_HEADER, 0.9, 148, 580, 272, 592)
    text = Region(Label.TEXT, 0.95, 58, 322, 362, 562)
    path = build_pdf(tmp_path / "upright.pdf", [builder.page])
    document = pdfium.PdfDocument(path)
    reader = _PictureReader()
    try:
        upright = read_page(document, 0, FakeDetector([[text, title]]), reader)
        document[0].set_rotation(rotate)
        turned = read_page(document, 0, FakeDetector([[text, title]]), reader)
        assert document[0].get_rotation() == rotate  # the open document is left as it was
    finally:
        document.close()
    assert [block.label for block in upright.blocks] == [Label.SECTION_HEADER, Label.TEXT]
    assert turned.blocks == upright.blocks


@pytest.mark.parametrize("rotate", [90, 180, 270])
def test_a_turned_page_of_figures_is_read_as_it_is_shown(tmp_path: Path, rotate: int) -> None:
    """A table on a page stored turned: its narrow columns of figures run down the page, but
    its lines still run across, so its /Rotate isn't taken for a wrong one."""
    builder = PageBuilder()
    builder.page.rotate = rotate
    for column in range(14):
        builder.page.rules += _strokes(40 + 26 * column, 560, 36, 18)
    table = Region(Label.TABLE, 0.95, 38, 126, 400, 562)
    path = build_pdf(tmp_path / "table.pdf", [builder.page])
    page = _read_turned(path, _TurnedDetector(builder.page, [table]), _PictureReader())
    (block,) = page.blocks
    assert block.box == pytest.approx((38, 126, 400, 562), abs=0.01)
    assert block.lines == 36


def test_a_turned_book_is_spoken_as_the_upright_one_is(tmp_path: Path) -> None:
    """From the PDF to the spoken text: headers, footnotes, page numbers and all."""
    spoken = []
    reader = _PictureReader()
    for rotate in (0, 90, 180, 270):
        path, page = _turned(tmp_path, _TWO_COLUMNS, rotate)
        read = _read_turned(path, _TurnedDetector(page, _TWO_COLUMNS.boxes), reader)
        spoken.append(_spoken(path, ScannedText({0: read}, accept_problems=True)))
    assert "Picture 3, line 30: Della counted it." in spoken[0]
    assert spoken == [spoken[0]] * 4


def test_unsure_header_and_footer_lines_are_read_in_one_go(tmp_path: Path) -> None:
    document = pdfium.PdfDocument(_three_scans(tmp_path))
    header = Region(Label.PAGE_HEADER, 0.7, 100, 610, 330, 622)
    footer = Region(Label.PAGE_FOOTER, 0.7, 200, 30, 230, 42)
    reader = FakeReader(["THE GIFT OF THE MAGI\n[16]", "So Della did it."])
    try:
        page = read_page(document, 0, FakeDetector([[header, BODY, footer]]), reader)
    finally:
        document.close()
    assert [(block.text, block.band, block.attempts) for block in page.blocks] == [
        ("THE GIFT OF THE MAGI", Band.TOP, 1),
        ("So Della did it.", None, 1),
        ("[16]", Band.BOTTOM, 0),
    ]
    assert len(reader.calls) == 2


_PARAGRAPH = (
    "One dollar and eighty-seven cents. That was all. And sixty cents of it was in pennies. "
    "Pennies saved one and two at a time by bulldozing the grocer and the vegetable man and "
    "the butcher until one's cheeks burned with the silent imputation of parsimony that such "
    "close dealing implied. Three times Della counted it. One dollar and eighty-seven cents. "
    "And the next day would be Christmas. There was clearly nothing to do but flop down on "
    "the shabby little couch and howl. So Della did it. Which instigates the moral reflection "
    "that life is made up of sobs, sniffles, and smiles, with sniffles predominating."
)


def test_a_box_read_back_far_too_short_flags_its_page(tmp_path: Path) -> None:
    lines = wrap(_PARAGRAPH)  # 11 printed lines
    path = build_pdf(tmp_path / "printed.pdf", [PageBuilder().paragraph(lines, indent=0).page])
    box = Region(Label.TEXT, 0.9, 54, 594 - 14 * len(lines) - 4, 378, 594)
    first_line = "One dollar and eighty-seven cents. That was all. And sixty"
    short = FakeReader([first_line] * 4)
    document = pdfium.PdfDocument(path)
    try:
        whole = read_page(document, 0, FakeDetector([[box]]), FakeReader([_PARAGRAPH]))
        cut = read_page(document, 0, FakeDetector([[box]]), short)
    finally:
        document.close()
    # The whole paragraph is taken at once: real text is far above the least.
    assert whole.problem is None and whole.blocks[0].text == _PARAGRAPH
    assert whole.blocks[0].lines >= 10
    # One line of eleven: read again, then in halves, then flagged.
    assert len(short.calls) == 4 and cut.blocks[0].attempts == 4
    assert cut.problem is not None and cut.problem.startswith("it stopped early")
    with pytest.raises(OcrProblem, match="stopped early"):
        ScannedText({0: cut})


def test_a_box_of_many_lines_read_only_a_quarter_of_the_way_flags_its_page(
    tmp_path: Path,
) -> None:
    lines = wrap(_PARAGRAPH)  # 11 printed lines
    path = build_pdf(tmp_path / "printed.pdf", [PageBuilder().paragraph(lines, indent=0).page])
    box = Region(Label.TEXT, 0.9, 54, 594 - 14 * len(lines) - 4, 378, 594)
    quarter = "\n".join(lines[:3])
    document = pdfium.PdfDocument(path)
    try:
        reader = FakeReader([quarter, quarter, quarter, ""])  # whole, warmer, then halves
        page = read_page(document, 0, FakeDetector([[box]]), reader)
    finally:
        document.close()
    assert page.blocks[0].lines == len(lines)
    assert page.blocks[0].attempts == 4
    assert page.problem is not None and page.problem.startswith("it stopped early")


def test_a_paragraph_after_a_refrain_the_model_loops_on_is_spoken(tmp_path: Path) -> None:
    """torture2-scan.pdf, page 2: the model loops on the Dormouse's "Twinkle, twinkle" however
    the box is read, and the paragraph after it, in the same box, was never read. Now each
    part of the box is read: the page is still named, and every word after the refrain is
    spoken."""
    lines = wrap(_PARAGRAPH)  # 11 printed lines: halves tall enough to split again
    path = build_pdf(tmp_path / "printed.pdf", [PageBuilder().paragraph(lines, indent=0).page])
    box = Region(Label.TEXT, 0.9, 54, 594 - 14 * len(lines) - 4, 378, 594)
    sang = "Here the Dormouse began singing in its sleep " + TWINKLE
    after = "Hush! said the Hatter."
    # Whole, warmer, the first half, its quarters, then the second half.
    reader = FakeReader([sang, sang, sang, sang, after, HATTER])
    document = pdfium.PdfDocument(path)
    try:
        page = read_page(document, 0, FakeDetector([[box]]), reader)
    finally:
        document.close()
    assert page.blocks[0].attempts == len(reader.calls) == 6
    assert page.problem is not None and page.problem.startswith("it kept repeating")
    with pytest.raises(OcrProblem, match=r"\(page 1\)"):
        ScannedText({0: page})
    spoken = _spoken(path, ScannedText({0: page}, accept_problems=True))
    assert _words(after + " " + HATTER) == _words(spoken)[-len(_words(after + " " + HATTER)) :]
    assert "Dormouse" in spoken


def test_a_two_line_box_whose_refrain_loops_flags_its_page(tmp_path: Path) -> None:
    """The model loops on the first of two printed lines however it's read. Its half is one
    line, so it isn't cut through its letters into strips that read clean ("[Non-Text]" and
    the line): the page is named, nothing made up is spoken, and the second line is."""
    lines = [
        "Twinkle, twinkle, little bat! How I wonder what you're at!",
        "The Hatter was the first to break the silence that day.",
    ]
    path = build_pdf(tmp_path / "printed.pdf", [PageBuilder().paragraph(lines, indent=0).page])
    box = Region(Label.TEXT, 0.9, 54, 594 - 14 * len(lines) - 4, 378, 594)
    looped = lines[0] + " ha, ha," * 12
    reader = FakeReader([looped, looped, looped, lines[1], "[Non-Text]", lines[0]])
    document = pdfium.PdfDocument(path)
    try:
        page = read_page(document, 0, FakeDetector([[box]]), reader)
    finally:
        document.close()
    assert page.blocks[0].lines == 2
    assert page.blocks[0].attempts == len(reader.calls) == 4
    assert page.problem is not None and page.problem.startswith("it kept repeating")
    with pytest.raises(OcrProblem, match=r"\(page 1\)"):
        ScannedText({0: page})
    spoken = _spoken(path, ScannedText({0: page}, accept_problems=True))
    assert "Non-Text" not in spoken
    assert _words(lines[1]) == _words(spoken)[-len(_words(lines[1])) :]


def test_a_stopped_job_resumes_from_the_cache(tmp_path: Path) -> None:
    path = _three_scans(tmp_path)
    key = cache_key(path, ["model=abc"])
    folder = cache_folder(tmp_path / "data", key)
    progress: list[tuple[int, int]] = []
    stops = iter([False, True])
    first = ocr_pages(
        path,
        [0, 1, 2],
        detector=FakeDetector([[BODY]]),
        reader=FakeReader(["One dollar."]),
        cache=OcrCache(folder, key),
        progress=lambda done, total, _left: progress.append((done, total)),
        stop=lambda: next(stops),
    )
    assert list(first) == [0] and progress == [(1, 3)]

    reader = FakeReader(["Two dollars.", "Three dollars."])
    second = ocr_pages(
        path,
        [0, 1, 2],
        detector=FakeDetector([[BODY], [BODY]]),
        reader=reader,
        cache=OcrCache(folder, key),
    )
    assert [second[index].blocks[0].text for index in range(3)] == [
        "One dollar.",
        "Two dollars.",
        "Three dollars.",
    ]
    assert len(reader.calls) == 2  # page 1 came from the cache


def test_the_cache_is_emptied_when_the_settings_change(tmp_path: Path) -> None:
    page = ScannedPage(4, (_block("So Della did it."),), seconds=3.0)
    cache = OcrCache(tmp_path / "cache", "key one")
    cache.put(page)
    assert OcrCache(tmp_path / "cache", "key one").get(4) == page
    assert OcrCache(tmp_path / "cache", "key two").get(4) is None
    broken = OcrCache(tmp_path / "cache", "key two")
    (tmp_path / "cache" / "page-00005.json").write_text("{not json")
    assert broken.get(4) is None


def test_a_cached_page_with_latex_in_it_is_spoken_without_it(tmp_path: Path) -> None:
    """A page saved by a build that left MiniCPM-OCR's LaTeX in (an older one, or another
    change merged with the same pipeline version) is turned into plain text as it's loaded,
    and flagged (not read again) if some markup can't be turned into words."""
    cache = OcrCache(tmp_path / "cache", "key")
    reply = "under the wire at the Reverend's at 9.30\\(\\frac{1}{2}\\). She's up"
    _put_as_an_older_build(
        tmp_path / "cache", ScannedPage(4, (_block(reply), _block("So Della did it.")), seconds=3.0)
    )
    loaded = OcrCache(tmp_path / "cache", "key").get(4)
    assert loaded is not None
    assert [block.text for block in loaded.blocks] == [
        "under the wire at the Reverend's at 9.30½. She's up",
        "So Della did it.",
    ]
    assert loaded.seconds == 3.0
    # Markup that can't be turned into words: the rest is plain text, and the block flagged,
    # as a fresh read is (not read again, which could come back worse).
    _put_as_an_older_build(tmp_path / "cache", ScannedPage(5, (_block("by \\(\\Wobble\\) here"),)))
    flagged = cache.get(5)
    assert flagged is not None and [block.text for block in flagged.blocks] == ["by Wobble here"]
    assert (
        flagged.problem == "it wrote formula markup that couldn't be turned into words (\\Wobble)"
    )
    # A formula that never closes: what follows can't be told for math or prose. Flagged.
    unclosed = "We have \\(x + 1 and then it's the well-known case of O'Brien's men."
    _put_as_an_older_build(tmp_path / "cache", ScannedPage(6, (_block(unclosed),)))
    loaded = cache.get(6)
    assert loaded is not None and loaded.problem is not None and "(\\()" in loaded.problem
    assert loaded.blocks[0].text == unclosed.replace("\\(", "")
    # A problem the block had already is kept.
    looped = ScannedPage(7, (_block("by \\(\\Wobble\\) here", problem="it kept repeating"),))
    _put_as_an_older_build(tmp_path / "cache", looped)
    again = cache.get(7)
    assert again is not None and again.problem == "it kept repeating"


def _put_as_an_older_build(folder: Path, page: ScannedPage) -> None:
    """Save ``page`` as a build that didn't turn LaTeX into plain text did: unmarked."""
    (folder / f"page-{page.page + 1:05d}.json").write_text(
        json.dumps(page.to_json(), ensure_ascii=False), "utf-8"
    )


def test_a_page_this_build_cached_is_loaded_as_it_was_saved(tmp_path: Path) -> None:
    """Its text is plain already. A second pass could change it: the "$" pair an escaped
    "\\$x\\$" left would be read as math, and the dollars lost."""
    cache = OcrCache(tmp_path / "cache", "key")
    read = plain_text("it cost \\$x\\$ and \\$y\\$ then, \\frac\\){\\sqrt#")
    assert read.text == "it cost $x$ and $y$ then, \\frac{\\sqrt#" and not read.unresolved
    page = ScannedPage(4, (_block(read.text),), seconds=2.0)
    cache.put(page)
    assert OcrCache(tmp_path / "cache", "key").get(4) == page


def test_a_raised_number_ending_a_reply_is_spoken_as_the_number(tmp_path: Path) -> None:
    """The math ends the reply, so nothing follows it: the number, a word of its own, neither
    a power that would be spoken "axiom dot one" nor a marker that's taken out."""
    path = build_pdf(tmp_path / "scan.pdf", [_scan()])
    read = "John Stuart Mill asserted that every definition contains an axiom.\\(^{1}\\)"
    pages = {0: ScannedPage(0, (_block(plain_text(read).text, (54, 400, 378, 594)),))}
    for options in (None, CleanupOptions.keep_everything()):
        spoken = _spoken(path, ScannedText(pages), options)
        assert "Mill asserted that every definition contains an axiom. 1" in spoken
        assert "^" not in spoken and MARKER_START not in spoken


@pytest.mark.parametrize(
    ("read", "said"),
    [
        # A footnote marker the model raised with nothing to raise can't be told from a power:
        # it's the number, never removed and never run into the word before it.
        (
            "John Stuart Mill asserted\\(^{1}\\) that every definition contains an axiom.",
            "John Stuart Mill asserted 1 that every definition contains an axiom.",
        ),
        # The sixth and seventh reviews: these were said as powers ("lived in to the power of
        # one", "et al squared"), taken out as markers ("120 cm"), or lost digits ("diary
        # two"). Each is the number the model raised.
        (
            "The house he lived in\\(^{1}\\) is still there.",
            "The house he lived in 1 is still there.",
        ),
        (
            "John Stuart Mill asserted \\( ^{1} \\) that every definition contains an axiom.",
            "John Stuart Mill asserted 1 that every definition contains an axiom.",
        ),
        ("There were 300 men\\(^{1}\\) in the army.", "There were 300 men 1 in the army."),
        (
            "As Smith et al\\(^{2}\\) showed, a plate of 6 in\\(^{2}\\) holds 10\\(^{6}\\) grains.",
            "As Smith et al 2 showed, a plate of 6 in 2 holds 10 6 grains.",
        ),
        (
            "It is 120 cm\\(^{4}\\), as he wrote (in his diary)\\(^{12}\\) in 1859\\(^{1}\\).",
            "It is 120 cm 4, as he wrote (in his diary) 12 in 1859 1.",
        ),
    ],
)
def test_a_raised_number_the_model_wrote_alone_is_spoken_as_the_number(
    tmp_path: Path, read: str, said: str
) -> None:
    path = build_pdf(tmp_path / "scan.pdf", [_scan()])
    pages = {0: ScannedPage(0, (_block(plain_text(read).text, (54, 400, 378, 594)),))}
    for options in (None, CleanupOptions(footnotes="end"), CleanupOptions.keep_everything()):
        assert said in _spoken(path, ScannedText(pages), options)


def test_the_cache_key_names_the_pdf_the_pipeline_and_the_settings(tmp_path: Path) -> None:
    path = _three_scans(tmp_path)
    key = cache_key(path, ["model=abc", "scale=2.0"])
    lines = key.splitlines()
    assert lines[0].startswith("pdf=") and len(lines[0]) == 4 + 64
    assert lines[1:] == [f"pipeline={PIPELINE_VERSION}", "model=abc", "scale=2.0"]
    assert cache_key(path, ["model=xyz"]) != cache_key(path, ["model=abc"])
    folder = cache_folder(tmp_path, key)
    assert folder.parent == tmp_path / "cache" and folder.name.startswith("ocr-")


def test_a_page_survives_a_trip_through_json() -> None:
    page = ScannedPage(
        7,
        (
            _block("THE GIFT", band=Band.TOP, lines=1),
            _block("Della. " * 3, label=Label.FOOTNOTE, role=Role.FOOTNOTE, problem="a loop"),
        ),
        left=(("picture", 0.93),),
        seconds=12.5,
        layout_failed="the layout model failed: x",
        missed="the layout model left a printed line out of its boxes, so it wasn't read",
    )
    assert ScannedPage.from_json(json.loads(json.dumps(page.to_json()))) == page
    assert page.problem == "a loop"  # a block's problem first, then the lines left out
    assert replace(page, blocks=page.blocks[:1]).problem == page.missed
    with pytest.raises(ValueError, match="not a scanned page"):
        ScannedPage.from_json({"page": 1})


# --- Time --------------------------------------------------------------------------------------


def test_the_time_left_comes_from_the_table_then_from_this_machine() -> None:
    timer = TimeLeft(per_page=100.0)
    assert timer.seconds(10) == 1000.0
    timer.add(ScannedPage(0, (), seconds=1.0))  # nothing to read: doesn't count
    timer.add(ScannedPage(1, (_block("x"),), seconds=40.0))
    assert len(timer.read) == 1 < LIVE_AFTER and timer.seconds(10) == 1000.0
    timer.add(ScannedPage(2, (_block("x"),), seconds=60.0))
    assert timer.seconds(10) == 500.0


def test_the_estimate_scales_with_threads() -> None:
    assert seconds_per_page(gpu=True) == SECONDS_PER_PAGE_GPU
    assert seconds_per_page(threads=4) == SECONDS_PER_PAGE_CPU[4]
    six = seconds_per_page(threads=6)
    assert SECONDS_PER_PAGE_CPU[4] * (4 / 6) == pytest.approx(six, rel=0.25)
    assert six < SECONDS_PER_PAGE_CPU[4]
    assert seconds_per_page(threads=1) > SECONDS_PER_PAGE_CPU[min(SECONDS_PER_PAGE_CPU)]
    assert estimate_seconds(300, threads=4) == 300 * SECONDS_PER_PAGE_CPU[4]


# --- Handing the pages to the PDF reader -----------------------------------------------------


def test_a_flagged_page_is_refused_unless_problems_are_accepted() -> None:
    pages = {2: ScannedPage(2, (_block("Della. Della.", problem="it kept repeating"),))}
    with pytest.raises(OcrProblem, match=r"\(page 3\)") as caught:
        ScannedText(pages)
    assert caught.value.pages == (2,)
    assert 2 in ScannedText(pages, accept_problems=True)


def test_lines_become_paragraphs_that_cleanup_can_join() -> None:
    page = ScannedPage(
        3,
        (
            _block(
                "One dollar and eighty-seven cents. And sixty cents of it was in pen-\nnies.\n"
                "Three times Della counted it.\u00b9"
            ),
            _block(
                "1 A note on pennies.\nand more of the note.",
                (54, 60, 378, 80),
                label=Label.FOOTNOTE,
                role=Role.FOOTNOTE,
                column=2,
            ),
        ),
    )
    blocks = page_blocks(page, PAGE_HEIGHT)
    assert [[line.text for line in block.lines] for block in blocks] == [
        ["One dollar and eighty-seven cents. And sixty cents of it was in pen-", "nies."],
        ["Three times Della counted it.\u00b9"],
        ["1 A note on pennies."],
        ["and more of the note."],
    ]
    assert [block.continues for block in blocks] == [True, True, False, True]
    assert [block.role for block in blocks[2:]] == [Role.FOOTNOTE, Role.FOOTNOTE]
    assert {block.page for block in blocks} == {3}
    baselines = [line.baseline for block in blocks[:2] for line in block.lines]
    assert baselines == sorted(baselines, reverse=True)
    assert min(baselines) >= 80 and max(baselines) <= 594


# --- Boxes the layout model called footnotes -------------------------------------------------

_TOBIN = (
    "We went into the enchanted chicken coop, which was fixed mysterious with red cloth.\n"
    '"Man," says this Madame Zozo, "the line of your fate shows--"'
)
_TOBIN_FOOT = '"\'Tis not me foot at all," says Tobin, interrupt-'
_TOBIN_NEXT = 'ing. "Sure, \'tis no beauty, but ye hold the palm of me hand."'


def _foot_page(index: int, text: str, foot: str) -> ScannedPage:
    """A scanned page of text whose last line the layout model boxed as a footnote."""
    return ScannedPage(index, (
        _block(text, (54, 100, 378, 594), lines=24, line_height=8.0),
        _block(foot, (54, 70, 378, 84), label=Label.FOOTNOTE, role=Role.FOOTNOTE, column=2,
               lines=1, line_height=8.0),
    ))  # fmt: skip


def test_a_footnote_without_a_label_is_a_paragraph_s_opening_line(tmp_path: Path) -> None:
    """On a scan the layout model calls the first line of a new paragraph at the foot of a page
    a footnote. Without a note's label it's the text's: read as body text, so the word
    hyphenated over the page is joined again and nothing is left out. (Found on a 1906 scan of
    The Four Million: 6 lines, 49 words, were dropped, and "ing." was spoken on its own.)"""
    pages = {
        0: _foot_page(0, _TOBIN, _TOBIN_FOOT),
        1: ScannedPage(1, (_block(_TOBIN_NEXT, (54, 300, 378, 594), line_height=8.0),)),
    }
    foot = page_blocks(pages[0], PAGE_HEIGHT, Furniture.of(pages.values()))[-1]
    # A paragraph of its own: it starts with a capital (a quotation mark here), so it doesn't
    # run on to the text over it, but the next page's "ing." runs on to it.
    assert (foot.role, foot.band, foot.continues) == (Role.BODY, None, False)
    assert [line.text for line in foot.lines] == [_TOBIN_FOOT]
    path = build_pdf(tmp_path / "tobin.pdf", [_scan(), _scan()])
    for options in (None, CleanupOptions(footnotes="end"), CleanupOptions.keep_everything()):
        spoken = _spoken(path, ScannedText(pages), options)
        assert "says Tobin, interrupting. \"Sure, 'tis no beauty" in spoken
        assert _words(spoken) == _words(f"{_TOBIN}\n{_TOBIN_FOOT}\n{_TOBIN_NEXT}")
        assert "\ning." not in spoken and not spoken.startswith("ing.")


@pytest.mark.parametrize(
    ("note", "marker"),
    [
        ("1 A note on the palmist.", "\u00b9"),
        ("12. A note on the palmist.", "\\(^{12}\\)"),  # raised in LaTeX, as MiniCPM writes it
        ("* A note on the palmist.", "*"),
        ("\u2020 A note on the palmist.", "\u2020"),
        ("\u00b9 A note on the palmist.", "\u00b9"),
        ("[2] A note on the palmist.", "\u00b2"),
        ("(3) A note on the palmist.", "\\( ^{3} \\)"),
        ("\\(^{1}\\) A note on the palmist.", "\\(^{1}\\)"),
        ("^{a} A note on the palmist.", "\\(^{a}\\)"),
        ("\\( ^{\\dagger} \\) A note on the palmist.", "\\(^{\\dagger}\\)"),
        ("\u2217 A note on the palmist.", "\u2217"),  # a text layer's star
        # In marker brackets, as the OCR LaTeX reader (#160) writes MiniCPM's "\(^{1}\)"
        # after a word, with the note's own "\(^{1}\)" made "1", run into its first word.
        ("1A note on the palmist.", f"{MARKER_START}1{MARKER_END}"),
        ("1 A note on the palmist.", f"{MARKER_START}1{MARKER_END}"),
        ("12 A note on the palmist.", f" {MARKER_START} 12 {MARKER_END}"),
        ("* A note on the palmist.", f"{MARKER_START}*{MARKER_END}"),
        ("\u2020 A note on the palmist.", f"{MARKER_START}\u2020{MARKER_END}"),
    ],
)
def test_a_footnote_with_a_label_and_its_marker_is_still_a_footnote(
    tmp_path: Path, note: str, marker: str
) -> None:
    """A box the layout model called a footnote that starts with a note's label, with a
    marker for that label in the page's text, is a note: left out by default, kept on
    request. Its next paragraph, without a label, carries it on."""
    page = _foot_page(
        0, _TOBIN.replace("Zozo,", f"Zozo,{marker}"), f"{note}\n\nAnd the rest of the note."
    )
    blocks = page_blocks(page, PAGE_HEIGHT)
    assert [block.role for block in blocks[-2:]] == [Role.FOOTNOTE, Role.FOOTNOTE]
    assert [block.continues for block in blocks[-2:]] == [False, True]
    path = build_pdf(tmp_path / "noted.pdf", [_scan()])
    scanned = ScannedText({0: page})
    assert "palmist" not in _spoken(path, scanned)  # cleanup leaves notes out by default
    assert "palmist" in _spoken(path, scanned, CleanupOptions(footnotes="keep"))


@pytest.mark.parametrize(
    ("note", "marker", "read"),
    [
        # Its marker is in the text: the label is put in marker brackets, and cleanup cuts it.
        ("1A note on the palmist.", "\u00b9", "A note on the palmist."),
        ("3Com made the palmist's sign.", "\u00b3", "Com made the palmist's sign."),
        # A run-in number with no marker for it stays the text's, every digit read.
        ("3Com made the palmist's sign.", "", "3Com made the palmist's sign."),
    ],
)
def test_a_note_label_run_into_its_word_is_cut_only_with_its_marker(
    tmp_path: Path, note: str, marker: str, read: str
) -> None:
    """A note's label run into its first word ("1A note…", as a text layer writes a raised
    one) is the note's label only where its marker is in the page's text. The scanned reader
    puts it in marker brackets there, so cleanup cuts it and reads the rest at the chapter's
    end. Cleanup never cuts an unmarked number run into a word: "3Com" may be the text's."""
    page = _foot_page(0, _TOBIN.replace("Zozo,", f"Zozo,{marker}"), note)
    blocks = page_blocks(page, PAGE_HEIGHT)
    if marker:
        assert blocks[-1].role is Role.FOOTNOTE
        assert blocks[-1].lines[0].text == f"{MARKER_START}{note[0]}{MARKER_END}{note[1:]}"
    path = build_pdf(tmp_path / "noted.pdf", [_scan()])
    spoken = _spoken(path, ScannedText({0: page}), CleanupOptions(footnotes="end"))
    assert spoken.split("\n")[-1] == read
    assert set(_words(read)) <= set(_words(spoken))  # every word of the note is read


@pytest.mark.parametrize(
    "line",
    [
        "12 o'clock struck as he came in, and the lamps were lit.",  # a number, no marker
        "3 men came to the door and knocked, and nobody answered.",
        "3Men came to the door and knocked, and nobody answered.",  # run in, no marker
        "3. The third rule is that nobody may cross the river at night.",  # a numbered paragraph
        "(2) Each of them must carry a lamp, and a stick.",
        "\u00a7 72.214 is amended to add the new cask, as set out below.",  # a section's sign
        "* The term used in this rule is defined below.",  # a star, no marker
        "**'Tis not me foot at all,\" says Tobin.",  # an opening quote read as "**"
        "*\u201cMan,\u201d says this Madame Zozo.",
        "\\(^{1}\\) The army was raised in the spring.",  # raised, its marker missed
    ],
)
def test_a_line_that_only_looks_labelled_is_the_text_s(tmp_path: Path, line: str) -> None:
    """A foot line that starts with what looks like a note's label, with no marker for it in
    the page's text, isn't left out as a note: a paragraph may start with a number or a
    section's sign, and OCR may read an opening quote as stars. A note whose marker OCR
    missed is spoken, a doubtful line read rather than a line of the text lost."""
    page = _foot_page(0, _TOBIN, line)
    assert page_blocks(page, PAGE_HEIGHT)[-1].role is Role.BODY
    path = build_pdf(tmp_path / "looks.pdf", [_scan()])
    assert _words(_spoken(path, ScannedText({0: page}))) == _words(f"{_TOBIN}\n{line}")


def _noted_page(
    index: int, *boxes: tuple[str, Role, Label], note_height: float = 8.0
) -> ScannedPage:
    """A scanned page of boxes from top to bottom: the first is the text, the rest notes (their
    lines ``note_height`` tall, the text's 8.5)."""
    top, built = 594.0, []
    for text, role, label in boxes:
        height = 200.0 if role is Role.BODY else 14.0
        lines = 8.5 if role is Role.BODY else note_height
        built.append(_block(text, (54, top - height, 378, top), label=label, role=role,
                            column=1 if role is Role.BODY else 2, line_height=lines))  # fmt: skip
        top -= height + 6
    return ScannedPage(index, tuple(built))


_NOTE = (Role.FOOTNOTE, Label.FOOTNOTE)
_TEXT = (Role.BODY, Label.TEXT)


def test_a_box_under_a_note_is_its_next_paragraph(tmp_path: Path) -> None:
    """Without a label, a box set right under a note and read after it is that note's next
    paragraph: left out with it by default, read with it at the chapter's end."""
    page = _noted_page(0, ("The method was known to the Arabs.* It spread west.", *_TEXT),
                       ("*These simple formulae are due to Euler.", *_NOTE),
                       ("It is well to note that neither is periodic.", *_NOTE),
                       note_height=7.0)  # fmt: skip
    built = page_blocks(page, PAGE_HEIGHT)
    assert [(block.role, block.continues) for block in built[1:]] == [
        (Role.FOOTNOTE, False), (Role.FOOTNOTE, True)
    ]  # fmt: skip
    path = build_pdf(tmp_path / "under.pdf", [_scan()])
    spoken = _spoken(path, ScannedText({0: page}))
    assert "Euler" not in spoken and "periodic" not in spoken and "spread west" in spoken
    at_end = _spoken(path, ScannedText({0: page}), CleanupOptions(footnotes="end"))
    assert at_end.index("spread west") < at_end.index("Euler") < at_end.index("periodic")


def test_a_box_beside_a_note_or_far_under_it_is_the_text_s(tmp_path: Path) -> None:
    """A box without a label read after a note but set beside it (the next column of a page
    of two columns), or more than a line under it, isn't that note's: it's read. (The
    Federal Register stand-in has a section's heading in the next column after a note.)"""
    text = "The rule covers the casks.\u00b9 It takes effect in June."
    note = _block("\u00b9 The term is defined below.", (54, 120, 210, 134), label=Label.FOOTNOTE,
                  role=Role.FOOTNOTE, column=2, line_height=6.0)  # fmt: skip
    for box in [(229, 105, 378, 134), (54, 60, 210, 90)]:  # beside it; 30 points under it
        heading = _block("D. Review Under the Paperwork Reduction Act of 1995", box,
                         label=Label.FOOTNOTE, role=Role.FOOTNOTE, column=3,
                         line_height=6.0)  # fmt: skip
        page = ScannedPage(0, (_block(text, (54, 200, 378, 594)), note, heading))
        assert [block.role for block in page_blocks(page, PAGE_HEIGHT)] == [
            Role.BODY, Role.FOOTNOTE, Role.BODY
        ], box  # fmt: skip
        path = build_pdf(tmp_path / "beside.pdf", [_scan()])
        spoken = _spoken(path, ScannedText({0: page}))
        assert "Paperwork Reduction Act of 1995" in spoken and "defined" not in spoken


def test_the_rest_of_a_note_from_the_page_before_is_read_where_it_was_printed(
    tmp_path: Path,
) -> None:
    """A note that runs on to the next page has no label there, and nothing on the page tells
    it from a line of the text, so it's read as text where it was printed: inside the
    sentence that runs over the page, out of place, with every word spoken. The note's
    first part, with its label, is left out by default."""
    rest = "the historians of the time as forty thousand men, though some say fewer."
    pages = {
        0: _noted_page(0, ("The emperor rode out at dawn.\nHis army\u00b9 followed him to the "
                           "river and waited there for the", *_TEXT),
                       ("1 The army was raised in the spring of that year, and its numbers "
                        "are given by", *_NOTE)),
        1: _noted_page(1, ("boats, which never came. The general was a careful man, and he "
                           "would not cross the", *_TEXT), (rest, *_NOTE)),
        2: _noted_page(2, ("river. So the army stood on the bank all day.", *_TEXT)),
    }  # fmt: skip
    path = build_pdf(tmp_path / "noted.pdf", [_scan() for _ in range(3)])
    text = (
        "The emperor rode out at dawn. His army\u00b9 followed him to the river and waited there "
        "for the boats, which never came. The general was a careful man, and he would not cross "
        f"the {rest} river. So the army stood on the bank all day."
    )
    note = "1 The army was raised in the spring of that year, and its numbers are given by"
    assert _words(_spoken(path, ScannedText(pages))) == _words(text)
    kept = _spoken(path, ScannedText(pages), CleanupOptions.keep_everything())
    first, last = text.split(" boats, ")
    assert _words(kept) == _words(f"{first} {note} boats, {last}")  # as printed


def test_the_rest_of_a_note_that_starts_with_a_capital_is_spoken(tmp_path: Path) -> None:
    """A foot box without a label at the top of a page's notes is read, however small it
    measures: one line's ink measures under 0.9 of the text for a paragraph's opening ("Then
    the general turned back…") as for a note's rest ("Fermat's works (Paris, 1891).—Trans."
    on a scan of Lagrange's lectures). A note's rest is read out of place; a paragraph's
    opening is never lost."""
    for foot in [
        "Then the general turned back to the town and slept.",
        "Fermat's works (Paris, Gauthier-Villars et Fils, 1891).\u2014Trans.",
    ]:
        for height in (8.0, 7.4, 7.0, 6.0):
            pages = {
                0: _noted_page(0, ("The emperor rode out at dawn.\nHis army\u00b9 followed him "
                                   "to the river.", *_TEXT),
                               ("1 Gibbon, vol. ii, p. 34", *_NOTE)),
                1: _noted_page(1, ("He waited there all day for the boats, and none came.",
                                   *_TEXT), (foot, *_NOTE), note_height=height),
                2: _noted_page(2, ("In the morning the boats were there.", *_TEXT)),
            }  # fmt: skip
            built = page_blocks(pages[1], PAGE_HEIGHT, Furniture.of(pages.values()))
            assert [block.role for block in built] == [Role.BODY, Role.BODY], (foot, height)
            path = build_pdf(tmp_path / "rest.pdf", [_scan() for _ in range(3)])
            spoken = _spoken(path, ScannedText(pages))
            assert _words(spoken) == _words(
                "The emperor rode out at dawn. His army\u00b9 followed him to the river. He waited "
                f"there all day for the boats, and none came. {foot} In the morning the boats "
                "were there."
            )


# Lines at a page's foot that the layout model called footnotes, with no note's marker in the
# page's text, between the text above and the next page (review of the fifth and sixth fixes,
# where a line like these was moved past the next page's first sentence, giving a speech's
# tag to the wrong speaker): (the text above, the foot line, the next page, what's read).
_FOOT_LINES = {
    "a speech after one broken off": (
        "Tobin looked at the palm. \u201cMan,\u201d says this Madame Zozo, \u201cthe line of your "
        "fate shows\u2014\u2014\u201d",
        "\u201cHold your tongue, woman!\u201d",
        "roared Tobin, and he took his hand away. Then we went out to the street.",
        ["Tobin looked at the palm. \u201cMan,\u201d says this Madame Zozo, \u201cthe line of "
         "your fate shows\u2014\u2014\u201d",
         "\u201cHold your tongue, woman!\u201d roared Tobin, and he took his hand away. Then we "
         "went out to the street."],
    ),
    "an exclamation": (
        "It was late. \u201cMan,\u201d says this Madame Zozo, \u201cthe line of your fate "
        "shows\u2014\u2014\u201d",
        "\u201c\u2019Tis not me foot at all!\u201d",
        "says Tobin, angry. \u201cSure, \u2019tis no beauty.\u201d Then he left.",
        ["It was late. \u201cMan,\u201d says this Madame Zozo, \u201cthe line of your fate "
         "shows\u2014\u2014\u201d",
         "\u201c\u2019Tis not me foot at all!\u201d says Tobin, angry. \u201cSure, \u2019tis no "
         "beauty.\u201d Then he left."],
    ),
    "a question": (
        "She looked up at him and began, \u201cI only wanted to say\u2014\u201d",
        "\u201cWho asked you?\u201d",
        "he said, and turned away. Nobody spoke after that.",
        ["She looked up at him and began, \u201cI only wanted to say\u2014\u201d",
         "\u201cWho asked you?\u201d he said, and turned away. Nobody spoke after that."],
    ),
    "a question in a sentence": (
        "And so the matter rested, and nobody spoke of it again; but then",
        "\u201cWhere is the money?\u201d",
        "asked Delia, looking at Jim. He did not answer her.",
        ["And so the matter rested, and nobody spoke of it again; but then",
         "\u201cWhere is the money?\u201d asked Delia, looking at Jim. He did not answer her."],
    ),
    "a speech that runs on": (
        "The old man stood at the door and called out, \u201cIs it you, my",
        "boy? Come in!\u201d",
        "cried he, and opened the door wide. The boy came in.",
        ["The old man stood at the door and called out, \u201cIs it you, my boy? Come "
         "in!\u201d cried he, and opened the door wide. The boy came in."],
    ),
    "verse": (
        "He sang the old song as he went down the hill,\nAnd the wind took the words of it",
        "Over the fields and away to the sea.",
        "and nobody heard him but the boy by the gate. He was always alone.",
        ["He sang the old song as he went down the hill, And the wind took the words of it",
         "Over the fields and away to the sea. and nobody heard him but the boy by the gate. "
         "He was always alone."],
    ),
    "an ellipsis": (
        "She looked at the comb for a long time, and then she said that she would",
        "wait a little longer\u2026",
        "and so she waited by the window until he came home. Jim was never late.",
        ["She looked at the comb for a long time, and then she said that she would wait a "
         "little longer\u2026 and so she waited by the window until he came home. Jim was "
         "never late."],
    ),
    "a word hyphenated over the line": (
        "It was a wild night, and the old keeper climbed slowly up the light-",
        "house stair. \u201cWho is there?\u201d",
        "he called into the dark. Nobody answered him, and he went on up.",
        ["It was a wild night, and the old keeper climbed slowly up the lighthouse stair. "
         "\u201cWho is there?\u201d he called into the dark. Nobody answered him, and he went "
         "on up."],
    ),
    # A real note with no label, the rest of one (on a scan of Lagrange's lectures), and a
    # note whose marker OCR missed: read where they were printed, inside the sentence.
    "a note's rest": (
        "He would not cross the",
        "Fermat's works (Paris, Gauthier-Villars et Fils, 1891).\u2014Trans.",
        "river. So the army stood on the bank all day.",
        ["He would not cross the",
         "Fermat's works (Paris, Gauthier-Villars et Fils, 1891).\u2014Trans. river. So the "
         "army stood on the bank all day."],
    ),
    "a note whose marker was missed": (
        "He would not cross the",
        "1 The army was raised in the spring of that year.",
        "river. So the army stood on the bank all day.",
        ["He would not cross the",
         "1 The army was raised in the spring of that year. river. So the army stood on the "
         "bank all day."],
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", list(_FOOT_LINES))
def test_a_foot_line_that_isn_t_a_note_is_read_where_it_was_printed(
    tmp_path: Path, case: str
) -> None:
    """A foot box that isn't a note is never moved: it's read where it was printed, as a line
    of the text, in every footnote mode. Text-only tests can't tell a paragraph's opening
    line from a note whose marker OCR missed: a speech can end in "!" or "?" with its tag in
    lowercase on the next page. Moved, a line of the text was spoken in the wrong place;
    read in place, a note is at worst out of place. Every word is spoken, in order."""
    above, foot, below, read = _FOOT_LINES[case]
    pages = {0: _noted_page(0, (above, *_TEXT), (foot, *_NOTE)), 1: _noted_page(1, (below, *_TEXT))}
    assert page_blocks(pages[0], PAGE_HEIGHT)[-1].role is Role.BODY
    path = build_pdf(tmp_path / "foot.pdf", [_scan(), _scan()])
    for options in (None, CleanupOptions(footnotes="end"), CleanupOptions.keep_everything()):
        book = clean(read_pdf(path, scanned=ScannedText(pages)), options).book
        assert [p for c in book.chapters for p in c.paragraphs] == read, options


def _letters(text: str) -> str:
    """The letters and digits of ``text``, in order: what's spoken, whatever joins a word."""
    return "".join(character for character in text if character.isalnum())


@pytest.mark.parametrize(
    ("above", "foot", "below"),
    [
        ("He would not cross with-", "1 See Gibbon, Decline and Fall, vol. ii, p. 45",
         "out them. So the army stood on the bank all day."),
        ("He would not cross with-", "The army was raised in the spring of that year.",
         "out them, and the army stood on the bank all day."),
        ("He was a man of extraordi-", "see Gibbon, vol. ii, p. 45.", "nary courage. He won."),
    ],
)  # fmt: skip
def test_a_note_the_page_doesn_t_mark_is_read_where_it_was_printed_even_in_a_word(
    tmp_path: Path, above: str, foot: str, below: str
) -> None:
    """A note OCR couldn't prove (its marker missed, or no label) under a word hyphenated over
    the page is read where it was printed, inside that word ("with- / 1 See Gibbon… / out
    them"), so the word is spoken in two parts around it. Nothing is lost or moved: every
    letter is spoken, in the printed order. Moving the box would take a guess that can move a
    line of the text instead (the earlier fixes did, on a speech's tag), and in 76 real OCR
    runs no box that isn't a note sat under such a word."""
    pages = {0: _noted_page(0, (above, *_TEXT), (foot, *_NOTE)), 1: _noted_page(1, (below, *_TEXT))}
    path = build_pdf(tmp_path / "word.pdf", [_scan(), _scan()])
    for options in (None, CleanupOptions(footnotes="end"), CleanupOptions.keep_everything()):
        spoken = _spoken(path, ScannedText(pages), options)
        assert _letters(spoken) == _letters(f"{above}{foot}{below}"), options


@pytest.mark.parametrize(
    ("above", "foot", "below", "read"),
    [
        # A capital after a hyphen: a compound's second part (review of the fourth fix:
        # "Angloruled England… Saxon kings", "Mrs. Smithhaste.").
        ("In those days the Anglo-", "Saxon kings ruled the land, and their",
         "laws were written in English. Nobody came.",
         "In those days the Anglo-Saxon kings ruled the land, and their laws were written in "
         "English. Nobody came."),
        ("The letter was from Mrs. Smith-", "Jones, who had written it in",
         "haste. She was gone by morning.",
         "The letter was from Mrs. Smith-Jones, who had written it in haste. She was gone by "
         "morning."),
        # Even if it ends a sentence and the next page starts in lowercase (review of the
        # fifth fix: "Angloruled England from the south. Saxon kings and their thanes long.").
        ("In those days the Anglo-", "Saxon kings and their thanes long.",
         "ruled England from the south. So the army stood on the bank.",
         "In those days the Anglo-Saxon kings and their thanes long. ruled England from the "
         "south. So the army stood on the bank."),
        # In lowercase, ending the word.
        ("Nothing is done without care. He would not cross with-", "out the boats, and he",
         "waited for them all day. So the army stood on the bank.",
         "Nothing is done without care. He would not cross without the boats, and he waited "
         "for them all day. So the army stood on the bank."),
    ],
)  # fmt: skip
def test_a_foot_box_carries_on_a_word_hyphenated_over_the_line_above_it(
    tmp_path: Path, above: str, foot: str, below: str, read: str
) -> None:
    """A foot box read as text carries on the word hyphenated over the line above it, with a
    capital too ("Anglo-" / "Saxon kings"), and the word is joined again."""
    pages = {
        0: _noted_page(0, (above, *_TEXT), (foot, *_NOTE)),
        1: _noted_page(1, (below, *_TEXT)),
    }
    path = build_pdf(tmp_path / "stays.pdf", [_scan(), _scan()])
    for options in (None, CleanupOptions(footnotes="end"), CleanupOptions.keep_everything()):
        book = clean(read_pdf(path, scanned=ScannedText(pages)), options).book
        assert [p for c in book.chapters for p in c.paragraphs] == [read]


@pytest.mark.parametrize(
    ("text", "note"),
    [
        ("the Act (\u2018\u2018EPCA\u2019\u2019),\u00b9 as amended.", "1 Public Law 94\u2013163."),
        ("the Act\u2217 as amended.", "\u2217 Public Law 94\u2013163."),  # a text layer's star
        ("the Act (1515).* as amended.", "*Public Law 94\u2013163."),
        ("the Act (1515).\u00b9 as amended.", "1 Public Law 94\u2013163."),
        ("the Act as it was.\u00b9 It was amended.", "1 Public Law 94\u2013163."),
        ("the Act \\(st^{\\ddagger}\\) as amended.", "\u2021 Public Law 94\u2013163."),
        ("the Act, as Mill asserted^1 that it was.", "1 Public Law 94\u2013163."),
        (
            f"the Act (\u2018\u2018EPCA\u2019\u2019),{MARKER_START}1{MARKER_END} as amended.",
            "1Public Law 94\u2013163.",
        ),
    ],
)
def test_a_marker_after_quotes_and_a_text_layer_s_star_make_a_note(text: str, note: str) -> None:
    """A note's marker after a closing quote and a bracket ("EPCA''),¹"), a stop after a
    number or a short word ("(1515).*", "(1515).¹", "was.¹"), the star a text layer writes as
    U+2217, a symbol MiniCPM names in LaTeX ("\\ddagger"), one raised after a word without a
    LaTeX group ("asserted^1", as MiniCPM wrote it on Science and Hypothesis), and one in
    marker brackets are found: the box stays a note."""
    page = _noted_page(0, (f"It was done under {text}", *_TEXT), (note, *_NOTE))
    assert page_blocks(page, PAGE_HEIGHT)[-1].role is Role.FOOTNOTE


# A line of the text at a page's foot that the layout model called a footnote, starting with
# what looks like a note's label, on a page whose text has something only like its marker
# (review of the sixth fix): (the page's text, the foot line).
_NOT_MARKERS = {
    "a misread letter": ("It was late and the wi1l of the house was read aloud to them.",
                         "1 was not there,\u201d says Tobin, \u201cand I never will be."),
    "a chemical's number": ("He mixed the water, H2O, with the salt and stirred it.",
                            "2 men came to the door and knocked, and nobody answered."),
    "a unit's power": ("The room was 12 m\u00b2 and very cold.",
                       "2 men came to the door and knocked, and nobody answered."),
    "a formula's number": ("Then x2 + c1x = 4, and so x is two.",
                           "2. Prove that the root is two, and then that it is one."),
    "a bracket's power": ("Then (a + b)\u00b2 is four, and so a is two.",
                          "2. Prove that the root is two, and then that it is one."),
    "a number run on to a word": ("It was done under the Act as amended.1It was done.",
                                  "1 man came to the door and knocked, and nobody answered."),
    "a name left out": ("The letter was signed by Lady *** of the old house.",
                        "* * * The next morning broke grey and cold over the town."),
    "a break of three stars": ("The letter was signed by Lady Jane, the third* of them.",
                               "*** The next morning broke grey and cold over the town."),
}  # fmt: skip


@pytest.mark.parametrize("case", list(_NOT_MARKERS))
def test_a_number_or_a_star_that_isn_t_written_as_a_marker_proves_no_note(
    tmp_path: Path, case: str
) -> None:
    """A box proved a note is left out by default, so only a marker written as one proves
    it: a number raised after a word or a stop, or in marker brackets, or a note's symbol
    right after a word. A number on the line ("wi1l", "H2O", "x2", "amended.1It"), one
    raised after a letter or a bracket ("m²", "(a + b)²") or a star after a space ("Lady
    ***") may be anything, and a break of stars ("* * *", "***") is no label: the line is
    read, in every footnote mode."""
    text, foot = _NOT_MARKERS[case]
    pages = {0: _noted_page(0, (text, *_TEXT), (foot, *_NOTE))}
    assert page_blocks(pages[0], PAGE_HEIGHT)[-1].role is Role.BODY
    path = build_pdf(tmp_path / "not-marker.pdf", [_scan()])
    for options in (None, CleanupOptions(footnotes="end"), CleanupOptions.keep_everything()):
        spoken = _spoken(path, ScannedText(pages), options)
        assert _words(foot) == _words(spoken)[-len(_words(foot)) :], options


def test_a_marker_in_marker_brackets_keeps_a_note_out_of_a_word_split_over_the_page(
    tmp_path: Path,
) -> None:
    """The OCR LaTeX reader (#160) writes MiniCPM's "asserted\\(^{1}\\)" in marker brackets,
    as Tomecast's readers mark a note's marker. That proves the note under the page's last
    word, hyphenated over the page: it's left out by default and read at the chapter's end
    on request, and the word is joined whole. (On Science and Hypothesis, page 16, with the
    marker missed, "re-" / "1 Logic, c. viii.…" / "flections" was spoken "re-one Logic…
    flections".) The marker itself is then spoken as the number it is ("asserted 1 that"):
    nothing tells it from a power the model raised with nothing to raise."""
    above = (
        f"John Stuart Mill asserted{MARKER_START}1{MARKER_END} that every definition "
        "contains an axiom. Other definitions may give rise to no less important re-"
    )
    note = "1 Logic, c. viii., cf. Definitions, \u00a75\u20136.\u2014[TR.]"
    below = "flections, such as, for example, that of the equality of two figures."
    pages = {0: _noted_page(0, (above, *_TEXT), (note, *_NOTE)),
             1: _noted_page(1, (below, *_TEXT))}  # fmt: skip
    assert page_blocks(pages[0], PAGE_HEIGHT)[-1].role is Role.FOOTNOTE
    path = build_pdf(tmp_path / "bracketed.pdf", [_scan(), _scan()])
    text = (
        "John Stuart Mill asserted 1 that every definition contains an axiom. Other definitions "
        "may give rise to no less important reflections, such as, for example, that of the "
        "equality of two figures."
    )
    book = clean(read_pdf(path, scanned=ScannedText(pages))).book
    assert [p for c in book.chapters for p in c.paragraphs] == [text]
    book = clean(read_pdf(path, scanned=ScannedText(pages)), CleanupOptions(footnotes="end")).book
    paragraphs = [p for c in book.chapters for p in c.paragraphs]
    assert paragraphs[0] == text  # the note read after it, without its label
    assert _words(paragraphs[1]) == _words(note.removeprefix("1 "))


_LOGIC = "Logic, c. viii., cf. Definitions."


@pytest.mark.parametrize(
    ("marker", "note", "at_the_end"),
    [
        ("\\(^{1}\\)", f"\\(^{{1}}\\) {_LOGIC}", _LOGIC),
        ("\\( ^{1} \\)", f"\\(^{{1}}\\){_LOGIC}", _LOGIC),
        ("\\(^{a}\\)", f"\\( ^{{a}} \\) {_LOGIC}", f"a {_LOGIC}"),
        ("\\(^{\\dagger}\\)", "\\( ^{\\dagger} \\) See Appendix, p. 136.", "See Appendix, p. 136."),
        ("\\(^{1}\\)", "\\(^{1}\\)\u201cLogic,\u201d c. viii.", "\u201cLogic,\u201d c. viii."),
    ],
)
def test_a_note_the_model_raised_is_found_as_in_its_reply_and_its_marker_is_spoken(
    tmp_path: Path, marker: str, note: str, at_the_end: str
) -> None:
    """A formula of nothing but a raised label, as plain_text leaves it (in marker brackets),
    proves the note as the reply's own markup did, for a letter or a mark too, and so does
    the note's raised label. The note is left out by default; the marker is then spoken as
    the number or the mark it is. With notes at the chapter's end, the note is read there
    and its label taken off, as cleanup takes off any note's (a letter is no label to it).
    A label written right before a quote ("1\u201cLogic") is a proven note's run-in label,
    which the reader puts in marker brackets for cleanup."""
    text = f"John Stuart Mill asserted{marker} that every definition contains an axiom."
    for read in (lambda reply: reply, lambda reply: plain_text(reply).text):
        page = _noted_page(0, (read(text), *_TEXT), (read(note), *_NOTE))
        assert page_blocks(page, PAGE_HEIGHT)[-1].role is Role.FOOTNOTE
    path = build_pdf(tmp_path / "noted.pdf", [_scan()])
    raised = raised_as_text(plain_text(marker).text)
    said = f"John Stuart Mill asserted{' ' if raised[0].isalnum() else ''}{raised} that every"
    for options in (None, CleanupOptions.keep_everything()):
        spoken = _spoken(path, ScannedText({0: page}), options)
        assert said in spoken and MARKER_START not in spoken
        assert ("Logic" in spoken or "Appendix" in spoken) == (options is not None)
    spoken = _spoken(path, ScannedText({0: page}), CleanupOptions(footnotes="end"))
    assert said in spoken and spoken.split("\n")[-1] == at_the_end


@pytest.mark.parametrize(
    ("body", "foot"),
    [
        (
            "The optimum \\(x^{*}\\) is where the curve turns, and the firm stops there.",
            "* Every firm in the market sets its price the same way.",
        ),
        (
            "The price \\(p^*\\) is where the curve turns, and the firm stops there.",
            "\u2217 Every firm in the market sets its price the same way.",
        ),
        (
            "The product \\(x \\star y\\) and the word\\(\\star\\) are both here.",
            "* Every firm in the market sets its price the same way.",
        ),
        (  # the ninth review: a star after a "\\text" word
            "The value \\(\\text{see}^{*}\\) is where the curve turns, and the firm stops there.",
            "* Every firm in the market sets its price the same way.",
        ),
    ],
)
def test_a_starred_variable_proves_no_note(tmp_path: Path, body: str, foot: str) -> None:
    """A star a formula writes is kept a space apart from the letter before it, so the note
    finder doesn't take it for a note's marker run into a word, as it didn't take the
    raw "\\(x^{*}\\)" for one. The box at the page's foot is read as text, as before
    (the eighth review of #160: it was left out with no warning)."""
    for read in (lambda reply: reply, lambda reply: plain_text(reply).text):
        page = _noted_page(0, (read(body), *_TEXT), (read(foot), *_NOTE))
        assert page_blocks(page, PAGE_HEIGHT)[-1].role is Role.BODY
    path = build_pdf(tmp_path / "starred.pdf", [_scan()])
    spoken = _spoken(path, ScannedText({0: page}))
    assert "Every firm in the market sets its price the same way." in spoken
    assert "the firm stops there." in spoken or "are both here." in spoken


@pytest.mark.parametrize(
    "text",
    [
        "the isotope \\(^{3}\\mathrm{He}\\) decays",
        "so that \\(a = ^{3}\\) here",
        "as \\(\\text{Smith}^{3}\\) said",
    ],
)
def test_a_raised_part_in_a_longer_formula_proves_no_note(text: str) -> None:
    """Only a formula of nothing but a raised label is a note's marker to the note finder, as
    in the model's reply before plain_text: one that starts a longer formula, or follows a
    sign or a "\\text" word in one, never was, so plain_text writes it as plain text. The
    numbered line at the page's foot is read."""
    body, note = f"It was {text}, and so on.", "\\(^{3}\\) See the table of the elements."
    for read in (lambda reply: reply, lambda reply: plain_text(reply).text):
        page = _noted_page(0, (read(body), *_TEXT), (read(note), *_NOTE))
        assert page_blocks(page, PAGE_HEIGHT)[-1].role is Role.BODY


@pytest.mark.parametrize(
    "formula",
    [
        "\\(x^{2} = 4\\)",
        "\\(ax^2 + 2bx + c\\)",
        "\\(\\omega^{2} = 4\\)",
        "x^2 = 4",
        "\\(p^{k}-kqp^{2-k} = 4\\)",  # as MiniCPM-OCR read Dickson's "kqp^{k-2}"
    ],
)
def test_a_power_in_a_formula_is_no_note_s_marker(formula: str) -> None:
    """A raised number in a formula ("\\(x^{2}\\)", "ax^2") is a power, not a note's marker,
    and so is an exponent that only starts with the label ("kqp^{2-k}"): a numbered line at
    the foot of the page is read."""
    page = _noted_page(0, (f"Then {formula}, and so x is two.", *_TEXT),
                       ("2. Prove that the root is two.", *_NOTE))  # fmt: skip
    assert page_blocks(page, PAGE_HEIGHT)[-1].role is Role.BODY


def test_a_foot_line_over_notes_after_a_finished_paragraph_is_the_text_s() -> None:
    """Over a page's notes, a box without a label after text that ended a sentence (or one
    that starts in lowercase, carrying the text's sentence on) may be a paragraph's opening
    line: it's read. When in doubt, the text is spoken."""
    for text, foot in [
        ("He sat down.* It was over.", '"Dell," said he, "let\'s put our Christmas pres-'),
        ("He sat down,* and then he", "smiled at all of them."),
    ]:
        page = _noted_page(0, (text, *_TEXT), (foot, *_NOTE), ("* A note.", *_NOTE))
        assert [block.role for block in page_blocks(page, PAGE_HEIGHT)] == [
            Role.BODY, Role.BODY, Role.FOOTNOTE
        ]  # fmt: skip


@pytest.mark.parametrize("before", ["a citation", "a dash over a labelled note"])
def test_a_paragraph_s_opening_after_a_note_is_still_the_text_s(
    tmp_path: Path, before: str
) -> None:
    """A paragraph's opening line the layout model called a footnote is read, even after a
    note that doesn't end a sentence ("vol. ii, p. 45") or under a paragraph that ends in a
    dash."""
    opening = "\u201cDell,\u201d said he, \u201clet's put our Christmas pres-"
    if before == "a citation":
        first = _noted_page(0, ("The emperor rode out at dawn, and his army\u00b9 followed.",
                                *_TEXT), ("\u00b9 See Gibbon, Decline and Fall, vol. ii, p. 45",
                                          *_NOTE))  # fmt: skip
        second = _noted_page(1, ("They waited for the boats all day, and none came.", *_TEXT),
                             (opening, *_NOTE))  # fmt: skip
    else:
        first = _noted_page(0, ("The emperor rode out at dawn.", *_TEXT))
        second = _noted_page(1, ("His army\u00b9 waited for the boats, and the general cried "
                                 "out\u2014", *_TEXT), (opening, *_NOTE),
                             ("\u00b9 It was raised in the spring.", *_NOTE))  # fmt: skip
    pages = {0: first, 1: second, 2: _noted_page(2, ("ents away and keep \u2019em a while.",
                                                     *_TEXT))}  # fmt: skip
    path = build_pdf(tmp_path / "opening.pdf", [_scan() for _ in range(3)])
    spoken = _spoken(path, ScannedText(pages))
    assert "\u201cDell,\u201d said he, \u201clet's put our Christmas presents away" in spoken


def _running_heads(*pages: int, text: str = "THE FOUR MILLION") -> dict[int, ScannedPage]:
    """Pages whose running heads the layout model marked as page headers, over a paragraph."""
    return {
        page: ScannedPage(page, (
            _block(text, (100, 612 - page % 2 * 4, 330, 623 - page % 2 * 4),
                   label=Label.PAGE_HEADER, band=Band.TOP, lines=1, line_height=7.5),
            _block("Della counted it again.", (54, 80, 378, 600), lines=20, line_height=8.0),
        ))
        for page in pages
    }  # fmt: skip


def test_a_heading_keeps_its_size_and_a_running_head_called_a_heading_is_a_header() -> None:
    """The layout model sometimes calls a running head a section header. One set no bigger than
    the text, at the top of the page, is a header line if other pages have it as a header at
    that height, and a page before it has it already."""
    small = _block("THE FOUR MILLION", (100, 610, 330, 622), label=Label.SECTION_HEADER,
                   role=Role.HEADING, lines=1, line_height=11.0)  # fmt: skip
    page = ScannedPage(
        4,
        (
            small,
            _block(
                "THE GIFT OF THE MAGI",
                (80, 540, 300, 560),
                label=Label.SECTION_HEADER,
                role=Role.HEADING,
                lines=1,
                line_height=22.0,
            ),
            _block("One dollar and eighty-seven cents.", (54, 300, 378, 530)),
        ),
    )
    furniture = Furniture.of([page, *_running_heads(1, 2, 3).values()])
    blocks = page_blocks(page, PAGE_HEIGHT, furniture)
    assert [(block.role, block.band, block.size) for block in blocks] == [
        (Role.BODY, Band.TOP, 1.0),
        (Role.HEADING, None, 2.0),
        (Role.BODY, None, 1.0),
    ]
    # Alone, or with other words in the headers, or with those words only on later pages (it
    # opens the run of them), it's a heading: the page's own text.
    for alone in (
        Furniture(),
        Furniture.of(_running_heads(1, 2, text="TOBIN'S PALM").values()),
        Furniture.of([page, *_running_heads(5, 6, 7).values()]),
    ):
        assert page_blocks(page, PAGE_HEIGHT, alone)[0].role is Role.HEADING


@pytest.mark.parametrize("title_y", [519.0, 530.0, 586.0])
def test_a_story_s_title_its_running_heads_repeat_is_spoken(tmp_path: Path, title_y: float) -> None:
    """A story's title set in capitals at the top of its opening page measures no bigger than
    the text (its letters have no ascenders or descenders), and its running heads repeat it on
    the pages after. It's the story's title, not a running head: it sits lower than they do.
    The running heads, even one the layout model called a section header, are left out.
    (Found on a 1906 scan of The Four Million: 8 of its 22 story titles were dropped.)"""
    pages = _running_heads(1, 2, 3, 4, 5, text="TOBIN'S PALM")
    pages[0] = ScannedPage(0, (
        _block("TOBIN'S PALM", (100, title_y, 300, title_y + 9), label=Label.SECTION_HEADER,
               role=Role.HEADING, lines=1, line_height=7.5),
        _block("Tobin and me, the two of us, went down to Coney one day.", (54, 80, 378, 510),
               lines=20, line_height=8.0),
    ))  # fmt: skip
    pages[3] = replace(pages[3], blocks=(
        replace(pages[3].blocks[0], label=Label.SECTION_HEADER, role=Role.HEADING, band=None),
        pages[3].blocks[1],
    ))  # fmt: skip
    path = build_pdf(tmp_path / "tobin.pdf", [_scan() for _ in range(6)])
    spoken = _spoken(path, ScannedText(pages))
    assert spoken.count("TOBIN'S PALM") == 1
    assert spoken.index("TOBIN'S PALM") < spoken.index("Tobin and me")
    everything = _spoken(path, ScannedText(pages), CleanupOptions.keep_everything())
    assert everything.count("TOBIN'S PALM") == 6


def test_a_page_number_read_into_a_paragraph_becomes_a_footer() -> None:
    page = ScannedPage(
        8,
        (
            _block("[24]\nDella was wrong.\nShe was not.\nSo it was.", (54, 300, 378, 640)),
            _block("Dell, said he, let's put our Christmas pres-\n[24]", (54, 40, 378, 290)),
        ),
    )
    numbered = Furniture(numbers={7: (23,), 9: (25,)})  # the pages on each side say so
    blocks = page_blocks(page, PAGE_HEIGHT, numbered)
    assert [([line.text for line in block.lines], block.band) for block in blocks] == [
        (["[24]"], Band.TOP),
        (["Della was wrong."], None),
        (["She was not."], None),
        (["So it was."], None),
        (["Dell, said he, let's put our Christmas pres-"], None),
        (["[24]"], Band.BOTTOM),
    ]
    alone = ScannedPage(8, (_block("17", (200, 30, 230, 42)),))
    two = Furniture(numbers={2: (11,), 4: (13,)})
    assert page_blocks(alone, PAGE_HEIGHT, two)[0].band is Band.BOTTOM
    # One page near it isn't enough to tell: the number is spoken.
    assert page_blocks(alone, PAGE_HEIGHT, Furniture(numbers={2: (11,)}))[0].band is None
    # A number that isn't the page's own (no page numbers near, or others) is text.
    for furniture in (None, Furniture(numbers={7: (40,), 9: (42,)})):
        kept = page_blocks(page, PAGE_HEIGHT, furniture)
        assert all(block.band is None for block in kept)
        assert next(line.text for block in kept for line in block.lines) == "[24]"


def test_a_page_number_in_brackets_run_onto_a_line_is_split_off() -> None:
    numbered = Furniture(numbers={7: (22,), 9: (24,), 10: (25,)})
    page = ScannedPage(
        8, (_block("[23] Della was wrong.\nShe was not.\nSo it was.", (54, 300, 378, 640)),)
    )
    blocks = page_blocks(page, PAGE_HEIGHT, numbered)
    assert [([line.text for line in block.lines], block.band) for block in blocks] == [
        (["[23]"], Band.TOP),
        (["Della was wrong."], None),
        (["She was not."], None),
        (["So it was."], None),
    ]
    page = ScannedPage(
        9, (_block("Dell, said he, let's put our Christmas pres- [24]", (54, 40, 378, 60)),)
    )
    blocks = page_blocks(page, PAGE_HEIGHT, numbered)
    assert [([line.text for line in block.lines], block.band) for block in blocks] == [
        (["Dell, said he, let's put our Christmas pres-"], None),
        (["[24]"], Band.BOTTOM),
    ]
    # Only in brackets, and only at the very end: "in 1905" and "[12]." stay.
    for text in ("They were married in 1905", "As Jim said in [12]."):
        kept = page_blocks(ScannedPage(0, (_block(text, (54, 40, 378, 60)),)), PAGE_HEIGHT)
        assert [(block.lines[-1].text, block.band) for block in kept] == [(text, None)]


def test_a_citation_or_a_reference_s_number_at_a_page_s_edge_is_spoken(tmp_path: Path) -> None:
    """A number in square brackets ending a page's last line, or starting its first, is split
    off as the page number only if it is the page's number: it carries on the page numbers of
    the pages near it. A citation ("[12]") or a reference list's labels are text."""
    path = build_pdf(tmp_path / "refs.pdf", [_scan() for _ in range(4)])
    footer, top = (200, 30, 230, 42), (54, 400, 378, 640)

    def page(index: int, *blocks: BlockText) -> ScannedPage:
        number = _block(f"[{index + 40}]", footer, label=Label.PAGE_FOOTER, band=Band.BOTTOM)
        return ScannedPage(index, (*blocks, number))

    pages = {
        0: page(0, _block("The first account of the thing was given", (54, 300, 378, 594))),
        1: page(1, _block("by Smith and Jones in their paper [12]", (54, 60, 378, 150))),
        2: page(2, _block("[12] Smith, J. A History of the Thing. London, 1901.\n"
                          "[13] Jones, K. More of the Thing. London, 1904.", top)),
        3: page(3, _block("[14]\nBrown, L. The Last of the Thing. Leeds, 1910.", top)),
    }  # fmt: skip
    spoken = _spoken(path, ScannedText(pages))
    for kept in ("in their paper [12]", "[12] Smith", "[13] Jones", "[14]", "Brown, L."):
        assert kept in spoken
    assert "[4" not in spoken  # the page numbers in the footers are still left out
    # The same number where the page's own number goes is the page number.
    pages[1] = page(1, _block("by Smith and Jones in their paper [41]", (54, 60, 378, 150)))
    assert "[41]" not in _spoken(path, ScannedText(pages))


_NUMERALS = ["I", "II", "III", "IV"]


@pytest.mark.parametrize("how", ["heading", "text"])
@pytest.mark.parametrize("footers", [False, True])
def test_section_numbers_at_the_top_of_scanned_pages_are_spoken(
    tmp_path: Path, how: str, footers: bool
) -> None:
    """A story's sections numbered "I" to "IV", each at the top of a page in body type, as the
    layout model gave them: a section header of its own, or the first line of the box of text
    under it. A bare numeral there is a section's number, not the page's, unless it carries
    on the page numbers of the pages near it: each is spoken on its own, as the rules reader
    reads the same pages with a text layer."""
    path = build_pdf(tmp_path / "parts.pdf", [_scan() for _ in _NUMERALS])
    body = "\n".join(wrap("The night was cold and the street was quiet. " * 3))
    pages = {}
    for index, numeral in enumerate(_NUMERALS):
        text = f"{body}\nPart {numeral} ends here."
        if how == "heading":
            blocks = [
                _block(numeral, (200, 560, 230, 572), label=Label.SECTION_HEADER,
                       role=Role.HEADING, lines=1),
                _block(text, (54, 80, 378, 540), lines=20),
            ]  # fmt: skip
        else:
            blocks = [_block(f"{numeral}\n{text}", (54, 80, 378, 594), lines=21)]
        if footers:
            blocks.append(_block(str(index + 10), (200, 30, 230, 42), label=Label.PAGE_FOOTER,
                                 band=Band.BOTTOM))  # fmt: skip
        pages[index] = ScannedPage(index, tuple(blocks))
    book = clean(read_pdf(path, scanned=ScannedText(pages))).book
    paragraphs = [paragraph for chapter in book.chapters for paragraph in chapter.paragraphs]
    numerals = [paragraph for paragraph in paragraphs if paragraph in _NUMERALS]
    assert numerals == _NUMERALS
    for numeral in _NUMERALS:
        after = paragraphs[paragraphs.index(numeral) + 1]
        assert after.startswith("The night was cold")
    assert not any(paragraph.isdigit() for paragraph in paragraphs)  # the page numbers


@pytest.mark.parametrize("title_y", [598.0, 603.0, 612.0])
def test_a_story_s_title_at_its_running_heads_height_is_spoken(
    tmp_path: Path, title_y: float
) -> None:
    """A story's title set at the top of its opening page, as high as (or just under) the
    running heads that repeat it on the pages after: it comes first, so it's the title. A
    story that opens in the middle of the book, after another story's pages, is the same.
    The running heads after it, even one the layout model called a section header, are left
    out."""
    pages = _running_heads(1, 2, 3, text="THE GIFT OF THE MAGI")
    pages |= _running_heads(5, 6, 7, text="TOBIN'S PALM")
    for opening, title in ((0, "THE GIFT OF THE MAGI"), (4, "TOBIN'S PALM")):
        pages[opening] = ScannedPage(opening, (
            _block(title, (100, title_y, 300, title_y + 9), label=Label.SECTION_HEADER,
                   role=Role.HEADING, lines=1, line_height=7.5),
            _block(f"The story of {title.lower()} starts here.", (54, 80, 378, 590), lines=20,
                   line_height=8.0),
        ))  # fmt: skip
    for later in (2, 6):  # a running head called a section header
        pages[later] = replace(pages[later], blocks=(
            replace(pages[later].blocks[0], label=Label.SECTION_HEADER, role=Role.HEADING,
                    band=None),
            pages[later].blocks[1],
        ))  # fmt: skip
    path = build_pdf(tmp_path / "stories.pdf", [_scan() for _ in range(8)])
    spoken = _spoken(path, ScannedText(pages))
    for title in ("THE GIFT OF THE MAGI", "TOBIN'S PALM"):
        assert spoken.count(title) == 1
        assert spoken.index(title) < spoken.index(f"The story of {title.lower()}")


_ROMANS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]


def test_numbered_headings_at_the_tops_of_pages_aren_t_one_running_head(tmp_path: Path) -> None:
    """A book's numbered headings at the tops of pages ("PROP. XII.—Theorem.") differ only
    in their numbers, as running heads differ only in their page numbers. One the layout
    model took for a page header doesn't make the others running heads: they're all spoken.
    (Found on a scan of Euclid's Elements: 5 propositions' headings were dropped.)"""
    path = build_pdf(tmp_path / "euclid.pdf", [_scan() for _ in range(6)])
    pages = {}
    for index in range(6):
        heading = _block(f"PROP. {_ROMANS[index]}.—Theorem.", (240, 610, 370, 619),
                         label=Label.SECTION_HEADER, role=Role.HEADING, lines=1,
                         line_height=8.0)  # fmt: skip
        if index == 2:
            heading = replace(heading, label=Label.PAGE_HEADER, role=Role.BODY, band=Band.TOP)
        body = _block(f"The angles of figure {index + 1} are equal.", (54, 80, 378, 600),
                      lines=20, line_height=8.0)  # fmt: skip
        pages[index] = ScannedPage(index, (heading, body))
    spoken = _spoken(path, ScannedText(pages))
    for index in range(6):
        assert f"PROP. {_ROMANS[index]}.—Theorem." in spoken


def test_a_running_head_with_its_page_number_is_still_a_running_head() -> None:
    """A running head read with its page number in the same box ("CALCULUS MADE EASY 116")
    matches the others when the number carries on theirs; a heading whose number doesn't
    ("CHAPTER 12" under running heads "CHAPTER 11") is the page's own text."""
    assert head_key("CALCULUS MADE EASY 116") == ("calculus made easy", 116)
    assert head_key("[Ch. II") == ("ch ii", None)
    assert head_key("PROP. XII.—Theorem.") == ("prop xii theorem", None)
    heads = {
        page: ScannedPage(page, (_block(f"CHAPTER 11 {page + 40}", (100, 612, 330, 621),
                                        label=Label.PAGE_HEADER, band=Band.TOP),))
        for page in (1, 2, 3)
    }  # fmt: skip
    furniture = Furniture.of(heads.values())
    assert furniture.runs_at(Band.TOP, "CHAPTER 11 45", 5, 612, 621, 9)
    assert not furniture.runs_at(Band.TOP, "CHAPTER 11 46", 5, 612, 621, 9)  # not page 5's
    assert not furniture.runs_at(Band.TOP, "CHAPTER 12", 5, 612, 621, 9)
    assert not furniture.runs_at(Band.TOP, "CHAPTER 11", 5, 612, 621, 9)


def _section_pages(mislabelled: Sequence[int], footers: bool) -> dict[int, ScannedPage]:
    """Eight pages, each a section numbered "I" to "VIII" at its top over a short poem. The
    layout model called some numerals (``mislabelled``) page headers it wasn't sure of."""
    pages = {}
    for index in range(8):
        numeral = _ROMANS[index]
        head = _block(numeral, (200, 600, 230, 612), label=Label.SECTION_HEADER,
                      role=Role.HEADING, lines=1)  # fmt: skip
        if index in mislabelled:
            head = replace(head, label=Label.PAGE_HEADER, role=Role.BODY, band=Band.TOP)
        blocks = [head, _block(f"Verse {index + 1} of the poem,\nand the end of it.",
                               (54, 300, 378, 590), lines=2)]  # fmt: skip
        if footers:
            blocks.append(_block(str(index + 40), (200, 30, 230, 42), label=Label.PAGE_FOOTER,
                                 band=Band.BOTTOM))  # fmt: skip
        pages[index] = ScannedPage(index, tuple(blocks))
    return pages


def _text_section_pages() -> list[PdfPage]:
    """Three pages with a text layer, each opening with a section's numeral ("I" to "III")
    centred in body type over its text, with the page's number in the footer: the rules
    reader reads such a numeral as the section's heading when it counts on."""
    pages = []
    for number, numeral in enumerate(("I", "II", "III"), start=1):
        page = PageBuilder()
        page.line(numeral, x=PAGE_WIDTH / 2 - 4).gap(28)
        page.paragraph(wrap(f"Section {numeral} has its words, and they are read. " * 3))
        pages.append(page.footer(str(number)).page)
    return pages


@pytest.mark.parametrize("footers", [False, True])
def test_section_numerals_taken_for_page_headers_don_t_drop_the_rest(
    tmp_path: Path, footers: bool
) -> None:
    """Sections numbered one a page fit a page count by construction: numerals the layout
    model took for page headers ("IV", "VI") are no proof that the others are page numbers,
    nor that they are, though two of them agree with each other. They are all spoken, the
    page headers too when they count on with the others, and the page numbers in the
    footers are left out. Even with every numeral taken for a page header, and no footers
    read, they count up from "I", so they're spoken, as a text layer's are."""
    path = build_pdf(tmp_path / "poems.pdf", [_scan() for _ in range(8)])
    numerals = [_ROMANS[index] for index in range(8)]
    for mislabelled in ((), (3,), (3, 5), (2, 6), (0, 7), tuple(range(8))):
        book = clean(read_pdf(path, scanned=ScannedText(_section_pages(mislabelled, footers))))
        paragraphs = [p for chapter in book.book.chapters for p in chapter.paragraphs]
        assert [p for p in paragraphs if p in numerals] == numerals
        assert not any(p.isdigit() for p in paragraphs)
    # Numerals in the headers are no evidence, and a roman numeral is never a page number on
    # other pages' numbers, in capitals or not. One in digits that carries on two is.
    headers = Furniture.of(_section_pages(tuple(range(8)), footers=False).values())
    assert headers.numbers == {}
    numbered = Furniture(numbers={1: (2,), 2: (3,)})
    assert numbered.is_page_number(3, "4")
    assert not numbered.is_page_number(3, "IV") and not numbered.is_page_number(3, "iv")
    assert not Furniture(numbers={2: (3,)}).is_page_number(3, "4")


@pytest.mark.parametrize("mislabelled", [(), (3,), (3, 4), (2, 4), (1, 3)])
def test_a_section_numeral_at_a_page_s_foot_is_spoken_whatever_heron_took_for_page_headers(
    tmp_path: Path, mislabelled: tuple[int, ...]
) -> None:
    """Section "VI" starts at the foot of its page, under the end of the poem before it, and
    the layout model took two other sections' numerals at the tops of their pages for page
    headers. Those two agree with each other, and "VI" carries on their count, but a roman
    numeral is never a page number on other pages' numerals, at the top or at the foot: it's
    spoken, as a heading, or as the last line of the page's text. (Found in review: with
    two numerals mislabelled, "VI" was left out as a page number.)"""
    pages = _section_pages(mislabelled, footers=False)
    pages[5] = ScannedPage(5, (
        _block("the end of the poem before,\nand all of it.", (54, 400, 378, 590), lines=2),
        _block("VI", (200, 100, 230, 112), label=Label.SECTION_HEADER, role=Role.HEADING,
               lines=1),
        _block("Verse 6 of the poem,", (54, 60, 378, 95), lines=1),
    ))  # fmt: skip
    path = build_pdf(tmp_path / "foot.pdf", [_scan() for _ in range(8)])
    book = clean(read_pdf(path, scanned=ScannedText(pages))).book
    paragraphs = [p for chapter in book.chapters for p in chapter.paragraphs]
    assert [p for p in paragraphs if p in _ROMANS] == _ROMANS
    assert paragraphs[paragraphs.index("VI") + 1] == "Verse 6 of the poem,"
    # The same numeral as the last line of the page's text stays text.
    foot = ScannedPage(5, (
        _block("the end of the poem before,\nand all of it.\nVI", (54, 40, 378, 590), lines=3),
    ))  # fmt: skip
    blocks = page_blocks(foot, PAGE_HEIGHT, Furniture.of(pages.values()))
    assert [(block.lines[-1].text, block.band) for block in blocks][-1] == ("VI", None)


@pytest.mark.parametrize(
    "verse",
    [
        "Verse 2 was set down in the reign of Henry\nVIII.\nAnd the end of it.",
        "Verse 2: he was taller by a head than\nI.\nAnd the end of it.",
        "Verse 2: see Chapter\nXII.\nAnd the end of it.",
        "Verse 2 under Louis\nXIV\nand the end of it.",
    ],
)
@pytest.mark.parametrize("footers", [False, True])
def test_a_numeral_ending_a_sentence_doesn_t_drop_a_later_section_s_number(
    tmp_path: Path, verse: str, footers: bool
) -> None:
    """Section 2 has a line that's only a numeral, which ends its sentence (a king's, the
    pronoun, a chapter's), and the layout model took section 3's numeral, or every
    section's, for a page header it wasn't sure of. Every section's number is spoken, and
    the numeral stays in its sentence. (Found in review: the reader counted "VIII." as a
    numeral on a line of its own, so "III" didn't count on from it and was left out as a
    page number. With every numeral taken for a page header, six were.)"""
    path = build_pdf(tmp_path / "poems.pdf", [_scan() for _ in range(8)])
    first, numeral, last = verse.splitlines()
    for mislabelled in ((2,), tuple(range(8))):
        pages = _section_pages(mislabelled, footers)
        head, _, *rest = pages[1].blocks
        pages[1] = ScannedPage(1, (head, _block(verse, (54, 300, 378, 590), lines=3), *rest))
        book = clean(read_pdf(path, scanned=ScannedText(pages))).book
        paragraphs = [p for chapter in book.chapters for p in chapter.paragraphs]
        assert [p for p in paragraphs if p in _ROMANS] == _ROMANS
        assert f"{first} {numeral}" in " ".join(paragraphs)
        assert _words("\n".join(paragraphs)).count(last.split()[-1].strip(".")) == 8
        assert not any(p.isdigit() for p in paragraphs)  # the page numbers in the footers
    # The numeral is in its sentence's block, as a text layer has it, so the PDF reader
    # never counts it as a numeral on a line of its own. After a sentence's end it's apart.
    for text, kept in (
        (verse, [[first, numeral], [last]]),
        (f"{first}.\n{numeral}\n{last}", [[f"{first}."], [numeral], [last]]),
    ):
        blocks = page_blocks(ScannedPage(1, (_block(text, (54, 300, 378, 500)),)), PAGE_HEIGHT)
        assert [[line.text for line in block.lines] for block in blocks] == kept


def test_a_numeral_ending_a_sentence_isn_t_taken_for_the_next_chapter_s_number(
    tmp_path: Path,
) -> None:
    """A paragraph ending "in the reign of Henry / VIII." right before a chapter's title on
    the same page: the numeral is the king's, not the chapter's number over its title, so it
    stays in its sentence and the title is the chapter's own."""
    path = build_pdf(tmp_path / "reign.pdf", [_scan()])
    blocks = (
        _block("The abbeys were closed in the reign of Henry\nVIII.", (54, 420, 378, 590)),
        _block("CHAPTER IX", (54, 360, 378, 380), label=Label.SECTION_HEADER, role=Role.HEADING,
               lines=1),
        _block("The king died in 1547.", (54, 80, 378, 340)),
    )  # fmt: skip
    book = clean(read_pdf(path, scanned=ScannedText({0: ScannedPage(0, blocks)}))).book
    assert [(chapter.title, list(chapter.paragraphs)) for chapter in book.chapters] == [
        ("", ["The abbeys were closed in the reign of Henry VIII."]),
        ("CHAPTER IX", ["The king died in 1547."]),
    ]


def test_a_scanned_page_s_numerals_don_t_drop_a_text_page_s_section_numbers(
    tmp_path: Path,
) -> None:
    """A mixed PDF: three pages of text with their sections' numbers at the top and their page
    numbers in the footer, and a scanned page between the first two whose text has a line
    that's only a numeral ending its sentence. The text pages' numerals are read as they
    are without OCR: "VIII." in the scanned page's sentence doesn't break their count."""
    pages = _text_section_pages()
    pages.insert(1, _scan())
    path = build_pdf(tmp_path / "mixed.pdf", pages)
    reign = "The abbeys were closed in the reign of Henry\nVIII.\nThe king died in 1547."
    scanned = ScannedText({1: ScannedPage(1, (_block(reign, (54, 300, 378, 590)),))})
    paragraphs = [p for c in clean(read_pdf(path, scanned=scanned)).book.chapters
                  for p in c.paragraphs]  # fmt: skip
    assert [p for p in paragraphs if p in _ROMANS] == ["I", "II", "III"]
    assert "The abbeys were closed in the reign of Henry VIII." in paragraphs


@pytest.mark.parametrize(
    ("reply", "spoken"),
    [
        (
            "Tobin was a big man, and taller by a head than\nI.\nWe went down to Coney.",
            ["Tobin was a big man, and taller by a head than I.", "We went down to Coney."],
        ),
        (
            "Everybody in the house knew who it was, in the end, was\nI.\nThe next morning "
            "nobody spoke of it, and designating by K\nL\nthe fraction which comes before "
            "it, we have the rule.",
            [
                "Everybody in the house knew who it was, in the end, was I.",
                "The next morning nobody spoke of it, and designating by K L the fraction "
                "which comes before it, we have the rule.",
            ],
        ),
        ("It was far away\nI\nwandered alone.", ["It was far away I wandered alone."]),
        (
            "The first part ends.\nII\nThe night was cold.",
            ["The first part ends.", "II", "The night was cold."],
        ),
        (
            "The fourth part ends.\nV\nThe night was cold.",
            ["The fourth part ends.", "V", "The night was cold."],
        ),
    ],
)
def test_a_one_letter_line_in_a_sentence_stays_in_it(
    tmp_path: Path, reply: str, spoken: list[str]
) -> None:
    """A line that's only "I." or "L" in the middle of a sentence (the pronoun, a letter in a
    formula) isn't a section's number: the sentence is spoken whole, as the rules reader
    reads it. A numeral after a sentence's end, over new text, is a section's number."""
    path = build_pdf(tmp_path / "one.pdf", [_scan()])
    pages = {0: ScannedPage(0, (_block(reply, (54, 300, 378, 500)),))}
    book = clean(read_pdf(path, scanned=ScannedText(pages))).book
    assert [p for chapter in book.chapters for p in chapter.paragraphs] == spoken


@pytest.mark.parametrize(
    ("reply", "spoken"),
    [
        # A regnal number or a cross-reference alone on a paragraph's last line, before a
        # paragraph that starts with a capital (found in review).
        (
            "He was the second son of George\nIII.\nHis brother was the Prince of Wales.",
            ["He was the second son of George III.", "His brother was the Prince of Wales."],
        ),
        (
            "and the court at Versailles under Louis\nXIV\nThe nobles came to live there.",
            ["and the court at Versailles under Louis XIV", "The nobles came to live there."],
        ),
        ("Charles\nII.\nHe returned in 1660.", ["Charles II.", "He returned in 1660."]),
        (
            "as we saw in chapter\nXII.\nThe next part is short.",
            ["as we saw in chapter XII.", "The next part is short."],
        ),
        # Before a line in lowercase, or with nothing after it on the page, it's in the
        # middle of the sentence.
        ("in the reign of\nII\nand after", ["in the reign of II and after"]),
        ("in the reign of Henry\nIV", ["in the reign of Henry IV"]),
        # A figure's two letters, as in Euclid's exercises (found on Gutenberg 21076).
        (
            "the arc AB is equal to three times\nCD.\n2. If two chords cut, the parts are equal.",
            [
                "the arc AB is equal to three times CD.",
                "2. If two chords cut, the parts are equal.",
            ],
        ),
        ("and the angle at\nDC\nIs equal to it.", ["and the angle at DC Is equal to it."]),
        # A formula's letters on lines of their own, as in Lagrange's lectures (Gutenberg
        # 36640): in the middle of a sentence, a one-letter numeral isn't a section's number.
        ("we may put L =\nM\nN .", ["we may put L = M N ."]),
        (
            "N 1 − N = n r\nV\nT where n is the exponent of the last term.",
            ["N 1 − N = n r V T where n is the exponent of the last term."],
        ),
        # A section's number after verse that doesn't end a sentence can't be told from a
        # numeral that ends one: it stays at the verse's end, and the section starts apart.
        (
            "The wind was in the trees\nand the sea\nII\nThe night was cold\n"
            "and the stars were out.",
            [
                "The wind was in the trees and the sea II",
                "The night was cold and the stars were out.",
            ],
        ),
        (
            "The wind was in the trees,\nand the sea;\nIV\nThe night was cold,\nand still.",
            ["The wind was in the trees, and the sea; IV", "The night was cold, and still."],
        ),
    ],
)
def test_a_numeral_on_its_own_line_stays_in_the_sentence_before_it(
    tmp_path: Path, reply: str, spoken: list[str]
) -> None:
    """A line that's only a numeral is cut from the line before it only after a sentence's
    end or a heading (a section's number): after any other line, it may end that sentence
    ("in the reign of Henry / VIII."), whatever letters it has and however the line before
    ends. The line after it starts a new paragraph, unless it starts in lowercase, if the
    numeral may be a section's number: two letters or more of I, V and X can be one
    anywhere; a formula's "M" in the middle of a sentence isn't. Every word is spoken, in
    order, either way."""
    path = build_pdf(tmp_path / "verse.pdf", [_scan()])
    pages = {0: ScannedPage(0, (_block(reply, (54, 300, 378, 500)),))}
    book = clean(read_pdf(path, scanned=ScannedText(pages))).book
    paragraphs = [p for chapter in book.chapters for p in chapter.paragraphs]
    assert paragraphs == spoken
    assert _words("\n".join(paragraphs)) == _words(reply)


@pytest.mark.parametrize("where", ["one box", "two boxes", "next page", "next column"])
def test_a_regnal_number_ending_a_paragraph_stays_with_its_name(tmp_path: Path, where: str) -> None:
    """A paragraph ending "in the reign of Henry / VIII." is one sentence, whether the
    numeral's line is in the same box, ends a box, or starts the next page or column: there,
    cleanup joins it on, as the text before didn't end a sentence. Text prep then says "Henry
    the eighth", where a paragraph of its own would give the voice "VIII." to spell. (Found
    in review.)"""
    king = "The king died in 1547, and his son\nfollowed him."

    def spoken(before: str) -> list[str]:
        boxes = {
            "one box": [[(f"{before}\nVIII.\n{king}", (54, 300, 378, 500), 1)]],
            "two boxes": [[(f"{before}\nVIII.", (54, 400, 378, 500), 1),
                           (king, (54, 300, 378, 390), 1)]],
            "next page": [[(before, (54, 300, 378, 594), 1)],
                          [(f"VIII.\n{king}", (54, 300, 378, 594), 1)]],
            "next column": [[(before, (54, 300, 210, 594), 1),
                             (f"VIII.\n{king}", (222, 300, 378, 594), 2)]],
        }[where]  # fmt: skip
        pages = {
            index: ScannedPage(index, tuple(
                _block(text, box, column=column) for text, box, column in page
            ))
            for index, page in enumerate(boxes)
        }  # fmt: skip
        path = build_pdf(tmp_path / "reign.pdf", [_scan() for _ in pages])
        book = clean(read_pdf(path, scanned=ScannedText(pages))).book
        return [p for chapter in book.chapters for p in chapter.paragraphs]

    reign = "The abbeys were closed and their lands sold in the reign of Henry"
    paragraphs = spoken(reign)
    assert paragraphs == [f"{reign} VIII.", "The king died in 1547, and his son followed him."]
    assert rules_for("en").body(paragraphs[0]).endswith("Henry the eighth.")
    # After a sentence's end, a section's number there stands apart.
    assert spoken("The abbeys were closed.") == [
        "The abbeys were closed.",
        "VIII.",
        "The king died in 1547, and his son followed him.",
    ]


def test_a_numeral_under_a_heading_is_read_apart_after_unended_verse(tmp_path: Path) -> None:
    """A section's number right under a chapter's heading is read on its own, even when the
    text before the heading (an epigraph, a stanza) didn't end a sentence: the heading is a
    break."""
    path = build_pdf(tmp_path / "chapter.pdf", [_scan()])
    blocks = (
        _block("Roll on, thou deep and dark blue ocean, roll\n"
               "Ten thousand fleets sweep over thee in vain", (54, 520, 378, 590)),
        _block("CHAPTER TWO", (54, 470, 378, 500), label=Label.SECTION_HEADER, role=Role.HEADING,
               lines=1),
        _block("I\nThe night was cold and the wind was high.\nWe sailed no more.",
               (54, 300, 378, 450)),
    )  # fmt: skip
    book = clean(read_pdf(path, scanned=ScannedText({0: ScannedPage(0, blocks)}))).book
    chapters = [(chapter.title, list(chapter.paragraphs)) for chapter in book.chapters]
    verse = (
        "Roll on, thou deep and dark blue ocean, roll Ten thousand fleets sweep over thee in vain"
    )
    night = ["I", "The night was cold and the wind was high.", "We sailed no more."]
    assert [paragraph for _, paragraphs in chapters for paragraph in paragraphs] == [verse, *night]
    assert chapters[-1] == ("CHAPTER TWO", night)


@pytest.mark.parametrize(
    ("boxes", "spoken"),
    [
        (
            ["and designating by K", "L", "the fraction before it, we have the rule."],
            ["and designating by K", "L the fraction before it, we have the rule."],
        ),
        (
            ["The first part ends.", "II", "The night was cold."],
            ["The first part ends.", "II", "The night was cold."],
        ),
    ],
)
def test_a_one_letter_box_in_a_sentence_stays_in_it(
    tmp_path: Path, boxes: list[str], spoken: list[str]
) -> None:
    """The layout model may box a formula's letter on its own: in the middle of a sentence
    it isn't stood apart (a box that starts in capitals starts a paragraph, as before). A
    section's number boxed on its own after a sentence's end is read apart."""
    path = build_pdf(tmp_path / "boxes.pdf", [_scan()])
    blocks = tuple(
        _block(text, (54, 500 - 60 * number, 378, 540 - 60 * number))
        for number, text in enumerate(boxes)
    )
    book = clean(read_pdf(path, scanned=ScannedText({0: ScannedPage(0, blocks)}))).book
    assert [p for chapter in book.chapters for p in chapter.paragraphs] == spoken


def test_a_section_s_numeral_is_not_a_page_number_in_digits() -> None:
    """A section's "II" at the top of the book's second page, whose neighbours are numbered
    "1" and "3" in their footers: its value fits the count, but the count is in digits, so
    it's the section's number and is spoken. "2" there would be the page's number."""
    numbered = Furniture(numbers={0: (1,), 2: (3,)})
    for how in ("heading", "text"):
        if how == "heading":
            numeral = _block("II", (200, 560, 230, 572), label=Label.SECTION_HEADER,
                             role=Role.HEADING, lines=1)  # fmt: skip
            page = ScannedPage(1, (numeral, _block("The night was cold.", (54, 80, 378, 540))))
        else:
            page = ScannedPage(1, (_block("II\nThe night was cold.", (54, 540, 378, 594)),))
        blocks = page_blocks(page, PAGE_HEIGHT, numbered)
        assert blocks[0].lines[0].text == "II" and blocks[0].band is None
    page = ScannedPage(1, (_block("2\nThe night was cold.", (54, 540, 378, 594)),))
    assert page_blocks(page, PAGE_HEIGHT, numbered)[0].band is Band.TOP
    # Nor is "ii" there: no roman numeral is a page number on other pages' numbers.
    assert not numbered.is_page_number(1, "ii") and not numbered.is_page_number(1, "II")


def _preface(
    path: Path, numerals: Sequence[str], heading: int | None = None, *, foot: bool = False
) -> list[str]:
    """A preface numbered in roman numerals at the top of its pages (at the foot with
    ``foot``), which the layout model called page headers (or footers) it wasn't sure of, but
    ``heading`` (0-based) a section header. Returns the paragraphs spoken."""
    pages = {}
    for index, numeral in enumerate(numerals):
        band: Band | None = Band.BOTTOM if foot else Band.TOP
        label, role = (Label.PAGE_FOOTER if foot else Label.PAGE_HEADER), Role.BODY
        if index == heading:
            label, role, band = Label.SECTION_HEADER, Role.HEADING, None
        box = (200, 30, 230, 42) if foot else (200, 600, 230, 612)
        mark = _block(numeral, box, label=label, role=role, band=band, lines=1)
        text = _block(f"Preface, page {index + 1}, has its words.", (54, 80, 378, 590))
        pages[index] = ScannedPage(index, (text, mark) if foot else (mark, text))
    return _spoken(path, ScannedText(pages)).splitlines()


@pytest.mark.parametrize("numerals", [["III", "IV", "V", "VI", "VII"], _ROMANS[:5]])
def test_capital_roman_numerals_in_unsure_page_headers_and_footers_are_spoken(
    tmp_path: Path, numerals: list[str]
) -> None:
    """Capital roman numerals at the top or the foot of a preface's pages, which the layout
    model called page headers or footers it wasn't sure of, can't be told from sections
    numbered one a page. They're spoken, each where it stands, whether they count up from
    "I" or not, and whether the layout model called one of them a heading: a roman page
    number spoken is a number too many, never a word lost. (A count of the numerals used to
    decide, and left out those that didn't count on, but a line in the text that was only a
    numeral broke the count in review.) At the foot, one without a full stop runs into the
    next page's first line, as a numeral at the foot of a box of text does: out of place,
    never lost. Lowercase ones stay page numbers, as on a text page."""
    path = build_pdf(tmp_path / "preface.pdf", [_scan() for _ in range(5)])
    words = [f"Preface, page {index + 1}, has its words." for index in range(5)]
    at_top = [line for pair in zip(numerals, words, strict=True) for line in pair]
    at_foot = [words[0], *(f"{n} {w}" for n, w in zip(numerals, words[1:], strict=False))]
    at_foot.append(numerals[-1])
    for heading in (None, 2):
        assert _preface(path, numerals, heading) == at_top
    assert _preface(path, numerals, foot=True) == at_foot
    stopped = [f"{numeral}." for numeral in numerals]
    after = [line for pair in zip(words, stopped, strict=True) for line in pair]
    assert _preface(path, stopped, foot=True) == after
    lowercase = ["xix", "xx", "xxi", "xxii", "xxiii"]
    assert _preface(path, lowercase) == _preface(path, lowercase, foot=True) == words


@pytest.mark.parametrize("foot", [False, True])
def test_a_roman_page_number_in_a_sentence_that_runs_on_is_read_in_it(
    tmp_path: Path, foot: bool
) -> None:
    """A capital roman page number the layout model called an unsure page header (or
    footer), where a sentence runs on from one page to the next, is read in the sentence as
    a line of the text would be: a number too many, but the sentence isn't split in two and
    no word is lost. (Found on a scanned preface, whose page number "xx" the model read as
    "XX".)"""
    path = build_pdf(tmp_path / "preface.pdf", [_scan(), _scan()])
    box = (200, 30, 230, 42) if foot else (200, 600, 230, 612)
    label, band = (Label.PAGE_FOOTER, Band.BOTTOM) if foot else (Label.PAGE_HEADER, Band.TOP)
    mark = _block("XX", box, label=label, band=band, lines=1)
    before = _block("We see a divergence. The framework\ninto", (54, 80, 378, 590), lines=2)
    after = _block("which we wish to make everything fit is ours.", (54, 80, 378, 590))
    pages = {
        0: ScannedPage(0, (before, mark) if foot else (before,)),
        1: ScannedPage(1, (after,) if foot else (mark, after)),
    }
    assert _spoken(path, ScannedText(pages)).splitlines() == [
        "We see a divergence. The framework into XX which we wish to make everything fit is ours."
    ]


def test_a_number_ending_text_in_the_middle_of_the_page_stays() -> None:
    page = ScannedPage(0, (_block("They were married in\n1905", (54, 300, 378, 500)),))
    assert [block.band for block in page_blocks(page, PAGE_HEIGHT)] == [None, None]
    heading = _block("IV", (180, 600, 250, 630), label=Label.SECTION_HEADER, role=Role.HEADING,
                     lines=1, line_height=22.0)  # fmt: skip
    blocks = page_blocks(ScannedPage(0, (heading, _block("Della."))), PAGE_HEIGHT)
    assert [(block.role, block.band) for block in blocks] == [
        (Role.HEADING, None),
        (Role.BODY, None),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "One dollar and eighty-seven cents.\nThat was all.",
        "pen-\nnies. And\n\n\nsixty cents\n",
        "[24]\nDella was wrong.\nShe was not. [25]",
        "She was born in the year (1906)",
        "1905\n12\nxiv\nPage 3 of 9",
        "\n\n",
        "",
    ],
)
def test_page_blocks_keep_every_word_the_model_read(text: str) -> None:
    page = ScannedPage(0, (_block(text, (54, 20, 378, 640)),))
    # Alone, and with page numbers on the two pages after it that make "[24]", "[25]",
    # "1905", "12" and "3" this page's number ("xiv" never is).
    numbered = Furniture(numbers={1: (25, 26, 1906, 13, 4), 2: (26, 27, 1907, 14, 5)})
    for furniture in (None, numbered):
        blocks = page_blocks(page, PAGE_HEIGHT, furniture)
        kept = "\n".join(line.text for block in blocks for line in block.lines)
        assert _words(kept) == _words(text)
    if text.startswith("[24]"):  # the page number at the foot is split off, and kept
        split = page_blocks(page, PAGE_HEIGHT, numbered)
        assert [(block.lines[0].text, block.band) for block in split if block.band] == [
            ("[25]", Band.BOTTOM)
        ]


# Three scanned pages between two text pages, as the model read them (with its line breaks,
# a word hyphenated over a page break, and a page number run into the last paragraph).
_STORY = [
    "One dollar and eighty-seven cents. That was all. And sixty cents of it was in pen-\n"
    "nies. Pennies saved one and two at a time by bulldozing the grocer.",
    "Three times Della counted it. One dollar and eighty-seven cents. And the next day\n"
    "would be Christmas.",
    "There was clearly nothing to do but flop down on the shabby little couch and howl.\n"
    "So Della did it. Jim stopped inside the door, as immovable as a setter at the scent\n"
    "of quail. Dell, said he, let's put our Christmas pres-\n[18]",
    "ents away and keep them a while. They're too nice to use just at present.",
]


def _story_pdf(tmp_path: Path) -> tuple[Path, ScannedText]:
    first = PageBuilder().paragraph(["The magi, as you know, were wise men who brought gifts."])
    last = PageBuilder().paragraph(["Of all who give gifts these two were the wisest."])
    path = build_pdf(tmp_path / "story.pdf", [first.page, _scan(), _scan(), _scan(), last.page])
    header = (100, 610, 330, 622)
    footer = (200, 30, 230, 42)
    pages = {
        1: ScannedPage(1, (
            _block("THE GIFT OF THE MAGI", header, label=Label.PAGE_HEADER, band=Band.TOP),
            _block(_STORY[0], (54, 400, 378, 594)),
            _block(_STORY[1], (54, 80, 378, 390)),
            _block("[16]", footer, label=Label.PAGE_FOOTER, band=Band.BOTTOM),
        )),
        2: ScannedPage(2, (
            _block("THE GIFT OF THE MAGI", header, label=Label.PAGE_HEADER, band=Band.TOP),
            _block("Fifteen\u00b9", (54, 100, 378, 594)),  # a note's marker
            _block("1 A note: a footnote read by the model.", (54, 60, 378, 80),
                   label=Label.FOOTNOTE, role=Role.FOOTNOTE, column=2),
            _block("[17]", footer, label=Label.PAGE_FOOTER, band=Band.BOTTOM),
        )),
        3: ScannedPage(3, (
            _block("THE GIFT OF THE MAGI", header, label=Label.PAGE_HEADER, band=Band.TOP),
            _block(_STORY[2], (54, 40, 378, 594)),
        )),
    }  # fmt: skip
    return path, ScannedText(pages)


def _spoken(path: Path, scanned: ScannedText, options: CleanupOptions | None = None) -> str:
    book = clean(read_pdf(path, scanned=scanned), options).book
    return "\n".join(paragraph for chapter in book.chapters for paragraph in chapter.paragraphs)


def test_every_word_the_model_read_is_spoken_in_order(tmp_path: Path) -> None:
    path, scanned = _story_pdf(tmp_path)
    scanned.pages[4] = ScannedPage(4, (_block(_STORY[3], (54, 300, 378, 594)),))
    # The last page has a text layer of its own; reading it from OCR too shows a scan's page
    # can come from either.
    spoken = _spoken(path, scanned)
    expected = "\n".join(
        [
            "The magi, as you know, were wise men who brought gifts.",
            _STORY[0],
            _STORY[1],
            "Fifteen\u00b9",
            _STORY[2].removesuffix("\n[18]"),
            _STORY[3],
        ]
    )
    assert _words(spoken) == _words(expected)
    assert "presents away" in spoken and "pennies" in spoken
    assert "MAGI" not in spoken and "[1" not in spoken and "footnote" not in spoken


def test_with_cleanup_off_even_headers_page_numbers_and_footnotes_are_spoken(
    tmp_path: Path,
) -> None:
    path, scanned = _story_pdf(tmp_path)
    spoken = _spoken(path, scanned, CleanupOptions.keep_everything())
    read = [block.text for page in scanned.pages.values() for block in page.blocks]
    text_pages = [
        "The magi, as you know, were wise men who brought gifts.",
        "Of all who give gifts these two were the wisest.",
    ]
    assert sorted(_words(spoken)) == sorted(_words("\n".join(read + text_pages)))


def test_text_pages_and_scanned_pages_are_read_in_page_order(tmp_path: Path) -> None:
    path, scanned = _story_pdf(tmp_path)
    spoken = _spoken(path, scanned)
    assert spoken.index("The magi") < spoken.index("One dollar") < spoken.index("Fifteen")
    assert spoken.index("Dell, said he") < spoken.index("Of all who give")


def test_scanned_pages_the_ocr_did_not_read_are_refused_not_skipped(tmp_path: Path) -> None:
    path = build_pdf(tmp_path / "scan.pdf", [_scan() for _ in range(5)])
    read = {
        index: ScannedPage(index, (_block(f"Della counted it {index + 1} times."),))
        for index in range(3)
    }  # a stopped job's pages
    with pytest.raises(ScannedPdfError, match=r"weren't read with OCR \(pages 4 and 5\)") as caught:
        read_pdf(path, scanned=ScannedText(read))
    assert caught.value.pages == (3, 4)
    read |= {index: ScannedPage(index, ()) for index in (3, 4)}  # read: nothing on them
    assert "3 times" in _spoken(path, ScannedText(read))
    # One scanned page among text pages is under the old "it's a scan" bar, but with OCR it
    # must still be read.
    text = PageBuilder().paragraph(["The magi, as you know, were wise men."]).page
    mixed = build_pdf(tmp_path / "mixed.pdf", [text, _scan(), text])
    with pytest.raises(ScannedPdfError) as caught:
        read_pdf(mixed, scanned=ScannedText({}))
    assert caught.value.pages == (1,)


def test_a_number_in_round_brackets_ending_a_page_is_spoken(tmp_path: Path) -> None:
    path = build_pdf(tmp_path / "year.pdf", [_scan(), _scan(), _scan()])
    last_line = (54, 40, 378, 120)  # in the page's bottom fifth
    pages = {
        0: ScannedPage(0, (_block("Her mother was born in the year (1906)", last_line),)),
        1: ScannedPage(1, (_block("and she lived to see ninety.", (54, 400, 378, 594)),)),
        2: ScannedPage(2, (_block("She never said so.", (54, 400, 378, 594)),)),
    }
    spoken = _spoken(path, ScannedText(pages))
    assert "(1906)" in spoken and "ninety" in spoken
    pages[0] = ScannedPage(0, (_block("Her mother was born in the year [16]", last_line),))
    assert "[16]" in _spoken(path, ScannedText(pages))  # no page numbers near: maybe a citation
    for index in (1, 2):
        footer = _block(f"[{16 + index}]", (200, 30, 230, 42), label=Label.PAGE_FOOTER,
                        band=Band.BOTTOM)  # fmt: skip
        pages[index] = replace(pages[index], blocks=(*pages[index].blocks, footer))
        # One page's number isn't enough to tell; two that agree are.
        assert ("[16]" in _spoken(path, ScannedText(pages))) is (index == 1)


@pytest.mark.parametrize(
    "text",
    [
        "The apparatus that we used for the trials is shown in\n"
        "Fig. 3. It consists of a lever and a weight,\nwhich we hung from the beam.",
        "The results of the trials are given in\n"
        "Table 4. They show that the lever was right,\nas we had thought.",
        "The whole frame is given on\nPlate\nXII.\nThe beam is oak.",
        # Calculus Made Easy (Gutenberg 33283), page 83, with its printed line breaks.
        "Then we must give it such a slope that\nit ascends 1 in 3; or dx will be 3 times as"
        " great as dy; as magnified in\nFig. 21. So, draw the line in Fig. 20 at this slope.",
        # After a sentence's end, the line starts a paragraph of its own.
        "The beam is oak.\nFig. 3. It consists of a lever and a weight.",
    ],
)
def test_a_line_that_starts_like_a_caption_in_a_paragraph_is_spoken(
    tmp_path: Path, text: str
) -> None:
    """On a scanned page each line the model wrote is a block of its own, so a line in the
    middle of a paragraph can start like a caption. Cleanup never leaves one out for its words
    (only a box the layout model calls a caption can be one): every word is spoken. (Found in
    review: cleanup left out "Fig. 3. It consists of a lever and a weight," and, on Calculus
    Made Easy, "Fig. 21. So, draw the line in Fig. 20 at this slope.")"""
    path = build_pdf(tmp_path / "trials.pdf", [_scan()])
    pages = {0: ScannedPage(0, (_block(text, (54, 300, 378, 500), lines=text.count("\n") + 1),))}
    assert _words(_spoken(path, ScannedText(pages))) == _words(text)


def _marks(text: str) -> str:
    """``text`` without its spaces and line breaks: every letter, number and sign, in order."""
    return "".join(text.split())


def test_a_box_the_layout_model_calls_a_caption_is_read_as_text(tmp_path: Path) -> None:
    """The layout model calls whole paragraphs captions: a proof's "Dem.—…" in Euclid
    (Gutenberg 21076), a paragraph or its last line in Calculus Made Easy and Dickson's
    algebra, a heading. And a line of a paragraph can start like a caption, so no test of a
    box's words tells a real caption from text. A box the model calls a caption is read as
    text, where it stands, whatever is in it, with captions on or off: a caption spoken is
    noise, a line left out is text lost. (Found in review: a caption box of one line that
    starts like one, "Fig. 22. So, draw the line at this slope.", or "Fig. 3. It consists of
    a lever and a weight," in the middle of a sentence, was left out.)"""
    path = build_pdf(tmp_path / "figures.pdf", [_scan()])

    def caption(text: str, box: tuple[float, float, float, float], lines: int) -> BlockText:
        return _block(text, box, label=Label.CAPTION, role=Role.CAPTION, lines=lines)

    proof = (
        "Dem.—Join AD. Since the line BF cuts the sides of the triangle ACE,\n"
        "we have AF : FC :: AD : DE."
    )
    blocks = (
        _block("The line rises to the right, and its slope is constant.", (54, 590, 378, 620)),
        caption("Fig. 21.", (200, 560, 240, 570), 1),
        caption(proof, (54, 470, 378, 550), 2),
        caption("These values we tabulate as follows:", (54, 440, 378, 452), 1),
        caption("PROP. XII.—Problem.", (150, 410, 280, 422), 1),
        caption("Fig. 22. So, draw the line at this slope.", (54, 380, 378, 392), 1),
        _block("The apparatus that we used for the trials is shown in", (54, 340, 378, 352)),
        caption("Fig. 3. It consists of a lever and a weight,", (54, 320, 378, 332), 1),
        _block("which we hung from the beam.", (54, 300, 378, 312)),
    )
    read = "\n".join(block.text for block in blocks)
    for options in (CleanupOptions(), CleanupOptions(captions=False)):
        spoken = _spoken(path, ScannedText({0: ScannedPage(0, blocks)}), options)
        assert _words(spoken) == _words(read)
        assert _marks(spoken) == _marks(read)
    # A label alone in its box, under a paragraph, is read too.
    for alone in ((blocks[0], blocks[1]), (blocks[0], blocks[5])):
        spoken = _spoken(path, ScannedText({0: ScannedPage(0, alone)}))
        assert _marks(spoken) == _marks("\n".join(block.text for block in alone))


# Calculus Made Easy (Gutenberg 33283), page 68: a list of equations set under "…as follows:".
_EQUATIONS = (
    "distance x,\nvelocity v = ˙x,\nacceleration a = ˙v = ¨x,\nforce f = mv˙ = mx¨,\n"
    "work w = x × mx¨."
)


def test_a_box_the_layout_model_calls_a_table_is_read_as_text(tmp_path: Path) -> None:
    """The layout model called a play's dialogue a table, and a notice, a proof's lines and a
    list of equations (Calculus Made Easy's, with no number in it). No test of a box's words
    tells a table of numbers from text set in symbols ("Let a = 3, / b = 4, c = 5"). A box
    the model calls a table is read as text, where it stands, whatever is in it, with tables
    on or off: a table spoken is noise, a line left out is text lost. (Found in review: the
    list of equations, and "Let a = 3, / b = 4, c = 5", were left out.)"""
    path = build_pdf(tmp_path / "tables.pdf", [_scan()])

    def table(text: str, box: tuple[float, float, float, float]) -> BlockText:
        return _block(text, box, label=Label.TABLE, role=Role.TABLE, lines=len(text.split("\n")))

    dialogue = (
        "MARCELLUS. Peace, break thee off; look where it comes\nagain!\n"
        "BERNARDO. In the same figure, like the King that's dead."
    )
    blocks = (
        _block("Enter the Ghost.", (54, 590, 378, 620)),
        table(dialogue, (54, 520, 378, 580)),
        table("x 0 1 2 3 4 5\ny 7 4 3 4 7 12", (100, 480, 330, 510)),
        table(
            "ABAC Attribute Based Access Control\nAAL Authenticator Assurance Level",
            (54, 440, 378, 470),
        ),
        _block("We may write the equations as follows:", (54, 410, 378, 422)),
        table(_EQUATIONS, (100, 330, 330, 400)),
        _block("And so on. For the sides,", (54, 300, 378, 312)),
        table("Let a = 3,\nb = 4, c = 5", (100, 260, 330, 290)),
        _block("and the triangle has a right angle.", (54, 230, 378, 242)),
    )
    read = "\n".join(block.text for block in blocks)
    for options in (CleanupOptions(), CleanupOptions(tables=False)):
        spoken = _spoken(path, ScannedText({0: ScannedPage(0, blocks)}), options)
        assert _words(spoken) == _words(read)
        assert _marks(spoken) == _marks(read)
    spoken = _spoken(path, ScannedText({0: ScannedPage(0, blocks)}))
    assert "MARCELLUS. Peace, break thee off; look where it comes again!" in spoken
    assert "For the sides,\nLet a = 3, b = 4, c = 5 and the triangle has a right angle." in spoken


def test_calculus_made_easy_s_list_of_equations_is_spoken_in_its_place(tmp_path: Path) -> None:
    """Calculus Made Easy (Gutenberg 33283), page 68, in Heron's real boxes, with the PDF's
    own text standing in for the OCR model's. Heron called the list of equations under
    "…as follows:" a table (0.84), so cleanup left the whole list out: "…as follows: /
    Examples.". Every word and sign of it is spoken now, in its place."""
    path = build_pdf(tmp_path / "calculus.pdf", [_scan()])
    intro = (
        "Adopting this fluxional notation we may write the mechanical equa-\n"
        "tions considered in the paragraphs above, as follows:"
    )
    after = "Examples.\n(1) A body moves so that the distance x (in feet), which it travels"
    blocks = (
        _block(intro, (35.4, 225.8, 395.7, 534.8), lines=2, line_height=8.5),
        _block(
            _EQUATIONS,
            (123.8, 119.2, 306.3, 213.8),
            label=Label.TABLE,
            role=Role.TABLE,
            lines=5,
            line_height=5.5,
        ),
        _block(after, (35.4, 30.6, 396.2, 99.8), lines=2, line_height=8.5),
    )
    spoken = _spoken(path, ScannedText({0: ScannedPage(0, blocks)}))
    assert spoken == (
        "Adopting this fluxional notation we may write the mechanical equations considered in"
        " the paragraphs above, as follows: distance x, velocity v = ˙x, acceleration a = ˙v ="
        " ¨x, force f = mv˙ = mx¨, work w = x × mx¨.\n"
        "Examples.\n"
        "(1) A body moves so that the distance x (in feet), which it travels"
    )


@pytest.mark.parametrize("label", list(Label))
@pytest.mark.parametrize(
    "text",
    ["Fig. 21.", "x 0 1 2 3\ny 7 4 3 4", "Fig. 3. It consists of a lever,\nwhich we hung."],
    ids=["label", "numbers", "sentence"],
)
def test_no_block_of_a_scanned_page_is_a_caption_or_a_table(label: Label, text: str) -> None:
    """Whatever the layout model called a box, and whatever is in it, no block the OCR reader
    makes of it is a caption or a table, which cleanup would leave out, and every line of it
    is in the blocks. A header or footer box is a header or footer line (cleanup removes it
    only if it's a page number or repeats)."""
    band = {Label.PAGE_HEADER: Band.TOP, Label.PAGE_FOOTER: Band.BOTTOM}.get(label)
    role = Role.BODY if band is not None else label_role(label)
    lines = text.count("\n") + 1
    box = _block(text, label=label, role=role, band=band, lines=lines)
    built = page_blocks(ScannedPage(0, (box,)), PAGE_HEIGHT)
    assert [line.text for block in built for line in block.lines] == text.split("\n")
    assert not {block.role for block in built} & {Role.CAPTION, Role.TABLE}


def test_a_contents_list_is_marked_for_cleanup() -> None:
    contents = _block("Contents\nThe Gift of the Magi 15", label=Label.DOCUMENT_INDEX)
    blocks = page_blocks(ScannedPage(2, (contents, _block("Della."))), PAGE_HEIGHT)
    assert [(block.document_index, block.role) for block in blocks] == [
        (True, Role.BODY),
        (True, Role.BODY),
        (False, Role.BODY),
    ]
    planned, _ = plan_page([Region(Label.DOCUMENT_INDEX, 0.9, 54, 100, 378, 500)])
    assert planned[0].role is Role.BODY
