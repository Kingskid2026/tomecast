"""Running heads, page numbers and chapter titles in PDFs, whatever size they're set in: what's
printed on every page is left out, and what the book says once is read once.

The text is from "The Gift of the Magi" (O. Henry, 1905) and the titles from other
public-domain books. Every test checks that the text itself is read whole.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from pdf_factory import (
    BODY_SIZE,
    MARGIN,
    PAGE_HEIGHT,
    PAGE_WIDTH,
    SAMPLE_CHAPTERS,
    Bookmark,
    PageBuilder,
    build_pdf,
    plain,
    wrap,
)

from tomecast.book import Book
from tomecast.cleanup import clean
from tomecast.readers.pdf import read_pdf

TEXT = [plain(paragraph) for _, paragraphs in SAMPLE_CHAPTERS for paragraph in paragraphs]
HEAD_Y = PAGE_HEIGHT - 32
WIDE = "The Strange Case of Dr. Jekyll and Mr. Hyde and Other Tales"

type Furnish = Callable[[PageBuilder, int], object]


def flow(
    furnish: Furnish, text: Sequence[str] = TEXT, *, lines: int = 8, title: str = ""
) -> list[PageBuilder]:
    """``text`` over pages of ``lines`` lines, so sentences run on from page to page. The first
    opens with ``title``, and ``furnish`` sets each page's head or foot (its number is from 1)."""
    pages: list[PageBuilder] = []
    set_lines = [
        (line, 18.0 if number == 0 else 0.0)
        for paragraph in text
        for number, line in enumerate(wrap(paragraph, 60))
    ]
    for start in range(0, len(set_lines), lines):
        page = PageBuilder()
        if title and not start:
            page.heading(title)
        for line, indent in set_lines[start : start + lines]:
            page.line(line, indent=indent)
        pages.append(page)
        furnish(page, len(pages))
    return pages


def read(path: Path, pages: Sequence[PageBuilder], **options: object) -> Book:
    return read_pdf(build_pdf(path / "book.pdf", [page.page for page in pages], **options))  # type: ignore[arg-type]


def spoken(book: Book) -> list[tuple[str, str]]:
    """Each chapter's title and text, as they're read aloud."""
    return [(c.title, " ".join(c.paragraphs)) for c in clean(book).book.chapters]


def centred(page: PageBuilder, text: str, *, size: float, y: float | None = None) -> None:
    page.line(text, size=size, y=y, x=PAGE_WIDTH / 2 - len(text) * size * 0.24)


# --- Page numbers and running heads -----------------------------------------------------------


@pytest.mark.parametrize("size", [12.4, 13, 14, 18])
@pytest.mark.parametrize("place", ["foot", "top"])
@pytest.mark.parametrize("form", ["{}", "- {} -", "[{}]"])
def test_a_page_number_bigger_than_the_text_is_left_out(
    tmp_path: Path, size: float, place: str, form: str
) -> None:
    """A page number set bigger than the body isn't a heading on every page: it counts up with
    the pages, and at the top, sentences run on under it."""

    def number(page: PageBuilder, count: int) -> None:
        text = form.format(count + 6)
        page.footer(text, size=size) if place == "foot" else page.header(text, size=size)

    book = read(tmp_path, flow(number, title="The Comb"))

    assert spoken(book) == [("The Comb", " ".join(TEXT))]


def test_page_numbers_in_lowercase_roman_numerals_count_too(tmp_path: Path) -> None:
    numerals = ["v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv"]
    pages = flow(lambda page, n: page.footer(numerals[n], size=14), title="Preface")

    assert spoken(read(tmp_path, pages)) == [("Preface", " ".join(TEXT))]


def test_a_section_number_over_a_big_page_number_is_read(tmp_path: Path) -> None:
    """Each page's section number at its top doesn't make the number at its foot text."""
    pages = []
    for number, numeral in enumerate(("I", "II", "III", "IV")):
        page = PageBuilder()
        page.line(numeral, x=PAGE_WIDTH / 2).gap(14).paragraph(wrap(TEXT[number], 60))
        pages.append(page.footer(str(number + 1), size=14))

    assert spoken(read(tmp_path, pages)) == [
        ("", " ".join(f"{n} {t}" for n, t in zip(("I", "II", "III", "IV"), TEXT, strict=False)))
    ]


@pytest.mark.parametrize(
    ("head", "size"),
    [
        ("The Gift of the Magi", 12.4),  # over 1.1 times the body
        ("The Gift of the Magi", 13),  # over 1.15 times: a heading's size
        ("The Gift of the Magi", 14),  # over 1.25 times: a chapter title's size
        (WIDE, 11),  # wider than 60% of the text
        (WIDE, 13),
    ],
)
@pytest.mark.parametrize("form", ["{head}", "{head} {n}", "{head} | {n}", "{n} {head}", "sides"])
def test_a_big_or_wide_running_head_is_left_out(
    tmp_path: Path, head: str, size: float, form: str
) -> None:
    """A running head is one whatever its size or width, with no page number or with one a
    word space from it, at either end or at the outer margin of each page. The sentences and
    words it cut are put back together."""

    def furnish(page: PageBuilder, n: int) -> None:
        text = ("{n} {head}" if n % 2 else "{head} {n}") if form == "sides" else form
        centred(page, text.format(head=head, n=n), size=size, y=HEAD_Y)

    title_page = PageBuilder(top=PAGE_HEIGHT - 200)
    title_page.heading(head, size=24)
    book = read(tmp_path, [title_page, *flow(furnish, title="The Comb")])

    chapters = spoken(book)
    assert chapters[-1] == ("The Comb", " ".join(TEXT))
    assert [title for title, text in chapters[:-1] if not text] == [head]  # the title page's


def test_a_wide_running_foot_is_left_out(tmp_path: Path) -> None:
    pages = flow(lambda page, n: centred(page, f"{WIDE} {n}", size=11, y=30), title="The Comb")

    assert spoken(read(tmp_path, pages)) == [("The Comb", " ".join(TEXT))]


@pytest.mark.parametrize("size", [11, 14])
def test_running_heads_on_facing_pages_that_change_with_the_chapter(
    tmp_path: Path, size: float
) -> None:
    """The book's title on left-hand pages and the chapter's on right-hand ones: both are left
    out, and each chapter's title is read once, from its first page."""
    titles = ("The Adventure of the Speckled Band by Dr. John Watson", "The Red-Headed League")
    pages: list[PageBuilder] = []
    for title in titles:

        def furnish(page: PageBuilder, n: int, title: str = title) -> None:
            if n > 1:  # a chapter's first page has no head
                centred(page, title if n % 2 else WIDE, size=size, y=HEAD_Y)

        pages += flow(furnish, lines=6, title=title)
    front = PageBuilder(top=PAGE_HEIGHT - 200)
    front.heading(WIDE, size=22)

    chapters = spoken(read(tmp_path, [front, *pages]))

    text = " ".join(TEXT)
    assert chapters == [(f"{WIDE}. {titles[0]}", text), (titles[1], text)]


def test_a_head_that_is_the_only_title_is_read_once(tmp_path: Path) -> None:
    """With the title nowhere but in the big head of every page, the first page's is read, and
    the rest are left out: the title isn't lost."""
    pages = flow(lambda page, n: page.header("The Gift of the Magi", size=14))

    assert spoken(read(tmp_path, pages)) == [("The Gift of the Magi", " ".join(TEXT))]


def test_a_chapter_line_repeated_as_the_running_head_starts_one_chapter(tmp_path: Path) -> None:
    pages = flow(
        lambda page, n: page.header("CHAPTER I.", size=11) if n > 1 else None, title="CHAPTER I."
    )

    assert spoken(read(tmp_path, pages)) == [("CHAPTER I.", " ".join(TEXT))]


def test_the_text_under_a_wide_head_keeps_its_order(tmp_path: Path) -> None:
    """On a short last page of loosely justified lines, a wide head can be all that keeps the
    wide word gaps from looking like a gutter between two columns. It comes out, and the text
    is read as it was, line by line."""
    head = "THE BRIEF DEBUT OF TILDY"
    pages = flow(lambda page, n: centred(page, head, size=14, y=HEAD_Y), title="The Comb")
    last = PageBuilder()
    centred(last, head, size=14, y=HEAD_Y)
    rows = [
        [(0, "her; and the red hand groped among the butter chips till")],
        [(0, "Don't you fret, said she"), (155, "who did not know all")],
        [(0, "That turnip-faced one"), (155, "is not worth it, he is")],
        [(0, "not a gentleman, or if"), (155, "he was he would not")],
        [(0, "have stood there by the door and then have apologised.")],
    ]
    count = [sum(len(text.replace(" ", "")) for _, text in row) for row in rows]
    assert count[0] + count[-1] < sum(count[1:-1]) < count[0] + count[-1] + len(head) - 4
    for row in rows:
        for at, text in row:
            last.line(text, x=MARGIN + at, y=last.y)
        last.gap(14)
    title_page = PageBuilder(top=PAGE_HEIGHT - 200)
    title_page.heading(head, size=24)

    text = " ".join(text for _, text in spoken(read(tmp_path, [title_page, *pages, last])))

    assert text.endswith(" ".join(" ".join(text for _, text in row) for row in rows))


# --- Text at the top of a page ----------------------------------------------------------------


def test_big_chapter_titles_at_the_tops_of_pages_stay_chapters(tmp_path: Path) -> None:
    """A line that doesn't repeat is a title, over a head that does: the head is over the
    chapters' other pages too, though no sentence runs on under it."""
    titles = ["The Comb", "The Watch-Chain", "The Pier-Glass"]
    text = (TEXT * 2)[:9]
    pages = []
    for number in range(9):
        page = PageBuilder().header("The Gift of the Magi", size=14)
        if number % 3 == 0:
            page.heading(titles[number // 3], size=16)
        page.paragraph(wrap(text[number], 60))
        pages.append(page.footer(str(number + 1), size=14))

    chapters = spoken(read(tmp_path, pages))

    assert [title for title, _ in chapters] == ["The Gift of the Magi. The Comb", *titles[1:]]
    assert [said for _, said in chapters] == [" ".join(text[n : n + 3]) for n in (0, 3, 6)]


def chapters_of(
    titles: Sequence[str], lengths: Sequence[int], *, size: float, sink: float = 0
) -> tuple[list[PageBuilder], list[tuple[str, str]]]:
    """Chapters that start on new pages under their titles, each ``lengths`` pages long in
    turn, with sentences that run on from page to page in a chapter; and how they're read."""
    pages: list[PageBuilder] = []
    said: list[tuple[str, str]] = []
    lines = wrap(" ".join(TEXT), 60)
    for number, title in enumerate(titles):
        length = lengths[number % len(lengths)]
        text = [line for n in range(length) for line in lines[8 * n : 8 * n + 8]]
        text[-1] = "and that was that."
        for start in range(0, len(text), 8):
            page = PageBuilder()
            if not start:
                page.gap(sink).heading(title, size=size)
            for line in text[start : start + 8]:
                page.line(line)
            pages.append(page.footer(str(len(pages) + 1)))
        said.append((title, plain(" ".join(text))))
    return pages, said


@pytest.mark.parametrize(
    ("titles", "lengths"),
    [
        (["Morning", "Evening"] * 5, [1]),
        (["The Comb", "Exercises", "The Watch", "Exercises", "The Chain", "Exercises"], [3, 1]),
        (["Alice", "Ben", "Alice", "Clara", "Alice", "Ben", "Alice", "Clara"], [1]),
        (["Alice", "Ben", "Alice", "Clara", "Alice", "Ben", "Alice", "Clara"], [2, 1, 1]),
        (["Alice", "Ben", "Alice", "Clara", "Alice", "Ben", "Alice", "Clara"], [2]),
        (["Untitled"] * 4 + ["Ode"] + ["Untitled"] * 3, [1]),
    ],
)
@pytest.mark.parametrize(("size", "sink"), [(18, 0), (18, 40), (14, 0), (13, 0)])
def test_chapter_titles_that_come_back_on_nearby_pages_are_read(
    tmp_path: Path, titles: list[str], lengths: list[int], size: float, sink: float
) -> None:
    """The same title over every few pages isn't a running head: no sentence runs on under
    it. So each is read, over its own text."""
    pages, said = chapters_of(titles, lengths, size=size, sink=sink)

    book = clean(read(tmp_path, pages))

    if size >= 1.25 * BODY_SIZE:  # a chapter title's size
        assert [(c.title, " ".join(c.paragraphs)) for c in book.book.chapters] == said
    else:
        text = " ".join(" ".join(c.paragraphs) for c in book.book.chapters)
        assert text == " ".join(f"{title} {text}" for title, text in said)
    assert {removed.text for removed in book.removed} == {str(n + 1) for n in range(len(pages))}


@pytest.mark.parametrize("title", ["Untitled", "{}"])
def test_poems_with_no_stops_keep_their_titles(tmp_path: Path, title: str) -> None:
    """A poem that ends in its longest line with no stop, before one that starts in lowercase,
    looks like a sentence that runs on. It ends partway down its page, though, and isn't as
    wide as prose."""
    lines = [
        "of the first three heavens is its home",
        "and there is no frigate like a book",
        "to take us lands away nor any coursers",
        "like a page of prancing poetry so far away",
    ]
    pages, said = [], []
    for number in range(8):
        poem = lines[number % 3 :]
        page = PageBuilder().heading(title.format(number + 1), size=16)
        for line in poem:
            page.line(line)
        pages.append(page)
        said.append((title.format(number + 1), " ".join(poem)))

    assert spoken(read(tmp_path, pages)) == said


def test_a_narrators_name_that_returns_in_the_running_head_is_read_again(tmp_path: Path) -> None:
    """Chapters titled only by the head of each of their pages: the first of a chapter's heads
    is its title, also when an earlier chapter had the same one."""
    names = ["Alice", "Ben", "Alice", "Clara", "Alice"]
    pages: list[PageBuilder] = []
    for name in names:
        pages += flow(lambda page, _, name=name: page.header(name, size=14), TEXT[:3], lines=6)  # type: ignore[misc]

    assert spoken(read(tmp_path, pages)) == [(name, " ".join(TEXT[:3])) for name in names]


def test_a_head_on_a_few_pages_is_known_by_the_other_heads(tmp_path: Path) -> None:
    """A story's head may be on three pages where every page ends a sentence. It's set as the
    heads that sentences run on under are, so it's a head too."""
    first = flow(
        lambda page, _: page.header("The Comb of Della", size=14), title="The Comb of Della"
    )
    second = []
    for number in range(4):
        page = PageBuilder()
        page.header("The Watch of Jim", size=14) if number else page.heading("The Watch of Jim")
        second.append(page.paragraph(wrap(TEXT[number], 60)))

    assert spoken(read(tmp_path, [*first, *second])) == [
        ("The Comb of Della", " ".join(TEXT)), ("The Watch of Jim", " ".join(TEXT[:4])),
    ]  # fmt: skip


def test_a_wide_line_that_opens_page_after_page_is_read(tmp_path: Path) -> None:
    """Letters a page each that start with the same words, with a space under them."""
    opening = "My dear Sister Anne, and all the family at home in Boston,"
    pages = [
        PageBuilder().line(opening).gap(16).paragraph(wrap(text, 60)).footer(str(number + 1))
        for number, text in enumerate(TEXT[:6])
    ]

    text = " ".join(text for _, text in spoken(read(tmp_path, pages)))

    assert text == " ".join(f"{opening} {text}" for text in TEXT[:6])


def test_a_title_with_its_number_set_far_from_it_is_read(tmp_path: Path) -> None:
    """ "Day     1", "Day     2": a wide gap doesn't make the number the page's."""
    pages = []
    for number, text in enumerate(TEXT[:6]):
        page = PageBuilder()
        page.line("Day", size=16, y=page.y, x=60).line(str(number + 1), size=16, x=110)
        pages.append(page.gap(16).paragraph(wrap(text, 60)))

    assert spoken(read(tmp_path, pages)) == [(f"Day {n + 1}", TEXT[n]) for n in range(6)]


@pytest.mark.parametrize("title", ["Day {}", "Chapter {}", "Sonnet {}", "{}", "{} A Poem"])
@pytest.mark.parametrize("numbered", [False, True])
def test_numbered_titles_one_to_a_page_are_read(tmp_path: Path, title: str, numbered: bool) -> None:
    """Titles with a number that happens to count up with the pages ("Day 1", "Day 2") aren't
    a running head and its page number: no sentence runs on under them."""
    pages = []
    for number in range(6):
        page = PageBuilder()
        page.heading(title.format(number + 1), size=16).paragraph(wrap(TEXT[number], 60))
        pages.append(page.footer(str(number + 1)) if numbered else page)

    chapters = spoken(read(tmp_path, pages))

    assert [found for found, _ in chapters] == [title.format(n + 1) for n in range(6)]
    assert [text for _, text in chapters] == TEXT[:6]


@pytest.mark.parametrize("pages_with", [3, 5])
def test_pages_whose_text_starts_with_the_same_words_are_read(
    tmp_path: Path, pages_with: int
) -> None:
    """A refrain at the top of the text, with space under it, on pages next to each other: it's
    where the other pages' text starts, so it isn't a running head."""
    refrain = "Three times Della counted it, and three times it came to the same."
    pages = []
    for number in range(10):
        page = PageBuilder()
        if number < pages_with:
            page.line(refrain).gap(16)
        page.paragraph(wrap(TEXT[number % len(TEXT)], 60))
        pages.append(page.footer(str(number + 1)))

    text = " ".join(text for _, text in spoken(read(tmp_path, pages)))

    assert text.count(refrain) == pages_with
    assert text.replace(f"{refrain} ", "") == " ".join(TEXT[n % len(TEXT)] for n in range(10))


def test_one_line_paragraphs_set_apart_alike_are_read(tmp_path: Path) -> None:
    """Paragraphs of a line each with space between them, as web pages are printed: the first
    on each page is the same, and no further from the next than the others are."""
    lines = ["Della counted it, and counted it once more, by the old gas light."]
    lines += [text.split(". ")[0][:60].rsplit(" ", 1)[0] + "." for text in TEXT[:5]]
    pages = []
    for _ in range(6):
        page = PageBuilder()
        for line in lines:
            page.line(line).gap(14)
        pages.append(page)

    assert " ".join(text for _, text in spoken(read(tmp_path, pages))) == " ".join(lines * 6)


def test_the_same_heading_in_each_chapter_is_read(tmp_path: Path) -> None:
    """ "Notes" at the top of a page now and then isn't a running head."""
    pages = []
    for number in range(18):
        page = PageBuilder()
        if number % 6 == 0:
            page.heading("Exercises", size=16)
        page.paragraph(wrap(TEXT[number % len(TEXT)], 60))
        pages.append(page.footer(str(number + 1)))

    chapters = spoken(read(tmp_path, pages))

    assert [title for title, _ in chapters] == ["Exercises"] * 3
    assert " ".join(text for _, text in chapters) == " ".join(
        TEXT[n % len(TEXT)] for n in range(18)
    )


# --- Titles that wrap, and notes on titles ----------------------------------------------------


@pytest.mark.parametrize(
    ("lines", "title"),
    [
        (["The Adventure of the", "Speckled Band"], "The Adventure of the Speckled Band"),
        (["CHAPTER I. Down the Rabbit-", "Hole"], "CHAPTER I. Down the Rabbit-Hole"),
        (["The Remarkable Experi-", "ment of Dr. Heidegger"],
         "The Remarkable Experiment of Dr. Heidegger"),
        (["Of the Four Million", "and What Della Did", "With Her Hair"],
         "Of the Four Million and What Della Did With Her Hair"),
        # A number over its title is a part of its own, and so is a byline.
        (["CHAPTER I", "Down the Rabbit-Hole"], "CHAPTER I. Down the Rabbit-Hole"),
        (["CHAPTER THE FIRST", "The Rabbit-", "Hole"], "CHAPTER THE FIRST. The Rabbit-Hole"),
        (["IV", "The Rabbit Sends in", "a Little Bill"], "IV. The Rabbit Sends in a Little Bill"),
        (["Act I, Scene 2", "A Street in Rome"], "Act I, Scene 2. A Street in Rome"),
        (["The Gift of the Magi", "By O. Henry"], "The Gift of the Magi. By O. Henry"),
        (["Prologue", "The Comb"], "Prologue. The Comb"),
        (["EPILOGUE", "THE WATCH"], "EPILOGUE. THE WATCH"),
        (["PRAYER", "The Chaplain Offered It"], "PRAYER. The Chaplain Offered It"),
        (["THE LOBSTER QUADRILLE", "Will You Dance?"], "THE LOBSTER QUADRILLE. Will You Dance?"),
        (["Who Stole the Tarts?", "Alice in Court"], "Who Stole the Tarts? Alice in Court"),
    ],
)  # fmt: skip
def test_a_centred_title_that_wraps_is_one_title(
    tmp_path: Path, lines: list[str], title: str
) -> None:
    page = PageBuilder()
    for line in lines:
        centred(page, line, size=18)
    page.gap(16).paragraph(wrap(TEXT[1], 60))

    assert spoken(read(tmp_path, [page])) == [(title, TEXT[1])]


@pytest.mark.parametrize(("size", "gap"), [(14.5, 0), (18, 16)])
def test_a_subtitle_is_a_part_of_its_own(tmp_path: Path, size: float, gap: float) -> None:
    """A line in smaller type under a title, or set apart from it, isn't the title wrapped."""
    page = PageBuilder()
    centred(page, "The Voyage Out", size=18)
    page.gap(gap)
    centred(page, "Being an Account of It", size=size)
    page.gap(16).paragraph(wrap(TEXT[1], 60))

    assert spoken(read(tmp_path, [page])) == [("The Voyage Out. Being an Account of It", TEXT[1])]


@pytest.mark.parametrize("bookmarks", [False, True])
@pytest.mark.parametrize(
    ("heading", "title"),
    [
        ("The Comb^1^", "The Comb"),
        ("The War of 1812^1^", "The War of 1812"),
        ("The Comb.^*^", "The Comb."),
        ("The Comb^1^ and the Chain", "The Comb and the Chain"),
        ("The Chain^a^", "The Chain"),
    ],
)
def test_a_note_on_a_title_is_no_part_of_it(
    tmp_path: Path, heading: str, title: str, bookmarks: bool
) -> None:
    """The number of a note on a chapter's title isn't read with it, with bookmarks or without,
    and the note is still a note."""
    pages = []
    mark = heading.split("^")[1]
    for _ in range(2):
        page = PageBuilder()
        page.heading(heading).paragraph(wrap(TEXT[1], 60))
        page.footnotes([f"^{mark}^ A note on the title."])
        pages.append(page)
    outline = [Bookmark(title, 0), Bookmark(title, 1)] if bookmarks else []

    result = clean(read(tmp_path, pages, outline=outline))

    assert [(c.title, c.paragraphs) for c in result.book.chapters] == [(title, (TEXT[1],))] * 2
    assert [r.text for r in result.removed if r.rule == "footnotes"] == ["A note on the title."] * 2


def test_a_title_with_only_the_note_on_it_is_read(tmp_path: Path) -> None:
    """A part's title page with a note at its foot isn't a section of notes."""
    part = PageBuilder()
    part.heading("Part One^1^").footnotes(["^1^ A note on the part."])
    pages = [part]
    for number, title in enumerate(("The Comb", "The Watch")):
        pages.append(PageBuilder().heading(title).paragraph(wrap(TEXT[number], 60)))

    assert [title for title, _ in spoken(read(tmp_path, [pages[1], *pages]))] == [
        "The Comb", "Part One", "The Comb", "The Watch",
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("heading", "title"),
    [
        ("The Square of x^2^", "The Square of x^2"),  # a power
        ("Einstein and E = mc^2^", "Einstein and E = mc2"),
        ("The Chi^2^ Test", "The Chi2 Test"),  # not at the end, and no note has it
        ("The A^*^ Search", "The A* Search"),
        ("^14^C Dating", "14C Dating"),
        ("The Fall of the House of M^c^Coy", "The Fall of the House of McCoy"),  # a letter
        ("D^r^ Jekyll and M^r^ Hyde", "Dr Jekyll and Mr Hyde"),
        ("Paris au XIX^e^ siècle", "Paris au XIXe siècle"),
        ("Symphony N^o^ 5", "Symphony No 5"),
        ("Y^e^ Olde Shoppe", "Ye Olde Shoppe"),
        ("The Letters of Geo^e^", "The Letters of Geoe"),
    ],
)
def test_a_raised_part_of_a_title_that_is_no_note_stays(
    tmp_path: Path, heading: str, title: str
) -> None:
    page = PageBuilder()
    page.heading(heading).paragraph(wrap(TEXT[1], 60))

    assert read(tmp_path, [page]).chapters[0].title == title


def test_a_raised_letter_that_ends_an_abbreviation_is_read(tmp_path: Path) -> None:
    """In a title or in the text, a raised letter is a note's marker if a note on the page has
    it for its label, and else the end of the abbreviation it's on."""
    text = "The good M^r^ Darcy^d^ wrote to S^t^ Ives in the XVIII^e^ siècle, N^o^ 5, by M^c^Coy."
    page = PageBuilder()
    page.heading("M^r^ Darcy^d^ at S^t^ Ives").paragraph(wrap(text, 60))
    page.footnotes(["^d^ A note on the man."])

    result = clean(read(tmp_path, [page]))

    assert [(c.title, c.paragraphs) for c in result.book.chapters] == [
        ("Mr Darcy at St Ives",
         ("The good Mr Darcy wrote to St Ives in the XVIIIe siècle, No 5, by McCoy.",)),
    ]  # fmt: skip
    assert ("footnotes", "A note on the man.") in [(r.rule, r.text) for r in result.removed]


def test_the_text_is_set_in_the_body_size() -> None:
    """The sizes above are measured against the factory's body text."""
    assert (BODY_SIZE, MARGIN) == (11.0, 54.0)
