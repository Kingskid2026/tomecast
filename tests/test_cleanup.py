"""The cleanup rules on their own, for any format: line joining, furniture, links, captions,
footnotes, and front and back matter."""

from __future__ import annotations

import dataclasses
import re
import textwrap
import time
from collections.abc import Iterable
from itertools import cycle, islice, product
from pathlib import Path

import pytest
from epub_factory import NavPoint, Page, build_epub
from format_factory import build_docx, fb2_document

from tomecast.book import MARKER_END, MARKER_START, Band, Block, Book, Chapter, RawChapter, Role
from tomecast.chunking import split_sentences
from tomecast.cleanup import (
    ENTRY_WORDS,
    FRONT_MATTER_WORDS,
    SHORT_SECTION_WORDS,
    CleanupOptions,
    CleanupResult,
    Footnotes,
    Matter,
    clean,
    find_matter,
    is_caption,
    is_chapter_heading,
    is_numbered_chapter,
    is_page_number,
    join_lines,
    matter_by_chapter,
    reads_as_index,
    spoken_by_chapter,
)
from tomecast.convert import plan_chunks
from tomecast.gui.models import display_title
from tomecast.readers import read_book, read_html

WORDS_200 = " ".join(["word"] * 199) + " end."

_COLOURS = ("amber", "grey", "green", "silver", "russet", "pale", "dark", "golden")
_THINGS = ("lamp", "gate", "boat", "hedge", "chimney", "orchard", "bridge", "mill")
_PLACES = ("river", "church", "market", "harbour", "station", "common", "moor", "lane")


def _book(*chapters: tuple[str, tuple[str, ...]], title: str = "A Book") -> Book:
    return Book(title, (), "en", tuple(Chapter(t, p) for t, p in chapters))


def _prose(name: str, paragraphs: int) -> tuple[str, ...]:
    """Made-up paragraphs of prose, about 75 words each, every sentence different."""
    scenes = product(_COLOURS, _THINGS, _PLACES)
    return tuple(
        " ".join(
            f"{name} saw the {colour} {thing} by the {place}, and the evening went quietly on."
            for colour, thing, place in islice(scenes, 5)
        )
        for _ in range(paragraphs)
    )


def _words_of(paragraphs: tuple[str, ...]) -> int:
    return sum(len(paragraph.split()) for paragraph in paragraphs)


def _assert_kept(book: Book, *paragraphs: str) -> None:
    """Every sentence of ``paragraphs`` is in a chapter that cleanup keeps."""
    result = clean(book)
    kept = " ".join(p for i in result.kept for p in result.book.chapters[i].paragraphs)
    for paragraph in paragraphs:
        for sentence in split_sentences(paragraph):
            assert sentence in kept


def _marked(text: str) -> str:
    """``"Della^1^"`` with the reader's marker brackets instead of carets."""
    parts = text.split("^")
    return "".join(
        f"{MARKER_START}{part}{MARKER_END}" if index % 2 else part
        for index, part in enumerate(parts)
    )


# --- Joining lines -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lines", "joined"),
    [
        (["One dollar and", "eighty-seven cents."], "One dollar and eighty-seven cents."),
        (["sixty cents of it was in pen-", "nies."], "sixty cents of it was in pennies."),
        (["the Anglo-", "Saxon way"], "the Anglo-Saxon way"),
        (["one dollar and eighty-", "seven cents"], "one dollar and eighty-seven cents"),
        (["a self-", "made man"], "a self-made man"),
        (["sterling—", "something fine"], "sterling—something fine"),
        (["the pier­", "glass"], "the pierglass"),
        (["page 1-", "12"], "page 1-12"),
        (["  spaced  ", "", " out "], "spaced out"),
        (["a soft­hyphen inside"], "a softhyphen inside"),
        # Typesetters break ordinary words after "ex", "pre", "new" and the like.
        (
            ["Thanks to ex-", "periment, and the pre-", "vious work of New-", "ton"],
            "Thanks to experiment, and the previous work of Newton",
        ),
        (["the great-", "est of all"], "the greatest of all"),
        (["in the mid-", "dle"], "in the middle"),
        (["a long-", "talked-of plan"], "a long-talked-of plan"),
        (["a well-", "known face"], "a well-known face"),
        (["twenty-", "five self-", "taught men"], "twenty-five self-taught men"),
        # After a word that has a hyphen already, the hyphen at the line end is its own.
        (["his father-in-", "law"], "his father-in-law"),
        (["the jack-in-the-", "box"], "the jack-in-the-box"),
    ],
)
def test_lines_join_into_a_paragraph(lines: list[str], joined: str) -> None:
    assert join_lines(lines) == joined


@pytest.mark.parametrize(
    ("lines", "joined"),
    [
        (["his ex-", "wife"], "his ex-wife"),  # "wife" is a word of its own
        (["a pre-", "war house"], "a pre-war house"),
        (["his father-", "in-law"], "his father-in-law"),  # printed so elsewhere
        (["a right-", "angled corner"], "a right-angled corner"),
        (["it co-", "operates"], "it cooperates"),  # printed whole elsewhere
    ],
)
def test_the_books_own_words_decide_how_a_split_word_joins(lines: list[str], joined: str) -> None:
    words = frozenset({"wife", "war", "father-in-law", "right-angled", "cooperates"})
    assert join_lines(lines, words) == joined


@pytest.mark.parametrize(
    ("lines", "joined"),
    [
        (["his father-in-", "law"], "his father-in-law"),  # "law" is a word of its own
        (["an up-to-", "date map"], "an up-to-date map"),
        (["a self-in-", "dulgent man"], "a self-indulgent man"),  # the book prints "indulgent"
        (["a well-ac-", "quainted man"], "a well-acquainted man"),
        (["a self-con-", "fident air"], "a self-confident air"),  # "fident" is no word
    ],
)
def test_a_split_after_a_compound_joins_by_the_books_words(lines: list[str], joined: str) -> None:
    words = frozenset({"law", "date", "map", "man", "indulgent", "acquainted", "air"})
    assert join_lines(lines, words) == joined


def test_split_words_join_as_the_book_prints_them_elsewhere() -> None:
    """A book with pages is rebuilt with its own spelling: "right-angled" and "Newton" are
    printed whole elsewhere in it, and nothing else changes."""
    blocks = (
        Block(("The right-angled triangle that Newton drew", "was the first of many."), page=0),
        Block(("Then a right-", "angled one, which New-", "ton drew, ex-", "plained it."), page=1),
    )
    book = Book("B", (), None, (), raw=(RawChapter("One", blocks),))

    assert clean(book).book.chapters[0].paragraphs == (
        "The right-angled triangle that Newton drew was the first of many.",
        "Then a right-angled one, which Newton drew, explained it.",
    )


def test_the_books_words_are_only_collected_when_a_line_ends_in_a_hyphen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Collecting the book's words reads all of it, and the window cleans the book again on
    every switch change, so a book with no split words (most EPUBs) doesn't collect them. A
    dash typed as "--" at a line end splits no word."""
    from tomecast import cleanup

    collected: list[int] = []

    def book_words(raw: Iterable[RawChapter]) -> frozenset[str]:
        collected.append(1)
        return real_book_words(raw)

    real_book_words = cleanup.book_words
    monkeypatch.setattr(cleanup, "book_words", book_words)
    whole = Block(("The right-angled triangle--", "that Newton drew."))
    split = Block(("Then a right-", "angled one."))

    unsplit = clean(Book("B", (), None, (), raw=(RawChapter("One", (whole,)),)))
    assert unsplit.book.chapters[0].paragraphs == ("The right-angled triangle--that Newton drew.",)
    assert not collected
    both = clean(Book("B", (), None, (), raw=(RawChapter("One", (whole, split)),)))
    assert both.book.chapters[0].paragraphs[1] == "Then a right-angled one."
    assert collected == [1]


# --- Page furniture ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12", True),
        ("xiv", True),
        ("- 12 -", True),
        ("— 7 —", True),
        ("Page 12", True),
        ("Page 12 of 300", True),
        ("[12]", True),
        ("12 THE GIFT OF THE MAGI", False),
        ("Twelve", False),
        ("1905.", False),
    ],
)
def test_page_numbers_are_recognised(text: str, expected: bool) -> None:
    assert is_page_number(text) is expected


def _paged(*pages: list[Block]) -> Book:
    blocks = tuple(block for page in pages for block in page)
    raw = (RawChapter("Story", blocks),)
    return Book("Story", (), None, (), raw=raw)


def _page(number: int, header: str, body: str, *, footer: str | None = None) -> list[Block]:
    page = [
        Block((header,), page=number, band=Band.TOP),
        Block((body,), page=number, continues=True),
    ]
    if footer is not None:
        page.append(Block((footer,), page=number, band=Band.BOTTOM))
    return page


def test_repeated_headers_are_found_with_their_digits_ignored() -> None:
    book = _paged(
        _page(0, "12 THE GIFT", "It began.", footer="Della's story"),
        _page(1, "THE GIFT 13", "It went on.", footer="Christmas Eve"),
        _page(2, "14 THE GIFT", "It ended.", footer="Jim's story"),
    )

    result = clean(book)

    assert result.book.chapters[0].paragraphs == (
        "It began.",
        "Della's story",
        "It went on.",
        "Christmas Eve",
        "It ended.",
        "Jim's story",
    )
    assert [(r.rule, r.text, r.page) for r in result.removed] == [
        ("page-numbers", "12 THE GIFT", 0),
        ("page-numbers", "THE GIFT 13", 1),
        ("page-numbers", "14 THE GIFT", 2),
    ]


def test_a_header_on_too_few_pages_is_text() -> None:
    headers = ["THE GIFT", "THE GIFT", "Della", "Jim", "The Combs", "The Watch"]
    pages = [_page(n, header, f"Text {n}.") for n, header in enumerate(headers)]

    result = clean(_paged(*pages))

    assert result.book.chapters[0].paragraphs[:3] == ("THE GIFT", "Text 0.", "THE GIFT")
    assert "Della" in result.book.chapters[0].paragraphs
    assert result.removed == ()


def test_numbered_running_headers_are_furniture() -> None:
    pages = [_page(n, f"Part {n + 1}", f"Text {n}.") for n in range(5)]

    result = clean(_paged(*pages))

    assert result.book.chapters[0].paragraphs == tuple(f"Text {n}." for n in range(5))


@pytest.mark.parametrize("band", [Band.TOP, Band.BOTTOM])
def test_numbered_headings_in_a_band_are_not_one_running_head(band: Band) -> None:
    """Headings numbered in roman numerals, each alone at the top (or foot) of its page,
    aren't one running head: the numeral is part of what repeats. (Cleanup used to leave
    out every one of "PROPOSITION I." to "V." as a page number; a scanned Euclid lost 2 of
    its 154 headings that way.)"""
    headings = [f"PROPOSITION {numeral}." for numeral in ("I", "II", "III", "IV", "V")]
    texts = [f"To describe a triangle on the line, number {n}." for n in range(5)]
    blocks = [
        block
        for n, (heading, text) in enumerate(zip(headings, texts, strict=True))
        for block in (Block((heading,), page=n, band=band), Block((text,), page=n))
    ]

    result = clean(_paged(blocks))

    spoken = result.book.chapters[0].paragraphs
    assert spoken == tuple(line for pair in zip(headings, texts, strict=True) for line in pair)
    assert result.removed == ()


def test_a_running_head_with_roman_page_numbers_or_its_chapters_numeral_is_furniture() -> None:
    """What the numerals in a running head may be ignored for: a front matter's page number
    in lowercase roman numerals at either end ("xiv PREFACE", "PREFACE xv"), and a page
    number alone. A chapter's numeral in capitals counts, but it repeats on the chapter's
    pages, so "CHAP. IV" over three of them is still a running head, and so is a head that
    repeats on five pages."""
    heads = (
        ["xiv PREFACE", "PREFACE xv", "xvi PREFACE"]
        + ["CHAP. IV.", "CHAP. IV.", "CHAP. IV."]
        + ["THE HISTORY OF ENGLAND"] * 5
    )
    pages = [_page(n, head, f"Text {n}.") for n, head in enumerate(heads)]
    pages[0].append(Block(("xvii",), page=0, band=Band.BOTTOM))

    result = clean(_paged(*pages))

    assert result.book.chapters[0].paragraphs == tuple(f"Text {n}." for n in range(len(heads)))
    removed = [r.text for r in result.removed if r.rule == "page-numbers"]
    assert sorted(removed) == sorted([*heads, "xvii"])


def test_a_lowercase_word_like_a_numeral_inside_a_head_counts() -> None:
    """Only a well-formed lowercase numeral at either end of a line is ignored, so "civil",
    "civic" or "vivid" is a word, and heads that differ by it aren't one running head.
    (Cleanup used to read all three as "The war" and leave them out.)"""
    heads = ["The civil war", "The civic war", "The vivid war"]
    pages = [_page(n, head, f"Text {n}.") for n, head in enumerate(heads)]

    result = clean(_paged(*pages))

    assert result.removed == ()


def test_paragraphs_join_across_page_breaks_only_when_they_carry_on() -> None:
    blocks = (
        Block(("She had been saving every",), page=0),
        Block(("penny she could.",), page=1, continues=True),  # carries on mid-sentence
        Block(("Twenty dollars a week doesn't go far.",), page=1),
        Block(("Expenses had been greater.",), page=2, continues=True),  # a new sentence
        Block(("They always are",), page=2),
        Block(("only $1.87.",), page=3, continues=True),  # lowercase: carries on
        Block(("A heading",), role=Role.HEADING, page=3),
        Block(("follows a heading.",), page=4, continues=True),  # headings never join
    )
    book = Book("B", (), None, (), raw=(RawChapter("", blocks),))

    assert clean(book).book.chapters[0].paragraphs == (
        "She had been saving every penny she could.",
        "Twenty dollars a week doesn't go far.",
        "Expenses had been greater.",
        "They always are only $1.87.",
        "A heading",
        "follows a heading.",
    )


# --- Footnotes ---------------------------------------------------------------------------------


def _with_notes() -> Book:
    blocks = (
        Block((_marked("Three times Della^1^ counted it.*"),), page=0),
        Block((_marked("^1^ The wife of James Dillingham"),), role=Role.FOOTNOTE, page=0),
        Block(("Young.",), role=Role.FOOTNOTE, page=1, continues=True),
        Block((_marked("And the next day^†^ would be Christmas."),), page=1),
        Block(("† December the twenty-fifth.",), role=Role.FOOTNOTE, page=1),
    )
    return Book("B", (), None, (), raw=(RawChapter("One", blocks),))


def test_footnotes_are_dropped_by_default() -> None:
    result = clean(_with_notes())

    assert result.book.chapters[0].paragraphs == (
        "Three times Della counted it.*",
        "And the next day would be Christmas.",
    )
    assert [(r.rule, r.text) for r in result.removed] == [
        ("footnote-markers", "1"),
        ("footnote-markers", "†"),
        ("footnotes", "The wife of James Dillingham Young."),
        ("footnotes", "December the twenty-fifth."),
    ]


def test_footnotes_can_be_read_at_chapter_end_or_kept_in_place() -> None:
    at_end = clean(_with_notes(), CleanupOptions(footnotes="end"))
    in_place = clean(_with_notes(), CleanupOptions(footnotes="keep", footnote_markers=False))

    assert at_end.book.chapters[0].paragraphs == (
        "Three times Della counted it.*",
        "And the next day would be Christmas.",
        "The wife of James Dillingham Young.",
        "December the twenty-fifth.",
    )
    assert in_place.book.chapters[0].paragraphs == (
        "Three times Della1 counted it.*",
        "1 The wife of James Dillingham Young.",
        "And the next day† would be Christmas.",
        "† December the twenty-fifth.",
    )


def test_a_paragraph_split_by_a_page_break_is_joined_past_its_sidenotes() -> None:
    """A PDF reads a sidenote after the paragraph it starts beside, so a paragraph that runs
    on to the next page has its sidenotes between its two halves. The halves are joined
    past them, and the notes are read after the whole paragraph. A footnote carried over
    joins its own footnote, not a sidenote, and the sidenotes are read whatever the
    footnote switch says: they're body text."""
    blocks = (
        Block(("Della counted it, and then she",), page=0),
        Block(("Pennies were worth more in those days.",), page=0, sidenote=True),
        Block(("A loaf cost five cents.",), page=0, sidenote=True),
        Block(("1 Della is the wife of",), role=Role.FOOTNOTE, page=0),
        Block(("sat down and cried.",), page=1, continues=True),
        Block(
            ("her Jim, Mr. James Dillingham Young.",), role=Role.FOOTNOTE, page=1, continues=True
        ),
        Block(("The rent was eight dollars a week.",), page=1),
    )
    book = Book("B", (), None, (), raw=(RawChapter("One", blocks),))

    dropped = clean(book)
    at_end = clean(book, CleanupOptions(footnotes="end"))

    text = (
        "Della counted it, and then she sat down and cried.",
        "Pennies were worth more in those days.",
        "A loaf cost five cents.",
        "The rent was eight dollars a week.",
    )
    note = "Della is the wife of her Jim, Mr. James Dillingham Young."
    assert dropped.book.chapters[0].paragraphs == text
    assert [(r.rule, r.text) for r in dropped.removed] == [("footnotes", note)]
    assert at_end.book.chapters[0].paragraphs == (*text, note)


@pytest.mark.parametrize("captions", [True, False], ids=["captions-out", "captions-read"])
def test_a_paragraph_a_figure_cut_is_joined_past_its_caption(captions: bool) -> None:
    """A PDF marks a caption, and the lines it leaves (maybe its tail), as out of place. A
    paragraph a figure cut is joined past them, as past a sidenote, and they're read after
    it, so the tail isn't read inside the cut sentence. Nothing joins them either."""
    blocks = (
        Block(("then she looked at the sides of the well, and",), page=0),
        Block(("Figure 3: Alice, falling down the rabbit-hole, takes",), page=1, out_of_place=True),
        Block(("a jar from one of the shelves.",), page=1, out_of_place=True),
        Block(("noticed that they were filled with cupboards.",), page=1, continues=True),
    )
    book = Book("B", (), None, (), raw=(RawChapter("One", blocks),))

    result = clean(book, CleanupOptions(captions=captions))

    caption = () if captions else ("Figure 3: Alice, falling down the rabbit-hole, takes",)
    assert result.book.chapters[0].paragraphs == (
        "then she looked at the sides of the well, and noticed that they were filled with "
        "cupboards.",
        *caption,
        "a jar from one of the shelves.",
    )


def test_a_cut_caption_tail_is_carried_on_where_the_paragraph_before_it_ended() -> None:
    """A caption's tail read out of place may itself be cut ("…Some grasses can" over "be
    hard to tell apart."). Where the paragraph before the figure ended a sentence, the
    block that carries on joins the tail, not that paragraph. Where both are cut, the
    paragraph before the figure wins, as it's the text's own."""
    blocks = (
        Block(("Maps are checked against aerial photographs.",), page=0),
        Block(("Figure 2: Invasive annual grass in a",), page=0, out_of_place=True),
        Block(("photograph of the range. Some grasses can",), page=0, out_of_place=True),
        Block(("be hard to tell apart.",), page=0, continues=True),
        Block(("then she looked at the sides of the well, and",), page=1),
        Block(("Figure 3: Alice, falling, takes",), page=1, out_of_place=True),
        Block(("a jar from one of the shelves, as drawn by",), page=1, out_of_place=True),
        Block(("noticed that they were filled with cupboards.",), page=1, continues=True),
    )
    book = Book("B", (), None, (), raw=(RawChapter("One", blocks),))

    assert clean(book).book.chapters[0].paragraphs == (
        "Maps are checked against aerial photographs.",
        "photograph of the range. Some grasses can be hard to tell apart.",
        "then she looked at the sides of the well, and noticed that they were filled with "
        "cupboards.",
        "a jar from one of the shelves, as drawn by",
    )


@pytest.mark.parametrize(
    "tail", ["a jar from one of the shelves, as drawn by John Tenniel", "as drawn by"]
)
def test_a_caption_tail_with_no_full_stop_is_not_joined_by_a_capitalised_block(tail: str) -> None:
    """Many captions have no full stop, and a block at the top of a page carries on just
    by starting flush. So where the paragraph before the figure ended a sentence, a block
    that starts with a capital isn't joined onto the caption's tail: nothing shows the tail
    was cut. It's read as a paragraph of its own, as it was before captions were kept to
    their own lines."""
    blocks = (
        Block(("Then she looked at the sides of the well.",), page=0),
        Block(("Figure 3: Alice, falling down the rabbit-hole, takes",), page=0, out_of_place=True),
        Block((tail,), page=0, out_of_place=True),
        Block(("The rabbit-hole went straight on like a tunnel.",), page=1, continues=True),
    )
    book = Book("B", (), None, (), raw=(RawChapter("One", blocks),))

    assert clean(book).book.chapters[0].paragraphs == (
        "Then she looked at the sides of the well.",
        tail,
        "The rabbit-hole went straight on like a tunnel.",
    )


@pytest.mark.parametrize(
    ("end", "joined"), [("Anglo-", "Anglo-Saxon"), ("Anglo\u00ad", "AngloSaxon")]
)
def test_a_caption_tail_ending_in_a_broken_word_is_carried_on(end: str, joined: str) -> None:
    """A hyphen right after a letter, or a soft hyphen, at the end of a caption's tail is a
    word broken over the line, so the block that carries on joins it even when it starts
    with a capital."""
    blocks = (
        Block(("Then she looked at the sides of the well.",), page=0),
        Block(("Figure 3: A map of the",), page=0, out_of_place=True),
        Block((f"old {end}",), page=0, out_of_place=True),
        Block(("Saxon kingdoms.",), page=1, continues=True),
    )
    book = Book("B", (), None, (), raw=(RawChapter("One", blocks),))

    assert clean(book).book.chapters[0].paragraphs == (
        "Then she looked at the sides of the well.",
        f"old {joined} kingdoms.",
    )


DASHES = [" -", "--", " --", "\u2014", " \u2014", " \u2013"]


@pytest.mark.parametrize("dash", DASHES, ids=repr)
def test_a_caption_tail_ending_in_a_dash_keeps_off_a_capitalised_block(dash: str) -> None:
    """A dash (set apart, two hyphens, an en or em dash) may end a caption, or a line of
    verse set under it, as well as cut it. So where the paragraph before the figure ended a
    sentence, a block that starts with a capital isn't joined onto a tail that ends in one:
    it's read as a paragraph of its own. Joined, the tail ran into the next page's first
    sentence ("…by John Tenniel - The rabbit-hole went…")."""
    tail = f"a jar from one of the shelves, by John Tenniel{dash}"
    blocks = (
        Block(("Then she looked at the sides of the well.",), page=0),
        Block(("Figure 3: Alice, falling down the rabbit-hole, takes",), page=0, out_of_place=True),
        Block((tail,), page=0, out_of_place=True),
        Block(("The rabbit-hole went straight on like a tunnel.",), page=1, continues=True),
    )
    book = Book("B", (), None, (), raw=(RawChapter("One", blocks),))

    assert clean(book).book.chapters[0].paragraphs == (
        "Then she looked at the sides of the well.",
        tail,
        "The rabbit-hole went straight on like a tunnel.",
    )


@pytest.mark.parametrize("dash", DASHES, ids=repr)
def test_a_caption_tail_ending_in_a_dash_is_carried_on_in_lowercase(dash: str) -> None:
    """After a dash, a block that starts in lowercase still carries the tail on, as it does
    after any tail that stops partway through a sentence."""
    tail = f"a map of the old Saxon kingdoms{dash}"
    blocks = (
        Block(("Then she looked at the sides of the well.",), page=0),
        Block(("Figure 3: Alice, falling down the rabbit-hole, takes",), page=0, out_of_place=True),
        Block((tail,), page=0, out_of_place=True),
        Block(("as drawn in 1865.",), page=1, continues=True),
    )
    book = Book("B", (), None, (), raw=(RawChapter("One", blocks),))

    paragraphs = clean(book).book.chapters[0].paragraphs
    assert paragraphs[0] == "Then she looked at the sides of the well."
    assert len(paragraphs) == 2
    assert paragraphs[1].startswith("a map of the old Saxon kingdoms")
    assert paragraphs[1].endswith("as drawn in 1865.")


def test_a_chapter_of_only_notes_goes_whole_with_them_and_keeps_its_name_otherwise() -> None:
    notes = RawChapter("Notes", (Block(("A note.",), role=Role.FOOTNOTE),))
    story = RawChapter("One", (Block(("The story.",)),))
    book = Book("B", (), None, (), raw=(story, notes))

    dropped = clean(book)
    assert dropped.book.chapters == (Chapter("One", ("The story.",)),)
    assert {(r.rule, r.text, r.chapter) for r in dropped.removed} == {
        ("footnotes", "A note.", None),
        ("footnotes", "Notes", None),
    }
    for footnotes in ("end", "keep"):
        kept = clean(book, CleanupOptions(footnotes=footnotes)).book.chapters
        assert kept[1] == Chapter("Notes", ("A note.",))


def _book_with_note(note: str) -> Book:
    """A chapter of one paragraph, with ``note`` as its footnote."""
    blocks = (
        Block(("The war went on for four long years, and then it stopped.",), page=0),
        Block((note,), role=Role.FOOTNOTE, page=0),
    )
    return Book("B", (), None, (), raw=(RawChapter("One", blocks),))


def _note_as_read(note: str) -> tuple[tuple[str, ...], list[str]]:
    """``note`` as cleanup reads it at the chapter's end, and as it logs it when dropped."""
    at_end = clean(_book_with_note(note), CleanupOptions(footnotes="end"))
    dropped = clean(_book_with_note(note))
    assert at_end.book.chapters[0].paragraphs[0].startswith("The war went on")
    logged = [r.text for r in dropped.removed if r.rule == "footnotes"]
    return at_end.book.chapters[0].paragraphs[1:], logged


@pytest.mark.parametrize(
    "note",
    [
        "1865 was the year the war ended.",
        "1,000 men came over the hill that night.",
        "3.5 metres of rope were let down the well.",
        "1865. The year the war ended.",
        "100,000 copies were sold in the first year.",
        "2.5 miles from the town, on the old road.",
        "19th-century editions leave this line out.",
        "90s reprints set it in full.",
        "3:16 is the verse he quoted.",
        "3/4 of the first printing was lost.",
        "3% of the copies were sent back.",
        "3, 4 and 5 are the pages he means.",
        "1 + cosh u sinh u cosh u + 1",  # McMahon, "Hyperbolic Functions", a formula as a note
        "2 = 1 + 1, as the first proof shows.",
        "1\u202f000 men came home that summer.",  # thousands set with a narrow no-break space
        "10\u2009000 copies were sold.",  # and with a thin space
        "2\u2007500 copies were sent back.",  # and with a figure space
        "10\u00a0000 copies were sold.",  # and with a no-break space
        "1 000 men came home that summer.",  # and with a plain one
        "1 000 000 copies were sold.",
        "3\u202f5 is how the table sets it.",
        "3 \u00bd miles from the town.",
        "3\u00bd miles from the town.",
        "2 \u2153 of the first printing was lost.",
        "3 1/2 miles from the town, on the old road.",  # a mixed number as plain text sets it
        "12 1/2 miles from the town.",
        "1 1/4 inches of rain fell that night.",
        "3 1\u20442 miles from the town.",  # with a fraction slash
        "50 % des hommes sont venus.",  # a percent sign set apart, as French sets it
        "50\u00a0% des hommes sont venus.",  # with a no-break space
        "100\u202f% des exemplaires.",  # with a narrow no-break space
        "5 \u2030 of the copies were sent back.",
        "40 \u00b0 of frost were measured that night.",
        "12  000 men came home that summer.",  # thousands after two spaces
        "12.\u202f000 men came home that summer.",  # after a "." and a narrow no-break space
    ],
)
def test_a_note_that_opens_with_a_number_keeps_all_its_digits(note: str) -> None:
    """A note's own label can be a number of up to three digits, but a number that goes on
    (more digits, ",000", ".5", "th", ":16", "%", a thousands group after a narrow or thin
    space, a fraction such as "½" or "1/2", a spaced "%" or "°") or starts a formula
    ("1 + cosh u") is the note's first word, not its label. Every word of the note is read,
    every digit included. Cleanup sets every space as a plain one."""
    spoken, logged = _note_as_read(note)

    read = " ".join(note.split())
    assert spoken == (read,)
    assert logged == [note]


@pytest.mark.parametrize(
    ("label", "text"),
    [
        ("12 ", "See Smith, Life of Johnson, vol. ii, p. 41."),
        ("3. ", "Ibid."),
        ("4) ", "Cf. the first edition, which leaves the line out."),
        ("3.", "Ibid., p. 12."),
        ("12\u00a0", "See Smith."),
        ("12\u202f", "See Smith."),
        (_marked("^5^ "), "Ibid., p. 9."),
        (_marked("^12^ "), "1865 was the year the war ended."),
        (_marked("^1^"), "The White Rabbit is thought to be modelled on Henry Liddell."),
        (_marked("^1^"), "\u201cThe White Rabbit\u201d is thought to be modelled on Liddell."),
        (_marked("^3^"), "Com made the first network card."),  # marked: the reader is sure
        ("* ", "December the twenty-fifth."),
        ("\u2020 ", "December the twenty-fifth."),
        ("12 ", "1865 was the year the war ended."),
        ("7. ", "3.5 metres of rope were let down the well."),
        ("8) ", "1,000 men came over the hill that night."),
    ],
)
def test_a_notes_own_label_is_all_of_it_that_goes(label: str, text: str) -> None:
    """A note's own label goes ("12 See…" reads "See…", and "1The…", as LibreOffice runs a
    label into the first word, reads "The…" where the reader marked the label), and every
    word after it is read, a number that opens the note's text included ("12 1865 was…"
    reads "1865 was…")."""
    spoken, logged = _note_as_read(label + text)

    assert spoken == (text,)
    assert logged == [text]


@pytest.mark.parametrize(
    "note",
    [
        "3Com made the first network card.",
        "3Com. Network firm.",
        "3M sold the tape.",
        "100Mbit links joined the two buildings.",
        "1The White Rabbit is thought to be modelled on Henry Liddell.",
        "1\u201cThe White Rabbit\u201d is thought to be modelled on Henry Liddell.",
        "1A recent edition gives the White Rabbit a pair of white kid gloves.",
    ],
)
def test_a_number_run_into_a_word_is_read_unless_marked_as_a_label(note: str) -> None:
    """A number run straight into a capital may be the note's own word ("3Com", "3M"), so
    cleanup cuts it as a label only where the reader put it in marker brackets (the PDF
    reader does, where a raised marker in the text points at the note). Unmarked, every
    digit and word of the note is read: at the chapter's end, in place, and in the log of
    what was left out. (Cleanup used to read "3Com made…" as "Com made…".)"""
    spoken, logged = _note_as_read(note)
    in_place = clean(_book_with_note(note), CleanupOptions(footnotes="keep"))

    assert spoken == (note,)
    assert logged == [note]
    assert in_place.book.chapters[0].paragraphs[1:] == (note,)
    words = note.split()
    for read in (" ".join(spoken), " ".join(in_place.book.chapters[0].paragraphs)):
        assert all(word in read.split() for word in words)  # no word or digit lost


@pytest.mark.parametrize(
    ("note", "read"),
    [
        ("12 250 men came over the hill.", "12 250 men came over the hill."),
        ("3 \u00bd of the ships came back.", "3 \u00bd of the ships came back."),
        ("3 1/2 of the ships came back.", "3 1/2 of the ships came back."),
        ("12  250 men came over the hill.", "12 250 men came over the hill."),
        ("4. 100 men came over the hill.", "100 men came over the hill."),
        ("5) 250 men came over the hill.", "250 men came over the hill."),
    ],
)
def test_a_label_that_could_start_a_number_is_read(note: str, read: str) -> None:
    """A plain label before a three-digit number or a fraction can't be told from the first
    digits of one number ("1 000", "3 ½", "3 1/2"), so it is read with them: a doubtful label is
    spoken rather than real digits lost. A label with "." or ")" after it still goes."""
    spoken, _ = _note_as_read(note)

    assert spoken == (read,)


def test_a_note_in_an_html_book_that_opens_with_a_number_is_read_whole(tmp_path: Path) -> None:
    """The bug sweep's case, from a reader: notes that open with a year or a number of
    thousands lost their first digits ("1865 was" read "5 was", "1,000 men" read ",000 men",
    and "1 000 men", set with a narrow no-break space, read "000 men"), and so did a mixed
    number ("3 1/2 miles" read "1/2 miles") and a French percent ("50 % des" read "% des")."""
    notes = (
        "1865 was the year the war ended.",
        "1,000 men came home that summer.",
        "1\u202f000 men came home that summer.",
        "3 1/2 miles from the town, on the old road.",
        "50\u00a0% des hommes sont venus.",
    )
    path = tmp_path / "notes.html"
    path.write_text(
        "<!DOCTYPE html><html lang='en'><head><title>Notes</title></head><body>"
        "<h1>Chapter 1</h1><p>The war went on for four long years"
        "<a epub:type='noteref' href='#n1'>1</a>, and then it stopped.</p>"
        f"<aside epub:type='footnote' id='n1'><p>{notes[0]}</p></aside>"
        f"<p class='foot'>{notes[1]}</p>"
        f"<aside epub:type='footnote' id='n2'><p>{notes[2]}</p></aside>"
        f"<aside epub:type='footnote' id='n3'><p>{notes[3]}</p></aside>"
        f"<aside epub:type='footnote' id='n4'><p>{notes[4]}</p></aside></body></html>",
        encoding="utf-8",
    )

    result = clean(read_html(path), CleanupOptions(footnotes="end"))

    assert result.book.chapters == (
        Chapter(
            "Chapter 1",
            (
                "The war went on for four long years, and then it stopped.",
                *(" ".join(note.split()) for note in notes),
            ),
        ),
    )


# The marker characters in a book's own text, as a medieval or an icon font puts them there:
# raw, and as character references in markup.
SCRIBE = (
    "The scribe wrote {start} and then a long passage of real text that must be read aloud "
    "{end} before the end."
)
SCRIBE_SPOKEN = (
    "The scribe wrote and then a long passage of real text that must be read aloud before the end."
)


def _book_holding_the_marker_characters(folder: Path, suffix: str) -> Path:
    raw = SCRIBE.format(start=MARKER_START, end=MARKER_END)
    referenced = SCRIBE.format(start="&#xE000;", end="&#xE001;")
    path = folder / f"scribe{suffix}"
    if suffix == ".txt":
        path.write_text(f"Chapter 1\n\n{raw}\n\n{raw}\n", encoding="utf-8")
    elif suffix == ".html":
        page = f"<html><body><h1>Chapter 1</h1><p>{raw}</p><p>{referenced}</p></body></html>"
        path.write_text(page, encoding="utf-8")
    elif suffix == ".epub":
        body = f"<h1>Chapter 1</h1><p>{raw}</p><p>{referenced}</p>"
        build_epub(path, [Page("c1.xhtml", body)], toc=[NavPoint("Chapter 1", "c1.xhtml")])
    elif suffix == ".docx":
        build_docx(path, [("Heading 1", "Chapter 1"), ("Normal", raw), ("Normal", raw)])
    else:
        body = f"<section><title><p>Chapter 1</p></title><p>{raw}</p><p>{referenced}</p></section>"
        path.write_bytes(fb2_document(body))
    return path


@pytest.mark.parametrize("suffix", [".txt", ".html", ".epub", ".docx", ".fb2"])
def test_the_marker_characters_in_a_books_own_text_lose_no_words(
    tmp_path: Path, suffix: str
) -> None:
    """Readers wrap footnote markers in U+E000 and U+E001, and cleanup removes everything
    between them. A book whose own text holds them keeps every word: they're removed as
    characters that are never read, before any reader adds its markers."""
    book = read_book(_book_holding_the_marker_characters(tmp_path, suffix))

    result = clean(book)

    assert result.book.chapters == (Chapter("Chapter 1", (SCRIBE_SPOKEN, SCRIBE_SPOKEN)),)
    assert result.removed == ()


def test_a_title_with_a_note_over_only_that_note_is_not_a_section_of_notes() -> None:
    """A part's title with a note on it, and no text of its own, is followed by nothing but
    that note. Its title is still read when the note is dropped."""
    part = RawChapter(
        f"Part One{MARKER_START}1{MARKER_END}",
        (Block((f"{MARKER_START}1{MARKER_END} A note on the part.",), role=Role.FOOTNOTE),),
    )
    story = RawChapter("Chapter 1", (Block(("The story.",)),))
    book = Book("B", (), None, (), raw=(part, story))

    dropped = clean(book)
    assert dropped.book.chapters == (Chapter("Part One", ()), Chapter("Chapter 1", ("The story.",)))
    assert [(r.rule, r.text) for r in dropped.removed] == [("footnotes", "A note on the part.")]
    at_end = clean(book, CleanupOptions(footnotes="end")).book.chapters
    assert at_end[0] == Chapter("Part One", ("A note on the part.",))


# --- Links and captions ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("paragraph", "cleaned", "removed"),
    [
        (
            "Read it at https://www.gutenberg.org/ebooks/7256.",
            "Read it at.",
            ["https://www.gutenberg.org/ebooks/7256"],
        ),
        ("Free (www.gutenberg.org) for all.", "Free for all.", ["www.gutenberg.org"]),
        ("Write to help@example.org, please.", "Write to, please.", ["help@example.org"]),
        ("See gutenberg.org/ebooks/7256 for more.", "See for more.", ["gutenberg.org/ebooks/7256"]),
        ("He worked at Amazon.com for years.", "He worked at Amazon.com for years.", []),
        # Broken over two lines after "?" or "&", and joined with a space: the query goes too.
        (
            "Retrieved from https://en.wikisource.org/w/index.php? title=The_Gift&oldid=1 on Eve.",
            "Retrieved from on Eve.",
            ["https://en.wikisource.org/w/index.php? title=The_Gift&oldid=1"],
        ),
        (
            "See www.example.org/find?q=gift& page=2 for more.",
            "See for more.",
            ["www.example.org/find?q=gift& page=2"],
        ),
        ("Is it at www.example.org? Yes, it is.", "Is it at? Yes, it is.", ["www.example.org"]),
        # A bracketed part is the address's own; a bracket it didn't open isn't.
        (
            "See https://en.wikipedia.org/wiki/Bleak_House_(novel) for more.",
            "See for more.",
            ["https://en.wikipedia.org/wiki/Bleak_House_(novel)"],
        ),
        (
            "Free (see https://en.wikipedia.org/wiki/Bleak_House_(novel)) for all.",
            "Free (see) for all.",
            ["https://en.wikipedia.org/wiki/Bleak_House_(novel)"],
        ),
        # One hyphen is part of an address, and so is a punycode domain name's "xn--".
        (
            "See https://www.self-help.org/a-b-c for more.",
            "See for more.",
            ["https://www.self-help.org/a-b-c"],
        ),
        (
            "See http://xn--bcher-kva.example.com/list for more.",
            "See for more.",
            ["http://xn--bcher-kva.example.com/list"],
        ),
    ],
)
def test_links_are_removed(paragraph: str, cleaned: str, removed: list[str]) -> None:
    result = clean(_book(("One", (paragraph, "More text."))))

    assert result.book.chapters[0].paragraphs[0] == cleaned
    assert [r.text for r in result.removed if r.rule == "links"] == removed


@pytest.mark.parametrize(
    ("paragraph", "address", "cleaned"),
    [
        (
            "The report is at www.census.gov—and it says the population doubled.",
            "www.census.gov",
            "The report is at —and it says the population doubled.",
        ),
        (
            "He went to www.example.com—and never came back to us again.",
            "www.example.com",
            "He went to —and never came back to us again.",
        ),
        (
            "Read it on gutenberg.org/ebooks/11—it is free.",
            "gutenberg.org/ebooks/11",
            "Read it on —it is free.",
        ),
        (
            "It is at www.example.org/news–so they say.",
            "www.example.org/news",
            "It is at –so they say.",
        ),
        (
            "He typed http://example.com/path…and waited for the page to load.",
            "http://example.com/path",
            "He typed…and waited for the page to load.",
        ),
        (
            "He typed www.example.com...and waited.",
            "www.example.com",
            "He typed...and waited.",
        ),
        (
            "See http://example.com/a(1)and the rest of the page.",
            "http://example.com/a(1)",
            "See and the rest of the page.",
        ),
        (
            "Write to me at info@example.org—or better, come and see me.",
            "info@example.org",
            "Write to me at —or better, come and see me.",
        ),
        (
            "Write to mailto:me@example.org—or come.",
            "mailto:me@example.org",
            "Write to —or come.",
        ),
        (
            "Then he wrote to me (see http://example.com/a,b and then left).",
            "http://example.com/a,b",
            "Then he wrote to me (see and then left).",
        ),
        (
            "Retrieved from https://en.wikisource.org/w/index.php? title=Gift—on Eve.",
            "https://en.wikisource.org/w/index.php? title=Gift",
            "Retrieved from —on Eve.",
        ),
        # A plain-text book (Project Gutenberg's TXT) types its dashes as "--".
        (
            "The report is at www.census.gov--and it says the population doubled.",
            "www.census.gov",
            "The report is at --and it says the population doubled.",
        ),
        (
            "Visit www.gutenberg.org/ebooks/98.txt.utf-8--or else.",
            "www.gutenberg.org/ebooks/98.txt.utf-8",
            "Visit --or else.",
        ),
        (
            "Read it on gutenberg.org/ebooks/11--it is free.",
            "gutenberg.org/ebooks/11",
            "Read it on --it is free.",
        ),
        (
            "He typed http://example.com/some-path---and then he waited.",
            "http://example.com/some-path",
            "He typed ---and then he waited.",
        ),
        (
            "Write to me at info@example.org--or better, come.",
            "info@example.org",
            "Write to me at --or better, come.",
        ),
        # The rarer dashes: a horizontal bar (some translations' dash), a figure dash and a
        # minus sign.
        (
            "Text www.ex.com/―and bar.",
            "www.ex.com/",
            "Text ―and bar.",
        ),
        (
            "It is at www.example.org/news‒so they say.",
            "www.example.org/news",
            "It is at ‒so they say.",
        ),
        (
            "He typed http://example.com/a−and then waited.",
            "http://example.com/a",
            "He typed −and then waited.",
        ),
        (
            "See http://example.com/a(b―c) and the rest.",
            "http://example.com/a",
            "See (b―c) and the rest.",
        ),
    ],
)
def test_a_link_takes_no_word_after_it(paragraph: str, address: str, cleaned: str) -> None:
    """An address ends at a dash, an ellipsis or a bracket it didn't open, even with no space
    before the next word: only the address goes, and every other word is still spoken."""
    result = clean(_book(("One", (paragraph, "More text."))))

    spoken = result.book.chapters[0].paragraphs[0]
    assert spoken == cleaned
    assert [r.text for r in result.removed if r.rule == "links"] == [address]
    assert re.findall(r"[^\W\d_]+", spoken) == re.findall(
        r"[^\W\d_]+", paragraph.replace(address, " ")
    )


def test_a_paragraph_that_was_only_a_link_goes() -> None:
    result = clean(_book(("One", ("Text.", "https://www.gutenberg.org"))))
    assert result.book.chapters[0].paragraphs == ("Text.",)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Figure 3: The flat at $8 per week.", True),
        ("Fig. 3. The flat.", True),
        ("FIGURE 12.4 — A gray cat.", True),
        ("Table 2: Prices in 1905", True),
        ("Plate IV. The combs.", True),
        ("[Illustration: Della at the glass]", True),
        ("[Illustration]", True),
        ("Figure 3 shows the flat.", False),
        ("Table manners mattered to Jim.", False),
        # The stop inside a number isn't the one after it.
        ("Figure 3.2 shows how the yield rose.", False),
        ("Figure 3.2a shows it.", False),
        ("Fig. 3.2 shows it.", False),
        ("Table 4.1 lists the counties.", False),
        ("Map 2.1 gives the route.", False),
        ("Chart 1.4 compares them.", False),
        ("Figure 3.2.1 shows it.", False),
        ("Figure 3.2(a) shows it.", False),
        ("Fig. 3-2 shows it.", False),
        ("Fig. 3\u20132 shows it.", False),
        ("Table IV.2 lists them.", False),
        ("Table IV lists them.", False),
        ("Figure 3.2, which we saw, shows it.", False),
        ("Figure 3.2. The yield of wheat", True),
        ("Figure 3.2: The yield of wheat", True),
        ("Figure 3.2a. The yield of wheat", True),
        ("Fig. 3.2 | The yield of wheat", True),
        ("Table 4.1 \u2014 The counties", True),
        ("Map 2.1: The route", True),
        ("Chart 1.4 \u2013 Prices", True),
        ("Figure 3.2.1: The yield", True),
        ("Figure 3.2(a): The yield", True),
        ("Fig. 3-2. The yield", True),
        ("Fig. 3\u20132: The yield", True),
        ("Table IV.2: The counties", True),
        ("Table IV. The counties", True),
        ("Fig. 12.\u2014The lever", True),
        # With no punctuation after the number it may be text, so it's read.
        ("Figure 3.2 The yield of wheat", False),
        ("Figure 3 The yield of wheat", False),
        ("Figure 3.2", False),
        ("Figure 3", False),
        ("Figure 3.2.", True),
        ("Figure 3.", True),
        # The stop of an abbreviated number, in a sentence that goes on.
        ("Table I. was the first to be made.", False),
        ("Fig. 3. shows the lever.", False),
        ("Fig. 3., which we saw, shows the lever.", False),
        ("Fig. 3. a, nucleus; b, cell wall.", True),  # the parts of a drawing
        ("[Illustration: Fig. 3.2 shows the yield]", True),
        ("Figure: " + "word " * 90, False),
    ],
)
def test_captions_are_recognised(text: str, expected: bool) -> None:
    assert is_caption(text) is expected


def test_captions_are_removed_from_any_book() -> None:
    result = clean(_book(("One", ("[Illustration: Della]", "Della cried."))))
    kept = clean(
        _book(("One", ("[Illustration: Della]", "Della cried."))), CleanupOptions(captions=False)
    )

    assert result.book.chapters[0].paragraphs == ("Della cried.",)
    assert kept.book.chapters[0].paragraphs == ("[Illustration: Della]", "Della cried.")


YIELDS = (
    "The farmers met in the hall that evening to talk about the harvest.",
    "Figure 3.2 shows how the yield of wheat rose after the war. The farmers who had used the "
    "new seed did far better than those who had not.",
    "Table 4.1 lists the counties we visited. Each one was measured twice, once in spring and "
    "once in autumn.",
    "Figure 3.2a shows the same for barley.",
    "Table I. was the first to be made.",
    "They went home when the talk was done.",
)


@pytest.mark.parametrize("suffix", [".html", ".txt", ".docx"])
def test_a_paragraph_that_opens_with_a_figures_number_is_read(tmp_path: Path, suffix: str) -> None:
    """A paragraph that opens with a figure's or table's name and a number with a stop in it,
    as textbooks number them by chapter, was left out whole as a caption: the stop in "3.2"
    was taken for the one after the number. Real captions still go."""
    caption = "Figure 3.2: The yield of wheat, by county."
    texts = (*YIELDS[:2], caption, *YIELDS[2:])
    path = tmp_path / f"book{suffix}"
    if suffix == ".docx":
        build_docx(path, [("Heading 1", "Chapter 1"), *(("Normal", text) for text in texts)])
    elif suffix == ".html":
        body = "".join(f"<p>{text}</p>" for text in texts)
        path.write_text(f"<html><body><h1>Chapter 1</h1>{body}</body></html>", encoding="utf-8")
    else:
        path.write_text("\n\n".join(("CHAPTER 1", *texts)) + "\n", encoding="utf-8")

    result = clean(read_book(path))

    assert result.book.chapters[0].paragraphs == YIELDS
    assert [(r.rule, r.text) for r in result.removed] == [("captions", caption)]
    plan = plan_chunks(result.book, 200, chapters=result.kept)
    spoken = " ".join(chunk.text for chunks in plan for chunk in chunks)
    for words in ("after the war", "than those who had not", "the counties we visited",
                  "once in autumn", "the same for barley", "the first to be made"):  # fmt: skip
        assert words in spoken


@pytest.mark.parametrize(
    "half",
    [
        "Fig. 3. It then went on to rise for ten years.",
        "Fig. 3.2. It then went on to rise for ten years.",
        "Table 4 \u2013 the one for the north \u2013 it had risen.",
    ],
)
def test_a_paragraph_cut_before_a_figures_name_is_read(half: str) -> None:
    """The second half of a sentence cut before a figure's name starts like a caption."""
    before = "The yield had fallen for years, as we saw in"
    paragraphs = (before, half, "Then the rain came.")
    assert clean(_book(("One", paragraphs))).book.chapters[0].paragraphs == paragraphs
    # After a whole sentence, or in a paragraph the figure cut, it's a caption.
    for around in (("The yield fell.", "Then it rose."), (before, "the next chapter.")):
        result = clean(_book(("One", (around[0], half, around[1]))))
        assert result.book.chapters[0].paragraphs == around
        assert [r.rule for r in result.removed] == ["captions"]


def test_a_sentence_that_may_go_on_after_its_figures_name_is_read() -> None:
    """Every line a paragraph, as some converted books have it: "Fig. 3." opens a line that
    stops partway through a sentence, so the line under it may go on from it."""
    lines = ("The yield fell, as we saw in", "Fig. 3. It then went on to", "rise for ten years.")
    assert clean(_book(("One", lines))).book.chapters[0].paragraphs == lines


def test_a_bracketed_picture_in_a_cut_paragraph_is_still_left_out() -> None:
    before, after = "The yield fell, as we saw in", "Then it rose."
    for caption in ("[Illustration]", "[Illustration: Fig. 3.2 shows the yield]"):
        result = clean(_book(("One", (before, caption, after))))
        assert result.book.chapters[0].paragraphs == (before, after)


@pytest.mark.parametrize("margin", [True, False], ids=["sidenote", "top-of-page"])
def test_a_caption_apart_from_a_cut_paragraph_is_still_left_out(margin: bool) -> None:
    blocks = (
        Block(("The yield fell, as we saw in",), page=0),
        Block(
            ("Figure 3: The House",),
            page=1,
            band=None if margin else Band.TOP,
            sidenote=margin,
        ),
        Block(("Paid by the town.",), page=1, continues=True),
    )
    result = clean(Book("B", (), None, (), raw=(RawChapter("One", blocks),)))
    assert result.book.chapters[0].paragraphs == ("The yield fell, as we saw in Paid by the town.",)
    assert [(r.rule, r.text) for r in result.removed] == [("captions", "Figure 3: The House")]


def test_a_list_of_figures_under_a_line_with_no_stop_is_still_left_out() -> None:
    """Only the first caption after a line that stops short may be the rest of a sentence:
    the entries of a list, with no full stops, don't keep each other."""
    entries = tuple(f"Fig. {n}. The lever at rest" for n in range(1, 200))
    result = clean(_book(("One", ("As shown in the drawings", *entries, "The end."))))
    assert result.book.chapters[0].paragraphs == (
        "As shown in the drawings",
        entries[0],
        "The end.",
    )


@pytest.mark.parametrize("page", [0, 1], ids=["next-column", "next-page"])
def test_a_pdf_paragraph_cut_before_a_figures_name_is_joined(page: int) -> None:
    """A PDF marks the line that starts like a caption, and the rest of its block, as out of
    place. Where a page or column break cut the sentence before it, all of it is the
    sentence's own text, so it's joined to it."""
    blocks = (
        Block(("The yield had fallen for years, as we saw in",), page=0),
        Block(("Fig. 3. It then went on to rise, until the",), page=page, out_of_place=True),
        Block(("lever was moved.",), page=page, out_of_place=True),
        Block(("Then the rain came.",), page=page),
    )
    book = Book("B", (), None, (), raw=(RawChapter("One", blocks),))
    result = clean(book)
    assert result.book.chapters[0].paragraphs == (
        "The yield had fallen for years, as we saw in Fig. 3. It then went on to rise, until "
        "the lever was moved.",
        "Then the rain came.",
    )
    assert result.removed == ()


def test_a_bare_label_in_a_paragraph_its_figure_cut_is_left_out_of_it() -> None:
    """ "…In" / "Fig. 26." / "each of the two triangles…" (Hilbert's Foundations of Geometry):
    the label and the line under it read like "Table I. was the first", so the PDF reader
    leaves them in one block. The label is the figure's, and the paragraph goes on past it."""
    blocks = (
        Block(("Let us return to the general case. In",), page=0),
        Block(("Fig. 26.", "each of the two triangles, find the point."), page=0),
    )
    book = Book("B", (), None, (), raw=(RawChapter("One", blocks),))
    whole = "Let us return to the general case. In each of the two triangles, find the point."
    left_out, read = clean(book), clean(book, CleanupOptions(captions=False))
    assert left_out.book.chapters[0].paragraphs == (whole,)
    assert [(r.rule, r.text) for r in left_out.removed] == [("captions", "Fig. 26.")]
    assert read.book.chapters[0].paragraphs == (whole, "Fig. 26.")


@pytest.mark.parametrize(
    "lines",
    [
        ("Figure 1: The yields of the", "Figure 3.2 shows how they rose."),
        ("Table 4.1", "\u2014 The counties we visited."),
    ],
)
def test_a_caption_that_took_in_a_line_naming_a_figure_is_read(lines: tuple[str, ...]) -> None:
    """The PDF reader gives a caption that ends on "the" the line under it. A line that opens
    by naming a figure used to be a caption of its own to it, so now it may be taken in: the
    block is read rather than its text left out."""
    blocks = (Block(lines, page=0, out_of_place=True),)
    book = Book("B", (), None, (), raw=(RawChapter("One", blocks),))
    assert clean(book).book.chapters[0].paragraphs == (" ".join(lines),)


def _printed(*blocks: Block) -> Book:
    return Book("B", (), None, (), raw=(RawChapter("One", blocks),))


FARM = "The new seed did so well that all the farm-"


@pytest.mark.parametrize("page", [0, 1], ids=["same-page", "next-page"])
@pytest.mark.parametrize(
    ("before", "caption", "after"),
    [
        (FARM, ("Figure 3.2 The yield of wheat",), "ers bought it."),
        (FARM, ("Fig. 3 The yield of wheat",), "ers bought it."),
        (FARM, ("Figure 3.2",), "ers bought it."),
        (FARM, ("Table 4.1 1870 prices",), "ers bought it."),
        (FARM, ("Figure 3.2 The yield of wheat, by county,", "in 1870."), "ers bought it."),
        (FARM, ("Figure 3.2 shows the yield",), "ers bought it."),
        ("It did so well that all of the", ("Figure 3.2 shows the yield",), "farmers bought it."),
        ("In time all the farmers", ("Figure 3.2 shows the yield.",), "bought it."),
        ("In time all the farmers", ("Figure 3.2 The yield",), "bought it."),
    ],
)
def test_a_paragraph_is_joined_past_a_caption_that_is_read(
    before: str, caption: tuple[str, ...], after: str, page: int
) -> None:
    """A caption with no punctuation after its number is read, as it can't be told from text.
    But the paragraph its figure cut mustn't be read around it, in the middle of a sentence or
    a word: it's joined past the caption, as past one that's left out."""
    result = clean(
        _printed(
            Block((before,), page=0),
            Block(caption, page=page, continues=page == 1),
            Block((after,), page=page, continues=True),
            Block(("Then the rain came.",), page=page),
        )
    )
    assert result.book.chapters[0].paragraphs == (
        join_lines((before, after)),
        " ".join(caption),
        "Then the rain came.",
    )
    assert result.removed == ()


@pytest.mark.parametrize(
    ("before", "half", "after"),
    [
        # The figure's sentence carries on the text before it, and is cut too.
        ("The yield had fallen, as we saw in", "Figure 3.2 shows how the", "yield rose."),
        # Or it opens a paragraph under a line with no full stop.
        ("E = mc", "Figure 3.2 shows how the", "yield rose."),
        ("The yield had fallen.", "Figure 3.2 shows how the", "yield rose."),
        ("The yield had fallen.", "Figure 3.2 The yield of the", "wheat rose."),
        # Not a figure's name.
        ("The two sides are equal, so the", "figure is a square, the side of", "which is R."),
        ("They followed the old", "map I drew them, up to the", "river."),
    ],
)
def test_a_sentence_that_names_a_figure_stays_in_order(before: str, half: str, after: str) -> None:
    result = clean(
        _printed(
            Block((before,), page=0),
            Block((half,), page=1, continues=True),
            Block((after,), page=2, continues=True),
        )
    )
    assert " ".join(result.book.chapters[0].paragraphs) == f"{before} {half} {after}"
    assert result.book.chapters[0].paragraphs[-1].endswith(f"{half} {after}")


@pytest.mark.parametrize(
    "caption",
    [
        ("Figure 3.2 The yield of wheat", "in the north"),
        ("Figure 3.2 The yield of", "Wheat"),
        ("Figure 3.2 The yield", "of wheat", "in the north"),
    ],
)
def test_a_centred_captions_other_lines_are_read_with_it(caption: tuple[str, ...]) -> None:
    """Each line of a centred caption is a block of its own. The rest of the paragraph was
    joined to the caption's last line."""
    result = clean(
        _printed(
            Block((FARM,), page=0),
            *(Block((line,), page=0) for line in caption),
            Block(("ers bought it.",), page=0, continues=True),
        )
    )
    assert result.book.chapters[0].paragraphs == (
        "The new seed did so well that all the farmers bought it.",
        " ".join(caption),
    )


def test_a_paragraph_under_a_caption_that_is_read_is_not_taken_into_it() -> None:
    texts = ("The rain came.", "Figure 3.2 The yield of wheat", "Then it stopped.", "All was well.")
    result = clean(_printed(*(Block((text,), page=0) for text in texts)))
    assert result.book.chapters[0].paragraphs == texts


def test_the_rest_of_a_paragraph_set_right_under_a_caption_is_joined_to_it() -> None:
    result = clean(
        _printed(
            Block((FARM,), page=0),
            Block(("Figure 3.2 The yield of wheat.", "ers bought it."), page=0),
        )
    )
    assert result.book.chapters[0].paragraphs == (
        "The new seed did so well that all the farmers bought it.",
        "Figure 3.2 The yield of wheat.",
    )


@pytest.mark.parametrize("after", ["Saxon kings were buried.", "sey was a farm."])
def test_a_caption_is_left_out_of_a_word_it_cut(after: str) -> None:
    """No figure's name goes on a word broken in two, so this isn't the rest of a sentence."""
    result = clean(
        _printed(
            Block(("There the Anglo-",), page=0),
            Block(("Fig. 3. The lever.",), page=1, out_of_place=True),
            Block((after,), page=1, continues=True),
        )
    )
    assert result.book.chapters[0].paragraphs == (join_lines(("There the Anglo-", after)),)
    assert [(r.rule, r.text) for r in result.removed] == [("captions", "Fig. 3. The lever.")]


def test_a_bare_label_over_a_long_paragraph_is_read() -> None:
    """A block longer than a caption is read whole, its label too."""
    lines = ("Fig. 26.", "noticed that it was dark, " + "and the rain came down " * 20 + "again.")
    result = clean(_printed(Block(("Alice went on, and",), page=0), Block(lines, page=0)))
    assert " ".join(result.book.chapters[0].paragraphs) == f"Alice went on, and {' '.join(lines)}"
    assert result.removed == ()


def test_paragraphs_that_name_figures_get_no_section_left_out() -> None:
    """A caption that's read because it can't be told from text may look like a line of a
    contents list ("Figure 1.2 The barn 12"). It mustn't make a list of the section."""
    text = "The rain came down on the valley, and the farmers went home to wait for the spring."
    sections = (
        ("The Barn", ("Figure 1.2 The barn 12", text, "Copyright 1999 by Ann Lee")),
        ("The Farm", ("Figure 3.2 The yield of wheat",)),
    )
    result = clean(_book(*sections))
    assert result.skipped == frozenset()
    assert [chapter.paragraphs for chapter in result.book.chapters] == [p for _, p in sections]


def test_text_joined_past_a_caption_gets_no_section_left_out() -> None:
    """Lowercase text under a caption's line may be taken for the rest of it. The section is
    still judged by its text, so it isn't left out as a title page or a contents list."""
    blocks = [
        Block(("by Ann Lee",), page=0),
        Block(("Figure 1.2 The barn 12",), page=0),
        Block(("noticed that it was dark.",), page=0),
    ]
    sections = (
        RawChapter("The Farm", tuple(blocks)),
        RawChapter("Chapter 1", (Block(("The rain came down on the valley.",), page=1),)),
    )
    result = clean(Book("The Farm", ("Ann Lee",), None, (), raw=sections))
    assert result.skipped == frozenset()
    assert " ".join(result.book.chapters[0].paragraphs) == (
        "by Ann Lee Figure 1.2 The barn 12 noticed that it was dark."
    )


@pytest.mark.parametrize(
    ("entries", "skipped"),
    [
        (("Figure 1.1 The farm 3", "Figure 1.2 The barn 12", "Figure 1.3 The mill 20"), {0}),
        (
            (
                "Fig. 7. this decomposition into triangles of the first kind. Fig. 8. It then "
                "went on to rise. Fig. 9. each of the two triangles was found to be equal.",
            ),
            set(),
        ),
    ],
    ids=["list", "text"],
)
def test_a_section_of_only_figures_names_is_left_out_only_as_a_list(
    entries: tuple[str, ...], skipped: set[int]
) -> None:
    """An untitled page of nothing but paragraphs that open with a figure's name."""
    result = clean(_book(("", entries), ("Chapter 1", _prose("Horatio", 3))))
    assert result.skipped == skipped
    assert result.book.chapters[0].paragraphs == entries


def test_a_block_read_by_ocr_is_never_left_out_as_a_caption_or_a_table() -> None:
    """A block read by OCR (``Block.scanned``) is never left out as a table or a caption,
    whatever its role or its words: a layout model's label is no proof of either, and each
    block there is one line the model wrote, which may be the middle of a sentence. The
    same blocks from a text layer are left out, as before."""
    lines = (
        ("distance x,", "velocity v = ˙x,"),  # a list of equations called a table
        ("Fig. 22. So, draw the line at this slope.",),  # a line called a caption
        ("Fig. 3. It consists of a lever and a weight,",),  # a line that starts like one
    )
    roles = (Role.TABLE, Role.CAPTION, Role.BODY)
    for scanned in (True, False):
        blocks = tuple(
            Block(text, role, page=0, scanned=scanned)
            for text, role in zip(lines, roles, strict=True)
        )
        result = clean(Book("B", (), None, (), raw=(RawChapter("One", blocks),)))
        spoken = result.book.chapters[0].paragraphs if result.book.chapters else ()
        removed = [(r.rule, r.text) for r in result.removed]
        if scanned:
            assert spoken == (*lines[0], *lines[1], *lines[2])  # a table's rows apart
            assert removed == []
        else:
            assert spoken == ()
            assert removed == [
                ("tables", "distance x, / velocity v = ˙x,"),
                ("captions", lines[1][0]),
                ("captions", lines[2][0]),
            ]


def test_a_book_with_nothing_to_clean_is_unchanged() -> None:
    book = _book(
        ("Chapter 1", ("It began , as stories do .", "* * *", "It ended")),
        ("Chapter 2", ("Another.",)),
    )
    result = clean(book)

    assert result.book.chapters == book.chapters
    assert result.removed == ()
    assert result.kept == [0, 1]


# --- Front and back matter ---------------------------------------------------------------------


def test_front_matter_before_the_first_numbered_chapter() -> None:
    book = _book(
        ("Alice's Adventures in Wonderland", ("Lewis Carroll",)),
        ("Contents", ("Down the Rabbit-Hole", "The Pool of Tears")),
        ("", ("Copyright 1865. All rights reserved. ISBN 0-00-000000-0",)),
        ("Preface", (WORDS_200,)),
        ("Dedication", (WORDS_200,)),
        ("CHAPTER I. Down the Rabbit-Hole", (WORDS_200,)),
        ("Contents", (WORDS_200,)),  # between chapters: story, whatever it's called
        ("CHAPTER II. The Pool of Tears", (WORDS_200,)),
        title="Alice's Adventures in Wonderland",
    )

    assert find_matter(book) == (
        Matter.FRONT, Matter.CONTENTS, Matter.COPYRIGHT, None, Matter.FRONT, None, None, None,
    )  # fmt: skip


def test_a_short_preface_or_prologue_is_read() -> None:
    """The rule that sections under 100 words are front matter is for title pages and
    epigraphs: a preface, foreword, introduction or prologue is read however short (if it has
    any text), and the front matter after it is still found."""
    title = "The Gift of the Magi"
    opening = (
        ("", (title,)),  # the title page, without a heading
        ("Author's Preface", ("Written in a hurry, at Christmas.",)),
        ("Contents", ("One Dollar and Eighty-Seven Cents", "The Pier-Glass")),
    )
    book = _book(
        *opening,
        ("Foreword", ("A short word from a friend.",)),
        ("Introduction", ("Della and Jim are poor, and very much in love.",)),
        ("Prologue", ("It was the night before Christmas.",)),
        ("Epigraph", ("The magi were wise men.",)),
        ("Introduction", ()),  # only a heading over the sections after it: nothing to read
        ("Chapter 1", (WORDS_200,)),
        title=title,
    )
    unnumbered = _book(*opening, ("The Story", (WORDS_200,)), title=title)

    assert find_matter(book) == (
        Matter.FRONT, None, Matter.CONTENTS, None, None, None, Matter.FRONT, Matter.FRONT, None,
    )  # fmt: skip
    assert find_matter(unnumbered) == (Matter.FRONT, None, Matter.CONTENTS, None)


def test_only_a_short_section_titled_like_the_book_is_a_title_page() -> None:
    # As in Project Gutenberg's illustrated Pride and Prejudice: the preface comes under a
    # heading with the book's title.
    book = _book(
        ("PRIDE. and PREJUDICE", ("by Jane Austen",)),
        ("PRIDE. and PREJUDICE", (WORDS_200,)),
        ("Chapter I.", (WORDS_200,)),
        title="Pride and Prejudice",
    )

    assert find_matter(book) == (Matter.FRONT, None, None)
    assert clean(book).kept == [1, 2]


def test_a_copyright_notice_over_the_authors_prose_is_not_a_copyright_page() -> None:
    """The Scarlet Letter's plain text opens with its title page, its copyright lines and the
    author's preface, with no heading between them. A paragraph of 100 words or more with no
    copyright notice in it is the book's own, so the section is read. A copyright page's long
    paragraphs hold its notices, and it's still found by them."""
    notice = "All rights reserved. No part of this book may be reproduced. " + WORDS_200
    book = _book(
        (
            "",
            (
                "THE SCARLET LETTER.",
                "COPYRIGHT, 1850 AND 1877.",
                "All rights reserved. October 22, 1874.",
                "PREFACE TO THE SECOND EDITION.",
                WORDS_200,
            ),
        ),
        ("", ("Copyright 1865.", notice)),
        ("Chapter 1", (WORDS_200,)),
        title="The Scarlet Letter",
    )

    assert find_matter(book) == (None, Matter.COPYRIGHT, None)


def test_matter_and_spoken_by_chapter_are_one_per_chapter_of_the_book_given() -> None:
    """Cleanup drops a chapter with nothing left in it (an illustration's caption alone), so
    its result has fewer chapters than the book. matter_by_chapter lines the kinds up with
    the book's own chapters again, so a reader can tell which of its sections is which."""
    book = _book(
        ("", ("A BOOK", "by Someone")),
        ("", ("[Illustration: The frontispiece.]",)),
        ("Contents", ("Chapter 1. ..... 1", "Chapter 2. ..... 9", "Chapter 3. ..... 20")),
        ("Chapter 1", (WORDS_200,)),
        ("Chapter 2", (WORDS_200,)),
    )

    assert len(clean(book).book.chapters) == 4
    assert matter_by_chapter(book) == [Matter.FRONT, None, Matter.CONTENTS, None, None]
    assert matter_by_chapter(book, CleanupOptions.keep_everything()) == [
        Matter.FRONT,
        Matter.FRONT,
        Matter.CONTENTS,
        None,
        None,
    ]
    # Its spoken text is lined up the same way.
    assert spoken_by_chapter(book) == [
        "",
        "",
        "",
        f"Chapter 1\n{WORDS_200}",
        f"Chapter 2\n{WORDS_200}",
    ]


@pytest.mark.parametrize(
    ("paragraphs", "index"),
    [
        (("A", "Birds, golden, 1, 9", "Diary, 12. Fire, books by the, 17."), True),
        (("Agassiz, 139. Alps, 365, 370. Arthur, King, 12-14.",), True),
        # A poem or a note after the entries is more than an index.
        (("Birds, golden, 1, 9", "How sweet is the Shepherd\u2019s sweet lot!"), False),
        (("To my mother, who taught me my letters.",), False),
        ((), False),
    ],
)
def test_reads_as_index_only_when_every_paragraph_is_entries(
    paragraphs: tuple[str, ...], index: bool
) -> None:
    assert reads_as_index(Chapter("Index", paragraphs)) is index


def test_back_matter_after_the_last_numbered_chapter() -> None:
    book = _book(
        ("Chapter 1", (WORDS_200,)),
        ("Chapter 2", (WORDS_200,)),
        ("Afterword", ("A short word from the editor.",)),
        ("Also by O. Henry", ("Cabbages and Kings", "The Four Million")),
        ("Index", ("Della, 3, 7", "Jim, 4-9", "watch, 12", "combs, 11")),
        ("", ("Della, 3, 7", "Jim, 4-9", "watch, 12", "combs, 11")),  # an index by its lines
    )

    assert find_matter(book) == (None, None, None, Matter.ALSO_BY, Matter.INDEX, Matter.INDEX)


SE_UNCOPYRIGHT_OPENING = (
    "May you do good and not evil. May you find forgiveness for yourself and forgive others. "
    "May you share freely, never taking more than you give.",
    "Copyright pages exist to tell you that you can\u2019t do something. Unlike them, this "
    "Uncopyright page exists to tell you that the writing and artwork in this ebook are "
    "believed to be in the United States public domain; that is, they are believed to be free "
    "of copyright restrictions in the United States. The United States public domain "
    "represents our collective cultural heritage, and items in it are free for anyone in the "
    "United States to do almost anything at all with, without having to get permission.",
    "Copyright laws are different all over the world, and the source text or artwork in this "
    "ebook may still be copyrighted in other countries. If you\u2019re not located in the "
    "United States, you must check your local laws before using this ebook. Standard Ebooks "
    "makes no representations regarding the copyright status of the source text or artwork in "
    "this ebook in any country other than the United States.",
)


# The longest paragraph of Standard Ebooks' Uncopyright (CC0), 161 words.
SE_UNCOPYRIGHT = (
    "Non-authorship activities performed on items that are in the public domain\u2014so-called "
    "\u201csweat of the brow\u201d work\u2014don\u2019t create a new copyright. That means that "
    "nobody can claim a new copyright on an item that is in the public domain for, among other "
    "things, work like digitization, markup, or typography. Regardless, the contributors to "
    "this ebook release their contributions under the terms in the CC0 1.0 Universal Public "
    "Domain Dedication, thus dedicating to the worldwide public domain all of the work "
    "they\u2019ve done on this ebook, including but not limited to metadata, the titlepage, "
    "imprint, colophon, this Uncopyright, and any changes or enhancements to, or markup on, the "
    "original text and artwork. This dedication doesn\u2019t change the copyright status of the "
    "source text or artwork. We make this dedication in the interest of enriching our global "
    "cultural heritage, to promote free and libre culture around the world, and to give back "
    "to the unrestricted culture that has given all of us so much."
)


def test_an_uncopyright_is_a_copyright_page() -> None:
    """Standard Ebooks call their public-domain dedication "Uncopyright". Theirs is 345
    words, with no copyright notice to find it by its text. Its long paragraphs are an e-book
    producer's, not the book's own."""
    book = _book(
        ("Chapter 1", (WORDS_200,)),
        (
            "Uncopyright",
            (" ".join(["word"] * 91) + " end.", " ".join(["word"] * 91) + " end.", SE_UNCOPYRIGHT),
        ),
    )

    assert find_matter(book) == (None, Matter.COPYRIGHT)


def test_an_uncopyright_with_its_opening_is_a_copyright_page() -> None:
    """Standard Ebooks' "Uncopyright" with its real opening paragraphs, which talk of the
    public domain and the ebook: still a copyright page."""
    book = _book(
        ("Chapter 1", (WORDS_200,)),
        ("Uncopyright", (*SE_UNCOPYRIGHT_OPENING, SE_UNCOPYRIGHT)),
    )

    assert find_matter(book) == (None, Matter.COPYRIGHT)


def test_a_preview_runs_from_its_introduction_to_the_end() -> None:
    book = _book(
        ("Chapter 1", (WORDS_200,)),
        ("Chapter 2", (WORDS_200,)),
        ("Chapter 3", (WORDS_200,)),
        ("Chapter 4", (WORDS_200,)),
        ("", ("Read on for an excerpt from The Ransom of Red Chief.",)),
        ("Chapter 1", (WORDS_200,)),  # the other book's chapters start again at 1
        ("Chapter 2", (WORDS_200,)),
    )

    assert find_matter(book) == (None,) * 4 + (Matter.PREVIEW,) * 3


def test_a_preview_by_title_after_the_story() -> None:
    book = _book(
        ("Chapter 1", (WORDS_200,)),
        ("Chapter 2", (WORDS_200,)),
        ("A Sneak Peek at Book Two", (WORDS_200,)),
        ("Also by the Author", ("Book Two",)),
    )

    assert find_matter(book) == (None, None, Matter.PREVIEW, Matter.ALSO_BY)


def test_a_chapter_called_preview_mid_book_is_story() -> None:
    book = _book(
        ("Chapter 1", (WORDS_200,)),
        ("Chapter 2", (WORDS_200,)),
        ("Chapter 3: The Preview", (WORDS_200,)),
        ("Chapter 4", (WORDS_200,)),
    )
    assert find_matter(book) == (None,) * 4


def test_without_numbered_chapters_only_the_opening_and_closing_runs_count() -> None:
    book = _book(
        ("Copyright", ("All rights reserved.",)),
        ("Spring", (WORDS_200,)),
        ("Haiku", ("Short poem.",)),  # short, but in the middle
        ("Winter", (WORDS_200,)),
        ("Index", ("Spring, 3", "Winter, 9", "Haiku, 5")),
    )
    assert find_matter(book) == (Matter.COPYRIGHT, None, None, None, Matter.INDEX)


@pytest.mark.parametrize("footnotes", ["drop", "end", "keep"])
def test_a_sections_footnotes_dont_make_it_front_or_back_matter(footnotes: Footnotes) -> None:
    """Notes that cite pages read like contents or index lines, and one that says where
    something was printed reads like a copyright page, but they're notes, not the section."""
    cited = (
        _marked("^1^ Boswell, Life of Johnson, vol. ii, p. 41"),
        _marked("^2^ Gibbon, Decline and Fall, ch. 15, p. 212"),
        _marked("^3^ First printed in the Gentleman's Magazine, 1791, p. 88"),
    )
    noted = (
        Block((WORDS_200,)),
        Block((_marked("As the sources say^1^ ^2^ ^3^."),)),
        *(Block((note,), Role.FOOTNOTE) for note in cited),
    )
    raw = (
        RawChapter("Preface", noted),
        RawChapter("Chapter 1", (Block((WORDS_200,)),)),
        RawChapter("Chapter 2", (Block((WORDS_200,)),)),
        RawChapter("Afterword", noted),
    )
    book = Book("B", (), None, (), raw=raw)

    result = clean(book, CleanupOptions(footnotes=footnotes))

    assert result.matter == (None, None, None, None)
    assert result.kept == [0, 1, 2, 3]


@pytest.mark.parametrize("footnotes", ["drop", "end", "keep"])
def test_lines_a_layout_model_listed_are_judged_without_the_sections_footnotes(
    footnotes: Footnotes,
) -> None:
    """A contents list a layout model marked is still one when its page has long notes, and a
    note it marked doesn't make the section around it a contents list."""
    listed = Block(("The Voyage", "The Storm", "The Island", "The Return"), document_index=True)
    long_note = Block(tuple(f"A long note, line {n}, about the voyage." for n in range(6)))
    raw = (
        RawChapter("Before", (listed, dataclasses.replace(long_note, role=Role.FOOTNOTE))),
        RawChapter(
            "Opening",
            (
                Block((WORDS_200,)),
                dataclasses.replace(listed, role=Role.FOOTNOTE),
            ),
        ),
        RawChapter("Chapter 1", (Block((WORDS_200,)),)),
        RawChapter("Chapter 2", (Block((WORDS_200,)),)),
    )
    book = Book("B", (), None, (), raw=raw)

    result = clean(book, CleanupOptions(footnotes=footnotes))

    assert result.matter == (Matter.CONTENTS, None, None, None)


def test_a_book_that_is_all_front_matter_has_none() -> None:
    book = _book(("Title Page", ("A Book",)), ("Contents", ("One",)))
    assert find_matter(book) == (None, None)


# A heading can swallow the book: old Project Gutenberg HTML puts its stories in <h3>,
# one level below the <h2> "CONTENTS", so the reader files every story under "CONTENTS".
_STORY_1 = _prose("Holmes", 30)
_STORY_2 = _prose("Watson", 30)
_SWALLOWED = (
    "I. A Scandal in Bohemia",
    "II. The Red-Headed League",
    "I. A Scandal in Bohemia",
    *_STORY_1,
    "II. The Red-Headed League",
    *_STORY_2,
)


def test_a_contents_heading_that_swallowed_the_stories_is_not_contents() -> None:
    book = _book(
        ("The Adventures of Sherlock Holmes", ()),
        ("Preface", _prose("The editor", 2)),
        ("CONTENTS", _SWALLOWED),
        title="The Adventures of Sherlock Holmes",
    )

    assert _words_of(_SWALLOWED) > 4000
    assert find_matter(book) == (Matter.FRONT, None, None)
    _assert_kept(book, *_STORY_1, *_STORY_2)


def test_title_matched_back_matter_full_of_prose_is_story() -> None:
    book = _book(
        ("Chapter 1", (WORDS_200,)),
        ("Chapter 2", (WORDS_200,)),
        ("Contents", _SWALLOWED),  # at the back, as French books print it
        ("Copyright", ("Copyright 1892. All rights reserved.", *_prose("Lestrade", 20))),
    )

    assert find_matter(book) == (None,) * 4
    _assert_kept(book, *_STORY_1, *_STORY_2, *_prose("Lestrade", 20))


def test_real_contents_and_copyright_pages_are_still_found_by_title() -> None:
    synopses = tuple(  # long entries, as in Oliver Twist, without a full stop
        f"Treats of the {colour} {thing} by the {place} and of the circumstances attending it"
        for colour, thing, place in islice(product(_COLOURS, _THINGS, _PLACES), 40)
    )
    run_together = " ".join(  # entries run together into one paragraph by <br/>
        f"Chapter {number}. The {colour.title()} {thing.title()}"
        for number, (colour, thing) in enumerate(product(_COLOURS, _THINGS), start=1)
    )
    copyright_page = (
        "Copyright 1892. All rights reserved.",
        *(f"Permission to reprint {line} is gratefully acknowledged." for line in synopses),
    )
    book = _book(
        ("Contents", synopses),
        ("Contents", (run_together,)),
        ("Copyright", copyright_page),
        ("Chapter 1", _prose("Oliver", 40)),  # the rest of the book is much longer
    )

    assert _words_of(synopses) > 400 and len(run_together.split()) > 100
    assert SHORT_SECTION_WORDS < _words_of(copyright_page) < 1000
    assert find_matter(book) == (Matter.CONTENTS, Matter.CONTENTS, Matter.COPYRIGHT, None)


def test_a_contents_list_run_together_with_long_titles_is_still_contents(tmp_path: Path) -> None:
    """The TXT reader keeps a contents list as one paragraph. With long titles, as in Grant's
    Memoirs ("CHAPTER IV. CORPUS CHRISTI--MEXICAN SMUGGLING--SPANISH RULE IN MEXICO
    --SUPPLYING TRANSPORTATION."), it's too long to be one entry, has too few numbers to look
    like a list and too many words to be a bare list of chapters. Each entry in it is short."""
    titles = [
        f"THE {colour} {thing}--MARCH TO THE {place}--A COUNCIL OF WAR--SUPPLYING "
        "TRANSPORTATION--ARRIVAL AT CAMP--THE RIVER IN FLOOD.".upper()
        for colour, thing, place in _SCENES[:20]
    ]
    contents = "\n\n".join(
        textwrap.fill(f"CHAPTER {number}. {title}", 70)
        for number, title in zip(_ROMANS, titles, strict=True)
    )
    chapters = "\n\n".join(
        f"CHAPTER {number}.\n\n{textwrap.fill(title, 70)}\n\n" + "\n\n".join(_prose("Grant", 4))
        for number, title in zip(_ROMANS, titles, strict=True)
    )
    path = tmp_path / "memoirs.txt"
    path.write_text(f"MEMOIRS\n\nCONTENTS\n\nVOLUME I.\n\n{contents}\n\n\n\n{chapters}\n")
    book = read_book(path)
    result = clean(book)

    listed = book.chapters[1]
    assert listed.title == "CONTENTS" and len(listed.paragraphs) == 1
    assert len(listed.paragraphs[0].split()) > 15 * len(titles)  # 17 words to an entry
    assert result.matter[:3] == (Matter.FRONT, Matter.CONTENTS, None)
    assert result.kept == list(range(2, 22))


# A play's short speeches and a poem's lines, one to a paragraph, look like the lines of a
# list. Under a "CONTENTS" heading that swallowed them they're still the book.
_SCENES = tuple(product(_COLOURS, _THINGS, _PLACES))
_SPEECHES = tuple(
    f"{speaker}. The {colour} {thing} by the {place} is here, and the evening goes on."
    for speaker, (colour, thing, place) in zip(cycle(("ALGERNON", "JACK")), _SCENES)
)
_VERSE = tuple(
    f"The {colour} {thing} beside the {place}{'.' if n % 4 == 3 else ','}"
    for n, (colour, thing, place) in enumerate(_SCENES)
)


@pytest.mark.parametrize("swallowed", [_SPEECHES, _VERSE], ids=["play", "poems"])
def test_a_contents_heading_that_swallowed_a_play_or_poems_is_not_contents(
    swallowed: tuple[str, ...],
) -> None:
    book = _book(
        ("The Importance of Being Amber", ()),
        ("Note", _prose("The editor", 2)),
        ("CONTENTS", ("Act I", "Act II", "Act I", *swallowed[:256], "Act II", *swallowed[256:])),
        title="The Importance of Being Amber",
    )

    assert all(len(line.split()) <= ENTRY_WORDS for line in swallowed)  # none of it is prose
    assert find_matter(book) == (Matter.FRONT, None, None)
    _assert_kept(book, *swallowed)


@pytest.mark.parametrize("where", ["after-a-long-introduction", "first-of-five-books"])
def test_a_contents_heading_that_swallowed_part_of_the_poems_is_not_contents(where: str) -> None:
    """The poems under "CONTENTS" can be well under a quarter of the book: after a long
    introduction, or when only the first of several books of poems sits a heading level
    down. A real contents page is a few percent of its book at most."""
    entries = ("Book I", "Book II", "Book III", "Book IV", "Book V")
    contents = ("CONTENTS", (*entries, "Book I", *_VERSE))
    if where == "after-a-long-introduction":
        introduction = (*_prose("The editor", 100), *_prose("Wordsworth", 100))
        sections = [("Introduction", introduction), contents]
    else:
        sections = [contents, *((entry, _VERSE) for entry in entries[1:])]
    book = _book(("Poems", ()), *sections, title="Poems")

    share = _words_of(contents[1]) / sum(_words_of(text) for _, text in sections)
    assert 0.1 < share < 0.25
    assert Matter.CONTENTS not in find_matter(book)
    _assert_kept(book, *_VERSE)


_ROMANS = (
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
    "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX",
)  # fmt: skip


@pytest.mark.parametrize(
    "entry",
    [
        # Tom Jones: "Chapter i. The introduction to the work, or bill of fare to the feast."
        "Chapter {number}. In which the {colour} {thing} is found by the {place}, and of what "
        "came of it afterwards.",
        "In which the {colour} {thing} is found by the {place}, and of what came of it afterwards.",
        # Gulliver's Travels: each entry is a paragraph of sentences.
        "CHAPTER {number}. The author gives some account of the {colour} {thing}. His first "
        "inducements to travel. He is shipwrecked by the {place}, and swims for his life. "
        "Gets safe on shore, is made a prisoner, and is carried up the country.",
    ],
    ids=["numbered", "in-which", "paragraphs"],
)
def test_contents_entries_that_end_a_sentence_are_still_contents(entry: str) -> None:
    entries = tuple(
        entry.format(number=number, colour=colour, thing=thing, place=place)
        for number, (colour, thing, place) in zip(_ROMANS, _SCENES, strict=False)
    )
    book = _book(("Contents", entries), ("Chapter I", (WORDS_200,)), ("Chapter II", (WORDS_200,)))

    assert all(len(line.split()) > ENTRY_WORDS for line in entries)
    assert find_matter(book) == (Matter.CONTENTS, None, None)


@pytest.mark.parametrize(
    "swallowed",
    [
        # Numbered paragraphs, as in Marcus Aurelius: "I. Of my grandfather Verus I have
        # learned…". A bare number doesn't make a paragraph a contents entry.
        tuple(
            f"{number}. {text}" for number, text in zip(_ROMANS, _prose("Verus", 20), strict=True)
        ),
        # Chapters run together into one paragraph each by <br/>: too long to be entries.
        tuple(f"CHAPTER {number}. {' '.join(_prose('Jim', 4))}" for number in _ROMANS[:8]),
        # Or all into one: each chapter in it is too long to be an entry.
        (" ".join(f"CHAPTER {number}. {' '.join(_prose('Jim', 2))}" for number in _ROMANS[:8]),),
    ],
    ids=["numbered-paragraphs", "run-together-chapters", "chapters-in-one-paragraph"],
)
def test_prose_that_starts_like_an_entry_under_a_contents_heading_is_story(
    swallowed: tuple[str, ...],
) -> None:
    book = _book(
        ("Meditations", ()),
        ("Preface", _prose("The editor", 2)),
        ("CONTENTS", ("THE FIRST BOOK", *swallowed)),
        title="Meditations",
    )

    assert find_matter(book) == (Matter.FRONT, None, None)
    _assert_kept(book, *swallowed)


# The front of Pride and Prejudice's Gutenberg text: Saintsbury's preface and then the
# list of illustrations, with no heading between them, in one section.
_PREFACE = _prose("Saintsbury", 18)
_ILLUSTRATIONS = tuple(
    f"The {colour} {thing} by the {place}{' ' * 8}{page}"
    for page, (colour, thing, place) in enumerate(islice(product(_COLOURS, _THINGS, _PLACES), 40))
)


def test_a_preface_with_a_list_of_illustrations_after_it_is_kept() -> None:
    book = _book(("", ("PREFACE", *_PREFACE, *_ILLUSTRATIONS)), ("Chapter I.", (WORDS_200,)))

    assert find_matter(book) == (None, None)
    _assert_kept(book, *_PREFACE)


def test_a_list_of_illustrations_on_its_own_is_still_a_contents_page() -> None:
    book = _book(("", _ILLUSTRATIONS), ("Chapter I.", (WORDS_200,)))
    assert find_matter(book) == (Matter.CONTENTS, None)


def test_a_preface_a_layout_model_marks_as_contents_is_kept() -> None:
    """A layout model (the optional AI pass) can mark a page of prose as a contents list. A
    run of prose paragraphs is never one, so the preface is still read. A list it marks is
    still contents, page numbers or not."""
    entries = ("Down the Rabbit-Hole", "The Pool of Tears", "A Caucus-Race and a Long Tale")
    sections = (("", _PREFACE[:4], True), ("", entries, True), ("Chapter I.", (WORDS_200,), False))
    raw = tuple(
        RawChapter(title, tuple(Block((text,), document_index=marked) for text in paragraphs))
        for title, paragraphs, marked in sections
    )
    chapters = tuple(Chapter(title, paragraphs) for title, paragraphs, _ in sections)
    book = Book("A Book", (), "en", chapters, raw=raw)

    assert clean(book).matter == (None, Matter.CONTENTS, None)
    _assert_kept(book, *_PREFACE[:4])


# A story collection without numbered chapters: a story's title with "excerpt" in
# it isn't another book's preview.
_STORIES = (
    ("The Open Window", "Vera"),
    ("The Lumber Room", "Nicholas"),
    ("Sredni Vashtar", "Conradin"),
    ("Tobermory", "Lady Blemley"),
    ("An Excerpt from a Diary", "The diarist"),
    ("The Interlopers", "Ulrich"),
    ("The Storyteller", "The bachelor"),
    ("The Schartz-Metterklume Method", "Lady Carlotta"),
)


def test_a_story_titled_excerpt_is_not_a_preview() -> None:
    stories = [(title, _prose(name, 4)) for title, name in _STORIES]
    stories[4] = (stories[4][0], ("An excerpt from the diary of a gentleman:", *stories[4][1]))
    book = _book(*stories)

    assert all(_words_of(story) < SHORT_SECTION_WORDS for _, story in stories)
    assert find_matter(book) == (None,) * 8
    _assert_kept(book, *(paragraph for _, story in stories[4:] for paragraph in story))


def test_without_numbered_chapters_a_preview_needs_an_introduction() -> None:
    stories = [(title, _prose(name, 8)) for title, name in _STORIES[:6]]
    by_title = _book(
        *stories,
        ("Excerpt from The Toys of Peace", ("A taste of the next collection, out in spring.",)),
        ("The Toys of Peace", _prose("Harvey", 4)),
    )
    by_text = _book(
        *stories,
        ("", ("Read on for an excerpt from The Toys of Peace.",)),
        ("The Toys of Peace", _prose("Harvey", 4)),
    )

    assert find_matter(by_title) == (None,) * 6 + (Matter.PREVIEW,) * 2
    assert find_matter(by_text) == (None,) * 6 + (Matter.PREVIEW,) * 2


# A novella whose prologue reads like a preview, before its "Chapter 1". The numbering only
# starts there, it doesn't start again, so it's no preview and every chapter is voiced.
_PROLOGUES = {
    "excerpt title": ("Prologue: An Excerpt from the Captain's Log", _prose("The captain", 3)),
    "excerpt opening": (
        "Prologue",
        ("An excerpt from the diary of the captain, found in 1850:", *_prose("The captain", 3)),
    ),
}
_OPENINGS = {
    "an introduction": (("Introduction", _prose("The editor", 6)),),
    "a long introduction": (("Introduction", _prose("The editor", 160)),),  # more words
    "many short sections": tuple(  # more sections
        (title, _prose("The editor", 2))
        for title in (
            "Introduction",
            "Acknowledgements",
            "A Note on the Text",
            "Chronology",
            "Further Reading",
            "Glossary",
        )
    ),
}
_NOVELLA = (
    ("Chapter 1", _prose("Ahab", 12)),
    ("Chapter 2", _prose("Ishmael", 12)),
    ("Chapter 3", _prose("Starbuck", 12)),
)


@pytest.mark.parametrize("prologue", _PROLOGUES.values(), ids=_PROLOGUES)
@pytest.mark.parametrize("opening", _OPENINGS.values(), ids=_OPENINGS)
def test_numbering_that_starts_after_the_books_own_opening_is_no_preview(
    prologue: tuple[str, tuple[str, ...]], opening: tuple[tuple[str, tuple[str, ...]], ...]
) -> None:
    book = _book(
        ("The Captain's Log", ()),
        ("Copyright", ("Copyright 1999. All rights reserved.",)),
        ("Contents", ("Introduction", "Prologue", "Chapter 1", "Chapter 2", "Chapter 3")),
        *opening,
        prologue,
        *_NOVELLA,
        title="The Captain's Log",
    )
    front = (Matter.FRONT, Matter.COPYRIGHT, Matter.CONTENTS)

    assert _words_of(prologue[1]) < SHORT_SECTION_WORDS
    assert find_matter(book) == front + (None,) * (len(opening) + 1 + len(_NOVELLA))
    _assert_kept(book, *prologue[1], *(paragraph for _, text in _NOVELLA for paragraph in text))


# A story collection that ends with a novella: the stories have no numbers, the novella's
# chapters do, and its prologue reads like a preview. Numbering that starts, after however
# much of a book, never starts a preview: a real one there is read, which loses nothing.
_COLLECTION = tuple(
    (f"The Tale of the {colour.title()} {thing.title()}", _prose(name, 40))
    for colour, thing, name in zip(
        _COLOURS,
        _THINGS,
        ("Vera", "Nicholas", "Conradin", "Tobermory", "Ulrich", "Clovis", "Harvey", "Eleanor"),
        strict=True,
    )
)
_INTRODUCTIONS = {
    **_PROLOGUES,
    "excerpt opening, short": (
        "The River Novella",
        ("An excerpt from the old ballad, which the river people sang:", "Row, the river runs."),
    ),
    "sneak peek": ("A Sneak Peek at The Toys of Peace", _prose("Eleanor", 4)),
}


@pytest.mark.parametrize("introduction", _INTRODUCTIONS.values(), ids=_INTRODUCTIONS)
def test_numbering_that_starts_after_a_story_collection_is_no_preview(
    introduction: tuple[str, tuple[str, ...]],
) -> None:
    book = _book(*_COLLECTION, introduction, *_NOVELLA)
    matter = find_matter(book)

    assert all(_words_of(story) > 2500 for _, story in _COLLECTION)  # 3 times the novella
    assert Matter.PREVIEW not in matter
    assert matter[:8] == (None,) * 8  # the stories
    assert matter[9:] == (None,) * 3  # the novella's chapters
    _assert_kept(book, *(paragraph for _, text in _NOVELLA for paragraph in text))
    if _words_of(introduction[1]) >= FRONT_MATTER_WORDS:  # a short one is front matter
        _assert_kept(book, *introduction[1])


# Long paragraphs: the contents and index checks look only at the end of a line.
def test_cleaning_a_very_long_paragraph_is_fast() -> None:
    lines = [f"Line {n} of a poem set as one paragraph, with breaks between" for n in range(5)]
    paragraph = " ".join(lines * 140)  # over 40,000 characters, like <br/>-separated lines
    book = _book(("", (paragraph,)), ("Chapter 1", (WORDS_200,)), ("", (paragraph,)))

    start = time.perf_counter()
    result = clean(book)
    elapsed = time.perf_counter() - start

    assert len(paragraph) > 40_000
    assert result.matter == (None, None, None)
    assert elapsed < 1.0  # it was 13 to 48 seconds


# Many sections: the window cleans the book again on every switch change, so the preview
# search reads each section's chapter number once, and its title before that.
@pytest.mark.parametrize("title", ["Chapter {n}", "An Excerpt from Letter {n}"])
def test_cleaning_a_book_of_thousands_of_sections_is_fast(title: str) -> None:
    sections = 5000
    words = " ".join(["word"] * 110)
    book = _book(*((title.format(n=n), (f"Section {n} has {words}.",)) for n in range(sections)))

    start = time.perf_counter()
    result = clean(book)
    elapsed = time.perf_counter() - start

    assert result.kept == list(range(sections))  # every section is read
    assert elapsed < 2.5  # it was 12 seconds for "Chapter n", and 40 for the excerpts


def test_contents_lines_with_long_titles_end_in_page_numbers() -> None:
    entry = "A very long chapter title that goes on " + "and on " * 30
    book = _book(
        ("", tuple(f"{entry}{n} ..... {n * 12}" for n in range(1, 6))),
        ("Chapter 1", (WORDS_200,)),
        ("", ("Della, 3, 7", f"{entry}watch, 12", "combs, 11, 14-19")),
    )

    assert find_matter(book) == (Matter.CONTENTS, None, Matter.INDEX)


def test_each_kind_of_matter_is_its_own_switch() -> None:
    book = _book(
        ("Contents", ("One", "Two")),
        ("Copyright", ("All rights reserved.",)),
        ("Chapter 1", (WORDS_200,)),
        ("Index", ("Della, 3", "Jim, 4", "combs, 5")),
    )

    assert clean(book).kept == [2]
    assert clean(book, CleanupOptions(skip=frozenset())).kept == [0, 1, 2, 3]
    assert clean(book, CleanupOptions(skip=frozenset({Matter.INDEX}))).kept == [0, 1, 2]
    skipped = clean(book).removed
    assert [(r.rule, r.text, r.chapter) for r in skipped] == [
        (Matter.CONTENTS, "Contents", 0),
        (Matter.COPYRIGHT, "Copyright", 1),
        (Matter.INDEX, "Index", 3),
    ]


# --- Contents and lists of illustrations under other titles ----------------------------------

# Tom Sawyer's list of illustrations (Twain, 1876): no page numbers.
TOM_SAWYER_PICTURES = (
    "Tom Sawyer", "Tom at Home", "Aunt Polly Beguiled", "A Good Opportunity", "Who\u2019s Afraid",
    "Late Home", "Jim", "\u2019Tendin\u2019 to Business", "Ain\u2019t that Work?", "Cat and Toys",
    "Amusement", "Becky Thatcher", "Paying Off", "After the Battle", "\u201cShowing Off\u201d",
    "Not Amiss", "Mary", "Tom Contemplating", "Dampened Ardor", "Youth", "Boyhood",
    "Using the \u201cBarlow\u201d", "The Church", "Necessities", "Tom as a Sunday-School Hero",
    "The Prize", "At Church", "The Model Boy", "The Church Choir", "A Side Show",
    "Result of Playing in Church", "The Pinch-Bug", "Sid", "Dentistry", "Huckleberry Finn",
    "Mother Hopkins", "Result of Tom\u2019s Truthfulness", "Tom as an Artist",
    "Interrupted Courtship", "The Master", "Vain Pleading", "Tail Piece",
    "The Grave in the Woods", "Tom Meditates", "Robin Hood and his Foe",
)  # fmt: skip
# The Pickwick Papers' detailed contents (Dickens, 1837), run together as one paragraph.
PICKWICK_CONTENTS = (
    "1. The Pickwickians 2. The first Day\u2019s Journey, and the first Evening\u2019s "
    "Adventures; with their Consequences 3. A new Acquaintance\u2014The Stroller\u2019s "
    "Tale\u2014A disagreeable Interruption, and an unpleasant Encounter 4. A Field Day and "
    "Bivouac\u2014More new Friends\u2014An Invitation to the Country 5. A short "
    "one\u2014Showing, among other Matters, how Mr. Pickwick undertook to drive, and Mr. "
    "Winkle to ride, and how they both did it 6. An old-fashioned Card-party\u2014The "
    "Clergyman\u2019s verses\u2014The Story of the Convict\u2019s Return 7. How Mr. Winkle, "
    "instead of shooting at the Pigeon and killing the Crow, shot at the Crow and wounded the "
    "Pigeon"
)
# The opening of Tom Sawyer's preface: prose, under a title that names the pictures.
PREFACE_PROSE = (
    "Most of the adventures recorded in this book really occurred; one or two were "
    "experiences of my own, the rest those of boys who were schoolmates of mine. Huck Finn is "
    "drawn from life; Tom Sawyer also, but not from an individual\u2014he is a combination of "
    "the characteristics of three boys whom I knew."
)


@pytest.mark.parametrize(
    "title",
    [
        "DETAILED CONTENTS",
        "Analytical Table of Contents",
        "General Contents",
        "Contents of Volume I.",
        "CONTENTS OF THE FIRST VOLUME",
    ],
)
def test_contents_under_a_longer_title(title: str) -> None:
    """CLEAN-17: Pickwick's 1,268-word "DETAILED CONTENTS" was read in full."""
    book = _book(
        ("THE PICKWICK PAPERS", ("By Charles Dickens",)),
        (title, (PICKWICK_CONTENTS,)),
        ("CHAPTER I. THE PICKWICKIANS", (WORDS_200,)),
        ("CHAPTER II. THE FIRST DAY\u2019S JOURNEY", (WORDS_200,)),
        title="The Pickwick Papers",
    )
    assert find_matter(book) == (Matter.FRONT, Matter.CONTENTS, None, None)


@pytest.mark.parametrize("title", ["ILLUSTRATIONS", "List of Illustrations", "PLATES"])
def test_a_list_of_illustrations_is_contents_at_any_length(title: str) -> None:
    """CLEAN-17: Tom Sawyer's 438-word list of illustrations was read in full."""
    book = _book(
        ("Contents", ("CHAPTER I. Y-o-u-u Tom", "CHAPTER II. Strong Temptations")),
        (title, TOM_SAWYER_PICTURES * 3),
        ("PREFACE", (PREFACE_PROSE, WORDS_200)),
        ("CHAPTER I. Y-o-u-u Tom", (WORDS_200,)),
        ("CHAPTER II. Strong Temptations", (WORDS_200,)),
    )

    result = clean(book)

    assert sum(len(entry.split()) for entry in TOM_SAWYER_PICTURES * 3) > 200
    assert result.matter == (Matter.CONTENTS, Matter.CONTENTS, None, None, None)
    assert result.book.chapters[2].paragraphs == (PREFACE_PROSE, WORDS_200)


def test_prose_titled_like_a_list_of_illustrations_is_read() -> None:
    """A section called "Illustrations" that is prose about them isn't a list."""
    book = _book(
        ("Illustrations", (PREFACE_PROSE, PREFACE_PROSE, "Tom Sawyer", "Aunt Polly")),
        ("CHAPTER I. Y-o-u-u Tom", (WORDS_200,)),
        ("CHAPTER II. Strong Temptations", (WORDS_200,)),
    )

    result = clean(book)

    assert result.matter == (None, None, None)
    spoken = " ".join(result.book.chapters[0].paragraphs)
    for sentence in split_sentences(PREFACE_PROSE):
        assert sentence in spoken


def test_a_short_illustrations_note_that_isnt_a_list_is_still_front_matter() -> None:
    """A section under 100 words titled as a list of illustrations, but not a list of them,
    is front matter by its title (#107's rule), as it was before lists counted as contents."""
    book = _book(
        ("ILLUSTRATIONS", ("The pictures in this edition are by John Leech.",)),
        ("CHAPTER I. Y-o-u-u Tom", (WORDS_200,)),
        ("CHAPTER II. Strong Temptations", (WORDS_200,)),
    )
    assert find_matter(book) == (Matter.FRONT, None, None)


@pytest.mark.parametrize("title", ["Contents of the Box", "The Contents", "Discontents"])
def test_a_story_titled_with_contents_is_read(title: str) -> None:
    book = _book((title, (WORDS_200,)), ("Chapter 1", (WORDS_200,)))
    assert find_matter(book) == (None, None)


# --- Copyright pages, and the afterwords that only mention printing --------------------------

# The opening of A Tale of Two Cities (Dickens, 1859).
BEST_OF_TIMES = (
    "It was the best of times, it was the worst of times, it was the age of wisdom, it was the "
    "age of foolishness, it was the epoch of belief, it was the epoch of incredulity, it was "
    "the season of Light, it was the season of Darkness, it was the spring of hope, it was the "
    "winter of despair."
)
STRAND_AFTERWORD = (
    "This story was first printed in the Strand Magazine in the winter of 1891, and readers "
    "wrote in their hundreds to ask what became of Alice. I have tried to answer them here, "
    "and to thank the friends who read every chapter as it was written."
)


@pytest.mark.parametrize(
    "afterword",
    [
        STRAND_AFTERWORD,
        "The story was first printed in England in 1891, in a monthly magazine.",
        "The letters she wrote that winter are now in the Library of Congress.",
    ],
)
def test_an_afterword_that_mentions_printing_is_read(afterword: str) -> None:
    """CLEAN-06: an afterword that says where its story was printed isn't a copyright page."""
    book = _book(
        ("Chapter 1", (WORDS_200,)),
        ("Chapter 2", (WORDS_200,)),
        ("Afterword", (afterword,)),
    )

    result = clean(book)

    assert result.matter == (None, None, None)
    assert result.book.chapters[2].paragraphs == (afterword,)
    assert 2 in result.kept


def test_an_afterword_in_an_html_book_is_read(tmp_path: Path) -> None:
    """CLEAN-06, as the bug sweep found it: a 46-word afterword after Chapter 5."""
    chapters = "".join(f"<h2>Chapter {n}</h2><p>{BEST_OF_TIMES}</p>" for n in range(1, 6))
    path = tmp_path / "afterword.html"
    path.write_text(
        "<!DOCTYPE html><html lang='en'><head><title>The Long Afternoon</title></head><body>"
        f"{chapters}<h2>Afterword</h2><p>{STRAND_AFTERWORD}</p></body></html>",
        encoding="utf-8",
    )

    result = clean(read_html(path))

    assert [result.book.chapters[i].title for i in result.kept][-1] == "Afterword"
    spoken = " ".join(p for i in result.kept for p in result.book.chapters[i].paragraphs)
    for sentence in split_sentences(STRAND_AFTERWORD):
        assert sentence in spoken


@pytest.mark.parametrize(
    "page",
    [
        "Copyright \u00a9 1998 by the Estate of the Author. All rights reserved.",
        "ISBN 0-00-000000-0",
        "Printed in the United States of America. Library of Congress Cataloging-in-Publication "
        "Data is available.",
    ],
)
def test_a_copyright_page_at_the_back_is_still_found(page: str) -> None:
    book = _book(("Chapter 1", (WORDS_200,)), ("Chapter 2", (WORDS_200,)), ("", (page,)))
    assert find_matter(book) == (None, None, Matter.COPYRIGHT)


@pytest.mark.parametrize(
    "line",
    [
        "PRINTED IN THE UNITED STATES OF AMERICA",
        "Printed in Great Britain by R. Clay and Sons, Ltd., Bungay, Suffolk.",
    ],
)
def test_a_printers_line_at_the_back_is_a_copyright_page(line: str) -> None:
    """A section that is only a printer's line, after the story, is skipped, as on 0.2."""
    book = _book(("Chapter 1", (WORDS_200,)), ("Chapter 2", (WORDS_200,)), ("", (line,)))

    result = clean(book)

    assert result.matter == (None, None, Matter.COPYRIGHT)
    assert result.kept == [0, 1]


@pytest.mark.parametrize(
    "section",
    [
        # Under 15 words, but not starting with where it was printed: a note.
        ("Afterword", ("This tale was printed in England in 1891.",)),
        # Starting with it, but 15 words or more: more than a printer's line.
        (
            "Afterword",
            ("Printed in England in 1891, the tale was read aloud at Christmas by many families.",),
        ),
        # A verse with the printer's line under it: the verse is read.
        ("L'Envoi", ("So ends the tale of the long afternoon.", "Printed in Great Britain.")),
    ],
)
def test_a_short_section_at_the_back_that_says_where_it_was_printed_is_read(
    section: tuple[str, tuple[str, ...]],
) -> None:
    book = _book(("Chapter 1", (WORDS_200,)), ("Chapter 2", (WORDS_200,)), section)

    result = clean(book)

    assert result.matter == (None, None, None)
    assert result.kept == [0, 1, 2]
    assert result.book.chapters[2].paragraphs == section[1]


def test_a_copyright_page_at_the_front_needs_one_sign() -> None:
    book = _book(
        ("", ("Printed in Great Britain by Butler and Tanner Ltd, Frome and London.",)),
        ("Preface", (STRAND_AFTERWORD, WORDS_200)),  # "printed in the Strand": not a sign
        ("Chapter 1", (WORDS_200,)),
    )
    assert find_matter(book) == (Matter.COPYRIGHT, None, None)


# The opening of "All in the golden afternoon", Carroll's poem before Alice (1865).
GOLDEN_AFTERNOON = (
    "All in the golden afternoon Full leisurely we glide; For both our oars, with little "
    "skill, By little arms are plied, While little hands make vain pretence Our wanderings to "
    "guide. Ah, cruel Three! In such an hour, Beneath such dreamy weather, To beg a tale of "
    "breath too weak To stir the tiniest feather! Yet what can one poor voice avail Against "
    "three tongues together? Imperious Prima flashes forth Her edict \u2018to begin it\u2019: In "
    "gentler tone Secunda hopes \u2018There will be nonsense in it!\u2019 While Tertia interrupts "
    "the tale Not more than once a minute. Anon, to sudden silence won, In fancy they pursue "
    "The dream-child moving through a land Of wonders wild and new, In friendly chat with bird "
    "or beast, And half believe it true."
)


def test_a_poem_on_the_page_that_says_where_it_was_printed_is_read() -> None:
    """Rackham's Alice (Project Gutenberg): "Printed in England" shares a section with
    Carroll's poem. A sign of a copyright page doesn't make a section of prose one."""
    book = _book(
        ("ALICE'S ADVENTURES IN WONDERLAND", ("Printed in England", GOLDEN_AFTERNOON)),
        ("CHAPTER I", (WORDS_200,)),
        ("CHAPTER II", (WORDS_200,)),
        title="Alice's Adventures in Wonderland / Illustrated by Arthur Rackham",
    )

    result = clean(book)

    assert result.matter == (None, None, None)
    for sentence in split_sentences(GOLDEN_AFTERNOON):
        assert sentence in " ".join(result.book.chapters[0].paragraphs)


# --- Chapters numbered with ordinals ----------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "numbered"),
    [
        ("Chapter the First", True),
        ("CHAPTER FIRST", True),
        ("Book the Second\u2014the Golden Thread", True),
        ("Stave the Third", True),
        ("CHAPTER THE LAST", True),
        ("Chapter the Twenty-First", True),
        ("The First Snow", False),
        ("Book the Thief", False),
        # Words that start like a Roman numeral aren't one.
        ("Chapter Love", False),
        ("Part Diamonds", False),
    ],
)
def test_chapters_numbered_with_ordinals(title: str, numbered: bool) -> None:
    """CLEAN-22: "Chapter the First" and "Book the Second" are numbered chapters."""
    assert is_numbered_chapter(title) is numbered


def test_a_part_numbered_with_an_ordinal_is_read() -> None:
    """CLEAN-22, A Tale of Two Cities: "Book the First" was skipped as front matter, while
    the second and third parts were read."""
    book = _book(
        ("A TALE OF TWO CITIES", ("A STORY OF THE FRENCH REVOLUTION",)),
        ("Contents", ("Book the First\u2014Recalled to Life", "CHAPTER I. The Period")),
        ("Book the First\u2014Recalled to Life", ()),
        ("CHAPTER I. The Period", (BEST_OF_TIMES,)),
        ("Book the Second\u2014the Golden Thread", ()),
        ("CHAPTER I. Five Years Later", (WORDS_200,)),
        title="A Tale of Two Cities",
    )

    result = clean(book)

    assert result.matter == (Matter.FRONT, Matter.CONTENTS, None, None, None, None)
    assert [result.book.chapters[i].title for i in result.kept] == [
        "Book the First\u2014Recalled to Life",
        "CHAPTER I. The Period",
        "Book the Second\u2014the Golden Thread",
        "CHAPTER I. Five Years Later",
    ]
    assert result.book.chapters[3].paragraphs == (BEST_OF_TIMES,)


def test_numbering_by_ordinals_that_starts_again_is_a_preview() -> None:
    book = _book(
        ("Chapter the First", (WORDS_200,)),
        ("Chapter the Second", (WORDS_200,)),
        ("Chapter the Third", (WORDS_200,)),
        ("Chapter the Fourth", (WORDS_200,)),
        ("", ("Read on for an excerpt from The Ransom of Red Chief.",)),
        ("Chapter the First", (WORDS_200,)),
    )
    assert find_matter(book) == (None,) * 4 + (Matter.PREVIEW,) * 2


@pytest.mark.parametrize(
    ("title", "shown"),
    [
        ("Chapter the First\u2014Recalled to Life", "Recalled to Life"),
        ("CHAPTER FIRST. The Period", "The Period"),
        ("Chapter the First", "Chapter the First"),
    ],
)
def test_the_window_shows_an_ordinal_chapter_by_its_title(title: str, shown: str) -> None:
    """The window's chapter list strips "Chapter N" with cleanup's NUMBER_PATTERN."""
    assert display_title(title) == shown


@pytest.mark.parametrize(
    ("line", "heading"),
    [
        ("Chapter 3", True),
        ("CHAPTER III", True),
        ("Chapter Twenty-One", True),
        ("PART TWO: Home", True),
        ("Chapter 3. The Watch", True),
        ("Chapter 3 was the hardest to write.", False),
        ("Chapters 3 and 4", False),
        ("Book the First\u2014Recalled to Life", True),
        ("CHAPTER FIRST", True),
        ("Chapter the Twenty-First. The Mail", True),
        ("Book the first of these was lost.", False),
    ],
)
def test_chapter_heading_lines(line: str, heading: bool) -> None:
    assert is_chapter_heading(line) is heading


def test_cleaning_never_loses_a_body_sentence_of_an_ordinary_book() -> None:
    paragraphs = (
        "One dollar and eighty-seven cents. That was all. And sixty cents of it was in pennies.",
        "Mr. James Dillingham Young came home. He was called “Jim.” Which is all very good.",
        "Della, being slender, had mastered the art—of looking.",
    )
    result = clean(_book(("Chapter 1", paragraphs)))

    text = " ".join(result.book.chapters[0].paragraphs)
    for paragraph in paragraphs:
        for sentence in split_sentences(paragraph):
            assert sentence in text


# --- Front matter never swallows real text (#111) ---------------------------------------------

# Hamlet's cast (Shakespeare): a short section without a title, before the first act.
HAMLET_CAST = (
    "HAMLET, Prince of Denmark.",
    "CLAUDIUS, King of Denmark, Hamlet’s uncle.",
    "The GHOST of the late king, Hamlet’s father.",
    "GERTRUDE, the Queen, Hamlet’s mother, now wife of Claudius.",
    "POLONIUS, Lord Chamberlain.",
    "HORATIO, Friend to Hamlet.",
)
# Walden's epigraph (Thoreau, 1854): 31 words.
WALDEN_EPIGRAPH = (
    "I do not propose to write an ode to dejection, but to brag as lustily as chanticleer in "
    "the morning, standing on his roost, if only to wake my neighbors up."
)
WALDEN = "Walden, and On The Duty Of Civil Disobedience"
# The Scarlet Letter's "Preface to the Second Edition" (Hawthorne, 1850): its first sentence.
SCARLET_PREFACE = (
    "Much to the author’s surprise, and (if he may say so without additional offence) "
    "considerably to his amusement, he finds that his sketch of official life, introductory "
    "to THE SCARLET LETTER, has created an unprecedented excitement in the respectable "
    "community immediately around him."
)
# Romeo and Juliet's prologue (Shakespeare): its first lines.
VERONA = (
    "Two households, both alike in dignity, In fair Verona, where we lay our scene, From "
    "ancient grudge break to new mutiny, Where civil blood makes civil hands unclean."
)
# Keats (1819): the openings of three odes.
GRECIAN_URN = (
    "Thou still unravish’d bride of quietness,",
    "Thou foster-child of silence and slow time,",
    "Sylvan historian, who canst thus express",
    "A flowery tale more sweetly than our rhyme:",
)
TO_AUTUMN = (
    "Season of mists and mellow fruitfulness,",
    "Close bosom-friend of the maturing sun;",
    "Conspiring with him how to load and bless",
    "With fruit the vines that round the thatch-eves run;",
)
NIGHTINGALE = (
    "My heart aches, and a drowsy numbness pains",
    "My sense, as though of hemlock I had drunk,",
    "Or emptied some dull opiate to the drains",
    "One minute past, and Lethe-wards had sunk:",
)
# The opening of The Importance of Being Earnest (Wilde, 1895).
EARNEST = (
    "ALGERNON. Did you hear what I was playing, Lane?",
    "LANE. I didn’t think it polite to listen, sir.",
    "ALGERNON. I’m sorry for that, for your sake. I don’t play accurately—any one "
    "can play accurately—but I play with wonderful expression.",
)


def _letters(text: str) -> str:
    return "".join(character for character in text.casefold() if character.isalpha())


def _assert_planned(result: CleanupResult, *paragraphs: str) -> None:
    """Every word of ``paragraphs`` reaches the voice: it's in the chunks planned for the
    sections cleanup keeps. (Text prep spells numbers out, so these paragraphs have none.)"""
    plan = plan_chunks(result.book, 200, chapters=result.kept)
    planned = _letters(" ".join(chunk.text for chunks in plan for chunk in chunks))
    for paragraph in paragraphs:
        assert _letters(paragraph) in planned


def _kept_titles(result: CleanupResult) -> list[str]:
    return [result.book.chapters[index].title for index in result.kept]


@pytest.mark.parametrize(
    "sections",
    [
        (
            ("Act I", ()),
            ("Scene 1", _prose("Horatio", 2)),
            ("Scene 2", _prose("Marcellus", 2)),
            ("Act II", ()),
            ("Scene 1", _prose("Ophelia", 2)),
        ),
        # As in Standard Ebooks' Hamlet, each scene with its place.
        (
            ("ACT I", ()),
            ("SCENE I. Elsinore. A platform before the Castle.", _prose("Horatio", 2)),
            ("SCENE II. A room of state in the Castle.", _prose("Claudius", 2)),
            ("ACT II", ()),
            ("SCENE I. A room in Polonius’s house.", _prose("Ophelia", 2)),
        ),
        # Siddhartha's parts, numbered with an ordinal first.
        (
            ("FIRST PART", ()),
            ("THE SON OF THE BRAHMAN", _prose("Siddhartha", 2)),
            ("WITH THE SAMANAS", _prose("Govinda", 2)),
            ("SECOND PART", ()),
            ("KAMALA", _prose("Kamala", 2)),
        ),
        # Romeo and Juliet: a short prologue before the first act.
        (
            ("Prologue", (VERONA,)),
            ("ACT I", ()),
            ("SCENE I. Verona. A public place.", _prose("Sampson", 2)),
            ("ACT II", ()),
            ("SCENE I. A lane by the wall of Capulet’s orchard.", _prose("Romeo", 2)),
        ),
        # A cast without a title before the first act.
        (
            ("", HAMLET_CAST),
            ("ACT I", ()),
            ("SCENE I. Elsinore. A platform before the Castle.", _prose("Horatio", 2)),
            ("ACT II", ()),
            ("SCENE I. A room in Polonius’s house.", _prose("Ophelia", 2)),
        ),
        # A stage direction or a scene's setting without a title under the first act.
        (
            ("ACT I", ()),
            ("", ("A room in the castle. Enter HAMLET and HORATIO.",)),
            ("Scene 1", _prose("Horatio", 2)),
            ("ACT II", ()),
            ("Scene 2", _prose("Ophelia", 2)),
        ),
        (
            ("The Play", ()),
            ("ACT I", ()),
            ("", ("SCENE: Morning-room in Algernon’s flat in Half-Moon Street.",)),
            ("Scene 1", _prose("Algernon", 2)),
            ("ACT II", ()),
            ("Scene 2", _prose("Lane", 2)),
        ),
    ],
    ids=[
        "acts",
        "acts-and-placed-scenes",
        "ordinal-parts",
        "prologue-and-acts",
        "cast-and-acts",
        "act-and-stage-direction",
        "heading-act-and-setting",
    ],
)
def test_the_first_parts_heading_is_read_like_the_others(
    sections: tuple[tuple[str, tuple[str, ...]], ...],
) -> None:
    """#111: a title with no text before the first numbered chapter was front matter, so
    the first act's or part's heading was skipped and the later ones were read."""
    result = clean(_book(*sections, title="Hamlet"))
    # The book's own heading over the rest ("The Play") is still front matter.
    heading = 1 if sections[0][0] == "The Play" else 0

    assert result.matter == (Matter.FRONT,) * heading + (None,) * (len(sections) - heading)
    assert _kept_titles(result) == [title for title, _ in sections[heading:]]
    _assert_planned(result, *(paragraph for _, text in sections for paragraph in text))


def test_a_named_parts_heading_after_the_title_page_is_read() -> None:
    sections = (
        ("", ("THE TWO WORLDS", "by A. Writer")),
        ("The Old World", ()),
        ("Chapter 1", _prose("Ada", 2)),
        ("Chapter 2", _prose("Bea", 2)),
        ("The New World", ()),
        ("Chapter 3", _prose("Cal", 2)),
    )
    result = clean(_book(*sections, title="The Two Worlds"))

    assert result.matter == (Matter.FRONT, *(None,) * 5)
    assert _kept_titles(result) == [title for title, _ in sections[1:]]
    _assert_planned(result, *(paragraph for _, text in sections[1:] for paragraph in text))


@pytest.mark.parametrize(
    ("heading", "title"),
    [
        ("WALDEN", WALDEN),  # the book's main title
        ("Walden; or, Life in the Woods", "Walden"),  # the book's title with more
        ("Henry David Thoreau", WALDEN),  # the author
        ("Illustrated by Henry Holiday", WALDEN),  # a credit
        ("Dedication", WALDEN),
        ("Epigraph", WALDEN),
        ("Introduction", WALDEN),  # only a heading over the sections after it
        ("Produced by volunteers", WALDEN),
        ("BY", WALDEN),  # a credit line's first piece, over the author's name
    ],
)
def test_a_title_alone_that_isnt_a_parts_heading_is_still_front_matter(
    heading: str, title: str
) -> None:
    book = Book(
        title,
        ("Henry David Thoreau",),
        "en",
        (
            Chapter("Contents", ("Economy", "Where I Lived, and What I Lived For")),
            Chapter(heading, ()),
            Chapter("Economy", _prose("Thoreau", 2)),
            Chapter("Where I Lived, and What I Lived For", _prose("Thoreau", 2)),
        ),
    )
    assert find_matter(book) == (Matter.CONTENTS, Matter.FRONT, None, None)


def test_the_books_own_heading_over_its_sections_is_still_front_matter() -> None:
    """The first section is a part's heading only if it's numbered as one: "<h1>The
    Book</h1>" over the chapters is the book's own heading."""
    book = _book(("The Book", ()), ("Chapter 1", _prose("Ada", 2)), ("Chapter 2", _prose("Bea", 2)))
    assert find_matter(book) == (Matter.FRONT, None, None)


def test_a_short_preface_to_an_edition_is_read() -> None:
    """finish #95: "Preface to the Second Edition" was skipped by the "edition" title rule."""
    result = clean(
        _book(
            ("Preface to the Second Edition", (SCARLET_PREFACE,)),
            ("The Custom-House", _prose("Hester", 2)),
            ("Chapter I. The Prison-Door", _prose("Pearl", 2)),
        )
    )

    assert result.matter == (None, None, None)
    _assert_planned(result, SCARLET_PREFACE)


@pytest.mark.parametrize("title", ["Note on this Edition", "About This Edition", "Epigraph"])
def test_a_short_note_on_the_edition_is_still_front_matter(title: str) -> None:
    book = _book(
        (title, ("This edition follows the text of the first, with its spelling.",)),
        ("Chapter I. The Prison-Door", _prose("Pearl", 2)),
        ("Chapter II. The Market-Place", _prose("Hester", 2)),
    )
    assert find_matter(book) == (Matter.FRONT, None, None)


SCARLET_PREFACE_LONG = (
    f"{SCARLET_PREFACE} It could hardly have been more violent, indeed, had he burned down the "
    "Custom-House, and quenched its last smoking ember in the blood of a certain venerable "
    "personage, against whom he is supposed to cherish a peculiar malevolence. As the public "
    "disapprobation would weigh very heavily on him, were he conscious of deserving it, the "
    "author begs leave to say, that he has carefully read over the introductory pages, with a "
    "purpose to alter or expunge whatever might be found amiss, and to make the best "
    "reparation in his power for the atrocities of which he has been adjudged guilty."
)


LONG_NOTICE = (
    "Copyright 1998 by the Estate of the Author. All rights reserved. No part of this "
    "publication may be reproduced, stored in a retrieval system, or transmitted, in any form "
    "or by any means, electronic, mechanical, photocopying, recording or otherwise, without "
    "the prior written permission of the publisher. This book is sold subject to the condition "
    "that it shall not, by way of trade or otherwise, be lent, resold, hired out, or otherwise "
    "circulated without the publisher's prior consent in any form of binding or cover other "
    "than that in which it is published and without a similar condition including this "
    "condition being imposed on the subsequent purchaser."
)


@pytest.mark.parametrize("title", ["Copyright", "Imprint"])
def test_prose_a_copyright_heading_swallowed_is_read(title: str) -> None:
    """A section titled "Copyright" under 400 words was skipped whatever it held. A preface
    or an afterword the heading swallowed is read, with the publisher's line before it. (A
    notice in its text, "Copyright 1850", is the text rule's to weigh: see _says_copyright.)"""
    copyright_lines = ("Published by Ticknor, Reed, and Fields, Boston.",)
    front = _book(
        (title, (*copyright_lines, SCARLET_PREFACE_LONG)),
        ("Chapter I. The Prison-Door", _prose("Pearl", 2)),
        ("Chapter II. The Market-Place", _prose("Hester", 2)),
    )
    back = _book(
        ("Chapter I. The Prison-Door", _prose("Pearl", 2)),
        ("Chapter II. The Market-Place", _prose("Hester", 2)),
        (title, (*copyright_lines, SCARLET_PREFACE_LONG)),
    )

    for book in (front, back):
        result = clean(book)
        assert result.matter == (None, None, None)
        _assert_planned(result, SCARLET_PREFACE_LONG)


def test_a_swallowed_preface_that_says_right_is_read() -> None:
    """finish #146 review: "right" ("was right about it") isn't "rights", so a preface a
    "Copyright" heading swallowed that says it is still read."""
    preface = f"{SCARLET_PREFACE_LONG} He was right about it, and he knew it."
    for book in (
        _book(
            ("Copyright", (preface,)),
            ("Chapter 1", _prose("Ada", 2)),
            ("Chapter 2", _prose("Bea", 2)),
        ),
        _book(
            ("Chapter 1", _prose("Ada", 2)),
            ("Chapter 2", _prose("Bea", 2)),
            ("Copyright", (preface,)),
        ),
    ):
        result = clean(book)
        assert result.matter == (None, None, None)
        _assert_planned(result, preface)


@pytest.mark.parametrize(
    "paragraphs",
    [
        (LONG_NOTICE,),
        (SE_UNCOPYRIGHT,),
        (
            "This ebook is based on a transcription produced for Project Gutenberg, and was "
            "proofread by volunteers against the first edition. "
            + " ".join(["The volunteers read each page again, line by line."] * 10),
        ),
    ],
    ids=["notice", "uncopyright", "producer"],
)
def test_a_copyright_page_with_long_paragraphs_is_still_skipped(
    paragraphs: tuple[str, ...],
) -> None:
    for title in ("Copyright", "Uncopyright"):
        front = _book(
            (title, paragraphs),
            ("Chapter 1", _prose("Ada", 2)),
            ("Chapter 2", _prose("Bea", 2)),
        )
        back = _book(
            ("Chapter 1", _prose("Ada", 2)),
            ("Chapter 2", _prose("Bea", 2)),
            (title, paragraphs),
        )
        assert find_matter(front) == (Matter.COPYRIGHT, None, None)
        assert find_matter(back) == (None, None, Matter.COPYRIGHT)


@pytest.mark.parametrize(
    ("opening", "title"),
    [
        ((WALDEN_EPIGRAPH,), WALDEN),
        # Its first line is the book's title, as a title page's would be.
        (HAMLET_CAST, "Hamlet, Prince of Denmark"),
        (
            (
                "The rain had not stopped for three days when the letter came.",
                "Nobody in the house would touch it.",
            ),
            "A Book",
        ),
        (("To my wife, who made this possible.",), "A Book"),
    ],
    ids=["epigraph", "cast", "prose", "dedication"],
)
def test_short_text_without_a_title_before_the_first_title_is_read(
    opening: tuple[str, ...], title: str
) -> None:
    """fix #129 #1 and #2: a short section without a title (Walden's 31-word epigraph,
    Hamlet's cast) was front matter by its size alone."""
    result = clean(
        _book(
            ("", opening),
            ("Economy", _prose("Thoreau", 2)),
            ("Where I Lived, and What I Lived For", _prose("Thoreau", 2)),
            title=title,
        )
    )

    assert result.matter == (None, None, None)
    _assert_planned(result, *opening)


@pytest.mark.parametrize(
    ("opening", "kind"),
    [
        (("WALDEN", "by Henry David Thoreau"), Matter.FRONT),  # a title page
        (("WALDEN", "OR", "LIFE IN THE WOODS", "BY", "HENRY D. THOREAU"), Matter.FRONT),
        ((WALDEN,), Matter.FRONT),  # a half-title
        (("Henry David Thoreau",), Matter.FRONT),
        (("Illustrated by Henry Holiday",), Matter.FRONT),
        (("Produced by volunteers.",), Matter.FRONT),
        (("(Additional editing by Jose Menendez)",), Matter.FRONT),
        (("The Millennium Fulcrum Edition, 1991",), Matter.FRONT),  # a producer's note
        (("This eBook is for the use of anyone anywhere at no cost.",), Matter.FRONT),
        ((), Matter.FRONT),
        # A contents list that lost its heading.
        (("Economy", "Where I Lived, and What I Lived For", "Reading", "Sounds"), Matter.CONTENTS),
        (("CONTENTS", "Economy", "Where I Lived, and What I Lived For"), Matter.CONTENTS),
        (("Economy ..... 1", "Reading ..... 74", "Sounds ..... 85"), Matter.CONTENTS),
        (("I. Economy", "II. Where I Lived", "III. Reading", "IV. Sounds"), Matter.CONTENTS),
    ],
)
def test_a_title_page_without_a_title_is_still_front_matter(
    opening: tuple[str, ...], kind: Matter
) -> None:
    book = Book(
        WALDEN,
        ("Henry David Thoreau",),
        "en",
        (
            Chapter("", opening),
            Chapter("Economy", _prose("Thoreau", 2)),
            Chapter("Where I Lived, and What I Lived For", _prose("Thoreau", 2)),
            Chapter("Reading", _prose("Thoreau", 2)),
            Chapter("Sounds", _prose("Thoreau", 2)),
        ),
    )
    assert find_matter(book)[0] is kind


def test_a_title_and_its_credit_over_the_first_storys_heading_is_read() -> None:
    """An old Project Gutenberg TXT file (advsh10.txt) gives neither its title nor its
    author: the book is titled by the file's name. Its first section holds the title page on
    one line, the stories run together and the first story's heading. Nothing says the
    heading isn't the book's, so the section is read rather than lose it (finish #146)."""
    opening = (
        "THE ADVENTURES OF SHERLOCK HOLMES by ARTHUR CONAN DOYLE",
        "A Scandal in Bohemia The Red-headed League The Man with the Twisted Lip",
        "ADVENTURE I. A SCANDAL IN BOHEMIA",
    )
    result = clean(
        _book(
            ("", opening),
            ("I.", _prose("Holmes", 2)),
            ("II.", _prose("Watson", 2)),
            ("III.", _prose("Irene", 2)),
            title="files_1661_old_advsh10",
        )
    )

    assert result.matter == (None, None, None, None)
    _assert_planned(result, *opening)


PARADISE_LOST = (
    "Of Man’s first disobedience, and the fruit of that forbidden tree whose mortal taste "
    "brought death into the World, and all our woe."
)


@pytest.mark.parametrize(
    "attribution",
    ["Paradise Lost by John Milton", "From Paradise Lost by John Milton"],
)
@pytest.mark.parametrize("authors", [("Henry David Thoreau",), ()], ids=["author", "no-author"])
def test_an_epigraphs_title_and_credit_doesnt_make_it_front_matter(
    attribution: str, authors: tuple[str, ...]
) -> None:
    """finish #146 review: an untitled epigraph whose attribution is another book's title
    and its author was taken for a title page and skipped."""
    book = Book(
        "Walden",
        authors,
        "en",
        (
            Chapter("", (PARADISE_LOST, attribution)),
            Chapter("Economy", _prose("Thoreau", 2)),
            Chapter("Chapter 1", _prose("Thoreau", 2)),
            Chapter("Chapter 2", _prose("Thoreau", 2)),
        ),
    )
    result = clean(book)

    assert result.matter == (None, None, None, None)
    _assert_planned(result, PARADISE_LOST, attribution)


def test_a_bracketed_line_doesnt_name_a_book_without_a_main_title() -> None:
    """finish #146 review: a book titled "(Untitled)" has no main title, and a line opening
    with "(" has none either, so a bracketed stage direction counted as naming the book."""
    direction = "(The scene is laid in London, in the year eighteen ninety.)"
    result = clean(
        Book(
            "(Untitled)",
            (),
            "en",
            (
                Chapter("", (direction,)),
                Chapter("Act I", _prose("Ada", 2)),
                Chapter("Act II", _prose("Bea", 2)),
            ),
        )
    )

    assert result.matter == (None, None, None)
    _assert_planned(result, direction)


def test_a_short_untitled_piece_doesnt_end_the_opening_run() -> None:
    """An epigraph before the title page is read, and the title page and contents after it
    are still found, as they were when the epigraph was skipped (an old Project Gutenberg
    HTML file sets its title page as headings, with no author to match)."""
    sections = (
        ("", (WALDEN_EPIGRAPH,)),
        ("WALDEN", ()),
        ("BY", ()),
        ("HENRY DAVID THOREAU", ()),
        ("CONTENTS", ("Economy", "Where I Lived, and What I Lived For")),
        ("Economy", _prose("Thoreau", 2)),
        ("Where I Lived, and What I Lived For", _prose("Thoreau", 2)),
    )
    result = clean(_book(*sections, title=WALDEN))

    assert result.matter == (
        None, Matter.FRONT, Matter.FRONT, Matter.FRONT, Matter.CONTENTS, None, None,
    )  # fmt: skip
    _assert_planned(result, WALDEN_EPIGRAPH, *(p for _, text in sections[5:] for p in text))


# The Gold-Bug's motto (Poe, 1843).
GOLD_BUG_MOTTO = (
    "What ho! what ho! this fellow is dancing mad! He hath been bitten by the Tarantula.",
    "All in the Wrong.",
)


@pytest.mark.parametrize("heading", ["The Gold-Bug", "THE GOLD-BUG.", ""])
def test_a_motto_under_the_books_title_is_read(heading: str) -> None:
    """finish #94: a section titled with the book's title was a half-title page whatever it
    held, so The Gold-Bug's motto under its title was skipped. A line of the book's own text
    that ends a sentence keeps the section, heading and all. Without a heading, the title is
    the section's first line."""
    under = GOLD_BUG_MOTTO if heading else ("THE GOLD-BUG.", *GOLD_BUG_MOTTO)
    sections = (
        (heading, under),
        ("I", _prose("Legrand", 2)),
        ("II", _prose("Jupiter", 2)),
        ("III", _prose("Kidd", 2)),
    )
    result = clean(_book(*sections, title="The Gold-Bug"))

    assert result.matter == (None,) * 4
    _assert_planned(result, *(line for _, text in sections for line in text))


@pytest.mark.parametrize(
    "under",
    [
        ("Edgar Allan Poe",),
        ("by Edgar Allan Poe",),
        ("A Novel",),
        ("A Tale.",),
        ("THE GOLD-BUG", "BY EDGAR A. POE.", "PHILADELPHIA:", "Published by Grigg & Elliot, 1843."),
        ("With illustrations by F. O. C. Darley.", "First published in 1843."),
    ],
    ids=["author", "credit", "a-novel", "a-tale", "title-page", "publisher"],
)
@pytest.mark.parametrize("heading", ["The Gold-Bug", ""])
def test_a_half_title_or_title_page_is_still_front_matter(
    under: tuple[str, ...], heading: str
) -> None:
    """A half-title page holds the book's title and maybe its author, a credit, a subtitle or
    who published it: none of that is a sentence of the book's own."""
    first = under if heading else ("The Gold-Bug", *under)
    book = Book(
        "The Gold-Bug",
        ("Edgar Allan Poe",),
        "en",
        (
            Chapter(heading, first),
            Chapter("I", _prose("Legrand", 2)),
            Chapter("II", _prose("Jupiter", 2)),
        ),
    )
    assert find_matter(book) == (Matter.FRONT, None, None)


# The Scarlet Letter's preface (Hawthorne, 1850), cut into three paragraphs of over 100 words.
HAWTHORNE = (
    "It is a little remarkable, that though disinclined to talk overmuch of myself and my "
    "affairs at the fireside, and to my personal friends, an autobiographical impulse should "
    "twice in my life have taken possession of me in addressing the public. The first time was "
    "three or four years since, when I favoured the reader, inexcusably, and for no earthly "
    "reason that either the indulgent reader or the intrusive author could imagine, with a "
    "description of my way of life in the deep quietude of an Old Manse. And now, because, "
    "beyond my deserts, I was happy enough to find a listener or two on the former occasion, "
    "I again seize the public by the button, and talk of my three years\u2019 experience in a "
    "Custom-House.",
    "The example of the famous \u201cP. P., Clerk of this Parish,\u201d was never more "
    "faithfully followed. The truth seems to be, however, that when he casts his leaves forth "
    "upon the wind, the author addresses, not the many who will fling aside his volume, or "
    "never take it up, but the few who will understand him better than most of his schoolmates "
    "or lifemates. Some authors, indeed, do far more than this, and indulge themselves in such "
    "confidential depths of revelation as could fittingly be addressed only and exclusively to "
    "the one heart and mind of perfect sympathy; as if the printed book, thrown at large on the "
    "wide world, were certain to find out the divided segment of the writer\u2019s own nature.",
    "It is scarcely decorous, however, to speak all, even where we speak impersonally. But, as "
    "thoughts are frozen and utterance benumbed unless the speaker stand in some true relation "
    "with his audience, it may be pardonable to imagine that a friend, a kind and apprehensive, "
    "though not the closest friend, is listening to our talk; and then, a native reserve being "
    "thawed by this genial consciousness, we may prate of the circumstances that lie around "
    "us, and even of ourself, but still keep the inmost Me behind its veil. To this extent, "
    "and within these limits, an author, methinks, may be autobiographical, without violating "
    "either the reader\u2019s rights or his own.",
)


@pytest.mark.parametrize(
    "notice",
    [(), ("Entered according to Act of Congress, in the year 1850, by Nathaniel Hawthorne.",)],
)
def test_a_preface_under_a_copyright_heading_is_read(notice: tuple[str, ...]) -> None:
    """A section titled "Copyright" under 400 words was a copyright page whatever it held, so
    a preface the heading swallowed (as an EPUB of The Scarlet Letter can file it) was
    skipped. A paragraph of 100 words or more with no notice in it is the book's own. (A
    section with a notice such as "All rights reserved" is judged by its text too: see
    cleanup's _says_copyright.)"""
    sections = (
        ("Copyright", (*notice, *HAWTHORNE)),
        ("Chapter I. The Prison-Door", _prose("Hester", 2)),
        ("Chapter II. The Market-Place", _prose("Pearl", 2)),
    )
    assert all(len(paragraph.split()) >= FRONT_MATTER_WORDS for paragraph in HAWTHORNE)

    result = clean(_book(*sections, title="The Scarlet Letter"))

    assert result.matter == (None, None, None)
    _assert_planned(result, *HAWTHORNE)


def test_a_copyright_page_with_long_notices_is_still_skipped() -> None:
    notices = (
        "Copyright \u00a9 1998 by A. Writer. All rights reserved. No part of this book may be "
        "reproduced or transmitted in any form or by any means, electronic or mechanical, "
        "including photocopying, recording, or by any information storage and retrieval system, "
        "without permission in writing from the publisher, except by a reviewer who may quote "
        "brief passages in a review to be printed in a magazine or newspaper, and except for the "
        "uses permitted by the copyright law of the country where this book was printed and "
        "bought, which the reader should check before copying any part of it for any reason.",
        "ISBN 0-00-000000-0",
        "Printed in the United States of America",
    )
    book = _book(
        ("Copyright", notices),
        ("Chapter 1", _prose("Ada", 2)),
        ("Chapter 2", _prose("Bea", 2)),
    )
    assert len(notices[0].split()) >= FRONT_MATTER_WORDS
    assert find_matter(book) == (Matter.COPYRIGHT, None, None)


def test_a_title_page_with_the_preface_on_it_is_read() -> None:
    """A Christmas Carol (Project Gutenberg's text): the title page and the preface come as
    one short section without a title. The preface is read, and the title page with it."""
    preface = (
        "I have endeavoured in this Ghostly little book, to raise the Ghost of an Idea, which "
        "shall not put my readers out of humour with themselves, with each other, with the "
        "season, or with me. May it haunt their houses pleasantly, and no one wish to lay it."
    )
    opening = ("A CHRISTMAS CAROL", "IN PROSE", "BEING A GHOST STORY OF CHRISTMAS", preface)
    result = clean(
        Book(
            "A Christmas Carol",
            ("Charles Dickens",),
            "en",
            (
                Chapter("", opening),
                Chapter("STAVE I. MARLEY’S GHOST", _prose("Scrooge", 2)),
                Chapter("STAVE II. THE FIRST OF THE THREE SPIRITS", _prose("Scrooge", 2)),
            ),
        )
    )

    assert result.matter == (None, None, None)
    _assert_planned(result, *opening)


_ODES = (("To Autumn", TO_AUTUMN), ("Ode to a Nightingale", NIGHTINGALE))
_ACTS = (("SECOND ACT", _prose("Algernon", 2)), ("THIRD ACT", _prose("Lane", 2)))


@pytest.mark.parametrize(
    ("contents", "swallowed", "after"),
    [
        # A poem's heading the reader missed: the poem is filed under "Contents".
        (("Ode on a Grecian Urn", "To Autumn", "Ode to a Nightingale"), GRECIAN_URN, _ODES),
        (
            ("ODE ON A GRECIAN URN ..... 1", "TO AUTUMN ..... 3", "ODE TO A NIGHTINGALE ..... 5"),
            GRECIAN_URN,
            _ODES,
        ),
        # The first act of a play.
        (("FIRST ACT", "SECOND ACT", "THIRD ACT"), EARNEST, _ACTS),
        # The poem's date or place on its last line, which has a list's marks alone.
        (
            ("Ode on a Grecian Urn", "To Autumn", "Ode to a Nightingale"),
            (*GRECIAN_URN, "1819."),
            _ODES,
        ),
        (
            ("Ode on a Grecian Urn", "To Autumn", "Ode to a Nightingale"),
            (*GRECIAN_URN, "May, 1819."),
            _ODES,
        ),
        (
            ("Ode on a Grecian Urn", "To Autumn", "Ode to a Nightingale"),
            (*GRECIAN_URN, "September 19, 1819"),
            _ODES,
        ),
        (
            ("ODE ON A GRECIAN URN ..... 1", "TO AUTUMN ..... 3", "ODE TO A NIGHTINGALE ..... 5"),
            (*GRECIAN_URN, "Winchester,", "September 19, 1819."),
            _ODES,
        ),
        (
            ("Ode on a Grecian Urn", "To Autumn", "Ode to a Nightingale"),
            (*GRECIAN_URN, "Winchester", "1819"),
            _ODES,
        ),
        # A speech ending in "I." ("I." looks like a numeral).
        (("FIRST ACT", "SECOND ACT", "THIRD ACT"), (*EARNEST, "ALGERNON. Not I."), _ACTS),
    ],
    ids=[
        "poem",
        "poem-after-page-numbers",
        "scene",
        "poem-and-year",
        "poem-and-month",
        "poem-and-date",
        "poem-place-and-date-after-page-numbers",
        "poem-place-and-year",
        "scene-ending-in-I",
    ],
)
@pytest.mark.parametrize("heading", ["Contents", ""], ids=["titled", "untitled"])
def test_a_poem_or_a_scene_a_contents_heading_swallowed_is_read(
    contents: tuple[str, ...],
    swallowed: tuple[str, ...],
    after: tuple[tuple[str, tuple[str, ...]], ...],
    heading: str,
) -> None:
    """finish #98: a contents list with a short poem or scene after it was skipped, the poem
    or scene with it. A heading swallows what comes after it, so the list doesn't end its
    section."""
    result = clean(_book((heading, (*contents, *swallowed)), *after, ("Notes", _prose("Keats", 2))))

    assert result.matter == (None,) * (len(after) + 2)
    _assert_planned(result, *swallowed, *(line for _, text in after for line in text))


@pytest.mark.parametrize(
    "contents",
    [
        ("The Ode", "The Sonnet", "The Elegy"),  # titles of sections not found
        ("To Autumn", "Ode to a Nightingale", "Lines Written in the Highlands"),
        # A synopsis under each entry.
        (
            "CHAPTER I. Down the Rabbit-Hole",
            "Alice is bored, and follows a white rabbit down a hole into a hall of doors.",
            "CHAPTER II. The Pool of Tears",
            "Alice grows and shrinks, and swims in a pool of her own tears.",
            "CHAPTER III. A Caucus-Race and a Long Tale",
        ),
        (
            "Down the Rabbit-Hole . . . . . 1",
            "The Pool of Tears . . . . . 12",
            "A Caucus-Race and a Long Tale . . . . . 21",
            "[Transcriber’s note: the page numbers are those of the first edition.]",
        ),
        ("PART ONE PART TWO PART THREE",),
        ("Curvature of Curves . . . . 109 XIII. Other Useful Dodges . . . . 120",),
        # Titles run together, as the TXT reader keeps a list, with a misprinted entry.
        (
            "THE GOLDEN BIRD HANS IN LUCK JORINDA AND JORINDEL THE JUNIPER-TREE "
            "the juniper-tree. THE WEDDING OF MRS FOX FIRST STORY SECOND STORY",
        ),
        # Unfound titles with page numbers: no line has a mark only a list's has, but they
        # make a run.
        ("The Ode 1", "The Sonnet 5", "The Elegy 9"),
        ("The Ode 1", "The Sonnet 5", "The Elegy 9", "Index 312"),
        # Found titles, and a page number alone after the last.
        ("To Autumn", "Ode to a Nightingale", "312"),
    ],
    ids=[
        "unfound-titles",
        "found-titles",
        "synopses",
        "transcribers-note",
        "parts",
        "leaders",
        "titles-run-together",
        "unfound-titles-and-pages",
        "unfound-titles-and-index",
        "found-titles-and-page",
    ],
)
def test_a_contents_list_that_ends_its_section_is_still_contents(
    contents: tuple[str, ...],
) -> None:
    book = _book(
        ("Preface", _prose("Keats", 2)),
        ("Contents", contents),
        ("To Autumn", TO_AUTUMN),
        ("Ode to a Nightingale", NIGHTINGALE),
    )
    assert find_matter(book)[1] is Matter.CONTENTS


def test_a_contents_list_with_an_editors_note_after_it_is_read() -> None:
    """Poe's Works, vol. 2: an editor's note in brackets follows the list. It isn't a
    transcriber's note, so it isn't the list's apparatus: the section is read, list and all,
    rather than lose the note (finish #146 review)."""
    note = (
        "[Redactor’s Note—Some endnotes are by Poe and some were added by Griswold. In "
        "this volume the notes are at the end.]"
    )
    contents = ("To Autumn", "Ode to a Nightingale", "NOTES TO THE SECOND VOLUME", note)
    result = clean(
        _book(
            ("Preface", _prose("Keats", 2)),
            ("Contents", contents),
            ("To Autumn", TO_AUTUMN),
            ("Ode to a Nightingale", NIGHTINGALE),
        )
    )

    assert result.matter == (None, None, None, None)
    _assert_planned(result, note)
