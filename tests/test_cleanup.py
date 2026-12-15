"""The cleanup rules on their own, for any format: line joining, furniture, links, captions,
footnotes, and front and back matter."""

from __future__ import annotations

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
    Matter,
    clean,
    find_matter,
    is_caption,
    is_chapter_heading,
    is_page_number,
    join_lines,
)
from tomecast.readers import read_book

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
    ],
)
def test_links_are_removed(paragraph: str, cleaned: str, removed: list[str]) -> None:
    result = clean(_book(("One", (paragraph, "More text."))))

    assert result.book.chapters[0].paragraphs[0] == cleaned
    assert [r.text for r in result.removed if r.rule == "links"] == removed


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
    opening = (
        ("", ("The Gift of the Magi",)),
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
    )
    unnumbered = _book(*opening, ("The Story", (WORDS_200,)))

    assert find_matter(book) == (
        Matter.FRONT, None, Matter.CONTENTS, None, None, None, Matter.FRONT, Matter.FRONT, None,
    )  # fmt: skip
    assert find_matter(unnumbered) == (Matter.FRONT, None, Matter.CONTENTS, None)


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


def test_an_uncopyright_is_a_copyright_page() -> None:
    """Standard Ebooks call their public-domain dedication "Uncopyright". Theirs is 345
    words, with no copyright notice to find it by its text."""
    book = _book(
        ("Chapter 1", (WORDS_200,)),
        ("Uncopyright", (WORDS_200, " ".join(["word"] * 144) + " end.")),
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
