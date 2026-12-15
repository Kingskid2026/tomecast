"""The cleanup rules on their own, for any format: line joining, furniture, links, captions,
footnotes, and front and back matter."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest
from epub_factory import NavPoint, Page, build_epub
from format_factory import build_docx, fb2_document

from tomecast.book import MARKER_END, MARKER_START, Band, Block, Book, Chapter, RawChapter, Role
from tomecast.chunking import split_sentences
from tomecast.cleanup import (
    CleanupOptions,
    Footnotes,
    Matter,
    clean,
    find_matter,
    is_caption,
    is_chapter_heading,
    is_numbered_chapter,
    is_page_number,
    join_lines,
)
from tomecast.gui.models import display_title
from tomecast.readers import read_book, read_html

WORDS_200 = " ".join(["word"] * 199) + " end."


def _book(*chapters: tuple[str, tuple[str, ...]], title: str = "A Book") -> Book:
    return Book(title, (), "en", tuple(Chapter(t, p) for t, p in chapters))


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
    ],
)
def test_lines_join_into_a_paragraph(lines: list[str], joined: str) -> None:
    assert join_lines(lines) == joined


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
    """Standard Ebooks call their public-domain dedication "Uncopyright"."""
    book = _book(
        ("Chapter 1", (WORDS_200,)),
        ("Uncopyright", (WORDS_200, WORDS_200)),  # too long to be found by its text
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
