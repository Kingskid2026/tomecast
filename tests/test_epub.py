"""Tests for the EPUB reader. Every book here is built on the fly by ``epub_factory``."""

import base64
import random
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Literal
from xml.sax.saxutils import escape

import pytest
from epub_factory import (
    DEFLATE64,
    XHTML_1_1_DOCTYPE,
    NavPoint,
    Page,
    break_checksum,
    build_epub,
    damage_file,
    mark_compression,
    replace_in_file,
    tiny_png,
    without_file,
    xhtml,
)
from format_factory import ALICE_1, ALICE_2, ALICE_3, ISHMAEL, sentences_of
from lxml import etree

from tomecast.book import Book, Chapter, Cover
from tomecast.chunking import verify_coverage
from tomecast.cleanup import CleanupOptions, Footnotes, clean
from tomecast.convert import plan_chunks
from tomecast.readers import InvalidEbookError, _markup, epub, read_epub
from tomecast.textprep import TextPrep


def spoken_text(book: Book) -> list[str]:
    """Everything that will be voiced, in order: each chapter's title, then its paragraphs."""
    return [text for chapter in book.chapters for text in chapter.spoken_paragraphs()]


def all_paragraphs(book: Book) -> list[str]:
    return [paragraph for chapter in book.chapters for paragraph in chapter.paragraphs]


# --- The core guarantee --------------------------------------------------------------------


def test_no_text_is_lost_across_a_multi_file_book(tmp_path: Path) -> None:
    """Every paragraph of every file reaches the Book, in order, including the last paragraph
    of the last file and the text after the last page break."""
    expected: list[str] = []
    pages: list[Page] = []
    toc: list[NavPoint] = []
    for file_number in range(1, 5):
        name = f"part{file_number}.xhtml"
        heading = f"Chapter {file_number}"
        toc.append(NavPoint(heading, name))
        expected.append(heading)  # spoken once, as the chapter title
        body = [f"<h2>{heading}</h2>"]
        for number in range(1, 31):
            text = f"Paragraph {number} of file {file_number}."
            if number == 30:
                text = f"Paragraph {number} of file {file_number} ends without a period"
            expected.append(text)
            if number % 7 == 0:  # a page break in the middle of a word
                marker = f'<span epub:type="pagebreak" id="page{file_number}-{number}"/>'
                text = text[:6] + marker + text[6:]
            body.append(f"<p>{text}</p>")
        pages.append(Page(name, "\n".join(body)))

    last = pages[-1]
    pages[-1] = Page(
        last.name,
        last.body + '<div epub:type="pagebreak" id="last-page"></div>'
        "<p>Text after the last page break</p>"
        "Loose text at the very end of the book",
    )
    expected += ["Text after the last page break", "Loose text at the very end of the book"]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert spoken_text(book) == expected
    assert book.chapters[-1].paragraphs[-3:] == (
        "Paragraph 30 of file 4 ends without a period",
        "Text after the last page break",
        "Loose text at the very end of the book",
    )


# --- Table of contents and chapters --------------------------------------------------------


def test_epub3_nav_titles_chapters_and_flattens_nested_lists(tmp_path: Path) -> None:
    pages = [
        Page("part1.xhtml", "<h1>Part One</h1>"),
        Page("chapter1.xhtml", "<h2>Chapter 1</h2><p>It begins.</p>"),
        Page("chapter2.xhtml", "<h2>Two</h2><p>It goes on.</p>"),
    ]
    toc = [
        NavPoint(
            "Part One",
            "part1.xhtml",
            children=[
                NavPoint("Chapter 1", "chapter1.xhtml"),
                NavPoint("The Second", "chapter2.xhtml"),
            ],
        )
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert book.chapters == (
        Chapter("Part One", ()),  # a title-only chapter is kept, so the title is spoken
        Chapter("Chapter 1", ("It begins.",)),
        Chapter("The Second", ("Two", "It goes on.")),  # the TOC label, not the heading
    )


def test_epub2_ncx_titles_chapters(tmp_path: Path) -> None:
    pages = [
        Page("front.xhtml", "<p>Front matter.</p>"),
        Page("one.xhtml", "<h1>One</h1><p>First.</p>"),
        Page("two.xhtml", "<h1>Two</h1><p>Second.</p>"),
    ]
    toc = [
        NavPoint("Book  One", "front.xhtml", children=[NavPoint("One", "one.xhtml")]),
        NavPoint("Two", "two.xhtml"),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, version=2, toc=toc))

    assert book.chapters == (
        Chapter("Book One", ("Front matter.",)),
        Chapter("One", ("First.",)),
        Chapter("Two", ("Second.",)),
    )


def test_fragments_split_one_file_into_chapters(tmp_path: Path) -> None:
    body = """
        <p>An epigraph before any chapter.</p>
        <h2 id="one">One</h2>
        <p>First.</p>
        <p><a id="two"></a>The second chapter starts at an anchor.</p>
        <a name="three"></a><h2>Three</h2>
        <p>Third.</p>
        <span epub:type="pagebreak" id="page9"/><h2>Four</h2>
        <p>Fourth.</p>
    """
    toc = [
        NavPoint("One", "book.xhtml#one"),
        NavPoint("Two", "book.xhtml#two"),
        NavPoint("Three", "book.xhtml#three"),
        NavPoint("Four", "book.xhtml#page9"),  # a skipped page-break marker can be a target
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc))

    assert book.chapters == (
        Chapter("", ("An epigraph before any chapter.",)),
        Chapter("One", ("First.",)),
        Chapter("Two", ("The second chapter starts at an anchor.",)),
        Chapter("Three", ("Third.",)),
        Chapter("Four", ("Fourth.",)),
    )


def test_a_file_without_a_toc_entry_continues_the_current_chapter(tmp_path: Path) -> None:
    pages = [
        Page("one.xhtml", "<p>Start of chapter one.</p>"),
        Page("one-continued.xhtml", "<p>More of chapter one.</p>"),
        Page("two.xhtml", "<p>Chapter two.</p>"),
    ]
    toc = [NavPoint("One", "one.xhtml"), NavPoint("Two", "two.xhtml")]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert book.chapters == (
        Chapter("One", ("Start of chapter one.", "More of chapter one.")),
        Chapter("Two", ("Chapter two.",)),
    )


def test_a_fragment_the_file_lacks_starts_the_chapter_at_the_top(tmp_path: Path) -> None:
    pages = [Page("one.xhtml", "<p>One.</p>"), Page("two.xhtml", "<p>Two.</p>")]
    toc = [NavPoint("One", "one.xhtml"), NavPoint("Two", "two.xhtml#no-such-id")]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert book.chapters == (Chapter("One", ("One.",)), Chapter("Two", ("Two.",)))


def test_linear_no_documents_are_skipped(tmp_path: Path) -> None:
    pages = [
        Page("one.xhtml", "<p>Read me.</p>"),
        Page("notes.xhtml", "<p>An out-of-line footnote page.</p>", linear=False),
        Page("two.xhtml", "<p>Read me too.</p>"),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages))

    assert all_paragraphs(book) == ["Read me.", "Read me too."]


@pytest.mark.parametrize("version", [2, 3])
def test_missing_toc_makes_each_file_a_chapter_titled_by_its_opening_heading(
    tmp_path: Path, version: Literal[2, 3]
) -> None:
    pages = [
        Page("cover.xhtml", '<div><img src="cover.png" alt="Cover"/></div>'),
        Page("one.xhtml", "<h1>Alpha</h1><p>A.</p>"),
        Page("two.xhtml", "<p>No heading here.</p>"),
        # A heading after other text isn't the title, or it would be read out of order.
        Page("three.xhtml", "<p>An epigraph.</p><h2>Chapter One</h2><p>Text.</p>"),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, version=version))

    assert book.chapters == (
        Chapter("Alpha", ("A.",)),
        Chapter("", ("No heading here.",)),
        Chapter("", ("An epigraph.", "Chapter One", "Text.")),
    )


def test_toc_that_matches_nothing_falls_back_to_one_chapter_per_file(tmp_path: Path) -> None:
    pages = [Page("one.xhtml", "<h1>Alpha</h1><p>A.</p>"), Page("two.xhtml", "<h1>Beta</h1>")]
    toc = [NavPoint("Ghost", "missing.xhtml")]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert book.chapters == (Chapter("Alpha", ("A.",)), Chapter("Beta", ()))


def test_headings_that_repeat_the_title_are_dropped(tmp_path: Path) -> None:
    chapters = [
        # Case, punctuation and roman numerals don't matter.
        ("Chapter I. Loomings", "<h2>CHAPTER 1. Loomings.</h2><p>Call me Ishmael.</p>"),
        # The label contains the heading.
        ("Chapter II. The Carpet-Bag", "<h2>The Carpet-Bag</h2><p>I stuffed a shirt.</p>"),
        # Two leading headings, both part of the label.
        ("Chapter 3: The Spouter-Inn", "<h2>Chapter 3</h2><h3>The Spouter-Inn</h3><p>Inn.</p>"),
        # Different words: kept.
        ("Chapter 4", "<h2>The Counterpane</h2><p>Upon waking.</p>"),
        # Whole words only: "Chapter 1" is not part of "Chapter 10".
        ("Chapter 10", "<h2>Chapter 1</h2><p>A mislabelled chapter.</p>"),
        # Not a heading element: kept.
        ("Chapter 5", "<p>Chapter 5</p><p>Breakfast.</p>"),
        # Number words count as numbers.
        ("Chapter 6", "<h2>Chapter Six</h2><p>The Street.</p>"),
        ("Chapter Twenty-One", "<h2>CHAPTER 21</h2><p>Going Aboard.</p>"),
        ("Chapter Forty", "<h2>Chapter 40</h2><p>Midnight.</p>"),
        # A different number: kept.
        ("Chapter Twenty", "<h2>Chapter 21</h2><p>Another mislabelled chapter.</p>"),
    ]
    pages = [Page(f"c{n}.xhtml", body) for n, (_, body) in enumerate(chapters)]
    toc = [NavPoint(label, f"c{n}.xhtml") for n, (label, _) in enumerate(chapters)]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert book.chapters == (
        Chapter("Chapter I. Loomings", ("Call me Ishmael.",)),
        Chapter("Chapter II. The Carpet-Bag", ("I stuffed a shirt.",)),
        Chapter("Chapter 3: The Spouter-Inn", ("Inn.",)),
        Chapter("Chapter 4", ("The Counterpane", "Upon waking.")),
        Chapter("Chapter 10", ("Chapter 1", "A mislabelled chapter.")),
        Chapter("Chapter 5", ("Chapter 5", "Breakfast.")),
        Chapter("Chapter 6", ("The Street.",)),
        Chapter("Chapter Twenty-One", ("Going Aboard.",)),
        Chapter("Chapter Forty", ("Midnight.",)),
        Chapter("Chapter Twenty", ("Chapter 21", "Another mislabelled chapter.")),
    )


@pytest.mark.parametrize("version", [2, 3])
def test_toc_entries_for_illustrations_dont_split_a_chapter(
    tmp_path: Path, version: Literal[2, 3]
) -> None:
    """Project Gutenberg lists a chapter's illustrations under it, pointing at the title set
    under each picture. Those entries start no chapter, and the captions are still read."""
    body = """
        <h2 id="s1">STAVE ONE.</h2>
        <h3 id="t1">MARLEY’S GHOST.</h3>
        <p>Marley was dead: to begin with.</p>
        <div class="fig"><img alt="Marley’s Ghost" src="01.jpg"/><br/></div>
        <h4 id="f1"><i>Marley’s Ghost</i></h4>
        <p>The same face: the very same.</p>
        <figure><img alt="" src="02.jpg"/><figcaption id="f2">The Phantom</figcaption></figure>
        <p>Scrooge fell upon his knees.</p>
        <h2 id="s2">STAVE TWO.</h2>
        <p>When Scrooge awoke, it was so dark.</p>
    """
    toc = [
        NavPoint(
            "STAVE ONE.",
            "c1.xhtml#s1",
            children=[
                NavPoint("MARLEY’S GHOST.", "c1.xhtml#t1"),
                NavPoint("Marley’s Ghost", "c1.xhtml#f1"),
                NavPoint("The Phantom", "c1.xhtml#f2"),
            ],
        ),
        NavPoint("STAVE TWO.", "c1.xhtml#s2"),
    ]

    path = build_epub(tmp_path / "book.epub", [Page("c1.xhtml", body)], version=version, toc=toc)
    book = read_epub(path)

    assert book.chapters == (
        Chapter("STAVE ONE.", ()),
        Chapter(
            "MARLEY’S GHOST.",
            (
                "Marley was dead: to begin with.",
                "Marley’s Ghost",
                "The same face: the very same.",
                "The Phantom",
                "Scrooge fell upon his knees.",
            ),
        ),
        Chapter("STAVE TWO.", ("When Scrooge awoke, it was so dark.",)),
    )


# Public-domain text: Jane Austen, Pride and Prejudice (1813), as Project Gutenberg's #1342
# sets it, with Hugh Thomson's illustrations (1894).
BENNET = "MR. BENNET was among the earliest of those who waited on Mr. Bingley."
INTENDED = (
    "He had always intended to visit him, though to the last always assuring his wife that he "
    "should not go."
)
TRUTH = (
    "IT is a truth universally acknowledged, that a single man in possession of a good fortune "
    "must be in want of a wife."
)
GUTENBERG_CAPTIONS = f"""
    <h2 id="pgepubid00010"><a id="CHAPTER_II"/><img alt="" src="i_005_a.jpg"/><br/>
    <span class="caption">
    I hope Mr. Bingley will like it.
    </span><br/><br/>CHAPTER II.</h2>
    <p>{BENNET}</p>
    <div class="figcenter" role="figure" aria-labelledby="caption9">
    <img alt="" src="i_006.jpg"/>
    <div class="caption" id="caption9">
    <div class="blockquot"><p>“He came down to see the place”</p></div>
    <p>[<i>Copyright 1894 by George Allen.</i>]</p></div>
    </div>
    <p>{INTENDED}</p>
"""


@pytest.mark.parametrize("version", [2, 3])
def test_captions_are_tagged_and_kept_out_of_chapter_titles(
    tmp_path: Path, version: Literal[2, 3]
) -> None:
    """Project Gutenberg sets a picture's caption in a figure, and a chapter's picture and its
    caption in the chapter's heading, so its table of contents titles the chapter "I hope Mr.
    Bingley will like it. CHAPTER II.". The captions are tagged, so cleanup leaves them out
    (and every word of the story in), the caption in the heading comes after it, and the
    title is the heading's own text."""
    pages = [
        Page(
            "c1.xhtml",
            '<h2 id="c1">Chapter I.</h2><figure><img alt="" src="i_001.jpg"/>'
            f"<figcaption>Mr. &amp; Mrs. Bennet</figcaption></figure><p>{TRUTH}</p>",
        ),
        Page("c2.xhtml", GUTENBERG_CAPTIONS),
    ]
    toc = [
        NavPoint("Chapter I.", "c1.xhtml#c1"),
        NavPoint("I hope Mr. Bingley will like it. CHAPTER II.", "c2.xhtml#pgepubid00010"),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, version=version, toc=toc))

    assert book.chapters == (
        Chapter("Chapter I.", ("Mr. & Mrs. Bennet", TRUTH)),
        Chapter(
            "CHAPTER II.",
            (
                "I hope Mr. Bingley will like it.",
                BENNET,
                "“He came down to see the place”",
                "[Copyright 1894 by George Allen.]",
                INTENDED,
            ),
        ),
    )
    cleaned = clean(book)
    assert cleaned.book.chapters == (
        Chapter("Chapter I.", (TRUTH,)),
        Chapter("CHAPTER II.", (BENNET, INTENDED)),
    )
    assert [removal.text for removal in cleaned.removed if removal.rule == "captions"] == [
        "Mr. & Mrs. Bennet",
        "I hope Mr. Bingley will like it.",
        "“He came down to see the place”",
        "[Copyright 1894 by George Allen.]",
    ]
    assert clean(book, CleanupOptions(captions=False)).book.chapters == book.chapters


def test_a_chapter_title_is_trimmed_only_of_its_own_headings_caption(tmp_path: Path) -> None:
    """Without a table of contents, a file is titled by its heading, which no longer holds
    its caption. A picture before the heading doesn't get in the way, and a table of contents
    title that isn't the heading and its caption is kept."""
    heading = (
        '<h2 id="h"><img alt="" src="i.jpg"/><span class="caption">He rode a black horse.</span>'
        "<br/>CHAPTER III.</h2><p>NOT all that Mrs. Bennet could ask on the subject was "
        "sufficient.</p>"
    )
    plate = '<figure><img alt="" src="p.jpg"/><figcaption>Mr. Bingley</figcaption></figure>'
    pages = [Page("c3.xhtml", heading)]
    without_toc = read_epub(build_epub(tmp_path / "a.epub", pages))
    after_a_plate = read_epub(
        build_epub(
            tmp_path / "b.epub",
            [Page("c3.xhtml", plate + heading)],
            toc=[NavPoint("He rode a black horse. CHAPTER III.", "c3.xhtml")],
        )
    )
    other_title = read_epub(
        build_epub(tmp_path / "c.epub", pages, toc=[NavPoint("He rode a horse. III.", "c3.xhtml")])
    )

    assert [chapter.title for chapter in without_toc.chapters] == ["CHAPTER III."]
    assert [chapter.title for chapter in after_a_plate.chapters] == ["CHAPTER III."]
    assert after_a_plate.chapters[0].paragraphs[:2] == ("Mr. Bingley", "He rode a black horse.")
    assert [chapter.title for chapter in other_title.chapters] == ["He rode a horse. III."]
    assert other_title.chapters[0].paragraphs[:2] == ("CHAPTER III.", "He rode a black horse.")


@pytest.mark.parametrize("version", [2, 3])
def test_chapter_headings_under_a_picture_of_their_title_still_start_chapters(
    tmp_path: Path, version: Literal[2, 3]
) -> None:
    """Some books set each chapter's heading under a picture whose alt text repeats it
    (Project Gutenberg's #76005 does). Nested in a table of contents, those headings look like
    illustration captions, but they're chapters: when no ordinary chapter comes before them
    under their part, when they open a section of the book with their picture, or when they
    open a file."""
    burrow, garden = "Once upon a time there were four rabbits.", "Now, my dears, said Mrs. Rabbit."
    chapter_five = '<h2 id="c6">CHAPTER V</h2><p>The fifth chapter.</p>'
    part_one = f"""
        <h1 id="p1">PART ONE</h1>
        <div><img alt="Chapter I. The Burrow" src="c1.png"/></div>
        <h2 id="c1">CHAPTER I. THE BURROW</h2>
        <p>{burrow}</p>
        <div><img alt="Chapter II. The Garden" src="c2.png"/></div>
        <h2 id="c2">CHAPTER II. THE GARDEN</h2>
        <p>{garden}</p>
    """
    part_two = """
        <h1 id="p2">PART TWO</h1>
        <div class="chapter"><div class="divHead"><h2 id="c3">Voorwoord.</h2></div>
        <div class="divBody"><p>Eerste hoofdstuk.</p></div></div>
        <div class="chapter"><span class="pagenum">[14]</span>
        <div class="divHead">
        <div class="figure"><img alt="Op weg naar de velden." src="o040.png"/></div>
        <h2 id="c4">Op weg naar de velden.</h2>
        </div>
        <div class="divBody"><p>Heerlijk schijnt het Aprilzonnetje.</p></div></div>
    """
    pages = [
        Page("one.xhtml", part_one),
        Page("two.xhtml", part_two),
        Page("three.xhtml", '<h1>PART THREE</h1><h2 id="c5">PROLOGUE</h2><p>Before.</p>'),
        Page("four.xhtml", f'<div><img alt="Chapter V" src="5.png"/></div>{chapter_five}'),
    ]
    toc = [
        NavPoint(
            "PART ONE",
            "one.xhtml#p1",
            children=[
                NavPoint("Chapter I. The Burrow", "one.xhtml#c1"),
                NavPoint("Chapter II. The Garden", "one.xhtml#c2"),
            ],
        ),
        NavPoint(
            "PART TWO",
            "two.xhtml#p2",
            children=[
                NavPoint("Voorwoord.", "two.xhtml#c3"),
                NavPoint("Op weg naar de velden.", "two.xhtml#c4"),
            ],
        ),
        NavPoint(
            "PART THREE",
            "three.xhtml",
            children=[
                NavPoint("Prologue", "three.xhtml#c5"),
                NavPoint("Chapter V", "four.xhtml#c6"),
            ],
        ),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, version=version, toc=toc))

    assert book.chapters == (
        Chapter("PART ONE", ()),
        Chapter("Chapter I. The Burrow", (burrow,)),
        Chapter("Chapter II. The Garden", (garden,)),
        Chapter("PART TWO", ()),
        Chapter("Voorwoord.", ("Eerste hoofdstuk.",)),
        Chapter("Op weg naar de velden.", ("Heerlijk schijnt het Aprilzonnetje.",)),
        Chapter("PART THREE", ()),
        Chapter("Prologue", ("Before.",)),
        Chapter("Chapter V", ("The fifth chapter.",)),
    )


def test_a_toc_that_misses_most_of_the_book_falls_back_to_a_chapter_per_file(
    tmp_path: Path,
) -> None:
    """A table of contents that lists only front and back matter (Project Gutenberg's
    illustrated Alice, #28885) would put the whole story under "List of the Plates". The
    files it misses become chapters of their own instead, and nothing is lost."""
    story = [
        "Alice was beginning to get very tired of sitting by her sister on the bank.",
        "So she was considering in her own mind what to do.",
    ]
    front = """
        <h2 id="contents">CONTENTS</h2><p>Down the Rabbit-Hole.</p>
        <h2 id="plates">LIST OF THE PLATES</h2><p>Alice and the White Rabbit.</p>
    """
    pages = [
        Page("front.xhtml", front),
        Page(
            "c1.xhtml",
            '<div class="chapter">CHAPTER I</div>' + f"<p>{story[0]}</p><p>{story[1]}</p>",
        ),
        Page("c2.xhtml", f"<h2>CHAPTER II</h2><p>{story[0]}</p>"),
        Page("c3.xhtml", f"<p>{story[1]}</p><h2>CHAPTER III</h2><p>{story[0]}</p>"),
        Page("back.xhtml", f"<p>{story[1]}</p><h2 id='end'>THE END</h2><p>Printed in England.</p>"),
    ]
    toc = [
        NavPoint("CONTENTS", "front.xhtml#contents"),
        NavPoint("LIST OF THE PLATES", "front.xhtml#plates"),
        NavPoint("THE END", "back.xhtml#end"),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert book.chapters == (
        Chapter("CONTENTS", ("Down the Rabbit-Hole.",)),
        Chapter("LIST OF THE PLATES", ("Alice and the White Rabbit.",)),
        Chapter("", ("CHAPTER I", *story)),  # not a heading, so the chapter has no title
        Chapter("CHAPTER II", (story[0],)),
        Chapter("", (story[1], "CHAPTER III", story[0])),  # a heading further in stays put
        Chapter("", (story[1],)),
        Chapter("THE END", ("Printed in England.",)),
    )


def test_toc_chapters_split_over_a_few_files_stay_whole(tmp_path: Path) -> None:
    """Books split long chapters into files to keep them small. As long as no one chapter
    holds most of the book, the table of contents is trusted."""
    pages = [
        Page(f"series{series}-{part}.xhtml", f"<p>Poem {part} of series {series}.</p>")
        for series in (1, 2, 3)
        for part in (1, 2, 3)
    ]
    toc = [NavPoint(f"Series {series}", f"series{series}-1.xhtml") for series in (1, 2, 3)]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert book.chapters == tuple(
        Chapter(f"Series {series}", tuple(f"Poem {part} of series {series}." for part in (1, 2, 3)))
        for series in (1, 2, 3)
    )


# --- The reading order (spine) -------------------------------------------------------------


@pytest.mark.parametrize(
    "media_type",
    [
        "application/xhtml+xml; charset=utf-8",
        "Application/XHTML+XML",
        "text/html",
        "text/html;charset=UTF-8",
        "application/octet-stream",  # wrong, but the file is XHTML, so it's read
        "",
    ],
)
def test_spine_documents_are_read_whatever_their_media_type_says(
    tmp_path: Path, media_type: str
) -> None:
    pages = [
        Page("one.xhtml", "<p>Chapter one.</p>"),
        Page("two.xhtml", "<p>Chapter two.</p>", media_type=media_type),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages))

    assert all_paragraphs(book) == ["Chapter one.", "Chapter two."]


def test_spine_idrefs_match_manifest_ids_ignoring_case(tmp_path: Path) -> None:
    pages = [Page("one.xhtml", "<p>Chapter one.</p>"), Page("two.xhtml", "<p>Chapter two.</p>")]
    path = build_epub(tmp_path / "book.epub", pages)
    replace_in_file(path, "OEBPS/content.opf", 'idref="page2"', 'idref="Page2"')

    assert all_paragraphs(read_epub(path)) == ["Chapter one.", "Chapter two."]


def test_an_unknown_spine_idref_is_an_error_not_a_skipped_chapter(tmp_path: Path) -> None:
    pages = [Page("one.xhtml", "<p>Chapter one.</p>"), Page("two.xhtml", "<p>Chapter two.</p>")]
    path = build_epub(tmp_path / "book.epub", pages)
    replace_in_file(path, "OEBPS/content.opf", 'idref="page2"', 'idref="chapter-two"')

    with pytest.raises(InvalidEbookError, match="'chapter-two', which isn't in its manifest"):
        read_epub(path)


def test_a_spine_item_that_is_not_markup_is_an_error(tmp_path: Path) -> None:
    pages = [
        Page("one.xhtml", "<p>Chapter one.</p>"),
        Page("style.css", source="p { margin: 0; }", media_type="text/css"),
    ]

    with pytest.raises(InvalidEbookError, match=r"style\.css \(text/css\) is in the reading order"):
        read_epub(build_epub(tmp_path / "book.epub", pages))


def test_images_in_the_spine_are_skipped(tmp_path: Path) -> None:
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><title>Cover</title></svg>'
    pages = [
        Page("cover.svg", source=svg, media_type="image/svg+xml"),
        Page("one.xhtml", "<p>Chapter one.</p>"),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages))

    assert all_paragraphs(book) == ["Chapter one."]


def test_an_ncx_listed_in_the_spine_is_not_read(tmp_path: Path) -> None:
    pages = [Page("one.xhtml", "<p>Chapter one.</p>")]
    toc = [NavPoint("One", "one.xhtml")]
    path = build_epub(tmp_path / "book.epub", pages, version=2, toc=toc)
    replace_in_file(
        path, "OEBPS/content.opf", '<spine toc="ncx">', '<spine toc="ncx"><itemref idref="ncx"/>'
    )

    assert read_epub(path).chapters == (Chapter("One", ("Chapter one.",)),)


def test_a_foreign_spine_item_is_read_through_its_fallback(tmp_path: Path) -> None:
    pages = [
        Page("one.xhtml", "<p>Chapter one.</p>"),
        Page("two.pdf", source="%PDF-1.7 (not markup)", media_type="application/pdf"),
        Page("two.xhtml", "<p>Chapter two, from the fallback.</p>", linear=False),
    ]
    path = build_epub(tmp_path / "book.epub", pages)
    replace_in_file(path, "OEBPS/content.opf", 'id="page2"', 'id="page2" fallback="page3"')

    assert all_paragraphs(read_epub(path)) == ["Chapter one.", "Chapter two, from the fallback."]


# --- Paragraphs ----------------------------------------------------------------------------


def test_nested_blocks_are_read_once_and_loose_text_is_kept(tmp_path: Path) -> None:
    body = """
        <blockquote><p>Quoted one.</p><p>Quoted <em>two</em>.</p></blockquote>
        <ul>
          <li>Item one</li>
          <li><p>Item two</p></li>
          <li>Item three<ul><li>Nested item</li></ul></li>
        </ul>
        <div>Loose text <span>in a div</span><p>Inner paragraph.</p>and loose text after.</div>
        <div><div><p>Deeply nested.</p></div></div>
        <table><tr><td>Cell A</td><td>Cell <b>B</b></td></tr></table>
        <dl><dt>Term</dt><dd>Definition</dd></dl>
        <pre>Preformatted
            text</pre>
        <p>Line one<br/>line two, with <a href="#x">a link</a> and <i>it</i>alics.</p>
        <p>   </p>
    """

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)]))

    assert all_paragraphs(book) == [
        "Quoted one.",
        "Quoted two.",
        "Item one",
        "Item two",
        "Item three",
        "Nested item",
        "Loose text in a div",
        "Inner paragraph.",
        "and loose text after.",
        "Deeply nested.",
        "Cell A",
        "Cell B",
        "Term",
        "Definition",
        "Preformatted text",
        "Line one line two, with a link and italics.",
    ]


def test_head_scripts_styles_and_picture_descriptions_are_never_read(tmp_path: Path) -> None:
    body = """
        <p>Visible text.<script>var hidden = "script";</script></p>
        <style>p { color: red; }</style>
        <p><img src="map.png" alt="Alt text of a map"/></p>
        <p>After the image.</p>
    """

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)]))

    assert all_paragraphs(book) == ["Visible text.", "After the image."]


def test_drop_cap_images_keep_their_letter(tmp_path: Path) -> None:
    body = """
        <p><img src="T.png" alt="T"/>he quick fox.</p>
        <p><img class="dropcap" src="W.png" alt="Wh"/>en it rained.</p>
        <p>A map <img src="map.png" alt="Map of the island"/>appears here.</p>
        <p><img class="figure-capture" alt="A map of the island"/>The island lay north.</p>
        <p><img class="backdrop" src="b.png" alt="A stormy sky"/>The storm broke.</p>
        <p><img class="dropcap" src="E.png" alt="Ornate letter E"/>The class alone isn't enough.</p>
        <p><img src="star.png" alt="*"/>An ornament.</p>
    """

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)]))

    assert all_paragraphs(book) == [
        "The quick fox.",
        "When it rained.",
        "A map appears here.",
        "The island lay north.",
        "The storm broke.",
        "The class alone isn't enough.",
        "An ornament.",
    ]


def test_a_drop_cap_in_its_own_block_starts_the_next_paragraph(tmp_path: Path) -> None:
    body = """
        <div class="figleft"><img src="t.jpg" alt="T"/></div>
        <p>he quick fox.</p>
        <div class="figcenter"><img src="map.jpg" alt="A"/></div>
        <p>Next comes a capital, so that image wasn't a drop cap.</p>
        <div class="figleft"><img src="i.jpg" alt="I"/></div>
        <h2>a heading, even in lowercase, never takes a drop cap</h2>
        <p>t isn't carried past the heading either.</p>
        <div class="illustration"><img src="end.jpg" alt="Z"/></div>
    """

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)]))

    assert all_paragraphs(book) == [
        "The quick fox.",
        "Next comes a capital, so that image wasn't a drop cap.",
        "a heading, even in lowercase, never takes a drop cap",
        "t isn't carried past the heading either.",
    ]


def test_a_detached_drop_cap_never_crosses_into_another_chapter(tmp_path: Path) -> None:
    body = """
        <p>The first chapter.</p>
        <div class="figleft"><img src="w.jpg" alt="W"/></div>
        <p id="two">hich chapter does this belong to?</p>
    """
    toc = [NavPoint("One", "book.xhtml"), NavPoint("Two", "book.xhtml#two")]

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc))

    assert book.chapters == (
        Chapter("One", ("The first chapter.",)),
        Chapter("Two", ("hich chapter does this belong to?",)),
    )


def test_a_drop_cap_in_its_own_block_continues_a_word_set_in_capitals(tmp_path: Path) -> None:
    """Illustrated books (Project Gutenberg's Rackham Alice, #28885) set the rest of the first
    word in capitals after the pictured letter."""

    def opening(alt: str, text: str) -> str:
        return f'<div class="figleft"><img alt="{alt}" src="cap.png"/></div><div>{text}</div>'

    body = "".join(
        [
            opening("A", "LICE was beginning to get very tired."),
            opening("T", "HERE was a table set out under a tree."),
            # A no-break space after a letter that's a word of its own keeps the word apart.
            opening("A", " \u00a0\u00a0LARGE rose-tree stood near the entrance."),
            # Whitespace that only lays out the markup shows no gap, so the word goes on.
            opening("I", "\n    T was the White Rabbit, trotting slowly back again."),
            opening("&quot;C", 'URIOUSER and curiouser!" cried Alice.'),
            opening("O", "f course it was."),
            # A capital that's a word of its own starts a new sentence: no drop cap.
            '<div class="figcenter"><img alt="A" src="plate-a.png"/></div>',
            "<p>I went home.</p>",
            "<p><img alt=\u2018T src='t.png'/>is the voice of the Lobster.</p>",
        ]
    )

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)]))

    assert all_paragraphs(book) == [
        "ALICE was beginning to get very tired.",
        "THERE was a table set out under a tree.",
        "A LARGE rose-tree stood near the entrance.",
        "IT was the White Rabbit, trotting slowly back again.",
        '"CURIOUSER and curiouser!" cried Alice.',
        "Of course it was.",
        "I went home.",
        "\u2018Tis the voice of the Lobster.",
    ]


def test_a_plate_number_isnt_a_drop_cap_for_a_caption_in_capitals(tmp_path: Path) -> None:
    """A picture numbered "1" or "IV" over a plate's caption in capitals (Project Gutenberg's
    #76005) isn't the caption's first letter. Capitals carry on only a single drawn letter,
    in a paragraph that goes on in lowercase."""
    body = """
        <p class="figureHead">1</p><img alt="1" src="p1.png"/>
        <p class="first">ENK. HYAC. ROI DES BELGES.</p>
        <div><img alt="IV" src="p4.png"/></div><p>THE RABBIT SENDS IN A LITTLE BILL.</p>
        <div><img alt="I" src="p1.png"/></div><p>THE POOL OF TEARS.</p>
        <div><img alt="T" src="t.png"/></div><p>HEY were indeed a queer-looking party.</p>
    """

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)]))

    assert all_paragraphs(book) == [
        "1",
        "ENK. HYAC. ROI DES BELGES.",
        "THE RABBIT SENDS IN A LITTLE BILL.",
        "THE POOL OF TEARS.",
        "THEY were indeed a queer-looking party.",
    ]


def test_a_heading_drawn_as_a_picture_is_read_by_its_alt_text(tmp_path: Path) -> None:
    pages = [
        Page("c1.xhtml", '<h1><img alt="Chapter One" src="h1.png"/></h1><p>One.</p>'),
        Page("c2.xhtml", "<h1>Chapter 2</h1><p>Two.</p>"),
        # A heading with text of its own doesn't read its picture's description.
        Page("c3.xhtml", '<h1><img alt="A rabbit" src="r.png"/>Chapter 3</h1><p>Three.</p>'),
        # A drop cap's letter in a heading's markup starts the paragraph after it.
        Page("c4.xhtml", '<h1><img alt="T" src="t.png"/></h1><p>he fourth.</p>'),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages))

    assert book.chapters == (
        Chapter("Chapter One", ("One.",)),
        Chapter("Chapter 2", ("Two.",)),
        Chapter("Chapter 3", ("Three.",)),
        Chapter("", ("The fourth.",)),
    )


def test_page_numbers_and_gutenberg_boilerplate_are_skipped(tmp_path: Path) -> None:
    body = """
        <section id="pg-header" class="pg-boilerplate pgheader">
          <h2>The Project Gutenberg eBook of A Test</h2>
          <p>This ebook is for the use of anyone anywhere.</p>
        </section>
        <p>Before the break <span epub:type="pagebreak" id="page2" title="2"/>and after it.</p>
        <p>Old style<span class="pagenum"><a id="Page_3">[Pg 3]</a></span> page number.</p>
        <div epub:type="pagebreak" id="page4">4</div>
        <p>Accessible <span role="doc-pagebreak" aria-label="5">5</span>break.</p>
        <div class="pg-boilerplate"><p>More license text.</p></div>
        <section id="pg-footer"><p>*** END OF THE PROJECT GUTENBERG EBOOK ***</p></section>
    """

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)]))

    assert all_paragraphs(book) == [
        "Before the break and after it.",
        "Old style page number.",
        "Accessible break.",
    ]


def test_a_page_marker_holding_more_than_a_page_number_is_read(tmp_path: Path) -> None:
    """A page-break marker holds a page's label at most. A malformed book that wraps real
    paragraphs or words in one has them read; real page numbers are still skipped."""
    wrapped = (
        "This whole paragraph sits inside a page-break wrapper and is real book text that a "
        "listener needs to hear."
    )
    body = f"""
        <h1 id="c1">Chapter One</h1>
        <p>First paragraph.</p>
        <div epub:type="pagebreak" id="page5" title="5"><p id="inside">{wrapped}</p></div>
        <p>Last paragraph.</p>
        <p>A real <span epub:type="pagebreak" id="page12" title="12">12</span>page break.</p>
        <p>An empty <span epub:type="pagebreak" id="page13" title="13"/>page break.</p>
        <p>Project<span class="pagenum"><a id="Page_14">[Pg 14]</a></span> Gutenberg's.</p>
        <p>Words <span role="doc-pagebreak">that are wrongly tagged as a page break</span> stay.</p>
        <p>So do <span class="pagenum">words wrongly tagged as a page number</span> here.</p>
    """
    toc = [NavPoint("Chapter One", "book.xhtml#c1"), NavPoint("Inside", "book.xhtml#inside")]

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc))

    assert book.chapters == (
        Chapter("Chapter One", ("First paragraph.",)),
        Chapter(
            "Inside",
            (
                wrapped,
                "Last paragraph.",
                "A real page break.",
                "An empty page break.",
                "Project Gutenberg's.",
                "Words that are wrongly tagged as a page break stay.",
                "So do words wrongly tagged as a page number here.",
            ),
        ),
    )


def test_toc_entries_pointing_into_skipped_boilerplate_start_no_chapter(tmp_path: Path) -> None:
    body = """
        <h1 id="start">The Story</h1>
        <p>The end.</p>
        <section id="pg-footer"><h2 id="license">The Full Project Gutenberg License</h2></section>
    """
    toc = [NavPoint("The Story", "book.xhtml#start"), NavPoint("License", "book.xhtml#license")]

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc))

    assert book.chapters == (Chapter("The Story", ("The end.",)),)


def test_a_toc_entry_inside_a_page_number_starts_its_chapter_there(tmp_path: Path) -> None:
    body = """
        <h2 id="c1">Chapter 1</h2>
        <p>First chapter text.</p>
        <p><span class="pagenum"><a id="Page_2">[2]</a></span>Second chapter text here.</p>
        <p>More of the second chapter <span class="pagenum"><a id="Page_3">[3]</a></span>and
        the third starts mid-paragraph.</p>
    """
    toc = [
        NavPoint("Chapter 1", "book.xhtml#c1"),
        NavPoint("Chapter 2", "book.xhtml#Page_2"),
        NavPoint("Chapter 3", "book.xhtml#Page_3"),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc))

    assert book.chapters == (
        Chapter("Chapter 1", ("First chapter text.",)),
        Chapter("Chapter 2", ("Second chapter text here.", "More of the second chapter")),
        Chapter("Chapter 3", ("and the third starts mid-paragraph.",)),
    )


def test_a_toc_entry_inside_a_heading_starts_the_whole_heading(tmp_path: Path) -> None:
    body = """
        <h2 id="c1">CHAPTER I.</h2>
        <p>First text.</p>
        <h2>CHAPTER II.<br/><span id="c2">The Second</span></h2>
        <p>Second text.</p>
        <h2>CHAPTER III.<span class="pagenum"><a id="Page_9">[9]</a></span> The Third</h2>
        <p>Third text.</p>
    """
    toc = [
        NavPoint("Chapter I", "book.xhtml#c1"),
        NavPoint("The Second", "book.xhtml#c2"),
        NavPoint("Chapter III. The Third", "book.xhtml#Page_9"),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc))

    assert book.chapters == (
        Chapter("Chapter I", ("First text.",)),
        Chapter("The Second", ("CHAPTER II. The Second", "Second text.")),
        Chapter("Chapter III. The Third", ("Third text.",)),
    )


@pytest.mark.parametrize(
    ("doctype", "declaration"),
    [
        pytest.param("", True, id="no-dtd-so-xml-fails"),
        pytest.param(XHTML_1_1_DOCTYPE, True, id="unloaded-dtd-leaves-entities"),
        pytest.param("", False, id="no-xml-declaration"),
    ],
)
def test_html_entities_fall_back_to_the_html_parser(
    tmp_path: Path, doctype: str, declaration: bool
) -> None:
    body = """
        <h1 id="start">Caf&eacute;</h1>
        <p>One&nbsp;two&mdash;three <span epub:type="pagebreak" id="p2"/>after the break.</p>
        <p>Déjà vu, written as UTF-8.</p>
    """
    source = xhtml(body, doctype=doctype, declaration=declaration)
    toc = [NavPoint("Café", "book.xhtml#start")]

    book = read_epub(
        build_epub(tmp_path / "book.epub", [Page("book.xhtml", source=source)], toc=toc)
    )

    assert book.chapters == (
        Chapter(
            "Café",
            ("One two—three after the break.", "Déjà vu, written as UTF-8."),
        ),
    )


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            "<p>One&nbsp;two&mdash;three.</p><p>Four.</p>",
            ["One two—three.", "Four."],
            id="html-entities",
        ),
        pytest.param(
            "<p>Written by &author; in 1813.</p>",
            ["Written by Jane Austen in 1813."],
            id="its-own-entity",
        ),
    ],
)
def test_entities_defined_in_the_doctype_are_expanded_and_never_read_as_text(
    tmp_path: Path, body: str, expected: list[str]
) -> None:
    # Read by the HTML parser, the definitions left "]>" as text, which (with the <title> it
    # pulled into the body) opened the chapter, and "&author;" was read literally.
    doctype = (
        '<!DOCTYPE html [ <!ENTITY nbsp "&#160;"> <!ENTITY mdash "&#8212;">'
        ' <!ENTITY author "Jane Austen"> ]>'
    )
    source = xhtml(body, doctype=doctype, title="T")

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", source=source)]))

    assert all_paragraphs(book) == expected
    assert not any("]>" in text or text == "T" for text in spoken_text(book))


def test_the_w3c_html_entity_sets_in_one_document_dont_refuse_the_book(tmp_path: Path) -> None:
    # XHTML 1.1 pulls in the HTML entity sets through parameter entities. Tomecast doesn't read
    # those files, but the HTML parser knows their entities, so the book is read in full.
    doctype = (
        '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN"'
        ' "http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd" [\n'
        '  <!ENTITY % HTMLlat1 PUBLIC "-//W3C//ENTITIES Latin 1 for XHTML//EN" "xhtml-lat1.ent">\n'
        "  %HTMLlat1;\n]>"
    )
    pages = [
        Page("one.xhtml", body="<p>Alice was beginning to get very tired.</p>"),
        Page("two.xhtml", source=xhtml("<p>Caf&eacute;&nbsp;time.</p>", doctype=doctype)),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages))

    assert all_paragraphs(book) == ["Alice was beginning to get very tired.", "Café time."]
    assert not any("%HTMLlat1;" in text or "]>" in text for text in spoken_text(book))


@pytest.mark.parametrize("comments", [1, 5_000])
def test_unended_comments_in_a_doctype_subset_lose_no_text(tmp_path: Path, comments: int) -> None:
    # A "<!--" with no "-->" after it in the subset is read up to its ">", as before, and the
    # entity before it is still expanded. Each one used to look for "-->" to the end of the
    # file again, so thousands of them took minutes.
    doctype = '<!DOCTYPE html [<!ENTITY author "Lewis Carroll">' + "<!--x>" * comments + "]>"
    body = "<p>Written by &author;.</p><p>Alice was beginning to get very tired.</p>"
    pages = [Page("book.xhtml", source=xhtml(body, doctype=doctype))]

    book = read_epub(build_epub(tmp_path / "book.epub", pages))

    assert all_paragraphs(book) == [
        "Written by Lewis Carroll.",
        "Alice was beginning to get very tired.",
    ]
    assert not any("<!--" in text or "x>" in text for text in spoken_text(book))


@pytest.mark.parametrize("comments", [1, 5_000])
def test_text_after_a_comment_that_never_ends_is_an_error_not_silently_lost(
    tmp_path: Path, comments: int
) -> None:
    # The HTML parser read everything after the "<!--" as one comment, without a word: the book
    # was read as "Written by Lewis Carroll. Alice was" and the rest of the file was lost.
    doctype = '<!DOCTYPE html [<!ENTITY author "Lewis Carroll">]>'
    body = (
        "<p>Written by &author;.</p><p>Alice was "
        + "<!--x>" * comments
        + " beginning to get very tired.</p><p>Down the Rabbit-Hole.</p>"
    )
    pages = [Page("book.xhtml", source=xhtml(body, doctype=doctype))]

    with pytest.raises(InvalidEbookError, match=r"book\.xhtml has a comment that never ends"):
        read_epub(build_epub(tmp_path / "book.epub", pages))


_CHAPTER_TWO = (
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Two</title></head><body>'
    "<h1>Chapter Two</h1><p>Down the Rabbit-Hole she went.</p></body></html>"
)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            "<?xml version='1.0' encoding='utf-8'?>\n<!-- Created by an app\n" + _CHAPTER_TWO,
            id="before-html",
        ),
        pytest.param(
            "<?xml version='1.0' encoding='utf-8'?>\n<!DOCTYPE html>\n<!-- made by a tool\n"
            + _CHAPTER_TWO,
            id="after-a-doctype",
        ),
        pytest.param(
            "<?xml version='1.0' encoding='utf-8'?>\n"
            '<!DOCTYPE html [<!ENTITY rabbit "Rabbit">]>\n<!-- c\n'
            + _CHAPTER_TWO.replace("Rabbit-Hole", "&rabbit;-Hole"),
            id="after-a-doctype-subset",
        ),
        pytest.param(
            _CHAPTER_TWO.replace("</body></html>", "")
            + "</body></html>\n<!-- <p>Lost words here.</p>",
            id="after-html",
        ),
        pytest.param(_CHAPTER_TWO + "<!- Lost words here.", id="a-bogus-one-after-html"),
    ],
)
def test_a_chapter_whose_comment_outside_its_html_never_ends_is_an_error_not_dropped(
    tmp_path: Path, source: str
) -> None:
    # Before <html>, the whole file was one comment, so the chapter came back empty and was left
    # out of the book with no warning. After </html>, the text in the comment was lost.
    pages = [
        Page("c1.xhtml", source=xhtml("<h1>Chapter One</h1><p>Alice was tired.</p>")),
        Page("c2.xhtml", source=source),
    ]

    with pytest.raises(InvalidEbookError, match=r"c2\.xhtml has a comment that never ends"):
        read_epub(build_epub(tmp_path / "book.epub", pages))


def test_an_xhtml_file_labelled_latin_1_is_read_as_windows_1252(tmp_path: Path) -> None:
    # Parsed as XML, the label used to be trusted: the quotes became control characters and the
    # ellipsis (0x85) a line break, so the pause was lost.
    source = '<?xml version="1.0" encoding="iso-8859-1"?>\n' + xhtml(
        "<p>“Curiouser and curiouser!” cried Alice. It’s a café…</p>", declaration=False
    )
    pages = [Page("book.xhtml", source=source, encoding="cp1252")]

    book = read_epub(build_epub(tmp_path / "book.epub", pages))

    assert all_paragraphs(book) == ["“Curiouser and curiouser!” cried Alice. It’s a café…"]


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be"])
def test_utf16_without_a_byte_order_mark_is_decoded(tmp_path: Path, encoding: str) -> None:
    # No XML declaration and an HTML entity, so the HTML parser has to work out the encoding.
    source = xhtml("<p>Caf\u00e9&nbsp;au lait, in UTF-16.</p>", declaration=False)
    pages = [Page("book.xhtml", source=source, encoding=encoding)]

    book = read_epub(build_epub(tmp_path / "book.epub", pages))

    assert all_paragraphs(book) == ["Caf\u00e9 au lait, in UTF-16."]


@pytest.mark.parametrize(
    ("body", "problem"),
    [
        pytest.param(
            "<div>" * 300 + "<p>Deep inside.</p>" + "</div>" * 300,
            "is nested too deeply to read safely",
            id="300-levels-deep",
        ),
        pytest.param(
            "<p>" + "word " * 2_100_000 + "</p>",
            "has a picture or a single block of text too large to read safely",
            id="10-mb-paragraph",
        ),
    ],
)
def test_text_past_a_parser_limit_is_an_error_not_silently_lost(
    tmp_path: Path, body: str, problem: str
) -> None:
    pages = [Page("book.xhtml", body + "<p>Text after the limit.</p>")]

    with pytest.raises(InvalidEbookError, match=rf"^OEBPS/book\.xhtml {problem}$"):
        read_epub(build_epub(tmp_path / "book.epub", pages))


def test_url_encoded_and_parent_relative_hrefs_resolve(tmp_path: Path) -> None:
    pages = [
        Page("Text/Chapter One.xhtml", "<p>First.</p>"),
        # Outside the package folder: the package document says "../Extra/Chapter%20Two.xhtml".
        Page("../Extra/Chapter Two.xhtml", '<h1 id="top">Two</h1><p>Second.</p>'),
    ]
    toc = [  # relative to the nav document, which sits in OEBPS/Nav/
        NavPoint("One", "../Text/Chapter%20One.xhtml"),
        NavPoint("Two", "../../Extra/Chapter%20Two.xhtml#top"),
    ]

    path = build_epub(tmp_path / "book.epub", pages, toc=toc, nav_name="Nav/nav.xhtml")
    book = read_epub(path)

    assert "Extra/Chapter Two.xhtml" in zipfile.ZipFile(path).namelist()
    assert book.chapters == (Chapter("One", ("First.",)), Chapter("Two", ("Second.",)))


# --- Notes, tagged sections and hidden text ------------------------------------------------

# Public-domain text: Robert Frost (1914), Jonathan Swift (1726), Edward Gibbon (1776),
# Lewis Carroll (1865) and W. B. Yeats (1893).
WALL = "Something there is that doesn’t love a wall, That sends the frozen-ground-swell under it,"
STANG = (
    "These fields were intermingled with woods of half a stang, and the tallest trees, as I "
    "could judge, appeared to be seven feet high."
)
TARTS = "The King and Queen of Hearts were seated on their throne when they arrived."
ROSE = "Red Rose, proud Rose, sad Rose of all my days!"


def spoken(book: Book, footnotes: Footnotes = "drop") -> list[str]:
    """What cleanup leaves to voice (titles and paragraphs), with footnotes read as given."""
    result = clean(book, CleanupOptions(footnotes=footnotes))
    return [text for i in result.kept for text in result.book.chapters[i].spoken_paragraphs()]


def test_note_references_are_not_read_and_endnotes_follow_the_footnotes_switch(
    tmp_path: Path,
) -> None:
    """Standard Ebooks' style: a reference glued to a word, and an endnotes section."""
    first, second = WALL.split(" That ")
    wall = (
        f'<section id="wall"><h2 epub:type="title">Mending Wall</h2><p>{first}'
        '<a href="endnotes.xhtml#note-1" id="noteref-1" epub:type="noteref">1</a>'
        f" That {second}</p></section>"
    )
    endnotes = """
        <section id="endnotes" epub:type="backmatter endnotes">
          <h2 epub:type="title">Endnotes</h2>
          <ol><li id="note-1" epub:type="endnote"><p>First published in 1914.
            <a href="wall.xhtml#noteref-1" epub:type="backlink">↩︎</a></p></li></ol>
        </section>
    """
    pages = [Page("wall.xhtml", wall), Page("endnotes.xhtml", endnotes)]
    toc = [NavPoint("Mending Wall", "wall.xhtml"), NavPoint("Endnotes", "endnotes.xhtml")]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    # As found, nothing is lost: the reference's text stays where it was printed, and the
    # endnotes section keeps its title. The back-link arrow is never read.
    assert book.chapters == (
        Chapter("Mending Wall", (WALL.replace("wall, ", "wall,1 "),)),
        Chapter("Endnotes", ("First published in 1914.",)),
    )
    # By default the reference goes, and so does the whole endnotes section, title and all.
    assert spoken(book) == ["Mending Wall", WALL]
    assert {(r.rule, r.text) for r in clean(book).removed} >= {
        ("footnote-markers", "1"),
        ("footnotes", "First published in 1914."),
        ("footnotes", "Endnotes"),
    }
    # Read at the end, or kept, the section still has its name (for the chapter list and the
    # audiobook's chapter marks).
    for footnotes in ("end", "keep"):
        cleaned = clean(book, CleanupOptions(footnotes=footnotes)).book
        assert cleaned.chapters[1] == Chapter("Endnotes", ("First published in 1914.",))
    assert spoken(book, "end") == ["Mending Wall", WALL, "Endnotes", "First published in 1914."]


def test_endnotes_that_cite_pages_are_not_taken_for_back_matter(tmp_path: Path) -> None:
    """Notes that end in page numbers read like index lines, and one that says where something
    was first printed like a copyright page, but a section's notes never make it front or back
    matter: read at the end, an endnotes section after the last chapter is read, not skipped."""
    cited = [
        "Boswell, Life of Johnson, vol. ii, p. 41",
        "Gibbon, Decline and Fall, ch. 15, p. 212",
        "First printed in the Gentleman's Magazine, 1791, p. 88",
    ]
    refs = "".join(
        f'<a href="endnotes.xhtml#note-{n}" epub:type="noteref">{n}</a>' for n in (1, 2, 3)
    )
    pages = [
        Page("one.xhtml", f"<h2>Chapter 1</h2><p>{ALICE_1}{refs}</p>"),
        Page("two.xhtml", f"<h2>Chapter 2</h2><p>{ALICE_2}</p>"),
        Page(
            "endnotes.xhtml",
            '<section epub:type="endnotes"><h2>Endnotes</h2><ol>'
            + "".join(
                f'<li id="note-{n}" epub:type="endnote"><p>{text}</p></li>'
                for n, text in enumerate(cited, 1)
            )
            + "</ol></section>",
        ),
    ]
    toc = [
        NavPoint("Chapter 1", "one.xhtml"),
        NavPoint("Chapter 2", "two.xhtml"),
        NavPoint("Endnotes", "endnotes.xhtml"),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    for footnotes in ("end", "keep"):
        result = clean(book, CleanupOptions(footnotes=footnotes))
        assert result.matter == (None, None, None)
    assert spoken(book, "end") == ["Chapter 1", ALICE_1, "Chapter 2", ALICE_2, "Endnotes", *cited]


def test_footnotes_in_asides_are_read_at_the_chapter_end_or_dropped(tmp_path: Path) -> None:
    body = f"""
        <p>{STANG.replace("stang,", 'stang,<a href="#n1" role="doc-noteref"><sup>1</sup></a>')}</p>
        <aside id="n1" epub:type="footnote"><p>A stang is a pole or perch.</p></aside>
        <p>I walked with the utmost circumspection.</p>
    """

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)]))

    assert spoken(book) == [STANG, "I walked with the utmost circumspection."]
    assert spoken(book, "end") == [
        STANG,
        "I walked with the utmost circumspection.",
        "A stang is a pole or perch.",
    ]
    assert spoken(book, "keep")[1] == "A stang is a pole or perch."  # where it was printed


def test_project_gutenberg_notes_lose_their_references_and_return_links(tmp_path: Path) -> None:
    body = """
        <h2 id="c1">CHAPTER I.</h2>
        <p>He styled himself (as we read on his medals<a href="#linknote-31" id="linknoteref-31"
          class="pginternal">31</a>) the Roman Hercules.</p>
        <p><a id="linknote-31"><!-- Note --></a></p>
        <p class="foot">31 (<a href="#linknoteref-31" class="pginternal">return</a>)<br/>
          [ The medals are in the British Museum.]</p>
        <p>The story goes on.<a id="FNanchor_1" href="#Footnote_1" class="fnanchor">[1]</a></p>
        <div class="footnote"><p><a id="Footnote_1" href="#FNanchor_1"><span class="label">[1]
          </span></a> A note in the newer style.</p></div>
        <p><a id="linknote-32"></a> 32 (<a href="#linknoteref-32">return</a>) [ A note without
          its class.]</p>
    """
    toc = [NavPoint("CHAPTER I.", "book.xhtml#c1")]

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc))

    story = [
        "He styled himself (as we read on his medals) the Roman Hercules.",
        "The story goes on.",
    ]
    notes = [
        "[ The medals are in the British Museum.]",
        "A note in the newer style.",
        "[ A note without its class.]",
    ]
    assert spoken(book) == ["CHAPTER I.", *story]
    assert spoken(book, "end") == ["CHAPTER I.", *story, *notes]
    found = " ".join(all_paragraphs(book))
    assert "31 [ The medals" in found  # as found, every note is still there
    assert "return" not in found and "()" not in found


def test_links_that_merely_look_like_notes_are_still_read(tmp_path: Path) -> None:
    body = """
        <p>See <a epub:type="noteref" href="#n">the note on stangs</a> below.</p>
        <p>On his <a href="#ch2">return</a> he wrote it down.</p>
        <p>The arrow <a href="https://example.org/">↩</a> points nowhere in the book.</p>
    """

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)]))

    assert all_paragraphs(book) == [
        "See the note on stangs below.",
        "On his return he wrote it down.",
        "The arrow ↩ points nowhere in the book.",
    ]


def test_project_gutenberg_pginternal_note_links_are_note_references(tmp_path: Path) -> None:
    """Gutenberg's newer EPUBs (Joseph Andrews, pg9611) link a raised number to the note, with
    only the class "pginternal" that every link in the book has. The number is a note
    reference, so it's not read into the sentence ("these little one volumes"). The link
    back from the note, "(return)", isn't read either."""
    preface = (
        "<p>As it is possible the mere English reader may have a different idea of romance"
        ' from the author of these little <a id="footnote1tag"/><a href="book.xhtml#footnote1"'
        ' class="pginternal"><sup>1</sup></a> volumes, and may consequently expect a kind of'
        " entertainment not to be found.</p>"
    )
    chapter = (
        '<p>Would not this autokopros <a id="footnote2tag"/><a href="book.xhtml#footnote2"'
        ' class="pginternal"><sup>2</sup></a> have been justly entitled to all the praise?</p>'
        '<p>He was born in 1705<a href="notes.xhtml#n3"><sup>3</sup></a> in Somerset.</p>'
        '<p>See chapter <a href="book.xhtml#c1" class="pginternal">1</a> again.</p>'
    )
    notes = (
        '<p class="footnote"><a id="footnote1"/><b>Footnote 1</b>: <em>Joseph Andrews</em> was'
        ' originally published in 2 vols. duodecimo.<a href="book.xhtml#footnote1tag"'
        ' class="pginternal">(return)</a></p>'
        '<p class="footnote"><a id="footnote2"/><b>Footnote 2</b>: In English, sprung from a'
        ' dunghill. <a href="book.xhtml#footnote2tag" class="pginternal">(return)</a></p>'
    )
    pages = [
        Page(
            "book.xhtml",
            f'<h2 id="c1">PREFACE.</h2>{preface}<h2 id="c2">CHAPTER I.</h2>{chapter}{notes}',
        ),
        Page("notes.xhtml", '<h2>NOTES.</h2><p id="n3">3. The year is uncertain.</p>'),
    ]
    toc = [
        NavPoint("PREFACE.", "book.xhtml#c1"),
        NavPoint("CHAPTER I.", "book.xhtml#c2"),
        NavPoint("NOTES.", "notes.xhtml"),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    story = [
        "As it is possible the mere English reader may have a different idea of romance from"
        " the author of these little volumes, and may consequently expect a kind of"
        " entertainment not to be found.",
        "Would not this autokopros have been justly entitled to all the praise?",
        "He was born in 1705 in Somerset.",
        "See chapter 1 again.",
    ]
    footnotes = [
        "Footnote 1: Joseph Andrews was originally published in 2 vols. duodecimo.",
        "Footnote 2: In English, sprung from a dunghill.",
    ]
    # The note the third link points to isn't tagged as a note, so it's read where it is.
    untagged_note = ["NOTES.", "3. The year is uncertain."]
    assert spoken(book) == ["PREFACE.", story[0], "CHAPTER I.", *story[1:], *untagged_note]
    assert spoken(book, "end") == [
        "PREFACE.", story[0], "CHAPTER I.", *story[1:], *footnotes, *untagged_note
    ]  # fmt: skip
    result = clean(book)
    # (The word break kept before "3", after "1705", goes with it, and isn't in the log.)
    removed = [r.text for r in result.removed if r.rule == "footnote-markers"]
    assert removed == ["1", "2", "3"]
    prep = TextPrep.for_language("en")
    heard = [p for i in result.kept for p in prep.chapter(result.book.chapters[i])]
    assert "these little volumes" in heard[1]
    assert "born in seventeen oh five in Somerset" in heard[4]
    plan = plan_chunks(result.book, 200)
    for index, chunks in zip(result.kept, plan, strict=True):
        verify_coverage(prep.chapter(result.book.chapters[index]), chunks)
    with_markers = clean(book, CleanupOptions(footnote_markers=False)).book.chapters
    assert "these little 1 volumes" in with_markers[0].paragraphs[0]
    assert with_markers[1].paragraphs[1] == "He was born in 1705 3 in Somerset."


def test_a_chapter_pointed_at_inside_a_raised_note_link_still_starts(tmp_path: Path) -> None:
    """A <sup> read whole as a note reference still starts a chapter the table of contents
    points at inside it, so no chapter title goes missing."""
    body = (
        '<h2 id="c1">One</h2><p>It began.</p>'
        '<p>He said<sup><a id="c2" href="#fn1">1</a></sup> that it was so.</p>'
        '<p id="fn1">1. A note.</p>'
    )
    toc = [NavPoint("One", "book.xhtml#c1"), NavPoint("Two", "book.xhtml#c2")]

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc))

    assert [chapter.title for chapter in book.chapters] == ["One", "Two"]
    assert spoken(book) == ["One", "It began.", "He said", "Two", "that it was so.", "1. A note."]


PRINCE_HEADING = (
    '<h2><a id="chap18"/>CHAPTER XVIII.<a href="book.xhtml#fn-18.1" id="fnref-18.1"'
    ' class="pginternal"><sup>[1]</sup></a><br/>CONCERNING THE WAY IN WHICH PRINCES SHOULD'
    " KEEP FAITH</h2>"
)
PRINCE_NOTE = (
    '<p class="footnote"><a id="fn-18.1"/> <a href="book.xhtml#fnref-18.1" class="pginternal">'
    "[1]</a> The present chapter has given greater offence than any other.</p>"
)
PRINCE_TITLE = "CHAPTER XVIII.[1] CONCERNING THE WAY IN WHICH PRINCES SHOULD KEEP FAITH"
PRINCE_SPOKEN_TITLE = "CHAPTER XVIII. CONCERNING THE WAY IN WHICH PRINCES SHOULD KEEP FAITH"


@pytest.mark.parametrize("version", [3, 2])
def test_a_note_label_the_toc_copied_from_a_heading_is_not_spoken_in_the_title(
    tmp_path: Path, version: Literal[2, 3]
) -> None:
    """Gutenberg's The Prince (pg1232) has a note link in a chapter's heading, and its table
    of contents (nav and NCX, as plain text) copies the label into the title. The heading
    shows "[1]" is a note's label, so it goes the way of note references: not spoken ("CHAPTER
    eighteen.[one]" was), and the heading, which is the title, isn't read a second time."""
    body = f"{PRINCE_HEADING}<p>Every one admits how praiseworthy it is.</p>{PRINCE_NOTE}"
    toc = [NavPoint(PRINCE_TITLE, "book.xhtml#chap18")]

    book = read_epub(
        build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc, version=version)
    )

    assert spoken(book) == [PRINCE_SPOKEN_TITLE, "Every one admits how praiseworthy it is."]
    assert book.chapters[0].title == PRINCE_TITLE  # the title as found keeps it
    prepared = TextPrep.for_language("en").chapter(clean(book).book.chapters[0])
    assert prepared[0].startswith("CHAPTER eighteen. CONCERNING")


def test_a_note_label_in_a_title_loses_no_text(tmp_path: Path) -> None:
    """With the footnote-markers switch off, the label is read in the title as it would be in
    the text, and the note itself follows the footnotes switch: every word is still there."""
    body = f"{PRINCE_HEADING}<p>Every one admits how praiseworthy it is.</p>{PRINCE_NOTE}"
    toc = [NavPoint(PRINCE_TITLE, "book.xhtml#chap18")]
    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc))

    kept = clean(book, CleanupOptions(footnote_markers=False, footnotes="keep")).book.chapters
    assert [kept[0].title, *kept[0].paragraphs] == [
        PRINCE_TITLE,
        "Every one admits how praiseworthy it is.",
        "[1] The present chapter has given greater offence than any other.",
    ]
    read = spoken(book, footnotes="end")
    assert read[:2] == [PRINCE_SPOKEN_TITLE, "Every one admits how praiseworthy it is."]
    assert read[2].endswith("The present chapter has given greater offence than any other.")


@pytest.mark.parametrize(
    "noteref",
    [
        '<a epub:type="noteref" href="book.xhtml#n1">[1]</a>',
        '<a role="doc-noteref" href="book.xhtml#n1">[1]</a>',
        '<a href="book.xhtml#n1">[1]</a>',
        '<sup><a href="book.xhtml#n1">1</a></sup>',
    ],
)
def test_a_note_link_in_a_nav_label_is_not_spoken(tmp_path: Path, noteref: str) -> None:
    """A nav document that copies a heading's markup keeps its note link in the label."""
    body = '<h2 id="c18">CHAPTER XVIII. TITLE</h2><p>Every one admits it.</p>'
    toc = [NavPoint("CHAPTER XVIII.NOTE TITLE", "book.xhtml#c18")]
    epub_path = build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc)
    replace_in_file(epub_path, "OEBPS/nav.xhtml", "XVIII.NOTE", f"XVIII.{noteref}")

    book = read_epub(epub_path)

    assert spoken(book) == ["CHAPTER XVIII. TITLE", "Every one admits it."]
    kept = clean(book, CleanupOptions(footnote_markers=False)).book.chapters
    assert kept[0].title == f"CHAPTER XVIII.{'[1]' if '[1]' in noteref else '1'} TITLE"


def test_a_raised_note_number_in_a_nav_label_never_runs_into_the_word_before(
    tmp_path: Path,
) -> None:
    body = f'<h2 id="rose">The Rose</h2><p>{ROSE}</p>'
    toc = [NavPoint("The RoseNOTE", "book.xhtml#rose")]
    epub_path = build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc)
    noteref = '<sup><a href="book.xhtml#n3">3</a></sup>'
    replace_in_file(epub_path, "OEBPS/nav.xhtml", "NOTE", noteref)

    book = read_epub(epub_path)

    assert spoken(book) == ["The Rose", ROSE]
    kept = clean(book, CleanupOptions(footnote_markers=False)).book.chapters
    assert kept[0].title == "The Rose 3"


@pytest.mark.parametrize("version", [3, 2])
def test_a_note_label_glued_to_a_title_word_is_not_spoken(
    tmp_path: Path, version: Literal[2, 3]
) -> None:
    body = f'<h2 id="rose">The Rose<a epub:type="noteref" href="#n3">3</a></h2><p>{ROSE}</p>'
    toc = [NavPoint("The Rose3", "book.xhtml#rose")]

    book = read_epub(
        build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc, version=version)
    )

    assert spoken(book) == ["The Rose", ROSE]


@pytest.mark.parametrize("version", [3, 2])
@pytest.mark.parametrize(
    ("title", "heading"),
    [
        # Brackets of the title's own, with no note reference anywhere.
        ("[Untitled]", "[Untitled]"),
        ("Book [II]", "Book [II]"),
        ("Book [II]", "Book [II]<span>.</span>"),
        # A note reference in the heading whose label the title doesn't hold.
        ("Book [II]", 'Book [II]<a epub:type="noteref" href="#n1">[1]</a>'),
        ("Chapter 18", 'CHAPTER XVIII.<a epub:type="noteref" href="#n1">[1]</a>'),
        # The same label in the title, but not after the heading's words.
        ("Note [1] on Faith", 'Faith<a epub:type="noteref" href="#n1">[1]</a>'),
        ("Faith [1]s", 'Faith<a epub:type="noteref" href="#n1">[1]</a>'),
        ("Faith [12]", 'Faith<a epub:type="noteref" href="#n1">[1]</a>'),
    ],
)
def test_a_title_keeps_text_that_is_not_its_headings_note_label(
    tmp_path: Path, version: Literal[2, 3], title: str, heading: str
) -> None:
    body = f'<h2 id="c">{heading}</h2><p>Every one admits it.</p>'
    toc = [NavPoint(title, "book.xhtml#c")]

    book = read_epub(
        build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc, version=version)
    )

    assert spoken(book)[0] == title
    assert book.raw[0].title == title  # nothing in it is marked


def test_brackets_in_a_nav_label_without_a_note_link_are_kept(tmp_path: Path) -> None:
    body = '<h2 id="c">Book II</h2><p>Every one admits it.</p>'
    toc = [NavPoint("Book NOTE", "book.xhtml#c")]
    epub_path = build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)], toc=toc)
    replace_in_file(epub_path, "OEBPS/nav.xhtml", "NOTE", "<span>[II]</span> <sup>2</sup>")

    book = read_epub(epub_path)

    assert spoken(book)[0] == "Book [II] 2"


def test_a_note_reference_glued_to_a_word_leaves_no_gap_when_removed(tmp_path: Path) -> None:
    """Standard Ebooks set a word joiner before a dash: the word break kept before a note's
    number goes with the reference, so nothing is left between the word and the dash."""
    body = (
        '<p>He walked in the streets<a href="#note-1" id="noteref-1" epub:type="noteref">1</a>'
        "\u2060\u2014though as to this fact one may doubt.</p>"
    )

    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)]))

    assert spoken(book) == [
        "He walked in the streets\u2060\u2014though as to this fact one may doubt."
    ]
    kept = clean(book, CleanupOptions(footnote_markers=False)).book.chapters[0].paragraphs
    assert kept == ("He walked in the streets 1\u2060\u2014though as to this fact one may doubt.",)


@pytest.mark.parametrize("fragment", ["", "#section"], ids=["whole-file", "section-id"])
def test_sections_tagged_as_not_the_book_are_skipped_with_their_toc_entries(
    tmp_path: Path, fragment: str
) -> None:
    def section(kind: str, heading: str, text: str) -> str:
        return f'<section id="section" {kind}><h2>{heading}</h2><p>{text}</p></section>'

    junk = {
        "contents.xhtml": '<nav id="section" epub:type="toc"><h1>Contents</h1><ol><li>'
        '<a href="one.xhtml">Chapter I</a></li></ol></nav>',
        "loi.xhtml": section('epub:type="loi"', "List of Illustrations", "The White Rabbit."),
        "colophon.xhtml": section(
            'epub:type="colophon"', "Colophon", "This ebook was produced for Standard Ebooks."
        ),
        "uncopyright.xhtml": section(
            'epub:type="backmatter copyright-page"', "Uncopyright", "May you do good."
        ),
        "index.xhtml": section('role="doc-index"', "Index", "Alice, 3"),
        "landmarks.xhtml": section('epub:type="landmarks"', "Landmarks", "Start of Content"),
    }
    pages = [
        Page("contents.xhtml", junk["contents.xhtml"]),
        Page("part.xhtml", "<h1>Part One</h1>"),  # a title-only chapter is still kept
        Page("one.xhtml", f"<h2>Chapter I</h2><p>{ALICE_1}</p>"),
        *(Page(name, junk[name]) for name in list(junk)[1:]),
        Page(
            "two.xhtml",
            section('epub:type="copyright-page"', "Copyright", "All rights reserved.")
            + f"<h2>Chapter II</h2><p>{ALICE_2}</p>",  # the text after it is still read
        ),
    ]
    titles = ["Contents", "Part One", "Chapter I", "List of Illustrations", "Colophon"]
    titles += ["Uncopyright", "Index", "Landmarks", "Chapter II"]
    toc = [
        NavPoint(title, page.name + (fragment if page.name in junk else ""))
        for title, page in zip(titles, pages, strict=True)
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert book.chapters == (
        Chapter("Part One", ()),
        Chapter("Chapter I", (ALICE_1,)),
        Chapter("Chapter II", (ALICE_2,)),
    )


def test_a_title_only_chapter_before_projects_gutenbergs_license_is_kept(tmp_path: Path) -> None:
    """Like Fielding's Joseph Andrews (PG 9611): "END OF VOL. I" is a bare heading at the end of
    one file, and the license fills the next, its contents entry pointing inside it."""
    story = f'<h2 id="c1">CHAPTER I.</h2><p>{ALICE_1}</p><h2 id="end">THE END</h2>'
    footer = (
        '<section id="pg-footer"><h2 id="license">THE FULL PROJECT GUTENBERG LICENSE</h2>'
        "<p>Please read this before you distribute or use this work.</p></section>"
    )
    pages = [Page("c1.xhtml", story), Page("footer.xhtml", footer)]
    toc = [
        NavPoint("CHAPTER I.", "c1.xhtml#c1"),
        NavPoint("THE END", "c1.xhtml#end"),
        NavPoint("THE FULL PROJECT GUTENBERG LICENSE", "footer.xhtml#license"),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert book.chapters == (Chapter("CHAPTER I.", (ALICE_1,)), Chapter("THE END", ()))
    assert spoken(book) == ["CHAPTER I.", ALICE_1, "THE END"]


@pytest.mark.parametrize("same_file", [True, False], ids=["same-file", "next-file"])
def test_a_part_page_followed_by_an_unlisted_colophon_is_kept(
    tmp_path: Path, same_file: bool
) -> None:
    colophon = '<section epub:type="colophon"><p>Set in Linux Libertine.</p></section>'
    part = "<h1>Part One</h1>"
    pages = [Page("part.xhtml", part + colophon)] if same_file else [Page("part.xhtml", part)]
    if not same_file:
        pages.append(Page("colophon.xhtml", colophon))  # in the spine, not in the contents
    pages.append(Page("one.xhtml", f"<h2>Chapter I</h2><p>{ALICE_1}</p>"))
    toc = [NavPoint("Part One", "part.xhtml"), NavPoint("Chapter I", "one.xhtml")]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert book.chapters == (Chapter("Part One", ()), Chapter("Chapter I", (ALICE_1,)))


def test_a_toc_entry_inside_a_skipped_section_with_no_blocks_reads_no_title(
    tmp_path: Path,
) -> None:
    """A contents entry pointing at a mark inside a skipped section with no paragraphs of its
    own starts its chapter right there, and the section then drops that chapter, so
    "Copyright" isn't read on its own."""
    copyright_page = (
        '<div epub:type="copyright-page"><span id="copy">Copyright 1900, all rights '
        "reserved.</span></div>"
    )
    pages = [
        Page("one.xhtml", f"<h2>Chapter I</h2><p>{ALICE_1}</p>"),
        Page("copyright.xhtml", copyright_page),
        Page("two.xhtml", f"<h2>Chapter II</h2><p>{ALICE_2}</p>"),
    ]
    toc = [
        NavPoint("Chapter I", "one.xhtml"),
        NavPoint("Copyright", "copyright.xhtml#copy"),
        NavPoint("Chapter II", "two.xhtml"),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert book.chapters == (Chapter("Chapter I", (ALICE_1,)), Chapter("Chapter II", (ALICE_2,)))
    assert spoken(book) == ["Chapter I", ALICE_1, "Chapter II", ALICE_2]


def test_a_file_that_opens_with_a_skipped_section_is_still_a_chapter_without_a_toc(
    tmp_path: Path,
) -> None:
    """With no table of contents each file is a chapter. A copyright page at the top of a file
    isn't read, and the file's text still starts a chapter of its own, titled by its heading,
    instead of running on in the chapter before it."""
    pages = [
        Page("one.xhtml", f"<h1>Alpha</h1><p>{ALICE_1}</p>"),
        Page(
            "two.xhtml",
            '<section epub:type="copyright-page"><p>All rights reserved.</p></section>'
            f"<h1>Beta</h1><p>{ALICE_2}</p>",
        ),
        Page("three.xhtml", '<section epub:type="colophon"><p>Set in Libertine.</p></section>'),
    ]

    book = read_epub(build_epub(tmp_path / "book.epub", pages))

    assert book.chapters == (Chapter("Alpha", (ALICE_1,)), Chapter("Beta", (ALICE_2,)))


def test_hgroup_titles_that_repeat_the_chapter_title_are_not_read_twice(tmp_path: Path) -> None:
    tarts = (
        '<section id="c11"><hgroup><h2 epub:type="ordinal z3998:roman">XI</h2>'
        f'<p epub:type="title">Who Stole the Tarts?</p></hgroup><p>{TARTS}</p></section>'
    )
    evidence = (
        '<hgroup><h2>XII</h2><p epub:type="subtitle">Alice’s Evidence</p></hgroup>'
        '<p><span epub:type="title">Alice’s Evidence</span> was the last chapter\'s title.</p>'
    )
    pages = [Page("c11.xhtml", tarts), Page("c12.xhtml", evidence)]
    toc = [NavPoint("XI: Who Stole the Tarts?", "c11.xhtml"), NavPoint("XII", "c12.xhtml")]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert book.chapters == (
        Chapter("XI: Who Stole the Tarts?", (TARTS,)),
        # A subtitle that isn't in the title is read, and so is a sentence that only starts
        # with a title.
        Chapter("XII", ("Alice’s Evidence", "Alice’s Evidence was the last chapter's title.")),
    )


@pytest.mark.parametrize("with_toc", [True, False])
def test_note_references_in_headings_are_not_read(tmp_path: Path, with_toc: bool) -> None:
    heading = (
        '<h2 id="rose">The Rose<a epub:type="noteref" href="#n3">3</a>'
        '<a epub:type="noteref" href="#n4">4</a></h2>'
    )
    pages = [Page("rose.xhtml", f"{heading}<p>{ROSE}</p>")]
    toc = [NavPoint("The Rose", "rose.xhtml#rose")] if with_toc else None

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    assert book.chapters[0].paragraphs == (ROSE,)  # the heading isn't read twice
    assert spoken(book) == ["The Rose", ROSE]


def test_text_a_reader_never_sees_is_not_read(tmp_path: Path) -> None:
    body = """
        <p>Visible text.</p>
        <p hidden="hidden">Hidden text never shown.</p>
        <div style="color: red; display : none">Display none text.</div>
        <p>Shown <span aria-hidden="true">decoration </span>text.</p>
        <p aria-hidden="false">Not hidden at all.</p>
        <svg xmlns="http://www.w3.org/2000/svg"><title>Cover image</title><desc>A desc</desc>
          <metadata>Data</metadata><text x="1" y="1">SVG text</text></svg>
        <p>Body.</p>
    """
    nav = """
        <nav epub:type="landmarks" hidden=""><ol><li><a href="book.xhtml">Start of Content</a>
          </li></ol></nav>
        <nav epub:type="page-list"><ol><li><a href="book.xhtml#p1">1</a></li></ol></nav>
    """
    pages = [Page("navigation.xhtml", nav), Page("book.xhtml", body)]

    book = read_epub(build_epub(tmp_path / "book.epub", pages))

    assert all_paragraphs(book) == [
        "Visible text.",
        "Shown text.",
        "Not hidden at all.",
        "SVG text",
        "Body.",
    ]


def test_notes_and_skipped_sections_never_cost_a_sentence_of_the_story(tmp_path: Path) -> None:
    """Every sentence of the story is voiced, whatever notes, references, hidden text and
    tagged sections sit around it (the Every Sentence rule)."""
    story = [ALICE_1, ALICE_2, ALICE_3, ISHMAEL]

    def paragraph(number: int, text: str) -> str:
        reference = f'<a epub:type="noteref" href="#n{number}">{number}</a>'
        first_word, rest = text.split(" ", 1)
        return (
            f"<p>{first_word}{reference} {rest}</p>"
            f'<aside epub:type="footnote" id="n{number}"><p>Note {number}.</p></aside>'
            f'<span epub:type="pagebreak" id="p{number}"/><p hidden="">Hidden {number}.</p>'
        )

    body = "".join(paragraph(number, text) for number, text in enumerate(story, start=1))
    pages = [
        Page("story.xhtml", f'<hgroup><h2>I</h2><p epub:type="title">Story</p></hgroup>{body}'),
        Page("colophon.xhtml", '<section epub:type="colophon"><p>Colophon text.</p></section>'),
    ]
    toc = [NavPoint("I: Story", "story.xhtml"), NavPoint("Colophon", "colophon.xhtml")]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=toc))

    voiced = set(sentences_of(spoken(book)))
    assert not set(sentences_of(story)) - voiced
    assert not {"Note 1.", "Hidden 1.", "Colophon text."} & voiced


# --- Metadata and cover --------------------------------------------------------------------


def test_metadata_with_two_authors(tmp_path: Path) -> None:
    path = build_epub(
        tmp_path / "book.epub",
        [Page("book.xhtml", "<p>Text.</p>")],
        title="  Moby-Dick;\n   or, The Whale ",
        authors=["Herman  Melville", "A.\nN. Other"],
        language="en-US",
    )

    book = read_epub(path)

    assert book.title == "Moby-Dick; or, The Whale"
    assert book.authors == ("Herman Melville", "A. N. Other")
    assert book.language == "en-US"


def test_missing_title_falls_back_to_the_file_name(tmp_path: Path) -> None:
    path = build_epub(
        tmp_path / "my-book.epub",
        [Page("book.xhtml", "<p>Text.</p>")],
        title=None,
        authors=[],
        language=None,
    )

    book = read_epub(path)

    assert (book.title, book.authors, book.language) == ("my-book", (), None)


@pytest.mark.parametrize("version", [2, 3])
def test_cover_image_is_extracted(tmp_path: Path, version: Literal[2, 3]) -> None:
    png = tiny_png()
    path = build_epub(
        tmp_path / "book.epub",
        [Page("book.xhtml", "<p>Text.</p>")],
        version=version,
        cover=png,
    )

    assert read_epub(path).cover == Cover(png, "image/png")


def test_cover_type_comes_from_the_image_bytes(tmp_path: Path) -> None:
    jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + bytes(16)
    path = build_epub(
        tmp_path / "book.epub",
        [Page("book.xhtml", "<p>Text.</p>")],
        cover=jpeg,
        cover_media_type="image/jpg",  # a common mistake for image/jpeg
    )

    assert read_epub(path).cover == Cover(jpeg, "image/jpeg")


def test_a_cover_that_cant_be_decompressed_is_left_out(tmp_path: Path) -> None:
    pages = [Page("book.xhtml", "<p>Text.</p>")]
    path = damage_file(
        build_epub(tmp_path / "book.epub", pages, cover=tiny_png()), "OEBPS/images/cover.png"
    )

    book = read_epub(path)

    assert book.cover is None
    assert all_paragraphs(book) == ["Text."]


def test_unsupported_cover_formats_are_ignored(tmp_path: Path) -> None:
    path = build_epub(
        tmp_path / "book.epub",
        [Page("book.xhtml", "<p>Text.</p>")],
        cover=b"GIF89a\x01\x00\x01\x00",
        cover_media_type="image/gif",
    )

    book = read_epub(path)

    assert book.cover is None
    assert all_paragraphs(book) == ["Text."]


# --- Files that can't be read --------------------------------------------------------------


def test_a_file_that_is_not_a_zip_is_invalid(tmp_path: Path) -> None:
    path = tmp_path / "book.epub"
    path.write_text("This is plain text, not an EPUB.")

    with pytest.raises(InvalidEbookError, match="not a zip"):
        read_epub(path)


def test_a_zip_without_container_xml_is_invalid(tmp_path: Path) -> None:
    path = build_epub(tmp_path / "book.epub", [Page("book.xhtml", "<p>Text.</p>")])
    without_file(path, "META-INF/container.xml")

    with pytest.raises(
        InvalidEbookError, match=r"^it's damaged: it has no META-INF/container\.xml$"
    ):
        read_epub(path)


def test_a_missing_package_document_is_invalid(tmp_path: Path) -> None:
    path = build_epub(tmp_path / "book.epub", [Page("book.xhtml", "<p>Text.</p>")])
    without_file(path, "OEBPS/content.opf")

    with pytest.raises(
        InvalidEbookError,
        match=r"^it's damaged: its package document OEBPS/content\.opf is missing$",
    ):
        read_epub(path)


def test_a_missing_reading_order_file_fails_loudly(tmp_path: Path) -> None:
    pages = [Page("one.xhtml", "<p>One.</p>"), Page("two.xhtml", "<p>Two.</p>")]
    path = without_file(build_epub(tmp_path / "book.epub", pages), "OEBPS/two.xhtml")

    with pytest.raises(InvalidEbookError, match=r"^it's damaged: OEBPS/two\.xhtml is missing$"):
        read_epub(path)


def test_a_book_with_no_text_is_invalid(tmp_path: Path) -> None:
    pages = [Page("cover.xhtml", '<p><img src="cover.png" alt="Cover"/></p>')]

    with pytest.raises(InvalidEbookError, match="no readable text"):
        read_epub(build_epub(tmp_path / "book.epub", pages))


def test_drm_protected_books_are_refused(tmp_path: Path) -> None:
    encryption = b"""<?xml version="1.0"?>
<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container"
            xmlns:enc="http://www.w3.org/2001/04/xmlenc#">
  <enc:EncryptedData>
    <enc:EncryptionMethod Algorithm="http://www.w3.org/2001/04/xmlenc#aes128-cbc"/>
    <enc:CipherData><enc:CipherReference URI="OEBPS/book.xhtml"/></enc:CipherData>
  </enc:EncryptedData>
</encryption>"""
    path = build_epub(
        tmp_path / "book.epub",
        [Page("book.xhtml", "<p>Text.</p>")],
        extra_files={"META-INF/encryption.xml": encryption},
    )

    with pytest.raises(
        InvalidEbookError,
        match=r"^it's DRM-protected, and Tomecast can only read DRM-free books$",
    ):
        read_epub(path)


def test_obfuscated_fonts_are_not_mistaken_for_drm(tmp_path: Path) -> None:
    encryption = b"""<?xml version="1.0"?>
<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container"
            xmlns:enc="http://www.w3.org/2001/04/xmlenc#">
  <enc:EncryptedData>
    <enc:EncryptionMethod Algorithm="http://www.idpf.org/2008/embedding"/>
    <enc:CipherData><enc:CipherReference URI="OEBPS/fonts/serif.otf"/></enc:CipherData>
  </enc:EncryptedData>
</encryption>"""
    path = build_epub(
        tmp_path / "book.epub",
        [Page("book.xhtml", "<p>Text.</p>")],
        extra_files={"META-INF/encryption.xml": encryption},
    )

    assert all_paragraphs(read_epub(path)) == ["Text."]


def test_a_file_too_large_to_read_safely_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(epub, "MAX_MEMBER_BYTES", 4_000)
    pages = [Page("small.xhtml", "<p>Small.</p>"), Page("big.xhtml", f"<p>{'word ' * 2_000}</p>")]

    with pytest.raises(InvalidEbookError, match=r"big\.xhtml is too large"):
        read_epub(build_epub(tmp_path / "book.epub", pages))


def test_too_much_data_in_total_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(epub, "MAX_TOTAL_BYTES", 20_000)
    pages = [Page(f"part{n}.xhtml", f"<p>{'word ' * 1_000}</p>") for n in range(10)]

    with pytest.raises(InvalidEbookError, match="too large"):
        read_epub(build_epub(tmp_path / "book.epub", pages))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("manifest>", "inventory>", r"^it's damaged: its package document has no manifest$"),
        (
            "spine>",
            "order>",
            r"^it's damaged: its package document has no reading order \(spine\)$",
        ),
        (
            "<spine>",
            '<spine><itemref idref="nowhere"/>',
            r"^it's damaged: its reading order names 'nowhere', which isn't in its manifest$",
        ),
    ],
)
def test_a_damaged_package_document_is_refused_in_words_that_follow_the_file_name(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    """The window and the command line show these after "couldn't read book.epub:"."""
    path = build_epub(tmp_path / "book.epub", [Page("book.xhtml", "<p>Text.</p>")])
    replace_in_file(path, "OEBPS/content.opf", old, new)

    with pytest.raises(InvalidEbookError, match=message):
        read_epub(path)


# --- Damaged files -------------------------------------------------------------------------


@pytest.mark.parametrize("damage", [break_checksum, damage_file])
@pytest.mark.parametrize(("version", "toc_file"), [(3, "OEBPS/nav.xhtml"), (2, "OEBPS/toc.ncx")])
def test_a_damaged_table_of_contents_leaves_the_chapters_to_the_headings(
    tmp_path: Path,
    damage: Callable[[Path, str], Path],
    version: Literal[2, 3],
    toc_file: str,
) -> None:
    """The table of contents isn't book text, so a damaged one doesn't stop the book: each
    file starts a chapter titled by its heading, and the book says why."""
    pages = [
        Page("one.xhtml", "<h1>Loomings</h1><p>Call me Ishmael.</p>"),
        Page("two.xhtml", "<h1>The Carpet-Bag</h1><p>I stuffed a shirt or two.</p>"),
    ]
    toc = [NavPoint("I. Loomings", "one.xhtml"), NavPoint("II. The Carpet-Bag", "two.xhtml")]
    path = damage(build_epub(tmp_path / "book.epub", pages, version=version, toc=toc), toc_file)

    book = read_epub(path)

    assert book.chapters == (
        Chapter("Loomings", ("Call me Ishmael.",)),
        Chapter("The Carpet-Bag", ("I stuffed a shirt or two.",)),
    )
    assert book.warnings == (
        "The book's table of contents is damaged, so its chapters come from its headings.",
    )


def test_a_book_with_a_readable_table_of_contents_has_no_warnings(tmp_path: Path) -> None:
    pages = [Page("one.xhtml", "<h1>Loomings</h1><p>Call me Ishmael.</p>")]

    book = read_epub(build_epub(tmp_path / "book.epub", pages, toc=[NavPoint("I", "one.xhtml")]))

    assert book.warnings == ()


@pytest.mark.parametrize(
    ("damage", "problem"),
    [(break_checksum, "fails its checksum"), (damage_file, "can't be decompressed")],
)
def test_a_damaged_file_in_the_reading_order_is_refused_by_name(
    tmp_path: Path, damage: Callable[[Path, str], Path], problem: str
) -> None:
    """Its text can't be read, so the book is refused rather than read without it."""
    pages = [Page("one.xhtml", "<p>One.</p>"), Page("two.xhtml", "<p>Two.</p>")]
    path = damage(build_epub(tmp_path / "book.epub", pages), "OEBPS/two.xhtml")

    with pytest.raises(InvalidEbookError, match=rf"^it's damaged: OEBPS/two\.xhtml {problem}$"):
        read_epub(path)


def test_a_file_compressed_in_a_way_zipfile_cant_read_is_refused_by_name(tmp_path: Path) -> None:
    """zipfile's error for it (NotImplementedError) is a RuntimeError, like its error for a
    file locked with a password, so it was called locked."""
    pages = [Page("one.xhtml", "<p>One.</p>"), Page("two.xhtml", "<p>Two.</p>")]
    path = mark_compression(build_epub(tmp_path / "book.epub", pages), "OEBPS/two.xhtml", DEFLATE64)

    with pytest.raises(
        InvalidEbookError,
        match=r"^OEBPS/two\.xhtml is compressed in a way Tomecast can't read$",
    ):
        read_epub(path)


def test_a_cover_that_fails_its_checksum_is_left_out(tmp_path: Path) -> None:
    pages = [Page("book.xhtml", "<p>Text.</p>")]
    cover = tiny_png() + bytes(100)
    path = break_checksum(
        build_epub(tmp_path / "book.epub", pages, cover=cover), "OEBPS/images/cover.png"
    )

    book = read_epub(path)

    assert (book.cover, all_paragraphs(book)) == (None, ["Text."])


# --- Limits on markup ----------------------------------------------------------------------


def test_dense_markup_is_refused_before_it_is_parsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A small EPUB can unzip to millions of tags, which take far more memory parsed than
    their bytes: 16 MB of "<p>a</p>" in a 25 KB file took 700 MB to read. With the real limits,
    a file of 2.2 million tags is refused before it's parsed."""
    path = build_epub(tmp_path / "dense.epub", [Page("dense.xhtml", "<p>a</p>" * 1_100_000)])
    assert path.stat().st_size < 100_000

    def parse(data: bytes, name: str) -> etree._Element:
        raise AssertionError(f"{name} was parsed")

    monkeypatch.setattr(epub, "parse_document", parse)

    with pytest.raises(
        InvalidEbookError, match=r"^dense\.epub has more text than Tomecast can read safely$"
    ):
        read_epub(path)


def test_a_markup_file_too_large_to_parse_safely_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_markup, "MAX_DOCUMENT_BYTES", 5_000)
    pages = [Page("small.xhtml", "<p>Small.</p>"), Page("big.xhtml", f"<p>{'word ' * 2_000}</p>")]

    with pytest.raises(InvalidEbookError, match=r"^OEBPS/big\.xhtml is too large to read safely$"):
        read_epub(build_epub(tmp_path / "book.epub", pages))


def test_a_book_with_too_much_markup_in_all_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_markup, "MAX_BOOK_MARKUP_BYTES", 30_000)
    pages = [Page(f"part{n}.xhtml", f"<p>{'word ' * 1_000}</p>") for n in range(10)]

    with pytest.raises(
        InvalidEbookError, match=r"^book\.epub has more text than Tomecast can read safely$"
    ):
        read_epub(build_epub(tmp_path / "book.epub", pages))


def test_a_book_with_too_many_tags_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_markup, "MAX_TAGS", 5_000)
    pages = [Page(f"part{n}.xhtml", "<p>a</p>" * 300) for n in range(10)]

    with pytest.raises(InvalidEbookError, match="has more text than Tomecast can read safely"):
        read_epub(build_epub(tmp_path / "book.epub", pages))


def test_pictures_dont_count_toward_the_limits_on_markup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_markup, "MAX_DOCUMENT_BYTES", 10_000)
    monkeypatch.setattr(_markup, "MAX_BOOK_MARKUP_BYTES", 20_000)
    cover = tiny_png() + b"<" * 50_000  # larger than all the markup allowed, and full of "<"
    path = build_epub(tmp_path / "book.epub", [Page("book.xhtml", "<p>Text.</p>")], cover=cover)

    book = read_epub(path)

    assert book.cover == Cover(cover, "image/png")
    assert all_paragraphs(book) == ["Text."]


def test_a_chapter_with_its_pictures_inside_it_is_read_completely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chapter may carry its pictures as data: URIs. They're bytes, not markup, so they don't
    count toward the limit on one file, in an EPUB as in an HTML page: a 20 MB chapter of five
    4 MB pictures and 45 words was refused before it was read, by the size the zip declared."""
    monkeypatch.setattr(_markup, "MAX_DOCUMENT_BYTES", 50_000)
    texts = [ALICE_1, ALICE_2, ALICE_3, ISHMAEL, "The end."]
    body = ""
    for seed, text in enumerate(texts):
        picture = base64.b64encode(random.Random(seed).randbytes(60_000)).decode("ascii")
        body += f'<p>{escape(text)}</p><img alt="" src="data:image/jpeg;base64,{picture}"/>'
    path = build_epub(tmp_path / "book.epub", [Page("c1.xhtml", body)])
    with zipfile.ZipFile(path) as archive:
        assert archive.getinfo("OEBPS/c1.xhtml").file_size > 400_000

    assert all_paragraphs(read_epub(path)) == texts

    pages = [Page("c1.xhtml", body + f"<p>{'word ' * 10_000}</p>")]
    with pytest.raises(InvalidEbookError, match=r"^OEBPS/c1\.xhtml is too large to read safely$"):
        read_epub(build_epub(tmp_path / "more.epub", pages))


def test_a_book_of_too_many_pictures_inside_its_chapters_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pictures inside the chapters count toward the book's limit, so a picture book over it is
    refused. It has almost no text, so the message says it's the pictures."""
    monkeypatch.setattr(_markup, "MAX_DOCUMENT_BYTES", 50_000)
    monkeypatch.setattr(_markup, "MAX_BOOK_MARKUP_BYTES", 300_000)
    pages = []
    for n in range(6):
        picture = base64.b64encode(random.Random(n).randbytes(60_000)).decode("ascii")
        body = f"<p>{escape(ALICE_1)}</p>" + f'<img alt="" src="data:image/jpeg;base64,{picture}"/>'
        pages.append(Page(f"c{n}.xhtml", body))

    assert all_paragraphs(read_epub(build_epub(tmp_path / "one.epub", pages[:2]))) == [ALICE_1] * 2
    with pytest.raises(
        InvalidEbookError,
        match=r"^book\.epub has more pictures inside its pages than Tomecast can read safely$",
    ):
        read_epub(build_epub(tmp_path / "book.epub", pages))


def test_base64_in_text_counts_toward_the_limit_on_markup_in_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Base64 that's text is text the reader keeps, so it counts toward the book's limit: an
    EPUB of 34 files, each of 15 MB of "data:text/plain;base64,QUJD…" in paragraphs, took
    2.1 GB to read when it didn't. Each file here is under the limit on one file."""
    monkeypatch.setattr(_markup, "MAX_DOCUMENT_BYTES", 20_000)
    monkeypatch.setattr(_markup, "MAX_BOOK_MARKUP_BYTES", 60_000)
    text = "data:text/plain;base64," + "QUJD" * 3_000
    pages = [Page(f"part{n}.xhtml", f"<p>{text}</p>") for n in range(5)]

    assert all_paragraphs(read_epub(build_epub(tmp_path / "one.epub", pages[:1]))) == [text]
    with pytest.raises(
        InvalidEbookError, match=r"^book\.epub has more text than Tomecast can read safely$"
    ):
        read_epub(build_epub(tmp_path / "book.epub", pages))


def test_a_book_as_large_as_the_complete_works_of_shakespeare_is_read_completely(
    tmp_path: Path,
) -> None:
    """The limits leave real books far below them. Project Gutenberg's Complete Works of
    Shakespeare has 280 files, 40,000 paragraphs, 230,000 tags and 7 MB of markup; so does
    this book (of public-domain text), and every paragraph of it is read."""
    texts = [ALICE_1, ALICE_2, ALICE_3, ISHMAEL]
    pages: list[Page] = []
    expected: list[str] = []
    number = 0
    for file_number in range(1, 281):
        title = f"Part {file_number}"
        body = [f"<h2>{title}</h2>"]
        expected.append(title)
        for _ in range(145):
            number += 1
            text = texts[number % len(texts)]
            body.append(f'<p id="p{number}"><span>{number}.</span> <em>{escape(text)}</em></p>')
            expected.append(f"{number}. {text}")
        pages.append(Page(f"part{file_number}.xhtml", "\n".join(body)))
    path = build_epub(tmp_path / "shakespeare.epub", pages)

    book = read_epub(path)

    assert spoken_text(book) == expected
