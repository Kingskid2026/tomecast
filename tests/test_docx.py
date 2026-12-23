"""Tests for the DOCX reader. Every document is built on the fly by ``format_factory``."""

import io
import re
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pytest
from docx import Document
from docx.opc.constants import CONTENT_TYPE as CT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches
from epub_factory import DEFLATE64, break_checksum, damage_file, mark_compression
from format_factory import (
    ALICE_1,
    ALICE_2,
    ALICE_3,
    CHAPTERS,
    ISHMAEL,
    build_docx,
    expected_source_text,
    paragraphs_of,
    png,
    sentences_of,
    spoken_sentences,
    titles_of,
    zip_bomb,
)

from tomecast.book import MARKER_END, MARKER_START, Role
from tomecast.cleanup import CleanupOptions, clean
from tomecast.readers import InvalidEbookError, _markup, docx, read_docx


def _chapter_items() -> list[tuple[str, str]]:
    return [
        item
        for title, paragraphs in CHAPTERS
        for item in [("Heading 1", title), *(("Normal", text) for text in paragraphs)]
    ]


def test_heading_1_starts_chapters(tmp_path: Path) -> None:
    items = [("Normal", "Before any heading."), *_chapter_items()]
    book = read_docx(build_docx(tmp_path / "book.docx", items))

    assert titles_of(book) == ["", "Down the Rabbit-Hole", "The Pool of Tears"]
    assert paragraphs_of(book) == [
        ["Before any heading."],
        [ALICE_1, ALICE_2],
        [ALICE_3, ISHMAEL],
    ]


def test_heading_2_starts_chapters_only_when_there_is_no_heading_1(tmp_path: Path) -> None:
    without_h1 = [
        ("Heading 2", "One"),
        ("Normal", "First."),
        ("Heading 2", "Two"),
        ("Normal", "Second."),
    ]
    with_h1 = [("Heading 1", "Part"), ("Heading 2", "Section"), ("Normal", "Text.")]

    book = read_docx(build_docx(tmp_path / "a.docx", without_h1))
    assert titles_of(book) == ["One", "Two"]
    assert paragraphs_of(book) == [["First."], ["Second."]]

    book = read_docx(build_docx(tmp_path / "b.docx", with_h1))
    assert titles_of(book) == ["Part"]
    assert paragraphs_of(book) == [["Section", "Text."]]  # nothing is dropped


def test_a_title_paragraph_starts_a_chapter(tmp_path: Path) -> None:
    items = [("Title", "Alice"), ("Normal", "Once."), ("Heading 1", "One"), ("Normal", "Twice.")]

    book = read_docx(build_docx(tmp_path / "book.docx", items))

    assert titles_of(book) == ["Alice", "One"]
    assert paragraphs_of(book) == [["Once."], ["Twice."]]


def test_table_text_is_kept_and_headers_and_footers_are_skipped(tmp_path: Path) -> None:
    items = [
        ("Heading 1", "Data"),
        ("Normal", "Before the table."),
        ("table", "Name|Age/Alice|7"),
        ("Normal", "After the table."),
    ]
    path = build_docx(tmp_path / "book.docx", items, header="RUNNING HEAD", footer="PAGE FOOT")

    book = read_docx(path)

    assert paragraphs_of(book) == [
        ["Before the table.", "Name", "Age", "Alice", "7", "After the table."]
    ]
    assert "RUNNING HEAD" not in str(book) and "PAGE FOOT" not in str(book)


def _append_xml(paragraph: Any, xml: str) -> None:
    paragraph._p.append(parse_xml(xml))


def test_tracked_insertions_and_text_boxes_are_read_but_deleted_text_is_not(
    tmp_path: Path,
) -> None:
    path = build_docx(tmp_path / "book.docx", [("Normal", "Plain.")])
    document = Document(str(path))
    namespaces = (
        f"{nsdecls('w')} xmlns:v='urn:schemas-microsoft-com:vml' "
        "xmlns:mc='http://schemas.openxmlformats.org/markup-compatibility/2006'"
    )
    paragraph = document.add_paragraph()
    _append_xml(
        paragraph,
        f"<w:ins {nsdecls('w')} w:id='1' w:author='a' w:date='2020-01-01T00:00:00Z'>"
        "<w:r><w:t>Inserted text.</w:t></w:r></w:ins>",
    )
    _append_xml(
        paragraph,
        f"<w:del {nsdecls('w')} w:id='2' w:author='a' w:date='2020-01-01T00:00:00Z'>"
        "<w:r><w:delText>Deleted text.</w:delText></w:r></w:del>",
    )
    box = document.add_paragraph()
    _append_xml(
        box,
        f"<w:r {namespaces}><mc:AlternateContent>"
        "<mc:Choice Requires='wps'><w:txbxContent><w:p><w:r><w:t>Boxed words.</w:t></w:r></w:p>"
        "</w:txbxContent></mc:Choice>"
        "<mc:Fallback><w:pict><v:textbox><w:txbxContent><w:p><w:r><w:t>Boxed words.</w:t></w:r>"
        "</w:p></w:txbxContent></v:textbox></w:pict></mc:Fallback>"
        "</mc:AlternateContent></w:r>",
    )
    document.save(str(path))

    book = read_docx(path)

    assert paragraphs_of(book) == [["Plain.", "Inserted text.", "Boxed words."]]


def test_title_authors_and_language_come_from_the_core_properties(tmp_path: Path) -> None:
    path = build_docx(
        tmp_path / "file name.docx",
        [("Normal", "Text.")],
        title="Alice in Wonderland",
        author="Lewis Carroll; C. L. Dodgson",
    )

    book = read_docx(path)

    assert book.title == "Alice in Wonderland"
    assert book.authors == ("Lewis Carroll", "C. L. Dodgson")


def test_a_document_without_properties_is_titled_by_its_file_name(tmp_path: Path) -> None:
    document = Document()
    document.core_properties.author = ""
    document.core_properties.title = ""
    document.add_paragraph("Text.")
    document.save(str(tmp_path / "my story.docx"))

    book = read_docx(tmp_path / "my story.docx")

    assert book.title == "my story"
    assert book.authors == ()


def test_the_first_inline_picture_is_the_cover_if_it_looks_like_one(tmp_path: Path) -> None:
    image = png(30, 40)
    items = [("Heading 1", "One"), ("Normal", "Text.")]

    book = read_docx(build_docx(tmp_path / "a.docx", items, picture=(image, 3.0, 4.0)))

    assert book.cover is not None
    assert book.cover.media_type == "image/png"
    assert book.cover.data == image


def test_a_picture_that_does_not_look_like_a_cover_is_ignored(tmp_path: Path) -> None:
    items = [("Normal", "Text.")]
    banner = build_docx(tmp_path / "a.docx", items, picture=(png(40, 10), 6.0, 1.5))
    icon = build_docx(tmp_path / "b.docx", items, picture=(png(8, 8), 0.3, 0.3))
    none = build_docx(tmp_path / "c.docx", items)

    assert read_docx(banner).cover is None  # wider than tall
    assert read_docx(icon).cover is None  # smaller than an inch
    assert read_docx(none).cover is None


def test_a_picture_after_the_text_has_started_is_not_a_cover(tmp_path: Path) -> None:
    path = build_docx(tmp_path / "book.docx", [("Normal", ALICE_1)])
    document = Document(str(path))
    document.add_paragraph().add_run().add_picture(io.BytesIO(png(30, 40)), width=Inches(2))
    document.save(str(path))

    assert read_docx(path).cover is None


def test_every_sentence_of_the_source_is_in_the_book(tmp_path: Path) -> None:
    book = read_docx(build_docx(tmp_path / "book.docx", _chapter_items()))

    missing = set(sentences_of(expected_source_text())) - spoken_sentences(book)

    assert not missing


# --- Safety --------------------------------------------------------------------------------


def test_a_zip_bomb_is_refused_before_it_is_expanded(tmp_path: Path) -> None:
    path = zip_bomb(tmp_path / "bomb.docx", member="word/document.xml", size=70 * 1024 * 1024)
    assert path.stat().st_size < 1024 * 1024  # a small file that claims to be huge

    with pytest.raises(
        InvalidEbookError,
        match=r"^word/document\.xml is too large to read safely \(possible zip bomb\)$",
    ):
        read_docx(path)


def test_too_much_data_in_total_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docx, "MAX_TOTAL_BYTES", 100_000)
    path = build_docx(tmp_path / "book.docx", [("Normal", "Text.")])
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("customXml/big.xml", b"x" * 200_000)

    with pytest.raises(InvalidEbookError, match="too large"):
        read_docx(path)


@pytest.mark.parametrize("content", [b"not a zip", b""])
def test_a_file_that_is_not_a_zip_is_refused(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "broken.docx"
    path.write_bytes(content)

    with pytest.raises(InvalidEbookError, match="isn't a DOCX file"):
        read_docx(path)


def test_a_zip_that_is_not_a_docx_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("notes.txt", "hello")

    with pytest.raises(InvalidEbookError, match="isn't a DOCX file"):
        read_docx(path)


def test_a_document_with_no_text_is_refused(tmp_path: Path) -> None:
    path = build_docx(tmp_path / "empty.docx", [("Normal", "   ")])

    with pytest.raises(InvalidEbookError, match="no readable text"):
        read_docx(path)


# --- Chapters from heading levels ----------------------------------------------------------

_STORIES = (
    ("I. Down the Rabbit-Hole", ALICE_1),
    ("II. The Pool of Tears", ALICE_3),
    ("III. A Caucus-Race and a Long Tale", ALICE_2),
    ("IV. Loomings", ISHMAEL),
)


def test_heading_2_chapters_under_heading_1_front_matter_start_chapters(tmp_path: Path) -> None:
    items = [
        ("Title", "Stories"),
        ("Heading 1", "Preface"),
        ("Normal", "These stories first appeared in a magazine."),
        ("Heading 1", "Contents"),
        *(("Normal", title) for title, _ in _STORIES),
        *(item for title, text in _STORIES for item in [("Heading 2", title), ("Normal", text)]),
    ]

    book = read_docx(build_docx(tmp_path / "book.docx", items))

    assert titles_of(book) == ["Stories", "Preface", "Contents", *(t for t, _ in _STORIES)]
    assert paragraphs_of(book)[3:] == [[text] for _, text in _STORIES]
    assert not set(sentences_of([text for _, text in items])) - spoken_sentences(book)


def test_heading_2_chapters_under_a_heading_1_book_title_start_chapters(tmp_path: Path) -> None:
    items = [
        ("Heading 1", "Alice's Adventures in Wonderland"),
        ("Normal", "by Lewis Carroll"),
        *(
            item
            for title, text in _STORIES[:2]
            for item in [("Heading 2", title), ("Normal", text)]
        ),
    ]

    book = read_docx(build_docx(tmp_path / "book.docx", items))

    assert len(book.chapters) == 3
    assert titles_of(book)[1:] == [title for title, _ in _STORIES[:2]]
    assert not set(sentences_of([text for _, text in items])) - spoken_sentences(book)


def test_a_heading_2_before_the_heading_1_book_title_does_not_stop_its_chapters(
    tmp_path: Path,
) -> None:
    # As in a Project Gutenberg book saved as a DOCX: its header is a Heading 2 before the
    # book's Heading 1 title.
    header = [("Heading 2", "The Project Gutenberg eBook of Stories"), ("Normal", ALICE_1)]
    header.append(("Normal", ALICE_2))
    items = [
        *header,
        ("Heading 1", "Stories"),
        ("Heading 2", "Contents"),
        *(("Normal", title) for title, _ in _STORIES),
        *(item for title, text in _STORIES for item in [("Heading 2", title), ("Normal", text)]),
    ]

    book = read_docx(build_docx(tmp_path / "book.docx", items))

    assert titles_of(book) == [header[0][1], "Stories", "Contents", *(t for t, _ in _STORIES)]
    assert not set(sentences_of([text for _, text in items])) - spoken_sentences(book)


def test_a_few_heading_2_sections_inside_heading_1_chapters_stay_paragraphs(
    tmp_path: Path,
) -> None:
    items = [
        ("Heading 1", "Chapter 1"),
        ("Normal", ALICE_1),
        ("Heading 1", "Chapter 2"),
        ("Normal", ALICE_2),
        ("Heading 2", "A letter"),
        ("Normal", "Dear Alice."),
        ("Heading 2", "A reply"),
        ("Normal", "Dear Rabbit."),
        ("Heading 1", "Chapter 3"),
        ("Normal", ALICE_3),
    ]

    book = read_docx(build_docx(tmp_path / "book.docx", items))

    assert titles_of(book) == ["Chapter 1", "Chapter 2", "Chapter 3"]
    assert paragraphs_of(book)[1] == [ALICE_2, "A letter", "Dear Alice.", "A reply", "Dear Rabbit."]


@pytest.mark.parametrize("summary", [ALICE_1, ""], ids=["with-summaries", "without-summaries"])
def test_heading_2_sections_in_every_heading_1_chapter_stay_paragraphs(
    tmp_path: Path, summary: str
) -> None:
    # A report: each Heading 1 chapter has the same Heading 2 sections, maybe after a summary.
    chapters = ("Introduction", "Methods", "Results", "Discussion", "Conclusion")
    opening = [("Normal", summary)] if summary else []
    sections = [("Heading 2", "Background"), ("Normal", ALICE_2)]
    sections += [("Heading 2", "Details"), ("Normal", ALICE_3)]
    items = [item for title in chapters for item in [("Heading 1", title), *opening, *sections]]

    book = read_docx(build_docx(tmp_path / "report.docx", items))

    assert titles_of(book) == list(chapters)
    expected = [summary] if summary else []
    expected += ["Background", ALICE_2, "Details", ALICE_3]
    assert paragraphs_of(book) == [expected] * len(chapters)
    assert not set(sentences_of([text for _, text in items])) - spoken_sentences(book)


def test_named_heading_2_sections_in_named_heading_1_chapters_stay_paragraphs(
    tmp_path: Path,
) -> None:
    # A biography: each Heading 1 chapter has four Heading 2 sections, all named differently.
    chapters = ("The Early Years", "Into the City", "A Long Winter", "The War", "Afterwards")
    names = iter(
        (
            "Birth", "School", "Father", "Leaving", "Arrival", "Work", "Friends", "Trouble",
            "Snow", "Hunger", "Letters", "Spring", "Enlisting", "France", "Wounds", "Home",
            "Marriage", "Children", "Farm", "Loss",
        )
    )  # fmt: skip
    texts = (ALICE_1, ALICE_2, ALICE_3, ISHMAEL)
    expected = [[item for text in texts for item in (next(names), text)] for _ in chapters]
    items = [
        item
        for title, paragraphs in zip(chapters, expected, strict=True)
        for item in [
            ("Heading 1", title),
            *(("Heading 2" if i % 2 == 0 else "Normal", text) for i, text in enumerate(paragraphs)),
        ]
    ]

    book = read_docx(build_docx(tmp_path / "life.docx", items))

    assert titles_of(book) == list(chapters)
    assert paragraphs_of(book) == expected
    assert not clean(book).skipped
    assert not set(sentences_of([text for _, text in items])) - spoken_sentences(book)


def test_heading_2_chapters_in_heading_1_parts_start_chapters(tmp_path: Path) -> None:
    texts = [text for _, text in _STORIES]
    items = [
        item
        for part, first in (("Part One", 1), ("Part Two", 5))
        for item in [
            ("Heading 1", part),
            *(
                item
                for number, text in enumerate(texts, start=first)
                for item in [("Heading 2", f"Chapter {number}"), ("Normal", text)]
            ),
        ]
    ]

    book = read_docx(build_docx(tmp_path / "book.docx", items))

    chapters = [f"Chapter {number}" for number in range(1, 9)]
    assert titles_of(book) == ["Part One", *chapters[:4], "Part Two", *chapters[4:]]
    assert paragraphs_of(book) == ([[]] + [[text] for text in texts]) * 2
    assert not set(sentences_of([text for _, text in items])) - spoken_sentences(book)


# --- Body text in unusual places ------------------------------------------------------------

_MC = "xmlns:mc='http://schemas.openxmlformats.org/markup-compatibility/2006'"


def _add_to_body(document: Any, xml: str) -> None:
    """Add an element at the end of the body (before its section properties)."""
    document.element.body[-1].addprevious(parse_xml(xml))


def _import(document: Any, name: str, media_type: str, data: bytes) -> None:
    """Add a file imported whole into the document (w:altChunk), as converters write them."""
    part = Part(PackURI(f"/word/{name}"), media_type, data, document.part.package)
    rid = document.part.relate_to(part, RT.A_F_CHUNK)
    _add_to_body(document, f"<w:altChunk {nsdecls('w', 'r')} r:id='{rid}'/>")


def test_imported_html_and_plain_text_are_read(tmp_path: Path) -> None:
    document = Document()
    document.add_heading("Chapter 1", level=1)
    document.add_paragraph("Before.")
    html = f"<html><head><title>Not read</title></head><body><p>{ALICE_1}</p><p>{ALICE_2}</p>"
    _import(document, "chunk1.htm", "text/html", f"{html}</body></html>".encode())
    document.add_paragraph("Between.")
    wrap = ISHMAEL.index(" no money")  # a line wrapped inside a paragraph
    text = f"{ALICE_3}\n\n{ISHMAEL[:wrap]}\n{ISHMAEL[wrap + 1 :]}\n"
    _import(document, "chunk2.txt", "text/plain", text.encode())
    _import(document, "chunk3.txt", "text/plain", b"One line.\r\nAnother line.")
    document.add_paragraph("After.")
    path = tmp_path / "book.docx"
    document.save(str(path))

    book = read_docx(path)

    assert paragraphs_of(book) == [
        [
            "Before.",
            ALICE_1,
            ALICE_2,
            "Between.",
            ALICE_3,
            ISHMAEL,
            "One line.",
            "Another line.",
            "After.",
        ]
    ]


def test_headings_in_imported_html_start_chapters(tmp_path: Path) -> None:
    document = Document()
    chapters = "".join(f"<h1>{title}</h1><p>{text}</p>" for title, text in _STORIES)
    _import(document, "book.html", "text/html", f"<html><body>{chapters}</body></html>".encode())
    path = tmp_path / "book.docx"
    document.save(str(path))

    book = read_docx(path)

    assert titles_of(book) == [title for title, _ in _STORIES]
    assert paragraphs_of(book) == [[text] for _, text in _STORIES]


def test_an_imported_file_that_cannot_be_read_is_refused_not_dropped(tmp_path: Path) -> None:
    document = Document()
    document.add_paragraph("Before.")
    _import(document, "chunk.rtf", "application/rtf", rb"{\rtf1\ansi Imported words.}")
    path = tmp_path / "book.docx"
    document.save(str(path))

    with pytest.raises(InvalidEbookError, match=r"imported from another file \(application/rtf\)"):
        read_docx(path)


def test_paragraphs_in_body_level_alternate_content_are_read_once(tmp_path: Path) -> None:
    document = Document()
    document.add_paragraph("Before.")
    _add_to_body(
        document,
        f"<mc:AlternateContent {nsdecls('w')} {_MC}><mc:Choice Requires='w14'>"
        "<w:p><w:r><w:t>Chosen words.</w:t></w:r></w:p></mc:Choice>"
        "<mc:Fallback><w:p><w:r><w:t>Chosen words.</w:t></w:r></w:p></mc:Fallback>"
        "</mc:AlternateContent>",
    )
    _add_to_body(
        document,
        f"<mc:AlternateContent {nsdecls('w')} {_MC}><mc:Fallback>"
        "<w:p><w:r><w:t>Fallback words.</w:t></w:r></w:p></mc:Fallback></mc:AlternateContent>",
    )
    document.add_paragraph("After.")
    path = tmp_path / "book.docx"
    document.save(str(path))

    assert paragraphs_of(read_docx(path)) == [
        ["Before.", "Chosen words.", "Fallback words.", "After."]
    ]


# --- Runs ----------------------------------------------------------------------------------


def _paragraph_xml(runs: str) -> str:
    return f"<w:p {nsdecls('w')}>{runs}</w:p>"


def _read_runs(tmp_path: Path, *paragraphs: str) -> list[str]:
    document = Document()
    for runs in paragraphs:
        _add_to_body(document, _paragraph_xml(runs))
    path = tmp_path / "runs.docx"
    document.save(str(path))
    return [text for chapter in paragraphs_of(read_docx(path)) for text in chapter]


def test_symbols_are_read_as_their_characters(tmp_path: Path) -> None:
    def sym(font: str, char: str) -> str:
        return f"<w:r><w:sym w:font='{font}' w:char='{char}'/></w:r>"

    texts = _read_runs(
        tmp_path,
        f"<w:r><w:t>Before</w:t></w:r>{sym('Symbol', 'F0BE')}<w:r><w:t>after.</w:t></w:r>",
        f"<w:r><w:t xml:space='preserve'>The angle </w:t></w:r>{sym('Symbol', 'F061')}"
        "<w:r><w:t xml:space='preserve'> is small.</w:t></w:r>",
        f"<w:r><w:t>Tick</w:t></w:r>{sym('Wingdings', 'F0FC')}<w:r><w:t>box.</w:t></w:r>",
        f"<w:r><w:t>Plain</w:t></w:r>{sym('Arial', '2014')}<w:r><w:t>dash.</w:t></w:r>",
    )

    assert texts == ["Before—after.", "The angle α is small.", "Tick box.", "Plain—dash."]


def test_hidden_text_ruby_text_and_placeholders_are_not_read(tmp_path: Path) -> None:
    document = Document()
    _add_to_body(
        document,
        _paragraph_xml(
            "<w:r><w:t xml:space='preserve'>Visible words. </w:t></w:r>"
            "<w:r><w:rPr><w:vanish/></w:rPr><w:t>Hidden words.</w:t></w:r>"
            "<w:r><w:rPr><w:vanish w:val='0'/></w:rPr><w:t xml:space='preserve'> Shown.</w:t></w:r>"
        ),
    )
    _add_to_body(
        document,
        _paragraph_xml(
            "<w:r><w:ruby><w:rubyPr/><w:rt><w:r><w:t>kan</w:t></w:r></w:rt>"
            "<w:rubyBase><w:r><w:t>Kanji</w:t></w:r></w:rubyBase></w:ruby></w:r>"
            "<w:r><w:t xml:space='preserve'> is read once.</w:t></w:r>"
        ),
    )
    placeholder = "<w:sdtPr><w:showingPlcHdr/></w:sdtPr>"
    _add_to_body(
        document,
        f"<w:sdt {nsdecls('w')}>{placeholder}<w:sdtContent><w:p><w:r>"
        "<w:t>Click or tap here to enter text.</w:t></w:r></w:p></w:sdtContent></w:sdt>",
    )
    _add_to_body(
        document,
        _paragraph_xml(
            f"<w:r><w:t xml:space='preserve'>Name: </w:t></w:r><w:sdt>{placeholder}"
            "<w:sdtContent><w:r><w:t>Click here.</w:t></w:r></w:sdtContent></w:sdt>"
            "<w:sdt><w:sdtContent><w:r><w:t>Alice.</w:t></w:r></w:sdtContent></w:sdt>"
        ),
    )
    path = tmp_path / "runs.docx"
    document.save(str(path))

    assert paragraphs_of(read_docx(path)) == [
        ["Visible words. Shown.", "Kanji is read once.", "Name: Alice."]
    ]


# --- Footnotes and endnotes ----------------------------------------------------------------

_NOTE_TYPES = {
    "footnote": (
        RT.FOOTNOTES,
        "application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml",
    ),
    "endnote": (
        RT.ENDNOTES,
        "application/vnd.openxmlformats-officedocument.wordprocessingml.endnotes+xml",
    ),
}
FOOTNOTE = "The bank was steep and grassy."
SECOND_FOOTNOTE = "A rabbit with a waistcoat."
ENDNOTE = "First published in 1865."


def _reference(kind: str, note_id: int, *, custom: str = "") -> str:
    """A run that refers to a note, as Word writes it."""
    style = "FootnoteReference" if kind == "footnote" else "EndnoteReference"
    mark = " w:customMarkFollows='1'" if custom else ""
    text = f"<w:t>{custom}</w:t>" if custom else ""
    return (
        f"<w:r><w:rPr><w:rStyle w:val='{style}'/></w:rPr>"
        f"<w:{kind}Reference w:id='{note_id}'{mark}/>{text}</w:r>"
    )


def _add_notes(document: Any, kind: str, notes: dict[int, str], *, extra: str = "") -> None:
    """Add a footnotes or endnotes part as Word writes it: two separators, then the notes,
    each starting with its own number."""
    reltype, media_type = _NOTE_TYPES[kind]
    body = "".join(
        f"<w:{kind} w:id='{note_id}'><w:p><w:r><w:{kind}Ref/></w:r>"
        f"<w:r><w:t xml:space='preserve'> {text}</w:t></w:r></w:p></w:{kind}>"
        for note_id, text in notes.items()
    )
    xml = (
        f"<w:{kind}s {nsdecls('w')}>"
        f"<w:{kind} w:type='separator' w:id='-1'><w:p><w:r><w:separator/></w:r></w:p></w:{kind}>"
        f"<w:{kind} w:type='continuationSeparator' w:id='0'><w:p><w:r><w:continuationSeparator/>"
        f"</w:r></w:p></w:{kind}>{extra}{body}</w:{kind}s>"
    )
    part = Part(PackURI(f"/word/{kind}s.xml"), media_type, xml.encode(), document.part.package)
    document.part.relate_to(part, reltype)


def _book_with_notes(tmp_path: Path) -> Path:
    document = Document()
    document.add_heading("Down the Rabbit-Hole", level=1)
    _add_to_body(
        document,
        _paragraph_xml(
            "<w:r><w:t>Alice sat by her sister on the bank.</w:t></w:r>"
            + _reference("footnote", 1)
            + "<w:r><w:t xml:space='preserve'> A White Rabbit ran by.</w:t></w:r>"
            + _reference("footnote", 2)
        ),
    )
    _add_to_body(
        document,
        _paragraph_xml("<w:r><w:t>So she followed it.</w:t></w:r>" + _reference("endnote", 1)),
    )
    _add_notes(
        document,
        "footnote",
        {1: FOOTNOTE, 2: SECOND_FOOTNOTE},
        extra="<w:footnote w:type='continuationNotice' w:id='3'><w:p><w:r>"
        "<w:t>Continued on the next page.</w:t></w:r></w:p></w:footnote>",
    )
    _add_notes(document, "endnote", {1: ENDNOTE})
    path = tmp_path / "notes.docx"
    document.save(str(path))
    return path


_BODY = ["Alice sat by her sister on the bank. A White Rabbit ran by.", "So she followed it."]


def test_footnotes_and_endnotes_are_tagged_as_footnotes_after_their_paragraph(
    tmp_path: Path,
) -> None:
    book = read_docx(_book_with_notes(tmp_path))

    blocks = [(block.role, block.lines) for block in book.raw[0].blocks]
    assert [role for role, _ in blocks] == [
        Role.BODY,
        Role.FOOTNOTE,
        Role.FOOTNOTE,
        Role.BODY,
        Role.FOOTNOTE,
    ]
    assert blocks[0][1] == (
        f"Alice sat by her sister on the bank.{MARKER_START}1{MARKER_END}"
        f" A White Rabbit ran by.{MARKER_START}2{MARKER_END}",
    )
    assert blocks[1][1] == (f"{MARKER_START}1{MARKER_END} {FOOTNOTE}",)
    assert blocks[4][1] == (f"{MARKER_START}i{MARKER_END} {ENDNOTE}",)  # endnotes go i, ii…
    assert "Continued on the next page" not in str(book)


def test_footnotes_are_dropped_by_default_and_logged(tmp_path: Path) -> None:
    result = clean(read_docx(_book_with_notes(tmp_path)))

    assert paragraphs_of(result.book) == [_BODY]
    assert [(removal.rule, removal.text) for removal in result.removed] == [
        ("footnote-markers", "1"),
        ("footnote-markers", "2"),
        ("footnote-markers", "i"),
        ("footnotes", FOOTNOTE),
        ("footnotes", SECOND_FOOTNOTE),
        ("footnotes", ENDNOTE),
    ]


def test_footnotes_can_be_read_at_chapter_end_or_where_they_are(tmp_path: Path) -> None:
    book = read_docx(_book_with_notes(tmp_path))

    at_end = clean(book, CleanupOptions(footnotes="end")).book
    in_place = clean(book, CleanupOptions(footnotes="keep")).book

    assert paragraphs_of(at_end) == [[*_BODY, FOOTNOTE, SECOND_FOOTNOTE, ENDNOTE]]
    assert paragraphs_of(in_place) == [[_BODY[0], FOOTNOTE, SECOND_FOOTNOTE, _BODY[1], ENDNOTE]]
    every_sentence = sentences_of([*_BODY, FOOTNOTE, SECOND_FOOTNOTE, ENDNOTE])
    assert not set(every_sentence) - spoken_sentences(in_place)


def test_a_note_with_its_own_mark_is_read_without_the_mark(tmp_path: Path) -> None:
    document = Document()
    _add_to_body(
        document,
        _paragraph_xml(
            "<w:r><w:t>Alice</w:t></w:r>"
            + _reference("footnote", 1, custom="*")
            + "<w:r><w:t xml:space='preserve'> fell.</w:t></w:r>"
        ),
    )
    _add_notes(document, "footnote", {1: "Down a very deep well."})
    path = tmp_path / "book.docx"
    document.save(str(path))

    result = clean(read_docx(path), CleanupOptions(footnotes="end"))

    assert paragraphs_of(result.book) == [["Alice fell.", "Down a very deep well."]]
    assert [(r.rule, r.text) for r in result.removed] == [("footnote-markers", "*")]


# --- Metadata ------------------------------------------------------------------------------


def _rewrite(path: Path, changes: dict[str, bytes | None]) -> Path:
    """Copy a DOCX with some files replaced (or left out, for None), in place."""
    original = path.read_bytes()
    with (
        zipfile.ZipFile(io.BytesIO(original)) as source,
        zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as target,
    ):
        for info in source.infolist():
            data = changes.get(info.filename, source.read(info))
            if data is not None:
                target.writestr(info, data)
    return path


def test_a_document_without_core_properties_is_titled_by_its_file_name(tmp_path: Path) -> None:
    path = build_docx(tmp_path / "The Hunting of the Snark.docx", [("Normal", "Text.")])
    with zipfile.ZipFile(path) as archive:
        package_rels = archive.read("_rels/.rels").decode()
        content_types = archive.read("[Content_Types].xml").decode()
    _rewrite(
        path,
        {
            "docProps/core.xml": None,
            "_rels/.rels": re.sub(
                r"<Relationship [^>]*core-properties[^>]*/>", "", package_rels
            ).encode(),
            "[Content_Types].xml": re.sub(
                r"<Override [^>]*core\.xml[^>]*/>", "", content_types
            ).encode(),
        },
    )

    book = read_docx(path)

    assert book.title == "The Hunting of the Snark"  # not python-docx's "Word Document"
    assert book.authors == ()


# --- Unexpected XML ------------------------------------------------------------------------

_W_NAMESPACE = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


@pytest.mark.parametrize(
    ("member", "xml", "message"),
    [
        ("word/document.xml", f'<w:document xmlns:w="{_W_NAMESPACE}"/>', "no body"),
        ("word/styles.xml", f'<w:foo xmlns:w="{_W_NAMESPACE}"/>', "styles"),
        ("docProps/core.xml", "<notProperties/>", "isn't laid out"),
        ("word/document.xml", "<notADocument/>", "isn't laid out"),
        ("[Content_Types].xml", "<Types/>", "isn't laid out"),
        ("word/_rels/document.xml.rels", "<Relationships/>", "isn't laid out"),
    ],
)
def test_unexpected_xml_is_refused_with_a_clear_error(
    tmp_path: Path, member: str, xml: str, message: str
) -> None:
    path = build_docx(tmp_path / "odd.docx", [("Heading 1", "One"), ("Normal", "Text.")])
    _rewrite(path, {member: xml.encode()})

    with pytest.raises(InvalidEbookError, match=rf"odd\.docx isn't a DOCX file.*{message}"):
        read_docx(path)


def test_a_mistake_in_the_reader_is_not_blamed_on_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = build_docx(tmp_path / "book.docx", [("Heading 1", "One"), ("Normal", "Text.")])

    def mistake(element: Any) -> Any:
        raise AttributeError("a mistake in Tomecast's own code")

    monkeypatch.setattr(docx, "_text_elements", mistake)

    with pytest.raises(AttributeError, match="own code"):
        read_docx(path)


def test_a_notes_part_that_is_not_xml_is_refused(tmp_path: Path) -> None:
    path = _book_with_notes(tmp_path)
    _rewrite(path, {"word/footnotes.xml": b"<w:footnotes"})

    with pytest.raises(InvalidEbookError, match="isn't well-formed XML"):
        read_docx(path)


# --- Damaged files and XML entities --------------------------------------------------------


def _rewrite_part(path: Path, name: str, change: Callable[[bytes], bytes]) -> Path:
    """Rewrite one part of a DOCX."""
    with zipfile.ZipFile(path) as original:
        contents = [(info, original.read(info)) for info in original.infolist()]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as rewritten:
        for info, data in contents:
            rewritten.writestr(info, change(data) if info.filename == name else data)
    return path


def _with_body(path: Path, body: str) -> Path:
    """Replace the paragraphs of a DOCX's document with ``body`` (WordprocessingML)."""

    def replace(xml: bytes) -> bytes:
        start = xml.index(b"<w:body>") + len(b"<w:body>")
        return xml[:start] + body.encode("utf-8") + xml[xml.index(b"<w:sectPr", start) :]

    return _rewrite_part(path, "word/document.xml", replace)


def _paragraph(text: str, style: str = "") -> str:
    properties = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{properties}<w:r><w:t>{escape(text)}</w:t></w:r></w:p>"


@pytest.mark.parametrize(
    "doctype",
    [
        '<!DOCTYPE w:document [<!ENTITY hero "the brave knight Sir Galahad">]>',
        '<!DOCTYPE w:document [<!ENTITY hero SYSTEM "file:///etc/hostname">]>',
        '<!DOCTYPE w:document SYSTEM "entities.dtd">',
    ],
    ids=["text-entity", "file-entity", "outside-dtd"],
)
def test_a_document_that_defines_xml_entities_is_refused(tmp_path: Path, doctype: str) -> None:
    """python-docx doesn't expand entities, so the text of each reference would be lost:
    "Alpha &hero; rode out at dawn." was read as "Alpha". Word never writes one, so a book that
    uses one is refused, whether its DOCTYPE defines it or leaves it to another file."""
    path = build_docx(tmp_path / "book.docx", [("Normal", "PLACEHOLDER")])
    _rewrite_part(
        path,
        "word/document.xml",
        lambda xml: (
            xml.replace(b"<w:document", f"{doctype}\n<w:document".encode(), 1)
            .replace(b"PLACEHOLDER", b"Alpha &hero; rode out at dawn.")
            # A standalone document can't use an entity another file defines: libxml2 refuses
            # it, and so does python-docx.
            .replace(b" standalone='yes'", b"", 1)
        ),
    )

    with pytest.raises(
        InvalidEbookError,
        match=r"^book\.docx uses XML entities in word/document\.xml, which Tomecast doesn't "
        "read$",
    ):
        read_docx(path)


def _use_an_entity_in_styles(xml: bytes) -> bytes:
    """Styles whose DOCTYPE defines an entity that a style's description uses."""
    xml = xml.replace(b"<w:styles", b'<!DOCTYPE w:styles [<!ENTITY x "y">]>\n<w:styles', 1)
    return xml.replace(b"</w:styles>", b"<w:latentStyles>&x;</w:latentStyles></w:styles>", 1)


def test_entities_in_any_part_python_docx_parses_are_refused(tmp_path: Path) -> None:
    path = build_docx(tmp_path / "book.docx", [("Normal", "Text.")])
    _rewrite_part(path, "word/styles.xml", _use_an_entity_in_styles)

    with pytest.raises(InvalidEbookError, match=r"uses XML entities in word/styles\.xml"):
        read_docx(path)


def test_entities_in_relationships_are_refused(tmp_path: Path) -> None:
    """python-docx parses the relationships as XML whatever their type says. libxml2 leaves an
    entity that another file defines out of an attribute, so "styl&x;es.xml" would be read as
    "styles.xml" without a word."""
    path = build_docx(tmp_path / "book.docx", [("Normal", "Text.")])
    _rewrite_part(
        path,
        "word/_rels/document.xml.rels",
        lambda xml: (
            xml.replace(
                b"<Relationships", b'<!DOCTYPE Relationships SYSTEM "rels.dtd">\n<Relationships', 1
            )
            .replace(b'Target="styles.xml"', b'Target="styl&x;es.xml"', 1)
            .replace(b" standalone='yes'", b"", 1)
        ),
    )

    with pytest.raises(
        InvalidEbookError, match=r"uses XML entities in word/_rels/document\.xml\.rels"
    ):
        read_docx(path)


def _all_text(book: Any) -> list[str]:
    """Every line of a book as found, notes included, in order."""
    return [line for chapter in book.raw for block in chapter.blocks for line in block.lines]


_UNUSED_DOCTYPES = [
    pytest.param("<!DOCTYPE {root}>", id="plain"),
    pytest.param('<!DOCTYPE {root} [<!ENTITY hero "the hero">]>', id="unused-entity"),
    pytest.param('<!DOCTYPE {root} SYSTEM "outside.dtd">', id="outside-dtd"),
    pytest.param(
        '<!DOCTYPE {root} PUBLIC "-//Tomecast//DTD Test//EN" "test.dtd" '
        "[ <!ENTITY hero SYSTEM 'hero.txt'> <!-- Who rides out. --> <?tool keep?> ]>",
        id="unused-file-entity-and-comments",
    ),
]


@pytest.mark.parametrize("doctype", _UNUSED_DOCTYPES)
@pytest.mark.parametrize(
    ("part", "root"),
    [("word/document.xml", "w:document"), ("word/styles.xml", "w:styles")],
    ids=["document", "styles"],
)
def test_a_doctype_that_no_text_uses_doesnt_refuse_the_book(
    tmp_path: Path, doctype: str, part: str, root: str
) -> None:
    """A DOCTYPE that only defines entities, or names an outside DTD, changes nothing, so a
    book whose parts have one, but use no entity, is read in full. (They were refused as
    "defines XML entities", though nothing did.)"""
    path = tmp_path / "book.docx"
    document = Document()
    document.add_heading("Chapter 1", level=1)
    document.add_paragraph("The river ran fast and cold under the bridge.")
    document.save(str(path))
    _rewrite_part(
        path,
        part,
        lambda xml: xml.replace(
            f"<{root}".encode(), f"{doctype.format(root=root)}\n<{root}".encode(), 1
        ),
    )

    book = read_docx(path)

    assert titles_of(book) == ["Chapter 1"]
    assert paragraphs_of(book) == [["The river ran fast and cold under the bridge."]]


@pytest.mark.parametrize("doctype", _UNUSED_DOCTYPES)
def test_notes_with_a_doctype_that_no_text_uses_are_read_in_full(
    tmp_path: Path, doctype: str
) -> None:
    """The reader checks the notes it parses itself the same way: a DOCTYPE that only defines
    entities doesn't refuse the book, and every note is read."""
    path = _book_with_notes(tmp_path)
    expected = _all_text(read_docx(path))
    _rewrite_part(
        path,
        "word/footnotes.xml",
        lambda xml: xml.replace(
            b"<w:footnotes", f"{doctype.format(root='w:footnotes')}\n<w:footnotes".encode(), 1
        ),
    )

    book = read_docx(path)

    assert _all_text(book) == expected
    assert any(FOOTNOTE in line for line in expected)
    assert any(ENDNOTE in line for line in expected)


def test_an_entity_a_doctype_defines_is_expanded_in_an_attribute(tmp_path: Path) -> None:
    """libxml2 expands an entity the DOCTYPE defines in an attribute, so it loses nothing
    there, and the book is read: the style that makes the heading comes through the entity."""
    path = build_docx(tmp_path / "book.docx", [("Heading 1", "Chapter 1"), ("Normal", "Text.")])
    _rewrite_part(
        path,
        "word/document.xml",
        lambda xml: xml.replace(
            b"<w:document", b'<!DOCTYPE w:document [<!ENTITY h "Heading1">]>\n<w:document', 1
        ).replace(b'w:val="Heading1"', b'w:val="&h;"', 1),
    )

    book = read_docx(path)

    assert titles_of(book) == ["Chapter 1"]
    assert paragraphs_of(book) == [["Text."]]


def _with_doctype(root: str, subset: str) -> Callable[[bytes], bytes]:
    """Put a DOCTYPE with an internal subset before a part's root element."""
    return lambda xml: xml.replace(
        f"<{root}".encode(), f"<!DOCTYPE {root} [{subset}]>\n<{root}".encode(), 1
    )


_NOT_READ = "that could change its text, which Tomecast doesn't read$"


@pytest.mark.parametrize(
    ("part", "kind", "note_type"),
    [
        ("word/footnotes.xml", "footnote", "separator"),
        ("word/footnotes.xml", "footnote", "continuationNotice"),
        ("word/endnotes.xml", "endnote", "separator"),
    ],
)
def test_a_doctype_that_gives_every_note_a_type_is_refused(
    tmp_path: Path, part: str, kind: str, note_type: str
) -> None:
    """libxml2 gives an attribute the default its DOCTYPE declares, though it loads no DTD, so
    every note without a w:type was taken for a separator line, which isn't read: the notes
    were lost without a word, while the text kept their markers."""
    path = _book_with_notes(tmp_path)
    _rewrite_part(
        path,
        part,
        _with_doctype(f"w:{kind}s", f'<!ATTLIST w:{kind} w:type CDATA "{note_type}">'),
    )

    with pytest.raises(
        InvalidEbookError, match=rf"^notes\.docx has a DOCTYPE in {re.escape(part)} {_NOT_READ}"
    ):
        read_docx(path)


@pytest.mark.parametrize(
    ("part", "root", "subset"),
    [
        # The text after each note reference was taken for the note's own mark, and dropped.
        pytest.param(
            "word/document.xml",
            "w:document",
            '<!ATTLIST w:footnoteReference w:customMarkFollows CDATA "1">',
            id="default-in-the-document",
        ),
        # Every note was put in another namespace, where its w:id isn't, so none was found.
        pytest.param(
            "word/footnotes.xml",
            "w:footnotes",
            '<!ATTLIST w:footnote xmlns:w CDATA "urn:elsewhere">',
            id="namespace",
        ),
        pytest.param(
            "word/footnotes.xml",
            "w:footnotes",
            "<!ENTITY % separator \"<!ATTLIST w:footnote w:type CDATA 'separator'>\"> %separator;",
            id="parameter-entity",
        ),
        # libxml2 still applies the declarations after one it can't read.
        pytest.param(
            "word/footnotes.xml",
            "w:footnotes",
            '%outside; <!ATTLIST w:footnote w:type CDATA "separator">',
            id="after-an-outside-parameter-entity",
        ),
        pytest.param(
            "word/_rels/document.xml.rels",
            "Relationships",
            '<!ATTLIST Relationship TargetMode CDATA "External">',
            id="relationships",
        ),
        pytest.param(
            "[Content_Types].xml",
            "Types",
            '<!ATTLIST Override ContentType CDATA "image/png">',
            id="content-types",
        ),
        # Harmless, but only what is known to be harmless is read.
        pytest.param(
            "word/styles.xml", "w:styles", '<!NOTATION gif SYSTEM "image/gif">', id="notation"
        ),
        pytest.param(
            "word/footnotes.xml",
            "w:footnotes",
            '<!ENTITY hero "the %hero;">',
            id="parameter-entity-in-an-entity",
        ),
    ],
)
def test_a_doctype_that_does_more_than_define_entities_is_refused(
    tmp_path: Path, part: str, root: str, subset: str
) -> None:
    """A DOCTYPE may do more than define entities, and libxml2 applies it all as python-docx
    and the reader parse a part, so anything else in one refuses the book."""
    path = _book_with_notes(tmp_path)
    _rewrite_part(path, part, _with_doctype(root, subset))

    with pytest.raises(
        InvalidEbookError, match=rf"^notes\.docx has a DOCTYPE in {re.escape(part)} {_NOT_READ}"
    ):
        read_docx(path)


def test_a_doctype_that_makes_the_space_between_words_layout_is_refused(tmp_path: Path) -> None:
    """python-docx drops the whitespace between elements as layout, and a DOCTYPE that says
    w:t holds only elements makes a space run that: "Alpha rode out at dawn." was read as
    "Alpharode out at dawn." """
    path = build_docx(tmp_path / "book.docx", [("Normal", "Text.")])
    _with_body(
        path,
        "<w:p><w:r><w:t>Alpha</w:t></w:r><w:r><w:t> </w:t></w:r>"
        "<w:r><w:t>rode out at dawn.</w:t></w:r></w:p>",
    )
    assert paragraphs_of(read_docx(path)) == [["Alpha rode out at dawn."]]
    _rewrite_part(path, "word/document.xml", _with_doctype("w:document", "<!ELEMENT w:t (w:x)*>"))

    with pytest.raises(InvalidEbookError, match=r"^book\.docx has a DOCTYPE in word/document"):
        read_docx(path)


@pytest.mark.parametrize(
    ("subset", "read"),
    [("<!ENTITY hero 'the hero'>", True), ('<!ATTLIST w:p w:rsidR CDATA "00A1">', False)],
    ids=["entity", "attribute-list"],
)
def test_a_doctype_after_a_byte_order_mark_is_checked_like_any_other(
    tmp_path: Path, subset: str, *, read: bool
) -> None:
    """A byte-order mark before the XML declaration neither hides a DOCTYPE from the check nor
    makes one that only defines entities refused."""
    path = build_docx(tmp_path / "book.docx", [("Normal", "The river ran fast.")])
    change = _with_doctype("w:document", subset)
    _rewrite_part(path, "word/document.xml", lambda xml: b"\xef\xbb\xbf" + change(xml))

    if read:
        assert paragraphs_of(read_docx(path)) == [["The river ran fast."]]
    else:
        with pytest.raises(InvalidEbookError, match=_NOT_READ):
            read_docx(path)


def test_a_doctype_in_a_part_that_isnt_utf8_is_refused(tmp_path: Path) -> None:
    """Word writes every part in UTF-8. In another encoding, the bytes of a DOCTYPE may not be
    the characters they look like, so it can't be checked, and is refused. Without one, the
    part is read as before."""
    path = build_docx(tmp_path / "book.docx", [("Normal", "The river ran fast.")])

    def utf16(xml: bytes) -> bytes:
        text = xml.decode("utf-8").replace("encoding='UTF-8'", "encoding='UTF-16'", 1)
        return text.encode("utf-16")

    _rewrite_part(path, "word/document.xml", utf16)
    assert paragraphs_of(read_docx(path)) == [["The river ran fast."]]
    _rewrite_part(
        path,
        "word/document.xml",
        lambda xml: utf16(_with_doctype("w:document", "")(xml.decode("utf-16").encode("utf-8"))),
    )

    with pytest.raises(InvalidEbookError, match=_NOT_READ):
        read_docx(path)


@pytest.mark.parametrize(
    ("text", "items"),
    [
        ("<?xml version='1.0'?>\n<!DOCTYPE a>\n<a/>", []),
        ('<!DOCTYPE a SYSTEM "x[y>z.dtd"><a/>', []),
        ('<!DOCTYPE a [ <!ENTITY e "]>"> ]><a/>', ['<!ENTITY e "]>">']),
        (
            '<!-- <!DOCTYPE x> --><?pi <!DOCTYPE y>?><!DOCTYPE a [<!ATTLIST b c CDATA "d">]><a/>',
            ['<!ATTLIST b c CDATA "d">'],
        ),
        (
            '<!DOCTYPE a [<!-- <!ATTLIST b c CDATA "d"> --> %p; <?pi?>]><a/>',
            ['<!-- <!ATTLIST b c CDATA "d"> -->', "%p;", "<?pi?>"],
        ),
        ("<a/>", None),  # no DOCTYPE
        ('<!DOCTYPE a [<!ENTITY e "x">', None),  # not ended
        ('<!DOCTYPE a SYSTEM "x.dtd', None),  # a quoted string not ended
        ('<!DOCTYPE a [<!ENTITY e "x"> junk ]><a/>', None),  # not a declaration
        ('<!DOCTYPE a [<!--x> <!ENTITY e "x">]><a/>', None),  # a comment not ended
    ],
)
def test_the_doctype_subset_is_read_as_xml_reads_it(text: str, items: list[str] | None) -> None:
    """Quoted strings, comments and processing instructions end where XML ends them, so no
    item can hide another, and a DOCTYPE that can't be read isn't taken for an empty one."""
    assert _markup.doctype_subset(text) == items


def test_a_doctype_full_of_comments_that_never_end_is_refused_quickly(tmp_path: Path) -> None:
    """Each "<!--x>" was read as a declaration once it was found to be a comment that never
    ends, after looking for its end to the end of the part, so 100,000 of them (600 KB) took
    minutes, and the time grew with the square of their number."""
    path = build_docx(tmp_path / "book.docx", [("Normal", "The river ran fast.")])
    _rewrite_part(path, "word/document.xml", _with_doctype("w:document", "<!--x>" * 100_000))
    started = time.monotonic()

    with pytest.raises(InvalidEbookError, match=_NOT_READ):
        read_docx(path)
    assert time.monotonic() - started < 5


# A processing instruction in a DOCTYPE holding "]>", long enough to end past libxml2's first
# 4 KB: its push parser fails there, though a parse of the whole part, as python-docx does it,
# doesn't.
_LONG_INSTRUCTION = f"<?note {'x' * 5000}]>{'x' * 5000}?>"


def test_a_doctype_the_quick_look_cant_parse_is_still_checked(tmp_path: Path) -> None:
    """A part was checked for a DOCTYPE by parsing only its start, a little at a time, and that
    parser failed on this one, so the part wasn't checked: "Alpha &hero; rode out at dawn." was
    read as "Alpha"."""
    path = build_docx(tmp_path / "book.docx", [("Normal", "PLACEHOLDER")])
    _rewrite_part(
        path,
        "word/document.xml",
        lambda xml: _with_doctype("w:document", f'{_LONG_INSTRUCTION}<!ENTITY hero "the hero">')(
            xml
        ).replace(b"PLACEHOLDER", b"Alpha &hero; rode out at dawn."),
    )

    with pytest.raises(InvalidEbookError, match=r"^book\.docx uses XML entities in word/document"):
        read_docx(path)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_a_doctype_is_found_where_the_quick_look_fails(encoding: str) -> None:
    """In UTF-8 the DOCTYPE is found by reading what comes before it. In another encoding,
    libxml2 looks, and parses the whole part when its quick look fails."""
    declaration = f'<?xml version="1.0" encoding="{encoding.upper()}"?>'
    doctype = f"<!DOCTYPE w:document [{_LONG_INSTRUCTION}]>"
    root = f'<w:document xmlns:w="{_W_NAMESPACE}"/>'

    assert docx._declares_doctype(f"{declaration}{doctype}{root}".encode(encoding))
    assert not docx._declares_doctype(f"{declaration}{root}".encode(encoding))


def _notes_under_an_html_root(note: bytes) -> Callable[[bytes], bytes]:
    """Footnotes whose root is <html>, defining "&hero;": the reader keeps any child named
    footnote, whatever the root."""

    def change(xml: bytes) -> bytes:
        start = xml.index(b"<w:footnotes")
        tag_end = xml.index(b">", start) + 1
        attributes = xml[start + len(b"<w:footnotes") : tag_end - 1]
        inner = xml[tag_end : xml.index(b"</w:footnotes>")]
        return (
            b'<?xml version="1.0"?>\n<!DOCTYPE html [<!ENTITY hero "the hero">]>\n<html'
            + attributes
            + b">"
            + inner.replace(FOOTNOTE.encode(), note)
            + b"</html>"
        )

    return change


def test_entities_in_notes_with_an_html_root_are_refused(tmp_path: Path) -> None:
    """Notes are parsed as XML whatever their root, so an <html> root doesn't excuse them: the
    first note was read as just "Alpha", losing "the hero rode out at dawn." without a word."""
    path = _book_with_notes(tmp_path)
    _rewrite_part(
        path, "word/footnotes.xml", _notes_under_an_html_root(b"Alpha &hero; rode out at dawn.")
    )

    with pytest.raises(
        InvalidEbookError,
        match=r"^notes\.docx uses XML entities in word/footnotes\.xml, which Tomecast",
    ):
        read_docx(path)


def test_notes_with_an_html_root_that_use_no_entity_are_read(tmp_path: Path) -> None:
    path = _book_with_notes(tmp_path)
    expected = _all_text(read_docx(path))
    _rewrite_part(path, "word/footnotes.xml", _notes_under_an_html_root(FOOTNOTE.encode()))

    assert _all_text(read_docx(path)) == expected


def test_the_parts_python_docx_parses_are_known() -> None:
    """The DOCTYPE check goes by the types python-docx parses as XML, so the book's text and
    the styles that make its chapters must be among them."""
    for content_type in (CT.WML_DOCUMENT_MAIN, CT.WML_STYLES, CT.OPC_CORE_PROPERTIES):
        assert content_type.lower() in docx._PARSED_TYPES


def _book_with_a_part(path: Path, name: str, media_type: str, reltype: str, data: bytes) -> Path:
    """A short book with a part python-docx keeps as bytes, related to its document."""
    document = Document()
    document.add_heading("Chapter 1", level=1)
    document.add_paragraph("The river ran fast and cold under the bridge.")
    part = Part(PackURI(f"/{name}"), media_type, data, document.part.package)
    document.part.relate_to(part, reltype)
    document.save(str(path))
    return path


_DOCTYPE_PROPERTIES = (
    b'<?xml version="1.0"?>\n<!DOCTYPE props SYSTEM "props.dtd">\n<props><p name="x">1</p></props>'
)


@pytest.mark.parametrize(
    ("name", "media_type", "reltype"),
    [
        ("customXml/item9.xml", "application/xml", RT.CUSTOM_XML),
        (
            "word/charts/chart1.xml",
            "application/vnd.openxmlformats-officedocument.drawingml.chart+xml",
            RT.CHART,
        ),
        ("word/data/extra.xml", "application/octet-stream", RT.PACKAGE),
    ],
    ids=["custom-xml", "chart", "untyped"],
)
def test_a_doctype_in_a_part_python_docx_keeps_as_bytes_is_not_refused(
    tmp_path: Path, name: str, media_type: str, reltype: str
) -> None:
    """python-docx parses only the parts it knows as XML, and keeps the others (custom XML,
    charts, anything typed as bytes) as bytes, unparsed. An entity in one can't lose text, so
    a DOCTYPE there doesn't refuse a book that reads in full."""
    path = _book_with_a_part(tmp_path / "book.docx", name, media_type, reltype, _DOCTYPE_PROPERTIES)

    book = read_docx(path)

    assert titles_of(book) == ["Chapter 1"]
    assert paragraphs_of(book) == [["The river ran fast and cold under the bridge."]]


def test_an_orphan_part_with_a_doctype_is_not_refused(tmp_path: Path) -> None:
    """A part nothing relates to isn't parsed at all."""
    path = build_docx(tmp_path / "book.docx", [("Normal", "Text.")])
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("customXml/item9.xml", _DOCTYPE_PROPERTIES)

    assert paragraphs_of(read_docx(path)) == [["Text."]]


@pytest.mark.parametrize(
    "html",
    [
        b"<!DOCTYPE html>\n<body><p>Alpha rode out at dawn.</p></body>",
        b"<!DOCTYPE html>\n<p>Alpha rode out at dawn.</p>",
        b'<!DOCTYPE html><meta charset="utf-8"><p>Alpha rode out at dawn.</p>',
        b'<!DOCTYPE html [<!ENTITY hero "out">]><body><p>Alpha rode &hero; at dawn.</p></body>',
    ],
    ids=["body", "paragraph", "meta", "entity"],
)
def test_imported_html_with_a_doctype_is_read(tmp_path: Path, html: bytes) -> None:
    """Imported HTML isn't parsed as Word XML, and the markup reader expands its entities
    itself, so its DOCTYPE isn't refused, though HTML5 leaves out the <html> tag."""
    document = Document()
    document.add_paragraph("Before.")
    _import(document, "chunk1.htm", "text/html", html)
    document.add_paragraph("After.")
    path = tmp_path / "book.docx"
    document.save(str(path))

    assert paragraphs_of(read_docx(path)) == [["Before.", "Alpha rode out at dawn.", "After."]]


@pytest.mark.parametrize("media_type", ["application/octet-stream", "application/x-unknown"])
def test_imported_html_named_as_html_with_a_doctype_is_read(
    tmp_path: Path, media_type: str
) -> None:
    """An imported file named .htm is read as HTML whatever its type. python-docx keeps a part
    of a type it doesn't know as bytes, so its DOCTYPE isn't refused."""
    document = Document()
    document.add_paragraph("Before.")
    _import(
        document,
        "chunk1.htm",
        media_type,
        b"<!DOCTYPE html>\n<body><p>Alpha rode out at dawn.</p></body>",
    )
    document.add_paragraph("After.")
    path = tmp_path / "alt-octet.docx"
    document.save(str(path))

    assert paragraphs_of(read_docx(path)) == [["Before.", "Alpha rode out at dawn.", "After."]]


def test_imported_plain_text_in_an_old_encoding(tmp_path: Path) -> None:
    """Windows-1252 is read. Text in an encoding that can't be told is refused, not read as junk."""
    document = Document()
    document.add_paragraph("Before.")
    _import(document, "chunk1.txt", "text/plain", "“Café,” she said.".encode("cp1252"))
    path = tmp_path / "book.docx"
    document.save(str(path))
    assert paragraphs_of(read_docx(path)) == [["Before.", "“Café,” she said."]]

    russian = "Все счастливые семьи похожи друг на друга."
    _import(document, "chunk2.txt", "text/plain", russian.encode("cp1251"))
    document.save(str(path))
    with pytest.raises(InvalidEbookError, match=r"book\.docx has text imported .* encoding"):
        read_docx(path)


def test_imported_plain_text_that_starts_with_a_doctype_is_read(tmp_path: Path) -> None:
    """Imported plain text is read as text, never parsed as XML: a listing in a programming
    book may start with an XML prolog and a DOCTYPE."""
    listing = '<?xml version="1.0"?>\n<!DOCTYPE note [<!ENTITY who "Alice">]>\n<note>&who;</note>'
    document = Document()
    document.add_paragraph("Before.")
    _import(document, "listing.txt", "text/plain", listing.encode())
    document.add_paragraph("After.")
    path = tmp_path / "book.docx"
    document.save(str(path))

    assert paragraphs_of(read_docx(path)) == [["Before.", *listing.split("\n"), "After."]]


def test_entities_in_notes_whose_type_says_they_are_imported_html_are_refused(
    tmp_path: Path,
) -> None:
    """python-docx doesn't parse a part typed as HTML, so it isn't checked as the file is
    opened. But the reader parses the notes as Word XML whatever their part's type says, so
    notes typed as HTML are checked when they're read."""
    path = _book_with_notes(tmp_path)
    _rewrite_part(
        path,
        "[Content_Types].xml",
        lambda xml: re.sub(
            rb'(PartName="/word/footnotes.xml" ContentType=")[^"]*"', rb'\1text/html"', xml
        ),
    )
    _rewrite_part(
        path,
        "word/footnotes.xml",
        lambda xml: (
            b'<!DOCTYPE w:footnotes [<!ENTITY hero "Sir Galahad">]>'
            + xml[xml.index(b"<w:footnotes") :].replace(
                FOOTNOTE.encode(), b"The &hero; rode out at dawn."
            )
        ),
    )

    with pytest.raises(
        InvalidEbookError,
        match=r"^notes\.docx uses XML entities in word/footnotes\.xml, which Tomecast",
    ):
        read_docx(path)


def test_a_part_typed_as_html_that_python_docx_parses_is_still_checked(tmp_path: Path) -> None:
    """A part is checked if any type it's given is one python-docx parses. It takes the last of
    two, so styles typed as HTML and then as Word's styles are parsed as XML, and are checked."""
    path = build_docx(tmp_path / "book.docx", [("Normal", "Text.")])
    _rewrite_part(
        path,
        "[Content_Types].xml",
        lambda xml: xml.replace(
            b"<Override ",
            b'<Override PartName="/word/styles.xml" ContentType="text/html"/><Override ',
            1,
        ),
    )
    _rewrite_part(path, "word/styles.xml", _use_an_entity_in_styles)

    with pytest.raises(InvalidEbookError, match=r"uses XML entities in word/styles\.xml"):
        read_docx(path)


def test_a_picture_with_a_doctype_is_not_refused(tmp_path: Path) -> None:
    """An SVG picture often has a DOCTYPE. It's a picture, not text, so it isn't checked."""
    path = build_docx(tmp_path / "book.docx", [("Normal", "Text.")])
    _rewrite_part(
        path,
        "[Content_Types].xml",
        lambda xml: xml.replace(
            b"<Default ", b'<Default Extension="svg" ContentType="image/svg+xml"/><Default ', 1
        ),
    )
    svg = (
        b'<?xml version="1.0"?><!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" '
        b'"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd"><svg/>'
    )
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("word/media/logo.svg", svg)

    assert paragraphs_of(read_docx(path)) == [["Text."]]


@pytest.mark.parametrize("damage", [break_checksum, damage_file])
def test_a_damaged_picture_doesnt_stop_the_text(
    tmp_path: Path, damage: Callable[[Path, str], Path]
) -> None:
    """python-docx loads every part, so a damaged picture made the whole file "not a zip file".
    The text is read without it, and a damaged cover is no cover."""
    path = build_docx(tmp_path / "book.docx", _chapter_items(), picture=(png(600, 900), 4, 6))
    assert read_docx(path).cover is not None
    with zipfile.ZipFile(path) as archive:
        picture = next(name for name in archive.namelist() if name.startswith("word/media/"))

    book = read_docx(damage(path, picture))

    assert titles_of(book) == [title for title, _ in CHAPTERS]
    assert paragraphs_of(book) == [list(paragraphs) for _, paragraphs in CHAPTERS]
    assert book.cover is None


def test_a_picture_compressed_in_a_way_zipfile_cant_read_doesnt_stop_the_text(
    tmp_path: Path,
) -> None:
    """A picture compressed with Deflate64 can't be read, so it's left out like a damaged one.
    The copy made without it is written so zipfile can write it: it can't write Deflate64
    either, so copying the picture's compression raised NotImplementedError."""
    path = build_docx(tmp_path / "book.docx", _chapter_items(), picture=(png(600, 900), 4, 6))
    with zipfile.ZipFile(path) as archive:
        picture = next(name for name in archive.namelist() if name.startswith("word/media/"))

    book = read_docx(mark_compression(path, picture, DEFLATE64))

    assert paragraphs_of(book) == [list(paragraphs) for _, paragraphs in CHAPTERS]
    assert book.cover is None


def test_a_part_that_holds_text_compressed_in_a_way_zipfile_cant_read_is_refused(
    tmp_path: Path,
) -> None:
    path = build_docx(tmp_path / "book.docx", _chapter_items())

    with pytest.raises(
        InvalidEbookError,
        match=r"^book\.docx can't be read: word/document\.xml is compressed in a way Tomecast "
        "can't read$",
    ):
        read_docx(mark_compression(path, "word/document.xml", DEFLATE64))


@pytest.mark.parametrize(
    ("damage", "problem"),
    [(break_checksum, "fails its checksum"), (damage_file, "can't be decompressed")],
)
@pytest.mark.parametrize("part", ["word/document.xml", "word/styles.xml"])
def test_a_damaged_part_that_holds_text_is_refused_by_name(
    tmp_path: Path, damage: Callable[[Path, str], Path], problem: str, part: str
) -> None:
    path = damage(build_docx(tmp_path / "book.docx", _chapter_items()), part)

    with pytest.raises(
        InvalidEbookError, match=rf"^book\.docx is damaged: {re.escape(part)} {problem}$"
    ):
        read_docx(path)


# --- Limits on markup ----------------------------------------------------------------------


# Tag bombs of 2.1 million elements (end tags aren't counted): one-letter paragraphs, empty
# paragraphs, and paragraphs nested in 100 content controls each.
_TAG_BOMBS = {
    "one-letter-paragraphs": "<w:p><w:r><w:t>a</w:t></w:r></w:p>" * 700_000,
    "empty-paragraphs": "<w:p/>" * 2_100_000,
    "nested": ("<w:sdt><w:sdtContent>" * 100 + "<w:p/>" + "</w:sdtContent></w:sdt>" * 100) * 10_500,
}


@pytest.mark.parametrize("bomb", _TAG_BOMBS)
def test_dense_markup_is_refused_before_it_is_parsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bomb: str
) -> None:
    """16 MB of one-letter paragraphs, in an 85 KB file, took 450 MB to read. With the real
    limits, a document of 2.1 million elements is refused before python-docx opens it."""
    path = _with_body(build_docx(tmp_path / "dense.docx", [("Normal", "Text.")]), _TAG_BOMBS[bomb])
    assert path.stat().st_size < 250_000

    def open_document(source: object) -> None:
        raise AssertionError("python-docx opened it")

    monkeypatch.setattr(docx, "Document", open_document)

    with pytest.raises(
        InvalidEbookError, match=r"^dense\.docx has more text than Tomecast can read safely$"
    ):
        read_docx(path)


def test_many_attributes_are_refused_before_they_are_parsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """python-docx keeps every part's tree, and each attribute in it takes about 240 bytes:
    64 MB of short attributes, with few tags, took 1.9 GB. With the real limits, 2.6 million
    attributes are refused before python-docx opens the file."""
    attributes = "".join(f' a{n}=""' for n in range(2_000))
    path = _with_body(
        build_docx(tmp_path / "attributes.docx", [("Normal", "Text.")]),
        f"<w:p{attributes}><w:r><w:t>a</w:t></w:r></w:p>" * 1_300,
    )

    def open_document(source: object) -> None:
        raise AssertionError("python-docx opened it")

    monkeypatch.setattr(docx, "Document", open_document)

    with pytest.raises(
        InvalidEbookError, match=r"^attributes\.docx has more text than Tomecast can read safely$"
    ):
        read_docx(path)


def test_too_many_attributes_in_all_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(docx, "MAX_ATTRIBUTES", 30_000)  # the empty document has 22,000
    path = _with_body(build_docx(tmp_path / "book.docx", []), _word_paragraph("Text.") * 1_000)

    with pytest.raises(InvalidEbookError, match="has more text than Tomecast can read safely"):
        read_docx(path)


def test_too_much_markup_in_all_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docx, "MAX_MARKUP_BYTES", 900_000)  # the empty document's is 820 KB
    path = _with_body(build_docx(tmp_path / "book.docx", []), _paragraph("word " * 20_000))

    with pytest.raises(
        InvalidEbookError, match=r"^book\.docx has more text than Tomecast can read safely$"
    ):
        read_docx(path)


def test_too_many_tags_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_markup, "MAX_TAGS", 20_000)  # the empty document has 18,700
    path = _with_body(build_docx(tmp_path / "book.docx", []), _paragraph("a") * 2_000)

    with pytest.raises(InvalidEbookError, match="has more text than Tomecast can read safely"):
        read_docx(path)


def _word_and_plain_books(tmp_path: Path, count: int) -> tuple[Path, Path, list[str]]:
    """The same ``count`` paragraphs of public-domain text, as a DOCX with Word's markup (five
    runs in each paragraph) and as one without, and the paragraphs."""
    texts = [ALICE_1, ALICE_2, ALICE_3, ISHMAEL]
    paragraphs = [f"{n}. {texts[n % len(texts)]}" for n in range(count)]
    word = _with_body(
        build_docx(tmp_path / "word.docx", []),
        "".join(_word_paragraph(text, runs=5) for text in paragraphs),
    )
    plain = _with_body(
        build_docx(tmp_path / "plain.docx", []), "".join(map(_paragraph, paragraphs))
    )
    return word, plain, paragraphs


def _every_tag(path: Path) -> int:
    """Every "<" in a DOCX's parts but its pictures, end tags too."""
    with zipfile.ZipFile(path) as archive:
        return sum(
            archive.read(info).count(b"<")
            for info in archive.infolist()
            if not _is_picture(info.filename)
        )


def test_end_tags_dont_count_toward_the_limit_on_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An end tag ("</w:r>") makes nothing once it's parsed, and Word's markup has a lot of
    them, so they don't count. A book with Word's markup is read, every paragraph as from
    the same book without it, while its other tags are within the limit, though with its end
    tags it's over. One more tag is refused."""
    word, plain, paragraphs = _word_and_plain_books(tmp_path, 300)
    monkeypatch.setattr(_markup, "MAX_TAGS", _tags(word))
    assert _every_tag(word) > _markup.MAX_TAGS * 1.3

    assert paragraphs_of(read_docx(word)) == paragraphs_of(read_docx(plain)) == [paragraphs]

    monkeypatch.setattr(_markup, "MAX_TAGS", _tags(word) - 1)
    with pytest.raises(
        InvalidEbookError, match=r"^word\.docx has more text than Tomecast can read safely$"
    ):
        read_docx(word)


def test_a_word_book_past_two_million_tags_is_read_completely(tmp_path: Path) -> None:
    """The Complete Works of Shakespeare written in Word, with five runs in each paragraph,
    has 55 MB of markup and 2.1 million tags. It was refused for its tags, though it reads in
    730 MB: 650,000 of them are end tags. This book has as many paragraphs (of public-domain
    text) and tags, and with the real limits every paragraph is read, as from the same book
    without Word's markup."""
    word, plain, paragraphs = _word_and_plain_books(tmp_path, 37_000)
    assert _every_tag(word) > _markup.MAX_TAGS

    assert paragraphs_of(read_docx(word)) == paragraphs_of(read_docx(plain)) == [paragraphs]


@pytest.mark.parametrize(
    ("name", "content_type"),
    [
        ("chunk.htm", "text/html"),
        ("chunk.bin", "text/html"),
        ("chunk.htm", "application/octet-stream"),
    ],
)
def test_an_imported_file_s_end_tags_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, content_type: str
) -> None:
    """Imported HTML is parsed as HTML, whose parser may make an element of an end tag, so
    all of its tags count. A file is read as HTML by its type or by its name, so either one
    makes every "<" count."""
    html = "<html><body>" + "<p>a</p>" * 2_000 + "</body></html>"
    document = Document()
    part = Part(PackURI(f"/word/{name}"), content_type, html.encode(), document.part.package)
    rid = document.part.relate_to(part, RT.A_F_CHUNK)
    _add_to_body(document, f"<w:altChunk {nsdecls('w', 'r')} r:id='{rid}'/>")
    path = tmp_path / "book.docx"
    document.save(str(path))
    tags = _tags(path, imported=f"word/{name}")
    monkeypatch.setattr(_markup, "MAX_TAGS", tags)
    assert paragraphs_of(read_docx(path)) == [["a"] * 2_000]

    monkeypatch.setattr(_markup, "MAX_TAGS", tags - 1)
    with pytest.raises(InvalidEbookError, match="has more text than Tomecast can read safely"):
        read_docx(path)


def test_pictures_dont_count_toward_the_limits_on_markup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(docx, "MAX_MARKUP_BYTES", 900_000)
    path = build_docx(tmp_path / "book.docx", [("Normal", "Text.")])
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("word/media/big.png", png(1, 1) + b"<" * 1_000_000)

    assert paragraphs_of(read_docx(path)) == [["Text."]]


def test_base64_in_text_counts_toward_the_limit_on_markup_in_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Base64 that's text is text the reader keeps, so it counts toward the book's limit: a
    482 KB DOCX of eight parts of it in <w:t> took 915 MB to read when it didn't."""
    monkeypatch.setattr(docx, "MAX_MARKUP_BYTES", 900_000)  # the empty document's is 820 KB
    text = "data:text/plain;base64," + "QUJD" * 25_000
    path = _with_body(build_docx(tmp_path / "book.docx", []), _paragraph(text))

    with pytest.raises(
        InvalidEbookError, match=r"^book\.docx has more text than Tomecast can read safely$"
    ):
        read_docx(path)


def _tags(path: Path, *, leave_out: str = "", imported: str = "") -> int:
    """The tags in every part of a DOCX but its pictures and ``leave_out``, counted as the
    reader counts them: by their "<", but an XML part's end tags ("</") don't count. A part
    named ``.htm``, or ``imported``, is imported HTML, whose every "<" counts."""
    tags = 0
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if _is_picture(info.filename) or info.filename == leave_out:
                continue
            html = info.filename.endswith(".htm") or info.filename == imported
            tags += _xml_tags(archive.read(info), imported=html)
    return tags


def _is_picture(name: str) -> bool:
    """Whether a part of a DOCX made by python-docx is a picture: the document's own, or the
    file's thumbnail."""
    return name.startswith("word/media/") or name == "docProps/thumbnail.jpeg"


def _xml_tags(data: bytes, *, imported: bool = False) -> int:
    """The tags in a part, as the reader counts them: an imported HTML file's every "<", and an
    XML part's every "<" but its end tags."""
    return data.count(b"<") - (0 if imported else data.count(b"</"))


@pytest.mark.parametrize("imports", [1, 2])
def test_an_imported_file_counts_each_time_it_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, imports: int
) -> None:
    """Each w:altChunk that points to a file reads it again, so a file of 1 MB pointed to by a
    thousand would be a gigabyte of text, counted as 1 MB. It counts each time it's read, and
    only once when it's read once."""
    html = "<html><body>" + "<p>a</p>" * 2_000 + "</body></html>"
    document = Document()
    part = Part(PackURI("/word/chunk.htm"), "text/html", html.encode(), document.part.package)
    rid = document.part.relate_to(part, RT.A_F_CHUNK)
    for _ in range(imports):
        _add_to_body(document, f"<w:altChunk {nsdecls('w', 'r')} r:id='{rid}'/>")
    path = tmp_path / "book.docx"
    document.save(str(path))
    monkeypatch.setattr(_markup, "MAX_TAGS", _tags(path) + html.count("<") // 2)

    if imports == 1:
        assert paragraphs_of(read_docx(path)) == [["a"] * 2_000]
    else:
        with pytest.raises(InvalidEbookError, match="has more text than Tomecast can read safely"):
            read_docx(path)


def _notes_typed_as_a_picture(path: Path) -> Path:
    """Give a DOCX's footnotes part a picture's type in [Content_Types].xml."""
    _rewrite_part(
        path,
        "[Content_Types].xml",
        lambda xml: re.sub(
            rb'(PartName="/word/footnotes.xml" ContentType=")[^"]*"', rb'\1image/png"', xml
        ),
    )
    with zipfile.ZipFile(path) as archive:
        types = archive.read("[Content_Types].xml")
    assert b'/word/footnotes.xml" ContentType="image/png"' in types
    return path


def test_notes_in_a_part_whose_type_says_it_is_a_picture_still_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The notes are parsed whatever their part's type says, so they count toward the limits
    even when it says they're a picture, and aren't counted before python-docx opens the book."""
    path = _notes_typed_as_a_picture(_book_with_notes(tmp_path))
    assert FOOTNOTE in str(read_docx(path).raw)  # they're read
    notes = "".join(
        f"<w:footnote w:id='{n}'><w:p><w:r><w:t>a</w:t></w:r></w:p></w:footnote>"
        for n in range(10, 2_010)
    )
    _rewrite_part(
        path,
        "word/footnotes.xml",
        lambda xml: xml.replace(b"</w:footnotes>", notes.encode() + b"</w:footnotes>"),
    )
    with zipfile.ZipFile(path) as archive:
        footnotes = _xml_tags(archive.read("word/footnotes.xml"))
    monkeypatch.setattr(
        _markup, "MAX_TAGS", _tags(path, leave_out="word/footnotes.xml") + footnotes // 2
    )

    with pytest.raises(InvalidEbookError, match="has more text than Tomecast can read safely"):
        read_docx(path)


def test_entities_in_notes_whose_type_says_they_are_a_picture_are_refused(
    tmp_path: Path,
) -> None:
    """The notes' DOCTYPE isn't checked with the parts that hold text, since their type says
    they're a picture, so it's checked when they're read: the text after "&hero;" would be
    lost."""
    path = _notes_typed_as_a_picture(_book_with_notes(tmp_path))
    _rewrite_part(
        path,
        "word/footnotes.xml",
        lambda xml: (
            b'<!DOCTYPE w:footnotes [<!ENTITY hero "Sir Galahad">]>'
            + xml[xml.index(b"<w:footnotes") :].replace(
                FOOTNOTE.encode(), b"The &hero; rode out at dawn."
            )
        ),
    )

    with pytest.raises(
        InvalidEbookError,
        match=r"^notes\.docx uses XML entities in word/footnotes\.xml, which Tomecast",
    ):
        read_docx(path)


@pytest.mark.parametrize("media_type", ["image/png", "text/html"])
def test_notes_python_docx_doesnt_parse_are_checked_for_any_doctype_as_they_are_read(
    tmp_path: Path, media_type: str
) -> None:
    """Notes typed as a picture or as HTML are parsed only by the reader, and their DOCTYPE is
    checked then, for all it can do, not only for entities: one that makes every note a
    separator line lost them all."""
    path = _book_with_notes(tmp_path)
    _rewrite_part(
        path,
        "[Content_Types].xml",
        lambda xml: re.sub(
            rb'(PartName="/word/footnotes.xml" ContentType=")[^"]*"',
            rb"\g<1>" + media_type.encode() + b'"',
            xml,
        ),
    )
    with zipfile.ZipFile(path) as archive:
        types = archive.read("[Content_Types].xml")
    assert f'/word/footnotes.xml" ContentType="{media_type}"'.encode() in types
    _rewrite_part(
        path,
        "word/footnotes.xml",
        _with_doctype("w:footnotes", '<!ATTLIST w:footnote w:type CDATA "separator">'),
    )

    with pytest.raises(
        InvalidEbookError, match=rf"^notes\.docx has a DOCTYPE in word/footnotes\.xml {_NOT_READ}"
    ):
        read_docx(path)


def test_a_part_given_two_types_counts_if_either_is_markup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """python-docx takes the last type a crafted [Content_Types].xml gives a part. So the
    document, typed first as a picture and then as Word's document, is markup, and dense
    markup in it is still refused before python-docx opens the file."""
    path = _with_body(
        build_docx(tmp_path / "dense.docx", [("Normal", "Text.")]),
        _TAG_BOMBS["one-letter-paragraphs"],
    )
    _rewrite_part(
        path,
        "[Content_Types].xml",
        lambda xml: xml.replace(
            b"<Override ",
            b'<Override PartName="/word/document.xml" ContentType="image/png"/><Override ',
            1,
        ),
    )

    def open_document(source: object) -> None:
        raise AssertionError("python-docx opened it")

    monkeypatch.setattr(docx, "Document", open_document)

    with pytest.raises(
        InvalidEbookError, match=r"^dense\.docx has more text than Tomecast can read safely$"
    ):
        read_docx(path)


def _word_paragraph(text: str, style: str = "", *, runs: int = 1) -> str:
    """A paragraph with the markup Word writes around it: IDs and revision marks, and the
    formatting of the paragraph and of each run (``text`` is split into ``runs`` runs)."""
    font = (
        '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
        'w:cs="Times New Roman"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>'
    )
    words = text.split(" ")
    size = -(-len(words) // runs)
    pieces = [" ".join(words[start : start + size]) for start in range(0, len(words), size)]
    style_xml = f'<w:pStyle w:val="{style}"/>' if style else ""
    return (
        '<w:p w14:paraId="1F2E3D4C" w14:textId="5B6A7988" w:rsidR="00A12B3C" '
        'w:rsidRDefault="00A12B3C" w:rsidP="00D45E6F"><w:pPr>'
        f'{style_xml}<w:spacing w:after="0" w:line="360" w:lineRule="auto"/>'
        f'<w:ind w:firstLine="720"/><w:jc w:val="both"/>{font}</w:pPr>'
        + "".join(
            f'<w:r w:rsidRPr="00C67D8E">{font}<w:t xml:space="preserve">'
            f"{escape(piece)}{' ' if n < len(pieces) - 1 else ''}</w:t></w:r>"
            for n, piece in enumerate(pieces)
        )
        + "</w:p>"
    )


def test_a_long_book_written_in_word_is_read_completely(tmp_path: Path) -> None:
    """Word writes a few hundred bytes of markup around each paragraph, so a long book written
    in Word has far more markup than text. This one is War and Peace's size (365 chapters and
    12,000 paragraphs of public-domain text) with Word's markup and four runs in each
    paragraph: its document is larger than an EPUB's file may be, and every paragraph is read.
    (The Complete Works of Shakespeare made this way has 44 MB of markup and 1.6 million tags,
    and reads too.)"""
    texts = [ALICE_1, ALICE_2, ALICE_3, ISHMAEL]
    body: list[str] = []
    expected: list[list[str]] = []
    for chapter in range(1, 366):
        body.append(_word_paragraph(f"Chapter {chapter}", "Heading1"))
        paragraphs = [f"{chapter}.{n}. {texts[n % len(texts)]}" for n in range(33)]
        body.extend(_word_paragraph(text, runs=4) for text in paragraphs)
        expected.append(paragraphs)
    markup = "".join(body)
    assert len(markup.encode()) > _markup.MAX_DOCUMENT_BYTES
    path = _with_body(build_docx(tmp_path / "war-and-peace.docx", []), markup)

    book = read_docx(path)

    assert titles_of(book) == [f"Chapter {chapter}" for chapter in range(1, 366)]
    assert paragraphs_of(book) == expected


def test_a_document_as_large_as_war_and_peace_is_read_completely(tmp_path: Path) -> None:
    """The limits leave real books far below them. War and Peace has 365 chapters and 12,000
    paragraphs; so does this document (of public-domain text), and every paragraph is read."""
    texts = [ALICE_1, ALICE_2, ALICE_3, ISHMAEL]
    body: list[str] = []
    expected: list[list[str]] = []
    for chapter in range(1, 366):
        body.append(_paragraph(f"Chapter {chapter}", "Heading1"))
        paragraphs = [f"{chapter}.{n}. {texts[n % len(texts)]}" for n in range(33)]
        body.extend(_paragraph(text) for text in paragraphs)
        expected.append(paragraphs)
    path = _with_body(build_docx(tmp_path / "war-and-peace.docx", []), "".join(body))

    book = read_docx(path)

    assert titles_of(book) == [f"Chapter {chapter}" for chapter in range(1, 366)]
    assert paragraphs_of(book) == expected
