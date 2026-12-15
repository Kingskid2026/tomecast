"""Tests for the DOCX reader. Every document is built on the fly by ``format_factory``."""

import io
import re
import zipfile
from pathlib import Path
from typing import Any

import pytest
from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches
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
from tomecast.readers import InvalidEbookError, docx, read_docx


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

    with pytest.raises(InvalidEbookError, match=r"too large to read safely"):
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
