"""Tests for the plain-text reader. Every file is built here from public-domain text."""

from pathlib import Path

import pytest
from format_factory import (
    ALICE_1,
    ALICE_2,
    ALICE_3,
    CHAPTERS,
    ISHMAEL,
    expected_source_text,
    paragraphs_of,
    sentences_of,
    spoken_sentences,
    titles_of,
)

from tomecast.readers import InvalidEbookError, read_txt


def _write(tmp_path: Path, text: str | bytes, name: str = "book.txt") -> Path:
    path = tmp_path / name
    path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return path


def _wrap(text: str, width: int = 60) -> str:
    """Hard-wrap a paragraph the way old text files do."""
    lines: list[str] = []
    line = ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return "\n".join([*lines, line])


@pytest.mark.parametrize(
    "heading",
    [
        "Chapter 12",
        "CHAPTER 12",
        "CHAPTER TWELVE",
        "Chapter twenty-one",
        "Chapter XII",
        "CHAPTER XII.",
        "CHAPTER I. Loomings.",
        "Chapter 3: The Pool of Tears",
        "Chapter 4 - A Caucus-Race",
        "Part One",
        "PART II",
        "Book the First",
        "Section 2",
    ],
)
def test_chapter_lines_start_chapters(tmp_path: Path, heading: str) -> None:
    text = f"{ALICE_1}\n\n{heading}\n\n{ALICE_2}\n"

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["", heading]
    assert paragraphs_of(book) == [[ALICE_1], [ALICE_2]]


@pytest.mark.parametrize(
    "line",
    [
        "Part of the reason was the weather.",
        "Chapter one of the book said so.",
        "Book mild.",
        "Chapter",
        "Chapter - Untitled",
        "She read Chapter 12 twice.",
    ],
)
def test_ordinary_lines_are_not_chapters(tmp_path: Path, line: str) -> None:
    book = read_txt(_write(tmp_path, f"{ALICE_1}\n\n{line}\n\n{ALICE_2}\n", "story.txt"))

    assert titles_of(book) == ["story"]
    assert len(book.chapters[0].paragraphs) == 3


def test_a_chapter_line_needs_no_blank_lines_around_it(tmp_path: Path) -> None:
    book = read_txt(_write(tmp_path, "Chapter 1\nIt began.\nChapter 2\nIt ended.\n"))

    assert titles_of(book) == ["Chapter 1", "Chapter 2"]
    assert paragraphs_of(book) == [["It began."], ["It ended."]]


def test_bare_roman_numerals_are_chapters_when_there_are_several(tmp_path: Path) -> None:
    text = f"I\n\n{ALICE_1}\n\nII\n\n{ALICE_2}\n\nXII.\n\n{ALICE_3}\n"

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["I", "II", "XII."]
    assert paragraphs_of(book) == [[ALICE_1], [ALICE_2], [ALICE_3]]


def test_a_single_stray_numeral_is_not_a_chapter(tmp_path: Path) -> None:
    book = read_txt(_write(tmp_path, f"{ALICE_1}\n\nV\n\n{ALICE_2}\n", "story.txt"))

    assert titles_of(book) == ["story"]
    assert paragraphs_of(book) == [[ALICE_1, "V", ALICE_2]]


def test_chapter_lines_win_over_bare_numerals(tmp_path: Path) -> None:
    text = "Chapter 1\n\nI\n\nII\n\nText.\n"

    assert titles_of(read_txt(_write(tmp_path, text))) == ["Chapter 1"]


def test_wrapped_lines_are_rejoined_and_blank_lines_separate_paragraphs(tmp_path: Path) -> None:
    text = f"{_wrap(ALICE_1)}\n\n\n{_wrap(ALICE_2)}\n   \n{_wrap(ISHMAEL, 40)}"

    book = read_txt(_write(tmp_path, text))

    assert paragraphs_of(book) == [[ALICE_1, ALICE_2, ISHMAEL]]


def test_a_file_with_no_chapter_lines_is_one_chapter_titled_by_the_file_name(
    tmp_path: Path,
) -> None:
    book = read_txt(_write(tmp_path, f"{ALICE_1}\n\n{ALICE_2}\n", "alice in wonderland.txt"))

    assert len(book.chapters) == 1
    assert book.chapters[0].title == "alice in wonderland"
    assert book.title == "alice in wonderland"
    assert book.chapters[0].paragraphs == (ALICE_1, ALICE_2)


GUTENBERG = f"""\
The Project Gutenberg eBook of Alice's Adventures in Wonderland

This eBook is for the use of anyone anywhere. You may copy it under the license.

Title: Alice's Adventures in Wonderland

Author: Lewis Carroll

Language: English

*** START OF THE PROJECT GUTENBERG EBOOK ALICE'S ADVENTURES IN WONDERLAND ***

CHAPTER I. Down the Rabbit-Hole

{ALICE_1}

CHAPTER II. The Pool of Tears

{ALICE_3}

*** END OF THE PROJECT GUTENBERG EBOOK ALICE'S ADVENTURES IN WONDERLAND ***

Updated editions will replace the previous one. Donations are welcome.
"""


def test_project_gutenberg_boilerplate_outside_the_markers_is_dropped(tmp_path: Path) -> None:
    book = read_txt(_write(tmp_path, GUTENBERG, "pg11.txt"))

    assert titles_of(book) == ["CHAPTER I. Down the Rabbit-Hole", "CHAPTER II. The Pool of Tears"]
    assert paragraphs_of(book) == [[ALICE_1], [ALICE_3]]
    assert book.title == "Alice's Adventures in Wonderland"
    assert book.authors == ("Lewis Carroll",)
    assert "Donations" not in str(book) and "license" not in str(book)


def test_a_start_marker_alone_drops_only_the_header(tmp_path: Path) -> None:
    text = f"License header.\n\n*** START OF THIS PROJECT GUTENBERG EBOOK X ***\n\n{ALICE_1}\n"

    book = read_txt(_write(tmp_path, text, "x.txt"))

    assert paragraphs_of(book) == [[ALICE_1]]


OLD_GUTENBERG = f"""\
The Project Gutenberg Etext of Alice's Adventures in Wonderland
#2 in our series by Lewis Carroll

Copyright laws are changing all over the world, be sure to check
the copyright laws for your country before posting these files!!

***START**THE SMALL PRINT!**FOR PUBLIC DOMAIN ETEXTS**START***
Why is this "Small Print!" statement here?  You know: lawyers.
*END*THE SMALL PRINT! FOR PUBLIC DOMAIN ETEXTS*Ver.04.29.93*END*

CHAPTER I. Down the Rabbit-Hole

{ALICE_1}

CHAPTER II. The Pool of Tears

{ALICE_3}

End of The Project Gutenberg Etext of Alice's Adventures in Wonderland
"""


def test_old_project_gutenberg_headers_and_footers_are_dropped(tmp_path: Path) -> None:
    book = read_txt(_write(tmp_path, OLD_GUTENBERG, "alice30.txt"))

    assert titles_of(book) == ["CHAPTER I. Down the Rabbit-Hole", "CHAPTER II. The Pool of Tears"]
    assert paragraphs_of(book) == [[ALICE_1], [ALICE_3]]
    assert "Gutenberg" not in str(book.chapters) and "Small Print" not in str(book.chapters)


@pytest.mark.parametrize(
    "end",
    [
        pytest.param(
            "End of the Project Gutenberg EBook of Alice's Adventures in Wonderland, by\n"
            "Lewis Carroll\n\n*** END OF THIS PROJECT GUTENBERG EBOOK ALICE ***",
            id="end-of-the-ebook-line",
        ),
        pytest.param(
            "End of Project Gutenberg's Alice's Adventures in Wonderland, by Lewis Carroll",
            id="end-of-project-gutenbergs",
        ),
        pytest.param("*** END OF THE PROJECT GUTENBERG EBOOK 11 ***", id="numbered"),
        pytest.param("***END OF THE PROJECT GUTENBERG ETEXT OF ALICE***", id="etext"),
        pytest.param(
            "End of The Project Gutenberg Etext of Alice's Adventures in Wonderland",
            id="end-of-the-etext",
        ),
        pytest.param("END OF THE PROJECT GUTENBERG EBOOK ALICE", id="capitals-without-stars"),
    ],
)
def test_every_form_of_the_gutenberg_end_line_ends_the_book(tmp_path: Path, end: str) -> None:
    start = "*** START OF THIS PROJECT GUTENBERG EBOOK ALICE ***"
    text = f"{start}\n\n{ALICE_1}\n\n{end}\n\nLicense.\n"

    book = read_txt(_write(tmp_path, text, "x.txt"))

    assert paragraphs_of(book) == [[ALICE_1]]


def test_old_end_lines_are_found_with_windows_line_ends(tmp_path: Path) -> None:
    text = (
        "*** START OF THIS PROJECT GUTENBERG EBOOK ALICE ***\r\n\r\n"
        f"{ALICE_1}\r\n\r\n"
        "End of this Project Gutenberg Etext of Alice's Adventures in Wonderland\r\n\r\n"
        "License.\r\n"
    )

    book = read_txt(_write(tmp_path, text.encode(), "x.txt"))

    assert paragraphs_of(book) == [[ALICE_1]]


@pytest.mark.parametrize(
    "note",
    [
        pytest.param(
            "Transcriber's Note: Footnotes have been collected at the\n"
            "end of this Project Gutenberg eBook, after the last chapter.",
            id="wrapped-lowercase",
        ),
        pytest.param(
            "Transcriber's Note: Footnotes have been collected at the\n"
            "End of this Project Gutenberg eBook, after the last chapter.",
            id="wrapped-capital",
        ),
        pytest.param(
            "end of this Project Gutenberg eBook, after the last chapter, are the notes.",
            id="paragraph-start-lowercase",
        ),
        pytest.param(
            "End of Project Gutenberg volunteers' work is never in sight, the editor wrote.",
            id="not-an-end-line",
        ),
    ],
)
def test_a_sentence_that_mentions_the_end_of_the_ebook_never_ends_it(
    tmp_path: Path, note: str
) -> None:
    """Everything after an end line is cut, so a sentence that only looks like one (wrapped,
    or in another shape) must not lose the rest of the book."""
    text = (
        "Title: Alice\n\n*** START OF THIS PROJECT GUTENBERG EBOOK ALICE ***\n\n"
        f"{note}\n\nCHAPTER I\n\n{ALICE_1}\n\nCHAPTER II\n\n{ALICE_3}\n"
    )

    book = read_txt(_write(tmp_path, text, "x.txt"))

    assert titles_of(book)[-2:] == ["CHAPTER I", "CHAPTER II"]
    assert paragraphs_of(book)[-2:] == [[ALICE_1], [ALICE_3]]
    assert " ".join(note.split()) in str(book.chapters)


def test_a_small_print_license_after_the_book_never_drops_the_book(tmp_path: Path) -> None:
    small_print = (
        '***START**THE SMALL PRINT!**FOR PUBLIC DOMAIN EBOOKS**START***\nWhy is this "Small '
        'Print!" statement here? You know: lawyers.\n'
        "*END THE SMALL PRINT! FOR PUBLIC DOMAIN EBOOKS*Ver.02/11/02*END*\n"
    )
    after_the_end = (
        f"{ALICE_1}\n\nEnd of the Project Gutenberg EBook of Alice\n\n{small_print}\n"
        + "More of the license, line after line.\n" * 40
    )
    at_the_bottom = f"{ALICE_1}\n\n{ALICE_2}\n\n{small_print}"

    assert paragraphs_of(read_txt(_write(tmp_path, after_the_end, "a.txt"))) == [[ALICE_1]]
    assert paragraphs_of(read_txt(_write(tmp_path, at_the_bottom, "b.txt")))[0][:2] == [
        ALICE_1,
        ALICE_2,
    ]


def test_every_sentence_of_the_source_is_in_the_book(tmp_path: Path) -> None:
    text = "\n\n".join(
        f"Chapter {number}. {title}\n\n" + "\n\n".join(_wrap(p) for p in paragraphs)
        for number, (title, paragraphs) in enumerate(CHAPTERS, start=1)
    )

    book = read_txt(_write(tmp_path, text))

    expected = sentences_of(
        [t for n, (title, ps) in enumerate(CHAPTERS, 1) for t in (f"Chapter {n}. {title}", *ps)]
    )
    assert not set(expected) - spoken_sentences(book)
    assert expected_source_text()  # the shared sample is what the other formats use


# --- Encodings -----------------------------------------------------------------------------


def test_utf8_with_and_without_a_byte_order_mark(tmp_path: Path) -> None:
    text = "Café “quoted” — done.\n"

    plain = read_txt(_write(tmp_path, text.encode("utf-8"), "a.txt"))
    bom = read_txt(_write(tmp_path, b"\xef\xbb\xbf" + text.encode("utf-8"), "b.txt"))

    assert plain.chapters[0].paragraphs == bom.chapters[0].paragraphs == (text.strip(),)


def test_utf16_with_a_byte_order_mark(tmp_path: Path) -> None:
    book = read_txt(_write(tmp_path, ALICE_1.encode("utf-16"), "u.txt"))

    assert book.chapters[0].paragraphs == (ALICE_1,)


def test_windows_1252_text_falls_back_without_crashing(tmp_path: Path) -> None:
    data = "She said “hello” – and left café.".encode("cp1252")

    book = read_txt(_write(tmp_path, data))

    assert book.chapters[0].paragraphs == ("She said “hello” – and left café.",)


def test_a_byte_windows_1252_leaves_undefined_doesnt_garble_the_rest(tmp_path: Path) -> None:
    # 0x81 means nothing in Windows-1252. Reading the whole file as Latin-1 instead would turn
    # the quotes into control characters and the ellipsis (0x85) into a line break.
    data = b"\x93Odd,\x94 she said\x85 It\x92s a \x81 byte in a caf\xe9.\n"

    book = read_txt(_write(tmp_path, data))

    assert book.chapters[0].paragraphs == ("“Odd,” she said… It’s a byte in a café.",)


@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"], ids=["no-bom", "bom"])
def test_one_stray_byte_in_utf8_garbles_nothing_else(tmp_path: Path, bom: bytes) -> None:
    # Decoding the whole file as anything but UTF-8 would garble every quote and accent, and
    # refusing it would lose the book over one byte. The stray byte is read as Windows-1252.
    text = f"{ALICE_1}\n\n{ALICE_3}\n\nIt’s café time.\n\n"

    book = read_txt(_write(tmp_path, bom + text.encode("utf-8") + b"Caf\xe9 au lait.\n"))

    assert book.chapters[0].paragraphs == (ALICE_1, ALICE_3, "It’s café time.", "Café au lait.")


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be"])
def test_utf16_without_a_byte_order_mark(tmp_path: Path, encoding: str) -> None:
    book = read_txt(_write(tmp_path, f"{ALICE_1}\n\n{ALICE_3}\n".encode(encoding), "u.txt"))

    assert book.chapters[0].paragraphs == (ALICE_1, ALICE_3)


def test_a_nul_after_the_first_8_kb_is_removed_and_the_words_after_it_kept(
    tmp_path: Path,
) -> None:
    # The voice engine reads text as a C string, so a NUL left in would silently end the
    # chunk there. Other control characters are never read either.
    filler = "\n\n".join([ALICE_1, ALICE_2, ALICE_3, ISHMAEL] * 12)
    assert len(filler.encode("utf-8")) > 9 * 1024
    last = "So she was considering\x00 in her own mind\x01 (as well as she could)\x7f."

    book = read_txt(_write(tmp_path, f"{filler}\n\n{last}\n"))

    paragraphs = book.chapters[0].paragraphs
    assert paragraphs[-1] == "So she was considering in her own mind (as well as she could)."
    assert not any(char in paragraph for paragraph in paragraphs for char in "\x00\x01\x7f")
    expected = [*[ALICE_1, ALICE_2, ALICE_3, ISHMAEL] * 12, paragraphs[-1]]
    assert not set(sentences_of(expected)) - spoken_sentences(book)


def test_a_stray_nul_near_the_start_doesnt_make_the_book_binary(tmp_path: Path) -> None:
    book = read_txt(_write(tmp_path, f"{ALICE_1}\x00\n\n{ALICE_2}\n"))

    assert book.chapters[0].paragraphs == (ALICE_1, ALICE_2)


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        pytest.param(b"The _\x08d_\x08o_\x08g ran.", "The dog ran.", id="underlined"),
        pytest.param(b"The d\x08do\x08og\x08g ran.", "The dog ran.", id="bold"),
        pytest.param(b"The _\x08d\x08do\x08_g ran.", "The dog ran.", id="underlined-and-bold"),
        pytest.param(
            b"The \x1b[1;31mred\x1b[0m dog\x1b(B\x1b[m ran.", "The red dog ran.", id="colours"
        ),
    ],
)
def test_terminal_formatting_is_removed_and_its_text_kept(
    tmp_path: Path, data: bytes, expected: str
) -> None:
    # Text saved from a terminal or a man page. Removing only the backspace or the escape
    # character would leave "_d_o_g" or "[31mred" to be read.
    book = read_txt(_write(tmp_path, data + b"\n"))

    assert book.chapters[0].paragraphs == (expected,)


def test_windows_and_old_mac_line_endings(tmp_path: Path) -> None:
    for newline in ("\r\n", "\r"):
        text = newline.join(["Chapter 1", "", "First.", "", "Chapter 2", "", "Second."])

        book = read_txt(_write(tmp_path, text, "n.txt"))

        assert paragraphs_of(book) == [["First."], ["Second."]]


# --- Safety --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        bytes(range(256)) * 40,
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + bytes(500),
        b"MZ\x90\x00\x03\x00\x00\x00\x04\x00" + bytes(2000),
        b"\x00" * 100,
    ],
)
def test_a_binary_file_renamed_to_txt_is_refused(tmp_path: Path, data: bytes) -> None:
    with pytest.raises(InvalidEbookError, match="isn't a text file"):
        read_txt(_write(tmp_path, data, "picture.txt"))


@pytest.mark.parametrize("text", ["", "   \n\n \t\n"])
def test_a_file_with_no_text_is_refused(tmp_path: Path, text: str) -> None:
    with pytest.raises(InvalidEbookError, match="no readable text"):
        read_txt(_write(tmp_path, text))


def test_a_file_too_large_to_read_safely_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tomecast.readers import _markup

    monkeypatch.setattr(_markup, "MAX_FILE_BYTES", 1_000)

    with pytest.raises(InvalidEbookError, match="too large"):
        read_txt(_write(tmp_path, "word " * 1_000))
