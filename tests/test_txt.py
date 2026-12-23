"""Tests for the plain-text reader. Every file is built here from public-domain text."""

import time
from collections.abc import Sequence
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

from tomecast.book import Book
from tomecast.cleanup import Matter, clean, is_numbered_chapter
from tomecast.convert import plan_chunks
from tomecast.readers import InvalidEbookError, read_txt, txt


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


def _letters(text: str) -> str:
    """The letters and digits of ``text``, in order: what must survive reading."""
    return "".join(character for character in text if character.isalnum())


def _assert_no_words_lost(source: str, book: Book) -> None:
    """Every letter of the source is in the book's titles and paragraphs, in order."""
    read = " ".join(
        text for chapter in book.chapters for text in (chapter.title, *chapter.paragraphs)
    )
    assert _letters(read) == _letters(source)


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
        "STAVE ONE",
        "Stave Five: The End of It",
        "LETTER IV",
        "Letter 1",
        "Chapter One Hundred and Five",
        "CHAPTER I THERE IS NO ONE LEFT",
        "CHAPTER XIII Fifty-two",
        "Chapter 2 \u201cMight I Have a Bit of Earth?\u201d",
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
        "Chapter 3 was the hardest to write.",
        "Letter from home.",
        "Stave off the cold.",
        "Part one and two of it.",
    ],
)
def test_ordinary_lines_are_not_chapters(tmp_path: Path, line: str) -> None:
    book = read_txt(_write(tmp_path, f"{ALICE_1}\n\n{line}\n\n{ALICE_2}\n", "story.txt"))

    assert titles_of(book) == ["story"]
    assert len(book.chapters[0].paragraphs) == 3


def test_a_chapter_line_needs_a_blank_line_before_it_or_a_short_one_after_it(
    tmp_path: Path,
) -> None:
    text = (
        "Chapter 1\nIt began.\n\nChapter 2\nIt went on.\n\nIt ended.\nChapter 3\n\nIt was over.\n"
    )

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["Chapter 1", "Chapter 2", "Chapter 3"]
    assert paragraphs_of(book) == [["It began."], ["It went on.", "It ended."], ["It was over."]]


@pytest.mark.parametrize(
    "line",
    [
        "part two\u2014the hardest part\u2014was over by noon, and he rested in the shade",
        "chapter one. That was all he had written of it, and he",
        "section 3: the rest was hidden under the floor of the",
        "Book Two. It was the second one he read that summer, and",
        "PART II",
    ],
)
def test_a_chapter_line_inside_a_paragraph_is_not_a_chapter(tmp_path: Path, line: str) -> None:
    paragraph = (
        "The first part of the climb was easy enough, and the second, which we call\n"
        f"{line}\nbefore going on to the top."
    )
    text = f"CHAPTER I.\n\n{paragraph}\n\nCHAPTER II.\n\n{_wrap(ALICE_3)}\n"

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["CHAPTER I.", "CHAPTER II."]
    assert paragraphs_of(book) == [[" ".join(paragraph.split())], [ALICE_3]]
    _assert_no_words_lost(text, book)


def test_a_long_chapter_like_line_that_starts_a_paragraph_is_not_a_chapter(
    tmp_path: Path,
) -> None:
    # From the "Cetology" chapter of Moby-Dick, where each whale's paragraph starts this way.
    paragraph = (
        "BOOK I. (Folio), CHAPTER I. (Sperm Whale).\u2014This whale, among the English of old\n"
        "vaguely known as the Trumpa whale, and the Physeter whale, and the\n"
        "Anvil Headed whale, is the present Cachalot of the French, and the\n"
        "Pottsfich of the Germans, and the Macrocephalus of the Long Words."
    )
    text = f"CHAPTER 32. Cetology.\n\n{_wrap(ISHMAEL)}\n\n{paragraph}\n"

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["CHAPTER 32. Cetology."]
    assert paragraphs_of(book) == [[ISHMAEL, " ".join(paragraph.split())]]


def test_a_chapter_title_too_long_for_one_line_is_still_a_chapter(tmp_path: Path) -> None:
    text = (
        "CHAPTER 56. Of the Less Erroneous Pictures of Whales, and the True\n"
        f"Pictures of Whaling Scenes.\n\n{_wrap(ISHMAEL)}\n\n"
        f"CHAPTER 57. Of Whales in Paint.\n\n{_wrap(ALICE_1)}\n"
    )

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == [
        "CHAPTER 56. Of the Less Erroneous Pictures of Whales, and the True",
        "CHAPTER 57. Of Whales in Paint.",
    ]
    assert paragraphs_of(book) == [["Pictures of Whaling Scenes.", ISHMAEL], [ALICE_1]]


def test_a_chapter_title_wrapped_onto_several_lines_is_still_a_chapter(tmp_path: Path) -> None:
    # As in Project Gutenberg's The Pickwick Papers (pg580.txt).
    title = (
        "CHAPTER VII. HOW MR. WINKLE, INSTEAD OF SHOOTING AT THE PIGEON AND\n"
        "KILLING THE CROW, SHOT AT THE CROW AND WOUNDED THE PIGEON; HOW THE\n"
        "DINGLEY DELL CRICKET CLUB PLAYED ALL-MUGGLETON, AND HOW ALL-MUGGLETON\n"
        "DINED AT THE DINGLEY DELL EXPENSE; WITH OTHER INTERESTING AND\n"
        "INSTRUCTIVE MATTERS"
    )
    text = f"CHAPTER VI.\n\n{_wrap(ISHMAEL, 72)}\n\n\n\n{title}\n\n{_wrap(ALICE_1, 72)}\n"

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == [
        "CHAPTER VI.",
        "CHAPTER VII. HOW MR. WINKLE, INSTEAD OF SHOOTING AT THE PIGEON AND",
    ]
    assert paragraphs_of(book)[1] == [" ".join(title.splitlines()[1:]), ALICE_1]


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
    assert book.language == "en"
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


# --- Language --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "language"),
    [
        ("Language: French", "fr"),
        ("Language: English", "en"),
        ("Language: German\r", "de"),
        ("Language:   portuguese  ", "pt"),
        ("Language: English, French", "en"),
        ("Language: Klingon", None),
        ("Release date: 1994", None),
    ],
)
def test_the_language_comes_from_the_gutenberg_header(
    tmp_path: Path, header: str, language: str | None
) -> None:
    text = (
        "The Project Gutenberg eBook of Candide\n\nTitle: Candide\n\n"
        f"{header}\n\n*** START OF THE PROJECT GUTENBERG EBOOK CANDIDE ***\n\n"
        "Il y avait en Westphalie, dans le ch\u00e2teau de M. le baron, un jeune gar\u00e7on.\n"
    )

    book = read_txt(_write(tmp_path, text, "pg4650.txt"))

    assert book.language == language


def test_a_language_line_outside_a_gutenberg_header_is_text(tmp_path: Path) -> None:
    book = read_txt(_write(tmp_path, f"Language: French\n\n{ALICE_1}\n"))

    assert book.language is None
    assert paragraphs_of(book) == [["Language: French", ALICE_1]]


# --- Contents lists ----------------------------------------------------------------------------

# Laid out as Project Gutenberg's Alice's Adventures in Wonderland (pg11.txt) is.
ALICE_WITH_CONTENTS = f"""Alice\u2019s Adventures in Wonderland

by Lewis Carroll

Contents

 CHAPTER I.     Down the Rabbit-Hole
 CHAPTER II.    The Pool of Tears
 CHAPTER III.   A Caucus-Race and a Long Tale




CHAPTER I.
Down the Rabbit-Hole


{_wrap(ALICE_1, 72)}

{_wrap(ALICE_2, 72)}




CHAPTER II.
The Pool of Tears


{_wrap(ALICE_3, 72)}




CHAPTER III.
A Caucus-Race and a Long Tale


{_wrap(ISHMAEL, 72)}
"""


def test_a_contents_list_is_one_paragraph_not_a_chapter_per_line(tmp_path: Path) -> None:
    book = read_txt(_write(tmp_path, ALICE_WITH_CONTENTS))

    assert titles_of(book) == ["", "Contents", "CHAPTER I.", "CHAPTER II.", "CHAPTER III."]
    assert paragraphs_of(book) == [
        ["Alice\u2019s Adventures in Wonderland", "by Lewis Carroll"],
        [
            "CHAPTER I. Down the Rabbit-Hole CHAPTER II. The Pool of Tears "
            "CHAPTER III. A Caucus-Race and a Long Tale"
        ],
        ["Down the Rabbit-Hole", ALICE_1, ALICE_2],
        ["The Pool of Tears", ALICE_3],
        ["A Caucus-Race and a Long Tale", ISHMAEL],
    ]
    _assert_no_words_lost(ALICE_WITH_CONTENTS, book)


def test_cleanup_flags_the_contents_list_and_keeps_every_chapter(tmp_path: Path) -> None:
    result = clean(read_txt(_write(tmp_path, ALICE_WITH_CONTENTS)))

    assert result.matter == (Matter.FRONT, Matter.CONTENTS, None, None, None)
    assert [result.book.chapters[i].title for i in result.kept] == [
        "CHAPTER I.",
        "CHAPTER II.",
        "CHAPTER III.",
    ]


# Laid out as Project Gutenberg's Moby-Dick (pg2701.txt) is: blank lines between the entries,
# a title too long for one line, and front matter between the list and the first chapter.
MOBY_DICK_WITH_CONTENTS = f"""MOBY-DICK;

or, THE WHALE.

CONTENTS

ETYMOLOGY.

EXTRACTS (Supplied by a Sub-Sub-Librarian).

CHAPTER 1. Loomings.

CHAPTER 2. The Carpet-Bag.

CHAPTER 3. Of the Less Erroneous Pictures of Whales, and the True
Pictures of Whaling Scenes.

CHAPTER 4. The Counterpane.

Epilogue




ETYMOLOGY.

{_wrap(ALICE_2, 70)}

CHAPTER 1. Loomings.

{_wrap(ISHMAEL, 70)}

CHAPTER 2. The Carpet-Bag.

{_wrap(ALICE_1, 70)}

CHAPTER 3. Of the Less Erroneous Pictures of Whales, and the True
Pictures of Whaling Scenes.

{_wrap(ALICE_3, 70)}

CHAPTER 4. The Counterpane.

{_wrap(ISHMAEL, 70)}
"""


def test_a_contents_list_with_blank_lines_between_its_entries_is_not_chapters(
    tmp_path: Path,
) -> None:
    book = read_txt(_write(tmp_path, MOBY_DICK_WITH_CONTENTS))

    assert titles_of(book) == [
        "",
        "CONTENTS",
        "",
        "CHAPTER 1. Loomings.",
        "CHAPTER 2. The Carpet-Bag.",
        "CHAPTER 3. Of the Less Erroneous Pictures of Whales, and the True",
        "CHAPTER 4. The Counterpane.",
    ]
    assert all(chapter.paragraphs for chapter in book.chapters)
    assert book.chapters[1].paragraphs == (
        "ETYMOLOGY. EXTRACTS (Supplied by a Sub-Sub-Librarian). CHAPTER 1. Loomings. "
        "CHAPTER 2. The Carpet-Bag. CHAPTER 3. Of the Less Erroneous Pictures of Whales, and "
        "the True Pictures of Whaling Scenes. CHAPTER 4. The Counterpane. Epilogue",
    )
    # The front matter after the list is the book's, so it's read, not filed under a chapter.
    assert paragraphs_of(book)[2] == ["ETYMOLOGY.", ALICE_2]
    matter = clean(book).matter
    assert matter[1] is Matter.CONTENTS
    assert matter[3:] == (None, None, None, None)
    _assert_no_words_lost(MOBY_DICK_WITH_CONTENTS, book)


# Laid out as Project Gutenberg's A Tale of Two Cities (pg98.txt) is: parts and chapters in
# the list, chapter numbers that start again in each part, and no full stop after them.
TWO_CITIES_WITH_CONTENTS = f"""CONTENTS


     Book the First--Recalled to Life

     CHAPTER I      The Period
     CHAPTER II     The Mail


     Book the Second--the Golden Thread

     CHAPTER I      Five Years Later
     CHAPTER II     A Sight





Book the First--Recalled to Life




CHAPTER I.
The Period


{_wrap(ALICE_1)}


CHAPTER II.
The Mail


{_wrap(ALICE_2)}


Book the Second--the Golden Thread




CHAPTER I.
Five Years Later


{_wrap(ALICE_3)}


CHAPTER II.
A Sight


{_wrap(ISHMAEL)}
"""


def test_a_contents_list_of_parts_and_chapters_ends_where_the_story_starts(
    tmp_path: Path,
) -> None:
    book = read_txt(_write(tmp_path, TWO_CITIES_WITH_CONTENTS))

    assert titles_of(book) == [
        "CONTENTS",
        "Book the First--Recalled to Life",
        "CHAPTER I.",
        "CHAPTER II.",
        "Book the Second--the Golden Thread",
        "CHAPTER I.",
        "CHAPTER II.",
    ]
    assert len(book.chapters[0].paragraphs) == 1
    # Only the part titles stand alone: a part's first chapter starts straight after it.
    assert [c.title for c in book.chapters if not c.paragraphs] == [
        "Book the First--Recalled to Life",
        "Book the Second--the Golden Thread",
    ]
    _assert_no_words_lost(TWO_CITIES_WITH_CONTENTS, book)


def test_a_part_heading_over_a_chapter_heading_is_not_a_contents_list(tmp_path: Path) -> None:
    text = (
        f"PART ONE\n\nCHAPTER 1\n\n{ALICE_1}\n\nCHAPTER 2\n\n{ALICE_2}\n\n"
        f"PART TWO\nCHAPTER 3\n\n{ALICE_3}\n"
    )

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["PART ONE", "CHAPTER 1", "CHAPTER 2", "PART TWO", "CHAPTER 3"]
    _assert_no_words_lost(text, book)


def test_a_chapter_line_with_only_another_chapter_line_after_it_starts_no_chapter(
    tmp_path: Path,
) -> None:
    text = f"CHAPTER 1\n\nCHAPTER 2\n\n{ALICE_1}\n\nCHAPTER 3\n\n{ALICE_2}\n"

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["", "CHAPTER 2", "CHAPTER 3"]
    assert paragraphs_of(book) == [["CHAPTER 1"], [ALICE_1], [ALICE_2]]


def test_a_contents_list_the_story_does_not_repeat_is_still_one_paragraph(
    tmp_path: Path,
) -> None:
    # The stories are headed "ADVENTURE I. ...", which isn't a chapter line, so the list's
    # entries aren't found again; their parts' bare numerals are the chapters instead.
    text = (
        "   I. A Scandal in Bohemia\n  II. The Red-headed League\n\n\n"
        f"ADVENTURE I. A SCANDAL IN BOHEMIA\n\nI.\n\n{ALICE_1}\n\nII.\n\n{ALICE_2}\n\n"
        f"ADVENTURE II. THE RED-HEADED LEAGUE\n\n{ALICE_3}\n"
    )

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["", "I.", "II."]
    assert paragraphs_of(book)[0] == [
        "I. A Scandal in Bohemia II. The Red-headed League",
        "ADVENTURE I. A SCANDAL IN BOHEMIA",
    ]
    _assert_no_words_lost(text, book)


# Laid out as Project Gutenberg's Les Misérables (pg135.txt) is: volumes (not a heading word
# here) whose books and chapters number from one again, so every early "BOOK FIRST" and
# "CHAPTER I" is named again by a later volume, in the list and in the story.
LES_MISERABLES_WITH_CONTENTS = f"""Contents

 LES MISÉRABLES

 PREFACE


 VOLUME I—FANTINE


 BOOK FIRST—A JUST MAN

 CHAPTER I—M. MYRIEL

 CHAPTER II—M. MYRIEL BECOMES M. WELCOME


 BOOK SECOND—THE FALL

 CHAPTER I—THE EVENING OF A DAY OF WALKING


 VOLUME II—COSETTE


 BOOK FIRST—WATERLOO

 CHAPTER I—WHAT IS MET WITH ON THE WAY FROM NIVELLES

 CHAPTER II—HOUGOMONT




LES MISÉRABLES




PREFACE


{_wrap(ALICE_1, 70)}




VOLUME I
FANTINE




BOOK FIRST—A JUST MAN



CHAPTER I—M. MYRIEL


{_wrap(ALICE_2, 70)}


CHAPTER II—M. MYRIEL BECOMES M. WELCOME


{_wrap(ALICE_3, 70)}




BOOK SECOND—THE FALL



CHAPTER I—THE EVENING OF A DAY OF WALKING


{_wrap(ISHMAEL, 70)}




VOLUME II
COSETTE




BOOK FIRST—WATERLOO



CHAPTER I—WHAT IS MET WITH ON THE WAY FROM NIVELLES


{_wrap(ALICE_1, 70)}


CHAPTER II—HOUGOMONT


{_wrap(ALICE_2, 70)}
"""


def test_part_and_chapter_headings_numbered_again_in_each_volume_are_chapters(
    tmp_path: Path,
) -> None:
    book = read_txt(_write(tmp_path, LES_MISERABLES_WITH_CONTENTS))

    assert titles_of(book) == [
        "Contents",
        "",
        "BOOK FIRST—A JUST MAN",
        "CHAPTER I—M. MYRIEL",
        "CHAPTER II—M. MYRIEL BECOMES M. WELCOME",
        "BOOK SECOND—THE FALL",
        "CHAPTER I—THE EVENING OF A DAY OF WALKING",
        "BOOK FIRST—WATERLOO",
        "CHAPTER I—WHAT IS MET WITH ON THE WAY FROM NIVELLES",
        "CHAPTER II—HOUGOMONT",
    ]
    assert len(book.chapters[0].paragraphs) == 1  # the whole list, both volumes
    assert paragraphs_of(book)[3] == [ALICE_2]
    result = clean(book)
    assert result.matter[0] is Matter.CONTENTS
    kept = [result.book.chapters[i].title for i in result.kept]
    assert "CHAPTER I—M. MYRIEL" in kept
    _assert_no_words_lost(LES_MISERABLES_WITH_CONTENTS, book)


def test_headings_numbered_again_are_chapters_even_with_short_chapters(tmp_path: Path) -> None:
    text = (
        "THE BIG BOOK\n\nby Someone\n\nVOLUME I\n\nBOOK FIRST\n\nCHAPTER I\n\n"
        "The bishop was an old man of about seventy-five.\n\nCHAPTER II\n\n"
        "He had a sister, who was ten years his junior.\n\nVOLUME II\n\nBOOK FIRST\n\n"
        "CHAPTER I\n\nThe battle was fought in the rain.\n\nCHAPTER II\n\n"
        "The rain stopped, and the battle was over.\n"
    )

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == [
        "",
        "BOOK FIRST",
        "CHAPTER I",
        "CHAPTER II",
        "BOOK FIRST",
        "CHAPTER I",
        "CHAPTER II",
    ]
    assert paragraphs_of(book)[2] == ["The bishop was an old man of about seventy-five."]
    result = clean(book)
    # "BOOK FIRST" is numbered (CLEAN-22), so the first one is read, like the second.
    assert [result.book.chapters[i].title for i in result.kept] == [
        "BOOK FIRST", "CHAPTER I", "CHAPTER II", "BOOK FIRST", "CHAPTER I", "CHAPTER II"
    ]  # fmt: skip
    _assert_no_words_lost(text, book)


def test_a_list_whose_parts_number_their_chapters_again_is_one_list(tmp_path: Path) -> None:
    # The parts aren't headings, so the list's second half looks like its first; it's still
    # all list, as its entries are all found again further on.
    contents = (
        "CONTENTS\n\nFIRST PART\n\nCHAPTER I\n\nCHAPTER II\n\n"
        "SECOND PART\n\nCHAPTER I\n\nCHAPTER II"
    )
    story = "\n\n".join(
        f"{part}\n\nCHAPTER I\n\n{first}\n\nCHAPTER II\n\n{second}"
        for part, first, second in (
            ("FIRST PART", ALICE_1, ALICE_2),
            ("SECOND PART", ALICE_3, ISHMAEL),
        )
    )
    text = f"{contents}\n\n\n\n{_wrap(ALICE_1, 70)}\n\n\n\n{story}\n"

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["CONTENTS", "", "CHAPTER I", "CHAPTER II", "CHAPTER I", "CHAPTER II"]
    assert paragraphs_of(book)[0] == [
        "FIRST PART CHAPTER I CHAPTER II SECOND PART CHAPTER I CHAPTER II"
    ]
    _assert_no_words_lost(text, book)


# Laid out as Project Gutenberg's The Scarlet Letter (pg25344.txt) is: a list of "IV. A TITLE"
# lines with page numbers, and chapters headed by bare numerals.
SCARLET_LETTER_WITH_CONTENTS = f"""THE SCARLET LETTER.


                               CONTENTS.


                                                PAGE

THE CUSTOM HOUSE.—INTRODUCTORY                     1


                          THE SCARLET LETTER.

I. THE PRISON-DOOR                                51

II. THE MARKET-PLACE                              54

III. THE RECOGNITION                              68

[Illustration]




THE CUSTOM-HOUSE.

{_wrap(ISHMAEL, 72)}




                                  I.

                           THE PRISON-DOOR.


{_wrap(ALICE_1, 72)}




                                  II.

                          THE MARKET-PLACE.


{_wrap(ALICE_2, 72)}




                                 III.

                           THE RECOGNITION.


{_wrap(ALICE_3, 72)}
"""


def test_a_list_of_numbered_titles_with_bare_numeral_chapters(tmp_path: Path) -> None:
    book = read_txt(_write(tmp_path, SCARLET_LETTER_WITH_CONTENTS))

    assert titles_of(book) == ["", "CONTENTS.", "", "I.", "II.", "III."]
    assert book.chapters[1].paragraphs == (
        "PAGE THE CUSTOM HOUSE.—INTRODUCTORY 1 THE SCARLET LETTER. I. THE PRISON-DOOR 51 "
        "II. THE MARKET-PLACE 54 III. THE RECOGNITION 68 [Illustration]",
    )
    # The introduction after the list is read, and each chapter holds only its own text.
    assert paragraphs_of(book)[2] == ["THE CUSTOM-HOUSE.", ISHMAEL]
    assert paragraphs_of(book)[3:] == [
        ["THE PRISON-DOOR.", ALICE_1],
        ["THE MARKET-PLACE.", ALICE_2],
        ["THE RECOGNITION.", ALICE_3],
    ]
    assert clean(book).matter[1] is Matter.CONTENTS
    _assert_no_words_lost(SCARLET_LETTER_WITH_CONTENTS, book)


def test_the_last_numbered_title_of_a_list_starts_no_chapter(tmp_path: Path) -> None:
    text = (
        "CONTENTS\n\nI. THE PRISON-DOOR 51\n\nII. THE MARKET-PLACE 54\n\n"
        f"III. THE RECOGNITION 68\n\n\n\nI.\n\n{ALICE_1}\n\nII.\n\n{ALICE_2}\n\nIII.\n\n{ALICE_3}\n"
    )

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["CONTENTS", "I.", "II.", "III."]
    assert paragraphs_of(book)[1:] == [[ALICE_1], [ALICE_2], [ALICE_3]]


# Laid out as Project Gutenberg's Adventures of Huckleberry Finn (pg76.txt) is: each entry has
# a synopsis under it, some of it on lines too long to be titles.
HUCKLEBERRY_FINN_WITH_CONTENTS = f"""CONTENTS.

CHAPTER I.
Civilizing Huck.—Miss Watson.—Tom Sawyer Waits.

CHAPTER II.
The Boys Escape Jim.—Torn Sawyer’s Gang.—Deep-laid Plans.

CHAPTER III.
Sleeping in the Woods.—Raising the Dead.—Exploring the Island.—Finding
Jim.—Jim’s Escape.—Signs.—Balum.

CHAPTER THE LAST.
Out of Bondage.—Paying the Captive.—Yours Truly, Huck Finn.




{_wrap(ISHMAEL, 72)}

THE AUTHOR.




CHAPTER I.


{_wrap(ALICE_1, 72)}


CHAPTER II.


{_wrap(ALICE_2, 72)}


CHAPTER III.


{_wrap(ALICE_3, 72)}


CHAPTER THE LAST.


{_wrap(ISHMAEL, 72)}
"""

# Laid out as Project Gutenberg's Don Quixote (pg996.txt) is: titles straight after the number,
# wrapped onto lines of their own.
DON_QUIXOTE_WITH_CONTENTS = f"""CONTENTS VOLUME I


INTRODUCTION

CHAPTER I WHICH TREATS OF THE CHARACTER AND
PURSUITS OF THE FAMOUS GENTLEMAN DON QUIXOTE OF LA MANCHA

CHAPTER II WHICH TREATS OF THE FIRST SALLY THE INGENIOUS
DON QUIXOTE MADE FROM HOME

CHAPTER III
WHEREIN IS RELATED THE DROLL WAY IN WHICH DON QUIXOTE HAD HIMSELF DUBBED A
KNIGHT

CHAPTER IV OF WHAT HAPPENED TO OUR
KNIGHT WHEN HE LEFT THE INN




INTRODUCTION

{_wrap(ISHMAEL, 72)}




CHAPTER I.
WHICH TREATS OF THE CHARACTER AND PURSUITS OF THE FAMOUS GENTLEMAN DON
QUIXOTE OF LA MANCHA


{_wrap(ALICE_1, 72)}


CHAPTER II.
WHICH TREATS OF THE FIRST SALLY THE INGENIOUS DON QUIXOTE MADE FROM HOME


{_wrap(ALICE_2, 72)}


CHAPTER III.
WHEREIN IS RELATED THE DROLL WAY IN WHICH DON QUIXOTE HAD HIMSELF DUBBED A
KNIGHT


{_wrap(ALICE_3, 72)}


CHAPTER IV.
OF WHAT HAPPENED TO OUR KNIGHT WHEN HE LEFT THE INN


{_wrap(ISHMAEL, 72)}
"""

# Laid out as Project Gutenberg's Notes from the Underground (pg600.txt) is: each part's
# entry is followed by its chapters' bare numerals.
UNDERGROUND_WITH_CONTENTS = f"""Notes from the Underground

by Fyodor Dostoyevsky


Contents

 NOTES FROM THE UNDERGROUND

 PART I Underground
 I
 II

 PART II À Propos of the Wet Snow
 I
 II




NOTES FROM THE UNDERGROUND
A NOVEL




PART I
Underground


I

{_wrap(ALICE_1, 72)}


II

{_wrap(ALICE_2, 72)}




PART II
À Propos of the Wet Snow


I

{_wrap(ALICE_3, 72)}


II

{_wrap(ISHMAEL, 72)}
"""


@pytest.mark.parametrize(
    ("text", "titles", "in_chapter", "listed"),
    [
        (
            HUCKLEBERRY_FINN_WITH_CONTENTS,
            ["CONTENTS.", "", "CHAPTER I.", "CHAPTER II.", "CHAPTER III.", "CHAPTER THE LAST."],
            0,
            "CHAPTER I. Civilizing Huck.\u2014Miss Watson.\u2014Tom Sawyer Waits. CHAPTER II. The "
            "Boys Escape Jim.\u2014Torn Sawyer\u2019s Gang.\u2014Deep-laid Plans. CHAPTER III. "
            "Sleeping in the Woods.\u2014Raising the Dead.\u2014Exploring the Island.\u2014Finding "
            "Jim.\u2014Jim\u2019s Escape.\u2014Signs.\u2014Balum. CHAPTER THE LAST. Out of "
            "Bondage.\u2014Paying the Captive.\u2014Yours Truly, Huck Finn.",
        ),
        (
            DON_QUIXOTE_WITH_CONTENTS,
            ["", "CHAPTER I.", "CHAPTER II.", "CHAPTER III.", "CHAPTER IV."],
            0,
            "CHAPTER I WHICH TREATS OF THE CHARACTER AND PURSUITS OF THE FAMOUS GENTLEMAN DON "
            "QUIXOTE OF LA MANCHA CHAPTER II WHICH TREATS OF THE FIRST SALLY THE INGENIOUS DON "
            "QUIXOTE MADE FROM HOME CHAPTER III WHEREIN IS RELATED THE DROLL WAY IN WHICH DON "
            "QUIXOTE HAD HIMSELF DUBBED A KNIGHT CHAPTER IV OF WHAT HAPPENED TO OUR KNIGHT WHEN "
            "HE LEFT THE INN",
        ),
        (
            UNDERGROUND_WITH_CONTENTS,
            ["", "Contents", "", "PART I", "PART II"],
            1,
            "NOTES FROM THE UNDERGROUND PART I Underground I II PART II \u00c0 Propos of the Wet "
            "Snow I II",
        ),
    ],
    ids=["synopses", "wrapped titles", "parts and numerals"],
)
def test_contents_entries_with_text_under_them_start_no_chapters(
    tmp_path: Path, text: str, titles: list[str], in_chapter: int, listed: str
) -> None:
    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == titles
    # The whole list is one paragraph, and nothing after it is filed under its last entry.
    assert listed in paragraphs_of(book)[in_chapter]
    assert sum(listed in chapter for chapter in paragraphs_of(book)) == 1
    assert paragraphs_of(book)[-1][-1] == ISHMAEL
    _assert_no_words_lost(text, book)


# --- Numbered stories ----------------------------------------------------------------------------

# Laid out as Project Gutenberg's The Adventures of Sherlock Holmes (pg1661.txt) is: each story
# is "I. A TITLE", and its parts are bare numerals.
SHERLOCK_WITH_CONTENTS = f"""The Adventures of Sherlock Holmes

Contents

   I.     A Scandal in Bohemia
   II.    The Red-Headed League
   III.   A Case of Identity




I. A SCANDAL IN BOHEMIA


I.

{_wrap(ALICE_1)}

II.

{_wrap(ALICE_2)}




II. THE RED-HEADED LEAGUE


{_wrap(ALICE_3)}




III. A CASE OF IDENTITY


{_wrap(ISHMAEL)}
"""


def test_stories_headed_by_a_roman_numeral_and_a_title_are_chapters(tmp_path: Path) -> None:
    book = read_txt(_write(tmp_path, SHERLOCK_WITH_CONTENTS))

    assert titles_of(book) == [
        "",
        "Contents",
        "I. A SCANDAL IN BOHEMIA",
        "II. THE RED-HEADED LEAGUE",
        "III. A CASE OF IDENTITY",
    ]
    # The bare numerals are parts of the first story, not chapters of their own.
    assert paragraphs_of(book)[2:] == [["I.", ALICE_1, "II.", ALICE_2], [ALICE_3], [ISHMAEL]]
    assert clean(book).matter[1:] == (Matter.CONTENTS, None, None, None)
    _assert_no_words_lost(SHERLOCK_WITH_CONTENTS, book)


@pytest.mark.parametrize(
    "line",
    [
        "I. A SCANDAL IN BOHEMIA",  # one alone could be anything
        "D. APPLETON AND COMPANY",  # a publisher, not chapter 500
        "C. S. Lewis",  # initials
    ],
)
def test_a_lone_roman_numeral_and_title_is_not_a_chapter(tmp_path: Path, line: str) -> None:
    book = read_txt(_write(tmp_path, f"{ALICE_1}\n\n{line}\n\n{ALICE_2}\n", "story.txt"))

    assert titles_of(book) == ["story"]
    assert paragraphs_of(book) == [[ALICE_1, line, ALICE_2]]


@pytest.mark.parametrize(
    "title",
    [
        "STAVE ONE",
        "LETTER IV",
        "Chapter One Hundred and Five",
        "CHAPTER I THERE IS NO ONE LEFT",
        "I. A SCANDAL IN BOHEMIA",
    ],
)
def test_cleanup_knows_chapters_the_reader_finds_are_numbered(title: str) -> None:
    # Cleanup looks for front matter before the first numbered chapter, so it must know them.
    assert is_numbered_chapter(title)


# --- Hyphens at line ends --------------------------------------------------------------------


def test_a_word_hyphenated_at_a_line_end_is_joined_if_the_book_spells_it_whole(
    tmp_path: Path,
) -> None:
    text = (
        "CHAPTER I.\n\nShe had saved sixty-two pen-\nnies, one and two at a time, by bull-\n"
        "dozing the grocer and the vege-\ntable man and the butcher until her cheeks burned\n"
        "with the silent imputation of parsimony that such close dealing im-\nplied. Twenty-\n"
        "one of them were Anglo-\nSaxon in their spirit--\nor so she said.\n\n"
        "PENNIES saved by bulldozing a vegetable man, she implied, are pennies earned.\n"
    )

    book = read_txt(_write(tmp_path, text))

    assert paragraphs_of(book) == [
        [
            "She had saved sixty-two pennies, one and two at a time, by bulldozing the grocer "
            "and the vegetable man and the butcher until her cheeks burned with the silent "
            "imputation of parsimony that such close dealing implied. Twenty-one of them were "
            "Anglo-Saxon in their spirit--or so she said.",
            "PENNIES saved by bulldozing a vegetable man, she implied, are pennies earned.",
        ]
    ]
    _assert_no_words_lost(text, book)


@pytest.mark.parametrize(
    ("wrapped", "joined"),
    [
        # Project Gutenberg's transcribers rejoin words split at line ends, so the hyphens left
        # there are real: these are from its Iliad, Leaves of Grass and Wealth of Nations.
        ("all her sea-\nnymphs to comfort him", "all her sea-nymphs to comfort him"),
        ("silent all those century-\nbaffling tombs", "silent all those century-baffling tombs"),
        ("the money-\nshops opening", "the money-shops opening"),
        ("one bushel and one-\nfourth of a bushel", "one bushel and one-fourth of a bushel"),
    ],
)
def test_a_hyphen_at_a_line_end_stays_if_the_book_never_spells_the_word_whole(
    tmp_path: Path, wrapped: str, joined: str
) -> None:
    text = f"CHAPTER I.\n\nThey saw {wrapped} at last.\n"

    book = read_txt(_write(tmp_path, text))

    assert paragraphs_of(book) == [[f"They saw {joined} at last."]]


# --- Titles named by a contents list ------------------------------------------------------

GOLDEN_BIRD = (
    "A certain king had a beautiful garden, and in the garden stood a tree which bore golden "
    "apples. These apples were always counted, and about the time when they began to grow ripe "
    "it was found that every night one of them was gone. The king became very angry at this, "
    "and ordered the gardener to keep watch all night under the tree. The gardener set his "
    "eldest son to watch; but about twelve o\u2019clock he fell asleep, and in the morning "
    "another of the apples was missing. Then the second son was ordered to watch; and at "
    "midnight he too fell asleep, and in the morning another apple was gone."
)
HANS_IN_LUCK = (
    "Some men are born to good luck: all they do or try to do comes right--all that falls to "
    "them is so much gain--all their geese are swans."
)
JORINDA = (
    "There was once an old castle, that stood in the middle of a deep gloomy wood, and in the "
    "castle lived an old fairy."
)
NUTS = (
    "‘The nuts are quite ripe now,’ said Chanticleer to his wife Partlet, ‘suppose "
    "we go together to the mountains, and eat as many as we can.’"
)
KORBES = (
    "Another day, Chanticleer and Partlet wished to ride out together; so Chanticleer built a "
    "handsome carriage with four red wheels."
)
JUNIPER = (
    "Long, long ago, some two thousand years or so, there lived a rich man with a good and "
    "beautiful wife."
)
FIRST_STORY = (
    "There was once upon a time an old fox with nine tails, who believed that his wife was not "
    "faithful to him, and wished to put her to the test."
)

# Laid out as Project Gutenberg's Grimms' Fairy Tales (pg2591.txt): a "CONTENTS:" list of
# titles with no numbers, two parts of a story indented under it, an entry the book misprints
# in lowercase (and whose words a song in the story repeats), a book title between the list
# and the first story, and a story whose two parts are listed as entries of their own.
GRIMM = f"""Grimms’ Fairy Tales

By Jacob Grimm and Wilhelm Grimm



CONTENTS:

     THE GOLDEN BIRD
     HANS IN LUCK
     JORINDA AND JORINDEL
     THE ADVENTURES OF CHANTICLEER AND PARTLET
       1. HOW THEY WENT TO THE MOUNTAINS TO EAT NUTS
       2. HOW CHANTICLEER AND PARTLET WENT TO VISIT MR KORBES
     THE JUNIPER-TREE
     the juniper-tree.
     THE WEDDING OF MRS FOX
     FIRST STORY
     SECOND STORY




THE BROTHERS GRIMM FAIRY TALES




THE GOLDEN BIRD


{_wrap(GOLDEN_BIRD, 70)}




HANS IN LUCK


{_wrap(HANS_IN_LUCK, 70)}




JORINDA AND JORINDEL


{_wrap(JORINDA, 70)}




THE ADVENTURES OF CHANTICLEER AND PARTLET


1. HOW THEY WENT TO THE MOUNTAINS TO EAT NUTS

{_wrap(NUTS, 70)}

2. HOW CHANTICLEER AND PARTLET WENT TO VISIT MR KORBES

{_wrap(KORBES, 70)}




THE JUNIPER-TREE


{_wrap(JUNIPER, 70)}

  Underneath

And now only five,

  the juniper-tree.

And now only one.




THE WEDDING OF MRS FOX


FIRST STORY

{_wrap(FIRST_STORY, 70)}

SECOND STORY

{_wrap(KORBES, 70)}
"""


def test_titles_a_contents_list_names_start_chapters(tmp_path: Path) -> None:
    book = read_txt(_write(tmp_path, GRIMM))

    assert titles_of(book) == [
        "",
        "CONTENTS:",
        "",
        "THE GOLDEN BIRD",
        "HANS IN LUCK",
        "JORINDA AND JORINDEL",
        "THE ADVENTURES OF CHANTICLEER AND PARTLET",
        "THE JUNIPER-TREE",
        "THE WEDDING OF MRS FOX",
        "FIRST STORY",
        "SECOND STORY",
    ]
    assert paragraphs_of(book)[3:8] == [
        [GOLDEN_BIRD],
        [HANS_IN_LUCK],
        [JORINDA],
        # The parts indented under a story in the list are part of its chapter.
        [
            "1. HOW THEY WENT TO THE MOUNTAINS TO EAT NUTS",
            NUTS,
            "2. HOW CHANTICLEER AND PARTLET WENT TO VISIT MR KORBES",
            KORBES,
        ],
        # The misprinted lowercase entry starts no chapter in the middle of the song.
        [JUNIPER, "Underneath", "And now only five,", "the juniper-tree.", "And now only one."],
    ]
    _assert_no_words_lost(GRIMM, book)


def test_cleanup_skips_the_title_page_and_contents_of_titled_stories(tmp_path: Path) -> None:
    result = clean(read_txt(_write(tmp_path, GRIMM)))

    # The line over the first story isn't the book's title ("Grimms' Fairy Tales"), so
    # cleanup reads it as the heading over the stories.
    assert result.matter[:4] == (Matter.FRONT, Matter.CONTENTS, None, None)
    assert [result.book.chapters[i].title for i in result.kept][:3] == [
        "",
        "THE GOLDEN BIRD",
        "HANS IN LUCK",
    ]
    spoken = " ".join(p for i in result.kept for p in result.book.chapters[i].paragraphs)
    assert "CONTENTS" not in spoken and "Jacob Grimm" not in spoken


# Laid out as Project Gutenberg's Jekyll and Hyde (pg43.txt): two blank lines under
# "Contents", one between entries, and two after the list.
JEKYLL = f"""The Strange Case Of Dr. Jekyll And Mr. Hyde

by Robert Louis Stevenson


Contents


 STORY OF THE DOOR

 SEARCH FOR MR. HYDE

 DR. LANYON’S NARRATIVE


STORY OF THE DOOR

{_wrap(GOLDEN_BIRD, 70)}

SEARCH FOR MR. HYDE

{_wrap(ALICE_2, 70)}

DR. LANYON’S NARRATIVE

{_wrap(ALICE_3, 70)}
"""

# Laid out as Project Gutenberg's Dubliners (pg2814.txt): entries in title case, headings in
# capitals, and a story that prints its own title as a newspaper headline. A later title
# stands alone in an earlier story, and another is a line of dialogue.
DUBLINERS = f"""DUBLINERS

by James Joyce


Contents

 Clay
 A Painful Case
 Grace




CLAY


{_wrap(GOLDEN_BIRD, 70)}

GRACE

{_wrap(ALICE_3, 70)}




A PAINFUL CASE


{_wrap(ISHMAEL, 70)}

     A PAINFUL CASE

{_wrap(ALICE_1, 70)}

\u201cGrace!\u201d

{_wrap(ALICE_2, 70)}




GRACE


{_wrap(HANS_IN_LUCK, 70)}
"""


# Laid out as Project Gutenberg's The Jungle Book (pg236.txt): two stories titled in
# quotation marks, in the list and over the story, each with a song indented under it in the
# list. A later title said in quotation marks in a story isn't its heading.
JUNGLE_BOOK = f"""THE JUNGLE BOOK

By Rudyard Kipling



Contents

     Mowgli\u2019s Brothers
     Road-Song of the Bandar-Log
     \u201cTiger! Tiger!\u201d
      Mowgli\u2019s Song
     The White Seal
     Lukannon
     \u201cRikki-Tikki-Tavi\u201d
      Darzee\u2019s Chant




Mowgli\u2019s Brothers

{_wrap(GOLDEN_BIRD, 70)}



Road-Song of the Bandar-Log

{_wrap(HANS_IN_LUCK, 70)}



\u201cTiger! Tiger!\u201d

{_wrap(JORINDA, 70)}

Mowgli\u2019s Song

{_wrap(NUTS, 70)}



The White Seal

{_wrap(KORBES, 70)}

\u201cLukannon!\u201d

{_wrap(JUNIPER, 70)}



Lukannon

{_wrap(FIRST_STORY, 70)}



\u201cRikki-Tikki-Tavi\u201d

{_wrap(ALICE_1, 70)}

Darzee\u2019s Chant

{_wrap(ALICE_2, 70)}
"""


@pytest.mark.parametrize(
    ("text", "titles"),
    [
        pytest.param(
            JEKYLL,
            ["", "Contents", "STORY OF THE DOOR", "SEARCH FOR MR. HYDE", "DR. LANYON’S NARRATIVE"],
            id="jekyll",
        ),
        # Each title is looked for after the heading of the one before it, and a line in
        # quotation marks isn't the heading of a title without them, so the stories start at
        # their own headings.
        pytest.param(
            DUBLINERS, ["", "Contents", "CLAY", "A PAINFUL CASE", "GRACE"], id="dubliners"
        ),
        # A title in quotation marks is found in them, and the song indented under it in the
        # list is part of its story. The last one's song is part of the list, not a section.
        pytest.param(
            JUNGLE_BOOK,
            [
                "",
                "Contents",
                "Mowgli\u2019s Brothers",
                "Road-Song of the Bandar-Log",
                "\u201cTiger! Tiger!\u201d",
                "The White Seal",
                "Lukannon",
                "\u201cRikki-Tikki-Tavi\u201d",
            ],
            id="jungle-book",
        ),
    ],
)
def test_titled_stories_start_where_the_contents_list_says(
    tmp_path: Path, text: str, titles: list[str]
) -> None:
    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == titles
    assert clean(book).matter[:2] == (Matter.FRONT, Matter.CONTENTS)
    _assert_no_words_lost(text, book)


def test_a_contents_list_with_a_page_number_after_each_title(tmp_path: Path) -> None:
    text = (
        "CONTENTS\n\nTHE GOLDEN BIRD .......... 1\nHANS IN LUCK .......... 9\n\n\n"
        f"THE GOLDEN BIRD\n\n{GOLDEN_BIRD}\n\nHANS IN LUCK\n\n{HANS_IN_LUCK}\n"
    )

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["CONTENTS", "THE GOLDEN BIRD", "HANS IN LUCK"]
    _assert_no_words_lost(text, book)


@pytest.mark.parametrize(
    "text",
    [
        # The titles are never headings of their own in the text.
        "Contents\n\nThe Golden Bird\nHans in Luck\n\n\n"
        f"{GOLDEN_BIRD} The Golden Bird.\n\n{HANS_IN_LUCK} Hans in Luck.\n",
        # Only one of three is.
        "Contents\n\nThe Golden Bird\nHans in Luck\nJorinda\n\n\n"
        f"THE GOLDEN BIRD\n\n{GOLDEN_BIRD}\n\n{HANS_IN_LUCK}\n",
        # A "Contents" line with no list under it.
        f"Contents\n\n\n{GOLDEN_BIRD}\n\nTHE GOLDEN BIRD\n\n{HANS_IN_LUCK}\n",
    ],
)
def test_a_contents_list_that_names_no_headings_leaves_the_book_one_chapter(
    tmp_path: Path, text: str
) -> None:
    book = read_txt(_write(tmp_path, text, "tales.txt"))

    assert titles_of(book) == ["tales"]
    _assert_no_words_lost(f"tales {text}", book)


# Laid out as Project Gutenberg's Hamlet (pg1524.txt): a list of acts and scenes, then the
# cast under "Dramatis Personæ", with no heading of the list's before the first act.
HAMLET = """THE TRAGEDY OF HAMLET, PRINCE OF DENMARK

by William Shakespeare




Contents

 ACT I
 Scene I. Elsinore. A platform before the Castle
 Scene II. Elsinore. A room of state in the Castle

 ACT II
 Scene I. A room in Polonius’s house




Dramatis Personæ

HAMLET, Prince of Denmark
CLAUDIUS, King of Denmark, Hamlet’s uncle
POLONIUS, Lord Chamberlain
OPHELIA, Daughter to Polonius
Lords, Ladies, Officers, Soldiers, Sailors, Messengers, and Attendants

SCENE. Elsinore.




ACT I

SCENE I. Elsinore. A platform before the Castle.


Enter Francisco and Barnardo, two sentinels.

BARNARDO.
Who’s there?

FRANCISCO.
Nay, answer me. Stand and unfold yourself.



SCENE II. Elsinore. A room of state in the Castle.


Enter Claudius King of Denmark, Gertrude the Queen, Hamlet, Polonius and Laertes.

KING.
Though yet of Hamlet our dear brother’s death
The memory be green.




ACT II

SCENE I. A room in Polonius’s house.


Enter Polonius and Reynaldo.

POLONIUS.
Give him this money and these notes, Reynaldo.
"""


def test_the_cast_before_the_first_act_is_a_section_that_is_read(tmp_path: Path) -> None:
    """The cast is author text. Untitled, it would be short front matter to cleanup, so the
    line standing alone over it titles it, as the play's EPUB does, and it's read."""
    book = read_txt(_write(tmp_path, HAMLET))
    result = clean(book)

    assert titles_of(book) == [
        "",
        "Contents",
        "Dramatis Personæ",
        "ACT I",
        "SCENE I. Elsinore. A platform before the Castle.",
        "SCENE II. Elsinore. A room of state in the Castle.",
        "ACT II",
        "SCENE I. A room in Polonius’s house.",
    ]
    assert book.chapters[2].paragraphs[0].startswith("HAMLET, Prince of Denmark CLAUDIUS")
    assert result.matter[:4] == (Matter.FRONT, Matter.CONTENTS, None, None)
    assert result.kept[:2] == [2, 3]  # the cast, and the first act like the others
    spoken = " ".join(
        chunk.text for chapter in plan_chunks(result.book, 400, result.kept) for chunk in chapter
    )
    assert "Dramatis Person" in spoken
    assert "POLONIUS, Lord Chamberlain OPHELIA, Daughter to Polonius" in spoken
    assert "SCENE. Elsinore." in spoken
    _assert_no_words_lost(HAMLET, book)


def _opening_then_titles(opening: str) -> str:
    """A list of titles, then ``opening``, then the stories it names."""
    return (
        "Contents\n\n The Golden Bird\n Hans in Luck\n\n\n\n"
        f"{opening}\n\n\n\nTHE GOLDEN BIRD\n\n{GOLDEN_BIRD}\n\nHANS IN LUCK\n\n{HANS_IN_LUCK}\n"
    )


@pytest.mark.parametrize(
    ("opening", "title"),
    [
        pytest.param(
            "Dramatis Personæ\n\nHAMLET, Prince of Denmark\nPOLONIUS, Lord Chamberlain",
            "Dramatis Personæ",
            id="cast",
        ),
        pytest.param(
            "_Dramatis Personæ_\n\nHAMLET, Prince of Denmark", "Dramatis Personæ", id="italics"
        ),
    ],
)
def test_text_before_the_first_title_is_titled_by_a_line_standing_alone_over_it(
    tmp_path: Path, opening: str, title: str
) -> None:
    text = _opening_then_titles(opening)

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["Contents", title, "THE GOLDEN BIRD", "HANS IN LUCK"]
    _assert_no_words_lost(text, book)


@pytest.mark.parametrize(
    ("opening", "joined"),
    [
        # Walden's epigraph runs over lines, so no line of it stands alone.
        pytest.param(
            '    _"I do not propose to write an ode to dejection, but to brag as\n'
            "    lustily as chanticleer in the morning, standing on his roost,\n"
            '    if only to wake my neighbors up."_',
            False,
            id="epigraph",
        ),
        # A line in quotation marks is an epigraph, not a title.
        pytest.param(
            '"I do not propose to write an ode to dejection."\n\nHenry David Thoreau',
            False,
            id="quoted-line",
        ),
        # Poe's redactor's note.
        pytest.param(
            "[Redactor\u2019s Note\u2014Some endnotes are by Poe and some were added by\n"
            "Griswold. In this volume the notes are at the end.]",
            False,
            id="note",
        ),
        pytest.param("[Illustration]\n\nThe golden bird in its cage.", False, id="illustration"),
        pytest.param("these are the tales\n\nThe Golden Bird is first.", False, id="lowercase"),
        # A numbered title would change how cleanup reads the whole book, so it titles
        # nothing.
        pytest.param("IV.\n\nThe golden bird in its cage.", False, id="numbered"),
        # A title cleanup takes for front matter could get the section skipped by itself.
        # Untitled, cleanup still takes a copyright notice or a dedication for front matter.
        pytest.param(
            "Copyright, 1905, by Charles Scribner\u2019s Sons\n\nAll rights reserved.",
            True,
            id="copyright",
        ),
        pytest.param("DEDICATION\n\nTo my mother.", True, id="dedication"),
    ],
)
def test_short_untitled_text_before_the_first_title_is_read(
    tmp_path: Path, opening: str, joined: bool
) -> None:
    """The text between the list and the first title could be an epigraph, a note or a first
    poem whose heading wasn't found. Cleanup reads short untitled text unless its text says
    it's front matter, so that text is a section of its own. When cleanup would skip it, it
    isn't: the first story's section starts with it, and the story's heading stays a line
    where it was printed. Either way, all of it is read."""
    text = _opening_then_titles(opening)

    book = read_txt(_write(tmp_path, text))
    result = clean(book)

    if joined:
        assert titles_of(book) == ["Contents", "", "HANS IN LUCK"]
        assert book.chapters[1].paragraphs[-2:] == ("THE GOLDEN BIRD", GOLDEN_BIRD)
        assert result.matter == (Matter.CONTENTS, None, None)
        assert result.book.chapters[1].paragraphs[-2:] == ("THE GOLDEN BIRD", GOLDEN_BIRD)
    else:
        assert titles_of(book) == ["Contents", "", "THE GOLDEN BIRD", "HANS IN LUCK"]
        assert result.matter == (Matter.CONTENTS, None, None, None)
        assert result.book.chapters[2].paragraphs == (GOLDEN_BIRD,)
    spoken = _letters(_spoken(text, tmp_path))
    assert _letters(" ".join(result.book.chapters[1].paragraphs)) in spoken
    assert _letters(GOLDEN_BIRD) in spoken
    _assert_no_words_lost(text, book)


def _spoken(text: str, tmp_path: Path) -> str:
    """What cleanup keeps of a TXT book: its kept sections' titles and paragraphs."""
    result = clean(read_txt(_write(tmp_path, text)))
    return " ".join(
        part
        for index in result.kept
        for part in (
            result.book.chapters[index].title,
            *result.book.chapters[index].paragraphs,
        )
    )


PREFACE = f"{GOLDEN_BIRD} {ALICE_1} {ALICE_2}"  # 223 words


@pytest.mark.parametrize(
    "line",
    [
        "Copyright, 1905, by Charles Scribner\u2019s Sons",
        "Copyright 1905 by Charles Scribner\u2019s Sons",  # a notice to cleanup
        "IMPRINT",
    ],
)
def test_a_copyright_line_over_a_long_preface_doesnt_title_it(tmp_path: Path, line: str) -> None:
    """The review's case: a line cleanup takes for a copyright page's title, standing alone
    between a list of titles and a long preface. As the section's title, it would get the
    preface skipped. Untitled, the section is judged by its text, and the preface is read."""
    text = (
        "GRIMM\u2019S FAIRY TALES\n\n\nCONTENTS:\n\nTHE GOLDEN BIRD\nHANS IN LUCK\nTHE WOLF"
        f"\n\n\n\n{line}\n\n{_wrap(PREFACE, 70)}\n\n\n\n"
        f"THE GOLDEN BIRD\n\n{_wrap(GOLDEN_BIRD, 70)}\n\n\n\n"
        f"HANS IN LUCK\n\n{_wrap(HANS_IN_LUCK, 70)}\n\n\n\nTHE WOLF\n\n{_wrap(JORINDA, 70)}\n"
    )

    book = read_txt(_write(tmp_path, text))
    result = clean(book)

    assert titles_of(book) == ["", "CONTENTS:", "", "THE GOLDEN BIRD", "HANS IN LUCK", "THE WOLF"]
    assert book.chapters[2].paragraphs == (line, PREFACE)
    # With no "Title:" header and no author's line, cleanup can't tell the title page's one
    # line is the book's title, so it reads it.
    assert result.matter[:3] == (None, Matter.CONTENTS, None)
    assert PREFACE in _spoken(text, tmp_path)
    _assert_no_words_lost(text, book)


# Essays whose titles have words cleanup takes for front or back matter by: a copyright
# page's, an "Also by" list's and a preview's. Each is an essay of the book. The diary
# excerpt is much shorter than the essays before it, as a preview of another book is.
ESSAYS = f"""ESSAYS

by A. Writer


Contents

 The Law of Copyright
 The Golden Bird
 Hans in Luck
 An Excerpt from My Diary
 Jorinda
 Books by the Fire
 Index




THE LAW OF COPYRIGHT

{_wrap(PREFACE, 70)}


THE GOLDEN BIRD

{_wrap(PREFACE, 70)}


HANS IN LUCK

{_wrap(PREFACE, 70)}


AN EXCERPT FROM MY DIARY

{_wrap(ALICE_3, 70)}


JORINDA

{_wrap(JORINDA, 70)}


BOOKS BY THE FIRE

{_wrap(ISHMAEL, 70)}


INDEX

Birds, golden, 1, 9. Diary, 12. Fire, books by the, 17.
"""


def test_a_title_cleanup_could_skip_a_story_by_starts_no_section(tmp_path: Path) -> None:
    """As sections of their own, near the start or the end of the book, cleanup would skip
    "The Law of Copyright" as a copyright page, "Books by the Fire" as an "Also by" list,
    and "An Excerpt from My Diary" as a preview of another book, with every section after it.
    Each stays a line of the section before, so all of them are read. "INDEX" is only the
    name of an index, so it's a section, and cleanup skips it."""
    book = read_txt(_write(tmp_path, ESSAYS))
    result = clean(book)

    assert titles_of(book) == [
        "",
        "Contents",
        "",
        "THE GOLDEN BIRD",
        "HANS IN LUCK",
        "JORINDA",
        "INDEX",
    ]
    assert paragraphs_of(book)[2:6] == [
        ["THE LAW OF COPYRIGHT", PREFACE],
        [PREFACE],
        [PREFACE, "AN EXCERPT FROM MY DIARY", ALICE_3],
        [JORINDA, "BOOKS BY THE FIRE", ISHMAEL],
    ]
    assert result.matter == (Matter.FRONT, Matter.CONTENTS, None, None, None, None, Matter.INDEX)
    spoken = _spoken(ESSAYS, tmp_path)
    assert spoken.count(PREFACE) == 3
    for essay in (ALICE_3, JORINDA, ISHMAEL):
        assert essay in spoken
    _assert_no_words_lost(ESSAYS, book)


# Blake's Songs of Innocence (1789).
THE_SHEPHERD = (
    "How sweet is the Shepherd\u2019s sweet lot!\nFrom the morn to the evening he strays;\n"
    "He shall follow his sheep all the day,\nAnd his tongue shall be filled with praise.\n\n"
    "For he hears the lamb\u2019s innocent call,\nAnd he hears the ewe\u2019s tender reply;\n"
    "He is watchful while they are in peace,\nFor they know when their Shepherd is nigh."
)
INFANT_JOY = (
    "I have no name:\nI am but two days old.\nWhat shall I call thee?\nI happy am,\n"
    "Joy is my name.\nSweet joy befall thee!\n\nPretty joy!\nSweet joy, but two days old.\n"
    "Sweet joy I call thee:\nThou dost smile,\nI sing the while;\nSweet joy befall thee!"
)


def _stanzas(poem: str) -> list[str]:
    return [" ".join(stanza.split("\n")) for stanza in poem.split("\n\n")]


def _poems(header: str, entries: Sequence[str], bodies: Sequence[str], end: str = "") -> str:
    """A Gutenberg book of poems: a title page, a list of titles, and each poem under its
    title (``bodies`` hold the title line or lines too), then ``end``."""
    listed = "\n".join(f"  {entry}" for entry in entries)
    poems = "\n\n\n\n".join(bodies)
    return (
        f"{header}\n\n*** START OF THE PROJECT GUTENBERG EBOOK POEMS ***\n\n"
        f"POEMS\n\nby A. Poet\n\n\n\nCONTENTS\n\n{listed}\n\n\n\n{poems}\n{end}"
    )


def test_a_short_first_poem_titled_like_the_book_is_read(tmp_path: Path) -> None:
    """The review's first case: in "The Lake Swans and Other Poems", the 61-word title poem
    comes first. Its title is part of the book's, but it holds lines of the book's own, so
    cleanup doesn't take it for a title page. It's a section of its own, and read."""
    text = _poems(
        "Title: The Lake Swans and Other Poems",
        ["The Lake Swans", "The Old Mill", "Evening"],
        [
            f"THE LAKE SWANS\n\n{THE_SHEPHERD}",
            f"THE OLD MILL\n\n{PREFACE}",
            f"EVENING\n\n{PREFACE}",
        ],
    )
    book = read_txt(_write(tmp_path, text))
    result = clean(book)

    assert titles_of(book) == ["", "CONTENTS", "THE LAKE SWANS", "THE OLD MILL", "EVENING"]
    assert paragraphs_of(book)[2] == _stanzas(THE_SHEPHERD)
    assert result.matter == (Matter.FRONT, Matter.CONTENTS, None, None, None)
    spoken = _spoken(text, tmp_path)
    for stanza in _stanzas(THE_SHEPHERD):
        assert stanza in spoken
    assert spoken.count(PREFACE) == 2
    _assert_no_words_lost(text.split("***")[-1], book)


def test_a_short_last_poem_over_a_copyright_line_is_read(tmp_path: Path) -> None:
    """The review's second case: the last poem, in two stanzas, is followed by the book's
    copyright line. As a section of its own, cleanup would take it for a copyright page and
    skip it. So it joins the poem before it, and all of it is read, the line too, as the
    book read as one chapter would."""
    copyright_line = "Copyright, 1916, by the Author. All rights reserved."
    text = _poems(
        "Title: Field Songs",
        ["The Old Mill", "Evening", "Swans at Dusk"],
        [
            f"THE OLD MILL\n\n{PREFACE}",
            f"EVENING\n\n{THE_SHEPHERD}",
            f"SWANS AT DUSK\n\n{INFANT_JOY}",
        ],
        end=f"\n\n\n{copyright_line}\n",
    )
    book = read_txt(_write(tmp_path, text))
    result = clean(book)

    assert all(kind in (Matter.FRONT, Matter.CONTENTS) for kind in result.matter[:2])
    assert result.matter[2:] == (None,) * (len(result.matter) - 2)
    spoken = _spoken(text, tmp_path)
    for stanza in [*_stanzas(THE_SHEPHERD), *_stanzas(INFANT_JOY)]:
        assert stanza in spoken
    assert "SWANS AT DUSK" in spoken
    assert copyright_line in spoken
    _assert_no_words_lost(text.split("***")[-1], book)


def test_two_short_poems_are_read_whole(tmp_path: Path) -> None:
    """Two short poems, the first titled like the book. On its own, the first would be a
    title page to cleanup, so it takes in the second. Then every section would be front
    matter, and cleanup skips none of a book like that."""
    first = " ".join(INFANT_JOY.split()[:20])
    text = _poems(
        "Title: The Lake Swans and Other Poems",
        ["The Lake Swans", "Infant Joy"],
        [f"THE LAKE SWANS\n\n{first}", f"INFANT JOY\n\n{first}"],
    )
    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["", "CONTENTS", "THE LAKE SWANS"]
    assert clean(book).matter == (None, None, None)
    _assert_no_words_lost(text.split("***")[-1], book)


def test_a_book_whose_guesses_dont_settle_is_one_chapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the sections the reader guessed still leave text skipped after its last try, it
    gives them up, and the book is one chapter, read whole, as with no list of titles."""
    monkeypatch.setattr(txt, "_MAX_GUESS_PASSES", 0)

    book = read_txt(_write(tmp_path, GRIMM))

    assert titles_of(book) == ["book"]
    assert clean(book).matter == (None,)
    _assert_no_words_lost(f"book\n\n{GRIMM}", book)  # titled by the file's name


@pytest.mark.parametrize(
    ("first", "title"),
    [
        # Its heading has a line under it, so it isn't found as a heading.
        pytest.param(
            f"THE SHEPHERD\n(From the Engraved Plate)\n\n{THE_SHEPHERD}",
            "THE SHEPHERD",
            id="subtitle",
        ),
        pytest.param(f"THE SHEPHERD\n{THE_SHEPHERD}", "THE SHEPHERD", id="text-under-it"),
        # A title cleanup could skip a poem by starts no section of its own.
        pytest.param(
            f"AN EXCERPT FROM THE SHEPHERD\u2019S DIARY\n\n{THE_SHEPHERD}", "", id="excerpt"
        ),
    ],
)
def test_a_short_first_poem_whose_heading_isnt_found_is_read(
    tmp_path: Path, first: str, title: str
) -> None:
    """The review's case from Blake: the first poem's heading isn't found as one, so the
    poem is the text between the list and the first title found. A line that says a title
    the list names titles it, even with no blank line under it. A title cleanup could skip a
    poem by titles nothing, and cleanup reads the poem untitled, heading and all."""
    entry = first.split("\n")[0].title()
    text = _poems(
        "Title: Songs of Innocence",
        [entry, "Infant Joy", "Night"],
        [first, f"INFANT JOY\n\n{INFANT_JOY}", f"NIGHT\n\n{PREFACE}"],
    )
    book = read_txt(_write(tmp_path, text))
    result = clean(book)

    assert titles_of(book) == ["", "CONTENTS", title, "INFANT JOY", "NIGHT"]
    assert result.matter[:2] == (Matter.FRONT, Matter.CONTENTS)
    assert set(result.matter[2:]) == {None}
    spoken = _spoken(text, tmp_path)
    for stanza in [*_stanzas(THE_SHEPHERD), *_stanzas(INFANT_JOY)]:
        assert stanza in spoken
    _assert_no_words_lost(text.split("***")[-1], book)


def test_a_list_whose_titles_are_all_matter_names_leaves_the_book_one_chapter(
    tmp_path: Path,
) -> None:
    text = (
        "Contents\n\n The Law of Copyright\n Books by the Fire\n\n\n"
        f"THE LAW OF COPYRIGHT\n\n{GOLDEN_BIRD}\n\nBOOKS BY THE FIRE\n\n{ALICE_1}\n"
    )

    book = read_txt(_write(tmp_path, text, "essays.txt"))

    assert titles_of(book) == ["essays"]
    _assert_no_words_lost(f"essays {text}", book)


def _all_spoken(text: str, tmp_path: Path) -> None:
    """Every letter after the Gutenberg header but the title page's and the list's is
    spoken, in order: the book read as one chapter, less what cleanup may skip."""
    book_text = text.split("***")[-1]
    story = book_text[book_text.index("\n\n\n\n", book_text.index("CONTENTS")) :]
    assert _letters(story) in _letters(_spoken(text, tmp_path))


@pytest.mark.parametrize(
    "dedication",
    [
        # The section the list names "DEDICATION" runs on into a poem the list doesn't name.
        pytest.param(f"DEDICATION\n\nTo my mother.\n\n\nPROEM\n\n{THE_SHEPHERD}", id="proem"),
        # The first poem's heading has a line under it, so it isn't found as a heading.
        pytest.param(
            "DEDICATION\n\nTo my friend Thomas Butts.\n\n\n"
            f"THE SHEPHERD\n(From the Engraved Plate)\n\n{THE_SHEPHERD}",
            id="subtitle",
        ),
        # A dedicatory poem of 300 words: cleanup takes a section titled so for front matter
        # up to 400 words.
        pytest.param(f"DEDICATION\n\n{PREFACE}\n\n{_wrap(INFANT_JOY)}", id="long-poem"),
    ],
)
def test_a_section_titled_dedication_is_read_whatever_it_holds(
    tmp_path: Path, dedication: str
) -> None:
    """A section a list names "DEDICATION" runs on to the next title found, so it can hold
    a poem whose heading wasn't found. Cleanup would skip it as front matter, so its
    heading starts no section: it's read with the section before it, all of it."""
    entries = ["Dedication", "The Shepherd", "Infant Joy", "Night"]
    text = _poems(
        "Title: Songs of Innocence",
        entries if "SHEPHERD" in dedication else [entries[0], *entries[2:]],
        [dedication, f"INFANT JOY\n\n{INFANT_JOY}", f"NIGHT\n\n{PREFACE}"],
    )
    book = read_txt(_write(tmp_path, text))
    result = clean(book)

    assert titles_of(book)[:3] == ["", "CONTENTS", ""]
    assert titles_of(book)[-1] == "NIGHT"
    assert book.chapters[2].paragraphs[0] == "DEDICATION"
    assert result.matter[:2] == (Matter.FRONT, Matter.CONTENTS)
    assert set(result.matter[2:]) == {None}
    _all_spoken(text, tmp_path)
    _assert_no_words_lost(text.split("***")[-1], book)


@pytest.mark.parametrize(
    ("header", "poem"),
    [
        pytest.param("Title: The Lake Swans", THE_SHEPHERD, id="one-line-title"),
        # Only the header's first line is the book's title.
        pytest.param(
            "Title: The Lake Swans\n       and Other Poems", THE_SHEPHERD, id="two-line-title"
        ),
        pytest.param(
            "Title: The Lake Swans",
            f"{THE_SHEPHERD}\n\n{' '.join(ISHMAEL.split()[:38])}",
            id="99-words",
        ),
    ],
)
def test_a_short_first_poem_titled_just_like_the_book_is_read(
    tmp_path: Path, header: str, poem: str
) -> None:
    """A title poem whose title is the whole of the book's title, under 100 words. It holds
    lines of the book's own, so cleanup doesn't take it for a half-title page. It's a
    section of its own, and all of it is read."""
    text = _poems(
        header,
        ["The Lake Swans", "The Old Mill", "Evening"],
        [f"THE LAKE SWANS\n\n{poem}", f"THE OLD MILL\n\n{PREFACE}", f"EVENING\n\n{PREFACE}"],
    )
    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["", "CONTENTS", "THE LAKE SWANS", "THE OLD MILL", "EVENING"]
    assert clean(book).matter == (Matter.FRONT, Matter.CONTENTS, None, None, None)
    _all_spoken(text, tmp_path)
    _assert_no_words_lost(text.split("***")[-1], book)


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(
            '"TO SEE A WORLD IN A GRAIN OF SAND, AND A HEAVEN IN A WILD FLOWER."', id="quoted"
        ),
        pytest.param("WHAT THE HEART SAYS, THE HAND WRITES.", id="motto"),
        pytest.param("TO MY MOTHER", id="no-title-words"),
        pytest.param("THE SONGS OF A SHEPHERD BOY ON THE HILL", id="few-title-words"),
    ],
)
def test_a_line_in_capitals_before_the_first_title_is_read_unless_its_the_books_title(
    tmp_path: Path, line: str
) -> None:
    """A lone line in capitals between the list and the first title is a half-title, which
    cleanup may skip, only when it repeats the book's title. An epigraph or a motto in
    capitals is read, as a section of its own."""
    text = _poems(
        "Title: Hill Songs",
        ["The Old Mill", "Evening", "Swans"],
        [
            f"{line}\n\n\n\nTHE OLD MILL\n\n{PREFACE}",
            f"EVENING\n\n{PREFACE}",
            f"SWANS\n\n{PREFACE}",
        ],
    )
    book = read_txt(_write(tmp_path, text))
    result = clean(book)

    assert titles_of(book) == ["", "CONTENTS", "", "THE OLD MILL", "EVENING", "SWANS"]
    assert book.chapters[2].paragraphs == (line,)
    assert result.matter[:2] == (Matter.FRONT, Matter.CONTENTS)
    assert set(result.matter[2:]) == {None}
    assert _letters(line) in _letters(_spoken(text, tmp_path))
    _all_spoken(text, tmp_path)
    _assert_no_words_lost(text.split("***")[-1], book)


@pytest.mark.parametrize(
    ("header", "line", "kind"),
    [
        # Not the book's title word for word, so cleanup reads it as the heading over the
        # stories. It's still a section of its own: the reader would let cleanup skip it.
        pytest.param(
            "Title: Grimms\u2019 Fairy Tales",
            "THE BROTHERS GRIMM FAIRY TALES",
            None,
            id="grimm",
        ),
        pytest.param("Title: Utopia", "UTOPIA", Matter.FRONT, id="utopia"),
        pytest.param("Title: Utopia", "UTOPIA.", Matter.FRONT, id="full-stop"),
        # With no Gutenberg header, the title page's first line is the book's title.
        pytest.param("", "THE BROTHERS GRIMM FAIRY TALES", None, id="no-header"),
    ],
)
def test_a_half_title_before_the_first_title_may_be_skipped(
    tmp_path: Path, header: str, line: str, kind: Matter | None
) -> None:
    title = header.removeprefix("Title: ") or "Grimms\u2019 Fairy Tales"
    text = (
        f"{header}\n\n*** START OF THE PROJECT GUTENBERG EBOOK TALES ***\n\n{title}\n\n"
        "By Jacob Grimm\n\n\n\nCONTENTS\n\n  The Golden Bird\n  Hans in Luck\n\n\n\n"
        f"{line}\n\n\n\nTHE GOLDEN BIRD\n\n{GOLDEN_BIRD}\n\nHANS IN LUCK\n\n{HANS_IN_LUCK}\n"
    )
    book = read_txt(_write(tmp_path, text))
    result = clean(book)

    assert titles_of(book) == ["", "CONTENTS", "", "THE GOLDEN BIRD", "HANS IN LUCK"]
    assert book.chapters[2].paragraphs == (line,)
    assert result.matter == (Matter.FRONT, Matter.CONTENTS, kind, None, None)
    _assert_no_words_lost(text.split("***")[-1], book)


def test_the_books_title_listed_over_the_first_chapter_is_read_after_an_epigraph(
    tmp_path: Path,
) -> None:
    """Laid out as Walden (pg205.txt): the list names the book's title, which stands alone
    over the first chapter, after an epigraph. Cleanup reads the epigraph and keeps looking
    for front matter after it, so it would skip "WALDEN" as a half-title. The title is only
    a matter name, so its heading starts no section: it's read with the epigraph, and
    "Economy" keeps its title."""
    epigraph = (
        '    _"I do not propose to write an ode to dejection, but to brag as\n'
        "    lustily as chanticleer in the morning, standing on his roost,\n"
        '    if only to wake my neighbors up."_'
    )
    story = f"{epigraph}\n\n\n\n\nWALDEN\n\nEconomy\n\n{_wrap(PREFACE, 70)}\n\n\n\nReading\n\n"
    text = (
        "Title: Walden\n\n*** START OF THE PROJECT GUTENBERG EBOOK WALDEN ***\n\n"
        "WALDEN\n\nby Henry David Thoreau\n\n\n"
        "Contents\n\n\n WALDEN\n\n Economy\n Reading\n\n\n\n\n"
        f"{story}{_wrap(PREFACE, 70)}\n"
    )
    book = read_txt(_write(tmp_path, text))
    result = clean(book)

    assert titles_of(book) == ["", "Contents", "", "Economy", "Reading"]
    assert book.chapters[2].paragraphs[-1] == "WALDEN"
    assert result.matter == (Matter.FRONT, Matter.CONTENTS, None, None, None)
    assert _letters(f"{story}{PREFACE}") in _letters(_spoken(text, tmp_path))
    _assert_no_words_lost(text.split("***")[-1], book)


def test_an_index_that_holds_more_than_its_entries_is_read(tmp_path: Path) -> None:
    """An "INDEX" the list names runs to the end of the book. Only one that holds nothing but
    entries may be skipped (the essays above). One with a poem after it, whose heading the
    list doesn't name, joins the section before it, and all of it is read."""
    text = _poems(
        "Title: Field Songs",
        ["The Old Mill", "Evening", "Index"],
        [
            f"THE OLD MILL\n\n{PREFACE}",
            f"EVENING\n\n{PREFACE}",
            f"INDEX\n\nBirds, golden, 1, 9.\nDiary, 12.\n\n\nENVOY\n\n{THE_SHEPHERD}",
        ],
    )
    book = read_txt(_write(tmp_path, text))
    result = clean(book)

    assert titles_of(book) == ["", "CONTENTS", "THE OLD MILL", "EVENING"]
    assert result.matter == (Matter.FRONT, Matter.CONTENTS, None, None)
    _all_spoken(text, tmp_path)
    _assert_no_words_lost(text.split("***")[-1], book)


STORIES = {
    "THE GOLDEN BIRD": GOLDEN_BIRD,
    "HANS IN LUCK": HANS_IN_LUCK,
    "JORINDA AND JORINDEL": JORINDA,
    "THE TRAVELLING MUSICIANS": NUTS,
    "OLD SULTAN": KORBES,
    "BRIAR ROSE": JUNIPER,
    "THE FROG-PRINCE": FIRST_STORY,
    "THE GOOSE-GIRL": ALICE_1,
}


def test_text_under_the_list_after_a_blank_line_is_not_part_of_it(tmp_path: Path) -> None:
    """Only a part right under the list's last title found ("Darzee's Chant" under
    "Rikki-Tikki-Tavi") is part of the list. A note indented under the list after a blank line
    is text of its own, and read."""
    note = "\n".join(f"        {line}" for line in _wrap(GOLDEN_BIRD, 90).split("\n"))
    listed = "\n".join(STORIES)
    stories = "\n\n\n".join(f"{title}\n\n{_wrap(story, 70)}" for title, story in STORIES.items())
    text = f"Contents\n\n{listed}\n  The Goose-Girl\u2019s Song\n\n{note}\n\n\n\n{stories}\n"

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["Contents", "", *STORIES]
    assert book.chapters[0].paragraphs == (f"{' '.join(STORIES)} The Goose-Girl\u2019s Song",)
    assert book.chapters[1].paragraphs == (GOLDEN_BIRD,)
    assert GOLDEN_BIRD in _spoken(text, tmp_path)
    _assert_no_words_lost(text, book)


# --- Project Gutenberg's markup ----------------------------------------------------------------

# Laid out as Project Gutenberg's Pride and Prejudice (pg1342.txt): a picture's caption over
# blank lines, with the copyright line in brackets of its own inside, _italics_, and raised
# letters ("M^{r.}"). This is the sweep's cleanup/repro/gutenberg_txt_markup.txt, and more.
GUTENBERG_MARKUP = """CHAPTER I.

She was reading _The Times._ Then she put it down and looked at _Alice in
Wonderland._ It was a gift from _her sister._

[Illustration:

“I hope Mr. Bingley will like it”

[_Copyright 1894 by George Allen._]]

It is a truth universally acknowledged, that a single man in possession
of a good fortune must be in want of a wife.

CHAPTER II.

[Illustration: M^{r.} & M^{rs.} Bennet

[_Copyright 1894 by George Allen._]]

Mr. Bennet was among the earliest of those who waited on Mr. Bingley,
on the 1_st_ of May.

                            [Illustration:

                                  THE
                                  END
                                   ]
"""


def test_an_illustration_over_blank_lines_is_one_caption_and_markup_isnt_read(
    tmp_path: Path,
) -> None:
    book = read_txt(_write(tmp_path, GUTENBERG_MARKUP))

    assert paragraphs_of(book) == [
        [
            "She was reading The Times. Then she put it down and looked at Alice in Wonderland. "
            "It was a gift from her sister.",
            "[Illustration: “I hope Mr. Bingley will like it” [Copyright 1894 by George Allen.]]",
            "It is a truth universally acknowledged, that a single man in possession of a good "
            "fortune must be in want of a wife.",
        ],
        [
            "[Illustration: Mr. & Mrs. Bennet [Copyright 1894 by George Allen.]]",
            "Mr. Bennet was among the earliest of those who waited on Mr. Bingley, on the 1st "
            "of May.",
            "[Illustration: THE END ]",
        ],
    ]
    _assert_no_words_lost(GUTENBERG_MARKUP, book)

    result = clean(book)
    chunks = [
        chunk.text for chapter in plan_chunks(result.book, 400, result.kept) for chunk in chapter
    ]
    assert not [chunk for chunk in chunks if "Illustration" in chunk or "_" in chunk]
    assert [removal.rule for removal in result.removed] == ["captions"] * 3
    # Every word but the captions' is spoken.
    spoken = [p for i in result.kept for p in result.book.chapters[i].paragraphs]
    assert spoken == [
        paragraphs_of(book)[0][0],
        paragraphs_of(book)[0][2],
        paragraphs_of(book)[1][1],
    ]


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("[Illustration:\n\nHe came down to see the place\n\n" + "And more. " * 20, "never closes"),
        (
            "[Illustration:\n\n" + "\n\n".join(["A line of the caption."] * 7) + "\n\n]",
            "over 12 lines",
        ),
        ("[Illustration:\n\n" + "word " * 85 + "\n\n]", "over 80 words"),
        ("[Illustration:\n\nHe came down\n\n] and went home again.", "text after it"),
    ],
)
def test_an_illustration_too_long_or_left_open_is_not_joined(
    tmp_path: Path, text: str, why: str
) -> None:
    # Keeping a doubtful line beats dropping real text: these stay paragraphs of their own.
    source = f"CHAPTER I.\n\n{text}\n\nThe End.\n"

    book = read_txt(_write(tmp_path, source))

    assert len(paragraphs_of(book)[0]) > 2, why
    assert paragraphs_of(book)[0][0] == "[Illustration:"
    _assert_no_words_lost(source, book)


def test_an_illustration_around_a_chapter_heading_keeps_the_heading(tmp_path: Path) -> None:
    # Pride and Prejudice opens its first chapter inside a picture of the book's title.
    text = (
        "[Illustration: ·PRIDE AND PREJUDICE·\n\n\n\n\nChapter I.]\n\n\n"
        f"{ALICE_1}\n\nCHAPTER II.\n\n{ALICE_2}\n"
    )

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book)[1:] == ["Chapter I.]", "CHAPTER II."]
    _assert_no_words_lost(text, book)


@pytest.mark.parametrize(
    ("written", "read"),
    [
        ("She read _The Times._ Then", "She read The Times. Then"),
        ("“_Indeed!_” said he, (_see_ p. 3)", "“Indeed!” said he, (see p. 3)"),
        ("_a phrase that runs\nover two lines._", "a phrase that runs over two lines."),
        ("the _Times_’s editor", "the Times’s editor"),
        ("on the 21_st_ of May, at 7_s._ 6_d._", "on the 21st of May, at 7s. 6d."),
        ("Parnell, 6_th October_ 1891. 1_st Gent_. Ay", "Parnell, 6th October 1891. 1st Gent. Ay"),
        (
            "M^{r.} & M^{rs.} Bennet, M^{rs}. Long and y^{e} 1^{st}",
            "Mr. & Mrs. Bennet, Mrs. Long and ye 1st",
        ),
        # Underscores that aren't italics, and powers, are text.
        (
            "snake_case, __init__ and Mr. ____ said _ so",
            "snake_case, __init__ and Mr. ____ said _ so",
        ),
        ("varieties a_1 and m_1", "varieties a_1 and m_1"),
        # A number and letters with no italics' end after them are a name, not "1_st_".
        ("h2_chapters, pg1661_old and utf8_bom", "h2_chapters, pg1661_old and utf8_bom"),
        ("fb2_utf16.fb2 h3_chapters_after.html", "fb2_utf16.fb2 h3_chapters_after.html"),
        ("10^{6} and x^{2}", "10^{6} and x^{2}"),
        # Raised letters as a power: after a letter on its own, or after a number.
        (
            "The square of a^{n} is a^{2n}, and x^{y} grows, as 2^{n} does.",
            "The square of a^{n} is a^{2n}, and x^{y} grows, as 2^{n} does.",
        ),
        ("y^{t} w^{ch} the 2^{d} and 3^{rd} D^{r.}", "yt wch the 2d and 3rd Dr."),
        # After a capital on its own, one raised letter is a power unless it shortens a word.
        ("Let A^{n} be N^{k} and x2^{n}.", "Let A^{n} be N^{k} and x2^{n}."),
        ("M^{r} Smith, N^{o} 4, S^{t} Paul, the 21^{st}", "Mr Smith, No 4, St Paul, the 21st"),
    ],
)
def test_gutenberg_italics_and_raised_letters_are_not_read(
    tmp_path: Path, written: str, read: str
) -> None:
    book = read_txt(_write(tmp_path, f"CHAPTER I. _The Pool of Tears_\n\n{written}\n"))

    assert titles_of(book) == ["CHAPTER I. The Pool of Tears"]
    assert paragraphs_of(book) == [[read]]


SCARLET_LETTER_PREFACE = (
    "Much to the author\u2019s surprise, and (if he may say so without additional offence) "
    "considerably to his amusement, he finds that his sketch of official life, introductory to "
    "THE SCARLET LETTER, has created an unprecedented excitement in the respectable community "
    "immediately around him. It could hardly have been more violent, indeed, had he burned "
    "down the Custom-House, and quenched its last smoking ember in the blood of a certain "
    "venerable personage, against whom he is supposed to cherish a peculiar malevolence. As "
    "the public disapprobation would weigh very heavily on him, were he conscious of deserving "
    "it, the author begs leave to say, that he has carefully read over the introductory pages, "
    "with a purpose to alter or expunge whatever might be found amiss, and to make the best "
    "reparation in his power for the atrocities of which he has been adjudged guilty."
)

# Laid out as Project Gutenberg's The Scarlet Letter (pg25344.txt): the title page, the
# copyright lines (one of them in italics) and the author's preface come before the contents
# list, with no chapter line between them, so they are one section.
SCARLET_LETTER = f"""                          THE SCARLET LETTER.

                                  BY

                         NATHANIEL HAWTHORNE.

                       COPYRIGHT, 1850 AND 1877.
           BY NATHANIEL HAWTHORNE AND JAMES R. OSGOOD & CO.

                        _All rights reserved._
                           October 22, 1874.

                            [Illustration]



                    PREFACE TO THE SECOND EDITION.


{_wrap(SCARLET_LETTER_PREFACE, 70)}

The author is constrained, therefore, to republish his introductory
sketch without the change of a word.

    SALEM, March 30, 1850.



                               CONTENTS.

I. THE PRISON-DOOR                                51

II. THE MARKET-PLACE                              54

III. THE RECOGNITION                              68



                                  I.

                           THE PRISON-DOOR.

{_wrap(ALICE_1, 70)}

                                  II.

                          THE MARKET-PLACE.

{_wrap(ALICE_2, 70)}

                                 III.

                           THE RECOGNITION.

{_wrap(ALICE_3, 70)}
"""


def test_a_preface_after_copyright_lines_in_italics_is_still_read(tmp_path: Path) -> None:
    """Without its italics, "All rights reserved." is a copyright notice to cleanup, but the
    author's preface in the same section keeps the section from being a copyright page."""
    book = read_txt(_write(tmp_path, SCARLET_LETTER))
    result = clean(book)

    assert titles_of(book) == ["", "CONTENTS.", "I.", "II.", "III."]
    assert "All rights reserved. October 22, 1874." in book.chapters[0].paragraphs
    assert result.matter[:2] == (None, Matter.CONTENTS)
    spoken = " ".join(
        chunk.text for chapter in plan_chunks(result.book, 400, result.kept) for chunk in chapter
    )
    assert "PREFACE TO THE SECOND EDITION." in spoken
    assert "atrocities of which he has been adjudged guilty" in spoken
    _assert_no_words_lost(SCARLET_LETTER, book)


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


# A quoted block, as plain-text letters write one (written for these tests). Its lines go on with
# numbers, brackets and "a" too, and hold a comparison of their own.
QUOTED_LINES = [
    "I have thought about it, and there are only two things that I would say. The ship had",
    "5 men aboard when she sailed in 1859, but the dose was > 5 mg for",
    "3 days (as I wrote to you), and nobody saw",
    "a light on the shore. If x > 2 or BMI > 30,",
    "",
    "write to me. She was lost at",
    "10 o'clock.",
]


def _read_and_said(tmp_path: Path, paragraph: str) -> tuple[tuple[str, ...], str]:
    """The paragraphs of a book that holds ``paragraph``, and all that is said of it."""
    text = (
        f"The Quoted Test\n\nCHAPTER I.\n\nIt was a cold night.\n\n{paragraph}\n\nThe end came.\n"
    )
    book = clean(read_txt(_write(tmp_path, text))).book
    said = [chunk.text for chapter in plan_chunks(book, 400) for chunk in chapter]
    return tuple(p for chapter in book.chapters for p in chapter.paragraphs), " ".join(said)


@pytest.mark.parametrize("intro", ["", "He wrote this to her:\n", "He wrote this to her\n"])
@pytest.mark.parametrize("mark", ["> ", ">", " > ", "> > ", ">> ", ">>"])
def test_a_quoted_block_is_read_like_the_same_lines_without_their_marks(
    tmp_path: Path, mark: str, intro: str
) -> None:
    quoted = "\n".join(mark + line for line in QUOTED_LINES)
    plain = "\n".join(line for line in QUOTED_LINES if line)
    paragraphs, said = _read_and_said(tmp_path, intro + quoted)
    assert (paragraphs, said) == _read_and_said(tmp_path, intro + plain)
    # Every word is there, and only the comparisons are said as one.
    assert " ".join(plain.split()) in " ".join(paragraphs)
    assert said.count("greater than") == 3
    assert "The ship had five men aboard when she sailed in eighteen fifty-nine" in said
    assert "the dose was greater than five milligrams for three days (as I wrote" in said


@pytest.mark.parametrize(
    ("quoted", "read"),
    [
        (
            "> > Are you well?\n> > I am not.\n> Nor am I.\n> Write soon.\nHe did not.",
            "Are you well? I am not. Nor am I. Write soon. He did not.",
        ),
        # One line of a quote in a quote, before, between and after lines of the outer one.
        (
            "On 4 May 2020, Tom Smith wrote:\n> The ship sails at noon, and we have to be there.\n"
            ">> I know that well.\n> Then come.",
            "On 4 May 2020, Tom Smith wrote: The ship sails at noon, and we have to be there. "
            "I know that well. Then come.",
        ),
        (
            "Tom said:\n>>> Will you come to the harbour?\n>> No, I will not.\n> Why not?\nI said.",
            "Tom said: Will you come to the harbour? No, I will not. Why not? I said.",
        ),
        (
            "> I think so.\n > > 5 men were lost.\n >  > Really?",
            "I think so. 5 men were lost. Really?",
        ),
    ],
)
def test_a_quote_in_a_quote_loses_all_its_marks(tmp_path: Path, quoted: str, read: str) -> None:
    paragraphs, said = _read_and_said(tmp_path, quoted)
    assert read in paragraphs
    assert "greater than" not in said.casefold()


@pytest.mark.parametrize("mark", ["> ", ">", ">> ", ">>", "> > ", " > "])
@pytest.mark.parametrize(
    "line",
    [
        "Will you come to the harbour?", "will you come?", "I'm well.", "I will.", "A ship came.",
        "\u201cYes,\u201d he said.", "O'Brien came.", "- and one more thing", "1. The ship sailed.",
        "[3] See the note.", "3:16 For God so loved the world.", "*Really*?",
    ],
)  # fmt: skip
def test_one_quoted_line_loses_its_mark(tmp_path: Path, line: str, mark: str) -> None:
    """The commonest reply quotes one line, and answers it: its mark was said "greater than"."""
    for before in ("On 4 May 2020, Tom Smith wrote:", "Dear Anna,", "It rained.", "we saw"):
        paragraphs, said = _read_and_said(tmp_path, f"{before}\n{mark}{line}\nYes, I will.")
        assert (paragraphs, said) == _read_and_said(tmp_path, f"{before}\n{line}\nYes, I will.")
        assert "greater than" not in said.casefold()


def test_a_quoted_list_loses_its_marks(tmp_path: Path) -> None:
    paragraphs, said = _read_and_said(
        tmp_path, "> 1. The ship sailed.\n> 2. She was lost.\n> (a) At sea.\n> 14 men died."
    )
    assert "1. The ship sailed. 2. She was lost. (a) At sea. 14 men died." in paragraphs
    assert "greater than" not in said


def test_quoted_formulas_lose_their_marks(tmp_path: Path) -> None:
    """Nothing stands before the first mark for it to compare, so it is one, and so is the next."""
    paragraphs, said = _read_and_said(tmp_path, "> x < 5\n> y > 3")
    assert "x < 5 y > 3" in paragraphs
    assert "x less than five y greater than three" in said.casefold()


@pytest.mark.parametrize(
    ("quoted", "read", "spoken"),
    [
        (
            "> 36:29 And they were coupled beneath, and coupled together at the head\n"
            "> 2 by 2, to one ring.",
            "36:29 And they were coupled beneath, and coupled together at the head 2 by 2, to one "
            "ring.",
            "coupled together at the head two by two, to one ring.",
        ),
        (
            "> 5 men were lost at sea in the great storm of that year, and\n> nobody knew them.",
            "5 men were lost at sea in the great storm of that year, and nobody knew them.",
            "Five men were lost at sea in the great storm of that year, and nobody knew them.",
        ),
    ],
)
def test_a_quoted_block_that_starts_with_a_number_loses_its_marks(
    tmp_path: Path, quoted: str, read: str, spoken: str
) -> None:
    """It may be a verse's number or a count: another line goes on with a word."""
    paragraphs, said = _read_and_said(tmp_path, quoted)
    assert read in paragraphs
    assert spoken.casefold() in said.casefold()
    assert "greater than" not in said.casefold()


@pytest.mark.parametrize(
    ("lines", "read", "spoken"),
    [
        # A list of limits: each sign means something.
        (
            "> 65 years\n> 75 years\n> 85 years",
            "> 65 years > 75 years > 85 years",
            "Greater than sixty-five years greater than seventy-five years greater than "
            "eighty-five years",
        ),
        ("> 65 years", "> 65 years", "Greater than sixty-five years"),
        # A comparison that the line's end cut in two, once and twice.
        (
            "The valve opens when it is\n> 5 atm, as before.",
            "The valve opens when it is > 5 atm, as before.",
            "The valve opens when it is greater than five atm, as before.",
        ),
        (
            "patients with a BMI of\n> 30 and a weight of\n> 90 kg were not",
            "patients with a BMI of > 30 and a weight of > 90 kg were not",
            "patients with a BMI of greater than thirty and a weight of greater than ninety "
            "kilograms were not",
        ),
        # Not marks: an arrow, a tag and a line that only ends with one.
        ("->one\n->two", "->one ->two", "->one ->two"),
        ("<b>one</b>\n<i>two</i>", "<b>one</b> <i>two</i>", "<b>one</b> <i>two</i>"),
    ],
)
def test_a_sign_that_is_no_quote_mark_stays(
    tmp_path: Path, lines: str, read: str, spoken: str
) -> None:
    paragraphs, said = _read_and_said(tmp_path, lines)
    assert read in paragraphs
    assert spoken.casefold() in said.casefold()


def test_a_long_quoted_block_is_read_in_time_that_grows_with_its_length(tmp_path: Path) -> None:
    line = "> and the ship went on to the north with all her men\n"
    started = time.perf_counter()
    paragraphs, _ = _read_and_said(tmp_path, line * 20_000)
    assert time.perf_counter() - started < 20
    assert max(map(len, paragraphs)) == 20_000 * (len(line) - 2) - 1
    assert not any(">" in paragraph for paragraph in paragraphs)


@pytest.mark.parametrize(
    "line",
    ['"' * 200_000, "1. " + "(" * 200_000, "3:16" + " " * 200_000, ">" * 200_000, "> " * 100_000],
)
def test_a_quoted_line_of_marks_is_read_in_time_that_grows_with_its_length(
    tmp_path: Path, line: str
) -> None:
    # Whether a quoted line starts with a word is seen in one pass, however long its marks run.
    text = f"The Quoted Test\n\nCHAPTER I.\n\nIt was cold.\n\n> {line}\n> {line}\n\nThe end.\n"
    book = _write(tmp_path, text)
    started = time.perf_counter()
    read_txt(book)
    assert time.perf_counter() - started < 10


def test_a_paragraph_of_tens_of_thousands_of_lines_is_joined(tmp_path: Path) -> None:
    # A file with no blank lines is one long paragraph. It's joined in one pass: joining it a
    # line at a time onto the text so far took seconds.
    wrapped = (
        "She had saved sixty-two pen-\nnies by bull-\ndozing the grocer, twenty-\none in all;\n"
        "Anglo-\nSaxon in spirit--\nor so she said, and/\nor wrote of sea-\nnymphs.\n"
    )
    text = "CHAPTER I.\n\nPennies, bulldozing.\n" + wrapped * 6_000

    book = read_txt(_write(tmp_path, text))

    once = (
        "She had saved sixty-two pennies by bulldozing the grocer, twenty-one in all; "
        "Anglo-Saxon in spirit--or so she said, and/or wrote of sea-nymphs."
    )
    assert book.chapters[0].paragraphs == (" ".join(["Pennies, bulldozing.", *[once] * 6_000]),)
    _assert_no_words_lost(text, book)


# --- Files with no blank lines -----------------------------------------------------------------

STORY = (
    ("Chapter 1", (ALICE_1, ALICE_2, "“Well!” thought Alice.")),
    ("Chapter 2: The Pool of Tears", (ALICE_3, "She had read Chapter 1 twice.", ISHMAEL)),
    ("Chapter 3", (ALICE_2, ISHMAEL, ALICE_1)),
)


def _story_lines(indent: str = "", width: int = 0) -> list[str]:
    """STORY with no blank lines: a line for each paragraph, or wrapped to ``width``."""
    lines: list[str] = []
    for title, paragraphs in STORY:
        lines.append(title)
        for paragraph in paragraphs:
            lines += (indent + (_wrap(paragraph, width) if width else paragraph)).split("\n")
    return lines


def test_the_shortest_book_with_a_paragraph_on_each_line_keeps_its_chapters(
    tmp_path: Path,
) -> None:
    text = (
        "My Novel\nby Jane Doe\nChapter 1\nIt was a cold night. Nobody spoke.\n"
        "Then the door opened.\nChapter 2\nMorning came at last.\n"
    )

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["", "Chapter 1", "Chapter 2"]
    assert paragraphs_of(book) == [
        ["My Novel", "by Jane Doe"],
        ["It was a cold night. Nobody spoke.", "Then the door opened."],
        ["Morning came at last."],
    ]


@pytest.mark.parametrize("indent", ["", "\t", "    ", "\u3000\u3000"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_a_file_with_a_paragraph_on_each_line_is_read_line_by_line(
    tmp_path: Path, indent: str, newline: str
) -> None:
    """A word processor's plain-text export."""
    text = newline.join(["My Novel", "by Jane Doe", *_story_lines(indent)]) + newline

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["", *(title for title, _ in STORY)]
    assert paragraphs_of(book)[1:] == [list(paragraphs) for _, paragraphs in STORY]
    _assert_no_words_lost(text, book)


def test_a_contents_list_in_a_file_with_a_paragraph_on_each_line_starts_no_chapters(
    tmp_path: Path,
) -> None:
    listed = ["Contents", *(title for title, _ in STORY)]
    text = "\n".join(["My Novel", *listed, *_story_lines()])

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["", "Contents", *(title for title, _ in STORY)]
    _assert_no_words_lost(text, book)


def test_verse_in_a_file_with_a_paragraph_on_each_line_changes_nothing(tmp_path: Path) -> None:
    """Alice's Adventures in Wonderland, exported by a word processor: the Mouse's tail is set in
    short lines that start in lowercase, but the lines around it are too long to be wrapped."""
    tail = ["“Fury said to a", "mouse, That he", "met in the", "house.”"]
    lines = [*_story_lines(), *_story_lines(), *_story_lines()]
    lines[10:10] = tail
    text = "\n".join(lines)

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == [title for title, _ in STORY] * 3
    assert sum(map(len, paragraphs_of(book))) == len(lines) - len(book.chapters)
    _assert_no_words_lost(text, book)


def test_indents_start_the_paragraphs_of_wrapped_text_with_no_blank_lines(tmp_path: Path) -> None:
    text = "\n".join(["My Novel", "by Jane Doe", *_story_lines("    ", 60)])

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["", *(title for title, _ in STORY)]
    assert paragraphs_of(book)[1:] == [list(paragraphs) for _, paragraphs in STORY]
    _assert_no_words_lost(text, book)


@pytest.mark.parametrize("indent", ["", "    "])
def test_an_epigraph_after_a_contents_list_with_no_blank_lines_is_read(
    tmp_path: Path, indent: str
) -> None:
    """The Great Gatsby's opening: one paragraph of all of it would be left out as contents."""
    opening = ["The Great Gatsby", "by F. Scott Fitzgerald", "Table of Contents", "I", "II", "III"]
    epigraph = ["Once again to Zelda", "I must have you!"]
    paragraphs = [indent + line for line in (*opening, *epigraph)]
    for numeral in ("I", "II", "III"):
        paragraphs.append(numeral)
        for paragraph in (ALICE_1, ISHMAEL, ALICE_2, ALICE_1, ISHMAEL):
            paragraphs.append("    " + _wrap(paragraph))
    text = "\n".join(paragraphs)

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book)[-3:] == ["I", "II", "III"]
    assert _letters("".join(epigraph)) in _letters(_spoken(text, tmp_path))
    _assert_no_words_lost(text, book)


@pytest.mark.parametrize("indent", ["", "    "])
@pytest.mark.parametrize(
    "between",
    [
        ("For Anna",),
        ("For Anna", "The Sea Is a Mirror of the Moon", "ILLUSTRATIONS", "The Mill at Night"),
        ("BOOK ONE", "THE COMING OF THE NIGHT"),
        ("The Tides at the Mill", "The river rises with every new moon."),
    ],
)
@pytest.mark.parametrize("number", ["CHAPTER {}. ", "{}. "])
def test_what_follows_a_contents_list_with_no_blank_lines_is_read(
    tmp_path: Path, indent: str, between: tuple[str, ...], number: str
) -> None:
    """No two blank lines in a row show where the list ends, so it ends at its last entry that
    comes again."""
    titles = [
        number.format(numeral) + title
        for numeral, title in (("I", "The Mill"), ("II", "The River"), ("III", "Night"))
    ]
    lines = ["The Old Mill", "by Jane Smith", "CONTENTS", *titles, "Epilogue"]
    lines += [indent + line for line in between]
    for title in (*titles, "Epilogue"):
        lines.append(title)
        lines += [
            indent + _wrap(paragraph) if indent else paragraph
            for paragraph in (ALICE_1, ISHMAEL, ALICE_2) * 5
        ]
    text = "\n".join(lines)

    book = read_txt(_write(tmp_path, text))

    contents = next(c for c in book.chapters if c.title == "CONTENTS")
    assert contents.paragraphs == (" ".join([*titles, "Epilogue"]),)
    assert [title for title in titles_of(book) if title in titles] == titles
    assert _letters("".join(between)) in _letters(_spoken(text, tmp_path))
    _assert_no_words_lost(text, book)


def test_a_chapter_line_inside_an_indented_paragraph_is_text(tmp_path: Path) -> None:
    lines = _story_lines("    ", 60)
    at = lines.index("Chapter 3")
    lines[at:at] = [
        "    She put the book down on the bank, and then she read again",
        "Chapter 2",
        "of it, with the pictures, until the Rabbit came by her.",
    ]

    book = read_txt(_write(tmp_path, "\n".join(lines)))

    assert titles_of(book) == [title for title, _ in STORY]
    assert book.chapters[1].paragraphs[-1] == (
        "She put the book down on the bank, and then she read again Chapter 2 of it, with the "
        "pictures, until the Rabbit came by her."
    )


def test_wrapped_text_with_no_blank_lines_or_indents_is_one_paragraph(tmp_path: Path) -> None:
    """Where its paragraphs start can't be told, so it isn't cut at every line."""
    text = "\n".join(["My Novel", *_story_lines(width=60)])

    book = read_txt(_write(tmp_path, text, "story.txt"))

    assert titles_of(book) == ["story"]
    assert paragraphs_of(book) == [[" ".join(text.split())]]


def test_wrapped_text_with_blank_lines_is_not_cut_at_its_lines(tmp_path: Path) -> None:
    text = "\n\n".join(
        "\n\n".join([title, *(_wrap(paragraph) for paragraph in paragraphs)])
        for title, paragraphs in STORY
    )

    book = read_txt(_write(tmp_path, text))

    assert paragraphs_of(book) == [list(paragraphs) for _, paragraphs in STORY]


# --- Contents lists whose entries aren't lines that read as headings ---------------------------

# Around the World in Eighty Days: some of its titles are over 100 characters.
LONG_TITLES = (
    "IN WHICH PHILEAS FOGG AND PASSEPARTOUT ACCEPT EACH OTHER, THE ONE AS MASTER, THE OTHER AS MAN",
    "IN WHICH PASSEPARTOUT IS CONVINCED THAT HE HAS AT LAST FOUND HIS IDEAL",
    "IN WHICH A CONVERSATION TAKES PLACE WHICH SEEMS LIKELY TO COST PHILEAS FOGG DEAR",
    "IN WHICH PHILEAS FOGG ASTOUNDS PASSEPARTOUT, HIS SERVANT",
)
NUMERALS = ("I", "II", "III", "IV")
TEXTS = (ALICE_1, ALICE_2, ALICE_3, ISHMAEL)


def _listed_book(entries: str, titles: Sequence[str], opening: str = "") -> str:
    """A book laid out as Project Gutenberg's are: a contents list, then its chapters."""
    chapters = "\n\n\n\n\n".join(
        f"CHAPTER {numeral}.\n{_wrap(title, 72)}\n\n\n{_wrap(text, 72)}\n\n{_wrap(ALICE_2, 72)}"
        for numeral, title, text in zip(NUMERALS, titles, TEXTS, strict=True)
    )
    return (
        f"The Old Mill\n\nby Jane Smith\n\n\nContents\n\n{entries}\n\n\n\n\n{opening}{chapters}\n"
    )


def _entries(titles: Sequence[str], start: str = " CHAPTER {}. ") -> str:
    return "\n".join(
        start.format(numeral) + title for numeral, title in zip(NUMERALS, titles, strict=True)
    )


def _is_left_out(text: str, tmp_path: Path) -> None:
    """The list is contents, and all after it is a chapter that is read."""
    book = read_txt(_write(tmp_path, text))
    result = clean(book)

    assert titles_of(book)[:3] == ["", "Contents", "CHAPTER I."]
    assert titles_of(book)[-1] == "CHAPTER IV."
    assert result.matter == (Matter.FRONT, Matter.CONTENTS, None, None, None, None)
    _assert_no_words_lost(text, book)
    spoken = _letters(_spoken(text, tmp_path))
    assert spoken == _letters(text[text.index("\n\n\n\n\n") :])


@pytest.mark.parametrize("long", [(0,), (1,), (3,), (0, 3), (0, 1, 2, 3)])
def test_a_contents_list_with_long_entries_is_left_out(
    tmp_path: Path, long: tuple[int, ...]
) -> None:
    more = ", TOGETHER WITH ALL THAT CAME OF IT IN THE END"
    titles = [title[:50].rsplit(" ", 1)[0] for title in LONG_TITLES]
    titles = [LONG_TITLES[i] + more if i in long else title for i, title in enumerate(titles)]
    text = _listed_book(_entries(titles), titles)
    assert [len(line) > 100 for line in text.split("\n") if line.startswith(" ")] == [
        i in long for i in range(4)
    ]

    _is_left_out(text, tmp_path)


@pytest.mark.parametrize("start", ["{:<9}", "{}. ", "CHAPTER {}.\u00a0 \u00a0 ", "Chapter {} "])
def test_a_contents_list_of_other_numbers_is_left_out(tmp_path: Path, start: str) -> None:
    """Oliver Twist's list is bare numerals, and The Pickwick Papers' has no-break spaces."""
    _is_left_out(_listed_book(_entries(LONG_TITLES, start), LONG_TITLES), tmp_path)


def test_a_contents_list_wrapped_under_its_numbers_is_left_out(tmp_path: Path) -> None:
    entries = "\n".join(
        f"{numeral:<9}{_wrap(title, 50)}".replace("\n", "\n         ")
        for numeral, title in zip(NUMERALS, LONG_TITLES, strict=True)
    )

    _is_left_out(_listed_book(entries, LONG_TITLES), tmp_path)


def test_a_contents_list_run_together_is_left_out(tmp_path: Path) -> None:
    """The Pickwick Papers' second list."""
    entries = " ".join(f"{i}. {title.title()}" for i, title in enumerate(LONG_TITLES, 1))

    _is_left_out(_listed_book(_wrap(entries, 72), LONG_TITLES), tmp_path)


def test_a_contents_list_with_titles_around_its_chapters_is_left_out(tmp_path: Path) -> None:
    """The Prince's list: titles without numbers, one right above "CHAPTER I.", a chapter whose
    title differs a little, and a last title cut short."""
    listed = [*LONG_TITLES[:3], "IN WHICH PHILEAS FOGG AT LAST ASTOUNDS PASSEPARTOUT, HIS SERVANT"]
    given = [
        *LONG_TITLES[:3],
        "IN WHICH PHILEAS FOGG AT LAST ASTOUNDS JEAN PASSEPARTOUT, HIS SERVANT",
    ]
    entries = (
        f" INTRODUCTION\n YOUTH, 1-25\n\n THE MILL\n{_entries(listed)}\n\n"
        " A DESCRIPTION OF THE MILL AND ALL THAT"
    )
    opening = f"INTRODUCTION\n\n{ALICE_1}\n\nYOUTH — 1-25\n\n{ALICE_3}\n\n\nTHE MILL\n\n\n"
    end = f"\n\nA DESCRIPTION OF THE MILL AND ALL THAT\nBELONGED TO IT\n\n{ISHMAEL}\n"
    text = _listed_book(entries, given, opening) + end

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book)[:4] == ["", "Contents", "", "CHAPTER I."]
    assert clean(book).matter[:4] == (Matter.FRONT, Matter.CONTENTS, None, None)
    _assert_no_words_lost(text, book)
    spoken = _letters(_spoken(text, tmp_path))
    assert spoken == _letters(text[text.index("\n\n\n\n\n") :])


@pytest.mark.parametrize(
    "entries",
    [
        _entries([*LONG_TITLES[:3], "IN WHICH NOTHING THE BOOK SAYS LATER IS PROMISED"], "{:<9}"),
        _entries(LONG_TITLES, "{:<9}").replace("II  ", "II  \n  A line of the author's own.\n", 1),
        _entries(LONG_TITLES, "{:<9}") + "\nand a last word that comes nowhere else",
        _entries(LONG_TITLES[::-1], "{:<9}"),
        _entries([f"{title} AND MORE THAT IS NOT IN IT" for title in LONG_TITLES], "{:<9}"),
    ],
    ids=["another title", "a line between", "more after it", "another order", "longer titles"],
)
def test_a_contents_list_that_doesnt_all_come_again_is_not_called_one(
    tmp_path: Path, entries: str
) -> None:
    """The reader leaves it in the opening section, as printed: it isn't called contents."""
    text = _listed_book(entries, LONG_TITLES)

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book) == ["", *(f"CHAPTER {numeral}." for numeral in NUMERALS)]
    _assert_no_words_lost(text, book)


def test_a_list_of_long_entries_with_no_chapters_after_it_is_read(tmp_path: Path) -> None:
    entries = _entries([f"{title}, {LONG_TITLES[1]}" for title in LONG_TITLES])
    text = f"The Old Mill\n\nContents\n\n{entries}\n\n\n\n{ALICE_1}\n\n{ALICE_2}\n"

    assert _letters(text) in _letters(_spoken(text, tmp_path))


def test_text_after_a_repeated_list_is_read(tmp_path: Path) -> None:
    text = _listed_book(_entries(LONG_TITLES, "{:<9}") + "\n\nOnce again to Zelda.", LONG_TITLES)

    assert "Once again to Zelda." in _spoken(text, tmp_path)
    assert "IV IN WHICH" not in _spoken(text, tmp_path)


def test_the_first_chapter_keeps_its_mark_after_a_list_that_starts_with_a_long_entry(
    tmp_path: Path,
) -> None:
    """With no "Contents" line, or titles the chapters don't repeat, the list is read, but the
    real "CHAPTER I." isn't taken for its last entry."""
    entries = _entries([LONG_TITLES[0] * 2, "A Letter", "The Mill", "Home"])
    text = _listed_book(entries, ["", "", "", ""]).replace("Contents\n", "")

    book = read_txt(_write(tmp_path, text))

    assert titles_of(book)[-4:] == [f"CHAPTER {numeral}." for numeral in NUMERALS]
    _assert_no_words_lost(text, book)


@pytest.mark.parametrize(
    ("text", "encoding"),
    [
        ("第一章\n\n很久很久以前，有一个小村庄。\n", "gbk"),
        ("Глава 1\n\nВсе счастливые семьи похожи друг на друга.\n", "cp1251"),
        ("第一章\n\n吾輩は猫である。名前はまだ無い。\n", "cp932"),
    ],
)
def test_a_file_in_an_encoding_that_cant_be_told_is_refused(
    tmp_path: Path, text: str, encoding: str
) -> None:
    with pytest.raises(InvalidEbookError, match=r"book\.txt is in a text encoding .* UTF-8"):
        read_txt(_write(tmp_path, text.encode(encoding)))
    _assert_no_words_lost("book" + text, read_txt(_write(tmp_path, text)))


@pytest.mark.parametrize(
    "text",
    [
        "« Où étaient les élèves ? » L’été, à Noël, là-bas… Ça a été très gênant.",
        "„Übermütig,“ sagte er. Größe, Süße, Mädchen – für die Öffnung müßte ich früh auf.",
        "Mörður hét maður er kallaður var gígja. Hann var sonur Sighvats hins rauða.",
        "Été",
    ],
)
def test_western_books_in_windows_1252_are_read(tmp_path: Path, text: str) -> None:
    book = read_txt(_write(tmp_path, text.encode("cp1252")))

    assert paragraphs_of(book) == [[text]]
