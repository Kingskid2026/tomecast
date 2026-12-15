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

from tomecast.book import Book
from tomecast.cleanup import Matter, clean, is_numbered_chapter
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
