"""The chapter list's model: titles as shown, and ticks kept when the book is cleaned again."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from PySide6.QtGui import QGuiApplication

from tomecast.book import Book, Chapter
from tomecast.cleanup import Matter
from tomecast.gui.models import ChapterModel, display_title

FRONT, CONTENTS, COPYRIGHT = Matter.FRONT, Matter.CONTENTS, Matter.COPYRIGHT
INDEX, ALSO_BY = Matter.INDEX, Matter.ALSO_BY
ALICE = "Alice was beginning to get very tired of sitting by her sister on the bank."
# The sweep's furniture book (a title page, contents, three chapters, an index and an "Also
# by" page with a running header and page numbers) as cleanup returns it with page numbers
# skipped, and then read: the title page's running header becomes a section of its own.
SKIPPED = [
    ("The Long Afternoon", ["by Lewis Carroll Copyright 1865 by Macmillan and Co."], COPYRIGHT),
    ("Contents", ["Chapter 1. Down the Rabbit-Hole....4"], CONTENTS),
    ("Chapter 1. Down the Rabbit-Hole", [ALICE, "Down, down, down."], None),
    ("Chapter 2. The Pool of Tears", [ALICE, "Curiouser and curiouser!"], None),
    ("Chapter 3. A Caucus-Race", [ALICE, "They were indeed a queer-looking party."], None),
    ("Index", ["Alice, 4, 5-7, 10", "Bank, 4"], INDEX),
    ("Also by Lewis Carroll", ["Through the Looking-Glass"], ALSO_BY),
]
KEPT = [
    ("", ["THE LONG AFTERNOON"], FRONT),
    ("The Long Afternoon", ["by Lewis Carroll", "Copyright 1865 by Macmillan and Co.", "2"],
     COPYRIGHT),
    *[(title, [*text, "THE LONG AFTERNOON", "7"], kind) for title, text, kind in SKIPPED[1:]],
]  # fmt: skip

Rows = Sequence[tuple[str, Sequence[str], Matter | None]]


@pytest.fixture(autouse=True)
def _app(qapp: QGuiApplication) -> None:
    """The model is a QObject: a Qt application is there first."""


def _book(rows: Rows) -> tuple[Book, list[Matter | None]]:
    chapters = tuple(Chapter(title, tuple(text)) for title, text, _ in rows)
    book = Book(title="The Long Afternoon", authors=("Lewis Carroll",), language="en",
                chapters=chapters)  # fmt: skip
    return book, [kind for _, _, kind in rows]


def _load(model: ChapterModel, rows: Rows, *, again: bool = False, skip: bool = True) -> None:
    book, kinds = _book(rows)
    model.set_book(book, skip_front_matter=skip, matter=kinds, keep_selection=again)


def _ticks(model: ChapterModel) -> list[tuple[str, bool]]:
    return [(section.title, section.selected) for section in model.sections]


def _row(model: ChapterModel, title: str) -> int:
    return next(row for row, section in enumerate(model.sections) if section.title == title)


# --- Ticks kept when the book is cleaned again -----------------------------------------------


def test_an_unticked_chapter_stays_unticked_when_a_section_appears_before_it() -> None:
    """Reading page numbers adds an untitled section at row 0, and every row moves down."""
    model = ChapterModel()
    _load(model, SKIPPED)
    model.set_selected(_row(model, "The Pool of Tears"), False)

    _load(model, KEPT, again=True)  # "Skip page numbers" turned off

    assert _ticks(model) == [
        ("Untitled section", False),
        ("The Long Afternoon", False),
        ("Contents", False),
        ("Down the Rabbit-Hole", True),
        ("The Pool of Tears", False),  # still the user's choice, now at row 4
        ("A Caucus-Race", True),
        ("Index", False),
        ("Also by Lewis Carroll", False),
    ]
    # Nothing is lost on the way: every chapter is there, with all its text.
    assert [section.chapter for section in model.sections] == list(_book(KEPT)[0].chapters)

    _load(model, SKIPPED, again=True)  # and on again
    assert _ticks(model) == [
        ("The Long Afternoon", False), ("Contents", False), ("Down the Rabbit-Hole", True),
        ("The Pool of Tears", False), ("A Caucus-Race", True), ("Index", False),
        ("Also by Lewis Carroll", False),
    ]  # fmt: skip


def test_a_ticked_contents_stays_ticked_and_the_other_rows_take_the_new_defaults() -> None:
    model = ChapterModel()
    _load(model, SKIPPED)
    model.set_selected(_row(model, "Contents"), True)  # the user wants to hear it
    # Cleaned again, the index isn't recognised any more: the user never touched it, so it
    # takes the new default (ticked), like the new untitled section takes its own (not).
    kept = [(t, x, None if t == "Index" else kind) for t, x, kind in KEPT]

    _load(model, kept, again=True)

    assert _ticks(model) == [
        ("Untitled section", False),
        ("The Long Afternoon", False),
        ("Contents", True),
        ("Down the Rabbit-Hole", True),
        ("The Pool of Tears", True),
        ("A Caucus-Race", True),
        ("Index", True),
        ("Also by Lewis Carroll", False),
    ]
    assert model.selected_rows() == [2, 3, 4, 5, 6]


def test_a_row_keeps_the_users_tick_when_it_is_no_longer_front_matter() -> None:
    model = ChapterModel()
    _load(model, SKIPPED, skip=False)  # "Skip front matter" off: every row starts ticked
    model.set_selected(_row(model, "Contents"), False)
    no_contents = [(t, x, None if t == "Contents" else kind) for t, x, kind in SKIPPED]

    _load(model, no_contents, again=True, skip=False)

    assert model.sections[_row(model, "Contents")].selected is False
    assert model.sections[_row(model, "Contents")].front_matter is False


def test_untitled_sections_are_found_again_by_their_first_words() -> None:
    model = ChapterModel()
    first = [("", ["A short note before the story."], FRONT), *SKIPPED[2:5],
             ("", ["The end of the story, as the editor tells it."], None)]  # fmt: skip
    _load(model, first)
    model.set_selected(len(first) - 1, False)  # the last untitled section
    model.set_selected(0, True)  # and the first one

    _load(model, [("", ["THE LONG AFTERNOON 1"], FRONT), *first], again=True)

    assert [section.selected for section in model.sections] == [
        False, True, True, True, True, False
    ]  # fmt: skip


def test_sections_with_the_same_title_keep_their_own_ticks() -> None:
    notes = [("Notes", [f"Notes on chapter {n}: {text}."], None)
             for n, text in (("one", "the rabbit"), ("two", "the pool"))]  # fmt: skip
    model = ChapterModel()
    _load(model, [*SKIPPED[2:4], *notes])
    model.set_selected(3, False)  # the second "Notes"

    preface_notes = ("Notes", ["Notes on the preface: the river."], None)
    _load(model, [preface_notes, *SKIPPED[2:4], *notes], again=True)

    assert _ticks(model) == [
        ("Notes", True), ("Down the Rabbit-Hole", True), ("The Pool of Tears", True),
        ("Notes", True), ("Notes", False),
    ]  # fmt: skip


def test_the_skip_front_matter_switch_replaces_earlier_choices() -> None:
    model = ChapterModel()
    _load(model, SKIPPED)
    model.set_selected(_row(model, "Contents"), True)
    model.set_selected(_row(model, "The Pool of Tears"), False)
    model.set_front_matter_selected(False)  # "Skip front matter" turned on again

    _load(model, KEPT, again=True)

    assert [title for title, ticked in _ticks(model) if ticked] == [
        "Down the Rabbit-Hole", "A Caucus-Race"
    ]  # fmt: skip


def test_another_book_starts_from_the_defaults() -> None:
    model = ChapterModel()
    _load(model, SKIPPED)
    model.set_selected(_row(model, "The Pool of Tears"), False)

    _load(model, SKIPPED)  # opened again: not the same reading

    assert model.selected_rows() == [2, 3, 4]
    model.set_selected(3, False)
    model.clear()
    _load(model, SKIPPED, again=True)
    assert model.selected_rows() == [2, 3, 4]


# --- Titles as shown -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "shown"),
    [
        ("M. Poirot Explains", "M. Poirot Explains"),
        ("C. S. Lewis Remembered", "C. S. Lewis Remembered"),
        ("D. H. Lawrence and Italy", "D. H. Lawrence and Italy"),
        ("L. Frank Baum", "L. Frank Baum"),
        ("IV. The Pool", "The Pool"),
        ("12. Home", "Home"),
        ("Chapter 3. X", "X"),
        ("Chapter the First", "Chapter the First"),
        ("I. A New Day", "I. A New Day"),  # a lone letter: a number only in a numbered book
    ],
)
def test_a_first_initial_is_not_taken_for_a_chapter_number(title: str, shown: str) -> None:
    assert display_title(title) == shown


@pytest.mark.parametrize(
    ("title", "shown"),
    [
        ("I. A New Day", "A New Day"),
        ("V. Pig and Pepper", "Pig and Pepper"),
        ("X: The Lobster Quadrille", "The Lobster Quadrille"),
        ("C. S. Lewis Remembered", "C. S. Lewis Remembered"),  # another initial follows
        ("V. I. Lenin", "V. I. Lenin"),
        ("M. Poirot Explains", "M. Poirot Explains"),  # M and D never number a chapter alone
        ("D. H. Lawrence and Italy", "D. H. Lawrence and Italy"),
        ("IV. The Pool", "The Pool"),
    ],
)
def test_a_lone_letter_is_a_number_in_a_book_numbered_that_way(title: str, shown: str) -> None:
    assert display_title(title, bare_numbering=True) == shown


# "Chapter Seven Seas" may be chapter seven, "Seas", or a title of its own: the window keeps a
# number in words unless a separator follows it, so no word of a title is hidden.
NUMBERED_TITLES = [
    # A number in words, then a separator: the number goes.
    ("Chapter Seven: Seas", "Seas"),
    ("Chapter Seven. Seas", "Seas"),
    ("Chapter Seven - Seas", "Seas"),
    ("Chapter Seven\u2014Seas", "Seas"),
    ("Chapter One Hundred: Years", "Years"),
    ("Chapter Twenty-One. Seas", "Seas"),
    ("Chapter the First\u2014Recalled to Life", "Recalled to Life"),
    # A number in words and only a space: it may be part of the title, so all of it shows.
    ("Chapter Seven Seas", "Chapter Seven Seas"),
    ("Chapter One Hundred Years", "Chapter One Hundred Years"),
    ("Chapter Twenty-One Seas", "Chapter Twenty-One Seas"),
    ("Chap. Seven Seas", "Chap. Seven Seas"),
    ("CHAPTER SEVEN SEAS", "CHAPTER SEVEN SEAS"),
    ("Chapter the Last Stand", "Chapter the Last Stand"),
    ("Chapter One The Beginning", "Chapter One The Beginning"),
    # Digits or a Roman numeral and a space: the number goes, as before.
    ("Chapter 7 Seas", "Seas"),
    ("Chapter 7: Seas", "Seas"),
    ("Chapter VII Seas", "Seas"),
    ("CHAPTER VII THE SEAS", "THE SEAS"),
    ("chapter vii seas", "seas"),
    ("CHAPTER I. Down the Rabbit-Hole", "Down the Rabbit-Hole"),
    ("Chapter 12 Rain", "Rain"),
    ("Chapter I Remember", "Remember"),  # may be chapter one or "I Remember": kept as before
    # A word of Roman letters that isn't a numeral stays.
    ("Chapter Mild Day", "Chapter Mild Day"),
    ("Chapter Mild Days", "Chapter Mild Days"),
    # A word in mixed case that only looks like a numeral stays: "Mix" spells MIX (1009), but
    # a numeral is written all in capitals or all in small letters.
    ("Chapter Mix Tape", "Chapter Mix Tape"),
    ("Chapter Did It", "Chapter Did It"),
    ("Chapter Civil War", "Chapter Civil War"),
    ("Chapter Dim Light", "Chapter Dim Light"),
    ("Chap. Mix Tape", "Chap. Mix Tape"),
    # In one case it reads as a numeral, as before.
    ("Chapter vii seas", "seas"),
    ("CHAPTER MIX TAPE", "TAPE"),
    # Only the number: there's no title to show instead.
    ("Chapter Seven", "Chapter Seven"),
    ("Chapter VII", "Chapter VII"),
]


@pytest.mark.parametrize(("title", "shown"), NUMBERED_TITLES)
def test_a_number_in_words_needs_a_separator_before_the_title(title: str, shown: str) -> None:
    assert display_title(title) == shown
    # Only the leading "Chapter N" ever goes: what shows is the end of the title, whole.
    assert title.endswith(shown)


def _titles(titles: Sequence[str]) -> list[str]:
    model = ChapterModel()
    _load(model, [(title, ["Some words to read."], None) for title in titles])
    return [section.title for section in model.sections]


def test_the_list_shows_a_title_that_starts_with_a_number_word_whole() -> None:
    assert _titles(["Chapter Seven Seas", "Chapter Eight: Storms", "Chapter 9 Calm"]) == [
        "Chapter Seven Seas", "Storms", "Calm"
    ]  # fmt: skip


def test_the_list_strips_lone_letters_only_when_the_book_numbers_its_titles() -> None:
    assert _titles(["I. Down the Rabbit-Hole", "II. The Pool of Tears", "V. Pig and Pepper"]) == [
        "Down the Rabbit-Hole", "The Pool of Tears", "Pig and Pepper"
    ]  # fmt: skip
    essays = ["M. Poirot Explains", "C. S. Lewis Remembered", "D. H. Lawrence and Italy",
              "L. Frank Baum"]  # fmt: skip
    assert _titles(essays) == essays
    assert _titles(["I. A New Day", "Afterword"]) == ["I. A New Day", "Afterword"]
    model = ChapterModel()
    _load(model, [(title, ["Some words to read."], None) for title in essays])
    assert [section.label for section in model.sections] == [
        "M. POIROT EXPLAINS", "C. S. LEWIS REMEMBERED", "D. H. LAWRENCE AND ITALY",
        "L. FRANK BAUM",
    ]  # the converting screen's chapter label  # fmt: skip
