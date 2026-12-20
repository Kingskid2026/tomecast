"""Front matter is only looked for at the start of a book, so no scene, poem, prologue,
preface or story is left out as "front matter", and numbered chapters and chapter headings
are found where they start.

Every book here is built on the fly from public-domain text (Shakespeare, Yeats, Frost,
Dickens, Darwin, Austen, Melville, Conan Doyle, Lewis Carroll, O. Henry).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from html import escape
from pathlib import Path

import pytest
from format_factory import ALICE_1, ALICE_2, ALICE_3, fb2_document, sentences_of
from pdf_factory import PageBuilder, build_pdf

from tomecast.book import Book, Chapter
from tomecast.cleanup import (
    FRONT_MATTER_WORDS,
    CleanupResult,
    Matter,
    clean,
    find_matter,
    is_chapter_heading,
    is_numbered_chapter,
)
from tomecast.readers import read_fb2, read_html
from tomecast.readers.pdf import (
    _CONTENTS_LINE,
    _DOTTED_ENTRY,
    _ENTRY_REST,
    _ends_in_page_number,
    read_pdf,
)

LONG = " ".join(["word"] * 199) + " end."  # a section of the book: 200 words

MACBETH_I_1 = (
    "FIRST WITCH. When shall we three meet again In thunder, lightning, or in rain?",
    "SECOND WITCH. When the hurlyburly's done, When the battle's lost and won.",
    "THIRD WITCH. That will be ere the set of sun.",
    "ALL. Fair is foul, and foul is fair: Hover through the fog and filthy air.",
)
WHERE_MY_BOOKS_GO = (
    "All the words that I gather, And all the words that I write, Must spread out their "
    "wings untiring, And never rest in their flight, Till they come where your sad, sad heart "
    "is, And sing to you in the night, Beyond where the waters are moving, Storm-darkened or "
    "starry bright."
)
THE_PASTURE = (
    "I'm going out to clean the pasture spring; I'll only stop to rake the leaves away (And "
    "wait to watch the water clear, I may): I sha'n't be gone long.—You come too.",
    "I'm going out to fetch the little calf That's standing by the mother. It's so young It "
    "totters when she licks it with her tongue. I sha'n't be gone long.—You come too.",
)
PROLOGUE = (
    "Two households, both alike in dignity, In fair Verona, where we lay our scene, From "
    "ancient grudge break to new mutiny, Where civil blood makes civil hands unclean. From "
    "forth the fatal loins of these two foes."
)
CAROL_PREFACE = (
    "I have endeavoured in this Ghostly little book, to raise the Ghost of an Idea, which shall "
    "not put my readers out of humour with themselves, with each other, with the season, or "
    "with me. May it haunt their houses pleasantly, and no one wish to lay it.",
    "Their faithful Friend and Servant,",
    "C. D.",
    "December, 1843.",
)
SKETCH = (
    "I will here give a brief sketch of the progress of opinion on the Origin of Species. "
    "Until recently the great majority of naturalists believed that species were immutable "
    "productions, and had been separately created."
)  # 36 words
GIFT = "One dollar and eighty-seven cents. That was all. And sixty cents of it was in pennies."
SCANDAL = (
    "To Sherlock Holmes she is always the woman. I have seldom heard him mention her under any "
    "other name. In his eyes she eclipses and predominates the whole of her sex. It was not "
    "that he felt any emotion akin to love for Irene Adler. All emotions, and that one "
    "particularly, were abhorrent to his cold, precise but admirably balanced mind. He was, I "
    "take it, the most perfect reasoning and observing machine that the world has seen, but as "
    "a lover he would have placed himself in a false position."
)
RED_HEADED = (
    "I had called upon my friend, Mr. Sherlock Holmes, one day in the autumn of last year and "
    "found him in deep conversation with a very stout, florid-faced, elderly gentleman with "
    "fiery red hair. With an apology for my intrusion, I was about to withdraw when Holmes "
    "pulled me abruptly into the room and closed the door behind me."
)

# An afterword long enough to be part of the book, so the book isn't all front matter.
AFTERWORD = " ".join(["The stories first came out in a monthly magazine."] * 12)
# The opening of Tennyson's "A Dedication" (1864), a poem.
A_DEDICATION = (
    "Dear, near and true, no truer Time himself Can prove you, though he make you evermore "
    "Dearer and nearer, as the rapid of life Shoots to the fall, take this and pray that he "
    "Who wrote it, honouring your sweet faith in him, May trust himself."
)
BY_THE_SEA = "Why does the sea moan evermore? Shut out from heaven it makes its moan."


def _book(
    *chapters: tuple[str, Sequence[str]], title: str = "A Book", authors: Sequence[str] = ()
) -> Book:
    return Book(title, tuple(authors), "en", tuple(Chapter(t, tuple(p)) for t, p in chapters))


def _words(paragraphs: Sequence[str]) -> int:
    return sum(len(paragraph.split()) for paragraph in paragraphs)


def _voiced(result: CleanupResult) -> str:
    """Everything the audiobook will say, by default."""
    chapters = result.book.chapters
    return " ".join(text for i in result.kept for text in chapters[i].spoken_paragraphs())


def _assert_voiced(result: CleanupResult, *paragraphs: str) -> None:
    """Every sentence of ``paragraphs`` is voiced: none is lost as front matter."""
    voiced = " ".join(sentences_of([_voiced(result)]))
    for sentence in sentences_of(paragraphs):
        assert sentence in voiced


# --- Short sections: only at the very start (EPUB-01, F3) ------------------------------------


def test_a_short_scene_deep_in_the_book_is_kept() -> None:
    """The Complete Works of Shakespeare: the first numbered chapter comes near the end, and
    the short scenes before it are the plays themselves."""
    book = _book(
        ("The Complete Works of William Shakespeare", ("by William Shakespeare",)),
        ("Contents", ("THE SONNETS", "ALL'S WELL THAT ENDS WELL", "THE TRAGEDY OF MACBETH")),
        ("THE SONNETS", (LONG,)),
        ("ALL'S WELL THAT ENDS WELL", ()),
        ("ACT I", ()),
        ("SCENE I. Rossillon. A room in the Countess's palace.", (LONG,)),
        ("THE TRAGEDY OF MACBETH", ()),
        ("Contents", ("ACT I", "Scene I. An open Place.", "Scene II. A Camp near Forres.")),
        ("ACT I", ()),
        ("SCENE I. An open Place.", MACBETH_I_1),
        ("SCENE II. A Camp near Forres.", (LONG,)),
        ("I", (LONG,)),  # the first numbered chapter: a poem's first part
        ("II", (LONG,)),
        title="The Complete Works of William Shakespeare",
        authors=("William Shakespeare",),
    )

    result = clean(book)

    assert result.matter[:3] == (Matter.FRONT, Matter.CONTENTS, None)
    assert result.matter[7] is Matter.CONTENTS  # a play's own contents, by its title
    assert 9 in result.kept and _words(MACBETH_I_1) < FRONT_MATTER_WORDS
    _assert_voiced(result, *MACBETH_I_1)
    assert [result.book.chapters[i].title for i in result.kept if i < 9] == [
        "THE SONNETS",
        "ALL'S WELL THAT ENDS WELL",  # a play's heading is read out, as it should be
        "ACT I",
        "SCENE I. Rossillon. A room in the Countess's palace.",
        "THE TRAGEDY OF MACBETH",
        "ACT I",
    ]


def test_a_short_poem_in_the_middle_of_a_book_is_kept() -> None:
    """Yeats's Poetry: "Book I" of a long poem comes after a run of short poems."""
    book = _book(
        ("Titlepage", ()),
        ("Imprint", ("This edition is in the public domain.",)),
        ("Song of the Faeries", (LONG,)),
        ("Where My Books Go", (WHERE_MY_BOOKS_GO,)),
        ("Book I", (LONG,)),
        title="Poetry",
        authors=("W. B. Yeats",),
    )

    result = clean(book)

    assert result.matter == (Matter.FRONT, Matter.COPYRIGHT, None, None, None)
    _assert_voiced(result, WHERE_MY_BOOKS_GO)


def test_a_short_first_poem_after_the_title_page_is_kept() -> None:
    """Frost's North of Boston (Project Gutenberg): no numbered chapters, and the first poem
    is short. The dedication's section holds the contents."""
    book = _book(
        ("NORTH OF BOSTON", ("By Robert Frost",)),
        ("TO E. M. F. THIS BOOK OF PEOPLE", ("CONTENTS", "The Pasture", "Mending Wall")),
        ("The Pasture", THE_PASTURE),
        ("Mending Wall", (LONG,)),
        ("The Death of the Hired Man", (LONG,)),
        title="North of Boston",
        authors=("Robert Frost",),
    )

    result = clean(book)

    assert result.matter == (Matter.FRONT, Matter.CONTENTS, None, None, None)
    _assert_voiced(result, *THE_PASTURE)


def test_a_short_prologue_before_chapter_1_is_kept() -> None:
    book = _book(("Prologue", (PROLOGUE,)), ("Chapter 1", (LONG,)), ("Chapter 2", (LONG,)))

    result = clean(book)

    assert _words((PROLOGUE,)) < FRONT_MATTER_WORDS
    assert result.matter == (None, None, None)
    _assert_voiced(result, PROLOGUE)


def test_a_short_section_titled_as_front_matter_is_still_front_matter() -> None:
    book = _book(
        ("Title Page", ("Romeo and Juliet",)),
        ("Dedication", ("To the memory of my father.",)),
        ("Epigraph", ("All the world's a stage.",)),
        ("Prologue", (PROLOGUE,)),
        ("Chapter 1", (LONG,)),
    )

    assert find_matter(book) == (Matter.FRONT, Matter.FRONT, Matter.FRONT, None, None)


def test_the_authors_short_preface_is_kept_and_the_title_page_is_not() -> None:
    """A Christmas Carol (Project Gutenberg): the title page comes in pieces, then Dickens's
    own short preface, the contents and a list of illustrations, which is contents too."""
    book = _book(
        ("A CHRISTMAS CAROL", ()),
        ("IN PROSE", ("BEING",)),
        ("A Ghost Story of Christmas", ("BY",)),
        ("CHARLES DICKENS", ()),
        ("WITH ILLUSTRATIONS BY JOHN LEECH", ()),
        ("PREFACE", CAROL_PREFACE),
        ("CONTENTS", ("Marley's Ghost", "The First of the Three Spirits")),
        ("ILLUSTRATIONS", ("Marley's Ghost", "Mr. Fezziwig's Ball", "Ignorance and Want")),
        ("STAVE ONE.", ()),
        ("MARLEY'S GHOST.", (LONG,)),
        title="A Christmas Carol in Prose; Being a Ghost Story of Christmas",
        authors=("Charles Dickens",),
    )

    result = clean(book)

    assert result.matter[:9] == (Matter.FRONT,) * 5 + (None, Matter.CONTENTS, Matter.CONTENTS, None)
    _assert_voiced(result, *CAROL_PREFACE)


def test_front_matter_by_its_look_is_only_in_the_opening_run() -> None:
    """Untitled, empty and title-page-like sections count only before the first section of
    the book itself, never after it."""
    book = _book(
        ("", ("The Project Gutenberg eBook of A Book.",)),
        ("A Book", ("By A. Writer",)),
        ("Mending Wall", (LONG,)),
        ("", ("Something there is that doesn't love a wall.",)),
        ("Interlude", ()),
        ("A Book", (LONG,)),
        title="A Book",
        authors=("A. Writer",),
    )

    assert find_matter(book) == (Matter.FRONT, Matter.FRONT, None, None, None, None)


@pytest.mark.parametrize(
    ("opening", "front"),
    [
        ("BY MARK TWAIN", True),
        ("by Mary Wollstonecraft (Godwin) Shelley", True),
        ("Translated by Isabel F. Hapgood", True),
        ("Mark Twain", True),
        ("By morning, the snow had stopped.", False),
        ("By the time we reached the river we were wet through.", False),
        ("By the Sea", False),
    ],
)
def test_a_short_section_opening_with_a_credit_line_is_a_title_page(
    opening: str, front: bool
) -> None:
    book = _book(
        ("The Raft", (opening, "Short.")),
        ("Chapter 1", (LONG,)),
        title="The Adventures of Tom Sawyer",
        authors=("Mark Twain",),
    )

    assert find_matter(book)[0] is (Matter.FRONT if front else None)


def test_a_short_first_poem_titled_like_a_credit_line_is_kept() -> None:
    book = _book(
        ("Titlepage", ()),
        (
            "By the Sea",
            ("Why does the sea moan evermore? Shut out from heaven it makes its moan.",),
        ),
        ("Chapter 1", (LONG,)),
        title="Poems",
        authors=("Christina Rossetti",),
    )

    assert find_matter(book) == (Matter.FRONT, None, None)


def test_a_title_page_titled_with_a_credit_line_is_front_matter() -> None:
    """Alice's Adventures in Wonderland (Project Gutenberg HTML, no author in its metadata):
    the title page's "by Lewis Carroll" heading names a section of its own."""
    book = _book(
        ("", ("*** START OF THE PROJECT GUTENBERG EBOOK 11 ***",)),
        ("Alice\u2019s Adventures in Wonderland", ()),
        ("by Lewis Carroll", ("THE MILLENNIUM FULCRUM EDITION 3.0",)),
        ("Contents", ("CHAPTER I.", "Down the Rabbit-Hole", "CHAPTER II.", "The Pool of Tears")),
        ("CHAPTER I. Down the Rabbit-Hole", (ALICE_1, ALICE_2)),
        ("CHAPTER II. The Pool of Tears", (ALICE_3,)),
        title="Alice\u2019s Adventures in Wonderland | Project Gutenberg",
    )

    result = clean(book)

    assert result.matter == (Matter.FRONT,) * 3 + (Matter.CONTENTS, None, None)
    _assert_voiced(result, ALICE_1, ALICE_2, ALICE_3)


@pytest.mark.parametrize(
    ("title", "text", "front"),
    [
        ("by Lewis Carroll", "LONDON: MACMILLAN AND CO. 1865.", True),
        ("Translated by Isabel F. Hapgood", "New York: Thomas Y. Crowell & Co.", True),
        ("BY MARK TWAIN", "Illustrated", True),  # the author
        # A title page's credit with an epigraph under it: the epigraph is the book's.
        ("by Lewis Carroll", BY_THE_SEA, False),
        ("BY THE SEA", BY_THE_SEA, False),
        ("By Moonlight", BY_THE_SEA, False),
        ("BY MOONLIGHT", BY_THE_SEA, False),
    ],
)
def test_a_short_section_titled_with_a_credit_line(title: str, text: str, front: bool) -> None:
    """A credit line as a title marks a title page when it can't be a poem's title: "by" in
    lowercase, as Project Gutenberg sets it, a translator's credit, or the author's name. A
    sentence of the book's own under it (an epigraph, a poem) is read, title page and all."""
    book = _book(
        ("Titlepage", ()),
        (title, (text,)),
        ("Chapter 1", (LONG,)),
        title="Poems",
        authors=("Mark Twain",),
    )

    result = clean(book)

    assert result.matter == (Matter.FRONT, Matter.FRONT if front else None, None)
    if not front:
        _assert_voiced(result, text)


def test_short_sections_are_front_matter_only_in_the_first_few_sections() -> None:
    # Short untitled pages that look like a title page's (a credit line).
    book = _book(
        *[("", ("by A. Writer",))] * 12,
        ("Chapter 1", (LONG,)),
    )

    matter = find_matter(book)

    assert matter[:10] == (Matter.FRONT,) * 10
    assert matter[10:] == (None, None, None)


# --- Titles: only short sections (EPUB-02, R01, F3) ------------------------------------------


def test_a_long_section_with_edition_in_its_title_is_kept() -> None:
    preface = " ".join([GIFT] * 67 + ["Three times Della counted it. That was all."])
    book = _book(
        ("There are several editions of this ebook", ("46", "(First Edition, 1843)")),
        ("Preface to the Second Edition", (preface,)),
        ("An Historical Sketch of the Progress of Opinion, to the First Edition", (SKETCH,) * 94),
        ("Chapter 1", (LONG,)),
    )

    result = clean(book)

    assert _words((preface,)) == 1080
    assert result.matter == (Matter.FRONT, None, None, None)
    _assert_voiced(result, preface, SKETCH)


def test_a_long_section_titled_like_the_book_is_kept() -> None:
    """Pride and Prejudice (Project Gutenberg): the contents entry named like the book also
    holds Saintsbury's preface. A 40-word title page named like the book is still one."""
    preface = " ".join([GIFT] * 87)  # 1,392 words
    book = _book(
        ("PRIDE. and PREJUDICE", ("by Jane Austen", "with a Preface by Saintsbury", preface)),
        ("Chapter I.", (LONG,)),
        title="Pride and Prejudice",
        authors=("Jane Austen",),
    )
    title_page = _book(
        ("Pride and Prejudice", (" ".join(["Pride and Prejudice, by Jane Austen."] * 6),)),
        ("Chapter I.", (LONG,)),
        title="Pride and Prejudice",
    )

    result = clean(book)

    assert 1400 <= _words(book.chapters[0].paragraphs) < 1500
    assert result.matter == (None, None)
    _assert_voiced(result, preface)
    assert _words(title_page.chapters[0].paragraphs) == 36
    assert find_matter(title_page) == (Matter.FRONT, None)


def test_a_dedication_letter_too_long_for_a_dedication_page_is_kept() -> None:
    """The Prince opens with Machiavelli's 438-word letter to Lorenzo de' Medici."""
    letter = " ".join([GIFT] * 28)  # 448 words
    book = _book(
        ("Dedication", (letter,)),
        ("Dedication", ("To the memory of my father.",)),
        ("Chapter I", (LONG,)),
    )

    assert find_matter(book) == (None, Matter.FRONT, None)


def test_a_story_filed_under_the_books_title_is_kept() -> None:
    """A single-story book laid out like a Standard Ebooks edition: a title page, the story
    in a section named like the book, and a colophon."""
    story = (GIFT,) * 40
    book = _book(
        ("Titlepage", ()),
        ("The Gift of the Magi", story),
        ("Colophon", ("The Gift of the Magi was published in 1905.",) * 10),
        title="The Gift of the Magi",
        authors=("O. Henry",),
    )

    result = clean(book)

    assert result.matter == (Matter.FRONT, None, None)
    _assert_voiced(result, GIFT)


def test_a_whole_book_in_one_long_paragraph_titled_like_the_book_is_cleaned_fast() -> None:
    """A plain-text book with no blank lines is one section, titled like the book, holding one
    paragraph of the whole text. It's too long to be a title page, so its text is checked for
    contents and index lines, and that check looks only at the end of each line: the time
    doesn't grow with the square of the paragraph's length."""
    paragraph = " ".join([GIFT] * 600)
    book = _book(("The Gift of the Magi", (paragraph,)), title="The Gift of the Magi")

    start = time.perf_counter()
    result = clean(book)
    elapsed = time.perf_counter() - start

    assert len(paragraph) > 50_000
    assert result.matter == (None,)
    _assert_voiced(result, GIFT)
    assert elapsed < 2.0  # it was minutes


def test_stories_under_an_html_h1_with_the_books_title_are_voiced(tmp_path: Path) -> None:
    """An HTML book whose <h1> is the book's title, with its stories in <h3>s."""
    body = (
        "<h1>The Adventures of Sherlock Holmes</h1>"
        f"<h3>I. A Scandal in Bohemia</h3><p>{escape(SCANDAL)}</p>"
        f"<h3>II. The Red-Headed League</h3><p>{escape(RED_HEADED)}</p>"
        f"<h2>Afterword</h2><p>{escape(AFTERWORD)}</p>"
    )
    page = (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        "<title>The Adventures of Sherlock Holmes</title></head>"
        f"<body>{body}</body></html>"
    )
    path = tmp_path / "holmes.html"
    path.write_text(page, encoding="utf-8")

    book = read_html(path)
    result = clean(book)

    assert FRONT_MATTER_WORDS < _words((SCANDAL, RED_HEADED)) < 400
    # The <h3> stories are chapters of their own under the <h1> title (see chapter_level in
    # readers/_markup.py), so the <h1> is a title page with no text, and only it is skipped.
    assert [chapter.title for chapter in book.chapters] == [
        "The Adventures of Sherlock Holmes",
        "I. A Scandal in Bohemia",
        "II. The Red-Headed League",
        "Afterword",
    ]
    assert book.chapters[0].paragraphs == ()
    assert result.skipped == frozenset({0})
    _assert_voiced(result, SCANDAL, RED_HEADED, AFTERWORD)


def test_untitled_fb2_sections_under_the_books_title_are_voiced(tmp_path: Path) -> None:
    """An FB2 book whose <body> title is the book's title, with untitled sections."""
    body = (
        "<title><p>Alice's Adventures in Wonderland</p></title>"
        f"<section><p>{escape(ALICE_1)}</p><p>{escape(ALICE_2)}</p></section>"
        f"<section><p>{escape(ALICE_3)}</p></section>"
        f"<section><title><p>Afterword</p></title><p>{escape(AFTERWORD)}</p></section>"
    )
    path = tmp_path / "alice.fb2"
    path.write_bytes(fb2_document(body, title="Alice's Adventures in Wonderland"))

    result = clean(read_fb2(path))

    assert result.skipped == frozenset()
    _assert_voiced(result, ALICE_1, ALICE_2, ALICE_3, AFTERWORD)


def test_a_title_page_with_a_list_of_chapters_is_contents() -> None:
    """Moby-Dick (Project Gutenberg): the section named like the book is its title page and
    a list of its chapters, too long for a title page. The "ETYMOLOGY." heading right before
    the book is read, as a part's heading would be."""
    chapters = [f"CHAPTER {n}. The Chapter Called Number {n}." for n in range(1, 101)]
    book = _book(
        ("MOBY-DICK; or, THE WHALE.", ("By Herman Melville", "CONTENTS", *chapters)),
        ("ETYMOLOGY.", ()),
        ("Chapter 1. Loomings.", (LONG,)),
        title="Moby Dick; Or, The Whale",
        authors=("Herman Melville",),
    )
    preface = _book(
        ("Preface", ("Chapter I sets out the plan. " + " ".join([GIFT] * 10),)),
        ("Chapter I", (LONG,)),
    )

    assert find_matter(book) == (Matter.CONTENTS, None, None)
    assert find_matter(preface) == (None, None)


# --- Contents, copyright and index titles in the opening part (EPUB-17) ----------------------


def test_contents_after_a_long_title_page_is_flagged() -> None:
    """Alice's Adventures in Wonderland, illustrated by Arthur Rackham (Project Gutenberg):
    no numbered chapters, and a long title page with a proem before the contents."""
    book = _book(
        ("", ("There are several editions of this ebook in the Project Gutenberg collection.",)),
        ("ALICE'S ADVENTURES IN WONDERLAND", ("Printed in England", LONG)),
        ("CONTENTS", ("PAGE", "I.", "Down the Rabbit-hole", "1", "II.", "The Pool of Tears")),
        ("Down the Rabbit-Hole", (ALICE_1, ALICE_2, LONG)),
        ("The Pool of Tears", (ALICE_3, LONG)),
        ("Copyright", ("Printed in England.",)),
        ("A Caucus-Race and a Long Tale", (LONG,)),
        title="Alice's Adventures in Wonderland, Illustrated by Arthur Rackham",
        authors=("Lewis Carroll",),
    )

    assert find_matter(book) == (Matter.FRONT, None, Matter.CONTENTS, None, None, None, None)


def test_without_numbered_chapters_the_opening_part_is_in_the_first_half() -> None:
    """A History of Mathematics (Project Gutenberg PDF): the index is near the end, before
    the licence, so it isn't the book's opening."""
    book = _book(
        ("Introduction", (LONG,)),
        ("First Period", (LONG,)),
        ("Second Period", (LONG,)),
        ("Index", ("Abacus, 12", "Archimedes, 40", "Euclid, 33", "Zero, 7")),
        ("Project Gutenberg License", (LONG,)),
    )

    assert find_matter(book) == (None,) * 5


def test_an_essay_titled_like_copyright_past_the_opening_run_is_kept() -> None:
    """A book of essays without numbered chapters: "The Law of Copyright" is an essay, not
    a copyright page, once the book itself has begun."""
    essay = " ".join(["An author's right in his own work lasts for a term of years."] * 37)
    book = _book(
        ("Preface", (LONG,)),
        ("On Reading", (LONG,)),
        ("On Libraries", (LONG,)),
        ("The Law of Copyright", (essay,)),
        *[(f"On {topic}", (LONG,)) for topic in ("Style", "Letters", "Critics", "Poets")],
        title="Essays",
    )

    result = clean(book)

    assert 400 < _words((essay,)) < 500
    assert result.matter == (None,) * 8
    assert 3 in result.kept
    _assert_voiced(result, essay)


def test_a_poem_called_a_dedication_past_the_opening_run_is_kept() -> None:
    """A book of poems without numbered chapters: after the first poem, a short poem called
    "A Dedication" is a poem. A "Contents" there is still the contents."""
    book = _book(
        ("Titlepage", ()),
        ("Spring", (LONG,)),
        ("Summer", (LONG,)),
        ("A Dedication", (A_DEDICATION,)),
        ("Contents", ("Spring", "Summer", "A Dedication", "Autumn", "Winter")),
        *[(season, (LONG,)) for season in ("Autumn", "Winter", "Night", "Day", "The Sea")],
        title="Poems",
        authors=("Alfred Tennyson",),
    )

    result = clean(book)

    assert result.matter[:5] == (Matter.FRONT, None, None, None, Matter.CONTENTS)
    assert result.matter[5:] == (None,) * 5
    _assert_voiced(result, A_DEDICATION)


def test_a_title_that_only_names_front_matter_counts_past_the_opening_run() -> None:
    """Lectures on Elementary Mathematics (Project Gutenberg PDF): no numbered chapters, and
    a long "Front Matter." section ends the opening run. The title page after it, called
    "Frontispiece.", and an empty "Main Matter." are still front matter."""
    title_page = (
        "LECTURES ON ELEMENTARY MATHEMATICS BY JOSEPH LOUIS LAGRANGE FROM THE FRENCH BY "
        "THOMAS J. McCORMACK"
    )
    book = _book(
        ("", ("The Project Gutenberg EBook of Lectures on Elementary Mathematics.",)),
        ("PG Boilerplate.", ("This eBook is for the use of anyone anywhere at no cost.",)),
        ("Transcriber's Note.", ("Minor typographical corrections have been made.",)),
        ("Front Matter.", (LONG,)),
        ("Frontispiece.", (title_page,)),
        ("Preface.", (LONG,)),
        ("Biographical Sketch.", (LONG,)),
        ("Contents.", ("Preface . . . v", "Lecture I . . . 1", "Lecture II . . . 23")),
        ("Main Matter.", ()),
        *[(f"Lecture {n}. On Arithmetic.", (LONG,)) for n in ("I", "II", "III", "IV", "V")],
        *[(f"Appendix {n}.", (LONG,)) for n in ("I", "II", "III", "IV", "V")],
        title="Lectures on Elementary Mathematics",
        authors=("Joseph Louis Lagrange",),
    )

    matter = find_matter(book)

    assert matter[:9] == (
        Matter.FRONT,
        Matter.FRONT,
        Matter.FRONT,
        None,
        Matter.FRONT,
        None,
        None,
        Matter.CONTENTS,
        Matter.FRONT,
    )
    assert matter[9:] == (None,) * 10


def test_a_half_title_past_the_opening_run_is_front_matter() -> None:
    """The Importance of Being Earnest (Standard Ebooks): the half-title page comes after the
    cast list, which is part of the play."""
    cast = ("John Worthing, J. P.", "Algernon Moncrieff", "Lady Bracknell", "Cecily Cardew")
    scenes = (
        "Act I: Algernon Moncrieff\u2019s Flat in Half-Moon Street, W.",
        "Act II: The Garden at the Manor House, Woolton.",
        "Act III: Drawing-Room at the Manor House, Woolton.",
    )
    book = _book(
        ("Titlepage", ()),
        ("Imprint", ("This ebook is the product of many hours of hard work by volunteers.",)),
        ("Dramatis Personae", cast),
        ("The Scenes of the Play", scenes),
        ("The Importance of Being Earnest", ("A Trivial Comedy for Serious People",)),
        *[(f"Act {act}", (LONG,)) for act in ("I", "II", "III")],
        ("Colophon", (LONG,)),
        ("Afterword", (AFTERWORD,)),
        title="The Importance of Being Earnest",
        authors=("Oscar Wilde",),
    )

    result = clean(book)

    assert result.matter[:6] == (
        Matter.FRONT,
        Matter.COPYRIGHT,
        None,
        None,
        Matter.FRONT,
        None,
    )
    _assert_voiced(result, *cast, *scenes)


# --- Numbered chapters: "1 Purpose" (PDF-04) -------------------------------------------------


@pytest.mark.parametrize(
    ("title", "numbered"),
    [
        ("1 Purpose", True),
        ("3 The Card", True),
        ("5 Ratios Expressed as Triangle-measures.", True),
        ("2.1 Applicability", True),
        ("40 Appendix.", True),
        ("CHAPTER I.", True),
        ("I Remember", False),
        ("1984 Revisited", False),
        ("Preface", False),
    ],
)
def test_numbered_chapter_titles(title: str, numbered: bool) -> None:
    assert is_numbered_chapter(title) is numbered


def test_short_numbered_sections_are_never_front_matter() -> None:
    """Chapters titled "N Title", with subsections titled "N.M Title" (a NIST publication)."""
    long = " ".join(["Della counted it again, and the next day would be Christmas."] * 20)
    book = _book(
        ("Withdrawn Publication", (long,)),
        ("1 Purpose", (GIFT,)),
        ("2 The Flat", (long,)),
        ("3 The Card", ("A card bore the name Mr. James Dillingham Young.",)),
        ("4 The Hair", (long,)),
        ("4.1 The Watch", (long,)),
        title="The Gift of the Magi",
        authors=("O. Henry",),
    )

    result = clean(book)

    assert result.matter == (None,) * 6
    _assert_voiced(result, GIFT, "A card bore the name Mr. James Dillingham Young.")


def test_a_title_page_titled_with_a_number_is_still_front_matter() -> None:
    """Twelve Years a Slave: a title page called "12 Years a Slave" isn't a numbered chapter,
    so the copyright page and contents after it are still found. Two "N Title" sections after
    the first are chapters; a lone one ("3 A.M.") isn't, so the poems before it aren't the
    opening part of the book."""
    book = _book(
        ("12 Years a Slave", ("by Solomon Northup",)),
        ("Copyright", ("Entered according to Act of Congress, in the year 1853.",)),
        ("Contents", ("Chapter I . . . 17", "Chapter II . . . 25", "Chapter III . . . 37")),
        ("Chapter I", (LONG,)),
        ("Chapter II", (LONG,)),
        title="Twelve Years a Slave",
        authors=("Solomon Northup",),
    )
    poems = _book(
        ("100 Poems", ()),
        ("Contents", ("Spring 1", "Summer 2", "Autumn 3")),
        ("1 Spring", (LONG,)),
        ("2 Summer", (LONG,)),
        title="A Hundred Poems",
    )
    lone = _book(
        ("Titlepage", ()),
        ("Preface", (LONG,)),
        ("A Dedication", (A_DEDICATION,)),
        ("3 A.M.", (LONG,)),
        ("Midnight", (LONG,)),
        title="Poems",
    )

    assert find_matter(book) == (Matter.FRONT, Matter.COPYRIGHT, Matter.CONTENTS, None, None)
    assert find_matter(poems) == (Matter.FRONT, Matter.CONTENTS, None, None)
    assert find_matter(lone) == (Matter.FRONT, None, None, None, None)


# --- Chapter headings: "CHAPTER I." (PDF-15) -------------------------------------------------


@pytest.mark.parametrize(
    ("line", "heading"),
    [
        ("CHAPTER I.", True),
        ("PART II.", True),
        ("BOOK I.", True),
        ("Chapter 12.", True),
        ("Chapter 3:", True),
        ("CHAPTER I", True),
        ("Chapter III. The Pool of Tears", True),
        ("Chapter 3 was the hardest to write.", False),
        ("Chapters 3 and 4.", False),
    ],
)
def test_a_chapter_heading_may_end_in_a_full_stop(line: str, heading: bool) -> None:
    assert is_chapter_heading(line) is heading


def test_a_chapter_i_line_with_a_full_stop_starts_a_chapter_in_a_pdf(tmp_path: Path) -> None:
    """A PDF without bookmarks, its "CHAPTER I." lines set in the body's type. On the
    contents page, the same lines head each chapter's entries: they don't start chapters."""
    stories = (
        ("I", ("The Gift", "The Flat", "The Card", "The Hair"), "One dollar and eighty cents."),
        ("II", ("The Watch", "The Combs", "The Chop", "The Supper"), "There was nothing to do."),
    )
    contents = PageBuilder()
    contents.heading("CONTENTS", size=16).line("Preface . . . . . . . . . . . . . . . . . . v")
    pages = [contents.page]
    for number, (roman, entries, text) in enumerate(stories):
        contents.gap(10).line(f"CHAPTER {roman}.", x=180).gap(10)
        for page_number, entry in enumerate(entries, start=3 + 4 * number):
            contents.line(f"{entry} . . . . . . . . . . . . . . . . {page_number}")
        page = PageBuilder()
        page.line(f"CHAPTER {roman}.", x=180).gap(14)
        page.paragraph([text])
        pages.append(page.page)
    path = build_pdf(tmp_path / "plain.pdf", pages)

    result = clean(read_pdf(path))

    assert [c.title for c in result.book.chapters] == ["CONTENTS", "CHAPTER I.", "CHAPTER II."]
    assert result.matter == (Matter.CONTENTS, None, None)
    _assert_voiced(result, *(text for _, _, text in stories))


@pytest.mark.parametrize(
    "headings",
    [
        ("CHAPTER I", "CHAPTER II"),
        ("CHAPTER 1", "CHAPTER 2"),
        ("Chapter 12", "Chapter 13"),
        ("PART 3", "PART 4"),
        ("CHAPTER I. Early Life", "CHAPTER II. London"),
        ("CHAPTER IV. The Treaty of 1815", "CHAPTER V. London"),
        ("Chapter 4: The Election of 1860", "Chapter 5: The War"),
    ],
    ids=["roman", "arabic", "arabic-title-case", "part", "with-title", "year-title", "year-colon"],
)
@pytest.mark.parametrize("dates_first", [False, True], ids=["paragraph-first", "dates-first"])
def test_a_chapter_with_a_list_of_dates_still_starts_in_a_pdf(
    tmp_path: Path, headings: tuple[str, str], dates_first: bool
) -> None:
    """A PDF without bookmarks: Chapter I's page has a list of dates, so most of its lines
    end in a number, as a contents page's do. Its heading is still a heading, not a contents
    entry, so the chapter isn't lost in the contents: the chapter's own number ("CHAPTER 1")
    isn't a page number, a row of the list under it ("Born at Stratford 1564") has no dot
    leaders, so it isn't the entry for that line, and a year isn't a page number in a short
    PDF, so neither the rows nor a title such as "The Treaty of 1815" make it an entry."""
    paragraph = [
        "William Shakespeare was born in the market town of Stratford,",
        "where his father was a glover and an alderman, and went to the",
        "grammar school there, learning his Latin and a little Greek",
        "before he left for London and the playhouses of the city.",
    ]
    dates = [
        "Born at Stratford 1564",
        "Married Anne Hathaway 1582",
        "Went to London 1587",
        "Globe Theatre built 1599",
        "Died at Stratford 1616",
    ]
    later = "In London he found work at the playhouses, acting and then writing plays."
    contents = PageBuilder()
    contents.heading("CONTENTS", size=16)
    for number, entry in enumerate(("Preface", "Early Life", "London", "The Globe"), start=1):
        contents.line(f"{entry} . . . . . . . . . . . . . . . . . . . {number}")
    first = PageBuilder()
    first.line(headings[0], x=180).gap(14)
    if dates_first:
        for date in dates:
            first.line(date)
        first.gap(10).paragraph(paragraph)
    else:
        first.paragraph(paragraph).gap(10)
        for date in dates:
            first.line(date)
    second = PageBuilder()
    second.line(headings[1], x=180).gap(14)
    second.paragraph([later])
    path = build_pdf(tmp_path / "life.pdf", [contents.page, first.page, second.page])

    result = clean(read_pdf(path))

    assert [c.title for c in result.book.chapters] == ["CONTENTS", *headings]
    assert result.matter == (Matter.CONTENTS, None, None)
    _assert_voiced(result, " ".join(paragraph), later)
    voiced = _voiced(result)
    assert all(date in voiced for date in dates)


_PAGE_NUMBER_PATTERNS = {"line": _CONTENTS_LINE, "dotted": _DOTTED_ENTRY, "rest": _ENTRY_REST}


@pytest.mark.parametrize(
    ("pattern", "line", "pages", "page_number"),
    [
        ("line", "Down the Rabbit-Hole . . . . 1", 300, True),
        ("line", "Preface xi", 300, True),
        ("line", "The Last Chapter 999", 12, True),
        ("line", "Born at Stratford 1564", 300, False),
        ("line", "Born at Stratford 1564", 1564, True),
        ("line", "Index 1012", 1100, True),
        ("dotted", "The Gift . . . . 3", 300, True),
        ("dotted", "The Battle . . . . 1815", 300, False),
        ("dotted", "Born at Stratford 1564", 2000, False),
        ("rest", ". The Combs 11", 300, True),
        ("rest", ". The Treaty of 1815", 300, False),
        ("rest", ": The Election of 1860", 300, False),
        ("rest", " . . . . ix", 300, True),
    ],
)
def test_a_year_is_not_a_page_number_in_a_short_pdf(
    pattern: str, line: str, pages: int, page_number: bool
) -> None:
    """A number up to 999 at the end of a contents line can be a page number in any PDF; a
    bigger one, such as a year, only in a PDF with that many pages."""
    assert _ends_in_page_number(_PAGE_NUMBER_PATTERNS[pattern], line, pages) is page_number


def test_a_list_of_dates_in_one_line_blocks_doesnt_hide_a_chapter_in_a_pdf(
    tmp_path: Path,
) -> None:
    """The rows of a chronology right under "CHAPTER I", each a one-line block of its own
    (indented short lines), end in a number but have no dot leaders: none is taken for the
    line's contents entry, so the chapter still starts there."""
    dates = ("Born at Stratford 1564", "Went to London 1587", "Died at Stratford 1616")
    paragraph = [
        "William Shakespeare was born in the market town of Stratford, where his",
        "father was a glover and an alderman.",
    ]
    later = "In London he found work at the playhouses, acting and then writing plays."
    contents = PageBuilder()
    contents.heading("CONTENTS", size=16)
    for number, entry in enumerate(("Preface", "Early Life", "London"), start=1):
        contents.line(f"{entry} . . . . . . . . . . . . . . . . . . . {number}")
    first = PageBuilder()
    first.line("CHAPTER I", x=180).gap(14)
    for date in dates:
        first.line(date, indent=18)
    first.paragraph(paragraph)
    second = PageBuilder()
    second.line("CHAPTER II", x=180).gap(14)
    second.paragraph([later])
    path = build_pdf(tmp_path / "dates.pdf", [contents.page, first.page, second.page])

    result = clean(read_pdf(path))

    assert [c.title for c in result.book.chapters] == ["CONTENTS", "CHAPTER I", "CHAPTER II"]
    assert result.matter == (Matter.CONTENTS, None, None)
    _assert_voiced(result, " ".join(paragraph), later)
    assert all(date in _voiced(result) for date in dates)


def test_arabic_contents_entries_dont_start_chapters_in_a_pdf(tmp_path: Path) -> None:
    """Contents entries with Arabic chapter numbers are still entries: "CHAPTER 1." over a
    dotted entry, "CHAPTER 2. The Watch . . . 7" and "Chapter 3 . . . 9" (a page number after
    the line's own title or leaders), and "CHAPTER 4. The Combs 11" (after its title)."""
    texts = (
        "One dollar and eighty-seven cents. That was all.",
        "There were two possessions in which they both took a mighty pride.",
        "Della finished her cry and attended to her cheeks with the powder rag.",
        "Jim stepped inside the door, as immovable as a setter at the scent of quail.",
    )
    contents = PageBuilder()
    contents.heading("CONTENTS", size=16).line("Preface . . . . . . . . . . . . . . . . . . v")
    contents.gap(10).line("CHAPTER 1.", x=180).gap(10)
    contents.line("The Gift . . . . . . . . . . . . . . . . . . 3")
    contents.line("The Flat . . . . . . . . . . . . . . . . . . 5")
    contents.gap(10).line("CHAPTER 2. The Watch . . . . . . . . . . . . . 7")
    contents.gap(10).line("Chapter 3 . . . . . . . . . . . . . . . . . . 9")
    contents.gap(10).line("CHAPTER 4. The Combs 11")
    pages = [contents.page]
    for number, text in enumerate(texts, start=1):
        page = PageBuilder()
        page.line(f"CHAPTER {number}", x=180).gap(14)
        page.paragraph([text])
        pages.append(page.page)
    path = build_pdf(tmp_path / "arabic.pdf", pages)

    result = clean(read_pdf(path))

    assert [c.title for c in result.book.chapters] == [
        "CONTENTS",
        "CHAPTER 1",
        "CHAPTER 2",
        "CHAPTER 3",
        "CHAPTER 4",
    ]
    assert result.matter == (Matter.CONTENTS, None, None, None, None)
    _assert_voiced(result, *texts)


def test_contents_entries_with_lines_between_dont_start_chapters_in_a_pdf(
    tmp_path: Path,
) -> None:
    """Science and Hypothesis (Project Gutenberg PDF): in the contents, "PART I." has the
    part's name under it before the first entry, and "CHAPTER II." a "PAGE" label."""
    texts = (
        "The very possibility of mathematical science seems an insoluble contradiction.",
        "If we want to know what the mathematicians mean by a continuum, it is useless to "
        "appeal to geometry.",
    )
    contents = PageBuilder()
    contents.heading("CONTENTS", size=16)
    for entry, number in (("Translator's Note", "v"), ("Introduction", "ix"), ("Preface", "xxi")):
        contents.line(f"{entry} . . . . . . . . . . . . . . . . . . . . {number}")
    contents.line("PART I.", x=190).line("NUMBER AND MAGNITUDE.", x=160, size=9)
    contents.line("CHAPTER I. On the Nature of Mathematical Reasoning . . . . . . 1")
    contents.line("CHAPTER II.", x=180).line("PAGE", x=340, size=8)
    contents.line("Mathematical Magnitude and Experiment . . . . . . . . . . . 22")
    contents.line("PART II.", x=190).line("SPACE.", x=195, size=9)
    contents.line("CHAPTER III. Non-Euclidean Geometries . . . . . . . . . . . 42")
    pages = [contents.page]
    for roman, text in zip(("I", "II"), texts, strict=True):
        page = PageBuilder()
        page.line(f"CHAPTER {roman}.", x=180).gap(14)
        page.paragraph([text])
        pages.append(page.page)
    path = build_pdf(tmp_path / "science.pdf", pages)

    result = clean(read_pdf(path))

    assert [c.title for c in result.book.chapters] == ["CONTENTS", "CHAPTER I.", "CHAPTER II."]
    assert result.matter == (Matter.CONTENTS, None, None)
    _assert_voiced(result, *texts)


@pytest.mark.parametrize(
    "title",
    ["A Scandal in Bohemia", "A Scandal in Bohemia and Other Stories", "Arthur Conan Doyle"],
)
def test_a_short_opening_with_prose_under_the_book_s_title_is_read(title: str) -> None:
    """A short opening section titled as the book (or with part of its title, or its
    author's name) is a title page, unless it has a paragraph of prose: then it's the text
    under the title, as a fact sheet sets its opening paragraph, and it's read. A half-title
    page without prose is still front matter."""
    opening = SCANDAL.rsplit(" He was, I take it", 1)[0]  # 76 words
    assert len(opening.split()) < FRONT_MATTER_WORDS
    book = _book(
        (title, (opening,)),
        ("II", (LONG,)),
        title="A Scandal in Bohemia",
        authors=("Arthur Conan Doyle",),
    )
    half_title = _book(
        ("A Scandal in Bohemia", ("Arthur Conan Doyle",)),
        ("I", (LONG,)),
        title="A Scandal in Bohemia",
        authors=("Arthur Conan Doyle",),
    )

    result = clean(book)

    assert result.matter == (None, None)
    _assert_voiced(result, opening)
    assert clean(half_title).matter == (Matter.FRONT, None)


def test_an_empty_opening_section_titled_in_lowercase_is_read() -> None:
    """A PDF reader can take a line carried on from the line before for a heading ("called to
    order by the Speaker.", in type bigger than a page of small print). The section it
    starts may have no text of its own, but its title isn't a title page's: it starts in
    lowercase. It's read, not skipped as empty front matter. An empty section titled with a
    credit line ("by Lewis Carroll") still is front matter."""
    book = _book(
        ("Congressional Record", ()),
        ("called to order by the Speaker.", ()),
        ("PRAYER", (LONG,)),
        title="Congressional Record",
    )
    credit = _book(("by Lewis Carroll", ()), ("I", (LONG,)), title="Alice")

    result = clean(book)

    assert result.matter == (Matter.FRONT, None, None)
    assert result.book.chapters[1].title == "called to order by the Speaker."
    assert clean(credit).matter == (Matter.FRONT, None)
