"""Tests for the FB2 reader. Every book is built on the fly by ``format_factory``."""

import time
import tracemalloc
from pathlib import Path
from typing import NoReturn

import pytest
from format_factory import (
    ALICE_1,
    ALICE_2,
    ALICE_3,
    CHAPTERS,
    FB2_NAMESPACES,
    ISHMAEL,
    expected_source_text,
    fb2_document,
    fb2_sections,
    paragraphs_of,
    png,
    sentences_of,
    spoken_sentences,
    titles_of,
)

from tomecast.book import MARKER_END, MARKER_START, Block, Role
from tomecast.cleanup import CleanupOptions, clean
from tomecast.readers import InvalidEbookError, _markup, fb2, read_fb2
from tomecast.readers._markup import MAX_TAGS
from tomecast.readers.fb2 import MAX_DEPTH, parse_fb2


def _write(tmp_path: Path, data: bytes, name: str = "book.fb2") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_titled_sections_become_chapters(tmp_path: Path) -> None:
    path = _write(tmp_path, fb2_document(fb2_sections(CHAPTERS)))

    book = read_fb2(path)

    assert titles_of(book) == ["Down the Rabbit-Hole", "The Pool of Tears"]
    assert paragraphs_of(book) == [[ALICE_1, ALICE_2], [ALICE_3, ISHMAEL]]


def test_nested_sections_start_chapters_in_reading_order(tmp_path: Path) -> None:
    body = (
        "<section><title><p>Part</p><p>One</p></title><epigraph><p>An epigraph.</p></epigraph>"
        "<section><title><p>First</p></title><p>Alpha.</p><empty-line/><p>Beta.</p></section>"
        "<section><title><p>Second</p></title><p>Gamma.</p>"
        "<section><title><p>Deeper</p></title><p>Delta.</p></section></section>"
        "<section><p>Untitled sections stay in the chapter before.</p></section></section>"
    )

    book = read_fb2(_write(tmp_path, fb2_document(body)))

    assert titles_of(book) == ["Part One", "First", "Second", "Deeper"]
    assert paragraphs_of(book) == [
        ["An epigraph."],
        ["Alpha.", "Beta."],
        ["Gamma."],
        ["Delta.", "Untitled sections stay in the chapter before."],
    ]


def test_inline_markup_poems_and_tables_are_kept_as_text(tmp_path: Path) -> None:
    body = (
        "<section><title><p>Mixed</p></title>"
        "<p>Some <emphasis>stressed</emphasis> and <strong>bold</strong> words<a l:href='#n1' "
        "type='note'>[1]</a>.</p>"
        "<poem><title><p>A Poem</p></title><stanza><v>Line one,</v><v>line two.</v></stanza>"
        "<text-author>The Poet</text-author></poem>"
        "<cite><p>Quoted.</p></cite><subtitle>* * *</subtitle>"
        "<table><tr><th>Head</th></tr><tr><td>Cell</td></tr></table>"
        "<image l:href='#none'/><p>Last.</p></section>"
    )

    book = read_fb2(_write(tmp_path, fb2_document(body)))

    assert paragraphs_of(book) == [
        [
            "Some stressed and bold words[1].",
            "A Poem",
            "Line one,",
            "line two.",
            "The Poet",
            "Quoted.",
            "* * *",
            "Head",
            "Cell",
            "Last.",
        ]
    ]


# --- Notes ---------------------------------------------------------------------------------

# Two chapters whose text refers to two notes, as FB2 files do it.
_NOTED_CHAPTERS = (
    "<section><title><p>Down the Rabbit-Hole</p></title><p>Alice was beginning to get very "
    'tired<a l:href="#n1" type="note">[1]</a> of sitting by her sister on the bank.</p></section>'
    "<section><title><p>The Pool of Tears</p></title><p>Curiouser and curiouser!"
    '<a l:href="#n2" type="note">2</a> cried Alice.</p></section>'
)
_NOTE_1 = "Carroll wrote this for Alice Liddell."
_NOTE_2 = "She was so much surprised."


def _notes_body(name: str = "notes", *, extra: str = "") -> str:
    return (
        f'<body name="{name}"><title><p>Notes</p></title>'
        f'<section id="n1"><title><p>1</p></title><p>{_NOTE_1}</p></section>'
        f'<section id="n2"><title><p>2</p></title><p>{_NOTE_2}</p></section>{extra}</body>'
    )


@pytest.mark.parametrize("body_name", ["notes", "comments", "Notes"])
def test_note_references_are_markers_and_the_notes_are_footnotes(
    tmp_path: Path, body_name: str
) -> None:
    path = _write(tmp_path, fb2_document(_NOTED_CHAPTERS, extra=_notes_body(body_name)))

    book = read_fb2(path)

    # Each note follows the text of the chapter that refers to it, tagged as a footnote, and
    # the notes body is never a chapter of its own.
    assert [(chapter.title, chapter.blocks) for chapter in book.raw] == [
        (
            "Down the Rabbit-Hole",
            (
                Block(
                    (
                        f"Alice was beginning to get very tired{MARKER_START}[1]{MARKER_END} of "
                        "sitting by her sister on the bank.",
                    )
                ),
                Block((f"{MARKER_START}1{MARKER_END} {_NOTE_1}",), Role.FOOTNOTE),
            ),
        ),
        (
            "The Pool of Tears",
            (
                Block((f"Curiouser and curiouser!{MARKER_START}2{MARKER_END} cried Alice.",)),
                Block((f"{MARKER_START}2{MARKER_END} {_NOTE_2}",), Role.FOOTNOTE),
            ),
        ),
    ]
    assert titles_of(book) == ["Down the Rabbit-Hole", "The Pool of Tears"]
    dropped = clean(book)
    assert paragraphs_of(dropped.book) == [
        ["Alice was beginning to get very tired of sitting by her sister on the bank."],
        ["Curiouser and curiouser! cried Alice."],
    ]
    assert [(r.rule, r.text) for r in dropped.removed] == [
        ("footnote-markers", "[1]"),
        ("footnotes", _NOTE_1),
        ("footnote-markers", "2"),
        ("footnotes", _NOTE_2),
    ]
    at_end = clean(book, CleanupOptions(footnotes="end")).book
    assert paragraphs_of(at_end) == [
        ["Alice was beginning to get very tired of sitting by her sister on the bank.", _NOTE_1],
        ["Curiouser and curiouser! cried Alice.", _NOTE_2],
    ]


def test_the_chapters_as_found_keep_every_reference_and_note(tmp_path: Path) -> None:
    book = read_fb2(_write(tmp_path, fb2_document(_NOTED_CHAPTERS, extra=_notes_body())))

    assert paragraphs_of(book) == [
        [
            "Alice was beginning to get very tired[1] of sitting by her sister on the bank.",
            f"1 {_NOTE_1}",
        ],
        ["Curiouser and curiouser!2 cried Alice.", f"2 {_NOTE_2}"],
    ]


def test_a_note_referred_to_twice_is_read_once_after_its_first_chapter(tmp_path: Path) -> None:
    body = _NOTED_CHAPTERS.replace('href="#n2"', 'href="#n1"')

    book = clean(
        read_fb2(_write(tmp_path, fb2_document(body, extra=_notes_body()))),
        CleanupOptions(footnotes="end"),
    ).book

    assert paragraphs_of(book) == [
        ["Alice was beginning to get very tired of sitting by her sister on the bank.", _NOTE_1],
        ["Curiouser and curiouser! cried Alice.", _NOTE_2],  # n2: nothing refers to it
    ]


def test_notes_nothing_refers_to_and_loose_text_go_after_the_last_chapter(
    tmp_path: Path,
) -> None:
    extra = _notes_body(
        extra=(
            "<section><title><p>Part Two</p></title>"
            '<section id="n3"><p>An unreferenced note.</p></section></section>'
            "<p>A stray paragraph in the notes.</p>"
        )
    )
    body = fb2_sections(CHAPTERS)

    book = read_fb2(_write(tmp_path, fb2_document(body, extra=extra)))

    assert [block.role for block in book.raw[0].blocks] == [Role.BODY, Role.BODY]
    notes = [b.lines[0] for b in book.raw[-1].blocks if b.role is Role.FOOTNOTE]
    assert notes == [
        f"{MARKER_START}1{MARKER_END} {_NOTE_1}",
        f"{MARKER_START}2{MARKER_END} {_NOTE_2}",
        f"{MARKER_START}{MARKER_END} An unreferenced note.",
        # The body's title heads this paragraph too, so it's read with it.
        f"{MARKER_START}{MARKER_END} Notes",
        f"{MARKER_START}{MARKER_END} A stray paragraph in the notes.",
    ]
    assert "Part Two" not in str(book)  # a heading over nothing but notes isn't note text
    assert paragraphs_of(clean(book).book) == [[ALICE_1, ALICE_2], [ALICE_3, ISHMAEL]]


# A commentary body with text that isn't a note, under headings, and a group of notes.
_COMMENTARY = (
    '<body name="comments"><title><p>Commentary</p></title>'
    "<section><title><p>A Word on the Text</p></title>"
    "<p>This edition follows the first printing.</p><p>Its spelling is kept.</p></section>"
    '<section><title><p>Notes to Part One</p></title><section id="n1"><title><p>1</p></title>'
    f"<p>{_NOTE_1}</p></section></section>"
    "<section><title><p>On the Map</p></title><p>The map is not reproduced.</p></section></body>"
)
_COMMENTARY_TEXT = [
    "Commentary",
    "A Word on the Text",
    "This edition follows the first printing.",
    "Its spelling is kept.",
    "On the Map",
    "The map is not reproduced.",
]


def test_a_heading_over_notes_body_text_that_is_not_a_note_is_read_with_it(
    tmp_path: Path,
) -> None:
    """A titled section without an id in a notes body may hold text, not notes: its title (and
    the body's, which heads it too) is read with that text, never dropped. A heading over
    nothing but notes ("Notes to Part One") isn't read."""
    body = (
        '<section><title><p>Chapter 1</p></title><p>One.<a l:href="#n1" type="note">1</a></p>'
        "</section><section><title><p>Chapter 2</p></title><p>Two.</p></section>"
    )
    book = read_fb2(_write(tmp_path, fb2_document(body, extra=_COMMENTARY)))

    assert [block.lines for block in book.raw[-1].blocks[1:]] == [
        (f"{MARKER_START}{MARKER_END} {text}",) for text in _COMMENTARY_TEXT
    ]
    assert "Notes to Part One" not in str(book)
    for read in ("end", "keep"):
        spoken = clean(book, CleanupOptions(footnotes=read)).book
        assert paragraphs_of(spoken) == [["One.", _NOTE_1], ["Two.", *_COMMENTARY_TEXT]]
    dropped = clean(book)
    assert paragraphs_of(dropped.book) == [["One."], ["Two."]]
    assert [r.text for r in dropped.removed if r.rule == "footnotes"] == [
        _NOTE_1,
        *_COMMENTARY_TEXT,
    ]


@pytest.mark.parametrize("linked", [False, True])
def test_notes_grouped_in_a_section_with_an_id_are_each_a_note(
    tmp_path: Path, linked: bool
) -> None:
    """A section that holds notes groups them, even with an id of its own, and even when the
    text links to it, if it has no text of its own: each note follows the chapter that refers
    to it, and their labels and the group's title aren't read."""
    extra = (
        '<body name="notes"><section id="part1"><title><p>Notes to Part One</p></title>'
        f'<section id="c1"><title><p>1</p></title><p>{_NOTE_1}</p></section>'
        f'<section id="c2"><title><p>2</p></title><p>{_NOTE_2}</p></section></section></body>'
    )
    see = '<a l:href="#part1">See the notes.</a> ' if linked else ""
    body = (
        f'<section><title><p>Chapter 1</p></title><p>{see}One.<a l:href="#c1" type="note">1</a>'
        '</p></section><section><title><p>Chapter 2</p></title><p>Two.<a l:href="#c2" '
        'type="note">2</a></p></section><section><title><p>Chapter 3</p></title>'
        "<p>Three.</p></section>"
    )
    one = "See the notes. One." if linked else "One."

    book = read_fb2(_write(tmp_path, fb2_document(body, extra=extra)))

    assert [block.lines for block in book.raw[0].blocks[1:]] == [
        (f"{MARKER_START}1{MARKER_END} {_NOTE_1}",)
    ]
    at_end = clean(book, CleanupOptions(footnotes="end")).book
    assert paragraphs_of(at_end) == [[one, _NOTE_1], ["Two.", _NOTE_2], ["Three."]]
    assert "Notes to Part One" not in str(book)


def test_a_linked_note_with_text_of_its_own_keeps_the_notes_nested_in_it(tmp_path: Path) -> None:
    """A long note with sub-notes (a section with an id, text of its own and sections with ids
    in it) is one note when the text links to it: all of it follows the chapter that links to
    it, its label and its sub-note's label aren't read, and a link to the sub-note is a
    reference to it."""
    extra = (
        '<body name="notes"><title><p>Notes</p></title>'
        '<section id="g"><title><p>5</p></title><p>Long note main text.</p>'
        '<section id="g1"><title><p>5a</p></title><p>Sub note text.</p></section>'
        "<p>After sub text.</p></section></body>"
    )
    body = (
        '<section><title><p>Chapter 1</p></title><p>One.<a l:href="#g" type="note">[5]</a></p>'
        '</section><section><title><p>Chapter 2</p></title><p>Two.<a l:href="#g1">5a</a></p>'
        "</section><section><title><p>Chapter 3</p></title><p>Three.</p></section>"
    )
    note = ["Long note main text.", "Sub note text.", "After sub text."]

    book = read_fb2(_write(tmp_path, fb2_document(body, extra=extra)))

    for read in ("end", "keep"):
        spoken = clean(book, CleanupOptions(footnotes=read)).book
        assert paragraphs_of(spoken) == [["One.", *note], ["Two."], ["Three."]]
    dropped = clean(book)
    assert paragraphs_of(dropped.book) == [["One."], ["Two."], ["Three."]]
    assert [(r.rule, r.text, r.chapter) for r in dropped.removed] == [
        ("footnote-markers", "[5]", 0),
        ("footnotes", note[0], 0),
        ("footnotes", f"5a {note[1]}", 0),  # the sub-note with its label, as printed
        ("footnotes", note[2], 0),
        ("footnote-markers", "5a", 1),
    ]
    at_end = clean(book, CleanupOptions(footnotes="end")).removed
    assert ("footnote-markers", "5a", 0) in [(r.rule, r.text, r.chapter) for r in at_end]
    assert "Notes" not in [text for chapter in book.chapters for text in chapter.paragraphs]


def test_a_part_of_a_note_without_an_id_keeps_its_title(tmp_path: Path) -> None:
    """Only a sub-note's label is left out of a note: the title of a part of it that isn't a
    note of its own ("II", "Sources") is read with it."""
    extra = (
        '<body name="notes"><section id="n1"><title><p>1</p></title><p>First part.</p>'
        "<section><title><p>II</p></title><p>Second part.</p></section>"
        "<section><title><p>Sources</p></title><p>Third part.</p></section></section></body>"
    )
    body = '<section><title><p>T</p></title><p>Text.<a l:href="#n1" type="note">1</a></p></section>'

    book = read_fb2(_write(tmp_path, fb2_document(body, extra=extra)))

    spoken = clean(book, CleanupOptions(footnotes="end")).book
    assert paragraphs_of(spoken) == [
        ["Text.", "First part.", "II", "Second part.", "Sources", "Third part."]
    ]


def test_a_note_keeps_its_paragraphs_and_its_leading_numbers(tmp_path: Path) -> None:
    extra = (
        '<body name="notes"><section id="n1"><title><p>1</p></title>'
        "<p>1865 was the year it came out.</p><p>12 copies were printed first.</p></section>"
        '<section id="n2"><p>2. A note without a title.</p></section>'
        '<section id="n3"><title><p>1866 brought a second printing.</p></title></section></body>'
    )
    body = (
        '<section><title><p>T</p></title><p>One<a l:href="#n1" type="note">1</a>, two'
        '<a l:href="#n2" type="note">2</a> and three<a l:href="#n3" type="note">3</a>.</p>'
        "</section>"
    )

    book = clean(
        read_fb2(_write(tmp_path, fb2_document(body, extra=extra))),
        CleanupOptions(footnotes="end"),
    ).book

    assert paragraphs_of(book) == [
        [
            "One, two and three.",
            "1865 was the year it came out.",
            "12 copies were printed first.",
            "2. A note without a title.",
            "1866 brought a second printing.",  # all of this note is its title
        ]
    ]


# A glossary-style note, titled in words rather than with a label.
_TITLED_NOTE = (
    '<body name="comments"><section id="c1"><title><p>On the Voyage to Lisbon</p></title>'
    "<p>Fielding sailed in 1754.</p></section>"
    '<section id="c2"><title><p>[2]</p></title><p>He died at Lisbon.</p></section></body>'
)
_TITLED_NOTE_TEXT = (
    '<section><title><p>T</p></title><p>He sailed.<a l:href="#c1" type="note">{1}</a> '
    'Then rest.<a l:href="#c2" type="note">[2]</a></p></section>'
)


def test_a_note_titled_in_words_keeps_its_title_as_its_first_paragraph(tmp_path: Path) -> None:
    """Only a title that's a label ("1", "[2]", "*") is the note's label, left out with it;
    a title in words is the note's first paragraph, read at chapter end or logged."""
    book = read_fb2(_write(tmp_path, fb2_document(_TITLED_NOTE_TEXT, extra=_TITLED_NOTE)))

    assert [block.lines for block in book.raw[0].blocks[1:]] == [
        (f"{MARKER_START}{MARKER_END} On the Voyage to Lisbon",),
        (f"{MARKER_START}{MARKER_END} Fielding sailed in 1754.",),
        (f"{MARKER_START}[2]{MARKER_END} He died at Lisbon.",),
    ]
    note = ["On the Voyage to Lisbon", "Fielding sailed in 1754.", "He died at Lisbon."]
    at_end = clean(book, CleanupOptions(footnotes="end"))
    assert paragraphs_of(at_end.book) == [["He sailed. Then rest.", *note]]
    kept = clean(book, CleanupOptions(footnotes="keep"))
    assert paragraphs_of(kept.book) == [["He sailed. Then rest.", *note]]
    dropped = clean(book)
    assert paragraphs_of(dropped.book) == [["He sailed. Then rest."]]
    assert [r.text for r in dropped.removed if r.rule == "footnotes"] == note
    # Only the labels come out as markers: never the title, and never an empty marker.
    for result in (at_end, kept, dropped):
        markers = [r.text for r in result.removed if r.rule == "footnote-markers"]
        assert markers == (["{1}", "[2]", "[2]"] if result is kept else ["{1}", "[2]"])


def test_a_link_to_a_note_without_its_type_is_a_reference_if_its_text_is_a_label(
    tmp_path: Path,
) -> None:
    body = (
        '<section><title><p>T</p></title><p>Alice<a l:href="#n1">*</a> saw '
        '<a l:href="#n2">the White Rabbit, as the note says</a>.</p></section>'
    )

    book = read_fb2(_write(tmp_path, fb2_document(body, extra=_notes_body())))

    assert book.raw[0].blocks[0].lines == (
        f"Alice{MARKER_START}*{MARKER_END} saw the White Rabbit, as the note says.",
    )
    assert paragraphs_of(clean(book).book) == [["Alice saw the White Rabbit, as the note says."]]


@pytest.mark.parametrize(
    "label",
    ["1", "[12]", "(3)", "{4}", "*", "**", "*)", "\u2020", "\u00b9", "3a", "[xii]", "a)", "[a]"],
)
@pytest.mark.parametrize("typed", [True, False])
def test_a_label_that_links_to_a_note_is_a_reference(
    tmp_path: Path, label: str, typed: bool
) -> None:
    kind = ' type="note"' if typed else ""
    body = (
        f'<section><title><p>T</p></title><p>Alice<a l:href="#n1"{kind}>{label}</a> was '
        "tired.</p></section>"
    )

    book = read_fb2(_write(tmp_path, fb2_document(body, extra=_notes_body())))

    assert book.raw[0].blocks[0].lines == (f"Alice{MARKER_START}{label}{MARKER_END} was tired.",)
    assert paragraphs_of(clean(book).book) == [["Alice was tired."]]


@pytest.mark.parametrize("label", ["1865", "a", "I", "I.", "iv", "xii"])
@pytest.mark.parametrize("typed", [True, False])
@pytest.mark.parametrize("note", ["same label", "no label", "other label", "missing"])
def test_a_bare_year_or_letter_is_a_reference_only_if_its_note_says_so(
    tmp_path: Path, label: str, typed: bool, note: str
) -> None:
    """Text that could be a year or a word in the sentence ("1865", "a", "I") is a reference
    only if the note it links to has that label, or has none and the link says it's a note
    (``type="note"``). If the note's label is another one ("15"), or there's no such note, the
    text is read, never cut from its sentence."""
    kind = ' type="note"' if typed else ""
    target = "n9" if note == "missing" else "n1"
    title = {"same label": label, "other label": "15"}.get(note)
    heading = f"<title><p>{title}</p></title>" if title else ""
    extra = f'<body name="notes"><section id="n1">{heading}<p>{_NOTE_1}</p></section></body>'
    body = (
        f'<section><title><p>T</p></title><p>A year <a l:href="#{target}"{kind}>{label}</a> '
        "passed.</p></section>"
    )

    book = read_fb2(_write(tmp_path, fb2_document(body, extra=extra)))

    result = clean(book)
    if note == "same label" or (note == "no label" and typed):
        assert book.raw[0].blocks[0].lines == (f"A year {MARKER_START}{label}{MARKER_END} passed.",)
        assert paragraphs_of(result.book) == [["A year passed."]]
        assert ("footnote-markers", label) in [(r.rule, r.text) for r in result.removed]
    else:
        assert book.raw[0].blocks[0].lines == (f"A year {label} passed.",)
        assert paragraphs_of(result.book) == [[f"A year {label} passed."]]
        assert "footnote-markers" not in {removal.rule for removal in result.removed}
    # Either way, the note goes after the chapter, without its label.
    at_end = clean(book, CleanupOptions(footnotes="end")).book
    assert paragraphs_of(at_end)[0][1:] == [_NOTE_1]


@pytest.mark.parametrize(
    ("link", "words"),
    [
        ('<a l:href="#n1">Paris</a>', "Paris"),  # a glossary-style link, without the type
        ('<a l:href="#n1">mix</a>', "mix"),  # made of roman numeral letters, but a word
        ('<a l:href="#n1" type="note">the remarks on the voyage</a>', "the remarks on the voyage"),
        ('<a l:href="#n1" type="note"><emphasis>Note</emphasis> one</a>', "Note one"),
    ],
)
def test_words_that_link_to_a_note_are_read_as_part_of_their_sentence(
    tmp_path: Path, link: str, words: str
) -> None:
    body = (
        f"<section><title><p>Chapter One</p></title><p>They went to {link} in May.</p></section>"
        "<section><title><p>Chapter Two</p></title><p>They came home.</p></section>"
    )

    book = read_fb2(_write(tmp_path, fb2_document(body, extra=_notes_body())))

    sentence = f"They went to {words} in May."
    assert book.raw[0].blocks[0].lines == (sentence,)
    assert paragraphs_of(clean(book).book) == [[sentence], ["They came home."]]
    # The note still goes after the chapter that links to it, not after the last one.
    assert paragraphs_of(clean(book, CleanupOptions(footnotes="end")).book) == [
        [sentence, _NOTE_1],
        ["They came home.", _NOTE_2],
    ]


# A note that cites a source by page, as scholarly notes do: a line that ends in a number, as
# a contents or index line does.
_CITATIONS = (
    "Boswell, Life of Johnson, vol. ii, p. 41",
    "Gibbon, Decline and Fall, ch. 15, p. 212",
    "First printed in the Gentleman's Magazine, 1791, p. 88",
)


def test_notes_that_cite_pages_dont_make_a_chapter_front_or_back_matter(tmp_path: Path) -> None:
    """A preface and an afterword with three cited notes each are read, not skipped as a
    contents page or an index (or, with their notes read, as a copyright page)."""
    sizes = {"Preface": 300, "Chapter 1": 400, "Chapter 2": 400, "Chapter 3": 400}
    sizes["Afterword"] = 200
    noted = {"Preface": "p", "Afterword": "a"}
    text = {
        title: f"The {title.lower()} goes on about the long road north and its people. "
        * (words // 13)
        for title, words in sizes.items()
    }
    refs = "".join(
        f'As the source says<a l:href="#{{}}{i}" type="note">{i}</a>. ' for i in (1, 2, 3)
    )
    body = "".join(
        f"<section><title><p>{title}</p></title><p>{text[title]}</p>"
        + (f"<p>{refs.replace('{}', noted[title])}</p>" if title in noted else "")
        + "</section>"
        for title in sizes
    )
    notes = "".join(
        f'<section id="{prefix}{i}"><title><p>{i}</p></title><p>{citation}</p></section>'
        for prefix in "pa"
        for i, citation in enumerate(_CITATIONS, start=1)
    )
    book = read_fb2(
        _write(tmp_path, fb2_document(body, extra=f'<body name="notes">{notes}</body>'))
    )
    said = "As the source says. As the source says. As the source says."
    expected = {
        title: [text[title].strip()] + ([said] if title in noted else []) for title in sizes
    }

    dropped = clean(book)
    at_end = clean(book, CleanupOptions(footnotes="end"))

    for result in (dropped, at_end):
        assert titles_of(result.book) == list(sizes)
        assert result.matter == (None,) * 5
        assert result.kept == [0, 1, 2, 3, 4]
    assert paragraphs_of(dropped.book) == list(expected.values())
    assert paragraphs_of(at_end.book) == [
        expected[title] + (list(_CITATIONS) if title in noted else []) for title in sizes
    ]


def test_a_reference_in_a_title_is_a_marker_too(tmp_path: Path) -> None:
    body = (
        '<section><title><p>Chapter One<a l:href="#n1" type="note">1</a></p></title>'
        "<p>Text.</p></section>"
    )

    book = read_fb2(_write(tmp_path, fb2_document(body, extra=_notes_body())))

    assert book.raw[0].title == f"Chapter One{MARKER_START}1{MARKER_END}"
    cleaned = clean(book, CleanupOptions(footnotes="end")).book
    assert titles_of(cleaned) == ["Chapter One"]
    assert paragraphs_of(cleaned) == [["Text.", _NOTE_1, _NOTE_2]]


def test_a_title_with_a_note_over_no_text_is_still_read(tmp_path: Path) -> None:
    """A part's title with a note on it heads a chapter with no text of its own, so the note
    is all that follows it. That isn't a section of notes: the title is read whatever the
    footnote switch says."""
    body = (
        '<section><title><p>Part One<a l:href="#n1" type="note">1</a></p></title>'
        "<section><title><p>Chapter 1</p></title><p>One.</p></section></section>"
        '<section><title><p>Chapter 2</p></title><p>Two.<a l:href="#n2" type="note">2</a></p>'
        "</section>"
    )

    book = read_fb2(_write(tmp_path, fb2_document(body, extra=_notes_body())))

    dropped = clean(book)
    assert titles_of(dropped.book) == ["Part One", "Chapter 1", "Chapter 2"]
    assert paragraphs_of(dropped.book) == [[], ["One."], ["Two."]]
    assert [(r.rule, r.text) for r in dropped.removed] == [
        ("footnotes", _NOTE_1),  # not the title, "Part One"
        ("footnote-markers", "2"),
        ("footnotes", _NOTE_2),
    ]
    at_end = clean(book, CleanupOptions(footnotes="end")).book
    assert titles_of(at_end) == ["Part One", "Chapter 1", "Chapter 2"]
    assert paragraphs_of(at_end) == [[_NOTE_1], ["One."], ["Two.", _NOTE_2]]


def test_notes_nothing_refers_to_go_before_a_closing_title_with_no_text(tmp_path: Path) -> None:
    """Notes nothing links to go after the text of the last chapter that has text, so a
    closing title ("The End") stays a chapter of its own and is read with each switch."""
    body = fb2_sections(CHAPTERS) + "<section><title><p>The End</p></title></section>"

    book = read_fb2(_write(tmp_path, fb2_document(body, extra=_notes_body())))

    for read in ("drop", "end", "keep"):
        spoken = clean(book, CleanupOptions(footnotes=read)).book
        notes = [_NOTE_1, _NOTE_2] if read != "drop" else []
        assert titles_of(spoken) == [*titles_of(book)[:2], "The End"]
        assert paragraphs_of(spoken) == [[ALICE_1, ALICE_2], [ALICE_3, ISHMAEL, *notes], []]
    dropped = clean(book).removed
    assert [(r.rule, r.text, r.chapter) for r in dropped] == [
        ("footnotes", _NOTE_1, 1),
        ("footnotes", _NOTE_2, 1),
    ]


def test_no_text_of_the_book_or_its_notes_is_lost(tmp_path: Path) -> None:
    """Every sentence of the text is spoken; every note is read at chapter end, or logged."""
    body = fb2_sections(CHAPTERS).replace("</p>", '<a l:href="#n1" type="note">[1]</a></p>', 1)
    path = _write(tmp_path, fb2_document(body, extra=_notes_body("comments")))
    book = read_fb2(path)
    source = set(sentences_of(expected_source_text()))
    notes = set(sentences_of([_NOTE_1, _NOTE_2]))

    dropped = clean(book)
    at_end = clean(book, CleanupOptions(footnotes="end"))

    assert not source - spoken_sentences(dropped.book)
    assert not (source | notes) - spoken_sentences(at_end.book)
    logged = [r.text for r in dropped.removed if r.rule == "footnotes"]
    assert not notes - set(sentences_of(logged))
    assert spoken_sentences(dropped.book).isdisjoint(notes)


def test_metadata_comes_from_title_info(tmp_path: Path) -> None:
    data = fb2_document(
        fb2_sections(CHAPTERS[:1]),
        title="Alice",
        authors=(("Lewis", "Carroll"), ("Sir John", "Tenniel")),
        lang="en",
    )

    book = read_fb2(_write(tmp_path, data))

    assert book.title == "Alice"
    assert book.authors == ("Lewis Carroll", "Sir John Tenniel")
    assert book.language == "en"


def test_the_cover_is_the_coverpage_binary(tmp_path: Path) -> None:
    cover = png(20, 30)
    book = read_fb2(_write(tmp_path, fb2_document(fb2_sections(CHAPTERS[:1]), cover=cover)))

    assert book.cover is not None
    assert (book.cover.media_type, book.cover.data) == ("image/png", cover)
    assert (
        read_fb2(_write(tmp_path, fb2_document(fb2_sections(CHAPTERS[:1])), "b.fb2")).cover is None
    )


def test_a_cover_that_is_not_an_image_is_ignored(tmp_path: Path) -> None:
    data = fb2_document(fb2_sections(CHAPTERS[:1]), cover=b"not an image")

    assert read_fb2(_write(tmp_path, data)).cover is None


def test_a_legacy_encoding_declared_in_the_file_is_honoured(tmp_path: Path) -> None:
    line = "Я помню чудное мгновенье."
    body = fb2_sections([("Стихи", [line])])

    book = read_fb2(_write(tmp_path, fb2_document(body, encoding="windows-1251")))

    assert paragraphs_of(book) == [[line]]
    assert titles_of(book) == ["Стихи"]


@pytest.mark.parametrize(
    "declaration",
    [
        pytest.param('<?xml version="1.0" encoding="iso-8859-1"?>', id="latin-1-label"),
        pytest.param('<?xml version="1.0"?>', id="no-label"),
    ],
)
def test_windows_1252_text_is_read_whatever_the_label(tmp_path: Path, declaration: str) -> None:
    # A Latin-1 label made the quotes control characters and the ellipsis (0x85) a line break;
    # with no label the file was refused as not UTF-8.
    data = fb2_document(fb2_sections([("Chapter I", [ALICE_3, "It’s a café…"])]), encoding="cp1252")
    data = data.replace(b'<?xml version="1.0" encoding="cp1252"?>', declaration.encode())

    book = read_fb2(_write(tmp_path, data))

    assert paragraphs_of(book) == [[ALICE_3, "It’s a café…"]]


def test_a_nul_is_removed_instead_of_refusing_the_book(tmp_path: Path) -> None:
    body = fb2_sections([("Chapter I", ["The lazy dog\x00 and then it runs.", ALICE_1])])

    book = read_fb2(_write(tmp_path, fb2_document(body)))

    assert paragraphs_of(book) == [["The lazy dog and then it runs.", ALICE_1]]


def test_every_sentence_of_the_source_is_in_the_book(tmp_path: Path) -> None:
    book = read_fb2(_write(tmp_path, fb2_document(fb2_sections(CHAPTERS))))

    assert not set(sentences_of(expected_source_text())) - spoken_sentences(book)


def test_text_outside_a_known_element_is_not_lost(tmp_path: Path) -> None:
    body = (
        "<section><title><p>T</p></title>Stray words.<unknown>Inside unknown.</unknown></section>"
    )

    book = read_fb2(_write(tmp_path, fb2_document(body)))

    assert paragraphs_of(book) == [["Stray words.", "Inside unknown."]]


# --- HTML entities -------------------------------------------------------------------------


def _fb2_with(body: str, *, doctype: str = "") -> bytes:
    """An FB2 file around ``body``, written as is (entities and all), after ``doctype``."""
    return (
        f'<?xml version="1.0" encoding="utf-8"?>{doctype}<FictionBook {FB2_NAMESPACES}>'
        "<description><title-info><book-title>Alice</book-title><lang>en</lang></title-info>"
        f"</description><body>{body}</body></FictionBook>"
    ).encode()


def test_html_entities_are_read_as_their_characters(tmp_path: Path) -> None:
    # Converters write HTML's entities into FB2 files, though XML doesn't define them, and the
    # whole book was refused ("Entity 'nbsp' not defined").
    body = (
        "<section><title><p>Chapter{nbsp}I</p></title>"
        "<p>“Curiouser and curiouser!” cried{nbsp}Alice. It’s caf{eacute} time{hellip}</p>"
        "<p>Down{mdash}down{mdash}down. {frac12} a mile{rsquo}s fall.</p></section>"
    )
    entities = {name: f"&{name};" for name in ("nbsp", "eacute", "hellip", "mdash", "frac12")}
    characters = {"nbsp": "\u00a0", "eacute": "é", "hellip": "…", "mdash": "—", "frac12": "½"}
    with_entities = _fb2_with(body.format(**entities, rsquo="&rsquo;"))
    with_characters = _fb2_with(body.format(**characters, rsquo="’"))

    tree = parse_fb2(with_entities, "book.fb2")
    book = read_fb2(_write(tmp_path, with_entities))

    # A no-break space where &nbsp; was, read as the reader reads one written out.
    assert "cried\u00a0Alice. It’s café time…" in "".join(tree.itertext())
    assert paragraphs_of(book) == paragraphs_of(
        read_fb2(_write(tmp_path, with_characters, "written-out.fb2"))
    )
    assert paragraphs_of(book) == [
        [
            "“Curiouser and curiouser!” cried Alice. It’s café time…",
            "Down—down—down. ½ a mile’s fall.",
        ]
    ]
    assert titles_of(book) == ["Chapter I"]


def test_an_html_entity_for_a_character_xml_reserves_is_read_as_text(tmp_path: Path) -> None:
    # HTML's &LT;, &AMP;, &GT; and &QUOT; aren't XML's (which are lowercase). Their characters
    # are markup in XML, so they're put in as XML's own entities: text, never tags.
    body = (
        "<section><title><p>T</p></title><p>If a &LT; b &AMP;&AMP; b &GT; c, say &QUOT;yes&QUOT;."
        '</p><p>See <a l:href="#&QUOT;n&QUOT;">the note</a> below.</p>'
        "<p>Links look like &lsqb;&lsqb;this&rsqb;&rsqb;> here.</p></section>"
    )

    book = read_fb2(_write(tmp_path, _fb2_with(body)))

    assert paragraphs_of(book) == [
        ['If a < b && b > c, say "yes".', "See the note below.", "Links look like [[this]]> here."]
    ]


def test_entities_where_xml_never_expands_them_are_left_alone(tmp_path: Path) -> None:
    body = (
        "<section><title><p>T</p></title><!-- a&nbsp;comment --><?note &nbsp;?>"
        "<p><![CDATA[Fish &amp; chips&nbsp;]]> and&nbsp;peas.</p></section>"
    )

    book = read_fb2(_write(tmp_path, _fb2_with(body)))

    assert paragraphs_of(book) == [["Fish &amp; chips&nbsp; and peas."]]


def test_an_entity_html_doesnt_know_still_refuses_the_book(tmp_path: Path) -> None:
    body = "<section><title><p>T</p></title><p>A&nbsp;&madeup; word.</p></section>"

    with pytest.raises(InvalidEbookError, match="isn't a well-formed FB2 file"):
        read_fb2(_write(tmp_path, _fb2_with(body)))


def test_html_entities_are_read_in_a_file_that_names_an_outside_dtd(tmp_path: Path) -> None:
    # The DTD is never loaded. HTML's entities are read as their characters, and any other
    # entity is still refused, so its text is never silently lost.
    doctype = '<!DOCTYPE FictionBook SYSTEM "http://example.com/fictionbook.dtd">'
    body = "<section><title><p>T</p></title><p>Down&mdash;down&nbsp;{last}.</p></section>"

    book = read_fb2(_write(tmp_path, _fb2_with(body.format(last="down"), doctype=doctype)))

    assert paragraphs_of(book) == [["Down—down down."]]
    with pytest.raises(InvalidEbookError, match="entit"):
        read_fb2(_write(tmp_path, _fb2_with(body.format(last="&madeup;"), doctype=doctype)))


def test_a_file_that_defines_entities_is_refused_even_with_html_names(tmp_path: Path) -> None:
    # Its own definition of &nbsp; would win in XML, so HTML's isn't put in its place.
    doctype = '<!DOCTYPE FictionBook [<!ENTITY nbsp "hidden words">]>'
    body = "<section><title><p>T</p></title><p>Alice&nbsp;ran.</p></section>"

    with pytest.raises(InvalidEbookError, match="entit"):
        read_fb2(_write(tmp_path, _fb2_with(body, doctype=doctype)))


@pytest.mark.parametrize(
    "subset",
    [
        '<!ENTITY other "hidden words">',  # its own definitions, even of other names
        '<!ENTITY % outside SYSTEM "file:///etc/passwd"> %outside;',  # an outside file's
    ],
)
def test_html_entities_are_left_alone_where_the_doctype_defines_entities(
    tmp_path: Path, subset: str
) -> None:
    doctype = f"<!DOCTYPE FictionBook [{subset}]>"
    body = "<section><title><p>T</p></title><p>Alice&nbsp;ran.</p></section>"

    with pytest.raises(InvalidEbookError, match=r"(?i)entit"):
        read_fb2(_write(tmp_path, _fb2_with(body, doctype=doctype)))


def test_html_entities_are_read_where_the_doctype_only_declares_elements(
    tmp_path: Path,
) -> None:
    # Declarations of elements and attributes define no entities, so HTML's are read as their
    # characters, as they are without a DOCTYPE.
    doctype = (
        "<!DOCTYPE FictionBook [<!-- &nbsp; --><!ELEMENT p ANY>"
        "<!ATTLIST p id CDATA #IMPLIED><?note &nbsp;?>]>"
    )
    body = "<section><title><p>T</p></title><p>Down&mdash;down&nbsp;down.</p></section>"

    book = read_fb2(_write(tmp_path, _fb2_with(body, doctype=doctype)))

    assert paragraphs_of(book) == [["Down—down down."]]


def test_a_doubled_byte_order_mark_doesnt_hide_the_doctype(tmp_path: Path) -> None:
    # Decoding takes off one byte-order mark and the parser skips another. The DOCTYPE after
    # them still defines &nbsp; as "hidden words", which a no-break space would silently lose.
    doctype = '<!DOCTYPE FictionBook [<!ENTITY nbsp "hidden words">]>'
    body = "<section><title><p>T</p></title><p>Alice&nbsp;ran.</p></section>"
    data = b"\xef\xbb\xbf" * 2 + _fb2_with(body, doctype=doctype)

    with pytest.raises(InvalidEbookError, match="entit"):
        read_fb2(_write(tmp_path, data))


def test_a_doctype_of_unclosed_comments_is_refused_quickly(tmp_path: Path) -> None:
    # The DOCTYPE is read as XML reads it, where "<!--" always starts a comment. Read as a
    # declaration up to its ">", each one looked for "-->" to the end of the file again: 50,000
    # of them took a minute.
    doctype = "<!DOCTYPE FictionBook [" + "<!--a>" * 50_000 + "]>"
    body = "<section><title><p>T</p></title><p>A&nbsp;B</p></section>"

    started = time.monotonic()
    with pytest.raises(InvalidEbookError):
        read_fb2(_write(tmp_path, _fb2_with(body, doctype=doctype)))

    assert time.monotonic() - started < 5


def test_a_file_of_unclosed_comments_is_refused_quickly(tmp_path: Path) -> None:
    # Entities aren't expanded in comments, so each one's end is looked for once, not again
    # from every "<!--" after it.
    body = "<section><p>A&nbsp;B</p>" + "<!--" * 1_000_000

    started = time.monotonic()
    with pytest.raises(InvalidEbookError, match="well-formed"):
        read_fb2(_write(tmp_path, _fb2_with(body)))

    assert time.monotonic() - started < 5


# --- Safety --------------------------------------------------------------------------------


def test_a_billion_laughs_file_is_refused_quickly(tmp_path: Path) -> None:
    entities = '<!ENTITY lol "lol">' + "".join(
        f'<!ENTITY lol{n} "{f"&lol{n - 1};" * 10 if n > 1 else "&lol;" * 10}">'
        for n in range(1, 10)
    )
    data = (
        f'<?xml version="1.0"?><!DOCTYPE FictionBook [{entities}]>'
        '<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0"><body><section>'
        "<title><p>Laughs</p></title><p>&lol9;</p></section></body></FictionBook>"
    ).encode()
    started = time.monotonic()

    with pytest.raises(InvalidEbookError, match=r"entit"):
        read_fb2(_write(tmp_path, data))

    assert time.monotonic() - started < 5


def test_an_external_entity_is_refused_and_nothing_is_read(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET")
    data = (
        f'<?xml version="1.0"?><!DOCTYPE FictionBook [<!ENTITY x SYSTEM "{secret.as_uri()}">]>'
        '<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0"><body><section>'
        "<p>&x;</p></section></body></FictionBook>"
    ).encode()

    with pytest.raises(InvalidEbookError, match="entit"):
        read_fb2(_write(tmp_path, data))


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"not xml at all", "well-formed"),
        (b"<FictionBook><body><section><p>unclosed", "well-formed"),
        (b"<html><body><p>Hello</p></body></html>", "isn't an FB2 book"),
        (b"", "well-formed"),
    ],
)
def test_files_that_are_not_fb2_are_refused(tmp_path: Path, data: bytes, message: str) -> None:
    with pytest.raises(InvalidEbookError, match=message):
        read_fb2(_write(tmp_path, data))


def test_a_book_with_no_text_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidEbookError, match="no readable text"):
        read_fb2(_write(tmp_path, fb2_document("<section><empty-line/></section>")))


def test_a_file_too_large_to_read_safely_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tomecast.readers import _markup

    monkeypatch.setattr(_markup, "MAX_FILE_BYTES", 1_000)
    path = _write(tmp_path, fb2_document(fb2_sections([("Big", ["word " * 1_000])])))

    with pytest.raises(InvalidEbookError, match="too large"):
        read_fb2(path)


def test_a_book_with_more_tags_than_is_safe_is_refused_before_it_is_parsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A 60 MB FB2 of "<p>a<emphasis>b</emphasis></p>" took 20 s and 1.7 GB to read, as two
    # million paragraphs. Its tags are now counted first, and such a book is refused quickly.
    data = fb2_document("<section>" + "<p>a<emphasis>b</emphasis></p>" * 500_001 + "</section>")
    assert data.count(b"<") > MAX_TAGS
    path = _write(tmp_path, data)

    def not_parsed(**_: object) -> NoReturn:
        raise AssertionError("the book was parsed")

    monkeypatch.setattr(fb2, "xml_parser", not_parsed)
    started = time.monotonic()
    tracemalloc.start()
    try:
        with pytest.raises(
            InvalidEbookError, match=r"^book\.fb2 has more text than Tomecast can read safely$"
        ):
            read_fb2(path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert time.monotonic() - started < 5
    assert peak < 6 * len(data)  # a few copies of the file; its paragraphs took 10 times


def test_a_book_within_the_tag_limit_is_read_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = fb2_document(fb2_sections(CHAPTERS))
    monkeypatch.setattr(_markup, "MAX_TAGS", data.count(b"<"))

    book = read_fb2(_write(tmp_path, data))

    assert not set(sentences_of(expected_source_text())) - spoken_sentences(book)
    monkeypatch.setattr(_markup, "MAX_TAGS", data.count(b"<") - 1)
    with pytest.raises(InvalidEbookError, match="more text than Tomecast can read safely"):
        read_fb2(_write(tmp_path, data))


def test_a_book_with_more_attributes_than_is_safe_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each attribute takes about 240 bytes once parsed, many times its own size, so a file
    # with millions of them in a few tags is refused too.
    body = fb2_sections(CHAPTERS).replace("<p>", '<p id="p" style="s">')
    data = fb2_document(body)
    monkeypatch.setattr(fb2, "MAX_ATTRIBUTES", data.count(b"="))

    book = read_fb2(_write(tmp_path, data))

    assert not set(sentences_of(expected_source_text())) - spoken_sentences(book)
    monkeypatch.setattr(fb2, "MAX_ATTRIBUTES", data.count(b"=") - 1)
    with pytest.raises(InvalidEbookError, match="more text than Tomecast can read safely"):
        read_fb2(_write(tmp_path, data))


def test_a_book_no_larger_than_the_file_limit_is_never_too_much_markup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An FB2 is one file, its pictures in it, so an EPUB's limits on the bytes of one markup
    # file and of a book's markup don't apply: the limit on the file's size does, whatever its
    # encoding. Its text is counted as it's parsed, in UTF-8, where a Windows-1252 curly quote
    # or ellipsis (one byte in the file) takes three.
    monkeypatch.setattr(_markup, "MAX_DOCUMENT_BYTES", 1_000)
    monkeypatch.setattr(_markup, "MAX_BOOK_MARKUP_BYTES", 1_000)
    monkeypatch.setattr(_markup, "MAX_FILE_BYTES", 20_000)
    paragraph = "“…”" * 300
    data = fb2_document(fb2_sections([("Quotes", [paragraph] * 20)]), encoding="cp1252")
    assert len(data) <= 20_000 < len(data.decode("cp1252").encode()) / 2.5

    book = read_fb2(_write(tmp_path, data))

    assert paragraphs_of(book) == [[paragraph] * 20]


def test_a_picture_larger_than_a_parser_text_limit_does_not_stop_the_book(
    tmp_path: Path,
) -> None:
    # libxml2 normally refuses a single text over 10 MB, and a picture is one base64 text.
    cover = png(2, 2) + bytes(9 * 1024 * 1024)
    data = fb2_document(fb2_sections(CHAPTERS), cover=cover)
    assert len(data) > 12_000_000

    book = read_fb2(_write(tmp_path, data))

    assert paragraphs_of(book) == [[ALICE_1, ALICE_2], [ALICE_3, ISHMAEL]]
    assert book.cover is not None
    assert book.cover.data == cover


def test_a_file_nested_too_deeply_is_refused(tmp_path: Path) -> None:
    deep = MAX_DEPTH + 10
    body = "<section>" * deep + "<p>Deep.</p>" + "</section>" * deep

    with pytest.raises(InvalidEbookError, match="nested more than 256 levels"):
        read_fb2(_write(tmp_path, fb2_document(body)))


def test_a_file_nested_deeply_but_within_the_limit_is_read(tmp_path: Path) -> None:
    deep = MAX_DEPTH - 10
    body = "<section>" * deep + "<p>Deep.</p>" + "</section>" * deep

    assert paragraphs_of(read_fb2(_write(tmp_path, fb2_document(body)))) == [["Deep."]]
