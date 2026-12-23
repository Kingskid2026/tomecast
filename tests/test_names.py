import re
from pathlib import Path

import pytest
from pdf_factory import SAMPLE_CHAPTERS, PageBuilder, build_pdf, plain, wrap

from tomecast import names
from tomecast.book import Book, Chapter
from tomecast.cleanup import CleanupOptions, clean
from tomecast.names import Name, common_words, find_book_names, find_names
from tomecast.readers.pdf import read_pdf
from tomecast.textprep import TextPrep
from tomecast.textprep_en import EXPANDED_ABBREVIATIONS

# A made-up story: the invented words are the "names" to find.
STORY = [
    "Galadriel whispered to Thorin. The boats drifted toward Lothlorien.",
    "“Namarie,” said Galadriel. Thorin nodded, and the table was quiet.",
    "Later, Thorin and Galadriel walked to Lothlorien. Then Galadriel's table was set.",
    "Tomorrow Thorin went home. Table manners mattered little to Bilbo.",
    "Bilbo saw Lothlorien once, and Bilbo wrote of it.",
    "A Hobbit met Mr. Pelennor.",
]


def test_the_common_word_list_holds_ordinary_words_and_no_names() -> None:
    words = common_words()
    assert {"the", "table", "water", "because", "nevertheless"} <= words
    assert not words & {"holmes", "darcy", "dracula", "london", "galadriel"}
    assert 10_000 < len(words) < 100_000
    assert all(word == word.lower() for word in words)


def test_finds_frequent_unusual_capitalised_words_most_frequent_first() -> None:
    found = find_names(STORY)
    assert found == [
        Name("Galadriel", 4),
        Name("Thorin", 4),
        Name("Bilbo", 3),
        Name("Lothlorien", 3),
    ]


def test_min_count_decides_how_often_a_word_must_appear() -> None:
    assert [n.word for n in find_names(STORY, min_count=4)] == ["Galadriel", "Thorin"]
    assert find_names(STORY, min_count=100) == []
    assert {n.word for n in find_names(STORY, min_count=1)} >= {"Hobbit", "Pelennor"}


def test_words_the_book_also_writes_in_lowercase_are_not_names() -> None:
    names = {n.word for n in find_names(STORY, min_count=1)}
    assert "Table" not in names  # "table" appears in lowercase too
    assert "Tomorrow" not in names  # an ordinary word


def test_a_word_that_only_starts_sentences_is_not_a_name() -> None:
    text = ["Zorp is here. Zorp went. Zorp came."]
    assert find_names(text, min_count=1) == []
    assert find_names(["Then Zorp is here. Zorp went. Zorp came."], min_count=1) == [
        Name("Zorp", 3)
    ]


def test_abbreviations_that_text_prep_says_in_full_are_not_names() -> None:
    # #68: `tomecast names` listed "Mr", though text prep reads "Mr." as "Mister".
    text = ["Then Mr. Zorp and Mrs. Zorp met Dr. Quell on St. Agnes Ave. in Sept. 1905."] * 3
    assert find_names(text, common=frozenset({"then", "and", "met", "on", "in"})) == [
        Name("Zorp", 6),
        Name("Agnes", 3),
        Name("Quell", 3),
    ]


@pytest.mark.parametrize(
    "context",
    [
        "We saw {}. Then Zorp went.",  # before a capital: a title
        "Then Zorp {}. Quell went.",  # after a capitalised word: a street or a suffix
        "Then Zorp saw {}. 12 times.",  # before a number: a month or a reference
        "Then Zorp saw {}.",  # at the end of a paragraph: only Mr, Mrs, Ms and Dr
        "Then Zorp saw {}. and went.",  # before a lowercase word
    ],
)
def test_an_abbreviation_counts_exactly_where_text_prep_leaves_it_as_written(
    context: str,
) -> None:
    # #68 review: text prep says most abbreviations in full only next to certain words, so
    # the finder asks it rather than skipping every "Col." and "Sept.".
    prep = TextPrep.for_language("en")
    ordinary = frozenset({"we", "saw", "then", "went", "times", "and"})
    counted = set()
    for abbreviation in sorted(a for a in EXPANDED_ABBREVIATIONS if len(a) > 1):
        written = abbreviation.capitalize()
        paragraph = context.format(written)
        left_as_written = re.search(rf"\b{written}\.", prep.body(paragraph)) is not None
        found = [name.word for name in find_names([paragraph] * 3, common=ordinary)]
        assert (written in found) == left_as_written, paragraph
        if left_as_written:
            counted.add(abbreviation)
    # Each context has some of both, so both ways are tested.
    assert {"mr", "mrs", "ms", "dr"}.isdisjoint(counted)
    assert counted


def test_the_abbreviations_text_prep_always_says_in_full_are_never_names() -> None:
    assert {"mr", "mrs", "ms", "dr", "st", "jr", "vol"} <= EXPANDED_ABBREVIATIONS
    text = ["We saw Mr. and Mrs. Zorp, then Ms. and Dr. at the end with Mr."] * 3
    assert find_names(
        text, common=frozenset({"we", "saw", "and", "then", "at", "the", "end", "with"})
    ) == [Name("Zorp", 3)]


def test_an_abbreviation_text_prep_leaves_as_written_still_counts() -> None:
    # #68 review: "Col." is "Colonel" only before a capital. At the end of a paragraph text
    # prep leaves it as written, so there a character called Col still counts.
    text = ["Then Col came.", "Then Col left.", "We met Col."]
    ordinary = frozenset({"then", "came", "left", "we", "met"})
    assert find_names(text, common=ordinary) == [Name("Col", 3)]
    # "said Jun." is a name; "Jun. 5" is a date.
    text = ["Yes, said Jun.", "No, said Jun.", "Then Jun left on Jun. 5."]
    ordinary = frozenset({"yes", "no", "said", "then", "left", "on"})
    assert find_names(text, common=ordinary) == [Name("Jun", 3)]


def test_only_the_abbreviation_left_as_written_counts_in_a_paragraph_with_both() -> None:
    # The first "Col." is "Colonel"; the last is left as written, so it counts.
    text = ["Col. Zorp met Col."] * 3
    ordinary = frozenset({"met"})
    assert find_names(text, common=ordinary) == [Name("Col", 3), Name("Zorp", 3)]


def test_a_name_spelled_like_an_abbreviation_is_still_found_without_a_full_stop() -> None:
    # "Gen." is "General" before a name, but Gen is a name too.
    text = ["Then Gen came. Then Gen left. Then Gen ate. Then Gen. Zorp spoke."]
    assert find_names(text, common=frozenset({"then", "came", "left", "ate", "spoke"})) == [
        Name("Gen", 3)
    ]


def test_skip_leaves_out_words_that_already_have_a_fix() -> None:
    found = find_names(STORY, skip=["galadriel", "THORIN"])
    assert [n.word for n in found] == ["Bilbo", "Lothlorien"]


def test_possessives_count_for_the_name() -> None:
    text = ["Then Zorp's hat. Then Zorp's coat. Then Zorp left."]
    assert find_names(text, min_count=3) == [Name("Zorp", 3)]


def test_all_caps_words_and_single_letters_are_ignored() -> None:
    text = ["Then NASA flew. Then NASA landed. Then NASA left. Then I A B went."] * 2
    assert find_names(text, min_count=1) == []


def test_a_custom_common_word_list_can_be_given() -> None:
    found = find_names(STORY, common=frozenset({"galadriel"}))
    assert "Galadriel" not in {n.word for n in found}


def test_accented_names_are_found_whole() -> None:
    text = ["Then Lothlórien rose. Then Lothlórien fell. Then Lothlórien slept."]
    assert find_names(text) == [Name("Lothlórien", 3)]


def test_find_book_names_reads_titles_and_paragraphs_of_every_chapter() -> None:
    book = Book(
        title="T",
        authors=(),
        language="en",
        chapters=(
            Chapter("Then Zorp", ("Then Zorp came.",)),
            Chapter("", ("Then Zorp left.",)),
        ),
    )
    assert find_book_names(book, min_count=3) == [Name("Zorp", 3)]
    assert find_book_names(book, min_count=3, skip=["zorp"]) == []


def test_find_book_names_lists_only_what_a_conversion_says(tmp_path: Path) -> None:
    """CLI-10: a PDF's running header ("Mortimer Blackwood" on every page) is removed by
    cleanup and never spoken, so it isn't listed. A name in the text still is."""
    pages = []
    for number, (heading, paragraphs) in enumerate(SAMPLE_CHAPTERS * 2, start=1):
        page = PageBuilder().header("Mortimer Blackwood")
        page.heading(heading)
        for paragraph in paragraphs:
            page.paragraph(wrap(plain(paragraph)))
        pages.append(page.footer(str(number)).page)
    book = read_pdf(build_pdf(tmp_path / "headers.pdf", pages))

    found = {name.word: name.count for name in find_book_names(book)}

    assert "Blackwood" not in found
    assert "Mortimer" not in found
    assert found["Dillingham"] >= 3


def test_find_book_names_uses_the_book_the_window_cleaned(monkeypatch: pytest.MonkeyPatch) -> None:
    """The window cleans the book with its own switches as it reads it (front and back matter
    flagged, not skipped) and passes that on: the book isn't cleaned again, and the matter it
    flagged still isn't listed."""
    book = Book(
        title="T",
        authors=(),
        language="en",
        chapters=(
            Chapter("Contents", ("Then Zorp. 1", "Then Zorp again. 5", "Then Zorp at last. 9")),
            Chapter("Chapter 1", ("Then Quillon came. Then Quillon left. Then Quillon slept.",)),
        ),
    )
    cleaned = clean(book, CleanupOptions(skip=frozenset()))
    assert cleaned.kept == [0, 1]  # the window keeps the contents row, unticked

    def clean_again(*args: object, **kwargs: object) -> None:
        raise AssertionError("the book was cleaned twice")

    monkeypatch.setattr(names, "clean", clean_again)

    assert find_book_names(book, cleaned=cleaned) == [Name("Quillon", 3)]


def test_contractions_are_not_names() -> None:
    text = ["I\u2019m here. I\u2019ll go. I\u2019ve gone. Then I\u2019d stay. Then I'm done."]
    assert find_names(text * 3, min_count=1) == []


def test_a_possessive_written_with_a_modifier_apostrophe_is_the_same_name() -> None:
    """Some ebooks use U+02BC as their apostrophe: the possessive is Siobhan, listed once."""
    paragraphs = [
        "Then Siobhan\u02bcs boat came in, and Siobhan waved.",
        "Later Siobhan sang. It was Siobhan\u02bcs song.",
    ]
    assert find_names(paragraphs, common=frozenset()) == [Name("Siobhan", 4)]


def test_a_name_is_shown_as_the_book_spells_it() -> None:
    paragraphs = ["Then the Qur\u02bean was read, and the Qur\u02bean was kept. The Qur'an too."]
    assert find_names(paragraphs, common=frozenset()) == [Name("Qur\u02bean", 3)]
    # A list's fix for it hides it, whichever apostrophe the list was typed with.
    assert find_names(paragraphs, common=frozenset(), skip={"qur'an"}) == []


def test_a_fix_hides_a_name_with_either_apostrophe() -> None:
    paragraphs = ["Then O\u2019Brien came, and O\u2019Brien sat. So O\u2019Brien spoke."]
    assert find_names(paragraphs, common=frozenset()) == [Name("O\u2019Brien", 3)]
    assert find_names(paragraphs, common=frozenset(), skip={"o'brien"}) == []
