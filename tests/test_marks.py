"""Apostrophe-like marks eSpeak reads out by name become plain apostrophes, and letters it
reads out by code become ones it reads (tomecast.marks).

Which marks and letters eSpeak NG 1.52 reads out by name or code was measured with its own
phoneme output, no audio (see the module's docstring, and tests/test_espeak_letters.py);
these tests check the mapping itself, without eSpeak.
"""

import pytest

from tomecast.marks import (
    _COMPATIBLE,
    _FOLDED,
    APOSTROPHE_LIKE,
    ZERO_WIDTH,
    folded,
    normalised,
    speakable,
)
from tomecast.pronunciations import Pronunciation, Pronunciations, respelling
from tomecast.textprep import TextPrep, _words


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Hawaiʼi", "Hawai'i"),  # modifier letter apostrophe
        ("donʼt", "don't"),  # some ebooks use it as the apostrophe itself
        ("Kʼicheʼ", "K'iche'"),  # ejectives
        ("Qurʾan", "Qur'an"),  # right half ring: hamza
        ("ʿAli", "'Ali"),  # left half ring: ayin
        ("Ilʹich", "Il'ich"),  # prime: the Russian soft sign
        ("obʺyom", "ob'yom"),  # double prime: the hard sign
        ("ʽo", "'o"),  # reversed comma
        ("naˮki", "na'ki"),  # double apostrophe
        ("Hawaiꞌi", "Hawai'i"),  # small saltillo
        ("ꞋA", "'A"),  # capital saltillo
    ],
)
def test_apostrophe_like_marks_become_apostrophes(written: str, spoken: str) -> None:
    assert speakable(written) == spoken


def test_every_listed_mark_is_mapped_one_for_one() -> None:
    text = "a" + "a".join(APOSTROPHE_LIKE) + "a"
    assert speakable(text) == "a" + "a".join("'" * len(APOSTROPHE_LIKE)) + "a"
    assert len(speakable(text)) == len(text)  # a mark for a mark: nothing is lost
    assert speakable("Ka\u02bc\u02bfa") == "Ka''a"  # a run of marks touching letters


@pytest.mark.parametrize(
    "text",
    [
        "\u02be",  # a transliteration table's row: the sign on its own...
        "\u02be \u02bf",
        "\u02be\u02bf",  # ...or a run of them
        "The sign \u02bc. Next one.",
        "Write \u02bf for ayin and \u02be for hamza.",
        "(\u02b9)",
        "5\u02b910\u02ba",  # digits aren't letters: primes for feet and inches stay
        "A B A\u02b9",  # a lone capital before it: a label ("A prime"), not a word
        "Part D\u02bc",
    ],
)
def test_marks_not_touching_a_word_are_left_as_they_are(text: str) -> None:
    """An apostrophe says nothing: a lone mark would turn into silence, or a scene break."""
    assert speakable(text) == text


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Siobhan\u02bcs", "Siobhan's"),  # at the edge of a word
        ("\u02bfAli", "'Ali"),
        ("I\u02bcm", "I'm"),  # a lone capital with a letter after it is a word
        ("cup o\u02bc tea", "cup o' tea"),  # a lone small letter: dialect, not a label
        ("goin\u02bc home", "goin' home"),
    ],
)
def test_marks_at_the_edge_of_a_word_become_apostrophes(written: str, spoken: str) -> None:
    assert speakable(written) == spoken


def test_no_text_with_something_to_say_is_left_with_nothing() -> None:
    """Every mark, alone or next to letters, digits, spaces and punctuation in every order:
    whatever had a letter or digit still has one, and the length never changes."""
    pieces = ["", " ", "a", "A", "5", ".", "(", *APOSTROPHE_LIKE]
    for mark in APOSTROPHE_LIKE:
        for before in pieces:
            for after in pieces:
                text = before + mark + after
                result = speakable(text)
                assert len(result) == len(text)
                assert any(c.isalnum() for c in result), repr(text)


@pytest.mark.parametrize(
    "text",
    [
        "Hawaiʻi",  # the okina reads as intended, so it stays
        "Hawai'i and Hawai‘i and Hawai’i",  # plain and curly apostrophes
        "Zoë, Ñuñoa, Bjørn, Łódź, Þór, Æðelstan, Nguyễn",
        "the angle θ is small",  # Greek in a book is read as Greek letter names, rightly
        "“Quoted,” she said — and left… ½ § 3",
        "ʃɪˈvɔːn",  # IPA in a book is not this module's business
        "",
    ],
)
def test_everything_else_is_left_as_it_is(text: str) -> None:
    assert speakable(text) == text


def test_respellings_are_made_speakable() -> None:
    assert respelling("ha-WAI-ʼee") == "ha-wai-'ee"
    fixes = Pronunciations((Pronunciation("Zorp", "ZAWRʹp"),))
    assert fixes.apply("Zorp ran.") == "Zawr'p ran."


@pytest.mark.parametrize("language", ["en", "fr", None])
def test_text_prep_makes_book_text_speakable_in_every_language(language: str | None) -> None:
    prepared = TextPrep.for_language(language).body("ʿAli read the Qurʾan in Kazanʹ.")
    assert prepared == "'Ali read the Qur'an in Kazan'."


def test_a_fix_still_matches_the_word_as_the_book_spells_it() -> None:
    fixes = Pronunciations((Pronunciation("Qurʾan", "kur-AHN"),))
    prepared = TextPrep.for_language("en", fixes).body("The Qurʾan and Ilʹich.")
    assert prepared == "The Kur-ahn and Il'ich."


# --- Letters eSpeak reads out by code (tomecast.marks.normalised and folded) -----------------


@pytest.mark.parametrize(
    ("written", "plain"),
    [
        ("cafe\u0301", "café"),  # NFD to NFC: eSpeak skips a combining accent
        ("Nguye\u0302\u0303n", "Nguyễn"),
        ("la\u200bzy", "lazy"),  # a zero-width space splits the word for eSpeak
        (
            "la\u200czy la\u200dzy la\u2060zy la\ufeffzy",
            "lazy lazy lazy lazy",
        ),
        ("la\u200b\u200dzy", "lazy"),  # a run of them
        ("ＡＢＣ", "ABC"),  # fullwidth letters
        ("Room １２", "Room 12"),  # fullwidth digits, which eSpeak says nothing for
        ("Ⅻ", "XII"),  # a Roman numeral sign
        ("Chapter Ⅳ and ⅳ", "Chapter IV and iv"),
        ("ⓐ and Ⓑ", "a and B"),  # circled letters
        ("\U0001d400\U0001d504\U0001d49c \U0001d7cf", "AAA 1"),  # mathematical letters, digits
        ("ℝ and ℓ", "R and l"),  # letterlike symbols in a font
        ("oﬃce", "office"),  # the ligature eSpeak reads out by code
        ("Congreſs", "Congress"),  # the long s
        ("ǅamonja", "Džamonja"),  # a one-letter digraph
        ("angle ϑ", "angle θ"),  # a Greek letter of maths
    ],
)
def test_letters_are_written_the_way_espeak_reads_them(written: str, plain: str) -> None:
    assert normalised(written) == plain


@pytest.mark.parametrize(
    "text",
    [
        "lazy\u200b dog",  # at the edge of a word eSpeak says nothing for it: it stays
        "\ufeffThe start",
        "and/\u200bor",  # a line-break hint after a slash
        "\U0001f468\u200d\U0001f469",  # emoji joined into one
        "他买了！你好，再见？",  # fullwidth punctuation
        "step ① then ②",  # numbers in circles are the English rules' job
        "5 µm",  # read "micro"
        "ℹ Note",  # read "information"
        "Zoë, Ñuñoa, Bjørn, Łódź, Þór, Nguyễn",
        "",
    ],
)
def test_everything_else_is_left_as_written(text: str) -> None:
    assert normalised(text) == text


def test_no_letter_or_digit_is_lost_when_letters_are_made_plain() -> None:
    """Each compatibility letter becomes one or more letters or digits, and a zero-width
    character goes only from inside a word, which then reads as one."""
    for code, plain in _COMPATIBLE.items():
        assert plain and all(c.isalnum() for c in plain), chr(code)
        assert normalised(f"a{chr(code)}b") == f"a{plain}b"
    for mark in ZERO_WIDTH:
        for before, after in [("", "a"), ("a", ""), ("a", " b"), (" ", "a"), ("a", "b")]:
            text = before + mark + after
            result = normalised(text)
            assert result.replace(mark, "") == text.replace(mark, "")
            inside = before[-1:].isalpha() and after[:1].isalpha()
            assert (mark in result) == (not inside)


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Kṛṣṇa", "Krsna"),  # IAST, read "K letter-1E5B letter-1E63 ..."
        ("Nguyễn", "Nguyen"),  # Vietnamese
        ("Muḥammad", "Muhammad"),  # Arabic transliterated
        ("Rāmāyaṇa", "Rāmāyana"),  # ā is a letter eSpeak knows
        ("Ṣūfī", "Sūfī"),
        ("Nǐ hǎo, Lǚ", "Ni hao, Lu"),  # pinyin's tone marks
        ("ǫ și ț", "o si t"),  # read by code on their own
        ("ἀρετή", "αρετή"),  # polytonic Greek
        ("ὁ ῥήτωρ", "ο ρήτωρ"),
        ("ẛ", "s"),  # a long s with a dot above: its base letter is a long s
    ],
)
def test_letters_english_reads_out_by_code_become_their_base_letters(
    written: str, spoken: str
) -> None:
    assert folded(written) == spoken


def test_letters_english_reads_well_keep_their_accents() -> None:
    text = "café über mañana garçon å ø Łódź Dvořák Erdős"
    assert folded(text) == text
    assert folded("Ǯǯ") == "Ǯǯ"  # their base letter ʒ is read by code too
    assert folded("ά ώ") == "ά ώ"  # tonos: read as Greek letters already


def test_no_word_is_lost_split_or_joined_by_the_fold() -> None:
    for code, base in _FOLDED.items():
        assert len(base) == 1 and base.isalpha(), chr(code)
        word = f"ka{chr(code)}ta"
        assert _words(folded(word)) == [f"ka{base}ta"]
    paragraph = (
        "Arjuna asked Kṛṣṇa, and Nguyễn met Muḥammad on the ṛṣi's path in Ḥijaz; ὁ λόγος said Nǐ."
    )
    before, after = _words(paragraph), _words(folded(paragraph))
    assert len(after) == len(before)
    assert after == [folded(word) for word in before]


def test_text_prep_reads_transliterations_in_english() -> None:
    prep = TextPrep.for_language("en")
    assert prep.body("Arjuna asked Kṛṣṇa, and Nguyễn met Muḥammad.") == (
        "Arjuna asked Krsna, and Nguyen met Muhammad."
    )
    assert prep.body("The cafe\u0301 was la\u200bzy, ＡＢＣ.") == "The café was lazy, ABC."
    assert prep.heading("Chapter Ⅻ") == prep.heading("Chapter XII") == "Chapter twelve"


def test_other_languages_get_their_letters_written_plainly_but_not_folded() -> None:
    prep = TextPrep.for_language("fr")
    assert prep.body("Le cafe\u0301 de Kṛṣṇa, Ａ.") == "Le café de Kṛṣṇa, A."


def test_a_fix_matches_the_word_however_its_letters_are_written() -> None:
    fixes = Pronunciations(
        (
            Pronunciation("Kṛṣṇa", "KRISH-nuh"),  # before the fold
            Pronunciation("Lothlo\u0301rien", "loth-LOR-ee-en"),  # typed with a combining accent
            Pronunciation("Ze\u0301phyrine", "ZEF-er-een"),
        )
    )
    prep = TextPrep.for_language("en", fixes)
    assert prep.body("Kṛṣṇa went to Lothlórien.") == "Krish-nuh went to Loth-lor-ee-en."
    assert prep.body("Zéphy\u200brine waved.") == "Zef-er-een waved."
