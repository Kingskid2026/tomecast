import random

import pytest

from tomecast.chunking import (
    Boundary,
    Chunk,
    CoverageError,
    chunk_paragraphs,
    normalize_whitespace,
    split_long,
    split_sentences,
    verify_coverage,
)
from tomecast.textprep import TextPrep


@pytest.mark.parametrize(
    ("paragraph", "expected"),
    [
        ("One. Two! Three?", ["One.", "Two!", "Three?"]),
        ("Mr. Smith met Dr. Jones. They talked.", ["Mr. Smith met Dr. Jones.", "They talked."]),
        ("J. R. R. Tolkien wrote. He slept.", ["J. R. R. Tolkien wrote.", "He slept."]),
        ('"Stop!" she cried. He stopped.', ['"Stop!" she cried.', "He stopped."]),
        ('He said, "Go." Then he left.', ['He said, "Go."', "Then he left."]),
        ("Wait... what? Fine.", ["Wait... what?", "Fine."]),
        ("Bring apples, pears, etc. to the party.", ["Bring apples, pears, etc. to the party."]),
        ("It ended without a period", ["It ended without a period"]),
        ("First sentence. And a trailing fragment", ["First sentence.", "And a trailing fragment"]),
        ("  Lots   of\n\nwhitespace.  Here.  ", ["Lots of whitespace.", "Here."]),
        ("", []),
    ],
)  # fmt: skip
def test_split_sentences(paragraph: str, expected: list[str]) -> None:
    assert split_sentences(paragraph) == expected


def test_split_long_keeps_short_sentences_whole() -> None:
    assert split_long("Short sentence.", max_chars=50) == ["Short sentence."]


def test_split_long_prefers_semicolons_then_commas() -> None:
    sentence = "The rain fell all night; the river rose, and the bridge, old and tired, gave way."
    pieces = split_long(sentence, max_chars=40)
    assert pieces[0] == "The rain fell all night;"
    assert all(len(p) <= 40 for p in pieces)
    assert " ".join(pieces) == sentence


# Pieces the premium voice was given for a retry (Dorian Gray, chapter XI).
@pytest.mark.parametrize(
    ("text", "first", "whole"),
    [
        ("He read of the room that was prepared at the palace at Rheims for the use of Queen Joan "
         "of Burgundy.", "for the use of", "for the use"),
        ("The orphreys were divided into panels representing scenes from the life of the Virgin.",
         "the life of the", "from the life"),
        ("while dwarfs and peacocks strutted round him and the flute-player mocked the "
         "torchbearers", "mocked the", "mocked"),
    ],
)  # fmt: skip
def test_split_long_can_keep_a_phrase_whole(text: str, first: str, whole: str) -> None:
    assert split_long(text, 80)[0].endswith(first)  # what the book's own chunks do: unchanged
    pieces = split_long(text, 80, whole_phrases=True)
    assert pieces[0].endswith(whole)
    assert " ".join(pieces) == text


@pytest.mark.parametrize("size", [1, 5, 12, 40, 80])
def test_split_long_keeping_phrases_loses_nothing_and_keeps_to_the_cap(size: int) -> None:
    text = (
        "of the and to a in of the for the by the with the and (the) so that if the or an "
        "inn of the “the” old road; and then, by the sea, incomprehensibilities " * 3
    ).strip()
    pieces = split_long(text, size, whole_phrases=True)
    assert all(0 < len(piece) <= size for piece in pieces)
    assert "".join(pieces).replace(" ", "") == text.replace(" ", "")


def test_split_long_cuts_after_a_leading_word_when_nothing_else_fits() -> None:
    text = "of the in the by the of the in the"
    assert split_long(text, 14, whole_phrases=True) == split_long(text, 14)


def test_split_long_cuts_a_giant_word_without_losing_letters() -> None:
    word = "x" * 25
    pieces = split_long(word, max_chars=10)
    assert pieces == ["x" * 10, "x" * 10, "x" * 5]


def test_split_long_rejects_a_zero_cap() -> None:
    with pytest.raises(ValueError):
        split_long("anything", max_chars=0)


def test_chunks_get_ids_and_boundaries() -> None:
    chunks = chunk_paragraphs(2, ["Chapter Two", "It begins. It ends."], max_chars=100)
    assert [(c.id, c.text, c.boundary) for c in chunks] == [
        ("c002-p0000-s000-k00", "Chapter Two", Boundary.PARAGRAPH),
        ("c002-p0001-s000-k00", "It begins.", Boundary.SENTENCE),
        ("c002-p0001-s001-k00", "It ends.", Boundary.PARAGRAPH),
    ]


def test_long_sentence_parts_are_marked() -> None:
    chunks = chunk_paragraphs(0, ["alpha beta, gamma delta, epsilon zeta."], max_chars=12)
    assert [c.boundary for c in chunks[:-1]] == [Boundary.PART] * (len(chunks) - 1)
    assert chunks[-1].boundary is Boundary.PARAGRAPH
    assert [c.part for c in chunks] == list(range(len(chunks)))


def test_last_sentence_without_a_period_is_never_dropped() -> None:
    # The bug from the old app: the end of the last page went missing.
    paragraphs = ["The first page is fine.", "But the last page ends mid-sentence and"]
    chunks = chunk_paragraphs(0, paragraphs, max_chars=300)
    assert chunks[-1].text == "But the last page ends mid-sentence and"


def test_a_two_thousand_word_paragraph_is_fully_covered_in_small_chunks() -> None:
    words = [f"word{i}" for i in range(2000)]
    paragraph = " ".join(words[:700]) + ", " + " ".join(words[700:]) + "."
    chunks = chunk_paragraphs(0, [paragraph], max_chars=300)
    assert all(len(c.text) <= 300 for c in chunks)
    assert " ".join(c.text for c in chunks) == paragraph


def test_random_text_is_always_fully_covered() -> None:
    rng = random.Random(1234)
    pieces = [
        "Mr.", "Dr.", "J.", "word", "Word", "end.", "End!", "why?", "so…", '"Quote."',
        "(aside)", "comma,", "semi;", "dash —", "e.g.", "x" * 40, "Namárië,", "…",
    ]  # fmt: skip
    for _ in range(300):
        paragraphs = [
            " ".join(rng.choice(pieces) for _ in range(rng.randint(0, 120)))
            for _ in range(rng.randint(1, 5))
        ]
        max_chars = rng.randint(5, 200)
        chunks = chunk_paragraphs(0, paragraphs, max_chars=max_chars)
        assert all(0 < len(c.text) <= max_chars for c in chunks)


def test_verify_coverage_catches_a_missing_chunk() -> None:
    chunks = chunk_paragraphs(0, ["One. Two. Three."], max_chars=100)
    with pytest.raises(CoverageError, match="first difference"):
        verify_coverage(["One. Two. Three."], chunks[:-1])


def test_verify_coverage_catches_changed_text() -> None:
    chunk = Chunk(0, 0, 0, 0, "One. Too.", Boundary.PARAGRAPH)
    with pytest.raises(CoverageError):
        verify_coverage(["One. Two."], [chunk])


def test_japanese_and_chinese_sentences_split_without_spaces() -> None:
    japanese = "猫が来た。犬も来た！本当？"
    assert split_sentences(japanese) == [
        "猫が来た。",
        "犬も来た！",
        "本当？",
    ]
    quoted = "「行こう。」彼は言った。"
    assert split_sentences(quoted) == [
        "「行こう。」",
        "彼は言った。",
    ]


def test_hindi_sentences_split_at_the_danda() -> None:
    hindi = "यह अच्छा है। वह भी।"
    assert len(split_sentences(hindi)) == 2


def test_long_cjk_text_splits_at_commas_not_mid_word() -> None:
    clause = "あ" * 30 + "、"
    sentence = clause * 8 + "。"
    pieces = split_long(sentence, max_chars=100)
    assert all(len(p) <= 100 for p in pieces)
    assert all(p.endswith(("、", "。")) for p in pieces)
    assert "".join(pieces) == sentence


def test_chunks_without_letters_or_digits_are_not_speakable() -> None:
    chunks = chunk_paragraphs(0, ["* * *", "⁂", "It went on. 1984."], max_chars=100)
    assert [c.speakable for c in chunks] == [False, False, True, True]


def test_random_mixed_script_text_is_always_fully_covered() -> None:
    rng = random.Random(99)
    pieces = [
        "猫。", "、", "本当？", "「行こう。」",
        "word.", "Word", "है।", "* * *", "，", "x" * 30,
    ]  # fmt: skip
    for _ in range(300):
        joiner = rng.choice(["", " "])
        paragraphs = [joiner.join(rng.choice(pieces) for _ in range(rng.randint(0, 80)))]
        max_chars = rng.randint(5, 150)
        chunks = chunk_paragraphs(0, paragraphs, max_chars=max_chars)
        assert all(0 < len(c.text) <= max_chars for c in chunks)


@pytest.mark.parametrize(
    ("paragraph", "expected"),
    [
        ("「行くぞ！」と彼は言った。次の日。", ["「行くぞ！」と彼は言った。", "次の日。"]),
        ("「本当？」って聞いた。", ["「本当？」って聞いた。"]),
        ("Wow！” and left. Then home.", ["Wow！” and left.", "Then home."]),
    ],
)
def test_cjk_sentence_ends_that_continue_are_not_split(paragraph: str, expected: list[str]) -> None:
    assert split_sentences(paragraph) == expected


# --- Sentence ends: spaced ellipses, nested quotes, abbreviations --------------------------


def _chunk_texts(paragraph: str) -> list[str]:
    """Chunk one paragraph and check that nothing was lost and every chunk has words."""
    chunks = chunk_paragraphs(0, [paragraph], max_chars=200)
    verify_coverage([paragraph], chunks)
    assert all(chunk.speakable for chunk in chunks)  # no chunk becomes a scene-break silence
    return [chunk.text for chunk in chunks]


def test_a_spaced_ellipsis_stays_inside_its_sentence() -> None:
    # Each dot used to be a chunk of its own: 0.8 s of scene-break silence plus a sentence gap.
    assert _chunk_texts("… He paused . . . and then spoke.") == [
        "… He paused . . . and then spoke."
    ]


def test_a_sentence_ending_in_a_four_dot_ellipsis_ends_once() -> None:
    # Around the World in Eighty Days (Project Gutenberg #103), chapter 36.
    paragraph = (
        "while he, Passepartout. . . . This thought haunted him, and he never ceased cursing "
        "his miserable folly."
    )
    assert _chunk_texts(paragraph) == [
        "while he, Passepartout. . . .",
        "This thought haunted him, and he never ceased cursing his miserable folly.",
    ]


def test_a_paragraph_of_dots_is_one_scene_break() -> None:
    chunks = chunk_paragraphs(0, [". . . . ."], max_chars=200)
    assert [(c.text, c.speakable) for c in chunks] == [(". . . . .", False)]


@pytest.mark.parametrize(
    ("paragraph", "expected"),
    [
        ("He paused . . . and then spoke.", ["He paused . . . and then spoke."]),
        ("Well . . . I see. Fine.", ["Well . . .", "I see.", "Fine."]),
        ("“It is the country of jet . . .” he said.",
         ["“It is the country of jet . . .” he said."]),
        ("“Madame! . . . You know! . . . more!”",
         ["“Madame! . . .", "You know! . . . more!”"]),
        ("Saltpetre . . . . . . twelve ounces. Sulphur . . . . . . two ounces.",
         ["Saltpetre . . . . . . twelve ounces.", "Sulphur . . . . . . two ounces."]),
        ("… And so it ended.", ["… And so it ended."]),
        ("? Why is there a baby? Or is it born?", ["? Why is there a baby?", "Or is it born?"]),
    ],
)  # fmt: skip
def test_spaced_ellipses_and_stray_marks(paragraph: str, expected: list[str]) -> None:
    assert split_sentences(paragraph) == expected


def test_a_quote_closing_a_nested_quote_stays_with_its_sentence() -> None:
    # Standard Ebooks put a hair space between nested closing quotes; the readers make it a
    # plain space. The outer quote used to start the next sentence, or be a chunk of its own.
    assert _chunk_texts("‘strategy.’ ” Then he left.") == [
        "‘strategy.’ ”",
        "Then he left.",
    ]


HAIR_SPACE, THIN_SPACE, NARROW_NO_BREAK_SPACE = "\u200a", "\u2009", "\u202f"


@pytest.mark.parametrize("space", [HAIR_SPACE, THIN_SPACE, NARROW_NO_BREAK_SPACE, " "])
def test_nested_closing_quotes_set_apart_by_any_space_end_one_sentence(space: str) -> None:
    # War and Peace (Standard Ebooks), the source of 34 letterless chunks: "”", "!”" and "?”".
    paragraph = (
        "“Tell me how the Germans have taught you to fight Bonaparte by this new science "
        f"you call ‘strategy.’{space}”"
    )
    assert split_sentences(paragraph) == [normalize_whitespace(paragraph)]
    assert split_sentences(f"“Oh, my bower{space}…{space}!” Natasha wept.") == [
        "“Oh, my bower … !”",
        "Natasha wept.",
    ]
    assert split_sentences(f"“What baby{space}…{space}? Why is it there?”") == [
        "“What baby … ?",
        "Why is it there?”",
    ]


@pytest.mark.parametrize(
    ("paragraph", "expected"),
    [
        # French sets guillemets and ! ? : ; apart with a narrow no-break space.
        ("Il dit\u202f: «\u202fVa-t’en.\u202f» Puis il partit.",
         ["Il dit : « Va-t’en. »", "Puis il partit."]),
        ("Il a dit «\u202fNon\u202f!\u202f» et il est parti.",
         ["Il a dit « Non ! » et il est parti."]),
        ("See page 4. ) Then go on.", ["See page 4. )", "Then go on."]),
        ('He said "Go." "Stop." Then he left.', ['He said "Go."', '"Stop."', "Then he left."]),
    ],
)  # fmt: skip
def test_closing_marks_after_a_space_belong_to_the_sentence_before(
    paragraph: str, expected: list[str]
) -> None:
    assert split_sentences(paragraph) == expected


def test_abbreviations_that_text_prep_leaves_alone_dont_end_a_sentence() -> None:
    paragraph = "Messrs. Smith and Jones met Mme. Bovary in the U.S. Army camp; Smith v. Jones."
    assert _chunk_texts(paragraph) == [paragraph]
    prepared = TextPrep.for_language("en").body(paragraph)
    assert split_sentences(prepared) == [prepared]


@pytest.mark.parametrize(
    "paragraph",
    [
        "Mlle. Bourienne came in.",
        "MM. Lund and Clausen found the bones.",
        "Wm. Blair, Geo. Clymer, Chas. Lamb, Thos. Hardy, Jas. Boswell and Jno. Doe signed.",
        "Robt. Morris, Benj. Franklin, Saml. Johnson and Edw. Rutledge signed.",
        "It was the same, viz. Rome; cf. Gibbon; Ibid. Page four.",
        "When on board H.M.S. Beagle, as naturalist.",
        "J.R.R. Tolkien wrote it.",
    ],
)
def test_more_abbreviations_and_initialisms(paragraph: str) -> None:
    assert split_sentences(paragraph) == [paragraph]


def test_lowercase_mm_is_still_a_sentence_end() -> None:
    # "MM." is Messieurs; "mm." is millimetres, which can end a sentence.
    assert split_sentences("It is 5 mm. The end.") == ["It is 5 mm.", "The end."]
    assert split_sentences("Ask MM. Dupont and Durand.") == ["Ask MM. Dupont and Durand."]


def test_random_punctuation_never_makes_a_sentence_without_words() -> None:
    rng = random.Random(4321)
    pieces = [
        "word", "Word", "end.", "End!", "why?", "so…", "…", ".", ". . .", ". . . .",
        "”", "!”", "?”", "’", "‘quote.’", "“Said.”", ")",
        "U.S.", "Messrs.", "Mme.", "v.", "J.", "x" * 30, "1984.",
    ]  # fmt: skip
    spaces = [" ", " ", " ", HAIR_SPACE, THIN_SPACE, NARROW_NO_BREAK_SPACE, "\u00a0"]
    for _ in range(500):
        words = [rng.choice(pieces) for _ in range(rng.randint(1, 60))]
        paragraph = "".join(word + rng.choice(spaces) for word in words)
        sentences = split_sentences(paragraph)
        assert " ".join(sentences) == normalize_whitespace(paragraph)
        if any(character.isalnum() for character in paragraph):
            # Every piece above has words or is only marks that join the sentence before.
            assert all(any(c.isalnum() for c in sentence) for sentence in sentences), sentences
        chunks = chunk_paragraphs(0, [paragraph], max_chars=rng.randint(20, 200))
        verify_coverage([paragraph], chunks)
