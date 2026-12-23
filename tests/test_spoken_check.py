"""The listen-back check: alignment, the skip rule and the retry policy, on text alone.

Real transcripts below come from Parakeet TDT 0.6B v3 listening to Ming-3.0-tts audio of
*Alice's Adventures in Wonderland* (public domain); see docs/spoken-check.md.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest

from tomecast.convert import MissingAudioError
from tomecast.spoken_check import (
    Comparison,
    Listener,
    RetryPlan,
    SkipRule,
    SpokenPiece,
    UncheckableTextError,
    UseOtherVoice,
    WordsSkippedError,
    check,
    compare,
    not_the_builds_fault,
    speak_checked,
    spoken_words,
    uncheckable,
)
from tomecast.textprep import TextPrep

PREP = TextPrep.for_language("en").body


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("Alice's daisy-chain—and then", ["alices", "daisy", "chain", "and", "then"]),
        ("“Oh dear! Oh dear!”", ["oh", "dear", "oh", "dear"]),
        ("Namárië, Lothlórien.", ["namarie", "lothlorien"]),
        ("either/or, o’clock", ["either", "or", "oclock"]),
        ("* * *", []),
        ("Stra\u00dfe, \u00c6sir", ["strasse", "aesir"]),
        ("the U.S.A. and the USA", ["the", "usa", "and", "the", "usa"]),
        ("three pee em, 3 p.m., 3 PM", ["three", "pm", "3", "pm", "3", "pm"]),
        # Text prep spells A "eh" (eSpeak reads "ay" as "eye"); "ay" still matches too.
        ("ten eh em, 10 AM, ten ay em", ["ten", "am", "10", "am", "ten", "am"]),
        ("476 eh dee, 476 AD, ay dee", ["476", "ad", "476", "ad", "ad"]),
        ("for example, e.g., E.g.", ["eg", "eg", "eg"]),
        ("two kilograms, 2 kg", ["two", "kg", "2", "kg"]),
        ("He wrote \u03bb\u03cc\u03b3\u03bf\u03c2.", ["he", "wrote", "*"]),
    ],
)  # fmt: skip
def test_spoken_words(text: str, words: list[str]) -> None:
    assert spoken_words(text) == words


def test_identical_text_passes() -> None:
    text = "Alice was beginning to get very tired of sitting by her sister on the bank."
    passed, comparison = check(text, text)
    assert passed
    assert comparison.gaps == ()
    assert comparison.words_lost == 0


def test_punctuation_and_case_are_ignored() -> None:
    passed, comparison = check(
        "There was nothing so very remarkable in that; nor did Alice think it so very much "
        "out of the way to hear the Rabbit say to itself, “Oh dear!",
        "There was nothing so very remarkable in that, nor did Alice think it so very much "
        "out of the way to hear the rabbit say to itself, Oh dear.",
    )
    assert passed
    assert comparison.words_lost == 0


# Real Ming skips that audio_problem missed (Parakeet transcripts, drop scan of 8 Nov).
REAL_SKIPS = [
    (
        "I shall be late!” (when she thought it over afterwards, it occurred to her that she "
        "ought to have wondered at this, but at the time it all seemed quite natural);",
        "I shall be late. When she thought it over afterwards, it occurred to have wondered at "
        "this, but at the time it all seemed quite natural.",
        "to her that she ought",
    ),
    (
        "In another moment down went Alice after it, never once considering how in the world "
        "she was to get out again.",
        "In another moment down went Alice after it, never once considering how she was to get "
        "out again.",
        "in the world",
    ),
]


@pytest.mark.parametrize(("text", "heard", "missing"), REAL_SKIPS)
def test_real_ming_skips_are_caught(text: str, heard: str, missing: str) -> None:
    passed, comparison = check(text, heard)
    assert not passed
    assert [" ".join(g.expected) for g in comparison.gaps if g.lost] == [missing]
    assert comparison.words_lost == len(missing.split())
    assert missing in comparison.describe()


SENTENCE = "She had peeped into the book her sister was reading, but it had no pictures."


def test_two_missing_words_are_a_skip_and_one_only_fails() -> None:
    # The headline rule: any missing word fails, and a gap of two or more is a skip, which a
    # new seed seldom fixes.
    two = compare(SENTENCE, SENTENCE.replace("the book ", ""))
    assert two.largest_gap == 2
    assert SkipRule().skipped(two)
    assert check(SENTENCE, SENTENCE.replace("the book ", ""))[0] is False
    one = compare(SENTENCE, SENTENCE.replace("the ", "", 1))
    assert one.largest_gap == 1
    assert check(SENTENCE, SENTENCE.replace("the ", "", 1))[0] is False
    assert SkipRule().failed(one) and not SkipRule().skipped(one)
    assert not SkipRule(every_word=False).failed(one)
    assert not SkipRule(min_gap=3).skipped(two)


def test_a_jump_between_repeated_words_is_reported_at_the_first_copy() -> None:
    # Ming tends to jump from one copy of a word to a later one. Walking back from the end,
    # matches stay with the later copy, so the gap is where the jump began.
    comparison = compare(
        "she ran to the door and to the window and back",
        "she ran to the window and back",
    )
    assert comparison.words_lost == 4
    (gap,) = comparison.gaps
    assert gap.start == 2
    assert gap.expected == ("to", "the", "door", "and")


def test_how_words_match() -> None:
    # Words under four letters must match exactly: "cat" heard as "cap" is a substitution.
    (gap,) = compare("the cat sat", "the cap sat").gaps
    assert (gap.expected, gap.heard) == (("cat",), ("cap",))
    # Longer words match when they are at least 75% alike and of similar length.
    assert compare("toward lothlorien", "toward lothlorian").gaps == ()
    (gap,) = compare("a gardener", "a gordon").gaps  # too different
    assert gap.lost == 0  # but one word for one word loses nothing
    # A much longer word is a different word; the gap then matches by its letters.
    (gap,) = compare("ran down stairs", "ran downstairs").gaps
    assert gap.same_words
    assert gap.lost == 0


def test_a_cut_off_ending_is_a_skip() -> None:
    passed, comparison = check(
        "So she was considering in her own mind as well as she could, for the hot day.",
        "So she was considering in her own mind as well as she",
    )
    assert not passed
    assert comparison.gaps[-1].expected == ("could", "for", "the", "hot", "day")


@pytest.mark.parametrize(
    ("text", "heard"),
    [
        # A misheard name is a substitution, not a skip.
        ("Galadriel whispered, Namárië, as the boats drifted toward Lothlórien.",
         "Galadriel whispered, Namarie, as the boats drifted toward Lot Lorien."),
        # Joined and split spellings.
        ("the pleasure of making a daisy-chain", "the pleasure of making a daisychain"),
        ("she looked up to-day at the sky", "she looked up today at the sky"),
        ("and ran down stairs at once", "and ran downstairs at once"),
        # The recogniser hearing extra words loses nothing.
        ("Oh dear, oh dear, I shall be late.", "Oh dear, oh dear, oh dear, I shall be late."),
        # A one-word sentence misheard, not missing.
        ("Yes. She went in.", "Yeah. She went in."),
    ],
)  # fmt: skip
def test_recogniser_noise_is_not_a_skip(text: str, heard: str) -> None:
    passed, comparison = check(text, heard)
    assert passed, comparison.describe()


@pytest.mark.parametrize(
    ("text", "heard"),
    [
        ("Yes.", ""),
        ("No!", "the the"),
        ("“Why?”", "thank you for watching"),
        ("Stop! He left the room at once.", "He left the room at once."),
        ("He left the room at once. Never.", "He left the room at once."),
    ],
)  # fmt: skip
def test_a_missing_sentence_fails_however_short(text: str, heard: str) -> None:
    passed, comparison = check(text, heard)
    assert not passed, comparison.describe()
    assert comparison.missing_sentences or comparison.nothing_heard


def test_which_rule_catches_a_missing_one_word_sentence() -> None:
    text, heard = "Stop! He left the room at once.", "He left the room at once."
    comparison = compare(text, heard)
    assert comparison.missing_sentences == ("Stop!",)
    assert comparison.words_lost == 1
    assert not SkipRule(whole_sentences=False).skipped(comparison)  # the sentence rule did it
    # Nothing heard at all always fails, whatever the settings.
    lenient = SkipRule(min_gap=99, min_total=99, min_unclear=99, whole_sentences=False)
    assert lenient.skipped(compare("Yes.", ""))


def test_numbers_written_as_digits_match_their_words() -> None:
    text = PREP("In 1865 she paid $5.50 to Dr. Smith, on page 12.")
    heard = "In 1865 she paid $5.50 to Dr. Smith on page 12."
    assert not check(text, heard)[0]  # without text prep, the digits don't line up
    passed, comparison = check(text, heard, prepare_heard=PREP)
    assert passed
    assert comparison.words_lost == 0


@pytest.mark.parametrize(
    ("source", "heard"),
    [
        ("At 3:15 p.m. he left.", "At 315 pm he left."),
        ("At 3:15 p.m. he left.", "At 3.15 PM he left."),
        ("At 3:15 p.m. he left.", "At 3 15 p.m. he left."),
        ("At 3:15 p.m. he left.", "At three fifteen PM he left."),
        ("At 3:15 p.m. he had 1,000 men.", "At 3.15 PM he had 1000 men."),
        ("e.g. the U.S.A. is large.", "E.g. the USA is large."),
        ("It was 50% off, about 2.5 kg.",
         "It was fifty percent off, about two and a half kilograms."),
        ("Mr. Smith met Dr. Jones in 1865.", "Mr Smith met Dr Jones in eighteen sixty five."),
    ],
)  # fmt: skip
def test_recogniser_spellings_that_text_prep_doesnt_undo(source: str, heard: str) -> None:
    passed, comparison = check(PREP(source), heard, prepare_heard=PREP)
    assert passed, comparison.describe()


def test_a_skip_inside_a_number_is_still_caught() -> None:
    passed, comparison = check(
        PREP("In 1965 it rained."), "In nineteen it rained.", prepare_heard=PREP
    )
    assert not passed
    assert "sixty five" in comparison.describe()


# Recognisers usually write the part of a number they heard as digits. The transcript as
# heard is also compared (for a letter kept as written), and there "19" must not count as
# the same number as "nineteen sixty five": that hid the skip until review.
@pytest.mark.parametrize(
    ("source", "heard", "lost"),
    [
        ("In 1965 it rained.", "In 19 it rained.", "sixty five"),
        ("At 8:45 he left.", "At 8 he left.", "forty five"),
        ("It was in 1965 that he came.", "It was in 19 that he came.", "sixty five"),
        ("The year was eighteen sixty-five.", "The year was 18.", "sixty five"),
        ("It cost 325 pounds.", "It cost 3 pounds.", "twenty five"),
        ("There were 3,500 men.", "There were 3,000 men.", "five hundred"),
    ],
)
def test_a_skip_inside_a_number_written_in_digits_is_still_caught(
    source: str, heard: str, lost: str
) -> None:
    passed, comparison = check(PREP(source), heard, prepare_heard=PREP)
    assert not passed, comparison.describe()
    assert comparison.words_lost >= 2
    assert lost in comparison.describe()


def test_the_heard_numbers_rule_still_holds_for_the_prepared_transcript() -> None:
    passed, comparison = check(PREP("In 1965 it rained."), "In 1965 it rained.", prepare_heard=PREP)
    assert passed, comparison.describe()


# A gap of numbers on both sides passes only when they are the same number. Before, any two
# stretches of numbers counted as the same, so "eighteen" heard for 1865 passed.
@pytest.mark.parametrize(
    ("sent", "heard", "passes"),
    [
        ("1865", "eighteen", False),
        ("1865", "eighteen sixty five", True),
        ("1865", "1865", True),
        ("1865", "one thousand eight hundred and sixty-five", True),
        ("2,500", "two thousand five hundred", True),
        ("2,500", "two thousand", False),
        ("3.5", "three point five", True),
        ("3.5", "three and a half", True),
        ("3.5", "three", False),
    ],
)
def test_numbers_must_have_the_same_value(sent: str, heard: str, passes: bool) -> None:
    passed, comparison = check(sent, heard)
    assert passed == passes, comparison.describe()


# The same through text prep, as a book runs it: "The year was 1865." is sent to the voice as
# "one thousand eight hundred sixty-five", and the recogniser writes what it heard in digits.
@pytest.mark.parametrize(
    ("source", "heard", "passes"),
    [
        ("The year was 1865.", "The year was 18.", False),
        ("The year was 1865.", "The year was eighteen.", False),
        ("The year was 1865.", "The year was 1865.", True),
        ("The year was 1865.", "The year was 1,865.", True),
        ("The year was 1865.", "The year was eighteen sixty five.", True),
        ("The year was 1865.", "The year was eighteen hundred and sixty-five.", True),
        ("In 1865 the war ended.", "In one thousand eight hundred sixty five the war ended.",
         True),
        ("There were 2,500 men.", "There were twenty-five hundred men.", True),
        ("There were 2,500 men.", "There were 2000 men.", False),
        ("It was built in 1905.", "It was built in nineteen oh five.", True),
        ("She was born in 2019.", "She was born in twenty nineteen.", True),
        ("We met at 12:05.", "We met at 12.05.", True),
        ("We met at 12:05.", "We met at 12.", False),
        ("It weighed 2.5 kg.", "It weighed two and a half kilograms.", True),
        ("It cost 5.50 there.", "It cost 5.5 there.", False),
        ("A hundred and twenty men came.", "120 men came.", True),
        ("Agent 007 came.", "Agent 007 came.", True),
        ("On the 21st of June.", "On the 21 of June.", True),
    ],
)  # fmt: skip
def test_numbers_must_have_the_same_value_after_text_prep(
    source: str, heard: str, passes: bool
) -> None:
    passed, comparison = check(PREP(source), heard, prepare_heard=PREP)
    assert passed == passes, comparison.describe()


# Kokoro read these, and Moonshine Streaming Tiny (the listen-back recogniser) wrote down what
# it heard, on 2026-12-20. Kokoro reads every word, so each must pass. The "cut" ones are
# Kokoro reading the sentence with part of the number left out, as Ming might: each must fail.
@pytest.mark.parametrize(
    ("source", "heard"),
    [
        ("The year was 1865.", "The year was 1,865."),
        ("It was built in 1905.", "It was built in 1905."),
        ("By 1900 the town had grown.", "By 1900, the town had grown."),
        ("She was born in 2019.", "She was born in 2019."),
        ("He paid 1,250 pounds for the house.", "He paid £1,250 for the house."),
        ("It weighed 2.75 kilograms.", "It weighed 2.75 kilograms."),
        ("The train left at 12:05.", "The train left at 12.05."),
        ("We met at 3:15 p.m.", "We met at 3.15 p.m."),
        ("On the 21st of June they sailed.", "On the 21st of June they sailed."),
        ("About 10,000,000 people live there.", "About 10 million people live there."),
        ("It cost 1.5 million dollars.", "It cost $1.5 million."),
        ("Agent 007 was late.", "Agent 007 was late."),
        ("Call 555 0199 now.", "Call 555-0199 now."),
        ("Mix 2 and a half cups of flour.", "Mix 2 and a half cups of flour."),
        ("It took 3 quarters of an hour.", "It took three quarters of an hour."),
        ("In 1066 the battle was fought.", "In 1066, the battle was fought."),
        ("It was 0.5 inches thick.", "It was 0.5 inches thick."),
        ("He ran 26.2 miles.", "He ran 26.2 miles."),
    ],
)
def test_real_transcripts_of_numbers_read_whole_pass(source: str, heard: str) -> None:
    passed, comparison = check(PREP(source), heard, prepare_heard=PREP)
    assert passed, comparison.describe()


@pytest.mark.parametrize(
    ("source", "heard"),
    [
        ("The year was 1865.", "The year was 18."),
        ("There were 2,500 men in the camp.", "There were 2,000 men in the camp."),
        ("He paid 1,250 pounds for the house.", "He paid £1,000 for the house."),
        ("He lived to be 104.", "He lived to be one."),
        ("The road ran for 1,000 miles.", "The road ran for one miles."),
        ("About 10,000,000 people live there.", "About 10 people live there."),
        ("It cost 1.5 million dollars.", "It cost $1 million."),
    ],
)
def test_real_transcripts_of_cut_numbers_fail(source: str, heard: str) -> None:
    passed, comparison = check(PREP(source), heard, prepare_heard=PREP)
    assert not passed, comparison.describe()


def test_one_lost_word_that_changes_a_number_is_a_skip() -> None:
    """One missing word usually passes (it's mostly the recogniser), but not when it changes
    a number that was otherwise heard: "one thousand miles" heard as "one miles"."""
    comparison = compare("It ran for one thousand miles.", "It ran for one miles.")
    assert comparison.words_lost == 1
    assert comparison.numbers_cut == 1
    assert SkipRule().skipped(comparison)
    assert not SkipRule(cut_numbers=False).skipped(comparison)
    # A number left out whole is any other lost word: one passes, two fail.
    assert compare("It was the one I saw.", "It was the I saw.").numbers_cut == 0
    # A misheard number (one word heard as one other) loses nothing and passes, as before.
    passed, comparison = check("He was fifteen then.", "He was fifty then.")
    assert passed, comparison.describe()


# A lost "hundred" inside a number of a thousand or more. The heard words could be read as
# two numbers ("two thousand" and a clock-style "three fifty-eight") with the same digits,
# so the skip passed. A whole number written in words is never split in two to match.
@pytest.mark.parametrize(
    ("source", "heard"),
    [
        ("There were 2,358 men in the camp.",
         "There were two thousand three fifty-eight men in the camp."),
        ("There were 2,358 men in the camp.", "There were 2003 58 men in the camp."),
        ("There were 12,450 men in the camp.",
         "There were twelve thousand four fifty men in the camp."),
        ("He walked 1,861 miles.", "He walked one thousand eight sixty-one miles."),
        # Other numbers right after it, as in an index: still one number of its own.
        ("The index lists 32,190, 12 and 7.",
         "The index lists thirty-two thousand one ninety, twelve and seven."),
    ],
)  # fmt: skip
def test_a_hundred_lost_inside_a_large_number_is_a_skip(source: str, heard: str) -> None:
    passed, comparison = check(PREP(source), heard, prepare_heard=PREP)
    assert not passed, comparison.describe()
    assert comparison.numbers_cut == 1


# The same numbers said whole, in any of the ways a voice or a recogniser writes them.
@pytest.mark.parametrize(
    ("source", "heard"),
    [
        ("There were 2,358 men in the camp.", "There were 2,358 men in the camp."),
        ("There were 2,358 men in the camp.",
         "There were two thousand three hundred and fifty-eight men in the camp."),
        ("There were 12,450 men in the camp.", "There were 12 thousand 450 men in the camp."),
        ("There were 450 men in the camp.", "There were four fifty men in the camp."),
        ("He walked 1,861 miles.", "He walked 1,861 miles."),
        ("He walked 1,861 miles.", "He walked one thousand eight hundred sixty one miles."),
        ("In 1861 the war began.", "In 1861 the war began."),
        ("The index lists 32,190, 12 and 7.", "The index lists 32,190, 12 and 7."),
        ("The index lists 32,190, 12 and 7.", "The index lists 32190 12 and 7."),
    ],
)  # fmt: skip
def test_a_large_number_heard_whole_passes(source: str, heard: str) -> None:
    passed, comparison = check(PREP(source), heard, prepare_heard=PREP)
    assert passed, comparison.describe()


# "point" or "oh" left out from between the words of a number changes it, like any other
# lost word of a number that was otherwise heard. On its own it isn't a number word, so it
# passed as one lost word.
@pytest.mark.parametrize(
    ("source", "heard"),
    [
        ("It weighed 2.5 kg.", "It weighed two five kilograms."),
        ("The train left at 10:06.", "The train left at ten six."),
        ("It was built in 1905.", "It was built in nineteen five."),
    ],
)
def test_a_point_or_oh_lost_inside_a_number_is_a_skip(source: str, heard: str) -> None:
    passed, comparison = check(PREP(source), heard, prepare_heard=PREP)
    assert not passed, comparison.describe()
    assert comparison.numbers_cut == 1
    # Heard whole, it passes.
    passed, comparison = check(PREP(source), PREP(source), prepare_heard=PREP)
    assert passed, comparison.describe()


def test_a_spoken_zero_after_the_point_left_out_is_lost() -> None:
    """ "eighty-five point zero" heard as "85" lost two words, though the value is the same.
    The digits after the point must match, so a recogniser's "85" doesn't hide them."""
    passed, comparison = check(PREP("It cost 85.0 dollars."), "It cost 85 dollars.",
                               prepare_heard=PREP)  # fmt: skip
    assert not passed
    assert comparison.words_lost == 2
    assert comparison.numbers_cut == 0  # the value didn't change: lost words, not a cut
    # One trailing zero left out is one lost word, not a changed number.
    passed, comparison = check(PREP("It cost 5.50 there."), "It cost 5.5 there.",
                               prepare_heard=PREP)  # fmt: skip
    assert not passed
    assert (comparison.words_lost, comparison.numbers_cut) == (1, 0)


def test_a_number_heard_as_another_is_voiced_again_then_read_by_the_other_voice() -> None:
    """No text lost: the voice keeps saying "eighteen" for 1865, so the chunk is voiced again
    (new seed, then smaller pieces) and the other voice reads all of it."""
    text = PREP("The year was 1865, and the war was over at last.")
    assert "one thousand eight hundred sixty-five" in text
    # However the chunk is split, the voice says "eighteen" for the part of the number it got.
    number = re.compile(r"one thousand( eight( hundred( sixty-five)?)?)?")
    ming = FakeVoice(say=lambda said, call: number.sub("eighteen", said))
    ears = FakeEars(ming, spelling=lambda said: said.replace("eighteen", "18"))
    kokoro_calls: list[str] = []

    def kokoro(said: str) -> Path:
        kokoro_calls.append(said)
        return Path("/fake/kokoro.wav")

    result = speak_checked(
        ID, text, ming, Listener(ears, prepare_heard=PREP), seed=42,
        on_unfixable=UseOtherVoice(kokoro, voice="Kokoro"),
    )  # fmt: skip
    assert len(ming.calls) > 1  # voiced again before giving up
    assert kokoro_calls == [text]  # the whole chunk, every word
    assert result.pieces == [SpokenPiece(text, Path("/fake/kokoro.wav"), None, None, "Kokoro")]
    assert isinstance(result.fallback, WordsSkippedError)
    assert "eighteen" in str(result.fallback)


# A chunk that is one letter kept as written ("V" in a contents list) is heard as "V.",
# which text prep reads as a lone numeral ("five."). Found with Kokoro and Moonshine on a
# 3090: the premium voice's chunk failed every try, and Kokoro had to read it.
@pytest.mark.parametrize(
    ("sent", "heard"),
    [("V", "V."), ("X", "X."), ("v", "V."), ("x", "X."), ("I", "I."), ("v.", "V."),
     ("xxx", "XXX.")],
)  # fmt: skip
def test_a_letter_heard_as_written_passes_though_text_prep_would_change_it(
    sent: str, heard: str
) -> None:
    assert PREP(sent) == sent  # sent to the voice as written
    passed, comparison = check(sent, heard, prepare_heard=PREP)
    assert passed, comparison.describe()
    assert comparison.words_lost == 0


def test_a_numeral_said_as_a_number_still_matches_its_digits() -> None:
    passed, comparison = check(PREP("II."), "2.", prepare_heard=PREP)
    assert PREP("II.") == "two."
    assert passed, comparison.describe()


@pytest.mark.parametrize(
    ("sent", "heard"),
    [
        ("V. It was a fine day.", "V."),  # the sentence after the letter is lost
        ("five. It was a fine day.", "V."),
        ("V", ""),
        (PREP("V. In 1965 it rained."), "V. In 19 it rained."),  # a letter and a cut number
    ],
)
def test_the_transcript_as_heard_never_hides_a_skip(sent: str, heard: str) -> None:
    passed, comparison = check(sent, heard, prepare_heard=PREP)
    assert not passed, comparison.describe()


@pytest.mark.parametrize(
    ("text", "heard"),
    [
        ("He ran downstairs as I watched her go.", "He ran down stairs watched her go."),
        ("He ran downstairs to a room below.", "He ran down stairs room below."),
        ("He went downstairs if I was there.", "He went down stairs was there."),
        ("I saw the daisy-chain as I fell down.", "I saw the daisychain fell down."),
    ],
)  # fmt: skip
def test_two_skipped_words_next_to_a_joined_word_are_caught(text: str, heard: str) -> None:
    passed, comparison = check(text, heard)
    assert not passed, comparison.describe()


def test_words_slurred_into_something_else_are_a_skip() -> None:
    # Ming slurred "sitting by her"; Moonshine heard three other words, so nothing is "lost"
    # by count, but the words weren't said.
    passed, comparison = check(
        "Alice was beginning to get very tired of sitting by her sister on the bank,",
        "Alice was beginning to get very tired of Sid and Myver's sister on the bank,",
    )
    assert comparison.words_lost == 0
    assert comparison.most_unclear == 3
    assert not passed
    assert "sitting by her" in comparison.describe()


RESPELLINGS = ["noo zee-lund", "her-my-oh-nee"]


def test_respelled_names_heard_as_the_name_pass() -> None:
    # The Names step sent the respelling; the recogniser writes the real name.
    text = "They sailed to noo zee-lund and met her-my-oh-nee there."
    heard = "They sailed to New Zealand and met Hermione there."
    assert not check(text, heard)[0]
    passed, comparison = check(text, heard, respellings=RESPELLINGS)
    assert passed, comparison.describe()
    assert comparison.words_lost == 0
    # A sentence that is only a name passes when the name is heard.
    assert check("Her-my-oh-nee!", "Hermione!", respellings=RESPELLINGS)[0]
    # A real skip next to a respelling still counts.
    assert not check(text, "They sailed to New Zealand there.", respellings=RESPELLINGS)[0]


@pytest.mark.parametrize(
    ("text", "heard"),
    [
        ("They sailed far away and met her-my-oh-nee there.",
         "They sailed far away and met there."),
        ("She smiled. “Her-my-oh-nee!” He turned around.", "She smiled. He turned around."),
        ("They sailed to noo zee-lund and met her there.", "They sailed and met her there."),
    ],
)  # fmt: skip
def test_a_skipped_respelled_name_is_caught(text: str, heard: str) -> None:
    passed, comparison = check(text, heard, respellings=RESPELLINGS)
    assert not passed, comparison.describe()


def test_single_words_add_up() -> None:
    text = "one two three four five six seven eight nine ten eleven twelve"
    heard = "one three four six seven nine ten eleven twelve"
    comparison = compare(text, heard)
    assert comparison.largest_gap == 1
    assert comparison.words_lost == 3
    assert SkipRule().skipped(comparison)
    # These words are numbers, and a list of numbers missing some changes value: that rule
    # is tested on its own below, so it's off here.
    assert SkipRule(cut_numbers=False).skipped(comparison)
    assert not SkipRule(min_total=4, cut_numbers=False).skipped(comparison)


def test_nothing_heard_loses_everything() -> None:
    passed, comparison = check("Down, down, down.", "")
    assert not passed
    assert comparison.nothing_heard
    assert comparison.words_lost == 3


@pytest.mark.parametrize(
    "text",
    [
        "Он сказал, что придёт.",
        "他说他会来。",
        "Είπε ότι θα έρθει.",
        "उसने कहा कि वह आएगा।",
    ],
)  # fmt: skip
def test_text_in_another_script_is_refused_not_passed(text: str) -> None:
    assert uncheckable(text)
    with pytest.raises(UncheckableTextError):
        check(text, "")
    with pytest.raises(UncheckableTextError):
        check(text, text)


def test_one_word_in_another_script_must_still_be_heard_as_something() -> None:
    text = "He wrote λόγος on the board."
    assert uncheckable(text) == ""
    assert check(text, "He wrote logos on the board.")[0]
    comparison = compare(text, "He wrote on the board.")
    assert comparison.words_lost == 1


# --- Retry policy ------------------------------------------------------------------------


class FakeVoice:
    """Pretends to synthesize: remembers each (text, seed) and drops words as told.

    ``say(text, call_number)`` returns what was "said"; the default says the text, minus
    ``drop[call_number]``, and skips three words mid-text when it is longer than
    ``drop_if_longer``.
    """

    def __init__(
        self,
        drop: dict[int, str] | None = None,
        drop_if_longer: int = 10_000,
        say: Callable[[str, int], str] | None = None,
    ) -> None:
        self.calls: list[tuple[str, int]] = []
        self.drop = drop or {}
        self.drop_if_longer = drop_if_longer
        self.say = say
        self.spoken: dict[Path, str] = {}

    def __call__(self, text: str, seed: int) -> Path:
        number = len(self.calls)
        self.calls.append((text, seed))
        if self.say is not None:
            said = self.say(text, number)
        else:
            said = text
            if number in self.drop:
                said = said.replace(self.drop[number], " ")
            if len(text) > self.drop_if_longer:
                words = said.split()
                said = " ".join(words[:2] + words[5:])  # Ming-style: three words gone
        wav = Path(f"/fake/{number}.wav")
        self.spoken[wav] = said
        return wav

    @property
    def seeds(self) -> list[int]:
        return [seed for _, seed in self.calls]


class FakeEars:
    """A recogniser that hears what the fake voice said, optionally in its own spelling."""

    def __init__(self, voice: FakeVoice, spelling: Callable[[str], str] | None = None) -> None:
        self.voice = voice
        self.spelling = spelling

    def transcribe(self, wav: Path) -> str:
        said = self.voice.spoken[wav]
        return self.spelling(said) if self.spelling else said


def listener(voice: FakeVoice) -> Listener:
    return Listener(FakeEars(voice))


ID = "c001-p0001-s001-k00"
TEXT = (
    "Either the well was very deep, or she fell very slowly, for she had plenty of time as "
    "she went down to look about her and to wonder what was going to happen next."
)


def test_clean_audio_is_voiced_once() -> None:
    voice = FakeVoice()
    result = speak_checked(ID, TEXT, voice, listener(voice), seed=42)
    assert result.attempts == 1
    assert [p.text for p in result.pieces] == [TEXT]
    assert result.pieces[0].seed == 42
    assert not result.split
    assert result.fallback is None


def test_a_skip_is_regenerated_with_a_new_seed() -> None:
    voice = FakeVoice(drop={0: "to look about her and"})
    result = speak_checked(ID, TEXT, voice, listener(voice), seed=42)
    assert result.attempts == 2
    assert voice.calls[0] == (TEXT, 42)
    assert voice.calls[1][0] == TEXT
    assert voice.calls[1][1] != 42
    assert [p.text for p in result.pieces] == [TEXT]


def test_a_dropped_one_word_sentence_is_regenerated() -> None:
    text = "Stop! He left the room at once."
    voice = FakeVoice(drop={0: "Stop!"})
    result = speak_checked(ID, text, voice, listener(voice), seed=42)
    assert result.attempts == 2
    assert [p.text for p in result.pieces] == [text]


def test_a_silent_one_word_chunk_fails() -> None:
    voice = FakeVoice(say=lambda text, number: "")
    with pytest.raises(WordsSkippedError) as raised:
        speak_checked(ID, "Yes.", voice, listener(voice), seed=42)
    assert raised.value.tries == 2  # the chunk and one reseed; one word can't be split
    assert "nothing was heard" in str(raised.value)


def test_a_skip_that_depends_on_the_text_is_split_and_every_word_survives() -> None:
    voice = FakeVoice(drop_if_longer=80)  # every long piece skips, like Ming's text-bound skips
    result = speak_checked(ID, TEXT, voice, listener(voice), seed=42)
    assert result.split
    assert all(len(p.text) <= 80 for p in result.pieces)
    # No text lost: the pieces are the chunk, in order.
    assert " ".join(p.text for p in result.pieces).split() == TEXT.split()
    # Every piece that was kept was checked and passed.
    assert all(p.comparison is not None and p.comparison.words_lost == 0 for p in result.pieces)
    # Two tries of the whole chunk, then one per piece.
    assert result.attempts == 2 + len(result.pieces)


def test_a_piece_that_keeps_failing_is_split_again() -> None:
    voice = FakeVoice(drop_if_longer=40)
    result = speak_checked(ID, TEXT, voice, listener(voice), seed=1)
    assert all(len(p.text) <= 40 for p in result.pieces)
    assert " ".join(p.text for p in result.pieces).split() == TEXT.split()


def drop_one_word_each(text: str, number: int) -> str:
    """Three separated single words gone from long text; one word gone from short pieces."""
    words = text.split()
    if len(text) > 40:
        return " ".join(w for i, w in enumerate(words) if i not in (3, 9, 15))
    return " ".join(words[:1] + words[2:])


def test_a_word_lost_in_every_piece_is_never_let_through() -> None:
    # Each 40-character piece loses only one word, whatever the seed.
    voice = FakeVoice(say=drop_one_word_each)
    with pytest.raises(WordsSkippedError):
        speak_checked(ID, TEXT, voice, listener(voice), seed=42)


# --- One missing word --------------------------------------------------------------------

# What Moonshine heard of Ming's audio of The Yellow Wallpaper and Dorian Gray (2026-12-22).
# A second recogniser (Whisper base) heard the same words missing.
ONE_WORD_LOST = [
    ("I fancy it is the pattern that keeps her so still.",
     "I fancy it is the pattern that keeps her so.", "still"),
    ("“My darling,” said he, “I beg of you, for my sake and for our child’s sake, as well as "
     "for your own.", "My darling, said he, I beg of you, for my sake and for our sake, as well "
     "as for your own.", "childs"),
    ("in twilight, candlelight, lamplight,", "In twilight candlelight,", "lamplight"),
    ("“Don’t go walking about like that—you’ll", "Don't go walking about like that.", "youll"),
    ("“Oh, please don’t, Lord Henry.", "Please don't, Lord Henry.", "oh"),
    ("the pistachio-coloured peridot, rose-pink and wine-yellow topazes,",
     "The pistachio-coloured rose pink and wine-yellow toposes,", "peridot"),
]  # fmt: skip


@pytest.mark.parametrize(("text", "heard", "word"), ONE_WORD_LOST)
def test_one_missing_word_fails(text: str, heard: str, word: str) -> None:
    passed, comparison = check(text, heard, prepare_heard=PREP)
    assert not passed
    assert comparison.words_lost == 1
    assert f'"{word}" (heard nothing)' in comparison.describe()
    assert check(text, text, prepare_heard=PREP)[0]


def test_a_repeated_word_does_not_hide_a_longer_gap() -> None:
    # The two copies of "to" let the gap be read as two of one word, which used to pass.
    text = "You see I have something more to expect, to look forward to, to watch."
    comparison = compare(text, "You see, I have something more to expect to look forward to.")
    assert [gap.expected for gap in comparison.gaps] == [("to", "watch")]
    assert SkipRule().skipped(comparison)
    comparison = compare("Round and round and round—round and round and round—it spins!",
                         "Round and round and round and round, it spins.")  # fmt: skip
    assert comparison.largest_gap == comparison.words_lost == 3


@pytest.mark.parametrize(
    ("text", "heard"),
    [
        ("Come to-morrow.", "Come tomorrow."),
        ("We shall sleep downstairs to-night, and take the boat home to-morrow.",
         "We shall sleep downstairs tonight and take the boat home tomorrow."),
        ("our companion in to-night’s adventure", "Our companion in tonight's adventure."),
        ("Come tomorrow.", "Come to-morrow."),
        ("It is fine to-day.", "It is fine today."),
        ("with windows that look all ways, and air", "With windows that look always and air."),
        ("a nice little crib all ready for me", "A nice little crib already for me."),
        ("at the time of my mother’s re-marriage", "At the time of my mother's remarriage."),
        ("the anger of a passer-by, whom", "The anger of a passerby, whom."),
        ("In 220 and more,", "In two hundred twenty and more."),
    ],
)  # fmt: skip
def test_a_word_written_joined_or_split_loses_nothing(text: str, heard: str) -> None:
    passed, comparison = check(PREP(text), heard, prepare_heard=PREP)
    assert passed, comparison.describe()
    assert comparison.words_lost == 0


@pytest.mark.parametrize(
    ("text", "heard"),
    [
        ("Come to-morrow.", "Come."),  # the whole word
        ("from morning to night", "from morning night"),  # not "to-night"
        ("He had a while to wait.", "He had while to wait."),
        ("We went to town to-day.", "We went town today."),
        ("They all ran a way off.", "They ran a way off."),
    ],
)
def test_a_join_never_hides_a_lost_word(text: str, heard: str) -> None:
    passed, comparison = check(text, heard)
    assert not passed
    assert comparison.words_lost >= 1


@pytest.mark.parametrize(
    ("text", "heard"),
    [
        ("I did not love him.", "I did love him."),
        ("There is no hope.", "There is hope."),
        ("I shall never go.", "I shall go."),
        # Heard as something, but not as a negation.
        ("I shall never go.", "I shall ever go."),
        ("I didn’t love him.", "I did love him."),
        ("She couldn’t see it.", "She could see it."),
        ("You can’t go.", "You can go."),
        ("It was not so.", "It was a so."),
    ],
)
def test_a_lost_negation_is_never_accepted(text: str, heard: str) -> None:
    passed, comparison = check(text, heard, prepare_heard=PREP)
    assert not passed
    assert comparison.words_lost >= 1


@pytest.mark.parametrize(
    ("text", "heard"),
    [
        ("I did not love him.", "I didn't love him."),
        ("I didn’t love him.", "I did not love him."),
        ("I cannot go.", "I can't go."),
        ("I can’t go.", "I can not go."),
        ("“No,” he said.", "Know, he said."),
        ("But none the less you must come.", "But nonetheless you must come."),
        ("He smoked, as was his wont.", "He smoked, as was his want."),
    ],
)
def test_a_negation_heard_another_way_passes(text: str, heard: str) -> None:
    passed, comparison = check(text, heard, prepare_heard=PREP)
    assert passed, comparison.describe()


def test_a_lost_word_gets_new_seeds_and_a_clean_try_ends_them() -> None:
    voice = FakeVoice(drop={0: " wonder ", 1: " wonder ", 2: " plenty "})
    result = speak_checked(ID, TEXT, voice, listener(voice), seed=42)
    assert [text for text, _seed in voice.calls] == [TEXT] * 4  # never split
    assert result.attempts == 4 and result.words_lost == 0
    assert result.pieces[0].wav == Path("/fake/3.wav")  # the clean one
    assert len(set(voice.seeds)) == 4


def test_a_bigger_skip_after_a_lost_word_still_gets_every_new_seed() -> None:
    # The best try decides what to do next, not the last one.
    voice = FakeVoice(drop={0: " wonder ", 1: "to look about her and", 2: " wonder "})
    result = speak_checked(ID, TEXT, voice, listener(voice), seed=42)
    assert result.attempts == 4 and not result.split


def test_a_word_no_seed_brings_back_is_split_for_then_read_by_the_other_voice() -> None:
    def say_whole(text: str, number: int) -> str:
        return text.replace("plenty ", "") if len(text) > 80 else text

    voice = FakeVoice(say=say_whole)
    result = speak_checked(ID, TEXT, voice, listener(voice), seed=42)
    assert result.split and result.words_lost == 0
    assert " ".join(p.text for p in result.pieces) == TEXT  # no text lost

    voice = FakeVoice(say=lambda text, number: text.replace("plenty ", ""))
    other = UseOtherVoice(lambda text: Path("/fake/kokoro.wav"), voice="Kokoro")
    result = speak_checked(ID, TEXT, voice, listener(voice), seed=42, on_unfixable=other)
    assert [p.text for p in result.pieces] == [TEXT]
    assert result.fallback is not None and '"plenty"' in str(result.fallback)


# --- Words nobody wrote ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "heard", "extra"),
    [  # Ming, asked to stop mid-phrase
        ("divided into panels representing scenes from the life of the",
         "Divided into panels representing scenes from the life of the pies.", "pies"),
        ("His name is Armitage—Percy Armitage—the",
         "His name is Armitage, Percy Armitage, the Lum, Huton.", "lum huton"),
        ("Total", "Total. Jode. Jode. Jade. Jade.", "jode jode jade jade"),
        ("Hmmmm! he said.", "This, this, this, this, this, this, this, he said.",
         "this this this this this this this"),
        ("He went in and sat down.", "He went in, some more and then, and sat down.",
         "some more and then"),
    ],
)  # fmt: skip
def test_invented_words_fail(text: str, heard: str, extra: str) -> None:
    passed, comparison = check(text, heard)
    assert not passed
    assert comparison.invented == (extra,)
    assert "not in the text" in comparison.describe()


@pytest.mark.parametrize(
    ("text", "heard"),
    [  # all from real transcripts of good audio
        ("and Simonetto with his page,", "And some a neto with his page."),
        ("in jewelled cap and acanthuslike curls,", "In jewelled cap and a canthus like curls."),
        ("The audience probably thought it was a duet.",
         "The audience probably thought it was a do it."),
        ("lean yellow hands that were so overladen with rings.",
         "Lean yellow hands that were so overlard and with rings."),
        ("Savonarola’s influence must have been slight,",
         "Save in a role as influence must have been slight."),
        ("a flowerlike face and a necktie", "A flower like face and a neck tie."),
        ("free distribution of Project Gutenberg™", "Free distribution of Project Gutenberg "
         "trade mark."),
        ("the three radicals √ √ √", "The three radicals square root square root square root."),
        ("s cubed − + s − + − = zero;", "S cubed minus plus s minus plus minus equals 0."),
    ],
)  # fmt: skip
def test_a_word_heard_in_pieces_or_a_mark_read_out_is_not_invented(text: str, heard: str) -> None:
    passed, comparison = check(text, heard, prepare_heard=PREP)
    assert passed, comparison.describe()


def test_a_made_up_word_at_the_end_gets_new_seeds() -> None:
    voice = FakeVoice(say=lambda text, number: f"{text} pies" if number < 2 else text)
    result = speak_checked(ID, "scenes from the life of the", voice, listener(voice), seed=1)
    assert result.attempts == 3 and result.pieces[0].wav == Path("/fake/2.wav")


def test_a_retry_is_not_cut_after_a_word_that_leads_on() -> None:
    text = (
        "The orphreys were divided into panels representing scenes from the life of the Virgin, "
        "and the coronation of the Virgin was figured in coloured silks upon the hood."
    )
    voice = FakeVoice(say=lambda said, number: said[:20] if len(said) > 80 else said)
    result = speak_checked(ID, text, voice, listener(voice), seed=1)
    pieces = [piece.text for piece in result.pieces]
    assert pieces[0] == "The orphreys were divided into panels representing scenes from the life"
    assert " ".join(pieces) == text


# --- Seeds -------------------------------------------------------------------------------


def test_retry_seeds_never_repeat() -> None:
    tried: set[str] = set()

    def say(text: str, number: int) -> str:
        first_try = text not in tried
        tried.add(text)
        if len(text) > 40 or first_try:  # long text skips, and every piece fails once
            words = text.split()
            return " ".join(words[:1] + words[3:])
        return text

    voice = FakeVoice(say=say)
    result = speak_checked(ID, TEXT, voice, listener(voice), seed=42)
    assert result.split
    assert len(voice.seeds) > len(result.pieces) * 2  # pieces were reseeded
    assert len(set(voice.seeds)) == len(voice.seeds)


def test_seeds_stay_in_a_signed_32_bit_range() -> None:
    voice = FakeVoice(drop_if_longer=40)
    speak_checked(ID, TEXT, voice, listener(voice), seed=2**31 - 2)
    assert all(0 <= seed < 2**31 - 1 for seed in voice.seeds)
    assert len(set(voice.seeds)) == len(voice.seeds)


@pytest.mark.parametrize(
    "plan",
    [
        {"reseeds": -1},
        {"word_reseeds": -1},
        {"split_sizes": (40, 80)},
        {"split_sizes": (80, 0)},
        {"seed_step": 0},
    ],
)
def test_retry_plan_rejects_settings_that_make_no_sense(plan: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"\w"):
        RetryPlan(**plan)  # type: ignore[arg-type]


def test_it_fails_loudly_rather_than_keep_audio_with_missing_words() -> None:
    voice = FakeVoice(drop_if_longer=0)  # never speaks three of the words, whatever happens
    with pytest.raises(WordsSkippedError) as raised:
        speak_checked(
            "c002-p0010-s003-k01", TEXT, voice, listener(voice), seed=42,
            plan=RetryPlan(reseeds=1, split_sizes=(80,)),
        )  # fmt: skip
    error = raised.value
    assert isinstance(error, MissingAudioError)  # handled like any chunk without usable audio
    assert error.chunk_id == "c002-p0010-s003-k01"
    assert error.chunk_text == TEXT
    assert error.text == "Either the well was very deep, or she fell very slowly,"
    assert isinstance(error.comparison, Comparison)
    assert error.comparison.words_lost >= 2
    # Tries of the failing words: twice as part of the chunk, twice as the piece itself.
    assert error.tries == 4
    message = str(error)
    assert message.startswith("no usable audio for c002-p0010-s003-k01 ")
    assert repr(error.text) in message  # the text
    assert '"well was very" (heard nothing)' in message  # the missing words
    assert "in all 4 tries" in message


def test_no_retries_means_one_try_then_an_error() -> None:
    voice = FakeVoice(drop={0: "to look about her and"})
    with pytest.raises(WordsSkippedError):
        speak_checked(
            ID, TEXT, voice, listener(voice), seed=42, plan=RetryPlan(reseeds=0, split_sizes=())
        )
    assert len(voice.calls) == 1


def test_text_that_cant_be_checked_is_refused_before_voicing() -> None:
    voice = FakeVoice()
    with pytest.raises(UncheckableTextError):
        speak_checked(ID, "他说他会来。", voice, listener(voice), seed=1)
    assert voice.calls == []


# --- When nothing fixes it --------------------------------------------------------------


def test_an_unfixable_chunk_can_be_voiced_with_another_voice() -> None:
    ming = FakeVoice(drop_if_longer=0)  # always skips
    kokoro_calls: list[str] = []

    def kokoro(text: str) -> Path:
        kokoro_calls.append(text)
        return Path("/fake/kokoro.wav")

    result = speak_checked(
        ID, TEXT, ming, listener(ming), seed=42,
        plan=RetryPlan(split_sizes=(80,)), on_unfixable=UseOtherVoice(kokoro, voice="Kokoro"),
    )  # fmt: skip
    assert kokoro_calls == [TEXT]  # the whole chunk, in one voice
    assert result.pieces == [SpokenPiece(TEXT, Path("/fake/kokoro.wav"), None, None, "Kokoro")]
    assert isinstance(result.fallback, WordsSkippedError)  # so the caller can tell the user


def test_the_other_voice_can_be_checked_too() -> None:
    ming = FakeVoice(drop_if_longer=0)
    kokoro = FakeVoice()
    other = UseOtherVoice(lambda text: kokoro(text, 0), voice="Kokoro", listener=listener(kokoro))
    result = speak_checked(
        ID, TEXT, ming, listener(ming), seed=42, plan=RetryPlan(split_sizes=()), on_unfixable=other
    )
    (piece,) = result.pieces
    assert piece.comparison is not None and piece.comparison.words_lost == 0
    bad = FakeVoice(drop_if_longer=0)
    failing = UseOtherVoice(lambda text: bad(text, 0), voice="Kokoro", listener=listener(bad))
    with pytest.raises(WordsSkippedError):
        speak_checked(
            ID, TEXT, ming, listener(ming), seed=42, plan=RetryPlan(split_sizes=()),
            on_unfixable=failing,
        )  # fmt: skip


QUOTED_AT_80 = "He walked into the old room and looked around, said: «Москва Ленинград Киев Минск»."
QUOTED_AT_40 = (
    "It was late in the evening when the old man came home and sat down; then he said to them: "
    "«Москва Ленинград Киев»."
)


@pytest.mark.parametrize("text", [QUOTED_AT_80, QUOTED_AT_40], ids=["at 80", "at 40"])
def test_a_quote_in_another_script_is_never_split_off_on_its_own(text: str) -> None:
    """The chunk can be checked as a whole, but the quote on its own can't. When the voice
    keeps skipping words in it, a split that would leave the quote alone isn't made: the chunk
    is unfixable, and the other voice reads all of it, rather than the check giving up."""
    assert uncheckable(text) == ""
    ming = FakeVoice(say=lambda said, number: "" if "Москва" in said else said)
    kokoro_calls: list[str] = []

    def kokoro(said: str) -> Path:
        kokoro_calls.append(said)
        return Path("/fake/kokoro.wav")

    result = speak_checked(
        ID, text, ming, listener(ming), seed=42, on_unfixable=UseOtherVoice(kokoro, voice="Kokoro")
    )
    assert kokoro_calls == [text]  # the whole chunk: no sentence lost
    assert result.pieces == [SpokenPiece(text, Path("/fake/kokoro.wav"), None, None, "Kokoro")]
    assert isinstance(result.fallback, WordsSkippedError)  # so the caller tells the user
    assert all(uncheckable(said) == "" for said, _seed in ming.calls)  # never voiced unchecked

    with pytest.raises(WordsSkippedError) as raised:  # with "stop", the usual error
        speak_checked(ID, text, ming, listener(ming), seed=42)
    assert raised.value.chunk_text == text
    assert not_the_builds_fault(raised.value)


# --- The Listener's settings reach the check ----------------------------------------------


def test_the_listener_uses_its_text_prep() -> None:
    source = "It cost $5.50, No. 5 on the list."
    voice = FakeVoice()
    ears = FakeEars(voice, spelling=lambda said: source)  # writes digits, as recognisers do
    result = speak_checked(ID, PREP(source), voice, Listener(ears, prepare_heard=PREP), seed=1)
    assert result.attempts == 1
    voice = FakeVoice()
    ears = FakeEars(voice, spelling=lambda said: source)
    with pytest.raises(WordsSkippedError):
        speak_checked(ID, PREP(source), voice, Listener(ears), seed=1)


def test_the_listener_uses_its_respellings() -> None:
    text = "They met her-my-oh-nee by the river."
    voice = FakeVoice()
    ears = FakeEars(voice, spelling=lambda said: "They met Hermione by the river.")
    result = speak_checked(ID, text, voice, Listener(ears, respellings=("her-my-oh-nee",)), seed=1)
    assert result.attempts == 1
    voice = FakeVoice()
    ears = FakeEars(voice, spelling=lambda said: "They met Hermione by the river.")
    with pytest.raises(WordsSkippedError):
        speak_checked(ID, text, voice, Listener(ears), seed=1)


def test_the_listener_uses_its_rule() -> None:
    lenient = SkipRule(min_gap=99, min_total=99, min_unclear=99, whole_sentences=False,
                       every_word=False)  # fmt: skip
    voice = FakeVoice(drop={0: "to look about her and"})
    result = speak_checked(ID, TEXT, voice, Listener(FakeEars(voice), rule=lenient), seed=1)
    assert result.attempts == 1  # the lenient rule let the skip through
    voice = FakeVoice(drop={0: "to look about her and"})
    assert speak_checked(ID, TEXT, voice, listener(voice), seed=1).attempts == 2
