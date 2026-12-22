"""What eSpeak NG says for text prep's French titles, maths words and squared units.

Opt-in, like tests/test_espeak_marks.py (whose eSpeak it uses): run with ``uv run pytest -m
integration``. Phonemes only, through eSpeak's own C library: no audio, no network, no
graphics card. Before these rules eSpeak spelled "Mme." out ("M M E"), said nothing for "<"
and ">", read "sinh" as "sin", spelled "nth" ("N T H") and "cm³" ("C M three"). Each
prepared text must now sound exactly like the plain words it stands for.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from test_espeak_marks import _espeak

from tomecast.textprep import TextPrep

pytestmark = pytest.mark.integration


@pytest.fixture
def phonemes() -> Callable[[str], str]:
    found = _espeak()
    if found is None:
        pytest.skip("Tomecast's eSpeak NG isn't installed (convert a book once to get it)")
    return found


@pytest.mark.parametrize(
    ("written", "words"),
    [
        ("He met Mme. Sofronie.", "He met Madame Sofronie."),
        ("Messrs. Smith and Mlle. Dupont", "Messieurs Smith and Mademoiselle Dupont"),
        ("Mme Bovary", "Madame Bovary"),
        ("Mme. de Staël wrote.", "Madame de Staël wrote."),
        ("x > -1 and x < -2", "x greater than minus one and x less than minus two"),
        ("(p < .05)", "p less than point zero five"),
        ("a dose of <5 mg", "a dose of less than five milligrams"),
        ("x > 5 and y < 3", "x greater than five and y less than three"),
        ("if x<5 then", "if x less than five then"),
        ("a <= b", "a less than or equal to b"),
        ("\u221a(x + 1)", "the square root of x plus one"),
        ("\u221c16", "the fourth root of sixteen"),
        ("sinh x and tanh x", "hyperbolic sine x and hyperbolic tangent x"),
        ("tanh x \u2212 cosh x", "hyperbolic tangent x minus hyperbolic cosine x"),
        ("cosh\u00b2 x", "cosh squared x"),
        ("the nth time", "the enth time"),
        ("5 cm\u00b3 of water", "five centimetres cubed of water"),
        ("an area of 12 m\u00b2", "an area of twelve metres squared"),
        ("6 in.\u00b2 of board", "six inches squared of board"),
        ("3 sq. ft.", "three square feet"),
        ("if x\u00b2 < 4 then", "if x squared less than four then"),
        ("p < 5% here", "p less than five percent here"),
        ("the price < $5 here", "the price less than five dollars here"),
        ("no divisor > 1 in common", "no divisor greater than one in common"),
        ("x < \u221a2", "x less than square root two"),
        ("5 sq. miles of land", "five square miles of land"),
        ("Mme, said he.", "Madame, said he."),
        ("if 0<x<1 then", "if zero less than x less than one then"),
        (
            "cosh\u00b2 x and tanh\u00b3 x",
            "hyperbolic cosine squared x and hyperbolic tangent cubed x",
        ),
        ("mild (< 10 mg)", "mild (less than ten milligrams)"),
        ("> 65", "greater than sixty-five"),
        ("MME. BOVARY", "MADAME BOVARY"),
        ("Mme. *** was there", "Madame was there"),
        ("Children aged <3 years", "Children aged less than three years"),
        ("a dose (\u22645 mg)", "a dose (less than or equal to five milligrams)"),
        ("tanh u \u226f 1", "hyperbolic tangent u not greater than one"),
        ("if T > room temperature", "if T greater than room temperature"),
        ("18.5 < BMI < 25", "eighteen point five less than BMI less than twenty-five"),
        # A quoted line's mark, and any other sign with no amount beside it: silent.
        ("He wrote: > Will you come? Yes.", "He wrote: Will you come? Yes."),
        ("Are you sure? > Yes, I am.", "Are you sure? Yes, I am."),
        ("Choose File > Open now", "Choose File Open now"),
        ("the sinh function", "the hyperbolic sine function"),
        ("a glass of sinh t\u1ed1", "a glass of sinh to"),
        ("y = 4sinh\u00b3 x", "y equals four hyperbolic sine cubed x"),
        ("1,200 sqft of land", "one thousand two hundred square feet of land"),
        ("Stage I <3 cm", "Stage one less than three centimetres"),
        ("x > 3/2 and y < -1/2", "x greater than three halves and y less than minus one half"),
        ("\u00b3\u221a(8)", "the cube root of eight"),
    ],
)
def test_espeak_says_the_words_text_prep_means(
    phonemes: Callable[[str], str], written: str, words: str
) -> None:
    prepared = TextPrep.for_language("en").body(written)
    assert phonemes(prepared) == phonemes(words), prepared


@pytest.mark.parametrize(
    ("written", "garbled"),
    [
        ("He met Mme. Sofronie.", "ˌɛmˌɛmˈiː"),  # "M M E"
        ("Mme. de Staël wrote.", "ˌɛmˌɛmˈiː"),
        ("x > 5 and y < 3", "ˈɛks fˈaɪv"),  # "x five": the sign was silent
        ("sinh x", "sˈɪn ˈɛks"),  # "sin x"
        ("the nth time", "ˌɛntˌiːˈeɪtʃ"),  # "N T H"
        ("5 cm\u00b3 of water", "sˌiːˈɛm"),  # "C M"
        ("3 sq. ft.", "ˌɛskjˈuː"),  # "S Q"
        ("a dose (\u22645 mg)", "lˈɛs fˈaɪv"),  # "less five": "or equal to" goes after a bracket
        ("x \u226f 1", "ˈɛks wˈʌn"),  # "x one"
        ("Mme. *** was there", "ˈæstɚɹˌɪsk"),  # "asterisk asterisk asterisk"
    ],
)
def test_espeak_garbles_these_as_written(
    phonemes: Callable[[str], str], written: str, garbled: str
) -> None:
    """The measurements behind the rules: as written, eSpeak garbles each one."""
    assert garbled in phonemes(written)
    assert garbled not in phonemes(TextPrep.for_language("en").body(written))
