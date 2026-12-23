import re
import time
from itertools import cycle, pairwise, product
from pathlib import Path

import pytest

from tomecast import marks, textprep
from tomecast.book import Book, Chapter
from tomecast.chunking import chunk_paragraphs, split_sentences
from tomecast.cleanup import clean
from tomecast.convert import plan_chunks
from tomecast.pronunciations import Pronunciation, Pronunciations
from tomecast.readers import read_book
from tomecast.spoken_check import check
from tomecast.textprep import (
    PassthroughRules,
    TextPrep,
    _sentences,
    rules_for,
    titled_by_letter,
    titled_by_number,
    words_lost,
)
from tomecast.textprep_en import (
    _LENGTH_UNITS,
    _STREETS,
    _SUFFIXES,
    _TITLES,
    NOT_SENTENCE_ENDS,
    EnglishRules,
    cardinal,
    digit_words,
    ordinal,
    roman_value,
    spoken_number,
    starts_with_numeral,
    year,
)

english = EnglishRules()


def say(text: str) -> str:
    return english.body(text)


def prep_text(text: str) -> str:
    """The rules through the safety net: a rule's output that lost a word would come back
    as written."""
    return TextPrep.for_language("en").body(text)


# --- number words -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("number", "words"),
    [
        (0, "zero"),
        (7, "seven"),
        (13, "thirteen"),
        (20, "twenty"),
        (21, "twenty-one"),
        (99, "ninety-nine"),
        (100, "one hundred"),
        (101, "one hundred one"),
        (342, "three hundred forty-two"),
        (1000, "one thousand"),
        (1001, "one thousand one"),
        (12_345, "twelve thousand three hundred forty-five"),
        (1_000_000, "one million"),
        (2_500_000_003, "two billion five hundred million three"),
        (999_999_999_999_999, "nine hundred ninety-nine trillion nine hundred ninety-nine "
         "billion nine hundred ninety-nine million nine hundred ninety-nine thousand "
         "nine hundred ninety-nine"),
        (-5, "minus five"),
    ],
)  # fmt: skip
def test_cardinal(number: int, words: str) -> None:
    assert cardinal(number) == words


@pytest.mark.parametrize(
    ("number", "words"),
    [
        (1, "first"), (2, "second"), (3, "third"), (4, "fourth"), (5, "fifth"),
        (8, "eighth"), (9, "ninth"), (11, "eleventh"), (12, "twelfth"), (20, "twentieth"),
        (21, "twenty-first"), (22, "twenty-second"), (100, "one hundredth"),
        (101, "one hundred first"), (1000, "one thousandth"), (0, "zeroth"),
    ],
)  # fmt: skip
def test_ordinal(number: int, words: str) -> None:
    assert ordinal(number) == words


@pytest.mark.parametrize(
    ("number", "words"),
    [
        (1865, "eighteen sixty-five"),
        (1905, "nineteen oh five"),
        (1900, "nineteen hundred"),
        (1776, "seventeen seventy-six"),
        (1066, "ten sixty-six"),
        (1000, "one thousand"),
        (2000, "two thousand"),
        (2005, "two thousand five"),
        (2010, "twenty ten"),
        (2024, "twenty twenty-four"),
        (2100, "two thousand one hundred"),
    ],
)
def test_year(number: int, words: str) -> None:
    assert year(number) == words


def test_spoken_number_keeps_leading_zeros_and_decimals() -> None:
    assert spoken_number("007") == "zero zero seven"
    assert spoken_number("3", "14") == "three point one four"
    assert spoken_number("1,250", "5") == "one thousand two hundred fifty point five"
    assert (
        spoken_number("1" + "0" * 15)
        == "one zero zero zero zero zero zero zero zero zero zero zero zero zero zero zero"
    )
    assert digit_words("305") == "three zero five"


def test_roman_values() -> None:
    assert [roman_value(n) for n in ("I", "IV", "IX", "XIV", "XLII", "MCMXCIV")] == [
        1, 4, 9, 14, 42, 1994,
    ]  # fmt: skip


# --- numbers ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("I have 3 cats.", "I have three cats."),
        ("There were 1,250 apples.", "There were one thousand two hundred fifty apples."),
        ("It is 3.14 long.", "It is three point one four long."),
        ("Room 007.", "Room zero zero seven."),
        ("It weighs 5kg.", "It weighs five kilograms."),
        ("The temperature fell to -5 degrees.", "The temperature fell to minus five degrees."),
        ("Chapter 3.", "Chapter three."),
        ("1,2,3", "one,two,three"),
        ("100,000,000 people", "one hundred million people"),
        ("mp3 and R2-D2", "mp3 and R2-D2"),
        ("catch-22", "catch-twenty-two"),
        ("A 12345678901234567890 id", "A one two three four five six seven eight nine zero one "
         "two three four five six seven eight nine zero id"),
    ],
)  # fmt: skip
def test_cardinal_numbers(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("The 1st, 2nd, 3rd and 4th.", "The first, second, third and fourth."),
        ("The 21st of 100.", "The twenty-first of one hundred."),
        ("the 1,000th customer", "the one thousandth customer"),
        ("the 22ND floor", "the twenty-second floor"),
    ],
)
def test_ordinal_numbers(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The finding's repro (TP-20): old American ordinals.
        (
            "The 2d Regiment and the 3d Division joined the 22d Corps.",
            "The second Regiment and the third Division joined the twenty-second Corps.",
        ),
        ("the 22d and 23d Corps", "the twenty-second and twenty-third Corps"),
        ("He came 2d in the race.", "He came second in the race."),
        ("by the 43d of Elizabeth", "by the forty-third of Elizabeth"),
        ("June 22d, and Dec. 3d. He left.", "June twenty-second, and Dec. third. He left."),
        ("on the 3d. He left.", "on the third. He left."),
        # A numbered list: "1st. ... 2d. ...".
        ("1st. Against the Moors. 2d. Against the Britons.",
         "first. Against the Moors. second. Against the Britons."),
        # Only 2 and 3 were written that way: 12d and 13d are pence, and 4d isn't an ordinal.
        ("the 4d and the 12d", "the four d and the twelve d"),
        # A label stays as written, and so does three-dimensional.
        ("See Section 2d.", "See Section two d."),
        ("See Section 2d of the act.", "See Section two d of the act."),
        ("No. 3d and Article 2d", "number three d and Article two d"),
        ("a 3d model of the 2d plane", "a three d model of the two d plane"),
        ("in 3D", "in three D"),
    ],
)  # fmt: skip
def test_old_american_ordinals(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The review's repros: lowercase 2d and 3d are also two- and three-dimensional, so
        # they stay as written unless something says they are ordinals (or pence).
        ("a 2d plot and a 3d mesh, in 3d space.",
         "a two d plot and a three d mesh, in three d space."),
        ("We built it in 3d. Both 2d and 3d games.",
         "We built it in three d. Both two d and three d games."),
        ("the 3d world and the 2d sprites", "the three d world and the two d sprites"),
        ("the 2d and 3d games", "the two d and three d games"),
        ("The 3d Model is here.", "The three d Model is here."),
        ("a 3d mesh.", "a three d mesh."),
        # A placing (TP-20's "He came 2d", now with its full stop too).
        ("He came 2d.", "He came second."),
        ("He finished 3d.", "He finished third."),
        ("She placed 3d in the race.", "She placed third in the race."),
        # "the" with "of", a capitalised word, a word like "day", or the end of a clause.
        ("the 2d of June", "the second of June"),
        ("the 3d day of May", "the third day of May"),
        ("the 2d edition", "the second edition"),
        ("your letter of the 3d inst.", "your letter of the third inst."),
        ("on the 2d, he left.", "on the second, he left."),
        ("his 2d wife", "his second wife"),
        # A list of them is read together.
        ("the 2d and 3d Corps", "the second and third Corps"),
        ("the 2d, 3d and 4th Divisions", "the second, third and fourth Divisions"),
        ("June 2d and 3d were hot.", "June second and third were hot."),
        # A word nothing three-dimensional is, a capitalised word, or a word that shows it
        # stands alone, as a date does (Grant's memoirs, Gibbon's notes).
        ("the 2d corps and the 3d infantry", "the second corps and the third infantry"),
        ("On the 2d the expedition started.", "On the second the expedition started."),
        ("the 2d and fifth corps", "the second and fifth corps"),
        ("Colonel William McCandless, 2d Pennsylvania Reserves",
         "Colonel William McCandless, second Pennsylvania Reserves"),
        ("M. Guizot; 2d edition", "M. Guizot; second edition"),
        ("Hebraica. 3d part", "Hebraica. third part"),
        ("Aug. 3d", "Aug. third"),
        ("a 3d part for the printer", "a three d part for the printer"),
        ("It was a 3d print, and it cost 3d.", "It was a three d print, and it cost threepence."),
        # 22d, 23d and 43d are only ever ordinals.
        ("the 23d and 33d.", "the twenty-third and thirty-third."),
        # Pence, with a price word or other old money nearby, but not before a word it
        # describes, and not a decade before them.
        ("It cost him 3d.", "It cost him threepence."),
        ("He paid 3d for it, and 2d a pound.", "He paid threepence for it, and twopence a pound."),
        ("It cost 3d, then 2d.", "It cost threepence, then twopence."),
        ("They paid 3d artists well.", "They paid three d artists well."),
        ("In the 90s 3d movies were popular.", "In the nineties three d movies were popular."),
        ("in his 20s 2d art paid.", "in his twenties two d art paid."),
        ("It cost 1s. and 2d. more.", "It cost one shilling and twopence more."),
        ("He paid 6d. and came 2d.", "He paid sixpence and came second."),
    ],
)  # fmt: skip
def test_lowercase_2d_and_3d_need_a_sign_they_are_ordinals(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("1/2 cup", "one half cup"),
        ("3/4 mile", "three quarters mile"),
        ("2/3 full", "two thirds full"),
        ("1/4 of it", "one quarter of it"),
        ("5/8 inch", "five eighths inch"),
        ("1 1/2 hours", "one and a half hours"),
        ("2 3/4 hours", "two and three quarters hours"),
        ("½ and 2½", "one half and two and a half"),
        ("on 12/25", "on December twenty-fifth"),
        ("on 12/25/2020.", "on December twenty-fifth, twenty twenty."),
        ("5/12 was", "May twelfth was"),
        ("24/7 and 13/45", "twenty-four slash seven and thirteen slash forty-five"),
        ("1/2/3", "one slash two slash three"),
    ],
)
def test_fractions(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("pages 5-7", "pages five to seven"),
        ("ages 10–12", "ages ten to twelve"),
        ("score 3-1", "score three-one"),
        ("1,000-2,000 men", "one thousand to two thousand men"),
        ("Call 555-1234 now", "Call five five five, one two three four now"),
        ("Call (555) 123-4567.", "Call five five five, one two three, four five six seven."),
    ],
)
def test_ranges_and_phone_numbers(written: str, spoken: str) -> None:
    assert say(written) == spoken


# A denominator of 11 to 64 also makes a month/day date (5/12 is May 12th), so it was always
# read as one: "Drill a 7/16 inch hole" was "Drill a July sixteenth inch hole" (TP-04).
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        (
            "Drill a 7/16 inch hole; about 5/12 of the land was sold; only 1/16 of the votes.",
            "Drill a seven sixteenths inch hole; about five twelfths of the land was sold; only "
            "one sixteenth of the votes.",
        ),
        ("He owned 11/12 of the shares.", "He owned eleven twelfths of the shares."),
        ("It was 2/11 of the total.", "It was two elevenths of the total."),
        ("Use a 3/16 bit and a 5/32 bit.",
         "Use a three sixteenths bit and a five thirty-seconds bit."),
        ("a 7/16-inch hole", "a seven sixteenths-inch hole"),
        ("7/16 in. thick", "seven sixteenths inch thick"),  # the units step says "in." too
        ("cut 3/16 deep", "cut three sixteenths deep"),
        ("Bits: 3/16, 5/16, 7/16.", "Bits: three sixteenths, five sixteenths, seven sixteenths."),
        ("x = 5/13", "x = five thirteenths"),
        ("1/100 of a second", "one one hundredth of a second"),
        ("6 9/13 and 4 7/12 and 6 10/32", "six and nine thirteenths and four and seven twelfths "
         "and six and ten thirty-seconds"),
        # "of" or a unit after it still makes a fraction after "than" or "over".
        ("more than 5/12 of the land", "more than five twelfths of the land"),
        ("over 11/12 of the votes", "over eleven twelfths of the votes"),
        ("under 3/16", "under three sixteenths"),
        # A unit outweighs a word like "on"; and 13/16 or 5/32 can't be dates.
        ("on 3/16 inch plywood", "on three sixteenths inch plywood"),
        ("on 13/16", "on thirteen sixteenths"),
        ("since 5/32 of it", "since five thirty-seconds of it"),
    ],
)  # fmt: skip
def test_bigger_denominators_are_fractions_where_the_context_says_so(
    written: str, spoken: str
) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("12/25", "December twenty-fifth"),
        ("on 12/25", "on December twenty-fifth"),
        ("5/12 was", "May twelfth was"),
        ("on 3/16 we left", "on March sixteenth we left"),
        ("Monday, 3/16", "Monday, March sixteenth"),
        ("since 11/12", "since November twelfth"),
        ("13/45", "thirteen slash forty-five"),
        ("Exposure 1/125 at f/8.", "Exposure one slash one hundred twenty-five at f/8."),
        ("a 1/125 chance", "a one slash one hundred twenty-five chance"),
        # A word like "on" before it outweighs "of" after it, and words that often come
        # before a date too ("than", "around") don't make it a fraction.
        ("On 12/25 of that year we married.", "On December twenty-fifth of that year we married."),
        ("no later than 11/30 this year", "no later than November thirtieth this year"),
        ("We meet around 12/25 every year.", "We meet around December twenty-fifth every year."),
        ("over 12/25 and under 11/30", "over December twenty-fifth and under November thirtieth"),
        ("just 12/25", "just December twenty-fifth"),
        ("Born 11/16 in the city, died 3/16.", "Born November sixteenth in the city, died March "
         "sixteenth."),
    ],
)  # fmt: skip
def test_without_that_context_a_bigger_denominator_reads_as_before(
    written: str, spoken: str
) -> None:
    assert say(written) == spoken


# Project Gutenberg writes 1½ as 1-1/2: it was "one-one half" (TP-06).
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        (
            "Add 1-1/2 oz. of salt and boil for 4-1/2 hours.",
            "Add one and a half ounces of salt and boil for four and a half hours.",
        ),
        ("7-1/2 to 11", "seven and a half to eleven"),
        ("2-3/4 inches", "two and three quarters inches"),
        ("1-1/4 hour", "one and one quarter hour"),
        ("a 3-1/2-inch pipe", "a three and a half-inch pipe"),
        ("4-7/16 inches", "four and seven sixteenths inches"),
        ("pages 5-7", "pages five to seven"),
        ("score 3-1", "score three-one"),
    ],
)
def test_mixed_fractions_written_with_a_hyphen(written: str, spoken: str) -> None:
    assert say(written) == spoken


# The PDF reader writes a stacked fraction with the fraction slash (U+2044). Written "3/2" or
# "11/16", an improper fraction or one over more than 10 read as a date: "x is March second".
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("so that x is 3\u20442, and y is 11\u204416,", "so that x is three halves, and y is "
         "eleven sixteenths,"),
        ("y = x\u2212 3\u20442 and \u03b8\u2212 5\u20443, \u03b8\u2212 6\u20445",
         "y = x\u2212 three halves and \u03b8\u2212 five thirds, \u03b8\u2212 six fifths"),
        ("= 7\u20443 and I = 4\u20443", "= seven thirds and I = four thirds"),
        ("on 3\u204416 and 12\u204425", "on three sixteenths and twelve twenty-fifths"),
        ("the 1\u204430 th of a right angle", "the one thirtieth of a right angle"),
        ("the 1\u204430th part, 2\u20445ths", "the one thirtieth part, two fifths"),
        ("1\u2044100 of a second, 1\u20441000", "one one hundredth of a second, one one "
         "thousandth"),
        # "over" reads better for a big denominator, 0 or 1, and a big improper fraction.
        ("355\u2044113, 5\u20441 and 0\u20440", "three hundred fifty-five over one hundred "
         "thirteen, five over one and zero over zero"),
        ("200\u20444 = 50\u20441, 24\u20447", "two hundred over four = fifty over one, "
         "twenty-four over seven"),
        # A whole number and a space before it: a mixed fraction.
        ("3 1\u20442 feet and 3 10\u204471", "three and a half feet and three and ten "
         "seventy-firsts"),
        ("2 125\u2044128", "two and one hundred twenty-five over one hundred twenty-eight"),
        ("3 7\u20443", "three seven thirds"),
        # ...but not an inverse cosine, an exponent, money, a number grouped with spaces, or
        # before a letter the fraction is stuck to.
        ("cos\u22121 11\u204416", "cos\u2212one eleven sixteenths"),
        ("sinh^2 1\u20442u", "hyperbolic sine squared one half u"),
        ("$3 1\u20442", "three dollars one half"),
        ("10 000 1\u20442", "ten thousand one half"),
        ("dx 27 1\u20442x^3 + 1\u20444x^6.", "dx twenty-seven one half x cubed + one quarter x "
         "to the power of six."),
        ("1\u20442n(n+1) and 4\u20443\u03c0r", "one half n(n+one) and four thirds \u03c0r"),
    ],
)  # fmt: skip
def test_a_fraction_with_the_fraction_slash_is_never_a_date(written: str, spoken: str) -> None:
    assert say(written) == spoken
    assert "\u2044" not in say(written)


# The PDF reader writes an exponent with "^" ("10\u2076" as "10^6", "p\u00b3/27" as "p^3/27").
# eSpeak doesn't say "^", so a power is said in words: 2 is "squared", 3 "cubed" and any other
# number "to the power of". One before a slash reads as before ("p^3/27" is "p^three slash
# twenty-seven"), and starts no date or fraction: it was "p^March twenty-seventh".
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("The flat measured 10^6 square inches", "The flat measured ten to the power of six "
         "square inches"),
        ("if y = x^2 then", "if y = x squared then"),
        ("AB^2 = AC^2 + BC^2, and (a + b)^2 is", "AB squared = AC squared + BC squared, and "
         "(a + b) squared is"),
        ("d^2y and 3^4 cents", "d squared y and three to the power of four cents"),
        ("R = p^3/27 + q^2/4 is", "R = p^three slash twenty-seven + q^two slash four is"),
        ("the sum is \u03c0^2/6", "the sum is \u03c0^two slash six"),
        ("x^2 1/2 and x^1/2", "x squared one half and x^one slash two"),
    ],
)  # fmt: skip
def test_an_exponent_written_with_a_caret_reads_its_numbers(written: str, spoken: str) -> None:
    assert say(written) == spoken


def _prepared_and_kept(written: str) -> str:
    """``written`` through the rules and the safety net, which must keep every word."""
    prepared = TextPrep.for_language("en").body(written)
    assert words_lost(written, prepared, english.consumed_words, english.bare_abbreviations) == []
    return prepared


# eSpeak says nothing for "^" or a superscript minus, and reads superscript digits as a number
# of their own: "x^2" sounded "x two", "10^6 square inches" "ten six square inches", and
# "10⁻⁶" just "ten". A power is said in words: 2 is "squared", 3 "cubed", and any other
# number "to the power of".
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Let x^2 be large.", "Let x squared be large."),
        ("It covers 10^6 square inches.", "It covers ten to the power of six square inches."),
        ("cos^2 u + sinh^3 u and f^2(x)", "cos squared u + hyperbolic sine cubed u and f "
         "squared (x)"),
        ("(x + iy)^4 and (x − x^2)^1 dx", "(x + iy) to the power of four and (x − x "
         "squared) to the power of one dx"),
        ("For h = 2^0, 2^1, 2^10", "For h = two to the power of zero, two to the power of one, "
         "two to the power of ten"),
        ("a size of 10^-6 m", "a size of ten to the power of minus six m"),
        # Superscript digits after a number, a letter on its own or a closing bracket.
        ("It was 10⁶ wide.", "It was ten to the power of six wide."),
        ("x² + y² = r²", "x squared + y squared = r squared"),
        ("then 2x³, (a + b)² and [x]⁴", "then two x cubed, (a + b) squared and "
         "[x] to the power of four"),
        ("so (2πr)² and ((a + b)c)³", "so (two πr) squared and ((a + b)c) cubed"),
        # A superscript minus: eSpeak dropped it and the digits after it.
        ("a size of 10⁻⁶ m", "a size of ten to the power of minus six m"),
        ("at 9.8 ms⁻² and s⁻¹", "at nine point eight ms to the power of "
         "minus two and s to the power of minus one"),
    ],
)  # fmt: skip
def test_a_power_is_said_in_words(written: str, spoken: str) -> None:
    assert _prepared_and_kept(written) == spoken


# What may be a note marker reads as before. A year and its note in a book whose notes are at
# the back (the trade-off the PDF reader makes, docs/architecture.md section 1): "1905¹"
# stays "one thousand nine hundred five¹", never "to the power of one". Superscripts after
# a word are a marker too, and a power of one after a word ("USA^1"). Before a slash, an ion's
# sign or a fraction's subscripts, and "^" before letters, are left alone as well.
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("In 1905¹ the war", "In one thousand nine hundred five¹ the war"),
        ("In 1905^1 the war", "In nineteen oh five^one the war"),
        ("the treaty (1905)¹ said", "the treaty (one thousand nine hundred five)¹ said"),
        ("Paris¹ was", "Paris¹ was"),
        ("πr² is", "πr² is"),
        ("as I² said, it's¹ so", "as I² said, it's¹ so"),
        ("the USA^1 and", "the USA^one and"),
        ("an O²⁻ ion", "an O²⁻ ion"),
        ("Average 1 1 3¹/³", "Average one one three¹/³"),
        ("y^e King and M^{rs} Bennet", "y^e King and M^{rs} Bennet"),
        # A superscript one is a note marker ("page 45¹"), and so is a raised number after
        # brackets with a word in them; a minus is never a marker's.
        ("See page 45¹ for it.", "See page forty-five¹ for it."),
        ("As he wrote (in his diary)¹ the war", "As he wrote (in his diary)¹ the war"),
        ("(see above)² and [sic]³", "(see above)² and [sic]³"),
        ("10¹ and 10⁻¹", "ten¹ and ten to the power of minus one"),
        # "^" after a full stop is a power only after a unit ("3 m.^2"): after "Mr." or
        # "etc." it reads as before.
        ("See etc.^2 and Mr.^2 here.", "See et cetera^two and Mister^two here."),
        ("The U.S.^2 is big.", "The U.S.^two is big."),
    ],
)  # fmt: skip
def test_a_raised_number_that_may_be_a_note_reads_as_before(written: str, spoken: str) -> None:
    assert _prepared_and_kept(written) == spoken


# The guards after an exponent look past all of it. A two-digit power before a slash, a
# decimal point or a comma and digits used to give back digits until a guard let it through:
# "x^13/2" became "x to the power of one March second", and "10^23.5" "ten squared three
# point five". Now the whole exponent reads as before, and a slash after "^-" is no date.
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("The rate was 3 × 10^10/s.", "The rate was three × ten^ten/s."),
        ("Then p^12/27 is small.", "Then p^twelve slash twenty-seven is small."),
        ("Take x^13/2 here.", "Take x^thirteen slash two here."),
        ("Take 10^12/5 here.", "Take ten^twelve slash five here."),
        ("The value 10^23.5 is large.", "The value ten^twenty-three point five is large."),
        ("Let y = x^10.5 now.", "Let y = x^ten point five now."),
        ("The 2^10,000 ways.", "The two^ten thousand ways."),
        ("The values 2^10,2^11", "The values two^ten,two to the power of eleven"),
        ("x^-12/3 and x^−3/2", "x^-twelve slash three and x^−three slash two"),
        ("A density of 10¹²/cm³", "A density of ten¹²/cm³"),
        ("Take x¹³/² here.", "Take x¹³/² here."),
        ("Take 2⁶⁴.5 here.", "Take two⁶⁴.five here."),
        # A whole exponent with nothing after it is still said.
        ("It was 10¹² wide, 2^10 = 1024.", "It was ten to the power of twelve wide, two to "
         "the power of ten = one thousand twenty-four."),
    ],
)  # fmt: skip
def test_a_long_exponent_is_never_split(written: str, spoken: str) -> None:
    assert _prepared_and_kept(written) == spoken


# A three-digit and a four-digit number joined by a hyphen were always a phone number, so a
# range was read digit by digit: "five zero zero, one zero zero zero feet" (TP-05).
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        (
            "The river is 500-1000 feet wide; the Viking age, 793-1066, was violent.",
            "The river is five hundred to one thousand feet wide; the Viking age, seven hundred "
            "ninety-three to one thousand sixty-six, was violent.",
        ),
        ("Between 300-1200 men were lost.",
         "Between three hundred to one thousand two hundred men were lost."),
        ("A range of 100-1000 pages.", "A range of one hundred to one thousand pages."),
        ("From 999-1001 there was peace.",
         "From nine hundred ninety-nine to one thousand one there was peace."),
        ("A 200-1000 mm lens.", "A two hundred to one thousand millimetre lens."),
        ("a call for 300-1200 volunteers", "a call for three hundred to one thousand two hundred "
         "volunteers"),
        ("the number of men, 500-1000,", "the number of men, five hundred to one thousand,"),
        # Before a word like "men" it's a count, even after "number".
        ("Their number was 500-1000 men.",
         "Their number was five hundred to one thousand men."),
        ("the number, 300-1200 soldiers,",
         "the number, three hundred to one thousand two hundred soldiers,"),
    ],
)  # fmt: skip
def test_a_range_is_not_a_phone_number(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Call 555-1234 now", "Call five five five, one two three four now"),
        ("call me at 555-1234.", "call me at five five five, one two three four."),
        ("Tel. 555-1234", "Tel. five five five, one two three four"),
        ("Phone: 555-1234", "Phone: five five five, one two three four"),
        ("his number was 555-1234", "his number was five five five, one two three four"),
        ("dial 555-1234", "dial five five five, one two three four"),
        ("Call 555-1234 or 555-5678.",
         "Call five five five, one two three four or five five five, five six seven eight."),
        ("(555) 123-4567 or 555-1234",
         "five five five, one two three, four five six seven or five five five, one two three "
         "four"),
        ("It was 555-0123.", "It was five five five, zero one two three."),
        ("Call (555) 123-4567.", "Call five five five, one two three, four five six seven."),
        ("Reach me at 555-1234 tonight.", "Reach me at five five five, one two three four "
         "tonight."),
        ("Write to us at 555-1234.", "Write to us at five five five, one two three four."),
    ],
)  # fmt: skip
def test_phone_numbers_are_still_read_digit_by_digit(written: str, spoken: str) -> None:
    assert say(written) == spoken


# TP-21: "10 000" was "ten zero zero zero", "2/3rds" "two/3rds" and "1,00,000"
# "one,zero zero zero zero zero". (Its dotted and day-first dates belong to the date rules.)
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("The 10 000 men.", "The ten thousand men."),
        ("The 10 000 men.", "The ten thousand men."),
        ("The 10 000 men.", "The ten thousand men."),
        ("The 10 000 men.", "The ten thousand men."),
        ("about 1 250 000 people", "about one million two hundred fifty thousand people"),
        ("10 000 men marched.", "ten thousand men marched."),
        ("from 10 000 to 20 000", "from ten thousand to twenty thousand"),
        ("10 000-20 000 men", "ten thousand to twenty thousand men"),
        ("2 500 - 3 000 men", "two thousand five hundred to three thousand men"),
        ("1 100 000 men", "one million one hundred thousand men"),
        # After a month, a group that starts with 0 can't be a year.
        ("In May 10 000 men marched.", "In May ten thousand men marched."),
        ("He paid $10 000 for it.", "He paid ten thousand dollars for it."),
        ("10 000–20 000 men", "ten thousand to twenty thousand men"),
        ("It fell to -10 000 metres.", "It fell to minus ten thousand metres."),
        ("A population of 1,00,000.", "A population of one hundred thousand."),
        ("12,34,567 rupees", "one million two hundred thirty-four thousand five hundred "
         "sixty-seven rupees"),
        ("Eat 2/3rds of it.", "Eat two thirds of it."),
        ("1/4th of it", "one quarter of it"),
        ("3/16ths of an inch", "three sixteenths of an inch"),
        ("2 2/3rds cups", "two and two thirds cups"),
    ],
)  # fmt: skip
def test_other_ways_of_writing_numbers(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # A footnote mark and its note's number after a full stop are two numbers.
        ("along the Roman roads. 89 891 The use",
         "along the Roman roads. eighty-nine eight hundred ninety-one The use"),
        ("5 100-yard dashes", "five one hundred-yard dashes"),
        ("1,2,3", "one,two,three"),
        ("100,000,000 people", "one hundred million people"),
        # More groups than the trillions: a table of numbers, not one number.
        ("Row: 101 202 303 404 505 606.", "Row: one hundred one two hundred two three hundred "
         "three four hundred four five hundred five six hundred six."),
        # From Milman's edition of Gibbon (Gutenberg #25717): a date and its year...
        ("of Yesdegird dates from his accession, June 16 632.",
         "of Yesdegird dates from his accession, June sixteenth six hundred thirty-two."),
        # ...two page ranges...
        ("in his Pindar, vol. ii. p. 86-96 243-248]",
         "in his Pindar, volume two, page eighty-six to ninety-six two hundred forty-three to "
         "two hundred forty-eight]"),
        # ...and footnote marks after a comma, a colon, a semicolon or a word.
        ("first Christians of Jerusalem, 3 311 they resigned",
         "first Christians of Jerusalem, three three hundred eleven they resigned"),
        ("duke of Trebizond: 21 211 his birth", "duke of Trebizond: twenty-one two hundred eleven "
         "his birth"),
        ("the son of Othman: 42 421 he subdued", "the son of Othman: forty-two four hundred "
         "twenty-one he subdued"),
        ("the Roman Cæsar 58 581 But the strength", "the Roman Cæsar fifty-eight five hundred "
         "eighty-one But the strength"),
        ("under its outworks; 43 431 the theatres", "under its outworks; forty-three four hundred "
         "thirty-one the theatres"),
        # Numbers counted one by one.
        ("Rooms 101 102 103 were let.",
         "Rooms one hundred one one hundred two one hundred three were let."),
        ("pages 650 651", "pages six hundred fifty six hundred fifty-one"),
    ],
)  # fmt: skip
def test_numbers_that_only_look_grouped_stay_apart(written: str, spoken: str) -> None:
    assert say(written) == spoken


def _prepared_whole(written: str) -> str:
    """The text prep of ``written``, checked to lose no word: the safety net didn't have to
    step in, and every word of ``written`` is still there."""
    prepared = TextPrep.for_language("en").body(written)
    assert prepared == say(written)  # the safety net left the rules' result alone
    assert words_lost(written, prepared, english.consumed_words) == []
    return prepared


# Numbers that were half read, leaving digits and marks for the voice (F15).
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # Midnight at the end of the day.
        ("It was 24:00 exactly.", "It was twenty-four hundred exactly."),
        # Numbers joined by full stops: a version or a section number...
        ("Version 2.3.4 is out.", "Version two point three point four is out."),
        ("See section 4.2.1 above.", "See section four point two point one above."),
        ("Version 2.3.4. Next.", "Version two point three point four. Next."),
        ("He saw 3.14.15 there.", "He saw three point fourteen point fifteen there."),
        ("1.10.2", "one point ten point two"),
        ("2.0.0", "two point zero point zero"),
        # ...or thousands, grouped the European way.
        ("1.000.000 people", "one million people"),
        ("12.345.678",
         "twelve million three hundred forty-five thousand six hundred seventy-eight"),
        ("1.000.000.000", "one billion"),
        # Four numbers up to 255 are a network address, not thousands.
        ("at 192.168.100.200 today",
         "at one hundred ninety-two point one hundred sixty-eight point one hundred point "
         "two hundred today"),
        ("10.0.0.1", "ten point zero point zero point one"),
        # Two numbers are still a decimal.
        ("3.14", "three point one four"),
        # Three numbers or more joined by hyphens are no range.
        ("He saw 1-2-3 there.", "He saw one-two-three there."),
        ("1 - 2 - 3", "one - two - three"),
        ("1–2–3", "one–two–three"),
        ("12-25-2020", "twelve-twenty-five-two thousand twenty"),
        # Two are, as before.
        ("5-7 men", "five to seven men"),
        ("pp. 12-15", "pages twelve to fifteen"),
    ],
)  # fmt: skip
def test_chains_of_numbers_are_said_whole(written: str, spoken: str) -> None:
    prepared = _prepared_whole(written)
    assert prepared == spoken
    assert not re.search(r"\d", prepared)


# F2: characters eSpeak has no reading for, so the voice skipped them without a sound.
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("⅐", "one seventh"),
        ("⅑", "one ninth"),
        ("⅒", "one tenth"),
        ("⅕", "one fifth"),
        ("⅖", "two fifths"),
        ("⅗", "three fifths"),
        ("⅘", "four fifths"),
        ("⅙", "one sixth"),
        ("⅚", "five sixths"),
        ("↉", "zero thirds"),
        ("1⅕ cups", "one and one fifth cups"),
        ("2 ⅚ miles", "two and five sixths miles"),
        ("1,000½", "one thousand and a half"),
        ("R2½", "R2 one half"),
        ("4½d.", "four and a half pence."),  # old money: pence with a fraction always are
        # An ordinal ending after it is dropped, as after 2/3rds: The Wealth of Nations (#3300).
        ("four s. ⅘ths of our present money", "four s. four fifths of our present money"),
        ("⅓rd of it", "one third of it"),
        ("½the", "one half the"),
    ],
)
def test_every_vulgar_fraction_is_said(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        (
            "Add ⅙ cup of sugar, 1⅕ cups of flour, then do step ① and step ⑵ twice.",
            "Add one sixth cup of sugar, one and one fifth cups of flour, then do step one and "
            "step two twice.",
        ),
        ("①②③", "one two three"),
        ("⑳, ⒇ and ⒛", "twenty, twenty and twenty"),
        ("❶ ➀ ➊ ➓ ⓫ ⓴ ⓵ ⓾ ⓿ ⓪ ㉑ ㊿", "one one one ten eleven twenty one ten zero zero "
         "twenty-one fifty"),
        ("steps ①-③", "steps one to three"),
        ("step⑵", "step two"),
    ],
)  # fmt: skip
def test_enclosed_numbers_are_said(written: str, spoken: str) -> None:
    assert say(written) == spoken


def test_a_range_of_enclosed_numbers_is_said_through_the_whole_text_prep() -> None:
    # The no-word-lost check counts letters joined to a word by a hyphen ("x-ray"). A number
    # in a circle isn't a letter, so "①-③" becoming "one to three" loses nothing.
    assert words_lost("steps ①-③ and ⑴-⑶", "steps one to three and one to three") == []
    prepared = TextPrep.for_language("en").body("Do steps ①-③, then ⑴-⑶ and ❶-❸.")
    assert prepared == "Do steps one to three, then one to three and one to three."
    assert words_lost("an x-ray", "an ten-ray") == ["x"]  # a joined letter still counts


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("It was 5℃, or 41℉.", "It was five degrees Celsius, or forty-one degrees Fahrenheit."),
        ("It fell to -5 ℃.", "It fell to minus five degrees Celsius."),
        ("He was 5′ 10″ tall.", "He was five feet ten inches tall."),
        ("He was 5′10″ tall.", "He was five feet ten inches tall."),
        ("a 1′ rule and a 1″ nail", "a one foot rule and a one inch nail"),
        # Less than one inch is said "inch": "a five-sixteenths-inch bolt".
        ("a 5/16″ bolt", "a five sixteenths inch bolt"),
        ("a ½″ pipe", "a one half inch pipe"),
        ("a 1½″ pipe", "a one and a half inches pipe"),
        ("2½″ of rain", "two and a half inches of rain"),
        # The second number of a size may follow its "x".
        ("He measured 3″x5″ cards.", "He measured three inches x five inches cards."),
        ("3″ × 5″ cards", "three inches × five inches cards"),
        ("at 40° 30′ 15″ N", "at forty° thirty minutes fifteen seconds N"),
        ("at 51° 1′ N", "at fifty-one° one minute N"),
        # A prime before a letter is an apostrophe, not feet.
        ("the 5′s", "the five′s"),
    ],
)
def test_degree_signs_and_primes_are_said(written: str, spoken: str) -> None:
    assert say(written) == spoken


# A prime after a letter is read "prime": eSpeak said nothing for it, so "f\u2032(x)" was "f x".
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Then f′(x) grows.", "Then f prime (x) grows."),
        ("Take f″(x) next.", "Take f double prime (x) next."),
        ("u^2f″(0) + u^3f‴(0)", "u squared f double prime (zero) + u cubed f triple "
         "prime (zero)"),
        ("f′′(x)", "f double prime (x)"),
        ("so y′ = x tan α, θ′ and x′, y′.", "so y prime = x tan "
         "α, θ prime and x prime, y prime."),
        ("Let P′T′ = c, and OQ′ be", "Let P prime T prime = c, and OQ prime be"),
        # An apostrophe, not a prime: before a letter, after a longer word, or eliding one.
        ("O′Brien said", "O′Brien said"),
        ("the boys′ toys", "the boys′ toys"),
        ("o′ the night", "o′ the night"),
        ("the angle AB′R", "the angle AB′R"),
        ("f′′′′(x)", "f′′′′(x)"),
        # A prime as a quotation mark around a letter.
        ("rock ′n′ roll and the letter ′x′ is", "rock ′n′ roll and the letter ′x′ is"),
        # An "a" is primed, as in Euclid, which is far more common than the Scots "a" (all)
        # written with a prime.
        ("Then a′ is greater than c′, so a′ = 2a", "Then a prime is greater than c prime, so "
         "a prime = two a"),
    ],
)  # fmt: skip
def test_a_prime_after_a_letter_is_said(written: str, spoken: str) -> None:
    assert _prepared_and_kept(written) == spoken


_UNSPEAKABLE = "⅐⅑⅒⅕⅖⅗⅘⅙⅚↉①⑳⑴⒇⒈⒛❶➓⓫⓿℃℉"


def test_no_unspeakable_number_character_reaches_the_voice() -> None:
    for character in _UNSPEAKABLE:
        written = f"Take 3{character} and {character} more."
        prepared = TextPrep.for_language("en").body(written)
        assert character not in prepared, (written, prepared)
        assert not any(c.isdigit() for c in prepared), (written, prepared)


# --- years, dates and times ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("In 1865 the war ended.", "In eighteen sixty-five the war ended."),
        ("Since 1998 it grew.", "Since nineteen ninety-eight it grew."),
        ("It was built in 1905.", "It was built in nineteen oh five."),
        ("The War of 1812.", "The War of eighteen twelve."),
        ("He died in 44 BC.", "He died in forty-four BC."),
        ("In 1066 AD, they came.", "In ten sixty-six AD, they came."),
        ("From 1914 to 1918.", "From nineteen fourteen to nineteen eighteen."),
        (
            "Between 1914 and 1918 it raged.",
            "Between nineteen fourteen and nineteen eighteen it raged.",
        ),
        ("The war of 1914-1918.", "The war of nineteen fourteen to nineteen eighteen."),
        ("1914-18 was long", "nineteen fourteen to eighteen was long"),
        ("1900-05", "nineteen hundred to oh five"),
        # Not years: quantities.
        ("In 1500 men marched.", "In one thousand five hundred men marched."),
        ("There were 1865 cats.", "There were one thousand eight hundred sixty-five cats."),
        ("The 1960s and the '60s.", "The nineteen sixties and the sixties."),
        ("In the 1900s and 2000s.", "In the nineteen hundreds and two thousands."),
        ("the 1880s", "the eighteen eighties"),
    ],
)  # fmt: skip
def test_years(written: str, spoken: str) -> None:
    assert say(written) == spoken


# Years in clear year places that were read as plain numbers (the 0.3.0 bug sweep, TP-16 and
# EPUB-19).
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # A month, a comma and a year, as older books write it.
        ("In July, 1776, the colonies declared independence.",
         "In July, seventeen seventy-six, the colonies declared independence."),
        ("Dated London, March, 1850.", "Dated London, March, eighteen fifty."),
        ("Sept., 1862", "September, eighteen sixty-two"),
        # Every year of a list, not only the first.
        ("It was published in 1859 and revised in 1860, 1861, and 1872.",
         "It was published in eighteen fifty-nine and revised in eighteen sixty, "
         "eighteen sixty-one, and eighteen seventy-two."),
        ("in 1860, 1861 and 1862", "in eighteen sixty, eighteen sixty-one and eighteen sixty-two"),
        # "... of 1860" after an election, a census, an edition and the like.
        ("The election of 1860 was decisive.", "The election of eighteen sixty was decisive."),
        ("The census of 1850 counted them.", "The census of eighteen fifty counted them."),
        ("The editions of 1859 and 1860 differ.",
         "The editions of eighteen fifty-nine and eighteen sixty differ."),
        ("the Great Exhibition of 1851", "the Great Exhibition of eighteen fifty-one"),
        # A year that names the thing after it.
        ("The 1860 election.", "The eighteen sixty election."),
        ("In the 1914 war.", "In the nineteen fourteen war."),
        ("the 1850 census", "the eighteen fifty census"),
        # AD before the year, and an era said as letters after it.
        ("A.D. 1066", "eh dee ten sixty-six"),
        ("AD 1066", "AD ten sixty-six"),
        ("In AD 1066 they came.", "In AD ten sixty-six they came."),
        ("Anno Domini 1066", "Anno Domini ten sixty-six"),
        ("1066 A.D.", "ten sixty-six eh dee."),
        ("1500 B.C.", "fifteen hundred bee see."),
        # A title page's year.
        ("[Copyright 1894 by George Allen.]", "[Copyright eighteen ninety-four by George Allen.]"),
        ("Copyright, 1894, by Harper & Brothers.",
         "Copyright, eighteen ninety-four, by Harper and Brothers."),
        ("COPYRIGHT 1894", "COPYRIGHT eighteen ninety-four"),
        ("© 1894 Harper", "© eighteen ninety-four Harper"),
        ("Published 1894.", "Published eighteen ninety-four."),
        ("A letter dated 1850.", "A letter dated eighteen fifty."),
        # A dateline closing a letter or a preface.
        ("London, 1888", "London, eighteen eighty-eight"),
        ("London, 1888.", "London, eighteen eighty-eight."),
        ("New York, N.Y., 1888.", "New York, N.Y., eighteen eighty-eight."),
        # Still counts, not years.
        ("In May 1500 men marched.", "In May one thousand five hundred men marched."),
        ("In May, 1500 men marched.", "In May, one thousand five hundred men marched."),
        ("in 1860, 1500 horses died",
         "in eighteen sixty, one thousand five hundred horses died"),
        ("in 1860, 1870 men enlisted",
         "in eighteen sixty, one thousand eight hundred seventy men enlisted"),
        ("the 1500 horses", "the one thousand five hundred horses"),
        ("the 1500 men", "the one thousand five hundred men"),
        ("the 1500 who stayed", "the one thousand five hundred who stayed"),
        ("the 1500 or so", "the one thousand five hundred or so"),
        ("Of the 1500, few lived.", "Of the one thousand five hundred, few lived."),
        ("He published 1236 articles.",
         "He published one thousand two hundred thirty-six articles."),
        ("He counted the men, 1888.",
         "He counted the men, one thousand eight hundred eighty-eight."),
        ("The census of 1500 people.", "The census of one thousand five hundred people."),
        # An index: page numbers after "the" and at the end of a run of them.
        ("Almond, the 1219 Bitter 1220 Cake 1752",
         "Almond, the one thousand two hundred nineteen Bitter one thousand two hundred twenty "
         "Cake one thousand seven hundred fifty-two"),
        ("Yeast 1220, Zest, 1234",
         "Yeast one thousand two hundred twenty, Zest, one thousand two hundred thirty-four"),
        # A year that runs into a decimal is no year.
        ("February, 1637.8", "February, one thousand six hundred thirty-seven point eight"),
        # The words linking two years still link them before a count word.
        ("Between 1914 and 1918 men died.",
         "Between nineteen fourteen and nineteen eighteen men died."),
        # A word for more than one thing without an "s" follows a count too.
        ("the 1234 sheep grazed.", "the one thousand two hundred thirty-four sheep grazed."),
        ("the 1860 sheep", "the one thousand eight hundred sixty sheep"),
        ("the 1500 cattle", "the one thousand five hundred cattle"),
        ("In 1850, 1900 sheep died.",
         "In eighteen fifty, one thousand nine hundred sheep died."),
        ("In 1850, 1900 horses died.",
         "In eighteen fifty, one thousand nine hundred horses died."),
        # A word that ends in "s" but is no plural doesn't make a count.
        ("Copyright 1894 was renewed.", "Copyright eighteen ninety-four was renewed."),
        ("Published 1894 as a serial.", "Published eighteen ninety-four as a serial."),
        ("In 1860, 1861 was a hard year.",
         "In eighteen sixty, eighteen sixty-one was a hard year."),
    ],
)  # fmt: skip
def test_a_year_in_a_clear_year_place_is_a_year(written: str, spoken: str) -> None:
    assert _prepared_whole(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("4 July 1776", "the fourth of July, seventeen seventy-six"),
        ("on 4th July 1776.", "on the fourth of July, seventeen seventy-six."),
        ("3 March", "the third of March"),
        ("July 4, 1776", "July fourth, seventeen seventy-six"),
        ("July 4", "July fourth"),
        ("July 4th, 1776, was", "July fourth, seventeen seventy-six, was"),
        ("Sept. 11, 2001", "September eleventh, two thousand one"),
        ("Dec 25", "December twenty-fifth"),
        ("May 2005", "May two thousand five"),
        ("March 1999", "March nineteen ninety-nine"),
        ("2024-03-05", "March fifth, twenty twenty-four"),
        ("2024-13-05", "two thousand twenty-four, thirteen, zero five"),
        ("It was May 32 then", "It was May thirty-two then"),
        ("I may 5 times", "I may five times"),
    ],
)
def test_dates(written: str, spoken: str) -> None:
    assert say(written) == spoken


# A day before a short month with its full stop, at the end of a sentence: the full stop ended
# the sentence too, and once it went, the chunker ran the next sentence on (TP-17).
@pytest.mark.parametrize(
    ("written", "sentences"),
    [
        ("He arrived on 3 Jan. The next day he left.",
         ["He arrived on the third of January.", "The next day he left."]),
        ("The letter was dated 14th Feb. It said little.",
         ["The letter was dated the fourteenth of February.", "It said little."]),
        ("It was signed on 5 Sept. Nobody came.",
         ["It was signed on the fifth of September.", "Nobody came."]),
        ('He came on 5 Sept." He left.', ['He came on the fifth of September."', "He left."]),
        ("It was 3 Jan.", ["It was the third of January."]),
        # Before a lowercase word it ended no sentence, so nothing is added.
        ("He arrived on 3 Jan. the next day.",
         ["He arrived on the third of January the next day."]),
        ("on 5 Sept.) and then", ["on the fifth of September) and then"]),
        # The month after the day, as before.
        ("We sailed on Oct. 5. The sea was rough.",
         ["We sailed on October fifth.", "The sea was rough."]),
    ],
)  # fmt: skip
def test_a_short_months_full_stop_still_ends_its_sentence(
    written: str, sentences: list[str]
) -> None:
    prepared = _prepared_whole(written)
    assert split_sentences(prepared) == sentences


# A short month with no day or year, after a word that says a month follows, at the end of a
# sentence: eSpeak read "Dec." as "dek", and the chunker took it for an abbreviation and ran
# the next sentence on (TP-17).
@pytest.mark.parametrize(
    ("written", "sentences"),
    [
        ("It snowed in Nov. The snow lay deep.",
         ["It snowed in November.", "The snow lay deep."]),
        ("She came in Feb. The snow had fallen.",
         ["She came in February.", "The snow had fallen."]),
        # "Jun" and "Dec" are names too, so they are months only after a lead no person comes
        # after.
        ("It snowed every Dec. The snow lay deep.",
         ["It snowed every December.", "The snow lay deep."]),
        ("We met last Jun. The day was fine.", ["We met last June.", "The day was fine."]),
        ("It was cold throughout Dec. Nobody went out.",
         ["It was cold throughout December.", "Nobody went out."]),
        ("They sailed in mid-Jun. The sea was calm.",
         ["They sailed in mid-June.", "The sea was calm."]),
        ("He waited until Oct. Then he left.", ["He waited until October.", "Then he left."]),
        ("It was cold all through Feb. Nobody went out.",
         ["It was cold all through February.", "Nobody went out."]),
        ("It rained every day last Nov. The fields flooded.",
         ["It rained every day last November.", "The fields flooded."]),
        ("They met in mid-Oct. It rained.", ["They met in mid-October.", "It rained."]),
        ('"It was in Feb." She smiled.', ['"It was in February."', "She smiled."]),
        ("(It was in Nov.) He left.", ["(It was in November.)", "He left."]),
        ("It snowed in Oct.", ["It snowed in October."]),
        ("It snowed early Dec.", ["It snowed early December."]),
        # An ordinary word with a capital starts the next sentence, even one that is also a name.
        ("It came in Oct. Smith was there.", ["It came in October.", "Smith was there."]),
    ],
)  # fmt: skip
def test_a_short_month_on_its_own_is_said_in_full_and_ends_its_sentence(
    written: str, sentences: list[str]
) -> None:
    prepared = _prepared_whole(written)
    assert split_sentences(prepared) == sentences


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # A day or a year after it makes it a date, as before.
        ("Dec. 5, 1859", "December fifth, eighteen fifty-nine"),
        ("In Dec. 1859 it snowed.", "In December eighteen fifty-nine it snowed."),
        ("On 3 Jan. The next day he left.", "On the third of January. The next day he left."),
        # Before a lowercase word its full stop ended no sentence, so it is left as written.
        ("In Jan. we left.", "In Jan. we left."),
        # Without a word that says a month follows, it may be something else.
        ("John Smith, Jun. The house was his.", "John Smith, Jun. The house was his."),
        ("Dec. Brutus came.", "Dec. Brutus came."),
        ("It was Aug. The heat was great.", "It was Aug. The heat was great."),
        # A name or a year after it may go on with the sentence (Little Women: "this twentieth
        # day of Nov. Anni Domino 1861").
        ("on this twentieth day of Nov. Anni Domino 1861.",
         "on this twentieth day of Nov. Anni Domino one thousand eight hundred sixty-one."),
        ("It came in Dec. Eighteen hundred men.", "It came in Dec. Eighteen hundred men."),
        ("It came in Dec. Brutus was there.", "It came in Dec. Brutus was there."),
        ("in Dec., The Times said", "in Dec., The Times said"),
        # A month that opens its sentence may head a list or a diary entry.
        ("In Dec. Smith left for London.", "In Dec. Smith left for London."),
        ("He left. In Dec. The snow came.", "He left. In Dec. The snow came."),
    ],
)  # fmt: skip
def test_a_short_month_is_only_said_in_full_where_it_is_one(written: str, spoken: str) -> None:
    assert _prepared_whole(written) == spoken


# A short month that is also a name, a place or a book, or a lead word that comes before a
# name as often as before a time, could swap a real word for a month (review of #140): "Jan"
# the given name, "Mar" the earldom, "Aug." for Augustus, "Sept." for the Septuagint. The rule
# leaves all of these as written.
@pytest.mark.parametrize(
    "written",
    [
        "She had been very cruel to Jan. The sea was rough that night.",
        "Rob Roy joined the Earl of Mar. Many clans followed.",
        "He wrote to Sept. The answer came back.",
        "as observed by Aug. Young in his notes",
        "He wrote a letter to Aug. Hare in London.",
        "This is the reading of Sept. Compare the Hebrew.",
        "The word is left out in Sept. Compare the Hebrew.",
        "He had great faith in Jan. Nobody else trusted him.",
        "The clans gathered in Mar. Many came from the north.",
        "He was born in Sep. Young men often are.",
        "The letter came from Dec. Brutus was pleased.",
        "He stood before Oct. Nobody spoke.",
        "He ran after Jun. The boy was fast.",
        "The book was written by Nov. Little is known of him.",
        # "Jun" and "Dec" are given names ("Dec" for Declan), and "Jun." is short for junior.
        # "in", "through", "since", "until", "till" and "late" come before a person as well as a
        # time, so after them these two stay as written.
        "She confided in Jun. He listened without a word.",
        "She had always believed in Jun. Nobody else did.",
        "I put my trust in Dec. He never let me down.",
        "It snowed in Dec. The snow lay deep.",
        "She heard of it through Jun. Nobody else knew.",
        "Nothing was the same since Dec. He had been our leader.",
        "Say nothing until Jun. He must hear it first.",
        "We waited till Dec. He came at last.",
        "It was a gift from the late Dec. His widow kept it.",
        "This belonged to John Smith, Jun. The house was his.",
    ],
)
def test_a_short_month_that_may_be_a_name_stays_as_written(written: str) -> None:
    prepared = _prepared_whole(written)
    assert prepared == written
    assert words_lost(written, prepared, english.consumed_words) == []


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # A short month without its full stop is a date's when a year follows.
        ("On 1 Jan 1900 the century began.",
         "On the first of January, nineteen hundred the century began."),
        ("3 Jan, 1900", "the third of January, nineteen hundred"),
        ("5 Sept 1862", "the fifth of September, eighteen sixty-two"),
        # Without a year it may be a word, and stays as written.
        ("On 1 Jan he came.", "On one Jan he came."),
        ("I saw 3 Mar the paint.", "I saw three Mar the paint."),
    ],
)  # fmt: skip
def test_a_day_and_a_short_month_without_its_full_stop(written: str, spoken: str) -> None:
    assert _prepared_whole(written) == spoken


# An ISO-shaped token that is no date is said as plain numbers, never as a range (F16).
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("He saw 2020-13-45 there.", "He saw two thousand twenty, thirteen, forty-five there."),
        ("2020-00-07", "two thousand twenty, zero zero, zero seven"),
    ],
)
def test_an_iso_shaped_token_that_is_no_date_is_plain_numbers(written: str, spoken: str) -> None:
    prepared = _prepared_whole(written)
    assert prepared == spoken
    assert " to " not in prepared


def _no_word_doubled_or_lost(written: str, prepared: str) -> None:
    words = prepared.lower().split()
    assert [w for w, after in pairwise(words) if w == after] == []
    assert words_lost(written, prepared, english.consumed_words, english.bare_abbreviations) == []


# Each of these once came out with a word doubled ("the the twenty-first of May") or added.
ORDINAL_DATES = [
    ("the 21st of May", "the twenty-first of May"),
    ("It happened on the 21st of May.", "It happened on the twenty-first of May."),
    ("May 21st", "May twenty-first"),
    ("21st May", "the twenty-first of May"),
    ("on 21st May", "on the twenty-first of May"),
    ("on the 21st May", "on the twenty-first of May"),
    ("the 21 May", "the twenty-first of May"),
    ("the 21 of May", "the twenty-first of May"),
    ("the 1st", "the first"),
    ("He came on the 1st.", "He came on the first."),
    ("the 2nd and 3rd", "the second and third"),
    ("the 2nd and 3rd of May", "the second and third of May"),
    ("The 2nd and 3rd of May were warm.", "The second and third of May were warm."),
    ("from the 1st to the 3rd of May", "from the first to the third of May"),
    ("the 22nd of June, 1815", "the twenty-second of June, eighteen fifteen"),
    (
        "On the 22nd of June, 1815, the battle ended.",
        "On the twenty-second of June, eighteen fifteen, the battle ended.",
    ),
    ("the 4 July 1776", "the fourth of July, seventeen seventy-six"),
    ("the 21st of Mar. 1815", "the twenty-first of March, eighteen fifteen"),
    ("21st-century", "twenty-first-century"),
    ("a 21st-century city", "a twenty-first-century city"),
    ("The 21st of May was warm.", "The twenty-first of May was warm."),
    ("The 21st was a Tuesday.", "The twenty-first was a Tuesday."),
    ("The 21st May 1815", "The twenty-first of May, eighteen fifteen"),
    ("THE 21st of May", "THE twenty-first of May"),
    ("the\n21st of May", "the\ntwenty-first of May"),
    ("Tuesday the 21st of May", "Tuesday the twenty-first of May"),
    ("on the 21st, the 22nd of May.", "on the twenty-first, the twenty-second of May."),
    ("He left. The 21 May was warm.", "He left. The twenty-first of May was warm."),
    # With "of" written, the date gets its "the" too, unless a determiner is already there.
    ("Every 4th of July we met.", "Every fourth of July we met."),
    ("On 21st of May he left.", "On the twenty-first of May he left."),
    ("He was born on 21st of May 1850.", "He was born on the twenty-first of May, eighteen fifty."),
    ("closed from 24th of December until 2nd of January",
     "closed from the twenty-fourth of December until the second of January"),
    ("Monday, 21st of May.", "Monday, the twenty-first of May."),
    ("By 4th of July the war was over.", "By the fourth of July the war was over."),
    # A paragraph starting with an ordinal.
    ("21st of May was warm.", "the twenty-first of May was warm."),
    ("21st May was warm.", "the twenty-first of May was warm."),
    ("1st of all, listen.", "first of all, listen."),
    # An article before the date is its article: "a 4th of July picnic", not "a the fourth".
    ("A 4th of July party.", "A fourth of July party."),
    ("They planned an 11th of May wedding.", "They planned an eleventh of May wedding."),
    ("Any 4 July will do.", "Any fourth of July will do."),
    ("There was no 4th of July parade.", "There was no fourth of July parade."),
]  # fmt: skip


@pytest.mark.parametrize(("written", "spoken"), ORDINAL_DATES)
def test_ordinal_dates_say_every_word_once(written: str, spoken: str) -> None:
    prepared = TextPrep.for_language("en").body(written)
    assert prepared == spoken
    _no_word_doubled_or_lost(written, prepared)


# Words that can only be a determiner right before a date: "21 May" gets no "the" of its own.
@pytest.mark.parametrize(
    "word",
    ["the", "a", "an", "any", "another", "no", "every", "each", "this", "next", "last", "same",
     "my", "your", "his", "our", "their", "its", "This", "EVERY"],
)  # fmt: skip
def test_a_determiner_is_the_dates_article(word: str) -> None:
    written = f"We met {word} 4 July."
    prepared = TextPrep.for_language("en").body(written)
    assert prepared == f"We met {word} fourth of July."
    _no_word_doubled_or_lost(written, prepared)


# Words that are often something else before a date: it gets its "the", as on main.
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("He said that 21 May was fine.", "He said that the twenty-first of May was fine."),
        ("We hoped that 4 July 1776 would be remembered.",
         "We hoped that the fourth of July, seventeen seventy-six would be remembered."),
        ("Is it true that 3rd May is a holiday?",
         "Is it true that the third of May is a holiday?"),
        ("I told her 21 May was fine.", "I told her the twenty-first of May was fine."),
        ("They met her 3rd May 1815 in Paris.",
         "They met her the third of May, eighteen fifteen in Paris."),
        ("At last 4 July came.", "At last the fourth of July came."),
        ("At long last 4 July came.", "At long last the fourth of July came."),
        ("bathe 4 July", "bathe the fourth of July"),  # "the" inside a word doesn't count
        # A capital A inside a sentence is a label, not the article "a".
        ("Plan A 4 May was set.", "Plan A the fourth of May was set."),
        ("Vitamin A 4 May", "Vitamin A the fourth of May"),
        ("See Appendix A 21 May.", "See Appendix A the twenty-first of May."),
        ("We met A 4 July.", "We met A the fourth of July."),
    ],
)  # fmt: skip
def test_a_word_that_may_not_be_a_determiner_keeps_the_dates_article(
    written: str, spoken: str
) -> None:
    prepared = TextPrep.for_language("en").body(written)
    assert prepared == spoken
    _no_word_doubled_or_lost(written, prepared)


# A capital A that starts a sentence is the article "a".
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("A 4th of July party.", "A fourth of July party."),
        ("He left. A 4th of July party followed.", "He left. A fourth of July party followed."),
        ("Why not? A 4 July picnic.", "Why not? A fourth of July picnic."),
        ('He said, "A 4th of July party."', 'He said, "A fourth of July party."'),
        ('He left. "A 4th of July party."', 'He left. "A fourth of July party."'),
        ("(A 4th of July party.)", "(A fourth of July party.)"),
    ],
)
def test_a_capital_a_starting_a_sentence_is_the_dates_article(written: str, spoken: str) -> None:
    prepared = TextPrep.for_language("en").body(written)
    assert prepared == spoken
    _no_word_doubled_or_lost(written, prepared)


# A day right after a month goes with that month, so only the days after it are listed before
# the next month: "April 2 - 3 May" is the second of April to the third of May.
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Rain fell from April 2 - 3 May.", "Rain fell from April second - the third of May."),
        ("Between May 3 and 4 June we waited.",
         "Between May third and the fourth of June we waited."),
        ("From June 30 and 1 July.", "From June thirtieth and the first of July."),
        ("Apr. 2 - 3 May", "April second - the third of May"),
        ("Apr 2-3 May", "April second-the third of May"),
        # The month's full stop ends the paragraph too, so it stays.
        ("Sept. 30th\u20131st Oct.", "September thirtieth\u2013the first of October."),
        ("April 30, 1 and 2 May", "April thirtieth, the first and second of May"),
        ("Sept. 30, 1 and 2 Oct. 1815",
         "September thirtieth, the first and second of October, eighteen fifteen"),
        ("April 30, 12, 4 May", "April thirtieth, twelve, the fourth of May"),
        # Not right after a month: the days are all this month's.
        ("In April, 2 and 3 May came.", "In April, the second and third of May came."),
        ("April the 2nd and 3rd May", "April the second and third of May"),
        ("April 1815 2 and 3 May", "April eighteen fifteen the second and third of May"),
    ],
)  # fmt: skip
def test_a_day_right_after_a_month_is_that_months(written: str, spoken: str) -> None:
    prepared = TextPrep.for_language("en").body(written)
    assert prepared == spoken
    _no_word_doubled_or_lost(written, prepared)


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("the 2nd and 3rd May", "the second and third of May"),
        ("the 2nd, 3rd and 4th May", "the second, third and fourth of May"),
        ("the 2nd, 3rd May", "the second, third of May"),
        ("the 2nd or 3rd May", "the second or third of May"),
        ("the 2 and 3 May", "the second and third of May"),
        ("2, 3 and 4 May", "the second, third and fourth of May"),
        ("the 3 & 4 May", "the third and fourth of May"),
        ("the 3-4 May", "the third to fourth of May"),
        ("the 3rd-4th May", "the third to fourth of May"),
        ("3\u20134 May 1815", "the third to fourth of May, eighteen fifteen"),
        ("from the 3rd to 4th May", "from the third to the fourth of May"),
        ("It was warm on 2 and 3 May.", "It was warm on the second and third of May."),
        # Not lists of days: only the last number is part of the date, as on main.
        ("of the 12, 4 May have gone", "of the twelve, the fourth of May have gone"),
        ("the 2nd, 3 May", "the second, the third of May"),
        ("1, 2nd and 3rd May", "one, second and the third of May"),
        ("the 4-3 May", "the four-the third of May"),
        ("pages 40-41 May", "pages forty to forty-one May"),
    ],
)  # fmt: skip
def test_days_listed_before_a_month_are_all_ordinals(written: str, spoken: str) -> None:
    prepared = TextPrep.for_language("en").body(written)
    assert prepared == spoken
    _no_word_doubled_or_lost(written, prepared)


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("the 2-3-4 May", "the two to three-the fourth of May"),  # as on main
        ("2 and 3-4 May", "two and three-the fourth of May"),  # as on main
    ],
)
def test_a_range_is_two_days(written: str, spoken: str) -> None:
    assert say(written) == spoken


# Words that come before a date in books, and the ways a date is written, for the test below.
_BEFORE_A_DATE = [
    "", "He left.", "On", "It rained on", "the", "Every", "every other", "a", "An", "any",
    "that", "her", "at last", "Monday,", "from the 1st to", "By", "April", "Sept.",
]  # fmt: skip
_WRITTEN_DATES = [
    "21 May", "21st May", "21st of May", "the 21st of May", "The 21 May", "11th of May",
    "2 and 3 May", "the 2nd, 3rd and 4th May", "3-4 May", "3\u20134 May 1815", "4 July 1776",
    "12, 4 May", "the 1st",
]  # fmt: skip
_ARTICLES_TOGETHER = re.compile(r"\b(?:a|an|the) the\b")


def test_every_word_around_a_date_is_said_once() -> None:
    """Over every pairing of the words above, no word is lost, no word is said twice in a
    row, and no "the" is added after an article."""
    for before in _BEFORE_A_DATE:
        for date in _WRITTEN_DATES:
            written = f"{before} {date} came.".strip()
            if _ARTICLES_TOGETHER.search(written.lower()):
                continue  # "a the 21st of May" is the book's own
            prepared = say(written)
            _no_word_doubled_or_lost(written, prepared)
            assert not _ARTICLES_TOGETHER.search(prepared.lower()), (written, prepared)


@pytest.mark.parametrize(
    "paragraph",
    [
        "Index: " + ", ".join(str(n % 30 + 1) for n in range(10_000)),
        "Index: " + "-".join(str(n % 30 + 1) for n in range(10_000)),
        "Index: " + " and ".join(str(n % 30 + 1) for n in range(10_000)),
        "Scores: " + ", ".join(f"{n % 5}-{n % 3}" for n in range(10_000)),
        ("He left. 5 men came on 21 May. " * 5_000),
        ("Stop! $5 was lost. He left. -5 degrees. It snowed in Dec. The end. " * 2_000),
        ("The War I fought in and Part I The Beginning; " * 2_000),
        ("See vol. iii. p. 45, Book ii. chap. iv. " * 2_000),
        "Groups: " + " ".join("123" for _ in range(10_000)),
        "Sizes: " + ", ".join(f"{n % 12 + 1}/{n % 50 + 13}" for n in range(10_000)),
        "Stacked: " + " ".join(f"{n % 9} {n % 12 + 1}\u2044{n % 50 + 13}" for n in range(10_000)),
        "Ranges: " + " and ".join(f"{n % 900 + 100}-3456" for n in range(10_000)),
        "Primes: " + ",".join(str(n % 30 + 1) for n in range(10_000)) + "\u2032",
        "Lakhs: " + ",".join("11" for _ in range(10_000)) + ",111",
        "Spaced: " + " ".join(f"{n % 90 + 10} 000-{n % 900 + 100} 000" for n in range(10_000)),
        "Notes: " + " ".join(f"June {n % 89 + 10} {n % 89 + 10}1 -" for n in range(10_000)),
        "Accounts: "
        + "; ".join(
            f"cost £{n} {n % 20}s. {n % 12}d. or {n % 20}s, the 2d, ${n}-{n + 5}m, .5, 2/6"
            for n in range(3_000)
        ),
        # The review's repros: each "20s" looked back through every decade listed before it.
        "Ages: " + ", ".join(f"{(n % 9 + 1) * 10}s" for n in range(10_000)),
        "Ages: " + " - ".join(f"{(n % 9 + 1) * 10}s" for n in range(10_000)),
        "Ages: " + " and ".join(f"{(n % 9 + 1) * 10}s" for n in range(10_000)),
        "Years: " + " ".join(f"the {n % 1000 + 1000} election of" for n in range(10_000)),
        "Pages: " + " ".join(f"Copyright, {n % 1000 + 1000} Zest," for n in range(10_000)),
        "Versions: " + " ".join(f"{n % 9}.{n % 7}.{n % 5}" for n in range(10_000)),
        # Comparisons, roots, hyperbolic functions, squared units and French titles.
        "Maths: "
        + " ".join(f"x > {n} and y<{n} <- a >> b; \u221a(x) cosh x" for n in range(3_000)),
        "Signs: " + "<" * 20_000 + " 5 " + ">" * 20_000 + " x" + " <" * 10_000,
        "Chained signs: " + "1<" * 40_000 + "1",
        "Areas: " + " ".join(f"{n} m\u00b2, {n} sq. ft. and {n} in.\u00b3," for n in range(3_000)),
        "Areas in brackets: " + "(2 m\u00b2) " * 10_000,
        "Titles: " + " ".join(f"Mme. Roland and Mlle Dupont {n}," for n in range(3_000)),
        "Hearts and words: " + "I < 3 " * 20_000 + "no divisor > 1 " * 10_000,
        "Chains and hyperbolic functions: " + "k > \u00b7 > kt, BC is > BH, a cosh (" * 5_000,
        "> Quoted: " + "had > 5 men (< 3 mg) <1, 2, > a x<y " * 5_000,
        "Open brackets: " + "x <a b" * 15_000 + "aged<1 2 " * 5_000,
        "Raised functions: " + "cosh\u00b2 mx sinh\u00b2 x " * 5_000 + "cosh\u00b2 ab " * 5_000,
        "Signs that aren't comparisons: " + "View > Zoom > 5 < a b Love <3 <3 << a. > The " * 5_000,
        "Misread and typed ones: " + "an<l >.< go to Mail > <<a b> ver> much C:\\a>b " * 5_000,
        ">" * 20_000 + " 5 " + ("< " + "a" * 400 + "1 > ") * 100 + "< and so on 1 > " * 1_000,
        "Stars, titles and a long number: " + "Mr.Smith met Mme. *** " * 5_000 + "7" * 50_000,
    ],
    ids=[
        "commas",
        "hyphens",
        "ands",
        "scores",
        "sentences",
        "sentence starts",
        "pronoun I",
        "lowercase",
        "groups",
        "fractions",
        "fraction slashes",
        "ranges",
        "primes",
        "lakhs",
        "spaced ranges",
        "footnote marks",
        "money",
        "decades",
        "decade ranges",
        "decade ands",
        "years",
        "title-page years",
        "dotted numbers",
        "comparisons and roots",
        "runs of signs",
        "chained signs",
        "squared units",
        "squared units in brackets",
        "french titles",
        "hearts and words",
        "chains and hyperbolic functions",
        "quoted signs",
        "open angle brackets",
        "raised hyperbolic functions",
        "signs that compare nothing",
        "misread letters, faces and prompts",
        "long words in brackets",
        "stars, titles and a long number",
    ],
)
def test_a_long_paragraph_is_prepared_in_time_that_grows_with_its_length(paragraph: str) -> None:
    started = time.perf_counter()
    TextPrep.for_language("en").body(paragraph)
    assert time.perf_counter() - started < 5  # linear: well under a second; quadratic: minutes


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("at 3:45 p.m. on Friday", "at three forty-five pee em on Friday"),
        ("at 3:45 p.m. Then", "at three forty-five pee em. Then"),
        ("at 10 a.m.", "at ten eh em."),
        ("at 3pm", "at three pee em"),
        ("at 11:05 AM.", "at eleven oh five eh em."),
        ("at 12:00 p.m.,", "at twelve pee em,"),
        ("at 12:00", "at twelve o'clock"),
        ("at 9:05", "at nine oh five"),
        ("at 14:30", "at fourteen thirty"),
        ("at 14:00", "at fourteen hundred"),
        ("John 3:16", "John three sixteen"),
    ],
)
def test_times(written: str, spoken: str) -> None:
    assert say(written) == spoken


def test_letters_are_never_respelled_ay_which_espeak_reads_as_eye() -> None:
    # TP-03: eSpeak (and so Kokoro) reads "ay" as "eye": "ten ay em" was "ten eye em", and
    # "ay dee" was "eye dee". "eh" is read as the letter's name (tests/test_espeak_marks.py).
    prepared = prep_text("We left at 10 a.m. and Rome fell in 476 A.D.")
    assert prepared == "We left at ten eh em and Rome fell in four hundred seventy-six eh dee."
    for written in ("10 a.m.", "10am", "10 A.M.", "476 A.D.", "AD 476", "44 B.C.", "3 p.m."):
        assert "ay" not in prep_text(written).split(), written


@pytest.mark.parametrize(
    ("written", "heard"),
    [
        ("It was 476 A.D. when Rome fell.", "It was 476 A.D. when Rome fell."),
        ("We left at 10 a.m. sharp.", "We left at 10 a.m. sharp."),
        ("We left at 10 a.m. sharp.", "We left at 10 AM sharp."),
        ("We left at 10 a.m. sharp.", "We left at 10am sharp."),
        # The letters written together ("AD") or apart ("a m"): spoken_check._SAME knows A's
        # letter name as "eh" as well as "ay", so these aren't two unclear words.
        ("It was 476 A.D. when Rome fell.", "It was 476 AD when Rome fell."),
        ("It was 476 A.D. when Rome fell.", "It was four hundred seventy six AD when Rome fell."),
        ("We left at 10 a.m. sharp.", "We left at ten a m sharp."),
        ("We left at 10 a.m. sharp.", "We left at ten A.M. sharp."),
        ("It was 476 A.D. when Rome fell.", "It was 476 a d when Rome fell."),
    ],
)  # fmt: skip
def test_letter_names_pass_the_spoken_check(written: str, heard: str) -> None:
    # The listen-back check compares the prepared text with what a recogniser heard, after
    # preparing that too. "eh dee" and "eh em" must match however the recogniser writes them.
    prep = TextPrep.for_language("en")
    passed, comparison = check(prep.body(written), heard, prepare_heard=prep.body)
    assert passed, comparison.gaps


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # TP-11: Around the World in Eighty Days (Gutenberg #103) writes its times this way.
        ("at 8.45 p.m. and 7.20 a.m. and 9.30 in the morning",
         "at eight forty-five pee em and seven twenty eh em and nine thirty in the morning"),
        ("at 11.40 a.m.", "at eleven forty eh em."),
        ("by 5.15pm", "by five fifteen pee em"),
        ("at 8.45 p.m. Then", "at eight forty-five pee em. Then"),
        ("At 8.45 the train left.", "At eight forty-five the train left."),
        ("They met at 8.45.", "They met at eight forty-five."),
        ("at about 9.15, he", "at about nine fifteen, he"),
        ("at 14.30", "at fourteen thirty"),
        ("at 8.00", "at eight o'clock"),
        ("8.00 o'clock", "eight o'clock"),
        ("7.05 o’clock", "seven oh five o’clock"),
        ("4.30 in the afternoon", "four thirty in the afternoon"),
        ("11.15 at night", "eleven fifteen at night"),
        # Still decimals: no "at" before, or an amount after.
        ("the ratio was 1.45", "the ratio was one point four five"),
        ("the 7.20 train", "the seven point two zero train"),
        ("that 8.45 was", "that eight point four five was"),
        ("at 3.50 per cent", "at three point five zero per cent"),
        ("at 4.25%", "at four point two five percent"),
        ("at 2.25 in. of rain", "at two point two five inches of rain"),
        ("at 1.25 miles", "at one point two five miles"),
        ("at 9.75", "at nine point seven five"),  # no 75th minute
        ("at 0.30", "at zero point three zero"),
        # After "at", a word that can't follow a time means an amount: a unit, or what it
        # counts. British spellings too, in the same books that write "8.45".
        ("at 4.20 metres", "at four point two zero metres"),
        ("The wind blew at 1.50 metres per second.",
         "The wind blew at one point five zero metres per second."),
        ("at 2.30 degrees", "at two point three zero degrees"),
        ("at 3.40 litres", "at three point four zero litres"),
        ("selling at 1.25 apiece", "selling at one point two five apiece"),
        ("at 1.25 each", "at one point two five each"),
        ("at 3.14 radians", "at three point one four radians"),
        ("at 1.50 a yard", "at one point five zero a yard"),
        ("at 8.45 2.00", "at eight point four five two point zero zero"),
        # ...and one that can follow a time keeps it a time.
        ("at 8.45 sharp", "at eight forty-five sharp"),
        ("at 9.30 next morning", "at nine thirty next morning"),
        ("at 8.45 a cab came", "at eight forty-five a cab came"),
        ("At 8.45 Fogg left.", "At eight forty-five Fogg left."),
        ("at 8.45 \u2014 the train", "at eight forty-five \u2014 the train"),
        ("at 8.45  and at 9.30", "at eight forty-five  and at nine thirty"),
        ("The clock's hands pointed at 8.45.", "The clock's hands pointed at eight forty-five."),
        # "at" after looking or selling is about a thing or a price, not a time.
        ("Look at 3.14 and you will see", "Look at three point one four and you will see"),
        ("Shares sold at 5.25.", "Shares sold at five point two five."),
    ],
)  # fmt: skip
def test_dotted_british_times(written: str, spoken: str) -> None:
    assert prep_text(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # A range or list after "at" is a price or an amount when the words after its end say
        # so: every number in it stays a decimal (the first used to become a time).
        ("Flour sold at 5.25 to 5.50 per barrel.",
         "Flour sold at five point two five to five point five zero per barrel."),
        ("Cotton sold at 1.25 to 1.50 a pound.",
         "Cotton sold at one point two five to one point five zero a pound."),
        ("It was quoted at 5.25 and 5.50 per barrel.",
         "It was quoted at five point two five and five point five zero per barrel."),
        ("He paid at 2.50 to 3.00 each.",
         "He paid at two point five zero to three point zero zero each."),
        ("at 5.25 to 6 per barrel", "at five point two five to six per barrel"),
        ("at 2.25 to 2.50 in. of rain",
         "at two point two five to two point five zero inches of rain"),
        ("Trains leave at 8.45 and 9.30 daily.",
         "Trains leave at eight point four five and nine point three zero daily."),
        # A number after it, even a fraction, makes it an amount. (The money step's own
        # pattern for a number after "6d." once had this one's name and replaced it.)
        ("Prices were at 2.45 3/4 and rising.",
         "Prices were at two point four five three quarters and rising."),
        ("It stood at 8.45 1/2 by noon.", "It stood at eight point four five one half by noon."),
        # Or one of its numbers can't be a time.
        ("Look at 3.14 and 2.71, the constants.",
         "Look at three point one four and two point seven one, the constants."),
        ("at 8.45 and 9.75 per cent",
         "at eight point four five and nine point seven five per cent"),
        ("at 8.45 to 30.00.", "at eight point four five to thirty point zero zero."),
        ("between 8.45 and 9.30", "between eight point four five and nine point three zero"),
        # When they say it's a time, every number in it is one.
        ("We met at 8.45 or 9.00.", "We met at eight forty-five or nine o'clock."),
        ("Trains leave at 8.45 and 9.30.", "Trains leave at eight forty-five and nine thirty."),
        ("at 8.45, 9.30 and 10.15.", "at eight forty-five, nine thirty and ten fifteen."),
        ("at 8.45 to 9.30 he worked", "at eight forty-five to nine thirty he worked"),
        ("at 8.45-9.30 we ate", "at eight forty-five to nine thirty we ate"),
        ("at 8.45 \u2013 9.30.", "at eight forty-five to nine thirty."),
        ("at 9.30 till 10 we waited", "at nine thirty till ten we waited"),
        ("at 8.00 to 9.00 o'clock", "at eight o'clock to nine o'clock"),
        ("from 9.30 to 10.15 in the morning", "from nine thirty to ten fifteen in the morning"),
        ("from 8.45 to 9.30 p.m.", "from eight forty-five to nine thirty pee em."),
        ("at 10.30-11.45 a.m. daily", "at ten thirty to eleven forty-five eh em daily"),
        # A range that starts with "a.m." or "p.m." ends with a time too.
        ("from 8.45 p.m. to 9.30 we sang", "from eight forty-five pee em to nine thirty we sang"),
        ("at 8.45 p.m. to 9.30", "at eight forty-five pee em to nine thirty"),
        ("at 5 p.m. to 6.15.", "at five pee em to six fifteen."),
        ("at 5 p.m. to 3.75", "at five pee em to three point seven five"),  # no 75th minute
        # Not a range: "and" before a count, or before a word.
        ("at 8.45 and 2 others came", "at eight forty-five and two others came"),
        ("at 8.45 and he left", "at eight forty-five and he left"),
    ],
)  # fmt: skip
def test_dotted_ranges_and_lists_are_read_one_way(written: str, spoken: str) -> None:
    # TP-11 follow-up: "at 5.25 to 5.50 per barrel" read the first number as a time and the
    # second as a decimal.
    prepared = prep_text(written)
    assert prepared == spoken
    assert words_lost(written, prepared, english.consumed_words) == []


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # O. Henry's "at the Reverend's at 9.30½" (The Four Million, 1906), once a scan's OCR
        # gives it plainly: it was "nine point three zero one half".
        ("under the wire at the Reverend's at 9.30½. She's up",
         "under the wire at the Reverend's at nine thirty and a half. She's up"),
        ("at 8.45¼ he left", "at eight forty-five and a quarter he left"),
        ("9.30½ in the morning", "nine thirty and a half in the morning"),
        # Only where a plain "9.30" would be a time.
        ("It was 9.30½ inches.", "It was nine point three zero one half inches."),
        ("look at 3.14½ and", "look at three point one four one half and"),
    ],
)  # fmt: skip
def test_a_dotted_time_with_a_fraction_after_it(written: str, spoken: str) -> None:
    prepared = prep_text(written)
    assert prepared == spoken
    assert words_lost(written, prepared, english.consumed_words) == []


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # Money is never a time, whatever comes after it: the times step ran first and left
        # "$eight o'clock", which the money step couldn't read.
        ("He earned $8.00 in the morning and $5.00 at night.",
         "He earned eight dollars in the morning and five dollars at night."),
        ("He earned $8.30 in the morning.",
         "He earned eight dollars and thirty cents in the morning."),
        ("They paid £2.30 in the morning.",
         "They paid two pounds and thirty pence in the morning."),
        ("They paid £ 2.30 in the morning.",
         "They paid two pounds and thirty pence in the morning."),
        ("It sold at $8.30 a.m. prices.", "It sold at eight dollars and thirty cents a.m. prices."),
        # Nor is a number below zero.
        ("It was -2.30 in the morning.", "It was minus two point three zero in the morning."),
        ("It was \u22122.30 at night.", "It was minus two point three zero at night."),
        # A hyphen between words or numbers is no minus sign: that is still a time.
        ("the 9.15-10.30 in the morning", "the nine fifteen to ten thirty in the morning"),
    ],
)  # fmt: skip
def test_money_and_negative_numbers_are_not_dotted_times(written: str, spoken: str) -> None:
    prepared = prep_text(written)
    assert prepared == spoken
    assert words_lost(written, prepared, english.consumed_words) == []


# --- money and percentages --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("$5", "five dollars"),
        ("$1", "one dollar"),
        ("$5.50", "five dollars and fifty cents"),
        ("$5.05.", "five dollars and five cents."),
        ("$0.99", "ninety-nine cents"),
        ("$1.01", "one dollar and one cent"),
        ("$0.00", "zero dollars"),
        ("$1,250,000", "one million two hundred fifty thousand dollars"),
        ("$3.5 million", "three point five million dollars"),
        ("$1 billion", "one billion dollars"),
        ("$5.123", "five point one two three dollars"),
        ("£3", "three pounds"),
        ("£1.01", "one pound and one penny"),
        ("£2.50", "two pounds and fifty pence"),
        ("€10", "ten euros"),
        ("¥500", "five hundred yen"),
        ("paid $ 5 for it", "paid five dollars for it"),
        # After a/an, an amount describing the next word: "an eight-dollar flat".
        ("lived in an $8 flat.", "lived in an eight-dollar flat."),
        ("a £5 note", "a five-pound note"),
        ("a $20 bill and", "a twenty-dollar bill and"),
        ("a $1.50 coffee", "a one dollar and fifty cents coffee"),  # cents: plain amount
        ("a $5 or $6 tip", "a five dollars or six dollars tip"),  # next word isn't a noun
        ("an $8 per week rent", "an eight dollars per week rent"),
        ("the $8 flat", "the eight dollars flat"),  # only after a/an
        ("12%", "twelve percent"),
        ("3.5%", "three point five percent"),
        ("100 %", "one hundred percent"),
        ("1,000%", "one thousand percent"),
        (".5%", "point five percent"),
    ],
)
def test_money_and_percent(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The finding's repro (TP-02): the scale is part of the amount.
        (
            "The deal was worth $5m, then $3.5M, then $10k, and it cost $1½.",
            "The deal was worth five million dollars, then three point five million dollars, "
            "then ten thousand dollars, and it cost one and a half dollars.",
        ),
        ("$5M", "five million dollars"),
        ("$10K", "ten thousand dollars"),
        ("£2bn", "two billion pounds"),
        ("$1.5bn.", "one point five billion dollars."),
        ("€3 bn", "three billion euros"),
        ("$5B", "five billion dollars"),
        ("$4mn", "four million dollars"),
        ("$2tn", "two trillion dollars"),
        ("A $5bn deal.", "A five billion dollar deal."),
        ("a $10k bonus", "a ten thousand dollar bonus"),
        # A glued vulgar fraction.
        ("$1½", "one and a half dollars"),
        ("£2¼", "two and a quarter pounds"),
        ("£3¾", "three and three quarters pounds"),
        ("$1½m", "one and a half million dollars"),
        # A letter that isn't a scale isn't glued on.
        ("$5apiece", "five dollars apiece"),
        ("$5 M&Ms", "five dollars M&Ms"),
        ("$5 m.p.h.", "five dollars m.p.h."),
        # The review's repros: finance's "mm" is a million, and a single letter after a space
        # is a scale too.
        ("a $5mm loan", "a five million dollar loan"),
        ("$5MM", "five million dollars"),
        ("$5 m", "five million dollars"),
        ("$2.5 M.", "two point five million dollars."),
        ("$10 k", "ten thousand dollars"),
    ],
)
def test_money_with_a_scale_or_a_fraction(written: str, spoken: str) -> None:
    assert say(written) == spoken


def test_a_scale_no_longer_leaves_the_whole_paragraph_unprepared() -> None:
    """The finding: "bn" was lost, so the safety net spoke the paragraph as written."""
    prepared = TextPrep.for_language("en").body(
        "Tickets cost $5.50 and the firm lost £2bn last year."
    )
    assert prepared == (
        "Tickets cost five dollars and fifty cents and the firm lost two billion pounds last year."
    )


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The finding's repro (TP-22).
        (
            "It cost $5-10 a day, or $5-$10.",
            "It cost five to ten dollars a day, or five to ten dollars.",
        ),
        ("$5–10 a day.", "five to ten dollars a day."),
        ("£5 - £10", "five to ten pounds"),
        ("$20-30,000", "twenty to thirty thousand dollars"),
        ("$5m-$10m", "five to ten million dollars"),
        ("$2-3bn", "two to three billion dollars"),
        ("$500k-$1m", "five hundred thousand to one million dollars"),
        ("A $5-10 fee.", "A five to ten dollar fee."),
        # Cents: each amount in full.
        ("$5.50-$7.25", "five dollars and fifty cents to seven dollars and twenty-five cents"),
        # Not a range if the second amount isn't bigger: both amounts, as written.
        ("$10-$5", "ten dollars-five dollars"),
        ("$10-5", "ten dollars-five"),
        ("Prices from $5 to $10.", "Prices from five dollars to ten dollars."),
        # The review's repro: a percentage after it isn't a range of dollars.
        ("$5-10% more", "five dollars-ten percent more"),
        ("$5-10 % more", "five dollars-ten percent more"),
    ],
)
def test_money_ranges(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The finding's repro (TP-18).
        (
            "About .5 of them were lost; it was $.50.",
            "About point five of them were lost; it was fifty cents.",
        ),
        ("About 0.5 of them; .5 of them; 0.25.",
         "About zero point five of them; point five of them; zero point two five."),
        ("£.5", "fifty pence"),
        ("$.999", "point nine nine nine dollars"),
        ("Wait...5 men came.", "Wait...five men came."),
        # The ".3" of a dotted chain is no leading decimal: the chain is read whole.
        ("It was 1.2.3 then.", "It was one point two point three then."),
        # A caliber or a batting average is said as a whole number.
        ("a .22 rifle", "a twenty-two rifle"),
        ("He drew a .38.", "He drew a thirty-eight."),
        (".45 caliber", "forty-five caliber"),
        ("a .357 Magnum", "a three fifty-seven Magnum"),
        ("He hit .300 that year.", "He hit three hundred that year."),
        ("a .303 rifle", "a three oh three rifle"),
    ],
)  # fmt: skip
def test_a_number_with_a_leading_decimal_point(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The finding's repros (TP-07).
        ("It cost £3 10s. 6d.", "It cost three pounds ten shillings and sixpence."),
        ("He earned 20s a week.", "He earned twenty shillings a week."),
        ("The book cost 2/6.", "The book cost two and six."),
        ("Average cost per quart, 1½d.", "Average cost per quart, one and a half pence."),
        ("Average cost, 1s. 3d.", "Average cost, one shilling and threepence."),
        # Pounds, shillings and pence as books write them.
        ("£3 10s. 6d. was the price.", "three pounds ten shillings and sixpence was the price."),
        ("He had £1 1s.", "He had one pound one shilling."),
        ("He paid 2s. 6d. for it.", "He paid two shillings and sixpence for it."),
        ("The bill was 30s.", "The bill was thirty shillings."),
        ("3l. 10s. 6d. a year", "three pounds ten shillings and sixpence a year"),
        ("except £3, 10s. were", "except three pounds ten shillings were"),
        ("Average cost, 1s, 6d.", "Average cost, one shilling and sixpence."),
        ("instead of 3s:6d. and", "instead of three shillings and sixpence and"),
        ("£2 0s. 6d.", "two pounds and sixpence."),
        ("16s: 0d.", "sixteen shillings."),
        ("£1 1s. 1d. each", "one pound one shilling and one penny each"),
        ("It cost 11d. or 12d.", "It cost elevenpence or twelve pence."),
        ("½d. and ¼d. and ¾d.", "a halfpenny and a farthing and three farthings."),
        ("4s. 7 1/3d., the price", "four shillings and seven and one third pence, the price"),
        ("It cost 1s. 3d. He left.", "It cost one shilling and threepence. He left."),
        # Colons, as The Wealth of Nations writes them.
        ("worth £ 3:17:10½ in silver", "worth three pounds seventeen shillings and ten and a half "
         "pence in silver"),
        ("was £ 1:18:3½d. the quarter", "was one pound eighteen shillings and three and a half "
         "pence the quarter"),
        ("£ 66:13: 4d. would", "sixty-six pounds thirteen shillings and fourpence would"),
        ("above £2:10s. (the", "above two pounds ten shillings (the"),
        ("£4:2:5 8/20ths. When",
             "four pounds two shillings and fivepence eight twentieths. When"),
        # Shillings and pence on their own, where a word says they are a price.
        ("the bounty of 5s. upon it", "the bounty of five shillings upon it"),
        ("at 4s. the bushel", "at four shillings the bushel"),
        ("It cost 3d. Sufficient for 4.", "It cost threepence. Sufficient for four."),
        ("Average cost, 1d. each; 2d. when scarce.",
         "Average cost, one penny each; twopence when scarce."),
        ("6d. the pound", "sixpence the pound"),
        ("He paid 5s for it.", "He paid five shillings for it."),
        ("worth 9d", "worth ninepence"),
        # "2/6" with a price word or other money nearby; "2/-" is shillings.
        ("He paid 2/- for it and 10/6 for the hat.",
         "He paid two shillings for it and ten and six for the hat."),
        ("It cost 2/6 a yard.", "It cost two and six a yard."),
        ("It cost £1 and 10/6 more.", "It cost one pound and ten and six more."),
    ],
)  # fmt: skip
def test_pounds_shillings_and_pence(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # Decades and ages stay decades.
        ("the 1920s", "the nineteen twenties"),
        ("in the 20s", "in the twenties"),
        ("In the 20s.", "In the twenties."),
        ("The 30's were hard.", "The thirties were hard."),
        ("in the '30s.", "in the thirties."),
        ("He was in his 40s.", "He was in his forties."),
        ("in her early 30s.", "in her early thirties."),
        ("in his mid-40s.", "in his mid-forties."),
        ("Temperatures in the 90s.", "Temperatures in the nineties."),
        ("In the 50s and 60s he was famous.", "In the fifties and sixties he was famous."),
        ("He was famous in the 50s and 60s.", "He was famous in the fifties and sixties."),
        ("in their 20s, 30s and 40s.", "in their twenties, thirties and forties."),
        ("The 1920s and 30s.", "The nineteen twenties and thirties."),
        # No price word: as before.
        ("a string of 1s and 0s", "a string of one s and zero s"),
        ("in 2s and 3s", "in two s and three s"),
        ("they fired B-52s.", "they fired B-fifty-two s."),
        # Fractions and dates without a price word, and measures.
        ("It took 1/2 hour for 1/2 of them.", "It took one half hour for one half of them."),
        ("It cost 1/2 of his savings.", "It cost one half of his savings."),
        ("simmer for 23/4 hours", "simmer for twenty-three slash four hours"),
        ("on 10/6", "on October sixth"),
        ("The book is 2/6 done.", "The book is two sixths done."),
    ],
)
def test_what_is_not_old_money(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The review's repros: a full stop alone doesn't make "30s." shillings. Read as on main.
        ("It was all 1s and 0s.", "It was all one s and zero s."),
        ("Temperatures reached 90s.", "Temperatures reached nineties."),
        ("A fleet of 747s.", "A fleet of seven hundred forty-seven s."),
        ("He rolled two 6s.", "He rolled two six s."),
        ("By the 100s.", "By the one hundred s."),
        # "for" and "at" aren't price words on their own.
        ("Hold the pose for 30s", "Hold the pose for thirties"),
        ("Hold the pose for 30s.", "Hold the pose for thirties."),
        # With other old money in the paragraph, the guards still hold: "0s", three digits,
        # and a number counting them.
        ("It cost 1s. 3d. and was all 1s and 0s.",
         "It cost one shilling and threepence and was all one s and zero s."),
        ("It cost 1s. 3d. for two 6s.", "It cost one shilling and threepence for two six s."),
        ("It cost 1s. 3d. for 747s.",
         "It cost one shilling and threepence for seven hundred forty-seven s."),
        # A money signal: a price word right before it or one word further back, a rate
        # after it, other old money in the paragraph, or a pound amount joined to it.
        ("It cost him 5s.", "It cost him five shillings."),
        ("He was paid only 5s.", "He was paid only five shillings."),
        ("The sum was 30s.", "The sum was thirty shillings."),
        ("He earned 5s. each week and 6s a day.",
         "He earned five shillings each week and six shillings a day."),
        ("He paid 6d. for bread and 30s. for rent.",
         "He paid sixpence for bread and thirty shillings for rent."),
        ("He left £50 and 30s. to her.", "He left fifty pounds and thirty shillings to her."),
        # With its full stop, a price word anywhere earlier in the sentence counts (Mrs
        # Beeton, The Wealth of Nations), and so do more ways of giving a rate.
        ("Average cost for this quantity, 2s.", "Average cost for this quantity, two shillings."),
        ("Average cost, from 4s. to 8s.", "Average cost, from four shillings to eight shillings."),
        ("Average cost.—Foreign pines, 1s. to 3s. each.",
         "Average cost.—Foreign pines, one shilling to three shillings each."),
        ("timber at the rate of 12s. For the second",
         "timber at the rate of twelve shillings. For the second"),
        ("Thus 5s. a-week are said to be the wages.",
         "Thus five shillings a-week are said to be the wages."),
        ("the additional 2s. in the pound land-tax",
         "the additional two shillings in the pound land-tax"),
        ("about 28s. for the quarter of wheat",
         "about twenty-eight shillings for the quarter of wheat"),
        ("from £3. 10s. and £3. 18s. respectively",
         "from three pounds ten shillings and three pounds eighteen shillings respectively"),
        # But not after a sentence break, and "fine" is usually the weather.
        ("It cost a lot. Temperatures reached 90s.",
         "It cost a lot. Temperatures reached nineties."),
        ("The weather was fine and we reached 90s.",
         "The weather was fine and we reached nineties."),
    ],
)  # fmt: skip
def test_shillings_on_their_own_need_a_money_signal(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The review's repros: a £ anywhere in the paragraph, "at" or "for" don't make a
        # slash money.
        ("He paid £5 and we met on 10/6.", "He paid five pounds and we met on October sixth."),
        ("Open 24/7 for £5.", "Open twenty-four slash seven for five pounds."),
        # A date stays a date even with old money in the paragraph.
        ("He paid 1s. 3d. and we met on 10/6.",
         "He paid one shilling and threepence and we met on October sixth."),
        # Still money: a price word, a rate, other old money, or a pound amount joined to it.
        ("It cost 2/6.", "It cost two and six."),
        ("Cloth at 2/6 a yard.", "Cloth at two and six a yard."),
        ("It cost 2/- and 3/6 more.", "It cost two shillings and three and six more."),
        ("It cost £1 and 10/6 more.", "It cost one pound and ten and six more."),
        # A range of them is still money: only a measure after it makes it something else.
        ("It cost 1s. Wages were 10/6 to 12/6 a week.",
         "It cost one shilling. Wages were ten and six to twelve and six a week."),
    ],
)  # fmt: skip
def test_a_slash_is_money_only_with_a_money_signal(written: str, spoken: str) -> None:
    assert say(written) == spoken


def test_betting_odds_are_not_old_money() -> None:
    """The review's repro: "at" isn't a price word, so odds aren't shillings and pence."""
    assert "seven and two" not in say("He backed it at 7/2.")
    assert "seven and two" not in TextPrep.for_language("en").body("He backed it at 7/2.")


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The review's repro: the full stop of "6d." is kept before a digit, so the chunker
        # still ends the sentence there.
        ("The fare was 6d. 20 men paid it.", "The fare was sixpence. twenty men paid it."),
        ("It cost 1s. 3d. 20 men paid it.",
         "It cost one shilling and threepence. twenty men paid it."),
        ("It cost 2s. “20 men paid it.”", "It cost two shillings. “twenty men paid it.”"),
        ("It cost 2s. 20s. was dear.", "It cost two shillings. twenty shillings was dear."),
        # A fraction goes on with the amount.
        ("It cost 6d. 1/2 of them paid.", "It cost sixpence one half of them paid."),
    ],
)  # fmt: skip
def test_the_full_stop_of_old_money_is_kept_before_a_number(written: str, spoken: str) -> None:
    assert say(written) == spoken


def test_the_review_paragraphs_are_said_as_on_main() -> None:
    """The review compared whole paragraphs through ``TextPrep.body``, which also runs the
    per-sentence safety net."""
    body = TextPrep.for_language("en").body
    assert body("It was all 1s and 0s.") == "It was all one s and zero s."
    assert body("Temperatures reached 90s.") == "Temperatures reached nineties."
    assert body("We built it in 3d. Both 2d and 3d games.") == (
        "We built it in three d. Both two d and three d games."
    )
    assert body("He paid £5 and we met on 10/6.") == (
        "He paid five pounds and we met on October sixth."
    )


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The second review's repros: "d" is also a dimension or days, so "4d." on its own isn't
        # pence, and it doesn't make "30s." shillings later in the paragraph. Read as on main.
        ("Spacetime is 4d.", "Spacetime is four d."),
        ("The data are 1d. Each row is a sample.", "The data are one d. Each row is a sample."),
        ("Use a 4d. hypercube.", "Use a four d. hypercube."),
        ("In 1d. the wave equation is simple.", "In one d. the wave equation is simple."),
        ("String theory needs 10d. It took 30s.", "String theory needs ten d. It took thirties."),
        ("The trial lasts 30d.", "The trial lasts thirty d."),
        # A list of prices with no word to say so stays as written too.
        ("Bread, 6d.; cheese, 8d.", "Bread, six d.; cheese, eight d."),
        # Still pence: a price word right before or earlier in the sentence, a rate after, a
        # fraction, or other old money. Pence with a signal of their own count as old money
        # for the rest of the paragraph.
        ("Eggs 1d. each.", "Eggs one penny each."),
        ("It cost 4d.", "It cost fourpence."),
        ("The fare was 10d.", "The fare was tenpence."),
        ("Bread, 1½d.; cheese, 8d.", "Bread, one and a half pence; cheese, eightpence."),
        ("Bread cost 6d. The rent was 30s.", "Bread cost sixpence. The rent was thirty shillings."),
        ("It cost 1s. 3d. and the rest 4d.",
         "It cost one shilling and threepence and the rest fourpence."),
    ],
)  # fmt: skip
def test_pence_on_their_own_need_a_money_signal(written: str, spoken: str) -> None:
    assert TextPrep.for_language("en").body(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The second review's repros: a word that is often about something else ("worth
        # noting", "heart rate") doesn't make "90s." shillings, and nor does a rate after a
        # bare "6s" on its own. Read as on main.
        ("It's worth noting that highs reached 90s.",
         "It's worth noting that highs reached nineties."),
        ("His heart rate dropped to 50s.", "His heart rate dropped to fifties."),
        ("His heart rate of 50s.", "His heart rate of fifties."),
        ("He rolled 6s each time.", "He rolled six s each time."),
        ("Highs hit 70s each day.", "Highs hit seventies each day."),
        ("The charge held for 30s.", "The charge held for thirties."),
        ("Its value peaked at 30s.", "Its value peaked at thirties."),
        ("Tickets sold out in 30s.", "Tickets sold out in thirties."),
        ("She spent 30s on it.", "She spent thirties on it."),
        ("Bill ran it in 30s.", "Bill ran it in thirties."),
        # Still shillings: a price word right before, a money word earlier in the sentence
        # (also as its first word), "the rate of", or a rate and a money word together.
        ("It was worth 5s.", "It was worth five shillings."),
        ("Wages were 20s a week.", "Wages were twenty shillings a week."),
        ("at a rate of 5s. a week", "at a rate of five shillings a week"),
        ("The rate of 12s. was high.", "The rate of twelve shillings was high."),
        ("Coal was 6s. per ton.", "Coal was six shillings per ton."),
        ("The fee was 20s a day.", "The fee was twenty shillings a day."),
        ("It cost 1s. 3d. and 2s a day.",
         "It cost one shilling and threepence and two shillings a day."),
    ],
)  # fmt: skip
def test_only_a_money_word_makes_shillings_on_their_own(written: str, spoken: str) -> None:
    assert TextPrep.for_language("en").body(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The second review's smaller repros, read as on main or better.
        ("a 3d Blender model", "a three d Blender model"),
        ("Valid for 32d only.", "Valid for thirty-two d only."),
        ("within 22d of the order", "within twenty-two d of the order"),
        ("I'd give it a .75.", "I'd give it a point seven five."),
        ("He gave $5 M. Poirot the bill.", "He gave five dollars M. Poirot the bill."),
        # Still ordinals, calibers and scales.
        ("a 2d Lieutenant", "a second Lieutenant"),
        ("for the 22d time", "for the twenty-second time"),
        ("after 22d June", "after twenty-second June"),
        ("the 32d Congress", "the thirty-second Congress"),
        ("He drew a .45.", "He drew a forty-five."),
        ("It was $2.5 M.", "It was two point five million dollars."),
        ("It was $5 m. Then", "It was five million dollars. Then"),
    ],
)
def test_smaller_misreadings_in_modern_text(written: str, spoken: str) -> None:
    assert TextPrep.for_language("en").body(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # "d" for days after a number: "ago" keeps "32d" as written, as on main.
        ("Updated 32d ago.", "Updated thirty-two d ago."),
        ("It was 2d ago.", "It was two d ago."),
        # A three-digit average before "hitter" or "season" is said as on main, not "point three
        # zero zero".
        ("He was a .300 hitter.", "He was a three hundred hitter."),
        ("They had a .500 season.", "They had a five hundred season."),
        # Still ordinals and decimals.
        ("the 22d Regiment", "the twenty-second Regiment"),
        ("a .5 season", "a point five season"),
        ("a .25 hitter", "a point two five hitter"),
    ],
)
def test_days_ago_and_batting_averages_read_as_on_main(written: str, spoken: str) -> None:
    assert TextPrep.for_language("en").body(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The third review's repros: after "a", or with a "#" glued to it, "32d" needs the same
        # sign as "2d" to be an ordinal, so these read as on main (where the symbols step makes
        # the "#" a "number").
        ("The color was #22d", "The color was number twenty-two d"),
        ("Use a 32d embedding", "Use a thirty-two d embedding"),
        # Still ordinals: a sign after "a", or no "a" at all.
        ("a 22d Regiment", "a twenty-second Regiment"),
        ("a 22d time", "a twenty-second time"),
        ("an 83d birthday", "an eighty-third birthday"),
        ("the 33d Illinois", "the thirty-third Illinois"),
        ("He was in the 42d. It was hard.", "He was in the forty-second. It was hard."),
    ],
)
def test_22d_after_a_or_a_hash_needs_a_sign_it_is_an_ordinal(written: str, spoken: str) -> None:
    assert TextPrep.for_language("en").body(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # The repros: the full stop of an old ordinal before a small letter is an
        # abbreviation's, so no sentence ends there and it goes.
        ("On the 3d. he left.", "On the third he left."),
        ("We met on the 22d. of June.", "We met on the twenty-second of June."),
        ("It came by the 2d. post.", "It came by the second post."),
        ("On his 3d. birthday he left.", "On his third birthday he left."),
        ("He came 2d. in the race.", "He came second in the race."),
        ("1st. Against the Moors. 2d. against the Turks.",
         "first. Against the Moors. second against the Turks."),
        # "a 3d. stamp" is threepence, like "cost 2d. a pound": things sold for a few pence.
        ("He bought a 3d. stamp.", "He bought a threepence stamp."),
        ("a 6d. piece and a 2d. bun", "a sixpence piece and a twopence bun"),
        ("It cost 2d. a pound.", "It cost twopence a pound."),
        # The full stop stays before a capital or at the end of the paragraph, where it can
        # end a sentence.
        ("We met on the 3d.", "We met on the third."),
        ("the 3d. Regiment marched.", "the third. Regiment marched."),
        ("He was in the 42d. It was hard.", "He was in the forty-second. It was hard."),
        ("It cost 3d. He left.", "It cost threepence. He left."),
        ("He earned £3 10s. 6d. a week.",
         "He earned three pounds ten shillings and sixpence a week."),
        # Still as written: no sign of an ordinal or of pence, or something three-dimensional.
        ("We drew it in 3d. space.", "We drew it in three d. space."),
        ("Use a 4d. hypercube.", "Use a four d. hypercube."),
        ("a 3d. model of it", "a three d. model of it"),
        ("He bought a 3d. Stamp.", "He bought a three d. Stamp."),
        ("He bought a 3d stamp.", "He bought a three d stamp."),
        ("In 1d. the wave equation is simple.", "In one d. the wave equation is simple."),
    ],
)  # fmt: skip
def test_the_full_stop_of_an_old_ordinal_or_pence_goes_before_a_small_letter(
    written: str, spoken: str
) -> None:
    prepared = TextPrep.for_language("en").body(written)
    assert prepared == spoken
    assert english.body(written) == spoken  # no safety net needed
    assert words_lost(written, prepared, english.consumed_words) == []


@pytest.mark.parametrize(
    "written",
    [
        # The third review's repros (Mrs Beeton): a broken "1 1/2" before the other end of a
        # range and a measure is a measure, not money, even with old money in the paragraph.
        "Bake it from 11/2 to 2 hours.",
        "Bake it from 13/4 to 2 hours.",
        "Boil it 11/2-2 hours.",
        "Stew it 11/2 or 2½ hours.",
    ],
)
def test_a_slash_before_a_range_of_a_measure_is_not_money(written: str) -> None:
    prep = TextPrep.for_language("en")
    assert prep.body(f"It cost 2s. {written}") == f"It cost two shillings. {prep.body(written)}"
    assert "and two" not in prep.body(f"It cost 2s. {written}")


def test_a_long_list_of_decades_stays_decades() -> None:
    """A decade looks back through at most six listed before it, for speed; a longer list is
    still decades, even with old money in the paragraph."""
    written = "It cost 1s. 3d. for men in their 10s, 20s, 30s, 40s, 50s, 60s, 70s, 80s and 90s."
    assert TextPrep.for_language("en").body(written) == (
        "It cost one shilling and threepence for men in their tens, twenties, thirties, "
        "forties, fifties, sixties, seventies, eighties and nineties."
    )


# --- abbreviations ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Dr. Smith", "Doctor Smith"),
        ("Mr. and Mrs. Jones and Ms. Lee", "Mister and Missus Jones and Mizz Lee"),
        ("Prof. Green and Gen. Lee", "Professor Green and General Lee"),
        ("Capt. Ahab, Lt. Dan, Sgt. Pepper", "Captain Ahab, Lieutenant Dan, Sergeant Pepper"),
        ("Rev. Brown and Gov. Cuomo", "Reverend Brown and Governor Cuomo"),
        ("Mt. Everest and Ft. Worth", "Mount Everest and Fort Worth"),
        ("DR. WATSON said", "DOCTOR WATSON said"),
        ("See the Dr. again", "See the Doctor again"),
        # Only a title when a name follows.
        ("a gen. rule", "a gen. rule"),
        ("the col. was here", "the col. was here"),
        ("Sammy Davis Jr. sang.", "Sammy Davis Junior sang."),
        ("Martin Luther King, Jr. spoke", "Martin Luther King, Junior spoke"),
        ("Acme Inc. and Foo Ltd. merged", "Acme Incorporated and Foo Limited merged"),
    ],
)
def test_titles(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("St. Paul", "Saint Paul"),
        ("Visit St. Paul and St. Louis.", "Visit Saint Paul and Saint Louis."),
        ("Baker St. is long.", "Baker Street is long."),
        ("He lives on Baker St. in London.", "He lives on Baker Street in London."),
        ("on 5th St.", "on fifth Street."),
        ("Elm Dr. is near.", "Elm Drive is near."),
        ("Elm Dr. Smith is a doctor", "Elm Doctor Smith is a doctor"),
        (
            "Fifth Ave. and Sunset Blvd. and Mill Rd.",
            "Fifth Avenue and Sunset Boulevard and Mill Road.",
        ),
        ("a st. bernard", "a st. bernard"),
        # TP-12: after a street's name, a word that starts sentences means the street ends
        # one, and an ordinary word means it's in the middle of a name.
        ("Baker St. He was happy.", "Baker Street. He was happy."),
        ("He lived on Baker St. He was happy.", "He lived on Baker Street. He was happy."),
        ("on Baker St. \u201cHe was happy.\u201d", "on Baker Street. \u201cHe was happy.\u201d"),
        ("She read the Wall St. Journal.", "She read the Wall Street Journal."),
        ("He lived on Elm Dr. The house was old.", "He lived on Elm Drive. The house was old."),
        ("on 5th St. The shop", "on fifth Street. The shop"),
        ("I saw the Dr. He was kind.", "I saw the Doctor. He was kind."),
        ("on Baker St. A man came", "on Baker Street. A man came"),
        ("on Baker St. I was happy", "on Baker Street. I was happy"),
        ("Dr. A. B. Smith", "Doctor A. B. Smith"),  # an initial, not a sentence's "A"
        # ...and before a name they are still a saint and a doctor.
        ("Dr. Watson", "Doctor Watson"),
        ("DR. WATSON said", "DOCTOR WATSON said"),
        ("Then Dr. Brown came.", "Then Doctor Brown came."),
        ("In London Dr. Brown practised.", "In London Doctor Brown practised."),
        ("He met Dr. Watson.", "He met Doctor Watson."),
        ("said Mr. St. John Rivers", "said Mister Saint John Rivers"),
        ("in the Faubourg St. Germain", "in the Faubourg Saint Germain"),
        ("Near St. Mark's", "Near Saint Mark's"),  # capitalised only to start the sentence
        ("Sir Hugh St. Clair came", "Sir Hugh Saint Clair came"),
        ("Mt. St. Helens", "Mount Saint Helens"),
        # Many saints' names are ordinary words too: after a name they are still saints.
        ("They stayed at the Hotel St. Louis.", "They stayed at the Hotel Saint Louis."),
        ("the old Fort St. Louis", "the old Fort Saint Louis"),
        ("the Rue St. Louis was crowded.", "the Rue Saint Louis was crowded."),
        ("They took the Missouri St. Louis train.", "They took the Missouri Saint Louis train."),
        ("the Piazza St. Mark", "the Piazza Saint Mark"),
        ("the Hotel St. Cloud", "the Hotel Saint Cloud"),
        ("the church of England St. Bride's", "the church of England Saint Bride's"),
        ("He said that John St. Mark was there.", "He said that John Saint Mark was there."),
        # Words that follow streets' names in bigger names, even at the start of a sentence.
        ("Wall St. Journal reported it.", "Wall Street Journal reported it."),
        ("the Bow St. Runners", "the Bow Street Runners"),
        ("at Liverpool St. Station", "at Liverpool Street Station"),
        # An initial isn't a sentence's first word, even after a capitalised word.
        ("Then Dr. A. B. Smith came.", "Then Doctor A. B. Smith came."),
        ("Yesterday Dr. A. Smith called.", "Yesterday Doctor A. Smith called."),
        ("Professor Dr. I. Newton", "Professor Doctor I. Newton"),
        ("In London St. A. was", "In London Saint A. was"),
        ("Then Dr. A.B. Smith came.", "Then Doctor A.B. Smith came."),
        # "Dr." ends a sentence as the word "doctor" only after "the", "my" and the like.
        ("Dr. So-and-so said", "Doctor So-and-so said"),
        ("I saw Dr. Now and Dr. Little.", "I saw Doctor Now and Doctor Little."),
        ("He said that Dr. So-and-so was coming.", "He said that Doctor So-and-so was coming."),
        ("Call my Dr. Then come back.", "Call my Doctor. Then come back."),
    ],
)
def test_saints_and_streets(written: str, spoken: str) -> None:
    assert say(written) == spoken
    assert prep_text(written) == spoken


def test_a_street_that_ends_a_sentence_keeps_its_full_stop() -> None:
    # TP-12: "Baker St. He was happy." was "Baker Saint He was happy.", one sentence.
    written = (
        "He lived on Baker St. He was happy. She read the Wall St. Journal. "
        "He lived on Elm Dr. The house was old."
    )
    assert split_sentences(prep_text(written)) == [
        "He lived on Baker Street.",
        "He was happy.",
        "She read the Wall Street Journal.",
        "He lived on Elm Drive.",
        "The house was old.",
    ]


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("trees, e.g. oak", "trees, for example oak"),
        ("trees (e.g., oak)", "trees (for example, oak)"),
        ("that is, i.e. the plot", "that is, that is the plot"),
        ("apples, pears, etc. Then", "apples, pears, et cetera. Then"),
        ("apples, pears, etc., and more", "apples, pears, et cetera, and more"),
        ("apples, pears, etc.", "apples, pears, et cetera."),
        ("Smith et al. found it", "Smith and others found it"),
        ("us vs. them", "us versus them"),
        ("us vs them", "us versus them"),
        ("cf. page", "compare page"),
        ("approx. 5 men", "approximately five men"),
        ("No. 5 and Nos. 6 and 7", "number five and numbers six and seven"),
        ("p. 12 and pp. 13-15", "page twelve and pages thirteen to fifteen"),
        ("Fig. 3 and Figs. 4 and 5", "figure three and figures four and five"),
        ("Vol. 2, ch. 4", "volume two, chapter four"),
        ("c. 1850", "circa eighteen fifty"),
        ("in 476 A.D. Then", "in four hundred seventy-six eh dee. Then"),
        ("in 476 A.D. 500 followed", "in four hundred seventy-six eh dee five hundred followed"),
        ("in 44 B.C.", "in forty-four bee see."),
        ("No. ", "No. "),
        ("Tom & Jerry", "Tom and Jerry"),
        ("§ 5", "section five"),
        # TP-13: "&c." is the old way of writing "etc." (Gibbon has 102 of them).
        ("The pope, cardinals, &c. were present.", "The pope, cardinals, et cetera were present."),
        ("cardinals, &c.", "cardinals, et cetera."),
        ("cardinals, &c. Then", "cardinals, et cetera. Then"),
        ("cardinals, &c., and", "cardinals, et cetera, and"),
        ("cardinals &c", "cardinals et cetera"),
        ("Smith &co.", "Smith &co."),
    ],
)
def test_latin_and_references(written: str, spoken: str) -> None:
    assert say(written) == spoken
    assert prep_text(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # TP-19: eSpeak read "ft." as "eff-tee", "oz." as the word "Oz" and "lb." as "el bee".
        ("5 ft. 10 in. and 2 oz. and 3 lb.",
         "five feet ten inches and two ounces and three pounds."),
        ("He was 5 ft. 10 in. tall.", "He was five feet ten inches tall."),
        ("He was 5 ft. 10 in.", "He was five feet ten inches."),
        ("He was 6 ft. He was tall.", "He was six feet. He was tall."),
        ("a 1 ft. rule and a 1 in. nail", "a one foot rule and a one inch nail"),
        ("5ft and 12in.", "five feet and twelve inches."),
        ("1 lb. of butter", "one pound of butter"),
        ("2 lbs. of flour", "two pounds of flour"),
        ("1½ oz. of salt", "one and a half ounces of salt"),
        ("½ lb. of butter", "one half pound of butter"),
        ("1 1/2 lbs. of sugar", "one and a half pounds of sugar"),
        ("0.5 kg", "zero point five kilograms"),
        ("1,250 ft.", "one thousand two hundred fifty feet."),
        ("5-6 ft. long", "five to six feet long"),
        ("2 cwt. of coal", "two hundredweight of coal"),
        ("1 cwt.", "one hundredweight."),
        ("2 doz. eggs", "two dozen eggs"),
        ("3 yds. of cloth", "three yards of cloth"),
        ("1 lb. beefsteak, with 1 pt. bitter", "one pound beefsteak, with one pint bitter"),
        ("2 pt. of milk", "two pints of milk"),
        ("12 km", "twelve kilometres"),
        ("1 km away", "one kilometre away"),
        ("10 cm and 5 mm", "ten centimetres and five millimetres"),
        ("60 mph", "sixty miles per hour"),
        ("1 mph", "one mile per hour"),
        ("100 km/h", "one hundred kilometres per hour"),
        ("2 tsp. and 1 tbsp.", "two teaspoons and one tablespoon."),
        ("a 40 hp engine", "a forty horsepower engine"),
        ("in 1500 km", "in one thousand five hundred kilometres"),  # a distance, not a year
        # Not units: "in" without its full stop is the word, and a unit needs a number.
        ("in the house", "in the house"),
        ("5 in the house", "five in the house"),
        ("1 in 5 men", "one in five men"),
        ("the ft. and the oz.", "the ft. and the oz."),
        ("The Wizard of Oz", "The Wizard of Oz"),
        ("Ft. Worth", "Fort Worth"),
        ("5 kms", "five kms"),
        ("B12 mg", "B12 mg"),
        # "pt." before a word about type is a printer's point.
        ("a 12 pt. font", "a twelve point font"),
        ("set in 10 pt. type", "set in ten point type"),
        ("a 12pt font", "a twelve point font"),
        # After "a", the amount describes the next word, and the unit is singular.
        ("a 12 in. ruler", "a twelve inch ruler"),
        ("an 8 in. pipe", "an eight inch pipe"),
        ("A 12 oz. glass", "A twelve ounce glass"),
        ("a 5 ft. 10 in. man", "a five foot ten inch man"),
        ("a 1\u00bd lb. loaf", "a one and a half pound loaf"),
        # ...and so is the end of a range after "a".
        ("a 5-10 lb. bag", "a five to ten pound bag"),
        ("a 2 to 3 ft. drop", "a two to three foot drop"),
        ("a 10 x 12 ft. room", "a ten x twelve foot room"),
        ("a 70-200mm lens", "a seventy to two hundred millimetre lens"),
        ("It was 200-1000 mm long.", "It was two hundred to one thousand millimetres long."),
        ("Malta 2 lb.", "Malta two pounds."),
        ("a mountain 500 ft. high", "a mountain five hundred feet high"),
        # Stone, the British weight: with a space and its full stop, and not an ordinal.
        ("She weighed 9 st. 4 lb.", "She weighed nine stone four pounds."),
        ("He was 14 st.", "He was fourteen stone."),
        ("He lost 11 st. in a year.", "He lost eleven stone in a year."),
        ("He came 1st.", "He came first."),
        ("the 21 st. of May", "the twenty-one st. of May"),
        # ...or without it, before a number of pounds.
        ("He weighed 9 st 4 lbs and more.", "He weighed nine stone four pounds and more."),
        ("12st 7lb, 11 st 4½ lbs", "twelve stone seven pounds, eleven stone four and a half "
         "pounds"),
        ("the 1st 4 lbs, 21 st 4 lbs", "the first four pounds, twenty-one st four pounds"),
        ("He was 9 st", "He was nine st"),
        ("10 St. James's Square", "ten Saint James's Square"),
        # "in", "mi" and "m" before a power are units: a PDF keeps "40 in²" as "40 in^2".
        ("It was 40 in^2 or so.", "It was forty inches squared or so."),
        ("3 mi^2 across and 3 mi. more", "three miles squared across and three miles more"),
        ("It held 5 m^3 of water.", "It held five metres cubed of water."),
        ("1 m^2 of it", "one metre squared of it"),
        ("and 3 m.^2 more", "and three metres squared more"),
        # ...but not without one: "3 mi", "5 m" (minutes or millions) and "5 m." stay.
        ("3 mi across, 5 m later, 5 m.", "three mi across, five m later, five m."),
        # "m" stuck to its number, or with a sign after its power, is a letter in algebra.
        ("Solve 2m^2 + 3m + 1 = 0.", "Solve two m squared + three m + one = zero."),
        ("Solve 2m² + 3m + 1 = 0.", "Solve two m squared + three m + one = zero."),
        ("so 4m^2 - 1 is odd", "so four m squared - one is odd"),
        ("where 9 m^2 = 81", "where nine m squared = eighty-one"),
        ("It was 12 m^2, in all.", "It was twelve metres squared, in all."),
        # A year after "in" and the like stays a year: the power was its footnote marker.
        ("It ran in 1905 in^2 the morning.", "It ran in nineteen oh five in squared the morning."),
        ("It was 1905 in^2 of tin.",
         "It was one thousand nine hundred five inches squared of tin."),
        ("about 40 in.^2, then", "about forty inches squared, then"),
        # A sign before the amount makes "m" a letter too, so both powers read alike.
        ("a 2 m^2 \u00d7 3 m^2 floor", "a two m squared \u00d7 three m squared floor"),
        ("a 12 m^2 + 3 m^2 floor", "a twelve m squared + three m squared floor"),
        ("a 10-12 m^2 room", "a ten to twelve metre squared room"),
        # A clock time before a unit and its power reads as an amount, without a crash.
        ("They met at 8.45 m^2 later.",
         "They met at eight point four five metres squared later."),
        ("at 8.45 in^2 of it", "at eight point four five inches squared of it"),
        ("They met at 8.45 st 4 lbs later.",
         "They met at eight point four five stone four pounds later."),
    ],
)  # fmt: skip
def test_units_after_a_number(written: str, spoken: str) -> None:
    assert prep_text(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # TP-23: eSpeak read these symbols out by name ("king asterisk", "tilde five").
        ("The old king* was dead.", "The old king was dead."),
        ("The old king*, and the queen", "The old king, and the queen"),
        ("He was dead.* Then", "He was dead. Then"),
        ("\u201cGo,\u201d* he said", "\u201cGo,\u201d he said"),
        ("in 1066** and", "in ten sixty-six and"),
        ("* The king died in 1066.", "The king died in ten sixty-six."),
        ("*The king died.", "The king died."),
        # Gibbon (Gutenberg #731) runs Milman's notes into the paragraph.
        (
            "the age of a tribune. * Note: These details",
            "the age of a tribune. Note: These details",
        ),
        ("in a separate posting. *** We would ask", "in a separate posting. We would ask"),
        ("he said.\u201d * Note: It", "he said.\u201d Note: It"),
        ("It was ~5 miles away.", "It was about five miles away."),
        ("~ 5 men", "about five men"),
        ("The #1 hit", "The number one hit"),
        ("Room # 12", "Room number twelve"),
        ("\u00a7\u00a7 5-7", "sections five to seven"),
        ("see \u00a7\u00a7 5 and 6", "see sections five and six"),
        # Left alone: a scene break, arithmetic and symbols that aren't markers.
        ("* * *", "* * *"),
        ("WHALE. * * * Sw. and Dan.", "WHALE. * * * Sw. and Dan."),  # an elision, not a note
        ("5 * 3", "five * three"),
        ("d*mn", "d*mn"),
        ("5~6", "five~six"),
        ("C#5", "C#five"),  # a note, not "number": as on main
        ("issue #", "issue #"),
        # Emphasis in plain-text books: both asterisks go, not just the closing one.
        ("a *very* good thing", "a very good thing"),
        ("a *very good* thing", "a very good thing"),
        ("a **bold** move", "a bold move"),
        ("*BEFORE!* YOU USE IT", "BEFORE! YOU USE IT"),
        ("the king.* *Note* the", "the king. Note the"),
        ("Quis?[*] [*] What", "Quis?[*] [*] What"),
        # A name's hidden letters: the letters that are there are read, without "asterisk".
        ("Marquis de Sass****, private", "Marquis de Sass, private"),
        ("M. de Cl****** T******* was", "M. de Cl T was"),
        ("the Rue M***** on", "the Rue M on"),
    ],
)
def test_symbols_that_espeak_reads_out(written: str, spoken: str) -> None:
    assert prep_text(written) == spoken


def test_a_plain_text_books_footnote_markers_are_not_voiced(tmp_path: Path) -> None:
    # TP-23, from a reader to the chunks the voice gets: the markers go, every word stays.
    # (Written for this test.)
    book_file = tmp_path / "asterisk.txt"
    book_file.write_text(
        "The Asterisk Test\n\nCHAPTER I.\n\n"
        "The old king* was dead, and the queen ruled alone.\n\n"
        "* The king died in 1066.\n\nIt was ~5 miles away, the #1 inn.\n\n* * *\n\nThe End.\n",
        encoding="utf-8",
    )
    book = clean(read_book(book_file)).book
    texts = [chunk.text for chapter in plan_chunks(book, 200) for chunk in chapter]
    assert texts[-5:] == [
        "The old king was dead, and the queen ruled alone.",
        "The king died in ten sixty-six.",
        "It was about five miles away, the number one inn.",
        "* * *",
        "The End.",
    ]
    for paragraph in (paragraph for chapter in book.chapters for paragraph in chapter.paragraphs):
        assert words_lost(paragraph, say(paragraph), english.consumed_words) == []


# --- French titles, maths words and squared units ----------------------------------------------

# Each was garbled or silent on main with Tomecast's eSpeak: "Mme." was "M M E", "x > 5" was
# "x five", "sinh x" was "sin x", "5 cm³" was "five C M three" and "3 sq. ft." "three S Q F T".
_TITLES_MATHS_AND_UNITS = [
    # French titles before a name, with a full stop or without one.
    ("He met Mme. Sofronie.", "He met Madame Sofronie."),
    ("Messrs. Smith and Mlle. Dupont", "Messieurs Smith and Mademoiselle Dupont"),
    ("Mmes. Roland and Vernet", "Mesdames Roland and Vernet"),
    ("the Mlles. Bennet", "the Mesdemoiselles Bennet"),
    ("Mme Bovary and Mlle Reuss", "Madame Bovary and Mademoiselle Reuss"),
    ("MME. BOVARY", "MADAME BOVARY"),
    # Before a particle, as English translations of French novels have them, and on their
    # own: "Madame" never loses a word, and "M M E" always garbles.
    ("Mme. de Staël wrote.", "Madame de Staël wrote."),
    ("To Mme. de Chevreuse.", "To Madame de Chevreuse."),
    ("Mlle. de Scudéry and Mme. d\u2019Aiguillon", "Mademoiselle de Scudéry and Madame "
     "d\u2019Aiguillon"),
    ("Mme. d'Épinay and Mme. la marquise", "Madame d'Épinay and Madame la marquise"),
    ("Messrs. de Montmorency", "Messieurs de Montmorency"),
    ("Mme de Staël", "Madame de Staël"),
    ("the Mme. said", "the Madame said"),
    ("the Mme said", "the Madame said"),
    ("He bowed to the Mme.", "He bowed to the Madame."),  # its full stop ends the sentence
    ("\u201cMme.,\u201d he said", "\u201cMadame,\u201d he said"),
    ("Mr. and Mrs. Jones", "Mister and Missus Jones"),  # as before
    # Comparisons between operands.
    ("x > 5 and y < 3", "x greater than five and y less than three"),
    ("if x<5 then", "if x less than five then"),
    ("a <= b and c >= d", "a less than or equal to b and c greater than or equal to d"),
    ("(a + b) > c", "(a + b) greater than c"),
    ("x < \u22122 or x>-1", "x less than minus two or x greater than minus one"),
    ("if 2x > 3y", "if two x greater than three y"),
    # A minus with a hyphen and a decimal with no leading zero, on either sign.
    ("x > -1 and x < -2", "x greater than minus one and x less than minus two"),
    ("(p < .05) and (p > .5)", "(p less than point zero five) and (p greater than point five)"),
    # A function's name on the right: the second sign of a chain.
    ("sinh u > u > tanh u.", "hyperbolic sine u greater than u greater than hyperbolic tangent "
     "u."),
    # A sign right before a number, with no operand before it.
    ("a dose of <5 mg", "a dose of less than five milligrams"),
    ("temperature >30 degrees (>30)", "temperature greater than thirty degrees (greater than "
     "thirty)"),
    ("the <=5 mg dose", "the less than or equal to five milligrams dose"),
    # Roots before a bracket, and the fourth root, which eSpeak doesn't say.
    ("\u221a(x + 1)", "the square root of (x + one)"),
    ("\u221b(x + 1)", "the cube root of (x + one)"),
    ("\u221c16", "the fourth root of sixteen"),
    ("so 2\u221a(3)", "so two square root of (three)"),
    # Hyperbolic functions and "nth".
    ("sinh x and tanh x", "hyperbolic sine x and hyperbolic tangent x"),
    ("sech x, csch x, cosech x and coth x", "hyperbolic secant x, hyperbolic cosecant x, "
     "hyperbolic cosecant x and hyperbolic cotangent x"),
    ("sinh x and cosh(2t)", "hyperbolic sine x and hyperbolic cosine (two t)"),
    ("sinh^2 x + cosh^2 x", "hyperbolic sine squared x + hyperbolic cosine squared x"),
    ("the nth time, to the Nth degree", "the enth time, to the Enth degree"),
    ("tanh x\u2032 and sech o", "hyperbolic tangent x prime and hyperbolic secant o"),
    # A unit of length before a power, and "sq." before one.
    ("5 cm\u00b3 of water", "five centimetres cubed of water"),
    ("an area of 12 m\u00b2", "an area of twelve metres squared"),
    ("6 in.\u00b2 of board", "six inches squared of board"),
    ("1 m\u00b3 and 3 mm\u00b3", "one metre cubed and three millimetres cubed"),
    ("10 km\u00b2 of forest.", "ten kilometres squared of forest."),
    ("5 ft\u00b2, 2 yd\u00b2 and 4 mi\u00b2", "five feet squared, two yards squared and four "
     "miles squared"),
    ("the 10 m^2 plot", "the ten metres squared plot"),
    ("a 12m\u00b2 room", "a twelve metre squared room"),
    ("5 cm^2 of cloth", "five centimetres squared of cloth"),  # as before
    ("3 sq. ft.", "three square feet."),
    ("3 sq. ft. of it", "three square feet of it"),
    ("100 sq ft and 5 sq. m of land", "one hundred square feet and five square metres of land"),
    ("1 sq. mi.", "one square mile."),
    ("100 sq in, or 3 sq. in. of it", "one hundred square inches, or three square inches of it"),
    ("at $5 per sq. ft. and a sq. mi. of land", "at five dollars per square foot and a square "
     "mile of land"),
    # Operands the comparison rule once missed: a raised power, a fraction, a sign that stands
    # for an operand, capitals, a word before a number, and a root or currency sign after.
    ("if x\u00b2 < 4 then", "if x squared less than four then"),
    ("a\u00b2 + b\u00b2 > c\u00b2", "a squared + b squared greater than c squared"),
    ("that is, p\u00b2 > 4r", "that is, p squared greater than four r"),
    ("if q\u00b2 < 4l\u00b3", "if q squared less than four l cubed"),
    ("3 1\u20444 < \u03c0", "three and one quarter less than \u03c0"),
    ("x > \u00bd", "x greater than one half"),
    ("if \u2206 < 0, there are", "if \u2206 less than zero, there are"),
    ("|f(z)| > P", "|f(z)| greater than P"),
    ("ac > b\u00b2", "ac greater than b squared"),
    ("BG + GH > BH", "BG + GH greater than BH"),
    ("AE : AG > 12 : 5", "AE : AG greater than twelve : five"),
    ("no divisor > 1 in common", "no divisor greater than one in common"),
    ("a positive integer < n", "a positive integer less than n"),
    ("has no root > 4", "has no root greater than four"),
    ("x < \u221a2", "x less than \u221atwo"),
    ("the price < $5 here", "the price less than five dollars here"),
    ("x > $5 here", "x greater than five dollars here"),
    ("30\u00b0 > 20\u00b0", "thirty\u00b0 greater than twenty\u00b0"),
    # Operands that an earlier rule once turned into words before the comparison rule ran.
    ("p < 5% here", "p less than five percent here"),
    ("(example: >10% cover = 1, <10% cover = 0)", "(example: greater than ten percent cover = "
     "one, less than ten percent cover = zero)"),
    ("if x\u00b2 + y\u00b2 < 1 the point is inside", "if x squared + y squared less than one "
     "the point is inside"),
    ("when n\u00b2 > 100", "when n squared greater than one hundred"),
    (">90% of them", "greater than ninety percent of them"),
    # "<3" before a measure, and a spaced "I < 3" before maths, aren't hearts.
    ("a dose of <3 mg daily", "a dose of less than three milligrams daily"),
    ("in <3% of cases", "in less than three percent of cases"),
    ("I < 3 and x > 2", "I less than three and x greater than two"),
    # Hyperbolic functions before a short bracket after a space, and before two letters
    # where another function shows it is maths.
    ("sinh (2t) and tanh (x)", "hyperbolic sine (two t) and hyperbolic tangent (x)"),
    ("A cosh mx + B sinh mx", "A hyperbolic cosine mx + B hyperbolic sine mx"),
    ("gd v = cosh (sec v) = sinh (tan v)", "gd v = hyperbolic cosine (sec v) = hyperbolic sine "
     "(tan v)"),
    ("= 2 cosh (2u + \u2206u) sinh \u2206u", "= two hyperbolic cosine (two u + \u2206u) "
     "hyperbolic sine \u2206u"),
    # A chain through dots, and letters after a sign with no space.
    ("where k1 > k2 > \u00b7 \u00b7 \u00b7 > kt", "where k1 greater than k2 greater than "
     "\u00b7 \u00b7 \u00b7 greater than kt"),
    ("if a < b < c \u00b7 \u00b7 \u00b7 < l, and", "if a less than b less than c \u00b7 \u00b7 "
     "\u00b7 less than l, and"),
    ("the real roots > a or more", "the real roots greater than a or more"),
    ("x<a and i>j", "x less than a and i greater than j"),
    ("therefore BC is > BH.", "therefore BC is greater than BH."),
    ("|f(z)| > \u03c1n(1 \u2212 p)", "|f(z)| greater than \u03c1n(one \u2212 p)"),
    # A French title before punctuation, and "sq." before a unit written in full.
    ("Mme, said he.", "Madame, said he."),
    ("\u201cMme!\u201d he cried.", "\u201cMadame!\u201d he cried."),
    ("5 sq. miles of land and 100 sq feet", "five square miles of land and one hundred square "
     "feet"),
    ("an area of 1500 in\u00b2 of board", "an area of one thousand five hundred inches squared "
     "of board"),
    # "by" shows a year before "in^2", but superscript digits left there would be silent.
    ("cut by 1500 in\u00b2 of tin", "cut by one thousand five hundred inches squared of tin"),
    # "m" is metres after "less than" in prose, and always with a full stop.
    ("a floor of less than 12 m\u00b2 or area > 5 m^2", "a floor of less than twelve metres "
     "squared or area greater than five metres squared"),
    ("3 m.\u00b2 + 2 m.^2", "three metres squared + two metres squared"),
    # A chain with no spaces around a letter: once only its first sign was said.
    ("if 0<x<1 then", "if zero less than x less than one then"),
    ("for 0<p<1 we have a<b<c", "for zero less than p less than one we have a less than b less "
     "than c"),
    ("if 1>x>0 then x>y>z", "if one greater than x greater than zero then x greater than y "
     "greater than z"),
    ("-1<x<1 and 0<r<=1", "minus one less than x less than one and zero less than r less than or "
     "equal to one"),
    ("(0<\u03b8<\u03c0) or 2<n<10", "(zero less than \u03b8 less than \u03c0) or two less than n "
     "less than ten"),
    ("0 < x < 1, 0<x <1 and 0< x<1", "zero less than x less than one, zero less than x less than "
     "one and zero less than x less than one"),
    # A space before the number, where nothing stands before the sign.
    ("mild (< 10 mg) or severe (> 20 mg)", "mild (less than ten milligrams) or severe (greater "
     "than twenty milligrams)"),
    ("(< 5%), [< 5 mg] and ( > 5 )", "(less than five percent), [less than five milligrams] and "
     "( greater than five )"),
    ("Age: < 18", "Age: less than eighteen"),
    ("Age: > 65", "Age: greater than sixty-five"),
    ("small, < 5 cm; large, > 9 cm", "small, less than five centimetres; large, greater than "
     "nine centimetres"),
    ("< 18", "less than eighteen"),  # a table's cells
    ("> 65", "greater than sixty-five"),
    ("< 3", "less than three"),
    ("> 65 years", "greater than sixty-five years"),
    ("> 5%", "greater than five percent"),
    ("2-<6 years", "two- less than six years"),
    # A space on one side only, and a word or a name that touches the sign.
    ("x< 5 and x <y and x >-1", "x less than five and x less than y and x greater than minus one"),
    ("aged<18 and pH<7", "aged less than eighteen and pH less than seven"),
    ("aged<18 and pH>7", "aged less than eighteen and pH greater than seven"),
    # A word on the right of what is clearly a formula.
    ("if b\u00b2 < ac then", "if b squared less than ac then"),
    ("if x > the mean and n > max(a, b)", "if x greater than the mean and n greater than max(a, "
     "b)"),
    # A quoted line's maths is still said: a formula stands before the sign.
    ("> If x > 5 then b\u00b2 > 4", "> If x greater than five then b squared greater than four"),
    # Raised digits after a hyperbolic function.
    ("cosh\u00b2 x \u2212 sinh\u00b2 x = 1", "hyperbolic cosine squared x \u2212 hyperbolic sine "
     "squared x = one"),
    ("tanh\u00b3 x and sinh\u2074(x)", "hyperbolic tangent cubed x and hyperbolic sine to the "
     "power of four (x)"),
    ("sech\u00b2 x and tanh\u00b2x", "hyperbolic secant squared x and hyperbolic tangent squared "
     "x"),
    ("A cosh\u00b2 mx + B sinh\u00b2 mx", "A hyperbolic cosine squared mx + B hyperbolic sine "
     "squared mx"),
    # French titles in capitals, a possessive, and one that ends its sentence.
    ("MME. BOVARY and MESSRS SMITH AND CO", "MADAME BOVARY and MESSIEURS SMITH AND CO"),
    ("MME DE STAEL, MLLE LEE", "MADAME DE STAEL, MADEMOISELLE LEE"),
    ("MME D\u2019AGOULT and MMES DE LA TOUR", "MADAME D\u2019AGOULT and MESDAMES DE LA TOUR"),
    ("Mme\u2019s hat and Mlle's glove", "Madame\u2019s hat and Mademoiselle's glove"),
    ("He bowed to the Mme. Then he left.", "He bowed to the Madame. Then he left."),
    ("MME. DE LA TOUR and MMES. ROLAND", "MADAME DE LA TOUR and MESDAMES ROLAND"),
    # A name that stars hide goes as on main, now after the title said in full.
    ("Mme. *** was there.", "Madame was there."),
    ("Mlle. *** said to Mr. ***, who", "Mademoiselle said to Mister, who"),
    # A function with a number, a fraction, a power or a bracket joined to its front.
    ("sinh 3x = 3sinh x + 4sinh\u00b3 x", "hyperbolic sine three x = three hyperbolic sine x + "
     "four hyperbolic sine cubed x"),
    ("sinh 2x = 2sinh x cosh x", "hyperbolic sine two x = two hyperbolic sine x hyperbolic "
     "cosine x"),
    ("2sinh(x) and 2cosh x", "two hyperbolic sine (x) and two hyperbolic cosine x"),
    ("\u00bdsinh 2x and x\u00b2sinh x", "one half hyperbolic sine two x and x squared hyperbolic "
     "sine x"),
    ("2cosh\u00b2 (x + 1) and (a + b)tanh x", "two hyperbolic cosine squared (x + one) and (a + b) "
     "hyperbolic tangent x"),
    # Beside another of the functions "cosh" and "sech" are never the club or "such".
    ("(Use tables of cos, sin, cosh, sinh.)", "(Use tables of cos, sin, hyperbolic cosine, "
     "hyperbolic sine.)"),
    ("tanh\u00b2 + sech\u00b2 = 1", "hyperbolic tangent squared + hyperbolic secant squared = one"),
    # "sinh" is a Vietnamese word and a Lao skirt too, so something has to show that it is the
    # function: what it takes, a power, a factor in a formula, another function, or what its
    # paragraph is about.
    ("the sinh function", "the hyperbolic sine function"),
    ("tables of sinh and tanh", "tables of hyperbolic sine and hyperbolic tangent"),
    ("the functions sinh and arctan", "the functions hyperbolic sine and arctan"),
    ("a tanh layer after the sigmoid", "a hyperbolic tangent layer after the sigmoid"),
    ("sinh and its inverse", "hyperbolic sine and its inverse"),
    ("a tanh nonlinearity", "a hyperbolic tangent nonlinearity"),
    ("The graph of sinh is steep.", "The graph of hyperbolic sine is steep."),
    ("The power series of sinh has odd powers.", "The power series of hyperbolic sine has odd "
     "powers."),
    ("Here sinh is half of e^x \u2212 e^\u2212x.", "Here hyperbolic sine is half of e^x \u2212 "
     "e^\u2212x."),
    ("the tanh-sinh rule, the sinh-Gordon equation", "the hyperbolic tangent-hyperbolic sine rule, "
     "the hyperbolic sine-Gordon equation"),
    ("Find sinh 2 to four places.", "Find hyperbolic sine two to four places."),
    ("a wave of speed tanh ka", "a wave of speed hyperbolic tangent ka"),
    ("the current is sinh \u03baa", "the current is hyperbolic sine \u03baa"),
    ("3sinh (2x + 1)", "three hyperbolic sine (two x + one)"),
    ("the sinh of x, and y = tanh mx", "the hyperbolic sine of x, and y = hyperbolic tangent mx"),
    ("sinh 2, sinh \u22121 and tanh \u03b8", "hyperbolic sine two, hyperbolic sine minus one and "
     "hyperbolic tangent \u03b8"),
    ("so sinh a = cosh a", "so hyperbolic sine a = hyperbolic cosine a"),
    ("sinh to the power of three", "hyperbolic sine to the power of three"),
    # What they take is as written when the rule runs: a fraction the PDF reader writes was once
    # "one half" by then. (These are lines of McMahon's "Hyperbolic Functions".)
    ("1 + tanh 1\u20442 u", "one + hyperbolic tangent one half u"),
    ("y = mx + B sinh nx,", "y = mx + B hyperbolic sine nx,"),
    ("sinh iy = iy + (iy)^3", "hyperbolic sine iy = iy + (iy) cubed"),
    ("deflection = m(l \u2212 tanh nl)", "deflection = m(l \u2212 hyperbolic tangent nl)"),
    ("tanh \u221e = 1", "hyperbolic tangent \u221e = one"),
    ("x = \u2212 tanh cos 2x", "x = \u2212 hyperbolic tangent cos two x"),
    ("= m sinh mu.", "= m hyperbolic sine mu."),
    # Letters that are Vietnamese words too, where a formula goes on or another function stands.
    ("sinh ky = 0", "hyperbolic sine ky = zero"),
    ("it varies as sin ax sinh ay.", "it varies as sin ax hyperbolic sine ay."),
    ("so X = A sinh ky.", "so X = A hyperbolic sine ky."),
    ("then b = sinh a.", "then b = hyperbolic sine a."),
    ("where sinh 2 is 3.627", "where hyperbolic sine two is three point six two seven"),
    ("given by W = H sinh , in which", "given by W = H hyperbolic sine , in which"),
    ("(Find sinh\u22121 in the tables for sinh.)", "(Find hyperbolic sine\u2212one in the tables "
     "for hyperbolic sine.)"),
    ("sinh\u00b2x, or tanh (2\u03c0ft)", "hyperbolic sine squared x, or hyperbolic tangent (two "
     "\u03c0ft)"),
    ("tanh ((x \u2212 1)a), sinh (x\u00b2)", "hyperbolic tangent ((x \u2212 one)a), hyperbolic "
     "sine (x squared)"),
    # The names eSpeak says right need none beside "sinh" or "tanh". On their own they stay as
    # written, but a power is still said.
    ("the sinh and the cosh", "the hyperbolic sine and the hyperbolic cosine"),
    ("cosh\u00b2 x and sech\u00b3(2t)", "cosh squared x and sech cubed (two t)"),
    ("coth\u00b2x \u2212 1, cosh^2 x", "coth squared x \u2212 one, cosh squared x"),
    # A root after "the" or "a" has no second "the". After "that" it does: "so that √(x)" is.
    ("take the \u221a(x + 1) or a \u221a(y)", "take the square root of (x + one) or a square root "
     "of (y)"),
    ("so that \u221a(x) is odd", "so that the square root of (x) is odd"),
    # A number under a root and one after a slash are no date.
    ("sin x = \u221a2/2, cos x = \u221a3/2", "sin x = \u221atwo slash two, cos x = \u221athree "
     "slash two"),
    ("2\u221a3/3 or \u221a 5/5", "two\u221athree slash three or \u221a five slash five"),
    ("\u221a(3/2) and \u221c3/2", "the square root of (three slash two) and the fourth root of "
     "three slash two"),
    ("x^(3/2), \u221a[5](3/2), sinh(3/2)", "x^(three slash two), root five of (three slash two), "
     "hyperbolic sine (three slash two)"),
    ("cosh(3/2) and cos(3/2)", "cosh(three slash two) and cos(three slash two)"),
    # Which root it is may be raised before the sign, or in brackets after it.
    ("\u00b3\u221a(8), a \u00b3\u221a8, \u2075\u221ax", "the cube root of (eight), a cube root of "
     "eight, root five of x"),
    ("\u221a[3](8), \u221a[n]{x} or \u221a[5]", "the cube root of (eight), root n of {x} or the "
     "square root of [five]"),
    ("x\u00b2\u221a(y) at sea.\u00b3\u221a2", "x squared square root of (y) at "
     "sea.\u00b3\u221atwo"),
    # "sqft" and the like in one word.
    ("a 1,200 sqft flat, or 100 sqm", "a one thousand two hundred square foot flat, or one hundred "
     "square metres"),
    ("$5 per sqft and 100 sqin of tin", "five dollars per square foot and one hundred square "
     "inches of tin"),
    # After a fraction with no space, as "2\u00bdft" is.
    ("a 2\u00bdsq ft tile, \u00bdsqm, 2\u00bdsq. miles", "a two and a half square foot tile, one "
     "half square metre, two and a half square miles"),
]  # fmt: skip

# The same symbols and words where they are something else: left as they are, but for their
# numbers, which are said as before.
_NOT_TITLES_MATHS_OR_UNITS = [
    # Dates, after words that a formula has too.
    ("at the root of 9/11", "at the root of September eleventh"),
    ("greater than 9/11", "greater than September eleventh"),
    ("> quoted line", "> quoted line"),
    ("a <- b and a -> b", "a <- b and a -> b"),
    ("a => b, a <=> b and x <> y", "a => b, a <=> b and x <> y"),
    ("I <3 you", "I <three you"),  # a heart, its spaces unlike a comparison's
    ("I<3 you", "I<three you"),
    ("<b>bold</b> and <i>x</i>", "<b>bold</b> and <i>x</i>"),
    ("File > Open", "File > Open"),
    ("struck him with a cosh.", "struck him with a cosh."),
    # Dialect "such" in Dickens and Twain, and an elided "seventh".
    (
        "at sech a time, betwixt two sech, sech poor lambs",
        "at sech a time, betwixt two sech, sech poor lambs",
    ),
    ("Beyond the sev\u2019nth, and the sev'nth", "Beyond the sev\u2019nth, and the sev'nth"),
    # Angle brackets in one run of text: a stamp in a scanned report, a tag.
    ("VerDate Sep<11>2014 15:47", "VerDate Sep<eleven>two thousand fourteen fifteen forty-seven"),
    ("x<y>z", "x<y>z"),
    ("VerDate Sep<1 1>2014", "VerDate Sep<one one>two thousand fourteen"),
    ("a cosh and a knife", "a cosh and a knife"),
    ("a cosh I had", "a cosh I had"),
    ("a cosh (truncheon) in his coat", "a cosh (truncheon) in his coat"),
    ("a cosh (blackjack) or a cosh [club]", "a cosh (blackjack) or a cosh [club]"),
    ("a cosh to the head", "a cosh to the head"),
    ("a cosh 2 feet long", "a cosh two feet long"),
    ("a cosh = a club", "a cosh = a club"),
    ("cosh x = 1 and sech(2t)", "cosh x = one and sech(two t)"),
    ("the coth was laid for 5", "the coth was laid for five"),  # a misprinted "cloth"
    # Vietnamese: a fruit shake, a student, birth, medical hygiene, and "smelly".
    ("a sinh to bo (avocado shake) at 5", "a sinh to bo (avocado shake) at five"),
    ("The word hoc sinh means student.", "The word hoc sinh means student."),
    ("the sinh vien and ve sinh", "the sinh vien and ve sinh"),
    ("hoc sinh nu = a schoolgirl", "hoc sinh nu = a schoolgirl"),
    ("a fruit shake = sinh to, 2 of them", "a fruit shake = sinh to, two of them"),
    (
        "sinh (to be born), sinh (v.) and sinh (12)",
        "sinh (to be born), sinh (v.) and sinh (twelve)",
    ),
    ("sinh (\u751f), sinh [1] and sinh[2]", "sinh (\u751f), sinh [one] and sinh[two]"),
    ("sinh o Hue, sinh 2 con, ve sinh y te", "sinh o Hue, sinh two con, ve sinh y te"),
    ("hoc sinh ay, ve sinh ky, sinh 2 be", "hoc sinh ay, ve sinh ky, sinh two be"),
    ("hoc sinh tan o truong, sinh y khoa", "hoc sinh tan o truong, sinh y khoa"),
    (
        "Anh (sinh 1945) and Lan, sinh 12/5/1945",
        "Anh (sinh one thousand nine hundred forty-five) and Lan, sinh December fifth, "
        "nineteen forty-five",
    ),
    ("mui tanh, a fishy smell", "mui tanh, a fishy smell"),
    # A Lao skirt, and a slip for "than".
    ("Lao women wear a silk sinh.", "Lao women wear a silk sinh."),
    ("The sinh also functions as a belt.", "The sinh also functions as a belt."),
    (
        "It is an integral part of it, like the sinh.",
        "It is an integral part of it, like the sinh.",
    ),
    ("a sinh 2 metres long (a tan sinh)", "a sinh two metres long (a tan sinh)"),
    ("no more tanh five men, rather tanh wait", "no more tanh five men, rather tanh wait"),
    ("Sinh Nguyen and Tanh", "Sinh Nguyen and Tanh"),
    ("5 m away", "five m away"),  # minutes, a million or metres: eSpeak's "M"
    ("so 2m\u00b2 + 3m = 0", "so two m squared + three m = zero"),  # a variable in a formula
    ("(4m\u00b2)", "(four m squared)"),
    # "sq." is also "sequens" in scholarly books: "in" before a word is the word.
    (
        "See p. 120 sq. in the second edition.",
        "See page one hundred twenty sq. in the second edition.",
    ),
    ("Cf. sq. in the notes.", "Cf. sq. in the notes."),
    ("100 sq in of board", "one hundred sq in of board"),
    # A note's mark after the word "in", which a year comes before.
    ("He was born in 1859 in\u00b3 London.", "He was born in eighteen fifty-nine in\u00b3 London."),
    # Dialect elisions after "sech" and "cosh", and "Nth" for North.
    ("I never see sech o' them", "I never see sech o' them"),
    ("a cosh o\u2019 lead", "a cosh o\u2019 lead"),
    ("Nth Wales and Nth Yorkshire", "Nth Wales and Nth Yorkshire"),
    ("\u221a2 and \u221a\u22122", "\u221atwo and \u221aminus two"),  # eSpeak says "square root"
    ("the sq. of it", "the sq. of it"),
    # A menu path with capitals, a spaced heart, and a stamp glued to a word.
    ("Home > FAQ", "Home > FAQ"),
    ("I < 3 you", "I < three you"),
    # "cosh" and "sech" in prose before a bracket with spaces in it, and before "o" and a word.
    ("a cosh (a club) in his hand", "a cosh (a club) in his hand"),
    ("at sech (as I said) a time", "at sech (as I said) a time"),
    ("at sech o them", "at sech o them"),
    ("He lived at Nth. Shields.", "He lived at Nth. Shields."),  # North
    # "in" and a note's mark after a year, before a lowercase word too.
    (
        "born in 1859 in\u00b3 a small town",
        "born in eighteen fifty-nine in\u00b3 a small town",
    ),
    # A spaced "m" in a formula that has a bare "m" too: a variable.
    ("x = 2 m^2 - 4 m + 4", "x = two m squared - four m + four"),
    # ...and so it is next to a comparison, whose sign is words by then.
    (
        "9 m^2 > 8 and 9m\u00b2 < n",
        "nine m squared greater than eight and nine m squared less than n",
    ),
    ("if n\u00b2 > 3 m\u00b2 then", "if n squared greater than three m squared then"),
    (
        "12 m\u00b2 + 3 m\u00b2 = 15 m\u00b2",
        "twelve m squared + three m squared = fifteen m squared",
    ),
    # After money, "m" is millions and "in" the word.
    ("It cost \u00a32m\u00b2 more", "It cost two million pounds squared more"),
    ("He paid \u00a33 in^2 the end", "He paid three pounds in squared the end"),
    ("See p. 45 sq. The end.", "See page forty-five sq. The end."),
    # Angle brackets with spaces in them, and a page number between arrows.
    ("the vector <1, 2, 3> is long", "the vector <one, two, three> is long"),
    (
        "on <5 March 1999> he wrote",
        "on <the fifth of March, nineteen ninety-nine> he wrote",
    ),
    ("page < 5 > of ten", "page < five > of ten"),
    ("<font size=2> 5 men <b class=y>z", "<font size=two> five men <b class=y>z"),
    # Menu paths with a number.
    ("Home > 2024 > March", "Home > two thousand twenty-four > March"),
    ("Settings > 3D view", "Settings > three D view"),
    (
        "Security > 2-Step Verification, Insert > 3-D Models",
        "Security > two-Step Verification, Insert > three-D Models",
    ),
    ("you<3 and Love you! < 3", "you<three and Love you! < three"),
    ("The Magi | < The Four Million | Home", "The Magi | < The Four Million | Home"),
    # A club and a note's mark, and an acronym.
    ("struck with a cosh\u00b2 and", "struck with a cosh\u00b2 and"),
    ("50 MME DAILY and the MME IN use", "fifty MME DAILY and the MME IN use"),
    # The acronym (a dose in morphine milligram equivalents) at the end of a sentence.
    ("The dose was 50 MME.", "The dose was fifty MME."),
    ("not over 90 MME. Patients at risk", "not over ninety MME. Patients at risk"),
    ("the average daily MME. We found", "the average daily MME. We found"),
    ("OVER 90 MME. PATIENTS AT RISK", "OVER ninety MME. PATIENTS AT RISK"),
    ("CALCULATING THE TOTAL MME DOSE", "CALCULATING THE TOTAL MME DOSE"),
    ("HIGH MME DOSES RAISE THE RISK", "HIGH MME DOSES RAISE THE RISK"),
    ("MME CONVERSION FACTORS", "MME CONVERSION FACTORS"),
    ("DAILY MME THRESHOLDS", "DAILY MME THRESHOLDS"),
    # Words that only hold a function's name.
    ("they disinherit 3 of them", "they disinherit three of them"),
    ("arcsinh x", "arcsinh x"),
    ("5 sqmiles", "five sqmiles"),
]


@pytest.mark.parametrize(("written", "spoken"), _TITLES_MATHS_AND_UNITS)
def test_french_titles_maths_words_and_squared_units_are_said_in_words(
    written: str, spoken: str
) -> None:
    assert _prepared_and_kept(written) == spoken


@pytest.mark.parametrize(("written", "spoken"), _NOT_TITLES_MATHS_OR_UNITS)
def test_the_same_symbols_and_words_elsewhere_are_left_as_written(
    written: str, spoken: str
) -> None:
    assert _prepared_and_kept(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        (
            "We drank sinh t\u1ed1, a fruit shake, by the lake every morning.",
            "We drank sinh to, a fruit shake, by the lake every morning.",
        ),
        ("The word h\u1ecdc sinh means student.", "The word hoc sinh means student."),
        (
            "M\u00f9i c\u00e1 tanh means it smells of fish.",
            "M\u00f9i c\u00e1 tanh means it smells of fish.",
        ),
    ],
)
def test_vietnamese_words_spelled_like_a_function_stay(written: str, spoken: str) -> None:
    """Their accents, which would tell them apart, are gone before the rules read them."""
    assert TextPrep.for_language("en").body(written) == spoken


@pytest.mark.parametrize("name", ["sinh", "tanh"])
def test_no_vietnamese_word_or_number_beside_sinh_makes_it_a_function(name: str) -> None:
    """Words that stand before and after it ("học sinh", student, "vệ sinh", hygiene, "sinh tố",
    fruit shake, "học sinh ấy", that student), a count, a year, a date and a student's letter."""
    prep = TextPrep.for_language("en")
    before = ["học", "vệ", "thí", "nữ", "phát", "hy", "ký", "kháng"]
    after = [
        "tố", "viên", "nhật", "ra", "ở Huế", "tử", "lý", "hoạt", "y tế", "y khoa", "ấy", "kỹ",
        "2 con", "2 bé", "5", "1945", "2/9/1945", "A", "B và C", "ạ", "e thẹn", "tan học",
    ]  # fmt: skip
    for one, other in product(before, after):
        for text in (
            f"The words {one} {name} {other}, in his notes.",
            f"She wrote {one} {name} {other}.",
            f"{one} {name}, {name} {after[0]}, {one} {name} {other}",
            f"{other} {one} {name}",
        ):
            assert "hyperbolic" not in prep.body(text), text


def test_tanh_is_the_function_in_plain_prose_too() -> None:
    """Books on neural networks write "a tanh unit" and "we use tanh" with no formula near it, and
    eSpeak says "tan" there. No other word of an English book is spelled so."""
    prep = TextPrep.for_language("en")
    before = [
        "A", "The", "We use", "With", "Because", "the slope of", "From", "a hard", "and", "than",
        "Here,", "(", "a two-layer", "either", "apply", "In", "two deep", "Non-linear",
    ]  # fmt: skip
    after = [
        "unit", "units saturate", "is flat", "has", "to it", "in it", "or ReLU", ".", ", say,", ")",
        "function", "then", "on top", "can", "maps it", "at zero", "networks", "squashes it",
        "non-linearity", "mean-field result",
    ]  # fmt: skip
    for one, other in product(before, after):
        gap = "" if other[0] in ".,)" else " "
        text = f"{one} tanh{gap}{other}"
        said = prep.body(text)
        assert said.count("hyperbolic tangent") == 1, text
        assert "tanh" not in said, text


# A comparison sign beside an amount, in all the ways books write one: "children aged <3 years"
# was heard as "aged three years".
_SIGNS_SAID = [
    # "<3" is a heart only where no limit can stand.
    ("Children aged <3 years stayed with those aged <4 years.", "Children aged less than three "
     "years stayed with those aged less than four years."),
    ("x <3 and y <4", "x less than three and y less than four"),
    ("with <3 or >5 cases", "with less than three or greater than five cases"),
    ("(<3 days), for <3 months, a wait of <3 minutes", "(less than three days), for less than "
     "three months, a wait of less than three minutes"),
    ("pH <3, <3\u00b0C and <3 miles", "pH less than three, less than three\u00b0C and less than "
     "three miles"),
    ("<3 weeks, <3 mL and <3%", "less than three weeks, less than three mL and less than three "
     "percent"),
    ("if x <3 then n <3", "if x less than three then n less than three"),
    ("I <3 you (<3)", "I <three you (less than three)"),
    # Nor is ">3" one.
    ("patients who had >3 drinks a day (>3 years)", "patients who had greater than three drinks "
     "a day (greater than three years)"),
    ("ages >3 and <5, x >3, BMI >3", "ages greater than three and less than five, x greater than "
     "three, BMI greater than three"),
    (">3 people came", "greater than three people came"),
    (">3/4 of them", "greater than three quarters of them"),
    # Fractions, a minus, a quotation mark, units with a full stop, primes and a factorial.
    ("a gap of <\u00bd inch (> \u00bd in.)", "a gap of less than one half inch (greater than one "
     "half inch.)"),
    ("at >-20 \u00b0C and <-20 \u00b0C", "at greater than minus twenty \u00b0C and less than minus "
     "twenty \u00b0C"),
    ("x<-2", "x less than minus two"),
    ("x <-\u00bd and y > -2 1/2", "x less than minus one half and y greater than minus two and a "
     "half"),
    # A fraction beside a sign is no date.
    ("x > 3/2, 5/12 < y", "x greater than three halves, five twelfths less than y"),
    ("since 3/2 > 1 and (x > -3/2)", "since three halves greater than one and (x greater than "
     "minus three halves)"),
    ("x <= 5/12, y \u2265 13/45", "x less than or equal to five twelfths, y greater than or equal "
     "to thirteen forty-fifths"),
    ("\u03c0^2/6 > 1, \u221a3/2 < 1", "\u03c0^two slash six greater than one, \u221athree slash "
     "two less than one"),
    ("on 3/2 < 10 men, > 3/16 in.", "on March second less than ten men, greater than three "
     "sixteenths inch."),
    ("a depth of 1-1/2 > 1-1/4 in., y > -2-1/2", "a depth of one and a half greater than one and "
     "one quarter inches, y greater than minus two and a half"),
    (">\u00bd in. and (<\u00bc)", "greater than one half inch and (less than one quarter)"),
    ("the \u201c<5 mg\u201d dose", "the \u201cless than five milligrams\u201d dose"),
    ("5 ft. > 4 ft.", "five feet greater than four feet."),
    ("5\" > 4\" and 5'<6'", "five\" greater than four\" and five' less than six'"),
    ("n! > 2^n", "n! greater than two^n"),
    ("a price <\u00a35 or <$.50", "a price less than five pounds or less than fifty cents"),
    ("BMI > *30*, aged<18; pH>-2, pH> 7", "BMI greater than thirty, aged less than eighteen; pH "
     "greater than minus two, pH greater than seven"),
    ("Stage I <3 CM, Type I <3 Years", "Stage one less than three CM, Type one less than three "
     "Years"),
    ("Am I not <3 years older?", "Am I not less than three years older?"),
    ("> 30) were ill, > 3:1", "greater than thirty) were ill, greater than three:one"),
    # A percentage that starts a sentence is a limit, where a count may start a quoted line.
    ("The rate fell. > 90% of the men recovered.", "The rate fell. Greater than ninety percent "
     "of the men recovered."),
    ("> 90 % of the men went home.", "greater than ninety percent of the men went home."),
    # Two limits with a dash between them, where "->" is no arrow.
    ("shells of <1\u2013>10 cm", "shells of less than one\u2013 greater than ten centimetres"),
    ("<1 cm\u2014>10 cm, 2\u2013<5 years", "less than one centimetre\u2014 greater than ten "
     "centimetres, two\u2013 less than five years"),
    # Two limits that might be a pair of angle brackets.
    ("the rate < 5, x > cost", "the rate less than five, x greater than cost"),
    ("p\uff1c0.05", "p less than zero point zero five"),
    # The letters of a formula: on both sides, or before the sign, whatever comes after it.
    ("x < y and A > B", "x less than y and A greater than B"),
    ("B > A, so is A > a?", "B greater than A, so is A greater than a?"),
    ("if i > n, u<v and x' > y'", "if i greater than n, u less than v and x' greater than y'"),
    ("if x<infinity, x> the mean", "if x less than infinity, x greater than the mean"),
    ("f(x) > , x \u2212 1", "f(x) greater than , x \u2212 one"),
    ("if k < .", "if k less than ."),
    ("if T > room temperature", "if T greater than room temperature"),
    ("T > Tc, T<Tc and E>Eg", "T greater than Tc, T less than Tc and E greater than Eg"),
    ("hence sinh > > tanh.", "hence hyperbolic sine greater than greater than hyperbolic "
     "tangent."),
    # After a word, a letter that shows it is a formula's: "integer < n. By De Moivre's theorem".
    ("an integer < n. By that,", "an integer less than n. By that,"),
    ("the value > k, or > x\u00b2", "the value greater than k, or greater than x squared"),
    ("an energy > E - 5, a slope > \u2212x", "an energy greater than E - five, a slope greater "
     "than \u2212x"),
    # A chain through a word.
    ("18.5 < BMI < 25", "eighteen point five less than BMI less than twenty-five"),
    ("0<temperature<100 and 1 < ... < n", "zero less than temperature less than one hundred and "
     "one less than ... less than n"),
    # The other comparison signs, which mean nothing else: eSpeak drops "or equal to" after a
    # bracket, and says nothing for most of them.
    ("(\u22645 mg) and (\u226530)", "(less than or equal to five milligrams) and (greater than or "
     "equal to thirty)"),
    ("pressure \u2265 normal, <= the limit", "pressure greater than or equal to normal, less than "
     "or equal to the limit"),
    ("x =< 5, x \u2a7d y and y \u2267 z", "x less than or equal to five, x less than or equal to "
     "y and y greater than or equal to z"),
    ("cosh u \u226e 1, sech u \u226f 1", "cosh u not less than one, sech u not greater than one"),
    ("x \u2272 5 and y \u2273 6", "x less than or about five and y greater than or about six"),
    ("v \u226a c, 5 m \u226a 50 m, k \u226b 1", "v much less than c, five m much less than fifty "
     "m, k much greater than one"),
]  # fmt: skip

# Where no amount stands beside "<" or ">", and in the other things they are, both stay as
# written but for their numbers, and silent as before.
_SIGNS_THAT_COMPARE_NOTHING = [
    # Between words, or beside nothing: no rule can tell these from a mark.
    ("systolic pressure > normal was seen", "systolic pressure > normal was seen"),
    ("if price<cost, China > India", "if price<cost, China > India"),
    ("Group 1 > Group 2, 10 mg> normal", "Group one > Group two, ten milligrams> normal"),
    ("(>ULN), <LOD or aged<eighteen", "(>ULN), <LOD or aged<eighteen"),
    ("the signs <, > and =", "the signs <, > and ="),
    ("with < and >, or the '<' key", "with < and >, or the '<' key"),
    # Quote marks. The TXT reader takes them off; another reader may not.
    (">quoted line", ">quoted line"),
    ("> > Dear Anna, > > I am well.", "> > Dear Anna, > > I am well."),
    ("He wrote: > Dear Anna, > I am well.", "He wrote: > Dear Anna, > I am well."),
    ("> the ship had > 5 men aboard", "> the ship had > five men aboard"),
    ("> x = 5 > y = 3", "> x = five > y = three"),
    ("> 3:16 For God so loved > the world", "> three sixteen For God so loved > the world"),
    ("> 1. The ship sailed.", "> one. The ship sailed."),
    # One quoted line and its answer, in a letter that quotes only that.
    ("Tom Smith wrote: > Will you come? Yes.", "Tom Smith wrote: > Will you come? Yes."),
    ("Tom Smith wrote: > will you come? Yes.", "Tom Smith wrote: > will you come? Yes."),
    ("Are you sure? > Yes, I am.", "Are you sure? > Yes, I am."),
    ("Are you sure? >I'm sure. >Are you?", "Are you sure? >I'm sure. >Are you?"),
    ("He wrote: >> I think so.", "He wrote: >> I think so."),
    ("we have to be there. >> I know. > Then come.", "we have to be there. >> I know. > Then "
     "come."),
    ("Tom said: > 5 men were lost. When?", "Tom said: > five men were lost. When?"),
    ("Is it true? > 5 men were lost. When?", "Is it true? > five men were lost. When?"),
    # A quoted line that goes on, or starts, with a letter.
    ("we saw > X marks the spot", "we saw > X marks the spot"),
    ("said to me > I, for one, think so", "said to me > I, for one, think so"),
    ("he said > b) the second", "he said > b) the second"),
    ("they saw > a light, or > a (small) ship", "they saw > a light, or > a (small) ship"),
    ("a small \u201ct\u201d > woven in", "a small \u201ct\u201d > woven in"),
    # What a player types in an old game, and what a computer's prompt shows.
    (
        "You are in a dark room. > open mailbox Opening it reveals a leaflet. > read leaflet",
        "You are in a dark room. > open mailbox Opening it reveals a leaflet. > read leaflet",
    ),
    ("mysql> SELECT 5; idle-test> help", "mysql> SELECT five; idle-test> help"),
    ("SQL> SELECT 5", "SQL> SELECT five"),
    ("type C:\\>dir or C:\\DOS>dir", "type C:\\>dir or C:\\DOS>dir"),
    # Steps on a menu or of a web page's path.
    ("Settings > Wi-Fi > 5", "Settings > Wi-Fi > five"),
    ("View > Zoom > 200%", "View > Zoom > two hundred percent"),
    ("Settings > [your name] > iCloud", "Settings > [your name] > iCloud"),
    ("Choose Image > Adjust, then Layer > Fill", "Choose Image > Adjust, then Layer > Fill"),
    ("Filter > Blur\u2026 > More", "Filter > Blur\u2026 > More"),
    ("Pick Open... > Mail in the menu", "Pick Open... > Mail in the menu"),
    ("right-click > Mail... > Send", "right-click > Mail... > Send"),
    ("On the Insert tab > Table", "On the Insert tab > Table"),
    ("In the main menu, Mail > Add", "In the main menu, Mail > Add"),
    ("Chapter 1 > Section 2", "Chapter one > Section two"),
    ("Appendix B > see below", "Appendix B > see below"),
    ("Q > what did you do?", "Q > what did you do?"),
    # Hearts.
    ("We <3 London, and Every Day I <3 You", "We <three London, and Every Day I <three You"),
    ("Love you <3 <3", "Love you <three <three"),
    ("Stop it >.< and he left >:(", "Stop it >.< and he left >:("),
    # The arrow of a link.
    ("Next >", "Next >"),
    ("Chapter 5 >", "Chapter five >"),
    ("| < Back | Next > | Home", "| < Back | Next > | Home"),
    # Angle brackets, whole and half.
    ("Dear <your name>, see <http://x.org/a?b=c>.", "Dear <your name>, see <http://x.org/a?b=c>."),
    ("press < Enter > now, name=<your name>", "press < Enter > now, name=<your name>"),
    ("< see below >", "< see below >"),
    ("see <http://x.org for more", "see <http://x.org for more"),
    ("write to <anna@x.org or", "write to <anna@x.org or"),
    ("<anna@x.org> 5 times", "<anna@x.org> five times"),
    ("Map<Text, Page> m = new Map<Text, Page>()", "Map<Text, Page> m = new Map<Text, Page>()"),
    ("on page <12> 5 men", "on page <twelve> five men"),
    ("it was so >From the start", "it was so >From the start"),  # a mail program's
    # Letters that a scanner misread: "day", "and", "under", "&" and "very".
    ("the next <lay an<l un<ler it", "the next <lay an<l un<ler it"),
    ("Harper <fc Brothers, Smith <\u00a3 Co.", "Harper <fc Brothers, Smith <\u00a3 Co."),
    ("it was ver> much so", "it was ver> much so"),
    # A sound that became another, in a history of words.
    ("so *p > f, *t > th and *k > h", "so *p > f, *t > th and *k > h"),
    # Longer signs, arrows and guillemets, and a program's escape codes.
    ("x <- 5 and x <<< 5", "x <- five and x <<< five"),
    (r"the text '\x07<\x02>' or '\n<The'", r"the text '\x07<\x02>' or '\n<The'"),
    ("the value <\u2014 see here, 5->10", "the value <\u2014 see here, five->ten"),
    ("Home >> News, n >> 1", "Home >> News, n >> one"),
    ("<<Bonjour>> and \u226aBonjour\u226b", "<<Bonjour>> and \u226aBonjour\u226b"),
    ("said \u226a Yes \u226b: \u226aAnna", "said \u226a Yes \u226b: \u226aAnna"),
    ("le <<14 juillet>> 1789", "le <<fourteen juillet>> one thousand seven hundred eighty-nine"),
    ("le \u226a14 juillet\u226b dit", "le \u226afourteen juillet\u226b dit"),
    ("cout << 5", "cout << five"),
]  # fmt: skip


@pytest.mark.parametrize(("written", "spoken"), _SIGNS_SAID)
def test_a_comparison_sign_beside_an_amount_is_said(written: str, spoken: str) -> None:
    assert _prepared_and_kept(written) == spoken


@pytest.mark.parametrize(("written", "spoken"), _SIGNS_THAT_COMPARE_NOTHING)
def test_a_sign_that_compares_nothing_stays_as_written(written: str, spoken: str) -> None:
    assert _prepared_and_kept(written) == spoken


_SAID_AS = {
    "<": "less than", ">": "greater than", "<=": "less than or equal to",
    ">=": "greater than or equal to", "\u2264": "less than or equal to",
    "\u2265": "greater than or equal to", "\uff1c": "less than",
}  # fmt: skip
_BEFORE_A_SIGN = [
    "", "(", "[", "\u201c", "aged ", "aged", "x ", "x", "BMI ", "pH ", "of ", "I ", "5 ", "5% ",
    "5\" ", "(a + b) ", "x\u00b2 ", "n! ", "|x| ", "\u2206 ", "none, ", "mild; ", "Age: ",
    "fell \u2014 ", "The dose was high. ", "men > women and x ", "File > Open and x ",
]  # fmt: skip
_NUMBERS_AFTER_A_SIGN = [
    "3", "3 years", "3 mL", "3%", "3\u00b0C", "3, or more", "3 and", "30", "0.05", ".05", "-2",
    "\u22122 \u00b0C", "$5", "\u00a35", "\u00bd inch", "3/4 of it", "10,000 men", "\u221a2",
    "(5 + x)", "~5",
]  # fmt: skip


@pytest.mark.parametrize("sign", _SAID_AS)
def test_no_sign_before_a_number_is_silent(sign: str) -> None:
    """Every way of writing a limit, after everything that may stand before one: the sign is said
    once, and its number read as it is after any other sign."""
    for before in _BEFORE_A_SIGN:
        for after in _NUMBERS_AFTER_A_SIGN:
            for space in ("", " "):
                written = f"{before}{sign}{space}{after}"
                if before == "I " and after.startswith("3") and sign == "<":
                    continue  # it may be a heart
                spoken = _prepared_and_kept(written)
                said = spoken.casefold().removeprefix(say(before.strip()).casefold())
                assert said.count(_SAID_AS[sign]) == 1, (written, spoken)
                if "3" in after:  # nothing is special about a three
                    other = _prepared_and_kept(written.replace("3", "4"))
                    three = re.sub("three|third|thirty", "#", spoken, flags=re.IGNORECASE)
                    four = re.sub("four|quarter|forty", "#", other, flags=re.IGNORECASE)
                    assert "3/4" in after or three == four, (written, spoken, other)


@pytest.mark.parametrize(
    "formula",
    [
        "x", "n", "k2", "if 2x", "x\u00b2", "x^2", "P\u2032", "x\u2081", "f(x)", "P(r)", "(a + b)",
        "|z|", "|f(z)|", "\u03c0", "\u2206", "\u221e", "a + b", "sin x", "x, y",
    ],
)  # fmt: skip
def test_no_sign_after_a_formula_is_silent(formula: str) -> None:
    """A formula stands before no quoted line and no step on a menu, so whatever comes after the
    sign is what it is compared with."""
    alone = _prepared_and_kept(formula)
    for sign, words in _SAID_AS.items():
        for after in ("the mean", "normal", "Boston", "I", "a", "y", "|b|", "AB", "", "."):
            for before, space in ((" ", " "), ("", ""), (" ", ""), ("", " ")):
                spoken = _prepared_and_kept(f"{formula}{before}{sign}{space}{after}")
                assert spoken.strip(" .").startswith(f"{alone} {words}"), (formula, after, spoken)
                assert spoken.strip(" .").endswith(after.strip(".")), (formula, after, spoken)


# Prose with no number and no formula in it (written for this test): capitals, a letter that is a
# word, quotation marks, a dash, a list, a question and the end of a sentence.
_PROSE = [
    "On Monday, Anna Smith wrote: Will you come to the harbour? Yes, I will, said Tom.",
    "I, for one, think so; and a ship (a small one) is there. Nobody saw it, or a light.",
    "\u201cWhere is it?\u201d she asked. \u2018By the sea,\u2019 he said \u2013 but not O my son, "
    "nor I.",
    "Open the File menu, then Edit: Copy Page, Paste... and Send! It isn't well-known that I'm "
    "O'Brien",
    "so he went to New York and to Los Angeles, as A Tale of the City says, i am sure",
]


@pytest.mark.parametrize("sign", ["<", ">", ">>", "<<", "> >", "\u226a", "\u226b", "\uff1e", "=<"])
@pytest.mark.parametrize("prose", _PROSE)
def test_prose_with_no_amount_in_it_never_gains_a_comparison(prose: str, sign: str) -> None:
    """Whatever a sign is doing between two words, it is no comparison that a rule can know: a
    quoted line's mark, a menu's step, a prompt, a scanner's noise. It stays, in every place and
    with any spacing, and so does everything around it."""
    words = prose.split(" ")
    for at in range(len(words) + 1):
        before, after = " ".join(words[:at]), " ".join(words[at:])
        for joined in (f" {sign} ", f" {sign}", f"{sign} ", sign):
            written = f"{before}{joined}{after}".strip()
            assert TextPrep.for_language("en").body(written) == written


@pytest.mark.parametrize(
    "written",
    [
        "5", "1,250", "10 000", "2.5", ".05", "-5", "\u00bd", "1 1/2", "3/4", "1/16",
        "5%", "5-10", "$5", "\u00a35.50", "$5 million", "\u00a33 10s.", "5 ft.", "5 ft. 6 in.",
        "5 cm", "50 km/h", "6 in\u00b2", "5 cm\u00b3", "3 sq. ft.", "1,200 sqft", "No. 5", "p. 5",
        "vol. ii", "Part I", "Part V", "Act III", "Stage I", "World War I", "Day I", "Sonnet V",
        "Exercise X", "Henry VIII", "George V", "the 1990s", "4 May", "May 4, 1905", "1905",
        "A.D. 5", "44 B.C.", "5 p.m.", "8:45", "Mr. Smith", "Mme. Bovary", "St. Paul",
        "Baker St.", "Smith Jr.", "x\u00b2", "10^6", "\u221a2", "\u221a(x)", "\u221a3/2",
        "3sinh x", "cosh 2x", "the nth", "1st", "\u00b15", "5 \u00b0C",
        "1-1/2", "2-3/4", "2\u00bd", "2/3rds", "7/16 in.", "1/100", "$1 1/2", "$1.5m", "$5-10",
        "\u00a31 2s. 3d.", "5p", "5 & 6", "5 \u00d7 6", "5x7", "the '90s", "5th Ave.", "pp. 5-10",
        "Fig. 5", "John 3:16", "5:30 a.m.", "17:30", "5'10\"", "45\u00b0N", "H\u2082O",
        "10\u207b\u00b3", "9.8 m/s\u00b2", "1 kg/m\u00b3", "5 mg/dL", "5 lbs.", "Dr. Smith",
        "J. Smith", "et al.", "Jan. 5, 1905", "1905-06", "55 BC", "Louis XIV", "Chapter IV",
        "Type I", "Phase II", "\u2248 5", "5 \u2212 5", "a/b", "he/she", "x \u2212 1", "2x\u00b2",
        "n!", "B12", "COVID-19", "AT&T", "1.2.3", "5\u201310", "(5)", "\u201c5\u201d", "e^x",
        "x^(1/2)", "\u221c16", "\u00b3\u221a(8)", "tanh(x)", "five-sixths", "the mean",
    ],
)  # fmt: skip
def test_a_sign_changes_nothing_in_what_stands_beside_it(written: str) -> None:
    """Signs are words before the other rules run, and those rules read the words around them:
    "Stage I <3 cm" was once "Stage I less than", with the pronoun, and not "Stage one"."""
    alone = _prepared_and_kept(written)
    for sign, words in _SAID_AS.items():
        left = _prepared_and_kept(f"{written} {sign} 5")
        assert left == f"{alone.removesuffix('.')} {words} five"
        assert _prepared_and_kept(f"x {sign} {written}") == f"x {words} {alone}"


@pytest.mark.parametrize("space", [("", ""), (" ", " "), (" ", ""), ("", " ")])
def test_two_comparisons_are_not_taken_for_a_pair_of_brackets(space: tuple[str, str]) -> None:
    """Two limits have a "<" and a later ">", as "<your name>" does: "aged<5; pH>-2". Both signs
    are said, whatever they compare, where both are spaced alike."""
    before, after = space
    limits = ("5", "-2", "\u00bd", "$5", "10 mg", "\u221a2")
    joined_by = cycle((" and ", "; ", ") and (", ", "))
    for first, limit, second, other in product(
        ("x", "aged", "10 mg", "none,"), limits, ("pH", "BMI", "of", "f(x)"), limits
    ):
        one = f"{first}{before}<{after}{limit}"
        two = f"{second}{before}>{after}{other}"
        spoken = _prepared_and_kept(f"The {one}{next(joined_by)}{two} were seen.")
        assert (spoken.count("less than"), spoken.count("greater than")) == (1, 1), spoken


@pytest.mark.parametrize("mark", ["> ", ">"])
@pytest.mark.parametrize("before", ["", "He wrote this to her: ", "It was late. "])
def test_a_quoted_blocks_marks_are_not_said_as_greater_than(before: str, mark: str) -> None:
    """The TXT reader takes these marks off (tests/test_txt.py). Another reader joins the lines
    with their marks, which then stand after words, numbers and brackets, before numbers and "a"
    too, and text prep knows such a paragraph. (Written for this test.)"""
    lines = [
        "I have thought about it and there are only two things that I would say, and",
        "a few that I would not. The first is that the ship had",
        "5 men aboard when she sailed in 1859",
        "3 days late (see above)",
        "2 of them ill, and the second is that nobody saw",
        "a light on the shore that evening.",
    ]
    joined = _prepared_and_kept(before + " ".join(mark + line for line in lines))
    assert "than" not in joined
    assert joined.count(">") == len(lines)
    assert " ".join(joined.replace(">", " ").split()) == say(before + " ".join(lines))


@pytest.mark.parametrize(
    ("written", "sentences"),
    [
        (
            "The rate fell. >90% of them left.",
            ["The rate fell.", "Greater than ninety percent of them left."],
        ),
        (
            "The rate fell. < 90% of them left.",
            ["The rate fell.", "Less than ninety percent of them left."],
        ),
        (
            "He left. \u221a(x) is odd.",
            ["He left.", "The square root of (x) is odd."],
        ),
        ("He left. \u221c16 is two.", ["He left.", "The fourth root of sixteen is two."]),
        ("He left. \u22655 men came.", ["He left.", "Greater than or equal to five men came."]),
        ("It fell. >\u00bd of it went.", ["It fell.", "Greater than one half of it went."]),
        # A factorial, which ends no sentence.
        ("Here n! > 2^n always.", ["Here n! greater than two^n always."]),
        # As written, so its letter keeps its case.
        ("He left. \u221ax is odd.", ["He left.", "\u221ax is odd."]),
    ],
)
def test_a_sentence_that_starts_with_a_maths_sign_is_still_its_own(
    written: str, sentences: list[str]
) -> None:
    assert split_sentences(TextPrep.for_language("en").body(written)) == sentences


@pytest.mark.parametrize("function", ["sinh", "tanh", "csch"])
def test_a_hyperbolic_function_is_said_after_whatever_is_joined_to_it(function: str) -> None:
    """In "3sinh x" the function was once left to eSpeak, which says "sin"."""
    name = say(f"{function} x").removesuffix(" x")
    assert name.startswith("hyperbolic ")
    for before in ("3", "2.5", "\u00bd", "x\u00b2", "(a + b)", "[2]", "3 ", "= ", "x = 3"):
        for after in (" x", "(x)", " 2x", "\u00b2 x", "^2 x", " (2x + 1)"):
            spoken = _prepared_and_kept(f"{before}{function}{after}")
            assert function not in spoken, (before, after, spoken)
            assert f" {name} " in f" {spoken}", (before, after, spoken)


@pytest.mark.parametrize(
    "abbreviation",
    [*_TITLES, "MR", "DR", *_STREETS, "St", *_SUFFIXES, "e.g", "i.e", "etc", "cf", "approx"],
)
def test_an_abbreviation_joined_to_the_next_word_keeps_its_sentence_prepared(
    abbreviation: str,
) -> None:
    """ "Mr.Smith" was once said as one word, "MisterSmith". The safety net took "Smith" for
    lost, so the sentence's numbers and money were left as written too."""
    for word in ("Bovary", "and", "50"):
        spoken = _prepared_and_kept(f"In 1905 the {abbreviation}.{word} paid $5.")
        assert spoken.startswith("In nineteen oh five the "), spoken
        assert spoken.endswith(" paid five dollars."), spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("50%of", "fifty percent of"),
        ("3.5 %of", "three point five percent of"),
        (".5%of", "point five percent of"),
        ("10 a.m.of", "ten eh em of"),
        ("9.30 p.m.of", "nine thirty pee em of"),
    ],
)
def test_a_percent_sign_or_a_time_joined_to_the_next_word_keeps_its_sentence_prepared(
    written: str, spoken: str
) -> None:
    prepared = _prepared_and_kept(f"In 1905 the {written} it cost $5.")
    assert prepared == f"In nineteen oh five the {spoken} it cost five dollars."


@pytest.mark.parametrize("unit", _LENGTH_UNITS)
def test_a_square_unit_in_one_word_keeps_its_sentence_prepared(unit: str) -> None:
    one, many = _LENGTH_UNITS[unit]
    for written, spoken in (
        (f"In 1905 it cost $5 for 1,200 sq{unit} here.", f"one thousand two hundred square {many}"),
        (f"In 1905 it was $5 per sq{unit} there.", f"five dollars per square {one} there."),
        (f"In 1905 it was 1 sq{unit}.", f"it was one square {one}."),
    ):
        prepared = _prepared_and_kept(written)
        assert prepared.startswith("In nineteen oh five it ")
        assert spoken in prepared


@pytest.mark.parametrize(
    "written",
    [
        "Pi is {}.",
        "Pi is 3.{} and so on.",
        "{} men came.",
        "[{}]",
        "It cost ${} in all, and 5{}% of it.",
        "In {} A.D. it was {} ft. long.",
        "No. {}, x{}y and the {}th",
        "a,{} long, and 5,x,{}",
    ],
)
def test_a_number_of_thousands_of_digits_is_said_digit_by_digit(written: str) -> None:
    """Python makes no number of more than 4,300 digits, which stopped the whole book."""
    digits = "3141592653" * 500
    times = written.count("{}")
    for number in (digits, f"{int(digits[:3000]):,}" + digits[:2000]):
        prepared = _prepared_and_kept(written.replace("{}", number))
        assert digit_words(digits) in prepared
        assert prepared.count("nine") >= 500 * times
        assert not any(character.isdigit() for character in prepared)
    prep = TextPrep.for_language("en")
    for by_number in (False, True):
        chapters = _titled(digits, f"{digits}.", "3")
        assert titled_by_number(chapters) is False or by_number
        title = prep.chapter(chapters[0], by_number=by_number)[0]
        assert title.casefold() == digit_words(digits)
    # So is a power of as many raised digits.
    raised = digits.translate(str.maketrans("0123456789", "\u2070\u00b9\u00b2\u00b3\u2074\u2075"
                                            "\u2076\u2077\u2078\u2079"))  # fmt: skip
    assert say(f"2{raised} men") == f"two to the power of {digit_words(digits)} men"
    assert say(f"x\u207b{raised}") == f"x to the power of minus {digit_words(digits)}"


@pytest.mark.parametrize("written", [case[0] for case in _TITLES_MATHS_AND_UNITS])
def test_no_word_is_lost_from_french_titles_maths_words_or_squared_units(written: str) -> None:
    prepared = say(written)
    assert words_lost(written, prepared, english.consumed_words, english.bare_abbreviations) == []
    assert TextPrep.for_language("en").body(written) == prepared  # the safety net kept it all


@pytest.mark.parametrize(
    ("written", "garbled"),
    [
        # "sq." as "sequens": a rule that read "in" there as inches would lose the word.
        ("See p. 120 sq. in the second edition.", "See page one hundred twenty square inches "
         "the second edition."),
        ("Cf. sq. in the notes.", "Cf. square inches the notes."),
    ],
)  # fmt: skip
def test_the_safety_net_counts_the_word_in_after_sq(written: str, garbled: str) -> None:
    assert words_lost(written, garbled, english.consumed_words, english.bare_abbreviations) == [
        "in"
    ]


@pytest.mark.parametrize(
    ("written", "garbled", "lost"),
    [
        ("p. 45 sq. a long way", "p. 45 sq. long way", ["a"]),
        ("p. 45 sq. no doubt", "p. 45 sq. doubt", ["no"]),
    ],
)
def test_the_safety_net_counts_other_words_after_sq(
    written: str, garbled: str, lost: list[str]
) -> None:
    """Only a unit of length may go after "sq": "sq." (sequens) comes before ordinary words."""
    assert words_lost(written, garbled, english.consumed_words, english.bare_abbreviations) == lost


def test_the_safety_nets_squared_units_match_the_rules() -> None:
    assert frozenset(_LENGTH_UNITS) == textprep.SQUARED_UNITS


def test_the_safety_net_lets_inches_after_sq_go() -> None:
    written = "100 sq in, or 3 sq. in. of it"
    spoken = "one hundred square inches, or three square inches of it"
    assert words_lost(written, spoken, english.consumed_words, english.bare_abbreviations) == []


# --- Roman numerals ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Henry VIII", "Henry the eighth"),
        ("Elizabeth II was queen", "Elizabeth the second was queen"),
        ("Louis XIV's court", "Louis the fourteenth's court"),
        ("Henry V", "Henry the fifth"),
        ("Pope John XXIII", "Pope John the twenty-third"),
        ("World War II", "World War two"),
        ("Chapter XII begins", "Chapter twelve begins"),
        ("see CHAPTER IV", "see CHAPTER four"),
        ("Part I and Act III", "Part one and Act three"),
        ("Vol. III", "Volume three"),
        ("Book VII", "Book seven"),
        ("Type II diabetes", "Type two diabetes"),
        ("Phase I.", "Phase one."),
        # Left alone.
        ("Phase I trial", "Phase I trial"),  # an I before a lowercase word is the pronoun's place
        ("Malcolm X", "Malcolm X"),
        ("Vitamin C", "Vitamin C"),
        ("Group C", "Group C"),
        ("Then I went", "Then I went"),
        ("as I act I can", "as I act I can"),
        ("the MIX CD", "the MIX CD"),
        ("Super Mario MD", "Super Mario MD"),
        # A numeral's letter starting a contraction or a name is not a numeral...
        ("Chapter L'vov", "Chapter L'vov"),
        ("Prince L\u2019vov came", "Prince L\u2019vov came"),
        ("Book I'm here", "Book I'm here"),
        ("Act I'll go", "Act I'll go"),
        ("Louis XIV'd", "Louis XIV'd"),
        # ...but a possessive is still one, with a straight or a curly apostrophe.
        ("Henry VIII\u2019s wives", "Henry the eighth\u2019s wives"),
        ("Chapter XII's end", "Chapter twelve's end"),
    ],
)
def test_roman_numerals(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    "written",
    [
        "The War I fought in was long, and the Book I wrote sold well.",
        "Part I understand, part I don't.",
        "This is the Book I wrote.",
        "In the Division I commanded, no man deserted.",
        "The Group I joined was small.",
        "The Season I spent in Paris was happy.",
        "The Rule I follow is simple.",
        "It was the Step I took that mattered.",
        "“Chapter,” I said. “Chapter I finished last night.”",
        "The Table I made is oak.",
        "The Act I saw last night was funny.",
        "I bought a Plate I liked.",
        "The Scene I remember best.",
        "The Day I met her, the Song I sang and the Letter I wrote.",
        "Type I diabetes.",
        "the Book I and my wife wrote",
        "THE WAR I KNEW",
        "The War I Knew",
        # Henry VIII's epilogue, which used to start "EPILOGUE one would now ask".
        "EPILOGUE I would now ask ye how you like the play,",
        # A section word is a common noun too, so one letter after it before a word stays,
        # listed or capitalised (Crusoe's capitalised nouns, a heading in capitals).
        "One Day I and my Man Friday went out.",
        "The next Day I and my Man went to the Boat.",
        "ONE DAY I MET HER",
        "ALL DAY I WAITED",
        "Song I Love",
        # A word after "I" is a citation only with a number after it.
        "The Book I page through.",
        "In this Part I note the change.",
        "In Part I am. I said so.",
    ],
)
def test_the_pronoun_i_after_a_keyword_is_left_alone(written: str) -> None:
    assert say(written) == written
    assert TextPrep.for_language("en").body(written) == written


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Book I. Chapter I.", "Book one. Chapter one."),
        ("Act I, Scene 2", "Act one, Scene two"),
        ("Part I: The Beginning", "Part one: The Beginning"),
        ("Book I of the Iliad", "Book one of the Iliad"),
        ("He read Chapter I and then Chapter II.", "He read Chapter one and then Chapter two."),
        ("PART I THE BEGINNING", "PART one THE BEGINNING"),
        ("World War I.", "World War one."),
        ("(see Table I)", "(see Table one)"),
        ("Part I's ending", "Part one's ending"),
        # A citation after it: a citation word or an abbreviation, and a number.
        ("Vol. I p. 45", "Volume one page forty-five"),
        ("Book I chapter 3", "Book one chapter three"),
        ("Act I sc. 2", "Act one sc. two"),
        ("Act I scene ii", "Act one scene two"),
        ("vol. i c. 5, 6, 7.", "volume one c. five, six, seven."),
    ],
)
def test_a_numbered_i_after_a_keyword_is_still_a_number(written: str, spoken: str) -> None:
    assert say(written) == spoken
    assert TextPrep.for_language("en").body(written) == spoken  # the safety net lets it through


def test_the_safety_net_counts_a_lost_pronoun_i() -> None:
    # The numeral I may go, but the pronoun may not, even when another I is left.
    assert words_lost("The War I fought in", "The War one fought in") == ["I"]
    assert words_lost("I know the War I fought in", "I know the War one fought in") == ["I"]
    assert words_lost("Part I understand", "Part one understand", english.consumed_words) == ["I"]
    assert words_lost("Part I.", "Part one.") == []
    assert words_lost("Part I of it, Part I and II", "Part one of it, Part one and II") == []
    assert words_lost("Book I chapter 3, Act I sc. 2", "Book one chapter 3, Act one sc. 2") == []
    assert words_lost("The Book I page through", "The Book one page through") == ["I"]
    assert words_lost("I", "one") == []


def test_a_rule_that_turns_the_pronoun_i_into_a_number_is_skipped() -> None:
    class EveryI:
        language = "xx"
        consumed_words = english.consumed_words
        bare_abbreviations = english.bare_abbreviations

        def heading(self, text: str) -> str:
            return self.body(text)

        def body(self, text: str) -> str:
            return re.sub(r"\bI\b", "one", text)

    prep = TextPrep(EveryI())
    assert prep.body("The War I fought in.") == "The War I fought in."
    assert prep.body("Part I.") == "Part one."


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        (
            "See Appendix C and Plate D; Table C shows it; Section D; Part D; Plate L.",
            "See Appendix C and Plate D; Table C shows it; Section D; Part D; Plate L.",
        ),
        (
            "Appendix C lists the sources; see also Appendix D.",
            "Appendix C lists the sources; see also Appendix D.",
        ),
        ("See Plate C and Plate L.", "See Plate C and Plate L."),
        ("Section D of the report.", "Section D of the report."),
        ("Table C shows the results.", "Table C shows the results."),
        ("Part D covers safety.", "Part D covers safety."),
        ("for mode of serving, Coloured Plate C.)", "for mode of serving, Coloured Plate C.)"),
        ("Group C won.", "Group C won."),
        ("Volume M", "Volume M"),
        ("the Song CD was out", "the Song CD was out"),  # "CD" and "MD" are abbreviations
        # I, V and X are numbers after a section word, and L and C after Chapter and Psalm.
        ("Appendix II and Plate IV", "Appendix two and Plate four"),
        ("Part V", "Part five"),
        ("Act X", "Act ten"),
        ("Chapter L. Chapter C. Psalm L.", "Chapter fifty. Chapter one hundred. Psalm fifty."),
        # After a section word, one letter is a number only as a section's label: before
        # punctuation, a number or the end, and not after a determiner.
        ("The Letter X is rare.", "The Letter X is rare."),
        ("THE LETTER X", "THE LETTER X"),
        ("Letter X is rare.", "Letter X is rare."),
        ("Letter X. To Mrs Saville.", "Letter ten. To Mrs Saville."),
        ("Sonnet V", "Sonnet five"),
        ("Day X: the end", "Day ten: the end"),
    ],
)
def test_a_lettered_label_is_a_letter(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        (
            "See vol. iii. p. 45, Book ii. chap. iv., and Act iii, Scene ii.",
            "See volume three, page forty-five, Book two, chapter four, and Act three, Scene two.",
        ),
        ("See chapter xiv and Scene ii", "See chapter fourteen and Scene two"),
        ("See chapter xiv for details.", "See chapter fourteen for details."),
        ("As shown in chapter iv.", "As shown in chapter four."),
        ("Book ii. Chap. iv.", "Book two. Chapter four."),
        (
            "compare Gibbon, ch. xli. and part iii",
            "compare Gibbon, chapter forty-one, and part three",
        ),
        ("Byzantine Historians, (vol. x.) and", "Byzantine Historians, (volume ten) and"),
        ("See Chap. xvi.—M.", "See Chapter sixteen—M."),
        ("vol. i. p. 3 and vol. v.", "volume one, page three and volume five."),
        ("Psalm cxix", "Psalm one hundred nineteen"),
        # Left alone: a letter, the pronoun, a word, and a name that is no keyword.
        ("the letter x and the letter i", "the letter x and the letter i"),
        ("in part i think so", "in part i think so"),
        ("a mix of book mix", "a mix of book mix"),
        ("Henry iv.", "Henry iv."),
    ],
)
def test_lowercase_numerals_after_a_keyword(written: str, spoken: str) -> None:
    assert say(written) == spoken
    assert TextPrep.for_language("en").body(written) == spoken  # the safety net lets it through


def test_the_safety_net_lets_a_lowercase_numeral_go_but_not_a_word() -> None:
    assert words_lost("vol. iii. p. 45", "volume three, page forty-five", {"vol", "p"}) == []
    assert words_lost("vol. v.", "volume five.", english.consumed_words) == []
    assert words_lost("a mix", "a") == ["mix"]


# A numeral that opens a paragraph numbers a section of the running text, as in Gibbon and
# Mrs Beeton. eSpeak said "roman two".
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("II. The second part begins.", "two. The second part begins."),
        ("XIV. When Augustus resolved", "fourteen. When Augustus resolved"),
        ("VIII. ADD NOW THE VEGETABLES", "eight. ADD NOW THE VEGETABLES"),
        ("XXXIX. The last", "thirty-nine. The last"),
        ("IV. A.D. 476", "four. eh dee four hundred seventy-six"),
        ("VI. “The quote”", "six. “The quote”"),
        # Not a lone I (the pronoun) or an initial, not before a small letter, not another
        # numeral or one that isn't well-formed, and not inside a paragraph.
        ("I. The first part.", "I. The first part."),
        ("V. Woolf wrote it.", "V. Woolf wrote it."),
        ("II. then it", "II. then it"),
        ("XL. The", "XL. The"),
        ("IIII. The", "IIII. The"),
        ("He read II. The end", "He read II. The end"),
    ],
)  # fmt: skip
def test_a_numeral_that_opens_a_paragraph_is_a_number(written: str, spoken: str) -> None:
    assert _prepared_and_kept(written) == spoken


@pytest.mark.parametrize(
    "written",
    [
        "Note v-shaped scar.",
        "Day x-ray results.",
        "Letter V-shaped.",
        "Chapter X-ray",
        "Part I-A",
        # Respellings that keep their small letter (#68): "Ivan -> i-vahn".
        "Book i-vahn was read.",
        "Volume v-vee-an",
        "Book I-vahn was read.",
        "George V-vee-an",
        "Stave i\u2011vahn",  # a non-breaking hyphen
    ],
)
def test_a_letter_joined_to_a_word_is_no_numeral(written: str) -> None:
    # #104 review: "Note v-shaped" was "Note five-shaped", and the safety net didn't see it.
    assert say(written) == written
    assert TextPrep.for_language("en").body(written) == written


def test_the_safety_net_counts_a_letter_joined_to_a_word() -> None:
    # A letter joined by a hyphen is part of a word, even "i", which "i.e." lets go.
    consumed = english.consumed_words
    assert words_lost("Book i-vahn", "Book one-vahn") == ["i"]
    assert words_lost("Book i-vahn", "Book one-vahn", consumed) == ["i"]
    assert words_lost("Note v-shaped", "Note five-shaped", consumed) == ["v"]
    assert words_lost("an x-ray and an X-ray", "an x-ray and an ten-ray", consumed) == ["x"]
    assert words_lost("an X-ray", "an X-ray") == []
    assert words_lost("one-half and A-1", "one-half and A-one") == []


def test_a_rule_that_turns_a_joined_letter_into_a_number_is_skipped() -> None:
    class EveryLetter:
        language = "xx"
        consumed_words = english.consumed_words
        bare_abbreviations = english.bare_abbreviations

        def heading(self, text: str) -> str:
            return self.body(text)

        def body(self, text: str) -> str:
            return re.sub(r"\b[iv]\b", lambda m: "one" if m.group() == "i" else "five", text)

    prep = TextPrep(EveryLetter())
    assert prep.body("Book i-vahn was read.") == "Book i-vahn was read."
    assert prep.body("Note v-shaped scar.") == "Note v-shaped scar."
    assert prep.body("vol. v.") == "vol. five."


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Stave III begins.", "Stave three begins."),
        (
            "In Stave I, Scrooge sleeps; in Stave V, he wakes.",
            ("In Stave one, Scrooge sleeps; in Stave five, he wakes."),
        ),
        ("Letter II", "Letter two"),
        ("Sonnet IV.", "Sonnet four."),
        (
            "Letter IV and Sonnet XVIII and Apollo XI",
            "Letter four and Sonnet eighteen and Apollo eleven",
        ),
        ("Lecture III", "Lecture three"),
        ("Sermon XII", "Sermon twelve"),
        ("Essay II", "Essay two"),
        ("Stanza VI", "Stanza six"),
        ("Lesson V", "Lesson five"),
        ("Proposition XIV", "Proposition fourteen"),
        ("Theorem II", "Theorem two"),
        ("Example III", "Example three"),
        ("Question IV", "Question four"),
        ("Hymn IV", "Hymn four"),
        ("Note II", "Note two"),
        ("Fable XX and Ode III", "Fable twenty and Ode three"),
        ("Day II", "Day two"),
        ("Vatican II and Mark IV", "Vatican two and Mark four"),
        ("LETTER IV", "LETTER four"),
        ("SONNET XVIII", "SONNET eighteen"),
        # A regnal number needs a name, in capitals too.
        ("Philip II", "Philip the second"),
        ("KING RICHARD III", "KING RICHARD the third"),
        ("THE REIGN OF GEORGE III", "THE REIGN OF GEORGE the third"),
        ("LOUIS XIV AND HIS COURT", "LOUIS the fourteenth AND HIS COURT"),
        ("ANECDOTE OF CHARLES V.", "ANECDOTE OF CHARLES the fifth."),
        # A word that is no name keeps its numeral.
        ("An IV drip", "An IV drip"),
        ("PARTS I AND II", "PARTS I AND II"),
        ("the MIX CD", "the MIX CD"),
        # A word in capitals is a name only if it's a ruler's name or follows a title.
        ("TSAR BORIS III", "TSAR BORIS the third"),
        ("POPE PIUS IX", "POPE PIUS the ninth"),
        ("I AM II", "I AM II"),
        ("NATO II", "NATO II"),
        ("MEDITATION II", "MEDITATION II"),
        ("DIALOGUE II", "DIALOGUE II"),
    ],
)
def test_section_words_take_a_cardinal_and_names_a_regnal_number(written: str, spoken: str) -> None:
    assert say(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Chapter L\u02b9vov", "Chapter L'vov"),
        ("Book I\u02bcm here", "Book I'm here"),
        ("Henry V\u02bcs army", "Henry the fifth's army"),
        ("Part D\u02bc", "Part D\u02bc"),  # a label: the mark stays, so it's no "five hundred"
        ("Volume C\u02b9", "Volume C\u02b9"),
    ],
)
def test_marks_made_apostrophes_dont_make_roman_numerals(written: str, spoken: str) -> None:
    assert TextPrep.for_language("en").body(written) == spoken


@pytest.mark.parametrize(
    ("heading", "spoken"),
    [
        ("XIV", "fourteen"),
        ("XIV.", "fourteen."),
        ("XIV. The Return", "fourteen. The Return"),
        ("I", "one"),
        ("I. Down the Rabbit-Hole", "one. Down the Rabbit-Hole"),
        ("Chapter XII", "Chapter twelve"),
        ("Chapter 12: The Storm", "Chapter twelve: The Storm"),
        ("I think so", "I think so"),
        ("MIX", "MIX"),
        ("Mix", "Mix"),
        ("CD", "CD"),
        ("Book Two", "Book Two"),
        ("Henry VIII", "Henry the eighth"),
    ],
)
def test_headings(heading: str, spoken: str) -> None:
    assert english.heading(heading) == spoken


@pytest.mark.parametrize(
    ("heading", "spoken"),
    [
        # One letter is a number only if it is I, V or X ("Chapter L" is fifty, above).
        ("V", "five"),
        ("X", "ten"),
        ("X. The Adventure of the Noble Bachelor", "ten. The Adventure of the Noble Bachelor"),
        ("I. A SCANDAL IN BOHEMIA", "one. A SCANDAL IN BOHEMIA"),
        ("LI", "fifty-one"),
        ("C", "C"),
        ("L", "L"),
        ("D", "D"),
        ("M", "M"),
        ("C. The letter C", "C. The letter C"),
        # A hyphen into a word, and initials, are no chapter number.
        ("X-Rays and Radium", "X-Rays and Radium"),
        ("V-E Day", "V-E Day"),
        ("C-Section", "C-Section"),
        ("L. Frank Baum", "L. Frank Baum"),
        ("C. Columbus", "C. Columbus"),
        ("V. I. Lenin", "V. I. Lenin"),
        ("I. M. Pei", "I. M. Pei"),
        # A longer numeral is never a letter or an initial.
        ("IV. A.D. 476-565", "four. eh dee four hundred seventy-six to five hundred sixty-five"),
        ("II-The Return", "two-The Return"),
        ("ADVENTURE II. THE RED-HEADED LEAGUE", "ADVENTURE II. THE RED-HEADED LEAGUE"),
        # Section words take a cardinal, I and V included, so a book's titles read alike.
        ("Stave I: Marley’s Ghost", "Stave one: Marley’s Ghost"),
        ("Stave II: The First of the Three Spirits", "Stave two: The First of the Three Spirits"),
        (
            "Stave III: The Second of the Three Spirits",
            "Stave three: The Second of the Three Spirits",
        ),
        ("Stave IV: The Last of the Spirits", "Stave four: The Last of the Spirits"),
        ("Stave V: The End of It", "Stave five: The End of It"),
        ("STAVE I", "STAVE one"),
        ("Letter II", "Letter two"),
        ("Letter IV", "Letter four"),
        ("Sonnet IV.", "Sonnet four."),
        ("Sonnet XVIII", "Sonnet eighteen"),
        ("KING RICHARD III", "KING RICHARD the third"),
    ],
)
def test_heading_letters_initials_and_section_words(heading: str, spoken: str) -> None:
    assert english.heading(heading) == spoken
    assert TextPrep.for_language("en").heading(heading) == spoken


def test_an_initial_in_a_heading_does_not_split_it() -> None:
    # "L. Frank Baum" used to become "fifty. Frank Baum", which the chunker split in two.
    assert split_sentences(TextPrep.for_language("en").heading("L. Frank Baum")) == [
        "L. Frank Baum"
    ]


def _titled(*titles: str) -> tuple[Chapter, ...]:
    return tuple(Chapter(title, ("Some text.",)) for title in titles)


# The Devil's Dictionary (Project Gutenberg #972) has a section for each letter.
DICTIONARY_TITLES = ("The Devil's Dictionary", "Preface", *"ABCDEFGHIJKLMNOPQRSTUVWXYZ")
# Lady Susan (Project Gutenberg #946) numbers its letters "I", "II", "III"...
NUMBERED_TITLES = ("Lady Susan", "I", "II", "III", "IV", "V", "VI", "IX", "X", "XI", "XL")


def test_a_book_titled_by_letter_is_recognised() -> None:
    assert titled_by_letter(_titled(*DICTIONARY_TITLES))
    assert titled_by_letter(_titled("A.", "B.", "C."))
    assert not titled_by_letter(_titled(*NUMBERED_TITLES))
    assert not titled_by_letter(_titled("I", "V", "X", "L", "C"))  # all numerals
    assert not titled_by_letter(_titled("Preface", "A", "Chapter 1"))  # one letter title
    assert not titled_by_letter(_titled("I", "II", "III.", "IV", "V", "A", "B"))  # appendices
    assert not titled_by_letter(())


@pytest.mark.parametrize("letter", ["C", "I", "L", "V", "X", "A", "M"])
def test_a_letter_title_in_a_book_titled_by_letter_stays_a_letter(letter: str) -> None:
    chapter = Chapter(
        letter, ("CYNIC, n. A blackguard whose faulty vision sees things as they are.",)
    )
    prepared = TextPrep.for_language("en").chapter(chapter, by_letter=True)
    assert prepared[0] == letter


def test_a_numeral_title_in_a_numbered_book_is_a_number() -> None:
    prep = TextPrep.for_language("en")
    titles = [prep.chapter(chapter)[0] for chapter in _titled(*NUMBERED_TITLES)]
    assert titles == [
        "Lady Susan", "one", "two", "three", "four", "five", "six", "nine", "ten", "eleven",
        "forty",
    ]  # fmt: skip


# A section number or page number on a line of its own. eSpeak said "Roman two" for "II."
# (Moonshine heard 11 of the 16 in a public-domain PDF, Gutenberg #37157, that way).
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("II.", "two."),
        ("III.", "three."),
        ("VII.", "seven."),
        ("XIV", "fourteen"),
        ("iv", "four"),
        ("vii", "seven"),
        ("ix", "nine"),
        ("xxv", "twenty-five"),
        ("iv.", "four."),
        ("I.", "one."),
        ("V.", "five."),
        ("XL.", "forty."),
        ("vi.", "six."),
        ("xi", "eleven"),
        ("xxiv", "twenty-four"),
        ("  II.  ", "  two.  "),
    ],
)
def test_a_lone_numeral_is_said_as_a_number(written: str, spoken: str) -> None:
    assert say(written) == spoken
    assert prep_text(written) == spoken  # the safety net lets it through
    assert TextPrep.for_language("en").heading(written) == spoken
    assert words_lost(written, spoken, english.consumed_words) == []


@pytest.mark.parametrize(
    "written",
    [
        "I",  # the pronoun
        "X",  # a letter
        "i",
        "v",
        "v.",  # "versus" in a case's caption: "SMITH" / "v." / "JONES"
        "x.",
        "i.",
        "xx",  # kisses at the end of a letter
        "xxx",
        "xxx.",
        "C.",  # an index's letter
        "L.",
        "D.",
        "M.",
        "mm",  # words and abbreviations
        "cc",
        "mix",
        "Mix",
        "MIX",
        "di",
        "li",
        "vi",
        "MD.",
        "CD",
        "XL",  # a size
        "CV",
        "IIII",  # not a numeral
        "VX.",
        "He was II.",  # a numeral in a sentence
        "Part II. Space.",  # said by the keyword rule, not this one
    ],
)
def test_a_lone_word_that_may_not_be_a_numeral_stays(written: str) -> None:
    prepared = prep_text(written)
    if written == "Part II. Space.":
        assert prepared == "Part two. Space."
    else:
        assert prepared == written
    assert words_lost(written, prepared, english.consumed_words) == []


def test_a_lone_numeral_inside_a_paragraph_is_left_to_the_other_rules() -> None:
    # Only the whole paragraph: "II." in running text isn't touched by this rule.
    assert say("He wrote II. and then III.") == "He wrote II. and then III."


class _LosesAWord(EnglishRules):
    """The English rules, but one that drops the word "lost", as a broken rule might."""

    def body(self, text: str) -> str:
        return super().body(text).replace(" lost", "")


def test_an_initial_cut_from_its_name_is_never_a_number() -> None:
    # A paragraph that loses a word is prepared a sentence at a time, and the cuts leave
    # "V." and "X." on their own. One letter there is an initial, not a section number; a
    # longer numeral is still a number, with a capital where it starts a sentence (#140).
    paragraph = "A note by J. V. Smith. X. A word lost here. II. Then more."
    prepared = TextPrep(_LosesAWord()).body(paragraph)
    assert prepared == "A note by J. V. Smith. X. A word lost here. Two. Then more."
    assert words_lost(paragraph, prepared, english.consumed_words) == []


@pytest.mark.parametrize("letter", ["I.", "V.", "X.", "C."])
def test_a_letter_title_with_a_full_stop_stays_a_letter(letter: str) -> None:
    chapter = Chapter(letter, ("CYNIC, n. A blackguard.",))
    assert TextPrep.for_language("en").chapter(chapter, by_letter=True)[0] == letter


def test_a_heading_that_is_only_a_year_is_a_year() -> None:
    assert english.heading("1865") == "eighteen sixty-five"
    assert english.heading(" 1914 ") == " nineteen fourteen "
    # Anything else in the title is read by the usual rules.
    assert english.heading("1865 men") == "one thousand eight hundred sixty-five men"
    assert english.heading("999") == "nine hundred ninety-nine"
    assert english.heading("2100") == "two thousand one hundred"
    # In running text a year on its own is still a number.
    assert say("1865") == "one thousand eight hundred sixty-five"
    # The sweep's year headings (TP-16), through the whole text prep.
    prep = TextPrep.for_language("en")
    assert prep.heading("1914") == "nineteen fourteen"
    assert prep.heading("1914-1918") == "nineteen fourteen to nineteen eighteen"
    assert prep.heading("London, 1888") == "London, eighteen eighty-eight"
    assert prep.heading("AD 1066") == "AD ten sixty-six"
    assert prep.heading("Paris, May 1871") == "Paris, May eighteen seventy-one"


# Dickinson's poems in Johnson's numbering, or a hymnal: sections numbered past 1000.
COUNTED_TITLES = ("Poems", "998", "999", "1000", "1001.", "1263")
# A diary or a history with a section for each year.
YEAR_TITLES = ("Preface", "1914", "1915", "1916", "1917", "1918")


def test_a_book_titled_by_number_is_recognised() -> None:
    assert titled_by_number(_titled(*COUNTED_TITLES))
    assert titled_by_number(_titled("1", "2.", "3"))
    assert not titled_by_number(_titled(*YEAR_TITLES))
    assert not titled_by_number(_titled(*NUMBERED_TITLES))  # Roman numerals
    assert not titled_by_number(_titled("Preface", "1", "1914"))  # one number title
    assert not titled_by_number(_titled("Chapter 1", "Chapter 2", "1914"))
    assert not titled_by_number(())


def test_a_number_title_in_a_book_titled_by_number_is_a_number() -> None:
    prep = TextPrep.for_language("en")
    chapters = _titled(*COUNTED_TITLES)
    titles = [prep.chapter(chapter, by_number=True)[0] for chapter in chapters]
    assert titles == [
        "Poems", "nine hundred ninety-eight", "nine hundred ninety-nine", "one thousand",
        "one thousand one.", "one thousand two hundred sixty-three",
    ]  # fmt: skip
    # In a book of years they are years.
    titles = [prep.chapter(chapter)[0] for chapter in _titled(*YEAR_TITLES)]
    assert titles == [
        "Preface", "nineteen fourteen", "nineteen fifteen", "nineteen sixteen",
        "nineteen seventeen", "nineteen eighteen",
    ]  # fmt: skip
    for chapter in chapters:
        prepared = prep.chapter(chapter, by_number=True)
        written = " ".join(chapter.spoken_paragraphs())
        assert words_lost(written, " ".join(prepared), english.consumed_words) == []


# --- a whole sentence -------------------------------------------------------------------------


def test_the_example_from_the_docs() -> None:
    assert say("Dr. Smith paid $5.50 on 4 July 1776.") == (
        "Doctor Smith paid five dollars and fifty cents on the fourth of July, "
        "seventeen seventy-six."
    )


def test_text_with_nothing_to_change_is_returned_as_is() -> None:
    text = "“I don’t know,” she said. It was fine—really—and quiet."
    assert say(text) == text


def test_prepared_text_has_no_digits_left_for_ordinary_numbers() -> None:
    text = "The 3 men paid $20 on 5 May 2020 at 4:30 p.m. for 12 of 1,500 items (50%)."
    assert not any(c.isdigit() for c in say(text))


# --- no word is ever lost ---------------------------------------------------------------------

SAMPLE_PARAGRAPHS = [
    "Dr. Smith paid $5.50 on 4 July 1776, and Mrs. Jones saw him at 3:45 p.m.",
    "Henry VIII met Louis XIV at the Battle of 1812; Malcolm X was not there.",
    "In 1865 the war ended. By 1900 there were 1,250,000 people in St. Louis, i.e. most of them.",
    "Chapter XII: Mr. Darcy walked 5km on the 1st of May, vs. Ms. Bennet's 3 miles (approx. 50%).",
    "He bought apples, pears, etc. for $3 and left at 10 a.m. on Baker St. in London.",
    "The 1960s were over by the '70s; see Fig. 3, p. 12, No. 5 and Nos. 6-7, ch. 4.",
    "Galadriel whispered, “Namárië,” as the boats drifted toward Lothlórien.",
    "See Elm Dr. and Fifth Ave. or Sammy Davis Jr. at 12:00 for 1/2 cup & 2½ more.",
    "Call 555-1234 about the 22nd, e.g. 2024-03-05, or A.D. 476 and 44 B.C.",
    "— … * * *",
    "42",
    "Version 2.0 of Part III, Act I: “3 men” in the 20th century.",
    "The War I fought in was long, and the Book I wrote sold well; see Appendix C and Plate D.",
    "See vol. iii. p. 45, Book ii. chap. iv., and Act iii, Scene ii.",
    "Stave V: KING RICHARD III, Letter IV and Sonnet XVIII, and X-Rays by L. Frank Baum.",
    # The repros of TP-04, TP-05, TP-06, TP-21 and F2.
    "Drill a 7/16 inch hole; about 5/12 of the land was sold; only 1/16 of the votes.",
    "The river is 500-1000 feet wide; the Viking age, 793-1066, was violent.",
    "Add 1-1/2 oz. of salt and boil for 4-1/2 hours.",
    "The 10 000 men ate 2/3rds of it; a population of 1,00,000.",
    "Add ⅙ cup of sugar, 1⅕ cups of flour, then do step ① and step ⑵ twice.",
    "He was 5′ 10″ tall at 40° 30′ 15″ N, where it was 5℃.",
    # The review of those fixes: Milman's Gibbon, The Wealth of Nations and made-up ones.
    "His accession, June 16 632. Pindar, vol. ii. p. 86-96 243-248. Jerusalem, 3 311 they.",
    "Rooms 101 102 103 were let for four s. ⅘ths, or 10 000-20 000 men; a 5/16″ x 3″x5″ card.",
    "On 12/25 of that year, no later than 11/30, their number was 500-1000 men.",
    # The repros of TP-02, TP-07, TP-18, TP-20 and TP-22, and the reviews of those fixes.
    "It cost £3 10s. 6d., or £ 2:1:6 9/13, or 2/6, or 1½d.; 3l. 10s. a year; 20s a week.",
    "The 2d Regiment paid $5m-$10m, then $1½, $10k, £2bn, $.50 and about .5 of it.",
    "See Section 2d; a 3d model; in the 1920s and 30s, and in her 40s; 1s and 0s.",
    "A $5mm loan, $5 m and $5-10% more. He came 2d. The fare was 6d. 20 men paid it on 10/6.",
    "It was all 1s and 0s. Temperatures reached 90s; we built it in 3d, at 7/2, open 24/7.",
    "Spacetime is 4d. String theory needs 10d. It took 30s. It's worth noting highs hit 90s.",
    "His heart rate dropped to 50s; he rolled 6s each time. Updated 32d ago, a .300 hitter.",
    # The repros of TP-03, TP-11, TP-12, TP-13, TP-19 and TP-23, and their reviews.
    "He was 5 ft. 10 in. tall* and left at 8.45 p.m. on Baker St. He read the Wall St. Journal.",
    "Add 1½ oz. of salt, 2 lb. of flour, &c. at 9.30 in the morning, ~5 km away (#1, §§ 5-7).",
    "* The old king died in 476 A.D. on Elm Dr. The queen ruled at 60 mph.",
    "Then Dr. A. B. Smith came to the Hotel St. Louis at 4.20 metres, a *very* good 12 pt. font.",
    "the Rue M***** on Wall St. Journal day, at 8.45 sharp, I saw the Dr. He was **kind**.",
    "Flour sold at 5.25 to 5.50 per barrel; we met at 8.45-9.30, and a 12 in. ruler weighs 9 st.",
    # French titles, comparisons, roots, hyperbolic functions and squared units.
    "Mme. Roland and Messrs. Smith met Mlle Dupont; if x > 5 and y<3, then sinh x, the nth one.",
    "It held 5 cm\u00b3, or 12 m\u00b2, or 6 in.\u00b2, or 3 sq. ft. of it; \u221a(x + 1) > 2.",
]


@pytest.mark.parametrize("paragraph", SAMPLE_PARAGRAPHS)
def test_prep_never_drops_a_word(paragraph: str) -> None:
    prepared = TextPrep.for_language("en").body(paragraph)
    assert words_lost(paragraph, prepared, english.consumed_words, english.bare_abbreviations) == []
    if any(c.isalnum() for c in paragraph):
        assert any(c.isalnum() for c in prepared)


@pytest.mark.parametrize("paragraph", SAMPLE_PARAGRAPHS)
def test_every_input_word_is_in_the_output_or_has_a_known_expansion(paragraph: str) -> None:
    """Spelled out: each word of the input is kept, or is one the rules expand on purpose."""
    expansions = {
        "dr", "mr", "mrs", "ms", "st", "jr", "sr", "e", "g", "i", "etc", "vs", "approx", "fig",
        "p", "pp", "no", "nos", "ch", "a", "m", "d", "b", "c", "th", "nd", "rd", "s", "x",
        "km", "ave", "et", "al", "cf", "vol", "chap", "rds", "ths", "l", "bn", "k", "mm", "ft",
        "in", "oz", "lb", "mph", "pt", "mme", "messrs", "mlle", "sinh", "nth", "cm", "sq",
    }  # fmt: skip
    prepared_words = set("".join(c if c.isalpha() else " " for c in say(paragraph)).lower().split())
    for word in "".join(c if c.isalpha() else " " for c in paragraph).split():
        low = word.lower()
        roman = (word.isupper() or word.islower()) and set(word.upper()) <= set("IVXLCDM")
        roman = roman and len(word) <= 5
        assert low in prepared_words or low in expansions or roman, f"lost {word!r}"


def test_a_rule_that_would_lose_a_word_is_skipped() -> None:
    class Greedy:
        language = "xx"
        consumed_words: frozenset[str] = frozenset()
        bare_abbreviations: frozenset[str] = frozenset()

        def heading(self, text: str) -> str:
            return self.body(text)

        def body(self, text: str) -> str:
            return text.replace("lost", "")

    prep = TextPrep(Greedy())
    assert prep.body("a word lost here") == "a word lost here"


def test_a_rule_that_empties_the_text_is_skipped() -> None:
    class Empties:
        language = "xx"
        consumed_words: frozenset[str] = frozenset()
        bare_abbreviations: frozenset[str] = frozenset()

        def heading(self, text: str) -> str:
            return ""

        def body(self, text: str) -> str:
            return ""

    assert TextPrep(Empties()).body("1999") == "1999"


class _LosesWordsInOneSentence:
    """Says "5" as "five", but drops the word "lost", as a broken rule might."""

    language = "xx"
    consumed_words: frozenset[str] = frozenset({"dr"})
    bare_abbreviations: frozenset[str] = frozenset()

    def heading(self, text: str) -> str:
        return self.body(text)

    def body(self, text: str) -> str:
        return text.replace("5", "five").replace("Dr.", "Doctor").replace(" lost", "")


def test_only_the_sentence_that_would_lose_a_word_is_left_as_written() -> None:
    """TP-02: one odd sentence no longer leaves the whole paragraph unprepared."""
    paragraph = "I had 5 cats. A word lost 5 here! “Then 5 left,” Dr. Who said.\tThe end 5."
    prepared = TextPrep(_LosesWordsInOneSentence()).body(paragraph)
    assert prepared == (
        "I had five cats. A word lost 5 here! “Then five left,” Doctor Who said.\tThe end five."
    )
    assert words_lost(paragraph, prepared, {"dr"}) == []


def test_the_sentences_join_back_into_the_paragraph() -> None:
    """Every character of the paragraph is in one sentence or the space after it."""
    for paragraph in [*SAMPLE_PARAGRAPHS, "", "  a.  B?  ", "He met Dr. Smith at 3 p.m. Then"]:
        pieces = _sentences(paragraph, english.consumed_words)
        assert "".join(sentence + gap for sentence, gap in pieces) == paragraph
    # Not cut after an abbreviation the rules read by the words around it.
    assert _sentences("He met Dr. Smith. Then he left.", english.consumed_words) == [
        ("He met Dr. Smith.", " "),
        ("Then he left.", ""),
    ]


def test_a_heading_that_would_lose_a_word_is_left_as_written() -> None:
    prep = TextPrep(_LosesWordsInOneSentence())
    assert prep.heading("Part 5. The word lost.") == "Part 5. The word lost."


def test_words_lost_names_the_missing_words() -> None:
    assert words_lost("the quick brown fox", "the fox") == ["quick", "brown"]
    assert words_lost("Dr. Who", "Doctor Who", {"dr"}) == []
    assert words_lost("Henry VIII", "Henry the eighth") == []
    assert words_lost("5½ cats", "five and a half cats") == []


def test_the_safety_net_counts_a_consumed_word_where_no_rule_reads_it() -> None:
    """A word the rules may turn into others ("in", "a", "no", "am", "st") may go only right
    after a number or as an abbreviation with its full stop. Anywhere else it is counted."""
    consumed, bare = english.consumed_words, english.bare_abbreviations
    assert words_lost("He came in a hurry at noon", "He came a hurry at noon", consumed) == ["in"]
    assert words_lost("He came in a hurry", "He came hurry", consumed) == ["in", "a"]
    assert words_lost("No one am I", "one I", consumed, bare) == ["No", "am"]
    assert words_lost("a cat and a dog", "a cat and dog", consumed) == ["a"]  # counted
    # Where a rule reads them, they may go.
    for written, spoken in [
        ("5 in. of snow at 5 a.m. on the 1st", "five inches of snow at five eh em on the first"),
        ("Dr. Smith et al. said", "Doctor Smith and others said"),
        ("the 1990s and 1990's, 2/3rds", "the nineteen nineties and nineteen nineties, two thirds"),
        ("at 50 km/h, 9 st 4 lbs", "at fifty kilometres per hour, nine stone four pounds"),
        ("£3 10s. 6d. and $5bn", "three pounds ten shillings and sixpence and five billion "
         "dollars"),
    ]:  # fmt: skip
        assert words_lost(written, spoken, consumed) == []
    # The bare abbreviations go wherever they stand.
    written = "Sep 11, vol ii and Kalila vs Dimnah"
    spoken = "September eleventh, volume two and Kalila versus Dimnah"
    assert words_lost(written, spoken, consumed, bare) == []
    assert words_lost(written, spoken, consumed) == ["Sep", "vol", "vs"]


def test_a_rule_that_drops_a_consumed_word_is_skipped() -> None:
    class DropsIn:
        """Says "5" as "five", but drops the "in" of "in a hurry", as a broken rule might."""

        language = "xx"
        consumed_words = english.consumed_words
        bare_abbreviations = english.bare_abbreviations

        def heading(self, text: str) -> str:
            return self.body(text)

        def body(self, text: str) -> str:
            return text.replace("5", "five").replace(" in a", " a")

    prepared = TextPrep(DropsIn()).body("He had 5 cats. He came in a hurry at noon.")
    assert prepared == "He had five cats. He came in a hurry at noon."


# --- sentence starts --------------------------------------------------------------------------


def _unmarked(written: str) -> str:
    """Text prep with no sentence start marked: what 0.2.0 and main before #85 did."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(textprep, "_mark_sentence_starts", lambda text: text)
        return prep_text(written)


# #85: a number or sign that starts a sentence after a clear sentence end keeps the sentence
# apart. The chunker only ends a sentence before a word that doesn't start in lowercase, and the
# rules write numbers and signs as lowercase words, so the first letter they write there becomes
# a capital. Each of these is two sentences as written, and stays two.
SENTENCE_STARTS = [
    # The issue's five examples.
    ("He left. 5 men came.", "He left. Five men came."),
    ("He left. 21st May was warm.", "He left. The twenty-first of May was warm."),
    ("It was over. $5 was lost.", "It was over. Five dollars was lost."),
    ("He left. -5 degrees.", "He left. Minus five degrees."),
    ("He left. No. 5 was next.", "He left. Number five was next."),
    # And the first attempt's (#67).
    ("He left. 21st of May was warm.", "He left. The twenty-first of May was warm."),
    ("He left. 2 and 3 May were warm.", "He left. The second and third of May were warm."),
    ("Stop! 1st of all, listen.", "Stop! First of all, listen."),
    ("Why? 21st-century life.", "Why? Twenty-first-century life."),
    ("Stop!! 5 men came.", "Stop!! Five men came."),
    ("Who?! 5 men came.", "Who?! Five men came."),
    ('He left. "21st May," she said.', 'He left. "The twenty-first of May," she said.'),
    ('"I left." 5 men came.', '"I left." Five men came.'),
    ("(He left.) 5 men came.", "(He left.) Five men came."),
    ("He left.  5 men came.", "He left.  Five men came."),
    ("The bird began to fly. 5 more followed.", "The bird began to fly. Five more followed."),
    ("It was done. 50% of it.", "It was done. Fifty percent of it."),
    ("It was fine. 1/2 of it.", "It was fine. One half of it."),
    ("Stop! \u00bd of them stayed.", "Stop! One half of them stayed."),
    ("He left. 1960s music played.", "He left. Nineteen sixties music played."),
    ("He left. \u201970s music played.", "He left. Seventies music played."),
    ("It ended. 5-7 men came.", "It ended. Five to seven men came."),
    ("It was done. 3:45 p.m. came.", "It was done. Three forty-five pee em came."),
    ("He left. \u22125 degrees.", "He left. Minus five degrees."),
    ("He left. ~5 men came.", "He left. About five men came."),
    ("He left. #5 was next.", "He left. Number five was next."),
    ("He left. A.D. 476 was the year.", "He left. Eh dee four hundred seventy-six was the year."),
    ("He left. [5] The men came.", "He left. [Five] The men came."),
    # A quote may close before "?" or "!" (a line number in Venus and Adonis).
    ("Or his \u201cStand, I say\u201d? 284 What cares he now?",
     "Or his \u201cStand, I say\u201d? Two hundred eighty-four What cares he now?"),
    # A word right before the full stop is enough: only a run of abbreviations rules it out.
    ("He gave a twentieth part. 170 more came.",
     "He gave a twentieth part. One hundred seventy more came."),
    ("And he answered not. 12 And they came.", "And he answered not. Twelve And they came."),
]  # fmt: skip


@pytest.mark.parametrize(("written", "spoken"), SENTENCE_STARTS)
def test_a_number_starting_a_sentence_keeps_the_sentence_apart(written: str, spoken: str) -> None:
    prepared = prep_text(written)
    assert prepared == spoken
    assert len(split_sentences(prepared)) == len(split_sentences(written)) == 2
    assert words_lost(written, prepared, english.consumed_words) == []
    # Nothing but the case of a letter the rules wrote changes.
    assert prepared.lower() == _unmarked(written).lower()


# Every input from the reviews of #67's first attempt (commit 2ad2cc8c), with its sentence count
# in 0.2.0. None has a clear sentence end before its number, so nothing changes.
PINNED_SENTENCES = [
    ("On Fri. 5 May 1865 he left for London.", 1),
    ("Tues. 21st May. Rain all day.", 2),
    ("The U.S. $5 billion plan failed.", 1),
    ("The U.S. 1st Army and the U.S. 3rd Army met.", 1),
    ("It weighed 5 lbs. 3 oz. at birth.", 1),
    ("It weighed 12 lb. 6 oz. and cost 10s. 6d. in all.", 1),
    ("The trip took 3 hrs. 20 min. by rail.", 1),
    ("He lived in Washington, D.C. 5 years.", 1),
    ("Born ca. 1850 in Washington, D.C. 3 miles away.", 1),
    ("It was B.C. 50% of the time.", 1),
    ("It was B.C. 3 years ago.", 1),
    ("William I (r. 1066-87) and Bede (d. 735) and Smith (b. 1850, d. 1900).", 1),
    ("See sec. 5 and art. 12 of the treaty.", 1),
    ("He counted... 3... 2... 1... and jumped.", 1),
    ('"Stop!" 5 men cried.', 1),
    ("Abel, 12. 15. Baker, 3. 9.", 2),
    ("Chapter One ........ 1", 1),
    ("He met Maj. Smith. 5 men came.", 1),
    ("At 3 a.m. 5 men came.", 1),
    ("At 3 p.m. $5 was lost.", 1),
    ("He woke at 6 a.m. 20 minutes later he left.", 1),
    ("It fell in 44 B.C. 15 years later he died.", 1),
    ("It fell in 44 B.C. 5 men saw it.", 1),
    ("It fell in 476 A.D. 5 men saw it.", 1),
    ("At 3 a.m. 3:45 p.m. was later.", 1),
    ("He came at 3 p.m. 1960s music played.", 1),
    ("He left at 3 p.m. 5 men came.", 1),
    ("at 10 a.m. 300 soldiers marched.", 1),
    ("It was 3 p.m. 5 minutes later he left.", 1),
    ("At 5 p.m. 21 May was warm.", 1),
    ("He came at 3 p.m. 5 men followed.", 1),
    ("He came at 10 a.m. 5 men followed.", 1),
    ("He came at 3 p.m. $5 was owed.", 1),
    ("It ended at 3 p.m. 1865 was over.", 1),
    ("He left at 11:05 AM. 5 men came.", 1),
    ("Then at 3 a.m. 5 men came.", 1),
    ("And in 44 B.C. 15 legions marched.", 1),
    ("On Monday at 3 a.m. 5 men came.", 1),
    ("Trains left at 9 a.m. 1 p.m. and 5 p.m. daily.", 1),
    ("But by 3 p.m. 20 had died.", 1),
    ("Shortly after 3 a.m. 2 shots rang out.", 1),
    ("That night at 11 p.m. 3 men arrived.", 1),
    ("From 9 a.m. to 5 p.m. 300 people visited.", 1),
    ("Between 9 a.m. and 5 p.m. 300 people visited.", 1),
    ("From 1200 B.C. to 800 B.C. 5 cities fell.", 1),
    ("But at 3 a.m. 5 men came.", 1),
    ("He said at 3 a.m. 5 men came.", 1),
    ("Between 9 a.m. 12 people arrived.", 1),
    ("He wrote in 44 B.C. 15 letters.", 1),
    ("On the 4th of July at 9 p.m. 10,000 fireworks lit the sky.", 1),
    ("Then at 3 p.m. 5 men came.", 1),
    ("On Tuesday at 3 p.m. 20 men came.", 1),
    ("Each day at 8 a.m. 20 buses leave.", 1),
    ("At exactly 3 p.m. 20 people arrived.", 1),
    ("Between 2 and 3 p.m. 40 men arrived.", 1),
    ("In the year 476 A.D. 5 kings ruled.", 1),
    ("The meeting ran from 9 a.m. until 5 p.m. 12 people spoke.", 1),
    ("At Marathon in 490 B.C. 10,000 Athenians defeated the Persians.", 1),
    ("Shortly before 9 p.m. 300 guests had arrived.", 1),
    ("Around 3 p.m. 5 men came.", 1),
    ("After 44 B.C. 5 cities fell.", 1),
    ("At about 3 p.m. 5 men came.", 1),
    ("At 11 AM. 5 men came.", 1),
    ("As Paul says in Rom. 8:28 all things work together.", 1),
    ("Compare Matt. 5 and Isa. 53 for the same thought.", 1),
    ("See Ps. 23 and Ex. 3 for the divine name.", 1),
    ("Read Bk. 3 of the Iliad and Sect. 4 of the Ethics.", 1),
    ("See vv. 3-5 and ll. 10-12 of the poem.", 1),
    ("The 2nd Bn. 300 strong held the ridge.", 1),
    ("He served in the Govt. 5 years.", 1),
    ("In Pt. 2 the plot thickens.", 1),
    ("Beethoven's Sym. 5 opens with four notes.", 1),
    ("See Eq. 4 and Prop. 7 below.", 1),
    ("See Heb. 11:1 for faith.", 1),
    ("See 1 Cor. 13 on love.", 1),
    ("Cf. Luke 2. 14 shows it.", 1),
    ("Turn to Gen. 1 and Rev. 21:4.", 1),
    ("The ship lay at lat. 51 N, long. 3 W.", 1),
    ("It cost Rs. 5 in all.", 1),
    ("He sold 3 qrs. 5 lbs. of wheat.", 1),
    ("It rose 3 deg. 5 min. in an hour.", 1),
    ("Bread, cheese, &c. 5 baskets in all.", 1),
    ("See ch. iii. 5 for this.", 1),
    ("Part II. 3 Men in a Boat", 1),
]

# And the issue's: a lowercase abbreviation the lists don't know ends no sentence.
PINNED_SENTENCES += [
    ("[4th cent. B.C.] The general spoke.", 2),
    ("(cf. Alcaeus frag. 18, and others)", 1),
    ("See lib. 33 and stat. 1 of the act.", 1),
    ("The town (pop. 5,000) grew.", 1),
    ("The town had a pop. 5,000 in all.", 1),
    ("Load it to max. 300 and no more.", 1),
    ("He lived at apt. 5 for a year.", 1),
    ("Call ext. 245 at once.", 1),
    ("The peak (alt. 3,000 ft.) was bare.", 1),
    ("He was aged 3 yrs. 6 mos. at the time.", 1),
    ("He was born bef. 1880 in Kent.", 1),
    ("See chaps. 3 and 4.", 1),
    ("It rose 5 per cent. 20 years later it fell.", 1),
    ("The interest was 3 per cent. 4 per cent. was asked.", 1),
    ("The ship lay at Lat. 51 N, long. 3 W.", 1),
    ("I. 1815", 1),
    ("He served in the Govt. 5 years.", 1),
]

# A law cited in a code, in Milman's Gibbon: "leg." is "lex", not the word (review of #140).
PINNED_SENTENCES += [
    ("See the Codex Theodos. l. xiii. tit. iv. leg. 1. This law is dated in the year 334.", 2),
    ("So the code says, l. vi. tit. iv. leg. 21. The senators paid it.", 2),
]


@pytest.mark.parametrize(("written", "sentences"), PINNED_SENTENCES)
def test_no_sentence_is_split_where_0_2_0_keeps_it_whole(written: str, sentences: int) -> None:
    prepared = prep_text(written)
    assert prepared == _unmarked(written)
    assert len(split_sentences(prepared)) == sentences
    assert words_lost(written, prepared, english.consumed_words) == []


@pytest.mark.parametrize(
    "word",
    sorted(
        NOT_SENTENCE_ENDS
        | {"etc", "approx", "vol", "fig", "dept", "est", "gen", "rev", "prof", "sept", "oct"}
        | {"in", "go", "vv", "ll", "ff", "lbs", "hrs", "yds", "cwt", "mph", "sqq", "pp"}
        | {"Rom", "Matt", "Fri", "Smith", "Gone", "U.S", "p.m", "a.m", "iii", "xiv", "mix"}
        | {"frag", "stat", "zorp", "well-known", "1865", "10s"}
    ),
)
def test_a_full_stop_after_anything_but_an_ordinary_word_is_no_clear_end(word: str) -> None:
    # An abbreviation, a word too short or with no vowel, a capitalised word, a dotted form, a
    # lowercase Roman numeral, a word the common-word list doesn't know, or a number.
    written = f"See {word}. 5 of them."
    assert prep_text(written) == _unmarked(written)
    assert prep_text(written).endswith(" five of them.")


@pytest.mark.parametrize(
    "written",
    [
        "He counted... 3... 2... 1... and jumped.",  # an ellipsis
        "He waited\u2026 5 men came.",
        "Chapter One ........ 1",  # a dot leader
        '"Stop!" 5 men cried.',  # "!" or "?" before a closing quote
        '"Why?" 5 men asked.',
        "He said hello.5 men came.",  # no space after the full stop
        "He left.\n5 men came.",  # a line break, not a space
        "He left. it was 5 men.",  # a sentence written in lowercase stays that way
        "Antimony, precipitated . 24 grains.",  # a full stop set apart from its word
        "Cut along the line from. 1 to 2, then round.",  # a full stop that is a slip
        "He left. \u00a7 5 says so.",  # a space between the sign and its number
        # "!" or "?" after a digit is a factorial, not a sentence end.
        "The values are 2! 3! 4! in turn.",
        "The terms are 1/2! 1/3! and so on.",
        "Is it 5? 6 or 7 would do.",
        # A word in a run of abbreviations is one too, as in a citation (review of #140).
        "See tom. ii. part. 79. The next.",
        "(De Guignes, Hist. des Huns, tom. ii. part. 79.)",
        "Euc. post. 12",
        "Cicero, de Off. lib. iii. cap. 5.",
    ],
)
def test_a_number_after_an_unclear_end_stays_lowercase(written: str) -> None:
    assert prep_text(written) == _unmarked(written)


def test_only_letters_the_rules_wrote_are_capitalised() -> None:
    # The book's own letters never change: a titlecase or non-Latin letter, or a capital.
    prep = TextPrep.for_language("en")
    assert prep.body("He wrote it down. \u01c5emal came at 5.") == (
        "He wrote it down. D\u017eemal came at five."
    )
    # Polytonic Greek is folded to its base letters, as before.
    greek = "He left. \u1f0d\u03b4\u03b7\u03c2 was the word at 5 p.m."
    folded = "He left. \u0391\u03b4\u03b7\u03c2 was the word at five pee em."
    assert prep.body(greek) == _unmarked(greek) == folded
    assert prep.body("He left. The 21st of May was warm.") == (
        "He left. The twenty-first of May was warm."
    )
    # A number in the book's brackets, such as a footnote mark, gets its capital inside them:
    # the rules wrote the word, and the sentence before it clearly ended.
    assert prep.body("He left. [12] and then he came.") == "He left. [Twelve] and then he came."


def test_a_paragraph_already_holding_the_mark_is_left_unmarked() -> None:
    # Sentence starts are marked with a control character while the rules run. A paragraph
    # that has one of its own is prepared without marks and keeps it.
    assert prep_text("He left. 5 men\x1f came.") == "He left. five men\x1f came."
    assert "\x1f" not in prep_text("He left. 5 men came.")


def test_a_fix_that_starts_a_sentence_in_lowercase_gets_its_capital() -> None:
    # #68 item 2: a respelling that keeps its small letter (it would read as a numeral with a
    # capital while the rules run) gets one after them, where a sentence clearly starts.
    prep = TextPrep.for_language("en", Pronunciations((Pronunciation("Ivan", "i-vahn"),)))
    prepared = prep.body("Jim was late. Ivan was not. Book Ivan was read.")
    assert prepared == "Jim was late. I-vahn was not. Book i-vahn was read."
    assert split_sentences(prepared) == [
        "Jim was late.",
        "I-vahn was not.",
        "Book i-vahn was read.",
    ]


def test_a_fix_for_an_abbreviation_makes_no_sentence_end() -> None:
    # Sentence starts are judged on the text as written, before the fixes: "Govt." is no clear
    # end, even once a fix has made it "government.".
    prep = TextPrep.for_language("en", Pronunciations((Pronunciation("Govt", "government"),)))
    prepared = prep.body("He served in the Govt. 5 years.")
    assert prepared == "He served in the Government. five years."
    assert len(split_sentences(prepared)) == 1


class _EnglishLosingAWord:
    """English rules that drop the word "lost", as a broken rule might."""

    language = "en"
    consumed_words = english.consumed_words
    bare_abbreviations = english.bare_abbreviations

    def heading(self, text: str) -> str:
        return self.body(text)

    def body(self, text: str) -> str:
        return english.body(text).replace(" lost", "")


def test_a_sentence_left_as_written_keeps_the_marks_around_it() -> None:
    # The safety net prepares the paragraph again a sentence at a time; the sentence that
    # would lose a word is left as written, and the sentences after it still get capitals.
    written = "I had 5 cats. A word lost here! 5 men came. It was over. 5 left."
    prepared = TextPrep(_EnglishLosingAWord()).body(written)
    assert prepared == "I had five cats. A word lost here! Five men came. It was over. Five left."
    assert words_lost(written, prepared, english.consumed_words) == []
    assert "\x1f" not in prepared


# Sentence ends and starts that come up in books, for the corpus test below.
_ENDS = [
    "He left.", "It was 1865.", "At 3 p.m.", "He left at 3 p.m.", "in 44 B.C.", "On Fri.",
    "The U.S.", "Mr.", "J.", "e.g.", "Stop!", '"Stop!"', "Why?", "He counted...", "12 lb.",
    "See sec.", "Born ca.", "(d.", "Main St.", "etc.", "He met Maj.", "on the 3rd.", "Fig.",
    "As Paul says in Rom.", "See vv.", "The day was long.", "at lat. 51, long.", "see ch. iii.",
    "It was done.", "(He left.)", '"I left."', "the 4th cent.", "pop.", "per cent.", "in Dec.",
    "He came in.", "",
]  # fmt: skip
_STARTS = [
    "5 men came.", "21 May was warm.", "21st of May was warm.", "the 21st of May came.",
    "The 21 May came.", "$5 was lost.", "50% left.", "-5 degrees.", "1960s music.", "1/2 of it.",
    "3:45 p.m. came.", "No. 5 was next.", "A.D. 476 came.", "2 and 3 May came.",
    "3-4 May came.", "that 21 May came.", "every 4 July came.", "at last 4 July came.",
    '"21st May," she said.', "(5 men) came.", "Smith came.", "it was fine.", "B.C. 50 came.",
    "1st of all, listen.", "~5 men came.", "\u00bd of it.", "8:28 all things.", "Dec. 5 came.",
]  # fmt: skip
# A clear sentence end: "!" or "?", or a full stop after a lowercase word, with the closing
# quotes and brackets after it.
_CLEAR_END = re.compile(r"(?:(?:^|\s)[\"'(\[\u201c\u2018]*[a-z]+|[!?])\.?[\"')\]\u201d\u2019]*$")


def _sentence_ends(text: str) -> set[int]:
    """Where each sentence but the last ends in ``text``, as the chunker sees it."""
    sentences = split_sentences(text)
    ends, position = set(), 0
    for sentence in sentences[:-1]:
        position += len(sentence) + 1
        ends.add(position - 1)
    return ends


def test_sentence_starts_only_change_case_and_only_split_after_a_clear_end() -> None:
    """Over a corpus of sentences, marking sentence starts changes nothing but the case of
    letters the rules wrote, splits a sentence only right after a clear sentence end, never
    joins two, and loses no word: every character is in a chunk."""
    written_corpus = [w for w, _ in SENTENCE_STARTS] + [w for w, _ in PINNED_SENTENCES]
    written_corpus += SAMPLE_PARAGRAPHS
    written_corpus += [f"{end} {start}".strip() for end in _ENDS for start in _STARTS]
    for written in written_corpus:
        prepared, reference = prep_text(written), _unmarked(written)
        assert prepared.lower() == reference.lower(), written
        assert "\x1f" not in prepared, written
        ends, reference_ends = _sentence_ends(prepared), _sentence_ends(reference)
        assert reference_ends <= ends, written
        text = " ".join(split_sentences(prepared))
        for end in ends - reference_ends:
            assert _CLEAR_END.search(text[:end]), (written, text[:end])
        lost = words_lost(written, prepared, english.consumed_words, english.bare_abbreviations)
        assert lost == [], written
        chunk_paragraphs(0, [prepared], 60)  # raises if a chunk loses a character


def test_every_sentence_start_reaches_a_chunk() -> None:
    """A book's chunks hold every word: the capitals change no text a chunk carries."""
    paragraphs = tuple(written for written, _ in SENTENCE_STARTS)
    book = Book("Starts", (), "en", (Chapter("1. 5 Men", paragraphs),))
    chunks = plan_chunks(book, 40)[0]  # checks every character is in a chunk
    spoken = [spoken for _, spoken in SENTENCE_STARTS]
    for index, paragraph in enumerate(spoken, start=1):
        assert " ".join(c.text for c in chunks if c.paragraph == index) == " ".join(
            paragraph.split()
        )
    second = [c for c in chunks if c.paragraph > 0 and c.sentence == 1 and c.part == 0]
    assert len(second) == len(spoken)


# --- TextPrep ---------------------------------------------------------------------------------


def test_text_prep_applies_pronunciations_first_then_the_rules() -> None:
    fixes = Pronunciations((Pronunciation("Hermione", "her-MY-oh-nee"),))
    prep = TextPrep.for_language("en", fixes)
    assert prep.body("Hermione paid $5.") == "Her-my-oh-nee paid five dollars."


def test_the_rules_still_see_the_capital_of_a_fixed_name() -> None:
    # #68: a respelling keeps the book's capital, so the rules that look for a capital after
    # an abbreviation (a title before a name, a full stop that also ends a sentence) still
    # find one.
    prep = TextPrep.for_language("en", Pronunciations((Pronunciation("Della", "DELL-uh"),)))
    assert prep.body("Gen. Della spoke.") == "General Dell-uh spoke."
    assert prep.body("He left at 3 p.m. Della stayed.") == (
        "He left at three pee em. Dell-uh stayed."
    )


def test_the_rules_never_read_a_fixed_name_as_a_roman_numeral() -> None:
    # #68 review: a capital on "i-vahn" made a heading "Ivan" read "one-vahn".
    prep = TextPrep.for_language("en", Pronunciations((Pronunciation("Ivan", "i-vahn"),)))
    assert prep.heading("Ivan") == "i-vahn"
    assert prep.body("Book Ivan was read.") == "Book i-vahn was read."
    # a real numeral still is one
    assert prep.body("Book I of the Iliad was read.") == "Book one of the Iliad was read."
    assert starts_with_numeral("I-vahn")
    assert starts_with_numeral("V vee")
    assert starts_with_numeral("XIV")
    assert not starts_with_numeral("Ivan")
    assert not starts_with_numeral("Mix-ee")
    assert not starts_with_numeral("D'ar")  # like "I'm"
    assert not starts_with_numeral("A-lee")


def test_a_pronunciation_fix_can_cover_an_abbreviation() -> None:
    fixes = Pronunciations((Pronunciation("Dr. Who", "the Doctor"),))
    assert TextPrep.for_language("en", fixes).body("Dr. Who and Dr. Smith") == (
        "The Doctor and Doctor Smith"
    )


def test_chapter_prepares_the_title_as_a_heading_and_the_rest_as_text() -> None:
    chapter = Chapter("XII. The Storm", ("It cost $5.", "Dr. Who came."))
    assert TextPrep.for_language("en").chapter(chapter) == (
        "twelve. The Storm",
        "It cost five dollars.",
        "Doctor Who came.",
    )


def test_a_chapter_with_no_title_has_only_paragraphs() -> None:
    assert TextPrep.for_language("en").chapter(Chapter("", ("3 men",))) == ("three men",)


@pytest.mark.parametrize(
    ("language", "is_english"),
    [(None, True), ("", True), ("en", True), ("en-GB", True), ("EN_us", True),
     ("eng", True), ("English", True), (" en", True), ("und", True),
     ("fr", False), ("fra", False), ("French", False), ("zh-CN", False), ("de", False)],
)  # fmt: skip
def test_rules_come_from_the_books_language(language: str | None, is_english: bool) -> None:
    assert (rules_for(language) is rules_for("en")) is is_english


@pytest.mark.parametrize("language", ["eng", "English", " en", "en-GB", "ENG", "und", None])
def test_every_way_of_writing_english_gets_the_english_rules(language: str | None) -> None:
    """ISO 639-2's "eng" (common in EPUB metadata), the name, a stray space, and "und"
    (undetermined, like a book that doesn't say) all get the English rules, losing no word."""
    written = "Dr. Smith paid $5.50 on 4 July 1776."
    spoken = TextPrep.for_language(language).body(written)
    assert spoken == (
        "Doctor Smith paid five dollars and fifty cents on the fourth of July, "
        "seventeen seventy-six."
    )
    assert words_lost(written, spoken, rules_for("en").consumed_words) == []


@pytest.mark.parametrize("language", ["fr", "fra", "French", "fr-CA"])
def test_another_language_however_written_is_voiced_as_written(language: str) -> None:
    written = "Dr. Smith paid $5.50 on 4 July 1776."
    assert TextPrep.for_language(language).body(written) == written


def test_languages_without_rules_are_voiced_as_written() -> None:
    assert isinstance(rules_for("fr"), PassthroughRules)
    prep = TextPrep.for_language("fr", Pronunciations((Pronunciation("Paris", "pah-ree"),)))
    assert prep.body("Le Dr. Paris a 5 chats.") == "Le Dr. Pah-ree a 5 chats."
    assert prep.heading("Chapitre XII") == "Chapitre XII"


# --- Text eSpeak NG 1.52 crashes on (tomecast.marks: enclosed letters, hyphens it can't follow) ---

# The voice languages Tomecast ships, as text prep sees a book's language.
VOICE_LANGUAGES = ["en", "en-GB", "hi", "ja", "zh", "es", "fr", "it", "pt-BR"]

# Each crashed eSpeak NG 1.52 (an abort or a segmentation fault) in at least one voice, measured
# through its C library; tests/test_espeak_marks.py runs them again (-m integration).
ESPEAK_CRASHERS = [
    ("यह पार्किंग🅿 है।", "यह पार्किंग P है।"),  # the Hindi voice: "stack smashing detected"
    ("안녕🅿 친구", "안녕 P 친구"),
    ("नमस्ते🅿️", "नमस्ते P"),  # with the emoji variation selector, which goes with it
    ("🅿नमस्तेα", "P नमस्तेα"),
    ("北京🅿P", "北京 P P"),
    ("🅱서울α", "B 서울α"),  # every voice
    ("🅰ලංකාα", "A ලංකාα"),
    ("🅾हिंदीα", "O हिंदीα"),
    ('"-नमस्ते', '"- नमस्ते'),  # every voice: a segmentation fault
    ("(-पार्किंग)", "(- पार्किंग)"),
    ("★-पार्किंग है", "★- पार्किंग है"),
    ("Hello. ★-かな", "Hello. ★- かな"),
    ("He said. “-नमस्ते”", "He said. “- नमस्ते”"),
    ("€-北京", "€- 北京"),
    ("x, ,-park-नमस्ते", "x, ,- park-नमस्ते"),  # the word goes on past another hyphen
    # A variation selector, a keycap or a zero-width space after the sign, or a no-break space
    # before the hyphen, which eSpeak doesn't take for a space.
    ("★️-नमस्ते", "★️- नमस्ते"),
    ("#\u20e3-नमस्ते", "#\u20e3- नमस्ते"),
    ("★\u200b-नमस्ते", "★\u200b- नमस्ते"),
    ('वह बोला, "\u00a0-नमस्ते"', 'वह बोला, "\u00a0- नमस्ते"'),
    ("«\u202f-かな", "«\u202f- かな"),
    ("Hello. \u2007-北京", "Hello. \u2007- 北京"),
    # After a letter or mark eSpeak doesn't join to the hyphen.
    ("x\u0301-नमस्ते", "x\u0301- नमस्ते"),
    ("\u0483-नमस्ते", "\u0483- नमस्ते"),  # the Cyrillic titlo
    ('"¹-नमस्ते', '"¹- नमस्ते'),
]
# A number in a circle, or a digit of another script, is a sign to eSpeak too, but the English
# rules say it first.
NUMBER_CRASHERS = [
    ("①-पार्किंग", "①- पार्किंग", "one-पार्किंग"),
    ("⑮-㈲", "⑮- ㈲", "fifteen-㈲"),
    ("१-नमस्ते", "१- नमस्ते", "one-नमस्ते"),
    ("٠-नमस्ते", "٠- नमस्ते", "zero-नमस्ते"),
]


def _letters(text: str) -> str:
    """The letters and digits of ``text``, in order, with nothing between them."""
    return "".join(character for character in text if character.isalnum())


def _words_kept(written: str, spoken: str) -> list[str]:
    """The words of ``written``, enclosed letters left out, that aren't each a whole word of
    ``spoken``: an enclosed letter must never join or change a word next to it."""
    plain = "".join(
        " " if character in _ENCLOSED_OR_SELECTOR else character for character in written
    )
    words = [word for word in plain.split() if _letters(word)]  # not a lone accent
    return [word for word in words if word not in spoken.split()]


_ENCLOSED_OR_SELECTOR = set(marks.ENCLOSED_LETTERS) | {"\ufe0e", "\ufe0f"}


@pytest.mark.parametrize("language", VOICE_LANGUAGES)
@pytest.mark.parametrize(("written", "prepared"), ESPEAK_CRASHERS)
def test_text_espeak_crashes_on_is_set_apart_in_every_language(
    language: str, written: str, prepared: str
) -> None:
    """An enclosed letter becomes its plain letter, set apart from the words next to it, and a
    hyphen eSpeak can't follow gets a space before a word of another script. Nothing is lost."""
    spoken = TextPrep.for_language(language).body(written)
    assert spoken == prepared
    assert words_lost(marks.normalised(written), spoken) == []
    # Every letter and digit is still there, in order: the enclosed ones as plain letters.
    assert _letters(spoken) == _letters(written.translate(_PLAIN))


_PLAIN = str.maketrans({"🅿": "P", "🅱": "B", "🅰": "A", "🅾": "O"})


@pytest.mark.parametrize("language", VOICE_LANGUAGES)
@pytest.mark.parametrize(("written", "prepared", "english"), NUMBER_CRASHERS)
def test_a_hyphen_after_a_number_espeak_cant_join_is_set_apart_unless_english_says_it(
    language: str, written: str, prepared: str, english: str
) -> None:
    spoken = TextPrep.for_language(language).body(written)
    assert spoken == (english if language.startswith("en") else prepared)


@pytest.mark.parametrize("language", ["en", "hi"])
@pytest.mark.parametrize(
    ("written", "plain"),
    [
        ("🅷🅴🅻🅻🅾 world", "HELLO world"),  # a run of them is one word
        ("🅷️🅴️🅻️🅻️🅾️ world", "HELLO world"),  # with emoji selectors too
        ("🅿️🅿️", "PP"),
        ("Type 🅰 blood", "Type A blood"),
        ("🄰🄱🄲", "ABC"),  # squared letters
        ("🅐 and 🅩", "A and Z"),  # negative circled letters
        ("🅋 or 🄭", "MV or CD"),  # squared and circled abbreviations
        ("🆊", "P"),  # a crossed negative squared P
        ("🅰\u0301", "Á"),  # an accent after one stays on it
        # Next to a Latin word too: joined, the word would change ("Phere", "Apositive").
        ("Park 🅿️here", "Park P here"),
        ("🅿️Parking only", "P Parking only"),
        ("Blood type 🅰️positive", "Blood type A positive"),
        ("The 🅿️ sign.", "The P sign."),
    ],
)
def test_enclosed_letters_become_plain_letters(language: str, written: str, plain: str) -> None:
    spoken = TextPrep.for_language(language).body(written)
    assert spoken == plain
    assert _words_kept(written, spoken) == []


def test_an_enclosed_letter_next_to_a_digit_is_set_apart() -> None:
    assert TextPrep.for_language("hi").body("🅿42") == "P 42"
    assert TextPrep.for_language("hi").body("४🅿") == "४ P"  # a digit of another script too
    assert TextPrep.for_language("en").body("🅿42") == "P forty-two"


def test_no_enclosed_letter_is_lost_and_each_is_set_apart_from_every_word() -> None:
    """Every enclosed letter, between every kind of neighbour, keeps every letter and digit,
    leaves each word next to it whole, and gets a space next to any letter or digit (or a
    mark that ends a word before it) that isn't an enclosed letter too."""
    enclosed = marks.ENCLOSED_LETTERS
    assert len(enclosed) == 26 * 3 + 1 + 14  # squared, negative circled and squared, crossed P
    neighbours = ["", " ", "a", "Park", "é", "7", "क", "नमस्ते", "서울", "ලංකා", "北京", "α", "४", "."]
    for character, plain in enclosed.items():
        for before in [*neighbours, "🅿"]:
            for after in [*neighbours, "🅿"]:
                written = f"{before}{character}{after}"
                spoken = TextPrep.for_language("hi").body(written)
                assert _letters(spoken) == _letters(written.translate(_ALL_PLAIN)), written
                assert words_lost(marks.normalised(written), spoken) == [], written
                assert _words_kept(written, spoken) == [], written
                assert character not in spoken
                word_before = before[-1:].isalnum() or before.endswith("ते")
                word_after = after[:1].isalnum()
                assert f"{plain} " in spoken or not word_after, written
                assert f" {plain}" in spoken or not word_before, written
                if before == "🅿":
                    assert f"P{plain}" in spoken, written
                if after == "🅿":
                    assert f"{plain}P" in spoken, written


_ALL_PLAIN = str.maketrans(marks.ENCLOSED_LETTERS)


@pytest.mark.parametrize(
    "text",
    [
        "x-नमस्ते",  # after a letter eSpeak joins to the hyphen
        "é-नमस्ते",
        "1-पार्किंग",
        "नमस्ते-नमस्ते",  # after a vowel sign
        "धीरे-धीरे",
        "Москва-Петербург",
        "Ωμέγα-Ωμέγα",
        "かな-カナ",
        "北京-上海",
        "서울-부산",
        "★-rated",  # ASCII only after it
        '"-Hello',
        "(-x)",
        "★-Été",  # Latin-1 letters after it are safe too
        "★ -पार्किंग",  # already apart
        "★–पार्किंग",  # an en dash: eSpeak doesn't crash on it
        "U.S.-based",
        '"-park\u00a0x',  # nothing but ASCII after the hyphen
        "",
    ],
)
def test_other_hyphens_are_left_as_they_are(text: str) -> None:
    assert marks.hyphens_spaced(text) == text


@pytest.mark.parametrize(
    "text",
    [
        # Curly quotes, dashes and byte-order marks don't make a word one of another script: a
        # space after the hyphen would make eSpeak read the dots ("U dot S dot led").
        "They called it the “U.S.-led” war.",
        "a U.S.-backed—some say U.S.-led—coup",
        "at the a.m.-shift’s end",
        "it was “U.S.-made.”",
        "a.e.i.o.u.-twang.\ufeff—",
        "the “U.S.-Mexico” border",
    ],
)
def test_english_after_a_full_stop_and_a_hyphen_reads_as_written(text: str) -> None:
    assert marks.hyphens_spaced(text) == text
    assert ".- " not in TextPrep.for_language("en").body(text)


# What can come between a sign and the hyphen, as eSpeak still reads it as one word.
_JOINERS = ["", "\u00a0", "\u202f", "\u2007", "\ufe0f", "\ufe0e", "\u20e3", "\u200b", "\ufeff"]


def test_a_hyphen_after_a_sign_gets_a_space_and_nothing_is_lost() -> None:
    signs = "\"'([{.,;:!?*#&+=<>/\\|_~^`@$%©®™°±×÷§¶•…†‡‰′″€£¥¢★→√∞≤✓😀①⒈⒜🄫🈪㈠«»“”‘’「」（、¹"
    words = ["नमस्ते", "北京", "かな", "서울", "ලංකා", "Ωμέγα", "xपार्किंग", "Ḁḁ", "㊉", "९"]
    for prefix in ["", "Hello. ", "He said "]:
        for sign in signs:
            for joiner in _JOINERS:
                for word in words:
                    written = f"{prefix}{sign}{joiner}-{word}"
                    spoken = marks.hyphens_spaced(written)
                    assert spoken == f"{prefix}{sign}{joiner}- {word}", ascii(written)
                    assert spoken.replace("- ", "-", 1) == written  # only the space is new


@pytest.mark.parametrize("before", ["٠", "९", "¹", "x\u0301", "\u0483", "ꜣ", "\u00a0"])
def test_a_hyphen_after_a_character_espeak_doesnt_join_gets_a_space(before: str) -> None:
    assert marks.hyphens_spaced(f"word{before}-नमस्ते") == f"word{before}- नमस्ते"


# --- a dash typed as two hyphens ------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        # "minus" was said for the second hyphen.
        ("half-pennies--421 pennies", "half-pennies\u2014four hundred twenty-one pennies"),
        ("INGREDIENTS.--4 mackerel", "INGREDIENTS.\u2014four mackerel"),
        ("Sufficient,--2 for a dish.", "Sufficient,\u2014two for a dish."),
        (
            "the following:--75.52 per cent.",
            "the following:\u2014seventy-five point five two per cent.",
        ),
        ("(See above.)--2 men", "(See above.)\u2014two men"),
        ('"No"--5 men', '"No"\u2014five men'),
        ("_Time_--50 minutes", "_Time_\u2014fifty minutes"),
        ("plan B--5 men", "plan B\u2014five men"),
        ("60--70 degrees", "sixty\u2014seventy degrees"),
        # The number after it is read as it would be after any other dash.
        (
            "Dec. 6, 1864--8.30 P.M.",
            "December sixth, eighteen sixty-four\u2014eight thirty pee em.",
        ),
        ("Time.--1-1/2 to 2 hours.", "Time.\u2014one and a half to two hours."),
    ],
)
def test_a_dash_typed_as_two_hyphens_before_a_number_is_no_minus(written: str, spoken: str) -> None:
    assert prep_text(written) == spoken


@pytest.mark.parametrize(
    "written",
    [
        # A number below zero.
        "It fell to -5 degrees.", "(-5)", "\u22125", "cold\u2014-5 degrees",
        # Two hyphens that may be a dash and a minus, or two minuses: read as they were.
        "at --5 degrees", "(--5)", "--5", '"--5', "cold---5",
        "x = 3--5", "3--5 = 8", "x--5", "(x + 1)--5 = 3",
        "from -20--5", "from 20--5 \u00b0C", "from 20 \u00b0C--5 \u00b0C",
    ],
)  # fmt: skip
def test_a_hyphen_that_may_be_a_minus_is_still_said(written: str) -> None:
    assert "minus five" in prep_text(written)


def test_a_book_with_typed_dashes_before_numbers_is_spoken_whole() -> None:
    """Through plan_chunks: every word is in a chunk, in order, and none is added."""
    paragraph = (
        "Every pocket was stuffed with pennies and half-pennies--421 pennies and 270 "
        "half-pennies. Time.--50 minutes. Sufficient,--6 potatoes for 3 persons. It was -5."
    )
    book = Book("Pennies", (), "en", (Chapter("One", (paragraph,)),))
    texts = [chunk.text for chapter in plan_chunks(book, 80) for chunk in chapter]
    said = (
        "One Every pocket was stuffed with pennies and half-pennies four hundred twenty-one "
        "pennies and two hundred seventy half-pennies Time fifty minutes Sufficient six "
        "potatoes for three persons It was minus five"
    )
    assert " ".join(re.findall(r"[\w-]+", " ".join(texts))) == said


def test_a_book_with_text_espeak_crashes_on_is_planned_without_it() -> None:
    """Through plan_chunks, as a conversion does: every chunk is crash-free and every letter of
    the book is in a chunk (plan_chunks checks that too)."""
    paragraphs = tuple(written for written, _ in ESPEAK_CRASHERS)
    book = Book("Crashers", (), "hi", (Chapter("अध्याय 1", paragraphs),))
    texts = [chunk.text for chapter in plan_chunks(book, 200) for chunk in chapter]
    joined = " ".join(texts)
    for character in "🅿🅱🅰🅾":
        assert character not in joined
    for crasher in ('"-न', "(-प", "★-प", "\ufe0f-न", "\u00a0-न", "\u202f-か", "\u0301-न"):
        assert crasher not in joined
    assert _letters(joined) == _letters(("अध्याय 1 " + " ".join(paragraphs)).translate(_PLAIN))


@pytest.mark.parametrize(
    "text",
    [
        "x" * 200_000,  # one long run with no space and no hyphen
        "★-x" * 70_000 + "न",  # hyphens after signs, and a letter of another script at the end
        "🅿न" * 70_000,  # enclosed letters, each set apart
        "🅿" * 200_000,  # one long run of enclosed letters
    ],
    ids=["no spaces", "hyphens", "enclosed letters", "enclosed run"],
)
def test_long_runs_are_set_apart_in_linear_time(text: str) -> None:
    started = time.perf_counter()
    marks.hyphens_spaced(marks.normalised(text))
    assert time.perf_counter() - started < 5  # linear: well under a second


# --- wars, days, manuscripts, citations and word joiners --------------------------------------


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("World War I began.", "World War one began."),
        ("Before World War I the town was small.", "Before World War one the town was small."),
        (
            "World War I had ended; World War I veterans came. World War II began.",
            "World War one had ended; World War one veterans came. World War two began.",
        ),
        ("AFTER WORLD WAR I ENDED", "AFTER WORLD WAR one ENDED"),
        ("a World War I pilot", "a World War one pilot"),
        ("a World War I-era plane", "a World War one-era plane"),
        ("the post-World War I boom", "the post-World War one boom"),
        ("the World War I veterans", "the World War one veterans"),
        ("the World War I and II bombers", "the World War one and II bombers"),
        ("the World War I Memorial", "the World War one Memorial"),
        # The pronoun, after a war that has its name already or was once the only one.
        ("In the First World War I served.", "In the First World War I served."),
        ("In the Second World War I lost him.", "In the Second World War I lost him."),
        ("After the World War I went home.", "After the World War I went home."),
        ("the last World War I saw", "the last World War I saw"),
        ("Since World War I have waited.", "Since World War I have waited."),
        # Any other war, and the labels the general rule leaves.
        ("The War I fought in was long.", "The War I fought in was long."),
        ("In that war I lost my leg.", "In that war I lost my leg."),
        ("Type I diabetes, a Phase I trial", "Type I diabetes, a Phase I trial"),
        ("In the World I know, war I hate.", "In the World I know, war I hate."),
    ],
)
def test_world_war_i_is_a_number_before_a_word(written: str, spoken: str) -> None:
    assert say(written) == spoken
    assert prep_text(written) == spoken  # the safety net lets it through


def test_the_safety_net_still_counts_the_pronoun_after_a_war() -> None:
    assert words_lost("World War I began", "World War one began") == []
    assert words_lost("a World War I-era gun", "a World War one-era gun") == []
    assert words_lost("In the First World War I fought", "In the First World War one fought") == [
        "I"
    ]
    assert words_lost("World War I began. I went.", "World War one began. one went.") == ["I"]


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        (
            "The battle of July 1-3, 1863, decided it.",
            "The battle of July first to third, eighteen sixty-three, decided it.",
        ),
        ("May 5-6, 1862", "May fifth to sixth, eighteen sixty-two"),
        ("May 5\u20136 1862", "May fifth to sixth, eighteen sixty-two"),
        ("Sept. 19-20, 1881", "September nineteenth to twentieth, eighteen eighty-one"),
        ("Sept. 19--20, 1881", "September nineteenth to twentieth, eighteen eighty-one"),
        ("July 1st-3rd, 1863", "July first to third, eighteen sixty-three"),
        ("on June 5\u20136 the fleet", "on June fifth to sixth the fleet"),
        ("From July 1\u20133 it rained", "From July first to third it rained"),
        ("July 1 to 3, 1863", "July first to third, eighteen sixty-three"),
        ("July 1 through 3, 1863", "July first through third, eighteen sixty-three"),
        ("July 1 and 2, 1863", "July first and second, eighteen sixty-three"),
        ("from July 1 to 3.", "from July first to third."),
        ("Dec. 24-25: closed", "December twenty-fourth to twenty-fifth: closed"),
        ("July 1-3:30", "July first-three thirty"),
        ("July 1 to 3 the fleet lay", "July first to third the fleet lay"),
        ("July 1 - 3, 1863", "July first to third, eighteen sixty-three"),
        ("July 1-3, 1500 men fell", "July first to third, one thousand five hundred men fell"),
        # Two whole dates, and the day-first form, read as they did.
        (
            "July 1, 1863-July 3, 1863",
            "July first, eighteen sixty-three-July third, eighteen sixty-three",
        ),
        ("on 5-6 May 1862", "on the fifth to sixth of May, eighteen sixty-two"),
        ("April 2 - 3 May", "April second - the third of May"),
        # Not two days: a count, a time, or numbers that can't be days.
        ("on May 40-50", "on May forty to fifty"),
        ("May 3-2", "May third-two"),
        ("On May 1 - 3 men came", "On May first - three men came"),
        ("On May 1-3 men came", "On May first-three men came"),
        ("On May 1 to 3 of them", "On May first to three of them"),
        ("On July 1 and 2 more", "On July first and two more"),
        ("July 1\u20143 fell", "July first\u2014three fell"),
        ("July 1 - 3 p.m.", "July first - three pee em."),
        ("July 1, 1863, was hot", "July first, eighteen sixty-three, was hot"),
    ],
)
def test_a_range_of_days_after_its_month(written: str, spoken: str) -> None:
    assert say(written) == spoken
    assert prep_text(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("In the MS. sometimes written so.", "In the manuscript sometimes written so."),
        ("I have read your MS. It is good.", "I have read your manuscript. It is good."),
        ("MS. Found in a Bottle", "Manuscript Found in a Bottle"),
        ("MS. FOUND IN A BOTTLE", "Manuscript FOUND IN A BOTTLE"),
        (
            "The MS. was lost, and the MSS. too.",
            "The manuscript was lost, and the manuscripts too.",
        ),
        ("See MS. 12.", "See manuscript twelve."),
        (
            "from the MS. Harley 2253",
            "from the manuscript Harley two thousand two hundred fifty-three",
        ),
        ("the Bannatyne MS., and others", "the Bannatyne manuscript, and others"),
        ("a Vatican Ms. of Mirchond", "a Vatican manuscript of Mirchond"),
        ("the Florentine Ms. (now lost)", "the Florentine manuscript (now lost)"),
        ("extant in Ms. at Paris", "extant in manuscript at Paris"),
        ("some Mss. declare so", "some manuscripts declare so"),
        ("the best MSS. The reading is", "the best manuscripts. The reading is"),
        # A woman's title.
        ("Ms. Jones and Ms. Smith came.", "Mizz Jones and Mizz Smith came."),
        ("Ms. de Beauvoir and Ms. van Dyke", "Mizz de Beauvoir and Mizz van Dyke"),
        ("the Ms. Smith I knew", "the Mizz Smith I knew"),
        ("Ms. magazine", "Mizz magazine"),
        ("Mr., Mrs., Ms., or Dr.", "Mister, Missus, Mizz, or Doctor"),
        ("ASKED MS. SMITH ABOUT IT", "ASKED MIZZ SMITH ABOUT IT"),
        ("MS. J. SMITH: I did not.", "MIZZ J. SMITH: I did not."),
        ("BY MR. ROE: MS. BROWN", "BY MISTER ROE: MIZZ BROWN"),
        # In capitals and not clear: the letters, never a title.
        ("She has MS. It is a disease.", "She has MS. It is a disease."),
        ("Her MS. She fell.", "Her MS. She fell."),
        ("Oxford, MS. The road", "Oxford, MS. The road"),
        ("an MS. degree", "an MS. degree"),
    ],
)
def test_manuscripts_and_the_title(written: str, spoken: str) -> None:
    assert say(written) == spoken
    assert prep_text(written) == spoken


def test_a_manuscript_keeps_the_end_of_its_sentence() -> None:
    assert split_sentences(prep_text("I have read your MS. It is good.")) == [
        "I have read your manuscript.",
        "It is good.",
    ]


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("c. 1850", "circa eighteen fifty"),
        ("(c. 800)", "(circa eight hundred)"),
        ("born c. 450 BC", "born circa four hundred fifty BC"),
        ("Homer, b. c. 750 B.C.", "Homer, b. circa seven hundred fifty bee see."),
        ("as Bede, c. 731, says", "as Bede, circa seven hundred thirty-one, says"),
        ("Leo III, c. 800, ruled", "Leo the third, circa eight hundred, ruled"),
        ("He died. c. 800 it fell", "He died. circa eight hundred it fell"),
        ("in group 12, c. 300 people", "in group twelve, circa three hundred people"),
        ("ca. 800", "circa eight hundred"),
        # Chapters, and "&c.".
        ("Froissart, i. c. 289.", "Froissart, i. c. two hundred eighty-nine."),
        (
            "the 19 & 20 Vict. c. 120, and 21 & 22 Vict. c. 77",
            "the nineteen and twenty Vict. c. one hundred twenty, and twenty-one and twenty-two "
            "Vict. c. seventy-seven",
        ),
        ("(l. ii. c. 117)", "(l. ii. c. one hundred seventeen)"),
        ("Geo. III. c. 120", "Geo. III. c. one hundred twenty"),
        ("lib. 3, c. 104", "lib. three, c. one hundred four"),
        ("(Gesta, c. 106, 107.)", "(Gesta, c. one hundred six, one hundred seven.)"),
        (
            "Parent. c. 131, p. 355",
            "Parent. c. one hundred thirty-one, page three hundred fifty-five",
        ),
        ("the past.\u201d--Petronius, c. 128.", None),
        (
            "Bequests, legacies, &c. 2744",
            "Bequests, legacies, et cetera two thousand seven hundred forty-four",
        ),
    ],
)
def test_circa_and_chapters(written: str, spoken: str | None) -> None:
    if spoken is None:
        assert "circa" not in say(written)
        return
    assert say(written) == spoken
    assert prep_text(written) == spoken


@pytest.mark.parametrize("joiner", ["\u2060", "\ufeff"])
def test_word_joiners_around_a_dash_hide_no_range(joiner: str) -> None:
    prep = TextPrep.for_language("en")
    for dash in "-\u2013":
        for around in (f"{joiner}{dash}{joiner}", f"{joiner}{dash}", f"{dash}{joiner}"):
            years = f"the war of 1914{around}1918 was long"
            assert prep.body(years) == "the war of nineteen fourteen to nineteen eighteen was long"
            assert prep.heading(f"Notes, 1914{around}1918").endswith(" to nineteen eighteen")
            assert prep.body(f"chapters 3{around}5") == "chapters three to five"
    # No two words are joined that were apart, and none is lost.
    written = f"the streets{joiner}\u2014though he{joiner} said {joiner}so.{joiner} Yes"
    assert prep.body(written) == "the streets\u2014though he said so. Yes"
    assert words_lost(written, prep.body(written)) == []


def test_only_the_two_word_joiners_go() -> None:
    kept = "emoji \U0001f468\u200d\U0001f469, and/\u200bor, a\u200c b"
    assert prep_text(kept) == kept
    hindi = TextPrep.for_language("hi")
    assert hindi.body("1914\u2060\u20131918") == "1914\u2060\u20131918"  # no English rules there


def test_a_paragraph_of_only_word_joiners_is_no_speech() -> None:
    book = Book("Joiners", (), "en", (Chapter("One", ("It began.", "\u2060\ufeff", "It ended.")),))
    chunks = [chunk for chapter in plan_chunks(book, 200) for chunk in chapter]
    assert [chunk.text for chunk in chunks if chunk.speakable] == ["One", "It began.", "It ended."]


@pytest.mark.parametrize(
    "text",
    [
        "She has MS. It is so. " * 8_000,
        "the MSS. The " * 12_000,
        "World War I began. " * 9_000,
        "July 1-3, 1863, " * 9_000,
        "l. ii. c. 117, " * 9_000,
    ],
    ids=["MS.", "MSS.", "World War I", "days", "chapters"],
)
def test_a_long_run_of_them_is_read_in_linear_time(text: str) -> None:
    started = time.perf_counter()
    say(text)
    assert time.perf_counter() - started < 10  # linear: about a second
