import re
import time
from itertools import pairwise

import pytest

from tomecast.book import Chapter
from tomecast.chunking import split_sentences
from tomecast.pronunciations import Pronunciation, Pronunciations
from tomecast.textprep import PassthroughRules, TextPrep, rules_for, titled_by_letter, words_lost
from tomecast.textprep_en import (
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
        ("It weighs 5kg.", "It weighs five kg."),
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
        ("7/16 in. thick", "seven sixteenths in. thick"),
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
            "Add one and a half oz. of salt and boil for four and a half hours.",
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
        ("A 200-1000 mm lens.", "A two hundred to one thousand mm lens."),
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
        ("4½d.", "four and a half d."),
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
        ("2024-13-05", "two thousand twenty-four-thirteen-zero five"),
        ("It was May 32 then", "It was May thirty-two then"),
        ("I may 5 times", "I may five times"),
    ],
)
def test_dates(written: str, spoken: str) -> None:
    assert say(written) == spoken


def _no_word_doubled_or_lost(written: str, prepared: str) -> None:
    words = prepared.lower().split()
    assert [w for w, after in pairwise(words) if w == after] == []
    assert words_lost(written, prepared, english.consumed_words) == []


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
        ("Sept. 30th\u20131st Oct.", "September thirtieth\u2013the first of October"),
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
        ("The War I fought in and Part I The Beginning; " * 2_000),
        ("See vol. iii. p. 45, Book ii. chap. iv. " * 2_000),
        "Groups: " + " ".join("123" for _ in range(10_000)),
        "Sizes: " + ", ".join(f"{n % 12 + 1}/{n % 50 + 13}" for n in range(10_000)),
        "Ranges: " + " and ".join(f"{n % 900 + 100}-3456" for n in range(10_000)),
        "Primes: " + ",".join(str(n % 30 + 1) for n in range(10_000)) + "\u2032",
        "Lakhs: " + ",".join("11" for _ in range(10_000)) + ",111",
        "Spaced: " + " ".join(f"{n % 90 + 10} 000-{n % 900 + 100} 000" for n in range(10_000)),
        "Notes: " + " ".join(f"June {n % 89 + 10} {n % 89 + 10}1 -" for n in range(10_000)),
    ],
    ids=[
        "commas",
        "hyphens",
        "ands",
        "scores",
        "sentences",
        "pronoun I",
        "lowercase",
        "groups",
        "fractions",
        "ranges",
        "primes",
        "lakhs",
        "spaced ranges",
        "footnote marks",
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
        ("at 10 a.m.", "at ten ay em."),
        ("at 3pm", "at three pee em"),
        ("at 11:05 AM.", "at eleven oh five ay em."),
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
    ],
)
def test_money_and_percent(written: str, spoken: str) -> None:
    assert say(written) == spoken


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
    ],
)
def test_saints_and_streets(written: str, spoken: str) -> None:
    assert say(written) == spoken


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
        ("in 476 A.D. Then", "in four hundred seventy-six ay dee. Then"),
        ("in 476 A.D. 500 followed", "in four hundred seventy-six ay dee five hundred followed"),
        ("in 44 B.C.", "in forty-four bee see."),
        ("No. ", "No. "),
        ("Tom & Jerry", "Tom and Jerry"),
        ("§ 5", "section five"),
    ],
)
def test_latin_and_references(written: str, spoken: str) -> None:
    assert say(written) == spoken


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
        ("IV. A.D. 476-565", "four. ay dee four hundred seventy-six to five hundred sixty-five"),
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


def test_a_heading_year_has_no_context_so_it_is_a_number() -> None:
    assert english.heading("1865") == "one thousand eight hundred sixty-five"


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
]


@pytest.mark.parametrize("paragraph", SAMPLE_PARAGRAPHS)
def test_prep_never_drops_a_word(paragraph: str) -> None:
    prepared = TextPrep.for_language("en").body(paragraph)
    assert words_lost(paragraph, prepared, english.consumed_words) == []
    if any(c.isalnum() for c in paragraph):
        assert any(c.isalnum() for c in prepared)


@pytest.mark.parametrize("paragraph", SAMPLE_PARAGRAPHS)
def test_every_input_word_is_in_the_output_or_has_a_known_expansion(paragraph: str) -> None:
    """Spelled out: each word of the input is kept, or is one the rules expand on purpose."""
    expansions = {
        "dr", "mr", "mrs", "ms", "st", "jr", "sr", "e", "g", "i", "etc", "vs", "approx", "fig",
        "p", "pp", "no", "nos", "ch", "a", "m", "d", "b", "c", "th", "nd", "rd", "s", "x",
        "km", "ave", "et", "al", "cf", "vol", "chap", "rds", "ths",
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

        def heading(self, text: str) -> str:
            return ""

        def body(self, text: str) -> str:
            return ""

    assert TextPrep(Empties()).body("1999") == "1999"


def test_words_lost_names_the_missing_words() -> None:
    assert words_lost("the quick brown fox", "the fox") == ["quick", "brown"]
    assert words_lost("Dr. Who", "Doctor Who", {"dr"}) == []
    assert words_lost("Henry VIII", "Henry the eighth") == []
    assert words_lost("5½ cats", "five and a half cats") == []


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
     ("fr", False), ("zh-CN", False), ("de", False)],
)  # fmt: skip
def test_rules_come_from_the_books_language(language: str | None, is_english: bool) -> None:
    assert (rules_for(language) is rules_for("en")) is is_english


def test_languages_without_rules_are_voiced_as_written() -> None:
    assert isinstance(rules_for("fr"), PassthroughRules)
    prep = TextPrep.for_language("fr", Pronunciations((Pronunciation("Paris", "pah-ree"),)))
    assert prep.body("Le Dr. Paris a 5 chats.") == "Le Dr. Pah-ree a 5 chats."
    assert prep.heading("Chapitre XII") == "Chapitre XII"
