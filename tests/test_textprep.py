import re
import time
from itertools import pairwise

import pytest

from tomecast.book import Chapter
from tomecast.pronunciations import Pronunciation, Pronunciations
from tomecast.textprep import PassthroughRules, TextPrep, rules_for, words_lost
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
    ],
    ids=["commas", "hyphens", "ands", "scores", "sentences"],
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
        ("Phase I trial", "Phase one trial"),
        # Left alone.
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
        "km", "ave", "et", "al", "cf",
    }  # fmt: skip
    prepared_words = set("".join(c if c.isalpha() else " " for c in say(paragraph)).lower().split())
    for word in "".join(c if c.isalpha() else " " for c in paragraph).split():
        low = word.lower()
        roman = word.isupper() and len(word) <= 5 and set(word) <= set("IVXLCDM")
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
    assert prep.body("Book I was read.") == "Book one was read."  # a real numeral still is one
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
