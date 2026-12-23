"""Turn written text into speakable text, before it is chunked and voiced.

Voice models read what they are given. "Dr. Smith paid $5.50 on 4 July 1776" has to become
"Doctor Smith paid five dollars and fifty cents on the fourth of July, seventeen seventy-six"
first, or the voice stumbles. This is the "Text prep" box in docs/architecture.md, and it
runs in exactly one place: :func:`tomecast.convert.plan_chunks`, between the
:class:`~tomecast.book.Book` and chunking.

It is deterministic (the same text always gives the same result) and it never removes a word.
Rules only replace a written form with words that say the same thing, and :func:`words_lost`
double-checks every paragraph: if a paragraph would lose a word, it is prepared again a sentence
at a time, and only the sentences that would lose one are left as written.

First, apostrophe-like marks that eSpeak would read out by name (the hamza and ayin of
transliterated Arabic, the Russian soft sign...) become plain apostrophes where they touch a
letter (:func:`tomecast.marks.speakable`), whatever the language. The pronunciation lists'
left sides are compared the same way, so a fix for "Siobhan" covers a book's possessive
written with U+02BC, and their right sides are made speakable too. A mark standing on its
own is left as it is.

Before that, letters are written the way eSpeak reads them (:func:`tomecast.marks.normalised`):
in NFC, without zero-width characters inside a word, and with compatibility letters (fullwidth
and mathematical letters and digits, Roman numeral signs...) made plain. English text then has
the letters eSpeak's English reads out by code ("ṛ", "ễ", "ǎ", polytonic Greek) folded to
their base letters, after the pronunciation fixes, so a list can still say how "Kṛṣṇa" sounds
(:func:`tomecast.marks.folded`). It also loses the word joiners that Standard Ebooks put around
a dash, before the fixes and the rules, which would not see the range in "1914\u20131918" with
them (:func:`tomecast.marks.without_word_joiners`). Enclosed letters ("🅰", "🅿", "🄰") become
plain capitals there too, set apart from any word next to them, since eSpeak NG 1.52 can crash on
one joined to a word ("पार्किंग🅿"), and a joined word changes ("Park 🅿️here" -> "Park P here").

Last of all, a hyphen-minus that eSpeak doesn't join to the character before it (a sign, a
no-break space, a variation selector...) gets a space after it when a character of another
script follows in the same word (:func:`tomecast.marks.hyphens_spaced`): '"-नमस्ते' becomes
'"- नमस्ते'. eSpeak NG 1.52 crashes on the first, and reads both the same. English with
nothing but Latin letters and punctuation after the hyphen stays as written ("“U.S.-led”").

Language comes from the book (or ``--language``), however it writes it: "en-GB", "eng" and
"English" are all English (:func:`tomecast.language.normalize_language`). English has rules
(:mod:`tomecast.textprep_en`); a book in a language without rules is voiced as written, apart
from the pronunciation lists. A new language plugs in by adding an object with ``heading`` and
``body`` methods to :data:`RULES`.

In English, a sentence that clearly starts after another one keeps its capital letter when the
rules or a fix write a word there (:func:`_mark_sentence_starts`): "He left. 5 men came."
becomes "He left. Five men came.", so the chunker still ends the first sentence there.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache
from typing import Protocol

from tomecast.book import Chapter
from tomecast.chunking import ABBREVIATIONS
from tomecast.language import normalize_language
from tomecast.marks import (
    folded,
    hyphens_spaced,
    normalised,
    speakable,
    without_word_joiners,
)
from tomecast.pronunciations import Pronunciations
from tomecast.textprep_en import (
    A_LETTER,
    COMPARISON_SIGNS,
    CONSUMED_WORDS,
    NOT_SENTENCE_ENDS,
    NUMBERED_I_BEFORE,
    ROMAN_PATTERN,
    EnglishRules,
    names_world_war_i,
    ordinary_words,
    roman_value,
)


class TextRules(Protocol):
    """The rules for one language.

    ``consumed_words`` are the lowercase words the rules say as other words on purpose
    (abbreviations, the endings of "1st" and "1990s", units). One may go only right after a
    number ("5 ft", "1st") or as an abbreviation with its full stop ("Dr.", "e.g.", "et al."):
    see :func:`words_lost`. ``bare_abbreviations`` are the consumed words the rules also say in
    full without a full stop, away from a number ("Kalila vs Dimnah", "vol ii", "Sep 11"),
    so one of these may go wherever it stands.
    """

    language: str
    consumed_words: frozenset[str]
    bare_abbreviations: frozenset[str]

    def heading(self, text: str) -> str:
        """Prepare a chapter title."""
        ...

    def body(self, text: str) -> str:
        """Prepare running text."""
        ...


class PassthroughRules:
    """For languages without rules yet: the text is voiced as written."""

    language = "und"
    consumed_words: frozenset[str] = frozenset()
    bare_abbreviations: frozenset[str] = frozenset()

    def heading(self, text: str) -> str:
        return text

    def body(self, text: str) -> str:
        return text


# Language code (two letters, as tomecast.language.normalize_language gives it) to its rules.
RULES: dict[str, TextRules] = {"en": EnglishRules()}
_PASSTHROUGH = PassthroughRules()


def rules_for(language: str | None) -> TextRules:
    """The rules for a book's language, however the book writes it (``"en"``, ``"en-GB"``,
    ``"eng"``, ``"English"``: :func:`tomecast.language.normalize_language`). Books that don't
    say what language they are in (no language, or ``"und"``) are treated as English."""
    return RULES.get(normalize_language(language) or "en", _PASSTHROUGH)


_ROMAN_WORD = re.compile(ROMAN_PATTERN)
# The pronoun "I": a capital I on its own before a lowercase word ("I wrote", "the Book I
# wrote"). The numeral I is never there, apart from a list, "of" or a citation ("Part I and
# II", "Book I of the Iliad", "Book I chapter 3"), so an I that goes from here is a lost word,
# not a Roman numeral. Nor is it in "World War I began" (names_world_war_i).
_PRONOUN_I = re.compile(rf"(?<![^\W\d_])I(?=\s+(?!{NUMBERED_I_BEFORE})[a-z])")
# A letter joined by a hyphen to the word after it: "x-ray", "T-shirt", a respelling
# "i-vahn". It is part of that word, never a Roman numeral on its own, so one that goes is a
# lost word even though the letter alone could be a numeral ("i-vahn" read "one-vahn").
_JOINED_LETTER = re.compile(r"(?<![^\W\d_'\u2019])[^\W\d_](?=[-\u2010\u2011][^\W\d_])")
# A title that is one letter, as a dictionary's sections are: "C", "Q.".
_LETTER_TITLE = re.compile(r"\s*([^\W\d_])\.?\s*")
# A title that is only a number, as a hymnal's or a book of poems' sections are: "998", "12.".
_NUMBER_TITLE = re.compile(r"\s*(\d{1,15})\.?\s*")


def _words(text: str) -> list[str]:
    """The runs of letters in ``text`` ("½" and digits are not letters)."""
    return "".join(c if c.isalpha() else " " for c in text).split()


def _is_numeral(word: str) -> bool:
    """Whether ``word`` is a Roman numeral that a rule may say as a number: "XIV", or in
    lowercase up to two hundred ("iii", "xiv"; "mix" is a word)."""
    if word.isupper():
        return _ROMAN_WORD.fullmatch(word) is not None
    numeral = word.upper()
    return (
        word.islower()
        and _ROMAN_WORD.fullmatch(numeral) is not None
        and roman_value(numeral) <= 200
    )


def words_lost(
    before: str, after: str, consumed: Iterable[str] = (), bare: Iterable[str] = ()
) -> list[str]:
    """The words of ``before`` that are not in ``after``, other than the ones a rule turns
    into other words on purpose (``consumed``: "Dr", "p.m." and so on, and Roman numerals).

    A consumed word may go only where a rule reads it that way: right after a number ("5 ft",
    "1st", "1990s", "50 km/h") or as an abbreviation with its full stop ("Dr.", "e.g.", "et
    al."). Anywhere else it is counted like the pronoun below, so "He came in a hurry"
    losing its "in" or "a" is a lost word, even though "5 in." may become "five inches" and
    "a.m." "eh em". The ``bare`` ones (a subset of ``consumed``: "vs", "vol", "Sep") may go
    wherever they stand.

    The pronoun "I" is counted, not just looked for: "The War I fought in" losing its "I"
    is a lost word even if another "I" is left, and even though "I" is also a numeral. So is
    a letter joined by a hyphen to a word ("Book i-vahn", "Day x-ray"): it is never a numeral
    on its own, so it can't go even where a lone "i" or "x" may.

    An empty result means no word of the original went missing.
    """
    kept = Counter(word.lower() for word in _words(after))
    allowed = frozenset(consumed)
    anywhere = frozenset(bare)
    lost = []
    counted: dict[str, list[str]] = {}  # consumed words that may not go, by lowercase
    for start, word in _word_starts(before):
        low = word.lower()
        if _is_numeral(word):
            continue
        if low in allowed:
            if low not in anywhere and not _may_go(before, start, start + len(word), allowed):
                counted.setdefault(low, []).append(word)
            continue
        if low not in kept:
            lost.append(word)
    for low, words in counted.items():
        lost.extend(words[: max(0, len(words) - kept[low])])
    pronouns_gone = _pronouns(before) - _pronouns(after)
    lost.extend(["I"] * pronouns_gone)
    lost.extend((_joined_letters(before) - _joined_letters(after)).elements())
    return lost


def _pronouns(text: str) -> int:
    """How many times ``text`` has the pronoun "I" before a word."""
    return sum(not names_world_war_i(text, found.start()) for found in _PRONOUN_I.finditer(text))


# Runs of letters and of other word characters: "x²y" is the letters "x" and "y".
_WORD_RUN = re.compile(r"[^\W\d_]+")
# Right after a number, where the rules read a consumed word with it: "5 ft", "1st", "1990s",
# "1990's", "2/3rds", "⅘ths", "$5bn", "£3 10s." and the "h" of "50 km/h".
_AFTER_A_NUMBER = re.compile(
    r"[\d\u00bc-\u00be\u2150-\u215e\u2189]['\u2019]?[ \u00a0]?(?:[^\W\d_]+/)?$"
)
# Right after "sq", where the rules read a unit of length as "square ...": "100 sq ft", "per
# sq m". Only those units may go there ("p. 45 sq. a long way" keeps its "a"): the names of
# textprep_en._LENGTH_UNITS, which a test keeps in step.
_AFTER_SQ = re.compile(rf"(?<!{A_LETTER})sq\.?[ \u00a0]?$")
SQUARED_UNITS = frozenset({"cm", "mm", "km", "in", "ft", "yd", "yds", "m", "mi"})
# The rest of an abbreviation whose full stop comes a word later: the "al." of "et al.".
_WORD_AND_FULL_STOP = re.compile(r"\s+([^\W\d_]+)\.")


def _word_starts(text: str) -> Iterable[tuple[int, str]]:
    """The words of ``text`` as :func:`_words` finds them, each with where it starts."""
    for match in _WORD_RUN.finditer(text):
        run = match.group()
        if run.isalpha():
            yield match.start(), run
            continue
        # A run with a number in it that isn't a digit ("½", "²"): only its letters count.
        start = None
        for index, character in enumerate(run, match.start()):
            if character.isalpha():
                start = index if start is None else start
            elif start is not None:
                yield start, text[start:index]
                start = None
        if start is not None:
            yield start, text[start : match.end()]


def _may_go(text: str, start: int, end: int, consumed: frozenset[str]) -> bool:
    """Whether the consumed word at ``text[start:end]`` stands where a rule may say it as
    other words: with its full stop, or right after a number."""
    if text[end : end + 1] == ".":
        return True
    if _AFTER_A_NUMBER.search(text, max(0, start - 12), start) is not None:
        return True
    word = text[start:end].lower()
    if word in SQUARED_UNITS and _AFTER_SQ.search(text, max(0, start - 4), start) is not None:
        # A unit after "sq". "sq." is also "sequens" ("p. 120 sq. in the"), so the word "in"
        # may go there only before punctuation or the end, as the rule reads it.
        following = text[end : end + 1]
        return word != "in" or not (following.isspace() or following.isalnum())
    later = _WORD_AND_FULL_STOP.match(text, end)
    return later is not None and later.group(1).lower() in consumed


def _joined_letters(text: str) -> Counter[str]:
    """The letters joined by a hyphen to a word in ``text``. Only real letters count: the
    pattern also matches a number in a circle, and "①-③" is a range ("one to three"). The I of
    "World War I-era" is a number."""
    return Counter(
        found.group().lower()
        for found in _JOINED_LETTER.finditer(text)
        if found.group().isalpha() and not names_world_war_i(text, found.start())
    )


def titled_by_letter(chapters: Iterable[Chapter]) -> bool:
    """True if a book's sections are titled by letter, as a dictionary's are ("A", "B", "C").

    In such a book a one-letter title is that letter, even a Roman numeral's ("C", "I", "X"
    in The Devil's Dictionary), so it is voiced as written; elsewhere a title "I" or "V" is a
    chapter number. It takes two titles that are letters and no numeral, like "A" and "B",
    and no title that is a longer numeral ("II", "XIV."), which would say the sections are
    numbered after all.
    """
    letters = set()
    for chapter in chapters:
        found = _LETTER_TITLE.fullmatch(chapter.title)
        if found is not None:
            letters.add(found.group(1).upper())
        elif _ROMAN_WORD.fullmatch(chapter.title.strip().rstrip(".")):
            return False
    return len(letters - set("IVXLCDM")) >= 2


def titled_by_number(chapters: Iterable[Chapter]) -> bool:
    """True if a book's sections are titled by counting numbers, as a hymnal's or Dickinson's
    poems' are ("998", "999", "1000", "1001").

    In such a book a title "1001" is that number; elsewhere a title that is only a number from
    1000 to 2099 is a year, as in a diary or a history ("1914", "1915"). It takes two titles
    that are only a number and can't be a year: below 1000 or above 2099.
    """
    counted = 0
    for chapter in chapters:
        found = _NUMBER_TITLE.fullmatch(chapter.title)
        if found is not None and not 1000 <= int(found.group(1)) <= 2099:
            counted += 1
            if counted == 2:
                return True
    return False


@dataclass(frozen=True, slots=True)
class TextPrep:
    """Prepares the text of a book for the voice: letters and marks the voice would read out
    by name or code made speakable, then the pronunciation fixes, then (for English) the
    letters eSpeak's English reads out by code folded to their base letters, then the
    language's rules. Build one with :meth:`for_language`."""

    rules: TextRules
    pronunciations: Pronunciations = field(default_factory=Pronunciations)

    @classmethod
    def for_language(
        cls, language: str | None, pronunciations: Pronunciations | None = None
    ) -> TextPrep:
        return cls(rules_for(language), pronunciations or Pronunciations())

    def heading(self, text: str) -> str:
        """Prepare a chapter title."""
        return self._prepare(text, self.rules.heading)

    def body(self, text: str) -> str:
        """Prepare one paragraph."""
        return self._prepare(text, self.rules.body, by_sentence=True)

    def chapter(
        self, chapter: Chapter, *, by_letter: bool = False, by_number: bool = False
    ) -> tuple[str, ...]:
        """The paragraphs to voice for ``chapter``, title first: what
        :meth:`Chapter.spoken_paragraphs` is, after text prep.

        ``by_letter`` says the book's sections are titled by letter (:func:`titled_by_letter`),
        so a one-letter title is that letter, not a chapter number. ``by_number`` says they are
        titled by counting numbers (:func:`titled_by_number`), so a title "1001" is that
        number, not a year."""
        prepared = [self.body(paragraph) for paragraph in chapter.paragraphs]
        if chapter.title:
            letter = by_letter and _LETTER_TITLE.fullmatch(chapter.title) is not None
            number = by_number and _NUMBER_TITLE.fullmatch(chapter.title) is not None
            if letter:  # the letter itself, never a numbered section ("I.", "X.")
                title = self._prepare(chapter.title, _as_written)
            elif number:
                title = self.body(chapter.title)
            else:
                title = self.heading(chapter.title)
            prepared.insert(0, title)
        return tuple(prepared)

    def _prepare(self, text: str, rule: _Rule, *, by_sentence: bool = False) -> str:
        # The letters and marks first, so the fixes see them as the lists' left sides are.
        written = speakable(normalised(text))
        if self.rules.language == "en":
            written = without_word_joiners(written)  # "1914\u2060\u2013\u20601918" is a range
        # Where a sentence clearly starts, judged on the text as written, before a fix or a rule
        # turns "Govt." into "Government." or "5" into "five" (see _mark_sentence_starts).
        marked = self.rules.language == "en" and _SENTENCE_START not in written
        if marked:
            written = _mark_sentence_starts(written)
        prepared = self._prepare_marked(text, written, rule, by_sentence=by_sentence)
        if marked:
            prepared = _capitalise_sentence_starts(prepared)
        # Last, on the text that goes to the voice: a hyphen eSpeak would crash on gets a space.
        return hyphens_spaced(prepared)

    def _prepare_marked(
        self, text: str, written: str, rule: _Rule, *, by_sentence: bool = False
    ) -> str:
        """:meth:`_prepare` between marking the sentence starts of ``written`` (``text`` with
        its letters and marks made speakable) and capitalising them."""
        # Taken from the text as written, before any step: a paragraph that says something
        # (even just a hamza sign, in a transliteration table) must not become a scene break.
        has_content = _has_content(text)
        fixed = self.pronunciations.apply(written)
        if self.rules.language == "en":
            fixed = folded(fixed)  # after the fixes, which may say how "Kṛṣṇa" sounds
        prepared = rule(fixed)
        if prepared == fixed:
            return fixed
        if not self._keeps_every_word(fixed, prepared):
            if not by_sentence:
                return fixed  # a rule went wrong: speak it as written rather than lose a word
            # A rule went wrong somewhere in the paragraph. Prepare it again a sentence at a
            # time and speak only the sentences where it goes wrong as written, so one odd
            # sentence doesn't leave the whole paragraph unprepared.
            pieces = []
            for sentence, gap in _sentences(fixed, self.rules.consumed_words):
                # One letter cut off here is an initial ("J. V. Smith" is cut after "J." and
                # "V."), not a section numbered "V.", so it is read as written.
                done = sentence if _LETTER_TITLE.fullmatch(sentence) else rule(sentence)
                pieces.append(done if self._keeps_every_word(sentence, done) else sentence)
                pieces.append(gap)
            prepared = "".join(pieces)
        if has_content and not _has_content(prepared):
            return fixed
        return prepared

    def _keeps_every_word(self, before: str, after: str) -> bool:
        """True if ``after`` has every word of ``before`` (or a known expansion of it), and
        still has something to say if ``before`` did."""
        if words_lost(before, after, self.rules.consumed_words, self.rules.bare_abbreviations):
            return False
        return _has_content(after) or not _has_content(before)


# The end of a sentence: a full stop, question or exclamation mark, any closing quotes or
# brackets after it, then a space.
_SENTENCE_END = re.compile(r"(?P<mark>[.!?])[\"')\]\u201d\u2019\u00bb]*(?P<gap>\s+)")
_LAST_WORD = re.compile(r"[^\W\d_]+$")


def _sentences(text: str, abbreviations: Iterable[str] = ()) -> list[tuple[str, str]]:
    """``text`` cut into sentences, each with the space after it, so that they join back into
    ``text`` exactly. Not after one of the rules' ``abbreviations`` ("Dr. Smith", "3 p.m.
    Then"), which they read by the words around them, or before a small letter ("etc. and")."""
    abbreviations = frozenset(abbreviations)
    pieces = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        if text[match.end() : match.end() + 1].islower():
            continue
        if match["mark"] == ".":
            word = _LAST_WORD.search(text, max(start, match.start() - 30), match.start())
            if word and word.group().lower() in abbreviations:
                continue
        pieces.append((text[start : match.start("gap")], match["gap"]))
        start = match.end()
    pieces.append((text[start:], ""))
    return pieces


def _has_content(text: str) -> bool:
    """True if ``text`` has something to say (a letter or a digit), so it isn't a pause."""
    return any(character.isalnum() for character in text)


# --- Sentence starts ------------------------------------------------------------------------
#
# The chunker only ends a sentence before a word that doesn't start in lowercase, and the rules
# write numbers and signs as lowercase words. So "He left. 5 men came." would become "He left.
# five men came.", one sentence (#85). Before the fixes and the rules run, the space after each
# clear sentence end is swapped for _SENTENCE_START; after them, a lowercase letter right after
# it (past opening quotes and signs) is made a capital, and it is a space again.
#
# Only a clear end counts, judged on the text as written: "!" or "?" right after a word, with
# no closing quote after it ('"Stop!" 5 men cried.' and the factorials in "2! 3! 4!" are one
# sentence), or a full stop after an ordinary English word in lowercase. Lowercase
# abbreviations are an open class ("[4th cent. B.C.]", "cf. Alcaeus frag. 18", "lib. 33",
# "pop. 5,000"), so an ordinary word is one on the common-word list
# (tomecast.names.common_words) and not a known abbreviation. A word the list doesn't
# know, a capitalised word ("Rom. 8:28", "Govt. 5"), a number, an initial, a dotted form
# ("U.S.", "p.m.") or an ellipsis is never a clear end: there the number stays lowercase and
# the sentence whole, as it always was. So a capital is only added where the chunker would
# split the text as written too.

# Swapped in for the space after a clear sentence end while the fixes and the rules run. It is
# whitespace to them (str.isspace, and "\s" in a pattern), so they read the text as they would
# with the space, but no line break (str.splitlines). A paragraph that has one of its own isn't
# marked.
_SENTENCE_START = "\x1f"
_OPENERS = "\"'([\u201c\u2018\u00ab"  # opening quotes and brackets
_CLOSERS = "\"')]\u201d\u2019\u00bb"  # closing quotes and brackets
# A sentence end and the spaces after it. A run of marks is matched from its first mark.
_SENTENCE_GAP = re.compile(
    rf"(?<![.!?\u2026])(?P<marks>[.!?\u2026]+)(?P<closers>[{re.escape(_CLOSERS)}]*) +"
)
# What may come between a sentence end and the number or word it starts with: opening quotes
# and brackets, and signs the rules say as words ("-5", "$5", "~5", "#5", "'70s").
_LEADING = _OPENERS + "-\u2212+~\u00b1\u2248$\u00a3\u20ac\u00a5#\u00a7\u2019"
# A comparison sign before a number, and a root sign the rules say as words: each starts a
# sentence as a number does. Not a root sign before a letter ("\u221ax"), which stays as written.
_SIGN_THEN_ITS_NUMBER = re.compile(
    rf"(?P<comparison>(?:[<>]=?|=<|[{COMPARISON_SIGNS}]) ?"
    r"[-+\u2212~\u00b1\u2248$\u00a3\u20ac\u00a5]*\.?(?=[\d\u00bc-\u00be\u2150-\u215e]))"
    r"|(?P<root>[\u221a\u221b] ?[(\[{]|\u221c ?[(\[{]?)"
)
# A letter's factorial, which a comparison after it goes on from: "n! > 2^n" is one sentence.
_FACTORIAL = re.compile(r"(?<![^\W\d_])[^\W\d_]!$")
_MARKED = re.compile(rf"{_SENTENCE_START}( *[^\w\s]*)([a-z]?)")
# Three or more lowercase letters with a vowel ("y" counts after the first letter): "left",
# "fly". Not "vv", "lbs" or "hrs".
_ORDINARY_WORD = re.compile(r"(?=[a-z]{3})(?:[a-z]*[aeiou][a-z]*|[a-z]+y[a-z]*)")
_LOWERCASE_NUMERAL = re.compile(ROMAN_PATTERN.lower())  # "iii.", "xiv."


@cache
def _ordinary_words() -> frozenset[str]:
    """The lowercase words a full stop clearly ends a sentence after: the common-word list,
    without the abbreviations on it."""
    return ordinary_words() - ABBREVIATIONS - CONSUMED_WORDS - NOT_SENTENCE_ENDS


def _clearly_ends_sentence(text: str, match: re.Match[str]) -> bool:
    """True if the marks of ``match`` (from :data:`_SENTENCE_GAP`) end a sentence for sure."""
    marks = match["marks"]
    if set(marks) <= {"!", "?"}:
        # After a word, with no closing quote: '"Stop!" 5 men cried.' is one sentence, and so
        # is "The values are 2! 3! 4! in turn.", where "!" is a factorial. A quote may close
        # before the mark: 'or his "Stand, I say"? 284 What cares he'.
        before = text[max(0, match.start() - 40) : match.start()].rstrip(_CLOSERS)
        return not match["closers"] and before[-1:].isalpha()
    if marks != ".":
        return False  # an ellipsis or a dot leader often doesn't end the sentence
    before = text[max(0, match.start() - 40) : match.start()]
    if not before or before[-1].isspace():
        return False  # a full stop set apart from the word, as in a table: "precipitated . 24"
    words = before.split()
    word = words[-1].strip(_OPENERS + _CLOSERS)
    if len(words) > 1 and words[-2].rstrip(_CLOSERS).endswith("."):
        # A word in a run of abbreviations, as in a citation ("tom. ii. part. 79", "Euc. post.
        # 12"), where it is one too. "a twentieth part. 170" still ends its sentence.
        return False
    return (
        _ORDINARY_WORD.fullmatch(word) is not None
        and word in _ordinary_words()
        and _LOWERCASE_NUMERAL.fullmatch(word) is None
    )


def _mark_sentence_starts(text: str) -> str:
    """``text`` with :data:`_SENTENCE_START` for the space after each clear sentence end before
    a sentence that doesn't start in lowercase. The paragraph's own start needs no mark: it
    starts a sentence whatever its case."""
    pieces: list[str] = []
    cursor = 0
    for match in _SENTENCE_GAP.finditer(text):
        index = match.end()
        while index < len(text) and text[index] in _LEADING:
            index += 1
        sign = _SIGN_THEN_ITS_NUMBER.match(text, index)
        if sign is not None:
            index = sign.end()  # ">90% of them left", "\u221a(x) is odd"
            before = text[max(0, match.start() - 2) : match.end("marks")]
            if sign["comparison"] and _FACTORIAL.search(before) is not None:
                continue
        first = text[index : index + 1]
        if not first.isalnum() or (first.islower() and (sign is None or not sign["root"])):
            continue
        if not _clearly_ends_sentence(text, match):
            continue
        space = match.start() + len(match["marks"]) + len(match["closers"])
        pieces += [text[cursor:space], _SENTENCE_START]
        cursor = space + 1
    pieces.append(text[cursor:])
    return "".join(pieces)


def _capitalise_sentence_starts(text: str) -> str:
    """``text`` with a lowercase letter right after each :data:`_SENTENCE_START` (past any
    opening quotes and signs) made a capital, and each mark a space again. Only ``a``-``z``
    change, in the word the rules or a fix wrote where the number or sign was ("five", "minus",
    "number", "the", "dell-uh"). That word may sit inside the book's own brackets: "He left.
    [12] and" gives "He left. [Twelve] and"."""
    return _MARKED.sub(lambda match: " " + match[1] + match[2].upper(), text)


class _Rule(Protocol):
    def __call__(self, text: str, /) -> str: ...


def _as_written(text: str) -> str:
    return text
