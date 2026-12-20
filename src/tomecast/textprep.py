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
(:func:`tomecast.marks.folded`).

Language comes from the book (or ``--language``), however it writes it: "en-GB", "eng" and
"English" are all English (:func:`tomecast.language.normalize_language`). English has rules
(:mod:`tomecast.textprep_en`); a book in a language without rules is voiced as written, apart
from the pronunciation lists. A new language plugs in by adding an object with ``heading`` and
``body`` methods to :data:`RULES`.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol

from tomecast.book import Chapter
from tomecast.language import normalize_language
from tomecast.marks import folded, normalised, speakable
from tomecast.pronunciations import Pronunciations
from tomecast.textprep_en import NUMBERED_I_BEFORE, ROMAN_PATTERN, EnglishRules, roman_value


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
# not a Roman numeral.
_PRONOUN_I = re.compile(rf"(?<![^\W\d_])I(?=\s+(?!{NUMBERED_I_BEFORE})[a-z])")
# A letter joined by a hyphen to the word after it: "x-ray", "T-shirt", a respelling
# "i-vahn". It is part of that word, never a Roman numeral on its own, so one that goes is a
# lost word even though the letter alone could be a numeral ("i-vahn" read "one-vahn").
_JOINED_LETTER = re.compile(r"(?<![^\W\d_'\u2019])[^\W\d_](?=[-\u2010\u2011][^\W\d_])")
# A title that is one letter, as a dictionary's sections are: "C", "Q.".
_LETTER_TITLE = re.compile(r"\s*([^\W\d_])\.?\s*")
# A title that is only a number, as a hymnal's or a book of poems' sections are: "998", "12.".
_NUMBER_TITLE = re.compile(r"\s*(\d+)\.?\s*")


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
    pronouns_gone = len(_PRONOUN_I.findall(before)) - len(_PRONOUN_I.findall(after))
    lost.extend(["I"] * pronouns_gone)
    lost.extend((_joined_letters(before) - _joined_letters(after)).elements())
    return lost


# Runs of letters and of other word characters: "x²y" is the letters "x" and "y".
_WORD_RUN = re.compile(r"[^\W\d_]+")
# Right after a number, where the rules read a consumed word with it: "5 ft", "1st", "1990s",
# "1990's", "2/3rds", "⅘ths", "$5bn", "£3 10s." and the "h" of "50 km/h".
_AFTER_A_NUMBER = re.compile(
    r"[\d\u00bc-\u00be\u2150-\u215e\u2189]['\u2019]?[ \u00a0]?(?:[^\W\d_]+/)?$"
)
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
    later = _WORD_AND_FULL_STOP.match(text, end)
    return later is not None and later.group(1).lower() in consumed


def _joined_letters(text: str) -> Counter[str]:
    """The letters joined by a hyphen to a word in ``text``. Only real letters count: the
    pattern also matches a number in a circle, and "①-③" is a range ("one to three")."""
    return Counter(letter.lower() for letter in _JOINED_LETTER.findall(text) if letter.isalpha())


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
            title = self.body(chapter.title) if letter or number else self.heading(chapter.title)
            prepared.insert(0, title)
        return tuple(prepared)

    def _prepare(self, text: str, rule: _Rule, *, by_sentence: bool = False) -> str:
        # Taken from the text as written, before any step: a paragraph that says something
        # (even just a hamza sign, in a transliteration table) must not become a scene break.
        has_content = _has_content(text)
        # The letters and marks first, so the fixes see them as the lists' left sides are.
        fixed = self.pronunciations.apply(speakable(normalised(text)))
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
                done = rule(sentence)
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


class _Rule(Protocol):
    def __call__(self, text: str, /) -> str: ...
