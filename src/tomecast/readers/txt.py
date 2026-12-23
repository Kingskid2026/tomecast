"""Read plain-text books (``.txt``) into a :class:`~tomecast.book.Book`.

Plain text has no structure, so this reader finds it:

- **Encoding:** a byte-order mark wins, then UTF-16 spotted by its NUL bytes, then UTF-8 (with
  any stray bytes in mostly-UTF-8 text read as Windows-1252), then Windows-1252 (see
  :mod:`tomecast.readers._decoding`). A file full of control characters is binary, not text,
  and is refused, and so is text in another old encoding, such as GBK. Characters that are
  never read, like NUL, are removed. Text saved from a terminal loses its formatting: colour
  codes go whole, and a letter overstruck with a backspace (underlined or bold) is read once.
- **Project Gutenberg:** the license text outside the ``*** START`` and ``*** END`` markers is
  dropped, the ``Title:`` and ``Author:`` lines of the header name the book, and its
  ``Language:`` line ("French") gives the book's language ("fr"). Older texts are covered too:
  a header that ends ``*END*THE SMALL PRINT!``, and a book that ends at "End of the Project
  Gutenberg Etext of …".
- **Chapters:** a line that is only "Chapter 12", "CHAPTER TWELVE", "Chapter XII. Title",
  "CHAPTER I THE TITLE", "Chapter One Hundred and Five", "Part One", "Stave One", "Letter IV"
  and so on starts a chapter if it stands apart from the text around it: it has a blank line
  before it, or it's short and has a blank line after it. A line inside a paragraph is never a
  heading, however it starts, and nor is a long one that starts a paragraph of sentences.
  "IV. A TITLE" (a capital roman numeral, a full stop and a capitalised title) counts when at
  least two such lines stand between blank lines. Bare capital roman numerals ("XII") on a
  line of their own count too, when at least two of them appear and no other chapter lines do.
- **No blank lines:** a file with none, or next to none, gets one where each paragraph starts,
  if its lines are whole paragraphs or an indent starts each one
  (:func:`_with_paragraph_breaks`). A wrapped file that shows neither is one paragraph.
- **Contents:** a table of contents is a run of headings close together (only blank lines
  between them, or what an entry holds: the rest of a long title, a synopsis, the titles of a
  part's chapters, but no paragraph of sentences) in which some kind of heading comes more than
  once, so "BOOK FIRST" over "CHAPTER I" isn't one. Its entries must be found again: the run
  ends by going through its first entries again (the real "CHAPTER I.", or "BOOK FIRST" and
  "CHAPTER I", straight after the list), or each entry names a heading after the run. A heading
  with only blank lines before the next one of its kind (its chapter would be empty), on the
  line right after one of its kind, or last of three or more of one kind with only blank lines
  between them, is listed too. A list starts no chapters: it's kept as one paragraph, in a
  chapter of its own titled by its "Contents" line (if it has one), so cleanup can flag it.
  Under a "Contents" line, a list whose entries don't read as headings (over 100 characters,
  or "IV  A TITLE") counts only if all of it comes again (:func:`_with_repeated_lists`).
- **Titles a contents list names:** in a file with no chapter lines, a "Contents" line over a
  list of titles without numbers ("THE GOLDEN BIRD", "HANS IN LUCK") makes each title that
  comes again later, in order, on a line of its own, a chapter, and the list contents. A title
  cleanup could skip a story by ("The Law of Copyright") starts none. A short line standing
  alone over the text between the list and the first title ("Dramatis Personæ" over Hamlet's
  cast) titles that text's section, unless cleanup could skip the section by it. These
  sections are guesses, so none may get text skipped: one that cleanup would skip, other
  than the title page, the list, an "INDEX" of nothing but entries, or a line that repeats
  the book's title, joins its neighbour. So does a "DEDICATION", which may run on into a
  poem whose heading wasn't found.
- **Paragraphs:** blank lines separate paragraphs, and lines wrapped inside a paragraph are
  joined. A word hyphenated at a line end ("pen-" + "nies") is rejoined only if the book spells
  it whole somewhere else, since most hyphens left at line ends are real ("sea-" + "nymphs").
  The ">" marks that start each line of a quoted block go first (:func:`_without_quote_marks`).
  An "[Illustration:" whose caption runs over blank lines is one paragraph, so cleanup leaves
  the whole caption out. A file with no chapter lines, and no titles a contents list names, is
  one chapter, titled by the book's title.
- **Markup:** Project Gutenberg's italics ("_The Times._") and raised letters ("M^{r.}") are
  read as plain text ("The Times.", "Mr.").
"""

from __future__ import annotations

import bisect
import difflib
import itertools
import re
import sys
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

from tomecast.book import Book, Chapter
from tomecast.chunking import normalize_whitespace
from tomecast.cleanup import (
    CAPTION_MAX_WORDS,
    CleanupOptions,
    is_matter_name,
    is_numbered_chapter,
    matter_by_chapter,
    reads_as_index,
    skippable_by_title,
)
from tomecast.readers._decoding import (
    UnknownEncodingError,
    decode_text,
    readable_text,
    windows_1252,
)
from tomecast.readers._markup import (
    GUTENBERG_END,
    GUTENBERG_START,
    Block,
    ChapterStart,
    Event,
    assemble_chapters,
    read_limited,
)
from tomecast.readers.errors import InvalidEbookError

_SNIFF_CHARACTERS = 8192
_MAX_CONTROL_RATIO = 0.05  # more control characters than this and the file is binary
# Control characters that only binary files hold: all but the tab, line breaks and form feed,
# escape (terminal colours) and backspace (overstruck letters), which turn up in text files.
_BINARY_CONTROLS = re.compile(r"[\x00-\x07\x0e-\x1a\x1c-\x1f]")
# A terminal's escape sequences: a control sequence ("\x1b[31m" turns text red) or a character
# set switch ("\x1b(B"). They're removed whole, not just their escape character.
_TERMINAL_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|[()*+][0-~])")
# A character overstruck with others, as man pages print: "_\bd" underlines a d, "d\bd" makes
# it bold, and "_\bd\bd" does both. The letter is kept, once.
_OVERSTRUCK = re.compile(r"[^\x08\n](?:\x08[^\x08\n])+")
_MAX_CHAPTER_LINE = 100
# A heading with text right next to it (no blank line between) must be this short, because a
# long line there is more likely part of a paragraph. "IV. A TITLE" lines must be this short too.
_SHORT_LINE = 60
# The most lines the rest of a long title may take up under its heading (Pickwick's take five).
_MAX_TITLE_LINES = 6
# How many short lines ("ETYMOLOGY.") may stand between a "Contents" line and its list.
_MAX_CONTENTS_LEAD = 5
# The most text a contents entry holds under its heading: the rest of a title too long for one
# line, a synopsis ("Civilizing Huck.--Miss Watson.--Tom Sawyer Waits."), or the titles of a
# part's chapters. The longest seen in Gutenberg's books, Origin of Species' synopses, are up
# to 841 characters and 13 lines (The War of the Worlds lists 17 chapters under a part).
_MAX_ENTRY_LINES = 20
_MAX_ENTRY_CHARACTERS = 1000
# How many headings _story_start compares before it gives up (a real list needs a few hundred).
_MAX_STORY_TRIES = 100_000

# Spaces other than a plain one or a tab, which the patterns below don't match.
_ODD_SPACES = dict.fromkeys(map(ord, "\xa0\u202f\u205f\u3000"), " ") | dict.fromkeys(
    range(0x2000, 0x200B), " "
)

# A file counts as having no blank lines when it has at most one break of them for every this
# many lines of text (see _with_paragraph_breaks).
_LINES_FOR_EACH_BREAK = 20
# In a file of one paragraph per line, at least this share of the lines end a sentence, and at
# most this share start in lowercase. In a wrapped one about 1 in 4 ends one, and half or more
# start so.
_PARAGRAPH_LINES_ENDING = 0.7
_PARAGRAPH_LINES_LOWERCASE = 0.02
# With the title page and the contents list, which may hold more lines like titles than text.
_LINES_ENDING = 0.5
_LINES_LOWERCASE = 0.05
# No file is wrapped to lines this long. When they hold half of a file's text, its short lines
# may be verse, and more of them start in lowercase (the Mouse's tail in Alice).
_LONGER_THAN_WRAPPED = 150
_LONG_LINES_LOWERCASE = 0.1
# In a file whose paragraphs are only set off by an indent, at least this share of the lines
# before an indented one end a sentence, and at least this share of the others start in lowercase.
_INDENTED_AFTER_AN_END = 0.9
_WRAPPED_LINES_LOWERCASE = 0.3
_ENDS_A_SENTENCE = re.compile(
    r"(?:[.!?:\u2026\u2014\u3002\uff01\uff1f]|--)[\"'*_)\]\u201d\u2019\u00bb\u300d\u300f\s]*$"
)

# Line ends joined to the next line without a space, as cleanup.join_lines joins them.
_HYPHENS = ("-", "\u2010")
_SOFT_HYPHEN = "\u00ad"
_DASHES = ("\u2014", "\u2013", "/")
_WORD = re.compile(r"[^\W\d_]+")
_LAST_WORD = re.compile(r"[^\W\d_]+$")
_FIRST_WORD = re.compile(r"[^\W\d_]+")
_LETTER = re.compile(r"[^\W\d_]")

# Project Gutenberg's plain-text markup. An underscore at a word's edge is italics ("_The
# Times._"), and eSpeak reads "._" as "dot"; so is one between a number and letters when the
# next underscore ends the italics ("the 1_st_", read "one saint", "6_th October_ 1891"). One
# between letters ("snake_case") or between a number and letters with no italics' end after
# them ("h2_chapters"), alone, or in a run ("Mr. ____", a blank) is text. "M^{r.}" is a
# raised "r." ("Mr."), as are "y^{e}" ("ye") and "1^{st}"; "10^{6}", "a^{n}", "A^{n}",
# "2^{n}" and "x2^{n}" are powers, and stay as they are.
_ITALIC_MARK = re.compile(
    r"(?<!\w)_(?=[^\s_])|(?<=[^\s_])_(?!\w)|(?<=\d)_(?=[^\W\d_][^_]*(?<=[^\s_])_(?!\w))"
)
_RAISED_LETTERS = re.compile(r"(?<![^\W_])([^\W_]+)\^\{([^\W\d_](?:[^\W\d_]|[.'\u2019]){0,5})\}")
# The marks a quoted line starts with (">", or "> >" and ">>" for a quote in a quote). After them
# a line of a letter goes on with a word ("> Dear Anna", "> I'm well"), maybe after the number of
# a list or a verse ("> 1. The ship", "> 3:16 For God so loved").
_QUOTE_MARKS = re.compile(r"[ \t]*>(?:[ \t]*>)*[ \t]?(?P<text>.*)")
_STARTS_WITH_A_WORD = re.compile(
    r"[\s\"'(\[*_\u201c\u2018\u00ab-]*"
    r"(?:(?:(?:\d{1,4}|[a-z])[.)\]]|\d{1,3}:\d{1,3}(?=\s+[\"'(\u201c\u2018]?[A-Z]))"
    r"\s+[\"'(\u201c\u2018]*)?(?:[^\W\d_]['\u2019-]?[^\W\d_]|[AIOa]\b)"
)
# On a paragraph's first line one letter is enough ("> x < 5"): nothing stands before that mark for
# it to compare.
_STARTS_WITH_A_LETTER = re.compile(r"[\s\"'(\[*_\u201c\u2018\u00ab-]*[^\W\d_]")
# What raised letters after a number say, when they're part of it ("1^{st}", "2^{d}").
_ORDINAL_ENDINGS = frozenset({"st", "nd", "rd", "th", "d"})
# A letter on its own that raised letters shorten a word with ("y^{e}" is "the"), where
# after another lone letter they're a power ("x^{y}").
_SHORTENED_LETTERS = frozenset("yw")
# Words a capital and one raised letter shorten ("M^{r}" is "Mr", "N^{o}" is "No"), where
# others are a power ("A^{n}").
_SHORTENED_WORDS = frozenset({"Mr", "Dr", "St", "Sr", "Jr", "No", "Wm", "Co", "Ye", "Mt", "Ld"})
# An illustration, as Gutenberg marks one: "[Illustration: caption]". Its caption may run over
# blank lines, and it's joined into one paragraph across them when its bracket closes within
# this many lines (and the caption is short enough for cleanup to call it one).
_ILLUSTRATION = re.compile(r"\[[ \t]*illustration\b", re.IGNORECASE)
_MAX_ILLUSTRATION_LINES = 12
# A contents entry and the heading it names, compared without case or punctuation, and with
# any page number after the entry ("THE GOLDEN BIRD .... 1") left out.
_TITLE_WORD = re.compile(r"[^\W_]+")
_PAGE_NUMBER = re.compile(r"(?:[ \t]+|[ \t]*(?:\.{2,}|\u2026)[ \t]*)\d{1,4}[ \t]*$")
_OPENING_QUOTES = "\"'\u201c\u2018\u00ab"
# What a sentence has and a half-title (a book's title on a line of its own) doesn't: commas,
# a colon, a question or an exclamation, and quotation marks.
_SENTENCE_MARKS = frozenset(',;:!?"\u201c\u201d\u2018\u00ab\u00bb')
# Words a half-title may add to the book's title ("THE BROTHERS GRIMM FAIRY TALES").
_SMALL_WORDS = frozenset({"a", "an", "and", "the", "of", "or", "in", "on", "to", "by"})

# The last line of the "Small Print" license that opens texts from the 1990s.
_SMALL_PRINT_END = re.compile(r"^[ \t]*\*END\*?[ \t]*THE SMALL PRINT!.*$", re.IGNORECASE | re.M)
_GUTENBERG_TITLE = re.compile(r"^Title:[ \t]*(\S.*)$", re.M)
_GUTENBERG_AUTHOR = re.compile(r"^Authors?:[ \t]*(\S.*)$", re.M)
_GUTENBERG_LANGUAGE = re.compile(r"^Language:[ \t]*(\S.*)$", re.M)
# The language names Project Gutenberg's headers use, and their ISO 639-1 codes.
_LANGUAGE_CODES = {
    "afrikaans": "af", "arabic": "ar", "bulgarian": "bg", "catalan": "ca", "chinese": "zh",
    "croatian": "hr", "czech": "cs", "danish": "da", "dutch": "nl", "english": "en",
    "esperanto": "eo", "estonian": "et", "finnish": "fi", "french": "fr", "galician": "gl",
    "german": "de", "greek": "el", "hebrew": "he", "hindi": "hi", "hungarian": "hu",
    "icelandic": "is", "irish": "ga", "italian": "it", "japanese": "ja", "korean": "ko",
    "latin": "la", "latvian": "lv", "lithuanian": "lt", "norwegian": "no", "occitan": "oc",
    "polish": "pl", "portuguese": "pt", "romanian": "ro", "russian": "ru", "serbian": "sr",
    "slovak": "sk", "slovenian": "sl", "spanish": "es", "swedish": "sv", "tagalog": "tl",
    "turkish": "tr", "ukrainian": "uk", "welsh": "cy",
}  # fmt: skip
_LANGUAGE_SEPARATOR = re.compile(r"[,;/]|\s+and\s+", re.IGNORECASE)

# The words that start a numbered heading. cleanup.is_numbered_chapter knows all of them but
# "section", so it can tell where the story starts in the chapters made from them.
_KEYWORDS = ("chapter", "part", "book", "section", "stave", "letter")
_NUMBER_WORD = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|"
    r"nineteenth|twentieth|last|final)"
)
_ROMAN = r"(?-i:(?=[IVXLCDM])M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3}))"
# "Twelve", "twenty-one", "the First", "One Hundred and Five".
_NUMBER_WORDS = (
    rf"(?:the[ \t]+)?{_NUMBER_WORD}"
    rf"(?:[ \t-]+{_NUMBER_WORD}|(?<=hundred)[ \t]+and[ \t]+{_NUMBER_WORD})*"
)
_NUMBER = rf"(?:\d+|{_NUMBER_WORDS}|{_ROMAN})"
# A title with nothing between it and the number but spaces starts with a capital letter
# (maybe after an opening quote), so "Chapter one of the book said so." isn't a heading.
_CAPITALISED = r"(?-i:[\"'(\[\u201c\u2018]*[A-Z\u00c0-\u00d6\u00d8-\u00de])"
# "Chapter 12", "CHAPTER TWELVE", "Chapter XII. A title", "Part One", "Book the First - Title",
# "CHAPTER I THERE IS NO ONE LEFT", "Stave One", "Letter IV".
_CHAPTER_LINE = re.compile(
    rf"(?P<kind>{'|'.join(_KEYWORDS)})[ \t]+(?P<number>{_NUMBER})"
    rf"(?:[ \t]*[.:\u2013\u2014-][ \t]*(?:\S.*)?|[ \t]+{_CAPITALISED}.*)?",
    re.IGNORECASE,
)
# "I. A SCANDAL IN BOHEMIA". A lone L, C, D or M, or a title that starts with another
# initial, is more likely a name ("D. Appleton and Company", "C. S. Lewis").
_ROMAN_TITLED = re.compile(rf"(?![LCDM]\.)(?P<number>{_ROMAN})\.[ \t]+(?![A-Z]\.){_CAPITALISED}.*")
_BARE_ROMAN = re.compile(rf"{_ROMAN}\.?")
_CONTENTS_HEADING = re.compile(r"\W*(?:table[ \t]+of[ \t]+)?contents\W*", re.IGNORECASE)
# The same with a word before it, over a second list ("DETAILED CONTENTS" in Pickwick).
_ANY_CONTENTS_HEADING = re.compile(
    r"\W*(?:(?:detailed|analytical|general|full|complete|synoptical)[ \t]+)?"
    r"(?:table[ \t]+of[ \t]+)?contents\W*",
    re.IGNORECASE,
)
# The number a contents entry starts with, with or without a word before it: "CHAPTER IV. A
# FIELD DAY", "IV  OLIVER, BEING OFFERED ANOTHER PLACE", "4. A Field Day", "XII".
_ENTRY_NUMBER = re.compile(
    rf"(?:(?P<kind>{'|'.join(_KEYWORDS)})[ \t]+(?P<number>{_NUMBER})|(?P<bare>\d{{1,3}}|{_ROMAN}))"
    r"(?![\w'\u2019])",
    re.IGNORECASE,
)
# A number in entries run together into one paragraph: "1. The Pickwickians 2. The first Day's…".
_RUN_TOGETHER_NUMBER = re.compile(r"(?<!\S)(\d{1,3})\.(?=\s)")
# A note's number after a title ("CHAPTER XVIII.[1]").
_NOTE_NUMBER = re.compile(r"\[\d{1,3}\]")
# The fewest words of an unnumbered entry that may be the start of a longer title: a shorter one
# must be the whole title.
_MIN_CUT_TITLE = 5
# The most words of an entry that are compared with a title that differs from it.
_MAX_TITLE_WORDS = 200
_NUMBER_VALUES = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
    "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20,
}  # fmt: skip
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def read_txt(path: Path) -> Book:
    """Read a plain-text file into a :class:`~tomecast.book.Book`.

    Raises:
        InvalidEbookError: if the file is binary, too large to read safely, or has no text.
        OSError: if the file itself can't be opened.
    """
    data = read_limited(path)
    text = _decode(data, path.name)
    title, authors, language = _gutenberg_details(text)
    text = _without_gutenberg_boilerplate(text)
    book_title = title or path.stem
    events = _events(text, book_title, authors)
    chapters = assemble_chapters(events)
    if not chapters:
        raise InvalidEbookError(f"{path.name} has no readable text")
    return Book(title=book_title, authors=authors, language=language, chapters=tuple(chapters))


def _decode(data: bytes, name: str) -> str:
    """Decode bytes to text, never failing on a few stray bytes, but refusing binary files and
    text in an old encoding that can't be told. Characters that are never read aloud, like
    NUL, are removed."""
    known = True
    try:
        text = decode_text(data)
    except UnknownEncodingError:
        text, known = windows_1252(data), False  # only to see whether it's text at all
    sample = text[:_SNIFF_CHARACTERS]
    if len(_BINARY_CONTROLS.findall(sample)) > len(sample) * _MAX_CONTROL_RATIO:
        raise InvalidEbookError(f"{name} isn't a text file: it looks like binary data")
    if not known:
        raise InvalidEbookError(
            f"{name} is in a text encoding Tomecast can't read. Open it in a text editor, save "
            "it as UTF-8 and try again."
        )
    if "\x1b" in text:
        text = _TERMINAL_ESCAPE.sub("", text)
    if "\x08" in text:
        text = _OVERSTRUCK.sub(_overstruck_letter, text)
    return readable_text(text)


def _overstruck_letter(match: re.Match[str]) -> str:
    """The character an overstrike shows: the last that isn't the underline, if there is one."""
    characters = match.group()[::2]
    return characters.replace("_", "")[-1:] or "_"


def _gutenberg_details(text: str) -> tuple[str, tuple[str, ...], str | None]:
    """The title, authors and language code from a Project Gutenberg header, or empty values."""
    start = _header_end(text)
    if start is None:
        return "", (), None
    header = text[: start.start()]
    title = _GUTENBERG_TITLE.search(header)
    author = _GUTENBERG_AUTHOR.search(header)
    language = _GUTENBERG_LANGUAGE.search(header)
    return (
        normalize_whitespace(title.group(1)) if title else "",
        (normalize_whitespace(author.group(1)),) if author else (),
        _language_code(language.group(1)) if language else None,
    )


def _language_code(name: str) -> str | None:
    """The code for a language Project Gutenberg names ("French" is "fr"), or None. A book in
    several languages ("English, French") gets the first."""
    first = _LANGUAGE_SEPARATOR.split(name, maxsplit=1)[0]
    return _LANGUAGE_CODES.get(normalize_whitespace(first).casefold())


def _without_gutenberg_boilerplate(text: str) -> str:
    """Keep only what's between the START and END markers, if the file has them."""
    start = _header_end(text)
    if start is not None:
        text = text[start.end() :]
    end = GUTENBERG_END.search(text)
    return text[: end.start()] if end is not None else text


def _header_end(text: str) -> re.Match[str] | None:
    """Find the line that ends a Project Gutenberg header: the START line, or else the end of
    an old "Small Print" license.

    Some texts put the Small Print at their end instead, after the book, so it only counts as
    the header when no END line comes before it and it's in the first half of the file:
    taking a footer for a header would drop the whole book.
    """
    start = GUTENBERG_START.search(text)
    if start is not None:
        return start
    small_print = _SMALL_PRINT_END.search(text)
    if small_print is None or small_print.start() > len(text) // 2:
        return None
    if GUTENBERG_END.search(text, 0, small_print.start()) is not None:
        return None
    return small_print


@dataclass(frozen=True, slots=True)
class _Heading:
    """What a heading line names: its kind ("chapter", "part"…, or "" for "IV. A TITLE",
    which could be any kind) and its number ("4" for "IV", "Four" or "the Fourth")."""

    kind: str
    number: str

    def names_same(self, other: _Heading) -> bool:
        return self.number == other.number and (
            self.kind == other.kind or not self.kind or not other.kind
        )


@dataclass(frozen=True, slots=True)
class _Contents:
    """A table of contents: lines ``first`` to ``last`` are its list, read as one paragraph.
    ``heading`` is its "Contents" line, which titles a chapter of its own, if it has one.
    ``titles`` are a list of titles' entries, as :func:`_title_key` gives them."""

    heading: int | None
    first: int
    last: int
    titles: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class _Layout:
    """A book's events, and what starts each of its sections: ``keys[0]`` is None, for the
    text before the first chapter start, and ``keys[n]`` is the line that the ``n``-th
    :class:`ChapterStart` stands for (a heading, or the last line of the contents list that
    the section after it follows)."""

    events: list[Event]
    keys: list[int | None]
    contents: frozenset[int]  # the keys that are "Contents" lines


# How many times the reader may move the sections it guessed before it gives up on them.
_MAX_GUESS_PASSES = 10


def _events(text: str, book_title: str, authors: Sequence[str] = ()) -> list[Event]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n").split("\n")
    spaced = _with_paragraph_breaks(lines)
    had_breaks = spaced is lines
    lines = spaced
    headings = _headings(lines)
    contents = _with_repeated_lists(
        lines, headings, _contents_lists(lines, headings, had_breaks), had_breaks
    )
    listed = {i for found in contents for i in range(found.first, found.last + 1)}
    chapter_lines = set(headings) - listed or _bare_roman_lines(lines) - listed
    words = _Words(text)
    if chapter_lines:
        return _layout(lines, words, contents, chapter_lines, book_title).events
    # Maybe titles without numbers, named by a contents list. Those sections are guesses, so
    # none may get text skipped that the book as one chapter would read (see _guesses_to_undo).
    of_titles, named = _contents_of_titles(lines, listed)
    named_lines = {i for i in named if _starts_named_section(lines[i], book_title)}
    undone: set[int] = set()
    for _ in range(_MAX_GUESS_PASSES):
        if not named_lines - undone:
            break
        layout = _layout(
            lines, words, [*contents, *of_titles], named_lines - undone, book_title, undone
        )
        more = _guesses_to_undo(layout, undone, book_title, authors)
        if not more:
            return layout.events
        undone |= more
    return _layout(lines, words, contents, set(), book_title).events


def _layout(
    lines: Sequence[str],
    words: _Words,
    contents: Sequence[_Contents],
    chapter_lines: set[int],
    book_title: str,
    undone: AbstractSet[int] = frozenset(),
) -> _Layout:
    """The events of a book whose chapters start at ``chapter_lines``, with ``contents`` its
    contents lists. A key in ``undone`` (see :class:`_Layout`) starts no section."""
    listed = {i for found in contents for i in range(found.first, found.last + 1)}
    # Only a book with chapters has a story to tell its contents apart from.
    titled = {
        found.heading for found in contents if chapter_lines and found.heading is not None
    } - set(undone)
    lists = {found.first: found for found in contents}
    ends = {found.last: found for found in contents}
    taken = chapter_lines | titled | listed
    # The text after a list (Moby-Dick's Etymology) is a section of its own, which may have a
    # title of its own when the list is one of titles.
    after_lists = {i for i, found in ends.items() if found.heading in titled} - undone
    section_titles: dict[int, int] = {}  # a list's last line, and the line titling what follows
    for i in after_lists:
        if ends[i].titles:
            title_line = _section_title(lines, ends[i], taken, book_title)
            if title_line is not None:
                section_titles[i] = title_line
    starts = chapter_lines | titled
    titles_after = {line: i for i, line in section_titles.items()}
    bridged = _illustration_gaps(lines, taken)

    events: list[Event] = []
    keys: list[int | None] = [None]
    paragraph: list[str] = []

    def end_paragraph() -> None:
        lines_read = _without_quote_marks(paragraph)
        joined = normalize_whitespace(_without_markup(_join_wrapped(lines_read, words)))
        paragraph.clear()
        if joined:
            events.append(Block(joined))

    def start(key: int, title: str) -> None:
        end_paragraph()
        events.append(ChapterStart(normalize_whitespace(_without_markup(title))))
        keys.append(key)

    for i, line in enumerate(lines):
        if i in starts:
            start(i, line)
        elif i in titles_after:
            start(titles_after[i], line)
        elif i in listed:  # blank lines inside a contents list don't end it
            if i in lists:
                end_paragraph()
            if line.strip():
                paragraph.append(line)
            if i in ends:
                end_paragraph()
                if i in after_lists and i not in section_titles:
                    start(i, "")  # what follows the list isn't part of it
        elif line.strip():
            paragraph.append(line)
        elif i not in bridged:
            end_paragraph()
    end_paragraph()
    if not chapter_lines and any(isinstance(event, Block) for event in events):
        events.insert(0, ChapterStart(book_title))
        keys.insert(0, None)
    return _Layout(events, keys, frozenset(titled))


def _guesses_to_undo(
    layout: _Layout, undone: set[int], book_title: str, authors: Sequence[str]
) -> set[int]:
    """The section starts to undo so that no section the reader guessed gets text skipped.

    As one chapter, a book is read whole. Split at the titles its contents list names, its
    title page (the text before the list) and the list may be skipped, and so may a lone line
    after the list that repeats the book's title (a half-title, see :func:`_is_half_title`),
    and an "INDEX" that is nothing but index entries (``cleanup.reads_as_index``). Any other
    section that cleanup would skip (as front or back matter, with any options) joins a
    neighbour, with every line where it was printed: in the opening run, it takes in the
    section after it (a 61-word title poem titled like the book, an epigraph before the first
    title); later, it joins the section before it (a last poem that ends with a copyright
    line). A section a list names is never let go by its title alone, even one titled only by
    a matter name ("DEDICATION", "INDEX"): it runs on to the next title found, so it may hold
    a piece whose heading wasn't found. Such a section joins the section before it wherever it
    is, so its title doesn't name what follows (see :func:`_names_matter`). A section that
    has taken in another is judged again as a whole, and is never let go as matter.
    """
    groups: list[list[Event]] = [[]]
    for event in layout.events:
        if isinstance(event, ChapterStart):
            groups.append([])
        groups[-1].append(event)
    keys = layout.keys
    chapters: list[Chapter] = []
    owners: list[int] = []  # the group each chapter is made from
    for number, events in enumerate(groups):
        for chapter in assemble_chapters(events):
            chapters.append(chapter)
            owners.append(number)
    book = Book(book_title, tuple(authors), None, tuple(chapters))
    flagged = [
        any(kind is not None for kind in kinds)
        for kinds in zip(
            matter_by_chapter(book),
            matter_by_chapter(book, CleanupOptions.keep_everything()),
            strict=True,
        )
    ]
    story = next((index for index, kind in enumerate(flagged) if not kind), len(chapters))
    # What a half-title may repeat: the book's title, or the title page's first line.
    names = book_title
    if chapters and owners[0] == 0 and keys[0] is None and chapters[0].paragraphs:
        names = f"{book_title} {chapters[0].paragraphs[0][:_MAX_CHAPTER_LINE]}"
    # Where each group starts: a group holds another's text when an undone key is inside it.
    places = [-1 if key is None else key for key in keys]
    ends = [*places[1:], sys.maxsize]
    undo: set[int] = set()
    for index, chapter in enumerate(chapters):
        if not flagged[index]:
            continue
        group = owners[index]
        key = keys[group]
        whole = not any(places[group] < line < ends[group] for line in undone)
        if whole and (
            key is None
            or key in layout.contents
            or _is_half_title(chapter, names)
            or (is_matter_name(chapter.title, book_title) and reads_as_index(chapter))
        ):
            continue  # a title page, a contents list, a half-title, an index: as cleanup finds
        after = keys[owners[index + 1]] if index + 1 < len(chapters) else None
        target: int | None = key
        if key is not None and key not in layout.contents and _names_matter(chapter, book_title):
            pass  # its heading is a line of the section before, and the text after it too
        elif (index < story or key is None) and after is not None:
            target = after
        if target is not None:
            undo.add(target)
    return undo


class _Words:
    """The words of a book, casefolded. They're only gathered when first asked about."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._words: frozenset[str] | None = None

    def __contains__(self, word: str) -> bool:
        if self._words is None:
            self._words = frozenset(_WORD.findall(self._text.casefold()))
        return word.casefold() in self._words


def _without_quote_marks(lines: Sequence[str]) -> list[str]:
    """A paragraph's lines without the ">" that plain-text letters and postings start a quoted
    line with ("> Dear Anna," / "> I am well."). Only here are the marks plain to see: once the
    lines are joined, "> the ship had > 5 men aboard" may as well be "more than five men", and
    text prep says a ">" before a number as "greater than".

    If any line of the paragraph goes on with a word after its marks, or the first with a letter,
    all of them lose theirs, however many each has: those lines are quoted, and one of them may
    start with a number too. If none does, the marks stay, as they mean something: a list of limits
    ("> 65 years" / "> 75 years"), or a comparison wrapped to the start of a line ("when it is" /
    "> 5 atm"). Nothing but marks goes, so no word can be lost.
    """
    marked = [_QUOTE_MARKS.match(line) for line in lines]
    if not (
        any(found and _STARTS_WITH_A_LETTER.match(found["text"]) for found in marked[:1])
        or any(found and _STARTS_WITH_A_WORD.match(found["text"]) for found in marked)
    ):
        return list(lines)
    return [found["text"] if found else line for line, found in zip(lines, marked, strict=True)]


def _join_wrapped(lines: Sequence[str], words: _Words) -> str:
    """The lines of a paragraph joined into one, as :func:`tomecast.cleanup.join_lines` joins
    them (a space between lines, none after a dash or a soft hyphen, which goes), except that
    a word hyphenated at a line end ("pen-" + "nies") is only rejoined when the book spells it
    whole somewhere else ("pennies"). Project Gutenberg's transcribers rejoin split words
    themselves, so the hyphens left at its line ends are mostly real ("sea-" + "nymphs").

    The text is built in one pass, so even a file with no blank lines (one paragraph of
    thousands of lines) is quick.
    """
    pieces: list[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if pieces:
            pieces[-1] = _end_of_line(pieces[-1], line, words)
        pieces.append(line)
    return "".join(pieces).replace(_SOFT_HYPHEN, "")


def _end_of_line(line: str, after: str, words: _Words) -> str:
    """How ``line`` ends when ``after`` is joined to it: with a space, or without one, with a
    hyphen at its end dropped when the word split there is one the book knows."""
    if line.endswith(_SOFT_HYPHEN):
        return line[:-1]
    if line.endswith(_HYPHENS) and len(line) > 1 and not line[-2].isspace():
        before, rest = _LAST_WORD.search(line[:-1]), _FIRST_WORD.match(after)
        if (
            before is not None
            and rest is not None
            and after[0].islower()
            and before.group() + rest.group() in words
        ):
            return line[:-1]  # "pen-" + "nies"
        return line  # "sea-" + "nymphs", "Anglo-" + "Saxon", "1-" + "12"
    if line.endswith(_DASHES):
        return line
    return f"{line} "


def _blank(lines: Sequence[str], index: int) -> bool:
    """Whether a line is blank, or is past either end of the file."""
    return not 0 <= index < len(lines) or not lines[index].strip()


def _with_paragraph_breaks(lines: list[str]) -> list[str]:
    """The lines of a file that has no blank lines, or next to none, with one put where a
    paragraph starts, so that it's read like any other. Any other file's lines are returned as
    they are.

    There are two such layouts. In one, each line is a paragraph, indented or not: a word
    processor's plain-text export ("My Novel" / "Chapter 1" / "It was a cold night. …"). Nearly
    all of its lines end a sentence and start one. In the other, lines are wrapped and an indent
    starts each paragraph: the line before an indented one ends a sentence, and the others mostly
    start in lowercase. A chapter line there gets a blank line before it when the line before
    ends a sentence too, and the line after it doesn't start in lowercase (see
    :func:`_is_set_apart`). So does a line after one under half as long as most, which is a
    title page's, a list's or a chapter's title: run together, a contents list and the epigraph
    after it would be one paragraph, and left out as contents.

    A wrapped file without indents shows neither. Where its paragraphs start can't be told, so
    it's left as it is, one paragraph, rather than cut at every line.
    """
    text = [i for i, line in enumerate(lines) if line.strip()]
    breaks = sum(1 for one, two in itertools.pairwise(text) if two != one + 1)
    if len(text) < 3 or breaks * _LINES_FOR_EACH_BREAK > len(text):
        return lines
    shapes = {
        i
        for i in text
        if _CHAPTER_LINE.fullmatch(shape := lines[i].strip().translate(_ODD_SPACES))
        or _BARE_ROMAN.fullmatch(shape)
    }
    titled = {
        i
        for i in text
        if len(shape := lines[i].strip().translate(_ODD_SPACES)) <= _SHORT_LINE
        and _ROMAN_TITLED.fullmatch(shape)
    }
    headings = shapes | titled
    # Neither these nor a row of asterisks are prose.
    prose = [i for i in text if i not in headings and _LETTER.search(lines[i])]
    # What comes before the first chapter line may be a title page and a list, which aren't prose.
    first = min(headings, default=0)
    story = [i for i in prose if i > first] or prose
    long = sum(len(lines[i]) for i in prose if len(lines[i]) > _LONGER_THAN_WRAPPED)
    unwrapped = long * 2 >= sum(len(lines[i]) for i in prose)
    lowercase = sum(_starts_lowercase(lines[i]) for i in prose)
    if (
        _share(_ends_a_sentence(lines[i]) for i in story) >= _PARAGRAPH_LINES_ENDING
        and _share(_ends_a_sentence(lines[i]) for i in prose) >= _LINES_ENDING
        and (
            lowercase <= len(prose) * _LONG_LINES_LOWERCASE
            if unwrapped
            else _share(_starts_lowercase(lines[i]) for i in story) <= _PARAGRAPH_LINES_LOWERCASE
            and lowercase <= max(1, len(prose) * _LINES_LOWERCASE)
        )
    ):
        starts = set(text)
    else:
        margin = _margin_of_wrapped_lines(lines, story)
        if margin is None:
            return lines
        width = sorted(len(lines[i].rstrip()) for i in story)[len(story) * 9 // 10]
        starts = {
            i
            for i in text
            if (i in headings and _is_set_apart(lines, i))
            or (i not in shapes and _LETTER.search(lines[i]) and _indent(lines[i]) > margin)
            # Only a title or a paragraph's last line is that short.
            or (len(lines[i - 1].strip()) < width / 2 and not _starts_lowercase(lines[i]))
        }
    spaced: list[str] = []
    for i, line in enumerate(lines):
        if i in starts and spaced and spaced[-1].strip():
            spaced.append("")
        spaced.append(line)
    return spaced


def _margin_of_wrapped_lines(lines: Sequence[str], story: Sequence[int]) -> int | None:
    """The indent of the lines (numbers of ``story``) of wrapped text whose paragraphs start with
    a deeper one, or None if indents don't say so (see :func:`_with_paragraph_breaks`)."""
    indents = {i: _indent(lines[i]) for i in story}
    margin = min(indents.values(), default=0)
    starts = {i for i in story if indents[i] > margin}
    after_text = [i for i in starts if i - 1 in indents]
    if (
        len(after_text) >= 3
        and _share(_ends_a_sentence(lines[i - 1]) for i in after_text) >= _INDENTED_AFTER_AN_END
        and _share(_starts_lowercase(lines[i]) for i in starts) <= _PARAGRAPH_LINES_LOWERCASE
        and _share(_starts_lowercase(lines[i]) for i in story if i not in starts)
        >= _WRAPPED_LINES_LOWERCASE
    ):
        return margin
    return None


def _is_set_apart(lines: Sequence[str], i: int) -> bool:
    """Whether a chapter line in wrapped text with no blank lines stands between two paragraphs:
    it's short, the line before it ends one, and the line after it doesn't go on with one."""
    return (
        len(lines[i].strip()) <= _SHORT_LINE
        and (_ends_a_sentence(lines[i - 1]) or not _LETTER.search(lines[i - 1]))
        and not (i + 1 < len(lines) and _starts_lowercase(lines[i + 1]))
    )


def _indent(line: str) -> int:
    text = line.expandtabs()
    return len(text) - len(text.lstrip())


def _share(found: Iterable[bool]) -> float:
    """The share of ``found`` that is true (0 for none at all)."""
    values = list(found)
    return sum(values) / len(values) if values else 0.0


def _ends_a_sentence(line: str) -> bool:
    return _ENDS_A_SENTENCE.search(line[-20:]) is not None


def _starts_lowercase(line: str) -> bool:
    return next((c for c in line if c.isalpha()), "A").islower()


def _headings(lines: Sequence[str]) -> dict[int, _Heading]:
    """The lines that are headings ("Chapter 12", "IV. A TITLE"), by line index.

    A heading needs a blank line (or the file's edge) before it, or must be short with a blank
    line after it: a line inside a paragraph is never a heading, however it starts. A long one
    with text right after it is the first line of a paragraph, unless that text is the rest of
    a title too long for one line (see :func:`_rest_of_title`). Headings on lines next to each
    other (a contents list) are taken together, as one. "IV. A TITLE" needs blank lines on both
    sides, and at least two such lines.
    """
    shapes: dict[int, tuple[_Heading, bool]] = {}  # line index -> (heading, "IV. A TITLE"?)
    for i, line in enumerate(lines):
        stripped = line.strip().translate(_ODD_SPACES)
        if len(stripped) > _MAX_CHAPTER_LINE:
            continue
        if match := _CHAPTER_LINE.fullmatch(stripped):
            heading = _Heading(match["kind"].casefold(), _number_key(match["number"]))
            shapes[i] = (heading, False)
        elif len(stripped) <= _SHORT_LINE and (match := _ROMAN_TITLED.fullmatch(stripped)):
            shapes[i] = (_Heading("", _number_key(match["number"])), True)

    headings: dict[int, _Heading] = {}
    roman_titled: dict[int, _Heading] = {}
    for group in _adjacent(sorted(shapes)):
        before, after = _blank(lines, group[0] - 1), _blank(lines, group[-1] + 1)
        short = all(len(lines[i].strip()) <= _SHORT_LINE for i in group)
        if before:
            stands_alone = after or short or _rest_of_title(lines, group[-1] + 1)
        else:
            stands_alone = after and short
        for i in group:
            heading, is_roman_titled = shapes[i]
            if is_roman_titled:
                if before and after:
                    roman_titled[i] = heading
            elif stands_alone:
                headings[i] = heading
    if len(roman_titled) >= 2:
        headings.update(roman_titled)
    return headings


def _rest_of_title(lines: Sequence[str], start: int) -> bool:
    """Whether the text from line ``start`` to the next blank line is the rest of a title too
    long for one line: a line or two, or up to :data:`_MAX_TITLE_LINES` lines that don't read
    as sentences ("KILLING THE CROW, SHOT AT THE CROW AND WOUNDED THE PIGEON; HOW THE")."""
    block: list[str] = []
    for index in range(start, start + _MAX_TITLE_LINES + 1):
        if _blank(lines, index):
            return len(block) <= 2 or not _reads_as_sentences(" ".join(block))
        block.append(lines[index].strip())
    return False


def _adjacent(indices: Sequence[int]) -> Iterator[list[int]]:
    """Split sorted line indices into runs of lines that come one right after another."""
    run: list[int] = []
    for index in indices:
        if run and index != run[-1] + 1:
            yield run
            run = []
        run.append(index)
    if run:
        yield run


def _contents_lists(
    lines: Sequence[str], headings: dict[int, _Heading], had_breaks: bool
) -> list[_Contents]:
    """Find the tables of contents among the headings.

    A contents list is a run of two or more headings close together (see
    :func:`_runs_of_headings`) in which some kind of heading comes more than once, so it isn't
    a part heading over its first chapter's ("BOOK FIRST", "CHAPTER I"). Its entries must be
    found again: either the run goes on through its first entries again (see
    :func:`_story_start`), or every entry names a heading after the run.

    Failing that, a heading with only blank lines between it and the next one of its kind (its
    chapter would be empty), on the line right after one of its kind, or last of three or more
    of one kind with only blank lines between them, is listed too, even if the book doesn't
    name it again.

    ``had_breaks`` is whether the file came with blank lines. If :func:`_with_paragraph_breaks`
    put them in, no two in a row show where the list ends, so what's under its last entry is
    only listed as far as it comes again (see :func:`_end_of_repeated`). A dedication or a part's
    heading there is read.
    """
    # The last line that says the same as each line.
    places = {} if had_breaks else {_entry_key(line): i for i, line in enumerate(lines)}

    def end_of_list(entry: int, stop: int | None) -> int:
        last = _end_of_entry(lines, entry, stop)
        return last if had_breaks else _end_of_repeated(lines, entry, last, places)

    order = sorted(headings)
    found: list[_Contents] = []
    after = _Names()  # the headings after the run being looked at
    for run in reversed(list(_runs_of_headings(lines, order))):
        start = _story_start(lines, run, headings)
        entries = run[:start]
        if not had_breaks and start < len(run):
            entries = _without_a_part_heading(entries, run[start:], headings, after)
        if (
            len(entries) >= 2
            and len({headings[index].kind for index in entries}) < len(entries)
            and (start < len(run) or all(headings[index] in after for index in entries))
        ):
            stop = run[len(entries)] if len(entries) < len(run) else None
            last = end_of_list(entries[-1], stop)
            found.append(_contents_around(lines, headings, entries[0], last))
        else:
            listed = _empty_chapters(lines, run, headings)
            for is_listed, group in itertools.groupby(
                enumerate(run), key=lambda item: item[1] in listed
            ):
                if is_listed:
                    at = [place for place, _ in group]
                    stop = run[at[-1] + 1] if at[-1] + 1 < len(run) else None
                    last = end_of_list(run[at[-1]], stop)
                    found.append(_contents_around(lines, headings, run[at[0]], last))
        for index in run:
            after.add(headings[index])
    found.reverse()
    return found


def _with_repeated_lists(
    lines: Sequence[str],
    headings: dict[int, _Heading],
    contents: list[_Contents],
    had_breaks: bool,
) -> list[_Contents]:
    """The contents lists found among the headings (``contents``), with those under a "Contents"
    line that :func:`_contents_lists` can't make out, as their entries aren't lines it takes for
    headings: some are over :data:`_MAX_CHAPTER_LINE` characters, or have only a number before
    their title ("IV  OLIVER, BEING OFFERED…"), or the first has a line right above it, or they're
    run together into one paragraph.

    Since the lines alone don't show that this is a list, all of it must come again after it (see
    :func:`_repeated_list`). A list that doesn't is read, as it was printed.
    """
    headed = {found.heading for found in contents}
    listed = _lines_of(contents)
    starts = [
        i
        for i, line in enumerate(lines)
        if i not in listed
        and _ANY_CONTENTS_HEADING.fullmatch(line.strip().translate(_ODD_SPACES))
        and _blank(lines, i - 1)
        and not _starts_lowercase(line)
    ]
    if headed.issuperset(starts):
        return contents
    titles = _Titles(lines, {i: found for i, found in headings.items() if i not in listed})
    repeated = [
        found
        for heading, stop in itertools.pairwise([*starts, len(lines)])
        if heading not in headed
        and (found := _repeated_list(lines, heading, stop, titles)) is not None
    ]
    # Without the lines of these lists, the other headings may read differently.
    taken = _lines_of(repeated)
    others = _contents_lists(
        lines, {i: found for i, found in headings.items() if i not in taken}, had_breaks
    )
    if not taken.isdisjoint(_lines_of(others)) or not {
        found.heading for found in repeated
    }.isdisjoint(found.heading for found in others):
        return contents
    return sorted([*others, *repeated], key=lambda found: found.first)


def _lines_of(contents: Iterable[_Contents]) -> set[int]:
    return {i for found in contents for i in range(found.first, found.last + 1)}


def _repeated_list(
    lines: Sequence[str], heading: int, stop: int, titles: _Titles
) -> _Contents | None:
    """The list under the "Contents" line ``heading``, if all of it comes again after it, in
    order: each numbered entry at a chapter with its number and its title (two entries or more),
    and each without a number as a title on lines of its own. Up to 1 numbered entry in 10 may
    differ from its chapter's title by a word in 10 ("INTRUSTED" for "ENTRUSTED").

    The list is looked for up to two blank lines in a row, to where its first entry comes again,
    or to line ``stop``. Text after its last entry and a blank line isn't part of it.
    """
    first = next((i for i in range(heading + 1, stop) if _title_words(lines[i])), None)
    if first is None:
        return None
    end = first + 1
    while end < stop and not (_blank(lines, end) and _blank(lines, end + 1)):
        if _blank(lines, end - 1) and titles.same_title(first, end):
            break
        end += 1
    block = next((i for i in range(first, end) if _blank(lines, i)), end)
    if _runs_together(lines[first:block], block, titles):
        return _Contents(heading, first, block - 1)

    words: list[str] = []  # the entry being read
    place: int | None = None  # where its title comes again
    numbered = False
    after = end - 1  # the entries' titles come after the list, and after one another
    chapters: set[int] = set()
    different: set[int] = set()  # the chapters whose titles differ a little
    last: int | None = None  # the last line of an entry so far
    unknown = False  # whether a line that isn't an entry's has come
    for i in range(first, end):
        if not _title_words(lines[i]):
            place = None  # no entry runs over a blank line, or a rule ("-----")
            continue
        for nearly, line in itertools.product(
            (False, True), (lines[i], _PAGE_NUMBER.sub("", lines[i].rstrip()))
        ):
            own = _title_words(line)
            entry = _numbered_entry(line)
            chapter = titles.chapter(entry[0], after) if entry is not None else None
            if entry and chapter and titles.says(entry[1], chapter, True, nearly=nearly):
                words, place, numbered, after = entry[1], chapter, True, chapter
                chapters.add(chapter)
            elif place is not None and titles.says([*words, *own], place, numbered, nearly=nearly):
                words = [*words, *own]
            elif own and not nearly and (title := titles.title(own, after)) is not None:
                words, place, numbered, after = own, title, False, title
            else:
                continue
            if nearly and place is not None:
                different.add(place)
            break
        else:
            if last == i - 1:
                return None  # more of an entry, which doesn't come again
            unknown = True
            continue
        if unknown:
            return None  # an entry after a line that doesn't come again
        last = i
    if last is None or len(chapters) < 2 or not _few_differ(different, chapters):
        return None
    return _Contents(heading, first, last)


def _runs_together(block: Sequence[str], end: int, titles: _Titles) -> bool:
    """Whether a paragraph is a contents list's entries run together, numbered from 1 up ("1. The
    Pickwickians 2. The first Day's Journey…"): three or more, that come again after line
    ``end`` as :func:`_repeated_list` says."""
    text = " ".join(line.strip() for line in block)
    entries: list[re.Match[str]] = []
    for number in _RUN_TOGETHER_NUMBER.finditer(text):
        if int(number[1]) == len(entries) + 1:
            entries.append(number)
    if len(entries) < 3 or entries[0].start() != 0:
        return False
    after = end - 1
    different: set[int] = set()
    for entry, next_entry in itertools.zip_longest(entries, entries[1:]):
        words = _title_words(text[entry.end() : next_entry.start() if next_entry else None])
        chapter = titles.chapter(_Heading("", entry[1]), after)
        if chapter is None:
            return False
        if not titles.says(words, chapter, True):
            if not titles.says(words, chapter, True, nearly=True):
                return False
            different.add(chapter)
        after = chapter
    return _few_differ(different, entries)


def _few_differ(different: Collection[object], entries: Collection[object]) -> bool:
    """Whether at most one of up to 10 entries differs from its title, or 1 in 10 of more."""
    return len(different) * 10 <= max(10, len(entries))


def _numbered_entry(line: str) -> tuple[_Heading, list[str]] | None:
    """What a contents entry names, and the words of its title, or None without a number."""
    text = line.strip().translate(_ODD_SPACES)
    number = _ENTRY_NUMBER.match(text)
    if number is None:
        return None
    heading = _Heading(
        (number["kind"] or "").casefold(), _number_key(number["number"] or number["bare"])
    )
    return heading, _title_words(text[number.end() :])


def _title_words(text: str) -> list[str]:
    return _TITLE_WORD.findall(text.casefold())


class _Titles:
    """The titles after a book's contents list, to find its entries' again."""

    def __init__(self, lines: Sequence[str], chapters: dict[int, _Heading]) -> None:
        self._lines = lines
        self._chapters = self._by_name(chapters)
        self._last_chapter = max(chapters, default=-1)
        # Bare numerals ("XII") are chapters only where no others follow, as in _events.
        self._numerals = self._by_name(
            {
                i: _Heading("", _number_key(lines[i].strip().rstrip(".")))
                for i in _bare_roman_lines(lines)
            }
        )
        self._blocks: dict[tuple[str, ...], list[int]] | None = None

    @staticmethod
    def _by_name(chapters: dict[int, _Heading]) -> dict[tuple[str, str], list[int]]:
        """The lines of the chapters with each kind and number, and with each number (under the
        kind "any"), in order."""
        lines: dict[tuple[str, str], list[int]] = {}
        for i in sorted(chapters):
            for kind in (chapters[i].kind, "any"):
                lines.setdefault((kind, chapters[i].number), []).append(i)
        return lines

    def chapter(self, heading: _Heading, after: int) -> int | None:
        """The first chapter after line ``after`` that ``heading`` names, if there is one."""
        chapters = self._chapters if after < self._last_chapter else self._numerals
        kinds = (heading.kind, "") if heading.kind else ("any",)
        places = [_first_after(chapters.get((kind, heading.number), []), after) for kind in kinds]
        return min((place for place in places if place is not None), default=None)

    def title(self, words: Sequence[str], after: int) -> int | None:
        """The first line after ``after`` where a title that is these words, or that starts with
        them when they're :data:`_MIN_CUT_TITLE` or more, stands on lines of its own."""
        if self._blocks is None:
            self._blocks = {}
            for start, block in _short_blocks(self._lines):
                key = tuple(_title_words(" ".join(block)))
                self._blocks.setdefault(key, []).append(start)
                if len(key) > _MIN_CUT_TITLE and not _reads_as_sentences(" ".join(block)):
                    self._blocks.setdefault((*key[:_MIN_CUT_TITLE], ""), []).append(start)
        whole = _first_after(self._blocks.get(tuple(words), []), after)
        if whole is not None or len(words) < _MIN_CUT_TITLE:
            return whole
        cut = _first_after(self._blocks.get((*words[:_MIN_CUT_TITLE], ""), []), after)
        return cut if cut is not None and self.says(words, cut, False) else None

    def says(
        self, words: Sequence[str], line: int, numbered: bool, *, nearly: bool = False
    ) -> bool:
        """Whether the title on line ``line`` (after its number, if ``numbered``) starts with
        ``words``: their letters and digits, up to the end of a word, whatever the spaces between
        them ("anothe r Chapter"). With ``nearly``, whether it has 9 in 10 of them in order."""
        wanted = "".join(words)
        title = self._title_at(line, numbered)
        if nearly:
            if len(words) > _MAX_TITLE_WORDS:
                return False
            said = list(itertools.islice(title, len(words) + _MIN_CUT_TITLE))
            matcher = difflib.SequenceMatcher(None, words, said, autojunk=False)
            found = sum(block.size for block in matcher.get_matching_blocks())
            return (len(words) - found) * 10 <= len(words)
        at = 0
        while at < len(wanted):
            word = next(title, "")
            if not word or not wanted.startswith(word, at):
                return False
            at += len(word)
        return True

    def _title_at(self, line: int, numbered: bool) -> Iterator[str]:
        """The words of the title on line ``line``, up to a blank line after it, in at most
        :data:`_MAX_ENTRY_LINES` lines."""
        found = False
        for index in range(line, min(line + _MAX_ENTRY_LINES, len(self._lines))):
            if found and _blank(self._lines, index):
                return
            text = _NOTE_NUMBER.sub(" ", self._lines[index]).translate(_ODD_SPACES).strip()
            if index == line and numbered and (number := _ENTRY_NUMBER.match(text)):
                text = text[number.end() :]
            for word in _title_words(text):
                found = True
                yield word

    def same_title(self, entry: int, line: int) -> bool:
        """Whether line ``line`` is where the list's entry on line ``entry`` comes again."""
        named = _numbered_entry(self._lines[entry])
        if named is not None and self.chapter(named[0], line - 1) == line:
            return self.says(named[1], line, True)
        return not _blank(self._lines, line) and _entry_key(self._lines[line]) == _entry_key(
            self._lines[entry]
        )


def _first_after(lines: Sequence[int], after: int) -> int | None:
    """The first of these sorted line numbers that is more than ``after``, if any."""
    place = bisect.bisect_right(lines, after)
    return lines[place] if place < len(lines) else None


def _short_blocks(lines: Sequence[str]) -> Iterator[tuple[int, list[str]]]:
    """The first line and the lines of each block of up to :data:`_MAX_TITLE_LINES` lines
    between blank ones."""
    block: list[str] = []
    for index in range(len(lines) + 1):
        if not _blank(lines, index):
            block.append(lines[index].strip())
        elif block:
            if len(block) <= _MAX_TITLE_LINES:
                yield index - len(block), block
            block = []


class _Names:
    """What a set of headings name, to look up whether one of them names the same as another."""

    def __init__(self) -> None:
        self._named: set[tuple[str, str]] = set()  # (kind, number)
        self._numbers: set[str] = set()

    def add(self, heading: _Heading) -> None:
        self._named.add((heading.kind, heading.number))
        self._numbers.add(heading.number)

    def exactly(self, heading: _Heading) -> bool:
        """Whether one of the headings has the same kind and number as ``heading``."""
        return (heading.kind, heading.number) in self._named

    def __contains__(self, heading: _Heading) -> bool:
        """Whether one of the headings names the same as ``heading``."""
        return (
            (heading.kind, heading.number) in self._named
            or ("", heading.number) in self._named
            or (not heading.kind and heading.number in self._numbers)
        )


def _runs_of_headings(lines: Sequence[str], order: Sequence[int]) -> Iterator[list[int]]:
    """Split headings (sorted line indices) into runs with no more than a contents entry's
    worth of text between one and the next (see :func:`_entry_sized`)."""
    run: list[int] = []
    for index in order:
        if run and not _entry_sized(lines, run[-1] + 1, index):
            yield run
            run = []
        run.append(index)
    if run:
        yield run


def _entry_sized(lines: Sequence[str], start: int, stop: int) -> bool:
    """Whether ``lines[start:stop]``, the lines under a heading, hold no more than a contents
    entry: the rest of its title or its synopsis straight under it, then maybe the titles of
    its parts or chapters ("VOLUME II--COSETTE", "I. THE EVE OF THE WAR."), at most
    :data:`_MAX_ENTRY_LINES` lines and :data:`_MAX_ENTRY_CHARACTERS` characters in all. A
    paragraph of sentences after a blank line is a chapter's text, however short."""
    seen = characters = 0
    block: list[str] = []  # the lines since the last blank line, if there was one
    under_heading = True
    for index in range(start, stop):
        stripped = lines[index].strip()
        if not stripped:
            if block and _reads_as_sentences(" ".join(block)):
                return False
            block.clear()
            under_heading = False
            continue
        seen += 1
        characters += len(stripped)
        if seen > _MAX_ENTRY_LINES or characters > _MAX_ENTRY_CHARACTERS:
            return False
        if not under_heading:
            block.append(stripped)
    return not (block and _reads_as_sentences(" ".join(block)))


def _reads_as_sentences(text: str) -> bool:
    """Whether text reads as sentences rather than titles: at least two of its words, and at
    least half of them, start in lowercase ("It was a dark night.", but not "THE PRISON-DOOR",
    "VOLUME II--COSETTE" or "A Caucus-Race and a Long Tale")."""
    initials = [word[0] for word in _WORD.findall(text)]
    lowercase = sum(1 for initial in initials if initial.islower())
    return lowercase >= 2 and lowercase * 2 >= len(initials)


def _story_start(lines: Sequence[str], run: Sequence[int], headings: dict[int, _Heading]) -> int:
    """Where the story starts in a run of headings that ends by going through the list's own
    first entries again, in order: the real "CHAPTER I." after a list that starts with
    "CHAPTER I.", or "BOOK FIRST" and "CHAPTER I" after one that starts with them (and any short
    chapters after those). In the story, two headings of one kind in a row have text between
    them, as chapters do, so a list whose second half repeats its first ("CHAPTER I" to
    "CHAPTER V" for each of two parts) isn't taken for one. ``len(run)`` if there is none.

    A run of thousands of headings that all name the same ("CHAPTER 1" over and over) would
    take long to look through, so the search gives up after :data:`_MAX_STORY_TRIES` tries.
    """
    text_below = [_has_text_below(lines, one, two) for one, two in itertools.pairwise(run)]
    tries = 0
    for start in range((len(run) + 1) // 2, len(run)):
        for offset, real in enumerate(range(start, len(run))):
            tries += 1
            if not headings[run[real]].names_same(headings[run[offset]]) or (
                offset
                and headings[run[real - 1]].kind == headings[run[real]].kind
                and not text_below[real - 1]
            ):
                break
        else:
            return start
        if tries > _MAX_STORY_TRIES:
            break
    return len(run)


def _has_text_below(lines: Sequence[str], heading: int, stop: int) -> bool:
    """Whether text stands between line ``heading`` and line ``stop`` with a blank line above
    it, as a chapter's does (not just the rest of a title, straight under it)."""
    after_blank = False
    for index in range(heading + 1, stop):
        if not lines[index].strip():
            after_blank = True
        elif after_blank:
            return True
    return False


def _end_of_entry(lines: Sequence[str], entry: int, stop: int | None) -> int:
    """The last line of a contents list whose last entry is on line ``entry``: the lines after
    the entry belong to it as long as they hold what an entry holds (see :func:`_entry_sized`),
    up to two blank lines in a row or line ``stop``."""
    last = entry
    stop = len(lines) if stop is None else stop
    index = entry + 1
    while index < stop:
        if _blank(lines, index):
            if index + 1 >= stop or _blank(lines, index + 1):
                break
            index += 1
            continue
        end = index  # the last line of this block of lines
        while end + 1 < stop and not _blank(lines, end + 1):
            end += 1
        if not _entry_sized(lines, entry + 1, end + 1):
            break
        last = index = end
        index += 1
    return last


def _without_a_part_heading(
    entries: list[int], story: Sequence[int], headings: dict[int, _Heading], after: _Names
) -> list[int]:
    """The entries of a contents list without the headings at its end that stand over the first
    chapter instead ("BOOK ONE", between "X. THE EPILOGUE" and the real "I. THE EVE OF THE
    WAR."). They aren't named by the headings of the ``story`` or ``after`` it, where a number
    alone doesn't name a book, and they're of another kind than the entry before, or named by
    an entry before."""
    names = {headings[index] for index in story}
    listed = Counter(headings[index] for index in entries)
    end = len(entries)
    while end > 1:
        last, before = headings[entries[end - 1]], headings[entries[end - 2]]
        if last in names or after.exactly(last) or (last.kind == before.kind and listed[last] == 1):
            break
        listed[last] -= 1
        end -= 1
    return entries[:end]


def _end_of_repeated(lines: Sequence[str], entry: int, last: int, places: dict[str, int]) -> int:
    """How far the lines after a contents list's last entry, on line ``entry``, up to line
    ``last``, belong to the list: as long as each says the same as a line after them
    (``places`` is the last line that says each thing), or goes on with the line right above it
    in lowercase."""
    end = entry
    for index in range(entry + 1, last + 1):
        if _blank(lines, index):
            continue
        goes_on = end == index - 1 and _starts_lowercase(lines[index])
        if not goes_on and places[_entry_key(lines[index])] <= last:
            break
        end = index
    return end


def _empty_chapters(
    lines: Sequence[str], run: Sequence[int], headings: dict[int, _Heading]
) -> set[int]:
    """The headings in a run that would start empty chapters: with only blank lines between
    one and the next of its kind, or on the line right after one of its kind. The last of
    three or more of one kind with only blank lines between them is listed with them, unless its
    number is lower than the one before ("CHAPTER XII. Home", then "CHAPTER I."): that's where
    the story starts, after a list whose first entry wasn't taken for a heading."""
    listed: set[int] = set()
    for group in _split_at_text(lines, run):
        for index, after in itertools.pairwise(group):
            if headings[index].kind == headings[after].kind:
                listed.add(index)
                if after == index + 1:
                    listed.add(after)
        last = headings[group[-1]].kind
        if (
            len(group) >= 3
            and all(headings[index].kind == last for index in group[-3:])
            and not _starts_again(headings[group[-2]], headings[group[-1]])
        ):
            listed.add(group[-1])
    return listed


def _starts_again(before: _Heading, after: _Heading) -> bool:
    """Whether the numbers of two headings go down from one to the next."""
    numbers = before.number, after.number
    return all(n.isdigit() for n in numbers) and int(after.number) < int(before.number)


def _split_at_text(lines: Sequence[str], run: Sequence[int]) -> Iterator[list[int]]:
    """Split a run of headings (line indices) where any text stands between two of them."""
    group: list[int] = []
    for index in run:
        if group and not all(_blank(lines, i) for i in range(group[-1] + 1, index)):
            yield group
            group = []
        group.append(index)
    if group:
        yield group


def _contents_around(
    lines: Sequence[str], headings: dict[int, _Heading], first: int, last: int
) -> _Contents:
    """The contents list from line ``first`` to ``last``, with its "Contents" line if one is
    just above it. A few short lines may come between ("ETYMOLOGY."): they're listed too."""
    lead = 0
    index = first - 1
    while index >= 0:
        stripped = lines[index].strip()
        if stripped and _CONTENTS_HEADING.fullmatch(stripped):
            start = next(i for i in range(index + 1, first + 1) if lines[i].strip())
            return _Contents(index, start, last)
        if stripped:
            if index in headings or len(stripped) > _SHORT_LINE or lead == _MAX_CONTENTS_LEAD:
                break
            lead += 1
        index -= 1
    return _Contents(None, first, last)


def _number_key(number: str) -> str:
    """A heading's number as digits: "12", "XII", "Twelve" and "the Twelfth" are all "12".
    Words that aren't numbers ("Last") are kept, lowercased."""
    if number.isdigit():
        return str(int(number))
    if number.isupper() and set(number) <= _ROMAN_VALUES.keys():
        values = [_ROMAN_VALUES[letter] for letter in number]
        # A letter worth less than the one after it is subtracted, as in "IV" (4).
        return str(
            sum(
                -value if value < next_value else value
                for value, next_value in zip(values, [*values[1:], 0], strict=True)
            )
        )
    words = [word for word in re.split(r"[\s-]+", number.casefold()) if word not in ("the", "and")]
    total = 0
    for word in words:
        if word == "hundred":
            total = (total or 1) * 100
        elif word in _NUMBER_VALUES:
            total += _NUMBER_VALUES[word]
        else:
            return " ".join(words)
    return str(total)


def _bare_roman_lines(lines: Sequence[str]) -> set[int]:
    """Lines that are just a capital roman numeral with blank lines (or the file's edge) around
    them. One alone is more likely a stray letter than a chapter, so at least two are needed."""
    found = {
        i
        for i, line in enumerate(lines)
        if _BARE_ROMAN.fullmatch(line.strip()) and _blank(lines, i - 1) and _blank(lines, i + 1)
    }
    return found if len(found) >= 2 else set()


def _names_matter(chapter: Chapter, book_title: str) -> bool:
    """Whether a section is titled only by the name of front or back matter ("DEDICATION",
    "INDEX"). Its title may say what its first lines are, but not what follows them before
    the next title found (a poem whose heading wasn't found), so when cleanup would skip the
    section, its heading gives up its section, and all of it is read with the section before.
    A title poem titled like the book isn't one: it's a poem, and takes in the next section."""
    return is_matter_name(chapter.title, book_title) and _title_key(chapter.title) != _title_key(
        book_title
    )


def _is_half_title(chapter: Chapter, names: str) -> bool:
    """Whether an untitled section is a half-title, which cleanup may skip like the title
    page: one line in capitals and nothing else, between the contents list and the first
    title, that repeats the book's title (``names``: the book's title, and the title page's
    first line). Grimm's "THE BROTHERS GRIMM FAIRY TALES" ("Grimms' Fairy Tales") and
    Utopia's "UTOPIA" are. A motto or an epigraph in capitals ("WHAT THE HEART SAYS, THE
    HAND WRITES.") isn't: it has a sentence's punctuation, or a quotation mark, or shares too
    few words with the book's title, and it's read with the first story. More than half of its
    words (other than "the", "of" and the like) must be the title's.
    """
    if chapter.title or len(chapter.paragraphs) != 1:
        return False
    line = chapter.paragraphs[0]
    if (
        len(line) > _MAX_CHAPTER_LINE
        or any(c.islower() for c in line)
        or line[:1] in _OPENING_QUOTES
        or any(c in _SENTENCE_MARKS for c in line.rstrip("."))
    ):
        return False
    words = [_word_stem(word) for word in _title_key(line).split()]
    words = [word for word in words if word not in _SMALL_WORDS] or words
    title = {_word_stem(word) for word in _title_key(names).split()}
    shared = sum(1 for word in words if word in title)
    return bool(words) and shared * 2 > len(words)


def _word_stem(word: str) -> str:
    """A word as a half-title and the book's title are compared: "grimms" is "grimm"."""
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _without_markup(text: str) -> str:
    """Text without Project Gutenberg's markup for italics ("_The Times._" is "The Times.")
    and raised letters ("M^{r.}" is "Mr.")."""
    if "_" in text:
        text = _ITALIC_MARK.sub("", text)
    if "^{" in text:
        text = _RAISED_LETTERS.sub(_raised_letters, text)
    return text


def _raised_letters(match: re.Match[str]) -> str:
    """A word and the raised letters after it, as one word ("M^{r.}" is "Mr."), unless they're
    a power: after a number, letters that aren't an ordinal's ending ("2^{n}", "x2^{n}"); after
    a small letter on its own, letters other than a shortened word's ("a^{n}", "x^{y}"; not
    "y^{e}"); and after a capital on its own, one letter that shortens no word with it
    ("A^{n}", "N^{k}"; not "M^{r}", "D^{r.}" or "M^{rs}")."""
    word, raised = match.groups()
    if word[-1].isdigit():
        ordinal = raised.rstrip(".'\u2019").casefold() in _ORDINAL_ENDINGS
        return word + raised if ordinal else match.group()
    if len(word) == 1 and word.islower() and word not in _SHORTENED_LETTERS:
        return match.group()
    if word.isupper() and len(word) == 1 == len(raised) and word + raised not in _SHORTENED_WORDS:
        return match.group()
    return word + raised


def _illustration_gaps(lines: Sequence[str], taken: set[int]) -> set[int]:
    """The blank lines inside illustrations that run over them, which don't end a paragraph.

    Project Gutenberg often prints a picture as "[Illustration:", a blank line, its caption, a
    blank line and "[_Copyright 1894 by George Allen._]]". Read as one paragraph, cleanup sees
    the whole bracket as a caption, where each piece alone would be read aloud. Only a bracket
    that opens a paragraph and closes at the end of one, within :data:`_MAX_ILLUSTRATION_LINES`
    lines and ``CAPTION_MAX_WORDS`` words, with no heading or contents list in it (``taken``),
    is joined: anything else is left as it is.
    """
    gaps: set[int] = set()
    for start, line in enumerate(lines):
        if not _ILLUSTRATION.match(line.lstrip()) or not _blank(lines, start - 1):
            continue
        depth = words = 0
        for index in range(start, min(start + _MAX_ILLUSTRATION_LINES, len(lines))):
            text = lines[index]
            depth += text.count("[") - text.count("]")
            words += len(text.split())
            if index in taken or words > CAPTION_MAX_WORDS:
                break
            if depth <= 0:
                if text.rstrip().endswith("]") and _blank(lines, index + 1):
                    gaps.update(i for i in range(start + 1, index) if _blank(lines, i))
                break
    return gaps


def _contents_of_titles(lines: Sequence[str], listed: set[int]) -> tuple[list[_Contents], set[int]]:
    """Find contents lists of titles without numbers ("CONTENTS:", then "THE GOLDEN BIRD",
    "HANS IN LUCK"…), and the headings in the text that they name, for a book with no
    numbered headings. Lines in ``listed`` (contents lists found already) are left alone.

    A list runs from the first line under its "Contents" line to two blank lines in a row, or
    to where its first entry comes again (the first story's heading straight after it). Its
    entries are looked for after it, in order, each as a heading: a line with blank lines
    around it that says the same, ignoring case, punctuation and a page number after the entry,
    and that starts with a capital letter, and with a quotation mark only if the entry does. An
    entry that isn't found is skipped. When at least two entries are found, and at least half of
    those up to the last one found, the list is contents up to that entry (and the parts
    listed under it), and each heading found starts a chapter.
    """
    starts = [
        index
        for index, line in enumerate(lines)
        if index not in listed and _CONTENTS_HEADING.fullmatch(line.strip())
    ]
    found: list[_Contents] = []
    headings: set[int] = set()
    for heading, stop in itertools.pairwise([*starts, len(lines)]):
        entries = _title_entries(lines, heading, stop, listed)
        if not entries:
            continue
        main = _main_entries(lines, entries)
        named = _named_headings(lines, main, range(entries[-1] + 1, stop), listed)
        if not named:
            continue
        last = max(named)
        if len(named) >= 2 and len(named) * 2 >= sum(1 for entry in main if entry <= last):
            end = last
            for entry in entries[entries.index(last) + 1 :]:
                if entry in main or entry != end + 1:
                    break
                end = entry  # a part listed right under the last entry found ("Darzee's Chant")
            titles = frozenset(_entry_key(lines[entry]) for entry in main) - {""}
            found.append(_Contents(heading, entries[0], end, titles))
            headings.update(named.values())
    return found, headings


def _title_entries(lines: Sequence[str], heading: int, stop: int, listed: set[int]) -> list[int]:
    """The lines of a list of titles under a "Contents" line (see :func:`_contents_of_titles`)."""
    entries: list[int] = []
    blanks = 0
    for index in range(heading + 1, stop):
        stripped = lines[index].strip()
        if not stripped:
            blanks += 1
            if entries and blanks >= 2:
                break
            continue
        if (
            index in listed
            or len(stripped) > _MAX_CHAPTER_LINE
            or (entries and _title_key(stripped) == _title_key(lines[entries[0]]))
        ):
            break
        blanks = 0
        entries.append(index)
    return entries


def _main_entries(lines: Sequence[str], entries: Sequence[int]) -> list[int]:
    """The entries of a list of titles that aren't part of the one above them: all but those
    indented further than most of them ("1. HOW THEY WENT TO THE MOUNTAINS" under "THE
    ADVENTURES OF CHANTICLEER AND PARTLET"). A list whose entries are mostly indented each
    their own way (centred) has no parts."""
    indents = [len(text) - len(text.lstrip()) for text in (lines[e].expandtabs() for e in entries)]
    common, count = Counter(indents).most_common(1)[0]
    if count * 2 < len(entries):
        return list(entries)
    return [entry for entry, indent in zip(entries, indents, strict=True) if indent <= common]


def _named_headings(
    lines: Sequence[str], entries: Sequence[int], where: range, listed: set[int]
) -> dict[int, int]:
    """The heading each contents entry names, found in order among the lines ``where``: the
    first one after the heading of the entry before (see :func:`_contents_of_titles`). A
    heading in quotation marks (The Jungle Book's "“Tiger! Tiger!”") only stands for an entry
    in them too, so "“Grace!”" said in a story isn't the heading of a story called "Grace"."""
    plain: dict[str, list[int]] = {}  # each title's lines, in order
    quoted: dict[str, list[int]] = {}  # the same, for lines that open with a quotation mark
    for index in where:
        stripped = lines[index].strip()
        if (
            stripped
            and index not in listed
            and len(stripped) <= _MAX_CHAPTER_LINE
            and _blank(lines, index - 1)
            and _blank(lines, index + 1)
            and not next((c for c in stripped if c.isalpha()), "a").islower()
        ):
            titles = quoted if stripped[0] in _OPENING_QUOTES else plain
            titles.setdefault(_title_key(stripped), []).append(index)
    named: dict[int, int] = {}
    after = where.start - 1
    for entry in entries:
        stripped = lines[entry].strip()
        keys = {_title_key(stripped), _entry_key(stripped)} - {""}
        pools = (plain, quoted) if stripped[0] in _OPENING_QUOTES else (plain,)
        places = [
            found[position]
            for pool in pools
            for key in keys
            if (found := pool.get(key))
            and (position := bisect.bisect_right(found, after)) < len(found)
        ]
        if places:
            named[entry] = after = min(places)
    return named


def _section_title(
    lines: Sequence[str], found: _Contents, taken: set[int], book_title: str
) -> int | None:
    """The line that titles the text between a list of titles (``found``) and the first title
    it names, if one does: a short line standing alone that opens it, with more text after it
    before the next heading or list (``taken``). Hamlet's "Dramatis Personæ" titles its cast,
    as the play's EPUB titles the section. A line that says one of the list's titles needs no
    blank line under it ("THE SHEPHERD" over "(From the Engraved Plate)", a first poem whose
    heading wasn't found as one). A line that opens with a quotation mark or a bracket (an
    epigraph, an "[Illustration]") doesn't title it.

    The title is only a guess, so it's never one that could get the section skipped by
    itself: one cleanup takes for front or back matter ("Copyright, 1905, by Charles
    Scribner's Sons" over a long preface), or one that looks numbered ("I."), which would
    change how cleanup looks for front and back matter in the whole book.
    """
    first = next((i for i in range(found.last + 1, len(lines)) if lines[i].strip()), None)
    if first is None or first in taken or not _blank(lines, first - 1):
        return None  # nothing, or more of the list, or of what's under it
    title = normalize_whitespace(_without_markup(lines[first]))
    if not _blank(lines, first + 1) and _entry_key(title) not in found.titles:
        return None
    if (
        len(title) > _MAX_CHAPTER_LINE
        or not title[:1].isupper()
        or skippable_by_title(title, book_title)
        or is_numbered_chapter(title)
    ):
        return None
    after = next((i for i in range(first + 1, len(lines)) if lines[i].strip()), None)
    return first if after is not None and after not in taken else None


def _starts_named_section(line: str, book_title: str) -> bool:
    """Whether a heading a contents list names starts a section of its own. Not when its
    title has a word that cleanup can take for front or back matter by, without being only
    the name of such matter ("The Law of Copyright", "Books by the Fire", "An Excerpt from
    My Diary"): near the start or the end of the book, cleanup could skip that story whole
    by its title. It stays in the section before, as on a line of its own. A title that is
    only such a name ("INDEX", "DEDICATION") is the section it names."""
    title = normalize_whitespace(_without_markup(line))
    return not skippable_by_title(title, book_title) or is_matter_name(title, book_title)


def _entry_key(text: str) -> str:
    """A contents entry as :func:`_title_key` gives it, without a page number after it."""
    return _title_key(_PAGE_NUMBER.sub("", text.strip()))


def _title_key(text: str) -> str:
    """A title as a contents entry and its heading are compared: its words and numbers, in
    lowercase ("Dr. Lanyon's Narrative" is "dr lanyon s narrative")."""
    return " ".join(_TITLE_WORD.findall(text.casefold()))
