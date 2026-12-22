"""Read plain-text books (``.txt``) into a :class:`~tomecast.book.Book`.

Plain text has no structure, so this reader finds it:

- **Encoding:** a byte-order mark wins, then UTF-16 spotted by its NUL bytes, then UTF-8 (with
  any stray bytes in mostly-UTF-8 text read as Windows-1252), then Windows-1252, which accepts
  every byte, so decoding never fails (see :mod:`tomecast.readers._decoding`). A file full of
  control characters is binary, not text, and is refused. Characters that are never read, like
  NUL, are removed. Text saved from a terminal loses its formatting: colour codes go whole, and
  a letter overstruck with a backspace (underlined or bold) is read once.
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
import itertools
import re
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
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
from tomecast.readers._decoding import decode_text, readable_text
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

# Line ends joined to the next line without a space, as cleanup.join_lines joins them.
_HYPHENS = ("-", "\u2010")
_SOFT_HYPHEN = "\u00ad"
_DASHES = ("\u2014", "\u2013", "/")
_WORD = re.compile(r"[^\W\d_]+")
_LAST_WORD = re.compile(r"[^\W\d_]+$")
_FIRST_WORD = re.compile(r"[^\W\d_]+")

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
# The marks a quoted line starts with (">", or "> >" and ">>" for a quote in a quote), and one
# mark with the space around it. After them, a line of a letter goes on with a word, or with the
# number of a list or a verse and a word ("> 1. The ship", "> 3:16 For God so loved").
_QUOTE_MARKS = re.compile(r"(?P<marks>[ \t]*>(?:[ \t]?>)*)(?P<text>.*)")
_WRAPPED_LINE = 40  # a line of wrapped prose is at least this long, and an item of a list seldom
_QUOTE_MARK = re.compile(r"[ \t]*>[ \t]?")
_STARTS_WITH_A_WORD = re.compile(
    r"[\s\"'(\[*_\u201c\u2018\u00ab-]*"
    r"(?:(?:(?:\d{1,4}|[a-z])[.)]|\d{1,3}:\d{1,3}(?=\s+[\"'(\u201c\u2018]?[A-Z]))"
    r"\s+[\"'(\u201c\u2018]*)?(?:[^\W\d_]{2}|[AIOa]\s)"
)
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
    """Decode bytes to text, never failing on odd encodings or stray bytes, but refusing binary
    files. Characters that are never read aloud, like NUL, are removed."""
    text = decode_text(data)
    sample = text[:_SNIFF_CHARACTERS]
    if len(_BINARY_CONTROLS.findall(sample)) > len(sample) * _MAX_CONTROL_RATIO:
        raise InvalidEbookError(f"{name} isn't a text file: it looks like binary data")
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
    headings = _headings(lines)
    contents = _contents_lists(lines, headings)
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
    """A paragraph's lines without the ">" that starts each line of a quoted block, as plain-text
    letters and postings mark one ("> Dear Anna," / "> I am well."). Only here are the marks
    plain to see: once the lines are joined, "> the ship had > 5 men aboard" may as well be
    "more than five men", and text prep says a ">" before a number as "greater than".

    A mark goes only where the line above or below has it too, so a comparison wrapped to the
    start of a line stays. It goes only from a block that starts with a word, or most of whose
    lines go on with one: in a list of limits ("> 65 years" / "> 75 years") each ">" means
    something. Half of the lines will do in a paragraph that starts with a line as long as
    wrapped prose has ("> 5 men were lost in the storm of that year, and" / "> nobody knew").
    Nothing but marks goes, so no word can be lost.
    """
    marks = [_QUOTE_MARKS.match(line) for line in lines]
    depths = [0 if found is None else found["marks"].count(">") for found in marks]
    unmarked = list(lines)
    start = 0
    while start < len(lines):
        end = start
        while end < len(lines) and depths[end]:
            end += 1
        block = range(start, end)
        texts = [found["text"] for found in marks[start:end] if found is not None]
        words = [_goes_on_with_a_word(text) for text in texts if text.strip()]
        wrapped = start == 0 and len(lines[0]) >= _WRAPPED_LINE
        if len(block) > 1 and (words[:1] == [True] or 2 * sum(words) + wrapped > len(words)):
            for i in block:
                shared = max(depths[j] for j in (i - 1, i + 1) if j in block)
                unmarked[i] = _QUOTE_MARK.sub("", lines[i], count=min(depths[i], shared))
        start = max(end, start + 1)
    return unmarked


def _goes_on_with_a_word(text: str) -> bool:
    return _STARTS_WITH_A_WORD.match(text) is not None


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
        stripped = line.strip()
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


def _contents_lists(lines: Sequence[str], headings: dict[int, _Heading]) -> list[_Contents]:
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
    """
    order = sorted(headings)
    found: list[_Contents] = []
    after = _Names()  # the headings after the run being looked at
    for run in reversed(list(_runs_of_headings(lines, order))):
        start = _story_start(lines, run, headings)
        entries = run[:start]
        if (
            len(entries) >= 2
            and len({headings[index].kind for index in entries}) < len(entries)
            and (start < len(run) or all(headings[index] in after for index in entries))
        ):
            stop = run[start] if start < len(run) else None
            last = _end_of_entry(lines, entries[-1], stop)
            found.append(_contents_around(lines, headings, entries[0], last))
        else:
            listed = _empty_chapters(lines, run, headings)
            for is_listed, group in itertools.groupby(
                enumerate(run), key=lambda item: item[1] in listed
            ):
                if is_listed:
                    places = [place for place, _ in group]
                    stop = run[places[-1] + 1] if places[-1] + 1 < len(run) else None
                    last = _end_of_entry(lines, run[places[-1]], stop)
                    found.append(_contents_around(lines, headings, run[places[0]], last))
        for index in run:
            after.add(headings[index])
    found.reverse()
    return found


class _Names:
    """What a set of headings name, to look up whether one of them names the same as another."""

    def __init__(self) -> None:
        self._named: set[tuple[str, str]] = set()  # (kind, number)
        self._numbers: set[str] = set()

    def add(self, heading: _Heading) -> None:
        self._named.add((heading.kind, heading.number))
        self._numbers.add(heading.number)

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


def _empty_chapters(
    lines: Sequence[str], run: Sequence[int], headings: dict[int, _Heading]
) -> set[int]:
    """The headings in a run that would start empty chapters: with only blank lines between
    one and the next of its kind, or on the line right after one of its kind. The last of
    three or more of one kind with only blank lines between them is listed with them."""
    listed: set[int] = set()
    for group in _split_at_text(lines, run):
        for index, after in itertools.pairwise(group):
            if headings[index].kind == headings[after].kind:
                listed.add(index)
                if after == index + 1:
                    listed.add(after)
        last = headings[group[-1]].kind
        if len(group) >= 3 and all(headings[index].kind == last for index in group[-3:]):
            listed.add(group[-1])
    return listed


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


def _bare_roman_lines(lines: list[str]) -> set[int]:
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
