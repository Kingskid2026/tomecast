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
  heading, however it starts, and nor is a long one that starts a paragraph of several lines.
  "IV. A TITLE" (a capital roman numeral, a full stop and a capitalised title) counts when at
  least two such lines stand between blank lines. Bare capital roman numerals ("XII") on a
  line of their own count too, when at least two of them appear and no other chapter lines do.
- **Contents:** a table of contents is a run of headings close together (blank lines between
  them, or the rest of a title too long for one line) that each name a heading found again
  further on; it ends where the headings start naming the same ones again (the real
  "CHAPTER I."). A heading with nothing but blank lines before the next one of its kind (its
  chapter would be empty), or on the line right after one of its kind, is listed too. A
  list starts no chapters: it's kept as one paragraph, in a chapter of its own titled by its
  "Contents" line (if it has one), so cleanup can flag it.
- **Paragraphs:** blank lines separate paragraphs, and lines wrapped inside a paragraph are
  joined, rejoining words hyphenated at line ends ("pen-" + "nies"). A file with no chapter
  lines is one chapter, titled by the book's title.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from tomecast.book import Book
from tomecast.chunking import normalize_whitespace
from tomecast.cleanup import join_lines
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
# How many short lines ("ETYMOLOGY.") may stand between a "Contents" line and its list.
_MAX_CONTENTS_LEAD = 5
# The most lines cleanup.join_lines is given at once: it slows down with the square of the
# lines, and a real paragraph is far shorter (see _join_wrapped).
_MAX_JOINED_LINES = 200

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
    events = _events(text, book_title)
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
    ``heading`` is its "Contents" line, which titles a chapter of its own, if it has one."""

    heading: int | None
    first: int
    last: int


def _events(text: str, book_title: str) -> list[Event]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n").split("\n")
    headings = _headings(lines)
    contents = _contents_lists(lines, headings)
    listed = {i for found in contents for i in range(found.first, found.last + 1)}
    chapter_lines = set(headings) - listed or _bare_roman_lines(lines) - listed
    # Only a book with chapters has a story to tell its contents apart from.
    titled = {found.heading for found in contents if chapter_lines and found.heading is not None}
    lists = {found.first: found for found in contents}
    ends = {found.last: found for found in contents}

    events: list[Event] = []
    paragraph: list[str] = []

    def end_paragraph() -> None:
        joined = normalize_whitespace(_join_wrapped(paragraph))
        paragraph.clear()
        if joined:
            events.append(Block(joined))

    for i, line in enumerate(lines):
        if i in chapter_lines or i in titled:
            end_paragraph()
            events.append(ChapterStart(normalize_whitespace(line)))
        elif i in listed:  # blank lines inside a contents list don't end it
            if i in lists:
                end_paragraph()
            if line.strip():
                paragraph.append(line)
            if i in ends:
                end_paragraph()
                if ends[i].heading in titled:  # what follows the list isn't part of it
                    events.append(ChapterStart(""))
        elif line.strip():
            paragraph.append(line)
        else:
            end_paragraph()
    end_paragraph()
    if not chapter_lines and any(isinstance(event, Block) for event in events):
        events.insert(0, ChapterStart(book_title))
    return events


def _join_wrapped(lines: Sequence[str]) -> str:
    """The lines of a paragraph joined by :func:`tomecast.cleanup.join_lines`, which rejoins
    words hyphenated at line ends ("pen-" + "nies" is "pennies").

    ``join_lines`` builds its text a line at a time, which gets slow for a paragraph of
    thousands of lines (a file with no blank lines is one paragraph). So a long paragraph is
    given to it a few lines at a time: just the lines around each break where it does more
    than add a space (after a hyphen or a dash), and the rest are joined with spaces, as it
    would join them. (After a line that is only a dash, a space may differ. No text does.)
    """
    if len(lines) <= _MAX_JOINED_LINES:
        return join_lines(lines)
    pieces: list[str] = []
    group: list[str] = []  # lines that join_lines joins without a space
    for line in lines:
        before = group[-2:]
        if group and (
            len(group) >= _MAX_JOINED_LINES
            or join_lines((*before, line)) == f"{join_lines(before)} {join_lines((line,))}"
        ):
            pieces.append(join_lines(group))
            group = []
        group.append(line)
    if group:
        pieces.append(join_lines(group))
    return " ".join(pieces)


def _blank(lines: Sequence[str], index: int) -> bool:
    """Whether a line is blank, or is past either end of the file."""
    return not 0 <= index < len(lines) or not lines[index].strip()


def _headings(lines: Sequence[str]) -> dict[int, _Heading]:
    """The lines that are headings ("Chapter 12", "IV. A TITLE"), by line index.

    A heading needs a blank line (or the file's edge) before it, or must be short with a blank
    line after it: a line inside a paragraph is never a heading, however it starts. A long one
    with text right after it is the first line of a paragraph, unless that text is only a line
    or two (the rest of a title too long for one line). Headings on lines next to each other
    (a contents list) are taken together, as one. "IV. A TITLE" needs blank lines on both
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
            stands_alone = after or short or _ends_soon(lines, group[-1] + 1)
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


def _ends_soon(lines: Sequence[str], start: int) -> bool:
    """Whether the text from line ``start`` is at most two lines before a blank line."""
    return any(_blank(lines, index) for index in range(start, start + 3))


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

    A contents list is two or more headings close together (only blank lines between them,
    or a line or two of a title too long for one line) that each name a heading found again
    further on. It ends where the headings start naming the same ones again: the real
    "CHAPTER I." right after the list. A heading with only blank lines between it and the
    next heading of its kind (its chapter would be empty), or on the line right after one of
    its kind, is listed too, even if the book doesn't name it again.
    """
    order = sorted(headings)
    named_later = _named_later(order, headings)
    listed: set[int] = set()
    for run in _runs_of_headings(lines, order, loose=True):
        first = headings[run[0]]
        end = next((k for k in range(1, len(run)) if headings[run[k]].names_same(first)), len(run))
        if end >= 2 and all(index in named_later for index in run[:end]):
            listed.update(run[:end])
    for run in _runs_of_headings(lines, order, loose=False):
        for index, after in itertools.pairwise(run):
            if headings[index].kind == headings[after].kind:
                listed.add(index)
                if after == index + 1:
                    listed.add(after)
    found: list[_Contents] = []
    for run in _runs_of_headings(lines, order, loose=True):
        for is_listed, group in itertools.groupby(run, key=listed.__contains__):
            if is_listed:
                entries = list(group)
                found.append(_contents_around(lines, headings, entries[0], entries[-1]))
    return found


def _named_later(order: Sequence[int], headings: dict[int, _Heading]) -> set[int]:
    """The headings (line indices, in ``order``) that a heading further on names again."""
    later_kinds: set[tuple[str, str]] = set()  # (kind, number) of the headings after this one
    later_numbers: set[str] = set()
    found: set[int] = set()
    for index in reversed(order):
        heading = headings[index]
        if (
            (heading.kind, heading.number) in later_kinds
            or ("", heading.number) in later_kinds
            or (not heading.kind and heading.number in later_numbers)
        ):
            found.add(index)
        later_kinds.add((heading.kind, heading.number))
        later_numbers.add(heading.number)
    return found


def _runs_of_headings(
    lines: Sequence[str], order: Sequence[int], *, loose: bool
) -> Iterator[list[int]]:
    """Split headings (sorted line indices) into runs with only blank lines between them, or
    if ``loose``, also up to two short lines (the rest of a title too long for one line)."""
    allowed = 2 if loose else 0
    run: list[int] = []
    for index in order:
        if run and not _only_short_lines(lines, run[-1] + 1, index, allowed):
            yield run
            run = []
        run.append(index)
    if run:
        yield run


def _only_short_lines(lines: Sequence[str], start: int, stop: int, allowed: int) -> bool:
    """Whether ``lines[start:stop]`` has at most ``allowed`` lines that aren't blank, all short."""
    seen = 0
    for index in range(start, stop):
        stripped = lines[index].strip()
        if stripped:
            seen += 1
            if seen > allowed or len(stripped) > _SHORT_LINE:
                return False
    return True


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
