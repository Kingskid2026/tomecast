"""Cleanup: read the book, not the page.

:func:`clean` turns a book as its reader found it into the text that should be spoken. Each
rule is a named switch in :class:`CleanupOptions` with a sensible default, and everything a
rule removes is logged in :attr:`CleanupResult.removed`, so a test (and later the window) can
show exactly what was left out and why.

The rules (see "Cleanup" in docs/architecture.md):

``page-numbers``
    Page numbers and running headers and footers: a line on its own at the top or bottom of
    a page that is a page number ("12", "xiv", "Page 12 of 300"), or whose text (with digits
    ignored) recurs in the same place on several pages. Only for books with pages (PDF).
``footnote-markers``
    Superscript footnote markers ("Della¹ counted" reads "Della counted").
``footnotes``
    Footnote text: dropped (the default), read at the end of its chapter, or kept where
    it was printed. A chapter that is nothing but notes (an "Endnotes" section) is dropped
    whole, title and all, when its notes are, unless its title refers to a note.
``links``
    Web addresses and email addresses.
``captions``
    Figure captions ("Figure 3: …", "Fig. 3.", "[Illustration: …]").
``tables``
    Tables, which make no sense read aloud row by row.
Front and back matter (:class:`Matter`), each its own switch
    Copyright page, contents, index, "Also by" lists, next-book previews, and other front
    matter (title page, dedication, short opening sections). These are whole sections: they
    stay in the book, flagged, and are left out of the audiobook by
    :attr:`CleanupResult.kept`, so the window can still list them.

Layout repair isn't a switch: words hyphenated at line ends are rejoined, and a paragraph
broken by a page or column break is put back together. Like every part of Tomecast, cleanup
never drops body text by accident: tests check that every sentence of the body survives.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from tomecast.book import (
    MARKER_END,
    MARKER_START,
    Band,
    Block,
    Book,
    Chapter,
    RawChapter,
    Role,
)

# --- Options and results ---------------------------------------------------------------------


class Matter(StrEnum):
    """A kind of front or back matter: a section that isn't the story."""

    FRONT = "front"  # title page, dedication, edition notes, short opening sections
    COPYRIGHT = "copyright"
    CONTENTS = "contents"
    INDEX = "index"
    ALSO_BY = "also-by"  # "Also by the author"
    PREVIEW = "preview"  # "Read on for an excerpt from…": the next book's opening


Footnotes = Literal["drop", "end", "keep"]


@dataclass(frozen=True, slots=True)
class CleanupOptions:
    """The cleanup switches. The defaults are what most listeners want."""

    page_numbers: bool = True  # remove page numbers and running headers and footers
    footnote_markers: bool = True  # remove superscript footnote markers
    footnotes: Footnotes = "drop"  # footnote text: "drop", read at chapter "end", or "keep"
    links: bool = True  # remove web and email addresses
    captions: bool = True  # remove figure captions
    tables: bool = True  # skip tables
    skip: frozenset[Matter] = frozenset(Matter)  # the front and back matter to leave out

    @classmethod
    def keep_everything(cls) -> CleanupOptions:
        """Every switch off: only layout repair (hyphens, paragraphs over page breaks)."""
        return cls(
            page_numbers=False, footnote_markers=False, footnotes="keep", links=False,
            captions=False, tables=False, skip=frozenset(),
        )  # fmt: skip


RULES: dict[str, str] = {
    "page-numbers": "page numbers and running headers and footers",
    "footnote-markers": "footnote markers",
    "footnotes": "footnote text",
    "links": "web and email addresses",
    "captions": "figure captions",
    "tables": "tables",
    Matter.FRONT: "front matter",
    Matter.COPYRIGHT: "copyright page",
    Matter.CONTENTS: "table of contents",
    Matter.INDEX: "index",
    Matter.ALSO_BY: '"Also by" list',
    Matter.PREVIEW: "preview of another book",
}
"""Every rule's name (as used in :attr:`Removal.rule`) and what it removes, for people."""


@dataclass(frozen=True, slots=True)
class Removal:
    """One thing a rule left out."""

    rule: str  # a key of RULES
    text: str
    chapter: int | None  # the index of the chapter it was in, or None if nothing of it is left
    page: int | None = None  # the page it was on (0-based), for books with pages


@dataclass(frozen=True, slots=True)
class CleanupResult:
    """The cleaned book, which sections are front or back matter, and what was removed."""

    book: Book
    matter: tuple[Matter | None, ...]  # one per chapter of ``book``
    skipped: frozenset[int]  # chapters left out: their kind of matter is switched off
    removed: tuple[Removal, ...] = field(default=())

    @property
    def kept(self) -> list[int]:
        """The indices of the chapters to voice, in order."""
        return [i for i in range(len(self.book.chapters)) if i not in self.skipped]

    def summary(self) -> list[str]:
        """One line per rule that removed something: ``"page numbers and running headers and
        footers: 24"``, in the order the rules first removed something."""
        counts: dict[str, int] = {}
        for removal in self.removed:
            counts[removal.rule] = counts.get(removal.rule, 0) + 1
        return [f"{RULES.get(rule, rule)}: {count}" for rule, count in counts.items()]


# --- Cleaning --------------------------------------------------------------------------------


def clean(book: Book, options: CleanupOptions | None = None) -> CleanupResult:
    """Apply the cleanup rules to ``book`` (see the module docstring).

    Books whose reader recorded a layout (``book.raw``) are rebuilt from it. Others are
    cleaned paragraph by paragraph, and their sections checked for front and back matter.
    """
    options = options if options is not None else CleanupOptions()
    raw = book.raw or tuple(
        RawChapter(chapter.title, tuple(Block((paragraph,)) for paragraph in chapter.paragraphs))
        for chapter in book.chapters
    )
    furniture = _find_furniture(raw)
    chapters: list[Chapter] = []
    # Each chapter's own text and lines, without its footnotes: what front and back matter
    # are judged on, so a note ("Boswell, Life of Johnson, vol. ii, p. 41") can't make a
    # chapter look like a contents page or an index, whatever the footnote switch says.
    own_texts: list[Chapter] = []
    chapter_lines: list[list[str]] = []
    index_lines: list[list[str]] = []
    removed: list[Removal] = []
    for raw_index, raw_chapter in enumerate(raw):
        log: list[tuple[str, str, int | None]] = []
        cleaned_chapter = _clean_chapter(raw_chapter, raw_index, furniture, options, log)
        index = len(chapters) if cleaned_chapter is not None else None
        removed.extend(Removal(rule, text, index, page) for rule, text, page in log)
        if cleaned_chapter is not None:
            chapter, own_text, lines, listed = cleaned_chapter
            chapters.append(chapter)
            own_texts.append(own_text)
            chapter_lines.append(lines)
            index_lines.append(listed)

    cleaned = Book(
        title=book.title,
        authors=book.authors,
        language=book.language,
        chapters=tuple(chapters),
        cover=book.cover,
        raw=book.raw,
        warnings=book.warnings,
    )
    matter = _find_matter(own_texts, book.title, chapter_lines, index_lines, authors=book.authors)
    skipped = frozenset(i for i, kind in enumerate(matter) if kind in options.skip)
    for index in sorted(skipped):
        kind = matter[index]
        assert kind is not None
        removed.append(Removal(kind, _section_name(chapters[index]), index))
    return CleanupResult(cleaned, matter, skipped, tuple(removed))


def find_matter(book: Book) -> tuple[Matter | None, ...]:
    """Which of ``book``'s chapters are front or back matter (see :class:`Matter`)."""
    lines = [list(chapter.paragraphs) for chapter in book.chapters]
    return _find_matter(book.chapters, book.title, lines, authors=book.authors)


_Log = list[tuple[str, str, int | None]]  # (rule, text, page)
# A cleaned chapter, the same chapter without its footnotes, its lines as printed without
# its footnotes (or its page furniture, when that's removed), and those of the lines that a
# layout model marked as a contents list or index.
_Cleaned = tuple[Chapter, Chapter, list[str], list[str]]


def _clean_chapter(
    raw: RawChapter,
    raw_index: int,
    furniture: set[tuple[int, int]],
    options: CleanupOptions,
    log: _Log,
) -> _Cleaned | None:
    """Clean one chapter. Returns None if nothing of it is left (see :data:`_Cleaned`)."""
    flow: list[Block] = []
    notes: list[Block] = []
    lines: list[str] = []
    listed: list[str] = []
    for block_index, block in enumerate(raw.blocks):
        text = join_lines(block.lines)
        if (raw_index, block_index) in furniture and options.page_numbers:
            log.append(("page-numbers", _plain(text), block.page))
            continue
        if block.role is not Role.FOOTNOTE:
            lines.extend(block.lines)
            if block.document_index:
                listed.extend(block.lines)
        if block.role is Role.TABLE and options.tables:
            log.append(("tables", _plain(" / ".join(block.lines)), block.page))
            continue
        is_figure_text = block.role is Role.CAPTION or (
            block.role is Role.BODY and is_caption(text)
        )
        if is_figure_text and options.captions:
            log.append(("captions", _plain(text), block.page))
            continue
        if block.role is Role.FOOTNOTE and options.footnotes != "keep":
            notes.append(block)
            continue
        flow.append(block)

    paragraphs: list[str] = []
    own_text: list[str] = []  # the paragraphs that aren't footnotes
    for block in _join_fragments(flow):
        rows = block.lines if block.role is Role.TABLE else (join_lines(block.lines),)
        for row in rows:
            paragraph = _finish(row, options, log, block.page)
            if paragraph:
                paragraphs.append(paragraph)
                if block.role is not Role.FOOTNOTE:
                    own_text.append(paragraph)
    for note in _join_fragments(notes):
        text = join_lines(note.lines)
        if options.footnote_markers:
            text = _strip_note_label(text)
        if options.footnotes == "end":
            paragraph = _finish(text, options, log, note.page)
            if paragraph:
                paragraphs.append(paragraph)
        else:
            log.append(("footnotes", _plain(text), note.page))

    title = _finish(raw.title, options, [], None, links=False)
    if title and not paragraphs and _only_notes(raw) and options.footnotes == "drop":
        # A section of nothing but notes (an "Endnotes" chapter) goes with its notes, so its
        # title isn't read on its own.
        log.append(("footnotes", _plain(title), None))
        return None
    if not title and not paragraphs:
        return None
    return Chapter(title, tuple(paragraphs)), Chapter(title, tuple(own_text)), lines, listed


def _only_notes(raw: RawChapter) -> bool:
    """Return whether a chapter is a section of notes: it has text, all of it footnotes.

    A title with a note reference in it ("Part One¹") isn't a notes section's title: it heads
    a chapter with no text of its own, followed only by the note on the title.
    """
    return (
        bool(raw.blocks)
        and all(block.role is Role.FOOTNOTE for block in raw.blocks)
        and MARKER_START not in raw.title
    )


# --- Page furniture ----------------------------------------------------------------------------

# "12", "xiv", "- 12 -", "Page 12", "Page 12 of 300", "[12]".
_PAGE_NUMBER = re.compile(
    r"^[\s\-\u2013\u2014(\[|]*(?:page\s+)?(?:\d{1,5}|[ivxlcdm]{1,8})(?:\s+of\s+\d{1,5})?"
    r"[\s\-\u2013\u2014)\]|]*$",
    re.IGNORECASE,
)
_ROMAN_WORD = re.compile(r"\b[ivxlcdm]+\b")
_NON_WORD = re.compile(r"[\W_]+")


def is_page_number(text: str) -> bool:
    """Whether a line is just a page number: "12", "xiv", "Page 12 of 300", "- 12 -"."""
    return bool(_PAGE_NUMBER.match(_plain(text)))


def _furniture_key(text: str) -> str:
    """The text with numbers (digits or roman), case and punctuation ignored, so "12 THE
    GIFT" on a left-hand page and "THE GIFT 13" on a right-hand one are the same header."""
    folded = re.sub(r"\d+", " ", _plain(text).casefold())
    folded = _ROMAN_WORD.sub(" ", folded)
    return " ".join(_NON_WORD.sub(" ", folded).split())


def _find_furniture(raw: Sequence[RawChapter]) -> set[tuple[int, int]]:
    """Find page numbers and running headers and footers, as (chapter, block) indices.

    Only blocks the reader found on their own at the top or bottom of a page count. A block
    is furniture if it's a page number, or if its text (digits ignored) is in the same band
    on at least three pages (two, in a book of four pages or fewer), or if a layout model
    marked it as a page header or footer (:attr:`Block.furniture`).
    """
    pages_by_key: dict[tuple[Band, str], set[int]] = {}
    candidates: list[tuple[int, int, Band, str, str]] = []
    marked: set[tuple[int, int]] = set()  # page headers and footers a layout model found
    pages: set[int] = set()
    for chapter_index, chapter in enumerate(raw):
        for block_index, block in enumerate(chapter.blocks):
            if block.page is not None:
                pages.add(block.page)
            if block.furniture:
                marked.add((chapter_index, block_index))
                continue
            if block.band is None or block.page is None or block.role is not Role.BODY:
                continue
            text = join_lines(block.lines)
            key = _furniture_key(text)
            pages_by_key.setdefault((block.band, key), set()).add(block.page)
            candidates.append((chapter_index, block_index, block.band, key, text))
    repeats = 2 if len(pages) <= 4 else 3
    return marked | {
        (chapter_index, block_index)
        for chapter_index, block_index, band, key, text in candidates
        if is_page_number(text) or (key and len(pages_by_key[(band, key)]) >= repeats)
    }


# --- Joining lines and blocks ---------------------------------------------------------------

_HYPHENS = ("-", "\u2010")
_SOFT_HYPHEN = "\u00ad"
# Words that keep their hyphen when a line breaks after it: "twenty-/one", "self-/made".
_KEEP_HYPHEN_AFTER = frozenset(
    {
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
        "self", "well", "half", "ill", "all", "great", "long", "short", "old", "new",
        "non", "pre", "post", "anti", "semi", "quasi", "ex", "co", "vice", "mid", "low", "high",
    }
)  # fmt: skip
_LAST_WORD = re.compile(r"([^\W\d_]+)$")
# A sentence (or clause) is over: ". ! ? … :" maybe followed by closing quotes or brackets.
_ENDS_SENTENCE = re.compile(r"[.!?\u2026:][\"'\u201d\u2019)\]]*$")


def _starts_lowercase(text: str) -> bool:
    """Whether the first letter of ``text`` (after quotes and the like) is lowercase."""
    for character in text:
        if character.isalpha():
            return character.islower()
        if character.isdigit():
            return False
    return False


def join_lines(lines: Iterable[str]) -> str:
    """Join printed lines into one paragraph, rejoining words hyphenated at line ends.

    ``"pen-"`` + ``"nies"`` becomes ``"pennies"``, but a hyphen before a capital (``"Anglo-"``
    + ``"Saxon"``) or after a word like "twenty" or "self" is kept. A soft hyphen always
    goes, and a line ending in a dash is joined without a space.
    """
    text = ""
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if not text:
            text = line
        elif text.endswith(_SOFT_HYPHEN):
            text = text[:-1] + line
        elif text.endswith(_HYPHENS) and len(text) > 1 and not text[-2].isspace():
            word = _LAST_WORD.search(text[:-1])
            keep = word is None or word.group(1).casefold() in _KEEP_HYPHEN_AFTER
            if text[-2].isalpha() and line[0].isalpha() and line[0].islower() and not keep:
                text = text[:-1] + line  # "pen-" + "nies"
            else:
                text = text + line  # "Anglo-" + "Saxon", "1-" + "12"
        elif text.endswith(("\u2014", "\u2013", "/")):
            text = text + line
        else:
            text = f"{text} {line}"
    return text.replace(_SOFT_HYPHEN, "")


def _join_fragments(blocks: Sequence[Block]) -> list[Block]:
    """Put back together paragraphs that a page or column break split into two blocks.

    A block that ``continues`` (it starts flush at the top of a column, or in lowercase)
    joins the body block before it, unless that one ended a sentence and this one starts a
    new one. Headings, headers and footers never join.
    """
    result: list[Block] = []
    for block in blocks:
        previous = result[-1] if result else None
        if (
            previous is not None
            and block.continues
            and block.role is previous.role
            and block.role in (Role.BODY, Role.FOOTNOTE)
            and previous.band is None
            and block.band is None
            and carries_on(previous.lines, block.lines)
        ):
            result[-1] = Block(
                (*previous.lines, *block.lines),
                previous.role,
                previous.page,
                None,
                previous.continues,
            )
        else:
            result.append(block)
    return result


def carries_on(before: Sequence[str], after: Sequence[str]) -> bool:
    """Whether the lines ``after`` may carry on the text of the lines ``before``: its last
    line ends in a hyphen or a dash, or doesn't end a sentence, or ``after`` starts in
    lowercase."""
    last = _plain(before[-1]).rstrip() if before else ""
    first = after[0].lstrip() if after else ""
    if not last or not first:
        return False
    if last.endswith((*_HYPHENS, _SOFT_HYPHEN, "\u2014", "\u2013")):
        return True
    return _starts_lowercase(first) or not _ENDS_SENTENCE.search(last)


# --- Paragraph text: markers, links, captions -------------------------------------------------

_MARKER = re.compile(f"{MARKER_START}([^{MARKER_END}]*){MARKER_END}")
_STRAY_MARKS = re.compile(f"[{MARKER_START}{MARKER_END}]")
# A footnote's own label at its start: a marker, "1", "1.", "12)", "*", "†".
_NOTE_LABEL = re.compile(
    rf"^\s*(?:{MARKER_START}[^{MARKER_END}]*{MARKER_END}|\d{{1,3}}[.)]?|[*\u2020\u2021\u00a7\u00b6#]+)\s*"
)
_TLD = r"(?:com|org|net|edu|gov|int|mil|info|biz|io|co|uk|us|ca|au|de|fr|eu)"
# The rest of an address. It ends at a space, a quote, a dash ("www.census.gov—and", or
# "www.census.gov--and" where a plain-text book types its dashes), an ellipsis ("…" or
# "...") or a closing bracket it didn't open. A bracketed part ("a(1)") stays in it, unless a
# letter comes straight after the bracket ("a(1)and"). The "xn--" of a punycode domain name
# isn't a dash. The dashes are the em and en dashes, the horizontal bar some translations
# use, the figure dash and the minus sign.
_URL_DASHES = r"\u2014\u2013\u2015\u2012\u2212"
_URL_CHARACTER = (
    rf"[^\s<>\"\u201c\u201d()\[\]{{}}{_URL_DASHES}\u2026.-]|\.(?!\.\.)|-(?!-)|(?<=\bxn)--"
)
_URL_INSIDE = rf"[^\s<>\"\u201c\u201d()\[\]{{}}{_URL_DASHES}\u2026]*"
_URL_BRACKETS = rf"\({_URL_INSIDE}\)|\[{_URL_INSIDE}\]|\{{{_URL_INSIDE}\}}"
_URL_TAIL = rf"(?:{_URL_CHARACTER}|(?:{_URL_BRACKETS})(?![^\W\d_]))*(?:{_URL_BRACKETS})?"
# A query that a line break split from its address after "?" or "&" ("title=...").
_QUERY_WRAP = rf"(?:(?<=[?&])\s+[\w.~%+-]+={_URL_TAIL})*"
_URL = re.compile(
    rf"(?:\b(?:https?|ftp)://|\bwww\.)(?={_URL_CHARACTER}|[(\[{{]){_URL_TAIL}{_QUERY_WRAP}"
    rf"|\b(?:[a-z0-9-]+\.)+{_TLD}/{_URL_TAIL}{_QUERY_WRAP}"
    rf"|\bmailto:(?={_URL_CHARACTER}){_URL_TAIL}"
    r"|\b[\w.+-]+@(?:[a-z0-9-]+\.)+[a-z]{2,}\b",
    re.IGNORECASE,
)
# Punctuation after an address, which stays in the text. A closing bracket in the address is
# always one it opened (".../Python_(language)"), so it stays in the address.
_URL_TRAILING = ".,;:!?'\"\u2019\u201d"
_EMPTY_BRACKETS = re.compile(r"\(\s*\)|\[\s*\]|<\s*>|\{\s*\}")
_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([,.;:!?\u2026)\]])")
_CAPTION = re.compile(
    r"^\s*(?:"
    r"(?:fig(?:ure)?\.?|plate|illus(?:tration)?\.?|table|map|chart|diagram|exhibit)\s+"
    r"(?:\d+[\d.\-]*[a-z]?|[ivxlc]+)\s*[:.\u2014\u2013|]"
    r"|\[\s*illustration\b[^\]]*\]\s*$"
    r")",
    re.IGNORECASE,
)
CAPTION_MAX_WORDS = 80


def is_caption(text: str) -> bool:
    """Whether a paragraph is a figure or table caption ("Figure 3: …", "[Illustration]")."""
    plain = _plain(text)
    return bool(_CAPTION.match(plain)) and len(plain.split()) <= CAPTION_MAX_WORDS


def _plain(text: str) -> str:
    """The text with marker wrappers removed (the markers' own text stays)."""
    return _STRAY_MARKS.sub("", text)


def _strip_note_label(text: str) -> str:
    return _NOTE_LABEL.sub("", text, count=1)


def _finish(
    text: str,
    options: CleanupOptions,
    log: _Log,
    page: int | None,
    *,
    links: bool = True,
) -> str:
    """The paragraph as it will be spoken: markers and links handled, spacing tidied."""

    removals = len(log)

    def marker(match: re.Match[str]) -> str:
        if options.footnote_markers:
            if match.group(1):  # an empty one (a note with no label) removes nothing
                log.append(("footnote-markers", match.group(1), page))
            return ""
        return match.group(1)

    text = _STRAY_MARKS.sub("", _MARKER.sub(marker, text))
    if links and options.links:

        def link(match: re.Match[str]) -> str:
            url = match.group(0)
            kept = ""
            while url and url[-1] in _URL_TRAILING:
                url, kept = url[:-1], url[-1] + kept
            log.append(("links", url, page))
            return kept

        removed = _URL.sub(link, text)
        if removed != text:
            text = _EMPTY_BRACKETS.sub("", removed)
    text = " ".join(text.split())
    if len(log) > removals:  # something came out: no space left before the punctuation after it
        text = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", text)
    return text


# --- Numbered chapters ------------------------------------------------------------------------

_NUMBER_WORD = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    "fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    "eighty|ninety|hundred"
)
_ORDINAL_WORD = (
    "first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|"
    "thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|"
    "thirtieth|fortieth|fiftieth|sixtieth|seventieth|eightieth|ninetieth|hundredth"
)
# "First", "the Second", "the Twenty-First", and "the Last" (Dickens's last chapters).
_ORDINAL = rf"(?:the\s+)?(?:(?:{_NUMBER_WORD})[- ])?(?:{_ORDINAL_WORD})|the\s+last"
# A Roman numeral of one letter or more (the look-behind stops an empty match before "Love").
_ROMAN = r"(?=[ivxlcdm])m{0,4}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})(?<=[ivxlcdm])"
NUMBER_PATTERN = rf"(?:\d+|{_ROMAN}|{_ORDINAL}|(?:{_NUMBER_WORD})(?:[- ](?:{_NUMBER_WORD}))?)"
"""A chapter number: "12", "XII", "Twelve", "First" or "the Twelfth" (matched
case-insensitively)."""

# "Chapter 3", "PART IV", "Book Two", "Stave I"…
_NUMBERED_HEADING = re.compile(
    rf"^\s*(?:chapter|chap\.|part|book|stave|letter)\s+{NUMBER_PATTERN}\b", re.IGNORECASE
)
# A title that is only a number, or starts with one followed by punctuation: "3", "IV. Pig",
# "2.1 Scope".
_BARE_NUMBER = re.compile(r"^\s*(?:\d+|[IVXLCDM]+)(?:[.:)]|\s*$)")
# A number, a space and a title: "1 Purpose". A Roman numeral isn't enough, because "I
# Remember" is a title. A title page can read like this ("12 Years a Slave", "100 Poems"), so
# in a book these count only if two sections after the first are titled this way.
_NUMBER_AND_TITLE = re.compile(r"^\s*\d{1,3}\s+[^\W\d_]")
# A whole line that is a chapter heading: "Chapter 3", "CHAPTER I.", "CHAPTER III. The Pool of
# Tears".
_HEADING_LINE = re.compile(
    rf"^\s*(?:chapter|chap\.|part|book|stave)\s+{NUMBER_PATTERN}"
    r"(?:\s*[.:]?\s*$|\s*[.:\u2014\u2013-]\s*\S.{0,80}$)",
    re.IGNORECASE,
)


def is_numbered_chapter(title: str) -> bool:
    """True for titles like "Chapter 3", "CHAPTER III. Pig and Pepper", "IV." or "1 Purpose"."""
    return bool(
        _NUMBERED_HEADING.match(title)
        or _BARE_NUMBER.match(title)
        or _NUMBER_AND_TITLE.match(title)
    )


def _numbered_chapters(chapters: Sequence[Chapter]) -> list[int]:
    """Where ``chapters`` has numbered chapters (see :func:`is_numbered_chapter`). A title like
    "1 Purpose" counts only if at least two sections after the first are titled that way, so
    a title page called "12 Years a Slave" doesn't turn off the search for front matter."""
    titled = [
        index
        for index, chapter in enumerate(chapters)
        if index and _NUMBER_AND_TITLE.match(chapter.title)
    ]
    return [
        index
        for index, chapter in enumerate(chapters)
        if _NUMBERED_HEADING.match(chapter.title)
        or _BARE_NUMBER.match(chapter.title)
        or (len(titled) >= 2 and index in titled)
    ]


def is_chapter_heading(line: str) -> bool:
    """Whether a line on its own reads as a chapter heading: "Chapter 3", "PART TWO: Home".

    Stricter than :func:`is_numbered_chapter`, because this is checked against lines of body
    text: "Chapter 3 was the hardest to write." isn't a heading.
    """
    return bool(_HEADING_LINE.match(line))


# --- Front and back matter -----------------------------------------------------------------

# Front matter is only looked for in the opening part of a book: before its first numbered
# chapter or, in a book without numbered chapters, in the first OPENING_SECTIONS sections of
# its first half. A short section whose title and text don't say what it is counts only in
# the opening run (the sections before the first one of the book itself, within the first
# OPENING_SECTIONS), and only if it looks like front matter (see _front_by_look).
OPENING_SECTIONS = 10
# Sections shorter than this can be front matter by their look, or by a weak title (an edition
# note, an epigraph, the book's own title).
FRONT_MATTER_WORDS = 100
# Copyright pages, "Also by" lists and preview introductions are short.
SHORT_SECTION_WORDS = 400

_TITLES: dict[Matter, re.Pattern[str]] = {
    Matter.CONTENTS: re.compile(  # "Contents", "DETAILED CONTENTS", "Contents of Volume I."
        r"^\W*(?:(?:detailed|analytical|general|full|complete|synoptical)\s+)?"
        r"(?:table\s+of\s+)?contents"
        r"(?:\s+of\s+(?:the\s+)?(?:\w+\s+)?(?:volume|vol\.|book|part)(?:\s+\w+)?)?\W*$",
        re.IGNORECASE,
    ),
    Matter.COPYRIGHT: re.compile(r"\b(?:(?:un)?copyright|imprint|legal\s+notice)\b", re.I),
    Matter.INDEX: re.compile(r"^\W*(?:general\s+|subject\s+)?index\b", re.IGNORECASE),
    Matter.ALSO_BY: re.compile(
        r"^\W*(?:also\s+(?:by|available)|other\s+(?:books|titles|works)\s+by|"
        r"(?:more\s+)?books\s+by|by\s+the\s+same\s+author)\b",
        re.IGNORECASE,
    ),
    Matter.PREVIEW: re.compile(
        r"\b(?:excerpt|sneak\s+peek|preview|coming\s+soon|read\s+on|bonus\s+chapter|"
        r"first\s+chapter\s+of)\b",
        re.IGNORECASE,
    ),
    Matter.FRONT: re.compile(  # under SHORT_SECTION_WORDS
        r"\b(?:title\s*page|half[\s-]*title|dedication|frontispiece)\b", re.IGNORECASE
    ),
}
# A list of the book's pictures, which is read no more than its contents (when it reads as a
# list: see _reads_as_list).
_PICTURE_LIST = re.compile(r"^\W*(?:list\s+of\s+(?:the\s+)?)?(?:illustrations|plates)\W*$", re.I)
# Titles of front matter that is under FRONT_MATTER_WORDS: a long section called "Preface to
# the Second Edition" is a preface.
_SHORT_FRONT_TITLE = re.compile(
    r"\b(?:editions?|epigraphs?|transcriber[\u2019']?s\s+notes?|(?:front|main|back)\s+matter)\b|"
    + _PICTURE_LIST.pattern,
    re.IGNORECASE,
)
# A title page's credit line: "BY MARK TWAIN", "Translated by Isabel F. Hapgood".
_CREDIT = re.compile(
    r"^\W*((?:translated|edited|illustrated|written|compiled)\s+)?(by)\b(.*)$",
    re.IGNORECASE | re.DOTALL,
)
_NAME_PARTICLES = frozenset({"and", "of", "de", "van", "von", "der", "da", "du", "la", "le"})
# An e-book producer's note: a Project Gutenberg header, a transcriber's note.
_PRODUCER_NOTE = re.compile(
    r"\bproject\s+gutenberg\b|\be-?books?\b|\btranscriber\b|\bdistributed\s+proofread",
    re.IGNORECASE,
)
_EDGE_PUNCTUATION = re.compile(r"^[\W_]+|[\W_]+$")
# A chapter's entry in a list of chapters: "CHAPTER 1.", "CHAPTER II", "Chap. IV".
_CHAPTER_ENTRY = re.compile(r"\bchap(?:ter|\.)\s+(?:\d+|[ivxlcdm]+)\b", re.IGNORECASE)
# A list's entries are short: under LIST_ENTRY_WORDS words. A paragraph of prose has
# PROSE_WORDS or more and ends a sentence.
LIST_ENTRY_WORDS = 15
PROSE_WORDS = 40
# What a copyright page says. A notice ("All rights reserved", "Copyright © 1998") or an ISBN
# makes one. Where it was printed ("Printed in the United States of America") and the Library
# of Congress's data are signs of one, but a note or an afterword can mention them too ("first
# printed in England in 1891"; "her letters are in the Library of Congress"): see
# _says_copyright.
_COPYRIGHT_NOTICE = re.compile(
    r"\ball\s+rights\s+reserved\b|\bcopyright\s*(?:\u00a9|\(c\))?\s*\d{4}|\u00a9\s*\d{4}|"
    r"\bISBN\b",
    re.IGNORECASE,
)
_PRINTED_IN = re.compile(
    r"\bprinted\s+in\s+(?:the\s+)?(?:united\s+states(?:\s+of\s+america)?|u\.\s?s\.(?:\s?a\.)?|usa|"
    r"united\s+kingdom|u\.\s?k\.|uk|great\s+britain|britain|england|scotland|wales|ireland|"
    r"canada|australia|new\s+zealand|india|hong\s+kong|singapore|china|japan|germany|"
    r"france|italy|spain|netherlands|holland|belgium|mexico|south\s+africa)(?!\w)",
    re.IGNORECASE,
)
_LIBRARY_OF_CONGRESS = re.compile(r"\blibrary\s+of\s+congress\b", re.IGNORECASE)
# A printer's line on its own page at the back: "PRINTED IN THE UNITED STATES OF AMERICA",
# "Printed in Great Britain by R. Clay and Sons" (under PRINTER_LINE_WORDS words in all).
_PRINTER_LINE = re.compile(rf"^\W*(?:{_PRINTED_IN.pattern})", re.IGNORECASE)
PRINTER_LINE_WORDS = 15
_ALSO_BY_TEXT = re.compile(
    r"^\W*(?:also\s+by|other\s+books\s+by|books\s+by|by\s+the\s+same\s+author)\b", re.IGNORECASE
)
_PREVIEW_TEXT = re.compile(
    r"^\W*(?:read\s+on\s+for|turn\s+the\s+page\s+for|keep\s+reading\s+for|coming\s+soon|"
    r"an\s+excerpt\s+from|here\s+is\s+an?\s+(?:excerpt|preview|sneak\s+peek)|"
    r"a\s+sneak\s+peek|preview\s+of)\b",
    re.IGNORECASE,
)
# A preface, foreword, introduction or prologue is written to be read, however short.
_WRITTEN_TO_BE_READ = re.compile(
    r"^\W*(?:[\w'\u2019]+\s+)?(?:preface|foreword|introduction|prologue)\b", re.IGNORECASE
)
# A contents or index line ends with a page number after a word: "Down the Rabbit-Hole ..... 1"
# or "Della, 3, 7". These patterns match the end of a line (see _ends_with), and are only
# tried on its last LINE_END_CHARACTERS, so a long paragraph costs no more than a short one.
_ENDS_WITH_PAGE = re.compile(r"(?:\.{2,}|\s)\s*(?:\d{1,4}|[ivxlc]{1,6})\s*$", re.I)
_INDEX_LINE = re.compile(r",\s*\d{1,4}(?:\s*[-\u2013,]\s*\d{1,4})*\s*$")
_LETTER = re.compile(r"[^\W\d_]")
LINE_END_CHARACTERS = 120


def _words(chapter: Chapter) -> int:
    return sum(len(paragraph.split()) for paragraph in chapter.paragraphs)


def _section_name(chapter: Chapter) -> str:
    if chapter.title:
        return chapter.title
    words = " ".join(chapter.paragraphs).split()
    return " ".join(words[:8]) + (" \u2026" if len(words) > 8 else "")


def _ends_with(text: str, pattern: re.Pattern[str]) -> bool:
    """Whether ``text`` ends with ``pattern`` (one of the page-number endings above), after a
    word. Only the end of the text is searched, so the time it takes doesn't grow with it."""
    start = max(0, len(text) - LINE_END_CHARACTERS)
    match = pattern.search(text, start)
    return match is not None and _LETTER.search(text, 0, match.start()) is not None


def _looks_listed(lines: Sequence[str], pattern: re.Pattern[str]) -> bool:
    """Whether most of these lines (at least three) end with ``pattern``."""
    texts = [_plain(line).strip() for line in lines if any(c.isalpha() for c in line)]
    matches = sum(1 for text in texts if _ends_with(text, pattern))
    return matches >= 3 and matches >= 0.5 * len(texts)


def _marked_listed(lines: Sequence[str], listed: Sequence[str]) -> bool:
    """Whether a layout model marked most of these lines (at least three) as a contents
    list or index (:attr:`Block.document_index`), page numbers or not."""
    texts = sum(1 for line in lines if any(c.isalpha() for c in line))
    marked = sum(1 for line in listed if any(c.isalpha() for c in line))
    return marked >= 3 and marked >= 0.5 * texts


def _comparable(text: str) -> str:
    return "".join(character for character in text.casefold() if character.isalnum())


def _has_prose(chapter: Chapter) -> bool:
    """Whether a section has a paragraph of prose: PROSE_WORDS words or more, ending a
    sentence."""
    return any(
        len(paragraph.split()) >= PROSE_WORDS and _ENDS_SENTENCE.search(paragraph)
        for paragraph in chapter.paragraphs
    )


def _reads_as_list(chapter: Chapter) -> bool:
    """Whether a section reads as a list: three entries or more, most of its words in short
    entries ("Aunt Polly Beguiled"), and no paragraph of prose. A preface that talks about
    the pictures isn't a list of them."""
    entries = [p for p in chapter.paragraphs if len(p.split()) < LIST_ENTRY_WORDS]
    listed = sum(len(p.split()) for p in entries)
    return len(entries) >= 3 and listed * 2 >= _words(chapter) and not _has_prose(chapter)


def _kind_by_title(chapter: Chapter, book_title: str) -> Matter | None:
    if _PICTURE_LIST.search(chapter.title) and _reads_as_list(chapter):
        return Matter.CONTENTS  # a list of illustrations, however long
    words = _words(chapter)
    for kind, pattern in _TITLES.items():
        if kind is not Matter.PREVIEW and pattern.search(chapter.title):
            if kind is Matter.FRONT and words >= SHORT_SECTION_WORDS:
                return None  # a long section isn't a title page or a dedication
            return kind
    if words >= FRONT_MATTER_WORDS:
        return None  # a preface, an essay or a story, whatever its title
    if _SHORT_FRONT_TITLE.search(chapter.title) or (
        _comparable(chapter.title) and _comparable(chapter.title) == _comparable(book_title)
    ):
        return Matter.FRONT
    return None


def _is_bare_title(title: str, book_title: str) -> bool:
    """Whether ``title`` is nothing but a name for front matter: "Contents.", "Frontispiece",
    "Main Matter", "Copyright", or the book's own title on a half-title page. Not "The Law of
    Copyright" or "A Dedication", which can be an essay's or a poem's."""
    name = _EDGE_PUNCTUATION.sub("", title)
    if _comparable(name) == _comparable(book_title):
        return True
    return any(pattern.fullmatch(name) for pattern in (*_TITLES.values(), _SHORT_FRONT_TITLE))


def _word_list(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


def _within(part: Sequence[str], whole: Sequence[str]) -> bool:
    """Whether ``part`` (two words or more) is a run of words in ``whole``."""
    size = len(part)
    return size >= 2 and any(whole[i : i + size] == part for i in range(len(whole) - size + 1))


def _is_credit(line: str) -> bool:
    """A title page's credit line: "BY MARK TWAIN", "Translated by Isabel F. Hapgood", "BY".
    Not "By morning, the snow had stopped." or "By the Sea"."""
    match = _CREDIT.match(line)
    if match is None:
        return False
    names = match.group(3).split()
    return len(names) <= 6 and all(
        name.lstrip("(\"'\u201c\u2018")[:1].isupper() or name in _NAME_PARTICLES for name in names
    )


def _is_credit_title(title: str, names: Sequence[Sequence[str]]) -> bool:
    """A section titled with a credit line: "by Lewis Carroll" (as Project Gutenberg sets a
    title page), "Translated by Isabel F. Hapgood", or "BY MARK TWAIN" naming the author. A
    poem called "By Moonlight" or "BY THE SEA" isn't one."""
    match = _CREDIT.match(title)
    if match is None or not _is_credit(title):
        return False
    role, by, credited = match.groups()
    return bool(role) or by == "by" or _word_list(credited) in names


def _lists_chapters(chapter: Chapter) -> bool:
    """Whether a section is mostly a list of chapters ("CHAPTER 1. Loomings. CHAPTER 2. The
    Carpet-Bag."): a contents page without page numbers, often after a title page. At least
    three entries, and one for every 15 words."""
    entries = sum(len(_CHAPTER_ENTRY.findall(paragraph)) for paragraph in chapter.paragraphs)
    return entries >= 3 and entries * 15 >= _words(chapter)


def _is_short_preface(chapter: Chapter) -> bool:
    """Whether a section under FRONT_MATTER_WORDS, with text, is titled as a preface,
    foreword, introduction or prologue ("Author's Preface"). Those are written to be read,
    however short. An empty "Introduction" (only a heading over the sections after it) isn't
    one."""
    words = _words(chapter)
    return 0 < words < FRONT_MATTER_WORDS and bool(_WRITTEN_TO_BE_READ.match(chapter.title))


def _front_by_look(chapter: Chapter, book_title: str, authors: Sequence[str]) -> Matter | None:
    """What a short section in the opening run is, when its title and text don't say outright.

    It's front matter if it's empty or untitled, if it reads like a title page (its title is
    the book's title or part of it, the author's name or a credit line such as "by Lewis
    Carroll"; it opens with the book's title, the author or "BY MARK TWAIN"), or if it's an
    e-book producer's note. A section that opens with a heading the reader missed
    ("CONTENTS") is what the heading says. Anything else, such as a short poem or prologue,
    is part of the book.
    """
    if _words(chapter) >= FRONT_MATTER_WORDS:
        return None
    if not chapter.title or _words(chapter) == 0:
        return Matter.FRONT
    opening = chapter.paragraphs[0]
    if len(opening.split()) <= 4:
        kind = _kind_by_title(Chapter(opening, ()), book_title)
        if kind is not None:
            return kind
    if _PRODUCER_NOTE.search(" ".join((chapter.title, *chapter.paragraphs))):
        return Matter.FRONT
    book = _word_list(book_title)
    names = [name for name in map(_word_list, authors) if name]
    title = _word_list(chapter.title)
    if _within(title, book) or _within(book, title) or title in names:
        return Matter.FRONT
    if _is_credit_title(chapter.title, names):
        return Matter.FRONT
    first = _word_list(opening)
    if (first and first == book) or first in names or _is_credit(opening):
        return Matter.FRONT
    return None


def _says_copyright(chapter: Chapter, *, front: bool) -> bool:
    """Whether a short section's text says it's a copyright page. A notice or an ISBN does.
    Where it was printed and the Library of Congress's data are only signs, which a note or
    an afterword can mention too: they count in a section without a paragraph of prose, and
    after the story it takes both, or a printer's line that is all the section says."""
    text = " ".join(chapter.paragraphs)
    if _COPYRIGHT_NOTICE.search(text):
        return True
    if _has_prose(chapter):
        return False
    signs = sum(1 for sign in (_PRINTED_IN, _LIBRARY_OF_CONGRESS) if sign.search(text))
    if front or signs >= 2:
        return signs >= 1
    return bool(_PRINTER_LINE.match(text)) and len(text.split()) < PRINTER_LINE_WORDS


def _kind_by_text(
    chapter: Chapter, lines: Sequence[str], *, front: bool, listed: Sequence[str] = ()
) -> Matter | None:
    opening = chapter.paragraphs[0] if chapter.paragraphs else ""
    short = _words(chapter) < SHORT_SECTION_WORDS
    if short and _ALSO_BY_TEXT.match(opening):
        return Matter.ALSO_BY
    if short and _says_copyright(chapter, front=front):
        return Matter.COPYRIGHT
    if _looks_listed(lines, _INDEX_LINE) and not front:
        return Matter.INDEX
    if _looks_listed(lines, _ENDS_WITH_PAGE) or _marked_listed(lines, listed):
        return Matter.CONTENTS if front else Matter.INDEX
    return None


def _is_preview_start(chapter: Chapter) -> bool:
    opening = chapter.paragraphs[0] if chapter.paragraphs else ""
    if _TITLES[Matter.PREVIEW].search(chapter.title):
        return True
    return _words(chapter) < SHORT_SECTION_WORDS and bool(_PREVIEW_TEXT.match(opening))


def _find_matter(
    chapters: Sequence[Chapter],
    book_title: str,
    lines: Sequence[Sequence[str]],
    listed: Sequence[Sequence[str]] | None = None,
    authors: Sequence[str] = (),
) -> tuple[Matter | None, ...]:
    """Flag the front and back matter among ``chapters``.

    Front matter is looked for in the opening part: before the first numbered chapter
    ("Chapter 1", "IV.", "1 Purpose") or, in a book without numbered chapters, in the first
    OPENING_SECTIONS sections of its first half. There a section is front matter if its
    title says what it is (contents, copyright, "Also by", title page, dedication…; the
    weaker titles only for short sections), or its text does (copyright notice, contents
    lines…). In a book without numbered chapters, both count only in the opening run (the
    sections before the first one that is part of the book), except a title that is all a
    name for front matter ("Contents", "Frontispiece."), which counts anywhere in the
    opening part. In the opening run, a section under 100 words is also front matter if it
    looks it (see _front_by_look); a short poem is kept. So is a short section with text
    whose title says it's a preface, foreword, introduction or prologue: it's written to be
    read, and the opening run goes on after it, so the front matter after it is still
    found. Back matter is looked for after the last numbered chapter: index, "Also by",
    copyright, and previews of another book, which run from their introduction ("Read on
    for an excerpt…") to the end. In a book without numbered chapters, only the closing run
    of such sections counts. A book that would be all front and back matter has none.

    ``listed`` holds, for each chapter, the lines a layout model marked as a contents list
    or index: most of a section's lines marked so make it contents (or an index, at the back).
    ``authors`` are the book's authors, for title pages that name them.
    """
    count = len(chapters)
    kinds: list[Matter | None] = [None] * count
    marked = listed if listed is not None else [()] * count
    numbered = _numbered_chapters(chapters)
    first = numbered[0] if numbered else None
    last = numbered[-1] if numbered else None

    run = True  # still in the opening run: every section so far is front matter (or a preface)
    for index in range(first if first is not None else min(count, OPENING_SECTIONS)):
        if first is None and not run and index >= count // 2:
            break  # without numbered chapters, the opening part is in the first half
        chapter = chapters[index]
        kind = _kind_by_title(chapter, book_title)
        if first is None and not run:
            # Past the opening run only a title that is all a name for front matter counts
            # ("Frontispiece.", "Index of First Lines"): an essay called "The Law of
            # Copyright", or a poem called "A Dedication", is the book's.
            if kind is not Matter.INDEX and not _is_bare_title(chapter.title, book_title):
                kind = None
        elif kind is None:
            kind = _kind_by_text(chapter, lines[index], front=True, listed=marked[index])
            if kind is None and _lists_chapters(chapter):
                kind = Matter.CONTENTS
        if kind is None and run and _is_short_preface(chapter):
            continue  # read however short, and the opening run goes on after it
        if kind is None and run and index < OPENING_SECTIONS:
            kind = _front_by_look(chapter, book_title, authors)
        if kind is Matter.INDEX:  # an index can't come first
            kind = Matter.CONTENTS
        run = run and kind is not None  # a section of the book itself ends the opening run
        kinds[index] = kind

    story_start = next((i for i, kind in enumerate(kinds) if kind is None), count)
    # A preview of another book runs from its introduction to the end. It comes after the
    # last numbered chapter, or the numbering starts again with it (the excerpt's "Chapter 1").
    preview = next(
        (
            i
            for i in range(max(story_start + 1, count // 2), count)
            if _is_preview_start(chapters[i])
            and (last is None or i > last or _numbering_restarts(chapters, i))
        ),
        count,
    )
    back_start = max(story_start + 1, (last + 1) if last is not None else 0)
    for index in range(count - 1, story_start, -1):
        chapter = chapters[index]
        by_title = _kind_by_title(chapter, book_title)
        kind = by_title if by_title is not Matter.FRONT else None
        kind = kind or _kind_by_text(chapter, lines[index], front=False, listed=marked[index])
        if index >= preview:
            kinds[index] = kind or Matter.PREVIEW
        elif index >= back_start and (kind is not None or last is not None):
            kinds[index] = kind  # after the last numbered chapter, each section on its own
        else:
            break  # without numbered chapters, only the closing run can be back matter

    if all(kind is not None for kind in kinds):
        return (None,) * count  # a book that's all front matter has none
    return tuple(kinds)


_CHAPTER_NUMBER = re.compile(
    rf"^\s*(?:(?:chapter|chap\.|part|book|stave|letter)\s+)?({NUMBER_PATTERN})\b", re.IGNORECASE
)
_SMALL_NUMBERS = {
    word: value
    for value, words in enumerate(
        [(), ("one", "first", "i"), ("two", "second", "ii"), ("three", "third", "iii")]
    )
    for word in words
}


def _chapter_number(title: str) -> int | None:
    """The number of a numbered chapter (only 1 to 3 are needed here), or None."""
    match = _CHAPTER_NUMBER.match(title)
    if match is None or not is_numbered_chapter(title):
        return None
    number = re.sub(r"^the\s+", "", match.group(1).casefold())  # "the first": "first"
    if number.isdigit():
        return int(number)
    return _SMALL_NUMBERS.get(number, 99)


def _numbering_restarts(chapters: Sequence[Chapter], index: int) -> bool:
    """Whether chapter numbers go back to 1 at or soon after ``index``, after reaching 2+."""
    earlier = [_chapter_number(chapter.title) for chapter in chapters[:index]]
    if max((n for n in earlier if n is not None), default=0) < 2:
        return False
    later = (_chapter_number(chapter.title) for chapter in chapters[index : index + 3])
    return next((n for n in later if n is not None), None) == 1
