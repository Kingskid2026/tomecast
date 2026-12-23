"""Cleanup: read the book, not the page.

:func:`clean` turns a book as its reader found it into the text that should be spoken. Each
rule is a named switch in :class:`CleanupOptions` with a sensible default, and everything a
rule removes is logged in :attr:`CleanupResult.removed`, so a test (and later the window) can
show exactly what was left out and why.

The rules (see "Cleanup" in docs/architecture.md):

``page-numbers``
    Page numbers and running headers and footers: a line on its own at the top or bottom of
    a page that is a page number ("12", "xiv", "Page 12 of 300"), or whose text (with digits
    ignored) recurs in the same place on several pages, and line numbers in the margin
    beside the text. Only for books with pages (PDF).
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

import bisect
import itertools
import re
import statistics
from collections.abc import Container, Iterable, Sequence
from dataclasses import dataclass, field, replace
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
    result, _ = _clean(book, options)
    return result


def matter_by_chapter(book: Book, options: CleanupOptions | None = None) -> list[Matter | None]:
    """What :func:`clean` takes each of ``book``'s chapters for, one per chapter of ``book``
    itself: its kind of matter, or None for a chapter of the book (or one cleanup drops
    because nothing of it is left). A reader that guesses where sections start (the
    plain-text reader) uses this to check that no guess gets text skipped."""
    result, sources = _clean(book, options if options is not None else CleanupOptions())
    kinds: list[Matter | None] = [None] * len(book.raw or book.chapters)
    for index, source in enumerate(sources):
        kinds[source] = result.matter[index]
    return kinds


def spoken_by_chapter(book: Book, options: CleanupOptions | None = None) -> list[str]:
    """What :func:`clean` leaves to be voiced of each of ``book``'s chapters, its title first,
    one per chapter of ``book`` itself: "" for one that's skipped or has nothing left. The
    PDF reader uses this to check that a line it moves gets no other text skipped."""
    result, sources = _clean(book, options if options is not None else CleanupOptions())
    texts = [""] * len(book.raw or book.chapters)
    for index in result.kept:
        chapter = result.book.chapters[index]
        texts[sources[index]] = "\n".join((chapter.title, *chapter.paragraphs))
    return texts


def _clean(book: Book, options: CleanupOptions) -> tuple[CleanupResult, list[int]]:
    """:func:`clean`, and for each chapter of the cleaned book the index of the raw chapter
    (or of ``book``'s chapter) it came from."""
    raw = book.raw or tuple(
        RawChapter(chapter.title, tuple(Block((paragraph,)) for paragraph in chapter.paragraphs))
        for chapter in book.chapters
    )
    raw = tuple(replace(chapter, blocks=_labels_apart(chapter.blocks)) for chapter in raw)
    furniture = _find_furniture(raw)
    # Only printed lines split words, and the book's words are only needed if a line does.
    words = book_words(raw) if book.raw and _splits_words(raw) else frozenset[str]()
    chapters: list[Chapter] = []
    # Each chapter's own text and lines, without its footnotes: what front and back matter
    # are judged on, so a note ("Boswell, Life of Johnson, vol. ii, p. 41") can't make a
    # chapter look like a contents page or an index, whatever the footnote switch says.
    own_texts: list[Chapter] = []
    chapter_lines: list[list[str]] = []
    index_lines: list[list[str]] = []
    unnamed: list[Chapter] = []  # the same, without the paragraphs that open with a figure's name
    removed: list[Removal] = []
    sources: list[int] = []
    for raw_index, raw_chapter in enumerate(raw):
        log: list[tuple[str, str, int | None]] = []
        cleaned_chapter = _clean_chapter(raw_chapter, raw_index, furniture, options, log, words)
        index = len(chapters) if cleaned_chapter is not None else None
        removed.extend(Removal(rule, text, index, page) for rule, text, page in log)
        if cleaned_chapter is not None:
            chapter, own_text, lines, listed, without = cleaned_chapter
            chapters.append(chapter)
            sources.append(raw_index)
            own_texts.append(own_text)
            chapter_lines.append(lines)
            index_lines.append(listed)
            unnamed.append(without)

    cleaned = Book(
        title=book.title,
        authors=book.authors,
        language=book.language,
        chapters=tuple(chapters),
        cover=book.cover,
        raw=book.raw,
        warnings=book.warnings,
        picture_pages=book.picture_pages,
    )
    matter = _find_matter(own_texts, book.title, chapter_lines, index_lines, authors=book.authors)
    if unnamed != own_texts:
        matter = _agreed_matter(matter, own_texts, unnamed, book, chapter_lines, index_lines)
    skipped = frozenset(i for i, kind in enumerate(matter) if kind in options.skip)
    for index in sorted(skipped):
        kind = matter[index]
        assert kind is not None
        removed.append(Removal(kind, _section_name(chapters[index]), index))
    return CleanupResult(cleaned, matter, skipped, tuple(removed)), sources


def find_matter(book: Book) -> tuple[Matter | None, ...]:
    """Which of ``book``'s chapters are front or back matter (see :class:`Matter`)."""
    lines = [list(chapter.paragraphs) for chapter in book.chapters]
    return _find_matter(book.chapters, book.title, lines, authors=book.authors)


_Log = list[tuple[str, str, int | None]]  # (rule, text, page)
# A cleaned chapter, the same chapter without its footnotes, its lines as printed without
# its footnotes (or its page furniture, when that's removed), those of the lines that a
# layout model marked as a contents list or index, and the chapter without its footnotes or
# the paragraphs that open with a figure's name (see _agreed_matter).
_Cleaned = tuple[Chapter, Chapter, list[str], list[str], Chapter]


def _agreed_matter(
    matter: Sequence[Matter | None],
    texts: Sequence[Chapter],
    unnamed: Sequence[Chapter],
    book: Book,
    lines: Sequence[Sequence[str]],
    listed: Sequence[Sequence[str]],
) -> tuple[Matter | None, ...]:
    """``matter``, less the sections that are front or back matter only with the paragraphs
    that open with a figure's name ("Figure 3.2 The barn 12"), which ``unnamed`` leaves out.
    Such a paragraph may be a caption that's read because it can't be told from text, so it
    mustn't make the section around it look like a list, and get it left out. A section with
    no title and nothing but such paragraphs is one only if each of them (in ``texts``)
    ends in a page number, as a list of figures does."""
    held = [i for i, chapter in enumerate(unnamed) if chapter.title or chapter.paragraphs]
    without = _find_matter(
        [unnamed[i] for i in held],
        book.title,
        [lines[i] for i in held],
        [listed[i] for i in held],
        authors=book.authors,
    )
    agreed = [
        kind if all(_ends_with(p, _ENDS_WITH_PAGE) for p in text.paragraphs) else None
        for kind, text in zip(matter, texts, strict=True)
    ]
    for index, kind in zip(held, without, strict=True):
        agreed[index] = kind if matter[index] is not None else None
    return tuple(agreed)


def _clean_chapter(
    raw: RawChapter,
    raw_index: int,
    furniture: set[tuple[int, int]],
    options: CleanupOptions,
    log: _Log,
    words: Container[str] = frozenset(),
) -> _Cleaned | None:
    """Clean one chapter. Returns None if nothing of it is left (see :data:`_Cleaned`).
    ``words`` is the book's vocabulary, for rejoining split words (see :func:`join_lines`)."""
    flow: list[Block] = []
    notes: list[Block] = []
    lines: list[str] = []
    listed: list[str] = []
    # flow without the blocks that open with a figure's name and a stop, and with the rest as
    # the reader found them
    unnamed: list[Block] = []
    changed = False  # whether the two differ
    resumed = False  # the last block carried on a sentence a PDF page break cut at "Fig. 3."
    for block_index, block in enumerate(raw.blocks):
        text = join_lines(block.lines, words)
        if (raw_index, block_index) in furniture and options.page_numbers:
            log.append(("page-numbers", _plain(text), block.page))
            continue
        if block.role is not Role.FOOTNOTE:
            lines.extend(block.lines)
            if block.document_index:
                listed.extend(block.lines)
        # A block read by OCR (Block.scanned) is never left out as a table or a caption. The
        # OCR reader reads a box the layout model calls one as text (readers.scanned's
        # page_blocks): the label is a guess from the picture, and the model calls paragraphs
        # captions and a list of equations a table. And each block there is one line the
        # model wrote, so a line in the middle of a paragraph can start like a caption ("…as
        # magnified in / Fig. 21. So, draw the line"). A caption or a table spoken is noise,
        # never a line of the text lost.
        if block.role is Role.TABLE and options.tables and not block.scanned:
            log.append(("tables", _plain(" / ".join(block.lines)), block.page))
            continue
        named = False
        found = block
        if options.captions and not block.scanned:
            named = block.role is Role.BODY and _names_a_figure(text)
            left_out = block.role is Role.CAPTION
            if block.role is Role.BODY and is_caption(text) and not _takes_in_text(block, words):
                sentence = _cut_sentence(
                    flow, block, itertools.islice(raw.blocks, block_index + 1, None)
                )
                left_out = sentence is None
                resumed = sentence is True
            elif not block.out_of_place:
                resumed = False
            if left_out:
                log.append(("captions", _plain(text), block.page))
                continue
            if resumed and block.out_of_place:  # the sentence's own text, so it joins it
                block = replace(block, out_of_place=False, continues=True)
        if flow and _ends_caption(flow[-1], block):
            flow[-1] = replace(flow[-1], lines=(*flow[-1].lines, *block.lines))
            unnamed.append(found)
            continue
        if _cuts_a_paragraph(flow, block, itertools.islice(raw.blocks, block_index + 1, None)):
            block = replace(block, out_of_place=True, continues=False)
            changed = True
        if block.role is Role.FOOTNOTE and options.footnotes != "keep":
            notes.append(block)
            continue
        flow.append(block)
        if named:
            changed = True
        else:
            unnamed.append(found)

    def rows(block: Block) -> tuple[str, ...]:
        return block.lines if block.role is Role.TABLE else (join_lines(block.lines, words),)

    paragraphs: list[str] = []
    own_text: list[str] = []  # the paragraphs that aren't footnotes
    for block in _join_fragments(flow):
        for row in rows(block):
            paragraph = _finish(row, options, log, block.page)
            if paragraph:
                paragraphs.append(paragraph)
                if block.role is not Role.FOOTNOTE:
                    own_text.append(paragraph)
    for note in _join_fragments(notes):
        text = join_lines(note.lines, words)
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
    own = Chapter(title, tuple(own_text))
    without = own
    if changed:
        texts = (
            _finish(row, options, [], None)
            for block in _join_fragments(unnamed)
            if block.role is not Role.FOOTNOTE
            for row in rows(block)
        )
        without = Chapter(title, tuple(text for text in texts if text))
    return Chapter(title, tuple(paragraphs)), own, lines, listed, without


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
# A page number in lowercase roman numerals at either end of a line ("xiv PREFACE",
# "PREFACE xv"), as front matter numbers its pages. Only a well-formed numeral counts, so
# "did" or "civil" there is a word.
_LOWER_ROMAN = re.compile(r"m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})")
_NON_WORD = re.compile(r"[\W_]+")


def is_page_number(text: str) -> bool:
    """Whether a line is just a page number: "12", "xiv", "Page 12 of 300", "- 12 -"."""
    return bool(_PAGE_NUMBER.match(_plain(text)))


def _furniture_key(text: str) -> str:
    """The text with numbers in digits, case and punctuation ignored, so "12 THE GIFT" on a
    left-hand page and "THE GIFT 13" on a right-hand one are the same header. A lowercase
    roman numeral at either end is ignored too, as a front matter's page number ("xiv
    PREFACE", "PREFACE xv"). Any other roman numeral counts: capitals number headings, so
    "PROPOSITION I." and "PROPOSITION II." at the tops of pages aren't one running head. A
    running head that carries its chapter's numeral ("CHAP. IV") still repeats on that
    chapter's pages; where it changes too often to repeat, it's spoken, a line too many
    rather than a heading lost."""
    words = _NON_WORD.sub(" ", re.sub(r"\d+", " ", _plain(text))).split()
    for end in (-1, 0):  # the last word, then the first
        if words and _LOWER_ROMAN.fullmatch(words[end]):
            del words[end]
    return " ".join(words).casefold()


def _find_furniture(raw: Sequence[RawChapter]) -> set[tuple[int, int]]:
    """Find page numbers and running headers and footers, as (chapter, block) indices.

    Only blocks the reader found on their own at the top, bottom or side of a page count
    (a line number in the margin is on its own at the side). A block is furniture if it's a
    page number, or if its text (page numbers ignored, see :func:`_furniture_key`) is in the
    same band on at least three pages (two, in a book of four pages or fewer), or if a
    layout model marked it as a page header or footer (:attr:`Block.furniture`).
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


def find_furniture(raw: Sequence[RawChapter]) -> frozenset[tuple[int, int]]:
    """The blocks of a book's layout that cleanup removes as page numbers and running headers
    and footers (when that rule is on), as (chapter, block) indices into ``raw``."""
    return frozenset(_find_furniture(raw))


# --- Joining lines and blocks ---------------------------------------------------------------

_HYPHENS = ("-", "\u2010")
_SOFT_HYPHEN = "\u00ad"
# A word broken over a line: a hyphen right after a letter or digit ("Anglo-"), not a dash
# set apart ("Wessex -") or typed as two hyphens ("Wessex--"), or a soft hyphen.
_BROKEN_WORD = re.compile(r"(?:[^\W_][-\u2010]|\u00ad)$")
# Words that keep their hyphen when a line breaks after it: "twenty-/one", "self-/made".
_KEEP_HYPHEN_AFTER = frozenset(
    {
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
        "self", "well", "half", "all", "non", "anti", "semi", "quasi", "vice",
    }
)  # fmt: skip
# Words that start compounds ("ex-wife", "pre-war", "great-aunt") but also start ordinary
# words that typesetters break after them ("ex-/periment", "pre-/vious", "New-/ton",
# "great-/est", "mid-/dle"). They keep their hyphen only before a word the book prints on
# its own.
_KEEP_HYPHEN_BEFORE_WORD = frozenset(
    {"ill", "great", "long", "short", "old", "new", "pre", "post", "ex", "co", "mid", "low", "high"}
)
_COMPOUND = r"[^\W\d_]+(?:[-\u2010][^\W\d_]+)*"  # "word", or "father-in-law"
_LAST_WORD = re.compile(rf"({_COMPOUND})$")
_FIRST_WORD = re.compile(_COMPOUND)
_HYPHEN = re.compile("[-\u2010]")
_WORD_TAIL = 64  # how much of the text before a line break is looked at for its last word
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


def join_lines(lines: Iterable[str], words: Container[str] = frozenset()) -> str:
    """Join printed lines into one paragraph, rejoining words hyphenated at line ends.

    ``"pen-"`` + ``"nies"`` becomes ``"pennies"``, but a hyphen before a capital (``"Anglo-"``
    + ``"Saxon"``) or after a word like "twenty" or "self" is kept. After a word like "ex",
    "pre" or "new" it's kept only before a word of its own ("ex-wife", but "experiment",
    "previous", "Newton"). A soft hyphen always goes, and a line ending in a dash is joined
    without a space.

    ``words`` is the book's vocabulary (see :func:`book_words`): when the book prints the
    word elsewhere, whole or with its hyphen, it's joined the same way here. After a word
    that has a hyphen already, the hyphen stays before a word of its own ("father-in-law"),
    or always, without a vocabulary.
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
            if (
                text[-2].isalpha()
                and line[0].isalpha()
                and line[0].islower()
                and not _keeps_hyphen(text[-_WORD_TAIL:-1], line, words)
            ):
                text = text[:-1] + line  # "pen-" + "nies"
            else:
                text = text + line  # "Anglo-" + "Saxon", "1-" + "12"
        elif text.endswith(("\u2014", "\u2013", "/")):
            text = text + line
        else:
            text = f"{text} {line}"
    return text.replace(_SOFT_HYPHEN, "")


def _keeps_hyphen(before: str, after: str, words: Container[str]) -> bool:
    """Whether a word split at a line end, ``before`` + "-" + ``after``, keeps its hyphen."""
    first = _LAST_WORD.search(before)
    second = _FIRST_WORD.match(after)
    if first is None or second is None:
        return True
    head, tail = first.group(1).casefold(), second.group(0).casefold()
    if head + tail in words:
        return False  # the book prints it whole: "experiment"
    if f"{head}-{tail}" in words:
        return True  # or with its hyphen: "father-in-law"
    prefix = _HYPHEN.split(head)[-1]  # "in" of "father-in"
    if prefix in _KEEP_HYPHEN_AFTER or _HYPHEN.search(tail):
        return True  # "self-" + "made", "long-" + "talked-of"
    if prefix != head:  # the word before is a compound already: "father-in-" + "law"
        if prefix + tail in words:
            return False  # "self-in-" + "dulgent": the book prints "indulgent"
        # Before a word of its own the hyphen is the compound's. Without the book's words to
        # go by, keep it: typesetters such as TeX don't break a word that has a hyphen.
        return tail in words or not words
    return prefix in _KEEP_HYPHEN_BEFORE_WORD and tail in words  # "ex-" + "wife"


def _splits_words(raw: Iterable[RawChapter]) -> bool:
    """Whether a line of the book ends in a letter and a hyphen ("pen-"), so a word may be
    split there and :func:`join_lines` may need the book's words (see :func:`book_words`) to
    join it. A dash typed as "--" doesn't split a word."""
    return any(
        text.endswith(_HYPHENS) and text[-2:-1].isalpha()
        for chapter in raw
        for block in chapter.blocks
        for text in map(str.rstrip, block.lines)
    )


def book_words(raw: Iterable[RawChapter]) -> frozenset[str]:
    """The words a book prints whole (not split at a line end), casefolded: each word, and
    each hyphenated word ("father-in-law") both whole and in its parts."""
    words: set[str] = set()
    for chapter in raw:
        for block in chapter.blocks:
            broken = False  # whether the line before ended in a hyphen
            for raw_line in block.lines:
                line = raw_line.strip()
                found = _FIRST_WORD.findall(line.replace(_SOFT_HYPHEN, "").casefold())
                ends_broken = line.endswith((*_HYPHENS, _SOFT_HYPHEN))
                for index, word in enumerate(found):
                    edge = (index == 0 and broken) or (index == len(found) - 1 and ends_broken)
                    if edge:
                        continue  # the first and last words may be pieces of split words
                    words.add(word)
                    if _HYPHEN.search(word):
                        words.update(_HYPHEN.split(word))
                if line:
                    broken = ends_broken
    return frozenset(words)


def _join_fragments(blocks: Sequence[Block]) -> list[Block]:
    """Put back together paragraphs that a page or column break split into two blocks.

    A block that ``continues`` (it starts flush at the top of a column, or in lowercase)
    joins the body block before it, unless that one ended a sentence and this one starts a
    new one. Headings, headers and footers never join. Sidenotes read between the two
    halves (a PDF reads a sidenote after the paragraph it starts beside) are passed over:
    the paragraph is joined, and they're read after it. A sidenote never joins anything,
    and nothing joins one.

    Text read out of place (``Block.out_of_place``: a PDF caption, and the lines under it
    that may be its tail) is passed over the same way, and never joins anything. But where
    the paragraph before it ended a sentence and it was plainly cut ("…Some native grasses
    can" over "be difficult to tell apart", or a word broken by a hyphen at its end), the
    block that carries on joins it instead. A tail with no full stop, or one that ends in a
    dash, before a block that starts with a capital isn't joined: captions often have no
    full stop, and may end in a dash, and that block is most likely a new sentence.
    """
    result: list[Block] = []
    at = -1  # where the last block in result that isn't passed over is
    for block in blocks:
        joined = _joined_by(result, at, block)
        if joined is not None:
            before = result[joined]
            result[joined] = Block(
                (*before.lines, *block.lines),
                before.role,
                before.page,
                None,
                before.continues,
                out_of_place=before.out_of_place,
            )
        else:
            if not (block.sidenote or block.out_of_place):
                at = len(result)
            result.append(block)
    return result


def _joined_by(result: Sequence[Block], at: int, block: Block) -> int | None:
    """Where in ``result`` the block that ``block`` carries on is, or None if it carries on
    none (see :func:`_join_fragments`). ``at`` is where the last block in ``result`` that
    isn't passed over is (-1 for none)."""
    if not block.continues or block.sidenote or block.out_of_place:
        return None

    def joins(before: Block) -> bool:
        return (
            block.role is before.role
            and block.role in (Role.BODY, Role.FOOTNOTE)
            and before.band is None
            and block.band is None
            and carries_on(before.lines, block.lines)
        )

    previous = result[at] if at >= 0 else None
    aside = len(result) - 1 if result and result[-1].out_of_place else None
    if previous is not None and joins(previous) and _unfinished(previous.lines):
        return at
    if aside is not None and joins(result[aside]) and _cut(result[aside].lines, block.lines):
        return aside
    if previous is not None and joins(previous):
        return at
    return None


def _cut(before: Sequence[str], after: Sequence[str]) -> bool:
    """Whether there's a strong sign that the lines ``after`` carry on the lines ``before``
    out of place (a caption's tail): ``before`` ends in a word broken over the line (a
    hyphen right after a letter or digit, "Anglo-", or a soft hyphen), or it stops partway
    through a sentence and ``after`` starts in lowercase. A caption often has no full stop,
    and a block at the top of a page is taken to carry on just by starting flush, so a
    missing full stop alone isn't enough. Nor is a dash: one set apart (" -"), typed as two
    hyphens ("--"), or an en or em dash may end a caption, or a line of verse set under it,
    as well as cut it. So after a dash, only a block that starts in lowercase joins."""
    last = _plain(before[-1]).rstrip() if before else ""
    first = after[0].lstrip() if after else ""
    if not last or not first:
        return False
    if _BROKEN_WORD.search(last):
        return True
    return _unfinished(before) and _starts_lowercase(first)


def _unfinished(lines: Sequence[str]) -> bool:
    """Whether the last of ``lines`` stops partway through a sentence: it ends in a hyphen
    or a dash, or doesn't end a sentence."""
    last = _plain(lines[-1]).rstrip() if lines else ""
    if not last:
        return False
    return last.endswith((*_HYPHENS, _SOFT_HYPHEN, "\u2014", "\u2013")) or not (
        _ENDS_SENTENCE.search(last)
    )


def carries_on(before: Sequence[str], after: Sequence[str]) -> bool:
    """Whether the lines ``after`` may carry on the text of the lines ``before``: its last
    line ends in a hyphen or a dash, or doesn't end a sentence, or ``after`` starts in
    lowercase."""
    first = after[0].lstrip() if after else ""
    if not first or not before or not _plain(before[-1]).strip():
        return False
    return _unfinished(before) or _starts_lowercase(first)


# --- Paragraph text: markers, links, captions -------------------------------------------------

_MARKER = re.compile(f"{MARKER_START}([^{MARKER_END}]*){MARKER_END}")
_STRAY_MARKS = re.compile(f"[{MARKER_START}{MARKER_END}]")
# A footnote's own label at its start: a marker, "*", "†", or a number of up to three digits
# with a space, the end, or "." or ")" after it ("12 See", "3. Ibid.", "4) Cf."). A number
# run straight into a capital is a label only in marker brackets: "1The…", as LibreOffice
# sets a note's own label, is marked by the reader that confirmed it (the PDF reader, where a
# raised marker in the page's text points at it, and the scanned one). Unmarked, it may be
# the note's own word ("3Com made…", "3M sold…", "100Mbit links…"), so its digits are read:
# a doubtful label spoken rather than real text lost. A number that goes on
# ("1865 was", "1,000 men", "3.5 metres", "19th", "3:16", "3%") or starts a formula ("1 + x")
# isn't a label, so none of its digits are cut. Nor is a number whose thousands go on after
# a space ("1 000 men", "10 000"), as French and SI books set them. Any space, and any
# number of them, counts there, since the HTML and EPUB readers turn a narrow no-break
# space into a plain one. Nor is a number with a narrow, thin or figure space and a digit
# after it (after a "." or ")" too: "12.\u202f000"), a whole number before a fraction
# ("3 ½ miles", "3 1/2 miles", as plain-text books write it), or a number before a
# spaced percent, per-mille or degree sign ("50 % des", as French sets it). No note's
# text opens with one of those. So a note labelled "12" that opens with a three-digit
# number ("12 250 men") reads its label too, as English rules read "12 250" as one number:
# a doubtful label is spoken rather than real digits lost. A note that opens "12 men came"
# can't be told from one labelled "12", so there the number goes as the label.
_NOTE_LABEL = re.compile(
    rf"^\s*(?:{MARKER_START}[^{MARKER_END}]*{MARKER_END}"
    r"|\d{1,3}(?:[.)](?!\d)(?![\u2007\u2009\u202f]\d)"
    r"|(?=\s|$)(?!\s+\d{3}(?!\d))(?![\u2007\u2009\u202f]\d)(?!\s+\d{1,3}[/\u2044]\d)"
    r"(?!\s+[-+=<>/%\u2030\u2031\u00b0\u00b1\u00d7\u00f7\u2212\u2260\u2264\u2265\u2248"
    r"\u00bc-\u00be\u2150-\u215e]))"
    r"|[*\u2020\u2021\u00a7\u00b6#]+)\s*"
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
    r"|\[\s*illustration\b(?:[^\[\]]|\[[^\[\]]*\])*\]\s*$"  # "[_Copyright 1894_]" may be inside
    r")",
    re.IGNORECASE,
)
CAPTION_MAX_WORDS = 80
CAPTIONS_IN_A_ROW = 50  # how far past a caption the text after it is looked for
# The start of a caption, read strictly: the whole number ("3.2", "3.2.1", "3-2", "IV",
# "3.2a", "3.2(a)"), then punctuation that no digit follows. The number is atomic: the stop
# inside "3.2" is never taken for the one after it, or "Figure 3.2 shows how the yield rose"
# would be a caption.
_FIGURE = r"(?:fig(?:ure)?\.?|plate|illus(?:tration)?\.?|table|map|chart|diagram|exhibit)\s+"
_CAPTION_LABEL = re.compile(
    rf"^\s*{_FIGURE}"
    r"(?>(?:\d+|[ivxlc]+)(?:[.\-\u2010\u2011\u2013]\d+)*[a-z]?(?:\s?\(\w{1,3}\))?)"
    r"\s*(?P<stop>[:.\u2014\u2013|])(?!\d)",
    re.IGNORECASE,
)
# A figure's name at the start of a block, whatever follows it, capitalized as captions print
# it: a line of text that starts "figure is a square" doesn't name figure "i".
_FIGURE_NAME = re.compile(
    rf"^\s*(?=[A-Z])(?i:{_FIGURE})"
    r"(?>(?:\d+|[IVXLC]+)(?:[.\-\u2010\u2011\u2013]\d+)*(?:(?<=\d)[a-zA-Z])?"
    r"(?:\s?\(\w{1,3}\))?)(?!\w)"
)
_OPENING_MARKS = " \t\"'\u201c\u2018"
# What follows "Fig. 3." when it's a caption's key to the parts of a drawing ("a, nucleus; b,
# wall"), not a sentence that goes on in lowercase.
_PART_LETTER = re.compile(r"[a-z]\s*[,;:)\]=\u2014\u2013]")
# Words that lead into a figure's name when a sentence is cut after them ("…as we saw in" /
# "Fig. 3. It then went on").
_LEADS_ON = frozenset(
    {"also", "and", "as", "at", "between", "both", "but", "by", "compare", "consider", "for",
     "from", "if", "in", "into", "is", "like", "of", "on", "or", "see", "than", "that",
     "through", "to", "under", "unlike", "upon", "was", "when", "where", "whereas", "while",
     "with"}
)  # fmt: skip

# Words that can't be the last before a figure's name, or the last of a caption's title.
_NEEDS_A_NOUN = frozenset({"the", "a", "an", "its", "their", "our", "your", "his", "my"})
_TITLE_GOES_ON = _NEEDS_A_NOUN | frozenset({"of", "and", "or", "nor", "&"})


def _names_a_figure(text: str) -> bool:
    """Whether a paragraph no longer than a caption opens with a figure's name and a stop
    ("Figure 3: …"), or with a number that has a stop in it ("Figure 3.2 shows…"). Every
    caption does (see :func:`is_caption`), and so may text."""
    plain = _plain(text)
    return _CAPTION.match(plain) is not None and len(plain.split()) <= CAPTION_MAX_WORDS


def is_caption(text: str) -> bool:
    """Whether a paragraph is a figure or table caption ("Figure 3: …", "[Illustration]").

    A paragraph that only names a figure ("Figure 3.2 shows…", "Table 4.1 lists…", "Fig. 3.
    is…") isn't one. Nor is "Figure 3.2 The yield of wheat", with no punctuation after the
    number: a caption read aloud is noise, and a paragraph left out is lost."""
    if not _names_a_figure(text):
        return False
    plain = _plain(text)
    if plain.lstrip().startswith("["):
        return True
    label = _CAPTION_LABEL.match(plain)
    if label is None:
        return False
    rest = plain[label.end() :].lstrip()
    if label["stop"] != "." or not rest:
        return True
    # "Table I. was the first", "Fig. 3., which": the stop is the number's own.
    return rest[0] not in ",;)]" and (not rest[0].islower() or bool(_PART_LETTER.match(rest)))


def _is_bare_label(text: str) -> bool:
    """Whether a line is only a figure's label with a full stop: "Fig. 26."."""
    plain = _plain(text)
    label = _CAPTION_LABEL.match(plain)
    return label is not None and label["stop"] == "." and not plain[label.end() :].strip()


def _labels_apart(blocks: Sequence[Block]) -> tuple[Block, ...]:
    """``blocks``, with a figure's bare label on a line of its own ("Fig. 26.") apart from the
    text under it in its block on a PDF's page, where that text starts in lowercase. Together
    they read like a sentence about the figure ("Fig. 26. was the first"), so the PDF reader,
    which goes by :func:`is_caption`, leaves them in one block. But a sentence's line isn't so
    short: the figure stands in a paragraph, which goes on under it ("…In" / "Fig. 26." /
    "each of the two triangles…"), so the label is out of place in it, as a caption is. (Not
    in a block longer than a caption, which is read whole: the label would be left out.)

    So is a title that's read ("Figure 3.2 The yield of wheat.") over the rest of a sentence
    that the text before it stops partway through."""
    result: list[Block] = []
    for block in blocks:
        if (
            block.page is not None
            and block.role is Role.BODY
            and not (block.scanned or block.sidenote)
            and len(block.lines) > 1
            and _starts_lowercase(_plain(block.lines[1]))
            and (_opens_with_label(block) or _opens_with_title(result, block))
        ):
            result.append(replace(block, lines=block.lines[:1], continues=False, out_of_place=True))
            block = replace(block, lines=block.lines[1:], continues=True)
        result.append(block)
    return tuple(result)


def _opens_with_label(block: Block) -> bool:
    """Whether a block no longer than a caption has only a figure's label on its first line,
    and the PDF reader didn't take it for a caption."""
    return (
        _is_bare_label(block.lines[0])
        and _names_a_figure(" ".join(block.lines))
        and not is_caption(" ".join(block.lines[:2]))
    )


def _opens_with_title(before: Sequence[Block], block: Block) -> bool:
    """Whether a block's first line is a figure's whole title, after text (``before``) that
    stops partway through a sentence."""
    title = _plain(block.lines[0]).rstrip()
    if not _titles_a_figure(title) or _ENDS_SENTENCE.search(title) is None:
        return False
    text = _text_before(before)
    return text is not None and _stops_short(text)


def _titles_a_figure(text: str) -> bool:
    """Whether a block opens with a figure's name and, with no punctuation, a title: "Figure
    3.2 The yield of wheat", or the name alone. In a sentence, a lowercase word or
    punctuation comes after the name ("Figure 3.2 shows…", "Figure 3.2, which…")."""
    plain = _plain(text)
    name = _FIGURE_NAME.match(plain)
    if name is None or len(plain.split()) > CAPTION_MAX_WORDS:
        return False
    title = plain[name.end() :].lstrip(_OPENING_MARKS)
    return not title or title[0].isupper() or title[0].isdigit()


def _cuts_a_paragraph(flow: Sequence[Block], block: Block, after: Iterable[Block]) -> bool:
    """Whether a printed block that opens with a figure's name, and is read, is out of place
    in the text around it (``flow`` before it, ``after`` after it), as the captions that the
    PDF reader finds are: a paragraph its figure cut ("…better than the far-" / "Figure 3.2
    The yield of wheat" / "mers who had not") is joined past it, and it's read after.

    A title always is: no sentence goes on with one. A sentence ("Figure 3.2 shows…") may be
    the text's own, cut by a page itself ("Figure 3.2 shows how the" / "yield rose"), so it's
    out of place only where that can't be: after a word broken in two, or where the text after
    it goes on in lowercase and only the text before it can be what goes on."""
    text = " ".join(block.lines)
    if (
        block.page is None
        or block.role is not Role.BODY
        or (block.sidenote or block.out_of_place or block.scanned)
        or _FIGURE_NAME.match(_plain(text)) is None
        or len(_plain(text).split()) > CAPTION_MAX_WORDS
        or is_caption(text)  # one that's read: see _cut_sentence
    ):
        return False
    if _titles_a_figure(text):
        return True
    before = _text_before(flow)
    if before is None or before.role is not Role.BODY or not _stops_short(before):
        return False
    if _breaks_a_word(before):
        return True
    if _stops_short(block):
        # It stops partway too. Only text that can't lead into it was cut by it.
        cut = _last_word(before) in _NEEDS_A_NOUN
    else:
        cut = not (block.continues and _leads_on(before))
    return cut and _resumes_in_lowercase(after)


def _resumes_in_lowercase(after: Iterable[Block]) -> bool:
    """Whether the next text in ``after`` carries on a paragraph, starting in lowercase. The
    captions, notes and the like before it are passed over."""
    for following in itertools.islice(after, CAPTIONS_IN_A_ROW):
        if following.role is Role.HEADING:
            return False
        if (
            following.role is not Role.BODY
            or following.band is not None
            or (following.sidenote or following.out_of_place)
            or _titles_a_figure(" ".join(following.lines))
        ):
            continue
        return following.continues and _starts_lowercase(_plain(following.lines[0]))
    return False


def _ends_caption(title: Block, block: Block) -> bool:
    """Whether a printed block is the next line of a figure's title that's read out of place
    (see :func:`_cuts_a_paragraph`): "Figure 3.2 The yield of wheat" over "in the north", or
    "Figure 3.2 The yield of" over "Wheat". It's set apart from the text, so it isn't flush."""
    if (
        block.page is None
        or block.page != title.page
        or not title.out_of_place
        or block.role is not Role.BODY
        or block.band is not None
        or (block.sidenote or block.out_of_place or block.scanned or block.continues)
        or not _titles_a_figure(" ".join(title.lines))
        or not _stops_short(title)
    ):
        return False
    if _starts_lowercase(_plain(block.lines[0])):
        return True
    goes_on = _breaks_a_word(title) or _last_word(title) in _TITLE_GOES_ON
    return goes_on and len(block.lines) == 1 and not _FIGURE_NAME.match(_plain(block.lines[0]))


def _takes_in_text(block: Block, words: Container[str]) -> bool:
    """Whether a printed caption's lines hold a line of text that opens by naming a figure
    ("Figure 1: The yields of the" over "Figure 3.2 shows how they rose"), or its label is only
    whole with its second line ("Table 4.1" over "\u2014 Counties"). The PDF reader gives a
    caption its lines by :func:`is_caption`, one at a time, so a line that isn't a caption's to
    it may be taken in: then the block is read whole, rather than text left out with it."""

    def only_named(text: str) -> bool:
        return _names_a_figure(text) and not is_caption(text)

    lines = block.lines
    return len(lines) > 1 and (
        only_named(join_lines(lines[:1], words)) or any(only_named(line) for line in lines[1:])
    )


def _cut_sentence(flow: Sequence[Block], block: Block, after: Iterable[Block]) -> bool | None:
    """Whether a block that starts like a caption goes on with a sentence that a page break
    (or a paragraph break inside it) cut: "…as we saw in" before "Fig. 3. It then went on".
    True if it does, False if it may (so it's read, where it is), None if it's a caption.
    ``flow`` is the text before it in its chapter and ``after`` the blocks after it.

    A caption may also stand in a paragraph its figure cut ("…the sides of the well, and" /
    "Figure 3: Alice, falling" / "noticed that…"). Then the text after it starts in lowercase,
    and it's a caption, unless it reads "Fig. 3." and stops partway through a sentence itself,
    so the text after may go on from it: that can't be told. In a PDF only "Fig. 3."
    counts, not "Figure 3:". On one of its pages, where the lines over a figure often stop
    short, the line before must lead into the figure's name. Before a bare label ("Fig. 3.") it
    must too, and be on another page."""
    label = _CAPTION_LABEL.match(_plain(" ".join(block.lines)))
    printed = block.page is not None
    if label is None or block.sidenote or (printed and label["stop"] != "."):
        return None
    before = _text_before(flow)
    if before is None or before.role is not Role.BODY or not _stops_short(before):
        return None
    if _names_a_figure(before.lines[0]) or (printed and _breaks_a_word(before)):
        return None  # a list of figures, not a sentence, or a word its figure cut
    if printed:
        bare = _is_bare_label(" ".join(block.lines))
        same_page = block.page == before.page
        if (bare and same_page) or ((bare or same_page) and not _leads_on(before)):
            return None
    last = block
    for following in itertools.islice(after, CAPTIONS_IN_A_ROW):
        if following.role is not Role.BODY or following.band is not None or following.sidenote:
            continue
        if following.out_of_place:  # maybe the rest of this block: see Block.out_of_place
            last = following
        elif is_caption(text := " ".join(following.lines)) or _titles_a_figure(text):
            continue
        elif _starts_lowercase(_plain(following.lines[0])):
            return False if label["stop"] == "." and _stops_short(last) else None
        else:
            break
    return True


def _text_before(flow: Sequence[Block]) -> Block | None:
    """The last block of the text's own: not a sidenote, or one read out of place."""
    return next((b for b in reversed(flow) if not (b.sidenote or b.out_of_place)), None)


def _last_word(block: Block) -> str:
    """A block's last word, casefolded, without its note markers and the marks before it."""
    words = _MARKER.sub("", block.lines[-1]).split() if block.lines else []
    return words[-1].lstrip("([\"'\u201c\u2018").casefold() if words else ""


def _leads_on(block: Block) -> bool:
    """Whether a block's last word leads into a name ("…as we saw in")."""
    return _last_word(block) in _LEADS_ON


def _breaks_a_word(block: Block) -> bool:
    """Whether a block ends in a word broken over the line ("far-"; not a range, "1914-")."""
    last = _MARKER.sub("", block.lines[-1]).rstrip() if block.lines else ""
    return _BROKEN_WORD.search(last) is not None and not last[-2:-1].isdigit()


def _stops_short(block: Block) -> bool:
    """Whether a block's last line stops partway through a sentence, its note markers aside."""
    return bool(block.lines) and _unfinished((_MARKER.sub("", block.lines[-1]),))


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
            # An empty one (a note with no label) removes nothing. The HTML and EPUB readers
            # put a word break inside a marker after a number ("1905<sup>1</sup>"), which
            # isn't part of the label.
            if label := match.group(1).strip():
                log.append(("footnote-markers", label, page))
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
# A part's heading by its number: "Part One", "VOLUME II", a play's "ACT I" or "Scene 2", or
# an ordinal first ("FIRST PART", "The Second Book"); see _find_matter. Acts and scenes aren't
# numbered chapters: in a Complete Works the first play's "ACT I" would end the search for
# front matter, and the later plays' contents would be read.
_PART_HEADING = re.compile(
    rf"^\W*(?:(?:part|book|volume|vol\.|act|scene)\s+{NUMBER_PATTERN}\b|"
    rf"(?:the\s+)?(?:{_ORDINAL_WORD})\s+(?:part|book|volume|act)\b)",
    re.IGNORECASE,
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
# A copyright page that says it is one ("All rights reserved", an ISBN) fits on two pages.
COPYRIGHT_PAGE_WORDS = 1000
# A list's entries are short: under ENTRY_WORDS words. Prose is paragraphs longer than
# ENTRY_WORDS that end a sentence and aren't full of numbers (see _is_prose). A list is mostly
# not prose, and never has PROSE_RUN paragraphs of prose of PROSE_WORDS or more in a row. A
# paragraph of PROSE_WORDS or more that ends a sentence is prose to _has_prose.
ENTRY_WORDS = 15
PROSE_WORDS = 40
PROSE_RUN = 3
NUMBERS_IN_A_LIST = 0.1  # a list's lines run together: this share of the words are numbers
# A contents entry that starts like one ("Chapter IV.", "In which…") is under this many words.
ENTRY_MAX_WORDS = 100
# A contents list run together into one paragraph (as the TXT reader keeps one) holds at
# least this many chapter entries ("CHAPTER II.", "Chap. IV"): see _is_entry.
RUN_TOGETHER_ENTRIES = 3
# A section titled "Contents" holding more than this share of the book's words swallowed some
# of the book, unless most of its words are in lines with the marks of a list (see _swallowed).
# Real contents pages are a few percent of their book (2.5% at most in the sweep's books).
CONTENTS_SHARE = 0.1
# A contents list ends its section: after the list's last line, the lines that are neither a
# list's nor a title's (a poem or a scene the heading swallowed) hold fewer than this many
# words (see _ends_with_its_list).
CONTENTS_TAIL_WORDS = 4
# A short section that holds this many lines of text (not a title page's lines), or one such
# line that ends a sentence, is the book's own, such as a play's cast or an epigraph, not a
# title page (see _has_text_of_its_own).
TEXT_LINES = 3
# A line of up to this many words that holds the book's title or its author's name is a title
# page's ("The Great Gatsby by F. Scott Fitzgerald"). A longer one is a sentence that names
# them (see _is_line_of_text).
TITLE_PAGE_NAME_WORDS = 12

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
# An e-book producer's note: a Project Gutenberg header, a transcriber's note, a "Millennium
# Fulcrum Edition" note.
_PRODUCER_NOTE = re.compile(
    r"\bproject\s+gutenberg\b|\be-?books?\b|\btranscriber\b|\bdistributed\s+proofread|"
    r"\bmillennium\s+fulcrum\b",
    re.IGNORECASE,
)
# A producer's credit at the start of a line: "Produced by volunteers.", "Etext prepared by…",
# "(Additional editing by Jose Menendez)".
_PRODUCED_BY = re.compile(
    r"^\W*(?:e-?text\s+)?(?:additional\s+)?"
    r"(?:produced|prepared|transcribed|digiti[sz]ed|scanned|proofread|editing)\s+by\b",
    re.IGNORECASE,
)
# A title page's other lines: who published or printed it and when, what it comes with.
_TITLE_PAGE_LINE = re.compile(
    r"^\W*(?:(?:first|originally)\s+)?(?:published|printed|reprinted|issued|entered)\b|"
    r"^\W*(?:with|containing)\s+(?:[\w\u2019']+\s+){0,3}(?:illustrations|plates|drawings|"
    r"engravings|notes|maps|portraits?|an?\s+(?:introduction|preface|memoir))\b|"
    r"^\W*(?:in\s+\w+\s+volumes|a\s+new\s+edition|new\s+edition)\b",
    re.IGNORECASE,
)
# A line that ends a sentence (not a colon, which a publisher's place ends with: "LONDON:").
_ENDS_A_SENTENCE = re.compile(r"[.!?\u2026][\"'\u201d\u2019)\]]*$")
# Where a book's title gives way to its subtitle (see _main_title).
_SUBTITLE = re.compile(r"[:;(\[]|,\s*(?:or|and)\b", re.IGNORECASE)
_EDGE_PUNCTUATION = re.compile(r"^[\W_]+|[\W_]+$")
# A chapter's entry in a list of chapters: "CHAPTER 1.", "CHAPTER II", "Chap. IV".
_CHAPTER_ENTRY = re.compile(r"\bchap(?:ter|\.)\s+(?:\d+|[ivxlcdm]+)\b", re.IGNORECASE)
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
# A page or chapter number as a word of its own: "12", "12.", "(14)", "XII", "IV.", "I.".
_NUMBER_TOKEN = re.compile(
    rf"[(\[]?(?:\d+|(?=[IVXLCDM]{{2}}){_ROMAN.upper()}|[IVXLCDM]\.)[.,:;)\]]*"
)
# How a contents entry may start: with its chapter's number ("Chapter IV.", "BOOK II. —") or
# with the old synopsis words ("In which", "Containing", "Wherein", "Treats of"). A bare
# number ("IV.") isn't enough: numbered paragraphs of prose start so too (Marcus Aurelius).
_ENTRY_START = re.compile(
    rf"\s*(?:(?:chapter|chap\.|part|book|volume|vol\.|stave|letter|canto)\s+{NUMBER_PATTERN}"
    r"\s*[.:,\u2014\u2013-]|in\s+which\b(?!\s+case)|wherein\b|containing\b|"
    r"(?:which\s+)?treats\s+of\b|treating\s+of\b|(?:showing|shewing)\s+how\b)",
    re.IGNORECASE,
)
# What a contents list's line may hold besides the title it lists: a label and a number at its
# start ("Chapter IV.", "12.", "BOOK THE FIRST—") and a page number at its end ("..... 12").
_LIST_LABEL = r"(?:chapter|chap\.|part|book|volume|vol\.|stave|letter|canto|act|scene|section)"
_ENTRY_NUMBER = re.compile(rf"^\W*(?:{_LIST_LABEL}\s+)?{NUMBER_PATTERN}\b(?:\W+|$)", re.I)
_ENTRY_PAGE = re.compile(r"(?:\s*\.{2,}|\s)\s*(?:\d{1,4}|[ivxlc]{1,6})\s*$", re.IGNORECASE)
# Where an entry starts in entries run together: "PART ONE PART TWO", "CHAPTER ONE PLAYING
# PILGRIMS CHAPTER TWO…", "1. The Pickwickians 2. The first Day's Journey…".
_RUN_ENTRY = re.compile(
    rf"(?<!\w)(?:{_LIST_LABEL}\s+{NUMBER_PATTERN}\b|(?:\d{{1,3}}|(?-i:[IVXLC]{{1,7}}))\.(?=\s))",
    re.IGNORECASE,
)
# Dot leaders and the page number after them, anywhere in a line: lines of a contents page
# run together ("Curvature of Curves . . . . 109 XIII. Other Useful Dodges . . . . 120").
_LEADERS = re.compile(r"(?:\.\s?){4,}")
_PAGE_AFTER_LEADERS = re.compile(r"\s*(?:\d{1,4}|(?-i:[ivxlc]{1,6}))\b")
# A line that ends a clause: a poem's or a play's line, not a title's.
_ENDS_CLAUSE = re.compile(r"[,;:!?\u2014\u2013-][\"'\u201d\u2019)\]]*$")
_WORD_EDGES = "\"'\u201c\u201d\u2018\u2019()[]_*.,;:!?"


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
    """Whether most of these lines (at least three), and most of their words, end with
    ``pattern``: a list of illustrations doesn't make the preface before it a list."""
    texts = [_plain(line).strip() for line in lines if any(c.isalpha() for c in line)]
    matched = [text for text in texts if _ends_with(text, pattern)]
    words = sum(len(text.split()) for text in texts)
    listed = sum(len(text.split()) for text in matched)
    return len(matched) >= 3 and len(matched) >= 0.5 * len(texts) and listed >= 0.5 * words


def _full_of_numbers(words: Sequence[str]) -> bool:
    numbers = sum(1 for word in words if _NUMBER_TOKEN.fullmatch(word))
    return numbers >= NUMBERS_IN_A_LIST * len(words)


def _is_entry(paragraph: str) -> bool:
    """Whether a paragraph is a contents entry, or entries run together.

    An entry starts like one (see _ENTRY_START) and is short enough to be one: "Chapter IV.
    In which the lamp is found by the river." Entries run together into one paragraph, as the
    TXT reader keeps a list ("VOLUME I. CHAPTER I. ANCESTRY--BIRTH--BOYHOOD. CHAPTER II. WEST
    POINT--GRADUATION. …"), hold RUN_TOGETHER_ENTRIES chapter entries or more, and each of
    them, like whatever comes before the first ("VOLUME I."), is short enough to be one. A
    chapter run together into one paragraph ("CHAPTER I. It was a dark night…") is too long.
    """
    if _ENTRY_START.match(paragraph) is not None and len(paragraph.split()) < ENTRY_MAX_WORDS:
        return True
    starts = [match.start() for match in _CHAPTER_ENTRY.finditer(paragraph)]
    if len(starts) < RUN_TOGETHER_ENTRIES:
        return False
    return all(
        len(paragraph[start:end].split()) < ENTRY_MAX_WORDS
        for start, end in zip([0, *starts], [*starts, len(paragraph)], strict=True)
    )


def _is_prose(paragraph: str, length: int = PROSE_WORDS) -> bool:
    """Whether a paragraph reads as prose: at least ``length`` words, ending a sentence, not
    full of numbers, and not a contents entry. Lines of a list are short, or don't end a
    sentence ("Treats of the place where Oliver Twist was born"), or end in page numbers, or
    start like an entry ("Chapter i. The introduction to the work, or bill of fare to the
    feast."). Run together, they're full of numbers ("Chapter I. Down the Rabbit-Hole
    Chapter II. …", "Agassiz, 139. Alps, 365."), or full of chapter entries that are each
    short enough to be one, however long their titles (see :func:`_is_entry`)."""
    words = paragraph.split()
    return (
        len(words) >= length
        and _ENDS_SENTENCE.search(paragraph[-8:]) is not None
        and not _full_of_numbers(words)
        and not _is_entry(paragraph)
    )


def _has_prose_run(chapter: Chapter) -> bool:
    """Whether a section has a run of paragraphs of prose (see PROSE_WORDS), which no list
    has. A preface with a list of illustrations after it is still a preface."""
    run = 0
    for paragraph in chapter.paragraphs:
        run = run + 1 if _is_prose(paragraph) else 0
        if run >= PROSE_RUN:
            return True
    return False


def _mostly_listed(chapter: Chapter) -> bool:
    """Whether most of a section's words are in lines of a list, with no run of prose."""
    prose = sum(len(p.split()) for p in chapter.paragraphs if _is_prose(p, ENTRY_WORDS + 1))
    return prose <= 0.5 * _words(chapter) and not _has_prose_run(chapter)


def _is_list_line(paragraph: str) -> bool:
    """Whether a paragraph has the marks of a contents list: it's an entry ("Chapter IV. In
    which…") or entries run together (see :func:`_is_entry`), ends in a page number, or is
    full of numbers (topics and their pages run together: "The Flat, 2. The Pier-Glass, 4.").
    A play's speeches and a poem's lines have none of them."""
    return (
        _is_entry(paragraph)
        or _ends_with(paragraph, _ENDS_WITH_PAGE)
        or _full_of_numbers(paragraph.split())
    )


def _swallowed(chapter: Chapter, book_words: int) -> bool:
    """Whether a section titled "Contents" holds too much of the book to be a list of it:
    more than CONTENTS_SHARE of its words, unless most of those are in lines with the marks
    of a list (see :func:`_is_list_line`), as a long contents page in a short book is. A
    play's short speeches, or poems set a line to a paragraph, look like lines of a list,
    but a list is never a tenth of its book. The swallowed part may be well under a
    quarter: poems after a long introduction, or the first of several books of them."""
    words = _words(chapter)
    if words <= CONTENTS_SHARE * book_words:
        return False
    listed = sum(len(p.split()) for p in chapter.paragraphs if _is_list_line(p))
    return listed <= 0.5 * words


def _entry_key(text: str) -> str:
    """A contents line or a section's title without its label, number and page number, to
    match one to the other: "I. Down the Rabbit-Hole ..... 1" and "CHAPTER I. Down the
    Rabbit-Hole" are both "downtherabbithole"."""
    text = _plain(text).strip()
    page = _ENTRY_PAGE.search(text, max(0, len(text) - LINE_END_CHARACTERS))
    if page is not None:
        text = text[: page.start()]
    return _comparable(_ENTRY_NUMBER.sub("", text, count=1))


def _title_keys(chapters: Sequence[Chapter]) -> frozenset[str]:
    """The sections' titles, as a contents list may name them (see :func:`_entry_key`)."""
    return frozenset(
        key
        for chapter in chapters
        for key in (_entry_key(chapter.title), _comparable(chapter.title))
        if key
    )


class _TitleKeys(Container[str]):
    """The sections' titles (see :func:`_title_keys`), worked out the first time a contents
    list is checked: most books have one contents page, and a book of thousands of sections
    with none costs nothing (the window cleans the book again on every switch change)."""

    def __init__(self, chapters: Sequence[Chapter]) -> None:
        self._chapters = chapters
        self._keys: frozenset[str] | None = None

    def __contains__(self, key: object) -> bool:
        if self._keys is None:
            self._keys = _title_keys(self._chapters)
        return key in self._keys


def _names_a_section(paragraph: str, titles: Container[str]) -> bool:
    """Whether a short line is only a label and a number ("Chapter 3", "VOLUME I") or names a
    section of the book (``titles``, see :func:`_title_keys`), with or without its number and
    page: "Down the Rabbit-Hole ..... 1" for "CHAPTER I. Down the Rabbit-Hole"."""
    if len(paragraph.split()) >= ENTRY_MAX_WORDS:
        return False
    comparable = _comparable(paragraph)
    key = _entry_key(paragraph)
    return bool(comparable) and (not key or key in titles or comparable in titles)


def _entries_run_together(paragraph: str) -> bool:
    """Whether a paragraph is a list's entries run together, each starting with a label and its
    number or with a number ("PART ONE PART TWO PART THREE", "1. The Pickwickians 2. The first
    Day's Journey…"): RUN_TOGETHER_ENTRIES of them or more, under ENTRY_MAX_WORDS words each on
    average (a synopsis can be longer: The Innocents Abroad's), and the last one too."""
    starts = [match.start() for match in _RUN_ENTRY.finditer(paragraph)]
    return (
        len(starts) >= RUN_TOGETHER_ENTRIES
        and len(paragraph.split()) < ENTRY_MAX_WORDS * len(starts)
        and len(paragraph[starts[-1] :].split()) < ENTRY_MAX_WORDS
    )


def _has_leaders(paragraph: str) -> bool:
    """Whether a line has dot leaders before a page number anywhere in it."""
    return any(
        _PAGE_AFTER_LEADERS.match(paragraph, match.end()) for match in _LEADERS.finditer(paragraph)
    )


def _is_listed(paragraph: str, titles: Container[str]) -> bool:
    """Whether a line has the marks of a contents list's line: those of :func:`_is_list_line`,
    a label and number alone or a section's title (see :func:`_names_a_section`), entries run
    together, or dot leaders before a page number. A poem's lines and a play's speeches have
    none of them."""
    return (
        _is_list_line(paragraph)
        or _names_a_section(paragraph, titles)
        or _entries_run_together(paragraph)
        or _has_leaders(paragraph)
    )


def _is_title_line(paragraph: str) -> bool:
    """Whether a line reads as titles in a list: not ending a clause (with a comma, a
    semicolon, a colon, a question or exclamation mark or a dash), and its words of four
    letters or more capitalised: "One Dollar and Eighty-Seven Cents", "PREFACE.", or titles run
    together ("Economy Where I Lived, and What I Lived For Reading Sounds Solitude"), where a
    misprinted entry may be in lowercase (at most a tenth of those words: "… THE JUNIPER-TREE
    the juniper-tree. THE WEDDING OF MRS FOX …"). Not a poem's line ("Thou still unravish'd
    bride of quietness,") or a play's ("HORATIO. Friends to this ground.")."""
    if not paragraph.strip() or _ENDS_CLAUSE.search(paragraph):
        return False
    words = [
        word
        for word in (word.strip(_WORD_EDGES) for word in paragraph.split())
        if sum(character.isalpha() for character in word) >= 4
    ]
    lowercase = sum(1 for word in words if not word[:1].isupper())
    return lowercase * 10 <= len(words)


def _strongly_listed(paragraph: str, titles: Container[str]) -> bool:
    """Whether a line has a mark only a list's line has: it's an entry ("Chapter IV. In
    which…") or entries run together, it names a section of the book ("Down the Rabbit-Hole
    1") or is a label and its number ("VOLUME I"), or it has dot leaders before a page number.
    A number alone ("1819."), a short line with a year in it ("Winchester, 1819.", "September
    19, 1819") or a speech ending in "I." has the other marks of a list's line (see
    :func:`_is_listed`), and so has a poem's date or a preface's signature."""
    if _is_entry(paragraph) or _entries_run_together(paragraph) or _has_leaders(paragraph):
        return True
    if not _names_a_section(paragraph, titles):
        return False
    return bool(_entry_key(paragraph)) or not _BARE_NUMBER.match(_plain(paragraph))


def _is_note_line(paragraph: str) -> bool:
    """Whether a line is an e-book producer's (a transcriber's note): a list's apparatus, not a
    poem's or a scene's line. An editor's note after a list ("[Redactor's Note—Some endnotes
    are by Poe…]") isn't one: the section is read, list and all, rather than lose the note."""
    return bool(_PRODUCER_NOTE.search(paragraph))


def _ends_with_its_list(chapter: Chapter, titles: Container[str]) -> bool:
    """Whether a contents section ends with its list: after the list's last line, the lines
    that don't read as titles (see :func:`_is_title_line`) or a note (see
    :func:`_is_note_line`) hold fewer than CONTENTS_TAIL_WORDS words. A heading swallows what
    comes after it, so a poem or a scene the reader filed under "Contents" follows the list,
    and its lines aren't a list's. A synopsis between the entries is the list's own.

    A line with a list's marks (see :func:`_is_listed`) ends the list only if it closes one
    (see :func:`_closes_a_list`). A poem's date ("1819.", "September 19, 1819"), a preface's
    place and date ("Winchester, 1819.") or a speech ending in "I." after the poem or the
    scene has a list's marks too, but no list before it: it adds nothing to the tail, and the
    poem or scene before it is the tail, so the section is read."""
    paragraphs = chapter.paragraphs
    tail = 0
    for index in range(len(paragraphs) - 1, -1, -1):
        paragraph = paragraphs[index]
        if _is_listed(paragraph, titles):
            if _closes_a_list(paragraphs, index, titles):
                return True
        elif not _is_title_line(paragraph) and not _is_note_line(paragraph):
            tail += len(paragraph.split())
            if tail >= CONTENTS_TAIL_WORDS:
                return False
    return True


def _closes_a_list(paragraphs: Sequence[str], index: int, titles: Container[str]) -> bool:
    """Whether the line at ``index``, which has a list's marks, is the last of a list: the
    lines with a list's marks that end there (titles and notes between them aside) are
    RUN_TOGETHER_ENTRIES or more, or one of them has a mark only a list's line has (see
    :func:`_strongly_listed`). A poem's date, or its place and its date, doesn't close one."""
    listed = 0
    for paragraph in reversed(paragraphs[: index + 1]):
        if _is_listed(paragraph, titles):
            listed += 1
            if listed >= RUN_TOGETHER_ENTRIES or _strongly_listed(paragraph, titles):
                return True
        elif not _is_title_line(paragraph) and not _is_note_line(paragraph):
            return False
    return False


def _is_a_list(chapter: Chapter, titles: Container[str]) -> bool:
    """Whether a short section is a contents list by its text alone: most of its words in lines
    with the marks of a list (see :func:`_is_listed`), holding RUN_TOGETHER_ENTRIES entries or
    more ("Índice: I, II, III, IV…"; a line full of numbers counts each one), and nothing after
    the list (see :func:`_ends_with_its_list`). A part's heading alone ("VOLUME I") isn't one.
    """
    listed = [p for p in chapter.paragraphs if _is_listed(p, titles)]
    entries = sum(
        max(1, sum(1 for word in p.split() if _NUMBER_TOKEN.fullmatch(word))) for p in listed
    )
    words = sum(len(p.split()) for p in listed)
    return (
        entries >= RUN_TOGETHER_ENTRIES
        and 2 * words >= _words(chapter)
        and _ends_with_its_list(chapter, titles)
    )


def _holds_text(chapter: Chapter, titles: Container[str]) -> bool:
    """Whether a short section holds a paragraph of the book's own: PROSE_WORDS words or more,
    most of them in lower case, without a list's marks. A title page's lines are short or
    capitalised. A preface or a poem filed with them (A Christmas Carol's, Leaves of Grass's)
    is not."""
    for paragraph in chapter.paragraphs:
        words = paragraph.split()
        if len(words) < PROSE_WORDS:
            continue
        lower = sum(1 for word in words if word.strip(_WORD_EDGES)[:1].islower())
        if 2 * lower >= len(words) and not _is_listed(paragraph, titles):
            return True
    return False


def _holds_own_paragraph(chapter: Chapter) -> bool:
    """Whether a section holds a paragraph of the book's own: FRONT_MATTER_WORDS words or more,
    with no copyright notice in it and not an e-book producer's. A preface a "Copyright"
    heading swallowed has them. A copyright page's long paragraphs are its notices ("All rights
    reserved. No part of…"), and the long paragraphs of Standard Ebooks' "Uncopyright" are
    about the ebook."""
    return any(
        len(paragraph.split()) >= FRONT_MATTER_WORDS
        and not _COPYRIGHT_NOTICE.search(paragraph)
        and not _PRODUCER_NOTE.search(paragraph)
        for paragraph in chapter.paragraphs
    )


def _looks_like(
    kind: Matter, chapter: Chapter, book_words: int, titles: Container[str] = frozenset()
) -> bool:
    """Whether a section whose title says it's ``kind`` looks like one, in a book of
    ``book_words`` words whose sections are titled ``titles`` (see :func:`_title_keys`).

    A heading can swallow the book: in an old Project Gutenberg file whose stories sit one
    heading level down, the "CONTENTS" section holds every story after the list. So a
    contents list must be short, or mostly lines of a list and not a large share of the
    book, and it must end with its list, not a poem or a scene (see _ends_with_its_list). A
    copyright page must be short, and hold no paragraph of the book's own (see
    :func:`_holds_own_paragraph`). A huge section of prose is never either, and a long section
    is never a title page or a dedication. (An index comes last, so all it can swallow is
    more back matter.)
    """
    words = _words(chapter)
    if kind is Matter.FRONT:
        return words < SHORT_SECTION_WORDS
    if kind is Matter.COPYRIGHT:
        if words >= COPYRIGHT_PAGE_WORDS or _holds_own_paragraph(chapter):
            return False
        # A longer one's text must say so too (see _says_copyright), and its title is as good
        # a sign as being at the front: one sign is enough without a paragraph of prose.
        return words < SHORT_SECTION_WORDS or _says_copyright(chapter, front=True)
    if kind is Matter.CONTENTS:
        if not _ends_with_its_list(chapter, titles):
            return False
        if words < FRONT_MATTER_WORDS:
            return True
        return _mostly_listed(chapter) and not _swallowed(chapter, book_words)
    return True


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
    entries = [p for p in chapter.paragraphs if len(p.split()) < ENTRY_WORDS]
    listed = sum(len(p.split()) for p in entries)
    return len(entries) >= 3 and listed * 2 >= _words(chapter) and not _has_prose(chapter)


def _kind_by_title(
    chapter: Chapter, book_title: str, book_words: int, titles: Container[str] = frozenset()
) -> Matter | None:
    """The kind of matter a section's title says it is, in a book of ``book_words`` words
    whose sections are titled ``titles``, if its text agrees (see :func:`_looks_like`). A
    title that says one thing and text that says another is no guide: the text is checked
    next. A list of illustrations is read no more than the contents, however long, if it
    reads as a list (see :func:`_reads_as_list`). A short preface is a preface, even of an
    edition ("Preface to the Second Edition"): see _is_short_preface. A section titled with
    the book's own title is a half-title page only if it holds nothing but a title page's
    lines: The Gold-Bug's epigraph under its title is the book's (see
    :func:`_has_text_of_its_own`).
    """
    if _PICTURE_LIST.search(chapter.title) and _reads_as_list(chapter):
        return Matter.CONTENTS  # a list of illustrations, however long
    words = _words(chapter)
    for kind, pattern in _TITLES.items():
        if kind is not Matter.PREVIEW and pattern.search(chapter.title):
            return kind if _looks_like(kind, chapter, book_words, titles) else None
    if words >= FRONT_MATTER_WORDS:
        return None  # a preface, an essay or a story, whatever its title
    edition = _SHORT_FRONT_TITLE.search(chapter.title)
    if edition and not _WRITTEN_TO_BE_READ.match(chapter.title):
        return Matter.FRONT
    if (
        _comparable(chapter.title)
        and _comparable(chapter.title) == _comparable(book_title)
        and not _has_text_of_its_own(chapter, book_title, (), titles)
        and not _has_prose(chapter)
    ):
        # A half-title page, not an epigraph, a motto or the text's opening paragraph under
        # the title.
        return Matter.FRONT
    return None


def skippable_by_title(title: str, book_title: str) -> bool:
    """Whether a section titled ``title`` could be taken for front or back matter by its title
    alone, at some length and some place in the book (see :func:`_find_matter`): a title that
    says contents, copyright, index, "Also by", title page, dedication, an edition, an
    epigraph or a preview of another book ("An Excerpt from…"), or that is the book's own
    title.

    The other rules judge a section by its text and size (a short untitled section in the
    opening run is front matter), so a title for which this is false can't by itself get a
    section skipped. A reader that has to guess where a section starts, or what titles it
    (the plain-text reader), uses this to keep its guesses from leaving text out.
    """
    # With no text, a section looks like whatever its title says (see _looks_like), so this
    # finds every title that could say so at some length.
    return _kind_by_title(Chapter(title, ()), book_title, 0) is not None or bool(
        _TITLES[Matter.PREVIEW].search(title)
    )


def reads_as_index(chapter: Chapter) -> bool:
    """Whether every paragraph of a section is an index's: entries that end in a page number
    ("Birds, golden, 1, 9"), or run together full of them ("Diary, 12. Fire, books by the,
    17."), or a letter heading them ("B"). A section titled "Index" that holds a note or a
    poem as well isn't. A reader that guesses where sections start (the plain-text reader)
    only lets one go as an index when nothing else can be in it."""
    return bool(chapter.paragraphs) and all(
        len(paragraph.strip()) <= 3
        or _INDEX_LINE.search(paragraph) is not None
        or _full_of_numbers(paragraph.split())
        for paragraph in chapter.paragraphs
    )


def is_matter_name(title: str, book_title: str) -> bool:
    """Whether ``title`` is nothing but the name of a section of front or back matter
    ("Contents.", "Index", "Dedication", "Copyright"; see :func:`_is_bare_title`). Not "The Law
    of Copyright", and not a preview's name ("Excerpt"), since a preview of another book
    takes every section after it."""
    return _is_bare_title(title, book_title) and not _TITLES[Matter.PREVIEW].search(title)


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


def _holds_prose(chapter: Chapter) -> bool:
    """Whether a section holds a paragraph of the book's own: FRONT_MATTER_WORDS words or more
    with no copyright notice in it. The Scarlet Letter's plain text opens with its copyright
    lines and the author's 250-word preface in one section, and the preface must be read; a
    copyright page's long paragraphs are its notices ("All rights reserved. No part of…")."""
    return any(
        len(paragraph.split()) >= FRONT_MATTER_WORDS and not _COPYRIGHT_NOTICE.search(paragraph)
        for paragraph in chapter.paragraphs
    )


def _front_by_look(
    chapter: Chapter, book_title: str, authors: Sequence[str], titles: Container[str] = frozenset()
) -> Matter | None:
    """What a short section in the opening run is, when its title and text don't say outright.

    A title with no text is front matter here, unless it heads a part (see
    :func:`_is_part_heading` and :func:`_find_matter`), or its title starts in lowercase and
    isn't a credit line: that's text carried on from a line before, taken for a heading
    ("called to order by the Speaker."). Otherwise the section is front matter only if it
    says so: it's an e-book producer's note, it opens with a heading the reader missed
    ("CONTENTS") and is what the heading says, it has no title and is a contents list (see
    :func:`_is_a_list`), or it reads like a title page (its title is the book's title or
    part of it, the author's name or a credit line such as "by Lewis Carroll"; it opens with
    the book's title or the author, or has a credit line such as "BY MARK TWAIN"; one without
    a title may name the book or its author in one of its first lines). Even then, a section
    that holds text of its own beside the title page's lines is part of the book (see
    :func:`_has_text_of_its_own`): an epigraph, a motto, a play's cast (whose first line may
    be the book's title: "HAMLET, Prince of Denmark.") or a preface. So is a section with a
    paragraph of prose (see :func:`_has_prose`), whatever its title: a fact sheet's opening
    paragraph under its title is its text. Anything else, such as a short poem, a prologue,
    an epigraph or a dedication without a heading, is part of the book (``titles`` are the
    sections' titles, for contents lists).
    """
    words = _words(chapter)
    if words >= FRONT_MATTER_WORDS:
        return None
    if words == 0:
        if _starts_lowercase(chapter.title) and not _is_credit(chapter.title):
            return None  # text carried on from the line before, read as a title: not one
        return Matter.FRONT
    if _PRODUCER_NOTE.search(" ".join((chapter.title, *chapter.paragraphs))):
        return Matter.FRONT
    opening = chapter.paragraphs[0]
    if len(opening.split()) <= 4:  # a heading, with the rest of the section under it
        kind = _kind_by_title(Chapter(opening, chapter.paragraphs[1:]), book_title, 0, titles)
        if kind is not None:
            return kind
    if not chapter.title and _is_a_list(chapter, titles):
        return Matter.CONTENTS
    if _has_prose(chapter):
        return None  # a title page has no paragraph of prose: this is the text's opening
    book = _word_list(book_title)
    names = [name for name in map(_word_list, authors) if name]
    if _has_text_of_its_own(chapter, book_title, names, titles):
        return None  # an epigraph, a cast or a preface, even under the title page's lines
    title = _word_list(chapter.title)
    if _within(title, book) or _within(book, title) or title in names:
        return Matter.FRONT
    if _is_credit_title(chapter.title, names):
        return Matter.FRONT
    first = _word_list(opening)
    if (first and first == book) or first in names or _is_credit(opening):
        return Matter.FRONT
    if chapter.title:
        return None
    if any(_PRODUCED_BY.match(paragraph) for paragraph in chapter.paragraphs):
        return Matter.FRONT  # "Produced by volunteers."
    # A title page without a heading: it opens with the book's title or author ("The Great
    # Gatsby by F. Scott Fitzgerald"), or one of its first lines is the title, the author or a
    # credit line.
    main = _word_list(_main_title(book_title))
    lines = [_word_list(paragraph) for paragraph in chapter.paragraphs[1:3]]
    if (
        _names_the_book(opening, book_title, names)
        or any(line and (line in (book, main, *names) or _within(line, book)) for line in lines)
        or any(_is_credit(paragraph) for paragraph in chapter.paragraphs[1:3])
    ):
        return Matter.FRONT
    return None


def _is_line_of_text(line: str, book_title: str, names: Sequence[Sequence[str]]) -> bool:
    """Whether a line of a short section is the book's own text, not a title page's: it has a
    word of four letters or more in lowercase (a title's words are capitalised), and it isn't
    a credit ("Translated by…"), an e-book producer's note, a copyright notice, a publisher's
    or printer's line, or a short line that names the book or its author (``names``; see
    :func:`_names_the_book`)."""
    words = line.split()
    if not any(
        sum(character.isalpha() for character in word) >= 4
        and word.strip(_WORD_EDGES)[:1].islower()
        for word in words
    ):
        return False
    return not (
        _is_credit(line)
        or _PRODUCER_NOTE.search(line)
        or _PRODUCED_BY.match(line)
        or _COPYRIGHT_NOTICE.search(line)
        or _TITLE_PAGE_LINE.match(line)
        or (len(words) <= TITLE_PAGE_NAME_WORDS and _names_the_book(line, book_title, names))
    )


def _has_text_of_its_own(
    chapter: Chapter, book_title: str, names: Sequence[Sequence[str]], titles: Container[str]
) -> bool:
    """Whether a short section holds text of the book's own, beside any title page's lines: a
    paragraph of prose (see :func:`_holds_text`), a line of text that ends a sentence (see
    :func:`_is_line_of_text`), or TEXT_LINES lines of text. An epigraph or a motto ("What ho!
    what ho! this fellow is dancing mad!") has one, and so has a play's cast ("CLAUDIUS, King
    of Denmark, Hamlet's uncle.") or a poem. A title page's lines are titles, names, credits
    and its publisher's. A list's lines aren't text (see :func:`_is_listed`)."""
    if _holds_text(chapter, titles):
        return True
    lines = [
        paragraph
        for paragraph in chapter.paragraphs
        if _is_line_of_text(paragraph, book_title, names) and not _is_listed(paragraph, titles)
    ]
    return len(lines) >= TEXT_LINES or any(_ENDS_A_SENTENCE.search(line) for line in lines)


def _main_title(book_title: str) -> str:
    """The book's title before its subtitle: "Frankenstein" for "Frankenstein; Or, The Modern
    Prometheus", "Walden" for "Walden, and On The Duty Of Civil Disobedience"."""
    return _SUBTITLE.split(book_title, maxsplit=1)[0]


def _names_the_book(line: str, book_title: str, names: Sequence[Sequence[str]]) -> bool:
    """Whether a line names the book: its title, its main title before the subtitle
    ("Frankenstein" for "Frankenstein; Or, The Modern Prometheus"), the title with a subtitle
    ("Walden; or, Life in the Woods" for "Walden"), a part of its title or the title with
    more ("The Great Gatsby by F. Scott Fitzgerald"), or one of its authors (``names``) or a
    line holding one's name ("THE PARISH BOY'S PROGRESS by Charles Dickens")."""
    words = _word_list(line)
    book = _word_list(book_title)
    main = _word_list(_main_title(book_title))
    # A line opening with "(" or "[" has no main title: it doesn't name a book whose own
    # main title is empty ("(Untitled)").
    line_main = _word_list(_main_title(line))
    return bool(words) and (
        words in (book, main)
        or (bool(line_main) and line_main in (book, main))
        or _within(words, book)
        or _within(book, words)
        or any(words == list(name) or _within(name, words) for name in names)
    )


def _is_part_heading(chapter: Chapter, book_title: str, authors: Sequence[str]) -> bool:
    """Whether a section that is only a title can be a part's heading ("Act I", "FIRST PART",
    "The Old World"), to be read like the later parts' headings. Not if its title names front
    matter ("Contents", "Dedication", "Epigraph": see :func:`_kind_by_title`), a preface or
    introduction (only a heading over the sections after it), an e-book producer, the book or
    its author (see :func:`_names_the_book`), or is a credit line ("Translated by W. K.
    Marriott", or "BY" alone over the author's name)."""
    title = chapter.title
    words = _word_list(title)
    if not words or words == ["by"] or chapter.paragraphs:
        return False
    names = [name for name in map(_word_list, authors) if name]
    return not (
        _kind_by_title(chapter, book_title, 0) is not None
        or _WRITTEN_TO_BE_READ.match(title)
        or _PRODUCER_NOTE.search(title)
        or _PRODUCED_BY.match(title)
        or _names_the_book(title, book_title, names)
        or _is_credit_title(title, names)
    )


def _says_copyright(chapter: Chapter, *, front: bool) -> bool:
    """Whether a short section's text says it's a copyright page. A notice or an ISBN does,
    unless the section also holds a paragraph of the book's own (see _holds_prose). Where it
    was printed and the Library of Congress's data are only signs, which a note or an
    afterword can mention too: they count in a section without a paragraph of prose, and
    after the story it takes both, or a printer's line that is all the section says."""
    text = " ".join(chapter.paragraphs)
    if _COPYRIGHT_NOTICE.search(text):
        return not _holds_prose(chapter)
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
    if _has_prose_run(chapter):
        return None  # a contents list or an index has no paragraphs of prose
    if _looks_listed(lines, _INDEX_LINE) and not front:
        return Matter.INDEX
    if _looks_listed(lines, _ENDS_WITH_PAGE) or _marked_listed(lines, listed):
        return Matter.CONTENTS if front else Matter.INDEX
    return None


def _introduces_a_preview(chapter: Chapter, words: int) -> bool:
    """Whether a section's title ("A Sneak Peek at Book Two") or its short opening ("Read on
    for an excerpt from…") says another book's preview starts with it."""
    if _TITLES[Matter.PREVIEW].search(chapter.title):
        return True
    opening = chapter.paragraphs[0] if chapter.paragraphs else ""
    return words < SHORT_SECTION_WORDS and _PREVIEW_TEXT.match(opening) is not None


def _find_preview(
    chapters: Sequence[Chapter], sizes: Sequence[int], story_start: int, last: int | None
) -> int:
    """Where another book's preview starts among ``chapters`` (``sizes`` are their words), or
    ``len(chapters)`` if there's none. A preview runs from its introduction to the end.

    A section in the second half whose title or short opening says so starts one (see
    :func:`_introduces_a_preview`), if it comes after the last numbered chapter or the
    numbering starts again with it (the excerpt's "Chapter 1"). A first "Chapter 1" after
    sections without numbers doesn't start one: those may be the book's own introduction and
    prologue. In a book without numbered chapters, a title could be a story's own ("An
    Excerpt from a Diary"), so there the section must also be much shorter than the book's
    sections: a full-length story is never a preview.

    The title and opening are checked first, and each section's chapter number is read
    once, so the search takes a time in proportion to the book's length.
    """
    count = len(chapters)
    start = max(story_start + 1, count // 2)
    numbers = [_chapter_number(chapter.title) for chapter in chapters] if last is not None else []
    reached = max((n for n in numbers[:start] if n is not None), default=0)
    earlier = sorted(sizes[story_start:start])  # the sections before, for the typical length
    for index in range(start, count):
        if _introduces_a_preview(chapters[index], sizes[index]):
            if last is None:
                typical = statistics.median(earlier)
                if sizes[index] < SHORT_SECTION_WORDS and sizes[index] * 4 < typical:
                    return index
            elif index > last or (reached >= 2 and _next_number(numbers, index) == 1):
                return index
        if last is None:
            bisect.insort(earlier, sizes[index])
        else:
            reached = max(reached, numbers[index] or 0)
    return count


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
    weaker titles only for short sections) and its text agrees (see _looks_like), or its
    text does (copyright notice, contents lines…). In a book without numbered chapters, both
    count only in the opening run (the sections before the first one that is part of the
    book), except a title that is all a name for front matter ("Contents", "Frontispiece."),
    which counts anywhere in the opening part. A contents list must end its section: a poem
    or a scene after it is the book's (see _ends_with_its_list). In the opening run, a
    section under 100 words is also front matter if it looks it (see _front_by_look); a
    short poem, an epigraph or a cast is kept. So is a short section with text whose title
    says it's a preface, foreword, introduction or prologue: it's written to be read, and the
    opening run goes on after it, so the front matter after it is still found. The same goes
    for a short untitled piece that doesn't look like front matter. A title with no text
    right before a section of the book heads a part, as "Act I" or "FIRST PART" does, and is
    read like the later parts' headings (see _is_part_heading). Back matter is looked for
    after the last numbered chapter: index, "Also by", copyright, and previews of another
    book, which run from their introduction ("Read on for an excerpt…") to the end. In a book
    without numbered chapters, only the closing run of such sections counts. A book that
    would be all front and back matter has none.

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
    sizes = [_words(chapter) for chapter in chapters]
    book_words = sum(sizes)
    titles = _TitleKeys(chapters)

    run = True  # still in the opening run: every section so far is front matter (or is read
    # without ending it: see `prefaces`)
    prefaces: set[int] = set()  # short prefaces and untitled pieces read in the opening run
    for index in range(first if first is not None else min(count, OPENING_SECTIONS)):
        if first is None and not run and index >= count // 2:
            break  # without numbered chapters, the opening part is in the first half
        chapter = chapters[index]
        kind = _kind_by_title(chapter, book_title, book_words, titles)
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
            if kind is Matter.CONTENTS and not _ends_with_its_list(chapter, titles):
                kind = None  # a list, and the poem or scene after it
        if kind is None and run and _is_short_preface(chapter):
            prefaces.add(index)
            continue  # read however short, and the opening run goes on after it
        if kind is None and run and index < OPENING_SECTIONS:
            kind = _front_by_look(chapter, book_title, authors, titles)
            if kind is None and not chapter.title and sizes[index] < FRONT_MATTER_WORDS:
                # A short piece without a title (an epigraph, a cast, a note) is read, but
                # it doesn't end the opening run: the title page and contents after it are
                # still found.
                prefaces.add(index)
                continue
        if kind is Matter.INDEX:  # an index can't come first
            kind = Matter.CONTENTS
        run = run and kind is not None  # a section of the book itself ends the opening run
        kinds[index] = kind
    # A title alone right before a section of the book heads a part ("Act I", "FIRST PART"):
    # it's read, as the later parts' headings are. From the last, so a part's heading over its
    # subtitle's ("BOOK ONE", "The Arrival") is read with it. The first section must be
    # numbered as a part: otherwise it's the book's own heading over the rest ("<h1>The
    # Book</h1>"). A short preface or untitled piece in the opening run isn't the book yet:
    # the title page's last piece may come before it. But a title numbered as a part ("ACT
    # I", "BOOK ONE") over one heads its part: the piece is the part's opening (a scene's
    # setting, a stage direction).
    for index in range(count - 2, -1, -1):
        numbered_part = _PART_HEADING.match(chapters[index].title) is not None
        if (
            kinds[index] is Matter.FRONT
            and kinds[index + 1] is None
            and (index + 1 not in prefaces or numbered_part)
            and (index > 0 or numbered_part)
            and _is_part_heading(chapters[index], book_title, authors)
        ):
            kinds[index] = None

    story_start = next((i for i, kind in enumerate(kinds) if kind is None), count)
    preview = _find_preview(chapters, sizes, story_start, last)
    back_start = max(story_start + 1, (last + 1) if last is not None else 0)
    for index in range(count - 1, story_start, -1):
        chapter = chapters[index]
        by_title = _kind_by_title(chapter, book_title, book_words, titles)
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


def _next_number(numbers: Sequence[int | None], index: int) -> int | None:
    """The chapter number at ``index`` or within the two sections after it, if any."""
    return next((n for n in numbers[index : index + 3] if n is not None), None)
