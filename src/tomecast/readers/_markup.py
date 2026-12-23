"""Shared pieces for readers that turn (X)HTML into paragraphs and chapters.

The EPUB reader and the HTML reader both walk markup the same way, so the walking, the
forgiving parsing and the chapter assembly live here. Everything is untrusted input: XML is
parsed without loading DTDs or touching the network, and the only entities expanded are simple
text entities a document defines itself (see :func:`_expand_internal_subset`) and, in a format
that's only XML (FB2), HTML's named entities (see :func:`expand_html_entities`).

Books tag their own parts, and the walker uses the tags instead of guessing:

- **Never read:** the head, scripts, styles, page-number markers (see
  :func:`_is_page_number`), ruby text over a word, Project Gutenberg boilerplate (and old
  Gutenberg header and footer lines, wherever they sit), text a reader never sees
  (``hidden``, ``aria-hidden="true"``, inline ``display:none``, SVG titles and
  descriptions), and sections tagged as a copyright page, colophon, list of illustrations or
  tables, table of contents, index, landmarks or page list. A chapter that opens with such a
  section and has nothing else (the contents entry for a colophon) is dropped, so its title
  isn't read on its own.
- **Notes:** a note reference (``epub:type="noteref"``, Gutenberg's note links, and a plain
  link into the book raised or bracketed as a note's label, see :func:`_is_noteref`) is
  wrapped in :data:`~tomecast.book.MARKER_START` and :data:`~tomecast.book.MARKER_END`, so
  cleanup's footnote-markers rule removes it, and note text (``epub:type`` footnote or endnote(s),
  Gutenberg's ``class="foot"``) is :attr:`~tomecast.book.Role.FOOTNOTE`, so the footnotes
  switch decides where it's read. The link from a note back to its reference ("↩",
  Gutenberg's "(return)") is never read. A raised number never runs into a number or word
  before it ("1905<sup>1</sup>" is "1905 1", not "19051"; see
  :meth:`DocumentWalker._ends_in_word`).
- **Formulas:** MathML's parts are kept apart, as text prep reads them ("10^6", "½"), and what
  it doesn't show (its TeX source) isn't read; see :func:`mathml_text`.
- **Headings:** an ``<hgroup>``'s parts, and paragraphs typed title, subtitle or label, count
  as heading text when a chapter's opening headings are checked against its title.
- **Captions:** a picture's caption (see :func:`_is_caption`) is
  :attr:`~tomecast.book.Role.CAPTION`, so cleanup's captions switch decides whether it's
  read. One in a heading with text of its own is read after the heading, and kept out of the
  chapter's title.
"""

from __future__ import annotations

import io
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from html import escape
from html.entities import html5
from itertools import takewhile
from pathlib import Path
from typing import Literal

import lxml.html
from lxml import etree

from tomecast.book import MARKER_END, MARKER_START, Chapter, RawChapter, Role
from tomecast.book import Block as RawBlock
from tomecast.chunking import normalize_whitespace
from tomecast.cleanup import CAPTION_MAX_WORDS, FRONT_MATTER_WORDS, is_numbered_chapter
from tomecast.readers import _maths
from tomecast.readers._decoding import decode_markup, needs_readable_text, readable_text
from tomecast.readers.errors import InvalidEbookError

# The most bytes read from a single-file book (HTML, FB2, TXT), so a huge file can't use all
# memory. An HTML book's markup has the tighter limit on one file below; its pictures, carried
# inside the page, only this one and the book's.
MAX_FILE_BYTES = 64 * 1024 * 1024

# Limits on the markup a book may have, checked before it's parsed (see MarkupBudget). A small
# zip can hold a lot of markup, and parsed markup takes far more memory than its bytes: a 25 KB
# EPUB holding 16 MB of "<p>a</p>" took 700 MB to read. Real books are far below these: the
# Complete Works of Shakespeare (Project Gutenberg's EPUB) has 7 MB of markup, 230,000 tags and
# no file over 0.3 MB.
MAX_DOCUMENT_BYTES = 16 * 1024 * 1024  # one markup file: an EPUB's XHTML, or an HTML book
# All the bytes of a book's markup files, pictures inside them included (but not the pictures
# that are files of their own). It's no less than MAX_FILE_BYTES, so an HTML book of that size,
# its pictures inside it, is read.
MAX_BOOK_MARKUP_BYTES = 64 * 1024 * 1024
# All the tags in a book's markup, counted by their "<" (but a DOCX's end tags, see
# MarkupBudget.take).
MAX_TAGS = 2_000_000

# A picture (or other file) carried inside the markup as a base64 data: URI, as an HTML book
# saved as one file has them (pandoc's --embed-resources, a browser's "save as one file"). Its
# base64 isn't counted toward the limit on one file (see MarkupBudget.take). It may be wrapped
# in lines (at 76 characters, as MIME and Python's base64.encodebytes write it), so whitespace
# is part of it. The media type is kept short and has no ":", so a file full of "data:" can't
# make the search slow.
_EMBEDDED_FILE = re.compile(
    rb"data:[\w.+/;=-]{0,128};base64,([A-Za-z0-9+/\s]+(?:=\s*){0,2})", re.IGNORECASE
)
# Each "/" or run of whitespace in that base64 counts as this many bytes of markup. Out of
# place (in a tag, not in a quoted value), either one starts a new attribute (a run of spaces
# starts only one). Ordinary markup needs at least two bytes for one (a space and a letter), and
# these count twice that, which leaves room for the bytes around them that aren't counted. The
# densest such page under the limit took 530 MB to read, and one of ordinary markup, with an
# attribute in every two bytes, 580 MB. A picture's base64 has a "/" in about every 64
# characters, and wrapped, a line break in every 77 (however far its lines are indented), so
# pictures count for a sixteenth to an eighth of their size.
_SLASH_BYTES = 4
_WHITESPACE_RUN = re.compile(rb"\s+")
# A data: URI that's the value of an attribute (src="data:…"), as a picture inside a page is.
# It only says which a book has too much of, pictures or text, when it's refused.
_PICTURE_VALUE = re.compile(rb"=\s*[\"']?\Z")

_EPUB_TYPE = "{http://www.idpf.org/2007/ops}type"

# Elements that start and end a paragraph. Text is gathered up to the next block boundary, so
# a block nested in another (a <p> in a <blockquote>) is emitted once, as its own paragraph.
_BLOCK_TAGS = frozenset(
    {
        "p", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "address", "hr",
        "ul", "ol", "li", "dl", "dt", "dd",
        "table", "caption", "thead", "tbody", "tfoot", "tr", "td", "th",
        "html", "body", "div", "section", "article", "aside", "header", "footer", "nav", "main",
        "figure", "figcaption", "hgroup", "details", "summary", "center",
    }
)  # fmt: skip
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
# <title> is the page's name, not book text, even where the HTML parser puts it in the body.
# Ruby text (<rt>, in <rtc> when there are several) is a reading guide set over a word, like
# the furigana "ねこ" over "猫", and <rp> holds the brackets shown around it where ruby can't
# be drawn: only the word itself is read.
_NEVER_READ_TAGS = frozenset({"head", "title", "script", "style", "rt", "rp", "rtc"})
_GUTENBERG_IDS = frozenset({"pg-header", "pg-footer"})
_SKIPPED_CLASSES = frozenset({"pg-boilerplate"})
# A page-number marker is skipped only if it holds no more than a page's label ("12", "[Pg
# 12]", "{iv}"): a malformed book may wrap real paragraphs in one.
_PAGE_LABEL_MAX_CHARS = 20
# What a caption goes with (see _is_caption).
_PICTURE_TAGS = frozenset({"img", "image", "svg", "picture", "object"})
_SVG_NAMESPACE = "{http://www.w3.org/2000/svg}"
_SVG_UNSEEN_TAGS = frozenset({"desc", "metadata"})  # an SVG's descriptions, never drawn
_DISPLAY_NONE = re.compile(r"(?:^|;)\s*display\s*:\s*none\b", re.IGNORECASE)

# MathML (see mathml_text). An <annotation> is a formula's source (its TeX, say), and an
# <mphantom> holds its place without being drawn: a reader sees neither.
_MATHML_ANNOTATIONS = frozenset({"annotation", "annotation-xml"})
_MATHML_UNSEEN_TAGS = _MATHML_ANNOTATIONS | {"mphantom"}
# Its elements that set their parts above, below or in front of each other.
_MATHML_LAYOUT = frozenset(
    {
        "mfrac", "msup", "msub", "msubsup", "mroot", "msqrt", "mfenced", "munder", "mover",
        "munderover",
    }
)  # fmt: skip
_NO_LINE = re.compile(r"\s*0")  # a fraction's line, 0 thick: "n" over "k", as in "n choose k"
# Its parts that are kept apart from what's around them: a table's cells, the rows of worked
# sums, and content MathML, which says what a formula means and draws nothing between its parts.
_MATHML_ITEMS = frozenset(
    {
        "mtd", "msrow", "mmultiscripts",
        "apply", "bind", "bvar", "ci", "cn", "condition", "csymbol", "degree", "interval",
        "lambda", "list", "lowlimit", "matrixrow", "otherwise", "piece", "sep", "set", "uplimit",
        "vector",
    }
)  # fmt: skip

# Sections that aren't the book's text, as the book tags them (epub:type, and ARIA roles).
_JUNK_TYPES = frozenset(
    {
        "copyright-page", "colophon", "loi", "lot", "toc", "toc-brief", "index", "landmarks",
        "page-list",
    }
)  # fmt: skip
_JUNK_ROLES = frozenset({"doc-colophon", "doc-toc", "doc-index", "doc-pagelist"})
# Note text: one footnote or endnote, or a section of them.
_NOTE_TYPES = frozenset({"footnote", "footnotes", "endnote", "endnotes", "rearnote", "rearnotes"})
_NOTE_ROLES = frozenset({"doc-footnote", "doc-endnote", "doc-endnotes"})
_NOTE_CLASSES = frozenset({"foot", "footnote", "footnotes"})  # Project Gutenberg's
# A note reference: the "1" in the text that points to a note.
_NOTEREF_CLASSES = frozenset({"fnanchor", "noteref", "footnote-ref"})
# A link from a note back to where it's referenced.
_BACKLINK_CLASSES = frozenset({"footnote-back"})
_BACKLINK_TARGETS = ("linknoteref", "fnanchor")  # Project Gutenberg's, lowercased
# What a note reference or a back-link says: "1", "[12]", "2a", "iv", "*", "†", "↩", "return".
_NOTE_LABEL = re.compile(
    r"[\[(]?(?:\d{1,4}[a-z]?|[a-z]|[ivxlc]{1,6}|[*\u2020\u2021\u00a7\u00b6#\u2016]{1,3})[\])]?\.?",
    re.IGNORECASE,
)
# A raised number's start: digits, a minus and digits ("10<sup>-6</sup>"), or a bracket and
# digits ("1910<a>[2]</a>").
_RAISED_NUMBER = re.compile(r"[\[(]?[-\u2212]?\d")
_TRAILING_WORD = re.compile(r"[^\W_]+$")
# A label in square brackets, but not a year ("[1905]"), which may be the book's own text.
_BRACKETED_LABEL = re.compile(r"\[(?!\d{4}(?!\d))")
# Gutenberg's newer books put the brackets in the link: <a href="#footnote1tag">(return)</a>.
_BACKLINK_TEXT = re.compile(r"[\u21a9\u2191\u2934\ufe0e\ufe0f\s]+|return|\(return\)", re.IGNORECASE)
_CLOSING_BRACKETS = {"(": ")", "[": "]"}
_STARTS_CLOSED = re.compile(r"\s*[)\]]")
# Parts of a heading that aren't heading tags: <p epub:type="title"> in an <hgroup>.
_TITLE_TYPES = frozenset({"title", "subtitle", "label"})
_MARKED = re.compile(f"{MARKER_START}[^{MARKER_END}]*{MARKER_END}")

# Project Gutenberg's lines around the book: the book starts after the START line and ends
# before the END line. Older texts end at "End of the Project Gutenberg EBook of …", "End of
# Project Gutenberg's …" or "End of The Project Gutenberg Etext of …" instead. Everything after
# the end is cut, so that line only counts in exactly those shapes, with a capital "End", and
# only where a paragraph starts (at the start of the text or after a blank line): a sentence
# that wraps before "end of this Project Gutenberg eBook" must not end the book.
GUTENBERG_START = re.compile(
    r"^[ \t]*\*{2,}[ \t]*START OF (?:THE|THIS) PROJECT GUTENBERG E-?(?:BOOK|TEXT)\b.*$",
    re.IGNORECASE | re.MULTILINE,
)
GUTENBERG_END = re.compile(
    r"^[ \t]*\*{2,}[ \t]*END OF (?:THE|THIS) PROJECT GUTENBERG E-?(?:BOOK|TEXT)\b.*$"
    r"|(?:\A\s*|\n[ \t\r]*\n[ \t]*)(?-i:End|END) of (?:the |this )?Project Gutenberg"
    r"(?:['\u2019]s\b| E-?(?:BOOK|TEXT)\b).*$",
    re.IGNORECASE | re.MULTILINE,
)

_WORD = re.compile(r"[^\W_]+")
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}  # fmt: skip
_ROMAN_NUMERAL = re.compile(r"m{0,4}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})")
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_ORDINAL_WORDS = frozenset(
    {
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
        "tenth", "eleventh", "twelfth", "last",
    }
)  # fmt: skip

# Telling chapters from the sections of chapters (see _holds_chapters).
_CHAPTERS_PER_PART = 4  # a book's parts hold at least this many chapters each, on average
_INTRODUCTION_WORDS = 20  # a paragraph this long before a chapter's sections introduces them
_SECTION_NUMBER = re.compile(r"\s*\d+\.\d")  # "2.1 Background", "3.4.2 Results"
_PART_WORDS = frozenset({"part", "book", "volume", "vol", "act"})  # "Part One", "Book the First"
# Words that name a chapter when a number follows them: "Chapter 3", "Scene II", "Stave One".
_CHAPTER_WORDS = frozenset({"chapter", "chap", "scene", "stave", "letter", "canto"})
_NUMBER_LABELS = _PART_WORDS | _CHAPTER_WORDS
_CONTENTS_TITLES = (["contents"], ["table", "of", "contents"])

# Drop caps: an opening quotation mark a drop cap's picture may draw before its letter, the
# capitals that are words of their own, and the whitespace that shows no gap in HTML (any other
# space, like a no-break space, is a visible space between words).
_OPENING_QUOTES = "\"'\u201c\u2018\u201e\u201a\u00ab\u2039"
_ONE_LETTER_WORDS = frozenset({"A", "I", "O"})
_COLLAPSIBLE_SPACE = frozenset(" \t\n\r\f")
_FIRST_WORD = re.compile(r"[^\W\d_]+")


@dataclass(frozen=True, slots=True)
class Block:
    """One paragraph of text, and the level (1 to 6) of the heading it came from, if any.

    ``titled`` marks a paragraph that is all heading text without being a heading tag (the
    subtitle in an ``<hgroup>``), ``note`` one that is a footnote's or endnote's text, and
    ``caption`` one of a picture's caption, which is never heading text. Note references in
    ``text`` are wrapped in :data:`~tomecast.book.MARKER_START` and
    :data:`~tomecast.book.MARKER_END`.
    """

    text: str
    heading_level: int = 0
    titled: bool = False
    note: bool = False
    caption: bool = False

    @property
    def is_heading(self) -> bool:
        return self.heading_level > 0 or self.titled


@dataclass(frozen=True, slots=True)
class ChapterStart:
    """A new chapter starts here."""

    title: str


@dataclass(frozen=True, slots=True)
class SkippedSection:
    """A section the book tags as not being its text (a colophon, an index) was skipped here."""


Event = Block | ChapterStart | SkippedSection


@dataclass(frozen=True, slots=True)
class _Picture:
    """An image in a paragraph's text, kept until the paragraph ends to decide what's read."""

    alt: str  # whitespace-normalized


class DocumentWalker:
    """Walks one document in reading order, turning its blocks of text into paragraphs.

    Text is gathered until the next block boundary (the start or end of a block element), so
    a block's text, including inline children like ``<em>`` and ``<a>``, becomes one
    paragraph. A container's loose text around nested blocks is kept as paragraphs of its own.
    An image's alt text is read only where it stands for text: a drop cap's letters (see
    :func:`_drop_cap_letters`), a heading drawn as a picture, and words in another script
    drawn in a sentence (see :func:`_render`). What's skipped, and how notes, headings and
    captions are tagged, is in the module docstring.
    """

    def __init__(self, targets: Mapping[str, Sequence[str]]) -> None:
        self._targets = dict(targets)  # element id -> titles of the chapters starting there
        self._events: list[Event] = []
        self._pieces: list[str | _Picture] = []  # the paragraph so far: text and pictures
        self._has_text = False  # whether the paragraph so far has text besides pictures
        self._has_title_text = False  # whether some of its text is heading text (see Block)
        self._has_plain_text = False  # whether some of its text isn't
        self._detached_drop_cap = ""  # a drop cap that had a block to itself
        self._heading_depth = 0
        self._heading_level = 0  # the level of the outermost heading being read
        self._heading_has_own_text = False  # whether it has text besides captions
        self._caption_depth = 0  # how many captions we're in
        self._after_heading: list[Event] = []  # captions in the heading, read after it
        self._title_depth = 0  # how many <hgroup>s and title, subtitle or label parts we're in
        self._note_depth = 0  # how many notes we're in
        self._ended = False  # Project Gutenberg's end line was read: the rest is its license

    def walk(self, root: etree._Element) -> list[Event]:
        """Return the paragraphs and chapter starts of the document under ``root``."""
        self._visit(root)
        self._end_paragraph()
        return self._events

    def _visit(self, element: etree._Element) -> None:
        # libxml2 caps nesting at 256 levels, so this recursion stays well within Python's limit.
        if self._ended:
            return
        self._start_chapters_at(element)
        name = local_name(element)
        if name == "br":
            self._pieces.append(" ")
            return
        is_block = name in _BLOCK_TAGS
        is_heading = name in _HEADING_TAGS
        if is_block:
            self._end_paragraph()
        if _is_skipped(element, name):
            # A chapter pointed at inside a mark in the text that isn't read, like a page
            # number, starts right here. A skipped section that holds blocks of its own
            # (Project Gutenberg's license) starts none, because nothing in it is read.
            if not any(local_name(inner) in _BLOCK_TAGS for inner in element.iterdescendants()):
                self._start_chapters_within(element)
            # After any chapter it starts, so a chapter pointed at the section itself opens
            # with it (see assemble_raw_chapters).
            if _is_skipped_section(element):
                self._events.append(SkippedSection())
            return  # the caller still reads the text after it (its tail)
        if name == "img":
            self._pieces.append(_Picture(normalize_whitespace(element.get("alt") or "")))
            return
        if _is_noteref(element, name, plain=self._has_text):
            # A chapter pointed at inside it (an id on a <sup>'s link) still starts here.
            self._start_chapters_within(element)
            # A word break before a number that's kept (see _ends_in_word) goes
            # inside the marker, so it's removed with the note reference.
            label = element_text(element)
            gap = " " if _RAISED_NUMBER.match(label) and self._ends_in_word() else ""
            self._pieces.append(f"{MARKER_START}{gap}{label}{MARKER_END}")
            self._has_text = True
            return
        if name == "math" and not _holds_blocks(element):
            self._start_chapters_within(element)
            self._add(mathml_text(element))
            return
        if _starts_with_raised_number(element, name) and self._ends_in_word():
            self._pieces.append(" ")  # "300<sup>3</sup>" is "300 3", not "3003"
        if (
            not self._caption_depth
            and (not self._heading_depth or self._heading_has_own_text)
            and _is_caption(element, name)
        ):
            self._read_caption(element)
            return
        is_note = is_block and _is_note(element)
        is_title = name == "hgroup" or bool(element.attrib and epub_types(element) & _TITLE_TYPES)
        if is_heading:
            if self._heading_depth == 0:
                self._heading_level = int(name[1])
                self._heading_has_own_text = _has_text_besides_captions(element)
                # A chapter pointed at anywhere in a heading starts with the whole heading, so
                # the heading isn't split between two chapters.
                self._start_chapters_within(element)
            self._heading_depth += 1
        self._note_depth += is_note
        self._title_depth += is_title
        self._read_contents(element)
        if is_block:
            self._end_paragraph()
        if is_heading:
            self._heading_depth -= 1
            if self._heading_depth == 0:
                self._events.extend(self._after_heading)
                self._after_heading.clear()
        self._note_depth -= is_note
        self._title_depth -= is_title

    def _ends_in_word(self) -> bool:
        """Return whether the paragraph so far ends in a number or word that a raised number
        after it must be kept apart from, to be read as a number of its own: "1905<sup>1
        </sup>" isn't "19051", and "1990s<sup>2</sup>" isn't "1990s2".

        A single letter stays joined to it: Darwin's varieties "a<sup>1</sup>" and "m<sup>1
        </sup>" are read "a one" with the letter's name, but "a 1" would be read with the word
        "a". eSpeak reads a word and a number joined ("Paris2") as both anyway.
        """
        last = self._pieces[-1] if self._pieces else ""
        return isinstance(last, str) and _ends_in_word(last)

    def _read_contents(self, element: etree._Element) -> None:
        self._add(element.text)
        for child in element:
            tail = child.tail
            if isinstance(child.tag, str):  # an element, not a comment or entity reference
                self._visit(child)
                if tail and _STARTS_CLOSED.match(tail) and _is_backlink(child, local_name(child)):
                    tail = self._drop_brackets_around_backlink(tail)
            self._add(tail)

    def _read_caption(self, element: etree._Element) -> None:
        """Read a caption as paragraphs of its own, or, in a heading, set them aside to come
        after the heading."""
        in_heading = self._heading_depth > 0
        if in_heading:  # the heading's text goes on after it
            heading = self._pieces, self._has_text, self._events
            self._pieces, self._has_text, self._events = [], False, []
        else:
            self._end_paragraph()
        self._caption_depth += 1
        self._read_contents(element)
        self._end_paragraph()
        self._caption_depth -= 1
        if in_heading:
            self._after_heading.extend(self._events)
            self._pieces, self._has_text, self._events = heading

    def _drop_brackets_around_backlink(self, tail: str) -> str:
        """Return a skipped back-link's tail without the bracket that closed around it.

        Project Gutenberg's notes read ``31 (<a>return</a>) [The note.]``: with the link left
        out, the empty brackets go too.
        """
        last = self._pieces[-1] if self._pieces else ""
        before = last.rstrip() if isinstance(last, str) else ""
        closing = _CLOSING_BRACKETS.get(before[-1:])
        if closing is None or not tail.lstrip().startswith(closing):
            return tail
        self._pieces[-1] = before[:-1]
        return " " + tail.lstrip()[1:]

    def _start_chapters_at(self, element: etree._Element) -> None:
        for name in anchor_names(element):
            titles = self._targets.pop(name, ())
            if titles:
                self._end_paragraph()
                self._events.extend(ChapterStart(title) for title in titles)
                self._detached_drop_cap = ""  # a drop cap never carries into another chapter

    def _start_chapters_within(self, element: etree._Element) -> None:
        """Start, here, the chapters pointed at anywhere inside ``element``, in document order."""
        for inner in element.iterdescendants():
            if isinstance(inner.tag, str):
                self._start_chapters_at(inner)

    def _add(self, text: str | None) -> None:
        if text and not self._ended:
            self._pieces.append(text)
            if not text.isspace():
                self._has_text = True
                if self._title_depth:
                    self._has_title_text = True
                else:
                    self._has_plain_text = True

    def _end_paragraph(self) -> None:
        pieces, has_text = self._pieces, self._has_text
        titled = self._has_title_text and not self._has_plain_text
        self._pieces, self._has_text = [], False
        self._has_title_text = self._has_plain_text = False
        caption = self._caption_depth > 0
        heading_level = self._heading_level if self._heading_depth > 0 and not caption else 0
        pictures = [piece for piece in pieces if isinstance(piece, _Picture)]
        lone_drop_cap = _drop_cap_letters(pictures[0].alt) if len(pictures) == 1 else ""
        # Without text around it, a picture isn't part of a word, so it isn't read, except in a
        # heading drawn as a picture ("CHAPTER I. THE BURROW" in ornate type): its alt text is
        # the heading's words. A drop cap's letter is never a heading of its own, even in a
        # heading's markup: it starts the next paragraph, like any drop cap in its own block.
        if has_text:
            raw = self._without_gutenberg_lines(_maths.settled(_render(pieces)))
        elif heading_level and not lone_drop_cap:
            raw = " ".join(picture.alt for picture in pictures)
        else:
            raw = ""
        text = normalize_whitespace(raw)
        if text:
            if self._detached_drop_cap and not heading_level:
                text = _with_drop_cap(self._detached_drop_cap, raw, text)
            self._detached_drop_cap = ""
            self._events.append(
                Block(text, heading_level, titled and not caption, self._note_depth > 0, caption)
            )
        elif lone_drop_cap:
            self._detached_drop_cap = lone_drop_cap

    def _without_gutenberg_lines(self, text: str) -> str:
        """Cut a paragraph at Project Gutenberg's START and END lines, if it has them.

        Books from Gutenberg that don't tag their boilerplate (``id="pg-header"``) still have
        its lines, often in a bare ``<div>`` or ``<pre>``. Everything before the START line is
        the header, so the paragraphs read so far are dropped too; the END line, and everything
        after it in the document, is the license.
        """
        start = GUTENBERG_START.search(text)
        if start is not None:
            text = text[start.end() :]
            self._events = [event for event in self._events if not isinstance(event, Block)]
        end = GUTENBERG_END.search(text)
        if end is not None:
            text = text[: end.start()]
            self._ended = True
        return text


def _ends_in_word(before: str) -> bool:
    """Return whether text ends in a number or word that a raised number after it must be kept
    apart from (see :meth:`DocumentWalker._ends_in_word`)."""
    if before.endswith(MARKER_END):
        # A note reference just before: a number after it is kept apart from both the
        # reference, if it's read, and the number or word before it, if it isn't
        # ("1905<sup><a>1</a></sup><sup>2</sup>" isn't "19052").
        return True
    # Only the last two characters matter, and searching the whole text would take
    # quadratic time on a long run of letters followed by anything else.
    word = _TRAILING_WORD.search(before[-2:])
    return word is not None and (word[0][-1].isdigit() or len(word[0]) > 1)


def raised_apart(pieces: Sequence[str], raised: str) -> str:
    """Return raised text (a superscript, whole) as it goes after the pieces of text before it.

    One that starts with a number is kept apart from a number or word before it, the same way
    in every format: "10" and a raised "6" are "10 6", not "106", and "1905" and a raised "12"
    are "1905 12". Any other joins it, as the ending of an ordinal ("21st") or of a word ("Mr")
    does.
    """
    if not _RAISED_NUMBER.match(raised):
        return raised
    before = ""
    for piece in reversed(pieces):
        before = piece + before
        if len(before) > 1:
            break
    return f" {raised}" if _ends_in_word(before) else raised


def mathml_text(math: etree._Element) -> str:
    """Return a ``<math>`` element's text, its parts kept apart (see
    :mod:`tomecast.readers._maths`, whose ``settled`` finishes the text it's put in).

    What a reader never sees isn't read: annotations, which hold the formula's TeX source or
    its meaning, and phantoms. A formula with nothing to see is read from its ``alttext``, or
    else from its annotations, rather than not at all.
    """
    text = _mathml_row(math)
    if not _maths.settled(text).strip():
        annotations = [
            inner for inner in math.iterdescendants() if local_name(inner) in _MATHML_ANNOTATIONS
        ]
        sources = [readable_text(math.get("alttext") or "")]
        sources += [_maths.settled(_mathml_row(annotation)) for annotation in annotations]
        text = next((source for source in map(_maths.in_words, sources) if source), "")
    if (math.get("display") or "").strip().lower() == "block":  # on a line of its own
        return f" {text} "
    return text


def _mathml_row(element: etree._Element) -> str:
    """The text of an element's contents, as they're written."""
    parts = [element.text or ""]
    for child in element:
        if isinstance(child.tag, str):
            parts.append(_mathml_part(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _mathml_part(element: etree._Element) -> str:
    """The text of one element in a formula.

    One that sets its parts above, below or in front of each other is written as they're set,
    if it has just the parts it should. Otherwise they're kept apart, in order.
    """
    name = local_name(element)
    if _is_skipped(element, name) or name in _MATHML_UNSEEN_TAGS:
        return ""
    if _is_noteref(element, name):
        return f"{MARKER_START}{element_text(element)}{MARKER_END}"
    if name == "br":
        return " "
    if name == "mo" and (element.text or "").strip() == "-" and not len(element):
        return _maths.MINUS  # as it's drawn; eSpeak doesn't say a hyphen
    if name not in _MATHML_LAYOUT:
        row = _mathml_row(element)
        if name in _MATHML_ITEMS:
            return _maths.apart((row,))
        if name == "mi" and len(row.strip()) > 1 and row.strip().isalpha():
            return _maths.word(row)  # "sin", then "x"
        return row
    loose = element.text or ""
    parts: list[str] = []
    for child in element:
        if isinstance(child.tag, str) and local_name(child) not in _MATHML_ANNOTATIONS:
            parts.append(_mathml_part(child))
        loose += child.tail or ""
    if loose.strip():  # text where there should be none
        return _maths.apart((_mathml_row(element),))
    match name, parts:
        case "mfrac", [top, bottom] if not _NO_LINE.match(element.get("linethickness") or ""):
            return _maths.fraction(top, bottom)
        case "msup", [base, raised]:
            return _maths.power(base, raised)
        case "msub", [base, lowered]:
            return _maths.index(base, lowered)
        case "msubsup", [base, lowered, raised]:
            return _maths.index_and_power(base, lowered, raised)
        case "mroot", [radicand, degree]:
            return _maths.root(degree, radicand)
        case "msqrt", _:
            return _maths.root("", "".join(parts))
        case "mfenced", _:
            opening, closing = element.get("open", "("), element.get("close", ")")
            separators = "".join(element.get("separators", ",").split())
            return _maths.fenced(
                readable_text(opening).strip(),
                parts,
                readable_text(separators),
                readable_text(closing).strip(),
            )
        case "munder" | "mover" | "munderover", [base, *marks] if not any(
            any(map(str.isalnum, _maths.settled(mark))) for mark in marks
        ):
            return "".join((base, *marks))  # an accent or a bar on it
        case _:
            return _maths.apart(parts)


def _holds_blocks(element: etree._Element) -> bool:
    """Return whether an element holds a block of text. A ``<math>`` that does was never closed,
    and what follows it in the page is in it."""
    return any(local_name(inner) in _BLOCK_TAGS for inner in element.iterdescendants())


def _render(pieces: Sequence[str | _Picture]) -> str:
    """Join a paragraph's text and pictures into the text to read.

    A drop cap's letters start the word after them. A picture whose alt text is in a script
    other than Latin that the paragraph's own words don't use, like a Greek motto in an
    English sentence, is words that were drawn (old books set Greek and Hebrew this way), so
    its alt text is read in its place, as a word of its own. Any other alt text describes a
    picture ("Map of the island", "Fleuron"), so it isn't read. That includes alt text in the
    Latin script in a book in another script, where transcribers describe pictures in English,
    and any alt text in a paragraph with no words of its own, whose script can't be told.
    """
    own_scripts = _scripts("".join(piece for piece in pieces if isinstance(piece, str)))
    parts: list[str] = []
    for index, piece in enumerate(pieces):
        if isinstance(piece, str):
            parts.append(piece)
            continue
        letters = _drop_cap_letters(piece.alt)
        if letters:
            parts.append(letters)  # no space after it: a drop cap starts the next word
        elif own_scripts and _scripts(piece.alt) - own_scripts - {"LATIN"}:
            following = pieces[index + 1] if index + 1 < len(pieces) else ""
            space_before = " " if parts and parts[-1][-1:].isalnum() else ""
            space_after = " " if isinstance(following, str) and following[:1].isalnum() else ""
            parts.append(f"{space_before}{piece.alt}{space_after}")
    return "".join(parts)


def _scripts(text: str) -> frozenset[str]:
    """Return the scripts of a text's letters, as Unicode names them ("LATIN", "GREEK")."""
    return frozenset(
        unicodedata.name(char, "").partition(" ")[0] for char in text if char.isalpha()
    )


def _with_drop_cap(drop_cap: str, raw: str, text: str) -> str:
    """Put a drop cap that had a block of its own in front of the paragraph after it.

    ``raw`` is the paragraph's text before its whitespace was normalized into ``text``. The
    paragraph carries on the drop cap's word if it starts mid-word: in lowercase ("he quick
    fox" after "T"), or in capitals, as illustrated books set the rest of the first word
    ("LICE was beginning" after "A"). Capitals only carry on a single drawn letter, and only
    in a paragraph that goes on in lowercase: a number or a numeral ("1", "IV") over a caption
    in capitals ("ENK. HYAC. ROI DES BELGES.") numbers a plate. A word in mixed case ("Next"),
    or a capital that's a word of its own ("I went"), starts afresh, so the picture wasn't a
    drop cap and isn't read. A drop cap that's a word itself ("A") stays a word when a visible
    space, such as a no-break space, opens the paragraph: "A LARGE rose-tree".
    """
    match = _FIRST_WORD.match(text)
    if match is None:
        return text
    word = match.group()
    letter = drop_cap.lstrip(_OPENING_QUOTES)
    in_capitals = (
        len(letter) == 1
        and letter.isalpha()
        and word.isupper()
        and word not in _ONE_LETTER_WORDS
        and any(char.islower() for char in text)
    )
    if not (word[0].islower() or in_capitals):
        return text
    opening = raw[: len(raw) - len(raw.lstrip())]
    visible_space = any(char not in _COLLAPSIBLE_SPACE for char in opening)
    if visible_space and letter in _ONE_LETTER_WORDS:
        return f"{drop_cap} {text}"
    return drop_cap + text


def _drop_cap_letters(alt: str) -> str:
    """Return a picture's alt text if it's a drop cap's letters, else ``""``.

    Illustrated drop caps draw the first letter of a paragraph as a picture, as in
    ``<img alt="T"/>he quick fox``, so the letter must be read for the word to make sense.
    Only alt text of one or two letters or digits counts, after an opening quotation mark if
    the picture draws one (``“H`` before ``ERE!” cried Alice``): longer alt text describes a
    picture, whatever the image's class says, and ``*`` is an ornament.
    """
    letters = alt[1:] if alt and alt[0] in _OPENING_QUOTES else alt
    return alt if 0 < len(letters) <= 2 and letters.isalnum() else ""


def _is_skipped(element: etree._Element, name: str) -> bool:
    """Return whether an element, and everything inside it, is known not to be book text."""
    if name in _NEVER_READ_TAGS or _is_svg_description(element, name):
        return True
    if name in _MATHML_ANNOTATIONS and _is_annotation(element):
        return True
    if not element.attrib:  # most elements have no attributes, so nothing marks them
        return False
    if _is_page_number(element) or tokens(element.get("class")) & _SKIPPED_CLASSES:
        return True
    return _is_skipped_section(element) or _is_unseen(element) or _is_backlink(element, name)


def _is_annotation(element: etree._Element) -> bool:
    """Return whether an element is a formula's annotation, never drawn. (One that holds blocks
    of text was never closed, so they're the page's.)"""
    in_formula = any(local_name(ancestor) == "math" for ancestor in element.iterancestors())
    return in_formula and not _holds_blocks(element)


def _is_page_number(element: etree._Element) -> bool:
    """Return whether an element is a page-number marker: tagged as a page break
    (``epub:type="pagebreak"``, ``role="doc-pagebreak"``) or as Project Gutenberg's page number
    (``class="pagenum"``), holding no block of text and no more than a page's label.

    A marker that holds paragraphs, or more text than a label, is a book's markup gone wrong,
    and its text is read like any other.
    """
    if not (
        "pagebreak" in epub_types(element)
        or "doc-pagebreak" in tokens(element.get("role"))
        or "pagenum" in tokens(element.get("class"))
    ):
        return False
    if any(local_name(inner) in _BLOCK_TAGS for inner in element.iterdescendants()):
        return False
    return len(element_text(element)) <= _PAGE_LABEL_MAX_CHARS


def _is_caption(element: etree._Element, name: str) -> bool:
    """Return whether an element is a picture's caption, all of whose text is the caption.

    That's a ``<figcaption>``, a figure (``<figure>``, or any element with ``role="figure"``,
    as Project Gutenberg tags its pictures), or an element of class ``caption`` (Project
    Gutenberg's caption, even in a heading), as long as a picture goes with it: in the figure,
    or for a ``caption`` outside one, in its parent. A caption without a picture may be
    anything (a poem's attribution, a facsimile's text), and so may a long one, so only one of
    up to :data:`~tomecast.cleanup.CAPTION_MAX_WORDS` words counts: any other is read as text.
    """
    if name == "figcaption":
        holder = element.getparent()
    elif _is_figure(element, name):
        holder = element
    elif "caption" in tokens(element.get("class")):
        holder = next(
            (a for a in element.iterancestors() if _is_figure(a, local_name(a))),
            element.getparent(),
        )
    else:
        return False
    if holder is None or not any(local_name(inner) in _PICTURE_TAGS for inner in holder.iter()):
        return False
    return len(element_text(element).split()) <= CAPTION_MAX_WORDS


def _is_figure(element: etree._Element, name: str) -> bool:
    return name == "figure" or "figure" in tokens(element.get("role"))


def _has_text_besides_captions(element: etree._Element) -> bool:
    """Return whether an element holds text that's read outside the captions in it (its tail
    aside)."""
    if _is_text(element.text):
        return True
    for child in element:
        if _is_text(child.tail):
            return True
        if not isinstance(child.tag, str):
            continue
        name = local_name(child)
        if _is_skipped(child, name) or _is_caption(child, name):
            continue
        if _has_text_besides_captions(child):
            return True
    return False


def _is_skipped_section(element: etree._Element) -> bool:
    """Return whether an element is a section the book tags as not being its text: Project
    Gutenberg's boilerplate, a copyright page, colophon, list of illustrations, table of
    contents, index, landmarks or page list."""
    if element.get("id") in _GUTENBERG_IDS:
        return True
    return bool(epub_types(element) & _JUNK_TYPES or tokens(element.get("role")) & _JUNK_ROLES)


def _is_unseen(element: etree._Element) -> bool:
    """Return whether an element is never shown: ``hidden``, ``aria-hidden="true"`` or inline
    ``display:none``."""
    if element.get("hidden") is not None:
        return True
    if (element.get("aria-hidden") or "").strip().lower() == "true":
        return True
    return bool(_DISPLAY_NONE.search(element.get("style") or ""))


def _is_svg_description(element: etree._Element, name: str) -> bool:
    """Return whether an element is an SVG drawing's description or metadata, never drawn.
    (Its ``<title>`` is never read anyway.)"""
    return name in _SVG_UNSEEN_TAGS and (
        str(element.tag).startswith(_SVG_NAMESPACE)
        or any(local_name(ancestor) == "svg" for ancestor in element.iterancestors())
    )


def _is_note(element: etree._Element) -> bool:
    """Return whether a block element holds a footnote's or endnote's text."""
    if element.attrib and (
        epub_types(element) & _NOTE_TYPES
        or tokens(element.get("role")) & _NOTE_ROLES
        or tokens(element.get("class")) & _NOTE_CLASSES
    ):
        return True
    # Project Gutenberg's notes without a class open with their anchor: <a id="linknote-3">.
    if element.text and not element.text.isspace():
        return False
    opening = next(iter(element), None)
    return (
        opening is not None
        and local_name(opening) == "a"
        and any(name.lower().startswith("linknote-") for name in anchor_names(opening))
    )


def _is_noteref(element: etree._Element, name: str, *, plain: bool = True) -> bool:
    """Return whether an element is a note reference, like the "1" in ``stang,<a>1</a>``.

    Only short labels count ("1", "[12]", "iv", "*"), so a link around words is still read.
    A reference is typed (``epub:type="noteref"``, ``role="doc-noteref"``), one of Project
    Gutenberg's note links, or a plain link to a place in the book that's raised or bracketed
    as a note's label is: ``<sup><a href="#fn1">1</a></sup>``, ``<a href="#fn1"><sup>1</sup>
    </a>``, ``<a href="#fn1">[1]</a>``. A plain link that isn't (the "2" in ``see chapter <a
    href="#ch2">2</a>``) is read, and so is a raised number without a link (``300<sup>3</sup>``):
    either may be the book's text. Plain links count only with ``plain``, which the walker
    gives only after text in the paragraph: one that opens a paragraph is the note's own
    label, linking back to the reference ("[287] Or rather were…"), or a verse's number. A
    typed reference counts wherever it is, a ``<sup>`` too.
    """
    typed = bool(element.attrib) and (
        "noteref" in epub_types(element) or "doc-noteref" in tokens(element.get("role"))
    )
    if name == "sup" and not typed:
        return plain and _is_raised_note_link(element)
    if not element.attrib:
        return False
    linked = name == "a" and bool(
        tokens(element.get("class")) & _NOTEREF_CLASSES
        or (element.get("id") or "").lower().startswith("linknoteref")
        or _link_target(element).startswith("linknote-")
        or (plain and _is_plain_note_link(element))
    )
    return (typed or linked) and bool(_NOTE_LABEL.fullmatch(element_text(element)))


def _is_raised_note_link(sup: etree._Element) -> bool:
    """Return whether a ``<sup>`` is all a note's label and holds a link into the book, like
    ``<sup><a href="#fn1">1</a></sup>`` or ``<sup>[<a href="#fn1">1</a>]</sup>``."""
    return bool(_NOTE_LABEL.fullmatch(element_text(sup))) and any(
        _is_link_within_book(link) for link in descendants(sup, "a")
    )


def _is_plain_note_link(link: etree._Element) -> bool:
    """Return whether a link without a note's tags still shows itself as one: it points into
    the book, and it's raised (in a ``<sup>``, or around one) or its label is in square
    brackets ("[2]", but not a year: "[1905]" may be the book's text). Its text is checked by
    the caller."""
    if not _is_link_within_book(link):
        return False
    if _BRACKETED_LABEL.match(element_text(link)):
        return True
    return any(local_name(inner) == "sup" for inner in link.iterdescendants()) or any(
        local_name(outer) == "sup"
        for outer in takewhile(
            lambda outer: local_name(outer) not in _BLOCK_TAGS, link.iterancestors()
        )
    )


def _is_link_within_book(link: etree._Element) -> bool:
    """Return whether a link points to a place in the book: ``#id``, or ``file.xhtml#id``
    without a scheme or host, not a web page."""
    path, hash_mark, fragment = (link.get("href") or "").strip().partition("#")
    return bool(hash_mark and fragment) and ":" not in path and not path.startswith("//")


def _starts_with_raised_number(element: etree._Element, name: str) -> bool:
    """Return whether an element is a ``<sup>``, or a link labelled like a note, whose text
    starts with a number ("1", "-6", "[2]"), which must not run into a number or word before
    it."""
    if name == "sup":
        text = element_text(element)
    elif name == "a" and _is_link_within_book(element):
        text = element_text(element)
        if not _NOTE_LABEL.fullmatch(text):
            return False
    else:
        return False
    return bool(_RAISED_NUMBER.match(text))


def _is_backlink(element: etree._Element, name: str) -> bool:
    """Return whether an element is a link from a note back to its reference ("↩")."""
    if "backlink" in epub_types(element) or "doc-backlink" in tokens(element.get("role")):
        return True
    if name != "a" or not element.get("href"):
        return False
    if tokens(element.get("class")) & _BACKLINK_CLASSES:
        return True
    text = element_text(element)
    if _link_target(element).startswith(_BACKLINK_TARGETS):
        return bool(_NOTE_LABEL.fullmatch(text) or _BACKLINK_TEXT.fullmatch(text))
    # Elsewhere only an arrow ("↩") counts: a link saying "return" may be part of a sentence.
    return "#" in element.get("href", "") and bool(
        text and _BACKLINK_TEXT.fullmatch(text) and text.lower() != "return"
    )


def _link_target(link: etree._Element) -> str:
    """Return the lowercased fragment (the part after ``#``) of a link's ``href``."""
    return (link.get("href") or "").partition("#")[2].lower()


def anchor_names(element: etree._Element) -> list[str]:
    """Return the names a link can point to: the ``id``, and ``name`` on old ``<a>`` anchors."""
    names = [element.get("id")]
    if local_name(element) == "a":
        names.append(element.get("name"))
    return [name for name in names if name]


def picture_caption(element: etree._Element) -> Literal["caption", "heading"] | None:
    """Return whether an element is in text that names a picture right before it, and how.

    ``"caption"`` is a ``<figcaption>``, or a block that isn't a heading whose text repeats
    the alt text of the picture right before it. ``"heading"`` is a heading that does that,
    as Project Gutenberg sets an illustration's title under it (``<img alt="Marley's
    Ghost"/>`` then ``<h4>Marley's Ghost</h4>``). Some books set a chapter's own heading under
    a picture with the same alt text, though, so a heading may be either: the table of
    contents tells them apart. A picture and a heading that open a section of the book (an
    element that goes on with more text after them, such as ``<div class="chapter">`` or the
    file itself) are that section's title under a headpiece, so they aren't a caption at all.

    Case and punctuation are ignored. A heading drawn as a picture has no text of its own, so
    it's never a caption.
    """
    lineage = [element, *element.iterancestors()]
    if any(local_name(ancestor) == "figcaption" for ancestor in lineage):
        return "caption"
    block = next((e for e in lineage if local_name(e) in _BLOCK_TAGS), None)
    words = _comparable_words(element_text(block)) if block is not None else []
    if block is None or not words:
        return None
    picture = block.getprevious()
    while picture is not None and not isinstance(picture.tag, str):
        picture = picture.getprevious()  # a comment or the like
    if picture is None or not any(
        _comparable_words(image.get("alt") or "") == words for image in descendants(picture, "img")
    ):
        return None
    if local_name(block) not in _HEADING_TAGS:
        return "caption"
    return None if _opens_section(picture, block) else "heading"


def _opens_section(first: etree._Element, last: etree._Element) -> bool:
    """Return whether two sibling elements open an element that goes on with more text.

    Nothing readable may come before ``first`` in it. When ``first`` and ``last`` are all of
    their parent (a wrapper like ``<div class="divHead">``), the parent must open its own
    parent in the same way, and so on up to the whole file.
    """
    container = last.getparent()
    while container is not None:
        if _has_readable_text_before(first):
            return False
        if _has_readable_text_after(last):
            return True
        first = last = container
        container = container.getparent()
    return False


def _has_readable_text_before(element: etree._Element) -> bool:
    """Return whether any text that's read comes before an element in its parent."""
    parent = element.getparent()
    if parent is None:
        return False
    return _is_text(parent.text) or any(
        _has_readable_text(sibling) or _is_text(sibling.tail)
        for sibling in element.itersiblings(preceding=True)
    )


def _has_readable_text_after(element: etree._Element) -> bool:
    """Return whether any text that's read comes after an element in its parent."""
    return _is_text(element.tail) or any(
        _has_readable_text(sibling) or _is_text(sibling.tail) for sibling in element.itersiblings()
    )


def _has_readable_text(element: etree._Element) -> bool:
    """Return whether an element holds text that's read (its tail aside)."""
    if not isinstance(element.tag, str) or _is_skipped(element, local_name(element)):
        return False
    return _is_text(element.text) or any(
        _has_readable_text(child) or _is_text(child.tail) for child in element
    )


def _is_text(text: str | None) -> bool:
    """Return whether a run of text has anything but whitespace in it."""
    return bool(text and not text.isspace())


# --- Chapters ------------------------------------------------------------------------------


def chapter_level(outline: Sequence[tuple[int | None, str]], top: int) -> int:
    """Pick the deepest heading level that starts chapters, from the document's outline.

    ``outline`` is the document in reading order: ``(level, title)`` for each heading (1 is
    the top level) and ``(None, text)`` for each paragraph. Every level down to ``top`` starts
    chapters. Below that, each level that has headings is checked in turn, and starts chapters
    too if it holds the book's chapters rather than the sections of chapters (see
    :func:`_holds_chapters`). So the levels above become the book's title, parts and front
    matter. The first level that doesn't qualify stops the search.
    """
    deepest = top
    for level in sorted(
        {heading for heading, _ in outline if heading is not None and heading > top}
    ):
        if not _holds_chapters(outline, level, deepest):
            break
        deepest = level
    return deepest


@dataclass(slots=True)
class _Section:
    """A heading below the chapter level, and the words of the text under it."""

    title: str
    words: int = 0


@dataclass(slots=True)
class _Container:
    """A chapter (a heading down to the chapter level), and the deeper headings in it."""

    title: str
    level: int | None = None  # its heading level (None for the text before the first heading)
    own_words: int = 0  # the words of its own text, before the first deeper heading
    introduced: bool = False  # whether that text has a paragraph of _INTRODUCTION_WORDS or more
    sections: list[_Section] = field(default_factory=list)

    def has_sections(self) -> bool:
        """Whether any of its deeper headings has text under it."""
        return any(section.words for section in self.sections)


def _holds_chapters(outline: Sequence[tuple[int | None, str]], level: int, deepest: int) -> bool:
    """Whether the headings of ``level`` hold the book's chapters, inside the chapters that
    headings down to ``deepest`` start (the containers here). They do if

    - at least two of them have text under them, with most of the book's text,
    - making them chapters doesn't put a short one where cleanup looks for front matter
      (see :func:`_leaves_short_text_in_front`), unless they're under a "Contents" heading,
      where they'd be skipped with it, and
    - they're many to a container that isn't a chapter itself. Either they're all in one
      container that is above the book's chapters (see :func:`_is_above_chapters`; the text
      before the first heading doesn't count as one), or they're spread over several
      containers that look like a book's parts. Then there are at least
      :data:`_CHAPTERS_PER_PART` to a part on average; the parts are titled as parts ("Part
      One", "Book the First", "Act II") or most of the headings in them are titled as chapters
      ("Chapter 3", "Scene 2", "Letter IV"); and the parts come one after another: fewer
      containers between the first part and the last have text but none of these headings (an
      interlude) than there are parts,

    unless they look like the sections of the chapters they're in:

    - at least half the containers open with a paragraph of their own (of at least
      :data:`_INTRODUCTION_WORDS` words) before them, and the containers' own text comes to at
      least 1% of the text under them, as in a report whose chapters sum up their sections
      first (a part's subtitle, a contents list or an epigraph doesn't count),
    - at least half of them have a name that comes up again in another container
      ("Background", "Details") or a section number ("2.1"), where only a number ("IV",
      "Chapter 3") isn't a name, or
    - most containers are titled as chapters ("Chapter 3", "Chapter 3. Variation", "IV").

    So named sections in named chapters ("The Early Years": "Birth", "School"), numbered
    sections in named chapters ("Background": "1. Scope"), the numbered parts of one story
    ("The Gold-Bug": "I", "II", "III") and the numbered parts of a few poems in a collection
    stay in their chapters, with their titles read, and so do short poems or recipes at the
    start of a book. A wrong split would turn a chapter's title, or a short piece, into a
    chapter of its own, which cleanup may skip as front matter. The cost: a book whose parts
    are only named ("The Old World") and whose chapters are only named or numbered ("The
    Voyage", "I") reads each part as one chapter, because its outline looks the same.
    """
    containers = [_Container("")]  # text before the first chapter heading
    section: _Section | None = None
    total = 0
    for heading, text in outline:
        if heading is None:
            words = len(text.split())
            total += words
            if section is not None:
                section.words += words
            else:
                containers[-1].own_words += words
                containers[-1].introduced |= words >= _INTRODUCTION_WORDS
        elif heading <= deepest:
            containers.append(_Container(text, heading))
            section = None
        elif heading == level:
            section = _Section(text)
            containers[-1].sections.append(section)

    holding = [i for i, container in enumerate(containers) if container.has_sections()]
    parents = [containers[i] for i in holding]
    sections = [(i, s) for i, parent in enumerate(parents) for s in parent.sections if s.words]
    words = sum(section.words for _, section in sections)
    if len(sections) < 2 or 2 * words <= total:
        return False
    headed = [index for index in holding if index > 0]  # not the text before any heading
    under_contents = len(headed) == 1 and _is_contents_title(containers[headed[0]].title)
    if not under_contents and _leaves_short_text_in_front(containers):
        return False
    titled_as_chapters = sum(_is_labelled_chapter(section.title) for _, section in sections)
    if len(headed) <= 1:
        titled = 2 * titled_as_chapters > len(sections)
        if headed and not _is_above_chapters(containers, headed[0], titled):
            return False
    else:
        if len(sections) < _CHAPTERS_PER_PART * len(parents):
            return False
        part_titles = sum(_is_part_title(parent.title) for parent in parents)
        if 2 * titled_as_chapters <= len(sections) and 2 * part_titles <= len(parents):
            return False
        between = containers[holding[0] : holding[-1] + 1]
        interludes = sum(bool(c.own_words) and not c.has_sections() for c in between)
        if interludes >= len(parents):
            return False

    introduced = sum(parent.introduced for parent in parents)
    if 2 * introduced >= len(parents) and 100 * sum(p.own_words for p in parents) >= words:
        return False
    names = [_section_name(section.title) for _, section in sections]
    containers_by_name: dict[str, set[int]] = {}
    for name, (index, _) in zip(names, sections, strict=True):
        if name:
            containers_by_name.setdefault(name, set()).add(index)
    like_sections = sum(
        bool(_SECTION_NUMBER.match(section.title)) or len(containers_by_name.get(name, ())) > 1
        for name, (_, section) in zip(names, sections, strict=True)
    )
    if 2 * like_sections >= len(sections):
        return False
    return 2 * sum(_is_chapter_title(parent.title) for parent in parents) <= len(parents)


def _leaves_short_text_in_front(containers: Sequence[_Container]) -> bool:
    """Whether making the deeper headings chapters would leave a new chapter with a little
    text (under :data:`~tomecast.cleanup.FRONT_MATTER_WORDS` words) where cleanup takes short
    sections for front matter: before the book's first numbered chapter ("Chapter 1", "IV."),
    or, in a book without numbered chapters, before the first new chapter that is longer.

    Then the deeper headings stay paragraphs, so a short poem or recipe near the start is
    read as part of its chapter, as it was before, rather than skipped by default. A new
    "Contents" chapter doesn't count: it's meant to be skipped. Nor does the text under a
    heading above the chapters (a part's subtitle, a title page's byline). The text before
    the first heading does, when deeper headings follow it before any chapter heading: it was
    part of a chapter with them.
    """
    chapters: list[tuple[str, int, bool]] = []  # (title, words, whether it would be new)
    for index, container in enumerate(containers):
        new = index == 0 and container.has_sections()
        chapters.append((container.title, container.own_words, new))
        chapters.extend(
            (section.title, section.words, not _is_contents_title(section.title))
            for section in container.sections
        )
    numbered = any(is_numbered_chapter(title) for title, _, _ in chapters)
    for title, words, new in chapters:
        if is_numbered_chapter(title) or (new and not numbered and words >= FRONT_MATTER_WORDS):
            return False
        if new and 0 < words < FRONT_MATTER_WORDS:
            return True
    return False


def _is_above_chapters(containers: Sequence[_Container], index: int, titled: bool) -> bool:
    """Whether ``containers[index]`` (not the text before the first heading), the only
    heading with deeper headings in it, is above the book's chapters rather than a chapter
    with sections. It is when

    - it's the document's first heading and no other heading is at its level: the book's
      title, as in an ``<h1>`` title over ``<h3>`` chapters,
    - it's titled "Contents" (old Project Gutenberg HTML puts the stories under it) or as a
      part ("Part One", "Act I"), or
    - the deeper headings are mostly titled as chapters (``titled``): "Chapter 3".

    So a chapter among other chapters, with its own sections ("Introduction": "Aims",
    "Scope"), stays one chapter. Deeper headings before any chapter heading need none of
    this: nothing above them is a chapter.
    """
    container = containers[index]
    if index == 1 and all(other.level != container.level for other in containers[2:]):
        return True
    return _is_contents_title(container.title) or _is_part_title(container.title) or titled


def _is_contents_title(title: str) -> bool:
    """Whether a heading is "Contents" or "Table of Contents"."""
    return _comparable_words(title) in _CONTENTS_TITLES


def _section_name(title: str) -> str:
    """A heading's name without its numbers, to compare across chapters: "2.1 Background" is
    "background". A heading that is only a number, or a word and a number ("IV", "Chapter
    3", "Scene 2"), has no name ("")."""
    words = _comparable_words(title)
    if len(words) <= 2 and words and words[-1].isdigit():
        return ""
    return " ".join(word for word in words if not word.isdigit())


def _is_chapter_title(title: str) -> bool:
    """Whether a heading names a chapter by its number: "Chapter 3", "CHAP. IV. The Mail", or
    a number alone ("IV.", "12")."""
    words = _comparable_words(title)
    if len(words) == 1:
        return words[0].isdigit()
    return len(words) > 1 and words[0] in {"chapter", "chap"} and words[1].isdigit()


def _is_numbered(title: str) -> bool:
    """Whether a heading starts with its number ("IV", "I. The Period", "12"), or with a
    label and its number ("Chapter 3", "Scene II", "Part One", "Book the First", "BOOK
    FIRST.—A JUST MAN"). An ordinal without a label ("The First Snow") isn't a number."""
    words = _comparable_words(title)
    if words and words[0] in _NUMBER_LABELS:
        words = words[2:] if words[1:2] == ["the"] else words[1:]
        return bool(words) and (words[0].isdigit() or words[0] in _ORDINAL_WORDS)
    return bool(words) and words[0].isdigit()


def _is_labelled_chapter(title: str) -> bool:
    """Whether a heading names a chapter, scene or the like by its number: "Chapter 3",
    "Scene II", "Stave One", "LETTER IV". A bare number ("IV", "1. Scope") isn't one, as the
    sections of a chapter are often numbered too."""
    words = _comparable_words(title)
    return bool(words) and words[0] in _CHAPTER_WORDS and _is_numbered(title)


def _is_part_title(title: str) -> bool:
    """Whether a heading names a part of a book by its number: "Part One", "Book the First",
    "Volume II", "Act III", "The First Part"."""
    words = _comparable_words(title)
    if words and words[0] in _PART_WORDS:
        return _is_numbered(title)
    ordinal = words[1:] if words[:1] == ["the"] else words
    return len(ordinal) > 1 and ordinal[0] in _ORDINAL_WORDS and ordinal[1] in _PART_WORDS


def assemble_chapters(events: Iterable[Event]) -> list[Chapter]:
    """Group paragraphs into chapters. Text before the first chapter start gets title ``""``.

    For readers that tag no notes or note references (TXT, FB2, DOCX): the paragraphs are the
    blocks' text as it is. Markup readers use :func:`assemble_raw_chapters` instead.
    """
    return [
        Chapter(chapter.title, tuple(block.lines[0] for block in chapter.blocks))
        for chapter in assemble_raw_chapters(events)
    ]


def assemble_raw_chapters(events: Iterable[Event]) -> tuple[RawChapter, ...]:
    """Group paragraphs into chapters of blocks, each block one paragraph, with note text as
    :attr:`~tomecast.book.Role.FOOTNOTE`. Text before the first chapter start gets title ``""``.
    """
    chapters: list[RawChapter] = []
    title = ""
    blocks: list[Block] = []
    skipped = False

    def finish_chapter() -> None:
        chapter = _make_chapter(title, blocks, skipped=skipped)
        if chapter is not None:
            chapters.append(chapter)

    for event in events:
        if isinstance(event, ChapterStart):
            finish_chapter()
            title, blocks, skipped = event.title, [], False
        elif isinstance(event, SkippedSection):
            # Only a section where the chapter's text would start counts: the table of
            # contents pointed at it. One further on (Project Gutenberg's license in the next
            # file, a colophon after a "Part One" page) has nothing to do with the title.
            skipped = skipped or not blocks
        else:
            blocks.append(event)
    finish_chapter()
    return tuple(chapters)


def chapters_as_found(raw: Sequence[RawChapter]) -> tuple[Chapter, ...]:
    """The chapters with every block of text as found: notes where they are printed, and note
    references' text kept (see ``Book.raw``)."""
    chapters: list[Chapter] = []
    for chapter in raw:
        title = _unmarked(chapter.title)
        paragraphs = tuple(
            text for block in chapter.blocks if (text := _unmarked(" ".join(block.lines)))
        )
        if title or paragraphs:
            chapters.append(Chapter(title, paragraphs))
    return tuple(chapters)


def _unmarked(text: str) -> str:
    """The text with the brackets around note references taken out (their text stays)."""
    return normalize_whitespace(text.replace(MARKER_START, "").replace(MARKER_END, ""))


def _make_chapter(title: str, blocks: Sequence[Block], *, skipped: bool) -> RawChapter | None:
    """Build a chapter, dropping leading headings that repeat its title.

    The title is spoken before the chapter, so a heading saying the same thing would be read
    twice. Returns None for a chapter with no title and no text, and for one that opened with
    a section skipped as not being the book's text (``skipped``) and has nothing else, such as
    a colophon the table of contents lists: its title would be read on its own.

    A chapter that is only notes (an "Endnotes" section) keeps its title. Cleanup drops such a
    chapter whole, title and all, when it drops the notes.

    Captions among the leading headings stay where they are, and a title made of a heading's
    text and its caption is only the heading's (see :func:`_without_caption`).
    """
    title = _without_caption(title, blocks)
    kept: list[Block] = []
    opening = True  # still among the chapter's leading headings and captions
    for block in blocks:
        if opening and not block.caption:
            if block.is_heading and _repeats(block.text, title):
                continue
            opening = False
        kept.append(block)
    if not kept and (skipped or not title):
        return None
    return RawChapter(title, tuple(_raw_block(block) for block in kept))


def _raw_block(block: Block) -> RawBlock:
    if block.note:
        role = Role.FOOTNOTE
    elif block.caption:
        role = Role.CAPTION
    else:
        role = Role.BODY
    return RawBlock((block.text,), role)


def _without_caption(title: str, blocks: Sequence[Block]) -> str:
    """Return a chapter's title without the caption a table of contents took into it.

    Project Gutenberg's tables of contents title a chapter by its heading's whole text, which
    can hold a picture's caption: "I hope Mr. Bingley will like it. CHAPTER II." The walker
    reads such a caption right after the heading, so when the title is the text of the
    chapter's first heading and of the captions right after it (or right before it), in either
    order, case, spacing and punctuation aside, the title is the heading's own text: "CHAPTER
    II.".
    """
    opening = list(takewhile(lambda block: block.is_heading or block.caption, blocks))
    first = next((i for i, block in enumerate(opening) if not block.caption), None)
    if first is None:
        return title
    heading = opening[first].text
    before = opening[:first]
    after = list(takewhile(lambda block: block.caption, opening[first + 1 :]))
    key = _key(title)
    for captions in (after, before):
        caption = _key(" ".join(block.text for block in captions))
        if caption and key in (caption + _key(heading), _key(heading) + caption):
            return heading
    return title


def _key(text: str) -> str:
    """The text's letters and digits, case-folded, to compare texts set differently. Note
    references are left out."""
    return "".join(char for char in _MARKED.sub("", text).casefold() if char.isalnum())


def _repeats(heading: str, title: str) -> bool:
    """Return whether a heading says the same as the title, or a run of words in it.

    Case, whitespace and punctuation are ignored, and roman numerals count as numbers, so the
    heading "CHAPTER 1. Loomings" repeats the title "Chapter I. Loomings", and so does
    "Loomings". Matching whole words keeps "Chapter 1" from matching "Chapter 10". Note
    references are left out: "The Rose³" repeats "The Rose". A title that kept them, as a
    table of contents copied from the heading may ("CHAPTER XVIII.[1] CONCERNING…"), is
    repeated by the heading with them.
    """
    title_words = _comparable_words(title)
    if MARKER_START in heading and _same_words(_comparable_words(_unmarked(heading)), title_words):
        return True
    return _same_words(_comparable_words(heading), title_words)


def _same_words(heading_words: Sequence[str], title_words: Sequence[str]) -> bool:
    """Return whether a heading's words are the title's, or a run of words in it."""
    if not heading_words or not title_words:
        return False
    if "".join(heading_words) == "".join(title_words):
        return True
    size = len(heading_words)
    return any(
        title_words[i : i + size] == heading_words for i in range(len(title_words) - size + 1)
    )


def _comparable_words(text: str) -> list[str]:
    """Lowercase words, with numbers as digits whether written "4", "IV" or "four".

    Number words go up to ninety-nine: "twenty-one" (two words here) becomes "21".
    """
    words: list[str] = []
    after_tens = False  # whether the previous word was "twenty", "thirty" and so on
    for word in _WORD.findall(_MARKED.sub("", text).casefold()):
        number = _NUMBER_WORDS.get(word)
        if number is not None and number < 10 and after_tens:
            words[-1] = str(int(words[-1]) + number)
            after_tens = False
            continue
        after_tens = number is not None and number >= 20
        words.append(str(number) if number is not None else _roman_to_digits(word))
    return words


def _roman_to_digits(word: str) -> str:
    """Turn a roman numeral like "xiv" into "14"; return any other word unchanged."""
    if not _ROMAN_NUMERAL.fullmatch(word):
        return word
    values = [_ROMAN_VALUES[letter] for letter in word]
    # A letter worth less than the one after it is subtracted, as in "iv" (4) and "xc" (90).
    total = sum(
        -value if value < next_value else value
        for value, next_value in zip(values, [*values[1:], 0], strict=True)
    )
    return str(total)


# --- Parsing -------------------------------------------------------------------------------

# Expanding the entities a document defines itself may add at most this many characters, so a
# small file can't swell into a huge one. (Entities can't nest, so each reference adds its
# entity's text once.)
_MAX_ENTITY_TEXT = 1_000_000
_PREDEFINED_ENTITIES = frozenset({"amp", "lt", "gt", "quot", "apos"})
# What may come before a DOCTYPE: whitespace, comments and processing instructions.
_PROLOG_ITEM = re.compile(r"\s+|<\?.*?\?>|<!--.*?-->", re.DOTALL)
_DOCTYPE = re.compile(r"<!DOCTYPE\b", re.IGNORECASE)
_DOCTYPE_PART = re.compile(r"""["'\[>]""")  # a quoted string, the internal subset, or the end
# What an internal subset holds: whitespace, comments, processing instructions, parameter
# entity references and declarations (which may hold quoted strings). Comments and processing
# instructions are found by _subset_item_end, which looks for each end only once (see _Ends);
# these are the other items.
_SUBSET_OTHER_ITEM = re.compile(r"""\s+|%[^\s%;]+;|<!(?:[^>"']|"[^"]*"|'[^']*')*>""")
_SUBSET_END = re.compile(r"\]\s*>")
# The same items, read strictly, as XML reads them (see doctype_subset): a declaration can't
# start "<!--", which always starts a comment.
_DOCTYPE_ITEM = re.compile(
    r"""\s+|<!--.*?-->|<\?.*?\?>|%[^\s%;]+;|<!(?!--)(?:[^>"']|"[^"]*"|'[^']*')*>""", re.DOTALL
)
_ENTITY = re.compile(r"""<!ENTITY\s+(%\s+)?([^\s%&;<>"']+)""")
_EXTERNAL_ENTITY = re.compile(r"""<!ENTITY\s+(?:%\s+)?[^\s%&;<>"']+\s+(?:SYSTEM|PUBLIC)\b""")
_TEXT_ENTITY = re.compile(r"""<!ENTITY\s+[^\s%&;<>"']+\s+(?:"([^"]*)"|'([^']*)')\s*>""")
# Text without markup or entity references, apart from character references and the five
# predefined entities, so its expansion can't nest or hide anything.
_PLAIN_ENTITY_TEXT = re.compile(r"(?:[^&<%]|&#[0-9]+;|&#x[0-9a-fA-F]+;|&(?:amp|lt|gt|quot|apos);)*")
# An entity reference, or the start of a comment, processing instruction or CDATA section,
# where XML never expands one (and a comment is never read), so a reference there is left alone.
# Where each of those ends is found by _Ends.
_REFERENCE_OR_UNEXPANDED_START = re.compile(r"""<!--|<\?|<!\[CDATA\[|&([^\s#%&;<>"'=/]+);""")
# The entities the HTML parser knows, by name: HTML's own list, which takes in the W3C's XHTML
# entity sets ("xhtml-lat1.ent", "xhtml-symbol.ent" and "xhtml-special.ent").
_HTML_ENTITIES = frozenset(entity.removesuffix(";") for entity in html5)
_SNIFF_BYTES = 4096
# The error types libxml2 stops at a limit with, and the option names its messages suggest.
_LIMIT_ERRORS = frozenset(
    {etree.ErrorTypes.ERR_RESOURCE_LIMIT, etree.ErrorTypes.ERR_INTERNAL_ERROR}
)
_PARSER_OPTION = re.compile(r",?\s*(?:use|try)\s+XML_PARSE_\w+(?:\s+option)?", re.IGNORECASE)


def xml_parser(*, encoding: str | None = None, huge_tree: bool = False) -> etree.XMLParser:
    """A parser that's safe for untrusted XML: no entity expansion, DTDs or network access.

    ``encoding`` overrides the encoding the document declares. ``huge_tree`` lifts libxml2's
    limits on the size of one text (normally about 10 MB) and on nesting (256 levels, 2048
    with it), for a format that stores pictures as base64 text (FB2). A caller that sets it
    must cap the file's size and check the nesting depth itself.
    """
    return etree.XMLParser(
        encoding=encoding,
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        huge_tree=huge_tree,
        remove_comments=True,
        remove_pis=True,
    )


def parse_xml(data: bytes, name: str) -> etree._Element:
    """Parse a file that must be well-formed XML, such as the package document."""
    try:
        return etree.fromstring(data, xml_parser())
    except etree.XMLSyntaxError as error:
        raise InvalidEbookError(f"{name} isn't well-formed XML: {error}") from error


def parse_document(data: bytes, name: str) -> etree._Element:
    """Parse an XHTML document, falling back to the forgiving HTML parser for broken markup.

    The bytes are decoded here, never failing (see :mod:`tomecast.readers._decoding`), and
    characters that are never read, like NUL, are removed. The entities the document defines
    itself are expanded (see :func:`_expand_internal_subset`).

    The XML parser is tried first, because it's exact. Many books aren't well-formed XML,
    though, most often because they use HTML entities like ``&nbsp;`` without a DTD. With
    entity expansion off, those either fail to parse or are left as unexpanded references
    (which would lose their characters), and either way the HTML parser reads the file instead.

    The HTML parser recovers from almost anything, but when it hits a resource limit (nesting
    deeper than 256 levels, or a single text over about 10 MB) it stops and returns what it
    has so far. That would silently lose the rest of the file, so it raises instead, with a
    sentence that says which limit (see :func:`_unparsed`).
    """
    source = _expand_internal_subset(readable_source(data), name).encode("utf-8")
    try:
        root = etree.fromstring(source, xml_parser(encoding="utf-8"))
    except etree.XMLSyntaxError:
        pass
    else:
        if next(root.iter(etree.Entity), None) is None:
            return readable_tree(root)
    parser = _html_parser()
    try:
        root = lxml.html.document_fromstring(source, parser=parser)
    except etree.ParserError:  # the document has no content at all
        root = etree.Element("html")
    fatal = next((e for e in parser.error_log if e.level == etree.ErrorLevels.FATAL), None)
    if fatal is not None:
        raise InvalidEbookError(_unparsed(name, fatal))
    if _comment_takes_the_rest(source):
        raise InvalidEbookError(
            f'{name} has a comment that never ends (a "<!--" with no "-->" after it, or a '
            '"<!" or "<?" with no ">"), so the text after it can\'t be read'
        )
    return readable_tree(root)


def _comment_takes_the_rest(source: bytes) -> bool:
    """Whether the HTML parser reads the rest of a file, words and all, as a comment that never
    ends.

    HTML reads everything after a "<!--" with no "-->" as one comment, and the HTML parser
    does that without a word, so "Two <!--x> and more.</p><p>Three." loses "and more. Three."
    A "bogus" comment (a "<!" without "--", a "<?", or a "</" before something that isn't a
    letter) ends at the next ">", so in a cut-off file one with no ">" after it takes the rest
    too. Such a comment starts at the last "<!--" in the file, with no "-->" after it, or after
    the last ">", so a file with neither isn't parsed again. One with one is parsed again with
    its comments kept, to see whether a comment really holds the rest (a "<!--" in a script or
    an attribute is no comment). The comment may be anywhere: in the root element, before it
    or after it (after "</html>"), or the whole file, with no element at all (see
    :func:`_all_comments`). At the end of the file the parser leaves out a "-", "--" or "--!"
    (which could have started the comment's end) from the comment, so the rest is compared
    without one too. A comment that holds nothing but space and bare tags (like
    "</body></html>") loses nothing (see :func:`_holds_text`).
    """
    last = source.rfind(b"<!--")
    unended = last >= 0 and source.find(b"-->", last + len(b"<!--")) < 0
    if not unended and b"<" not in source[source.rfind(b">") + 1 :]:
        return False
    rest = source.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    rests = [rest] + [
        rest.removesuffix(end) for end in _UNENDED_COMMENT_TAILS if rest.endswith(end)
    ]
    return any(
        comment.text and _holds_text(comment.text) and any(r.endswith(comment.text) for r in rests)
        for comment in _all_comments(source)
    )


def _all_comments(source: bytes) -> Iterator[etree._Element]:
    """Every comment the HTML parser reads in a file: in its root element, and before and after
    it.

    A file that holds nothing but comments (and its XML declaration and DOCTYPE) has no root
    element, so there's no tree to find them in. It's parsed again inside an ``<html>``, which
    the parser reads the comments into. That changes nothing in a comment, which ends where
    it ended before.
    """
    parser = lxml.html.HTMLParser(
        encoding="utf-8", no_network=True, huge_tree=False, remove_comments=False, remove_pis=True
    )
    root = etree.fromstring(source, parser)
    if root is None:
        root = etree.fromstring(b"<html>" + source, parser)
    yield from root.itersiblings(etree.Comment, preceding=True)
    yield from root.iter(etree.Comment)
    yield from root.itersiblings(etree.Comment)


# What the HTML parser leaves out of a comment that never ends, at the end of the file: the
# start of a "-->" or "--!>" it never got to.
_UNENDED_COMMENT_TAILS = ("-", "--", "--!")
# A tag with no attributes, like "</p>" or "<br/>", which holds no text.
_BARE_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*\s*/?>")


def _holds_text(markup: str) -> bool:
    """Whether markup holds anything but space and bare tags: any text, entity, attribute (an
    ``alt`` is read) or broken tag counts, so a doubtful case is taken to hold text."""
    left = _BARE_TAG.sub("", markup)
    return left != "" and not left.isspace()


def _unparsed(name: str, error: etree._LogEntry) -> str:
    """Say in a plain sentence why the parser stopped partway through a file.

    libxml2's limits come as one error type, whose message says which limit it was
    ("Excessive depth in document: 256, use XML_PARSE_HUGE option", "Buffer size limit
    exceeded, try XML_PARSE_HUGE"); older versions give the depth limit as an internal error.
    Those option names mean nothing to a reader, so they're never shown.
    """
    if error.type in _LIMIT_ERRORS and "depth" in error.message.lower():
        return f"{name} is nested too deeply to read safely"
    if error.type == etree.ErrorTypes.ERR_RESOURCE_LIMIT:
        # The same limit stops a text and an attribute (a picture inside the page) over 10 MB.
        return f"{name} has a picture or a single block of text too large to read safely"
    if error.type == etree.ErrorTypes.ERR_NO_MEMORY:
        return f"{name} is too large to read safely"
    detail = _PARSER_OPTION.sub("", error.message).strip().rstrip(".")
    return f"{name} can't be read completely ({detail})" if detail else f"{name} can't be read"


def _html_parser() -> lxml.html.HTMLParser:
    """An HTML parser for the UTF-8 that :func:`parse_document` gives it, whatever the page's
    ``<meta>`` tag says."""
    return lxml.html.HTMLParser(
        encoding="utf-8",
        no_network=True,
        huge_tree=False,
        remove_comments=True,
        remove_pis=True,
    )


def readable_source(data: bytes) -> str:
    """A markup file's text: decoded, never failing, without the characters never read."""
    return readable_text(decode_markup(data))


def readable_tree(root: etree._Element) -> etree._Element:
    """Clean text the parser made from character references (``&#0;``, ``&#146;``) the way
    :func:`readable_source` cleans the file's own text."""
    for node in root.iter():
        if isinstance(node.tag, str) and node.text and needs_readable_text(node.text):
            node.text = readable_text(node.text)
        if node.tail and needs_readable_text(node.tail):
            node.tail = readable_text(node.tail)
    return root


def _expand_internal_subset(text: str, name: str) -> str:
    """Expand the entities a document defines itself, in its DOCTYPE, and take the definitions out.

    ``<!DOCTYPE html [<!ENTITY author "Jane Austen">]>`` defines ``&author;``. Neither parser
    reads that safely: the XML parser leaves the reference unexpanded (expansion is off, against
    "billion laughs" files), and the HTML parser doesn't understand the definitions, so it reads
    the "]>" after them as text and "&author;" literally. So here the text of a simple entity
    (plain text and character references: no file, no markup, no other entity, so nothing can
    nest) replaces each reference to it, up to ``_MAX_ENTITY_TEXT`` characters in all, and the
    definitions are removed. A reference to any other entity the document defines is refused
    with an error, so no text is ever silently lost. References in comments, processing
    instructions and CDATA sections are left alone, because XML never expands them there.

    A parameter entity reference (``%HTMLlat1;``) pulls in more definitions, which Tomecast
    doesn't read. In books it's the W3C's pattern for the HTML entity sets
    (``<!ENTITY % HTMLlat1 PUBLIC "-//W3C//ENTITIES Latin 1 for XHTML//EN" "xhtml-lat1.ent">``),
    whose entities the HTML parser knows, so after one from a file, only a reference to an
    entity that is neither HTML's nor defined simply here is refused. A parameter entity defined
    by text in the document itself could redefine any entity, so after one of those, every
    reference to an entity not defined simply here is refused.
    """
    found = _internal_subset(text, name)
    if found is None:
        return text
    open_bracket, items, end = found
    texts: dict[str, str] = {}
    refused: set[str] = set()
    parameter_files: dict[str, bool] = {}  # whether each parameter entity comes from a file
    definitions_in_files = definitions_hidden = False
    for item in items:
        if item.startswith("%"):
            if parameter_files.get(item[1:-1], True):  # one never defined adds nothing
                definitions_in_files = True
            else:
                definitions_hidden = True
            continue
        entity = _ENTITY.match(item)
        if entity is None:
            continue
        entity_name = entity.group(2)
        if entity.group(1):  # a parameter entity, which matters only where it's used
            parameter_files.setdefault(entity_name, _EXTERNAL_ENTITY.match(item) is not None)
            continue
        if entity_name in _PREDEFINED_ENTITIES or entity_name in texts or entity_name in refused:
            continue  # the first definition is the one that counts
        simple = _TEXT_ENTITY.fullmatch(item)
        value = None if simple is None else simple.group(1) or simple.group(2) or ""
        if value is not None and _PLAIN_ENTITY_TEXT.fullmatch(value):
            texts[entity_name] = value
        else:
            refused.add(entity_name)
    added = 0

    def expand(entity_name: str) -> str:
        nonlocal added
        if entity_name in refused:
            raise InvalidEbookError(
                f"{name} uses the XML entity &{entity_name};, whose text Tomecast can't read "
                "safely (it comes from a file, holds markup or uses other entities)"
            )
        value = texts.get(entity_name)
        if value is None:
            if entity_name not in _PREDEFINED_ENTITIES and (
                definitions_hidden or (definitions_in_files and entity_name not in _HTML_ENTITIES)
            ):
                raise InvalidEbookError(
                    f"{name} uses the XML entity &{entity_name};, which it may define through "
                    "a parameter entity, whose definitions Tomecast doesn't read"
                )
            return f"&{entity_name};"  # an HTML entity like &nbsp;, for the parsers
        added += len(value)
        if added > _MAX_ENTITY_TEXT:
            raise InvalidEbookError(
                f"{name} expands its XML entities into too much text to read safely"
            )
        return value

    body = _expand_references(text[end:], expand)
    return text[:open_bracket].rstrip() + ">" + body


def _expand_references(text: str, expand: Callable[[str], str]) -> str:
    """Put ``expand(name)`` in place of each entity reference (``&name;``) in the text, except
    in comments, processing instructions and CDATA sections, which are left as they are.

    One that never ends ("<!--" with no "-->" after it) isn't one: the references after it are
    expanded all the same, as they always have been (the parsers then refuse or recover from
    the damaged markup). The text is looked through once (see :class:`_Ends`).
    """
    ends = _Ends(text)
    expanded = io.StringIO()  # written as it goes, so a text of many references can't swell
    written = 0  # how much of the text is written
    position = 0  # where to look on from
    while (found := _REFERENCE_OR_UNEXPANDED_START.search(text, position)) is not None:
        entity_name = found.group(1)
        if entity_name is not None:
            expanded.write(text[written : found.start()])
            expanded.write(expand(entity_name))
            written = position = found.end()
            continue
        end = ends.end(found.group(), found.start())
        position = found.start() + 1 if end < 0 else end  # left as it is
    expanded.write(text[written:])
    return expanded.getvalue()


class _Ends:
    """Where the comments, processing instructions and CDATA sections in a text end, with each
    end looked for only once.

    A regular expression like ``<!--.*?-->`` looks to the end of the text for "-->" each time a
    comment that never ends starts, so a text of many of those took time that grows with the
    square of its size (a 1 MB file, about 25 minutes). An end mark that isn't found after one
    place isn't found after any later place either, so that's remembered; and an end that is
    found closes its item, which is never looked through again.
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._missing: dict[str, int] = {}  # each end mark, and a place it isn't found after

    def end(self, start_mark: str, start: int) -> int:
        """Where the item that starts with ``start_mark`` ("<!--", "<?" or "<![CDATA[") at
        ``start`` ends (just past its end mark), or -1 if it never ends."""
        end_mark = _UNEXPANDED_ENDS[start_mark]
        position = start + len(start_mark)
        missing = self._missing.get(end_mark)
        if missing is not None and position >= missing:
            return -1
        end = self._text.find(end_mark, position)
        if end < 0:
            self._missing[end_mark] = position
            return -1
        return end + len(end_mark)


def _internal_subset(text: str, name: str) -> tuple[int, list[str], int] | None:
    """Find the internal subset of the document's DOCTYPE (the definitions between ``[`` and
    ``]``): where the ``[`` is, the items in it, and where the DOCTYPE ends. None if there's no
    DOCTYPE or no subset."""
    position = 0
    while (prolog := _PROLOG_ITEM.match(text, position)) is not None:
        position = prolog.end()
    if _DOCTYPE.match(text, position) is None:
        return None
    open_bracket = _subset_start(text, position + len("<!DOCTYPE"))
    if open_bracket is None:
        return None
    position = open_bracket + 1
    items: list[str] = []
    ends = _Ends(text)
    while (item_end := _subset_item_end(text, position, ends)) is not None:
        item = text[position:item_end]
        if not item.isspace():
            items.append(item)
        position = item_end
    end = _SUBSET_END.match(text, position)
    if end is None:
        raise InvalidEbookError(f"{name} has a damaged DOCTYPE, so its XML entities can't be read")
    return open_bracket, items, end.end()


def _subset_item_end(text: str, position: int, ends: _Ends) -> int | None:
    """Where the internal subset item at ``position`` ends, or None if there's none there.

    A comment or processing instruction ends at its first "-->" or "?>". A "<!--" that never
    ends is read as a declaration if it can be (up to its first ">", as it always has been),
    and a "<?" that never ends ends the items.
    """
    for start_mark in ("<!--", "<?"):
        if text.startswith(start_mark, position):
            end = ends.end(start_mark, position)
            if end >= 0:
                return end
            break
    item = _SUBSET_OTHER_ITEM.match(text, position)
    return None if item is None else item.end()


def _subset_start(text: str, position: int) -> int | None:
    """The index of the ``[`` that opens a DOCTYPE's internal subset, or None if the DOCTYPE
    (which goes on from ``position``) ends without one."""
    while (part := _DOCTYPE_PART.search(text, position)) is not None:
        if part.group() == "[":
            return part.start()
        if part.group() == ">":
            return None
        close = text.find(part.group(), part.end())  # the end of a quoted string
        if close < 0:
            return None
        position = close + 1
    return None


def doctype_subset(text: str) -> list[str] | None:
    """The items of the internal subset of the DOCTYPE an XML document starts with, in order:
    its declarations, comments, processing instructions and parameter entity references. []
    if the DOCTYPE has no internal subset.

    None if the document doesn't start with a DOCTYPE (after its XML declaration, comments and
    processing instructions), or this can't find where the DOCTYPE ends as XML does, so a
    DOCTYPE that can't be read is never taken for one with nothing in it. Quoted strings,
    comments and processing instructions end where XML ends them (at the first closing quote,
    "-->" and "?>"), so an item can't hide another. A comment that never ends is an error in
    XML, and here it ends the items, so the DOCTYPE isn't read to its end. (Read as a
    declaration instead, each such item would look for "-->" to the end of the text, and a
    subset of many would take time that grows with the square of its size.)
    """
    position = 0
    while (prolog := _PROLOG_ITEM.match(text, position)) is not None:
        position = prolog.end()
    if not text.startswith("<!DOCTYPE", position):
        return None
    position += len("<!DOCTYPE")
    while (part := _DOCTYPE_PART.search(text, position)) is not None and part.group() != "[":
        if part.group() == ">":
            return []
        close = text.find(part.group(), part.end())  # the end of a quoted string
        if close < 0:
            return None
        position = close + 1
    if part is None:
        return None
    position = part.end()
    items: list[str] = []
    while (item := _DOCTYPE_ITEM.match(text, position)) is not None:
        if not item.group().isspace():
            items.append(item.group())
        position = item.end()
    return items if _SUBSET_END.match(text, position) else None


# What XML never expands an entity reference in, by how it starts and how it ends: a comment, a
# processing instruction or a CDATA section.
_UNEXPANDED_START = re.compile(r"<!--|<\?|<!\[CDATA\[")
_UNEXPANDED_ENDS = {"<!--": "-->", "<?": "?>", "<![CDATA[": "]]>"}
# A reference to an entity by a name, other than XML's own five.
_NAMED_REFERENCE = re.compile(r"&(?!(?:amp|lt|gt|quot|apos);)([A-Za-z][A-Za-z0-9]*);")
# HTML's named entities, by name, as text that XML reads as their characters: the characters,
# with those that are markup in XML ("<", ">", "&" and quotes) as references XML knows, and "]"
# as a character reference, so "&rsqb;&rsqb;>" can't become the "]]>" XML refuses in text.
_HTML_ENTITY_TEXT = {
    name.removesuffix(";"): escape(value).replace("]", "&#93;")
    for name, value in html5.items()
    if name.endswith(";")
}


def expand_html_entities(text: str) -> str:
    """Put the characters of HTML's named entities (``&nbsp;``, ``&mdash;``) in place of the
    references to them, in an XML document that doesn't define entities itself.

    XML knows five entities of its own (``&amp;``, ``&lt;``, ``&gt;``, ``&quot;`` and
    ``&apos;``), but files made from HTML often use HTML's too, and with DTDs never loaded the
    XML parser refuses them ("Entity 'nbsp' not defined"). The XHTML readers read such a file
    with the HTML parser, which knows them (see :func:`parse_document`). A format that's only
    XML (FB2) has them expanded here instead, before it's parsed, from the same list (HTML's
    own, as ``_HTML_ENTITIES``). A reference to any other entity is left to the parser, which
    refuses it, so no text is ever silently lost.

    A document whose DOCTYPE defines entities of its own (or names a parameter entity) is left
    as it is, since it may define these names itself, and so is one whose DOCTYPE can't be read
    to its end (see :func:`_may_define_entities`). Other declarations in a DOCTYPE (of
    elements or attributes) don't stop it. References in comments, processing
    instructions and CDATA sections are left alone too, because XML never expands them there.
    A character that would be markup (``&LT;`` is "<") is put in as a reference XML knows.
    The text is looked through once, so a file can't make this slow.
    """
    if "&" not in text or _may_define_entities(text):
        return text
    if _NAMED_REFERENCE.search(text) is None:
        return text
    expanded = io.StringIO()  # written as it goes, so a file of many small parts can't swell
    position = 0
    while (unexpanded := _UNEXPANDED_START.search(text, position)) is not None:
        end_mark = _UNEXPANDED_ENDS[unexpanded.group()]
        end = text.find(end_mark, unexpanded.end())
        if end < 0:
            break  # it never ends, so the parser refuses the file, whatever is in it
        end += len(end_mark)
        expanded.write(_with_html_entities(text[position : unexpanded.start()]))
        expanded.write(text[unexpanded.start() : end])
        position = end
    expanded.write(_with_html_entities(text[position:]))
    return expanded.getvalue()


def _may_define_entities(text: str) -> bool:
    """Whether an XML document's DOCTYPE may define entities: it has definitions of its own
    or names a parameter entity (which pulls in an outside file's), or it can't be read to its
    end, so what it holds isn't known.

    It's read as XML reads it (see :func:`doctype_subset`), in one pass, so a DOCTYPE of many
    comments that never end can't make this slow. A byte-order mark before it doesn't hide it.
    """
    text = text.lstrip("\ufeff")
    position = 0
    while (prolog := _PROLOG_ITEM.match(text, position)) is not None:
        position = prolog.end()
    if _DOCTYPE.match(text, position) is None:
        return False
    items = doctype_subset(text)
    return items is None or any(item.startswith(("<!ENTITY", "%")) for item in items)


def _with_html_entities(text: str) -> str:
    """Text with HTML's named entities expanded (see :func:`expand_html_entities`)."""
    if "&" not in text:
        return text
    return _NAMED_REFERENCE.sub(
        lambda reference: _HTML_ENTITY_TEXT.get(reference.group(1), reference.group()), text
    )


def looks_like_markup(data: bytes) -> bool:
    """Return whether a file is text that starts with a tag, as (X)HTML does."""
    return decode_markup(data[:_SNIFF_BYTES]).lstrip(" \t\r\n").startswith("<")


def local_name(element: etree._Element) -> str:
    """Return a tag name without its namespace, lowercased ("" for comments and the like).

    Matching local names lets the same code read XHTML parsed as XML (namespaced tags) or as
    HTML (plain tags), and copes with package files that use unusual namespace prefixes.
    """
    tag = element.tag
    return tag.rpartition("}")[2].lower() if isinstance(tag, str) else ""


def descendants(root: etree._Element, name: str) -> Iterator[etree._Element]:
    """Yield the elements with this local name in ``root`` (itself included), in document order."""
    return (element for element in root.iter() if local_name(element) == name)


def first(root: etree._Element, name: str) -> etree._Element | None:
    """Return the first element with this local name in ``root``, or None."""
    return next(descendants(root, name), None)


def element_text(element: etree._Element) -> str:
    """Return all the text inside an element, whitespace-normalized."""
    return normalize_whitespace("".join(element.itertext()))


def tokens(value: str | None) -> frozenset[str]:
    """Split a space-separated attribute value (``class``, ``epub:type``) into lowercase tokens."""
    return frozenset((value or "").lower().split())


def epub_types(element: etree._Element) -> frozenset[str]:
    """Return an element's ``epub:type`` tokens, whether it was parsed as XML or as HTML."""
    return tokens(element.get(_EPUB_TYPE) or element.get("epub:type"))


def image_type(data: bytes) -> str | None:
    """Return "image/png" or "image/jpeg" from the image's own bytes, or None for other types.

    The bytes are trusted over the manifest, which sometimes says "image/jpg" or names the
    wrong type.
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    return None


def read_limited(path: Path) -> bytes:
    """Read a whole single-file book, refusing one too large to read safely."""
    with path.open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise InvalidEbookError(f"{path.name} is too large to read safely")
    return data


def read_markup(path: Path) -> bytes:
    """Read a whole single-file markup book (HTML), refusing one too large to read safely, or
    with more markup than can be parsed safely (see :class:`MarkupBudget`).

    Its pictures may be carried inside it (as data: URIs), so the file may be as large as any
    single-file book, though its markup is held to the limit on one markup file.
    """
    data = read_limited(path)
    MarkupBudget(path.name).take(path.name, data)
    return data


class TooMuchTextError(InvalidEbookError):
    """Raised when a book has more markup in all than can be read safely."""


class MarkupBudget:
    """Counts the markup a book has read, and refuses a file or a book with more than is safe.

    Parsing builds a tree with a node for every element and every piece of text between them,
    and the readers keep a paragraph for every block, so memory grows with the number of tags
    more than with the bytes. Tags are counted by their "<", which every element needs, so the
    count is known before parsing. The bytes are limited too, for each file (which bounds the
    tree of one file, attributes included) and for the whole book (which bounds the text kept,
    since any byte may be text). Pictures carried inside the markup (base64 data: URIs) don't
    count toward the limit on one file: they're bytes, not markup (see :meth:`take`). They do
    count toward the book's. A reader that keeps every file's tree at once (python-docx does)
    also limits the attributes, counted by their "=": each takes about 240 bytes once parsed,
    many times its own size. A file or book over a limit is refused with an error, so no text
    is ever dropped silently.
    """

    def __init__(
        self,
        book: str,
        *,
        max_document_bytes: int | None = None,
        max_bytes: int | None = None,
        max_attributes: int | None = None,
    ) -> None:
        """``book`` names the book in errors. The limits on one file and on the book default to
        ``MAX_DOCUMENT_BYTES`` and ``MAX_BOOK_MARKUP_BYTES``; attributes aren't limited unless
        ``max_attributes`` is given."""
        self._book = book
        self._max_document_bytes = max_document_bytes
        self._max_bytes = max_bytes
        self._max_attributes = max_attributes
        self._bytes = 0
        self._pictures = 0  # of those bytes, the base64 of pictures inside the pages
        self._tags = 0
        self._attributes = 0

    def check_size(self, size: int) -> None:
        """Refuse a markup file of ``size`` bytes, before it's read (from the size a zip
        declares), if it would take the book past its limit.

        Only the book's limit is checked here, since every byte counts toward it. The limit on
        one file waits for :meth:`take`: pictures carried inside the markup don't count toward
        it, and they can't be told apart until the file is read. (A zip's own limits bound
        what's read until then.)"""
        self._check_book(size)

    def take(self, name: str, data: bytes, *, end_tags: bool = True) -> None:
        """Count a markup file that's about to be parsed, refusing it if it's too large, or if
        it takes the book past its limit on bytes, tags (or attributes).

        ``end_tags=False`` is for a file parsed only as XML (a DOCX's parts). It leaves end tags
        ("</w:r>") out of the count. An end tag makes nothing in the tree, and Word's markup
        has a lot of them (about a third of its tags), so a long book written in Word would be
        refused for tags that cost no memory. Every other "<" still counts, since each starts
        an element (or a comment or other node). A file of empty elements ("<w:p/>") counts
        as before. An element written with an end tag can have text inside it as well as text
        after it, so the tree may have three nodes for each "<" counted, where it has two at
        most when every "<" counts. HTML always counts every "<", since an HTML parser may
        make an element of an end tag that closes nothing.

        The base64 of a picture carried inside the markup (a data: URI) doesn't count toward
        the limit on one file, wherever it is. It has no "<", quote or ">", so in a quoted
        value, in text or anywhere else it's one value or text, with no tags. Only its "/" and
        the whitespace it's wrapped with can make more: out of place, in a tag, each "/" and
        each run of whitespace ends one attribute and starts another. So each counts as markup,
        twice as much as the smallest attribute (see ``_SLASH_BYTES``), and the tree a page can
        make stays as bounded as one of ordinary markup.

        Every byte counts toward the book's limit, base64 too. That limit bounds the text the
        reader keeps, and base64 in text (not in an attribute) is text that's kept. A book
        saved as one page is one file, which may be no larger than the book's limit, so its
        pictures still let it be read; many files of base64 can't get past it.
        """
        markup = len(data)
        pictures = 0
        for embedded in _EMBEDDED_FILE.finditer(data):
            base64 = embedded.group(1)
            breaks = base64.count(b"/") + sum(1 for _ in _WHITESPACE_RUN.finditer(base64))
            markup -= len(base64) - _SLASH_BYTES * breaks
            if _PICTURE_VALUE.search(data, max(0, embedded.start() - 4), embedded.start()):
                pictures += len(base64)
        self._check_file(name, markup)
        self._check_book(len(data), pictures)
        self._bytes += len(data)
        self._pictures += pictures
        self._tags += data.count(b"<") - (0 if end_tags else data.count(b"</"))
        if self._max_attributes is not None:
            self._attributes += data.count(b"=")
        if self._tags > MAX_TAGS or (
            self._max_attributes is not None and self._attributes > self._max_attributes
        ):
            raise TooMuchTextError(f"{self._book} has more text than Tomecast can read safely")

    def _check_file(self, name: str, size: int) -> None:
        largest = (
            MAX_DOCUMENT_BYTES if self._max_document_bytes is None else self._max_document_bytes
        )
        if size > largest:
            raise InvalidEbookError(f"{name} is too large to read safely")

    def _check_book(self, size: int, pictures: int | None = None) -> None:
        """Refuse a file of ``size`` bytes that takes the book past its limit. ``pictures``
        is how many of them are the base64 of pictures inside the page, if it's been read.

        The error says the book has too many pictures when they're most of what's known of
        it (the file in hand only once it's read), and too much text otherwise."""
        limit = MAX_BOOK_MARKUP_BYTES if self._max_bytes is None else self._max_bytes
        if self._bytes + size <= limit:
            return
        known = self._bytes + (size if pictures is not None else 0)
        if 2 * (self._pictures + (pictures or 0)) > known > 0:
            raise TooMuchTextError(
                f"{self._book} has more pictures inside its pages than Tomecast can read safely"
            )
        raise TooMuchTextError(f"{self._book} has more text than Tomecast can read safely")


def child_elements(element: etree._Element, name: str) -> Iterator[etree._Element]:
    """Yield the direct children with this local name, in document order."""
    return (child for child in element if local_name(child) == name)
