"""The book model every reader produces and the rest of Tomecast consumes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

# Around a footnote marker (a superscript "1" or "*") in a block's text. Readers wrap markers
# in these so cleanup can remove them, or keep them, as its options say. They are in Unicode's
# private-use area, so they never stand for real text, and cleanup always removes them.
MARKER_START = "\ue000"
MARKER_END = "\ue001"


@dataclass(frozen=True, slots=True)
class Cover:
    """A cover image, kept as raw bytes."""

    data: bytes
    media_type: str  # "image/jpeg" or "image/png"


@dataclass(frozen=True, slots=True)
class Chapter:
    """One chapter: an optional title and its paragraphs of plain text, in reading order."""

    title: str
    paragraphs: tuple[str, ...]

    def spoken_paragraphs(self) -> tuple[str, ...]:
        """The paragraphs to voice, with the chapter title (if any) read first."""
        return (self.title, *self.paragraphs) if self.title else self.paragraphs


class Role(StrEnum):
    """What a block of text is, as far as its reader can tell."""

    BODY = "body"
    HEADING = "heading"  # a heading inside a chapter (chapter titles are the chapter's title)
    FOOTNOTE = "footnote"  # a note's text, from the foot of a page
    CAPTION = "caption"  # text under or over a figure
    TABLE = "table"  # the text of a table, row by row


class Band(StrEnum):
    """Where on its page a block sits, when it's apart from the text: a header, a footer, or
    a line number in the margin beside the text."""

    TOP = "top"
    BOTTOM = "bottom"
    MARGIN = "margin"


@dataclass(frozen=True, slots=True)
class Block:
    """A block of text as laid out: a paragraph, or the part of one in a column of one page.

    ``lines`` are the lines as printed, so a word broken over two of them is still broken
    (cleanup joins them). Footnote markers are wrapped in :data:`MARKER_START` and
    :data:`MARKER_END`.
    """

    lines: tuple[str, ...]
    role: Role = Role.BODY
    page: int | None = None  # the page it's on (0-based), for formats with pages
    band: Band | None = None  # set when it's on its own at the top, bottom or side of the page
    # The block starts flush at the top of a column (or in lowercase), so it may carry on a
    # paragraph from the previous column or page.
    continues: bool = False
    # A layout model (the optional AI pass) marked it as a page header or footer, so cleanup
    # treats it as page furniture whether or not it repeats.
    furniture: bool = False
    # A layout model marked it as part of a table of contents or an index (Docling's
    # "document index"), so cleanup can tell a contents section by it, not only by its lines'
    # page numbers. The block is still read unless that section is left out.
    document_index: bool = False
    # A note printed in the margin beside the text (a sidenote). It's body text, read as a
    # paragraph of its own after the paragraph it starts beside, so cleanup joins a
    # paragraph that a page or column break split past it (see cleanup._join_fragments).
    sidenote: bool = False
    # Read by OCR from a page picture (the OCR add-on), not from a text layer. Cleanup never
    # leaves one out as a caption or a table: a layout model's label is no proof of either,
    # and each line the model wrote is a block of its own, so a block may be one line from
    # the middle of a paragraph that starts like a caption ("…is shown in / Fig. 3. It
    # consists").
    scanned: bool = False
    # Text read where it was found but out of place in the text around it: the lines a PDF
    # caption's block held past the caption's own (see readers/pdf._join_captions), which may
    # be the caption's tail. Like a sidenote, it never joins anything and nothing joins it,
    # so a paragraph a figure cut is joined past it.
    out_of_place: bool = False


@dataclass(frozen=True, slots=True)
class RawChapter:
    """A chapter as its reader found it, before cleanup: a title and blocks of text."""

    title: str
    blocks: tuple[Block, ...]


@dataclass(frozen=True, slots=True)
class Book:
    """A whole book, ready to be voiced.

    ``raw`` holds the book as its reader found it, in blocks, for formats that need cleanup to
    read it: PDF (laid out on pages), EPUB and HTML (whose markup tags notes and note
    references), DOCX (for its footnotes and endnotes) and FB2 (whose notes body holds its
    notes). Their readers fill ``chapters`` with every block of text as found, and
    :func:`tomecast.cleanup.clean` rebuilds ``chapters`` from ``raw``, leaving out page
    numbers, footnote markers and the like. Other formats leave ``raw`` empty.

    ``warnings`` are sentences for people about text the reader couldn't read, such as a
    damaged page, so nothing is left out without a word. They end up in the conversion's
    warnings.

    ``picture_pages`` are the pages (0-based) of a PDF that are pictures with no text the
    reader could read, left out of a book that isn't a scan (a picture cover isn't counted).
    They may be scanned pages of text: the OCR add-on (:mod:`tomecast.ocr`) can read them.
    """

    title: str
    authors: tuple[str, ...]
    language: str | None
    chapters: tuple[Chapter, ...]
    cover: Cover | None = None
    raw: tuple[RawChapter, ...] = ()
    warnings: tuple[str, ...] = ()
    picture_pages: tuple[int, ...] = ()

    @property
    def has_pages(self) -> bool:
        """Whether the book is laid out in pages (a PDF), so it may have page numbers."""
        return any(block.page is not None for chapter in self.raw for block in chapter.blocks)
