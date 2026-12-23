"""Read FictionBook 2 (``.fb2``) files into a :class:`~tomecast.book.Book`.

An FB2 file is one XML document: a ``<description>`` with the metadata, one or more ``<body>``
elements of nested ``<section>``s, and base64 ``<binary>`` images. Every titled section starts
a chapter. The book's blurb (``<annotation>``) is metadata and isn't read.

Notes live in a body of their own (``<body name="notes">``, or ``name="comments"``), one
``<section id="…">`` each, and the text refers to them with links like
``<a l:href="#n1" type="note">[1]</a>``. A reference's label ("[1]", "*", "iv") is wrapped in
:data:`~tomecast.book.MARKER_START` and :data:`~tomecast.book.MARKER_END`; a link whose text
is words ("Paris") is read as part of its sentence. So is a link whose text could be a word or
a year ("a", "I", "1865"), unless the note it links to has that label, or has none and the
link is typed as a note. A note's title is its label when it looks like one ("1", "*"), and
otherwise its first paragraph. Sections that hold notes group them, and a group's title is
read with any text in the group that isn't a note; but a section the text links to, with text
of its own around the notes in it, is one long note with sub-notes. Each note is tagged
:attr:`~tomecast.book.Role.FOOTNOTE` and placed after the text of the chapter that first links
to it (a note nothing links to, and text in the notes body that isn't a note, go after the
text of the last chapter that has some). The book is recorded that way in ``Book.raw``, so
cleanup leaves the markers and notes out, or reads the notes at the end of their chapter,
exactly as it does a PDF's footnotes.

FB2 files are untrusted input. They're decoded like HTML (never failing, see
:mod:`tomecast.readers._decoding`) and parsed without expanding entities, loading DTDs or
touching the network, and a file that defines entities at all is refused, because a reference
to one would otherwise silently lose its text (and is how "billion laughs" files work). HTML's
named entities (``&nbsp;``, ``&mdash;``), which converters often write though XML doesn't
define them, are put in as their characters before parsing (see
:func:`~tomecast.readers._markup.expand_html_entities`); any other is refused. A
picture is one base64 text, which can be larger than libxml2's usual 10 MB limit for a text,
so that limit is lifted: the whole file is still capped at 64 MB, its tags and attributes are
counted before it's parsed and limited (see :func:`parse_fb2`), and nesting deeper than 256
levels (libxml2's usual cap) is refused.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import re
from collections.abc import Container, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from lxml import etree

from tomecast.book import MARKER_END, MARKER_START, Book, Cover, RawChapter, Role
from tomecast.book import Block as LaidOutBlock
from tomecast.chunking import normalize_whitespace
from tomecast.cleanup import CleanupOptions, clean
from tomecast.readers import _markup
from tomecast.readers._markup import (
    Block,
    ChapterStart,
    MarkupBudget,
    child_elements,
    descendants,
    element_text,
    expand_html_entities,
    first,
    image_type,
    local_name,
    raised_apart,
    read_limited,
    readable_source,
    readable_tree,
    xml_parser,
)
from tomecast.readers.errors import InvalidEbookError

# Elements that hold one paragraph of text, however much inline markup is inside.
_TEXT_ELEMENTS = frozenset({"p", "v", "subtitle", "text-author", "date", "th", "td"})
# Elements with nothing to read.
_SILENT_ELEMENTS = frozenset({"image", "empty-line", "binary"})
# The names of the bodies that hold notes rather than the book's text.
_NOTE_BODIES = frozenset({"notes", "comments"})
_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
_AUTHOR_PARTS = ("first-name", "middle-name", "last-name")
# The deepest nesting read: libxml2's usual cap, which the huge-text parser raises to 2048.
# The reader recurses once per level, so this keeps it well within Python's recursion limit.
MAX_DEPTH = 256
# The limit on an FB2's attributes, besides MarkupBudget's on tags. An FB2 is one file, parsed
# whole with its pictures in it (base64 text), so like a DOCX it's limited as a whole: its
# markup may be as large as the file may be, and it's the attributes that are limited, since
# each takes about 240 bytes once parsed.
MAX_ATTRIBUTES = 2_500_000  # counted by their "="
# The markup is counted as it's parsed, in UTF-8, which can take up to this many bytes for each
# byte of the file (a curly quote is one byte in Windows-1252, and three in UTF-8). So the limit
# on its bytes refuses nothing the limit on the file's size lets through.
_UTF8_BYTES_PER_BYTE = 3
# The text of a note reference, its label: a number ("12", "3a", "¹²"), symbols ("*", "†",
# "**"), a roman numeral up to 39 ("iv", "xii") or a single letter, maybe in brackets ("[12]",
# "(a)", "*)"). Any other text that links to a note ("Paris", "the remarks on the voyage") is
# part of its sentence.
_NOTE_SYMBOL = "[*#\u2020\u2021\u00a7\u00b6\u2016]"  # * # † ‡ § ¶ ‖
_NOTE_LABEL = re.compile(
    r"[\[({<]?\s*(?:"
    + _NOTE_SYMBOL
    + r"{0,3}(?:\d{1,4}[^\W\d_]?|[\u00b9\u00b2\u00b3\u2070-\u2079]{1,4})"  # "12", "*1", "3a"
    + f"|{_NOTE_SYMBOL}{{1,4}}"  # "*", "††"
    + r"|(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3})"  # a roman numeral up to 39
    + r"|[^\W\d_]"  # a single letter
    + r")\s*[\])}>]?[.)]?",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class _NoteRef:
    """The text just read refers to the note with this id."""

    note_id: str


@dataclass(frozen=True, slots=True)
class _Note:
    """One note: its label (its title, if that's a label like "1"; may be empty) and its
    paragraphs."""

    label: str
    paragraphs: tuple[str, ...]


# What the reader gathers: paragraphs, chapter starts and note references. (FB2 has no
# sections tagged as not being the book's text, so no :class:`_markup.SkippedSection`.)
_Item = Block | ChapterStart | _NoteRef
# A paragraph that's nothing but text in footnote markers.
_ONLY_MARKERS = re.compile(rf"(?:{MARKER_START}[^{MARKER_END}]*{MARKER_END}\s*)+")
# For reading text inside the notes themselves: no ids of notes, and so no labels.
_NO_NOTES: Mapping[str, str] = MappingProxyType({})


def read_fb2(path: Path) -> Book:
    """Read an FB2 file into a :class:`~tomecast.book.Book`.

    Raises:
        InvalidEbookError: if the file isn't well-formed FictionBook XML, defines entities, is
            too large, has too much markup or is too deeply nested to read safely, or has no
            readable text.
        OSError: if the file itself can't be opened.
    """
    root = parse_fb2(read_limited(path), path.name)
    bodies = list(child_elements(root, "body"))
    linked = _link_targets(body for body in bodies if not _holds_notes(body))
    notes: list[tuple[str, _Note]] = []
    inner: list[tuple[str, int, str]] = []
    for body in filter(_holds_notes, bodies):
        _read_notes(body, linked, notes, inner)
    by_id: dict[str, int] = {}
    for index, (note_id, _) in enumerate(notes):
        if note_id:
            by_id.setdefault(note_id, index)
    labels = {note_id: notes[index][1].label for note_id, index in by_id.items()}
    for note_id, index, label in inner:  # a link to a sub-note refers to the note it's in
        if note_id not in by_id:
            by_id[note_id], labels[note_id] = index, label
    items: list[_Item] = []
    for body in bodies:
        if not _holds_notes(body):
            _read_container(body, items, labels)
    raw = _assemble(items, notes, by_id)
    if not raw:
        raise InvalidEbookError(f"{path.name} has no readable text")
    info = first(root, "title-info")
    title = ""
    authors: tuple[str, ...] = ()
    language: str | None = None
    cover: Cover | None = None
    if info is not None:
        book_title = first(info, "book-title")
        title = element_text(book_title) if book_title is not None else ""
        authors = tuple(name for name in map(_author_name, child_elements(info, "author")) if name)
        lang = first(info, "lang")
        language = element_text(lang) if lang is not None and element_text(lang) else None
        cover = _read_cover(root, info)
    book = Book(
        title=title or path.stem,
        authors=authors,
        language=language,
        chapters=(),
        cover=cover,
        raw=tuple(raw),
    )
    # The chapters as found: every paragraph and note, with the markers' text left in.
    as_found = clean(book, CleanupOptions.keep_everything()).book.chapters
    if not as_found:
        raise InvalidEbookError(f"{path.name} has no readable text")
    return dataclasses.replace(book, chapters=as_found)


def parse_fb2(data: bytes, name: str) -> etree._Element:
    """Parse FB2 bytes safely and check that they are a FictionBook.

    The markup is counted before it's parsed, and a book with more tags or attributes than is
    safe to parse is refused (see :class:`~tomecast.readers._markup.MarkupBudget`).
    """
    source = expand_html_entities(readable_source(data)).encode("utf-8")
    largest = _UTF8_BYTES_PER_BYTE * _markup.MAX_FILE_BYTES
    MarkupBudget(
        name, max_document_bytes=largest, max_bytes=largest, max_attributes=MAX_ATTRIBUTES
    ).take(name, source)
    try:
        root = etree.fromstring(source, xml_parser(encoding="utf-8", huge_tree=True))
    except etree.XMLSyntaxError as error:
        raise InvalidEbookError(f"{name} isn't a well-formed FB2 file: {error}") from error
    if local_name(root) != "fictionbook":
        raise InvalidEbookError(f"{name} isn't an FB2 book: its root element isn't FictionBook")
    if next(root.iter(etree.Entity), None) is not None:
        raise InvalidEbookError(
            f"{name} defines XML entities, which Tomecast refuses to read (they can hide "
            "text or be used to exhaust memory)"
        )
    if _nested_deeper_than(root, MAX_DEPTH):
        raise InvalidEbookError(
            f"{name} is nested more than {MAX_DEPTH} levels deep, too deep to read safely"
        )
    return readable_tree(root)


def _nested_deeper_than(root: etree._Element, limit: int) -> bool:
    depth = 0
    for event, _ in etree.iterwalk(root, events=("start", "end")):
        depth += 1 if event == "start" else -1
        if depth > limit:
            return True
    return False


def _holds_notes(body: etree._Element) -> bool:
    return (body.get("name") or "").strip().lower() in _NOTE_BODIES


def _link_targets(bodies: Iterable[etree._Element]) -> set[str]:
    """The ids that links in these bodies point to (``l:href="#n1"`` points to "n1")."""
    targets: set[str] = set()
    for body in bodies:
        for link in descendants(body, "a"):
            href = (link.get(_XLINK_HREF) or _any_href(link)).strip()
            if href.startswith("#") and href[1:]:
                targets.add(href[1:])
    return targets


# --- The text -----------------------------------------------------------------------------


def _read_container(
    element: etree._Element,
    items: list[_Item],
    notes: Mapping[str, str],
    sub_notes: Container[etree._Element] = frozenset(),
) -> None:
    """Add the paragraphs of a body, section or other container, in reading order.

    A ``<title>`` directly inside a body or section starts a chapter; anywhere else (a poem's
    title, say) it's just a paragraph. Any text that isn't inside a known paragraph element is
    kept as a paragraph too, so nothing is lost on an unusual file. ``notes`` maps the ids of
    the book's notes to their labels, so references to them can be found (see
    :func:`_inline_text`). In a note, ``sub_notes`` holds the sections in it that are notes of
    their own, whose titles, when they're labels ("5a"), are paragraphs in footnote markers.
    """
    _add_loose_text(element.text, items)
    for child in element:
        name = local_name(child)
        if not name or name in _SILENT_ELEMENTS:  # a comment or processing instruction
            pass
        elif name in _TEXT_ELEMENTS:
            refs: list[str] = []
            _add_paragraph(_inline_text(child, notes, refs), items)
            items.extend(map(_NoteRef, refs))
        elif name == "title":
            refs = []
            text = _title_text(child, notes, refs)
            if element in sub_notes and _NOTE_LABEL.fullmatch(text):
                _add_paragraph(f"{MARKER_START}{text}{MARKER_END}", items)
            elif local_name(element) in {"body", "section"}:
                if text:
                    items.append(ChapterStart(text))
            else:
                _add_paragraph(text, items)
            items.extend(map(_NoteRef, refs))
        else:
            _read_container(child, items, notes, sub_notes)
        _add_loose_text(child.tail, items)


def _inline_text(element: etree._Element, notes: Mapping[str, str], refs: list[str]) -> str:
    """An element's text, whitespace-normalized, with each note reference's text wrapped in
    footnote markers. The ids of the notes it refers to are added to ``refs``."""

    def gather(element: etree._Element, parts: list[str]) -> None:
        parts.append(element.text or "")
        for child in element:
            note_id = _note_link(child, notes)
            if note_id:
                refs.append(note_id)
            label = element_text(child) if note_id is not None else ""
            typed = _typed_as_note(child)
            if label and _is_label(label, typed=typed, note_label=notes.get(note_id or "")):
                parts.append(f"{MARKER_START}{label}{MARKER_END}")
            elif local_name(child) == "sup":
                raised: list[str] = []
                gather(child, raised)
                parts.append(raised_apart(parts, "".join(raised)))
            else:  # not a link to a note, or words that link to one: part of the sentence
                gather(child, parts)
            parts.append(child.tail or "")

    parts: list[str] = []
    gather(element, parts)
    return normalize_whitespace("".join(parts))


def _note_link(element: etree._Element, notes: Container[str]) -> str | None:
    """If ``element`` is a link to a note, the note's id ("" if the book doesn't have the
    note); otherwise None.

    A link with ``type="note"`` is one, as FB2 defines. So is any link to one of the book's
    notes, as some converters leave the type out. Only a link whose text looks like a label
    (:func:`_is_label`) is a reference to leave out of the sentence; the text of any other
    is read, and the note still goes after its chapter.
    """
    if local_name(element) != "a":
        return None
    href = (element.get(_XLINK_HREF) or _any_href(element)).strip()
    target = href[1:] if href.startswith("#") else ""
    if target and target in notes:
        return target
    if _typed_as_note(element):
        return ""
    return None


def _typed_as_note(element: etree._Element) -> bool:
    return (element.get("type") or "").strip().lower() == "note"


def _is_label(text: str, *, typed: bool, note_label: str | None) -> bool:
    """Whether a note link's text is a label ("[12]", "*", "iv") rather than words.

    Text that could as well be a word or a year ("a", "I", "1865") is a label only if the note
    it links to has the same label ("a)", "I."), or, on a link with ``type="note"`` (which
    says it's a reference), if that note has no label. It's read as a word when the note's
    label is another one ("15"), or when the book has no such note. ``note_label`` is the label
    of the note the link goes to ("" if it has none), or None if the book has no such note.
    """
    if not _NOTE_LABEL.fullmatch(text):
        return False
    if not _like_a_word(text):
        return True
    if note_label is None:
        return False
    return _label_core(note_label) == _label_core(text) if note_label else typed


def _like_a_word(text: str) -> bool:
    """Whether a label could as well be a word or a year in its sentence: bare letters ("a",
    "I", "iv") or a four-digit number ("1865"). Brackets, symbols or superscripts make it a
    label ("[a]", "a)", "*", "¹")."""
    bare = text.strip().removesuffix(".").rstrip()
    return bare.isalpha() or (len(bare) == 4 and bare.isdecimal())


def _label_core(label: str) -> str:
    """A label without its brackets and punctuation, to compare: "a)", "[A]" and "a" match."""
    return re.sub(r"[\W_]+", "", label).casefold()


def _title_text(title: etree._Element, notes: Mapping[str, str], refs: list[str]) -> str:
    """A ``<title>``'s text, its paragraphs joined by spaces (see :func:`_inline_text`)."""
    return " ".join(filter(None, (_inline_text(part, notes, refs) for part in _title_parts(title))))


def _title_parts(title: etree._Element) -> list[etree._Element]:
    """The elements holding a title's text: its paragraphs, or the title itself if it has none."""
    parts = [child for child in title if local_name(child) in {"p", "subtitle"}]
    return parts or [title]


def _add_paragraph(text: str, items: list[_Item]) -> None:
    if text:
        items.append(Block(text))


def _add_loose_text(text: str | None, items: list[_Item]) -> None:
    if text:
        _add_paragraph(normalize_whitespace(text), items)


# --- Notes --------------------------------------------------------------------------------


def _read_notes(
    body: etree._Element,
    linked: Container[str],
    notes: list[tuple[str, _Note]],
    inner: list[tuple[str, int, str]],
) -> None:
    """Add the notes in a notes body to ``notes``, in order, as (id, note) pairs.

    Each ``<section>`` with an ``id`` is a note, and its title is the note's label. A section
    without one, or one that holds sections with ids (notes), is a group, unless the text
    links to it (``linked`` holds the ids the text links to) and it has text of its own: then
    it's a long note with sub-notes, read whole. The ids of its sub-notes are added to
    ``inner``, with the index of the note in ``notes`` and the sub-note's label, so a link to
    one refers to the note it's in. Any text in a group that isn't a note is kept as a note
    with no id, which nothing refers to, so it isn't lost.

    A group's title (or the body's) heads everything in it. It's read with the first text in
    the group that isn't a note ("A Word on the Text" and its paragraphs), so that text keeps
    its heading. A title over nothing but notes ("Notes", "Notes to Part Two") isn't read:
    its notes each move to the chapter that refers to them, so it has nowhere to go.
    """
    groups = _note_groups(body, linked)
    headings: list[str] = []  # the titles of the groups being read, "" once read

    def read_group(group: etree._Element) -> None:
        outside = len(headings)
        loose: list[_Item] = []

        def keep_loose() -> None:
            paragraphs = tuple(_texts(loose))
            if paragraphs:
                notes.append(("", _Note("", (*filter(None, headings), *paragraphs))))
                headings[:] = [""] * len(headings)
            loose.clear()

        _add_loose_text(group.text, loose)
        for child in group:
            name = local_name(child)
            if name == "section":
                keep_loose()
                note_id = _section_id(child)
                if note_id and child not in groups:
                    notes.append((note_id, _read_note(child)))
                    inner.extend(
                        (_section_id(section), len(notes) - 1, _section_label(section))
                        for section in descendants(child, "section")
                        if section is not child and _section_id(section)
                    )
                else:
                    read_group(child)
            elif name == "title":
                keep_loose()
                headings.append(_title_text(child, _NO_NOTES, []))
            elif name in _TEXT_ELEMENTS:
                _add_paragraph(_inline_text(child, _NO_NOTES, []), loose)
            elif name and name not in _SILENT_ELEMENTS:
                _read_container(child, loose, _NO_NOTES)
            _add_loose_text(child.tail, loose)
        keep_loose()
        del headings[outside:]

    read_group(body)


def _note_groups(body: etree._Element, linked: Container[str]) -> set[etree._Element]:
    """The elements in a notes body that hold sections with ids (notes): groups of notes.

    A section the text links to that has text of its own besides its title and the sections
    in it is a note, not a group (see :func:`_is_long_note`), and so are the elements in it.
    """
    groups: set[etree._Element] = set()
    long_notes: dict[etree._Element, bool] = {}  # each section checked once
    for section in descendants(body, "section"):
        if _section_id(section):
            parent = section.getparent()
            while parent is not None and parent is not body and parent not in groups:
                if parent not in long_notes:
                    long_notes[parent] = _is_long_note(parent, linked)
                if long_notes[parent]:
                    break  # it's a note; the elements around it are marked from it
                groups.add(parent)
                parent = parent.getparent()
    return groups


def _is_long_note(element: etree._Element, linked: Container[str]) -> bool:
    """Whether a section with sections with ids in it is one long note with sub-notes: the
    text links to it, and it has text of its own besides its title and those sections."""
    if local_name(element) != "section" or _section_id(element) not in linked:
        return False
    if (element.text or "").strip():
        return True
    for child in element:
        if (child.tail or "").strip():
            return True
        name = local_name(child)
        if name and name not in {"section", "title", *_SILENT_ELEMENTS} and element_text(child):
            return True
    return False


def _section_id(section: etree._Element) -> str:
    return (section.get("id") or "").strip()


def _section_label(section: etree._Element) -> str:
    """A section's title if that's a label ("1", "[2]", "*"), else ""."""
    title = next(child_elements(section, "title"), None)
    text = _title_text(title, _NO_NOTES, []) if title is not None else ""
    return text if _NOTE_LABEL.fullmatch(text) else ""


def _read_note(section: etree._Element) -> _Note:
    """Read one note's section: a title that's a label ("1", "[2]", "*") is the note's label,
    and everything else is its text.

    A title in words ("On the Voyage to Lisbon", as glossary notes have) is the note's first
    paragraph, not its label: cleanup leaves a footnote's label out without logging it, so
    words there would be lost.
    """
    sub_notes = {inner for inner in descendants(section, "section") if _section_id(inner)}
    sub_notes.discard(section)
    items: list[_Item] = []
    _read_container(section, items, _NO_NOTES, sub_notes)
    title = items[0] if items else None
    if isinstance(title, ChapterStart) and _NOTE_LABEL.fullmatch(title.title):
        return _Note(title.title, tuple(_labels_joined(_texts(items[1:]))))
    return _Note("", tuple(_labels_joined(_texts(items))))


def _labels_joined(paragraphs: list[str]) -> list[str]:
    """A note's paragraphs, with a sub-note's label (a paragraph that's only footnote markers,
    see :func:`_read_container`) starting the paragraph after it, as it was printed."""
    joined: list[str] = []
    label = ""
    for text in paragraphs:
        if _ONLY_MARKERS.fullmatch(text):
            label += f"{text} "
        else:
            joined.append(label + text)
            label = ""
    if label:
        joined.append(label.rstrip())
    return joined


def _texts(items: list[_Item]) -> list[str]:
    """The paragraphs of some items, with any chapter starts (titles in a note) as paragraphs."""
    return [
        item.title if isinstance(item, ChapterStart) else item.text
        for item in items
        if not isinstance(item, _NoteRef)
    ]


def _note_blocks(note: _Note) -> list[LaidOutBlock]:
    """A note as footnote blocks, one per paragraph.

    Each starts with the note's label in markers (an empty one after the first paragraph), so
    cleanup's rule for a footnote's own label removes exactly the label, and never mistakes
    the start of the note's text ("1865 was…") for one.
    """
    label, paragraphs = note.label, note.paragraphs
    if not paragraphs:  # the title is all there is: it's the note's text
        label, paragraphs = "", ((note.label,) if note.label else ())
    return [
        LaidOutBlock(
            (f"{MARKER_START}{label if i == 0 else ''}{MARKER_END} {text}",), Role.FOOTNOTE
        )
        for i, text in enumerate(paragraphs)
    ]


# --- Chapters -----------------------------------------------------------------------------


def _assemble(
    items: list[_Item], notes: list[tuple[str, _Note]], by_id: Mapping[str, int]
) -> list[RawChapter]:
    """Group the text into chapters, each followed by the notes it's the first to refer to.

    Text before the first chapter start gets title ``""``. Notes nothing refers to go after the
    last chapter's text, so they're left out or read like any other note, never lost.
    """
    chapters: list[tuple[str, list[LaidOutBlock], list[int]]] = []
    placed: set[int] = set()
    title = ""
    blocks: list[LaidOutBlock] = []
    referred: list[int] = []  # indices into ``notes``, in the order the chapter refers to them

    def finish_chapter() -> None:
        if title or blocks:
            chapters.append((title, blocks, referred))
        else:
            placed.difference_update(referred)

    for item in items:
        if isinstance(item, ChapterStart):
            finish_chapter()
            title, blocks, referred = item.title, [], []
        elif isinstance(item, Block):
            blocks.append(LaidOutBlock((item.text,)))
        else:
            index = by_id.get(item.note_id)
            if index is not None and index not in placed:
                placed.add(index)
                referred.append(index)
    finish_chapter()
    if not chapters:
        return []
    # After the text of the last chapter that has some, so a closing title with no text ("The
    # End") isn't left heading nothing but notes, which cleanup would drop with them.
    last = next((c for c in reversed(chapters) if c[1]), chapters[-1])
    last[2].extend(index for index in range(len(notes)) if index not in placed)
    return [
        RawChapter(
            title,
            (*blocks, *(block for index in referred for block in _note_blocks(notes[index][1]))),
        )
        for title, blocks, referred in chapters
    ]


# --- Metadata -----------------------------------------------------------------------------


def _author_name(author: etree._Element) -> str:
    parts = [
        element_text(part)
        for name in _AUTHOR_PARTS
        for part in child_elements(author, name)
        if element_text(part)
    ]
    if parts:
        return " ".join(parts)
    nickname = first(author, "nickname")
    return element_text(nickname) if nickname is not None else ""


def _read_cover(root: etree._Element, info: etree._Element) -> Cover | None:
    """Find the ``<coverpage>`` image and decode its ``<binary>``; None if it's missing or isn't
    a PNG or JPEG."""
    coverpage = first(info, "coverpage")
    if coverpage is None:
        return None
    for image in descendants(coverpage, "image"):
        href = (image.get(_XLINK_HREF) or _any_href(image)).strip()
        if not href.startswith("#"):
            continue
        for binary in child_elements(root, "binary"):
            if binary.get("id") == href[1:]:
                return _decode_cover(binary)
    return None


def _any_href(element: etree._Element) -> str:
    """An ``href`` attribute in any namespace (files use ``l:href`` and ``xlink:href`` alike)."""
    for key, value in element.attrib.items():
        if isinstance(key, str) and key.rpartition("}")[2] == "href":
            return str(value)
    return ""


def _decode_cover(binary: etree._Element) -> Cover | None:
    try:
        data = base64.b64decode("".join((binary.text or "").split()), validate=True)
    except (binascii.Error, ValueError):
        return None
    media_type = image_type(data)
    return Cover(data, media_type) if media_type else None
