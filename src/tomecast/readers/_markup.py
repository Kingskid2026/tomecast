"""Shared pieces for readers that turn (X)HTML into paragraphs and chapters.

The EPUB reader and the HTML reader both walk markup the same way, so the walking, the
forgiving parsing and the chapter assembly live here. Everything is untrusted input: XML is
parsed without loading DTDs or touching the network, and only simple text entities a document
defines itself are expanded (see :func:`_expand_internal_subset`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from html.entities import html5
from pathlib import Path

import lxml.html
from lxml import etree

from tomecast.book import Chapter
from tomecast.chunking import normalize_whitespace
from tomecast.readers._decoding import decode_markup, needs_readable_text, readable_text
from tomecast.readers.errors import InvalidEbookError

# The most bytes read from a single-file book (HTML, FB2, TXT), so a huge file can't use all memory.
MAX_FILE_BYTES = 64 * 1024 * 1024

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
_NEVER_READ_TAGS = frozenset({"head", "title", "script", "style"})
_GUTENBERG_IDS = frozenset({"pg-header", "pg-footer"})
_SKIPPED_CLASSES = frozenset({"pagenum", "pg-boilerplate"})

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


@dataclass(frozen=True, slots=True)
class Block:
    """One paragraph of text, and the level (1 to 6) of the heading it came from, if any."""

    text: str
    heading_level: int = 0

    @property
    def is_heading(self) -> bool:
        return self.heading_level > 0


@dataclass(frozen=True, slots=True)
class ChapterStart:
    """A new chapter starts here."""

    title: str


Event = Block | ChapterStart


class DocumentWalker:
    """Walks one document in reading order, turning its blocks of text into paragraphs.

    Text is gathered until the next block boundary (the start or end of a block element), so
    a block's text, including inline children like ``<em>`` and ``<a>``, becomes one
    paragraph. A container's loose text around nested blocks is kept as paragraphs of its own.
    Images are only read as drop caps (see :func:`_drop_cap_letters`).
    """

    def __init__(self, targets: Mapping[str, Sequence[str]]) -> None:
        self._targets = dict(targets)  # element id -> titles of the chapters starting there
        self._events: list[Event] = []
        self._text: list[str] = []
        self._has_text = False  # whether the paragraph so far has text besides drop caps
        self._images: list[str] = []  # the paragraph's images: drop-cap letters, or ""
        self._detached_drop_cap = ""  # a drop cap that had a block to itself
        self._heading_depth = 0
        self._heading_level = 0  # the level of the outermost heading being read

    def walk(self, root: etree._Element) -> list[Event]:
        """Return the paragraphs and chapter starts of the document under ``root``."""
        self._visit(root)
        self._end_paragraph()
        return self._events

    def _visit(self, element: etree._Element) -> None:
        # libxml2 caps nesting at 256 levels, so this recursion stays well within Python's limit.
        self._start_chapters_at(element)
        name = local_name(element)
        if name == "br":
            self._text.append(" ")
            return
        is_block = name in _BLOCK_TAGS
        is_heading = name in _HEADING_TAGS
        if is_block:
            self._end_paragraph()
        if _is_skipped(element, name):
            return  # the caller still reads the text after it (its tail)
        if name == "img":
            letters = _drop_cap_letters(element)
            self._images.append(letters)
            self._text.append(letters)  # no space after it: a drop cap starts the next word
            return
        if is_heading:
            if self._heading_depth == 0:
                self._heading_level = int(name[1])
            self._heading_depth += 1
        self._add(element.text)
        for child in element:
            if isinstance(child.tag, str):  # an element, not a comment or entity reference
                self._visit(child)
            self._add(child.tail)
        if is_block:
            self._end_paragraph()
        if is_heading:
            self._heading_depth -= 1

    def _start_chapters_at(self, element: etree._Element) -> None:
        for name in anchor_names(element):
            titles = self._targets.pop(name, ())
            if titles:
                self._end_paragraph()
                self._events.extend(ChapterStart(title) for title in titles)
                self._detached_drop_cap = ""  # a drop cap never carries into another chapter

    def _add(self, text: str | None) -> None:
        if text:
            self._text.append(text)
            self._has_text = self._has_text or not text.isspace()

    def _end_paragraph(self) -> None:
        # Without text around it, an image isn't part of a word, so it isn't read here.
        text = normalize_whitespace("".join(self._text)) if self._has_text else ""
        lone_image = self._images[0] if not self._has_text and len(self._images) == 1 else ""
        heading_level = self._heading_level if self._heading_depth > 0 else 0
        self._text.clear()
        self._images.clear()
        self._has_text = False
        if text:
            # A drop cap in a block of its own (Project Gutenberg's illustrated capitals) starts
            # the next paragraph, if that paragraph begins mid-word with a lowercase letter.
            if self._detached_drop_cap and not heading_level and text[0].islower():
                text = self._detached_drop_cap + text
            self._detached_drop_cap = ""
            self._events.append(Block(text, heading_level))
        elif lone_image:
            self._detached_drop_cap = lone_image


def _drop_cap_letters(image: etree._Element) -> str:
    """Return an image's alt text if it's a drop cap's letters, else ``""``.

    Illustrated drop caps draw the first letter of a paragraph as a picture, as in
    ``<img alt="T"/>he quick fox``, so the letter must be read for the word to make sense.
    Only alt text of one or two letters or digits counts: longer alt text describes a picture
    (which isn't read), whatever the image's class says, and ``*`` is an ornament.
    """
    alt = (image.get("alt") or "").strip()
    return alt if len(alt) <= 2 and alt.isalnum() else ""


def _is_skipped(element: etree._Element, name: str) -> bool:
    """Return whether an element, and everything inside it, is known not to be book text."""
    if name in _NEVER_READ_TAGS:
        return True
    if "pagebreak" in epub_types(element) or "doc-pagebreak" in tokens(element.get("role")):
        return True
    if tokens(element.get("class")) & _SKIPPED_CLASSES:
        return True
    return element.get("id") in _GUTENBERG_IDS


def anchor_names(element: etree._Element) -> list[str]:
    """Return the names a link can point to: the ``id``, and ``name`` on old ``<a>`` anchors."""
    names = [element.get("id")]
    if local_name(element) == "a":
        names.append(element.get("name"))
    return [name for name in names if name]


# --- Chapters ------------------------------------------------------------------------------


def assemble_chapters(events: Iterable[Event]) -> list[Chapter]:
    """Group paragraphs into chapters. Text before the first chapter start gets title ``""``."""
    chapters: list[Chapter] = []
    title = ""
    blocks: list[Block] = []

    def finish_chapter() -> None:
        chapter = _make_chapter(title, blocks)
        if chapter is not None:
            chapters.append(chapter)

    for event in events:
        if isinstance(event, ChapterStart):
            finish_chapter()
            title, blocks = event.title, []
        else:
            blocks.append(event)
    finish_chapter()
    return chapters


def _make_chapter(title: str, blocks: Sequence[Block]) -> Chapter | None:
    """Build a chapter, dropping leading headings that repeat its title.

    The title is spoken before the chapter, so a heading saying the same thing would be read
    twice. Returns None for a chapter with no title and no text.
    """
    start = 0
    while start < len(blocks) and blocks[start].is_heading and _repeats(blocks[start].text, title):
        start += 1
    paragraphs = tuple(block.text for block in blocks[start:])
    if not title and not paragraphs:
        return None
    return Chapter(title=title, paragraphs=paragraphs)


def _repeats(heading: str, title: str) -> bool:
    """Return whether a heading says the same as the title, or a run of words in it.

    Case, whitespace and punctuation are ignored, and roman numerals count as numbers, so the
    heading "CHAPTER 1. Loomings" repeats the title "Chapter I. Loomings", and so does
    "Loomings". Matching whole words keeps "Chapter 1" from matching "Chapter 10".
    """
    heading_words, title_words = _comparable_words(heading), _comparable_words(title)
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
    for word in _WORD.findall(text.casefold()):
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
# entity references and declarations (which may hold quoted strings).
_SUBSET_ITEM = re.compile(
    r"""\s+|<!--.*?-->|<\?.*?\?>|%[^\s%;]+;|<!(?:[^>"']|"[^"]*"|'[^']*')*>""", re.DOTALL
)
_SUBSET_END = re.compile(r"\]\s*>")
_ENTITY = re.compile(r"""<!ENTITY\s+(%\s+)?([^\s%&;<>"']+)""")
_EXTERNAL_ENTITY = re.compile(r"""<!ENTITY\s+(?:%\s+)?[^\s%&;<>"']+\s+(?:SYSTEM|PUBLIC)\b""")
_TEXT_ENTITY = re.compile(r"""<!ENTITY\s+[^\s%&;<>"']+\s+(?:"([^"]*)"|'([^']*)')\s*>""")
# Text without markup or entity references, apart from character references and the five
# predefined entities, so its expansion can't nest or hide anything.
_PLAIN_ENTITY_TEXT = re.compile(r"(?:[^&<%]|&#[0-9]+;|&#x[0-9a-fA-F]+;|&(?:amp|lt|gt|quot|apos);)*")
# An entity reference, or a comment, processing instruction or CDATA section, where XML never
# expands one (and a comment is never read), so a reference there is left alone.
_ENTITY_REFERENCE_OR_UNEXPANDED = re.compile(
    r"""<!--.*?-->|<\?.*?\?>|<!\[CDATA\[.*?\]\]>|&([^\s#%&;<>"'=/]+);""", re.DOTALL
)
# The entities the HTML parser knows, by name: HTML's own list, which takes in the W3C's XHTML
# entity sets ("xhtml-lat1.ent", "xhtml-symbol.ent" and "xhtml-special.ent").
_HTML_ENTITIES = frozenset(entity.removesuffix(";") for entity in html5)
_SNIFF_BYTES = 4096


def xml_parser(*, encoding: str | None = None) -> etree.XMLParser:
    """A parser that's safe for untrusted XML: no entity expansion, DTDs or network access.

    ``encoding`` overrides the encoding the document declares.
    """
    return etree.XMLParser(
        encoding=encoding,
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        huge_tree=False,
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
    has so far. That would silently lose the rest of the file, so it raises instead.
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
        raise InvalidEbookError(f"{name} can't be read completely: {fatal.message}")
    return readable_tree(root)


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

    def expand(reference: re.Match[str]) -> str:
        nonlocal added
        entity_name = reference.group(1)
        if entity_name is None:
            return reference.group()  # a comment, processing instruction or CDATA section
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
            return reference.group()  # an HTML entity like &nbsp;, for the parsers
        added += len(value)
        if added > _MAX_ENTITY_TEXT:
            raise InvalidEbookError(
                f"{name} expands its XML entities into too much text to read safely"
            )
        return value

    body = _ENTITY_REFERENCE_OR_UNEXPANDED.sub(expand, text[end:])
    return text[:open_bracket].rstrip() + ">" + body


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
    while (item := _SUBSET_ITEM.match(text, position)) is not None:
        if not item.group().isspace():
            items.append(item.group())
        position = item.end()
    end = _SUBSET_END.match(text, position)
    if end is None:
        raise InvalidEbookError(f"{name} has a damaged DOCTYPE, so its XML entities can't be read")
    return open_bracket, items, end.end()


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


def child_elements(element: etree._Element, name: str) -> Iterator[etree._Element]:
    """Yield the direct children with this local name, in document order."""
    return (child for child in element if local_name(child) == name)
