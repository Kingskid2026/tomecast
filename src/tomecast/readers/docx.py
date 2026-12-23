"""Read Word (``.docx``) documents into a :class:`~tomecast.book.Book`.

A DOCX is a zip file, opened here with ``python-docx``. Paragraphs in the Title style and in
the document's top heading style (Heading 1, or the shallowest Heading style it uses) start
chapters. A deeper heading style starts chapters too when the outline shows it holds the
chapters, as when Heading 1 is used for the book's title, parts and front matter and Heading 2
for its chapters, rather than the sections of chapters, as in a report (see
:func:`~tomecast.readers._markup.chapter_level`). Text in tables is kept as paragraphs, in reading
order, and headers and footers are skipped, because they sit outside the document body.

The text is read from the document's XML directly rather than through ``python-docx``'s
paragraph objects, because those leave out text that is real book text: tracked insertions,
text boxes, paragraphs wrapped in alternate content, and text imported from another file
(``w:altChunk``, which converters write). Imported HTML and plain text are read; any other
kind (RTF, for one) is refused, never silently dropped. Deleted text, hidden text, ruby text
over a word, and a content control's placeholder ("Click or tap here to enter text.") are not
read, as Word doesn't show them. Symbols inserted from a symbol font are read as the character
they show. A superscript number is kept apart from the number or word before it, as in HTML
(:func:`~tomecast.readers._markup.raised_apart`), and so are the parts of a formula (Office Math,
see :func:`_formula`).

Footnotes and endnotes are read from their own parts. Each reference is wrapped as a footnote
marker, and the note's text follows the paragraph that refers to it, tagged as a footnote, so
cleanup's footnote switch decides whether it's read, and where. So, like the PDF reader, this
one records the book in :attr:`~tomecast.book.Book.raw` and fills ``chapters`` with
everything as found.

DOCX files are untrusted input: the zip is checked for sizes that suggest a zip bomb before
anything is decompressed, XML entities are never expanded, a part whose DOCTYPE could change
its text is refused, and a part whose XML isn't laid out as a DOCX's should be raises
:class:`InvalidEbookError` instead of crashing.
"""

from __future__ import annotations

import codecs
import io
import re
import zipfile
import zlib
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath

from docx import Document
from docx.document import Document as DocumentObject
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.exceptions import PackageNotFoundError
from docx.opc.part import Part, PartFactory, XmlPart
from lxml import etree

from tomecast.book import MARKER_END, MARKER_START, Block, Book, Cover, RawChapter, Role
from tomecast.chunking import normalize_whitespace
from tomecast.cleanup import CleanupOptions, clean
from tomecast.readers import _markup, _maths
from tomecast.readers._decoding import decode_text, readable_text
from tomecast.readers._markup import (
    DocumentWalker,
    MarkupBudget,
    chapter_level,
    doctype_subset,
    image_type,
    local_name,
    parse_document,
    parse_xml,
    raised_apart,
    xml_parser,
)
from tomecast.readers.errors import InvalidEbookError

# Zip-bomb guard: the most uncompressed data in one file of the DOCX, and in total.
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 512 * 1024 * 1024
# Limits on the markup in all the parts that hold text, besides MarkupBudget's on tags.
# python-docx parses every XML part as it opens the file and keeps them all, so they're for the
# whole file. Word writes a few hundred bytes of markup around each paragraph (IDs and revision
# marks in attributes, and the formatting of the paragraph and of each run), so a long book
# written in Word has far more markup than text: the Complete Works of Shakespeare, with Word's
# markup and three runs in each paragraph, has 44 MB in one part and 1.6 million tags. So a part
# may be as large as the zip-bomb guard allows (MAX_MEMBER_BYTES), and it's the attributes that
# are limited, since each takes about 240 bytes once parsed: 64 MB of short ones took 1.9 GB.
# The XML's end tags don't count toward MarkupBudget's limit on tags (MAX_TAGS), since they
# cost no memory and they're a third of Word's tags: with six runs in each paragraph, the
# Complete Works have 62 MB of markup and 2.3 million tags, of which 1.6 million aren't end tags.
MAX_MARKUP_BYTES = 64 * 1024 * 1024
MAX_ATTRIBUTES = 2_500_000  # counted by their "="

# What zipfile raises for a corrupt, password-protected or unsupported (compression) member.
_ZIP_READ_ERRORS = (zipfile.BadZipFile, EOFError, RuntimeError, NotImplementedError, zlib.error)
_CONTENT_TYPES = "[Content_Types].xml"
# Parts that hold markup or text: by the end of their names, or by their content type (XML or
# text). Pictures and other media are never text, whatever their type says (image/svg+xml).
_TEXT_PART_SUFFIXES = (".xml", ".rels", ".htm", ".html", ".xhtml", ".txt")
_MEDIA_TYPES = ("image/", "audio/", "video/", "font/")
_READ_CHUNK = 1024 * 1024
_PROLOG_CHUNK = 4096
# What may come before a DOCTYPE: whitespace, the XML declaration, comments and processing
# instructions, read as XML reads them in UTF-8.
_PROLOG_ITEM = re.compile(rb"[ \t\r\n]+|<\?.*?\?>|<!--.*?-->", re.DOTALL)
# libxml2's warning for a reference to an entity the DOCTYPE doesn't define.
_UNDECLARED_ENTITY = etree.ErrorTypes.WAR_UNDECLARED_ENTITY
# The encoding an XML declaration names. A DOCTYPE is read only in UTF-8 (or ASCII), which is
# what Word writes: in another encoding, a byte that looks like "<" or a quote may not be one.
_DECLARED_ENCODING = re.compile(
    rb"""\A(?:\xef\xbb\xbf)?<\?xml\s[^>]*?\bencoding\s*=\s*["']([^"']*)"""
)
_UTF8_NAMES = frozenset({b"utf-8", b"utf8", b"us-ascii", b"ascii"})
# A DOCTYPE's declaration of a general entity (not a parameter entity, whose name starts "%").
_GENERAL_ENTITY = re.compile(r"<!ENTITY\s+[^\s%]")
# The content types python-docx parses as XML when it opens the file: the document, its styles,
# numbering, settings, headers, footers and comments, and the core properties. It keeps every
# other part as bytes (pictures, imported files, custom XML, charts), and the reader parses
# only its notes itself. The relationships and [Content_Types].xml are parsed whatever their type.
_PARSED_TYPES = frozenset(
    content_type.lower()
    for content_type, part_class in PartFactory.part_type_for.items()
    if issubclass(part_class, XmlPart)
)

_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
_A = "http://schemas.openxmlformats.org/drawingml/2006/main"

# Containers whose paragraphs are read, in order. Anything else (section properties, bookmarks,
# deleted text) holds no body text. Alternate content and imported files are handled on their own.
_CONTAINERS = frozenset(
    {
        "tbl",
        "tr",
        "tc",
        "sdt",
        "sdtcontent",
        "ins",
        "customxml",
        "smarttag",
        "moveto",
        "txbxcontent",
    }
)
# Parts of a paragraph that aren't read: deleted text, ruby text (the small reading guide over
# a word), and text boxes, which are read as paragraphs of their own.
_SKIPPED_IN_PARAGRAPH = frozenset({"del", "movefrom", "rt", "txbxcontent"})
_SPACES = frozenset({"tab", "br", "cr", "ptab"})
# A formula (Office Math), read whole by _Reader._formula.
_FORMULAS = frozenset({"omath", "omathpara"})
# A superscript made by hand is lifted by at least 1/4 of its size (LibreOffice: about 2/5). Text
# converted from a PDF is often lifted by a point or less, to sit where it was, and isn't one.
_LEAST_LIFT = 4
_NOTE_REFERENCES = {"footnotereference": "footnote", "endnotereference": "endnote"}
_NOTE_LABELS = frozenset({"footnoteref", "endnoteref"})  # a note's own number, in the note
_NOTE_PARTS = {"footnote": RT.FOOTNOTES, "endnote": RT.ENDNOTES}
# The lines Word draws between the text and the notes: these "notes" are never text.
_NOTE_SEPARATORS = frozenset({"separator", "continuationseparator", "continuationnotice"})
_TRUE = frozenset({"1", "true", "on"})
_HEADING_STYLE = re.compile(r"heading ([1-9])")
_EMU_PER_INCH = 914_400
_MIN_COVER_EMU = _EMU_PER_INCH  # a cover is at least an inch on each side
_MIN_COVER_ASPECT = 0.8  # and no wider than it is tall (by more than a fifth)
_PROSE_CHARS = 80  # a paragraph this long is text of the book, so a picture after it isn't a cover

# The kinds of imported file (w:altChunk) that are read, by media type and by file extension.
_HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})
_HTML_SUFFIXES = frozenset({".htm", ".html", ".xhtml"})
_TEXT_TYPES = frozenset({"text/plain"})
_TEXT_SUFFIXES = frozenset({".txt"})
_BLANK_LINE = re.compile(r"\n[ \t]*\n")

# Word's Symbol font, by the codes its characters have in that font (Adobe's Symbol encoding).
# A w:sym from it is read as the matching character. Codes not listed (pieces of tall brackets
# and the like), and symbols from picture fonts such as Wingdings, are read as a space.
_SYMBOL_FONT: dict[int, str] = {
    **dict(zip(range(0x20, 0x40), " !∀#∃%&∋()∗+,−./0123456789:;<=>?", strict=True)),  # noqa: RUF001
    **dict(zip(range(0x40, 0x60), "≅ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_", strict=True)),
    **dict(zip(range(0x61, 0x7F), "αβχδεφγηιϕκλμνοπθρστυϖωξψζ{|}∼", strict=True)),  # noqa: RUF001
    **dict(zip(range(0xA0, 0xC0), "€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…⏐—↵", strict=True)),  # noqa: RUF001
    **dict(zip(range(0xC0, 0xE0), "ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓", strict=True)),  # noqa: RUF001
    **dict(zip(range(0xE0, 0xE6), "◊〈®©™∑", strict=True)),
    0xF1: "〉",
    0xF2: "∫",
}
_SYMBOL_FONT_AREA = 0xF000  # Word stores a symbol font's code c as U+F000 + c


def read_docx(path: Path) -> Book:
    """Read a DOCX file into a :class:`~tomecast.book.Book`.

    The cover is the first inline picture, if it is a PNG or JPEG of cover-like size and shape
    that comes before the book's text starts. Title and authors come from the document's core
    properties (File > Properties in Word); a document without them is titled by its file name.

    Raises:
        InvalidEbookError: if the file isn't a DOCX, holds a file too large to read safely, has
            XML that isn't laid out as a DOCX's should be, imports text in a format Tomecast
            can't read, or has no readable text.
        OSError: if the file itself can't be opened.
    """
    checked = _check_zip(path)
    try:
        document = Document(checked.source)
    except (PackageNotFoundError, KeyError, ValueError, etree.XMLSyntaxError) as error:
        raise InvalidEbookError(f"{path.name} isn't a DOCX file: {error}") from error
    except zipfile.BadZipFile as error:
        raise InvalidEbookError(f"{path.name} isn't a DOCX file: it's not a zip file") from error
    except (AttributeError, TypeError, etree.LxmlError) as error:
        raise _not_laid_out(path.name, error) from error
    reader = _Reader(document, path.name, checked)
    paragraphs = list(reader.paragraphs(reader.body))
    title, authors, language = _metadata(document, path)
    cover = _find_cover(reader.parts, paragraphs)
    raw = _raw_chapters(paragraphs)
    # The chapters as found: every paragraph and note, where it is in the document.
    found = Book(title, authors, language, chapters=(), cover=cover, raw=raw)
    as_found = clean(found, CleanupOptions.keep_everything()).book.chapters
    if not as_found:
        raise InvalidEbookError(f"{path.name} has no readable text")
    return Book(title, authors, language, as_found, cover, raw)


@dataclass(frozen=True, slots=True)
class _Checked:
    """What :func:`_check_zip` found: the file python-docx is to open, and the markup counted."""

    source: str | io.BytesIO  # the file's path, or a copy in memory without its damaged parts
    markup: MarkupBudget  # with every part that may hold text counted once
    counted: frozenset[str]  # those parts, by their names in the zip
    # Those of them whose DOCTYPE was checked: the ones python-docx parses as XML (see
    # _parsed_as_xml). The reader checks the notes it parses itself as it reads them.
    doctypes_checked: frozenset[str]


def _check_zip(path: Path) -> _Checked:
    """Check the zip before python-docx opens it, and return what to open.

    A zip whose files claim to expand to more than is safe is refused before anything is
    decompressed, and so is a part with more markup than is safe to parse. Then each part is
    read once, and the book is refused if:

    - its parts that hold text have more markup in all than is safe (see :class:`MarkupBudget`);
    - a part python-docx parses as XML (see :func:`_parsed_as_xml`) has a DOCTYPE that could
      change its text (see :func:`_refuse_doctype`). Word never writes one. Other parts aren't
      checked: python-docx keeps them as bytes, so their DOCTYPE changes nothing. Of those, the
      reader parses notes as XML itself, and checks them then (:meth:`_Reader._blob`), and
      imported HTML, whose DOCTYPE the markup reader reads itself;
    - a part that holds text is damaged (it fails its checksum, say), which is named.

    A damaged picture (or other part that isn't text) doesn't stop the text being read: the
    file opened is then a copy in memory with that part left empty, so it gives no cover.
    """
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as error:
        raise InvalidEbookError(f"{path.name} isn't a DOCX file: it's not a zip file") from error
    with archive:
        members = archive.infolist()
        for info in members:
            if info.file_size > MAX_MEMBER_BYTES:
                raise InvalidEbookError(
                    f"{info.filename} is too large to read safely (possible zip bomb)"
                )
        if sum(info.file_size for info in members) > MAX_TOTAL_BYTES:
            raise InvalidEbookError(f"{path.name} is too large to read safely (possible zip bomb)")
        markup = MarkupBudget(
            path.name,
            max_document_bytes=MAX_MEMBER_BYTES,
            max_bytes=MAX_MARKUP_BYTES,
            max_attributes=MAX_ATTRIBUTES,
        )
        types = _content_types(archive, markup)
        text = {info.filename for info in members if _holds_text(info.filename, types)}
        parsed = {name for name in text if _parsed_as_xml(name, types)}
        for info in members:
            if info.filename in text:
                markup.check_size(info.file_size)
        damaged: list[str] = []
        for info in members:
            try:
                if info.filename not in text:
                    _read_through(archive, info)
                    continue
                data = archive.read(info)
            except _ZIP_READ_ERRORS as error:
                if info.filename in text:
                    raise InvalidEbookError(_damaged(path.name, info.filename, error)) from error
                damaged.append(info.filename)
                continue
            markup.take(info.filename, data, end_tags=not _only_xml(info.filename, types))
            if info.filename in parsed:
                _refuse_doctype(path.name, info.filename, data)
    source = _without(path, damaged) if damaged else str(path)
    return _Checked(source, markup, frozenset(text), frozenset(parsed))


def _content_types(
    archive: zipfile.ZipFile, markup: MarkupBudget
) -> dict[str, frozenset[str]] | None:
    """The content types ``[Content_Types].xml`` gives each part, by its name in the zip, or
    None if it can't be read or parsed (python-docx then says what's wrong, if it can't either).

    A part gets the types of its overrides if it has any, else the defaults for the end of its
    name, as python-docx looks them up. Every one is kept, since a crafted file can give a part
    two, and python-docx uses the last where this might have used the first.
    """
    try:
        info = archive.getinfo(_CONTENT_TYPES)
    except KeyError:
        return {}
    markup.check_size(info.file_size)
    try:
        root = etree.fromstring(archive.read(info), xml_parser())
    except (*_ZIP_READ_ERRORS, etree.XMLSyntaxError):
        return None
    defaults: dict[str, set[str]] = {}
    overrides: dict[str, set[str]] = {}
    for element in root:
        kind = local_name(element)
        content_type = (element.get("ContentType") or "").split(";")[0].strip().lower()
        if kind == "default":
            key = (element.get("Extension") or "").lower()
            defaults.setdefault(key, set()).add(content_type)
        elif kind == "override":
            key = (element.get("PartName") or "").lstrip("/").lower()
            overrides.setdefault(key, set()).add(content_type)
    types: dict[str, frozenset[str]] = {}
    for info in archive.infolist():
        extension = PurePosixPath(info.filename).suffix.lstrip(".").lower()
        declared = overrides.get(info.filename.lower()) or defaults.get(extension, set())
        types[info.filename] = frozenset(declared)
    return types


def _holds_text(name: str, types: dict[str, frozenset[str]] | None) -> bool:
    """Whether a part may hold markup or text, as opposed to a picture or other media.

    In doubt, it may: a part is a picture only if every type it's given is a picture's (or
    sound's, video's or font's), or it has none and its name doesn't end as text does. With no
    content types to go by, every part may hold text, and the parts python-docx parses as XML
    whatever their type (the relationships and ``[Content_Types].xml``) always do.
    """
    if types is None or _always_parsed(name):
        return True
    declared = types.get(name, frozenset())
    if any(not kind.startswith(_MEDIA_TYPES) for kind in declared):
        return any(_is_text_type(kind) for kind in declared) or _has_text_suffix(name)
    return not declared and _has_text_suffix(name)


def _parsed_as_xml(name: str, types: dict[str, frozenset[str]] | None) -> bool:
    """Whether python-docx may parse a part as XML when it opens the file.

    It parses the relationships (``.rels``) and ``[Content_Types].xml`` whatever their type,
    and other parts by their type (see ``_PARSED_TYPES``): a part is parsed if any type it's
    given is one of those, since a crafted file can give a part two. The end of its name
    doesn't count, so an imported HTML file, custom XML or a chart isn't parsed. With no
    content types to go by, any part may be.
    """
    if types is None or _always_parsed(name):
        return True
    return not types.get(name, frozenset()).isdisjoint(_PARSED_TYPES)


def _always_parsed(name: str) -> bool:
    return name == _CONTENT_TYPES or name.lower().endswith(".rels")


def _only_xml(name: str, types: dict[str, frozenset[str]] | None) -> bool:
    """Whether a part is parsed as XML if it's parsed at all, so its end tags make nothing (see
    :meth:`MarkupBudget.take`): no type it's given, nor the end of its name, says it may be
    imported HTML or plain text (see :func:`_imported_kind`)."""
    if PurePosixPath(name).suffix.lower() in _HTML_SUFFIXES | _TEXT_SUFFIXES:
        return False
    declared = types.get(name, frozenset()) if types is not None else frozenset()
    return not declared & (_HTML_TYPES | _TEXT_TYPES)


def _is_text_type(content_type: str) -> bool:
    return not content_type.startswith(_MEDIA_TYPES) and (
        content_type.startswith("text/") or content_type.endswith("xml")
    )


def _has_text_suffix(name: str) -> bool:
    return name.lower().endswith(_TEXT_PART_SUFFIXES)


def _read_through(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> None:
    """Read a part to its end without keeping it, which checks its checksum."""
    with archive.open(info) as stream:
        while stream.read(_READ_CHUNK):
            pass


def _damaged(name: str, member: str, error: Exception) -> str:
    """Say why a part that holds text can't be read from the zip."""
    if isinstance(error, NotImplementedError):  # a RuntimeError too, so it's checked first
        return f"{name} can't be read: {member} is compressed in a way Tomecast can't read"
    if isinstance(error, RuntimeError):  # zipfile's "File ... is encrypted, password required"
        return f"{name} can't be read: {member} is locked with a password"
    if isinstance(error, zipfile.BadZipFile) and "CRC" in str(error):
        return f"{name} is damaged: {member} fails its checksum"
    return f"{name} is damaged: {member} can't be decompressed"


def _refuse_doctype(book: str, name: str, data: bytes) -> None:
    """Refuse a part whose DOCTYPE could change the text python-docx and this reader see in it.

    Word never writes a DOCTYPE. python-docx and this reader parse a part with its DOCTYPE in
    force, though they load no DTD and expand no entity, so its text can change without a word:
    an entity used in the text is kept as a reference, whose text is never read, and libxml2
    still applies the rest of the DOCTYPE. That can give an attribute a default value
    (``<!ATTLIST w:footnote w:type CDATA "separator">`` makes every note a separator line,
    which isn't read), declare a namespace for an element, or declare an element that holds
    only elements, so python-docx drops the space between two words in it as if it were layout.

    So a part with a DOCTYPE is read only if the DOCTYPE does nothing but define entities (see
    :func:`_only_defines_entities`) and none is used in a way that loses text (see
    :func:`_loses_entities`). A plain DOCTYPE, one that defines entities the part never uses, or
    one that names an outside DTD (which isn't loaded) changes nothing, and is read in full.
    Only a part with a DOCTYPE can do any of this, so the others are only read to their start.
    """
    if not _declares_doctype(data):
        return
    if not _only_defines_entities(data):
        raise InvalidEbookError(
            f"{book} has a DOCTYPE in {name} that could change its text, which Tomecast "
            "doesn't read"
        )
    if _loses_entities(data):
        raise InvalidEbookError(f"{book} uses XML entities in {name}, which Tomecast doesn't read")


def _only_defines_entities(data: bytes) -> bool:
    """Whether a part's DOCTYPE does nothing but define general entities: it has no internal
    subset, or one with nothing but their definitions, comments and processing instructions.

    Anything else in it could change how the XML is read: an attribute list, an element, a
    notation, or a parameter entity, which can stand for any of them (so a "%" anywhere in a
    definition refuses it too). Nothing is taken for harmless that isn't known to be. That
    includes a DOCTYPE this can't read to its end as XML does (see
    :func:`~tomecast.readers._markup.doctype_subset`), and one in a part that isn't UTF-8, where
    a byte that looks like "<" or a quote may not be one.
    """
    declared = _DECLARED_ENCODING.match(data)
    if declared is not None and declared.group(1).strip().lower() not in _UTF8_NAMES:
        return False
    items = doctype_subset(data.decode("utf-8", errors="replace").removeprefix("\ufeff"))
    return items is not None and all(
        (item.startswith("<!--") and item.endswith("-->"))
        or item.startswith("<?")
        or (_GENERAL_ENTITY.match(item) is not None and "%" not in item)
        for item in items
    )


def _loses_entities(data: bytes) -> bool:
    """Whether parsing an XML part without expanding entities, as python-docx and this reader
    do, would lose text: the part refers to an entity in its text (kept as a reference, whose
    text is never read), or to one its DOCTYPE doesn't define in an attribute (left out).

    For a part whose DOCTYPE only defines entities (see :func:`_only_defines_entities`): one it
    defines is expanded in an attribute, so it loses nothing there. A part that isn't XML is
    python-docx's to refuse.
    """
    parser = xml_parser()
    try:
        root = etree.fromstring(data, parser)
    except etree.XMLSyntaxError:
        return False
    if next(root.iter(etree.Entity), None) is not None:
        return True
    return any(error.type == _UNDECLARED_ENTITY for error in parser.error_log)


def _declares_doctype(data: bytes) -> bool:
    """Whether an XML part declares a DOCTYPE before its root element, as python-docx's parser
    reads it.

    In UTF-8, as Word writes, it's found by reading what comes before it as XML does. Otherwise
    libxml2 parses the start of the part, a little at a time, since the parser builds a tree of
    all it's given. Its push parser fails on some DOCTYPEs python-docx reads (one with "]>" in a
    processing instruction, say), so then the whole part is parsed, as python-docx parses it. A
    part that isn't XML is python-docx's to refuse.
    """
    position = len(codecs.BOM_UTF8) if data.startswith(codecs.BOM_UTF8) else 0
    while (item := _PROLOG_ITEM.match(data, position)) is not None:
        position = item.end()
    if data.startswith(b"<!DOCTYPE", position):
        return True
    parser = etree.XMLPullParser(
        events=("start",), resolve_entities=False, load_dtd=False, no_network=True
    )
    try:
        for start in range(0, len(data), _PROLOG_CHUNK):
            parser.feed(data[start : start + _PROLOG_CHUNK])
            for _, root in parser.read_events():
                return bool(root.getroottree().docinfo.doctype)
    except etree.XMLSyntaxError:
        pass
    try:
        root = etree.fromstring(data, xml_parser())
    except etree.XMLSyntaxError:
        return False
    return bool(root.getroottree().docinfo.doctype)


def _without(path: Path, damaged: Collection[str]) -> io.BytesIO:
    """A copy of the DOCX in memory with the damaged parts left empty. (Left out, they'd make
    python-docx refuse the file, if a relationship points to them; an empty picture is none.)

    An empty part is stored, since a damaged one may be compressed in a way zipfile can't read,
    and so can't write either (Deflate64, say). The others keep their compression.
    """
    copy = io.BytesIO()
    with zipfile.ZipFile(path) as original, zipfile.ZipFile(copy, "w") as rewritten:
        for info in original.infolist():
            replacement = zipfile.ZipInfo(info.filename, info.date_time)
            if info.filename in damaged:
                rewritten.writestr(replacement, b"", compress_type=zipfile.ZIP_STORED)
            else:
                rewritten.writestr(
                    replacement, original.read(info), compress_type=info.compress_type
                )
    copy.seek(0)
    return copy


@contextmanager
def _python_docx(name: str) -> Iterator[None]:
    """Turn what python-docx raises on a part whose XML isn't laid out as a DOCX's should be
    into :class:`InvalidEbookError`.

    python-docx assumes each part holds the XML its name promises, and a crafted or broken
    file breaks that in more ways than can be checked one by one. Only calls into python-docx
    go in here, so a mistake in this reader's own code still fails with a traceback.
    """
    try:
        yield
    except InvalidEbookError:
        raise
    except (AttributeError, TypeError, KeyError, ValueError, etree.LxmlError) as error:
        raise _not_laid_out(name, error) from error


def _not_laid_out(name: str, error: Exception) -> InvalidEbookError:
    return InvalidEbookError(
        f"{name} isn't a DOCX file Tomecast can read: its XML isn't laid out as a DOCX's "
        f"should be ({type(error).__name__}: {error})"
    )


def _metadata(document: DocumentObject, path: Path) -> tuple[str, tuple[str, ...], str | None]:
    """The title, authors and language from the core properties, or the file name as the title
    when the document has none (python-docx would make up "Word Document")."""
    with _python_docx(path.name):
        package_rels = document.part.package.rels.values()
        if not any(rel.reltype == RT.CORE_PROPERTIES for rel in package_rels):
            return path.stem, (), None
        properties = document.core_properties
        title, author, language = properties.title, properties.author, properties.language
    authors = tuple(
        name for name in (normalize_whitespace(a) for a in (author or "").split(";")) if name
    )
    return (
        normalize_whitespace(title or "") or path.stem,
        authors,
        normalize_whitespace(language or "") or None,
    )


# --- Paragraphs ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Paragraph:
    """One paragraph of the document, in reading order."""

    style: str  # its style's name, lowercased: "title", "heading 1", or "" for body text
    text: str  # whitespace-normalized, with footnote markers wrapped
    element: etree._Element | None = None  # the w:p, or None for text from an imported file
    notes: tuple[str, ...] = ()  # the paragraphs of the notes it refers to, in order


class _Reader:
    """Reads the paragraphs of one document, with the notes they refer to."""

    def __init__(self, document: DocumentObject, name: str, checked: _Checked) -> None:
        self._name = name
        self._markup = checked.markup
        # The parts counted before python-docx opened the book that nothing has parsed yet, and
        # the parts whose DOCTYPE was checked then.
        self._unparsed = set(checked.counted)
        self._doctypes_checked = checked.doctypes_checked
        with _python_docx(name):
            body = document.element.body
            # The document's other parts (imported files, pictures), by relationship ID.
            self.parts: dict[str, Part] = dict(document.part.related_parts)
        if body is None:
            raise InvalidEbookError(f"{name} isn't a DOCX file: its document has no body")
        self.body: etree._Element = body
        self._style_names = _style_names(document, name)
        self._raised_styles = _raised_styles(document, name)
        self._notes = {
            kind: _notes(document, kind, name, partial(self._blob, xml=True))
            for kind in _NOTE_PARTS
        }
        self._labels: dict[tuple[str, str], str] = {}  # (kind, note ID) -> its number
        self._numbered: Counter[str] = Counter()

    def paragraphs(self, container: etree._Element, label: str = "") -> Iterator[_Paragraph]:
        """Yield the paragraphs under a container in reading order, descending into tables,
        content controls, text boxes, alternate content and imported files. ``label`` is the
        number of the note being read, if it's a note."""
        for child in container:
            name = local_name(child)
            if name == "p":
                yield self._paragraph(child, label)
                for box in _text_boxes(child):
                    yield from self.paragraphs(box, label)
            elif name == "altchunk":
                yield from self._imported(child)
            elif name == "alternatecontent":
                branch = _alternate_branch(child)
                if branch is not None:
                    yield from self.paragraphs(branch, label)
            elif name == "sdt" and _is_placeholder(child):
                continue
            elif name in _CONTAINERS:
                yield from self.paragraphs(child, label)

    def _paragraph(self, element: etree._Element, label: str) -> _Paragraph:
        text, references = self._text(element, label)
        notes: list[str] = []
        for kind, note_id in references:
            # Each note is read once, at its first reference (which also stops a note that
            # refers to itself from being read forever).
            note = self._notes[kind].pop(note_id, None)
            if note is None:
                continue
            for paragraph in self.paragraphs(note, self._labels.get((kind, note_id), "")):
                if paragraph.text:
                    notes.append(paragraph.text)
                notes.extend(paragraph.notes)
        return _Paragraph(self._style(element), text, element, tuple(notes))

    def _text(self, paragraph: etree._Element, label: str) -> tuple[str, list[tuple[str, str]]]:
        """The paragraph's text, whitespace-normalized, and the notes it refers to as (kind, ID).

        Tabs and line breaks become spaces. Note references become wrapped markers.
        """
        references: list[tuple[str, str]] = []
        custom_mark = False  # the next text is a note's own mark ("*") instead of a number

        def read(elements: Iterable[etree._Element]) -> str:
            nonlocal custom_mark
            parts: list[str] = []
            raised: list[str] = []  # the superscript being read, which may be in several runs
            in_raised_run = False

            def add(text: str, *, is_raised: bool = False) -> None:
                if is_raised:
                    raised.append(text)
                elif text:
                    if raised:
                        parts.append(raised_apart(parts, "".join(raised)))
                        raised.clear()
                    parts.append(text)

            for element in elements:
                name = local_name(element)
                if name == "r":
                    in_raised_run = self._is_raised(element)
                elif name == "t":
                    # Without the characters that are never read, which include the note
                    # markers' brackets (see readable_text), before this reader adds its own.
                    text = readable_text(element.text or "")
                    if custom_mark and text:
                        custom_mark = False
                        add(f"{MARKER_START}{text}{MARKER_END}")
                    else:
                        add(text, is_raised=in_raised_run)
                elif name in _SPACES:
                    add(" ", is_raised=in_raised_run)
                elif name == "nobreakhyphen":
                    add("-", is_raised=in_raised_run)
                elif name == "sym":
                    add(_symbol(element), is_raised=in_raised_run)
                elif name in _FORMULAS:
                    add(_formula(element, read))
                elif name in _NOTE_REFERENCES:
                    kind = _NOTE_REFERENCES[name]
                    note_id = element.get(f"{{{_W}}}id") or ""
                    references.append((kind, note_id))
                    if _flag(element, "customMarkFollows"):
                        custom_mark = True
                    else:
                        add(f"{MARKER_START}{self._label(kind, note_id)}{MARKER_END}")
                elif name in _NOTE_LABELS and label:
                    add(f"{MARKER_START}{label}{MARKER_END}")
            if raised:
                parts.append(raised_apart(parts, "".join(raised)))
            return "".join(parts)

        text = read(_text_elements(paragraph))
        return normalize_whitespace(_maths.settled(text)), references

    def _is_raised(self, run: etree._Element) -> bool:
        """Whether a run is superscript: by its own formatting, or else by its style. Some
        converters (LibreOffice, from a web page) lift the text and make it smaller instead."""
        properties = _child(run, "rpr")
        if properties is None:
            return False
        own = _vertical_alignment(properties)
        if own is not None:
            return own == "superscript"
        lift, size = _half_points(properties, "position"), _half_points(properties, "sz")
        if size > 0 and lift * _LEAST_LIFT >= size:
            return True
        style = _child(properties, "rstyle")
        return style is not None and (style.get(f"{{{_W}}}val") or "") in self._raised_styles

    def _label(self, kind: str, note_id: str) -> str:
        """A note's number, as Word shows it: footnotes 1, 2, 3 and endnotes i, ii, iii."""
        key = (kind, note_id)
        if key not in self._labels:
            self._numbered[kind] += 1
            number = self._numbered[kind]
            self._labels[key] = str(number) if kind == "footnote" else _roman(number)
        return self._labels[key]

    def _style(self, paragraph: etree._Element) -> str:
        properties = _child(paragraph, "ppr")
        style = _child(properties, "pstyle") if properties is not None else None
        if style is None:
            return ""
        return self._style_names.get(style.get(f"{{{_W}}}val") or "", "")

    def _blob(self, part: Part, *, xml: bool) -> bytes:
        """The bytes of a part this reader parses itself (notes, imported files), counted
        toward the book's limits on markup (see :class:`MarkupBudget`). ``xml`` says it's
        parsed as XML (notes), not as HTML or plain text (imported files).

        Every part that may hold text was counted once before python-docx opened the book. That
        counts this parse too, if it's the part's first and python-docx didn't parse it as
        well. Any other parse is counted again: a part python-docx parsed (an imported file
        that's the document itself, say), one used twice (an imported file a thousand
        ``w:altChunk`` point to would otherwise be read a thousand times for the count of one),
        or one that wasn't counted (notes in a part whose type says it's a picture). A part
        parsed as XML whose DOCTYPE wasn't checked (it wasn't counted, or python-docx doesn't
        parse its type, as with notes) is checked here (see :func:`_refuse_doctype`). The
        markup reader reads imported HTML's DOCTYPE itself.
        """
        name = str(part.partname).lstrip("/")
        with _python_docx(self._name):
            blob = part.blob
        if name in self._unparsed and not isinstance(part, XmlPart):
            self._unparsed.discard(name)
        else:
            self._markup.take(name, blob, end_tags=not xml)
        if xml and name not in self._doctypes_checked:
            _refuse_doctype(self._name, name, blob)
        return blob

    def _imported(self, chunk: etree._Element) -> Iterator[_Paragraph]:
        """The paragraphs of a file imported whole into the document (``w:altChunk``)."""
        part = self.parts.get(chunk.get(f"{{{_R}}}id") or "")
        if part is None:
            raise InvalidEbookError(
                f"{self._name} isn't a DOCX file Tomecast can read: it imports a file that "
                "isn't in it"
            )
        kind = _imported_kind(part)
        source = f"{self._name} ({part.partname})"
        if kind == "html":
            root = parse_document(self._blob(part, xml=False), source)
            for block in DocumentWalker({}).walk(root):
                if isinstance(block, _markup.Block):
                    level = block.heading_level
                    yield _Paragraph(f"heading {level}" if level else "", block.text)
        elif kind == "text":
            for text in _plain_text_paragraphs(
                readable_text(decode_text(self._blob(part, xml=False)))
            ):
                yield _Paragraph("", text)
        else:
            raise InvalidEbookError(
                f"{self._name} has text imported from another file ({part.content_type}) "
                "that Tomecast can't read. Open it in Word and save it as a new DOCX, which "
                "makes the imported text part of the document."
            )


def _text_elements(element: etree._Element) -> Iterator[etree._Element]:
    """Yield the elements of a paragraph in document order, leaving out what Word doesn't
    show: deleted text, hidden runs, ruby text, content-control placeholders, and the copy of
    alternate content that isn't used. A formula is yielded whole, without what's in it."""
    for child in element:
        name = local_name(child)
        if not name or name in _SKIPPED_IN_PARAGRAPH:
            continue
        if name == "alternatecontent":
            branch = _alternate_branch(child)
            if branch is not None:
                yield from _text_elements(branch)
            continue
        if (name == "r" and _is_hidden(child)) or (name == "sdt" and _is_placeholder(child)):
            continue
        yield child
        if name not in _FORMULAS:  # read whole, by _formula
            yield from _text_elements(child)


def _text_boxes(element: etree._Element) -> Iterator[etree._Element]:
    """Yield the outermost text boxes in a paragraph that Word shows: not deleted or hidden, and
    only one copy of each (Word stores an old-style copy next to the modern version)."""
    for child in element:
        name = local_name(child)
        if name == "txbxcontent":
            yield child
        elif name == "alternatecontent":
            branch = _alternate_branch(child)
            if branch is not None:
                yield from _text_boxes(branch)
        elif name and name not in {"del", "movefrom"} and not (name == "r" and _is_hidden(child)):
            yield from _text_boxes(child)


def _alternate_branch(element: etree._Element) -> etree._Element | None:
    """The branch of ``mc:AlternateContent`` to read: the first Choice, else the Fallback."""
    choice = _child(element, "choice")
    return choice if choice is not None else _child(element, "fallback")


def _is_hidden(run: etree._Element) -> bool:
    """Whether a run is hidden text (Font > Hidden in Word)."""
    properties = _child(run, "rpr")
    return properties is not None and _toggle(_child(properties, "vanish"))


def _is_placeholder(sdt: etree._Element) -> bool:
    """Whether a content control shows its placeholder ("Click or tap here to enter text.")."""
    properties = _child(sdt, "sdtpr")
    return properties is not None and _toggle(_child(properties, "showingplchdr"))


def _toggle(element: etree._Element | None) -> bool:
    """Whether an on/off property like ``w:vanish`` is on: present, and not ``w:val="0"``."""
    return element is not None and (element.get(f"{{{_W}}}val") or "true").lower() in _TRUE


def _flag(element: etree._Element, attribute: str) -> bool:
    """Whether an on/off attribute is set to on (it's off when it's missing)."""
    return (element.get(f"{{{_W}}}{attribute}") or "").lower() in _TRUE


def _child(element: etree._Element, name: str) -> etree._Element | None:
    return next((child for child in element if local_name(child) == name), None)


def _symbol(sym: etree._Element) -> str:
    """The character a ``w:sym`` shows, or a space if it isn't one that can be read."""
    try:
        code = int(sym.get(f"{{{_W}}}char") or "", 16)
    except ValueError:
        return " "
    font = (sym.get(f"{{{_W}}}font") or "").strip().lower()
    if _SYMBOL_FONT_AREA <= code <= _SYMBOL_FONT_AREA + 0xFF or (font == "symbol" and code < 0x100):
        return _SYMBOL_FONT.get(code & 0xFF, " ") if font == "symbol" else " "
    character = chr(code) if code <= 0x10FFFF else ""
    return character if character.isprintable() else " "  # not controls or private use


# --- Formulas ------------------------------------------------------------------------------

# The parts each of Word's structures in a formula has, in the order they're written.
_FORMULA_PARTS = {
    "f": ("num", "den"),
    "ssup": ("e", "sup"),
    "ssub": ("e", "sub"),
    "ssubsup": ("e", "sub", "sup"),
    "spre": ("sub", "sup", "e"),
    "rad": ("deg", "e"),
    "nary": ("sub", "sup", "e"),
    "limlow": ("e", "lim"),
    "limupp": ("e", "lim"),
    "func": ("fname", "e"),
}
_LONG_WORD = re.compile(r"[^\W\d_]{2}")
# The brackets and bars a delimiter may draw that eSpeak passes over.
_DELIMITERS = frozenset("()[]{}|")


def _formula(element: etree._Element, read: Callable[[Iterable[etree._Element]], str]) -> str:
    """The text of a formula, or of a part of one, its parts kept apart (see
    :mod:`tomecast.readers._maths`). ``read`` gives the text of a run.

    A structure is written as it's set if it has just the parts it should. Otherwise its parts
    are kept apart, in order, so nothing in it is lost.
    """
    names: list[str] = []
    texts: list[str] = []
    for child in _shown_in_formula(element):
        name = local_name(child)
        if name in _FORMULAS or name not in {"r", "t"}:
            text = _formula(child, read)
        elif name == "r":
            text = read([child, *_text_elements(child)])
            if not _LONG_WORD.search(text) and not _is_normal_text(child):
                text = text.replace("-", _maths.MINUS)  # as Word draws it
        else:
            text = read([child])
        names.append(name)
        texts.append(text)
    kind = local_name(element)
    if kind == "omathpara":  # each formula is on a line of its own
        return f" {_maths.apart(texts)} "
    if kind in {"m", "mr", "eqarr"}:  # a matrix's cells, or lines of equations
        return _maths.apart(texts)
    if kind == "d":
        opening, separator, closing = (
            _formula_character(element, name, default)
            for name, default in (("begchr", "("), ("sepchr", "|"), ("endchr", ")"))
        )
        return _maths.fenced(opening, texts, separator, closing)
    if kind not in _FORMULA_PARTS:
        return "".join(texts)
    if tuple(names) != _FORMULA_PARTS[kind]:
        return _maths.apart(texts)
    match kind, texts:
        case "f", [top, bottom] if _formula_property(element, "type") != "noBar":
            return _maths.fraction(top, bottom)
        case "ssup", [base, raised]:
            return _maths.power(base, raised)
        case "ssub", [base, lowered]:
            return _maths.index(base, lowered)
        case "ssubsup", [base, lowered, raised]:
            return _maths.index_and_power(base, lowered, raised)
        case "rad", [degree, radicand]:
            return _maths.root(degree, radicand)
        case "nary", _:
            sign = _formula_property(element, "chr")
            return _maths.apart(("∫" if sign is None else readable_text(sign), *texts))
        case "func", [name, argument]:
            return f"{_maths.word(name)}{argument}"
        case _:
            return _maths.apart(texts)


def _shown_in_formula(element: etree._Element) -> Iterator[etree._Element]:
    """The children of an element in a formula that hold its text: not deleted or hidden text,
    nor a structure's properties."""
    for child in element:
        name = local_name(child)
        if not name or name in _SKIPPED_IN_PARAGRAPH or name.endswith("pr"):
            continue
        if (name == "r" and _is_hidden(child)) or (name == "sdt" and _is_placeholder(child)):
            continue
        if name == "alternatecontent":
            branch = _alternate_branch(child)
            if branch is not None:
                yield from _shown_in_formula(branch)
            continue
        yield child


def _formula_property(element: etree._Element, name: str) -> str | None:
    """The value of one of a structure's properties (``m:chr`` in its ``m:naryPr``), or None if
    it isn't set."""
    properties = _child(element, f"{local_name(element)}pr")
    setting = _child(properties, name) if properties is not None else None
    return setting.get(f"{{{_M}}}val", "") if setting is not None else None


def _formula_character(element: etree._Element, name: str, default: str) -> str:
    """A bracket or separator a delimiter draws, or "" if it's one eSpeak would read out."""
    character = _formula_property(element, name)
    character = default if character is None else readable_text(character).strip()
    return character if character in _DELIMITERS or character in {",", ";"} else ""


def _is_normal_text(run: etree._Element) -> bool:
    """Whether a run in a formula is words, not maths (Normal Text in Word)."""
    properties = _child(run, "rpr")
    return properties is not None and _child(properties, "nor") is not None


def _roman(number: int) -> str:
    """A number in lowercase roman numerals: 4 is "iv"."""
    result = ""
    for value, letters in (
        (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"),
        (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
    ):  # fmt: skip
        count, number = divmod(number, value)
        result += letters * count
    return result


def _style_names(document: DocumentObject, name: str) -> dict[str, str]:
    """Each style's ID and its name, lowercased: "Heading1" is "heading 1"."""
    with _python_docx(name):
        styles = document.styles.element
    if local_name(styles) != "styles":
        raise InvalidEbookError(f"{name} isn't a DOCX file: its styles part isn't a style list")
    names: dict[str, str] = {}
    for style in styles:
        style_id = style.get(f"{{{_W}}}styleId") if local_name(style) == "style" else None
        style_name = _child(style, "name") if style_id else None
        if style_id and style_name is not None:
            names[style_id] = normalize_whitespace(style_name.get(f"{{{_W}}}val") or "").lower()
    return names


def _vertical_alignment(properties: etree._Element) -> str | None:
    """How a run's properties set it, if they say: "superscript", "subscript" or "baseline"."""
    alignment = _child(properties, "vertalign")
    return (alignment.get(f"{{{_W}}}val") or "").lower() if alignment is not None else None


def _half_points(properties: etree._Element, name: str) -> int:
    """A measure in a run's properties, in half-points, or 0 if it isn't set."""
    measure = _child(properties, name)
    try:
        return int(measure.get(f"{{{_W}}}val") or "0") if measure is not None else 0
    except ValueError:
        return 0


def _raised_styles(document: DocumentObject, name: str) -> frozenset[str]:
    """The IDs of the styles that are superscript, by themselves or by the style they're based
    on."""
    with _python_docx(name):
        styles = document.styles.element
    alignments: dict[str, str | None] = {}
    parents: dict[str, str] = {}
    for style in styles:
        style_id = style.get(f"{{{_W}}}styleId") if local_name(style) == "style" else None
        if not style_id:
            continue
        properties, parent = _child(style, "rpr"), _child(style, "basedon")
        alignments[style_id] = _vertical_alignment(properties) if properties is not None else None
        parents[style_id] = (parent.get(f"{{{_W}}}val") or "") if parent is not None else ""
    for style_id in alignments:
        chain: dict[str, None] = {}  # the styles that don't say, up to one that does
        current = style_id
        while alignments.get(current, "") is None and current not in chain:
            chain[current] = None
            current = parents[current]
        for based in chain:
            alignments[based] = alignments.get(current) or ""
    return frozenset(key for key, alignment in alignments.items() if alignment == "superscript")


def _notes(
    document: DocumentObject, kind: str, name: str, read: Callable[[Part], bytes]
) -> dict[str, etree._Element]:
    """The document's footnotes or endnotes (``kind``), by ID, without Word's separator lines.
    ``read`` gives the bytes of their part (:meth:`_Reader._blob`)."""
    with _python_docx(name):
        try:
            part = document.part.part_related_by(_NOTE_PARTS[kind])
        except KeyError:
            return {}
    root = parse_xml(read(part), f"{name} ({part.partname})")
    notes: dict[str, etree._Element] = {}
    for note in root:
        if local_name(note) != kind:
            continue
        if (note.get(f"{{{_W}}}type") or "").lower() in _NOTE_SEPARATORS:
            continue
        notes.setdefault(note.get(f"{{{_W}}}id") or "", note)
    return notes


def _imported_kind(part: Part) -> str:
    """What an imported file is: "html", "text", or "" for a kind that isn't read."""
    media_type = part.content_type.split(";")[0].strip().lower()
    suffix = PurePosixPath(str(part.partname)).suffix.lower()
    if media_type in _HTML_TYPES or suffix in _HTML_SUFFIXES:
        return "html"
    if media_type in _TEXT_TYPES or suffix in _TEXT_SUFFIXES:
        return "text"
    return ""


def _plain_text_paragraphs(text: str) -> list[str]:
    """Imported plain text's paragraphs: blank lines separate them (and lines wrapped inside
    one are joined), or, in text without blank lines, each line is a paragraph, as Word reads
    it."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    pieces = _BLANK_LINE.split(text) if _BLANK_LINE.search(text) else text.split("\n")
    return [paragraph for paragraph in map(normalize_whitespace, pieces) if paragraph]


# --- Chapters ------------------------------------------------------------------------------


def _level(style: str) -> int | None:
    """The heading level of a paragraph style: 0 for Title, 1 for Heading 1, None for others."""
    if style == "title":
        return 0
    match = _HEADING_STYLE.fullmatch(style)
    return int(match.group(1)) if match else None


def _deepest_chapter_level(paragraphs: Sequence[_Paragraph]) -> int:
    """The deepest heading level that starts chapters (0: only Title paragraphs do)."""
    outline = [
        (_level(paragraph.style), paragraph.text) for paragraph in paragraphs if paragraph.text
    ]
    headings = [level for level, _ in outline if level]
    return chapter_level(outline, min(headings)) if headings else 0


def _raw_chapters(paragraphs: Sequence[_Paragraph]) -> tuple[RawChapter, ...]:
    """Cut the paragraphs into chapters at the chapter headings. Each paragraph's notes follow
    it, tagged as footnotes."""
    deepest = _deepest_chapter_level(paragraphs)
    chapters: list[RawChapter] = []
    title = ""
    blocks: list[Block] = []
    for paragraph in paragraphs:
        level = _level(paragraph.style)
        if paragraph.text and level is not None and level <= deepest:
            if title or blocks:
                chapters.append(RawChapter(title, tuple(blocks)))
            title, blocks = paragraph.text, []
        elif paragraph.text:
            blocks.append(Block((paragraph.text,)))
        blocks.extend(Block((note,), Role.FOOTNOTE) for note in paragraph.notes)
    if title or blocks:
        chapters.append(RawChapter(title, tuple(blocks)))
    return tuple(chapters)


# --- The cover -----------------------------------------------------------------------------


def _find_cover(parts: dict[str, Part], paragraphs: Sequence[_Paragraph]) -> Cover | None:
    """The first inline picture, if it looks like a cover and comes before the book's text."""
    for paragraph in paragraphs:
        if paragraph.element is not None:
            picture = _first_inline_picture(paragraph.element)
            if picture is not None:
                return _cover_from(parts, picture)
        if len(paragraph.text) >= _PROSE_CHARS and not paragraph.style.startswith(
            ("heading", "title")
        ):
            return None
    return None


def _first_inline_picture(paragraph: etree._Element) -> etree._Element | None:
    for element in _text_elements(paragraph):
        if local_name(element) == "inline":
            return element
    return None


def _cover_from(parts: dict[str, Part], inline: etree._Element) -> Cover | None:
    extent = inline.find(f"{{{_WP}}}extent")
    blip = inline.find(f".//{{{_A}}}blip")
    if extent is None or blip is None:
        return None
    try:
        width, height = int(extent.get("cx", "0")), int(extent.get("cy", "0"))
    except ValueError:
        return None
    if min(width, height) < _MIN_COVER_EMU or height < width * _MIN_COVER_ASPECT:
        return None
    related = parts.get(blip.get(f"{{{_R}}}embed") or "")
    if related is None:
        return None
    media_type = image_type(related.blob)
    return Cover(related.blob, media_type) if media_type else None
