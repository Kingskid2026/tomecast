"""Read EPUB 2 and EPUB 3 ebooks into a :class:`~tomecast.book.Book`.

An EPUB is a zip file. ``META-INF/container.xml`` points to the package document (the OPF),
which holds the book's metadata, its manifest (every file in the book) and its spine (the
reading order). Chapter titles come from the table of contents: the EPUB 3 navigation
document, or the older EPUB 2 NCX file.

Like every reader, this one must never silently drop real book text (see "Core guarantee:
every sentence gets spoken" in docs/architecture.md). Every block of text in the reading
order becomes a paragraph, and only markup known not to be book text is skipped: the
document head, scripts, styles, page-break markers, Project Gutenberg boilerplate, text that
is never shown, and sections the book tags as a copyright page, colophon, contents, index or
the like (see :mod:`tomecast.readers._markup`). Note references and note text are tagged, so
cleanup decides whether they're read: the result keeps the blocks in ``Book.raw``, and
``Book.chapters`` holds every block as found. A book that can't be read completely raises
:class:`InvalidEbookError` instead of coming back partial.

EPUBs are untrusted input. The zip is read in memory with size limits (a zip-bomb guard), the
markup with limits on its size and tags (see :class:`~tomecast.readers._markup.MarkupBudget`),
and XML is parsed without expanding entities, loading DTDs or touching the network. A damaged
file that holds no book text (the cover, the table of contents) doesn't stop the book.
"""

from __future__ import annotations

import posixpath
import re
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from lxml import etree

from tomecast.book import MARKER_END, MARKER_START, Book, Cover, RawChapter
from tomecast.chunking import normalize_whitespace
from tomecast.readers._markup import _BLOCK_TAGS as BLOCK_TAGS
from tomecast.readers._markup import (
    Block,
    ChapterStart,
    DocumentWalker,
    Event,
    MarkupBudget,
    SkippedSection,
    TooMuchTextError,
    anchor_names,
    assemble_raw_chapters,
    chapters_as_found,
    descendants,
    element_text,
    epub_types,
    first,
    image_type,
    local_name,
    looks_like_markup,
    mathml_text,
    parse_document,
    parse_xml,
    picture_caption,
    raised_apart,
    tokens,
)
from tomecast.readers._markup import _is_noteref as is_noteref
from tomecast.readers._maths import settled
from tomecast.readers.errors import InvalidEbookError

__all__ = ["InvalidEbookError", "read_epub"]

# Zip-bomb guard: the most uncompressed data read from one file in the EPUB, and in total.
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 512 * 1024 * 1024

_CONTAINER_PATH = "META-INF/container.xml"
_ENCRYPTION_PATH = "META-INF/encryption.xml"
_PACKAGE_MEDIA_TYPE = "application/oebps-package+xml"
_NCX_MEDIA_TYPE = "application/x-dtbncx+xml"

# Media types (without parameters like "; charset=utf-8") of documents read as (X)HTML. Other
# spine items are read too if they look like markup, except images, which have no text.
_TEXT_MEDIA_TYPES = frozenset(
    {
        "application/xhtml+xml",
        "application/xhtml",
        "text/xhtml",
        "text/html",
        "application/xml",
        "text/xml",
        "application/x-dtbook+xml",
        "text/x-oeb1-document",
    }
)

# What zipfile raises for a corrupt, password-protected or unsupported (compression) member.
_ZIP_READ_ERRORS = (zipfile.BadZipFile, EOFError, RuntimeError, NotImplementedError, zlib.error)

# Font obfuscation is the only use of encryption.xml that doesn't hide the text (it isn't DRM).
_FONT_OBFUSCATION = frozenset(
    {"http://www.idpf.org/2008/embedding", "http://ns.adobe.com/pdf/enc#RC"}
)

# A table of contents misses most of the book when one of its chapters would run over at
# least this many files and hold more than half the book's words.
_SPARSE_TOC_FILES = 3

# A note reference as the walker marks it, with its label in group 1.
_MARKED_LABEL = re.compile(f"{MARKER_START}([^{MARKER_END}]*){MARKER_END}")


def read_epub(path: Path) -> Book:
    """Read an EPUB 2 or EPUB 3 file into a :class:`~tomecast.book.Book`.

    Chapters follow the book's reading order (its spine) and take their titles from its table
    of contents. When there's no table of contents, or none of it points into the reading
    order, each file in the reading order becomes a chapter titled by its first heading. So
    does each file a table of contents leaves out, when it leaves out most of the book.

    Raises:
        InvalidEbookError: if the file isn't a zip, has no ``META-INF/container.xml`` or no
            package document, is DRM-protected, holds a file too large to read safely,
            references a reading-order file that's missing, or has no readable text.
        OSError: if the file itself can't be opened.
    """
    try:
        zip_file = zipfile.ZipFile(path)
    except zipfile.BadZipFile as error:
        raise InvalidEbookError(f"{path.name} isn't an EPUB: it's not a zip file") from error

    with zip_file:
        archive = _Archive(zip_file)
        package_path = _find_package_path(archive)
        package = parse_xml(archive.read(package_path), package_path)
        manifest = _read_manifest(package, package_path, archive)
        spine = _read_spine(package, manifest)
        _reject_drm(archive, spine)
        raw = _read_chapters(archive, spine, _read_toc(package, manifest, archive))
        chapters = chapters_as_found(raw)
        if not chapters:
            raise InvalidEbookError(f"{path.name} has no readable text")
        title, authors, language = _read_metadata(package)
        return Book(
            title=title or path.stem,
            authors=authors,
            warnings=tuple(archive.warnings),
            language=language,
            chapters=chapters,
            cover=_read_cover(package, manifest, archive),
            raw=raw,
        )


# --- The zip file --------------------------------------------------------------------------


class _Archive:
    """The files inside an EPUB, read into memory (never extracted) with zip-bomb limits.

    It also collects the book's warnings: sentences about what couldn't be read.
    """

    def __init__(self, zip_file: zipfile.ZipFile) -> None:
        self._zip = zip_file
        self._members = {info.filename: info for info in zip_file.infolist() if not info.is_dir()}
        # Some books get the case of their file names wrong, so names are also matched
        # case-insensitively when there's no exact match.
        self._folded_names: dict[str, str] = {}
        for name in self._members:
            self._folded_names.setdefault(name.casefold(), name)
        self._bytes_read = 0
        self._markup = MarkupBudget(Path(zip_file.filename or "").name or "The EPUB")
        self.warnings: list[str] = []

    def find(self, name: str) -> str | None:
        """Return the name of the file matching ``name``, or None if there's no such file."""
        if name in self._members:
            return name
        return self._folded_names.get(name.casefold())

    def canonical(self, name: str) -> str:
        """Return the stored spelling of ``name``, or ``name`` itself if there's no such file."""
        return self.find(name) or name

    def read(self, name: str, *, markup: bool = True) -> bytes:
        """Read one file into memory, refusing files too large to read safely.

        Markup is also held to the book's limits on markup. The limit on the book's markup in
        all is checked against the size the zip declares, before anything is decompressed. The
        others, the limit on one file among them, are checked once it is, since pictures
        carried inside the markup (base64 data: URIs) don't count toward that one (see
        :meth:`~tomecast.readers._markup.MarkupBudget.take`). A picture (``markup=False``)
        isn't held to them.

        Messages about the EPUB's insides follow "couldn't read book.epub:", as the window and
        the command line show them (see :func:`~tomecast.readers.errors.naming_the_book`).
        """
        member = self.find(name)
        if member is None:
            raise InvalidEbookError(f"it's damaged: {name} is missing")
        info = self._members[member]
        if info.file_size > MAX_MEMBER_BYTES or self._bytes_read + info.file_size > MAX_TOTAL_BYTES:
            raise InvalidEbookError(f"{member} is too large to read safely (possible zip bomb)")
        if markup:
            self._markup.check_size(info.file_size)
        try:
            with self._zip.open(info) as stream:
                # zipfile stops at the declared size; the limit here is a second safety net.
                data = stream.read(MAX_MEMBER_BYTES + 1)
        except _ZIP_READ_ERRORS as error:
            raise InvalidEbookError(_unreadable(member, error)) from error
        self._bytes_read += len(data)
        if len(data) > MAX_MEMBER_BYTES or self._bytes_read > MAX_TOTAL_BYTES:
            raise InvalidEbookError(f"{member} is too large to read safely (possible zip bomb)")
        if markup:
            self._markup.take(member, data)
        return data


def _unreadable(member: str, error: Exception) -> str:
    """Say why a file can't be read from the zip."""
    if isinstance(error, NotImplementedError):  # a RuntimeError too, so it's checked first
        return f"{member} is compressed in a way Tomecast can't read"
    if isinstance(error, RuntimeError):  # zipfile's "File ... is encrypted, password required"
        return f"{member} is locked with a password"
    if isinstance(error, zipfile.BadZipFile) and "CRC" in str(error):
        return f"it's damaged: {member} fails its checksum"
    return f"it's damaged: {member} can't be decompressed"


# --- The package document: metadata, manifest, spine, cover --------------------------------


@dataclass(frozen=True, slots=True)
class _Item:
    """One file listed in the package manifest."""

    path: str  # the file's name inside the zip
    media_type: str  # lowercase, without parameters like "; charset=utf-8"
    properties: frozenset[str]
    fallback: str  # the ID of an item to use instead when this one can't be read, or ""


def _find_package_path(archive: _Archive) -> str:
    """Find the package document (the OPF) through ``META-INF/container.xml``."""
    container_name = archive.find(_CONTAINER_PATH)
    if container_name is None:
        raise InvalidEbookError(f"it's damaged: it has no {_CONTAINER_PATH}")
    container = parse_xml(archive.read(container_name), container_name)
    rootfiles = [
        element for element in descendants(container, "rootfile") if element.get("full-path")
    ]
    if not rootfiles:
        raise InvalidEbookError(
            f"it's damaged: its {_CONTAINER_PATH} doesn't name a package document"
        )
    # A container may list several renditions; the first package document is the default.
    rootfile = next(
        (element for element in rootfiles if element.get("media-type") == _PACKAGE_MEDIA_TYPE),
        rootfiles[0],
    )
    path, _ = _resolve_href("", rootfile.get("full-path", ""))
    package_path = archive.find(path)
    if package_path is None:
        raise InvalidEbookError(f"it's damaged: its package document {path} is missing")
    return package_path


def _read_manifest(
    package: etree._Element, package_path: str, archive: _Archive
) -> dict[str, _Item]:
    """Map manifest item IDs to the files they name."""
    manifest_element = first(package, "manifest")
    if manifest_element is None:
        raise InvalidEbookError("it's damaged: its package document has no manifest")
    manifest: dict[str, _Item] = {}
    for element in descendants(manifest_element, "item"):
        item_id, href = element.get("id"), element.get("href")
        if not item_id or not href or item_id in manifest:
            continue
        path, _ = _resolve_href(package_path, href)
        manifest[item_id] = _Item(
            path=archive.canonical(path),
            media_type=(element.get("media-type") or "").partition(";")[0].strip().lower(),
            properties=tokens(element.get("properties")),
            fallback=element.get("fallback") or "",
        )
    return manifest


def _read_spine(package: etree._Element, manifest: Mapping[str, _Item]) -> list[_Item]:
    """Return the documents to read, in reading order.

    Items marked ``linear="no"`` and images are left out. Nothing else is skipped: an itemref
    naming no manifest item is an error, not a missing chapter.
    """
    spine = first(package, "spine")
    if spine is None:
        raise InvalidEbookError("it's damaged: its package document has no reading order (spine)")
    # Some books get the case of IDs wrong, so they're also matched case-insensitively.
    folded_ids: dict[str, str] = {}
    for item_id in manifest:
        folded_ids.setdefault(item_id.casefold(), item_id)
    documents: list[_Item] = []
    for itemref in descendants(spine, "itemref"):
        if (itemref.get("linear") or "").strip().lower() == "no":
            continue
        idref = (itemref.get("idref") or "").strip()
        item = manifest.get(idref) or manifest.get(folded_ids.get(idref.casefold(), ""))
        if item is None:
            raise InvalidEbookError(
                f"it's damaged: its reading order names {idref!r}, which isn't in its manifest"
            )
        document = _document_to_read(item, manifest)
        if document is not None:
            documents.append(document)
    return documents


def _document_to_read(item: _Item, manifest: Mapping[str, _Item]) -> _Item | None:
    """Return the item to read for a spine item, or None if it has no book text.

    Images have no text, and an NCX (the EPUB 2 table of contents, which some books list in
    the spine by mistake) isn't book text. A spine item that isn't (X)HTML may name a fallback
    that is, as EPUB 3 allows. Failing that, it's still read, as long as it turns out to be
    markup (see :func:`_read_spine_item`).
    """
    if item.media_type == _NCX_MEDIA_TYPE:
        return None
    candidate: _Item | None = item
    seen: set[str] = set()
    while candidate is not None and candidate.path not in seen:
        if candidate.media_type in _TEXT_MEDIA_TYPES:
            return candidate
        seen.add(candidate.path)
        candidate = manifest.get(candidate.fallback)
    return None if item.media_type.startswith("image/") else item


def _read_metadata(package: etree._Element) -> tuple[str, tuple[str, ...], str | None]:
    """Return the title (``""`` if missing), the authors in order, and the language."""
    metadata = first(package, "metadata")
    if metadata is None:
        return "", (), None

    def values(name: str) -> list[str]:
        return [text for text in map(element_text, descendants(metadata, name)) if text]

    titles, creators, languages = values("title"), values("creator"), values("language")
    title = titles[0] if titles else ""
    language = languages[0] if languages else None
    return title, tuple(creators), language


def _read_cover(
    package: etree._Element, manifest: Mapping[str, _Item], archive: _Archive
) -> Cover | None:
    """Find the cover: the EPUB 3 ``cover-image`` item, else EPUB 2's ``<meta name="cover">``."""
    item = next((item for item in manifest.values() if "cover-image" in item.properties), None)
    if item is None:
        item = manifest.get(_epub2_cover_id(package) or "")
    if item is None or archive.find(item.path) is None:
        return None
    try:
        data = archive.read(item.path, markup=False)
    except InvalidEbookError:
        return None  # the cover is optional: a damaged one leaves the book without a cover
    media_type = image_type(data)
    return Cover(data, media_type) if media_type else None


def _epub2_cover_id(package: etree._Element) -> str | None:
    """Return the manifest ID named by EPUB 2's ``<meta name="cover" content="ID">``."""
    metadata = first(package, "metadata")
    if metadata is None:
        return None
    metas = descendants(metadata, "meta")
    return next((meta.get("content") for meta in metas if meta.get("name") == "cover"), None)


def _reject_drm(archive: _Archive, spine: Sequence[_Item]) -> None:
    """Raise if the reading order is encrypted, which would otherwise be read as gibberish."""
    encryption_name = archive.find(_ENCRYPTION_PATH)
    if encryption_name is None:
        return
    encryption = parse_xml(archive.read(encryption_name), encryption_name)
    encrypted: set[str] = set()
    for data in descendants(encryption, "encrypteddata"):
        method = first(data, "encryptionmethod")
        if method is not None and method.get("Algorithm") in _FONT_OBFUSCATION:
            continue
        for reference in descendants(data, "cipherreference"):
            path, _ = _resolve_href("", reference.get("URI") or "")
            encrypted.add(archive.canonical(path))
    if any(item.path in encrypted for item in spine):
        raise InvalidEbookError("it's DRM-protected, and Tomecast can only read DRM-free books")


# --- The table of contents -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _TocEntry:
    """One table-of-contents entry: a chapter title and where that chapter starts."""

    label: str
    path: str  # the file's name inside the zip
    fragment: str  # the id of the element the chapter starts at, or "" for the top of the file
    level: int = 1  # 1 for a top-level entry, 2 for one nested in it, and so on


def _read_toc(
    package: etree._Element, manifest: Mapping[str, _Item], archive: _Archive
) -> list[_TocEntry]:
    """Read the table of contents, preferring the EPUB 3 nav document to the EPUB 2 NCX.

    The table of contents isn't book text, so one that can't be read (damaged in the zip, say)
    doesn't stop the book: the other one is used, or with neither, the chapters come from the
    files and their headings, and the book gets a warning. A book over the limits on markup is
    still refused.
    """
    nav = next((item for item in manifest.values() if "nav" in item.properties), None)
    ncx = _find_ncx(package, manifest)
    unreadable = False
    for item, read in ((nav, _read_nav), (ncx, _read_ncx)):
        if item is None or archive.find(item.path) is None:
            continue
        try:
            entries = read(archive, item.path)
        except TooMuchTextError:
            raise
        except InvalidEbookError:
            unreadable = True
            continue
        if entries:
            return entries
    if unreadable:
        archive.warnings.append(
            "The book's table of contents is damaged, so its chapters come from its headings."
        )
    return []


def _read_nav(archive: _Archive, nav_path: str) -> list[_TocEntry]:
    """Read the ``<nav epub:type="toc">`` list. Nested lists are flattened in reading order.

    Every level is kept: Standard Ebooks nest chapters three or four levels deep (book, part,
    chapter), so cutting the table at two levels would merge whole parts into one chapter. A
    note reference in an entry's label is marked as one (see :func:`_toc_label`).
    """
    root = parse_document(archive.read(nav_path), nav_path)
    toc = next((nav for nav in descendants(root, "nav") if "toc" in epub_types(nav)), None)
    if toc is None:
        return []
    entries: list[_TocEntry] = []
    for link in descendants(toc, "a"):
        if _depth(link, toc, "a"):
            continue  # a link in an entry's label, like a note reference, is part of its title
        href = link.get("href")
        if href and not urlsplit(href).scheme:  # skip links to the web
            path, fragment = _resolve_href(nav_path, href)
            level = max(1, _depth(link, toc, "li"))
            entries.append(_TocEntry(_toc_label(link), archive.canonical(path), fragment, level))
    return entries


def _toc_label(link: etree._Element) -> str:
    """Return a contents entry's text (a nav link's, or an NCX label's), with note references
    in it marked as the walker marks them in the text (see
    :class:`~tomecast.readers._markup.DocumentWalker`), and with its line breaks, blocks, raised
    numbers and formulas kept apart as they are there, so the title matches the page's heading,
    which then isn't read again.

    Some tables of contents copy a heading's markup, note link and all: ``CHAPTER XVIII.<a
    epub:type="noteref" href="#n1">[1]</a> TITLE``. Marked, the label goes the way of the
    note references in the text: cleanup's footnote-markers rule decides whether it's read,
    so "CHAPTER XVIII. TITLE" is spoken by default, and no text is lost either way.
    """
    pieces: list[str] = []

    def visit(element: etree._Element) -> None:
        if element.text:
            pieces.append(element.text)
        for child in element:
            if isinstance(child.tag, str):  # an element, not a comment
                name = local_name(child)
                if is_noteref(child, name):
                    label = element_text(child)
                    gap = " " if label[:1].isdigit() and _ends_in_word(pieces) else ""
                    pieces.append(f"{MARKER_START}{gap}{label}{MARKER_END}")
                elif name == "math":
                    pieces.append(mathml_text(child))
                elif name == "sup":
                    start = len(pieces)
                    visit(child)
                    raised = "".join(pieces[start:])
                    del pieces[start:]
                    pieces.append(raised_apart(pieces, raised))
                elif name == "br" or name in BLOCK_TAGS:  # a line of its own
                    pieces.append(" ")
                    visit(child)
                    pieces.append(" ")
                else:
                    visit(child)
            if child.tail:
                pieces.append(child.tail)

    visit(link)
    return normalize_whitespace(settled("".join(pieces)))


def _ends_in_word(pieces: Sequence[str]) -> bool:
    """Return whether the text so far ends in a letter or digit, which a raised number after
    it must not run into ("1905" then a note "1" isn't "19051")."""
    last = "".join(pieces)[-1:]
    return last.isalnum()


def _find_ncx(package: etree._Element, manifest: Mapping[str, _Item]) -> _Item | None:
    """Find the NCX through the spine's ``toc`` attribute, else by its media type."""
    spine = first(package, "spine")
    toc_id = spine.get("toc") if spine is not None else None
    if toc_id and toc_id in manifest:
        return manifest[toc_id]
    return next((item for item in manifest.values() if item.media_type == _NCX_MEDIA_TYPE), None)


def _read_ncx(archive: _Archive, ncx_path: str) -> list[_TocEntry]:
    """Read the NCX ``navPoint``s in document order, which flattens nested ones in order."""
    root = parse_document(archive.read(ncx_path), ncx_path)
    nav_map = first(root, "navmap")
    if nav_map is None:
        return []
    entries: list[_TocEntry] = []
    for point in descendants(nav_map, "navpoint"):
        label = _child(point, "navlabel")
        content = _child(point, "content")
        src = content.get("src") if content is not None else None
        if src and not urlsplit(src).scheme:
            path, fragment = _resolve_href(ncx_path, src)
            title = _toc_label(label) if label is not None else ""
            level = _depth(point, nav_map, "navpoint") + 1
            entries.append(_TocEntry(title, archive.canonical(path), fragment, level))
    return entries


def _depth(element: etree._Element, top: etree._Element, name: str) -> int:
    """Count the ancestors of ``element`` with this local name, up to ``top``."""
    depth = 0
    for ancestor in element.iterancestors():
        if ancestor is top:
            break
        if local_name(ancestor) == name:
            depth += 1
    return depth


def _toc_parents(toc: Sequence[_TocEntry]) -> list[int | None]:
    """Return the position of each entry's parent in the table: the closest entry before it
    at a lower level, or None for a top-level entry."""
    parents: list[int | None] = []
    open_entries: list[int] = []  # the entry at each level above the current one
    for index, entry in enumerate(toc):
        while open_entries and toc[open_entries[-1]].level >= entry.level:
            open_entries.pop()
        parents.append(open_entries[-1] if open_entries else None)
        open_entries.append(index)
    return parents


# --- Content documents ---------------------------------------------------------------------


def _read_chapters(
    archive: _Archive, spine: Sequence[_Item], toc: Sequence[_TocEntry]
) -> tuple[RawChapter, ...]:
    """Read every document in the spine and split the text into chapters.

    Chapters start where the table of contents points. Without a usable one, or with one that
    misses most of the book (see :func:`_toc_misses_most_of_the_book`), each file with text
    also starts a chapter of its own, unless the table starts one at its top.
    """
    spine_paths = {item.path for item in spine}
    toc_by_path: dict[str, list[tuple[_TocEntry, int | None]]] = {}
    for entry, parent in zip(toc, _toc_parents(toc), strict=True):
        if entry.path in spine_paths:
            toc_by_path.setdefault(entry.path, []).append((entry, parent))

    documents = [
        _read_document(_read_spine_item(archive, item), toc_by_path.get(item.path, ()))
        for item in spine
    ]
    by_file = not toc_by_path or _toc_misses_most_of_the_book(documents)
    events: list[Event] = []
    for document_events in documents:
        # A section skipped at the top of the file (a contents page before the text) doesn't
        # count as its opening, so the file still starts a chapter of its own.
        opening = next((e for e in document_events if not isinstance(e, SkippedSection)), None)
        if by_file and isinstance(opening, Block):
            # A file that opens with a heading is titled by it; a heading further in stays
            # where it is, so nothing is spoken out of order.
            document_events.insert(0, ChapterStart(opening.text if opening.is_heading else ""))
        events.extend(document_events)
    return assemble_raw_chapters(events)


def _toc_misses_most_of_the_book(documents: Sequence[Sequence[Event]]) -> bool:
    """Return whether one chapter the table of contents makes holds most of the book's words
    and runs over several files.

    Some tables of contents list only the front and back matter: Project Gutenberg's
    illustrated *Alice* (#28885) lists its list of plates but no chapters, which would put the
    whole story in one chapter titled "List of the Plates". A long chapter in one file is
    normal, and so is a chapter split over a file or two to keep the files small.
    """
    total = 0
    stretches: list[tuple[int, int]] = []  # (files, words) from each chapter start to the next
    files = words = 0
    for events in documents:
        counted = False  # whether this file is counted in the current stretch yet
        for event in events:
            if isinstance(event, ChapterStart):
                stretches.append((files, words))
                files, words, counted = 0, 0, False
                continue
            if not isinstance(event, Block):
                continue  # a skipped section has no words that are read
            count = len(event.text.split())
            total += count
            words += count
            if not counted:
                files, counted = files + 1, True
    stretches.append((files, words))
    return any(files >= _SPARSE_TOC_FILES and 2 * words > total for files, words in stretches)


def _read_spine_item(archive: _Archive, item: _Item) -> etree._Element:
    """Parse a document from the reading order, refusing one that isn't markup at all."""
    data = archive.read(item.path)
    if item.media_type not in _TEXT_MEDIA_TYPES and not looks_like_markup(data):
        media_type = item.media_type or "no media type"
        raise InvalidEbookError(
            f"{item.path} ({media_type}) is in the reading order but isn't XHTML"
        )
    return parse_document(data, item.path)


def _read_document(
    root: etree._Element, entries: Sequence[tuple[_TocEntry, int | None]]
) -> list[Event]:
    """Turn one document into paragraphs, with chapter starts where the TOC entries point.

    ``entries`` are the TOC entries pointing into this document, in table order, each with
    the position of its parent entry (see :func:`_toc_parents`).

    An entry for the whole file, or for an id the file doesn't have, starts its chapter at the
    top of the file. A nested entry for a picture's caption starts no chapter: Project
    Gutenberg lists illustrations under their chapter, and they'd split it partway through.
    That's an entry for a ``<figcaption>`` or a paragraph naming the picture above it, or for a
    heading naming the picture above it when an entry listed before it under the same parent
    starts an ordinary chapter in this file: the picture is in that chapter. When none does,
    the parent's entries are chapters whose headings each sit under a picture of their title.
    An entry pointing inside skipped markup starts its chapter there if the markup is a mark
    in the text, like a page number, and starts none inside a skipped section (such as
    Project Gutenberg's license), because nothing there is read. An entry pointing inside a
    heading starts the chapter with the whole heading.
    """
    elements: dict[str, etree._Element] = {}
    for element in root.iter():
        for name in anchor_names(element):
            elements.setdefault(name, element)
    events: list[Event] = []
    targets: dict[str, list[str]] = {}
    started: set[int | None] = set()  # parents of the ordinary chapters started in this file
    for entry, parent in entries:
        target = elements.get(entry.fragment)
        if target is None:
            events.append(ChapterStart(entry.label))
            started.add(parent)
            continue
        caption = picture_caption(target) if entry.level > 1 else None
        if caption is None:
            started.add(parent)
        elif caption == "caption" or parent in started:
            continue  # it names a picture in a chapter that's already started
        targets.setdefault(entry.fragment, []).append(entry.label)
    events.extend(DocumentWalker(targets).walk(root))
    return _with_marked_title_labels(events)


def _with_marked_title_labels(events: Sequence[Event]) -> list[Event]:
    """Return the events with note labels in each chapter's title marked as note references,
    where the chapter's own opening heading has them as note references.

    A table of contents often copies a heading's text whole, the label of a note link in it
    too: Gutenberg's The Prince (pg1232) titles a chapter "CHAPTER XVIII.[1] CONCERNING THE
    WAY IN WHICH PRINCES SHOULD KEEP FAITH" from ``<h2>CHAPTER XVIII.<a href="#fn-18.1"><sup>
    [1]</sup></a><br/>CONCERNING…</h2>``. The NCX's labels, and many nav documents', are
    plain text, so only the heading shows that "[1]" is a note's label. When the heading's
    text, with its note references, is found in the title, those labels in the title are
    marked as they are in the heading, so cleanup's footnote-markers rule decides whether
    they're read, as it does in the text. Nothing else in the title changes, and a title the
    heading doesn't match (or that has brackets of its own, "Book [II]") is left as it is.
    """
    result = list(events)
    for index, event in enumerate(result):
        if not isinstance(event, ChapterStart) or MARKER_START in event.title:
            continue
        title = event.title
        for block in result[index + 1 :]:
            if not isinstance(block, Block) or not (block.is_heading or block.caption):
                break  # past the chapter's opening headings and their captions
            if block.is_heading and MARKER_START in block.text:
                title = _mark_note_labels(title, block.text)
        if title != event.title:
            result[index] = ChapterStart(title)
    return result


def _mark_note_labels(title: str, heading: str) -> str:
    """Return ``title`` with the note labels marked where it holds ``heading``'s text, note
    labels and all, as whole words (spacing and case aside). Otherwise return it unchanged.

    Only marks are added, so the title's own text is never changed.
    """
    pattern: list[str] = []
    position = 0
    for found in _MARKED_LABEL.finditer(heading):
        pattern.append(_loose(heading[position : found.start()]))
        label = found.group(1).strip()
        if not label:
            return title
        pattern.append(rf"\s*({_loose(label)})")
        position = found.end()
    pattern.append(_loose(heading[position:]))
    words = r"\s*".join(part for part in pattern if part)
    if not _MARKED_LABEL.sub("", heading).strip():
        return title  # a heading of nothing but a note's label says nothing about the title
    match = re.search(rf"(?<!\w){words}(?!\w)", title, re.IGNORECASE)
    if match is None:
        return title
    marked = title
    for group in range(match.re.groups, 0, -1):  # from the end, so positions stay right
        start, end = match.span(group)
        marked = f"{marked[:start]}{MARKER_START}{marked[start:end]}{MARKER_END}{marked[end:]}"
    if _MARKED_LABEL.sub(lambda label: label.group(1), marked) != title:
        return title  # never change the title's own text
    return marked


def _loose(text: str) -> str:
    """A pattern for ``text``'s words with any whitespace between them."""
    return r"\s+".join(re.escape(word) for word in text.split())


def _resolve_href(base_path: str, href: str) -> tuple[str, str]:
    """Resolve an href found in the file ``base_path`` to a (path in the zip, fragment) pair.

    Hrefs are URL-encoded (``%20`` for a space) and relative to the folder of the file they
    appear in, so ``../`` is resolved. An href with only a fragment points into ``base_path``.
    """
    target, _, fragment = href.strip().partition("#")
    target = unquote(target)
    if not target:
        return base_path, unquote(fragment)
    path = posixpath.normpath(posixpath.join(posixpath.dirname(base_path), target))
    return path.lstrip("/"), unquote(fragment)


def _child(element: etree._Element, name: str) -> etree._Element | None:
    """Return the first direct child with this local name, or None."""
    return next((child for child in element if local_name(child) == name), None)
