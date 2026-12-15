"""Read a single HTML file (``.html``, ``.htm`` or ``.xhtml``) into a :class:`~tomecast.book.Book`.

This takes the same path as an EPUB chapter document: the markup is turned into paragraphs by
the shared walker in :mod:`tomecast.readers._markup`, with the same skipped markup (scripts,
styles, page-break markers, Project Gutenberg boilerplate, hidden text, tagged back matter)
and the same tagged notes. Top-level headings (``<h1>`` and ``<h2>``) start chapters and give
them their titles. A deeper level starts chapters too when the outline shows it holds the
chapters, as in a book with ``<h2>`` parts and ``<h3>`` chapters, rather than the sections of
chapters (see :func:`~tomecast.readers._markup.chapter_level`). Other headings stay paragraphs.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

from lxml import etree

from tomecast.book import Book
from tomecast.chunking import normalize_whitespace
from tomecast.readers._decoding import readable_text
from tomecast.readers._markup import (
    Block,
    ChapterStart,
    DocumentWalker,
    Event,
    assemble_raw_chapters,
    chapter_level,
    chapters_as_found,
    descendants,
    element_text,
    first,
    local_name,
    parse_document,
    read_limited,
)
from tomecast.readers.errors import InvalidEbookError

_TOP_CHAPTER_LEVEL = 2  # <h1> and <h2> always start chapters
# Where the book's own title is, best first. <title> comes after these, because it often
# carries the site's name ("Alice | Project Gutenberg").
_TITLE_META_NAMES = ("dc.title", "dcterms.title", "og:title")
_AUTHOR_META_NAMES = frozenset({"author", "dc.creator", "dcterms.creator"})
# Dublin Core creators are often in a library's form: "Carroll, Lewis, 1832-1898".
_LIBRARY_FORM_META_NAMES = frozenset({"dc.creator", "dcterms.creator"})

# "The Project Gutenberg eBook of …", "Project Gutenberg's …", "The Project Gutenberg Etext of …".
_GUTENBERG_PREFIX = re.compile(
    r"^(?:the\s+)?project\s+gutenberg(?:['\u2019]s|\s+e-?(?:book|text)\s+of)\s+", re.IGNORECASE
)
_GUTENBERG_BY = re.compile(r",\s+by\s+(\S.*)$", re.IGNORECASE)  # "…, by Lewis Carroll"
_SITE_SUFFIX = re.compile(r"\s+[|\u2013\u2014-]\s+project\s+gutenberg$", re.IGNORECASE)
# A character reference escaped twice, so it's still there after parsing: Project Gutenberg
# writes a title's line break as "&amp;#10;" ("A Modest Proposal&amp;#10;For preventing…").
_LEFT_OVER_REFERENCE = re.compile(r"&(?:#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6}|amp|lt|gt|quot|apos);")
_PARENTHESES = re.compile(r"\s*\([^()]*\)")
_NAME_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv"})
# Titles a library puts after the given names: "Doyle, Arthur Conan, Sir, 1859-1930",
# "Augustine, Saint, Bishop of Hippo, 354-430".
_NAME_TITLES = frozenset(
    {
        "sir",
        "dame",
        "lord",
        "lady",
        "baron",
        "baroness",
        "bart",
        "viscount",
        "viscountess",
        "earl",
        "count",
        "countess",
        "marquis",
        "duke",
        "duchess",
        "prince",
        "princess",
        "king",
        "queen",
        "emperor",
        "empress",
        "saint",
        "pope",
        "cardinal",
        "archbishop",
        "bishop",
    }
)


def read_html(path: Path) -> Book:
    """Read one HTML file into a :class:`~tomecast.book.Book`.

    ``<h1>`` and ``<h2>`` headings start chapters, and so does a deeper level that holds the
    chapters.
    Text before the first heading becomes a chapter without a title, and a file with no such
    headings is a single chapter titled by the book's title (or the file name).

    The title is the page's Dublin Core or Open Graph title if it has one, else its
    ``<title>``, without Project Gutenberg's additions ("The Project Gutenberg eBook of …",
    "… | Project Gutenberg"). Authors come from ``<meta>`` tags (a semicolon separates
    people), with library-style names ("Carroll, Lewis, 1832-1898") turned around ("Lewis
    Carroll").

    Raises:
        InvalidEbookError: if the file is too large to read safely, can't be parsed completely,
            or has no readable text.
        OSError: if the file itself can't be opened.
    """
    root = parse_document(read_limited(path), path.name)
    title, title_author = _book_title(root)
    book_title = title or path.stem
    events = _split_at_headings(DocumentWalker({}).walk(root))
    has_text = any(isinstance(event, Block) for event in events)
    if has_text and not any(isinstance(event, ChapterStart) for event in events):
        events.insert(0, ChapterStart(book_title))
    raw = assemble_raw_chapters(events)
    chapters = chapters_as_found(raw)
    if not chapters:
        raise InvalidEbookError(f"{path.name} has no readable text")
    return Book(
        title=book_title,
        authors=_authors(root) or ((title_author,) if title_author else ()),
        language=_language(root),
        chapters=chapters,
        raw=raw,
    )


def _split_at_headings(events: list[Event]) -> list[Event]:
    """Turn each heading at a chapter level into the start of a chapter with that title."""
    outline = [
        (event.heading_level or None, event.text) for event in events if isinstance(event, Block)
    ]
    deepest = chapter_level(outline, _TOP_CHAPTER_LEVEL)
    result: list[Event] = []
    for event in events:
        if isinstance(event, Block) and 0 < event.heading_level <= deepest:
            result.append(ChapterStart(event.text))
        else:
            result.append(event)
    return result


# --- Metadata ------------------------------------------------------------------------------


def _book_title(root: etree._Element) -> tuple[str, str]:
    """The book's title, and the author an old Project Gutenberg title names ("" if none)."""
    found: dict[str, str] = {}
    for meta in descendants(root, "meta"):
        name = (meta.get("name") or meta.get("property") or "").strip().lower()
        content = _meta_content(meta)
        if name in _TITLE_META_NAMES and content:
            found.setdefault(name, content)
    title = next((found[name] for name in _TITLE_META_NAMES if name in found), "")
    if not title:
        element = first(root, "title")
        title = element_text(element) if element is not None else ""
    return _without_gutenberg(title)


def _meta_content(meta: etree._Element) -> str:
    """A ``<meta>`` tag's content on one line, with character references that were escaped
    twice read as what they stand for, and without the characters that are never read."""
    content = meta.get("content") or ""
    content = _LEFT_OVER_REFERENCE.sub(lambda match: html.unescape(match.group()), content)
    return normalize_whitespace(readable_text(content))


def _without_gutenberg(title: str) -> tuple[str, str]:
    """Strip Project Gutenberg's additions from a page title, returning the title and the
    author named in it: "The Project Gutenberg eBook of Emma, by Jane Austen" gives "Emma"
    and "Jane Austen"."""
    author = ""
    without_prefix = _GUTENBERG_PREFIX.sub("", title, count=1)
    if without_prefix != title:
        by = _GUTENBERG_BY.search(without_prefix)
        if by is not None:
            without_prefix, author = without_prefix[: by.start()], by.group(1).strip()
    title = _SITE_SUFFIX.sub("", without_prefix).strip()
    return title, author


def _authors(root: etree._Element) -> tuple[str, ...]:
    authors: list[str] = []
    for meta in descendants(root, "meta"):
        name = (meta.get("name") or "").strip().lower()
        content = _meta_content(meta)
        if name not in _AUTHOR_META_NAMES:
            continue
        # A semicolon separates people ("Defoe, Daniel; Swift, Jonathan"), never parts of a name.
        for person in content.split(";"):
            person = person.strip()
            if person and name in _LIBRARY_FORM_META_NAMES:
                person = _display_name(person)
            if person and person not in authors:
                authors.append(person)
    return tuple(authors)


def _display_name(name: str) -> str:
    """Turn a name in a library's form into the way it's read: "Carroll, Lewis, 1832-1898" is
    "Lewis Carroll", and "Fitzgerald, F. Scott (Francis Scott), 1896-1940" is "F. Scott
    Fitzgerald". A name that isn't in that form ("Lewis Carroll") comes back as it was.

    The parts after the first comma are the given names, then dates (anything with a digit,
    left out), suffixes like "Jr." (kept) and titles like "Sir" or "Baron" (left out, as
    "Tennyson, Alfred Tennyson, Baron" already names him in full). It's only turned around
    when it has dates or the surname is one word, and when nothing else follows the given
    names, so a list like "Lewis Carroll, John Tenniel" or "Smith, John, Jones, Mary" is left
    alone rather than losing a person. Given names in lower case are an epithet read after
    the name: "Teresa, of Avila" is "Teresa of Avila".
    """
    parts = [part.strip() for part in _PARENTHESES.sub("", name).split(",")]
    dated = any(any(character.isdigit() for character in part) for part in parts)
    words = [part for part in parts if part and not any(c.isdigit() for c in part)]
    if not words:
        return name
    if len(words) == 1:
        return words[0] if dated else name
    surname, given, rest = words[0], words[1], words[2:]
    if not dated and " " in surname:
        return name
    suffixes = [part for part in rest if part.rstrip(".").lower() in _NAME_SUFFIXES]
    titles = [part for part in rest if part.split()[0].rstrip(".").lower() in _NAME_TITLES]
    if len(suffixes) + len(titles) < len(rest):
        return name  # more than one person, or a part this can't place
    if given[0].islower():
        return " ".join([surname, given, *suffixes])
    if given.split()[-1] == surname:
        return " ".join([given, *suffixes])
    return " ".join([given, surname, *suffixes])


def _language(root: etree._Element) -> str | None:
    """The page's language: ``lang`` (or ``xml:lang``) on ``<html>``, else a ``<meta>`` tag."""
    if local_name(root) == "html":
        for attribute in ("lang", "{http://www.w3.org/XML/1998/namespace}lang"):
            value = (root.get(attribute) or "").strip()
            if value:
                return value
    for meta in descendants(root, "meta"):
        name = (meta.get("name") or meta.get("http-equiv") or "").strip().lower()
        value = (meta.get("content") or "").strip()
        if name in {"language", "dc.language", "content-language"} and value:
            return value
    return None
