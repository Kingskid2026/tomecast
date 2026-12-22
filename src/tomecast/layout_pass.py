"""The optional AI layout pass for PDFs (issue #12), as the command line and the window run it.

Docling Heron (:mod:`tomecast.readers.heron`) labels the boxes on each page of a PDF, and
:mod:`tomecast.readers.pdf_layout` puts the PDF's own words in them, so the AI never writes a
word. This module is what ``tomecast convert --ai-layout`` and the window's "Read complex
layouts with AI" share around it:

- whether a book can take the pass (:func:`is_pdf`), and whether the ``layout`` extra
  (ONNX Runtime) is installed (``ADDON.extra_installed()``);
- the one-time download of the model (171 MB), once the caller has asked (:func:`download`);
- reading the book with the pass, page by page, with progress and a way to stop
  (:func:`read_with_layout`), and what it found, to tell the user (:func:`found_text`).

It's off by default: nothing here runs unless the user turns the pass on. A page whose boxes
can't be trusted is read by the rules instead (``LayoutResult.fallbacks``), and text the model
calls a caption, a table or a footnote is one only where the rules say so too, so the pass never
loses text.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium

from tomecast import downloads, manifest
from tomecast.book import Book
from tomecast.downloads import Cancelled, Consent, DownloadReporter, IsCancelled
from tomecast.machine import voice_threads
from tomecast.readers import format_of
from tomecast.readers.heron import DEFAULT_THREADS, heron_layout
from tomecast.readers.pdf import LeftOut, ScannedPages, _Char, _page_list, _PageBlock, read_pdf
from tomecast.readers.pdf_layout import HeronLayout, Label

ADDON = manifest.LAYOUT_ADDON
# The model the pass downloads (looked up when it's used, so tests can point it elsewhere).
MODEL = manifest.HERON_LAYOUT
# The time left is shown once this many pages have been read (the first page also loads the
# model's weights into the CPU's caches, so it's slower than the rest).
MIN_PAGES_FOR_ESTIMATE = 3

# (pages read, pages in the book, seconds left or None until it can be measured)
PageProgress = Callable[[int, int, float | None], None]
# (data folder, threads) -> the pass, ready to read. Raises LayoutUnavailable.
LayoutFactory = Callable[[Path, int], HeronLayout]


def default_layout(root: Path, threads: int) -> HeronLayout:
    """The real pass: Docling Heron on ONNX Runtime's CPU backend, from the data folder."""
    return heron_layout(root, threads=threads)


@dataclass(frozen=True, slots=True)
class Found:
    """What the layout model found that the rules may have read as text."""

    furniture: int = 0  # page headers and footers (boxes that held words)
    # Boxes the rules agree on, at least in part (the rest is read as text):
    footnotes: int = 0
    captions: int = 0  # picture captions


@dataclass(frozen=True, slots=True)
class LayoutResult:
    """A PDF read with the AI layout pass."""

    book: Book
    pages: int
    # Pages read by the rules instead (0-based page, why): the model failed on them, or its
    # boxes lost or doubled a word.
    fallbacks: tuple[tuple[int, str], ...]
    found: Found
    seconds: float  # the whole read, wall clock


def is_pdf(path: Path) -> bool:
    """Whether ``path`` would be read as a PDF (by its first bytes, as ``read_book`` decides).

    Raises:
        OSError: if the file can't be opened.
    """
    return format_of(path) == "PDF"


def threads() -> int:
    """How many CPU threads the pass uses: as many as the voice would (fewer on battery or
    with little memory), at most :data:`~tomecast.readers.heron.DEFAULT_THREADS` (4), the
    count it was measured with (about 0.7 s a page; docs/architecture.md)."""
    return max(1, min(DEFAULT_THREADS, voice_threads()))


def page_count(path: Path) -> int:
    """The PDF's page count, or 0 if PDFium can't open it (``read_pdf`` then says why)."""
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError:
        return 0
    try:
        return len(document)
    finally:
        document.close()


def needs_download(root: Path) -> bool:
    """Whether the model still has to be downloaded. It never hashes the file (a file of the
    right size that hasn't been checked yet counts as there; :func:`download` checks it), so
    the window can ask on its own thread."""
    return downloads.needs_download(MODEL, root, verify=False)


def download(
    root: Path,
    *,
    consent: Consent = lambda missing, updates: True,
    on_download: DownloadReporter | None = None,
    cancelled: IsCancelled | None = None,
    on_wait: Callable[[], None] | None = None,
) -> None:
    """Download the model (171 MB) unless it's there and checked, holding the data folder's
    install lock as every download does (:func:`tomecast.downloads.prepare`). ``consent`` is
    asked first if it's missing: turning the pass on in the window is the asking; the command
    line asks, as it does for the voice.

    Raises:
        DownloadError: if the download fails or doesn't match its pinned SHA-256.
        DownloadDeclined: if ``consent`` says no.
        Cancelled: if ``cancelled`` says the user stopped (a download in progress stops only
            if ``on_download``'s reporter raises).
    """
    downloads.prepare(
        [MODEL],
        root,
        check=[],
        consent=consent,
        on_download=on_download,
        cancelled=cancelled,
        on_wait=on_wait,
    )


def read_with_layout(
    path: Path,
    root: Path,
    *,
    threads: int = DEFAULT_THREADS,
    on_page: PageProgress | None = None,
    cancelled: IsCancelled | None = None,
    make_layout: LayoutFactory = default_layout,
    scanned: ScannedPages | None = None,
) -> LayoutResult:
    """Read the PDF at ``path`` with the AI layout pass (the model must be downloaded).
    ``scanned`` holds pages the OCR add-on read (:mod:`tomecast.ocr`): they're taken as it
    read them (the pass reads the pages with text), so a book read with OCR can be read
    with the pass too.

    ``on_page`` hears how far it got: first ``(0, pages, None)`` once the model has loaded
    (so a model that can't be loaded shows no progress for a pass that never started), then
    after each page. ``cancelled`` is asked before the model loads and before each page: the
    read stops there, raising :class:`~tomecast.downloads.Cancelled`.

    Raises:
        LayoutUnavailable: if the ``layout`` extra isn't installed, or the model isn't
            downloaded or can't be loaded.
        Cancelled: if ``cancelled`` said so.
        InvalidEbookError: as :func:`~tomecast.readers.pdf.read_pdf` does.
        OSError: if the file can't be opened.
    """
    started = time.monotonic()
    pages = page_count(path)
    if cancelled is not None and cancelled():
        raise Cancelled
    layout = make_layout(root, threads)
    if on_page is not None:
        on_page(0, pages, None)
    watched = _Watched(layout, pages, on_page, cancelled)
    book = read_pdf(path, layout=watched, scanned=scanned, cancelled=cancelled)
    return LayoutResult(
        book=book,
        pages=pages,
        fallbacks=tuple(layout.fallbacks),
        found=_found(layout),
        seconds=time.monotonic() - started,
    )


class _Watched:
    """The pass, reporting each page as it's read and stopping before the next when asked.

    A page with no text never reaches the pass (``read_pdf`` reads it alone), so the count
    can jump; the next page with text catches up. The clock for the time left starts at the
    first page: the rules read the whole book before it, in a small part of the time."""

    def __init__(
        self,
        layout: HeronLayout,
        pages: int,
        on_page: PageProgress | None,
        cancelled: IsCancelled | None,
    ) -> None:
        self._layout = layout
        self._pages = pages
        self._on_page = on_page
        self._cancelled = cancelled
        self._started: float | None = None

    def page_blocks(
        self,
        page: Any,
        index: int,
        chars: list[_Char],
        width: float,
        height: float,
        left_out: LeftOut,
    ) -> list[_PageBlock] | None:
        if self._cancelled is not None and self._cancelled():
            raise Cancelled
        if self._started is None:
            self._started = time.monotonic()
        try:
            return self._layout.page_blocks(page, index, chars, width, height, left_out)
        finally:
            self._report(index + 1)

    def _report(self, done: int) -> None:
        if self._on_page is None:
            return
        total = max(self._pages, done)
        left = None
        if done >= MIN_PAGES_FOR_ESTIMATE and self._started is not None:
            left = (time.monotonic() - self._started) / done * (total - done)
        self._on_page(done, total, left)


def _found(layout: HeronLayout) -> Found:
    labels = Counter(region.label for page in layout.pages for region in page.regions)
    return Found(
        furniture=labels[Label.PAGE_HEADER] + labels[Label.PAGE_FOOTER],
        footnotes=labels[Label.FOOTNOTE],
        captions=labels[Label.CAPTION],
    )


def found_text(found: Found) -> str:
    """``"186 headers and footers, 41 footnotes and 12 picture captions"``, leaving out what
    it found none of (``""`` if it found none of them)."""
    parts = []
    if found.furniture:
        parts.append(
            f"{found.furniture:,} "
            + ("header or footer" if found.furniture == 1 else "headers and footers")
        )
    if found.footnotes:
        parts.append(f"{found.footnotes:,} footnote{'' if found.footnotes == 1 else 's'}")
    if found.captions:
        parts.append(f"{found.captions:,} picture caption{'' if found.captions == 1 else 's'}")
    return _and(parts)


def fallback_pages(fallbacks: Sequence[tuple[int, str]]) -> str:
    """The pages the rules read instead, as people number them: ``"pages 3, 12 and 40"``."""
    return _page_list([page for page, _ in fallbacks])


def _and(parts: Sequence[str]) -> str:
    if len(parts) <= 1:
        return "".join(parts)
    return f"{', '.join(parts[:-1])} and {parts[-1]}"
