"""The OCR add-on (#14): reading a scanned PDF's pages, for the command line and the window.

Off by default. A scan comes from the reader as a
:class:`~tomecast.readers.errors.ScannedPdfError` listing its picture pages (and a mostly-text
PDF with a few picture pages names them in ``Book.picture_pages``). Then:

1. :func:`make_offer` says what reading them takes here, for the question the user answers:
   how many pages, about how long on this computer (pages an earlier, stopped job read count
   as done), what has to be downloaded first (nothing once installed) and the licence.
2. :func:`prepare` downloads what's missing (only after the user agreed), under the data
   folder's install lock, as the voice engine's files are.
3. :func:`read_scan` reads the pages: Docling Heron finds the text blocks, MiniCPM-OCR 1.0
   reads them one at a time through llama-server (:mod:`tomecast.llama_ocr`, on the shared
   :mod:`tomecast.engines.llamacpp` runner), on the graphics card the voice engine would use
   or the CPU. Each page is cached as soon as it's read, so a stopped job carries on where it
   was, and the book is then read with those pages (``read_book(path, scanned=...)``).

A PDF that is pictures under an earlier OCR's text can be read again (``--redo-ocr``):
:func:`look_through` finds those pages, and :func:`read_scan` reads them like the others.

Pages that couldn't be read in full or cleanly (the model kept looping, or kept stopping
early, or couldn't read printed lines the layout model left out of its boxes, or a layout box
cut its lines short, so part of them was read apart, or it wrote formula markup that couldn't
be turned into words) keep the text that was read, and are named: in
the book's warnings, and by :func:`unread_banner` for the window's banner. Pages the layout
model failed on, read as one block each, are named in the book's warnings too. Nothing is
dropped without a word.
"""

from __future__ import annotations

import contextlib
import importlib.util
import threading
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path

import pypdfium2 as pdfium

from tomecast import manifest
from tomecast.book import Book
from tomecast.downloads import (
    Asset,
    Cancelled,
    Consent,
    DownloadReporter,
    IsCancelled,
    build_in_use,
    needs_download,
)
from tomecast.downloads import prepare as prepare_downloads
from tomecast.engines import llamacpp
from tomecast.engines.llamacpp import LlamaServer, LlamaServerError
from tomecast.readers import format_of, read_book
from tomecast.readers.pdf import MAX_PAGES, _page_list
from tomecast.readers.pdf_layout import Detector
from tomecast.readers.scanned import (
    MERGE_AREA,
    RENDER_SCALE,
    BlockReader,
    OcrCache,
    OcrUnavailable,
    ScannedPage,
    ScannedText,
    Survey,
    TimeLeft,
    cache_folder,
    cache_key,
    ocr_pages,
    seconds_per_page,
    survey,
    without_no_text_mark,
)

MODEL = "MiniCPM-OCR"
LICENCE = "Apache 2.0"
# What `tomecast convert --ocr` says about the model, and the licences of what it downloads.
ABOUT = f"{MODEL} 1.0 ({LICENCE}) reads the pages, right on this computer"
LICENCES = f"{MODEL} and the Docling Heron layout model are Apache 2.0, llama.cpp is MIT"


def assets(root: Path, use_gpu: bool) -> tuple[Asset, ...]:
    """Everything reading scans needs: the layout model, MiniCPM-OCR's two files and a
    llama.cpp build (the Vulkan one to use the card). With the card wanted and no Vulkan
    voice engine yet, that too, since the card OCR uses is the one the voice engine picks
    (and the book's voice needs it anyway)."""
    wanted = [*manifest.OCR_ASSETS, llamacpp.build_for(use_gpu)]
    if use_gpu:
        from tomecast.engines.audiocpp import AUDIOCPP_VULKAN

        if build_in_use(AUDIOCPP_VULKAN, root) is None:
            wanted.append(AUDIOCPP_VULKAN)
    return tuple(wanted)


LAYOUT_EXTRA_MISSING = (
    "Reading scanned PDFs needs Tomecast's 'layout' extra, which isn't installed: {command}"
)


def layout_extra_missing() -> str | None:
    """Why the layout model can't run here (the ``layout`` extra, ONNX Runtime and numpy,
    isn't installed), or ``None``. Checked before anything downloads. It gives the command
    that adds the extra on uv's own Python (``manifest.OCR_ADDON.install_extra``), as the
    layout pass does."""
    if all(importlib.util.find_spec(name) is not None for name in ("numpy", "onnxruntime")):
        return None
    return LAYOUT_EXTRA_MISSING.format(command=manifest.OCR_ADDON.install_extra)


def missing(root: Path, use_gpu: bool, *, verify: bool = False) -> list[Asset]:
    """What :func:`prepare` would download. It never hashes, so it's quick, unless ``verify``
    says to check a file that hasn't been checked yet, as :func:`prepare` does."""
    return [asset for asset in assets(root, use_gpu) if needs_download(asset, root, verify=verify)]


def download_size(root: Path, use_gpu: bool) -> int:
    """The bytes to download before reading (0 once everything is there)."""
    return sum(asset.size for asset in missing(root, use_gpu))


def prepare(
    root: Path,
    use_gpu: bool,
    *,
    consent: Consent,
    on_download: DownloadReporter | None = None,
    cancelled: IsCancelled | None = None,
    on_wait: Callable[[], None] | None = None,
) -> None:
    """Download what reading scans needs, if ``consent`` agrees (see
    :func:`tomecast.downloads.prepare`). A new llama.cpp build that would replace one in use
    has no self-check yet, so it waits; the one in use is kept.

    Raises:
        OcrUnavailable: if the ``layout`` extra isn't installed (before anything downloads).
        DownloadError: if a download fails, or ``consent`` declines (``DownloadDeclined``).
        Cancelled: if ``cancelled`` says the user stopped.
    """
    if (why := layout_extra_missing()) is not None:
        raise OcrUnavailable(why)
    prepare_downloads(
        assets(root, use_gpu),
        root,
        check=[],
        consent=consent,
        on_download=on_download,
        cancelled=cancelled,
        on_wait=on_wait,
    )


# --- Pages with an earlier OCR's text ----------------------------------------------------------

# A page read again with OCR whose text has under this share of the letters its old text has
# keeps the old text: the layout model took a paragraph for a picture, say. On a 1906 scan's 275
# pages the share was 0.98 or more, and on 126 pages of reports read again from scans, some
# crooked, 0.88 or more but on two contents pages (0.63 and 0.70), whose rows of dots the
# earlier OCR had read as letters.
OLD_TEXT_SHARE = 0.75


def look_through(path: Path) -> Survey:
    """Which pages of the PDF at ``path`` are pictures with no text, and which are pictures
    under the text an earlier OCR left (:func:`tomecast.readers.scanned.survey`). None of
    either for a book that isn't a PDF, or a PDF that can't be looked through (reading it says
    why). It takes well under a second for a whole book.

    Raises:
        OSError: if the file can't be opened.
    """
    nothing = Survey(0, (), ())
    if format_of(path) != "PDF":
        return nothing
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError:
        return nothing
    try:
        return survey(document) if len(document) <= MAX_PAGES else nothing
    except pdfium.PdfiumError:
        return nothing
    finally:
        document.close()


def _letters(text: str) -> int:
    return sum(character.isalpha() for character in text)


def _better_as_they_were(
    path: Path, results: Mapping[int, ScannedPage], old_text: Collection[int]
) -> tuple[int, ...]:
    """The pages of ``old_text`` on which OCR read nothing, or clearly less than the text they have
    already (:data:`OLD_TEXT_SHARE`), so they keep that text and none of it is lost."""
    again = [page for page in sorted(old_text) if page in results]
    if not again:
        return ()
    kept: list[int] = []
    document = pdfium.PdfDocument(path)
    try:
        for index in again:
            page = document[index]
            try:
                textpage = page.get_textpage()
                try:
                    before = _letters(textpage.get_text_range())
                finally:
                    textpage.close()
            finally:
                page.close()
            blocks = results[index].blocks
            read = sum(_letters(without_no_text_mark(block.text)) for block in blocks)
            if before and read < OLD_TEXT_SHARE * before:
                kept.append(index)
    finally:
        document.close()
    return tuple(kept)


# --- The question -----------------------------------------------------------------------------


def _settings() -> tuple[str, ...]:
    """What the cache key holds besides the PDF: the models and how pages are read."""
    return (
        f"layout={manifest.HERON_LAYOUT.sha256}",
        f"model={manifest.MINICPM_OCR.sha256}",
        f"vision={manifest.MINICPM_OCR_VISION.sha256}",
        f"scale={RENDER_SCALE}",
        f"merge={MERGE_AREA}",
    )


def cached_pages(root: Path, path: Path, pages: Sequence[int]) -> int:
    """How many of ``pages`` an earlier job already read (and cached). Never writes."""
    key = cache_key(path, _settings())
    folder = cache_folder(root, key)
    try:
        if (folder / "key.txt").read_text() != key:
            return 0
    except OSError:
        return 0
    return sum(1 for page in pages if (folder / f"page-{page + 1:05d}.json").is_file())


@dataclass(frozen=True, slots=True)
class Offer:
    """What reading a scan takes here, for the question the user answers."""

    path: Path
    page_count: int  # pages in the PDF
    pages: tuple[int, ...]  # the pages to read (0-based)
    done: int  # of those, read already by an earlier job that was stopped
    seconds: float  # about how long the rest takes here
    download: int  # bytes to download first (0: installed)
    on_card: bool  # the estimate is for the graphics card


def make_offer(
    path: Path,
    pages: Sequence[int],
    page_count: int,
    *,
    root: Path,
    use_gpu: bool,
    threads: int,
) -> Offer:
    """The offer for reading ``pages`` of the PDF at ``path``. The time is the measured table's
    (:func:`~tomecast.readers.scanned.seconds_per_page`) for this machine's thread count, or
    the graphics card's when it's wanted.

    Raises:
        OSError: if the PDF can't be read (to look for pages already read).
    """
    done = cached_pages(root, path, pages)
    per_page = seconds_per_page(threads=threads, gpu=use_gpu)
    return Offer(
        path=path,
        page_count=page_count,
        pages=tuple(pages),
        done=done,
        seconds=(len(pages) - done) * per_page,
        download=download_size(root, use_gpu),
        on_card=use_gpu,
    )


# --- Reading ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Progress:
    """How far reading has got. ``unread`` are positions in the pages being read (not page
    numbers) that couldn't be read in full or cleanly, so a page grid can leave their dots dim."""

    done: int  # pages read, an earlier job's included
    total: int
    unread: tuple[int, ...]
    seconds_left: float


@dataclass(frozen=True, slots=True)
class ScanResult:
    """What :func:`read_scan` did. ``book`` is ``None`` if it was stopped before the end (the
    pages read are cached, so the next job carries on)."""

    book: Book | None
    pages: tuple[int, ...]  # the pages read (0-based)
    unread: tuple[int, ...]  # pages (0-based) that couldn't be read in full or cleanly
    seconds: float  # reading this time (not an earlier job's)
    card: str  # the card's description, "" for the CPU
    warning: str | None = None  # why the card wasn't used, if it was wanted and didn't work
    # The pages as read, to read the book again with them (the AI layout pass does).
    scanned: ScannedText | None = None
    kept: tuple[int, ...] = ()  # pages (0-based) that kept the text they had (``old_text``)


class ScanControl:
    """Stop a scan from another thread (the window's Cancel): the page being read is dropped
    at once (the server is stopped), and the pages read so far stay cached."""

    def __init__(self) -> None:
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._server: LlamaServer | None = None

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> None:
        self._cancelled.set()
        with self._lock:
            server = self._server
        if server is not None:
            server.abort()

    def attach(self, server: LlamaServer | None) -> None:
        with self._lock:
            self._server = server
        if server is not None and self.cancelled:
            server.abort()


@dataclass(frozen=True, slots=True)
class Reading:
    """Where the pages are read, said once the model is loaded: ``card`` is the card's
    description (``""`` for the CPU), ``warning`` why the card isn't used when it was wanted,
    and ``seconds`` about how long the pages left take there."""

    card: str
    warning: str | None
    seconds: float


# Opens a block reader for the job and closes it after (a running llama-server, or a fake).
ReaderFactory = Callable[[], AbstractContextManager[BlockReader]]


@dataclass(slots=True)
class _Started:
    card: str = ""
    warning: str | None = None


CARD_FAILED_NOTE = (
    "The graphics card didn't work for reading the pages, so Tomecast reads them on the CPU."
)


@contextlib.contextmanager
def llama_reader(
    root: Path,
    *,
    use_gpu: bool,
    threads: int,
    control: ScanControl | None = None,
    started: _Started | None = None,
) -> Iterator[BlockReader]:
    """MiniCPM-OCR running in llama-server, on the card the voice engine would use if it's
    wanted and works, otherwise on the CPU; stopped on the way out.

    Raises:
        OcrUnavailable: if the files or llama.cpp aren't installed.
        LlamaServerError: if the server won't start even on the CPU.
    """
    from tomecast.llama_ocr import LlamaOcrReader, minicpm_ocr

    cancelled = (lambda: control.cancelled) if control is not None else None
    where = llamacpp.placement(root, use_gpu, cancelled)
    if where is None:
        raise OcrUnavailable("Reading scanned PDFs needs llama.cpp, which isn't installed yet")
    config = minicpm_ocr(root, where.executable, threads=threads, device=where.device)
    server = LlamaServer(config)
    if control is not None:
        control.attach(server)
    try:
        try:
            server.start()
        except LlamaServerError:
            if where.device is None or (control is not None and control.cancelled):
                raise
            # The card didn't take the model (out of memory, say): the same build on the CPU.
            server = LlamaServer(replace(config, gpu_layers=0, device=None))
            if control is not None:
                control.attach(server)
            server.start()
            if started is not None:
                started.warning = CARD_FAILED_NOTE
        else:
            if started is not None and where.device is not None:
                started.card = where.description
            elif started is not None:
                started.warning = where.reason  # the card was wanted: why it isn't used
        yield LlamaOcrReader(server)
    finally:
        if control is not None:
            control.attach(None)
        server.stop()


def _detector(root: Path, threads: int) -> Detector:
    """Docling Heron, the layout model.

    Raises:
        OcrUnavailable: if its file isn't downloaded or the ``layout`` extra isn't installed.
    """
    from tomecast.downloads import is_installed, local_path
    from tomecast.readers.heron import HeronModel, LayoutUnavailable

    if not is_installed(manifest.HERON_LAYOUT, root):
        raise OcrUnavailable(
            "Reading scanned PDFs needs the OCR add-on, which isn't downloaded yet"
        )
    try:
        return HeronModel(local_path(manifest.HERON_LAYOUT, root), threads=threads)
    except LayoutUnavailable as error:
        raise OcrUnavailable(f"Reading scanned PDFs needs the 'layout' extra: {error}") from error


def read_scan(
    path: Path,
    pages: Sequence[int],
    *,
    root: Path,
    use_gpu: bool = False,
    threads: int = 4,
    progress: Callable[[Progress], None] | None = None,
    control: ScanControl | None = None,
    on_reading: Callable[[Reading], None] | None = None,
    old_text: Collection[int] = (),
    detector: Detector | None = None,
    reader: ReaderFactory | None = None,
) -> ScanResult:
    """Read ``pages`` (0-based) of the PDF at ``path`` with OCR, then the whole book with
    them. ``progress`` is called once before the first page (with what the cache had) and
    after each page; ``on_reading`` once the model is loaded, with where it reads
    (:class:`Reading`: when the card was wanted and isn't used, why, and the time on the
    CPU). ``control`` can stop it (see :class:`ScanControl`). ``old_text`` are the pages that
    have text already, from an earlier OCR (:func:`look_through`). One that OCR reads nothing
    on, or clearly less than it has, keeps its old text, and the book's warnings name it.

    ``detector`` and ``reader`` stand in for Heron and the llama-server reader (tests).

    Raises:
        OcrUnavailable: if what OCR needs isn't installed.
        LlamaServerError: if llama-server fails (not after a Cancel: that returns).
        InvalidEbookError: if the PDF can't be read.
    """
    started = _Started()
    wanted = tuple(pages)
    key = cache_key(path, _settings())
    cache = OcrCache(cache_folder(root, key), key)
    timer = TimeLeft(seconds_per_page(threads=threads, gpu=use_gpu))
    position = {page: number for number, page in enumerate(wanted)}
    began = time.monotonic()

    def unread_so_far(results: dict[int, ScannedPage]) -> tuple[int, ...]:
        return tuple(sorted(position[page] for page, read in results.items() if read.problem))

    already = {page: cached for page in wanted if (cached := cache.get(page)) is not None}
    if progress is not None:
        progress(
            Progress(
                len(already),
                len(wanted),
                unread_so_far(already),
                timer.seconds(len(wanted) - len(already)),
            )
        )
    results: dict[int, ScannedPage] = dict(already)
    if len(already) < len(wanted):
        layout = detector if detector is not None else _detector(root, threads)
        opened = (
            reader()
            if reader is not None
            else llama_reader(
                root, use_gpu=use_gpu, threads=threads, control=control, started=started
            )
        )

        def report(done: int, total: int, seconds_left: float) -> None:
            if progress is not None:
                progress(Progress(done, total, unread_so_far(results), seconds_left))

        def collect(page: ScannedPage) -> None:
            results[page.page] = page

        try:
            with opened as block_reader:
                if started.warning is not None:  # the card was wanted, and the CPU reads
                    timer.per_page = seconds_per_page(threads=threads, gpu=False)
                if on_reading is not None:
                    left = timer.seconds(len(wanted) - len(already))
                    on_reading(Reading(started.card, started.warning, left))
                ocr_pages(
                    path,
                    wanted,
                    detector=layout,
                    reader=block_reader,
                    cache=cache,
                    progress=report,
                    stop=(lambda: control.cancelled) if control is not None else None,
                    time_left=timer,
                    on_page=collect,
                )
        except LlamaServerError:
            if control is None or not control.cancelled:
                raise
    seconds = time.monotonic() - began
    if len(results) < len(wanted) or (control is not None and control.cancelled):
        return ScanResult(None, wanted, (), seconds, started.card, started.warning)
    kept = _better_as_they_were(path, results, old_text)
    scanned = ScannedText(
        {page: read for page, read in results.items() if page not in kept}, accept_problems=True
    )
    stop = (lambda: control.cancelled) if control is not None else None
    try:
        book = with_scan_warnings(read_book(path, scanned=scanned, cancelled=stop), scanned, kept)
    except Cancelled:  # Cancel while the book itself was read: as a Cancel before
        return ScanResult(None, wanted, (), seconds, started.card, started.warning)
    unread = unread_pages(scanned)
    return ScanResult(book, wanted, unread, seconds, started.card, started.warning, scanned, kept)


def unread_pages(scanned: ScannedText) -> tuple[int, ...]:
    """The pages (0-based) that couldn't be read in full or cleanly: the model kept looping
    or stopping early on a box, or couldn't read printed lines the layout model left out of
    its boxes, or a layout box cut its lines short, so part of them was read apart from the
    rest, or it wrote formula markup that couldn't be turned into words."""
    return tuple(sorted(page for page, read in scanned.pages.items() if read.problem))


def layout_failed_pages(scanned: ScannedText) -> tuple[int, ...]:
    """The pages (0-based) the layout model failed on, so each was read as one block."""
    return tuple(sorted(page for page, read in scanned.pages.items() if read.layout_failed))


def with_scan_warnings(book: Book, scanned: ScannedText, kept: Sequence[int] = ()) -> Book:
    """``book``, read with ``scanned``, with the warnings for the pages that couldn't be read
    in full (:func:`unread_warning`), the pages read without their layout
    (:func:`layout_failed_warning`) and the pages that ``kept`` the text they had
    (:func:`kept_warning`), if there are any."""
    warnings: list[str] = []
    if unread := unread_pages(scanned):
        warnings.append(unread_warning(unread))
    if failed := layout_failed_pages(scanned):
        warnings.append(layout_failed_warning(failed))
    if kept:
        warnings.append(kept_warning(kept))
    return replace(book, warnings=(*book.warnings, *warnings)) if warnings else book


# --- What to say ------------------------------------------------------------------------------


def page_list(pages: Sequence[int]) -> str:
    """Pages (0-based) as people number them: "page 3", "pages 3, 5\u20138 and 12"."""
    return _page_list(pages)


def unread_warning(unread: Sequence[int]) -> str:
    """The book's warning for pages the model couldn't read in full or cleanly
    (:func:`unread_pages`): "3 scanned pages couldn't be read cleanly: 12, 96 and 97." (the
    done screen shows it in capitals)."""
    pages = _page_list(unread)
    numbers = pages.removeprefix("pages ").removeprefix("page ")
    if len(unread) == 1:
        return f"Scanned page {numbers} couldn't be read cleanly."
    return f"{len(unread)} scanned pages couldn't be read cleanly: {numbers}."


def layout_failed_warning(pages: Sequence[int]) -> str:
    """The book's warning for pages the layout model failed on: each was read as one block,
    so its columns, running heads or footnotes may be read out of place."""
    numbers = _page_list(pages).removeprefix("pages ").removeprefix("page ")
    if len(pages) == 1:
        return (
            f"Scanned page {numbers} was read as one block, as the layout model failed on it, "
            "so its text may be read out of order."
        )
    return (
        f"{len(pages)} scanned pages were read as one block each, as the layout model failed "
        f"on them, so their text may be read out of order: {numbers}."
    )


def kept_warning(pages: Sequence[int]) -> str:
    """The book's warning for pages read again that kept the text they had, as OCR read
    nothing on them, or clearly less (:data:`OLD_TEXT_SHARE`)."""
    return (
        f"OCR read less on {_page_list(pages)} than the text already in the PDF, so that text "
        "is read there."
    )


def unread_banner(unread: Sequence[int], total: int) -> str:
    """The window's banner for them, on the chapter list: "Tomecast couldn't read all of the
    text cleanly on 3 of the 192 pages (12, 96 and 97), so some of it may be missing or
    garbled. Every other page is here." """
    numbers = _page_list(unread).removeprefix("pages ").removeprefix("page ")
    count = len(unread)
    which = f"page {numbers}" if count == 1 else numbers
    return (
        f"Tomecast couldn't read all of the text cleanly on {count:,} of the {total:,} pages "
        f"({which}), so some of it may be missing or garbled. Every other page is here."
    )
