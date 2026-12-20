"""ConversionWorker: reads books, voices previews and converts them on one long-lived thread.

The window moves one :class:`ConversionWorker` to a ``QThread`` that it starts once and keeps
for its whole life. Jobs arrive through a queued signal and run one after another; results go
back only through signals, so the window never touches the worker's objects.

The voice engine is started *and* stopped on that thread. That matters: the engine is told to
stop when the thread that started it exits (see ``_stop_with_parent`` in
:mod:`tomecast.engines.audiocpp`), so it must be started from a thread that outlives it.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import http.client
import logging
import os
import shutil
import ssl
import tempfile
import threading
import time
import urllib.error
import wave
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from PySide6.QtCore import QObject, QThread, Signal, Slot

from tomecast import layout_pass, listen_back, ocr, voices
from tomecast.audio import concatenate_wavs, wav_info
from tomecast.book import Book
from tomecast.chunking import Chunk, CoverageError, chunk_paragraphs
from tomecast.cleanup import CleanupOptions, CleanupResult, clean
from tomecast.convert import (
    ConversionCancelled,
    ConversionControl,
    ConversionProgress,
    MissingAudioError,
    VoiceEngine,
    abort_of,
    audio_problem,
    convert_book,
    plan_chunks,
)
from tomecast.downloads import (
    PROVE_WAIT,
    ROLL_BACK_WAIT,
    UPDATE_FAILED_NOTE,
    Asset,
    Cancelled,
    DownloadError,
    IsCancelled,
    ProgressCallback,
    SelfCheck,
    VoiceCheck,
    build_in_use,
    is_usable,
    lost_card,
    mark_proven,
    needs_download,
    prepare,
    roll_back,
    run_builds,
    waiting_check,
)
from tomecast.engines import ming
from tomecast.engines.audiocpp import (
    AUDIOCPP_VULKAN,
    DEFAULT_VOICE,
    EXECUTABLE,
    EngineError,
    too_slow_on_the_cpu,
)
from tomecast.engines.llamacpp import LlamaServerError
from tomecast.gui.fixes import FixLists, ListFile
from tomecast.hardware import GpuDevice, list_devices, pick_device
from tomecast.manifest import LLAMACPP_ASSETS
from tomecast.names import Name, find_book_names
from tomecast.packaging import PackagingError, stretch_wav
from tomecast.pronunciations import (
    Pronunciations,
    book_list_path,
    global_list_path,
    load_for_book,
)
from tomecast.readers import InvalidEbookError, ScannedPdfError, naming_the_book, read_book
from tomecast.readers.heron import DEFAULT_THREADS as LAYOUT_THREADS
from tomecast.readers.heron import LayoutUnavailable
from tomecast.readers.pdf import NEEDS_OCR
from tomecast.readers.scanned import OcrUnavailable, ScannedText
from tomecast.speed import Speeds, probe
from tomecast.spoken_check import UncheckableTextError, not_the_builds_fault
from tomecast.textprep import TextPrep
from tomecast.workdirs import (
    WorkFolderBusy,
    exclusive,
    lost_progress_note,
    lost_progress_told,
    work_folder,
)

if TYPE_CHECKING:  # the AI pass is only loaded when it's turned on
    from tomecast.ai.cleanup_pass import ServerFactory
    from tomecast.ai.judge import JudgedBook

# Speed and time left are shown once this many chunks have been voiced in the current run.
MIN_VOICED_FOR_ESTIMATES = 5


class Engine(VoiceEngine, Protocol):
    """A voice engine the window can start, stop, and point at another voice or speed.

    audio.cpp takes the voice and speed with every request, so one running server can voice
    previews in any voice without reloading the model.
    """

    voice: str
    speed: float
    device_label: str  # after start(): what is in use, "CPU" or the card's short name
    gpu_description: str  # after start(): the card's full description, or "" on the CPU
    # after start(): why the CPU is used when the card was wanted. Also set partway through
    # a book, when the engine carries on on the CPU: the card ran out of memory or was lost,
    # or a crash restart came back off the card.
    warning: str | None
    # after start(): the card was wanted, but the CPU is used because it didn't work (since
    # the start, or since the card ran out of memory or was lost partway), so the run doesn't
    # prove a graphics-card build. Not set when there's no usable card at all.
    fell_back: bool
    # the card ran out of memory (as the engine started, or partway): other programs were
    # using it, so a failure in this run is never blamed on the build
    out_of_memory: bool
    # the card was lost (reset by its driver, or the driver crashed) as the engine started or
    # partway: a failure in this run is never blamed on the build either, but the run counts
    # towards rolling a just-switched build back (downloads.lost_card, #86)
    device_lost: bool

    @property
    def threads(self) -> int:
        """The CPU threads it voices with, decided when it's made (and kept on the CPU)."""
        ...

    def pin_builds(self, builds: Mapping[str, Path]) -> None:
        """Run exactly these engine builds (``Prepared.builds``): the work folder is keyed by
        them, so crash restarts must not pick up another."""
        ...

    def proves(self, builds: Mapping[str, Path]) -> dict[str, Path]:
        """Which of ``builds`` a finished book proves: all, or all but the engine build after
        falling back from the card (see :meth:`AutoKokoro.proves`)."""
        ...

    def start(self) -> None: ...

    def close(self) -> None: ...


# Previews never download, and the premium voice is only voiced on the graphics card.
PREMIUM_PREVIEW_NOTE = (
    "The premium voice downloads once, when you start converting a book with it on the "
    "graphics card. Previews work after that."
)

# (data folder, voice, speed, use the graphics card if possible)
EngineFactory = Callable[[Path, str, float, bool], Engine]
# (voice, use the graphics card) -> the files that choice needs installed
AssetsFor = Callable[[str, bool], Sequence[Asset]]
# (data folder, has the user stopped?) -> the graphics cards the installed Vulkan build sees:
# [] for none, None if there's no such build or it didn't answer
DeviceScanner = Callable[[Path, IsCancelled], list[GpuDevice] | None]
# (data folder, look at the graphics card too, has the user stopped?, the cards the scanner
# found) -> the speeds measured (or remembered) there
SpeedProbe = Callable[[Path, bool, IsCancelled, list[GpuDevice] | None], Speeds]
# (data folder, use the graphics card, has the user stopped?) -> the checks a new engine build
# must pass (one per voice that uses it)
SelfCheckFor = Callable[[Path, bool, IsCancelled], SelfCheck | Sequence[VoiceCheck]]


def kokoro_engine(root: Path, voice: str, speed: float, use_gpu: bool) -> Engine:
    """The real engine: Kokoro through audio.cpp, with its files under ``root`` (or Ming, for
    a premium voice, made where every engine is: :func:`tomecast.voices.make_engine`). It uses
    the graphics card when asked to and able, and falls back to the CPU."""
    return voices.make_engine(root, voice, speed=speed, use_gpu=use_gpu)


def scan_devices(root: Path, cancelled: IsCancelled) -> list[GpuDevice] | None:
    """The graphics cards the installed graphics-card engine build sees (``None`` if there's
    no such build, or it didn't answer). It never downloads."""
    build = build_in_use(AUDIOCPP_VULKAN, root)
    return list_devices(build / EXECUTABLE, cancelled=cancelled) if build else None


def probe_speeds(
    root: Path, gpu: bool, cancelled: IsCancelled, devices: list[GpuDevice] | None
) -> Speeds:
    """The real speed probe: the CPU's speed, and the card's with ``gpu`` (on the cards the
    scan found, so they aren't listed twice), measured once per engine build and device (a
    few seconds each) and remembered after that."""
    return probe(root, gpu=gpu, cancelled=cancelled, devices=devices, listed=gpu)


def voice_checks(root: Path, voice: str, use_gpu: bool, cancelled: IsCancelled) -> list[VoiceCheck]:
    """The real self-checks for a run with ``voice``: its own voice's, plus every other
    installed voice that runs on the same engine builds (:func:`tomecast.voices.voice_checks`).
    So a premium-only install never runs Kokoro's check without Kokoro's model."""
    return voices.voice_checks(root, voice, use_gpu, cancelled)


class TimedControl(ConversionControl):
    """A :class:`ConversionControl` that also counts the time the conversion spent paused,
    so speed and time-left estimates leave pauses out."""

    def __init__(self) -> None:
        super().__init__()
        self._paused_seconds = 0.0
        self._holding = threading.Event()

    @property
    def paused_seconds(self) -> float:
        return self._paused_seconds

    @property
    def holding(self) -> bool:
        """True while the conversion is waiting at a checkpoint because it's paused."""
        return self._holding.is_set()

    def checkpoint(self) -> None:
        if self.paused:
            self._holding.set()
        started = time.monotonic()
        try:
            super().checkpoint()
        finally:
            self._holding.clear()
            self._paused_seconds += time.monotonic() - started


# --- Jobs (window → worker) ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReadJob:
    """Read a book, and clean it with the window's switches (``options``)."""

    job: int
    path: Path
    options: CleanupOptions = field(default_factory=CleanupOptions)
    # Set by Back to the drop screen and by opening another book: a PDF's read stops before
    # its next page, and nothing is sent back. Closing the window stops it too.
    stop: threading.Event = field(default_factory=threading.Event)
    # Where OCR would read a scan's pages, for the time the question gives: on the graphics
    # card (if it's there and switched on), or the CPU with this many threads.
    use_gpu: bool = False
    threads: int = 4


@dataclass(frozen=True, slots=True)
class OcrJob:
    """Read a scan's pages with the OCR add-on, then the book (Read the pages was pressed:
    that's the consent to download it). ``control`` stops it (Cancel)."""

    job: int
    offer: ocr.Offer
    control: ocr.ScanControl
    use_gpu: bool = False
    threads: int = 4
    # The window's switches when Read the pages was pressed: the book is cleaned with them
    # once it's read, as a ReadJob's is.
    options: CleanupOptions = field(default_factory=CleanupOptions)


@dataclass(frozen=True, slots=True)
class ScanJob:
    """Look for the graphics card (when its engine is installed) to show its name, and find
    out how fast this computer voices (remembered, or measured once with what's installed)."""

    job: int
    gpu: bool = False  # a graphics driver is there, so look at the card too


@dataclass(frozen=True, slots=True)
class PreviewJob:
    job: int
    text: str
    voice: str
    speed: float
    output: Path  # where the finished WAV goes (it's cached there)
    use_gpu: bool = False


@dataclass(frozen=True, slots=True)
class LayoutJob:
    """Read a PDF again with the AI layout pass (issue #12), downloading its model first if
    it's missing: ticking "Read complex layouts with AI" is the asking."""

    job: int
    path: Path
    stop: threading.Event  # set by Stop (or by opening another book): stops before the next page
    threads: int = LAYOUT_THREADS
    scanned: ScannedText | None = None  # the pages OCR read, for a book read with it


@dataclass(frozen=True, slots=True)
class ConvertJob:
    job: int
    book: Book  # the whole book, so chunk IDs match a run from the command line
    chapters: tuple[int, ...]  # indices into book.chapters to convert
    book_path: Path  # the book file, which keys the resume folder
    output: Path  # the wanted name; the book may land at "name (2).m4b" if it's taken
    voice: str
    speed: float
    control: TimedControl
    use_gpu: bool = False
    format: Literal["m4b", "mp3"] = "m4b"  # "mp3": ``output`` is a folder of MP3 files
    # The pronunciation fixes to use. None: read the lists on the worker (load_for_book), as
    # the command line does. The window passes its own only when a change couldn't be saved.
    fixes: Pronunciations | None = None
    # The CPU's speed as the window knows it (the speed test, or a conversion), for the time
    # left if the book moves from the graphics card to the CPU partway.
    cpu_speedup: float | None = None


@dataclass(frozen=True, slots=True)
class AiCleanupJob:
    """Run the AI cleanup pass ("Tidy up with AI") over the book as read."""

    job: int
    book: Book
    consented: bool  # the user chose "Download and tidy up": its files may be downloaded
    cancel: threading.Event  # set by Stop (and when the window closes)
    use_gpu: bool = False  # "Use graphics card" is on: the pass runs on the card if it can


@dataclass(frozen=True, slots=True)
class AiRestoreJob:
    """Make the judged book again with the dropped lines at ``places`` put back."""

    job: int
    judged: JudgedBook
    places: frozenset[tuple[int, int]]


Job = ReadJob | ScanJob | PreviewJob | LayoutJob | ConvertJob | OcrJob | AiCleanupJob | AiRestoreJob


# --- Results (worker → window) ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BookRead:
    """A book as read, the names its Names screen lists, its pronunciation lists, and the
    book cleaned with the switches the read job asked for."""

    book: Book
    names: tuple[Name, ...] = ()  # find_book_names(), most frequent first
    fixes: FixLists | None = None  # handed over to the window, which owns it from then on
    cleaned: CleanupResult | None = None  # ``book`` cleaned with ``cleaned_with``
    cleaned_with: CleanupOptions | None = None
    # For the banner over the chapters: scanned pages the OCR model couldn't read in full, the
    # card that didn't work for it, or a PDF's pages that are pictures, left out ("" for
    # nothing to say).
    notice: str = ""
    scanned: ScannedText | None = None  # the pages OCR read, if it read any


@dataclass(frozen=True, slots=True)
class LayoutUpdate:
    """How far the AI layout pass has got: the download first (if the model is missing), then
    the pages."""

    pages_done: int
    pages: int
    seconds_left: float | None = None  # once measurable
    downloaded: int | None = None  # bytes of the model so far, while it downloads
    download_size: int = 0


@dataclass(frozen=True, slots=True)
class LayoutRead:
    """A PDF read with the AI layout pass, and the names its Names screen lists."""

    result: layout_pass.LayoutResult
    names: tuple[Name, ...] = ()  # find_book_names() on the book as the pass read it


@dataclass(frozen=True, slots=True)
class AiUpdate:
    """The AI pass's progress: downloading its files (``percent`` of ``total_bytes``), or
    judging (``done`` of ``total`` chapters)."""

    stage: Literal["downloading", "judging"]
    done: int = 0
    total: int = 0
    percent: int = 0
    total_bytes: int = 0


@dataclass(frozen=True, slots=True)
class ConvertUpdate:
    """Progress, with the speed measured on the worker."""

    chunks_done: int
    chunks_total: int
    chapter_index: int  # into the converted book's chapters
    now_speaking: str
    stage: str  # "voicing" or "packaging"
    speedup: float | None  # audio made ÷ time taken, once measurable
    seconds_left: float | None  # once measurable


@dataclass(frozen=True, slots=True)
class ConvertResult:
    output: Path
    audio_seconds: float
    chapters: int
    size_bytes: int
    seconds_taken: float  # from the engine starting to the file being written, minus pauses
    warnings: tuple[str, ...]
    speedup: float | None


def _size_of(output: Path) -> int:
    """The size of the audiobook file, or of all the files in the MP3 folder."""
    if output.is_dir():
        return sum(p.stat().st_size for p in output.iterdir() if p.is_file())
    return output.stat().st_size


class _Meter:
    """Wraps the engine to measure how fast it voices in this run (reused chunks don't count).

    If the engine moves to the CPU partway (the graphics card ran out of memory or was lost,
    or a crash restart came back off the card), it calls ``on_fallback`` once and measures
    again from the next piece: the card's speed says nothing
    about the CPU's. Until the CPU has voiced enough to measure, the speed is
    ``cpu_speedup`` (from the speed test), if it's known.
    """

    def __init__(
        self,
        engine: Engine,
        control: TimedControl,
        chunks: Sequence[Chunk],
        *,
        cpu_speedup: float | None = None,
        on_fallback: Callable[[], None] | None = None,
    ):
        self._engine = engine
        self._control = control
        self._chars_before = [0]
        for chunk in chunks:
            self._chars_before.append(self._chars_before[-1] + len(chunk.text))
        self.voiced = 0
        self._voiced_chars = 0
        self._audio_seconds = 0.0
        self._started: float | None = None
        self._paused_before = 0.0
        self._voicing_seconds = 0.0  # see _elapsed
        self._cpu_speedup = cpu_speedup
        self._on_fallback = on_fallback
        self._expected: float | None = None  # the speed to show until it's measured again
        self._audio_per_char = 0.0  # seconds of audio per character, kept across a restart

    @property
    def label(self) -> str:
        return self._engine.label

    @property
    def max_chars(self) -> int:
        return self._engine.max_chars

    @property
    def sample_rate(self) -> int:
        return self._engine.sample_rate

    # convert_book reads these from what it's given (this wrapper), so they're passed on:
    # without them a book above 1.5x lost its time-stretch and came out at the voice's 1.5x.

    @property
    def voice_speed(self) -> float:
        """The speed the voice itself speaks at, which the length check allows for."""
        return float(getattr(self._engine, "voice_speed", 1.0))

    @property
    def tempo(self) -> float:
        """The time-stretch the packager applies to the whole book."""
        return float(getattr(self._engine, "tempo", 1.0))

    def abort(self) -> None:
        """Stop the engine's request in flight (the window's Cancel: see
        :meth:`ConversionControl.abort_on_cancel`)."""
        if (abort := abort_of(self._engine)) is not None:
            abort()

    def synthesize(self, text: str, output: Path) -> None:
        if self._started is None:
            self._started = time.monotonic()
            self._paused_before = self._control.paused_seconds
        on_the_card = not self._engine.fell_back
        try:
            self._engine.synthesize(text, output)
            self.voiced += 1
            self._voiced_chars += len(text)
            with contextlib.suppress(wave.Error, EOFError, OSError):
                self._audio_seconds += wav_info(output).seconds
            paused = self._control.paused_seconds - self._paused_before
            self._voicing_seconds = time.monotonic() - self._started - paused
        finally:
            # Moved to the CPU during this call: said even if the CPU's first try then failed
            # (the retry would find it on the CPU already, and nobody would know it moved).
            if on_the_card and self._engine.fell_back:
                self._restart()
                if self._on_fallback is not None:
                    self._on_fallback()

    def _restart(self) -> None:
        if self._voiced_chars and self._audio_seconds > 0:
            self._audio_per_char = self._audio_seconds / self._voiced_chars
        self.voiced = self._voiced_chars = 0
        self._audio_seconds = self._voicing_seconds = 0.0
        self._started = None
        self._expected = self._cpu_speedup

    def _elapsed(self) -> float:
        """The time this run spent voicing: from the start of the first piece it voiced to
        the end of the last one, minus pauses. Packaging comes after the last piece, so it
        never counts (minutes for a long book, which would swamp a resumed book's few new
        pieces): the speed is the voice's, as the speed test measures it."""
        return self._voicing_seconds

    def _measured(self) -> bool:
        return (
            self.voiced >= MIN_VOICED_FOR_ESTIMATES
            and self._elapsed() > 0
            and self._audio_seconds > 0
            and self._voiced_chars > 0
        )

    def speedup(self) -> float | None:
        if self._measured():
            return self._audio_seconds / self._elapsed()
        return self._expected

    def seconds_left(self, chunks_done: int) -> float | None:
        """The rest of the text's audio (estimated from the audio made per character so far),
        divided by the measured speed (or, just after moving to the CPU, the CPU's speed from
        the speed test)."""
        done = min(chunks_done, len(self._chars_before) - 1)
        remaining_chars = self._chars_before[-1] - self._chars_before[done]
        if self._measured():
            return remaining_chars * self._elapsed() / self._voiced_chars
        if self._expected and self._audio_per_char:
            return remaining_chars * self._audio_per_char / self._expected
        return None


# How an error's first line leads in to the log lines after it (the engines', ffmpeg's).
_LOG_LEAD_INS = ("Its log:", "Its last lines of output:")


def _as_sentence(message: str, *, capitalize: bool = True) -> str:
    """Error messages from the engine start in lower case; the banner shows sentences.

    Messages that start with a file name keep it as it is (``capitalize=False``).

    A message of more than one line (the engine's "... Its log:" and its last lines) shows
    only its first line, as a sentence; the whole message goes to the log on stderr, so the
    banner stays a sentence tall and its Dismiss button stays in the window.
    """
    message = message.strip()
    first, newline, _ = message.partition("\n")
    if newline:
        _log.error("%s", message)
        first = first.strip()
        shown = first
        for lead_in in _LOG_LEAD_INS:
            shown = shown.removesuffix(lead_in).rstrip()
        message = shown.removesuffix(":").rstrip() or first
    if capitalize and message and message[0].islower():
        message = message[0].upper() + message[1:]
    if message and message[-1] not in ".!?:)\n":
        message += "."
    return message


def _unreadable_book(message: str, name: str) -> str:
    """The banner's sentence for a book that can't be read (``name`` is the file's name).

    Readers' messages mostly start with the file's name ("alice.epub isn't an EPUB: …"), which
    keeps its case. One that names it later ("page 3 of book.pdf …") starts with a capital, and
    one that doesn't name it at all (about a file inside an EPUB, say) gets "Couldn't read
    alice.epub:" first, as on the command line (:func:`~tomecast.readers.naming_the_book`).
    """
    message = naming_the_book(message, name)
    return _as_sentence(message, capitalize=not message.startswith(name))


def megabytes(size: int) -> str:
    return "<1 MB" if size < 1_000_000 else f"{size / 1_000_000:,.0f} MB"


def gigabytes(size: int) -> str:
    return megabytes(size) if size < 1_000_000_000 else f"{size / 1_000_000_000:,.1f} GB"


class ConversionWorker(QObject):
    """Runs jobs one at a time on its thread and reports through signals (all queued)."""

    bookRead = Signal(int, object)  # job, BookRead
    previewReady = Signal(int, str)  # job, path of the WAV to play
    stageChanged = Signal(int, str)  # job, "downloading" or "starting"
    downloadProgress = Signal(int, str)  # job, the label to show
    progressed = Signal(int, object)  # job, ConvertUpdate
    converted = Signal(int, object)  # job, ConvertResult
    cancelled = Signal(int)  # job
    failed = Signal(int, str)  # job, message for the error banner
    # A sentence for the banner while the book goes on: the engine moved from the graphics
    # card to the CPU (it ran out of memory or was lost, or a crash restart came back off it),
    # and uses the threads it was given when it was made.
    noticed = Signal(int, str, int)  # job, the sentence, the CPU threads the engine uses
    # The book's language sent it to another voice than the one chosen (voices.route): the
    # voice that reads it, so the speed it measures is filed under that voice's engine.
    routed = Signal(int, str)  # job, the voice
    # The graphics card's description ("" for the CPU), and whether the card was looked for
    # (or the engine asked for it): an engine started on the CPU because the card is switched
    # off says nothing about the card.
    deviceChosen = Signal(str, bool)
    speedsKnown = Signal(object)  # Speeds, from the start-up scan
    layoutProgress = Signal(int, object)  # job, LayoutUpdate
    layoutRead = Signal(int, object)  # job, LayoutRead
    aiProgressed = Signal(int, object)  # job, AiUpdate
    # job, the PassResult, or None if it was stopped while downloading or installing
    aiFinished = Signal(int, object)
    aiRestored = Signal(int, object)  # job, the JudgedBook made again
    # The book is a scan: what reading its pages with OCR takes here.
    scanFound = Signal(int, object)  # job, ocr.Offer
    scanProgress = Signal(int, object)  # job, ocr.Progress

    def __init__(
        self,
        *,
        engine_factory: EngineFactory,
        assets: AssetsFor,
        data_root: Path,
        system_check: Callable[[], None],
        device_scanner: DeviceScanner = scan_devices,
        speed_probe: SpeedProbe = probe_speeds,
        engine_check: SelfCheckFor | None = None,
        make_layout: layout_pass.LayoutFactory = layout_pass.default_layout,
        ai_server: ServerFactory | None = None,
    ) -> None:
        super().__init__()
        self._ai_server = ai_server  # None: llama-server (a stand-in in the tests)
        self._engine_factory = engine_factory
        self._make_layout = make_layout
        self._assets_for = assets
        self._root = data_root
        self._system_check = system_check
        self._device_scanner = device_scanner
        self._speed_probe = speed_probe
        self._self_check = engine_check  # None: the real checks, for the job's own voice
        self._stopping = threading.Event()
        # Per (voice engine, "use the graphics card"): prepared, and some build of each file
        # is there (previews). Kokoro and Ming need different files.
        self._assets_ready: dict[tuple[str, bool], bool] = {}
        self._assets_usable: dict[tuple[str, bool], bool] = {}
        self._preview_engine: Engine | None = None
        self._preview_gpu = False
        self._preview_kind = ""  # which engine the preview engine is: "kokoro" or "ming"

    def stop(self) -> None:
        """Skip every job that hasn't started yet. Safe to call from any thread."""
        self._stopping.set()

    @Slot(object)
    def run(self, job: Job) -> None:
        """Run one job (called through a queued connection, so on the worker's thread)."""
        if self._stopping.is_set():
            return
        try:
            if isinstance(job, ReadJob):
                self._read(job)
            elif isinstance(job, ScanJob):
                self._scan(job)
            elif isinstance(job, PreviewJob):
                self._preview(job)
            elif isinstance(job, LayoutJob):
                self._layout(job)
            elif isinstance(job, AiCleanupJob):
                self._ai_cleanup(job)
            elif isinstance(job, AiRestoreJob):
                self.aiRestored.emit(job.job, job.judged.restore(job.places))
            elif isinstance(job, OcrJob):
                self._ocr(job)
            else:
                self._convert(job)
        except Exception as error:  # the worker must outlive any bug in a job
            self.failed.emit(job.job, f"Something went wrong: {error}")

    @Slot()
    def shutdown(self) -> None:
        """Stop the preview engine and end the worker's thread (on that thread)."""
        self._close_preview_engine()
        thread = QThread.currentThread()
        if thread is not None:
            thread.quit()

    @Slot()
    def leave_card(self) -> None:
        """The window's "Use graphics card" was switched off: stop a preview engine started on
        the card, so it doesn't hold the card's memory until the next preview (on the worker's
        thread, after the job in hand, which may be a preview starting one)."""
        if self._preview_gpu:
            self._close_preview_engine()

    # --- The AI cleanup pass --------------------------------------------------------------

    def _ai_cleanup(self, job: AiCleanupJob) -> None:
        """Download the pass's files (only if the user agreed), start the model, judge the
        book and stop the model (:func:`tomecast.ai.cleanup_pass.run_pass`). It never fails:
        what went wrong is the result's note."""
        from tomecast.ai import cleanup_pass  # only loaded when the pass is turned on
        from tomecast.ai.judge import judged_lines

        self._close_preview_engine()  # one model in memory at a time
        missing: list[Asset] = []

        def consent(assets: Sequence[Asset], updates: bool) -> bool:
            missing[:] = assets
            # Once its model is here, the llama.cpp build the pass needs (the card's, say) is
            # downloaded as the voice's builds are, without asking again.
            return job.consented or all(asset in LLAMACPP_ASSETS for asset in assets)

        def on_download(asset: Asset, number: int, count: int) -> ProgressCallback:
            total = sum(item.size for item in missing) or asset.size
            before = sum(item.size for item in missing[: number - 1])

            def report(done: int, size: int) -> None:
                percent = min(100, (before + done) * 100 // total)
                self.aiProgressed.emit(
                    job.job, AiUpdate("downloading", percent=percent, total_bytes=total)
                )

            return report

        def progress(done: int, total: int) -> None:
            self.aiProgressed.emit(job.job, AiUpdate("judging", done, total))

        def cancelled() -> bool:
            return job.cancel.is_set() or self._stopping.is_set()

        try:
            result = cleanup_pass.run_pass(
                job.book,
                self._root,
                consent=consent,
                on_download=on_download,
                progress=progress,
                cancelled=cancelled,
                on_start=lambda: progress(0, len(judged_lines(job.book))),
                server=self._ai_server,
                use_gpu=job.use_gpu,
            )
        except Cancelled:
            result = None
        self.aiFinished.emit(job.job, result)

    # --- Start-up scan --------------------------------------------------------------------

    def _scan(self, job: ScanJob) -> None:
        devices = self._device_scanner(self._root, self._stopping.is_set) if job.gpu else None
        if job.gpu:
            device = pick_device(devices or [])
            self.deviceChosen.emit(device.description if device else "", True)
        self._close_preview_engine()  # one model in memory at a time
        try:
            speeds = self._speed_probe(self._root, job.gpu, self._stopping.is_set, devices)
        except Cancelled:
            return  # the window is closing
        self.speedsKnown.emit(speeds)

    # --- Reading a book ------------------------------------------------------------------

    def _read(self, job: ReadJob) -> None:
        def cancelled() -> bool:
            return job.stop.is_set() or self._stopping.is_set()

        try:
            book = read_book(job.path, cancelled=cancelled)
        except ScannedPdfError as error:
            if not cancelled():  # the window no longer waits for this book
                self._offer_ocr(job, error)
            return
        except InvalidEbookError as error:
            self.failed.emit(job.job, _unreadable_book(str(error), job.path.name))
            return
        except Cancelled:
            return  # the window no longer waits for this book
        except OSError as error:
            self.failed.emit(job.job, f"Couldn't open {job.path.name}: {error.strerror or error}.")
            return
        # A PDF's pages that are pictures, left out, are named in the banner over the
        # chapters too (and in Done's notes, as the book's warnings).
        notice = " ".join(warning for warning in book.warnings if warning.endswith(NEEDS_OCR))
        self.bookRead.emit(job.job, self._book_read(book, job.path, job.options, notice))

    def _book_read(
        self,
        book: Book,
        path: Path,
        options: CleanupOptions,
        notice: str = "",
        scanned: ScannedText | None = None,
    ) -> BookRead:
        """The book cleaned with the window's switches (``options``), which the chapter list
        shows, and the names in it (as `tomecast names` lists them, without leaving out the
        ones that have a fix, since the Names screen shows and edits those), worked out here
        once, so the window doesn't clean the book again. The two lists are read here too, so
        the window never waits on the disk. Used for a book read as usual and for a scan's
        pages read with OCR."""
        cleaned = clean(book, options)
        names = tuple(find_book_names(book, cleaned=cleaned))
        fixes = FixLists(
            ListFile.read(book_list_path(path)), ListFile.read(global_list_path(self._root))
        )
        return BookRead(book, names, fixes, cleaned, options, notice, scanned)

    # --- Reading a scan's pages (the OCR add-on) -------------------------------------------

    def _offer_ocr(self, job: ReadJob, scan: ScannedPdfError) -> None:
        """Say what reading the scan takes here (the window asks before anything else)."""
        try:
            offer = ocr.make_offer(
                job.path,
                scan.pages,
                scan.page_count,
                root=self._root,
                use_gpu=job.use_gpu,
                threads=job.threads,
            )
        except OSError as error:
            self.failed.emit(job.job, f"Couldn't open {job.path.name}: {error.strerror or error}.")
            return
        self.scanFound.emit(job.job, offer)

    def _ocr(self, job: OcrJob) -> None:
        """Download the add-on if it's missing, read the pages (each saved as it's read), then
        the book. Cancel (or closing the window) stops it at once; the pages read are kept."""
        self._close_preview_engine()  # one model in memory at a time
        offer = job.offer

        def cancelled() -> bool:
            return job.control.cancelled or self._stopping.is_set()

        try:
            ocr.prepare(
                self._root,
                job.use_gpu,
                consent=lambda missing, updates: True,  # Read the pages was the consent
                on_download=self._ocr_download_reporter(job, cancelled),
                cancelled=cancelled,
            )
            result = ocr.read_scan(
                offer.path,
                offer.pages,
                root=self._root,
                use_gpu=job.use_gpu,
                threads=job.threads,
                progress=lambda step: self.scanProgress.emit(job.job, step),
                control=job.control,
            )
        except Cancelled:
            self.cancelled.emit(job.job)
            return
        except (OcrUnavailable, LlamaServerError, DownloadError, InvalidEbookError) as error:
            if cancelled():  # the server was stopped by Cancel, or by closing the window
                self.cancelled.emit(job.job)
                return
            message = failure_sentence(error, offer.path.parent, self._root, again=READ_AGAIN)
            if isinstance(error, LlamaServerError):
                message += " The pages read so far are saved."
            self.failed.emit(job.job, message)
            return
        except OSError as error:
            if _disk_full(error) is not None:
                message = failure_sentence(error, offer.path.parent, self._root, again=READ_AGAIN)
            else:
                message = f"Couldn't read the pages: {error.strerror or error}."
            self.failed.emit(job.job, message)
            return
        if result.book is None:
            self.cancelled.emit(job.job)
            return
        notes = []
        if result.unread:
            notes.append(ocr.unread_banner(result.unread, offer.page_count))
        if result.warning:
            notes.append(result.warning)
        read = self._book_read(
            result.book, offer.path, job.options, " ".join(notes), result.scanned
        )
        self.bookRead.emit(job.job, read)

    def _ocr_download_reporter(
        self, job: OcrJob, cancelled: IsCancelled
    ) -> Callable[[Asset, int, int], ProgressCallback]:
        """Shows the add-on's download as one: "DOWNLOADING THE OCR MODEL ONCE · 45% OF
        1.9 GB" (the title, before page 1)."""
        total = max(1, ocr.download_size(self._root, job.use_gpu))
        finished = 0  # bytes of the files downloaded already
        current = 0
        shown = -1

        def on_download(asset: Asset, number: int, count: int) -> ProgressCallback:
            nonlocal finished, current
            finished += current
            current = asset.size

            def show(done: int, size: int) -> None:
                nonlocal shown
                if cancelled():
                    raise Cancelled  # stops the download; nothing half-done is kept
                percent = min(100, 100 * (finished + done) // total)
                if percent != shown:
                    shown = percent
                    label = f"DOWNLOADING THE OCR MODEL ONCE · {percent}% OF {gigabytes(total)}"
                    self.downloadProgress.emit(job.job, label)

            show(0, asset.size)
            return show

        return on_download

    # --- The AI layout pass (PDFs) -------------------------------------------------------

    def _layout(self, job: LayoutJob) -> None:
        """Download the layout model if it's missing, then read the PDF again with the pass,
        reporting each page. Stop (``job.stop``) or closing the window ends it before the
        next page, or mid-download, and nothing is sent back."""

        def cancelled() -> bool:
            return job.stop.is_set() or self._stopping.is_set()

        pages = layout_pass.page_count(job.path)

        def on_download(asset: Asset, number: int, count: int) -> ProgressCallback:
            shown = -1

            def show(done: int, total: int) -> None:
                nonlocal shown
                if cancelled():
                    raise Cancelled  # stops the download; nothing half-done is kept
                percent = min(100, 100 * done // total) if total else 100
                if percent != shown:  # the label changes once per percent
                    shown = percent
                    self.layoutProgress.emit(job.job, LayoutUpdate(0, pages, None, done, total))

            show(0, asset.size)
            return show

        def on_page(done: int, total: int, seconds_left: float | None) -> None:
            self.layoutProgress.emit(job.job, LayoutUpdate(done, total, seconds_left))

        try:
            self.layoutProgress.emit(job.job, LayoutUpdate(0, pages))
            layout_pass.download(self._root, on_download=on_download, cancelled=cancelled)
            # The label goes from the download to the pages while the model loads.
            self.layoutProgress.emit(job.job, LayoutUpdate(0, pages))
            result = layout_pass.read_with_layout(
                job.path,
                self._root,
                threads=job.threads,
                on_page=on_page,
                cancelled=cancelled,
                make_layout=self._make_layout,
                scanned=job.scanned,
            )
            if job.scanned is not None:  # the pages OCR read only in part are named again
                result = replace(result, book=ocr.with_scan_warnings(result.book, job.scanned))
        except Cancelled:
            return  # the window has already put the switch back
        except (LayoutUnavailable, DownloadError) as error:
            # A full disk or a download that couldn't connect gets the plain sentence.
            sentence = failure_sentence(error, job.path.parent, self._root, again=LAYOUT_AGAIN)
            self.failed.emit(job.job, sentence)
            return
        except InvalidEbookError as error:
            self.failed.emit(job.job, _as_sentence(str(error), capitalize=False))
            return
        except OSError as error:
            self.failed.emit(job.job, f"Couldn't open {job.path.name}: {error.strerror or error}.")
            return
        self.layoutRead.emit(job.job, LayoutRead(result, tuple(find_book_names(result.book))))

    # --- Voice preview -------------------------------------------------------------------

    def _preview(self, job: PreviewJob) -> None:
        try:
            self._system_check()
            # Use the graphics card's engine for the preview only if it's installed already
            # (previews never download); otherwise the CPU engine will do.
            if ming.is_ming_voice(job.voice) and not (
                job.use_gpu and self._have_usable(True, job.voice)
            ):
                self.failed.emit(job.job, PREMIUM_PREVIEW_NOTE)
                return
            use_gpu = job.use_gpu and self._have_usable(True, job.voice)
            if not use_gpu and not self._have_usable(False, job.voice):
                self.failed.emit(
                    job.job,
                    "The voice model downloads once, when you start converting a book. "
                    "Previews work after that.",
                )
                return
            engine = self._preview_engine_for(job.voice, job.speed, use_gpu)
            on_the_card = not engine.fell_back
            try:
                self._voice_text(engine, job.text, job.output)
            finally:
                if on_the_card and engine.fell_back:
                    # The preview moved to the CPU (the card ran out of memory or was lost, or
                    # a crash restart came back off it): the hardware label says so now, not
                    # at the next conversion.
                    self.deviceChosen.emit(engine.gpu_description, use_gpu)
        except (
            EngineError,
            MissingAudioError,
            CoverageError,
            PackagingError,
            OSError,
            wave.Error,
            ming.CardStopped,
        ) as error:
            self._close_preview_engine()  # start afresh next time
            self.failed.emit(job.job, _as_sentence(f"The preview failed: {error}"))
            return
        self.previewReady.emit(job.job, str(job.output))

    def _preview_engine_for(self, voice: str, speed: float, use_gpu: bool) -> Engine:
        kind = voices.engine_of(voice)
        if self._preview_engine is not None and (
            use_gpu != self._preview_gpu or kind != self._preview_kind
        ):
            self._close_preview_engine()  # the choice changed: start on the other hardware
        if self._preview_engine is None:
            engine = self._engine_factory(self._root, voice, speed, use_gpu)
            if isinstance(engine, ming.AutoMing):
                engine.if_card_fails = "stop"  # a premium preview never turns into Kokoro
            engine.start()
            self._preview_engine = engine
            self._preview_gpu = use_gpu
            self._preview_kind = kind
            self.deviceChosen.emit(engine.gpu_description, use_gpu)
        self._preview_engine.voice = voice
        self._preview_engine.speed = speed
        return self._preview_engine

    def _voice_text(self, engine: VoiceEngine, text: str, output: Path) -> None:
        """Voice ``text`` in engine-sized chunks (never all at once) and join them."""
        chunks = [c for c in chunk_paragraphs(0, (text,), engine.max_chars) if c.speakable]
        if not chunks:
            raise MissingAudioError("there's no text to preview")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".preview-") as tmp:
            parts = []
            for index, chunk in enumerate(chunks):
                part = Path(tmp) / f"{index}.wav"
                engine.synthesize(chunk.text, part)
                if problem := audio_problem(part, chunk.text, getattr(engine, "voice_speed", 1.0)):
                    raise MissingAudioError(problem)
                parts.append(part)
            joined = Path(tmp) / "preview.wav"
            concatenate_wavs(parts, joined, gap_seconds=0.3)
            tempo = getattr(engine, "tempo", 1.0)
            if tempo != 1.0:  # the same time-stretch the audiobook gets
                stretched = Path(tmp) / "stretched.wav"
                stretch_wav(joined, stretched, tempo)
                joined = stretched
            joined.replace(output)

    def _close_preview_engine(self) -> None:
        if self._preview_engine is not None:
            engine, self._preview_engine = self._preview_engine, None
            with contextlib.suppress(Exception):
                engine.close()

    # --- Converting ----------------------------------------------------------------------

    def _convert(self, job: ConvertJob) -> None:
        workdir: Path | None = None
        builds: dict[str, Path] = {}
        engine: Engine | None = None
        unusable: str | None = None
        try:
            self._close_preview_engine()  # one model in memory at a time
            self._system_check()
            # A book in a language the chosen voice doesn't speak (or the premium voice isn't
            # checked for) may go to the other engine; it goes to the premium voice only if
            # that's installed and fits the card: routing never downloads it.
            route = voices.route(
                job.voice,
                job.book.language,
                premium_ok=lambda: voices.premium_can_take(self._root, job.use_gpu),
            )
            if route.voice != job.voice:
                job = replace(job, voice=route.voice)
                self.routed.emit(job.job, route.voice)
            capped = None
            if ming.is_ming_voice(job.voice):
                if job.speed > ming.MAX_SPEED:  # a routed book, or a speed saved before
                    capped = ming.CAPPED_NOTE
                # The window knows only Kokoro's CPU speed, and the premium voice stops at 2x.
                job = replace(job, cpu_speedup=None, speed=ming.capped_speed(job.speed))
            engine = self._engine_factory(self._root, job.voice, job.speed, job.use_gpu)
            if isinstance(engine, ming.MingServer):
                engine.language = route.language
            route_notes = tuple(note for note in (route.note, capped) if note)
            fixes, notes = (
                (job.fixes, [])
                if job.fixes is not None
                else load_for_book(self._root, job.book_path)
            )
            prep = TextPrep.for_language(job.book.language, fixes)
            # Checked against the voice that reads the book (the routed one) before anything
            # is downloaded or voiced: a book mostly in a script it can't read is refused (an
            # UnreadableTextError, so the banner), and the chapters with stretches of one are
            # named in the done screen's notes, after routing's (as the command line has them).
            script_notes: list[str] = []
            plan = plan_chunks(
                job.book, engine.max_chars, job.chapters, prep,
                voice=job.voice, warn=script_notes.append,
            )  # fmt: skip
            chunks = [chunk for chapter in plan for chunk in chapter]
            first_chapter = next((position for position, c in enumerate(plan) if c), 0)
            self.progressed.emit(
                job.job, ConvertUpdate(0, len(chunks), first_chapter, "", "starting", None, None)
            )
            install_notes, builds = self._prepare(job)
            install_notes = (*route_notes, *script_notes, *install_notes)
            if job.control.cancelled:
                raise ConversionCancelled
            # The work folder and the engine use exactly the builds prepare() chose, so a
            # book is never voiced with two builds under one key.
            engine.pin_builds(builds)
            workdir = work_folder(
                self._root, job.book_path, job.voice, job.speed, use_gpu=job.use_gpu,
                builds=builds,
            )  # fmt: skip
            # Saved pieces of this book that this run can't reuse (made by another engine
            # build, or with the card switched the other way): the done screen's notes say
            # so, or the error banner if the run fails. A run that's stopped first says it
            # when it's started again (the note stays in the folder until it's been shown).
            if unusable := lost_progress_note(workdir):
                install_notes = (unusable, *install_notes)
            with exclusive(workdir):
                self.stageChanged.emit(job.job, "starting")
                outcome = self._voice_book(
                    job, engine, chunks, workdir, prep, notes, install_notes, builds
                )
            shutil.rmtree(workdir, ignore_errors=True)
        except (ConversionCancelled, Cancelled):
            self.cancelled.emit(job.job)
            return
        except (
            EngineError, MissingAudioError, PackagingError, CoverageError, DownloadError,
            WorkFolderBusy, OSError, wave.Error, ming.CardStopped,
        ) as error:  # fmt: skip
            message = failure_sentence(error, job.output.parent, self._root)
            # A switched-to update that crashes (or makes no usable audio) on its first book.
            # Not when the run was stopped: a stopped engine says nothing about the build.
            # Nor after the graphics card ran out of memory: other programs using it did that,
            # and what failed after it on the CPU is most likely short of memory too (on a
            # graphics chip built into the processor, the card's memory is the computer's).
            failed_voicing = isinstance(error, EngineError | MissingAudioError)
            stopped = job.control.cancelled or self._stopping.is_set()
            # Nor after the card was lost (reset by its driver, or the driver crashed).
            # Nor for words the listen-back check kept hearing missing, or text it can't read:
            # those are the voice's, not the build's. Nor after a premium-voice run: what fails
            # under the premium voice (an error its model answers with) is that voice's, not
            # the shared build's, which Kokoro's own check judges; and when the card failed it
            # fell back anyway. Nor when a piece took too long on the CPU: a busy computer did
            # that, and rolling back would start the book over in a new work folder.
            blameless = (
                stopped
                or not_the_builds_fault(error)
                or too_slow_on_the_cpu(error)
                or (
                    engine is not None
                    and (
                        engine.out_of_memory
                        or engine.device_lost
                        or isinstance(engine, ming.MingServer)
                    )
                )
            )
            # But losing the card counts towards rolling a just-switched build back (#86).
            lost = failed_voicing and not stopped and self._lost_card(job, engine, builds)
            if lost or (
                failed_voicing and builds and not blameless and self._roll_back(job, builds, error)
            ):
                message += f" {UPDATE_FAILED_NOTE} Start again to make the book with it."
            elif workdir is not None and any((workdir / "chunks").glob("*.wav")):
                message += " The audio made so far is kept, so starting again continues from there."
            # Said again now, in the past tense once this run has saved pieces of its own.
            if unusable and workdir is not None:
                message += f" {lost_progress_note(workdir) or unusable}"
                lost_progress_told(workdir)
            self.failed.emit(job.job, message)
            return
        if self._lost_card(job, engine, builds, wait=PROVE_WAIT):  # a finished book counts too
            said = tuple(dict.fromkeys((*outcome.warnings, UPDATE_FAILED_NOTE)))
            outcome = replace(outcome, warnings=said)
        self.converted.emit(job.job, outcome)  # the book is done: tell the window first
        # A run that fell back to the CPU (as it started, or partway) proves nothing for the
        # card, so only the builds other than the engine's (eSpeak NG).
        with contextlib.suppress(Cancelled, OSError):
            mark_proven(self._root, engine.proves(builds), self._stopping.is_set)

    def _roll_back(self, job: ConvertJob, builds: Mapping[str, Path], error: Exception) -> bool:
        """An update that passed its check failed on the book: go back to the build before
        it (:func:`tomecast.downloads.roll_back`), and prepare again next time."""
        try:
            rolled = roll_back(self._root, builds, str(error), self._stopping.is_set)
        except (Cancelled, OSError):
            return False
        if rolled:
            self._rolled_back(job)
        return rolled

    def _lost_card(
        self,
        job: ConvertJob,
        engine: Engine | None,
        builds: Mapping[str, Path],
        *,
        wait: float = ROLL_BACK_WAIT,
    ) -> bool:
        """If the run lost the graphics card on a just-switched engine build, count it, and
        roll that build back once it has lost the card on 3 books
        (:func:`tomecast.downloads.lost_card`, #86). True if it was rolled back."""
        if engine is None:
            return False
        lost = voices.lost_card_on(engine, builds)
        try:
            rolled = lost_card(self._root, lost, self._stopping.is_set, wait=wait)
        except (Cancelled, OSError):
            return False
        if rolled:
            self._rolled_back(job)
        return rolled

    def _rolled_back(self, job: ConvertJob) -> None:
        """An engine build was rolled back: prepare again next time."""
        for kind in ("kokoro", "ming"):  # every voice on that build prepares again
            self._assets_ready.pop((kind, job.use_gpu), None)
        self._close_preview_engine()  # it may be running the build that failed

    def _voice_book(
        self,
        job: ConvertJob,
        engine: Engine,
        chunks: Sequence[Chunk],
        workdir: Path,
        prep: TextPrep,
        notes: Sequence[str] = (),
        install_notes: Sequence[str] = (),
        builds: Mapping[str, Path] | None = None,
    ) -> ConvertResult:
        """Start the engine, convert, and stop the engine again (all on this thread).

        ``notes`` are warnings about pronunciation list lines that were skipped;
        ``install_notes`` say an engine update was kept back. ``builds`` are the run's builds
        as prepared (the listen-back check's Kokoro needs eSpeak from them).
        """
        control = job.control

        def tell_moved_to_cpu() -> None:
            """The engine moved to the CPU (the card ran out of memory as it started, or
            partway it ran out, was lost, or a crash restart came back off it): say so in the
            banner now, not only on the done screen, with the thread count the engine really
            uses (the window would otherwise read today's, which on battery may differ). When
            Kokoro took over from the premium voice and still runs on the card, the card is
            named again after that."""
            self.noticed.emit(job.job, engine.warning or "", engine.threads)
            if engine.gpu_description:
                self.deviceChosen.emit(engine.gpu_description, job.use_gpu)

        # Which chapter the book is in, so a takeover's note says which are premium.
        position = ming.BookPosition(chunks)
        if isinstance(engine, ming.AutoMing):
            engine.where = position.where
            engine.resume_from(workdir)  # a book Kokoro took over finishes in Kokoro
        check: listen_back.SpokenTextCheck | None = None
        # Cancel stops the engine (and the listen-back check, once it's made) at once: as it
        # starts, and the piece in flight. That ends the run as cancelled, never as a failure.
        stops = contextlib.ExitStack()
        try:
            stops.enter_context(control.abort_on_cancel(abort_of(engine)))
            engine.start()
            if engine.out_of_memory:
                tell_moved_to_cpu()
            else:
                self.deviceChosen.emit(engine.gpu_description, job.use_gpu)
            # The listen-back check, for a voice that asks for it (not Kokoro): a speech
            # recogniser on the CPU hears every piece. A book it can't read is refused before
            # anything is voiced; like words it keeps hearing missing, that's not the build's
            # (the UncheckableTextError cause is what not_the_builds_fault looks for).
            check = voices.listen_back_check(
                self._root, engine, job.voice, prep=prep, language=job.book.language,
                builds=builds,
            )  # fmt: skip
            if check is not None:
                if reason := check.uncheckable(c.text for c in chunks if c.speakable):
                    raise listen_back.UncheckablePiece(
                        f"this book can't be checked for skipped words: {reason}"
                    ) from UncheckableTextError(reason)
                stops.enter_context(control.abort_on_cancel(check.abort))
                check.start()
            started = time.monotonic()
            paused_before = control.paused_seconds
            meter = _Meter(
                engine, control, chunks, cpu_speedup=job.cpu_speedup, on_fallback=tell_moved_to_cpu
            )

            def report(progress: ConversionProgress) -> None:
                position.update(progress.chunks_done)
                self._report(job.job, meter, progress)

            result = convert_book(
                job.book, meter, job.output, workdir=workdir, progress=report, control=control,
                chapters=job.chapters, overwrite=False, format=job.format, prep=prep,
                checked=check,
            )  # fmt: skip
            taken = time.monotonic() - started - (control.paused_seconds - paused_before)
        except Exception as error:
            # What the engine or the check raised once Cancel stopped them (as they started,
            # say) is the stop, not a failure: nothing is rolled back or blamed on the card.
            if control.cancelled and not isinstance(error, ConversionCancelled | Cancelled):
                raise ConversionCancelled from error
            raise
        finally:
            stops.close()
            engine.close()
            if check is not None:
                check.close()
        return ConvertResult(
            output=result.output,  # not job.output if that name was taken meanwhile
            audio_seconds=result.chapters[-1].end_seconds if result.chapters else 0.0,
            chapters=len(result.chapters),
            size_bytes=_size_of(result.output),
            seconds_taken=max(0.0, taken),
            warnings=(
                *install_notes,
                *((engine.warning,) if engine.warning else ()),
                *((check.note,) if check is not None and check.note else ()),
                *result.warnings,
                *(_as_sentence(f"Pronunciation list: {note}") for note in notes),
            ),
            speedup=meter.speedup(),
        )

    def _report(self, job: int, meter: _Meter, progress: ConversionProgress) -> None:
        voicing = progress.stage == "voicing"
        self.progressed.emit(
            job,
            ConvertUpdate(
                chunks_done=progress.chunks_done,
                chunks_total=progress.chunks_total,
                chapter_index=progress.chapter_index,
                now_speaking=progress.now_speaking,
                stage=progress.stage,
                speedup=meter.speedup(),
                seconds_left=meter.seconds_left(progress.chunks_done) if voicing else None,
            ),
        )

    def _have_usable(self, use_gpu: bool, voice: str = DEFAULT_VOICE) -> bool:
        """Some build of every file the choice needs is installed (previews never download,
        and use an older engine build while an update waits)."""
        key = (voices.engine_of(voice), use_gpu)
        if not self._assets_usable.get(key):
            self._assets_usable[key] = all(
                is_usable(asset, self._root) for asset in self._assets_for(voice, use_gpu)
            )
        return self._assets_usable[key]

    def _prepare(self, job: ConvertJob) -> tuple[tuple[str, ...], dict[str, Path]]:
        """Download what's missing and switch to new engine builds once they pass their
        self-check (:func:`tomecast.downloads.prepare`). Pressing Start counts as agreeing to
        the downloads, so the label says whether it's a one-time download or an update.
        Returns the notes to show on the done screen (an update kept back), and the builds
        this run uses. Waiting for another Tomecast, downloading and checking all stop when
        the conversion is cancelled or the window closes."""
        assets = self._assets_for(job.voice, job.use_gpu)
        key = (voices.engine_of(job.voice), job.use_gpu)
        if self._assets_ready.get(key):
            return (), run_builds(assets, self._root)
        kind = "DOWNLOADING ONCE"

        def consent(missing: Sequence[Asset], updates: bool) -> bool:
            nonlocal kind
            kind = "DOWNLOADING AN UPDATE" if updates else "DOWNLOADING ONCE"
            return True

        def on_download(asset: Asset, number: int, count: int) -> ProgressCallback:
            self.stageChanged.emit(job.job, "downloading")
            step = f" ({number} OF {count})" if count > 1 else ""
            show = self._download_reporter(job, f"{kind}{step} · {asset.name.upper()}")
            show(0, asset.size)
            return show

        def on_check() -> None:
            self.stageChanged.emit(job.job, "starting")

        def cancelled() -> bool:
            return job.control.cancelled or self._stopping.is_set()

        prepared = prepare(
            assets,
            self._root,
            check=(
                voice_checks(self._root, job.voice, job.use_gpu, cancelled)
                if self._self_check is None
                else self._self_check(self._root, job.use_gpu, cancelled)
            ),
            consent=consent,
            on_download=on_download,
            on_check=on_check,
            cancelled=cancelled,
        )
        # Done for this session only if nothing is left to try: a download that failed, or a
        # check with no verdict, is tried again by the next conversion.
        self._assets_ready[key] = not any(
            needs_download(asset, self._root) or waiting_check(asset, self._root)
            for asset in assets
        )
        self._assets_usable[key] = True
        return prepared.notes, dict(prepared.builds)

    def _download_reporter(self, job: ConvertJob, label: str) -> Callable[[int, int], None]:
        shown = -1

        def show(done: int, total: int) -> None:
            nonlocal shown
            if job.control.cancelled or self._stopping.is_set():
                raise ConversionCancelled  # stops the download; nothing half-done is kept
            percent = min(100, 100 * done // total) if total else 100
            if percent != shown:
                shown = percent
                self.downloadProgress.emit(job.job, f"{label} · {percent}% OF {megabytes(total)}")

        return show


def preview_file(cache: Path, voice: str, speed: float, text: str) -> Path:
    """Where the preview for this voice, speed and text is cached."""
    key = hashlib.sha256(f"{voice}|{speed:.2f}|{text}".encode()).hexdigest()[:24]
    return cache / f"{key}.wav"


# --- What the banner says when a conversion fails --------------------------------------------

_log = logging.getLogger(__name__)

# errno values that mean the disk (or the user's share of it) is full.
_DISK_FULL = frozenset({errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)})
# What ffmpeg prints for those (its log is all the window gets from it).
_FFMPEG_DISK_FULL = ("No space left on device", "Disk quota exceeded")
# errno values that mean a folder can't be written to, and how the banner says why.
_CANT_WRITE = {
    errno.EACCES: "permission denied",
    errno.EPERM: "permission denied",
    errno.EROFS: "its disk is read-only",
    errno.ENAMETOOLONG: "a file name there is too long for its disk",
}
_BOOK_FOLDER = "the book's folder"
_DATA_FOLDER = "Tomecast's data folder"
# How to try again, at the end of the advice.
START_AGAIN = "press Start again"
LAYOUT_AGAIN = "turn on Read complex layouts with AI again"
READ_AGAIN = "press Read the pages again"  # reading a scan's pages with OCR


def failure_sentence(
    error: BaseException, book_folder: Path, data_folder: Path, *, again: str = START_AGAIN
) -> str:
    """The banner's message for a conversion that stopped with ``error``.

    A full disk, ffmpeg failing, a download that couldn't connect and a folder Tomecast can't
    write to (permission denied, a read-only disk, a name too long for it) each get one plain
    sentence that says what happened and what to do; the error's full text (ffmpeg's last
    lines, say) goes to the log on stderr instead. Anything else is the error's own message
    as a sentence. ``book_folder`` is where the audiobook is written, ``data_folder`` is
    Tomecast's own (the work folders and downloads). ``again`` is how to try again (the AI
    layout pass's download is tried again from its switch, not with Start; a scan's pages
    with Read the pages).
    """
    sentence = _plain_failure(error, book_folder, data_folder, again)
    if sentence is None:
        return _as_sentence(str(error))
    _log.error("The conversion stopped: %s", error)
    return sentence


def _plain_failure(
    error: BaseException, book_folder: Path, data_folder: Path, again: str
) -> str | None:
    ffmpeg = error if isinstance(error, PackagingError) and error.exit_code is not None else None
    full = _disk_full(error)
    if full is not None or (
        ffmpeg is not None and any(words in (ffmpeg.log_tail or "") for words in _FFMPEG_DISK_FULL)
    ):
        place = _place_of(full, book_folder, data_folder) if full is not None else None
        if place is None:
            # No file named: ffmpeg writes the audiobook into the book's folder, and what
            # Tomecast writes itself (the voiced pieces, downloads) goes into its data folder.
            packaging = isinstance(error, PackagingError)
            place = (_BOOK_FOLDER, book_folder) if packaging else (_DATA_FOLDER, data_folder)
        label, folder = place
        where = f"for {label} ({folder})" if label else f"in {folder}"
        return f"There isn't enough free space {where}. Free some space, then {again}."
    if ffmpeg is not None:
        return (
            "Tomecast couldn't put the audiobook together "
            f"(ffmpeg stopped with exit code {ffmpeg.exit_code})."
        )
    if isinstance(error, DownloadError) and error.asset_name:
        cause = error.__cause__
        if isinstance(cause, urllib.error.HTTPError):  # it connected, and the server said no
            return (
                f"Tomecast couldn't download the {error.asset_name}: the server answered with "
                f"error {cause.code}. Try again later."
            )
        if isinstance(
            cause,
            urllib.error.URLError | http.client.HTTPException | ConnectionError | TimeoutError
            | ssl.SSLError,
        ):  # fmt: skip
            return (
                f"Tomecast couldn't download the {error.asset_name}. Check the internet "
                f"connection, then {again}."
            )
    # A folder Tomecast can't write to, named by the file the error names (one that names no
    # file keeps its own text). After the downloads: a refused connection isn't a folder's.
    for link in _chain(error):
        if not isinstance(link, OSError) or link.errno not in _CANT_WRITE:
            continue
        place = _place_of(link, book_folder, data_folder)
        if place is None:
            return None
        label, folder = place
        why = _CANT_WRITE[link.errno]
        if label == _BOOK_FOLDER:
            move = "with a shorter path" if link.errno == errno.ENAMETOOLONG else "you can write to"
            return (
                f"Tomecast can't save the audiobook in {folder}: {why}. Move the book to a "
                f"folder {move}, and open it again."
            )
        where = f"its data folder ({folder})" if label == _DATA_FOLDER else str(folder)
        return f"Tomecast can't use {where}: {why}. Check that you can write there, then {again}."
    return None


def _disk_full(error: BaseException) -> OSError | None:
    """The "no space left" error in ``error``'s chain, if there is one."""
    for link in _chain(error):
        if isinstance(link, OSError) and link.errno in _DISK_FULL:
            return link
    return None


def _chain(error: BaseException) -> Iterator[BaseException]:
    """``error``, then what caused it, and so on (as a traceback shows them)."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        if current.__cause__ is not None or current.__suppress_context__:
            current = current.__cause__
        else:
            current = current.__context__


def _place_of(error: OSError, book_folder: Path, data_folder: Path) -> tuple[str, Path] | None:
    """Which folder ran out of space, from the file the error names: the book's folder or the
    data folder (the one deeper down, if one is inside the other), else the file's own folder.
    ``None`` if it names no file."""
    for name in (error.filename, error.filename2):
        if not isinstance(name, str | bytes | os.PathLike):
            continue  # None, or a file descriptor
        path = Path(os.fsdecode(name))
        inside = [
            (label, folder)
            for label, folder in ((_BOOK_FOLDER, book_folder), (_DATA_FOLDER, data_folder))
            if _is_inside(path, folder)
        ]
        if inside:
            return max(inside, key=lambda place: len(place[1].parts))
        return "", path.parent
    return None


def _is_inside(path: Path, folder: Path) -> bool:
    try:
        return path.is_relative_to(folder) or path.resolve().is_relative_to(folder.resolve())
    except (OSError, RuntimeError):  # a link loop, say
        return False
