"""The window's Backend, driven directly (no QML), with a fake voice engine."""

from __future__ import annotations

import array
import contextlib
import dataclasses
import errno
import hashlib
import http.client
import io
import json
import math
import os
import re
import shutil
import sys
import tarfile
import threading
import time
import urllib.error
import wave
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QSettings, QUrl
from PySide6.QtGui import QImage
from pytestqt.qtbot import QtBot

from tomecast import convert as convert_module
from tomecast import downloads as downloads_module
from tomecast import listen_back, machine, manifest, ocr, packaging, pronunciations, workdirs
from tomecast import voices as voices_module
from tomecast.ai import cleanup_pass, llama
from tomecast.ai.cleanup_pass import ServerFactory
from tomecast.ai.judge import EditCheckError, JudgedBook, Message, Reply
from tomecast.ai.llama import LlamaError
from tomecast.audio import wav_info
from tomecast.book import Book, Chapter
from tomecast.cleanup import CleanupOptions, CleanupResult, Matter, clean, is_numbered_chapter
from tomecast.convert import plan_chunks
from tomecast.downloads import (
    LOST_CARD_REASON,
    UPDATE_FAILED_NOTE,
    Asset,
    DownloadError,
    build_in_use,
    failure,
    is_installed,
    mark_verified,
    waiting_check,
)
from tomecast.engines import llamacpp, ming
from tomecast.engines.audiocpp import (
    AUDIOCPP_CPU,
    AUDIOCPP_VULKAN,
    DEFAULT_VOICE,
    DEVICE_LOST_NOTE,
    ESPEAK_NG,
    KOKORO_Q8,
    OUT_OF_MEMORY_NOTE,
    RAN_OUT_OF_MEMORY_NOTE,
    EngineCrashed,
    EngineError,
    EngineTooSlow,
    GpuDeviceLost,
    GpuOutOfMemory,
    GpuUnavailable,
    split_speed,
)
from tomecast.engines.llamacpp import LlamaServerError, ServerConfig
from tomecast.gui import backend as backend_module
from tomecast.gui import fixes as fixes_module
from tomecast.gui import worker as worker_module
from tomecast.gui.backend import (
    AI_NOTE,
    AI_NOTE_DOWNLOAD,
    STOPPED_MESSAGE,
    Backend,
    safe_file_name,
    unique_output,
)
from tomecast.gui.models import (
    DEFAULT_SPEEDUP,
    ChapterModel,
    display_title,
    matter_labels,
    summarize,
)
from tomecast.gui.worker import (
    BookRead,
    SelfCheckFor,
    TimedControl,
    _unreadable_book,
    preview_file,
)
from tomecast.hardware import GpuDevice, short_name
from tomecast.manifest import AI_CLEANUP_ASSETS, MING_Q8, RECOGNISER
from tomecast.names import Name
from tomecast.readers import read_book
from tomecast.readers.heron import LayoutUnavailable
from tomecast.speed import Speeds
from tomecast.textprep import TextPrep
from tomecast.workdirs import work_folder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # for epub_factory, pdf_factory
from epub_factory import NavPoint, Page, build_epub, tiny_png
from fake_engine import write_fake_server
from fake_ocr import LOOP, FakeReader, PageReader, no_real_ocr
from fake_speech import FakeKokoroServer, FakeRecogniserServer, skipping, write_speech
from format_factory import book_in_format, zip_bomb
from machine_factory import ON_BATTERY, PLUGGED_IN, pin_machine
from pdf_factory import (
    PAGE_HEIGHT,
    PAGE_WIDTH,
    SAMPLE_AUTHOR,
    SAMPLE_CHAPTERS,
    SAMPLE_TITLE,
    PageBuilder,
    Typesetter,
    build_pdf,
    build_repeated_page,
    build_sample_book,
    plain,
)

SAMPLE_RATE = 24000
CHARS_PER_SECOND = 15.0
CONVERSION_TIMEOUT = 30_000  # ms; a real (tiny) M4B is packaged with ffmpeg
DEMO = json.loads((Path(__file__).parent / "data" / "alice_demo.json").read_text())


# --- A fake voice engine ----------------------------------------------------------------------


def _speech_like(path: Path, text: str) -> None:
    """Stand-in for real speech: a tone whose length depends on the text, like a voice."""
    frames = round(len(text) / CHARS_PER_SECOND * SAMPLE_RATE)
    samples = array.array(
        "h", (round(8000 * math.sin(2 * math.pi * 220 * i / SAMPLE_RATE)) for i in range(frames))
    )
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(samples.tobytes())


class Engines:
    """Makes fake engines and records what they all did. Tests set the knobs."""

    def __init__(self) -> None:
        self.made: list[FakeEngine] = []
        self.texts: list[str] = []  # every text voiced, by any engine, in order
        self.block_at: int | None = None  # the Nth synthesize call waits for ``release``
        self.blocked = threading.Event()
        self.release = threading.Event()
        self.fail_from: int | None = None  # synthesize fails from the Nth call on
        self.start_error: str | EngineError | None = None  # a message, or the error itself
        self.gpu: str = "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU"  # a use_gpu run
        self.gpu_warning: str | None = None  # set: a use_gpu run fell back to the CPU
        # set: a use_gpu run starts on the card and runs out of memory on the Nth synthesize
        # call (counting every engine's), then carries on on the CPU, as AutoKokoro does
        self.oom_at: int | None = None
        self.lost_at: int | None = None  # likewise, but the card is lost (reset by its driver)
        self.oom_at_start = False  # set: a use_gpu run runs out of memory as it starts
        self.fail_once_at: int | None = None  # the Nth synthesize call fails, once
        self.on_card: list[str] = []  # what was voiced on the graphics card
        self.before_start: Callable[[], None] | None = None  # runs as an engine starts
        self.after_close: Callable[[], None] | None = None  # runs once an engine has stopped
        # runs before each piece is voiced, with its number (counting every engine's) and the
        # file it goes to; it may raise, as a full disk does
        self.before_piece: Callable[[int, Path], None] | None = None

    def __call__(self, root: Path, voice: str, speed: float, use_gpu: bool = False) -> FakeEngine:
        engine = FakeEngine(self, voice, speed, use_gpu)
        self.made.append(engine)
        return engine


class FakeEngine:
    label = "Fake voice"
    max_chars = 60
    sample_rate = SAMPLE_RATE

    def __init__(self, engines: Engines, voice: str, speed: float, use_gpu: bool = False) -> None:
        self._engines = engines
        self.voice = voice
        self.speed = speed
        self.use_gpu = use_gpu
        self.device_label = "CPU"
        self.gpu_description = ""
        self.warning: str | None = None
        self.fell_back = False
        self.out_of_memory = False
        self.device_lost = False
        self._threads = machine.voice_threads()  # read when it's made, as AutoKokoro does
        self.started = False
        self.closed = False
        self.thread_id: int | None = None  # the OS thread that started it
        self.pinned: dict[str, Path] | None = None  # the builds the run was told to use

    def pin_builds(self, builds: Mapping[str, Path]) -> None:
        self.pinned = dict(builds)

    def proves(self, builds: Mapping[str, Path]) -> dict[str, Path]:
        # As AutoKokoro: after falling back from the card, all but the engine build.
        engine = ("engine", AUDIOCPP_VULKAN.slot)  # the test builds' slot, and the real one
        return {s: f for s, f in builds.items() if not (self.fell_back and s in engine)}

    @property
    def threads(self) -> int:
        return self._threads

    @property
    def voice_speed(self) -> float:
        return split_speed(self.speed)[0]

    @property
    def tempo(self) -> float:
        return split_speed(self.speed)[1]

    def start(self) -> None:
        self.thread_id = threading.get_ident()
        if self._engines.before_start:
            self._engines.before_start()
        if isinstance(self._engines.start_error, EngineError):
            raise self._engines.start_error
        if self._engines.start_error:
            raise EngineError(self._engines.start_error)
        if self.use_gpu and self._engines.oom_at_start:
            self.warning = OUT_OF_MEMORY_NOTE
            self.fell_back = self.out_of_memory = True
        elif self.use_gpu and self._engines.gpu_warning:
            self.warning = self._engines.gpu_warning
            self.fell_back = True
        elif self.use_gpu and self._engines.gpu:
            self.gpu_description = self._engines.gpu
        self.started = True

    def close(self) -> None:
        assert threading.get_ident() == self.thread_id  # stopped on the thread that started it
        self.closed = True
        if self._engines.after_close:
            self._engines.after_close()

    def synthesize(self, text: str, output: Path) -> None:
        engines = self._engines
        engines.texts.append(text)
        count = len(engines.texts)
        if engines.before_piece:
            engines.before_piece(count, output)
        if self.use_gpu and not self.fell_back and engines.oom_at == count:
            self.warning = RAN_OUT_OF_MEMORY_NOTE  # and it carries on on the CPU
            self.fell_back = self.out_of_memory = True
            self.gpu_description, self.device_label = "", "CPU"
        if self.use_gpu and not self.fell_back and engines.lost_at == count:
            self.warning = DEVICE_LOST_NOTE  # and it carries on on the CPU
            self.fell_back = self.device_lost = True
            self.gpu_description, self.device_label = "", "CPU"
        if self.use_gpu and not self.fell_back:
            engines.on_card.append(text)
        if engines.fail_once_at == count:
            raise RuntimeError("the voice engine failed (HTTP 500): something broke")
        if engines.block_at == count:
            engines.blocked.set()
            engines.release.wait(timeout=10)
        if engines.fail_from is not None and count >= engines.fail_from:
            raise RuntimeError("engine crashed")
        _speech_like(output, text)


# --- Books -----------------------------------------------------------------------------------


def _words(count: int, start: str = "Word") -> str:
    """``count`` words of text, in sentences of ten words."""
    words = ["word"] * count
    sentences = [" ".join(["Word", *words[i + 1 : i + 10]]) + "." for i in range(0, count, 10)]
    return start + " ".join(sentences).removeprefix("Word")


def _book_with_front_matter(folder: Path) -> Path:
    pages = [
        Page("title.xhtml", "<p>Test Book</p><p>by Ada Writer</p>"),
        Page("contents.xhtml", "<p>Preface</p><p>The Start</p><p>The End</p>"),
        Page("preface.xhtml", f"<p>{_words(120, 'Preface')}</p>"),
        Page("c1.xhtml", f"<p>{_words(474, 'Start')}</p>"),
        Page("c2.xhtml", f"<p>{_words(80, 'End')}</p>"),
    ]
    toc = [
        NavPoint("Test Book", "title.xhtml"),
        NavPoint("Contents", "contents.xhtml"),
        NavPoint("Preface", "preface.xhtml"),
        NavPoint("Chapter I. The Start", "c1.xhtml"),
        NavPoint("Chapter II. The End", "c2.xhtml"),
    ]
    return build_epub(folder / "test book.epub", pages, toc=toc, cover=tiny_png())


def _short_book(folder: Path) -> Path:
    """Two short chapters: quick to convert, with enough pieces to measure the speed."""
    pages = [
        Page("c1.xhtml", "<p>It was a dark night. The wind howled. The rain fell.</p>"
                         "<p>Then it stopped, and the stars came out one by one.</p>"),
        Page("c2.xhtml", "<p>Morning came. The birds sang. Everyone woke up at last.</p>"),
    ]  # fmt: skip
    toc = [NavPoint("Chapter 1: The Night", "c1.xhtml"), NavPoint("Chapter 2", "c2.xhtml")]
    return build_epub(folder / "short.epub", pages, toc=toc, title="Short Book")


def _url(path: Path) -> QUrl:
    return QUrl.fromLocalFile(str(path))


def _speakable_chunks(book: Book) -> int:
    return sum(1 for chunks in plan_chunks(book, FakeEngine.max_chars)
               for chunk in chunks if chunk.speakable)  # fmt: skip


# --- Fixtures --------------------------------------------------------------------------------


MakeBackend = Callable[..., Backend]
NO_SPEEDS = Speeds()  # nothing installed, so nothing measured


@pytest.fixture
def make_backend(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[MakeBackend]:
    """Build Backends with a fake engine, no downloads, a temp data folder and settings file."""
    made: list[Backend] = []
    # Never run the real `gsettings` (it would read the developer's desktop settings).
    monkeypatch.setattr(
        backend_module,
        "system_reduce_motion",
        lambda: os.environ.get("TOMECAST_REDUCE_MOTION") == "1",
    )

    def make(
        engines: Engines | None = None,
        *,
        assets: tuple[Asset, ...] = (),
        player: str | None = None,
        system_check: Callable[[], None] = lambda: None,
        gpu: bool = False,  # pretend a graphics driver is installed
        scan: str = "",  # the card the start-up scan finds
        speeds: Speeds = NO_SPEEDS,  # what the start-up speed test finds
        engine_check: SelfCheckFor | None = None,
        probed: list[bool] | None = None,  # records each speed probe's "look at the card"
        ai_server: ServerFactory | None = None,  # starts the AI pass's model
    ) -> Backend:
        def probe(root: Path, card: bool, cancelled: object, devices: object) -> Speeds:
            if probed is not None:
                probed.append(card)
            return speeds

        def scanner(root: Path, cancelled: object) -> list[GpuDevice]:
            return [GpuDevice(0, "Vulkan0", scan, "gpu", 7 * 2**30, 8 * 2**30)] if scan else []

        backend = Backend(
            engine_factory=engines if engines is not None else Engines(),
            gpu_check=lambda: gpu,
            device_scanner=scanner,
            speed_probe=probe,
            engine_check=engine_check,
            assets=assets,
            data_root=tmp_path / "data",
            player=player,
            settings=QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat),
            system_check=system_check,
            ai_server=ai_server,
        )
        made.append(backend)
        return backend

    yield make
    for backend in made:
        backend.shutdown()


def _open(qtbot: QtBot, backend: Backend, book: Path) -> None:
    backend.openBook(_url(book))
    qtbot.waitUntil(lambda: backend.screen == "chapters" or bool(backend.errorMessage))
    assert backend.errorMessage == ""


def _rows(model: ChapterModel) -> list[dict[str, object]]:
    roles = {bytes(name.data()).decode(): role for role, name in model.roleNames().items()}
    return [
        {name: model.data(model.index(row), role) for name, role in roles.items()}
        for row in range(model.rowCount())
    ]


def _convert(qtbot: QtBot, backend: Backend) -> None:
    backend.goTo("voice")
    backend.startConversion()
    assert backend.screen == "converting"
    qtbot.waitUntil(lambda: backend.screen != "converting", timeout=CONVERSION_TIMEOUT)


def _control(backend: Backend) -> TimedControl:
    control = backend._control
    assert control is not None
    return control


# --- Opening a book --------------------------------------------------------------------------


def test_opening_a_book_lists_its_chapters(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    assert backend.screen == "drop"
    assert backend.bookLoaded is False

    backend.openBook(_url(_book_with_front_matter(tmp_path)))
    assert backend.loading is True
    qtbot.waitUntil(lambda: backend.screen == "chapters")

    assert backend.loading is False
    assert backend.bookLoaded is True
    assert backend.bookTitle == "Test Book"
    assert backend.bookAuthors == "Test Author"
    assert backend.coverSource.startswith("image://dots/cover/dark?")
    assert backend.artSource == "image://dots/cantoria/dark"
    assert backend.formatsLabel == "EPUB · PDF · DOCX · FB2 · HTML · TXT"  # formats with a reader
    rows = _rows(backend.chapters)
    assert all("number" not in row for row in rows)  # no index tags: rows are listed by title
    assert [row["title"] for row in rows] == [
        "Test Book", "Contents", "Preface", "The Start", "The End"
    ]  # fmt: skip
    assert [row["wordsLabel"] for row in rows] == ["5", "5", "120", "474", "80"]
    assert [row["minutesLabel"] for row in rows] == ["<1 min", "<1 min", "<1 min", "3 min",
                                                     "<1 min"]  # fmt: skip
    assert [row["meterLit"] for row in rows] == [0, 0, 1, 3, 1]
    assert [row["selected"] for row in rows] == [False, False, True, True, True]
    assert backend.selectionSummary == {
        "sections": "3 OF 5 SECTIONS",
        "words": "674 WORDS",
        "audio": "ABOUT 4 MIN OF AUDIO",
        "make": "ABOUT 1 MIN TO MAKE HERE",
    }
    assert backend.previewText == "Preface word word word word word word word word word."


def test_the_window_uses_the_book_the_worker_cleaned(
    qtbot: QtBot, make_backend: MakeBackend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The worker cleans the book with the window's switches as it reads it, for the name
    finder and the chapter list both, so the window doesn't clean it again until a switch
    changes."""
    cleaned: list[CleanupOptions | None] = []

    def counting_clean(book: Book, options: CleanupOptions | None = None) -> CleanupResult:
        cleaned.append(options)
        return clean(book, options)

    monkeypatch.setattr(backend_module, "clean", counting_clean)
    backend = make_backend()

    _open(qtbot, backend, _book_with_front_matter(tmp_path))

    assert cleaned == []
    assert [row["title"] for row in _rows(backend.chapters)] == [
        "Test Book", "Contents", "Preface", "The Start", "The End"
    ]  # fmt: skip
    backend.setFootnotesAtEnd(True)
    assert len(cleaned) == 1


@pytest.mark.parametrize("same_switches", [True, False])
def test_a_switch_changed_while_the_book_was_read_cleans_it_again(
    qtbot: QtBot, make_backend: MakeBackend, same_switches: bool
) -> None:
    """The worker's cleaned book is used only if it was cleaned with the switches the window
    has now."""
    backend = make_backend()
    book = Book("Stranger", ("Z",), None, (Chapter("Elsewhere", ("Not this one.",)),))
    options = backend._cleanup_options()
    as_read = clean(book, options)
    from_worker = dataclasses.replace(
        as_read, book=dataclasses.replace(as_read.book, chapters=(Chapter("Worker", ("A.",)),))
    )
    if not same_switches:
        options = dataclasses.replace(options, footnotes="end")
    backend._read_job = 99
    backend._update("loading", True)

    backend._worker.bookRead.emit(99, BookRead(book, (), None, from_worker, options))
    qtbot.waitUntil(lambda: backend.screen == "chapters")

    titles = [row["title"] for row in _rows(backend.chapters)]
    assert titles == (["Worker"] if same_switches else ["Elsewhere"])


def test_a_new_cover_gets_a_new_image_url(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    covers: list[QImage | None] = []
    backend = make_backend()
    backend._cover_sink = covers.append
    book = _book_with_front_matter(tmp_path)

    _open(qtbot, backend, book)
    first = backend.coverSource
    backend.goTo("drop")  # closes the book
    assert backend.coverSource == ""
    _open(qtbot, backend, book)

    # The cover is decoded once, and the image goes to the dots provider. Closing the book
    # sends None.
    sizes = [cover.size().toTuple() if cover else None for cover in covers]
    assert sizes == [(1, 1), None, (1, 1)]
    assert backend.coverSource != first
    backend.convertAnother()
    assert covers[-1] is None
    assert backend.coverSource == ""


def _png(folder: Path, width: int, height: int) -> bytes:
    """A real PNG of this size, made with Qt."""
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(0xFF808080)
    path = folder / f"{width}x{height}.png"
    assert image.save(str(path))
    return path.read_bytes()


@pytest.mark.parametrize(
    ("cover", "shown"),
    [
        ("damaged", False),  # a PNG's first bytes, then nothing an image reader can use
        ("10x60", False),  # thinner than 1:4
        ("60x10", False),  # wider than 4:1
        ("15x60", True),  # exactly 1:4
        ("60x90", True),
    ],
)
def test_a_cover_the_dots_cant_show_counts_as_no_cover(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, cover: str, shown: bool
) -> None:
    """gui.md: coverSource is "" without a cover, and a damaged or sliver cover counts as none
    (so the window leaves no empty box, announced as the cover)."""
    if cover == "damaged":
        data = b"\x89PNG\r\n\x1a\n" + b"garbage" * 50
    else:
        width, height = (int(side) for side in cover.split("x"))
        data = _png(tmp_path, width, height)
    pages = [Page("c1.xhtml", "<p>Some text here. And more text.</p>")]
    book = build_epub(tmp_path / "c.epub", pages, toc=[NavPoint("One", "c1.xhtml")], cover=data)
    covers: list[QImage | None] = []
    backend = make_backend()
    backend._cover_sink = covers.append

    _open(qtbot, backend, book)

    assert len(covers) == 1
    if shown:
        assert re.fullmatch(r"image://dots/cover/dark\?\d+", backend.coverSource)
        assert covers[0] is not None and covers[0].width() == width
    else:
        assert backend.coverSource == ""
        assert covers == [None]


def test_back_to_the_drop_screen_closes_the_book(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """The drop screen is where no book is loaded yet, so Back from the chapters closes it
    (the window's title goes back to "Tomecast"), keeping the voice and speed."""
    backend = make_backend()
    backend.setVoice("bf_emma")
    backend.setSpeed(1.25)
    _open(qtbot, backend, _names_book(tmp_path))
    backend.setChapterSelected(0, False)
    assert backend.bookLoaded and backend.bookTitle == "Names Book" and backend.names

    backend.goTo("drop")  # chaptersBackButton

    assert backend.screen == "drop"
    assert backend.bookLoaded is False
    # Main.qml's title is the book's title only while bookLoaded is true and it isn't "".
    assert backend.bookTitle == "" and backend.bookAuthors == ""
    assert backend.chapters.rowCount() == 0
    assert backend.selectionSummary["sections"] == "0 OF 0 SECTIONS"
    assert backend.names == [] and backend.bookListName == ""
    assert backend.coverSource == "" and backend.bookHasPages is False
    assert (backend.voice, backend.speed) == ("bf_emma", 1.25)
    backend.goTo("chapters")
    backend.startConversion()
    assert backend.screen == "drop"  # nothing to go back to, or to make

    # A book still being read when Back is pressed is dropped with the one on screen.
    _open(qtbot, backend, _names_book(tmp_path))
    with qtbot.waitSignal(backend._worker.bookRead, timeout=10_000):
        backend.openBook(_url(_short_book(tmp_path)))
        assert backend.loading is True
        backend.goTo("drop")
        assert backend.loading is False
    assert (backend.screen, backend.bookLoaded, backend.bookTitle) == ("drop", False, "")

    _open(qtbot, backend, _names_book(tmp_path))  # opened again, it starts afresh
    assert backend.chapters.selected_rows() == [0, 1]


class _SlowPdf:
    """A 100-page PDF whose read waits on its second page until ``release`` is set, recording
    the pages read (#115 SEC-10: a PDF can take minutes to read)."""

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from tomecast.readers import pdf as pdf_module

        self.path = build_repeated_page(folder / "long.pdf", 10)
        self.read: list[int] = []
        self.waiting = threading.Event()  # the read has reached the second page
        self.release = threading.Event()
        read_page = pdf_module._read_page

        def slow(page: object, index: int, *rest: Any) -> object:
            self.read.append(index)
            if index == 1:
                self.waiting.set()
                self.release.wait(10)
            return read_page(page, index, *rest)

        monkeypatch.setattr(pdf_module, "_read_page", slow)


@pytest.mark.parametrize("how", ["back", "another book"])
def test_back_or_another_book_stops_a_pdf_being_read(
    qtbot: QtBot,
    make_backend: MakeBackend,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    how: str,
) -> None:
    """Back to the drop screen, or opening another book, stops a PDF that is still being read
    before its next page, and sends nothing back, so the next book is read at once."""
    backend = make_backend()
    _open(qtbot, backend, _names_book(tmp_path))
    pdf = _SlowPdf(tmp_path, monkeypatch)
    sent: list[str] = []
    backend._worker.bookRead.connect(lambda job, read: sent.append(read.book.title))
    backend._worker.failed.connect(lambda job, message: sent.append(message))
    try:
        backend.openBook(_url(pdf.path))
        assert backend.loading is True
        assert pdf.waiting.wait(10)
        if how == "back":
            backend.goTo("drop")  # chaptersBackButton
            assert (backend.screen, backend.loading) == ("drop", False)
        backend.openBook(_url(_short_book(tmp_path)))
        assert backend.loading is True
    finally:
        pdf.release.set()

    qtbot.waitUntil(lambda: backend.bookTitle == "Short Book" and not backend.loading)
    # The window can show the book before the test's own connection hears the worker.
    # Anything sent about the stopped PDF would have come first, on the same thread.
    qtbot.waitUntil(lambda: "Short Book" in sent)
    assert backend.screen == "chapters"
    assert pdf.read == [0, 1]  # it stopped before the third page
    assert sent == ["Short Book"]
    assert backend.errorMessage == ""


def test_closing_the_window_stops_a_pdf_being_read(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing the window while a PDF is read stops the read before its next page, so the
    worker's thread ends at once instead of reading the rest."""
    backend = make_backend()
    pdf = _SlowPdf(tmp_path, monkeypatch)
    stop = backend._worker.stop

    def stop_then_release() -> None:
        stop()
        pdf.release.set()  # only once shutdown() has stopped the worker

    monkeypatch.setattr(backend._worker, "stop", stop_then_release)
    backend.openBook(_url(pdf.path))
    assert pdf.waiting.wait(10)
    try:
        backend.shutdown()
    finally:
        pdf.release.set()

    assert backend.worker_thread.isFinished()
    assert pdf.read == [0, 1]


def test_unticking_chapters_updates_the_summary_and_preview(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    _open(qtbot, backend, _book_with_front_matter(tmp_path))
    summaries: list[dict[str, str]] = []
    backend.selectionSummaryChanged.connect(lambda: summaries.append(backend.selectionSummary))

    backend.setChapterSelected(2, False)  # the preface
    model = backend.chapters
    model.setData(model.index(4), False, ChapterModel.SelectedRole)  # as a QML delegate does

    assert summaries[-1] == {
        "sections": "1 OF 5 SECTIONS",
        "words": "474 WORDS",
        "audio": "ABOUT 3 MIN OF AUDIO",
        "make": "ABOUT 1 MIN TO MAKE HERE",
    }
    assert backend.previewText == "Start word word word word word word word word word."
    assert model.selected_rows() == [3]

    backend.setChapterSelected(3, False)
    assert backend.selectionSummary["sections"] == "0 OF 5 SECTIONS"
    assert backend.selectionSummary["audio"] == "NO AUDIO"
    backend.goTo("voice")
    assert backend.screen == "chapters"  # nothing to convert
    assert backend.errorMessage == "Choose at least one section to convert."


def test_front_matter_can_be_ticked_and_skipped_again(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    _open(qtbot, backend, _book_with_front_matter(tmp_path))
    assert backend.skipFrontMatter is True

    backend.setSkipFrontMatter(False)
    assert backend.skipFrontMatter is False
    assert backend.chapters.selected_rows() == [0, 1, 2, 3, 4]
    assert backend.selectionSummary["sections"] == "5 OF 5 SECTIONS"
    assert backend.previewText == "Test Book"

    backend.setSkipFrontMatter(True)
    assert backend.chapters.selected_rows() == [2, 3, 4]


def test_alice_is_listed_as_in_the_mockup() -> None:
    sections = DEMO["sections"]

    def text(section: dict[str, Any]) -> tuple[str, ...]:
        if section["title"] == "Contents":  # its list: the chapters' titles
            return tuple(s["title"] for s in sections if s["title"].startswith("CHAPTER"))
        return (" ".join(["word"] * section["words"]),) if section["words"] else ()

    book = Book(
        title=DEMO["title"],
        authors=tuple(DEMO["authors"]),
        language="en",
        chapters=tuple(Chapter(s["title"], text(s)) for s in sections),
    )
    model = ChapterModel()
    model.set_book(book, skip_front_matter=True)
    rows = _rows(model)

    assert [row["frontMatter"] for row in rows] == [True] * 3 + [False] * 12
    assert rows[3]["title"] == "Down the Rabbit-Hole"
    assert rows[3]["wordsLabel"] == "2,181"
    assert rows[3]["minutesLabel"] == "14 min"
    assert [row["meterLit"] for row in rows] == [
        0, 0, 0, 14, 13, 11, 17, 14, 16, 14, 16, 14, 13, 12, 13
    ]  # fmt: skip
    assert model.sections[5].label == "A CAUCUS-RACE AND A LONG TALE"
    assert model.summary(DEMO["speedup"]) == {
        "sections": "12 OF 15 SECTIONS",
        "words": "26,371 WORDS",
        "audio": "ABOUT 2 H 47 MIN OF AUDIO",
        "make": "ABOUT 36 MIN TO MAKE HERE",
    }


@pytest.mark.parametrize(
    ("title", "numbered", "shown"),
    [
        ("CHAPTER I. Down the Rabbit-Hole", True, "Down the Rabbit-Hole"),
        ("Chapter 12: The End", True, "The End"),
        ("Chapter Twenty-One", True, "Chapter Twenty-One"),
        ("IV. Pig and Pepper", True, "Pig and Pepper"),
        ("3", True, "3"),
        ("Part Two", True, "Part Two"),
        ("I Remember", False, "I Remember"),
        ("Mix: a story", False, "Mix: a story"),
        ("Preface", False, "Preface"),
    ],
)
def test_numbered_chapters_are_recognised(title: str, numbered: bool, shown: str) -> None:
    assert is_numbered_chapter(title) is numbered
    assert display_title(title) == shown


def test_a_book_without_numbered_chapters_only_loses_its_opening_pages() -> None:
    long_text = (" ".join(["word"] * 200),)
    book = Book(
        "Poems", (), "en",
        (Chapter("Copyright", ("All rights reserved.",)), Chapter("Spring", long_text),
         Chapter("Haiku", ("Short poem.",)), Chapter("Winter", long_text)),
    )  # fmt: skip
    model = ChapterModel()
    model.set_book(book, skip_front_matter=True)

    assert [section.front_matter for section in model.sections] == [True, False, False, False]


def test_the_summary_formats_hours_and_tiny_amounts() -> None:
    assert summarize(26371, 12, 15, 4.7)["audio"] == "ABOUT 2 H 47 MIN OF AUDIO"
    assert summarize(50, 1, 1, 4.7) == {
        "sections": "1 OF 1 SECTION",
        "words": "50 WORDS",
        "audio": "UNDER 1 MIN OF AUDIO",
        "make": "UNDER 1 MIN TO MAKE HERE",
    }
    assert summarize(1, 1, 2, 4.7)["words"] == "1 WORD"


def test_the_summary_follows_the_speed() -> None:
    # 26,371 words is 2 h 47 min at 1x. Audio shrinks with the speed; making it takes as
    # long as the voice's own audio (capped at 1.5x) divided by the measured speed.
    slow = summarize(26371, 12, 15, 4.7, 0.5)
    assert slow["audio"] == "ABOUT 5 H 34 MIN OF AUDIO"
    assert slow["make"] == "ABOUT 1 H 11 MIN TO MAKE HERE"
    assert summarize(26371, 12, 15, 4.7, 1.0)["make"] == "ABOUT 36 MIN TO MAKE HERE"
    assert summarize(26371, 12, 15, 4.7, 2.0)["audio"] == "ABOUT 1 H 23 MIN OF AUDIO"
    fast = summarize(26371, 12, 15, 4.7, 3.0)
    assert fast["audio"] == "ABOUT 56 MIN OF AUDIO"
    assert fast["make"] == summarize(26371, 12, 15, 4.7, 1.5)["make"] == "ABOUT 24 MIN TO MAKE HERE"


def test_the_summary_counts_the_listen_back_check() -> None:
    # 26,371 words is 2 h 47 min of audio; at 3.0x it's 56 min of voicing, and the premium
    # voice's listen-back check (speech recognition, and pieces voiced again) takes it longer.
    assert summarize(26371, 12, 15, 3.0, 1.0, 1.0)["make"] == "ABOUT 56 MIN TO MAKE HERE"
    checked = summarize(26371, 12, 15, 3.0, 1.0, 1.0, listen_back=True)
    assert checked["make"] == "ABOUT 1 H 37 MIN TO MAKE HERE"
    assert checked["audio"] == "ABOUT 2 H 47 MIN OF AUDIO"  # the audio is as long as before


def test_changing_the_speed_updates_the_estimates(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    backend.openBook(_url(_book_with_front_matter(tmp_path)))
    qtbot.waitUntil(lambda: backend.screen == "chapters")
    seen: list[dict[str, str]] = []
    backend.selectionSummaryChanged.connect(lambda: seen.append(backend.selectionSummary))
    assert backend.selectionSummary["audio"] == "ABOUT 4 MIN OF AUDIO"  # 674 words at 1x

    backend.setSpeed(0.5)
    assert seen[-1] == backend.selectionSummary == backend.chapters.summary(4.7, 0.5)
    assert backend.selectionSummary["audio"] == "ABOUT 9 MIN OF AUDIO"
    backend.setSpeed(3.0)
    assert backend.selectionSummary["audio"] == "ABOUT 1 MIN OF AUDIO"


@pytest.mark.parametrize(
    ("name", "message"),
    [
        (
            "book.xyz",
            "Tomecast can't read .xyz files. It reads EPUB, PDF, DOCX, FB2, HTML and TXT books.",
        ),
        (
            "book",
            "Tomecast can't read files without an extension. It reads EPUB, PDF, DOCX, FB2, "
            "HTML and TXT books.",
        ),
        ("missing.epub", "Couldn't find missing.epub."),
        ("missing.pdf", "Couldn't find missing.pdf."),
    ],
)
def test_books_that_cant_be_read_explain_why(
    make_backend: MakeBackend, tmp_path: Path, name: str, message: str
) -> None:
    backend = make_backend()
    if not name.startswith("missing."):
        (tmp_path / name).write_bytes(b"something")

    backend.openBook(_url(tmp_path / name))

    assert backend.errorMessage == message
    assert backend.screen == "drop"
    assert backend.loading is False
    backend.dismissError()
    assert backend.errorMessage == ""


@pytest.mark.parametrize("code", [errno.EACCES, errno.ENAMETOOLONG, errno.ELOOP])
def test_a_book_that_cant_be_looked_at_isnt_called_missing(
    make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """In a folder the user can't open, say. openBook used to raise for it before Python 3.14,
    and to say the book wasn't there from 3.14 on."""
    book = tmp_path / "locked" / "story.epub"
    real = Path.stat

    def fails(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if self == book:
            raise OSError(code, os.strerror(code), str(book))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fails)
    backend = make_backend()

    backend.openBook(_url(book))

    assert backend.errorMessage == f"Couldn't open story.epub: {os.strerror(code)}."
    assert backend.screen == "drop"
    assert backend.loading is False


@pytest.mark.parametrize("name", ["~nobody-of-that-name/story.epub", "nul\0/story.epub"])
def test_a_path_that_makes_no_sense_is_a_book_that_isnt_there(
    make_backend: MakeBackend, name: str
) -> None:
    backend = make_backend()

    backend.openBook(name)

    assert backend.errorMessage == "Couldn't find story.epub."


def test_a_broken_epub_shows_the_readers_error(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    broken = tmp_path / "broken.epub"
    broken.write_bytes(b"not a zip file")
    backend = make_backend()

    backend.openBook(str(broken.as_uri()))
    qtbot.waitUntil(lambda: bool(backend.errorMessage))

    assert backend.errorMessage == "broken.epub isn't an EPUB: it's not a zip file."
    assert backend.loading is False
    assert backend.screen == "drop"


_DRM = b"""<?xml version="1.0"?>
<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container"
            xmlns:enc="http://www.w3.org/2001/04/xmlenc#">
  <enc:EncryptedData>
    <enc:EncryptionMethod Algorithm="http://www.w3.org/2001/04/xmlenc#aes128-cbc"/>
    <enc:CipherData><enc:CipherReference URI="OEBPS/book.xhtml"/></enc:CipherData>
  </enc:EncryptedData>
</encryption>"""


def _drm_epub(path: Path) -> Path:
    pages = [Page("book.xhtml", "<p>Text.</p>")]
    return build_epub(path, pages, extra_files={"META-INF/encryption.xml": _DRM})


def _epub_without_container(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("OEBPS/book.xhtml", "<html><body><p>Text.</p></body></html>")
    return path


def _docx_bomb(path: Path) -> Path:
    return zip_bomb(path, member="word/document.xml", size=70 * 1024 * 1024)


@pytest.mark.parametrize(
    ("make", "name", "message"),
    [
        (
            _drm_epub,
            "drm.epub",
            "Couldn't read drm.epub: it's DRM-protected, and Tomecast can only read "
            "DRM-free books.",
        ),
        (
            _epub_without_container,
            "no-container.epub",
            "Couldn't read no-container.epub: it's damaged: it has no META-INF/container.xml.",
        ),
        (
            _docx_bomb,
            "bomb.docx",
            "Couldn't read bomb.docx: word/document.xml is too large to read safely "
            "(possible zip bomb)",
        ),
    ],
)
def test_a_book_that_cant_be_read_inside_is_named_in_the_banner(
    qtbot: QtBot,
    make_backend: MakeBackend,
    tmp_path: Path,
    make: Callable[[Path], Path],
    name: str,
    message: str,
) -> None:
    """The readers' messages about a book's insides don't name the file, so the banner does, in
    a sentence that starts with a capital. A part's name keeps its case ("word/…", not
    "Word/…")."""
    path = make(tmp_path / name)
    backend = make_backend()

    backend.openBook(_url(path))
    qtbot.waitUntil(lambda: bool(backend.errorMessage))

    assert backend.errorMessage == message
    assert "the EPUB" not in backend.errorMessage
    assert backend.screen == "drop"


@pytest.mark.parametrize(
    ("message", "banner"),
    [
        ("book.pdf has no readable text", "book.pdf has no readable text."),
        ("page 3 of book.pdf can't be read", "Page 3 of book.pdf can't be read."),
        (
            "OEBPS/one.xhtml is nested too deeply to read safely",
            "Couldn't read book.pdf: OEBPS/one.xhtml is nested too deeply to read safely.",
        ),
        (
            "word/document.xml is too large to read safely (possible zip bomb)",
            "Couldn't read book.pdf: word/document.xml is too large to read safely "
            "(possible zip bomb)",
        ),
    ],
)
def test_a_readers_message_becomes_a_sentence_that_names_the_book(
    message: str, banner: str
) -> None:
    assert _unreadable_book(message, "book.pdf") == banner


@pytest.mark.parametrize("name", ["book.docx", "book.fb2", "book.txt", "book.html", "book.htm"])
def test_every_readable_format_opens_in_the_window(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, name: str
) -> None:
    path = book_in_format(tmp_path, name)
    backend = make_backend()

    _open(qtbot, backend, path)

    assert backend.bookLoaded is True
    assert [row["title"] for row in _rows(backend.chapters)] == ["Chapter 1", "Chapter 2"]


def test_a_book_in_a_format_the_reader_recognizes_opens_whatever_its_name(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    renamed = tmp_path / "short.txt"  # an EPUB, whatever its extension says
    renamed.write_bytes(_short_book(tmp_path).read_bytes())

    _open(qtbot, backend, renamed)

    assert backend.bookTitle == "Short Book"


def test_a_binary_file_named_txt_shows_the_readers_error(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    path = tmp_path / "picture.txt"
    path.write_bytes(bytes(range(256)) * 20)
    backend = make_backend()

    backend.openBook(_url(path))
    qtbot.waitUntil(lambda: bool(backend.errorMessage))

    assert backend.errorMessage == "picture.txt isn't a text file: it looks like binary data."
    assert backend.screen == "drop"


def test_the_file_dialog_opens_in_the_last_books_folder(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    assert backend.chooseBookFolder() == QUrl.fromLocalFile(str(Path.home())).toString()

    _open(qtbot, backend, _short_book(tmp_path))

    assert make_backend().chooseBookFolder() == _url(tmp_path).toString()


# --- Settings, theme and voice ---------------------------------------------------------------


def test_voice_speed_and_theme_are_saved_between_runs(make_backend: MakeBackend) -> None:
    first = make_backend()
    assert first.voice == "af_heart"
    assert first.voiceLabel == "HEART · AMERICAN · FEMALE"
    assert first.speed == 1.0
    assert first.themeSetting == "system"

    first.setVoice("bm_george")
    first.setSpeed(2.25)
    first.setThemeSetting("light")
    first.setVoice("zf_xiaobei")  # not offered: ignored
    first.setThemeSetting("purple")  # ignored

    second = make_backend()
    assert second.voice == "bm_george"
    assert second.voiceLabel == "GEORGE · BRITISH · MALE"
    assert second.speed == pytest.approx(2.25)
    assert second.themeSetting == "light"
    assert second.theme == "light"


@pytest.mark.parametrize(
    ("value", "speed"), [(1.05, 1.0), (1.12, 1.0), (1.13, 1.25), (1.5, 1.5), (0.2, 0.5), (9, 3.0)]
)
def test_speed_snaps_to_the_meter(make_backend: MakeBackend, value: float, speed: float) -> None:
    backend = make_backend()
    backend.setSpeed(value)
    assert backend.speed == pytest.approx(speed)


def test_the_theme_setting_drives_the_image_urls(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    _open(qtbot, backend, _book_with_front_matter(tmp_path))
    backend.setThemeSetting("dark")
    changes: list[str] = []
    backend.themeChanged.connect(lambda: changes.append(backend.theme))

    backend.setThemeSetting("light")

    assert changes == ["light"]
    assert backend.artSource == "image://dots/cantoria/light"
    assert re.fullmatch(r"image://dots/cover/light\?\d+", backend.coverSource)
    backend.setThemeSetting("system")
    assert backend.theme in ("dark", "light")


def test_voice_groups_are_american_and_british_english(make_backend: MakeBackend) -> None:
    groups = make_backend().voiceGroups

    assert [group["label"] for group in groups] == [
        "AMERICAN · FEMALE", "AMERICAN · MALE", "BRITISH · FEMALE", "BRITISH · MALE"
    ]  # fmt: skip
    assert groups[0]["voices"][0] == {"id": "af_heart", "name": "Heart"}
    assert [voice["name"] for voice in groups[3]["voices"]] == ["George", "Lewis", "Daniel",
                                                                 "Fable"]  # fmt: skip
    assert sum(len(group["voices"]) for group in groups) == 28


def test_reduce_motion_and_the_hardware_label(
    make_backend: MakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TOMECAST_REDUCE_MOTION", "1")
    monkeypatch.setattr(machine, "cpu_count", lambda: 16)

    backend = make_backend()

    assert backend.reduceMotion is True
    assert backend.hardwareLabel == "CPU · 8 THREADS"


def test_the_engine_label_names_the_pinned_engine(make_backend: MakeBackend) -> None:
    # GUI-18: the drop screen's footer read "AUDIO.CPP 0.9.4" by hand after the engine moved.
    from tomecast.manifest import AUDIOCPP_VERSION

    backend = make_backend()
    assert backend.engineLabel == (
        f"KOKORO 82M · AUDIO.CPP {AUDIOCPP_VERSION} · EVERYTHING STAYS ON THIS COMPUTER"
    )
    meta = backend.metaObject()
    prop = meta.property(meta.indexOfProperty("engineLabel"))
    assert prop.isConstant() and not prop.hasNotifySignal()


@pytest.fixture
def kde_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A config folder for ``system_reduce_motion`` to read ``kdeglobals`` from, with no
    ``TOMECAST_REDUCE_MOTION`` and no ``gsettings`` on the PATH (the developer's own GNOME
    setting never counts)."""
    config = tmp_path / "config"
    config.mkdir()
    (tmp_path / "no-programs").mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    monkeypatch.setenv("PATH", str(tmp_path / "no-programs"))
    monkeypatch.delenv("TOMECAST_REDUCE_MOTION", raising=False)
    return config


@pytest.mark.parametrize(
    ("kdeglobals", "off"),
    [
        ("[KDE]\nAnimationDurationFactor=0\n", True),
        ("[KDE]\nAnimationDurationFactor=0.0\n", True),
        ("[KDE]\nAnimationDurationFactor=0.5\n", False),
        ("[KDE]\nAnimationDurationFactor=2\n", False),
        ("[KDE]\nAnimationDurationFactor=fast\n", False),
        ("[KDE]\nSingleClick=false\n", False),
        ("[General]\nAnimationDurationFactor=0\n", False),  # not in [KDE]
        ("", False),
        # As KDE writes them: keys before the first group, groups and keys repeated, % and
        # ; in values, [$e] markers, a bad byte and a line that isn't a key.
        (
            "Top=1\n[General]\nName[de]=Breeze %u;x\nfont=Noto Sans,10,-1,5,50,0,0,0,0,0\n"
            "[KDE]\nAnimationDurationFactor=1\n[Icons]\nTheme[$e]=$HOME/icons\nstray\n"
            "\udcff\n[KDE]\nAnimationDurationFactor=0\nSingleClick=false\n",
            True,
        ),
        # One odd line elsewhere doesn't hide the setting: an empty key, a group line that
        # isn't closed, a key with no value, a stray "[", a line separator inside a value.
        ("[General]\n=oops\n[KDE]\nAnimationDurationFactor=0\n", True),
        ("[KDE]\n[General\nAnimationDurationFactor=0\n", True),  # still in [KDE]
        ("[General]\nflag\n[ oops\nx[=1\nName=a [Icons]\n[KDE]\nAnimationDurationFactor=0\n", True),
        ("  [KDE]  \r\n  AnimationDurationFactor = 0  \r\n", True),  # spaces and CRLF
        # KConfig's markers: [$i] locks a group or a key, [$e] expands a value.
        ("[KDE][$i]\nAnimationDurationFactor=0\n", True),
        ("[KDE]\nAnimationDurationFactor[$i]=0\n", True),
        ("[KDE]\nAnimationDurationFactor[$ie]=0\n", True),
        ("[$i]\n[KDE]\nAnimationDurationFactor=0\n", True),  # the whole file locked
        ("[KDE]\n[$i]\nAnimationDurationFactor=0\n", False),  # no group: not [KDE]
        # Another group, another key, another value.
        ("[KDE][Style]\nAnimationDurationFactor=0\n", False),
        ("[KDE]\nAnimationDurationFactor[de]=0\n", False),
        ("[KDE]\nanimationdurationfactor=0\n", False),  # KConfig keys are case-sensitive
        ("[KDE]\n# AnimationDurationFactor=0\n", False),
        ("[KDE]\nAnimationDurationFactor=0\nAnimationDurationFactor=1\n", False),  # last counts
    ],
)
def test_reduce_motion_follows_kdes_animation_speed(
    kde_config: Path, kdeglobals: str, off: bool
) -> None:
    # GUI-06: only TOMECAST_REDUCE_MOTION and GNOME's setting were read, not KDE's.
    (kde_config / "kdeglobals").write_bytes(kdeglobals.encode("utf-8", "surrogateescape"))
    assert backend_module.system_reduce_motion() is off


def test_reduce_motion_without_a_readable_kdeglobals(
    kde_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert backend_module.system_reduce_motion() is False  # no file
    (kde_config / "kdeglobals").mkdir()  # there, but can't be read as a file
    assert backend_module.system_reduce_motion() is False
    # No XDG_CONFIG_HOME (or a relative one): ~/.config/kdeglobals.
    home = tmp_path / "home"
    (home / ".config").mkdir(parents=True)
    (home / ".config" / "kdeglobals").write_text("[KDE]\nAnimationDurationFactor=0\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", "relative/config")
    assert backend_module.system_reduce_motion() is True
    monkeypatch.delenv("XDG_CONFIG_HOME")
    assert backend_module.system_reduce_motion() is True
    # GNOME's setting and TOMECAST_REDUCE_MOTION still count on their own.
    (home / ".config" / "kdeglobals").unlink()
    assert backend_module.system_reduce_motion() is False
    monkeypatch.setattr(backend_module, "_gnome_animations_off", lambda: True)
    assert backend_module.system_reduce_motion() is True
    monkeypatch.setattr(backend_module, "_gnome_animations_off", lambda: False)
    monkeypatch.setenv("TOMECAST_REDUCE_MOTION", "1")
    assert backend_module.system_reduce_motion() is True


def test_the_hardware_label_says_when_the_cpu_runs_on_battery(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(machine, "cpu_count", lambda: 16)
    pin_machine(monkeypatch, tmp_path / "laptop", supplies=ON_BATTERY)

    backend = make_backend(speeds=Speeds(cpu=2.6))

    assert backend.hardwareLabel == "CPU · ON BATTERY · 4 THREADS"
    qtbot.waitUntil(lambda: "REAL TIME" in backend.hardwareLabel)
    assert backend.hardwareLabel == "CPU · ON BATTERY · ABOUT 2.6× REAL TIME"
    # Plugged in again: 2.6x was measured with 4 threads, and the voice now uses 8, so the
    # label and the estimate go back to the thread count until 8 threads are measured.
    pin_machine(monkeypatch, tmp_path / "plugged", supplies=PLUGGED_IN)
    backend.setUseGpu(not backend.useGpu)
    assert backend.hardwareLabel == "CPU · 8 THREADS"
    assert backend._speeds == {"CPU/4": 2.6}
    _open(qtbot, backend, _short_book(tmp_path))
    assert backend.selectionSummary == backend.chapters.summary(DEFAULT_SPEEDUP)


def test_the_speed_test_is_kept_under_the_threads_it_measured_with(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(machine, "cpu_count", lambda: 16)
    # The speed test measured with 8 threads, and the charger was pulled before it finished:
    # the window now reads 4, but 4.7 is 8 threads' speed (#53).
    pin_machine(monkeypatch, tmp_path / "laptop", supplies=ON_BATTERY)

    backend = make_backend(speeds=Speeds(cpu=4.7, cpu_threads=8))

    qtbot.waitUntil(lambda: bool(backend._speeds))
    assert backend._speeds == {"CPU/8": 4.7}  # not filed as 4 threads' speed
    assert backend.hardwareLabel == "CPU · ON BATTERY · 4 THREADS"  # 4 isn't measured yet
    pin_machine(monkeypatch, tmp_path / "plugged", supplies=PLUGGED_IN)
    backend.setUseGpu(not backend.useGpu)
    assert backend.hardwareLabel == "CPU · ABOUT 4.7× REAL TIME"


def test_each_thread_count_keeps_its_own_cpu_speed(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(machine, "cpu_count", lambda: 16)
    pin_machine(monkeypatch, tmp_path / "plugged", supplies=PLUGGED_IN)
    backend = make_backend(speeds=Speeds(cpu=4.7))
    qtbot.waitUntil(lambda: "REAL TIME" in backend.hardwareLabel)
    _open(qtbot, backend, _short_book(tmp_path))
    assert backend.selectionSummary == backend.chapters.summary(4.7)

    # Unplugged, then a conversion measures the CPU with 4 threads.
    pin_machine(monkeypatch, tmp_path / "laptop", supplies=ON_BATTERY)
    backend.goTo("drop")
    assert backend.hardwareLabel == "CPU · ON BATTERY · 4 THREADS"
    _open(qtbot, backend, _short_book(tmp_path))
    _convert(qtbot, backend)
    on_battery = backend._speeds["CPU/4"]
    assert backend._speeds["CPU/8"] == 4.7  # still there for when it's plugged in again
    assert backend.hardwareLabel == f"CPU · ON BATTERY · ABOUT {on_battery:.1f}× REAL TIME"

    pin_machine(monkeypatch, tmp_path / "plugged-again", supplies=PLUGGED_IN)
    backend.goTo("drop")
    assert backend.hardwareLabel == "CPU · ABOUT 4.7× REAL TIME"


# --- Converting ------------------------------------------------------------------------------


def test_a_whole_conversion_ends_on_the_done_screen(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines = Engines()
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))
    labels: list[str] = []
    times: list[str] = []
    backend.chapterLabelChanged.connect(lambda: labels.append(backend.chapterLabel))
    backend.timeLeftChanged.connect(lambda: times.append(backend.timeLeft))

    _convert(qtbot, backend)

    assert backend.errorMessage == ""
    assert backend.screen == "done"
    output = tmp_path / "Short Book.m4b"
    assert output.is_file()
    assert backend.outputPath == str(output)
    assert re.fullmatch(r"0:0\d:\d\d", backend.audioLength)
    assert re.fullmatch(r"OF AUDIO · 2 CHAPTERS · <1 MB · MADE IN \d+ SEC", backend.doneSummary)
    assert backend.warnings == []
    assert backend.chunksDone == backend.chunksTotal > 5
    assert backend.progressLabel == f"{backend.chunksTotal} / {backend.chunksTotal} PIECES · 100%"
    assert labels[0] == "THE NIGHT"
    assert labels[-1] == "CHAPTER 2"
    assert any(re.fullmatch(r"\d\d:\d\d:\d\d", time) for time in times)
    assert re.fullmatch(r"[\d,]+\.\d\u00d7 REAL TIME", backend.speedLabel)
    assert re.fullmatch(r"CPU · ABOUT [\d,]+\.\d\u00d7 REAL TIME", backend.hardwareLabel)
    assert engines.made[0].closed
    assert engines.made[0].thread_id not in (None, threading.main_thread().ident)
    assert not list((tmp_path / "data" / "cache").glob("convert-*"))  # cleaned up

    opened: list[QUrl] = []

    class FakeDesktop:
        @staticmethod
        def openUrl(url: QUrl) -> bool:
            opened.append(url)
            return True

    monkeypatch.setattr(backend_module, "QDesktopServices", FakeDesktop)
    backend.openOutputFolder()
    assert opened == [_url(tmp_path)]

    backend.convertAnother()
    assert backend.screen == "drop"
    assert backend.bookLoaded is False
    assert backend.chapters.rowCount() == 0
    assert backend.voice == "af_heart"


def test_only_the_ticked_chapters_are_converted(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.setChapterSelected(0, False)

    _convert(qtbot, backend)

    assert backend.screen == "done"
    assert engines.texts == ["Chapter two", "Morning came.", "The birds sang.",
                             "Everyone woke up at last."]  # fmt: skip
    assert backend.doneSummary.startswith("OF AUDIO · 1 CHAPTER · ")


def test_the_selection_estimate_uses_the_measured_speed(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    _open(qtbot, backend, _short_book(tmp_path))
    assert backend._speeds == {}
    assert backend.selectionSummary == backend.chapters.summary(DEFAULT_SPEEDUP)

    _convert(qtbot, backend)

    speedup = backend._speeds[f"CPU/{machine.voice_threads()}"]
    assert speedup > 0
    assert backend.selectionSummary == backend.chapters.summary(speedup)


def test_pausing_holds_the_conversion_until_resumed(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    engines.block_at = 1
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(lambda: engines.blocked.is_set() and backend.stage == "voicing")
    assert backend.nowSpeaking == "Chapter one: The Night"

    backend.pauseConversion()
    engines.release.set()  # the piece being voiced finishes…
    control = _control(backend)
    qtbot.waitUntil(lambda: control.holding and backend.chunksDone == 1)

    assert backend.paused is True
    assert len(engines.texts) == 1  # …and nothing more is voiced while paused
    total = backend.chunksTotal
    assert backend.progressLabel == f"1 / {total} PIECES · {100 // total}%"
    assert backend.timeLeft == "--:--:--"

    backend.resumeConversion()
    assert backend.paused is False
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)
    assert backend.chunksDone == backend.chunksTotal


def test_cancelling_keeps_the_work_so_starting_again_resumes(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    engines.block_at = 3
    backend = make_backend(engines)
    book_path = _short_book(tmp_path)
    _open(qtbot, backend, book_path)
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(engines.blocked.is_set)

    backend.cancelConversion()

    assert backend.screen == "voice"
    assert backend.errorMessage == STOPPED_MESSAGE
    assert backend.paused is False
    engines.release.set()  # the piece in progress finishes, then the conversion stops
    qtbot.waitUntil(lambda: bool(engines.made) and engines.made[0].closed)
    assert len(engines.texts) == 3

    backend.startConversion()
    assert backend.errorMessage == ""
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)

    book = backend._book
    assert book is not None
    assert len(engines.texts) == _speakable_chunks(book)  # nothing was voiced twice
    assert len(set(engines.texts)) == len(engines.texts)
    assert len(engines.made) == 2
    assert (tmp_path / "Short Book.m4b").is_file()
    assert not (tmp_path / "Short Book (2).m4b").exists()


def test_saved_audio_that_cant_be_reused_is_named_on_the_done_screen(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stopped book, then an update to the engine: the saved pieces can't be reused (the
    work folder is keyed by the build), so the book is made from the first piece, every piece
    voiced, and the done screen's notes say why it started again."""
    engines = Engines()
    engines.block_at = 3
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(engines.blocked.is_set)
    backend.cancelConversion()
    engines.release.set()
    qtbot.waitUntil(lambda: bool(engines.made) and engines.made[0].closed)
    assert len(engines.texts) == 3

    monkeypatch.setattr(workdirs, "AUDIOCPP_VERSION", "9.9.9")  # an upgrade's new build
    backend.startConversion()
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)

    book = backend._book
    assert book is not None
    assert len(engines.texts) == 3 + _speakable_chunks(book)  # all of it, again
    assert engines.texts[3:6] == engines.texts[:3]
    assert backend.warnings[0] == (
        "This book was partly voiced before (3 pieces), but that audio was made with a "
        "different build of the voice engine or its models and can't be reused, so the book "
        "starts again from the first piece."
    )


LOST_PROGRESS = (
    "This book was partly voiced before (3 pieces), but that audio was made with a different "
    "build of the voice engine or its models and can't be reused"
)


def _stopped_then_upgraded(
    qtbot: QtBot, backend: Backend, engines: Engines, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three pieces voiced, the book stopped, then an update to the engine."""
    engines.block_at = 3
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(engines.blocked.is_set)
    backend.cancelConversion()
    engines.release.set()
    qtbot.waitUntil(lambda: bool(engines.made) and engines.made[0].closed)
    assert len(engines.texts) == 3
    monkeypatch.setattr(workdirs, "AUDIOCPP_VERSION", "9.9.9")  # an upgrade's new build


def test_a_run_stopped_before_the_note_was_shown_says_it_when_started_again(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The window shows the note with the finished book. A run stopped before then (it
    started from 0% and was cancelled to find out why) mustn't lose it: the next run resumes
    in the new folder and still says why the older audio wasn't used."""
    engines = Engines()
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))
    _stopped_then_upgraded(qtbot, backend, engines, monkeypatch)
    engines.blocked.clear()
    engines.release.clear()
    engines.block_at = 5  # the new run's second piece
    backend.startConversion()
    qtbot.waitUntil(engines.blocked.is_set)
    backend.cancelConversion()
    engines.release.set()
    qtbot.waitUntil(lambda: len(engines.made) == 2 and engines.made[1].closed)

    backend.startConversion()
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)

    assert backend.warnings[0] == (
        f"{LOST_PROGRESS}, so this book was started again from the first piece."
    )
    book = backend._book
    assert book is not None
    new_run = engines.texts[3:]
    assert len(set(new_run)) == _speakable_chunks(book)  # every piece, from the first
    assert new_run[0] == engines.texts[0]


def test_a_run_that_fails_names_the_saved_audio_it_couldnt_reuse(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error banner says why the book started again, so a failed run doesn't lose the
    note either; once shown, it isn't said again."""
    engines = Engines()
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))
    _stopped_then_upgraded(qtbot, backend, engines, monkeypatch)
    engines.fail_from = 5  # the new run's second piece

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert backend.errorMessage.endswith(
        f"{KEPT} {LOST_PROGRESS}, so this book was started again from the first piece."
    )
    engines.fail_from = None
    backend.startConversion()
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)
    assert not any("partly voiced before" in warning for warning in backend.warnings)


@pytest.mark.parametrize("failure", ["start", "synthesize"])
def test_engine_errors_show_in_the_banner(
    qtbot: QtBot,
    make_backend: MakeBackend,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    failure: str,
) -> None:
    engines = Engines()
    if failure == "start":
        engines.start_error = "the voice engine stopped while starting:\nmodel missing"
    else:
        engines.fail_from = 4
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert backend.paused is False
    if failure == "start":
        assert backend.errorMessage == "The voice engine stopped while starting."
        assert "model missing" in caplog.text  # the engine's log line, on stderr
    else:
        assert backend.errorMessage.startswith("No usable audio for c000-p0001-s002-k00")
        assert backend.errorMessage.endswith(
            "The audio made so far is kept, so starting again continues from there."
        )
    assert engines.made[0].thread_id is not None
    assert not list(tmp_path.glob("*.m4b"))


KEPT = " The audio made so far is kept, so starting again continues from there."
# What ffmpeg printed when the book's folder filled up during packaging (a 3 MB tmpfs).
FFMPEG_DISK_FULL_LOG = (
    "[aost#0:0/aac @ 0x55debacd5c00] Error submitting a packet to the muxer: No space left "
    "on device\n    Last message repeated 1 times\n"
    "[out#0/ipod @ 0x55debacd9000] Error muxing a packet\n"
    "[out#0/ipod @ 0x55debacd9000] Error writing trailer: No space left on device\n"
    "[out#0/ipod @ 0x55debacd9000] Error closing file: No space left on device"
)


def _assert_plain(message: str) -> None:
    """One paragraph in plain words: no log lines, error numbers or memory addresses."""
    assert message
    assert "\n" not in message
    assert "[Errno" not in message
    assert "0x" not in message


def _failing_packager(monkeypatch: pytest.MonkeyPatch, code: int, log: str) -> None:
    """Packaging fails as write_m4b does when ffmpeg stops (see test_packaging)."""

    def write(*args: object, **kwargs: object) -> object:
        raise packaging.PackagingError(
            f"ffmpeg failed (exit code {code}). Its last lines of output:\n{log}",
            exit_code=code,
            log_tail=log,
        )

    monkeypatch.setattr("tomecast.convert.write_m4b", write)


@pytest.mark.parametrize("named", [True, False], ids=["file named", "no file named"])
def test_a_full_data_folder_is_one_plain_sentence(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, named: bool
) -> None:
    """A full disk while voicing names the data folder (where the pieces go) and says what
    to do, not "[Errno 28] No space left on device: '…/c000-….wav.partial'"."""
    engines = Engines()

    def disk_full(count: int, output: Path) -> None:
        if count >= 3:
            where = (str(output),) if named else ()  # write() names no file; open() does
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), *where)

    engines.before_piece = disk_full
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    _assert_plain(backend.errorMessage)
    assert backend.errorMessage == (
        f"There isn't enough free space for Tomecast's data folder ({tmp_path / 'data'}). "
        f"Free some space, then press Start again.{KEPT}"
    )


def test_a_full_book_folder_while_packaging_is_one_plain_sentence(
    qtbot: QtBot,
    make_backend: MakeBackend,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """ffmpeg's last lines go to the log, not the banner, which names the book's folder."""
    _failing_packager(monkeypatch, 228, FFMPEG_DISK_FULL_LOG)
    backend = make_backend()
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    _assert_plain(backend.errorMessage)
    assert backend.errorMessage == (
        f"There isn't enough free space for the book's folder ({tmp_path}). "
        f"Free some space, then press Start again.{KEPT}"
    )
    assert "Error closing file: No space left on device" in caplog.text


def test_ffmpeg_failing_for_another_reason_is_one_plain_sentence(
    qtbot: QtBot,
    make_backend: MakeBackend,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    log = "[aac @ 0x5612c0a1f2c0] Unable to set encoding parameters\nConversion failed!"
    _failing_packager(monkeypatch, 1, log)
    backend = make_backend()
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    _assert_plain(backend.errorMessage)
    assert backend.errorMessage == (
        f"Tomecast couldn't put the audiobook together (ffmpeg stopped with exit code 1).{KEPT}"
    )
    assert "Unable to set encoding parameters" in caplog.text


def test_a_download_that_cant_connect_is_one_plain_sentence(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset = dataclasses.replace(
        _test_asset(tmp_path, "model.bin", b"model weights"),
        name="Kokoro voice model",
        url="https://downloads.invalid/kokoro.gguf",
    )

    def refused(*args: object, **kwargs: object) -> object:
        raise urllib.error.URLError(ConnectionRefusedError(errno.ECONNREFUSED, "refused"))

    monkeypatch.setattr("tomecast.downloads.urllib.request.urlopen", refused)  # no network
    backend = make_backend(assets=(asset,))
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    _assert_plain(backend.errorMessage)
    assert backend.errorMessage == (
        "Tomecast couldn't download the Kokoro voice model. Check the internet connection, "
        "then press Start again."
    )


def test_failure_sentences_find_the_cause_and_the_folder(tmp_path: Path) -> None:
    book, data = tmp_path / "books", tmp_path / "data"
    sentence = worker_module.failure_sentence

    def no_space(*filename: str) -> OSError:
        return OSError(errno.ENOSPC, "No space left on device", *filename)

    # A file named in the book's folder, the data folder, or neither.
    output = no_space(str(book / ".Book.1234.partial.m4b"))
    assert "for the book's folder" in sentence(output, book, data)
    inside_both = no_space(str(data / "cache" / "x.wav"))
    assert "for Tomecast's data folder" in sentence(inside_both, tmp_path, data)  # the deeper
    elsewhere = tmp_path / "elsewhere"
    assert sentence(no_space(str(elsewhere / "x.wav")), book, data) == (
        f"There isn't enough free space in {elsewhere}. Free some space, then press Start again."
    )
    # A full disk under a download (no file named) is the data folder's; under packaging,
    # the book's.
    try:
        raise DownloadError("couldn't download it", asset_name="Kokoro voice model") from (
            no_space()
        )
    except DownloadError as error:
        assert "for Tomecast's data folder" in sentence(error, book, data)
    try:
        raise packaging.PackagingError("couldn't run ffmpeg") from no_space()
    except packaging.PackagingError as error:
        assert "for the book's folder" in sentence(error, book, data)
    # The server answered, with an error: not the connection's fault.
    try:
        raise DownloadError("couldn't download it", asset_name="Kokoro voice model") from (
            urllib.error.HTTPError("https://x.invalid/k", 404, "Not Found", None, None)  # type: ignore[arg-type]
        )
    except DownloadError as error:
        assert sentence(error, book, data) == (
            "Tomecast couldn't download the Kokoro voice model: the server answered with error "
            "404. Try again later."
        )
    # The server or a proxy closed the connection early: advice about the connection.
    try:
        raise DownloadError("couldn't download it", asset_name="Kokoro voice model") from (
            ConnectionError("only 2 of its 5 bytes arrived")
        )
    except DownloadError as error:
        assert sentence(error, book, data) == (
            "Tomecast couldn't download the Kokoro voice model. Check the internet connection, "
            "then press Start again."
        )
    # A checksum failure, and everything else, keep their own message.
    checksum = DownloadError("Kokoro voice model failed its checksum check. It wasn't used.")
    assert sentence(checksum, book, data) == (
        "Kokoro voice model failed its checksum check. It wasn't used."
    )
    assert sentence(EngineError("the voice engine stopped"), book, data) == (
        "The voice engine stopped."
    )


# The last 20 lines of an engine's log, as its errors end with them (audiocpp._tail).
ENGINE_LOG = "\n".join(
    f"ggml_vulkan: [{line:02}] request failed at 0x{line:012x}" for line in range(20)
)


def test_an_engine_crash_shows_one_sentence_and_logs_the_rest(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The engine's log used to fill the banner (1,281 px tall at 400x560, with Dismiss off
    the window). The banner says what happened; the log goes to stderr, once."""
    engines = Engines()
    engines.start_error = EngineCrashed(f"the voice engine keeps crashing. Its log:\n{ENGINE_LOG}")
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    _assert_plain(backend.errorMessage)
    assert backend.errorMessage == "The voice engine keeps crashing."
    logged = [r for r in caplog.records if r.name == worker_module.__name__]
    assert [r.levelname for r in logged] == ["ERROR"]
    for line in ENGINE_LOG.splitlines():  # every line of it, once
        assert logged[0].getMessage().count(line) == 1


def test_a_preview_crash_shows_one_sentence_and_logs_the_rest(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    player = shutil.which("true")
    if player is None:
        pytest.skip("needs the `true` command as a stand-in audio player")
    engines = Engines()
    engines.start_error = EngineCrashed(
        f"the voice engine crashed and didn't recover. Its log:\n{ENGINE_LOG}"
    )
    backend = make_backend(engines, player=player)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")

    backend.togglePreview()
    qtbot.waitUntil(lambda: backend.errorMessage != "")

    assert backend.errorMessage == (
        "The preview failed: the voice engine crashed and didn't recover."
    )
    assert ENGINE_LOG in caplog.text


@pytest.mark.parametrize(
    ("error", "banner"),
    [
        # audiocpp.py: a request that crashed it, again and again, or once with no recovery
        (
            EngineCrashed("the voice engine keeps crashing. Its log:"),
            "The voice engine keeps crashing.",
        ),
        (
            EngineCrashed("the voice engine crashed and didn't recover. Its log:"),
            "The voice engine crashed and didn't recover.",
        ),
        # starting, and not starting in time
        (
            EngineCrashed("the voice engine stopped while starting:"),
            "The voice engine stopped while starting.",
        ),
        (
            EngineCrashed("the voice engine didn't start within 120s:"),
            "The voice engine didn't start within 120s.",
        ),
        # the graphics card running out of memory, or lost, partway or at the start
        (
            GpuOutOfMemory(
                "the graphics card ran out of memory and the voice engine stopped. Its log:"
            ),
            "The graphics card ran out of memory and the voice engine stopped.",
        ),
        (
            GpuOutOfMemory("the graphics card ran out of memory while the voice engine started:"),
            "The graphics card ran out of memory while the voice engine started.",
        ),
        (
            GpuDeviceLost(
                "the graphics card was lost (reset by its driver) and the voice engine "
                "stopped. Its log:"
            ),
            "The graphics card was lost (reset by its driver) and the voice engine stopped.",
        ),
        (
            GpuDeviceLost(
                "the graphics card was lost and the voice engine didn't start within 120s:"
            ),
            "The graphics card was lost and the voice engine didn't start within 120s.",
        ),
        (
            GpuUnavailable(
                "the voice engine crashed and didn't start on the graphics card again: "
                "the voice engine stopped while starting:"
            ),
            "The voice engine crashed and didn't start on the graphics card again: the voice "
            "engine stopped while starting.",
        ),
        (
            EngineError(
                "the voice engine couldn't get a free network port on this computer after 5 tries:"
            ),
            "The voice engine couldn't get a free network port on this computer after 5 tries.",
        ),
        # recogniser.py: the listen-back check's speech recogniser
        (
            EngineError("the speech recogniser crashed and didn't recover. Its log:"),
            "The speech recogniser crashed and didn't recover.",
        ),
    ],
)
def test_an_engine_error_with_its_log_is_one_plain_sentence(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, error: EngineError, banner: str
) -> None:
    error.args = (f"{error.args[0]}\n{ENGINE_LOG}",)  # as the engine raises it, log and all

    sentence = worker_module.failure_sentence(error, tmp_path / "books", tmp_path / "data")

    _assert_plain(sentence)
    assert sentence == banner
    assert caplog.text.count(ENGINE_LOG) == 1


def test_ffmpegs_lines_after_a_preview_failure_go_to_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = packaging.PackagingError(
        f"ffmpeg failed (exit code 1). Its last lines of output:\n{FFMPEG_DISK_FULL_LOG}"
    )

    sentence = worker_module._as_sentence(f"The preview failed: {error}")

    assert sentence == "The preview failed: ffmpeg failed (exit code 1)."
    assert FFMPEG_DISK_FULL_LOG in caplog.text


def _refusal(book: Book, voice: str) -> Exception:
    """The error plan_chunks refuses ``book`` with, for ``voice``."""
    try:
        plan_chunks(book, 200, voice=voice)
    except convert_module.UnreadableTextError as error:
        return error
    raise AssertionError("the book wasn't refused")


@pytest.mark.parametrize(
    ("error", "banner"),
    [
        (EngineError("the voice engine stopped"), "The voice engine stopped."),
        (
            EngineError("the Kokoro voice engine needs glibc 2.43 or newer"),
            "The Kokoro voice engine needs glibc 2.43 or newer.",
        ),
        # The layout extra's install command and the voice check's refusal stay whole.
        (
            LayoutUnavailable(
                "The PDF layout add-on needs the 'layout' extra: uv tool install 'tomecast[layout]'"
            ),
            "The PDF layout add-on needs the 'layout' extra: uv tool install 'tomecast[layout]'.",
        ),
        (
            _refusal(
                Book(
                    title="Test",
                    authors=(),
                    language="zh",
                    chapters=(Chapter("學而第一", ("巧言令色，鮮矣仁！",)),),  # the Analects
                ),
                "af_heart",
            ),
            "This book (Chinese, zh) is mostly Chinese characters (Han), but the voice af_heart "
            "reads American English, so it can't read the words: they'd come out as letter "
            "names or noise. The Mandarin Chinese voices read it (see `tomecast voices`).",
        ),
        # Already a sentence, or ending with a colon: as before.
        (EngineError("It stopped!"), "It stopped!"),
        (EngineError("  the engine said:  "), "The engine said:"),
    ],
)
def test_a_one_line_failure_is_unchanged_and_not_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, error: Exception, banner: str
) -> None:
    sentence = worker_module.failure_sentence(error, tmp_path / "books", tmp_path / "data")

    assert sentence == banner
    assert caplog.records == []


def test_a_book_folder_that_cant_be_written_while_packaging_is_one_plain_sentence(
    qtbot: QtBot,
    make_backend: MakeBackend,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Not "[Errno 13] Permission denied: '…/.Short Book.1234abcd.partial.m4b'": the folder
    was writable when Start was pressed, and isn't any more."""

    def denied(*args: object, **kwargs: object) -> object:
        partial = tmp_path / ".Short Book.1234abcd.partial.m4b"
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(partial))

    monkeypatch.setattr("tomecast.convert.write_m4b", denied)
    backend = make_backend()
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    _assert_plain(backend.errorMessage)
    assert backend.errorMessage == (
        f"Tomecast can't save the audiobook in {tmp_path}: permission denied. Move the book to "
        f"a folder you can write to, and open it again.{KEPT}"
    )
    assert "Short Book.1234abcd.partial.m4b" in caplog.text  # the raw error is in the log


def test_a_read_only_data_folder_while_voicing_is_one_plain_sentence(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """A disk that went read-only partway (the kernel does that after disk errors)."""
    engines = Engines()

    def read_only(count: int, output: Path) -> None:
        if count >= 3:
            raise OSError(errno.EROFS, os.strerror(errno.EROFS), str(output))

    engines.before_piece = read_only
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    _assert_plain(backend.errorMessage)
    assert backend.errorMessage == (
        f"Tomecast can't use its data folder ({tmp_path / 'data'}): its disk is read-only. "
        f"Check that you can write there, then press Start again.{KEPT}"
    )


def test_folders_that_cant_be_written_are_named_plainly(tmp_path: Path) -> None:
    book, data = tmp_path / "books", tmp_path / "data"
    sentence = worker_module.failure_sentence

    def failed(code: int, *filename: str) -> OSError:
        return OSError(code, os.strerror(code), *filename)

    for code in (errno.EACCES, errno.EPERM):
        assert sentence(failed(code, str(book / "x.m4b")), book, data) == (
            f"Tomecast can't save the audiobook in {book}: permission denied. Move the book to "
            "a folder you can write to, and open it again."
        )
    assert sentence(failed(errno.EROFS, str(book / "x.m4b")), book, data) == (
        f"Tomecast can't save the audiobook in {book}: its disk is read-only. Move the book to "
        "a folder you can write to, and open it again."
    )
    assert sentence(failed(errno.ENAMETOOLONG, str(book / "x.m4b")), book, data) == (
        f"Tomecast can't save the audiobook in {book}: a file name there is too long for its "
        "disk. Move the book to a folder with a shorter path, and open it again."
    )
    assert sentence(failed(errno.EACCES, str(data / "cache" / "x.wav")), book, data) == (
        f"Tomecast can't use its data folder ({data}): permission denied. Check that you can "
        "write there, then press Start again."
    )
    elsewhere = tmp_path / "elsewhere"
    assert sentence(failed(errno.EROFS, str(elsewhere / "x")), book, data) == (
        f"Tomecast can't use {elsewhere}: its disk is read-only. Check that you can write "
        "there, then press Start again."
    )
    # Under a download that couldn't be saved: the data folder's, said for the AI layout pass.
    try:
        raise DownloadError("couldn't download it", asset_name="Docling Heron") from failed(
            errno.EACCES, str(data / "models" / "heron.onnx")
        )
    except DownloadError as error:
        assert sentence(error, book, data, again=worker_module.LAYOUT_AGAIN) == (
            f"Tomecast can't use its data folder ({data}): permission denied. Check that you "
            "can write there, then turn on Read complex layouts with AI again."
        )
    # A connection the computer refused (a firewall) is the download's, not a folder's.
    try:
        raise DownloadError("couldn't download it", asset_name="Kokoro voice model") from (
            urllib.error.URLError(PermissionError(errno.EPERM, "Operation not permitted"))
        )
    except DownloadError as error:
        assert sentence(error, book, data) == (
            "Tomecast couldn't download the Kokoro voice model. Check the internet connection, "
            "then press Start again."
        )
    # One that names no file keeps its own text, as does any other error number.
    assert sentence(failed(errno.EACCES), book, data) == "[Errno 13] Permission denied."
    assert sentence(failed(errno.EIO, str(book / "x.m4b")), book, data) == (
        f"[Errno 5] Input/output error: '{book / 'x.m4b'}'."
    )


def test_text_the_voice_has_no_sound_for_is_refused_before_voicing(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    # Cherokee: eSpeak NG has no sound for any of it, so this piece would have stopped the
    # book when its turn came, after everything before it was voiced.
    pages = [Page("c1.xhtml", "<p>It was a dark night.</p><p>ᏣᎳᎩ</p><p>Then it stopped.</p>")]
    book = build_epub(tmp_path / "cherokee.epub", pages, toc=[NavPoint("One", "c1.xhtml")])
    engines = Engines()
    backend = make_backend(engines)
    _open(qtbot, backend, book)

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert re.fullmatch(
        r"The voice has nothing to say for c\d{3}-p0002-s000-k00 \('ᏣᎳᎩ'\): it has no sound "
        r"for any of its letters\. Add a pronunciation fix for it \(see the README\), or take "
        r"it out of the book\.",
        backend.errorMessage,
    )
    assert engines.texts == []
    assert not list(tmp_path.glob("*.m4b"))


# The voice check (architecture §4) runs in the window too, with the voice that reads the
# book once it's routed.

_ANALECTS = (  # 論語 (the Analects), public domain
    "子曰：學而時習之，不亦說乎？有朋自遠方來，不亦樂乎？人不知而不慍，不亦君子乎？",
    "子曰：巧言令色，鮮矣仁！",
)


@pytest.mark.parametrize(
    ("chosen", "reads"),
    [
        ("af_heart", "af_heart reads American English"),  # the window's default voice
        # The premium voice gives a Chinese book to the closest Kokoro voice, which is
        # refused before the premium voice's 1.8 GB download.
        ("UK_George", "bm_george reads British English"),
    ],
)
def test_a_book_the_voice_cant_read_is_refused_before_anything_is_downloaded(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, chosen: str, reads: str
) -> None:
    """A Chinese book with an English voice would be voiced for hours as letter names or
    noise. The banner says why, and names the voices that read it."""
    pages = [Page("c1.xhtml", "".join(f"<p>{line}</p>" for line in _ANALECTS))]
    book = build_epub(tmp_path / "lunyu.epub", pages, toc=[NavPoint("學而第一", "c1.xhtml")],
                      title="論語", language="zh")  # fmt: skip
    asset = _test_asset(tmp_path, "voice.bin", b"a voice")
    engines = Engines()
    backend = make_backend(engines, assets=(asset,), gpu=True)
    _open(qtbot, backend, book)
    backend.setVoice(chosen)
    stages: list[str] = []
    backend.stageChanged.connect(lambda: stages.append(backend.stage))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert backend.errorMessage == (
        f"This book (Chinese, zh) is mostly Chinese characters (Han), but the voice {reads}, "
        "so it can't read the words: they'd come out as letter names or noise. The Mandarin "
        "Chinese voices read it (see `tomecast voices`)."
    )
    assert engines.texts == []
    assert not any(engine.started for engine in engines.made)
    assert "downloading" not in stages
    assert not is_installed(asset, tmp_path / "data")
    assert not list((tmp_path / "data" / "cache").glob("convert-*"))  # no work folder either
    assert not list(tmp_path.glob("*.m4b"))


def test_a_greek_quotation_is_voiced_and_named_in_the_done_notes(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    pages = [Page("c1.xhtml", "<p>As Homer wrote, ἐπὶ οἴνοπα πόντον, the sea was dark.</p>"
                              "<p>The ship sailed on.</p>")]  # fmt: skip
    book = build_epub(tmp_path / "homer.epub", pages, toc=[NavPoint("The Sea", "c1.xhtml")])
    engines = Engines()
    backend = make_backend(engines)
    _open(qtbot, backend, book)

    _convert(qtbot, backend)

    assert backend.screen == "done", backend.errorMessage
    assert backend.warnings == [
        "Chapter 1, “The Sea”, has Greek text that the voice af_heart can't read, so it will "
        "come out as letter names or noise: “επι οινοπα πόντον”."
    ]
    # Kept, every word: the warning is all. (The English rules make polytonic Greek plain.)
    assert engines.texts == _speakable_texts(backend)
    assert "As Homer wrote, επι οινοπα πόντον, the sea was dark." in engines.texts


def test_the_voice_check_notes_come_after_the_language_note(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """A French book with a Hebrew word, read by the default English voice: routing's note on
    the language first, then the chapter's, as the command line prints them."""
    pages = [Page("c1.xhtml", "<p>Il a écrit « שָׁלוֹם עֲלֵיכֶם » sur le mur, et il est parti.</p>")]
    book = build_epub(tmp_path / "mur.epub", pages, toc=[NavPoint("Le mur", "c1.xhtml")],
                      title="Le mur", language="fr")  # fmt: skip
    engines = Engines()
    backend = make_backend(engines)
    _open(qtbot, backend, book)

    _convert(qtbot, backend)

    assert backend.screen == "done", backend.errorMessage
    language, script = backend.warnings
    assert language.startswith("This book's language is French (fr), but the voice af_heart ")
    assert script.startswith("Chapter 1, “Le mur”, has Hebrew text that the voice af_heart ")
    assert engines.texts == _speakable_texts(backend)


def test_a_piece_the_voice_has_no_sound_for_is_found_by_the_voices_language(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """The Hindi voices say Devanagari digits, the English ones say nothing. In a French book
    (no rules turn them into words yet) read by af_heart, the piece would have stopped the
    book when its turn came."""
    pages = [Page("c1.xhtml", "<p>Il commença.</p><p>१९४७</p><p>Il finit.</p>")]
    book = build_epub(tmp_path / "an.epub", pages, toc=[NavPoint("Un", "c1.xhtml")],
                      title="Un an", language="fr")  # fmt: skip
    engines = Engines()
    backend = make_backend(engines)
    _open(qtbot, backend, book)

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert re.fullmatch(
        r"The voice has nothing to say for c\d{3}-p0002-s000-k00 \('१९४७'\): it has no sound "
        r"for any of its letters\. .*",
        backend.errorMessage,
    )
    assert engines.texts == []


def test_an_english_book_is_voiced_as_before_the_voice_check(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """Accents, a French phrase and a lone Greek letter (said by its name) are no stretch of a
    script the voice can't read: no note, and the same pieces as without the check."""
    pages = [Page("c1.xhtml", "<p>The café was naïve, à la mode. The letter α was small.</p>"
                              "<p>Then it stopped, and the stars came out.</p>")]  # fmt: skip
    book = build_epub(tmp_path / "cafe.epub", pages, toc=[NavPoint("The Café", "c1.xhtml")])
    engines = Engines()
    backend = make_backend(engines)
    _open(qtbot, backend, book)

    _convert(qtbot, backend)

    assert backend.screen == "done", backend.errorMessage
    assert backend.warnings == []
    assert engines.texts == _speakable_texts(backend)


def test_an_unsupported_system_is_reported(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    def check() -> None:
        raise EngineError("the Kokoro voice engine needs glibc 2.43 or newer")

    engines = Engines()
    backend = make_backend(engines, system_check=check)
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert backend.errorMessage == "The Kokoro voice engine needs glibc 2.43 or newer."
    assert engines.made == []


def test_an_existing_audiobook_is_never_overwritten(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    existing = tmp_path / "Short Book.m4b"
    existing.write_bytes(b"an earlier audiobook")
    backend = make_backend()
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.outputPath == str(tmp_path / "Short Book (2).m4b")
    assert existing.read_bytes() == b"an earlier audiobook"


def test_output_names_are_safe_and_unique(tmp_path: Path) -> None:
    assert safe_file_name("Either/Or: A Fragment\nof Life") == "Either-Or - A Fragment of Life"
    assert safe_file_name("...Hidden") == "Hidden"
    assert len(safe_file_name("é" * 300).encode()) <= 200
    (tmp_path / "Book.m4b").write_bytes(b"")
    (tmp_path / "Book (2).m4b").write_bytes(b"")

    assert unique_output(tmp_path, "Book") == tmp_path / "Book (3).m4b"
    assert unique_output(tmp_path, "/") == tmp_path / "-.m4b"
    assert unique_output(tmp_path, "  ") == tmp_path / "Audiobook.m4b"


def test_missing_engine_files_are_downloaded_first(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    source = tmp_path / "source" / "model.bin"
    source.parent.mkdir()
    source.write_bytes(b"model weights")
    asset = Asset(
        name="Test voice model",
        url=source.as_uri(),
        sha256=hashlib.sha256(b"model weights").hexdigest(),
        size=13,
        path="models/model.bin",
    )
    backend = make_backend(assets=(asset,))
    _open(qtbot, backend, _short_book(tmp_path))
    stages: list[str] = []
    labels: list[str] = []
    backend.stageChanged.connect(lambda: stages.append(backend.stage))
    backend.downloadLabelChanged.connect(lambda: labels.append(backend.downloadLabel))

    _convert(qtbot, backend)

    assert backend.screen == "done", backend.errorMessage
    assert stages[:2] == ["downloading", "starting"]
    assert stages[-2:] == ["voicing", "packaging"]
    assert labels[0] == "DOWNLOADING ONCE · TEST VOICE MODEL · 0% OF <1 MB"
    assert labels[-1] == "DOWNLOADING ONCE · TEST VOICE MODEL · 100% OF <1 MB"
    assert is_installed(asset, tmp_path / "data")


# --- Preview and shutting down ---------------------------------------------------------------


def test_previews_need_an_audio_player(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines, player=None)
    _open(qtbot, backend, _short_book(tmp_path))

    assert backend.previewAvailable is False
    backend.togglePreview()

    assert backend.previewPlaying is False
    assert engines.made == []


@pytest.mark.parametrize("speed", [1.75, 2.0])
def test_a_fast_book_from_the_window_keeps_its_time_stretch(
    qtbot: QtBot,
    make_backend: MakeBackend,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    speed: float,
) -> None:
    """Above 1.5x the voice speaks at 1.5x and the packager stretches the rest, as the command
    line does. The worker wraps the engine to measure it, and the wrapper must pass the speed
    split on, or the book comes out at 1.5x whatever was chosen."""
    packaged: list[float] = []
    write_m4b = packaging.write_m4b  # what convert_book calls

    def recording(*args: Any, tempo: float = 1.0, **kwargs: Any) -> Any:
        packaged.append(tempo)
        return write_m4b(*args, tempo=tempo, **kwargs)

    monkeypatch.setattr(convert_module, "write_m4b", recording)
    backend = make_backend(Engines())
    _open(qtbot, backend, _short_book(tmp_path))
    backend.setSpeed(speed)
    _convert(qtbot, backend)

    assert backend.screen == "done"
    voice_speed, tempo = split_speed(speed)
    assert voice_speed == 1.5
    assert packaged == [pytest.approx(tempo)]
    assert tempo > 1.0


def test_a_fast_preview_is_time_stretched_like_the_book(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    player = shutil.which("true")
    if player is None:
        pytest.skip("needs the `true` command as a stand-in audio player")
    engines = Engines()
    backend = make_backend(engines, player=player)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    text = backend.previewText
    seconds: dict[float, float] = {}
    for speed in (1.0, 3.0):  # 3x is voiced at 1.5x and stretched by 2
        backend.setSpeed(speed)
        backend.togglePreview()
        qtbot.waitUntil(lambda: not backend.previewPlaying)
        assert backend.errorMessage == ""
        assert backend._preview_cache is not None
        seconds[speed] = wav_info(
            preview_file(backend._preview_cache, "af_heart", speed, text)
        ).seconds
    assert seconds[3.0] == pytest.approx(seconds[1.0] / 2, rel=0.05)
    assert engines.texts == [text, text]  # the whole sentence was voiced both times


def test_a_preview_is_voiced_once_and_the_engine_stops_at_shutdown(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    player = shutil.which("true")
    if player is None:
        pytest.skip("needs the `true` command as a stand-in audio player")
    engines = Engines()
    backend = make_backend(engines, player=player)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    assert backend.previewAvailable is True
    assert backend.previewText == "It was a dark night."

    backend.togglePreview()
    assert backend.previewPlaying is True
    qtbot.waitUntil(lambda: not backend.previewPlaying)
    assert backend.errorMessage == ""
    assert engines.texts == ["It was a dark night."]

    backend.togglePreview()  # the same voice, speed and text: played from the cache
    qtbot.waitUntil(lambda: not backend.previewPlaying)
    backend.setVoice("am_adam")
    backend.togglePreview()  # another voice: the running engine voices it
    qtbot.waitUntil(lambda: not backend.previewPlaying)

    assert engines.texts == ["It was a dark night.", "It was a dark night."]
    assert len(engines.made) == 1
    engine = engines.made[0]
    assert engine.started and not engine.closed  # kept running between previews
    assert engine.voice == "am_adam"

    backend.shutdown()

    assert engine.closed
    assert backend.worker_thread.isFinished()


def test_shutdown_cancels_a_running_conversion_and_joins_the_thread(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    engines.block_at = 2
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(engines.blocked.is_set)
    control = _control(backend)

    engines.release.set()
    backend.shutdown()

    assert control.cancelled
    assert backend.worker_thread.isFinished()
    assert engines.made[0].closed
    assert len(engines.texts) == 2
    assert not list(tmp_path.glob("*.m4b"))
    backend.shutdown()  # a second call does nothing


def test_flagged_sections_between_read_ones_take_the_nearer_ends_label() -> None:
    """Contents after a preface that's read are front matter, and an "Also by" list between
    an afterword and the notes is back matter."""
    kinds = [Matter.FRONT, None, Matter.CONTENTS, None, None, None, Matter.ALSO_BY, None]
    front, back = "FRONT MATTER", "BACK MATTER"

    assert matter_labels(kinds) == [front, "", front, "", "", "", back, ""]
    assert matter_labels([Matter.FRONT, Matter.INDEX]) == [front, front]  # all flagged
    assert matter_labels([None, Matter.INDEX]) == ["", back]


# --- Untitled sections ------------------------------------------------------------------------


@pytest.mark.parametrize("title", ["", "   ", "\n"])
def test_a_section_without_a_title_is_called_untitled(title: str) -> None:
    assert display_title(title) == "Untitled section"
    model = ChapterModel()
    book = Book("B", (), None, (Chapter(title, ("Some words here.",)), Chapter("Named", ("x",))))
    model.set_book(book, skip_front_matter=False)
    assert [row["title"] for row in _rows(model)] == ["Untitled section", "Named"]
    assert model.sections[0].label == "UNTITLED SECTION"  # the converting screen's label


# --- Pause and cancel by stage -----------------------------------------------------------------


class SlowPackaging:
    """Wraps ``convert.write_m4b`` so a test can act while the audiobook is being packaged."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from tomecast.packaging import write_m4b as real

        self.entered = threading.Event()
        self.release = threading.Event()
        self.before: Callable[[], None] | None = None  # runs just before packaging

        def slow(*args: object, **kwargs: object) -> object:
            if self.before is not None:
                self.before()
            self.entered.set()
            self.release.wait(timeout=10)
            return real(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr("tomecast.convert.write_m4b", slow)


def test_cancel_and_pause_do_nothing_while_packaging(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packaging = SlowPackaging(monkeypatch)
    backend = make_backend()
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(lambda: backend.stage == "packaging")

    backend.cancelConversion()
    backend.pauseConversion()

    assert backend.screen == "converting"  # not "Stopped"
    assert backend.errorMessage == ""
    assert backend.paused is False
    packaging.release.set()
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)
    assert backend.errorMessage == ""
    assert (tmp_path / "Short Book.m4b").is_file()  # and the book really was written


def test_a_cancel_that_arrives_after_packaging_began_is_refused(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The window still shows "voicing" (the stage message is on its way), but the worker has
    already committed to packaging: Cancel must not claim to have stopped anything."""
    packaging = SlowPackaging(monkeypatch)
    backend = make_backend()
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(packaging.entered.is_set)
    backend._update("stage", "voicing")  # the window hasn't heard about packaging yet

    backend.cancelConversion()
    backend.pauseConversion()

    assert backend.screen == "converting"
    assert backend.errorMessage == ""
    assert backend.paused is False
    packaging.release.set()
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)
    assert (tmp_path / "Short Book.m4b").is_file()


def test_cancelling_on_the_last_piece_writes_nothing(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    total = sum(1 for _ in _speakable_texts(backend))
    engines.block_at = total
    backend.startConversion()
    qtbot.waitUntil(engines.blocked.is_set)

    backend.cancelConversion()
    engines.release.set()  # the last piece finishes; the checkpoint before packaging stops it
    qtbot.waitUntil(lambda: bool(engines.made) and engines.made[0].closed)

    assert backend.screen == "voice"
    assert backend.errorMessage == STOPPED_MESSAGE
    assert not list(tmp_path.glob("*.m4b"))
    assert not list(tmp_path.glob(".*.partial.m4b"))


def _speakable_texts(backend: Backend) -> list[str]:
    book = backend._book
    assert book is not None
    return [
        chunk.text
        for chunks in plan_chunks(book, FakeEngine.max_chars)
        for chunk in chunks
        if chunk.speakable
    ]


def test_pause_works_only_while_voicing(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    entered = threading.Event()
    from tomecast.downloads import ensure as real_ensure

    def slow_ensure(*args: object, **kwargs: object) -> object:
        entered.set()
        release.wait(timeout=10)
        return real_ensure(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("tomecast.downloads.ensure", slow_ensure)
    asset = _test_asset(tmp_path, "model.bin", b"model weights")
    backend = make_backend(assets=(asset,))
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(lambda: entered.is_set() and backend.stage == "downloading")

    backend.pauseConversion()

    assert backend.paused is False  # nothing to pause between pieces yet
    assert _control(backend).paused is False
    release.set()
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)


# --- A book finishing its read during a conversion -----------------------------------------------


def test_start_waits_while_another_book_is_being_read(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    other = _book_with_front_matter(tmp_path)

    backend.openBook(_url(other))
    assert backend.loading is True
    backend.startConversion()

    assert backend.screen == "voice"  # Start did nothing: the read would replace this book
    assert backend._control is None

    qtbot.waitUntil(lambda: backend.screen == "chapters")
    assert backend.bookTitle == "Test Book"
    assert engines.made == []


def test_a_book_read_finishing_mid_conversion_is_dropped(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    engines.block_at = 2
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(engines.blocked.is_set)
    control = _control(backend)

    # A read that was still running when Start was pressed now finishes.
    stranger = Book("Stranger", ("Z",), None, (Chapter("Elsewhere", ("Not this one.",)),))
    backend._read_job = 99
    backend._update("loading", True)
    backend._worker.bookRead.emit(99, BookRead(stranger))
    qtbot.waitUntil(lambda: not backend.loading)

    assert backend.screen == "converting"  # the conversion is not stranded…
    assert backend.bookTitle == "Short Book"  # …and the other book was not taken over
    assert backend.chapters.rowCount() == 2
    assert backend._control is control

    backend.cancelConversion()  # still cancellable
    assert backend.screen == "voice"
    assert backend.errorMessage == STOPPED_MESSAGE
    assert control.cancelled
    engines.release.set()
    qtbot.waitUntil(lambda: bool(engines.made) and engines.made[0].closed)


def test_shutdown_after_a_dropped_read_does_not_wait_for_the_conversion(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    engines.block_at = 2
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(engines.blocked.is_set)
    control = _control(backend)
    backend._read_job = 99
    backend._worker.bookRead.emit(99, BookRead(Book("Stranger", ("Z",), None, ())))

    engines.release.set()
    backend.shutdown()

    assert control.cancelled
    assert backend.worker_thread.isFinished()
    assert len(engines.texts) == 2  # it stopped after the piece in progress, not at the end
    assert not list(tmp_path.glob("*.m4b"))


# --- Chapter ticks and resuming -------------------------------------------------------------------


def test_untick_after_a_cancel_keeps_the_chunks_already_voiced(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """Chunk IDs use the book's own chapter numbers, so unticking an earlier section between
    two runs doesn't make the later ones voice again."""
    engines = Engines()
    engines.block_at = 7  # the 7th piece is chapter 2's first sentence
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(engines.blocked.is_set)
    backend.cancelConversion()
    engines.release.set()
    qtbot.waitUntil(lambda: bool(engines.made) and engines.made[0].closed)
    first_run = list(engines.texts)
    assert first_run[-1] == "Morning came."

    backend.goTo("chapters")
    backend.setChapterSelected(0, False)
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)

    second_run = engines.texts[len(first_run) :]
    assert second_run == ["The birds sang.", "Everyone woke up at last."]
    book = backend._book
    assert book is not None
    chapter_two = [c.text for c in plan_chunks(book, FakeEngine.max_chars, [1])[0]]
    assert chapter_two == ["Chapter two", "Morning came.", "The birds sang.",
                           "Everyone woke up at last."]  # fmt: skip
    # Every sentence of the ticked section was voiced, once, across the two runs.
    assert [t for t in engines.texts if t in chapter_two] == chapter_two
    assert backend.doneSummary.startswith("OF AUDIO · 1 CHAPTER · ")
    assert (tmp_path / "Short Book.m4b").is_file()


def test_the_window_passes_the_whole_book_and_the_ticked_indices(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    engines.block_at = 1
    backend = make_backend(engines)
    _open(qtbot, backend, _book_with_front_matter(tmp_path))  # rows 2, 3, 4 are ticked
    jobs: list[object] = []
    backend._jobRequested.connect(jobs.append)

    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(engines.blocked.is_set)

    job = jobs[-1]
    assert job.chapters == (2, 3, 4)  # type: ignore[attr-defined]
    assert len(job.book.chapters) == 5  # type: ignore[attr-defined]
    engines.release.set()
    backend.cancelConversion()


# --- Never overwriting, even later ---------------------------------------------------------------


def test_a_file_that_appears_while_converting_is_not_overwritten(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    taken = tmp_path / "Short Book.m4b"
    packaging = SlowPackaging(monkeypatch)

    def someone_saves_a_file() -> None:
        taken.write_bytes(b"saved after Start was pressed")

    packaging.before = someone_saves_a_file
    packaging.release.set()
    backend = make_backend()
    _open(qtbot, backend, _short_book(tmp_path))
    assert not taken.exists()  # free when Start is pressed

    _convert(qtbot, backend)

    assert backend.screen == "done", backend.errorMessage
    assert backend.outputPath == str(tmp_path / "Short Book (2).m4b")
    assert (tmp_path / "Short Book (2).m4b").is_file()
    assert taken.read_bytes() == b"saved after Start was pressed"
    assert backend.doneSummary.startswith("OF AUDIO · 2 CHAPTERS")


# --- MP3 output ---------------------------------------------------------------------------


def test_the_output_format_is_remembered(make_backend: MakeBackend, tmp_path: Path) -> None:
    backend = make_backend()
    assert backend.outputFormat == "m4b"
    changes: list[str] = []
    backend.outputFormatChanged.connect(lambda: changes.append(backend.outputFormat))

    backend.setOutputFormat("mp3")
    backend.setOutputFormat("mp3")  # no change, no signal
    backend.setOutputFormat("wav")  # not a format: ignored

    assert changes == ["mp3"]
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    assert settings.value("outputFormat") == "mp3"
    assert make_backend().outputFormat == "mp3"  # the next window remembers


def test_a_bad_saved_format_falls_back_to_m4b(tmp_path: Path, make_backend: MakeBackend) -> None:
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("outputFormat", "ogg")
    settings.sync()
    assert make_backend().outputFormat == "m4b"


def test_unique_output_names_a_folder_for_mp3(tmp_path: Path) -> None:
    assert unique_output(tmp_path, "Book", "mp3") == tmp_path / "Book"
    (tmp_path / "Book").mkdir()
    (tmp_path / "Book.m4b").write_bytes(b"")  # a different kind of output: no clash
    assert unique_output(tmp_path, "Book", "mp3") == tmp_path / "Book (2)"
    assert unique_output(tmp_path, "Book") == tmp_path / "Book (2).m4b"


def test_converting_to_mp3_writes_a_folder_and_opens_it(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = make_backend()
    backend.setOutputFormat("mp3")
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.errorMessage == ""
    assert backend.screen == "done"
    folder = tmp_path / "Short Book"
    assert sorted(p.name for p in folder.iterdir()) == [
        "01 - Chapter 1 - The Night.mp3",
        "02 - Chapter 2.mp3",
    ]
    assert not list(tmp_path.glob("*.m4b"))
    assert backend.outputPath == str(folder)
    assert re.fullmatch(r"OF AUDIO · 2 MP3 FILES · <1 MB · MADE IN \d+ SEC", backend.doneSummary)

    opened: list[QUrl] = []

    class FakeDesktop:
        @staticmethod
        def openUrl(url: QUrl) -> bool:
            opened.append(url)
            return True

    monkeypatch.setattr(backend_module, "QDesktopServices", FakeDesktop)
    backend.openOutputFolder()
    assert opened == [_url(folder)]  # the folder itself, not the one holding it


def test_one_mp3_chapter_is_one_file(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    backend.setOutputFormat("mp3")
    _open(qtbot, backend, _short_book(tmp_path))
    backend.setChapterSelected(0, False)

    _convert(qtbot, backend)

    assert backend.doneSummary.startswith("OF AUDIO · 1 MP3 FILE · ")


# --- What Start will download -------------------------------------------------------------


def _test_asset(folder: Path, name: str, content: bytes, size: int | None = None) -> Asset:
    source = folder / "source" / name
    source.parent.mkdir(exist_ok=True)
    source.write_bytes(content)
    return Asset(
        name=f"Test {name}",
        url=source.as_uri(),
        sha256=hashlib.sha256(content).hexdigest(),
        size=len(content) if size is None else size,
        path=f"models/{name}",
    )


def _install(asset: Asset, root: Path, content: bytes, *, verified: bool = True) -> None:
    """Put ``asset`` in place as a download does: the file, plus its verified marker (which a
    damaged file, ``verified=False``, never gets)."""
    target = root / asset.path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    if verified:
        mark_verified(asset, root)


def test_download_note_says_what_start_will_download(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engine_asset = _test_asset(tmp_path, "engine.bin", b"engine", size=1_500_000)
    voice_asset = _test_asset(tmp_path, "voice.bin", b"voice", size=270_000_001)
    backend = make_backend(assets=(engine_asset, voice_asset))
    _open(qtbot, backend, _short_book(tmp_path))
    notes: list[str] = []
    backend.downloadNoteChanged.connect(lambda: notes.append(backend.downloadNote))

    backend.goTo("voice")  # nothing installed: both are missing (1.5 + 270.000001, rounded up)
    assert backend.downloadNote == "STARTING DOWNLOADS THE VOICE ONCE · 272 MB"

    backend.goTo("chapters")
    _install(engine_asset, tmp_path / "data", b"engine")
    backend.goTo("voice")  # only the missing voice counts
    assert backend.downloadNote == "STARTING DOWNLOADS THE VOICE ONCE · 271 MB"

    backend.goTo("chapters")
    _install(voice_asset, tmp_path / "data", b"a damaged file", verified=False)  # still missing
    backend.goTo("voice")
    assert backend.downloadNote == "STARTING DOWNLOADS THE VOICE ONCE · 271 MB"

    backend.goTo("chapters")
    _install(voice_asset, tmp_path / "data", b"voice")
    backend.goTo("voice")  # everything is installed
    assert backend.downloadNote == ""
    assert notes == [
        "STARTING DOWNLOADS THE VOICE ONCE · 272 MB",
        "STARTING DOWNLOADS THE VOICE ONCE · 271 MB",
        "",
    ]


def test_download_note_clears_after_the_downloads_finish(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    # Its real size: a download that isn't the pinned size is refused.
    asset = _test_asset(tmp_path, "model.bin", b"w" * 2_000_000)
    backend = make_backend(assets=(asset,))
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    assert backend.downloadNote == "STARTING DOWNLOADS THE VOICE ONCE · 2 MB"
    notes: list[str] = []
    backend.downloadNoteChanged.connect(lambda: notes.append(backend.downloadNote))

    backend.startConversion()
    qtbot.waitUntil(lambda: backend.stage not in ("downloading", "starting") or bool(notes))

    assert notes == [""]  # cleared once the files were in, while the conversion carries on
    assert backend.downloadNote == ""
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)
    assert backend.downloadNote == ""


def test_download_note_is_back_after_a_failed_download(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asset = _test_asset(tmp_path, "model.bin", b"model weights", size=2_000_000)
    (tmp_path / "source" / "model.bin").write_bytes(b"changed on the server")  # not the pinned file
    backend = make_backend(assets=(asset,))
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")

    backend.startConversion()
    qtbot.waitUntil(lambda: backend.screen == "voice" and bool(backend.errorMessage))

    assert backend.downloadNote == "STARTING DOWNLOADS THE VOICE ONCE · 2 MB"


def test_no_assets_means_no_note(qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path) -> None:
    backend = make_backend()
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    assert backend.downloadNote == ""


# --- The graphics card -----------------------------------------------------------------------

NVIDIA = "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU"


def test_no_graphics_driver_means_no_gpu_row(make_backend: MakeBackend) -> None:
    backend = make_backend(gpu=False)
    assert backend.gpuAvailable is False
    assert backend.useGpu is True  # the saved choice defaults to on, it just isn't offered
    assert backend.gpuName == ""
    assert backend.hardwareLabel.startswith("CPU · ")


def test_the_graphics_card_is_on_by_default_and_named_once_found(
    qtbot: QtBot, make_backend: MakeBackend
) -> None:
    backend = make_backend(gpu=True, scan=NVIDIA)
    assert backend.gpuAvailable is True
    assert backend.useGpu is True
    names: list[str] = []
    backend.gpuNameChanged.connect(lambda: names.append(backend.gpuName))

    qtbot.waitUntil(lambda: backend.gpuName != "")

    assert backend.gpuName == NVIDIA
    assert names == [NVIDIA]
    assert backend.hardwareLabel == "NVIDIA RTX PRO 1000"


def test_the_start_up_scan_only_runs_when_a_driver_is_there(
    qtbot: QtBot, make_backend: MakeBackend
) -> None:
    backend = make_backend(gpu=False, scan=NVIDIA)
    qtbot.wait(100)
    assert backend.gpuName == ""


def test_the_graphics_card_choice_is_saved(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend(gpu=True)
    changes: list[bool] = []
    backend.useGpuChanged.connect(lambda: changes.append(backend.useGpu))

    backend.setUseGpu(False)
    backend.setUseGpu(False)  # no change, no signal

    assert backend.useGpu is False
    assert changes == [False]
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    assert settings.value("useGpu") in (False, "false")
    assert make_backend(gpu=True).useGpu is False  # the next window remembers


def test_turning_the_card_off_shows_the_cpu_label(qtbot: QtBot, make_backend: MakeBackend) -> None:
    backend = make_backend(gpu=True, scan=NVIDIA)
    qtbot.waitUntil(lambda: backend.hardwareLabel == "NVIDIA RTX PRO 1000")

    backend.setUseGpu(False)
    assert re.fullmatch(r"CPU · \d+ THREADS?", backend.hardwareLabel)
    backend.setUseGpu(True)
    assert backend.hardwareLabel == "NVIDIA RTX PRO 1000"


# What a fresh install downloads for each choice: one engine build, plus eSpeak and Kokoro.
GPU_DOWNLOADS = (AUDIOCPP_VULKAN, ESPEAK_NG, KOKORO_Q8)
CPU_DOWNLOADS = (AUDIOCPP_CPU, ESPEAK_NG, KOKORO_Q8)


def _note_for(assets: tuple[Asset, ...]) -> str:
    """The voice screen's note for downloading ``assets``, from their pinned sizes (rounded up
    to whole MB, as test_download_note_says_what_start_will_download checks)."""
    mb = math.ceil(sum(asset.size for asset in assets) / 1_000_000)
    return f"STARTING DOWNLOADS THE VOICE ONCE · {mb:,} MB"


def test_the_download_note_follows_the_engine_the_choice_needs(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    # The two engine builds differ in size, so the note tells them apart.
    assert _note_for(GPU_DOWNLOADS) != _note_for(CPU_DOWNLOADS)
    backend = make_backend(gpu=True, assets=None)
    _open(qtbot, backend, _short_book(tmp_path))

    backend.goTo("voice")  # nothing installed
    assert backend.downloadNote == _note_for(GPU_DOWNLOADS)
    backend.setUseGpu(False)
    assert backend.downloadNote == _note_for(CPU_DOWNLOADS)
    backend.setUseGpu(True)
    assert backend.downloadNote == _note_for(GPU_DOWNLOADS)


def test_without_a_driver_the_cpu_engine_is_what_gets_downloaded(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend(gpu=False, assets=None)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    assert backend.downloadNote == _note_for(CPU_DOWNLOADS)


def test_an_installed_engine_build_is_not_downloaded_again(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    _fake_build(AUDIOCPP_VULKAN, tmp_path / "data")
    backend = make_backend(gpu=True, assets=None)
    _open(qtbot, backend, _short_book(tmp_path))

    backend.goTo("voice")  # the Vulkan build is there; eSpeak and Kokoro aren't
    assert backend.downloadNote == _note_for((ESPEAK_NG, KOKORO_Q8))
    backend.setUseGpu(False)  # the CPU build is a separate download
    assert backend.downloadNote == _note_for(CPU_DOWNLOADS)


def _fake_build(asset: Asset, root: Path, sha256: str | None = None) -> Path:
    """Put an extracted build of ``asset`` (the pinned one, or another) where it goes."""
    sha = sha256 or asset.sha256
    folder = root / asset.path / sha[:12]
    folder.mkdir(parents=True)
    (folder / ".tomecast-sha256").write_text(sha + "\n")
    return folder


def test_an_engine_update_says_so_in_the_download_note(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    root = tmp_path / "data"
    # Tomecast 0.1.x left upstream's Vulkan build here; eSpeak and Kokoro are current.
    legacy = root / "engines" / "audiocpp-0.9.4-vulkan"
    legacy.mkdir(parents=True)
    (legacy / ".tomecast-sha256").write_text("e" * 64 + "\n")
    _fake_build(ESPEAK_NG, root)
    model = root / KOKORO_Q8.path
    model.parent.mkdir(parents=True)
    model.write_bytes(b"")
    mark_verified(KOKORO_Q8, root)  # as if downloaded (or hashed) already
    backend = make_backend(gpu=True, assets=None)
    _open(qtbot, backend, _short_book(tmp_path))

    backend.goTo("voice")

    mb = math.ceil(AUDIOCPP_VULKAN.size / 1_000_000)
    assert backend.downloadNote == f"STARTING DOWNLOADS A VOICE ENGINE UPDATE · {mb} MB"


def test_a_conversion_on_the_card_reports_its_name_and_speed(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines, gpu=True)
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.errorMessage == ""
    assert [engine.use_gpu for engine in engines.made] == [True]
    assert backend.gpuName == NVIDIA
    assert re.fullmatch(r"NVIDIA RTX PRO 1000 · ABOUT [\d,]+\.\d× REAL TIME", backend.hardwareLabel)
    assert backend.warnings == []


def test_a_conversion_with_the_card_off_uses_the_cpu(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines, gpu=True)
    backend.setUseGpu(False)
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert [engine.use_gpu for engine in engines.made] == [False]
    assert re.fullmatch(r"CPU · ABOUT [\d,]+\.\d× REAL TIME", backend.hardwareLabel)


def test_without_a_driver_the_engine_is_never_asked_for_the_card(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines, gpu=False)
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert [engine.use_gpu for engine in engines.made] == [False]


def test_a_card_that_did_not_work_is_a_warning_and_the_cpu_label(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    engines.gpu_warning = "The graphics card didn't work, so Tomecast used the CPU."
    backend = make_backend(engines, gpu=True, scan=NVIDIA)
    qtbot.waitUntil(lambda: backend.gpuName != "")
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "done"
    assert backend.warnings == ["The graphics card didn't work, so Tomecast used the CPU."]
    assert backend.gpuName == ""
    assert re.fullmatch(r"CPU · ABOUT [\d,]+\.\d× REAL TIME", backend.hardwareLabel)


def test_switching_hardware_forgets_the_speed_measured_on_the_other(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend(gpu=True)
    _open(qtbot, backend, _short_book(tmp_path))
    _convert(qtbot, backend)
    assert "REAL TIME" in backend.hardwareLabel

    backend.setUseGpu(False)

    assert re.fullmatch(r"CPU · \d+ THREADS?", backend.hardwareLabel)
    backend.setUseGpu(True)  # the card's own speed is still known
    assert re.fullmatch(r"NVIDIA RTX PRO 1000 · ABOUT [\d,]+\.\d× REAL TIME", backend.hardwareLabel)


def test_the_work_folder_keeps_graphics_card_and_cpu_audio_apart(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    engines.fail_from = 3
    backend = make_backend(engines, gpu=True)
    _open(qtbot, backend, _short_book(tmp_path))
    _convert(qtbot, backend)  # fails part way on the card: the work is kept
    assert backend.screen == "voice"
    kept = list((tmp_path / "data" / "cache").glob("convert-*"))
    assert len(kept) == 1

    engines.fail_from = None
    backend.setUseGpu(False)
    backend.startConversion()
    qtbot.waitUntil(lambda: backend.screen != "converting", timeout=CONVERSION_TIMEOUT)

    assert backend.screen == "done"
    assert backend._book is not None
    # Nothing was reused: after the card's attempts (the failed piece is retried once), the
    # CPU run voiced every piece from the beginning.
    cpu_run = engines.texts[4:]
    assert len(cpu_run) == _speakable_chunks(backend._book)
    assert cpu_run[0] == "Chapter one: The Night"
    leftovers = list((tmp_path / "data" / "cache").glob("convert-*"))
    assert leftovers == kept  # the card's unfinished folder is still its own


def test_a_preview_that_moves_to_the_cpu_shows_the_cpu(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    player = shutil.which("true")
    if player is None:
        pytest.skip("needs the `true` command as a stand-in audio player")
    engines = Engines()
    engines.oom_at = 1  # the card runs out of memory on the preview's first piece
    backend = make_backend(engines, gpu=True, scan=NVIDIA, player=player)
    qtbot.waitUntil(lambda: backend.gpuName == NVIDIA)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    assert backend.hardwareLabel.startswith(short_name(NVIDIA))

    backend.togglePreview()
    qtbot.waitUntil(lambda: bool(engines.made) and engines.made[0].fell_back)
    qtbot.waitUntil(lambda: not backend.previewPlaying)

    # It carried on on the CPU, so the label says so now, not at the next conversion (#53).
    qtbot.waitUntil(lambda: backend.hardwareLabel.startswith("CPU"))
    assert backend.gpuName == ""
    assert backend.errorMessage == ""


def test_the_preview_follows_the_hardware_choice(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines, gpu=True, player="true")
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")

    backend.togglePreview()
    qtbot.waitUntil(lambda: len(engines.made) == 1)
    qtbot.waitUntil(lambda: backend.gpuName != "")
    backend.setUseGpu(False)
    backend.setSpeed(1.2)
    backend.togglePreview()
    qtbot.waitUntil(lambda: len(engines.made) == 2)

    assert [engine.use_gpu for engine in engines.made] == [True, False]
    assert engines.made[0].closed


def test_switching_the_card_off_stops_the_preview_engine_on_it(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """With "Use graphics card" off, nothing of Tomecast's stays on the card: the preview
    engine left running there stops now, not at the next preview, conversion or scan."""
    engines = Engines()
    backend = make_backend(engines, gpu=True, scan=NVIDIA, player="true")
    qtbot.waitUntil(lambda: backend.gpuName != "")  # the start-up scan is done
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.togglePreview()
    qtbot.waitUntil(lambda: not backend.previewPlaying)
    assert backend.errorMessage == ""
    [engine] = engines.made
    assert engine.use_gpu and engine.started and not engine.closed  # kept between previews

    backend.setUseGpu(False)
    qtbot.waitUntil(lambda: engine.closed)
    assert len(engines.made) == 1  # and nothing was started on the CPU in its place

    backend.setSpeed(1.2)  # not in the preview cache
    backend.togglePreview()  # the next preview starts on the CPU, as before
    qtbot.waitUntil(lambda: len(engines.made) == 2)
    qtbot.waitUntil(lambda: not backend.previewPlaying)
    assert engines.made[1].use_gpu is False


# --- PDF books and the skip switches ---------------------------------------------------------


def _words_of(model: ChapterModel) -> list[int]:
    return [section.words for section in model.sections]


def test_a_pdf_opens_with_its_front_matter_flagged(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    _open(qtbot, backend, build_sample_book(tmp_path / "magi.pdf"))

    assert backend.bookHasPages is True
    assert backend.skipPageNumbers is True
    assert backend.footnotesAtEnd is False
    rows = _rows(backend.chapters)
    assert [row["title"] for row in rows] == [
        "The Gift of the Magi. O. Henry", "Contents", "One Dollar and Eighty-Seven Cents",
        "Mr. James Dillingham Young", "The Pier-Glass",
    ]  # fmt: skip
    assert [row["matterLabel"] for row in rows] == ["FRONT MATTER"] * 2 + [""] * 3
    assert [row["frontMatter"] for row in rows] == [True, True, False, False, False]
    assert [row["selected"] for row in rows] == [False, False, True, True, True]
    assert backend.previewText == "One dollar and eighty-seven cents."


def test_page_numbers_can_be_read_and_the_list_follows(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    _open(qtbot, backend, build_sample_book(tmp_path / "magi.pdf"))
    backend.setChapterSelected(4, False)  # the reader's own choice is kept
    skipped = _words_of(backend.chapters)
    seen: list[bool] = []
    backend.skipPageNumbersChanged.connect(lambda: seen.append(backend.skipPageNumbers))

    backend.setSkipPageNumbers(False)

    assert seen == [False]
    kept = _words_of(backend.chapters)
    # Each of the 4 story pages has a header ("THE GIFT OF THE MAGI", 5 words) and a number.
    # A header is read before the chapter heading under it, so it ends the chapter before.
    assert [after - before for before, after in zip(skipped, kept, strict=True)] == [
        0, 5, 6, 12, 1
    ]  # fmt: skip
    assert backend.chapters.selected_rows() == [2, 3]
    assert backend._book is not None
    assert "THE GIFT OF THE MAGI" in backend._book.chapters[2].paragraphs

    backend.setSkipPageNumbers(True)
    assert _words_of(backend.chapters) == skipped
    backend.setSkipPageNumbers(True)  # no change, no signal
    assert seen == [False, True]


def _headed_title_page_book(path: Path) -> Path:
    """The sample chapters after a title page that has the running header and a page
    number too: read with its page numbers, the header makes a section of its own."""
    title_page = PageBuilder(top=PAGE_HEIGHT - 160)
    title_page.header(SAMPLE_TITLE.upper()).footer("1")
    title_page.heading(SAMPLE_TITLE, size=24).gap(20).line(SAMPLE_AUTHOR, size=14)
    setter = Typesetter(SAMPLE_TITLE, first_number=2)
    for heading, paragraphs in SAMPLE_CHAPTERS:
        setter.new_page()
        setter.heading(heading)
        for paragraph in paragraphs:
            setter.paragraph(paragraph)
    setter.finish_page()
    return build_pdf(path, [title_page.page, *setter.pages], title=SAMPLE_TITLE)


def test_ticks_stay_with_their_sections_when_the_switches_add_one(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """Reading page numbers adds a section at the top and moves every row down one. The
    rows keep the user's ticks; the new one gets its default."""
    backend = make_backend()
    _open(qtbot, backend, _headed_title_page_book(tmp_path / "magi.pdf"))
    titles = [
        "The Gift of the Magi. O. Henry", "One Dollar and Eighty-Seven Cents",
        "Mr. James Dillingham Young", "The Pier-Glass",
    ]  # fmt: skip
    assert [row["title"] for row in _rows(backend.chapters)] == titles
    backend.setChapterSelected(0, True)  # the title page, front matter: hear it anyway
    backend.setChapterSelected(2, False)  # leave out a chapter

    backend.setSkipPageNumbers(False)

    rows = _rows(backend.chapters)
    assert [row["title"] for row in rows] == ["Untitled section", *titles]
    assert [row["selected"] for row in rows] == [False, True, True, False, True]
    assert backend.selectionSummary["sections"] == "3 OF 5 SECTIONS"

    backend.setFootnotesAtEnd(True)
    backend.setSkipPageNumbers(True)
    assert [row["selected"] for row in _rows(backend.chapters)] == [True, True, False, True]


def test_footnotes_can_be_read_at_chapter_end(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    _open(qtbot, backend, build_sample_book(tmp_path / "magi.pdf"))
    before = _words_of(backend.chapters)

    backend.setFootnotesAtEnd(True)

    assert backend.footnotesAtEnd is True
    assert backend._book is not None
    assert backend._book.chapters[2].paragraphs[-1] == "Della is Mrs. James Dillingham Young."
    assert _words_of(backend.chapters)[2] == before[2] + 6
    assert backend.selectionSummary["sections"] == "3 OF 5 SECTIONS"


def test_an_epub_has_no_page_numbers_to_skip(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    _open(qtbot, backend, build_sample_book(tmp_path / "magi.pdf"))
    assert backend.bookHasPages is True

    backend.goTo("drop")
    _open(qtbot, backend, _short_book(tmp_path))
    assert backend.bookHasPages is False
    backend.goTo("drop")
    _open(qtbot, backend, build_sample_book(tmp_path / "magi.pdf"))
    backend.convertAnother()
    assert backend.bookHasPages is False


def test_a_pdf_is_voiced_without_its_page_furniture(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines)
    _open(qtbot, backend, build_sample_book(tmp_path / "magi.pdf"))
    for row in (2, 3):
        backend.setChapterSelected(row, False)  # only "The Pier-Glass", to keep it quick

    _convert(qtbot, backend)

    assert backend.screen == "done"
    voiced = " ".join(engines.texts)
    assert "THE GIFT OF THE MAGI" not in voiced
    title, paragraphs = SAMPLE_CHAPTERS[2]
    # Spoken as text prep says it ("III." as "three.", "$8 flat" as "eight-dollar flat").
    prep = TextPrep.for_language("en")
    assert voiced == " ".join([prep.heading(title), *(prep.body(plain(p)) for p in paragraphs)])


# --- Names: the name finder and the pronunciation lists -------------------------------------------


def _names_book(folder: Path) -> Path:
    """A short book with three made-up names: Zorp (5 times), Glimmerdale and Mira (3 each)."""
    pages = [
        Page("c1.xhtml", "<p>Zorp walked to Glimmerdale with Mira. Later, Zorp and Mira rested.</p>"
                         "<p>At Glimmerdale the river ran fast, and Zorp swam.</p>"),
        Page("c2.xhtml", "<p>Mira laughed. Zorp laughed too, far from Glimmerdale.</p>"),
    ]  # fmt: skip
    toc = [NavPoint("Chapter 1: Zorp", "c1.xhtml"), NavPoint("Chapter 2", "c2.xhtml")]
    return build_epub(folder / "names.epub", pages, toc=toc, title="Names Book")


def _sleepy_player(folder: Path) -> str:
    """A stand-in audio player that takes its time, so "playing" can be seen."""
    script = folder / "slow-player"
    script.write_text("#!/bin/sh\nsleep 5\n", encoding="utf-8")
    script.chmod(0o755)
    return str(script)


def _book_list(folder: Path) -> Path:
    return folder / "names.pronunciations.txt"


def test_the_name_rows_are_log_scaled_like_the_mockup() -> None:
    rows = backend_module.name_rows(
        [Name("Alice", 399), Name("Gryphon", 55), Name("Dinah", 14), Name("Eaglet", 3)]
    )
    assert [(r["word"], r["countLabel"], r["meterLit"]) for r in rows] == [
        ("Alice", "399×", 11), ("Gryphon", "55×", 7), ("Dinah", "14×", 5), ("Eaglet", "3×", 2),
    ]  # fmt: skip
    assert backend_module.name_rows([]) == []


def test_a_book_with_names_has_a_names_step_after_voice(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    _open(qtbot, backend, _names_book(tmp_path))
    assert [(r["word"], r["count"]) for r in backend.names] == [
        ("Zorp", 5), ("Glimmerdale", 3), ("Mira", 3),
    ]  # fmt: skip
    assert backend.bookListName == "names.pronunciations.txt"
    assert backend.fixes == [] and backend.nameFixes == {}

    backend.goTo("names")  # only from Voice
    assert backend.screen == "chapters"
    backend.goTo("voice")
    backend.goTo("names")
    assert backend.screen == "names"
    backend.goTo("voice")  # Back
    assert backend.screen == "voice"


def test_a_book_without_names_skips_the_step(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    _open(qtbot, backend, _short_book(tmp_path))
    assert backend.names == []
    backend.goTo("voice")
    backend.goTo("names")
    assert backend.screen == "voice"


def test_a_fix_made_in_the_window_reaches_the_spoken_text(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "pronunciations.txt").write_text(
        "# mine\nMira → MEER-uh\n", encoding="utf-8"
    )
    _open(qtbot, backend, _names_book(tmp_path))
    assert backend.nameFixes == {"Mira": "MEER-uh"}  # the global list already has one

    backend.setNameFix("Zorp", "ZAWRP")
    assert backend.errorMessage == ""
    assert _book_list(tmp_path).read_text(encoding="utf-8") == "Zorp → ZAWRP\n"
    assert backend.nameFixes == {"Zorp": "ZAWRP", "Mira": "MEER-uh"}
    assert backend.fixes == [
        {"word": "Zorp", "say": "ZAWRP", "scope": "book"},
        {"word": "Mira", "say": "MEER-uh", "scope": "all"},
    ]

    backend.goTo("voice")
    backend.goTo("names")
    backend.startConversion()  # from the Names screen, as from Voice
    assert backend.screen == "converting"
    qtbot.waitUntil(lambda: backend.screen != "converting", timeout=CONVERSION_TIMEOUT)
    assert backend.screen == "done", backend.errorMessage

    spoken = " ".join(engines.texts)
    assert "Zorp" not in spoken and "Mira" not in spoken
    assert "Zawrp walked to Glimmerdale with Meer-uh." in spoken
    # Every sentence was still spoken: the same pieces as the command line makes with the lists.
    prep = TextPrep.for_language(
        "en", pronunciations.load_for_book(tmp_path / "data", tmp_path / "names.epub")[0]
    )
    book = backend._book
    assert book is not None
    expected = [c.text for chunks in plan_chunks(book, FakeEngine.max_chars, prep=prep)
                for c in chunks if c.speakable]  # fmt: skip
    assert engines.texts == expected


def test_editing_moving_and_removing_fixes(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    _open(qtbot, backend, _names_book(tmp_path))
    global_list = tmp_path / "data" / "pronunciations.txt"

    backend.setNameFix("Zorp", "ZAWRP")
    backend.toggleFixScope("book", "Zorp")  # to every book
    assert global_list.read_text(encoding="utf-8") == "Zorp → ZAWRP\n"
    assert not _book_list(tmp_path).exists()  # nothing left in it: no empty file
    assert backend.fixes == [{"word": "Zorp", "say": "ZAWRP", "scope": "all"}]

    backend.setNameFix("Zorp", "ZORP")  # changed where it is: the global list
    assert global_list.read_text(encoding="utf-8") == "Zorp → ZORP\n"
    backend.toggleFixScope("all", "Zorp")  # back to this book only
    assert _book_list(tmp_path).read_text(encoding="utf-8") == "Zorp → ZORP\n"
    assert backend.fixes == [{"word": "Zorp", "say": "ZORP", "scope": "book"}]

    backend.setNameFix("Zorp", "   ")  # clearing the field removes it
    assert backend.fixes == [] and backend.nameFixes == {}
    backend.setNameFix("Mira", "MEER-uh")
    backend.removeFix("book", "Mira")
    assert backend.fixes == []
    backend.setNameFix("Nobody", "x")  # not a listed name: ignored
    backend.removeFix("nowhere", "Zorp")
    assert backend.fixes == [] and backend.errorMessage == ""


def test_a_respelling_the_list_cant_hold_is_explained_and_not_saved(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    _open(qtbot, backend, _names_book(tmp_path))
    for say, message in (
        ("/zɔrp/", fixes_module.PHONETIC),
        ("zɔrp", fixes_module.PHONETIC),
        ("[zɔrp]", fixes_module.PHONETIC),
        ("ˈzawrp", fixes_module.PHONETIC),
        ("[[z'O@p]]", fixes_module.MARKUP),
        ("[zawrp]", fixes_module.NOTATIONS["brackets"]),
        ("/zawrp/", fixes_module.NOTATIONS["slashes"]),
    ):
        backend.setNameFix("Zorp", say)
        assert backend.errorMessage == message, say
        assert backend.nameFixes == {}
        assert not _book_list(tmp_path).exists()
    backend.setNameFix("Zorp", "zawrp")  # a good one clears the banner the bad one put up
    assert backend.errorMessage == ""
    assert backend.nameFixes == {"Zorp": "zawrp"}


def test_a_read_only_book_folder_keeps_the_fix_for_the_session(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    if os.geteuid() == 0:
        pytest.skip("root can write to read-only folders")
    engines = Engines()
    backend = make_backend(engines, player=_sleepy_player(tmp_path))
    books = tmp_path / "books"
    books.mkdir()
    _open(qtbot, backend, _names_book(books))
    books.chmod(0o555)
    try:
        backend.setNameFix("Zorp", "ZAWRP")
        assert backend.errorMessage.startswith(
            f"Tomecast couldn't save names.pronunciations.txt in {books} (permission denied)."
        )
        assert backend.errorMessage.endswith("The change works until you close Tomecast.")
        assert backend.nameFixes == {"Zorp": "ZAWRP"}  # kept for now…
        assert not _book_list(books).exists()  # …but not saved
        backend.playName("Zorp")  # and the players use it
        qtbot.waitUntil(lambda: bool(engines.texts))
        assert engines.texts == ["Zawrp"]
    finally:
        books.chmod(0o755)
        backend.playName("Zorp")


def test_a_fix_that_couldnt_be_saved_still_reaches_the_conversion(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    if os.geteuid() == 0:
        pytest.skip("root can write to read-only folders")
    engines = Engines()
    backend = make_backend(engines)
    # The global list is a link into a read-only folder: it can't be saved, while the data
    # folder (which holds the work in progress) and the book's folder are fine.
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "pronunciations.txt").write_text("Zorp → zorp-o\n", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "pronunciations.txt").symlink_to(locked / "pronunciations.txt")
    _open(qtbot, backend, _names_book(tmp_path))
    locked.chmod(0o555)
    try:
        backend.setNameFix("Zorp", "ZAWRP")  # a global fix, changed in the global list
        assert "couldn't save pronunciations.txt" in backend.errorMessage
        _convert(qtbot, backend)
    finally:
        locked.chmod(0o755)
    assert backend.screen == "done", backend.errorMessage
    assert any(text.startswith("Zawrp") for text in engines.texts)
    assert (locked / "pronunciations.txt").read_text(encoding="utf-8") == "Zorp → zorp-o\n"


def test_list_lines_that_cant_be_used_are_noted_on_the_done_screen(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    book = _names_book(tmp_path)
    _book_list(tmp_path).write_text("Zorp → /zɔrp/\nMira → ˈmɪərə\n", encoding="utf-8")
    _open(qtbot, backend, book)
    _convert(qtbot, backend)
    assert backend.screen == "done"
    for number, say in ((1, "/zɔrp/"), (2, "ˈmɪərə")):
        assert any(
            w.startswith(
                f"Pronunciation list: names.pronunciations.txt, line {number}: "
                f"'{say}' looks like IPA"
            )
            for w in backend.warnings
        ), backend.warnings


def _open_and_wait(qtbot: QtBot, backend: Backend, book: Path) -> None:
    """Open ``book`` (like _open, but the banner may say something)."""
    backend.openBook(_url(book))
    qtbot.waitUntil(lambda: backend.screen == "chapters" and not backend.loading)


def _unreadable(path: Path, kind: str) -> None:
    """A list file with a fix in it that can't be read."""
    if kind == "latin1":  # saved by an editor that doesn't use UTF-8
        path.write_bytes("Zorp -> zawrp\nMira -> mïra\n".encode("latin-1"))
    else:
        path.write_text("Zorp → zawrp\n", encoding="utf-8")
        path.chmod(0)


@pytest.mark.parametrize(
    ("kind", "reason", "advice"),
    [
        ("latin1", "it isn't UTF-8 text", "Save it as UTF-8 text"),
        pytest.param(
            "denied", "permission denied", "Check its permissions", marks=pytest.mark.posix_only
        ),
    ],
)
def test_a_list_that_cant_be_read_is_in_the_banner_when_the_book_opens(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, kind: str, reason: str, advice: str
) -> None:
    """Its fixes won't be used, so that's said before a long conversion, not after it."""
    if kind == "denied" and os.geteuid() == 0:
        pytest.skip("root can read any file")
    engines = Engines()
    backend = make_backend(engines)
    book = _names_book(tmp_path)
    _unreadable(_book_list(tmp_path), kind)
    try:
        _open_and_wait(qtbot, backend, book)

        assert backend.screen == "chapters"
        assert backend.errorMessage == (
            f"Tomecast couldn't read names.pronunciations.txt ({reason}), so its fixes won't "
            f"be used. {advice}, then open the book again."
        )
        assert backend.nameFixes == {}

        _convert(qtbot, backend)  # and the done screen says the same, in plain words
        assert backend.screen == "done", backend.errorMessage
        note = (
            f"Pronunciation list: couldn't read {_book_list(tmp_path)} ({reason}), so its "
            "fixes aren't used."
        )
        assert note in backend.warnings, backend.warnings
        assert not any("Errno" in w or "codec" in w for w in backend.warnings)
        assert any(text.startswith("Zorp") for text in engines.texts)  # the book is all there
    finally:
        _book_list(tmp_path).chmod(0o644)


def test_an_unreadable_list_for_every_book_is_named_by_its_path(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    global_list = pronunciations.global_list_path(tmp_path / "data")
    global_list.parent.mkdir()
    _unreadable(global_list, "latin1")
    _open_and_wait(qtbot, backend, _names_book(tmp_path))
    assert backend.errorMessage == (
        f"Tomecast couldn't read {global_list} (it isn't UTF-8 text), so its fixes won't be "
        "used. Save it as UTF-8 text, then open the book again."
    )


def test_readable_lists_put_nothing_in_the_banner(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend()
    _book_list(tmp_path).write_text("Zorp → zawrp\n", encoding="utf-8")
    _open_and_wait(qtbot, backend, _names_book(tmp_path))
    assert backend.errorMessage == ""
    assert backend.nameFixes == {"Zorp": "zawrp"}


def test_one_thing_plays_at_a_time_with_the_fixes(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines, player=_sleepy_player(tmp_path))
    _open(qtbot, backend, _names_book(tmp_path))
    backend.setNameFix("Zorp", "ZAWRP")
    backend.goTo("voice")
    backend.goTo("names")

    backend.playName("Zorp")
    assert backend.playingName == "Zorp"
    qtbot.waitUntil(lambda: backend._playback is not None)
    backend.playName("Mira")  # another row: switches to it
    assert backend.playingName == "Mira"
    qtbot.waitUntil(lambda: backend._playback is not None)
    backend.playText("Zorp met Mira on 4 July.")  # TRY ANY WORD: switches again
    assert (backend.playingName, backend.tryPlaying) == ("", True)
    qtbot.waitUntil(lambda: len(engines.texts) == 3)
    backend.playText("Zorp met Mira on 4 July. ")  # a second press, same text: stops it
    assert backend.tryPlaying is False and backend._playback is None
    # Each was voiced as the book will be: with the fixes and the number rules.
    assert engines.texts == ["Zawrp", "Mira", "Zawrp met Mira on the fourth of July."]

    backend.playName("Zorp")  # voiced already: played from the cache
    assert backend.playingName == "Zorp"
    backend.goTo("voice")  # leaving the screen stops it
    assert backend.playingName == "" and backend._playback is None
    assert len(engines.texts) == 3
    backend.playText("   ")  # nothing to say
    assert backend.tryPlaying is False


def test_try_any_word_plays_text_edited_while_it_plays(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    # GUI-14: Enter with edited text while "Della" plays used to stop it, and the new text
    # was never voiced.
    engines = Engines()
    backend = make_backend(engines, player=_sleepy_player(tmp_path))
    backend.playText("Della")
    qtbot.waitUntil(lambda: backend._playback is not None)
    assert backend.tryPlaying is True

    backend.playText("Della Young")  # edited, then Enter: plays the new text
    assert backend.tryPlaying is True
    qtbot.waitUntil(lambda: backend._playback is not None)
    assert engines.texts == ["Della", "Della Young"]
    assert backend.tryPlaying is True

    backend.playText(" Della Young ")  # the same text again: stops it
    assert backend.tryPlaying is False and backend._playback is None
    assert engines.texts == ["Della", "Della Young"]


def test_try_any_word_stops_on_an_empty_text(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    # PR #123 review: the button reads "Stop" while TRY ANY WORD plays, and sends "" then,
    # so a press stops even after the field was edited. An empty text voices nothing.
    engines = Engines()
    backend = make_backend(engines, player=_sleepy_player(tmp_path))
    backend.playText("Della")
    qtbot.waitUntil(lambda: backend._playback is not None)
    backend.playText("")
    assert backend.tryPlaying is False and backend._playback is None
    # While it's still being voiced, too: the voicing that finishes later isn't played.
    backend.playText("Della Young")
    assert backend.tryPlaying is True and backend._playback is None
    backend.playText("  ")
    assert backend.tryPlaying is False
    qtbot.waitUntil(lambda: engines.texts == ["Della", "Della Young"])
    qtbot.wait(200)
    assert backend.tryPlaying is False and backend._playback is None
    # With nothing playing, an empty text does nothing at all.
    backend.playText("")
    assert backend.tryPlaying is False and engines.texts == ["Della", "Della Young"]


def test_the_voice_preview_uses_the_fixes_too(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines, player=shutil.which("true"))
    if backend.previewAvailable is False:
        pytest.skip("needs the `true` command as a stand-in audio player")
    _open(qtbot, backend, _names_book(tmp_path))
    backend.setNameFix("Zorp", "ZAWRP")
    backend.goTo("voice")
    assert backend.previewText == "Zorp walked to Glimmerdale with Mira."  # shown as written
    backend.togglePreview()
    qtbot.waitUntil(lambda: not backend.previewPlaying)
    assert engines.texts == ["Zawrp walked to Glimmerdale with Mira."]  # spoken with the fix


# --- Engine updates, and the speed test -------------------------------------------------------


def _engine_update(tmp_path: Path) -> tuple[Asset, Path]:
    """An engine with an older build in use (from 0.1.x), and a newer one pinned."""
    legacy = tmp_path / "data" / "engines" / "engine-0.1"
    legacy.mkdir(parents=True)
    (legacy / ".tomecast-sha256").write_text("e" * 64 + "\n")
    archive = tmp_path / "source" / "engine.tar.gz"
    archive.parent.mkdir(exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        data = b"new build"
        info = tarfile.TarInfo("audiocpp_server")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    blob = archive.read_bytes()
    asset = Asset(
        name="Test engine", url=archive.as_uri(), sha256=hashlib.sha256(blob).hexdigest(),
        size=len(blob), path="engines/engine", archive="tar.gz",
        replaces=("engines/engine-0.1",), id="engine",
    )  # fmt: skip
    return asset, legacy


def test_an_update_that_fails_its_check_is_a_note_and_the_old_build_stays(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asset, legacy = _engine_update(tmp_path)
    checked: list[bool] = []

    def failing(root: Path, gpu: bool, cancelled: object) -> Callable[..., str]:
        checked.append(gpu)
        return lambda new, old: "illegal instruction"

    backend = make_backend(assets=(asset,), engine_check=failing)
    labels: list[str] = []
    backend.downloadLabelChanged.connect(lambda: labels.append(backend.downloadLabel))
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "done"  # the book is made anyway, with the build that works
    assert backend.warnings[0] == UPDATE_FAILED_NOTE
    assert checked == [False]
    assert any(label.startswith("DOWNLOADING AN UPDATE · TEST ENGINE") for label in labels)
    assert build_in_use(asset, tmp_path / "data") == legacy


def test_an_update_that_passes_is_used_without_a_note(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asset, legacy = _engine_update(tmp_path)
    backend = make_backend(assets=(asset,), engine_check=lambda root, gpu, c: lambda n, o: None)
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.warnings == []
    assert build_in_use(asset, tmp_path / "data") != legacy
    assert legacy.is_dir()  # kept to go back to


def test_the_start_up_speed_test_fills_the_estimates(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend(speeds=Speeds(cpu=4.6))
    qtbot.waitUntil(lambda: "REAL TIME" in backend.hardwareLabel)

    assert backend.hardwareLabel == "CPU · ABOUT 4.6× REAL TIME"  # the drop screen's corner
    _open(qtbot, backend, _short_book(tmp_path))
    assert backend.selectionSummary == backend.chapters.summary(4.6)


def test_a_conversion_measures_better_than_the_speed_test(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend(speeds=Speeds(cpu=4.6))
    qtbot.waitUntil(lambda: "REAL TIME" in backend.hardwareLabel)
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend._speeds[f"CPU/{machine.voice_threads()}"] != 4.6  # the fake engine is faster
    assert "ABOUT 4.6×" not in backend.hardwareLabel  # so a measured 84.6x is no match


def test_packaging_time_doesnt_count_towards_the_measured_speed(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packaging = SlowPackaging(monkeypatch)
    backend = make_backend(speeds=Speeds(cpu=4.6))
    qtbot.waitUntil(lambda: "REAL TIME" in backend.hardwareLabel)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(lambda: backend.stage == "packaging", timeout=CONVERSION_TIMEOUT)
    key = backend._speed_key("CPU")
    voicing = backend._speeds[key]  # measured on the voicing alone
    assert voicing != 4.6

    time.sleep(1.0)  # a long book takes minutes to encode, after the last piece is voiced
    packaging.release.set()
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)

    # The speed kept for the next book's estimates and the card-or-CPU note is how fast it
    # voices, as the speed test measures it: packaging (or a resumed book's few new pieces
    # against a whole book's encode) doesn't drag it down.
    assert backend._speeds[key] == pytest.approx(voicing)
    assert backend.hardwareLabel.endswith(f"ABOUT {voicing:.1f}× REAL TIME")


def test_the_graphics_card_note_shows_the_measured_speed_up(
    qtbot: QtBot, make_backend: MakeBackend
) -> None:
    backend = make_backend(
        gpu=True, scan=NVIDIA, speeds=Speeds(cpu=4.6, gpu=19.8, gpu_description=NVIDIA)
    )
    qtbot.waitUntil(lambda: "REAL TIME" in backend.hardwareLabel)

    assert backend.hardwareLabel == "NVIDIA RTX PRO 1000 · ABOUT 19.8× REAL TIME"
    assert backend.gpuNote == "ABOUT 4.3× FASTER HERE · USES THE DRIVER ALREADY INSTALLED"
    backend.setUseGpu(False)
    assert backend.hardwareLabel == "CPU · ABOUT 4.6× REAL TIME"
    assert backend.gpuNote == "USING THE CPU · THE GRAPHICS CARD IS ABOUT 4.3× FASTER HERE"


def test_the_graphics_card_note_is_honest_about_a_slow_card(
    qtbot: QtBot, make_backend: MakeBackend
) -> None:
    backend = make_backend(
        gpu=True, scan=NVIDIA, speeds=Speeds(cpu=4.6, gpu=4.7, gpu_description=NVIDIA)
    )
    qtbot.waitUntil(lambda: "REAL TIME" in backend.hardwareLabel)

    assert backend.gpuNote == "NO FASTER THAN THE CPU HERE · USES THE DRIVER ALREADY INSTALLED"
    backend.setUseGpu(False)
    assert backend.gpuNote == "USING THE CPU · THE GRAPHICS CARD WAS NO FASTER HERE"


def test_voicing_on_the_cpu_with_the_card_off_keeps_what_is_known_about_the_card(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    player = shutil.which("true")
    if player is None:
        pytest.skip("needs the `true` command as a stand-in audio player")
    engines = Engines()
    backend = make_backend(
        engines, gpu=True, scan=NVIDIA, player=player,
        speeds=Speeds(cpu=5.0, gpu=4.0, gpu_description=NVIDIA),
    )  # fmt: skip
    qtbot.waitUntil(lambda: "REAL TIME" in backend.hardwareLabel)
    backend.setUseGpu(False)
    measured = "USING THE CPU · THE GRAPHICS CARD WAS NO FASTER HERE"
    assert backend.gpuNote == measured
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")

    backend.togglePreview()  # a preview on the CPU...
    qtbot.waitUntil(lambda: not backend.previewPlaying)
    assert backend.errorMessage == ""
    _convert(qtbot, backend)  # ...and a book

    assert backend.screen == "done"
    assert [engine.use_gpu for engine in engines.made] == [False, False]
    # An engine started on the CPU because the card is switched off says nothing about the card.
    assert backend.gpuName == NVIDIA
    assert backend.gpuNote == measured
    backend.setUseGpu(True)
    assert backend.hardwareLabel == "NVIDIA RTX PRO 1000 · ABOUT 4.0× REAL TIME"


def test_without_measurements_the_graphics_card_note_is_the_general_one(
    qtbot: QtBot, make_backend: MakeBackend
) -> None:
    backend = make_backend(gpu=True, scan=NVIDIA)
    qtbot.waitUntil(lambda: backend.gpuName != "")

    assert backend.gpuNote == "FASTER · USES THE DRIVER ALREADY INSTALLED"
    backend.setUseGpu(False)
    assert backend.gpuNote == "USING THE CPU · THE GRAPHICS CARD IS USUALLY SEVERAL TIMES FASTER"


def test_the_start_up_scan_looks_at_the_card_only_when_it_is_switched_on(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asked: list[bool] = []

    def probe(root: Path, gpu: bool, cancelled: object, devices: object) -> Speeds:
        asked.append(gpu)
        return Speeds()

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    # No driver; a driver and the switch on; a driver and the switch off.
    for driver, switched_on in ((False, True), (True, True), (True, False)):
        settings.setValue("useGpu", switched_on)
        before = len(asked)
        backend = Backend(
            engine_factory=Engines(),
            gpu_check=lambda driver=driver: driver,  # type: ignore[misc]
            device_scanner=lambda root, cancelled: [],
            speed_probe=probe,
            assets=(),
            data_root=tmp_path / "data",
            player=None,
            settings=settings,
            system_check=lambda: None,
        )
        try:
            qtbot.waitUntil(lambda before=before: len(asked) > before)  # type: ignore[misc]
        finally:
            backend.shutdown()  # even if the wait fails: never leave its thread running

    assert asked == [False, True, False]  # off means the card isn't touched at all


# --- After the review: rollback, Cancel and closing never wait on installs --------------------


def test_an_update_that_fails_on_the_book_is_rolled_back(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asset, legacy = _engine_update(tmp_path)
    engines = Engines()
    engines.start_error = "the voice engine keeps crashing. Its log:\nSegmentation fault"
    backend = make_backend(engines, assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None)
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)  # the update passed its check, then crashed on the book

    assert backend.screen == "voice"
    assert backend.errorMessage.endswith(
        "The voice engine update didn't work on this computer, so Tomecast kept using the "
        "previous version. Start again to make the book with it."
    )
    new_build = tmp_path / "data" / asset.path / asset.sha256[:12]
    assert engines.made[0].pinned == {"engine": new_build}
    assert build_in_use(asset, tmp_path / "data") == legacy

    engines.start_error = None
    _convert(qtbot, backend)  # Start again

    assert backend.screen == "done"
    assert engines.made[-1].pinned == {"engine": legacy}  # the build that worked


def test_a_failed_update_download_is_tried_again_in_the_same_session(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asset, legacy = _engine_update(tmp_path)
    source = Path(asset.url.removeprefix("file://"))
    away = source.with_suffix(".away")
    source.rename(away)  # no network
    backend = make_backend(assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None)
    labels: list[str] = []
    backend.downloadLabelChanged.connect(lambda: labels.append(backend.downloadLabel))
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "done"
    assert backend.warnings[0] == (
        "The voice engine update couldn't be downloaded, so Tomecast kept using the previous "
        "version."
    )
    backend.goTo("voice")
    assert backend.downloadNote.startswith("STARTING DOWNLOADS A VOICE ENGINE UPDATE")  # it will

    away.rename(source)  # the network is back
    labels.clear()
    _convert(qtbot, backend)

    assert any(label.startswith("DOWNLOADING AN UPDATE") for label in labels)
    assert build_in_use(asset, tmp_path / "data") != legacy
    backend.goTo("voice")
    assert backend.downloadNote == ""


def _book_is_read(qtbot: QtBot, backend: Backend, tmp_path: Path) -> None:
    """The worker isn't stuck: it reads another book."""
    other = build_epub(
        tmp_path / "other.epub",
        [Page("o.xhtml", "<p>Another book entirely.</p>")],
        toc=[NavPoint("Only", "o.xhtml")],
        title="Other Book",
    )
    backend.goTo("drop")
    backend.openBook(_url(other))
    qtbot.waitUntil(lambda: backend.bookTitle == "Other Book", timeout=5000)


def test_cancel_works_while_another_tomecast_is_installing(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    import fcntl

    asset = _test_asset(tmp_path, "model.bin", b"model weights")
    root = tmp_path / "data"
    root.mkdir()
    with (root / ".install.lock").open("w") as other:
        fcntl.flock(other, fcntl.LOCK_EX)  # the command line is installing
        backend = make_backend(assets=(asset,))
        _open(qtbot, backend, _short_book(tmp_path))
        backend.goTo("voice")
        backend.startConversion()
        qtbot.wait(300)  # the worker is waiting for the lock

        backend.cancelConversion()

        assert backend.errorMessage == STOPPED_MESSAGE
        _book_is_read(qtbot, backend, tmp_path)
    assert not (root / asset.path).exists()


def test_cancel_works_during_the_self_check_and_blames_nothing(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asset, legacy = _engine_update(tmp_path)
    checking = threading.Event()

    def slow_check(root: Path, gpu: bool, cancelled: Callable[[], bool]) -> Callable[..., str]:
        def check(new: object, old: object) -> str:
            checking.set()
            while not cancelled():  # a first start on a slow card
                time.sleep(0.02)
            return "the voice engine stopped while starting"

        return check

    backend = make_backend(assets=(asset,), engine_check=slow_check)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(checking.is_set)

    backend.cancelConversion()

    _book_is_read(qtbot, backend, tmp_path)
    assert failure(asset, tmp_path / "data") is None  # stopped, not failed
    assert waiting_check(asset, tmp_path / "data")
    assert build_in_use(asset, tmp_path / "data") == legacy


def test_closing_the_window_doesnt_wait_for_a_stuck_engine(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(backend_module, "SHUTDOWN_WAIT_MS", 200)
    stopped: list[bool] = []
    monkeypatch.setattr(backend_module, "stop_all_engines", lambda: stopped.append(True))
    engines = Engines()
    engines.block_at = 1  # the first piece hangs (a request to a stuck card)
    backend = make_backend(engines)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    assert engines.blocked.wait(timeout=10)
    started = time.monotonic()

    backend.shutdown()

    assert time.monotonic() - started < 2
    assert stopped  # every engine was told to stop
    engines.release.set()
    assert backend.worker_thread.wait(10_000)


def test_closing_the_window_while_packaging_waits_for_the_book(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(backend_module, "SHUTDOWN_WAIT_MS", 1)
    backend = make_backend()
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(lambda: _control(backend).committed, timeout=CONVERSION_TIMEOUT)

    backend.shutdown()

    assert not backend.worker_thread.isRunning()  # it waited for packaging to finish
    assert list(tmp_path.glob("Short Book*.m4b"))


def test_turning_the_card_on_looks_at_it_once(qtbot: QtBot, make_backend: MakeBackend) -> None:
    probed: list[bool] = []
    backend = make_backend(gpu=True, probed=probed)
    qtbot.waitUntil(lambda: probed == [True])  # on at start-up: the card is looked at

    backend.setUseGpu(False)
    backend.setUseGpu(True)  # its name and speed are still unknown: look again

    qtbot.waitUntil(lambda: probed == [True, True])


# --- Second review: Done first, fallbacks prove nothing, stops, the shutdown race -------------


def _installed_state(tmp_path: Path) -> dict[str, Any]:
    state: dict[str, Any] = json.loads((tmp_path / "data" / "installed.json").read_text())
    return state


def test_the_done_screen_doesnt_wait_for_another_install(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    import fcntl

    asset, _ = _engine_update(tmp_path)
    engines = Engines()
    held: list[Any] = []

    def another_tomecast_starts_installing() -> None:  # just as the book is finished
        lock = (tmp_path / "data" / ".install.lock").open("w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        held.append(lock)

    engines.after_close = another_tomecast_starts_installing
    backend = make_backend(engines, assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()

    qtbot.waitUntil(lambda: backend.screen == "done", timeout=5000)  # not after the lock

    assert held  # it was held the whole time
    qtbot.wait(3000)  # the worker gave up proving after a couple of seconds...
    held[0].close()
    assert _installed_state(tmp_path)["slots"]["engine"]["proven"] is False  # ...quietly


def test_a_book_made_on_the_cpu_fallback_doesnt_prove_a_card_build(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asset, _ = _engine_update(tmp_path)
    engines = Engines()
    engines.gpu_warning = "The graphics card didn't work, so Tomecast used the CPU."
    backend = make_backend(
        engines, gpu=True, assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None
    )
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "done"
    slot = _installed_state(tmp_path)["slots"]["engine"]
    assert slot["proven"] is False  # the card was never tried with it
    assert slot["previous"] == "engines/engine-0.1"  # so the build that worked is kept


def test_a_book_made_as_asked_proves_the_build(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asset, _ = _engine_update(tmp_path)
    backend = make_backend(assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None)
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    qtbot.waitUntil(lambda: _installed_state(tmp_path)["slots"]["engine"]["proven"] is True)


def test_a_book_made_on_the_cpu_fallback_still_proves_espeak(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    # The card was never tried with the engine build, but eSpeak NG voiced every sentence as
    # in any run, so it's proven (#53).
    asset, _ = _engine_update(tmp_path)
    # An eSpeak NG update too, so it has something to prove (a first install doesn't).
    legacy = tmp_path / "data" / "engines" / "espeak-0.1"
    legacy.mkdir(parents=True)
    (legacy / ".tomecast-sha256").write_text("f" * 64 + "\n")
    espeak = dataclasses.replace(asset, name="eSpeak NG", path="engines/espeak",
                                 replaces=("engines/espeak-0.1",), id=ESPEAK_NG.slot)  # fmt: skip
    engines = Engines()
    engines.gpu_warning = "The graphics card didn't work, so Tomecast used the CPU."
    backend = make_backend(
        engines, gpu=True, assets=(asset, espeak), engine_check=lambda r, g, c: lambda n, o: None
    )
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "done"

    def slots() -> dict[str, Any]:
        return dict(_installed_state(tmp_path)["slots"])

    qtbot.waitUntil(lambda: slots()[ESPEAK_NG.slot]["proven"] is True)
    assert slots()[ESPEAK_NG.slot]["current"] == "engines/espeak/" + espeak.sha256[:12]
    assert slots()["engine"]["proven"] is False


def test_stopping_doesnt_roll_back_an_update(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asset, _ = _engine_update(tmp_path)
    engines = Engines()
    engines.start_error = "the voice engine keeps crashing. Its log:\n(stopped)"
    backend = make_backend(engines, assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None)

    def press_stop() -> None:  # Stop, as the engine goes down
        _control(backend).cancel()

    engines.before_start = press_stop
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()

    qtbot.waitUntil(lambda: bool(engines.made) and engines.made[0].thread_id is not None)
    qtbot.wait(500)

    new_build = tmp_path / "data" / asset.path / asset.sha256[:12]
    assert build_in_use(asset, tmp_path / "data") == new_build  # still the update
    assert failure(asset, tmp_path / "data") is None  # a stop says nothing about the build


def test_closing_during_packaging_waits_even_if_it_began_a_moment_ago(
    make_backend: MakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    stopped: list[bool] = []
    monkeypatch.setattr(backend_module, "stop_all_engines", lambda: stopped.append(True))
    backend = make_backend()

    class JustCommitted(TimedControl):
        """Packaging began between looking at ``committed`` and calling ``cancel()``."""

        @property
        def committed(self) -> bool:
            return False  # what shutdown would have seen a moment before

        def cancel(self) -> bool:
            return False  # packaging has begun: cancel refuses

    backend._control = JustCommitted()

    backend.shutdown()

    assert stopped == []  # it took the packaging path: no engine is stopped mid-book


def test_the_start_up_scan_lists_the_cards_once(qtbot: QtBot, tmp_path: Path) -> None:
    scanned: list[bool] = []
    given: list[object] = []
    card = GpuDevice(0, "Vulkan0", NVIDIA, "gpu", 7 * 2**30, 8 * 2**30)

    def scanner(root: Path, cancelled: object) -> list[GpuDevice]:
        scanned.append(True)
        return [card]

    def probe(root: Path, gpu: bool, cancelled: object, devices: object) -> Speeds:
        given.append(devices)
        return Speeds()

    backend = Backend(
        engine_factory=Engines(),
        gpu_check=lambda: True,
        device_scanner=scanner,
        speed_probe=probe,
        assets=(),
        data_root=tmp_path / "data",
        player=None,
        settings=QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat),
        system_check=lambda: None,
    )
    try:
        qtbot.waitUntil(lambda: bool(given))
        # The card's name reaches the window as a queued signal, which may arrive after the
        # worker has already called the probe (seen once at a load average of 60 to 80).
        qtbot.waitUntil(lambda: backend.gpuName == NVIDIA)
    finally:
        backend.shutdown()  # even if the wait fails: never leave its thread running

    assert scanned == [True]
    assert given == [[card]]  # the probe gets that list instead of asking again
    assert backend.gpuName == NVIDIA


# --- The graphics card running out of memory (#49) --------------------------------------------


def _planned_pieces(backend: Backend) -> list[str]:
    assert backend._book is not None
    return [
        chunk.text
        for chapter in plan_chunks(backend._book, FakeEngine.max_chars)
        for chunk in chapter
        if chunk.speakable
    ]


def test_running_out_of_graphics_memory_mid_book_is_in_the_banner_and_the_book_goes_on(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    engines.oom_at = 3  # another program takes the card's memory on the third piece
    engines.block_at = 5  # hold a later piece, to look at the window mid-book
    backend = make_backend(engines, gpu=True, scan=NVIDIA, speeds=Speeds(cpu=3.1))
    qtbot.waitUntil(lambda: backend.gpuName != "")
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()

    qtbot.waitUntil(engines.blocked.is_set, timeout=CONVERSION_TIMEOUT)
    qtbot.waitUntil(lambda: backend.errorMessage != "")
    assert backend.screen == "converting"  # still going
    assert backend.errorMessage == RAN_OUT_OF_MEMORY_NOTE
    assert backend.gpuName == ""
    assert backend.hardwareLabel == "CPU · ABOUT 3.1× REAL TIME"
    # The time left is the CPU's straight away, from the speed test's 3.1x.
    qtbot.waitUntil(lambda: backend.timeLeft != "--:--:--")
    assert backend.speedLabel == "3.1× REAL TIME"

    engines.release.set()
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)
    assert backend.warnings == [RAN_OUT_OF_MEMORY_NOTE]
    assert backend.errorMessage == ""  # the done screen's notes say it now, not twice
    assert engines.texts == _planned_pieces(backend)  # each piece once, in order: nothing lost
    assert engines.on_card == engines.texts[:2]  # the rest on the CPU
    assert [engine.use_gpu for engine in engines.made] == [True]  # one engine, one book


def test_running_out_of_graphics_memory_at_start_is_in_the_banner_too(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    engines.oom_at_start = True
    engines.block_at = 1
    backend = make_backend(engines, gpu=True, scan=NVIDIA)
    qtbot.waitUntil(lambda: backend.gpuName != "")
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()

    qtbot.waitUntil(engines.blocked.is_set, timeout=CONVERSION_TIMEOUT)
    qtbot.waitUntil(lambda: backend.errorMessage != "")
    assert backend.errorMessage == OUT_OF_MEMORY_NOTE
    assert backend.gpuName == ""
    engines.release.set()
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)
    assert backend.warnings == [OUT_OF_MEMORY_NOTE]
    assert backend.errorMessage == ""


def test_the_card_not_working_at_start_stays_off_the_banner(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    engines.gpu_warning = "The graphics card didn't work, so Tomecast used the CPU."
    seen: list[str] = []
    backend = make_backend(engines, gpu=True)
    backend.errorMessageChanged.connect(lambda: seen.append(backend.errorMessage))
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "done"
    assert [message for message in seen if message] == []  # unchanged: the done screen only


def test_a_book_that_ran_out_of_graphics_memory_doesnt_prove_the_build(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asset, _ = _engine_update(tmp_path)
    engines = Engines()
    engines.oom_at = 2
    backend = make_backend(
        engines, gpu=True, assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None
    )
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "done"
    qtbot.wait(300)  # proving (which mustn't happen) comes after the done screen
    slot = _installed_state(tmp_path)["slots"]["engine"]
    assert slot["proven"] is False
    assert slot["previous"] == "engines/engine-0.1"  # the build that worked is kept


def test_a_failure_after_running_out_of_graphics_memory_doesnt_roll_back(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asset, _ = _engine_update(tmp_path)
    engines = Engines()
    engines.oom_at = 2
    engines.fail_from = 4  # then the CPU fails too (short of memory as well)
    backend = make_backend(
        engines, gpu=True, assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None
    )
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert UPDATE_FAILED_NOTE not in backend.errorMessage
    assert backend.errorMessage.endswith(
        "The audio made so far is kept, so starting again continues from there."
    )
    new_build = tmp_path / "data" / asset.path / asset.sha256[:12]
    assert build_in_use(asset, tmp_path / "data") == new_build  # not rolled back...
    assert failure(asset, tmp_path / "data") is None  # ...and not blamed


def test_a_piece_too_slow_on_a_busy_cpu_doesnt_roll_back_an_update(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    # A busy computer made a piece run out of time on the CPU: not the build's fault, and a
    # rollback would start the book over in a new work folder.
    asset, _ = _engine_update(tmp_path)
    engines = Engines()

    def too_slow(count: int, output: Path) -> None:
        if count >= 3:
            raise EngineTooSlow(
                "the voice engine took more than 25 minutes over one piece of text, so this "
                "computer is too busy or too slow for it just now.",
                limit=1500,
                on_card=False,
            )

    engines.before_piece = too_slow
    backend = make_backend(engines, assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None)
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert "too busy or too slow" in backend.errorMessage
    assert UPDATE_FAILED_NOTE not in backend.errorMessage
    assert backend.errorMessage.endswith(
        "The audio made so far is kept, so starting again continues from there."
    )
    new_build = tmp_path / "data" / asset.path / asset.sha256[:12]
    assert build_in_use(asset, tmp_path / "data") == new_build  # not rolled back...
    assert failure(asset, tmp_path / "data") is None  # ...and not blamed


def test_a_failure_after_the_card_was_lost_doesnt_roll_back(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asset, _ = _engine_update(tmp_path)
    engines = Engines()
    engines.lost_at = 2  # the card is reset partway (#53)...
    engines.fail_from = 4  # ...then the CPU fails too
    backend = make_backend(
        engines, gpu=True, assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None
    )
    seen: list[str] = []
    backend.errorMessageChanged.connect(lambda: seen.append(backend.errorMessage))
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert DEVICE_LOST_NOTE in seen  # in the banner when it happened
    assert backend.screen == "voice"
    assert UPDATE_FAILED_NOTE not in backend.errorMessage
    new_build = tmp_path / "data" / asset.path / asset.sha256[:12]
    assert build_in_use(asset, tmp_path / "data") == new_build  # not rolled back...
    assert failure(asset, tmp_path / "data") is None  # ...and not blamed


# --- A build that loses the card on every book (#86) -------------------------------------------


def _card_update(
    tmp_path: Path, make_backend: MakeBackend, engines: Engines
) -> tuple[Asset, Path, Path, Backend]:
    """A graphics-card engine update that passes its check. Returns the asset, the old build,
    the new one, and the window."""
    asset, legacy = _engine_update(tmp_path)
    backend = make_backend(
        engines, gpu=True, assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None
    )
    return asset, legacy, tmp_path / "data" / asset.path / asset.sha256[:12], backend


def test_an_update_that_loses_the_card_on_three_books_is_rolled_back_in_the_window(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    asset, legacy, new_build, backend = _card_update(tmp_path, make_backend, engines)
    root = tmp_path / "data"
    _open(qtbot, backend, _short_book(tmp_path))
    books: list[list[str]] = []
    for book in range(3):
        before = len(engines.texts)
        engines.lost_at = before + 1  # each book loses the card on its first piece

        _convert(qtbot, backend)

        assert backend.screen == "done"  # the book is made all the same...
        assert DEVICE_LOST_NOTE in backend.warnings
        assert engines.made[-1].pinned == {"engine": new_build}
        books.append(engines.texts[before:])
        if book < 2:
            assert UPDATE_FAILED_NOTE not in backend.warnings
            assert build_in_use(asset, root) == new_build  # the first two don't roll back
            assert failure(asset, root) is None
    assert books[2] == books[0]  # ...with every piece: nothing lost

    assert backend.warnings[-1] == UPDATE_FAILED_NOTE  # the third
    assert build_in_use(asset, root) == legacy
    assert failure(asset, root) == LOST_CARD_REASON

    engines.lost_at = None
    _convert(qtbot, backend)  # the next book

    assert backend.screen == "done"
    assert engines.made[-1].pinned == {"engine": legacy}  # the build that worked on the card
    assert UPDATE_FAILED_NOTE not in backend.warnings


def test_books_that_fail_after_losing_the_card_count_too_in_the_window(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    asset, legacy, new_build, backend = _card_update(tmp_path, make_backend, engines)
    root = tmp_path / "data"
    _open(qtbot, backend, _short_book(tmp_path))
    for _ in range(2):
        engines.lost_at = engines.fail_from = len(engines.texts) + 1  # then the CPU fails
        _convert(qtbot, backend)
        assert backend.screen == "voice"
        assert UPDATE_FAILED_NOTE not in backend.errorMessage
        assert build_in_use(asset, root) == new_build
    engines.lost_at = engines.fail_from = len(engines.texts) + 1

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert backend.errorMessage.endswith(
        f"{UPDATE_FAILED_NOTE} Start again to make the book with it."
    )
    assert build_in_use(asset, root) == legacy
    assert failure(asset, root) == LOST_CARD_REASON

    engines.lost_at = engines.fail_from = None
    _convert(qtbot, backend)  # Start again

    assert backend.screen == "done"
    assert engines.made[-1].pinned == {"engine": legacy}


class AbortableEngine(FakeEngine):
    """As AutoKokoro does: :meth:`abort` (the window's Cancel) stops a request in flight at
    once, by killing the engine, and the request then fails with an engine error."""

    def __init__(self, engines: Engines, voice: str, speed: float, use_gpu: bool = False) -> None:
        super().__init__(engines, voice, speed, use_gpu)
        self.aborted = threading.Event()

    def abort(self) -> None:
        self.aborted.set()

    def synthesize(self, text: str, output: Path) -> None:
        engines = self._engines
        if self.aborted.is_set():
            raise EngineError("the voice engine isn't running")
        if engines.block_at == len(engines.texts) + 1:  # stuck, as on a slow CPU
            engines.texts.append(text)
            engines.blocked.set()
            if not self.aborted.wait(timeout=60):  # the real one: up to 25 or 55 minutes
                raise AssertionError("never stopped")
            raise EngineCrashed("the voice engine crashed and didn't recover. Its log:\n")
        super().synthesize(text, output)


class AbortableEngines(Engines):
    def __call__(
        self, root: Path, voice: str, speed: float, use_gpu: bool = False
    ) -> AbortableEngine:
        engine = AbortableEngine(self, voice, speed, use_gpu)
        self.made.append(engine)
        return engine


def test_cancel_stops_the_engines_request_in_flight_and_blames_nothing(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """The window's Cancel doesn't wait for a piece stuck on a slow CPU: the engine is
    stopped at once, the run ends as stopped (not failed), a just-switched build isn't rolled
    back or counted, the pieces made are kept, and Start finishes the book with no text lost."""
    engines = AbortableEngines()
    asset, _, new_build, backend = _card_update(tmp_path, make_backend, engines)
    engines.block_at = 3
    failed: list[str] = []
    backend._worker.failed.connect(lambda job, message: failed.append(message))
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(engines.blocked.is_set)

    started = time.monotonic()
    backend.cancelConversion()

    assert backend.screen == "voice"
    assert backend.errorMessage == STOPPED_MESSAGE
    # Not released: only stopping the engine ends the stuck request.
    qtbot.waitUntil(lambda: engines.made[0].closed, timeout=5000)
    assert time.monotonic() - started < 5
    stuck = engines.made[0]
    assert isinstance(stuck, AbortableEngine) and stuck.aborted.is_set()
    qtbot.wait(300)
    assert failed == []  # stopped, not failed
    assert backend.errorMessage == STOPPED_MESSAGE
    assert build_in_use(asset, tmp_path / "data") == new_build  # not rolled back
    assert failure(asset, tmp_path / "data") is None
    assert "lost_card" not in _installed_state(tmp_path)["slots"]["engine"]
    assert not engines.made[0].fell_back
    assert len(engines.texts) == 3

    backend.startConversion()
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)
    texts = _speakable_texts(backend)
    # The two pieces made are kept; the one cut off is voiced again, then the rest, once each.
    assert engines.texts == texts[:3] + texts[2:]
    assert (tmp_path / "Short Book.m4b").is_file()


def test_stopping_after_the_card_was_lost_doesnt_count(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    asset, _, new_build, backend = _card_update(tmp_path, make_backend, engines)
    engines.lost_at, engines.block_at = 1, 2  # the card is lost, then the user stops
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(engines.blocked.is_set)

    backend.cancelConversion()
    engines.release.set()
    qtbot.waitUntil(lambda: bool(engines.made) and engines.made[0].closed)
    qtbot.wait(300)

    assert engines.made[0].device_lost
    assert build_in_use(asset, tmp_path / "data") == new_build
    assert "lost_card" not in _installed_state(tmp_path)["slots"]["engine"]


def test_books_that_ran_out_of_graphics_memory_dont_count_in_the_window(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    asset, _, new_build, backend = _card_update(tmp_path, make_backend, engines)
    _open(qtbot, backend, _short_book(tmp_path))

    for _ in range(3):
        engines.oom_at = len(engines.texts) + 1
        _convert(qtbot, backend)
        assert backend.screen == "done"

    assert UPDATE_FAILED_NOTE not in backend.warnings
    assert build_in_use(asset, tmp_path / "data") == new_build
    assert "lost_card" not in _installed_state(tmp_path)["slots"]["engine"]


def test_a_proven_build_never_rolls_back_for_lost_cards_in_the_window(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    asset, _, new_build, backend = _card_update(tmp_path, make_backend, engines)
    _open(qtbot, backend, _short_book(tmp_path))
    _convert(qtbot, backend)  # on the card throughout: proven
    qtbot.waitUntil(lambda: _installed_state(tmp_path)["slots"]["engine"]["proven"] is True)

    for _ in range(3):
        engines.lost_at = len(engines.texts) + 1
        _convert(qtbot, backend)
        assert backend.screen == "done"

    assert UPDATE_FAILED_NOTE not in backend.warnings
    assert build_in_use(asset, tmp_path / "data") == new_build
    assert "lost_card" not in _installed_state(tmp_path)["slots"]["engine"]


def test_the_switch_is_said_even_if_the_cpus_first_try_fails(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    engines.oom_at = 3  # the card runs out on the third piece...
    engines.fail_once_at = 3  # ...and the CPU's first try at it fails too (retried after)
    backend = make_backend(engines, gpu=True, scan=NVIDIA, speeds=Speeds(cpu=3.1))
    qtbot.waitUntil(lambda: backend.gpuName != "")
    seen: list[str] = []
    backend.errorMessageChanged.connect(lambda: seen.append(backend.errorMessage))
    _open(qtbot, backend, _short_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "done"
    assert seen == [RAN_OUT_OF_MEMORY_NOTE, ""]  # in the banner while it went on
    assert backend.gpuName == ""
    assert short_name(NVIDIA) not in backend._speeds  # the CPU's speed isn't filed as the card's
    assert backend.warnings == [RAN_OUT_OF_MEMORY_NOTE]
    pieces = _planned_pieces(backend)
    assert engines.texts == [*pieces[:3], *pieces[2:]]  # the third tried once more, on the CPU


def test_the_cpus_speed_after_the_switch_is_kept_under_the_engines_threads(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(machine, "cpu_count", lambda: 16)
    pin_machine(monkeypatch, tmp_path / "plugged", supplies=PLUGGED_IN)  # 8 threads
    engines = Engines()
    engines.oom_at = 3
    engines.block_at = 2
    backend = make_backend(engines, gpu=True, scan=NVIDIA)
    qtbot.waitUntil(lambda: backend.gpuName != "")
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    backend.startConversion()
    qtbot.waitUntil(engines.blocked.is_set, timeout=CONVERSION_TIMEOUT)
    assert engines.made[0].threads == 8

    # The charger is pulled mid-book (the scan would now say 4), then the card runs out.
    pin_machine(monkeypatch, tmp_path / "laptop", supplies=ON_BATTERY)
    engines.release.set()
    qtbot.waitUntil(lambda: backend.screen == "done", timeout=CONVERSION_TIMEOUT)

    assert "CPU/8" in backend._speeds  # what the engine voiced with
    assert "CPU/4" not in backend._speeds


# --- The listen-back check (#65), for a voice that asks for it ---------------------------------

STUBBORN = "Beware the Jabberwock, my son."


class ListeningEngine(FakeEngine):
    """A voice that asks for the listen-back check, as the premium voice does, and skips
    words like :func:`fake_speech.skipping`: it never gets the Jabberwock sentence right."""

    listen_back = True
    fallback_voice = "bm_george"
    executable = Path("/nonexistent/audiocpp_server")
    builds: Mapping[str, Path] = {}
    seed = 42

    def synthesize(self, text: str, output: Path) -> None:
        engines = self._engines
        engines.texts.append(text)
        if engines.fail_from is not None and len(engines.texts) >= engines.fail_from:
            raise RuntimeError("engine crashed")
        write_speech(output, skipping(text, self.seed), SAMPLE_RATE)


class ListeningEngines(Engines):
    def __call__(self, root: Path, voice: str, speed: float, use_gpu: bool = False) -> FakeEngine:
        engine = ListeningEngine(self, voice, speed, use_gpu)
        self.made.append(engine)
        return engine


@pytest.fixture
def listening(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(listen_back, "RecogniserServer", FakeRecogniserServer)
    monkeypatch.setattr(listen_back, "KokoroServer", FakeKokoroServer)
    monkeypatch.setattr(FakeKokoroServer, "rate", SAMPLE_RATE)
    FakeKokoroServer.made = []
    FakeRecogniserServer.made = []


def _jabberwock_book(folder: Path, text: str = STUBBORN, language: str = "en") -> Path:
    pages = [Page("c1.xhtml", f"<p>It began. {text}</p><p>It ended.</p>")]
    return build_epub(folder / "poem.epub", pages, toc=[NavPoint("Chapter 1", "c1.xhtml")],
                      title="A Poem", language=language)  # fmt: skip


@pytest.mark.usefixtures("listening")
def test_the_done_screen_says_what_kokoro_read_for_a_voice_that_kept_skipping(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = ListeningEngines()
    backend = make_backend(engines)
    _open(qtbot, backend, _jabberwock_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "done"
    # The voice tried, then tried again with a new seed (too short to split)...
    assert [t for t in engines.texts if "Jabberwock" in t] == [STUBBORN, STUBBORN]
    (kokoro,) = FakeKokoroServer.made
    assert kokoro.texts == [STUBBORN] and kokoro.voice == "bm_george" and kokoro.closed  # ...then
    assert backend.warnings == [
        "Kokoro (bm_george) read 1 piece of text that Fake voice kept leaving words out of."
    ]
    (recogniser,) = FakeRecogniserServer.made
    assert recogniser.started and recogniser.closed  # started and stopped with the book


# Mostly English, so the voice can read the book (one that is mostly Russian is refused sooner,
# by the voice check, as the voice can't read it at all), but the check can't hear the Russian.
RUSSIAN = (
    "The rain kept falling on the old grey roofs of the town, and nobody went out. "
    "Она сказала, что никогда не вернётся домой."
)


@pytest.mark.usefixtures("listening")
def test_a_book_the_check_cant_read_is_refused_in_the_window(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = ListeningEngines()
    backend = make_backend(engines)
    _open(qtbot, backend, _jabberwock_book(tmp_path, RUSSIAN))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert "can't be checked for skipped words" in backend.errorMessage
    assert engines.texts == []  # nothing voiced
    assert not any(made.started for made in FakeRecogniserServer.made)


@pytest.mark.usefixtures("listening")
@pytest.mark.parametrize(
    ("text", "language", "reason"),
    [
        (RUSSIAN, "en", "only reads Latin-script text"),
        ("Il faisait beau ce jour-là.", "fr", "only hears English"),
    ],
    ids=["another script", "another language"],
)
def test_a_book_the_check_cant_read_doesnt_roll_back_an_update_in_the_window(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, text: str, language: str, reason: str
) -> None:
    """Refusing a book the check can't read is the check's verdict, not the new build's: the
    build on trial stays in use and isn't blamed."""
    asset, _ = _engine_update(tmp_path)
    engines = ListeningEngines()
    backend = make_backend(engines, assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None)
    _open(qtbot, backend, _jabberwock_book(tmp_path, text, language))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert "can't be checked for skipped words" in backend.errorMessage
    assert reason in backend.errorMessage
    assert UPDATE_FAILED_NOTE not in backend.errorMessage
    new_build = tmp_path / "data" / asset.path / asset.sha256[:12]
    assert build_in_use(asset, tmp_path / "data") == new_build  # not rolled back...
    assert failure(asset, tmp_path / "data") is None  # ...and not blamed
    assert engines.texts == []  # nothing voiced


@pytest.mark.usefixtures("listening")
def test_words_the_voice_keeps_skipping_dont_roll_back_an_update_in_the_window(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset, _ = _engine_update(tmp_path)
    real = listen_back.for_engine

    def stopping(*args: Any, **kwargs: Any) -> listen_back.SpokenTextCheck | None:
        return real(*args, **{**kwargs, "on_unfixable": "stop"})

    monkeypatch.setattr(listen_back, "for_engine", stopping)
    backend = make_backend(
        ListeningEngines(), assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None
    )
    _open(qtbot, backend, _jabberwock_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert "Jabberwock" in backend.errorMessage
    assert UPDATE_FAILED_NOTE not in backend.errorMessage
    new_build = tmp_path / "data" / asset.path / asset.sha256[:12]
    assert build_in_use(asset, tmp_path / "data") == new_build  # not rolled back...
    assert failure(asset, tmp_path / "data") is None  # ...and not blamed
    assert FakeRecogniserServer.made[-1].closed


@pytest.mark.usefixtures("listening")
def test_an_engine_failure_under_the_check_still_rolls_back_in_the_window(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    asset, legacy = _engine_update(tmp_path)
    engines = ListeningEngines()
    engines.fail_from = 1
    backend = make_backend(engines, assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None)
    _open(qtbot, backend, _jabberwock_book(tmp_path))

    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert backend.errorMessage.endswith(
        "The voice engine update didn't work on this computer, so Tomecast kept using the "
        "previous version. Start again to make the book with it."
    )
    assert build_in_use(asset, tmp_path / "data") == legacy


# --- The premium voice (Ming, issue #11) --------------------------------------------------


def _premium_labels(backend: Backend) -> list[str]:
    return [group["label"] for group in backend.voiceGroups if "PREMIUM" in group["label"]]


def test_the_premium_voices_are_listed_only_while_the_card_is_in_use(
    make_backend: MakeBackend,
) -> None:
    assert _premium_labels(make_backend(gpu=False)) == []
    backend = make_backend(gpu=True)
    assert _premium_labels(backend) == ["PREMIUM · BRITISH", "PREMIUM · AMERICAN"]
    names = [v["id"] for g in backend.voiceGroups if "PREMIUM" in g["label"] for v in g["voices"]]
    assert sorted(names) == sorted(ming.VOICES)
    backend.setUseGpu(False)
    assert _premium_labels(backend) == []


def test_choosing_a_premium_voice(make_backend: MakeBackend) -> None:
    backend = make_backend(gpu=True)
    backend.setSpeed(3.0)
    backend.setVoice("UK_George")
    assert backend.voice == "UK_George"
    assert backend.voiceLabel == "GEORGE · PREMIUM · BRITISH"
    assert backend.speed == ming.MAX_SPEED  # all of Ming's speed is the stretch, up to 2x
    backend.setSpeed(2.5)
    assert backend.speed == ming.MAX_SPEED
    backend.setVoice("af_heart")
    backend.setSpeed(2.5)
    assert backend.speed == 2.5  # Kokoro still goes to 3x


def test_turning_the_card_off_goes_back_to_a_kokoro_voice(make_backend: MakeBackend) -> None:
    backend = make_backend(gpu=True)
    backend.setVoice("US_Emma")
    backend.setUseGpu(False)
    assert backend.voice == DEFAULT_VOICE
    backend.setVoice("US_Emma")  # not listed without the card
    assert backend.voice == DEFAULT_VOICE


def test_the_download_note_says_when_start_downloads_the_premium_voice(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    backend = make_backend(gpu=True, assets=None)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.goTo("voice")
    assert backend.downloadNote == _note_for(GPU_DOWNLOADS)
    # The engine build, Ming and its check's recogniser, and Kokoro's files, for the chunks
    # Kokoro reads and for when the card fails (nothing is installed here, so they're
    # missing too).
    backend.setVoice("UK_George")
    mb = math.ceil(sum(a.size for a in (*GPU_DOWNLOADS, MING_Q8, RECOGNISER)) / 1_000_000)
    assert backend.downloadNote == (
        f"STARTING DOWNLOADS THE PREMIUM VOICE ONCE · {mb:,} MB · NEEDS A GRAPHICS CARD"
    )


def test_a_premium_voice_converts_with_ming(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines, gpu=True)
    _open(qtbot, backend, _short_book(tmp_path))
    backend.setVoice("UK_Charlotte")
    _convert(qtbot, backend)
    assert backend.screen == "done"
    assert [engine.voice for engine in engines.made] == ["UK_Charlotte"]
    assert not any("preview" in warning.lower() for warning in backend.warnings)


def test_the_premium_note_says_what_they_need_while_they_are_listed(
    make_backend: MakeBackend,
) -> None:
    assert make_backend(gpu=False).premiumNote == ""
    backend = make_backend(gpu=True)  # nothing to download (the test's files are "installed")
    assert backend.premiumNote == "PREMIUM VOICES · NEED A GRAPHICS CARD"
    backend.setUseGpu(False)
    assert backend.premiumNote == ""


def test_the_premium_note_gives_the_download_size(make_backend: MakeBackend) -> None:
    backend = make_backend(gpu=True, assets=None)  # nothing installed yet
    # The engine, Ming, its check's recogniser, and Kokoro's files: about 2 GB in all here.
    size = sum(a.size for a in (AUDIOCPP_VULKAN, MING_Q8, RECOGNISER, ESPEAK_NG, KOKORO_Q8))
    assert backend.premiumNote == (
        f"PREMIUM VOICES · {size / 1e9:.1f} GB DOWNLOAD · NEED A GRAPHICS CARD"
    )


_ONE_CARD = json.dumps(
    {"devices": [{"backend": "vulkan", "index": 0, "name": "Vulkan0", "type": "gpu",
                  "description": "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU",
                  "memory": {"free_bytes": 7_000_000_000, "total_bytes": 8_000_000_000}}]}
)  # fmt: skip


def test_when_the_card_fails_kokoro_finishes_the_book_and_the_window_says_so(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real AutoMing, on the fake engine: Ming runs out of graphics memory on the first
    piece of chapter 2, and Kokoro's George finishes the book on the card."""
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    monkeypatch.setenv("FAKE_DEVICES", _ONE_CARD)
    monkeypatch.setenv("FAKE_ONLY_MODEL", "ming")
    monkeypatch.setenv("FAKE_HEARD_LAST", "1")  # the recogniser hears every word
    server = write_fake_server(tmp_path / "audiocpp_server")
    made: list[ming.AutoMing] = []

    def engines(root: Path, voice: str, speed: float, use_gpu: bool) -> ming.AutoMing:
        engine = ming.AutoMing(
            root, voice=voice, speed=speed, use_gpu=use_gpu, executable=server, startup_timeout=20
        )
        made.append(engine)
        return engine

    book = _short_book(tmp_path)
    pieces = [c for chunks in plan_chunks(read_book(book), ming.MAX_CHARS) for c in chunks]
    first_of_two = next(i for i, c in enumerate(pieces) if c.chapter != pieces[0].chapter)
    monkeypatch.setenv("FAKE_OOM_VULKAN_AFTER", str(first_of_two))
    backend = make_backend(engines, gpu=True)
    _open(qtbot, backend, book)
    backend.setVoice("UK_George")
    _convert(qtbot, backend)

    assert backend.screen == "done"
    note = (
        "The graphics card stopped working, so the rest of this book uses Kokoro's George "
        "(similar British voice). Chapter 1 is in the premium voice."
    )
    assert note in backend.warnings
    assert backend.errorMessage == ""  # shown in the banner while it was made, then listed
    (engine,) = made
    assert engine.switched_to == "bm_george"
    assert backend.gpuName  # Kokoro carried on on the card, and the window says the card
    events = [json.loads(line) for line in (tmp_path / "fake.log").read_text().splitlines()]
    voiced = [e for e in events if e["event"] == "voiced"]
    models = [e["model"] for e in voiced]
    assert models == ["ming"] * first_of_two + ["kokoro"] * (len(models) - first_of_two)
    # Each piece voiced once (the window voices the text as prepared, so count rather than
    # compare it), and the piece the card refused was voiced again by Kokoro.
    texts = [e["body"]["input"] for e in voiced]
    assert len(texts) == len(set(texts)) == sum(1 for c in pieces if c.speakable)
    (refused,) = [e for e in events if e["event"] == "out of memory"]
    assert refused["body"]["input"] == texts[first_of_two]
    # The recogniser, from the same build on its CPU, heard Ming's pieces, and nothing from the
    # one the card failed on (Kokoro's) on.
    heard = [e for e in events if e["event"] == "transcribed"]
    assert len(heard) == first_of_two
    assert {e["backend"] for e in heard} == {"cpu"}


def test_a_book_kokoro_took_over_before_finishes_in_kokoro_in_the_window(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Started again after Kokoro took over (pieces of both voices in its work folder):
    the real AutoMing starts as Kokoro, so the book changes voice once, and the window says
    why."""
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    monkeypatch.setenv("FAKE_DEVICES", _ONE_CARD)
    server = write_fake_server(tmp_path / "audiocpp_server")

    def engines(root: Path, voice: str, speed: float, use_gpu: bool) -> ming.AutoMing:
        return ming.AutoMing(
            root, voice=voice, speed=speed, use_gpu=use_gpu, executable=server, startup_timeout=20
        )

    book = _short_book(tmp_path)
    backend = make_backend(engines, gpu=True)
    _open(qtbot, backend, book)
    backend.setVoice("UK_George")
    workdir = work_folder(tmp_path / "data", book, "UK_George", 1.0, use_gpu=True, builds={})
    (workdir / "chunks").mkdir(parents=True)
    write_speech(workdir / "chunks" / "c000-p0000-s00.wav", "Hello.", 44_100)
    write_speech(workdir / "chunks" / "c000-p0001-s00.wav", "Hello.", 24_000)
    _convert(qtbot, backend)

    assert backend.screen == "done"
    assert ming.resumed_note("UK_George") in backend.warnings
    events = [json.loads(line) for line in (tmp_path / "fake.log").read_text().splitlines()]
    assert {e["model"] for e in events if e["event"] == "voiced"} == {"kokoro"}
    assert not any(e["event"] == "transcribed" for e in events)  # Kokoro isn't listened to


def test_a_book_kokoro_started_goes_back_to_the_premium_voice_in_the_window(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every piece in the work folder is Kokoro's: the premium voice reads the book, and the
    done screen says so."""
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    monkeypatch.setenv("FAKE_DEVICES", _ONE_CARD)
    monkeypatch.setenv("FAKE_HEARD_LAST", "1")
    server = write_fake_server(tmp_path / "audiocpp_server")

    def engines(root: Path, voice: str, speed: float, use_gpu: bool) -> ming.AutoMing:
        return ming.AutoMing(
            root, voice=voice, speed=speed, use_gpu=use_gpu, executable=server, startup_timeout=20
        )

    book = _short_book(tmp_path)
    backend = make_backend(engines, gpu=True)
    _open(qtbot, backend, book)
    backend.setVoice("UK_George")
    workdir = work_folder(tmp_path / "data", book, "UK_George", 1.0, use_gpu=True, builds={})
    (workdir / "chunks").mkdir(parents=True)
    write_speech(workdir / "chunks" / "c000-p0000-s00.wav", "Hello.", 24_000)
    _convert(qtbot, backend)

    assert backend.screen == "done"
    assert ming.started_over_note("UK_George") in backend.warnings
    events = [json.loads(line) for line in (tmp_path / "fake.log").read_text().splitlines()]
    assert {e["model"] for e in events if e["event"] == "voiced"} == {"ming"}


@pytest.mark.usefixtures("listening")
def test_the_window_names_the_premium_voice_and_its_kokoro_in_the_checks_note(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """For the premium voice, the note names it and its closest Kokoro voice, and Kokoro
    gets the run's builds as prepared (the voice's own, ``engine.builds``, leave out eSpeak,
    which Kokoro needs)."""
    asset, _ = _engine_update(tmp_path)
    backend = make_backend(
        ListeningEngines(), gpu=True, assets=(asset,),
        engine_check=lambda r, g, c: lambda n, o: None,
    )  # fmt: skip
    _open(qtbot, backend, _jabberwock_book(tmp_path))
    backend.setVoice("UK_George")
    _convert(qtbot, backend)

    assert backend.screen == "done"
    assert (
        "Kokoro's George (similar British voice) read 1 piece of text that the premium voice "
        "kept leaving words out of."
    ) in backend.warnings
    (kokoro,) = FakeKokoroServer.made
    assert kokoro.voice == "bm_george" and kokoro.backend == "cpu"
    # The run's builds as prepared, not the voice's own (ListeningEngine.builds is empty).
    new_build = tmp_path / "data" / asset.path / asset.sha256[:12]
    assert kokoro.kwargs["builds"] == {asset.slot: new_build}
    (ears,) = FakeRecogniserServer.made
    assert ears.kwargs["builds"] == {asset.slot: new_build}


# --- The premium voice: speeds, checks and rollbacks (review of #62) ---------------------------


def test_the_premium_voices_need_no_opt_in(make_backend: MakeBackend) -> None:
    """The listen-back check is plugged in, so they're no longer a preview."""
    backend = make_backend(gpu=True)
    assert _premium_labels(backend) == ["PREMIUM · BRITISH", "PREMIUM · AMERICAN"]
    assert "PREVIEW" not in backend.premiumNote
    backend.setVoice("UK_George")
    assert backend.voice == "UK_George"


def _saved(tmp_path: Path, **values: object) -> None:
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    for key, value in values.items():
        settings.setValue(key, value)
    settings.sync()


def test_a_saved_premium_voice_without_a_card_is_the_default_voice(
    make_backend: MakeBackend, tmp_path: Path
) -> None:
    _saved(tmp_path, voice="UK_George")
    assert make_backend(gpu=False).voice == DEFAULT_VOICE


def test_a_saved_premium_voice_with_a_card_is_kept(
    make_backend: MakeBackend, tmp_path: Path
) -> None:
    _saved(tmp_path, voice="UK_George")
    assert make_backend(gpu=True).voice == "UK_George"


def test_a_saved_speed_above_2x_is_capped_for_a_saved_premium_voice(
    make_backend: MakeBackend, tmp_path: Path
) -> None:
    _saved(tmp_path, voice="UK_George", speed=2.5)
    backend = make_backend(gpu=True)
    assert (backend.voice, backend.speed) == ("UK_George", ming.MAX_SPEED)


def test_the_premium_voices_speed_is_kept_apart_from_kokoros(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Measured on the same card, the premium voice's speed never replaces Kokoro's (it's
    several times slower), and its estimate never uses Kokoro's."""
    card = "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU"
    backend = make_backend(
        gpu=True, scan=card, speeds=Speeds(cpu=4.6, gpu=19.0, gpu_description=card)
    )
    _open(qtbot, backend, _short_book(tmp_path))
    qtbot.waitUntil(lambda: "NVIDIA RTX PRO 1000" in backend._speeds)
    used: list[tuple[float, float | None, bool]] = []
    summary = backend._chapters.summary

    def recording(
        speedup: float,
        speed: float = 1.0,
        *,
        voice_speed: float | None = None,
        listen_back: bool = False,
    ) -> Any:
        used.append((speedup, voice_speed, listen_back))
        return summary(speedup, speed, voice_speed=voice_speed, listen_back=listen_back)

    monkeypatch.setattr(backend._chapters, "summary", recording)
    assert backend.selectionSummary
    backend.setVoice("UK_George")
    assert backend.selectionSummary
    # Kokoro's card speed for Kokoro; the premium voice's own (its default until measured),
    # at its own voice speed of 1.0, for the premium voice. The default is a speed test's,
    # which leaves out the listen-back check, so the estimate adds it.
    assert used[0] == (19.0, None, False)
    assert used[-1] == (backend_module.DEFAULT_PREMIUM_SPEEDUP, 1.0, True)
    _convert(qtbot, backend)
    assert backend.screen == "done"
    assert backend._speeds["NVIDIA RTX PRO 1000"] == 19.0  # Kokoro's, untouched
    assert "NVIDIA RTX PRO 1000/ming" in backend._speeds
    # A conversion's own speed already includes the time its listen-back check took.
    assert backend.selectionSummary
    assert used[-1] == (backend._speeds["NVIDIA RTX PRO 1000/ming"], 1.0, False)


def test_a_premium_voice_book_routed_to_kokoro_is_measured_as_kokoro(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """A French book with a premium voice is read by the closest Kokoro voice: what it measures
    is Kokoro's speed, never filed as the premium voice's (whose estimate would be far too
    quick)."""
    card = "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU"
    engines = Engines()
    backend = make_backend(
        engines, gpu=True, scan=card, speeds=Speeds(cpu=4.6, gpu=19.0, gpu_description=card)
    )
    pages = [
        Page("c1.xhtml", "<p>Il était une fois. Il était tard. Le vent soufflait.</p>"
                         "<p>Puis il cessa. Les étoiles parurent. Tout le monde dormait.</p>"),
    ]  # fmt: skip
    _open(qtbot, backend, build_epub(tmp_path / "fr.epub", pages, title="Conte", language="fr"))
    qtbot.waitUntil(lambda: "NVIDIA RTX PRO 1000" in backend._speeds)
    backend.setVoice("UK_George")
    _convert(qtbot, backend)
    assert backend.screen == "done"
    assert [e.voice for e in engines.made] == ["bm_george"]
    assert "NVIDIA RTX PRO 1000/ming" not in backend._speeds
    assert backend._speeds["NVIDIA RTX PRO 1000"] != 19.0  # measured again, as Kokoro's


def test_the_window_checks_a_new_engine_build_with_the_jobs_own_voice(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tomecast.gui import worker as worker_module

    asked: list[str] = []

    def recording(root: Path, voice: str, use_gpu: bool, cancelled: object) -> list[object]:
        asked.append(voice)
        return []

    monkeypatch.setattr(worker_module, "voice_checks", recording)
    backend = make_backend(gpu=True)  # the real checks: no engine_check given
    _open(qtbot, backend, _short_book(tmp_path))
    backend.setVoice("UK_George")
    _convert(qtbot, backend)
    assert asked == ["UK_George"]


class _FakePremium(FakeEngine):
    """A fake engine the worker takes for the premium voice (see the test below)."""


def test_a_premium_voice_failure_never_rolls_the_engine_build_back(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same failure that rolls a just-switched build back under Kokoro
    (test_an_update_that_fails_on_the_book_is_rolled_back) doesn't under the premium voice:
    what fails there is the voice's, not the shared build's."""
    monkeypatch.setattr(ming, "MingServer", _FakePremium)
    asset, _legacy = _engine_update(tmp_path)
    engines = Engines()
    engines.start_error = "the voice engine keeps crashing. Its log:\nSegmentation fault"

    def factory(root: Path, voice: str, speed: float, use_gpu: bool = False) -> FakeEngine:
        engine = _FakePremium(engines, voice, speed, use_gpu)
        engines.made.append(engine)
        return engine

    backend = make_backend(
        factory, gpu=True, assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None
    )
    _open(qtbot, backend, _short_book(tmp_path))
    backend.setVoice("UK_George")
    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert "didn't work on this computer" not in backend.errorMessage
    new_build = tmp_path / "data" / asset.path / asset.sha256[:12]
    assert build_in_use(asset, tmp_path / "data") == new_build  # kept, not rolled back


def test_a_routed_book_above_2x_is_made_at_2x_and_says_so(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Kokoro book at 2.5x that goes to the premium voice: never refused, made at 2x."""
    monkeypatch.setattr(ming, "CHECKED_LANGUAGES", frozenset({"en", "de"}))
    monkeypatch.setattr(voices_module, "premium_can_take", lambda root, use_gpu: True)
    engines = Engines()
    backend = make_backend(engines, gpu=True)
    pages = [Page("c1.xhtml", "<p>Es war einmal. Es war spät. Alle schliefen.</p>")]
    book = build_epub(tmp_path / "de.epub", pages, title="Buch", language="de")
    _open(qtbot, backend, book)
    backend.setSpeed(2.5)
    _convert(qtbot, backend)
    assert backend.screen == "done"
    assert [(e.voice, e.speed) for e in engines.made] == [("UK_George", 2.0)]
    assert ming.CAPPED_NOTE in backend.warnings


class _SkipsWords(FakeEngine):
    """A fake engine whose listen-back check gives up on the first piece."""

    def synthesize(self, text: str, output: Path) -> None:
        from tomecast import spoken_check

        comparison = spoken_check.compare(text, "")
        raise spoken_check.WordsSkippedError("c000-p0000-s00", text, text, comparison, 6)


def test_words_the_listen_back_check_kept_missing_never_roll_the_build_back(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """The failure that rolls a just-switched build back
    (test_an_update_that_fails_on_the_book_is_rolled_back) doesn't when it's the listen-back
    check's WordsSkippedError: that's the voice's, by its type, whatever engine raised it."""
    asset, _legacy = _engine_update(tmp_path)
    engines = Engines()

    def factory(root: Path, voice: str, speed: float, use_gpu: bool = False) -> FakeEngine:
        engine = _SkipsWords(engines, voice, speed, use_gpu)
        engines.made.append(engine)
        return engine

    backend = make_backend(factory, assets=(asset,), engine_check=lambda r, g, c: lambda n, o: None)
    _open(qtbot, backend, _short_book(tmp_path))
    _convert(qtbot, backend)

    assert backend.screen == "voice"
    assert "words were missing" in backend.errorMessage
    assert "didn't work on this computer" not in backend.errorMessage
    new_build = tmp_path / "data" / asset.path / asset.sha256[:12]
    assert build_in_use(asset, tmp_path / "data") == new_build  # kept, not rolled back


# --- Tidy up with AI (the AI cleanup pass) ---------------------------------------------------

AI_JUNK = "[Blank Page]"  # the rules keep it; the AI pass may leave it out (a sign of junk)
AI_CHAPTERS = ("Start", "Middle", "End")


def _book_with_stray_lines(folder: Path, name: str = "stray.epub") -> Path:
    """Three chapters, each with a stray line between its paragraphs."""
    pages = [
        Page(f"c{n}.xhtml", f"<p>{_words(150, word)}</p><p>{AI_JUNK}</p>"
                            f"<p>{_words(30, 'Then')}</p>")
        for n, word in enumerate(AI_CHAPTERS, 1)
    ]  # fmt: skip
    toc = [NavPoint(f"Chapter {n}. The {word}", f"c{n}.xhtml")
           for n, word in enumerate(AI_CHAPTERS, 1)]  # fmt: skip
    return build_epub(folder / name, pages, toc=toc, title="Stray Lines")


class AiModel:
    """The AI pass's model and its server, faked (a :data:`ServerFactory`). It labels every
    line it's asked about "drop" (the guards decide), records the threads it ran on and the
    configs it was started with, and can wait to be released or fail to start."""

    def __init__(self, *, block: bool = False, fail_to_start: Exception | None = None) -> None:
        self.block = block
        self.fail_to_start = fail_to_start
        self.asking = threading.Event()  # set by the first question
        self.release = threading.Event()
        self.threads: set[int] = set()
        self.started = 0
        self.stopped = 0
        self.configs: list[ServerConfig] = []

    def __call__(self, config: ServerConfig) -> contextlib.AbstractContextManager[AiModel]:
        self.configs.append(config)
        return self._running()

    @contextlib.contextmanager
    def _running(self) -> Iterator[AiModel]:
        self.started += 1
        if self.fail_to_start is not None:
            raise self.fail_to_start
        try:
            yield self
        finally:
            self.stopped += 1

    def generate_json(
        self, messages: Sequence[Message], schema: Mapping[str, object], max_tokens: int,
        timeout: float,
    ) -> Reply:  # fmt: skip
        self.threads.add(threading.get_ident())
        self.asking.set()
        if self.block:
            self.release.wait(10)
        keys = schema["properties"]
        assert isinstance(keys, dict)
        return Reply(json.dumps(dict.fromkeys(keys, "drop")))


class AiFiles:
    """The AI pass's files, faked: the download step asks for consent as prepare() does, and
    once the user agrees they count as installed."""

    def __init__(self) -> None:
        self.installed = False
        self.asked: list[list[str]] = []  # the names of what each consent question listed


@pytest.fixture
def ai_files(monkeypatch: pytest.MonkeyPatch) -> AiFiles:
    return fake_ai_files(monkeypatch)


def fake_ai_files(monkeypatch: pytest.MonkeyPatch) -> AiFiles:
    """Fake the AI pass's files (see :class:`AiFiles`)."""
    files = AiFiles()

    def prepare(
        assets: Sequence[Asset],
        root: Path,
        *,
        consent: Callable[[Sequence[Asset], bool], bool],
        **kwargs: object,
    ) -> downloads_module.Prepared:
        if not files.installed:
            files.asked.append([asset.name for asset in assets])
            if not consent(assets, False):
                raise downloads_module.DownloadDeclined("nothing was downloaded")
            files.installed = True
        return downloads_module.Prepared()

    real_needs_download = downloads_module.needs_download

    def needs_download(asset: Asset, root: Path, **kwargs: bool) -> bool:
        if asset in AI_CLEANUP_ASSETS:
            return not files.installed
        return real_needs_download(asset, root, **kwargs)

    monkeypatch.setattr(downloads_module, "prepare", prepare)
    monkeypatch.setattr(backend_module, "needs_download", needs_download)
    monkeypatch.setattr(cleanup_pass, "voice_threads", lambda: 2)
    monkeypatch.setattr(cleanup_pass, "idle_cpus", lambda: None)
    return files


def _tidy_up(qtbot: QtBot, backend: Backend) -> None:
    """Tick "Tidy up with AI", say yes to the download, and wait for the pass."""
    backend.setAiCleanup(True)
    if backend.aiStep == "consent":
        backend.acceptAiDownload()
    assert backend.aiStep == "working"
    qtbot.waitUntil(lambda: backend.aiStep != "working")


def test_tidy_up_with_ai_asks_first_then_leaves_out_stray_lines_on_the_worker(
    qtbot: QtBot, make_backend: MakeBackend, ai_files: AiFiles, tmp_path: Path
) -> None:
    model = AiModel()
    backend = make_backend(ai_server=model)
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    before = _speakable_texts(backend)
    assert before.count(AI_JUNK) == 3  # the rules alone keep it
    assert (backend.aiCleanup, backend.aiStep, backend.aiNote) == (False, "off", AI_NOTE_DOWNLOAD)

    backend.setAiCleanup(True)
    assert (backend.aiCleanup, backend.aiStep) == (True, "consent")
    assert ai_files.asked == [] and model.started == 0  # nothing happens before the yes

    backend.acceptAiDownload()
    assert backend.aiStep == "working"
    assert backend.aiProgressLabel == "AI PASS · DOWNLOADING ONCE · 0% OF 1.07 GB"
    qtbot.waitUntil(lambda: backend.aiStep != "working")

    assert backend.aiStep == "done" and backend.errorMessage == ""
    assert ai_files.asked == [[asset.name for asset in AI_CLEANUP_ASSETS]]
    assert model.threads and threading.get_ident() not in model.threads  # off the GUI thread
    assert (model.started, model.stopped) == (1, 1)
    assert backend.aiNote == AI_NOTE  # downloaded now, so the note doesn't offer it again
    assert backend.aiChaptersDone == backend.aiChaptersTotal == 3
    assert backend.aiLeftOut == [
        {"text": AI_JUNK, "count": "3×", "lines": 3, "where": "IN 3 CHAPTERS", "back": False}
    ]
    assert backend.aiLeftOutLabel == "LEFT OUT BY THE AI PASS · 3 LINES"
    # Only the stray lines are gone: every other line is still spoken, unchanged.
    assert _speakable_texts(backend) == [text for text in before if text != AI_JUNK]


def test_the_book_is_voiced_without_what_the_ai_pass_left_out(
    qtbot: QtBot, make_backend: MakeBackend, ai_files: AiFiles, tmp_path: Path
) -> None:
    engines = Engines()
    backend = make_backend(engines, ai_server=AiModel())
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    _tidy_up(qtbot, backend)
    _convert(qtbot, backend)
    assert backend.screen == "done", backend.errorMessage
    assert engines.texts == _speakable_texts(backend)
    assert "Blank Page" not in " ".join(engines.texts)


def test_restore_puts_lines_back_and_leave_out_takes_them_out_again(
    qtbot: QtBot, make_backend: MakeBackend, ai_files: AiFiles, tmp_path: Path
) -> None:
    backend = make_backend(ai_server=AiModel())
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    rules_alone = _speakable_texts(backend)
    _tidy_up(qtbot, backend)
    tidied = _speakable_texts(backend)

    backend.restoreAiLine(0)
    assert backend.aiLeftOut[0]["back"] is True
    assert backend.aiLeftOutLabel == "LEFT OUT BY THE AI PASS · 3 LINES · 3 PUT BACK"
    qtbot.waitUntil(lambda: _speakable_texts(backend) == rules_alone)  # made on the worker

    backend.leaveOutAiLine(0)
    assert backend.aiLeftOut[0]["back"] is False
    assert backend.aiLeftOutLabel == "LEFT OUT BY THE AI PASS · 3 LINES"
    qtbot.waitUntil(lambda: _speakable_texts(backend) == tidied)

    backend.restoreAiLine(7)  # no such row
    backend.setAiListShown(False)
    assert backend.aiListShown is False and backend.aiLeftOut[0]["back"] is False


def test_unticking_uses_the_rules_alone_and_ticking_again_reuses_the_pass(
    qtbot: QtBot, make_backend: MakeBackend, ai_files: AiFiles, tmp_path: Path
) -> None:
    model = AiModel()
    backend = make_backend(ai_server=model)
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    rules_alone = _speakable_texts(backend)
    _tidy_up(qtbot, backend)
    tidied = _speakable_texts(backend)

    backend.setAiCleanup(False)
    assert (backend.aiCleanup, backend.aiStep) == (False, "off")
    assert _speakable_texts(backend) == rules_alone
    backend.setAiCleanup(True)
    assert backend.aiStep == "done" and model.started == 1  # not run again
    assert _speakable_texts(backend) == tidied


def test_not_now_and_going_on_without_a_yes_leave_the_ai_pass_off(
    qtbot: QtBot, make_backend: MakeBackend, ai_files: AiFiles, tmp_path: Path
) -> None:
    model = AiModel()
    backend = make_backend(ai_server=model)
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    backend.setAiCleanup(True)
    backend.setAiCleanup(False)  # Not now
    assert (backend.aiCleanup, backend.aiStep) == (False, "off")

    backend.setAiCleanup(True)
    backend.goTo("voice")  # Choose a voice without answering counts as Not now
    assert backend.screen == "voice"
    assert (backend.aiCleanup, backend.aiStep) == (False, "off")
    assert ai_files.asked == [] and model.started == 0


def test_with_its_files_here_the_ai_pass_starts_at_the_first_tick(
    qtbot: QtBot, make_backend: MakeBackend, ai_files: AiFiles, tmp_path: Path
) -> None:
    ai_files.installed = True
    backend = make_backend(ai_server=AiModel())
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    assert backend.aiNote == AI_NOTE  # no download to mention
    backend.setAiCleanup(True)
    assert backend.aiStep == "working"
    assert backend.aiProgressLabel == "AI PASS · CHAPTER 1 OF 3"
    qtbot.waitUntil(lambda: backend.aiStep != "working")
    assert backend.aiStep == "done" and ai_files.asked == []


def test_stop_unticks_the_switch_and_throws_the_pass_away(
    qtbot: QtBot, make_backend: MakeBackend, ai_files: AiFiles, tmp_path: Path
) -> None:
    model = AiModel(block=True)
    backend = make_backend(ai_server=model)
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    rules_alone = _speakable_texts(backend)
    backend.setAiCleanup(True)
    backend.acceptAiDownload()
    qtbot.waitUntil(model.asking.is_set)

    backend.goTo("voice")
    assert backend.screen == "chapters"  # Choose a voice waits for the pass

    backend.stopAiCleanup()
    assert (backend.aiCleanup, backend.aiStep) == (False, "off")
    model.release.set()
    qtbot.waitUntil(lambda: model.stopped == 1)
    qtbot.wait(100)  # the worker's (stopped) result arrives, and is dropped
    assert (backend.aiCleanup, backend.aiStep, backend.aiLeftOut) == (False, "off", [])
    assert backend.errorMessage == ""
    assert _speakable_texts(backend) == rules_alone
    backend.goTo("voice")
    assert backend.screen == "voice"


def _ai_card(monkeypatch: pytest.MonkeyPatch, found: llamacpp.VoiceCard | str) -> list[bool]:
    """The voice engine's card as the AI pass finds it (``found``: the card, or why it can't
    be told), and llama.cpp seeing it as Vulkan0. Returns a record of each listing."""
    listed: list[bool] = []

    def voice_card(root: Path, cancelled: object = None) -> llamacpp.VoiceCard | str:
        listed.append(True)
        return found

    def llama_device(
        vulkan: Path, card: llamacpp.VoiceCard, cancelled: object = None
    ) -> llamacpp.LlamaDevice:
        assert card.card is not None
        return llamacpp.LlamaDevice("Vulkan0", card.card.description, 24576, 23000)

    monkeypatch.setattr(llamacpp, "voice_card", voice_card)
    monkeypatch.setattr(llamacpp, "llama_device", llama_device)
    return listed


def _local(build: Asset, tmp_path: Path) -> Path:
    """Where a llama.cpp build is used from, in make_backend's data folder."""
    return downloads_module.local_path(build, tmp_path / "data")


def test_the_ai_pass_runs_on_the_graphics_card_the_window_uses(
    qtbot: QtBot,
    make_backend: MakeBackend,
    ai_files: AiFiles,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With "Use graphics card" on, the pass runs the whole model on the voice engine's card;
    switched off, on the CPU, without looking for the card."""
    ai_files.installed = True
    card = GpuDevice(0, "Vulkan0", "NVIDIA GeForce RTX 3090", "gpu", 23 * 2**30, 24 * 2**30)
    listed = _ai_card(monkeypatch, llamacpp.VoiceCard(card, (card,)))
    model = AiModel()
    backend = make_backend(gpu=True, ai_server=model)
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    _tidy_up(qtbot, backend)
    assert backend.aiStep == "done" and backend.errorMessage == ""
    assert [(config.device, config.gpu_layers) for config in model.configs] == [("Vulkan0", 99)]
    assert model.configs[0].executable.parent == _local(manifest.LLAMACPP_VULKAN, tmp_path)

    listed.clear()
    backend = make_backend(gpu=True, ai_server=model)
    backend.setUseGpu(False)
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    _tidy_up(qtbot, backend)
    assert backend.aiStep == "done" and backend.errorMessage == ""
    assert (model.configs[1].device, model.configs[1].gpu_layers) == (None, 0)
    assert model.configs[1].executable.parent == _local(manifest.LLAMACPP_CPU, tmp_path)
    assert listed == []  # the card is left alone


def test_the_window_says_why_the_ai_pass_ran_on_the_cpu_when_the_card_was_wanted(
    qtbot: QtBot,
    make_backend: MakeBackend,
    ai_files: AiFiles,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pass is done (on the CPU), and the banner says why the card wasn't used."""
    ai_files.installed = True
    _ai_card(monkeypatch, llamacpp.NO_VOICE_BUILD)
    model = AiModel()
    backend = make_backend(gpu=True, ai_server=model)
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    rules_alone = _speakable_texts(backend)
    _tidy_up(qtbot, backend)
    assert backend.aiStep == "done"
    assert [config.device for config in model.configs] == [None]
    assert backend.errorMessage == (
        "The voice engine's graphics card build isn't installed, so Tomecast runs the AI pass "
        "on the CPU."
    )
    assert _speakable_texts(backend) == [text for text in rules_alone if text != AI_JUNK]


def test_a_pass_that_cant_run_cleans_by_the_rules_alone_and_says_so(
    qtbot: QtBot, make_backend: MakeBackend, ai_files: AiFiles, tmp_path: Path
) -> None:
    failure = LlamaError("llama-server stopped while starting:\nerror: out of memory")
    backend = make_backend(ai_server=AiModel(fail_to_start=failure))
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    rules_alone = _speakable_texts(backend)
    _tidy_up(qtbot, backend)
    assert (backend.aiCleanup, backend.aiStep) == (False, "off")
    assert "rules alone" in backend.errorMessage and "\n" not in backend.errorMessage
    assert _speakable_texts(backend) == rules_alone
    backend.goTo("voice")
    assert backend.screen == "voice"  # the book is converted all the same


def test_a_new_book_starts_with_the_ai_pass_off(
    qtbot: QtBot, make_backend: MakeBackend, ai_files: AiFiles, tmp_path: Path
) -> None:
    backend = make_backend(ai_server=AiModel())
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    _tidy_up(qtbot, backend)
    assert backend.aiLeftOut
    backend.openBook(_url(_short_book(tmp_path)))
    qtbot.waitUntil(lambda: backend.bookTitle == "Short Book")
    assert (backend.aiCleanup, backend.aiStep) == (False, "off")
    assert (backend.aiLeftOut, backend.aiLeftOutLabel) == ([], "")


def test_closing_the_window_stops_the_ai_passs_server_at_once(
    qtbot: QtBot,
    make_backend: MakeBackend,
    ai_files: AiFiles,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = AiModel(block=True)
    stopped: list[bool] = []

    def stop_all_servers() -> None:  # as the real one: a request waiting on it ends at once
        stopped.append(True)
        model.release.set()

    monkeypatch.setattr(llama, "stop_all_servers", stop_all_servers)
    backend = make_backend(ai_server=model)
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    backend.setAiCleanup(True)
    backend.acceptAiDownload()
    qtbot.waitUntil(model.asking.is_set)

    started = time.monotonic()
    backend.shutdown()
    assert stopped == [True]
    assert backend.worker_thread.isFinished()
    assert model.stopped == 1
    assert time.monotonic() - started < 5


def test_closing_the_window_stops_an_ai_server_that_started_meanwhile(
    qtbot: QtBot,
    make_backend: MakeBackend,
    ai_files: AiFiles,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A server that started just after the window stopped them all (between the pass
    looking at its Stop and the server being known as running) is stopped when the worker
    hasn't ended in time, as a voice engine that started meanwhile is."""
    monkeypatch.setattr(backend_module, "SHUTDOWN_WAIT_MS", 200)
    model = AiModel(block=True)
    stopped: list[bool] = []

    def stop_all_servers() -> None:  # the first stop came before the server was known
        stopped.append(True)
        if len(stopped) > 1:
            model.release.set()

    monkeypatch.setattr(llama, "stop_all_servers", stop_all_servers)
    backend = make_backend(ai_server=model)
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    backend.setAiCleanup(True)
    backend.acceptAiDownload()
    qtbot.waitUntil(model.asking.is_set)

    backend.shutdown()
    assert stopped == [True, True]
    assert backend.worker_thread.wait(10_000)
    assert model.stopped == 1


class BrokenAiModel(AiModel):
    """A model whose connection breaks partway through its first reply, raising an error the
    runner doesn't turn into its own (the review's probe)."""

    def generate_json(
        self, messages: Sequence[Message], schema: Mapping[str, object], max_tokens: int,
        timeout: float,
    ) -> Reply:  # fmt: skip
        raise http.client.IncompleteRead(b"")


def test_a_model_that_breaks_unexpectedly_turns_the_ai_pass_off_and_says_so(
    qtbot: QtBot, make_backend: MakeBackend, ai_files: AiFiles, tmp_path: Path
) -> None:
    """The review's finding: an error the pass didn't expect left the window on "working",
    with Choose a voice greyed out and Convert refused, until the user found Stop."""
    model = BrokenAiModel()
    backend = make_backend(ai_server=model)
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    rules_alone = _speakable_texts(backend)
    _tidy_up(qtbot, backend)
    assert (backend.aiCleanup, backend.aiStep) == (False, "off")
    assert "IncompleteRead" in backend.errorMessage and "rules alone" in backend.errorMessage
    assert (model.started, model.stopped) == (1, 1)
    assert _speakable_texts(backend) == rules_alone
    backend.goTo("voice")
    assert backend.screen == "voice"


def test_an_error_the_worker_doesnt_expect_turns_the_ai_pass_off_and_says_so(
    qtbot: QtBot,
    make_backend: MakeBackend,
    ai_files: AiFiles,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even an error that gets past the pass (the worker reports it as failed) turns the
    switch off and lets the book go on with the rules alone."""

    def run_pass(*args: object, **kwargs: object) -> None:
        raise RuntimeError("a bug in the pass")

    monkeypatch.setattr(cleanup_pass, "run_pass", run_pass)
    backend = make_backend(ai_server=AiModel())
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    rules_alone = _speakable_texts(backend)
    _tidy_up(qtbot, backend)
    assert (backend.aiCleanup, backend.aiStep) == (False, "off")
    assert backend.errorMessage == (
        "Something went wrong: a bug in the pass. The AI pass is off, so the book is cleaned "
        "by the rules alone."
    )
    assert _speakable_texts(backend) == rules_alone
    backend.goTo("voice")
    assert backend.screen == "voice"


def test_choose_a_voice_and_convert_wait_for_lines_being_put_back(
    qtbot: QtBot,
    make_backend: MakeBackend,
    ai_files: AiFiles,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The review's finding: Convert didn't wait for a Restore that was still being made on
    the worker, so the audiobook left out lines the list said were put back."""
    engines = Engines()
    backend = make_backend(engines, ai_server=AiModel())
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    rules_alone = _speakable_texts(backend)
    _tidy_up(qtbot, backend)
    release = threading.Event()
    restore = JudgedBook.restore

    def slow_restore(self: JudgedBook, places: frozenset[tuple[int, int]]) -> JudgedBook:
        release.wait(10)  # a big book on a slow computer
        return restore(self, places)

    monkeypatch.setattr(JudgedBook, "restore", slow_restore)
    backend.restoreAiLine(0)
    assert backend.aiLeftOutLabel == "LEFT OUT BY THE AI PASS · 3 LINES · 3 PUT BACK"
    backend.goTo("voice")
    assert backend.screen == "chapters"  # waits for the book to be made again
    backend.startConversion()
    assert backend.screen == "chapters"  # and so does Convert

    release.set()
    qtbot.waitUntil(lambda: backend.screen == "voice")  # then it goes on by itself
    assert _speakable_texts(backend) == rules_alone
    backend.startConversion()
    assert backend.screen == "converting"
    qtbot.waitUntil(lambda: backend.screen != "converting", timeout=CONVERSION_TIMEOUT)
    assert backend.screen == "done", backend.errorMessage
    assert engines.texts == rules_alone
    assert " ".join(engines.texts).count(AI_JUNK) == 3  # every line put back is spoken


def test_a_restore_that_fails_leaves_the_book_and_the_list_as_they_were(
    qtbot: QtBot,
    make_backend: MakeBackend,
    ai_files: AiFiles,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = make_backend(ai_server=AiModel())
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    _tidy_up(qtbot, backend)
    tidied = _speakable_texts(backend)

    def broken_restore(self: JudgedBook, places: frozenset[tuple[int, int]]) -> JudgedBook:
        raise EditCheckError("kept line 3 changed")

    monkeypatch.setattr(JudgedBook, "restore", broken_restore)
    backend.restoreAiLine(0)
    backend.goTo("voice")  # waits, and doesn't go on once it fails
    qtbot.waitUntil(lambda: backend.errorMessage != "")
    assert backend.errorMessage == (
        "Something went wrong: kept line 3 changed. The lines left out are as they were."
    )
    assert backend.aiLeftOut[0]["back"] is False
    assert backend.aiLeftOutLabel == "LEFT OUT BY THE AI PASS · 3 LINES"
    assert backend.screen == "chapters"
    assert _speakable_texts(backend) == tidied
    backend.goTo("voice")
    assert backend.screen == "voice"


def test_back_to_the_drop_screen_stops_the_ai_pass(
    qtbot: QtBot,
    make_backend: MakeBackend,
    ai_files: AiFiles,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Back closes the book (as "Convert another" does): a pass that's running stops, with
    its server, and the switch goes off."""
    model = AiModel(block=True)
    stopped: list[bool] = []

    def stop_all_servers() -> None:  # as the real one: a request waiting on it ends at once
        stopped.append(True)
        model.release.set()

    monkeypatch.setattr(llama, "stop_all_servers", stop_all_servers)
    backend = make_backend(ai_server=model)
    _open(qtbot, backend, _book_with_stray_lines(tmp_path))
    backend.setAiCleanup(True)
    backend.acceptAiDownload()
    qtbot.waitUntil(model.asking.is_set)

    backend.goTo("drop")
    assert backend.screen == "drop"
    assert (backend.aiCleanup, backend.aiStep, backend.aiProgressLabel) == (False, "off", "")
    assert stopped == [True]
    qtbot.waitUntil(lambda: model.stopped == 1)
    qtbot.wait(100)  # the worker's (stopped) result arrives, and is dropped
    assert (backend.aiCleanup, backend.aiStep, backend.errorMessage) == (False, "off", "")


# --- A scan (design 2A: the drop screen asks, then reads the pages) -------------------------

SCANNED = [
    "One dollar and eighty-seven cents. That was all. And sixty cents of it was in pennies.",
    "Three times Della counted it. And the next day would be Christmas.",
    "There was clearly nothing to do but flop down on the shabby little couch and howl.",
]


def _scan_pdf(folder: Path) -> Path:
    page = PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page
    return build_pdf(folder / "magi.pdf", [page, page, page], title="The Gift of the Magi")


def _eight_threads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A 16-thread machine with memory to spare, plugged in: the CPU reads with 8 threads, so
    the time estimates are the same on every machine the tests run on."""
    monkeypatch.setattr(machine, "cpu_count", lambda: 16)
    pin_machine(monkeypatch, tmp_path / "machine")


def _chapter_words(backend: Backend) -> list[str]:
    book = backend._book
    assert book is not None
    return " ".join(p for chapter in book.chapters for p in chapter.paragraphs).split()


def _asked(qtbot: QtBot, backend: Backend, path: Path) -> None:
    backend.openBook(_url(path))
    qtbot.waitUntil(lambda: backend.scanState == "question" or bool(backend.errorMessage))
    assert backend.errorMessage == ""


def _stops_on_cancel(backend: Backend, started: threading.Event) -> Callable[[int], None]:
    """A read of page 2 that waits, as a real one takes a while, until Cancel (or closing the
    window) stops the server, which fails it."""

    def before(call: int) -> None:
        if call != 1:
            return
        control = backend._scan_control
        started.set()
        deadline = time.monotonic() + 10
        while control is not None and not control.cancelled and time.monotonic() < deadline:
            time.sleep(0.01)
        raise LlamaServerError("page 2: llama-server was stopped")

    return before


def test_a_scan_is_asked_about_on_the_drop_screen_before_anything_downloads(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _eight_threads(monkeypatch, tmp_path)
    backend = make_backend()
    _asked(qtbot, backend, _scan_pdf(tmp_path))

    assert (backend.screen, backend.loading, backend.bookLoaded) == ("drop", False, False)
    assert backend.scanTitle == "THIS PDF IS A SCAN"
    assert backend.scanFacts == "MAGI.PDF · 3 PAGES · ABOUT 1 MIN HERE"
    size = sum(asset.size for asset in (*manifest.OCR_ASSETS, manifest.LLAMACPP_CPU))
    assert backend.scanModelLine == f"MINICPM-OCR · {size / 1e9:.1f} GB DOWNLOAD ONCE · APACHE 2.0"
    assert not (tmp_path / "data" / "models").exists()  # nothing downloads before the answer

    backend.dismissScan()  # Choose another book
    assert (backend.scanState, backend.scanTitle) == ("", "")


def test_a_scan_opened_over_a_book_replaces_it(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """A scan dropped on an open book's chapters closes that book, as opening any book does:
    the question shows with no book behind it, and Choose another book leaves none."""
    backend = make_backend()
    _open(qtbot, backend, _short_book(tmp_path))
    assert (backend.bookLoaded, backend.bookTitle) == (True, "Short Book")

    _asked(qtbot, backend, _scan_pdf(tmp_path))
    assert (backend.screen, backend.bookLoaded, backend.bookTitle) == ("drop", False, "")
    assert backend._book is None and backend._chapters.rowCount() == 0

    backend.dismissScan()  # Choose another book
    assert (backend.screen, backend.bookLoaded, backend.scanState) == ("drop", False, "")


def test_read_the_pages_shows_the_grid_then_the_chapters_with_every_word(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_real_ocr(monkeypatch, FakeReader(SCANNED))
    backend = make_backend()
    _asked(qtbot, backend, _scan_pdf(tmp_path))
    assert backend.scanModelLine == "MINICPM-OCR · APACHE 2.0"  # installed: nothing to download
    seen: list[tuple[str, int, int]] = []
    backend.scanTitleChanged.connect(
        lambda: seen.append((backend.scanTitle, backend.scanDone, backend.scanCurrent))
    )

    backend.readScannedPages()
    assert backend.scanState == "reading" and backend.scanPages == 3
    assert backend.scanFile == "MAGI.PDF"
    qtbot.waitUntil(lambda: backend.screen == "chapters", timeout=10_000)

    assert [title for title, _, _ in seen] == [
        "READING PAGE 1 OF 3",
        "READING PAGE 2 OF 3",
        "READING PAGE 3 OF 3",
        "",  # done: the drop screen is back to normal for next time
    ]
    assert seen[1][1:] == (1, 1)  # one page read, the second being read
    assert backend.scanState == "" and backend.errorMessage == ""
    assert backend.bookTitle == "The Gift of the Magi"
    assert _chapter_words(backend) == " ".join(SCANNED).split()


def test_cancel_keeps_the_pages_read_and_reading_again_carries_on(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _eight_threads(monkeypatch, tmp_path)
    backend = make_backend()
    started = threading.Event()
    first = FakeReader(SCANNED, before=_stops_on_cancel(backend, started))
    no_real_ocr(monkeypatch, first)
    path = _scan_pdf(tmp_path)
    _asked(qtbot, backend, path)
    backend.readScannedPages()
    qtbot.waitUntil(started.is_set, timeout=10_000)
    qtbot.waitUntil(lambda: backend.scanDone == 1)

    backend.cancelScan()

    # Straight back to the question, with the time for the two pages left.
    assert backend.scanState == "question"
    assert backend.scanTitle == "THIS PDF IS A SCAN"
    assert backend.scanFacts == "MAGI.PDF · 3 PAGES · ABOUT 1 MIN HERE"
    qtbot.waitUntil(lambda: ocr.cached_pages(tmp_path / "data", path, [0, 1, 2]) == 1)
    assert backend.screen == "drop" and backend.errorMessage == ""

    rest = FakeReader(SCANNED[1:])
    no_real_ocr(monkeypatch, rest)
    backend.readScannedPages()
    assert backend.scanTitle == "READING PAGE 2 OF 3"
    qtbot.waitUntil(lambda: backend.screen == "chapters", timeout=10_000)
    assert rest.calls == 2  # page 1 came from the cache
    assert _chapter_words(backend) == " ".join(SCANNED).split()


def test_pages_read_only_in_part_are_named_on_chapters_and_on_done(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_real_ocr(monkeypatch, PageReader([SCANNED[0], LOOP, SCANNED[2]]))
    backend = make_backend(Engines())
    _asked(qtbot, backend, _scan_pdf(tmp_path))
    statuses: list[str] = []
    backend.scanStatusChanged.connect(lambda: statuses.append(backend.scanStatus))
    backend.readScannedPages()
    qtbot.waitUntil(lambda: backend.screen == "chapters", timeout=10_000)

    assert any(status.endswith("· 1 PAGE COULDN’T BE READ") for status in statuses)
    assert backend.errorMessage == (
        "Tomecast couldn't read all of the text cleanly on 1 of the 3 pages (page 2), so some of "
        "it may be missing or garbled. Every other page is here."
    )
    words = _chapter_words(backend)
    assert "pennies." in words and "howl." in words  # every other page, in full

    backend.dismissError()
    _convert(qtbot, backend)
    assert backend.screen == "done"
    assert "Scanned page 2 couldn't be read cleanly." in backend.warnings


def test_a_failed_read_says_why_and_asks_again(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(call: int) -> None:
        raise LlamaServerError("page 1: llama-server isn't running")

    no_real_ocr(monkeypatch, FakeReader(SCANNED, before=fail))
    backend = make_backend()
    _asked(qtbot, backend, _scan_pdf(tmp_path))
    backend.readScannedPages()
    qtbot.waitUntil(lambda: bool(backend.errorMessage), timeout=10_000)

    assert backend.errorMessage == (
        "Page 1: llama-server isn't running. The pages read so far are saved."
    )
    assert backend.scanState == "question" and backend.screen == "drop"


def test_an_ocr_download_that_cant_connect_says_to_read_the_pages_again(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_real_ocr(monkeypatch, FakeReader(SCANNED))

    def refused(*args: object, **kwargs: object) -> None:
        try:
            raise urllib.error.URLError(ConnectionRefusedError(errno.ECONNREFUSED, "refused"))
        except urllib.error.URLError as error:
            raise DownloadError(
                f"couldn't download https://downloads.invalid/ocr.gguf: {error}",
                asset_name="MiniCPM-OCR 1.0 text reader (8-bit)",
            ) from error

    monkeypatch.setattr(ocr, "prepare_downloads", refused)
    backend = make_backend()
    _asked(qtbot, backend, _scan_pdf(tmp_path))
    backend.readScannedPages()
    qtbot.waitUntil(lambda: bool(backend.errorMessage), timeout=10_000)

    _assert_plain(backend.errorMessage)
    assert backend.errorMessage == (
        "Tomecast couldn't download the MiniCPM-OCR 1.0 text reader (8-bit). Check the internet "
        "connection, then press Read the pages again."
    )
    assert backend.scanState == "question" and backend.screen == "drop"


def test_a_full_disk_while_reading_the_pages_is_one_plain_sentence(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(call: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    no_real_ocr(monkeypatch, FakeReader(SCANNED, before=full))
    backend = make_backend()
    _asked(qtbot, backend, _scan_pdf(tmp_path))
    backend.readScannedPages()
    qtbot.waitUntil(lambda: bool(backend.errorMessage), timeout=10_000)

    assert backend.errorMessage == (
        f"There isn't enough free space for Tomecast's data folder ({tmp_path / 'data'}). "
        "Free some space, then press Read the pages again."
    )
    assert backend.scanState == "question" and backend.screen == "drop"


def test_a_scan_read_before_opens_straight_to_its_chapters(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_real_ocr(monkeypatch, FakeReader(SCANNED))
    path = _scan_pdf(tmp_path)
    backend = make_backend()
    _asked(qtbot, backend, path)
    backend.readScannedPages()
    qtbot.waitUntil(lambda: backend.screen == "chapters", timeout=10_000)
    backend.convertAnother()

    reader = FakeReader([])
    no_real_ocr(monkeypatch, reader)
    backend.openBook(_url(path))
    qtbot.waitUntil(lambda: backend.screen == "chapters", timeout=10_000)
    assert reader.calls == 0 and backend.scanState == ""
    assert _chapter_words(backend) == " ".join(SCANNED).split()


def test_the_read_job_carries_the_switches_and_where_ocr_would_read(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A book is read with the window's cleanup switches (#112) and, for a scan's time
    estimate, the card and the CPU threads OCR would use (#14): one ReadJob carries both."""
    _eight_threads(monkeypatch, tmp_path)
    backend = make_backend()
    backend._gpuAvailable = backend._useGpu = True
    backend.setFootnotesAtEnd(True)
    jobs: list[object] = []
    backend._jobRequested.connect(jobs.append)

    backend.openBook(_url(_scan_pdf(tmp_path)))

    reads = [job for job in jobs if isinstance(job, worker_module.ReadJob)]
    assert len(reads) == 1
    assert reads[0].options == backend._cleanup_options()
    assert reads[0].options.footnotes == "end"
    assert (reads[0].use_gpu, reads[0].threads) == (True, backend._cpu_threads)
    qtbot.waitUntil(lambda: backend.scanState == "question" or bool(backend.errorMessage))


def test_a_scan_read_with_ocr_is_cleaned_on_the_worker_with_the_window_s_switches(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pages OCR read come back cleaned, as a book read as usual does (#112), with the
    switches the window had when Read the pages was pressed. The window doesn't clean the
    book again on its own thread, and every word read is in the chapters."""
    no_real_ocr(monkeypatch, FakeReader(SCANNED))
    on_worker: list[CleanupOptions | None] = []
    on_window: list[CleanupOptions | None] = []

    def recorded(into: list[CleanupOptions | None]) -> Callable[..., CleanupResult]:
        def counting_clean(book: Book, options: CleanupOptions | None = None) -> CleanupResult:
            into.append(options)
            return clean(book, options)

        return counting_clean

    monkeypatch.setattr(worker_module, "clean", recorded(on_worker))
    monkeypatch.setattr(backend_module, "clean", recorded(on_window))
    backend = make_backend()
    _asked(qtbot, backend, _scan_pdf(tmp_path))
    backend.setFootnotesAtEnd(True)
    jobs: list[object] = []
    backend._jobRequested.connect(jobs.append)

    backend.readScannedPages()
    qtbot.waitUntil(lambda: backend.screen == "chapters", timeout=10_000)

    (job,) = [job for job in jobs if isinstance(job, worker_module.OcrJob)]
    assert job.options == backend._cleanup_options() and job.options.footnotes == "end"
    assert on_worker == [job.options]
    assert on_window == []
    assert _chapter_words(backend) == " ".join(SCANNED).split()
    backend.setSkipPageNumbers(False)  # a switch changed later still cleans it again
    assert len(on_window) == 1
    assert _chapter_words(backend) == " ".join(SCANNED).split()


def test_a_text_pdf_s_picture_pages_are_named_over_the_chapters_and_on_done(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path
) -> None:
    """A text PDF with a few pages that are only pictures opens as text, and the pages left
    out are named in the banner over the chapters, and in Done's notes (pdf-PDF-24: never
    left out silently)."""
    picture = PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page
    pages = [PageBuilder().paragraph([text]).page for text in SCANNED]
    pages[1:1] = [picture]
    path = build_pdf(tmp_path / "plates.pdf", [*pages, picture], title="Plates")
    backend = make_backend()

    _open_and_wait(qtbot, backend, path)

    note = "Pages 2 and 5 are pictures with no text, so they weren't read. They may need OCR."
    assert backend.errorMessage == note
    assert backend.scanState == ""  # not asked about: it isn't a scan
    assert _chapter_words(backend) == " ".join(SCANNED).split()
    _convert(qtbot, backend)
    assert backend.screen == "done", backend.errorMessage
    assert note in backend.warnings


def test_drops_are_ignored_while_the_pages_are_read(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = make_backend()
    started = threading.Event()
    no_real_ocr(monkeypatch, FakeReader(SCANNED, before=_stops_on_cancel(backend, started)))
    _asked(qtbot, backend, _scan_pdf(tmp_path))
    backend.readScannedPages()
    qtbot.waitUntil(started.is_set, timeout=10_000)

    backend.openBook(_url(_short_book(tmp_path)))
    assert backend.loading is False and backend.scanState == "reading"
    backend.cancelScan()


def test_closing_the_window_stops_reading_the_pages(
    qtbot: QtBot, make_backend: MakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = make_backend()
    started = threading.Event()
    no_real_ocr(monkeypatch, FakeReader(SCANNED, before=_stops_on_cancel(backend, started)))
    _asked(qtbot, backend, _scan_pdf(tmp_path))
    backend.readScannedPages()
    qtbot.waitUntil(started.is_set, timeout=10_000)
    control = backend._scan_control
    assert control is not None

    began = time.monotonic()
    backend.shutdown()

    assert control.cancelled
    assert backend.worker_thread.isFinished()
    assert time.monotonic() - began < 5
