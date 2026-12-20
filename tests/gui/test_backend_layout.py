"""The window's "Read complex layouts with AI" switch (issue #12, design 3A), driven through the
Backend with a fake layout model: no real model, and the model's "download" is a file:// URL.
"""

from __future__ import annotations

import dataclasses
import errno
import hashlib
import re
import threading
import urllib.error
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fake_ocr import LOOP, FakeReader, no_real_ocr
from pdf_factory import PAGE_HEIGHT, PAGE_WIDTH, PageBuilder, build_pdf, build_sample_book
from PySide6.QtCore import QSettings
from pytestqt.qtbot import QtBot
from test_backend import (
    SCANNED,
    Engines,
    _asked,
    _chapter_words,
    _open,
    _rows,
    _short_book,
    _speakable_texts,
    _url,
)

from tomecast import layout_pass, manifest
from tomecast.book import Book
from tomecast.downloads import Asset, is_installed
from tomecast.gui import backend as backend_module
from tomecast.gui.backend import (
    LAYOUT_EXTRA_MISSING,
    Backend,
    layout_done_note,
    layout_progress_note,
)
from tomecast.gui.worker import LayoutUpdate
from tomecast.readers.heron import LayoutUnavailable
from tomecast.readers.pdf_layout import HeronLayout, Label, Region
from tomecast.readers.scanned import MOST_READS
from tomecast.speed import Speeds

PASS_TIMEOUT = 10_000  # ms
OFFER = "COMPLEX LAYOUTS · AN AI MODEL READS COLUMNS, BOXES AND FOOTNOTES · HERON · APACHE 2.0"


class WholePage:
    """A header band, a footer band and one text box over the rest of every page."""

    def __init__(self) -> None:
        self.pages = 0
        self.threads: set[str] = set()

    def detect(self, page: Any, width: float, height: float) -> list[Region]:
        self.pages += 1
        self.threads.add(threading.current_thread().name)
        return [
            Region(Label.PAGE_HEADER, 0.95, 0, height - 40, width, height - 20),
            Region(Label.PAGE_FOOTER, 0.95, 0, 20, width, 45),
            Region(Label.TEXT, 0.9, 0, 46, width, height - 41),
        ]


class Held(WholePage):
    """Holds on the second page until released."""

    def __init__(self) -> None:
        super().__init__()
        self.holding = threading.Event()
        self.release = threading.Event()

    def detect(self, page: Any, width: float, height: float) -> list[Region]:
        if self.pages == 1:
            self.holding.set()
            self.release.wait(PASS_TIMEOUT / 1000)
        return super().detect(page, width, height)


class Broken:
    def detect(self, page: Any, width: float, height: float) -> list[Region]:
        raise RuntimeError("the model crashed")


class Pass:
    """Stands in for Docling Heron: records each time the pass is made."""

    def __init__(self) -> None:
        self.detector: Any = WholePage()
        self.made: list[int] = []  # threads asked for

    def __call__(self, root: Path | None = None, *, threads: int = 4) -> HeronLayout:
        self.made.append(threads)
        return HeronLayout(self.detector)


@pytest.fixture
def fake_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Pass:
    source = tmp_path / "source" / "heron.onnx"
    source.parent.mkdir()
    source.write_bytes(b"a stand-in for the layout model")
    model = Asset(
        "Docling Heron page layout model (43M, FP32 ONNX)", source.as_uri(),
        hashlib.sha256(source.read_bytes()).hexdigest(), source.stat().st_size,
        "models/docling-layout-heron.onnx", opt_in=True,
    )  # fmt: skip
    monkeypatch.setattr(layout_pass, "MODEL", model)
    # The fake pass needs no ONNX Runtime, which CI's Python 3.15 job doesn't have.
    monkeypatch.setattr(layout_pass, "ADDON", dataclasses.replace(layout_pass.ADDON, modules=()))
    fake = Pass()
    monkeypatch.setattr(layout_pass, "heron_layout", fake)
    return fake


@pytest.fixture
def backend(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Backend]:
    """The window's Backend as test_backend builds it: a fake voice, nothing to download for
    it, a temp data folder and settings file."""
    monkeypatch.setattr(backend_module, "system_reduce_motion", lambda: False)
    made = Backend(
        engine_factory=Engines(),
        gpu_check=lambda: False,
        device_scanner=lambda root, cancelled: [],
        speed_probe=lambda root, card, cancelled, devices: Speeds(),
        assets=(),
        data_root=tmp_path / "data",
        settings=QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat),
        system_check=lambda: None,
    )
    yield made
    made.shutdown()


def _magi(tmp_path: Path) -> Path:
    return build_sample_book(tmp_path / "magi.pdf")


def _read_with_ai(qtbot: QtBot, backend: Backend) -> None:
    backend.setAiLayout(True)
    assert backend.aiLayout is True
    qtbot.waitUntil(lambda: not backend.aiLayoutBusy, timeout=PASS_TIMEOUT)
    assert backend.errorMessage == ""


def _spoken_words(backend: Backend) -> Counter[str]:
    return Counter(" ".join(_speakable_texts(backend)).split())


def test_the_switch_is_offered_for_pdfs_with_the_model_size_and_licence(
    qtbot: QtBot,
    backend: Backend,
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(layout_pass, "MODEL", manifest.HERON_LAYOUT)  # its real size
    _open(qtbot, backend, _short_book(tmp_path))

    assert backend.bookHasPages is False
    assert backend.aiLayoutNote == ""
    backend.setAiLayout(True)  # not for an EPUB
    assert backend.aiLayout is False
    assert backend.aiLayoutBusy is False

    backend.goTo("drop")
    _open(qtbot, backend, _magi(tmp_path))
    assert backend.bookHasPages is True
    assert backend.aiLayout is False
    assert backend.aiLayoutNote == (
        "COMPLEX LAYOUTS · AN AI MODEL READS COLUMNS, BOXES AND FOOTNOTES · HERON · "
        "171 MB DOWNLOAD ONCE · APACHE 2.0"
    )
    assert fake_pass.made == []  # nothing runs, and nothing downloads, until it's ticked


def test_ticking_it_reads_the_pdf_again_off_the_gui_thread(
    qtbot: QtBot, backend: Backend, tmp_path: Path, fake_pass: Pass
) -> None:
    _open(qtbot, backend, _magi(tmp_path))
    notes: list[str] = []
    backend.aiLayoutNoteChanged.connect(lambda: notes.append(backend.aiLayoutNote))

    _read_with_ai(qtbot, backend)

    assert fake_pass.detector.pages == 7
    assert threading.main_thread().name not in fake_pass.detector.threads
    assert len(fake_pass.made) == 1 and 1 <= fake_pass.made[0] <= 4
    assert is_installed(layout_pass.MODEL, tmp_path / "data")  # downloaded once, first
    assert notes[0] == "READING THE LAYOUT"
    assert any(re.fullmatch(r"DOWNLOADING THE LAYOUT MODEL ONCE · \d+% OF <1 MB", note)
               for note in notes)  # fmt: skip
    assert "READING THE LAYOUT · PAGE 1 OF 7" in notes
    assert "READING THE LAYOUT · PAGE 7 OF 7 · UNDER 1 MIN LEFT" in notes
    assert backend.aiLayout is True
    assert backend.aiLayoutPages == 7
    assert backend.aiLayoutPagesDone == 7
    assert re.fullmatch(
        r"LAYOUT READ BY AI · 7 PAGES · FOUND \d+ HEADERS AND FOOTERS", backend.aiLayoutNote
    )


def test_the_rows_are_rebuilt_from_the_new_reading_keeping_their_ticks(
    qtbot: QtBot, backend: Backend, tmp_path: Path, fake_pass: Pass
) -> None:
    _open(qtbot, backend, _magi(tmp_path))
    backend.setChapterSelected(3, False)  # the reader's own choice
    by_the_rules = _spoken_words(backend)
    titles = [row["title"] for row in _rows(backend.chapters)]

    _read_with_ai(qtbot, backend)

    assert [row["title"] for row in _rows(backend.chapters)] == titles
    assert backend.chapters.selected_rows() == [2, 4]
    assert backend.selectionSummary["sections"] == "2 OF 5 SECTIONS"
    # Nothing the rules would voice is lost (this fake reads the footnote as text, so it
    # voices more).
    with_ai = _spoken_words(backend)
    assert not by_the_rules - with_ai
    assert with_ai != by_the_rules


def test_unticking_goes_back_to_the_rules_and_ticking_again_reuses_the_pass(
    qtbot: QtBot, backend: Backend, tmp_path: Path, fake_pass: Pass
) -> None:
    _open(qtbot, backend, _magi(tmp_path))
    by_the_rules = _speakable_texts(backend)
    _read_with_ai(qtbot, backend)
    with_ai = _speakable_texts(backend)
    done = backend.aiLayoutNote

    backend.setAiLayout(False)

    assert backend.aiLayout is False
    assert _speakable_texts(backend) == by_the_rules
    assert backend.aiLayoutNote == OFFER  # the model is downloaded now: no size

    backend.setAiLayout(True)

    assert backend.aiLayout is True
    assert backend.aiLayoutBusy is False  # read already: switched at once
    assert _speakable_texts(backend) == with_ai
    assert backend.aiLayoutNote == done
    assert fake_pass.detector.pages == 7
    assert len(fake_pass.made) == 1


def test_stop_ends_the_pass_before_its_next_page_and_keeps_the_rules_reading(
    qtbot: QtBot, backend: Backend, tmp_path: Path, fake_pass: Pass
) -> None:
    held = Held()
    fake_pass.detector = held
    _open(qtbot, backend, _magi(tmp_path))
    by_the_rules = _speakable_texts(backend)
    finished: list[object] = []
    backend._worker.layoutRead.connect(finished.append)

    backend.setAiLayout(True)
    assert backend.aiLayoutBusy is True
    qtbot.waitUntil(lambda: backend.aiLayoutPagesDone == 1, timeout=PASS_TIMEOUT)
    assert held.holding.wait(PASS_TIMEOUT / 1000)

    backend.stopAiLayout()

    assert backend.aiLayout is False
    assert backend.aiLayoutBusy is False
    assert backend.aiLayoutNote == OFFER
    held.release.set()
    # The worker runs one job at a time: once the next book is read, the pass has ended.
    backend.goTo("drop")
    _open(qtbot, backend, _magi(tmp_path))
    assert held.pages == 2  # the page it was on, and no more
    assert finished == []
    assert _speakable_texts(backend) == by_the_rules
    assert backend.aiLayout is False


def test_choose_a_voice_waits_for_the_pass(
    qtbot: QtBot, backend: Backend, tmp_path: Path, fake_pass: Pass
) -> None:
    held = Held()
    fake_pass.detector = held
    _open(qtbot, backend, _magi(tmp_path))
    backend.setAiLayout(True)
    assert held.holding.wait(PASS_TIMEOUT / 1000)

    backend.goTo("voice")
    assert backend.screen == "chapters"

    held.release.set()
    qtbot.waitUntil(lambda: not backend.aiLayoutBusy, timeout=PASS_TIMEOUT)
    backend.goTo("voice")
    assert backend.screen == "voice"


@pytest.mark.parametrize("back_first", [True, False])
def test_opening_another_book_stops_the_pass(
    qtbot: QtBot, backend: Backend, tmp_path: Path, fake_pass: Pass, back_first: bool
) -> None:
    held = Held()
    fake_pass.detector = held
    _open(qtbot, backend, _magi(tmp_path))
    backend.setAiLayout(True)
    assert held.holding.wait(PASS_TIMEOUT / 1000)

    if back_first:  # Back to the drop screen closes the book, and stops the pass with it
        backend.goTo("drop")
        assert backend.aiLayoutBusy is False
        assert backend.aiLayout is False
    backend.openBook(_url(_short_book(tmp_path)))

    assert backend.aiLayoutBusy is False
    held.release.set()
    qtbot.waitUntil(lambda: backend.bookTitle == "Short Book", timeout=PASS_TIMEOUT)
    assert backend.screen == "chapters"
    assert backend.aiLayout is False
    assert backend.aiLayoutNote == ""
    assert held.pages == 2


def test_pages_the_model_fails_on_are_read_the_usual_way_and_nothing_is_lost(
    qtbot: QtBot, backend: Backend, tmp_path: Path, fake_pass: Pass
) -> None:
    fake_pass.detector = Broken()
    _open(qtbot, backend, _magi(tmp_path))
    by_the_rules = _speakable_texts(backend)

    _read_with_ai(qtbot, backend)

    assert backend.aiLayout is True
    assert backend.aiLayoutNote == "LAYOUT READ BY AI · 7 PAGES · 7 PAGES READ THE USUAL WAY"
    assert _speakable_texts(backend) == by_the_rules


def test_without_the_layout_extra_the_banner_says_how_to_add_it(
    qtbot: QtBot,
    backend: Backend,
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_extra = dataclasses.replace(layout_pass.ADDON, modules=("tomecast_no_such_module",))
    monkeypatch.setattr(layout_pass, "ADDON", no_extra)
    _open(qtbot, backend, _magi(tmp_path))

    backend.setAiLayout(True)

    assert backend.errorMessage == LAYOUT_EXTRA_MISSING.format(command=no_extra.install_extra)
    assert " 'tomecast[layout]>=" in backend.errorMessage
    assert backend.aiLayout is False
    assert backend.aiLayoutBusy is False
    assert fake_pass.made == []
    assert not is_installed(layout_pass.MODEL, tmp_path / "data")


def test_a_download_that_fails_turns_the_switch_off_and_says_why(
    qtbot: QtBot,
    backend: Backend,
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrong = dataclasses.replace(layout_pass.MODEL, sha256="0" * 64)
    monkeypatch.setattr(layout_pass, "MODEL", wrong)
    _open(qtbot, backend, _magi(tmp_path))
    by_the_rules = _speakable_texts(backend)

    backend.setAiLayout(True)
    qtbot.waitUntil(lambda: bool(backend.errorMessage), timeout=PASS_TIMEOUT)

    assert "Docling Heron page layout model" in backend.errorMessage
    assert backend.aiLayout is False
    assert backend.aiLayoutBusy is False
    assert backend.aiLayoutNote.startswith("COMPLEX LAYOUTS")
    assert fake_pass.made == []
    assert _speakable_texts(backend) == by_the_rules


def test_a_download_that_cant_connect_says_to_turn_the_switch_on_again(
    qtbot: QtBot, backend: Backend, tmp_path: Path, fake_pass: Pass, monkeypatch: pytest.MonkeyPatch
) -> None:
    offline = dataclasses.replace(layout_pass.MODEL, url="https://downloads.invalid/heron.onnx")
    monkeypatch.setattr(layout_pass, "MODEL", offline)

    def refused(*args: object, **kwargs: object) -> object:
        raise urllib.error.URLError(ConnectionRefusedError(errno.ECONNREFUSED, "refused"))

    monkeypatch.setattr("tomecast.downloads.urllib.request.urlopen", refused)  # no network
    _open(qtbot, backend, _magi(tmp_path))

    backend.setAiLayout(True)
    qtbot.waitUntil(lambda: bool(backend.errorMessage), timeout=PASS_TIMEOUT)

    assert backend.errorMessage == (
        "Tomecast couldn't download the Docling Heron page layout model (43M, FP32 ONNX). "
        "Check the internet connection, then turn on Read complex layouts with AI again."
    )
    assert backend.aiLayout is False
    assert fake_pass.made == []


def test_a_model_that_cant_be_loaded_turns_the_switch_off_and_says_why(
    qtbot: QtBot, backend: Backend, tmp_path: Path, fake_pass: Pass, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unloadable(root: Path | None = None, *, threads: int = 4) -> HeronLayout:
        raise LayoutUnavailable("The layout model docling-layout-heron.onnx can't be loaded: bad")

    monkeypatch.setattr(layout_pass, "heron_layout", unloadable)
    _open(qtbot, backend, _magi(tmp_path))
    by_the_rules = _speakable_texts(backend)

    backend.setAiLayout(True)
    qtbot.waitUntil(lambda: bool(backend.errorMessage), timeout=PASS_TIMEOUT)

    assert "docling-layout-heron.onnx can't be loaded: bad" in backend.errorMessage
    assert backend.aiLayout is False
    assert backend.aiLayoutBusy is False
    assert backend.aiLayoutNote.startswith("COMPLEX LAYOUTS")
    assert _speakable_texts(backend) == by_the_rules


def test_the_note_leaves_the_download_while_the_model_loads(
    qtbot: QtBot, backend: Backend, tmp_path: Path, fake_pass: Pass, monkeypatch: pytest.MonkeyPatch
) -> None:
    loading, loaded = threading.Event(), threading.Event()

    def slow_to_load(root: Path | None = None, *, threads: int = 4) -> HeronLayout:
        loading.set()
        loaded.wait(PASS_TIMEOUT / 1000)
        return fake_pass(root, threads=threads)

    monkeypatch.setattr(layout_pass, "heron_layout", slow_to_load)
    _open(qtbot, backend, _magi(tmp_path))

    backend.setAiLayout(True)
    qtbot.waitUntil(loading.is_set, timeout=PASS_TIMEOUT)
    try:  # downloaded, and the model is loading: not "DOWNLOADING … 100%" any more
        qtbot.waitUntil(
            lambda: backend.aiLayoutNote == "READING THE LAYOUT · PAGE 1 OF 7",
            timeout=PASS_TIMEOUT,
        )
    finally:
        loaded.set()
    qtbot.waitUntil(lambda: not backend.aiLayoutBusy, timeout=PASS_TIMEOUT)
    assert backend.aiLayoutNote.startswith("LAYOUT READ BY AI · 7 PAGES")


@pytest.mark.parametrize("leave", ["convert another", "back"])
def test_convert_another_forgets_the_pass(
    qtbot: QtBot, backend: Backend, tmp_path: Path, fake_pass: Pass, leave: str
) -> None:
    _open(qtbot, backend, _magi(tmp_path))
    _read_with_ai(qtbot, backend)

    if leave == "back":  # Back to the drop screen closes the book too (#114)
        backend.goTo("drop")
    else:
        backend.convertAnother()

    assert (backend.aiLayout, backend.aiLayoutNote, backend.aiLayoutPages) == (False, "", 0)
    _open(qtbot, backend, _magi(tmp_path))
    assert backend.aiLayout is False
    assert backend.aiLayoutNote == OFFER
    backend.setAiLayout(True)
    assert backend.aiLayoutBusy is True  # a new book: read again
    qtbot.waitUntil(lambda: not backend.aiLayoutBusy, timeout=PASS_TIMEOUT)
    assert len(fake_pass.made) == 2


# --- The note's wording ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("update", "note"),
    [
        (LayoutUpdate(0, 0), "READING THE LAYOUT"),
        (LayoutUpdate(0, 192), "READING THE LAYOUT · PAGE 1 OF 192"),
        (LayoutUpdate(36, 192, 140.0), "READING THE LAYOUT · PAGE 37 OF 192 · ABOUT 2 MIN LEFT"),
        (LayoutUpdate(3, 1200, 3900.0),
         "READING THE LAYOUT · PAGE 4 OF 1,200 · ABOUT 1 H 05 MIN LEFT"),
        (LayoutUpdate(191, 192, 0.7), "READING THE LAYOUT · PAGE 192 OF 192 · UNDER 1 MIN LEFT"),
        (LayoutUpdate(192, 192, 0.0), "READING THE LAYOUT · PAGE 192 OF 192"),
        (LayoutUpdate(0, 192, None, 0, 171_220_471),
         "DOWNLOADING THE LAYOUT MODEL ONCE · 0% OF 171 MB"),
        (LayoutUpdate(0, 192, None, 77_049_212, 171_220_471),
         "DOWNLOADING THE LAYOUT MODEL ONCE · 45% OF 171 MB"),
    ],
)  # fmt: skip
def test_the_note_says_how_far_the_pass_has_got(update: LayoutUpdate, note: str) -> None:
    assert layout_progress_note(update) == note


@pytest.mark.parametrize(
    ("pages", "found", "fallbacks", "note"),
    [
        (192, layout_pass.Found(186, 41, 12), (),
         "LAYOUT READ BY AI · 192 PAGES · FOUND 186 HEADERS AND FOOTERS, 41 FOOTNOTES AND 12 "
         "PICTURE CAPTIONS"),
        (1, layout_pass.Found(), (), "LAYOUT READ BY AI · 1 PAGE"),
        (40, layout_pass.Found(footnotes=1), ((3, "why"), (12, "why")),
         "LAYOUT READ BY AI · 40 PAGES · FOUND 1 FOOTNOTE · 2 PAGES READ THE USUAL WAY"),
    ],
)  # fmt: skip
def test_the_note_says_what_the_pass_found(
    pages: int,
    found: layout_pass.Found,
    fallbacks: tuple[tuple[int, str], ...],
    note: str,
) -> None:
    result = layout_pass.LayoutResult(Book("T", (), None, ()), pages, fallbacks, found, 1.0)
    assert layout_done_note(result) == note


# --- A book read with OCR ---------------------------------------------------------------------


def test_a_scan_read_with_ocr_is_read_again_with_the_pages_ocr_read(
    qtbot: QtBot,
    backend: Backend,
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ticking the switch on a scan read with OCR reads the book again with the pages OCR
    read: the pass reads the page with text, the scanned pages stay as OCR read them (the
    switch never turns the scan back into an error), and a page read only in part is still
    named."""
    no_real_ocr(monkeypatch, FakeReader([SCANNED[0], *[LOOP] * MOST_READS, SCANNED[2]]))
    title = "The magi, as you know, were wise men."
    text = PageBuilder().paragraph([title]).page
    picture = PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page
    path = build_pdf(tmp_path / "magi.pdf", [text, picture, picture, picture], title="Magi")
    _asked(qtbot, backend, path)
    backend.readScannedPages()
    qtbot.waitUntil(lambda: backend.screen == "chapters", timeout=PASS_TIMEOUT)
    before = _chapter_words(backend)
    words = " ".join(before)  # what the model read of page 3 is kept, between the others
    assert words.startswith(f"{title} {SCANNED[0]}") and words.endswith(SCANNED[2])
    unread = "Scanned page 3 couldn't be read in full."
    assert backend._raw_book is not None and unread in backend._raw_book.warnings
    banner = backend.errorMessage
    assert banner.startswith("Tomecast couldn't read all of the text on 1 of the 4 pages")

    backend.setAiLayout(True)
    assert backend.aiLayout is True
    qtbot.waitUntil(lambda: not backend.aiLayoutBusy, timeout=PASS_TIMEOUT)

    assert backend.errorMessage == banner  # no "is a scan" error
    assert backend.aiLayout is True
    assert fake_pass.detector.pages == 1  # the page with text: OCR read the others
    assert _chapter_words(backend) == before
    assert backend._raw_book is not None and unread in backend._raw_book.warnings
