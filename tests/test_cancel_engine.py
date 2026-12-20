"""Cancel stops the voice engine's request in flight (#158 in the 0.3.0 close-out).

audio.cpp can't cancel a request it's working on, and on a slow CPU one piece can take up to
25 minutes (Kokoro) or 55 (the premium voice). Cancel used to wait for it. Now it stops the
engine (SIGKILL), and the run ends as cancelled: never as a crash, so nothing is restarted,
moved to the CPU, handed to Kokoro or blamed on the build, and every finished piece is kept
for the next Start, which voices the rest. Against the fake audio.cpp server, whose
``FAKE_HANG_AT`` request hangs until the engine is stopped."""

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from epub_factory import NavPoint, Page, build_epub
from fake_engine import write_fake_server

from tomecast.book import Book
from tomecast.convert import ConversionCancelled, ConversionControl, convert_book, plan_chunks
from tomecast.downloads import Cancelled
from tomecast.engines import ming
from tomecast.engines.audiocpp import AutoKokoro
from tomecast.engines.ming import AutoMing

_DEVICES = json.dumps(
    {
        "schema_version": 1,
        "devices": [
            {"backend": "vulkan", "index": 0, "name": "Vulkan0", "type": "gpu",
             "description": "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU",
             "memory": {"free_bytes": 7_000_000_000, "total_bytes": 8_000_000_000}},
        ],
    }
)  # fmt: skip
STOPS_WITHIN = 5.0  # seconds from Cancel to the run ending (the stuck request: 600 s)


@pytest.fixture
def fake_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    monkeypatch.setenv("FAKE_DEVICES", _DEVICES)
    return write_fake_server(tmp_path / "audiocpp_server")


@pytest.fixture
def book(tmp_path: Path) -> Book:
    from tomecast.readers import read_book

    sentences = [
        "Alice sat by the river. The sun was warm. Her sister read a book.",
        "A white rabbit ran past. It looked at a watch. It said it was late.",
    ]
    pages = [Page(f"c{i}.xhtml", f"<p>{text}</p>") for i, text in enumerate(sentences, 1)]
    toc = [NavPoint(f"Chapter {i}", f"c{i}.xhtml") for i in range(1, 3)]
    return read_book(build_epub(tmp_path / "alice.epub", pages, toc=toc, title="Alice"))


def _events(tmp_path: Path, kind: str) -> list[dict[str, object]]:
    lines = (tmp_path / "fake.log").read_text().splitlines()
    return [event for event in map(json.loads, lines) if event["event"] == kind]


def _voiced(tmp_path: Path) -> list[str]:
    return [str(e["body"]["input"]) for e in _events(tmp_path, "voiced")]  # type: ignore[index]


def _pieces(book: Book) -> list[str]:
    return [c.text for chunks in plan_chunks(book, ming.MAX_CHARS) for c in chunks if c.speakable]


def _wait_for(condition: Callable[[], bool], timeout: float = 20) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


Make = Callable[[Path, Path], AutoKokoro]
ENGINES: dict[str, Make] = {
    "kokoro on the CPU": lambda root, exe: AutoKokoro(
        root, executable=exe, use_gpu=False, startup_timeout=20
    ),
    "kokoro on the card": lambda root, exe: AutoKokoro(
        root, executable=exe, use_gpu=True, startup_timeout=20
    ),
    "premium voice on the card": lambda root, exe: AutoMing(
        root, executable=exe, use_gpu=True, startup_timeout=20
    ),
    "premium voice that stops if the card fails": lambda root, exe: AutoMing(
        root, executable=exe, use_gpu=True, startup_timeout=20, if_card_fails="stop"
    ),
}


@pytest.mark.parametrize("kind", list(ENGINES))
def test_cancel_stops_a_stuck_request_and_blames_nothing(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    monkeypatch.setenv("FAKE_HANG_AT", "3")  # the third piece hangs for 10 minutes
    workdir, output = tmp_path / "work", tmp_path / "alice.m4b"
    make = ENGINES[kind]
    engine = make(tmp_path / "data", fake_server)
    control = ConversionControl()
    raised: list[BaseException] = []

    def run() -> None:
        try:
            with engine:
                convert_book(book, engine, output, workdir=workdir, control=control)
        except BaseException as error:
            raised.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    log = tmp_path / "fake.log"
    _wait_for(lambda: bool(raised) or (log.exists() and bool(_events(tmp_path, "hang"))))
    assert not raised, raised

    started = time.monotonic()
    assert control.cancel()
    thread.join(timeout=STOPS_WITHIN)

    assert not thread.is_alive(), "Cancel waited for the stuck request"
    assert time.monotonic() - started < STOPS_WITHIN
    assert [type(error) for error in raised] == [ConversionCancelled]
    # Stopped, not crashed: no restart, no move to the CPU, no Kokoro taking over, and the
    # engine was killed, never sent a signal it would handle (0.9.4 segfaults on it).
    assert len(_events(tmp_path, "start")) == 1
    assert not _events(tmp_path, "signal")
    assert not engine.fell_back and not engine.out_of_memory and not engine.device_lost
    assert engine.warning is None
    if isinstance(engine, AutoMing):
        assert engine.switched_to is None
    pieces = _pieces(book)
    assert _voiced(tmp_path) == pieces[:2]
    kept = sorted(p.name for p in (workdir / "chunks").iterdir())
    assert len(kept) == 2 and all(name.endswith(".wav") for name in kept)
    assert not output.exists()

    # Start again: the finished pieces are reused, the rest voiced once each. Nothing is lost.
    monkeypatch.delenv("FAKE_HANG_AT")
    again = make(tmp_path / "data", fake_server)
    with again:
        result = convert_book(book, again, output, workdir=workdir)
    assert result.reused_chunks == 2
    assert _voiced(tmp_path) == pieces
    assert output.is_file()


@pytest.mark.parametrize("use_gpu", [False, True])
def test_cancel_while_the_engine_starts_stops_it_without_a_fallback(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch, use_gpu: bool
) -> None:
    """The window registers the engine's abort before starting it: a Cancel while the model
    loads (minutes on a busy computer) stops it at once, and on the card it isn't started on
    the CPU instead."""
    monkeypatch.setenv("FAKE_START_DELAY", "600")
    engine = AutoKokoro(tmp_path / "data", executable=fake_server, use_gpu=use_gpu)
    control = ConversionControl()
    raised: list[BaseException] = []

    def start() -> None:
        try:
            with control.abort_on_cancel(engine.abort):
                engine.start()
        except BaseException as error:
            raised.append(error)
        finally:
            engine.close()

    thread = threading.Thread(target=start, daemon=True)
    thread.start()
    _wait_for(lambda: (tmp_path / "fake.log").exists() and bool(_events(tmp_path, "start")))

    control.cancel()
    thread.join(timeout=STOPS_WITHIN)

    assert not thread.is_alive()
    assert [type(error) for error in raised] == [Cancelled]
    assert len(_events(tmp_path, "start")) == 1  # never started again on the CPU
    assert not engine.fell_back and engine.warning is None
