"""The AI cleanup pass as the window and the terminal run it: consent, the download, the
server on the graphics card or the CPU, and that it never stops a conversion or loses a line.
No network, no card and no model: the download step, the card listings and the server are
stand-ins, and the "model" labels lines by a rule."""

from __future__ import annotations

import contextlib
import http.client
import itertools
import json
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from fake_llama import fake_server

from tomecast import downloads, manifest
from tomecast.ai import cleanup_pass, judge
from tomecast.ai.cleanup_pass import (
    CARD_FAILED_NOTE,
    CARD_LOST_CPU_FAILED_NOTE,
    CARD_LOST_NOTE,
    Running,
)
from tomecast.ai.judge import EditCheckError, Message, ModelTimeout, Reply
from tomecast.ai.llama import LlamaError, LlamaTimeout
from tomecast.book import Book, Chapter
from tomecast.cleanup import clean
from tomecast.engines import llamacpp
from tomecast.engines.llamacpp import LlamaDevice, ServerConfig, server_command
from tomecast.hardware import GpuDevice

JUNK = ("[Blank Page]", "TRANSCRIBER'S NOTE")
BOOK = Book(
    "A Story",
    ("Someone",),
    "en",
    (
        Chapter("CHAPTER I.", ("It began. It went on.", JUNK[0], "It ended.", JUNK[1])),
        Chapter("CHAPTER II.", ("More of it.",)),
    ),
)
# Four chapters with a stray line in each: one request each.
LONG_BOOK = Book(
    "A Longer Story",
    ("Someone",),
    "en",
    tuple(
        Chapter(f"CHAPTER {n}.", (f"Part {n} began.", JUNK[0], f"Part {n} ended."))
        for n in ("I", "II", "III", "IV")
    ),
)

CPU_BUILD = manifest.LLAMACPP_CPU
CARD_BUILD = manifest.LLAMACPP_VULKAN
MODEL = manifest.LFM3_QAD_Q4_0
RTX = "NVIDIA GeForce RTX 3090"


class DropAll:
    """A model that labels every line it's asked about "drop" (the guards decide), quickly
    (as a card would), or fails the way it's told to after ``fail_after`` answers."""

    def __init__(
        self,
        fail: Exception | None = None,
        *,
        fail_after: int = 0,
        name: str = "model",
        events: list[str] | None = None,
    ) -> None:
        self.fail = fail
        self.fail_after = fail_after
        self.name = name
        self.events = events if events is not None else []
        self.asked = 0
        self.timeouts: list[float] = []

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, object],
        max_tokens: int,
        timeout: float,
    ) -> Reply:
        self.asked += 1
        self.timeouts.append(timeout)
        self.events.append(f"ask {self.name}")
        if self.fail is not None and self.asked > self.fail_after:
            raise self.fail
        keys = schema["properties"]
        assert isinstance(keys, dict)
        return Reply(json.dumps(dict.fromkeys(keys, "drop")), 1000, 10, 100.0, 50.0)


class FakeServer:
    """Stands in for LlamaModel (a :data:`cleanup_pass.ServerFactory`), recording each
    config it was started with, in ``started``. On the card it runs ``model``, on the CPU
    ``cpu`` (the same model unless given); starting can fail everywhere (``fail_to_start``)
    or only on the card (``card_fails``)."""

    def __init__(
        self,
        model: DropAll,
        *,
        cpu: DropAll | None = None,
        fail_to_start: Exception | None = None,
        card_fails: Exception | None = None,
    ) -> None:
        self.model = model
        self.cpu = cpu or model
        self.fail_to_start = fail_to_start
        self.card_fails = card_fails
        self.started: list[ServerConfig] = []
        self.stopped = 0
        self.events = model.events
        self.cpu.events = self.events

    def __call__(self, config: ServerConfig) -> contextlib.AbstractContextManager[DropAll]:
        return self._run(config)

    @contextlib.contextmanager
    def _run(self, config: ServerConfig) -> Iterator[DropAll]:
        where = "card" if config.gpu_layers else "cpu"
        self.started.append(config)
        self.events.append(f"start {where}")
        if self.fail_to_start is not None:
            raise self.fail_to_start
        if where == "card" and self.card_fails is not None:
            raise self.card_fails
        try:
            yield self.model if where == "card" else self.cpu
        finally:
            self.stopped += 1
            self.events.append(f"stop {where}")


@dataclass
class Files:
    """The pass's files, faked: the download step asks ``consent`` about what isn't
    ``installed`` (as prepare() does) and "installs" it if the answer is yes."""

    root: Path
    installed: set[downloads.Asset] = field(default_factory=set)
    asked: list[list[downloads.Asset]] = field(default_factory=list)  # each prepare's files
    questions: list[list[downloads.Asset]] = field(default_factory=list)  # what consent saw

    def builds(self, assets: Sequence[downloads.Asset]) -> dict[str, Path]:
        return {asset.slot: self.root / asset.id for asset in assets if asset.archive}


@pytest.fixture
def files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Files:
    """Replace the download step and the thread count (see :class:`Files`)."""
    faked = Files(tmp_path)

    def prepare(
        assets: Sequence[downloads.Asset],
        root: Path,
        *,
        consent: Callable[[Sequence[downloads.Asset], bool], bool],
        **kwargs: object,
    ) -> downloads.Prepared:
        faked.asked.append(list(assets))
        missing = [asset for asset in assets if asset not in faked.installed]
        if missing:
            if not consent(missing, False):
                raise downloads.DownloadDeclined("nothing was downloaded")
            faked.questions.append(missing)
            faked.installed.update(missing)
        return downloads.Prepared(builds=faked.builds(assets))

    def is_usable(asset: downloads.Asset, root: Path) -> bool:
        return asset in faked.installed

    def run_builds(assets: Sequence[downloads.Asset], root: Path) -> dict[str, Path]:
        return faked.builds([asset for asset in assets if asset in faked.installed])

    monkeypatch.setattr(downloads, "prepare", prepare)
    monkeypatch.setattr(downloads, "is_usable", is_usable)
    monkeypatch.setattr(downloads, "run_builds", run_builds)
    monkeypatch.setattr(cleanup_pass, "voice_threads", lambda: 3)
    monkeypatch.setattr(cleanup_pass, "idle_cpus", lambda: None)
    return faked


def _cards(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    voice: list[GpuDevice] | None,
    llama: list[LlamaDevice] | None = None,
) -> None:
    """The voice engine's Vulkan build is installed and lists ``voice`` (None: it failed);
    llama.cpp's Vulkan build lists ``llama``."""
    monkeypatch.setattr(llamacpp, "build_in_use", lambda asset, root: tmp_path / "audiocpp")
    monkeypatch.setattr(llamacpp, "list_devices", lambda *args, **kwargs: voice)
    monkeypatch.setattr(llamacpp, "llama_devices", lambda *args: llama)


def _card(index: int = 0, description: str = RTX, kind: str = "gpu") -> GpuDevice:
    return GpuDevice(index, f"Vulkan{index}", description, kind, 23 * 10**9, 25 * 10**9)


RTX_LISTED = [LlamaDevice("Vulkan0", RTX, 24822, 24000)]
REAL_LLAMA_DEVICES = llamacpp.llama_devices  # llama-server --list-devices (a stand-in's)


def spoken(book: Book) -> list[str]:
    result = clean(book)
    return [p for i in result.kept for p in result.book.chapters[i].spoken_paragraphs()]


def without_junk(book: Book) -> list[str]:
    return [line for line in spoken(book) if line not in JUNK]


def _command(config: ServerConfig) -> dict[str, str]:
    command = server_command(config, 1234)
    return dict(itertools.pairwise(command))


# --- On the CPU -------------------------------------------------------------------------------


def test_the_pass_asks_first_then_leaves_out_junk_and_stops_its_server(
    files: Files, tmp_path: Path
) -> None:
    server = FakeServer(DropAll())
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda missing, updates: True, server=server, threads=3
    )
    assert files.asked == [[CPU_BUILD, MODEL]]
    assert cleanup_pass.gigabytes(cleanup_pass.DOWNLOAD_BYTES) == "1.07 GB"
    [config] = server.started
    assert config.executable == tmp_path / CPU_BUILD.id / manifest.LLAMACPP_SERVER
    assert config.model == tmp_path / MODEL.path
    assert config.threads == 3
    assert (config.gpu_layers, config.device) == (0, None)
    assert server.stopped == 1
    assert result.note is None and result.judged is not None
    assert (result.card, result.warning) == ("", None)
    assert result.judged.dropped == 2
    # Every other line is spoken, unchanged; only the junk is gone.
    assert spoken(result.book) == without_junk(BOOK)


@pytest.mark.parametrize(
    ("voice", "warning"),
    [
        ("not wanted", None),
        ("no voice build", llamacpp.NO_VOICE_BUILD),
        ("listing failed", llamacpp.CARD_NOT_LISTED),
        ("no card", llamacpp.NO_CARD),
        ("built-in GPU", None),  # the CPU, as designed: nothing to explain
    ],
)
def test_without_a_discrete_card_it_runs_on_the_cpu_build_and_never_gets_the_vulkan_one(
    files: Files,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    voice: str,
    warning: str | None,
) -> None:
    cards = {
        "listing failed": None,
        "no card": [],
        "built-in GPU": [_card(0, "AMD Radeon 860M Graphics", "igpu")],
    }
    _cards(monkeypatch, tmp_path, cards.get(voice, [_card()]), RTX_LISTED)
    if voice == "no voice build":
        monkeypatch.setattr(llamacpp, "build_in_use", lambda asset, root: None)
    server = FakeServer(DropAll())
    seen: list[Running] = []
    result = cleanup_pass.run_pass(
        BOOK,
        tmp_path,
        consent=lambda missing, updates: True,
        server=server,
        use_gpu=voice != "not wanted",
        on_running=seen.append,
    )
    assert files.asked == [[CPU_BUILD, MODEL]]  # never the Vulkan build
    [config] = server.started
    assert config.executable.parent == tmp_path / CPU_BUILD.id
    command = _command(config)
    assert (command["--device"], command["--n-gpu-layers"]) == ("none", "0")
    said = None if warning is None else llamacpp.on_the_cpu(warning, "runs the AI pass")
    assert seen == [Running("", 3, said)]
    assert (result.card, result.warning) == ("", said)
    assert spoken(result.book) == without_junk(BOOK)


def test_with_only_the_vulkan_build_here_it_runs_that_on_the_cpu_and_downloads_nothing(
    files: Files, tmp_path: Path
) -> None:
    files.installed = {CARD_BUILD, MODEL}  # OCR on the card brought it, say
    server = FakeServer(DropAll())
    cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: False, server=server)
    assert files.asked == [[CARD_BUILD, MODEL]] and files.questions == []
    [config] = server.started
    assert config.executable.parent == tmp_path / CARD_BUILD.id
    assert _command(config)["--device"] == "none"


def test_the_pass_takes_fewer_threads_when_the_computer_is_busy(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """llama.cpp's threads stall when they share their CPUs: 8 threads on busy CPUs fell from
    19.6 to 0.35 tokens a second. With 5 of 16 CPUs idle it gets 2."""
    monkeypatch.setattr(cleanup_pass, "voice_threads", lambda: 8)
    for idle, threads in ((None, 8), (15.8, 8), (5.0, 2)):
        monkeypatch.setattr(cleanup_pass, "idle_cpus", lambda idle=idle: idle)
        server = FakeServer(DropAll())
        cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True, server=server)
        assert [config.threads for config in server.started] == [threads]


# --- On the graphics card ---------------------------------------------------------------------


def test_a_discrete_card_runs_the_whole_model_with_the_vulkan_build(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cards(monkeypatch, tmp_path, [_card(0, "AMD Radeon 860M Graphics", "igpu"), _card(1)])
    monkeypatch.setattr(llamacpp, "llama_devices", lambda *args: RTX_LISTED)
    server = FakeServer(DropAll())
    seen: list[Running] = []
    result = cleanup_pass.run_pass(
        BOOK,
        tmp_path,
        consent=lambda m, u: True,
        server=server,
        use_gpu=True,
        on_running=seen.append,
    )
    assert files.asked == [[CARD_BUILD, MODEL]]
    [config] = server.started
    assert config.executable == tmp_path / CARD_BUILD.id / manifest.LLAMACPP_SERVER
    command = _command(config)
    assert (command["--device"], command["--n-gpu-layers"]) == ("Vulkan0", "99")
    assert seen == [Running(RTX, 3)]
    assert (result.card, result.warning, result.note) == (RTX, None, None)
    assert result.judged is not None and result.judged.dropped == 2
    assert spoken(result.book) == without_junk(BOOK)


def test_twin_cards_run_the_pass_on_the_one_the_voice_engine_picks(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two RTX 3090s: the voice engine picks the one with more free memory (its second),
    and llama.cpp's listing of the same model is matched by place, not by free memory."""
    full = GpuDevice(0, "Vulkan0", RTX, "gpu", 2 * 10**9, 25 * 10**9)
    _cards(monkeypatch, tmp_path, [full, _card(1)])
    twins = [LlamaDevice("Vulkan0", RTX, 24822, 23000), LlamaDevice("Vulkan1", RTX, 24822, 2000)]
    monkeypatch.setattr(llamacpp, "llama_devices", lambda *args: twins)
    server = FakeServer(DropAll())
    cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True)
    assert [config.device for config in server.started] == ["Vulkan1"]


def test_a_card_listing_past_its_time_limit_runs_on_the_cpu_and_says_why(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """llama.cpp's own listing (the real program, a stand-in here) took longer than its
    limit: the pass runs on the CPU, with the build it has, and says why."""
    _cards(monkeypatch, tmp_path, [_card()])
    monkeypatch.setattr(llamacpp, "llama_devices", REAL_LLAMA_DEVICES)
    fake_server(tmp_path / CARD_BUILD.id)
    monkeypatch.setattr(llamacpp, "LISTING_TIMEOUT", 0.3)
    monkeypatch.setenv("FAKE_DEVICES", f"  Vulkan0: {RTX} (24822 MiB, 24000 MiB free)")
    monkeypatch.setenv("FAKE_LIST_DELAY", "30")
    server = FakeServer(DropAll())
    began = time.monotonic()
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True
    )
    assert time.monotonic() - began < 10  # stopped at the limit, not after 30 s
    [config] = server.started
    assert config.executable.parent == tmp_path / CARD_BUILD.id
    assert _command(config)["--device"] == "none"
    assert result.warning == (
        "The graphics card didn't answer in time, so Tomecast runs the AI pass on the CPU."
    )
    assert spoken(result.book) == without_junk(BOOK)
    # The same listing in time: the card.
    monkeypatch.setenv("FAKE_LIST_DELAY", "0")
    monkeypatch.setattr(llamacpp, "LISTING_TIMEOUT", 60.0)
    server = FakeServer(DropAll())
    cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True)
    assert [config.device for config in server.started] == ["Vulkan0"]


def test_the_voice_engine_s_listing_past_its_time_limit_runs_on_the_cpu_build(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def slow_listing(*args: object, **kwargs: object) -> None:
        time.sleep(0.3)
        return None

    _cards(monkeypatch, tmp_path, None, RTX_LISTED)
    monkeypatch.setattr(llamacpp, "list_devices", slow_listing)
    monkeypatch.setattr(llamacpp, "LISTING_TIMEOUT", 0.2)
    server = FakeServer(DropAll())
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True
    )
    assert files.asked == [[CPU_BUILD, MODEL]]
    assert [config.device for config in server.started] == [None]
    assert result.warning == llamacpp.on_the_cpu(llamacpp.CARD_NO_ANSWER, "runs the AI pass")


def test_saying_no_to_the_card_s_build_runs_the_pass_on_the_cpu_with_what_is_here(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files.installed = {CPU_BUILD, MODEL}
    _cards(monkeypatch, tmp_path, [_card()], RTX_LISTED)
    asked: list[list[downloads.Asset]] = []

    def consent(missing: Sequence[downloads.Asset], updates: bool) -> bool:
        asked.append(list(missing))
        return False

    server = FakeServer(DropAll())
    result = cleanup_pass.run_pass(BOOK, tmp_path, consent=consent, server=server, use_gpu=True)
    assert asked == [[CARD_BUILD]]  # asked once, about the card's build only
    assert [config.executable.parent for config in server.started] == [tmp_path / CPU_BUILD.id]
    assert result.warning == (
        "llama.cpp's graphics card build isn't installed, so Tomecast runs the AI pass on the CPU."
    )
    assert spoken(result.book) == without_junk(BOOK)


def test_saying_no_to_the_model_cleans_by_the_rules_alone_asking_once(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files.installed = {CPU_BUILD}
    _cards(monkeypatch, tmp_path, [_card()], RTX_LISTED)
    asked: list[list[downloads.Asset]] = []

    def consent(missing: Sequence[downloads.Asset], updates: bool) -> bool:
        asked.append(list(missing))
        return False

    server = FakeServer(DropAll())
    result = cleanup_pass.run_pass(BOOK, tmp_path, consent=consent, server=server, use_gpu=True)
    assert asked == [[CARD_BUILD, MODEL]]
    assert result.book is BOOK and result.judged is None
    assert result.note == cleanup_pass.DECLINED_NOTE
    assert server.started == []


# --- When the card fails ----------------------------------------------------------------------


@pytest.fixture
def on_card(files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A discrete card that llama.cpp sees."""
    _cards(monkeypatch, tmp_path, [_card()], RTX_LISTED)


@pytest.mark.usefixtures("on_card")
def test_a_card_that_will_not_start_runs_the_pass_on_the_cpu(tmp_path: Path) -> None:
    failure = LlamaError("llama-server stopped while loading the model")
    server = FakeServer(DropAll(), card_fails=failure)
    seen: list[Running] = []
    result = cleanup_pass.run_pass(
        BOOK,
        tmp_path,
        consent=lambda m, u: True,
        server=server,
        use_gpu=True,
        on_running=seen.append,
    )
    card, cpu = server.started
    assert (card.device, card.gpu_layers) == ("Vulkan0", 99)
    # The same build on the CPU, with --device none.
    assert cpu.executable == card.executable and (cpu.device, cpu.gpu_layers) == (None, 0)
    assert seen == [Running("", 3, CARD_FAILED_NOTE)]
    assert (result.card, result.warning, result.note) == ("", CARD_FAILED_NOTE, None)
    assert result.judged is not None and result.judged.dropped == 2
    assert spoken(result.book) == without_junk(BOOK)


@pytest.mark.usefixtures("on_card")
@pytest.mark.parametrize(
    "failure",
    [
        LlamaError("llama-server isn't running"),  # the card was lost, and the server with it
        LlamaTimeout("llama-server didn't answer within 60 s"),  # a card that hangs
        LlamaError("llama-server answered 500: out of device memory"),
    ],
)
def test_a_card_lost_part_way_carries_on_on_the_cpu_without_losing_a_line(
    tmp_path: Path, failure: Exception
) -> None:
    """The card answers the first request, then stops working. Its server is stopped (its
    memory is free again), the model starts on the CPU, and the request that failed is asked
    there: every chapter is judged, and every line of the book is still spoken but the junk.
    The CPU's time limits start from the slowest speeds, not the card's."""
    events: list[str] = []
    card = DropAll(failure, fail_after=1, name="card", events=events)
    cpu = DropAll(name="cpu", events=events)
    server = FakeServer(card, cpu=cpu)
    result = cleanup_pass.run_pass(
        LONG_BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True
    )
    assert events == [
        "start card", "ask card", "ask card", "stop card", "start cpu",
        "ask cpu", "ask cpu", "ask cpu", "stop cpu",
    ]  # fmt: skip
    assert [config.device for config in server.started] == ["Vulkan0", None]
    assert (result.card, result.warning, result.note) == (RTX, CARD_LOST_NOTE, None)
    assert result.judged is not None and result.judged.dropped == 4  # all four chapters judged
    assert spoken(result.book) == without_junk(LONG_BOOK)
    # On the card, after its first answer, the limit came from the card's speed (60 s, the
    # least); on the CPU it starts again from the slowest speeds.
    assert card.timeouts[1] == 60
    assert cpu.timeouts[0] > 60


@pytest.mark.usefixtures("on_card")
def test_a_card_lost_part_way_with_a_cpu_that_wont_start_keeps_every_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pass stops with a plain sentence, keeps what it judged on the card, and every
    other line is spoken: nothing is lost."""
    card = DropAll(LlamaError("llama-server isn't running"), fail_after=1, name="card")
    server = FakeServer(card)
    real = server._run

    @contextlib.contextmanager
    def cpu_fails(config: ServerConfig) -> Iterator[DropAll]:
        if not config.gpu_layers:
            raise LlamaError("llama-server stopped while loading the model")
        with real(config) as model:
            yield model

    monkeypatch.setattr(server, "_run", cpu_fails)
    result = cleanup_pass.run_pass(
        LONG_BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True
    )
    # It never says it carried on on the CPU: it says the CPU couldn't take over.
    assert result.warning == CARD_LOST_CPU_FAILED_NOTE
    assert result.note is not None and result.note.startswith("The AI pass stopped")
    assert "\n" not in result.note
    assert result.judged is not None and result.judged.dropped == 1  # the first chapter's
    # Only the first chapter's stray line is gone: every other line is spoken, in order.
    assert Counter(spoken(LONG_BOOK)) - Counter(spoken(result.book)) == Counter([JUNK[0]])
    assert [line for line in spoken(result.book) if line != JUNK[0]] == without_junk(LONG_BOOK)


def _cpu_build_here(files: Files) -> Path:
    """The CPU build is installed too: its llama-server is on disk."""
    files.installed.add(CPU_BUILD)
    program = files.root / CPU_BUILD.id / manifest.LLAMACPP_SERVER
    program.parent.mkdir(parents=True, exist_ok=True)
    program.write_text("")
    return program


@pytest.mark.usefixtures("on_card")
@pytest.mark.parametrize("when", ["at the start", "part way"])
def test_after_the_card_fails_the_cpu_build_runs_when_it_is_here(
    files: Files, tmp_path: Path, when: str
) -> None:
    """The CPU build loads no graphics driver, which may be what failed: it's used for the
    CPU when it's installed, rather than the card's build with --device none."""
    program = _cpu_build_here(files)
    failure = LlamaError("llama-server isn't running")
    if when == "at the start":
        server = FakeServer(DropAll(), card_fails=failure)
    else:
        server = FakeServer(DropAll(failure, fail_after=1, name="card"), cpu=DropAll(name="cpu"))
    result = cleanup_pass.run_pass(
        LONG_BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True
    )
    card, cpu = server.started
    assert card.executable.parent == tmp_path / CARD_BUILD.id and card.gpu_layers == 99
    assert cpu.executable == program and (cpu.device, cpu.gpu_layers) == (None, 0)
    assert result.judged is not None and result.judged.dropped == 4
    assert spoken(result.book) == without_junk(LONG_BOOK)


@pytest.mark.usefixtures("on_card")
def test_a_failed_card_build_download_runs_the_pass_on_the_cpu_with_what_is_here(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A network error on the card's build (not a no) doesn't end the pass when the CPU
    build and the model are here: it runs on the CPU, and says why."""
    files.installed = {CPU_BUILD, MODEL}
    faked = downloads.prepare

    def prepare(assets: Sequence[downloads.Asset], root: Path, **kwargs: object) -> object:
        if CARD_BUILD in assets:
            raise downloads.DownloadError("HTTP Error 503: Service Unavailable")
        return faked(assets, root, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(downloads, "prepare", prepare)
    server = FakeServer(DropAll())
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True
    )
    assert [config.executable.parent for config in server.started] == [tmp_path / CPU_BUILD.id]
    assert [config.device for config in server.started] == [None]
    assert result.warning == (
        "The AI pass's graphics card files couldn't be downloaded (HTTP Error 503: Service "
        "Unavailable), so Tomecast runs the AI pass on the CPU."
    )
    assert result.note is None
    assert spoken(result.book) == without_junk(BOOK)


@pytest.mark.usefixtures("on_card")
def test_a_failed_card_build_download_without_the_cpu_s_files_says_what_failed(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files.installed = set()
    faked = downloads.prepare

    def prepare(assets: Sequence[downloads.Asset], root: Path, **kwargs: object) -> object:
        if CARD_BUILD in assets:
            raise downloads.DownloadError("HTTP Error 503: Service Unavailable")
        return faked(assets, root, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(downloads, "prepare", prepare)
    server = FakeServer(DropAll())
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True
    )
    assert server.started == []
    assert result.book is BOOK and result.judged is None
    assert result.note == (
        "The AI pass's files couldn't be downloaded (HTTP Error 503: Service Unavailable), so "
        "the book is cleaned by the rules alone."
    )


@pytest.mark.usefixtures("on_card")
def test_a_card_that_fails_at_the_start_then_a_cpu_that_fails_names_both(tmp_path: Path) -> None:
    """The card runs out of memory at the start, then the CPU's server stops while loading:
    the note says it couldn't run on either, and nothing is lost."""
    events: list[str] = []
    server = FakeServer(DropAll(events=events), card_fails=LlamaError("out of device memory"))
    real = server._run

    @contextlib.contextmanager
    def cpu_fails(config: ServerConfig) -> Iterator[DropAll]:
        if not config.gpu_layers:
            raise LlamaError("llama-server stopped while loading the model")
        with real(config) as model:
            yield model

    server._run = cpu_fails  # type: ignore[method-assign]
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True
    )
    assert result.note is not None and "on the graphics card or on the CPU" in result.note
    assert result.warning is None and result.book is BOOK


@pytest.mark.usefixtures("on_card")
def test_an_error_after_the_cpu_took_over_from_the_card_doesnt_blame_the_cpu_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The card fails at the start and the CPU starts fine, then the safety check fails: the
    note quotes the check's error, the warning still says the card failed, and the book is
    read by the rules alone."""
    events: list[str] = []
    server = FakeServer(DropAll(events=events), card_fails=LlamaError("out of device memory"))

    def check_chapters(*args: object) -> None:
        raise EditCheckError("words were lost outside the dropped lines")

    monkeypatch.setattr(judge, "check_chapters", check_chapters)
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True
    )
    assert events[:2] == ["start card", "start cpu"] and events[-1] == "stop cpu"
    assert "ask model" in events  # the CPU ran
    assert result.note == (
        "The AI pass couldn't run (EditCheckError: words were lost outside the dropped lines), "
        "so the book is cleaned by the rules alone."
    )
    assert result.warning == CARD_FAILED_NOTE
    assert result.book is BOOK and result.judged is None
    assert spoken(result.book) == spoken(BOOK)


def test_the_pass_s_own_servers_see_the_user_s_stop_as_they_start(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a stand-in server, every model the pass starts is given its Stop, so one
    started after the window looked for servers to stop still sees it (LlamaModel.start)."""
    given: list[object] = []

    @contextlib.contextmanager
    def model(config: ServerConfig, **kwargs: object) -> Iterator[DropAll]:
        given.append(kwargs.get("cancelled"))
        yield DropAll()

    monkeypatch.setattr(cleanup_pass, "LlamaModel", model)
    stop = [False]
    cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True, cancelled=lambda: stop[0])
    (cancelled,) = given
    assert callable(cancelled) and cancelled() is False
    stop[0] = True
    assert cancelled() is True


@pytest.mark.usefixtures("on_card")
def test_a_stop_while_the_card_fails_doesnt_move_the_pass_to_the_cpu(tmp_path: Path) -> None:
    stop = [False]

    class StoppedCard(DropAll):
        def generate_json(self, *args: object, **kwargs: object) -> Reply:
            stop[0] = True  # the window's Stop kills the server: the request fails
            raise LlamaError("llama-server was stopped")

    server = FakeServer(StoppedCard(name="card"))
    result = cleanup_pass.run_pass(
        BOOK,
        tmp_path,
        consent=lambda m, u: True,
        server=server,
        use_gpu=True,
        cancelled=lambda: stop[0],
    )
    assert [config.device for config in server.started] == ["Vulkan0"]
    assert result.book is BOOK and result.judged is None and result.note is None


@pytest.mark.usefixtures("on_card")
def test_a_stop_while_the_card_starts_doesnt_start_the_cpu(tmp_path: Path) -> None:
    stop = [False]

    class Stopping(FakeServer):
        @contextlib.contextmanager
        def _run(self, config: ServerConfig) -> Iterator[DropAll]:
            self.started.append(config)
            stop[0] = True  # the window's Stop kills the server while it loads
            if stop[0]:
                raise LlamaError("llama-server was stopped")
            yield self.model

    server = Stopping(DropAll())
    result = cleanup_pass.run_pass(
        BOOK,
        tmp_path,
        consent=lambda m, u: True,
        server=server,
        use_gpu=True,
        cancelled=lambda: stop[0],
    )
    assert len(server.started) == 1
    assert result.book is BOOK and result.judged is None and result.note is None


@pytest.mark.usefixtures("on_card")
def test_a_stop_while_the_cpu_starts_after_a_lost_card_asks_nothing_more(tmp_path: Path) -> None:
    """The card is lost, and the Stop comes while the CPU's server starts, before the window
    can find it to stop it: the request isn't asked on the CPU, and the pass is thrown away."""
    stop = [False]
    events: list[str] = []
    card = DropAll(LlamaError("llama-server isn't running"), fail_after=1, name="card")
    cpu = DropAll(name="cpu")

    class StopsAsTheCpuStarts(FakeServer):
        @contextlib.contextmanager
        def _run(self, config: ServerConfig) -> Iterator[DropAll]:
            with super()._run(config) as model:
                if not config.gpu_layers:
                    stop[0] = True
                yield model

    server = StopsAsTheCpuStarts(card, cpu=cpu)
    server.events = card.events = cpu.events = events
    result = cleanup_pass.run_pass(
        LONG_BOOK,
        tmp_path,
        consent=lambda m, u: True,
        server=server,
        use_gpu=True,
        cancelled=lambda: stop[0],
    )
    assert cpu.asked == 0
    assert events == ["start card", "ask card", "ask card", "stop card", "start cpu", "stop cpu"]
    assert result.book is LONG_BOOK and result.judged is None and result.note is None


def test_a_card_lost_mid_pass_in_a_real_server_carries_on_on_the_cpu(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end, through the runner: the stand-in llama-server on the card dies with the
    second request in hand, as a lost card takes the server with it. The pass carries on on
    the CPU, with the same build and --device none, and judges every chapter."""
    program = fake_server(tmp_path / CARD_BUILD.id)
    assert program.parent == tmp_path / CARD_BUILD.id
    _cards(monkeypatch, tmp_path, [_card()], RTX_LISTED)
    record = tmp_path / "record.jsonl"
    monkeypatch.setenv("FAKE_RECORD", str(record))
    monkeypatch.setenv("FAKE_JSON_LABEL", "drop")
    monkeypatch.setenv("FAKE_CARD_DIES_AFTER", "1")
    result = cleanup_pass.run_pass(LONG_BOOK, tmp_path, consent=lambda m, u: True, use_gpu=True)
    entries = [json.loads(line) for line in record.read_text().splitlines()]
    starts = [entry["argv"] for entry in entries if "argv" in entry]
    on = [dict(itertools.pairwise(argv)) for argv in starts]
    assert [(argv["--device"], argv["--n-gpu-layers"]) for argv in on] == [
        ("Vulkan0", "99"),
        ("none", "0"),
    ]
    assert (result.card, result.warning, result.note) == (RTX, CARD_LOST_NOTE, None)
    assert result.judged is not None and result.judged.dropped == 4
    assert spoken(result.book) == without_junk(LONG_BOOK)


# --- It never stops a conversion --------------------------------------------------------------


def test_saying_no_to_the_download_cleans_by_the_rules_alone(files: Files, tmp_path: Path) -> None:
    server = FakeServer(DropAll())
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda missing, updates: False, server=server
    )
    assert result.book is BOOK and result.judged is None
    assert result.note == cleanup_pass.DECLINED_NOTE
    assert server.started == []


@pytest.mark.parametrize(
    "failure",
    [LlamaError("llama-server stopped while loading the model"), OSError("no")],
)
def test_a_server_that_wont_start_never_stops_the_conversion(
    files: Files, tmp_path: Path, failure: Exception
) -> None:
    server = FakeServer(DropAll(), fail_to_start=failure)
    result = cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True, server=server)
    assert result.book is BOOK and result.judged is None
    assert result.note is not None and "rules alone" in result.note
    assert "\n" not in result.note  # one line for the user, not the server's log


@pytest.mark.usefixtures("on_card")
def test_a_server_that_wont_start_on_the_card_or_the_cpu_never_stops_the_conversion(
    tmp_path: Path,
) -> None:
    failure = LlamaError("llama-server stopped while loading the model")
    server = FakeServer(DropAll(), fail_to_start=failure)
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True
    )
    assert [config.device for config in server.started] == ["Vulkan0", None]
    assert result.book is BOOK and result.judged is None
    # It says the card failed first, and doesn't also claim the pass runs on the CPU.
    assert result.note == (
        "The AI pass couldn't run on the graphics card or on the CPU (llama-server stopped "
        "while loading the model), so the book is cleaned by the rules alone."
    )
    assert result.warning is None


def test_a_model_that_keeps_timing_out_stops_the_pass_not_the_conversion(
    files: Files, tmp_path: Path
) -> None:
    model = DropAll(fail=ModelTimeout("too slow"))
    chapters = tuple(Chapter(f"CHAPTER {n}.", ("Text.", JUNK[0], "More text.")) for n in "123")
    book = Book("T", (), "en", chapters)
    server = FakeServer(model)
    result = cleanup_pass.run_pass(book, tmp_path, consent=lambda m, u: True, server=server)
    assert result.note is not None and "took too long" in result.note
    assert model.asked == 2  # it stopped asking after 2 timeouts in a row
    assert spoken(result.book) == spoken(book)  # nothing judged, so nothing changed
    assert server.stopped == 1


@pytest.mark.parametrize(
    ("failure", "name"),
    [
        (http.client.IncompleteRead(b"{"), "IncompleteRead"),  # the connection broke partway
        (ValueError("a reply the runner didn't expect"), "ValueError"),
        (KeyError("properties"), "KeyError"),  # a bug
    ],
)
def test_an_error_the_model_raises_unexpectedly_never_stops_the_conversion(
    files: Files, tmp_path: Path, failure: Exception, name: str
) -> None:
    """The review's finding: only the server's and the model's own errors were caught, so
    any other one stopped ``tomecast convert --ai-cleanup`` instead of falling back."""
    server = FakeServer(DropAll(fail=failure))
    result = cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True, server=server)
    assert result.book is BOOK and result.judged is None
    assert result.note is not None and "rules alone" in result.note and name in result.note
    assert "\n" not in result.note
    assert server.stopped == 1
    assert spoken(result.book) == spoken(BOOK)  # every line, as the rules alone read it


def test_a_failed_safety_check_throws_the_whole_pass_away(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check that no kept line changed (check_chapters) is the pass's safety net: when
    it fails, none of the pass's edits are used, and the book is converted all the same."""
    seen: list[str] = []

    def check_chapters(*args: object) -> None:
        seen.append("checked")
        raise EditCheckError("kept line 3 changed: " + repr("It ended. " * 100))

    monkeypatch.setattr(judge, "check_chapters", check_chapters)
    server = FakeServer(DropAll())
    result = cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True, server=server)
    assert seen  # the check ran, and failed
    assert result.book is BOOK and result.judged is None
    assert result.note is not None
    assert result.note.startswith("The AI pass couldn't run (EditCheckError: kept line 3")
    assert result.note.endswith("so the book is cleaned by the rules alone.")
    assert len(result.note) < 300  # the error is cut short, not the whole line it quotes
    assert server.stopped == 1


def test_a_bug_while_preparing_the_files_never_stops_the_conversion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def prepare(*args: object, **kwargs: object) -> downloads.Prepared:
        raise TypeError("unexpected keyword")

    monkeypatch.setattr(downloads, "prepare", prepare)
    result = cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True)
    assert result.book is BOOK and result.judged is None
    assert result.note is not None and "rules alone" in result.note


def test_a_bug_while_listing_the_cards_runs_the_pass_on_the_cpu(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> None:
        raise RuntimeError("a bug")

    monkeypatch.setattr(llamacpp, "voice_card", broken)
    server = FakeServer(DropAll())
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True
    )
    assert [config.device for config in server.started] == [None]
    assert result.warning == llamacpp.on_the_cpu(llamacpp.CARD_NOT_LISTED, "runs the AI pass")
    assert spoken(result.book) == without_junk(BOOK)


@pytest.mark.usefixtures("on_card")
def test_a_bug_while_finding_llama_cpp_s_card_runs_the_pass_on_the_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> None:
        raise RuntimeError("a bug")

    monkeypatch.setattr(llamacpp, "llama_device", broken)
    server = FakeServer(DropAll())
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda m, u: True, server=server, use_gpu=True
    )
    [config] = server.started
    assert (config.device, config.gpu_layers) == (None, 0)
    assert config.executable == tmp_path / CARD_BUILD.id / manifest.LLAMACPP_SERVER  # on hand
    assert result.warning == llamacpp.on_the_cpu(llamacpp.CARD_NOT_LISTED, "runs the AI pass")
    assert spoken(result.book) == without_junk(BOOK)


def test_a_bug_while_counting_threads_never_stops_the_conversion(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> int:
        raise RuntimeError("a bug")

    monkeypatch.setattr(cleanup_pass, "voice_threads", broken)
    server = FakeServer(DropAll())
    result = cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True, server=server)
    assert result.book is BOOK and result.judged is None and server.started == []
    assert result.note == (
        "The AI pass couldn't run (RuntimeError: a bug), so the book is cleaned by the rules alone."
    )


def test_stopping_while_preparing_the_files_still_stops_the_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The window's Stop during the download isn't an error to turn into a note."""

    def prepare(*args: object, **kwargs: object) -> downloads.Prepared:
        raise downloads.Cancelled

    monkeypatch.setattr(downloads, "prepare", prepare)
    with pytest.raises(downloads.Cancelled):
        cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True)


def test_a_download_that_fails_cleans_by_the_rules_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def prepare(*args: object, **kwargs: object) -> downloads.Prepared:
        raise downloads.DownloadError("the download didn't match its checksum")

    monkeypatch.setattr(downloads, "prepare", prepare)
    result = cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True)
    assert result.book is BOOK
    assert result.note is not None and "checksum" in result.note and "rules alone" in result.note


def test_stopping_the_pass_discards_it(files: Files, tmp_path: Path) -> None:
    stop = [False]

    def progress(done: int, total: int) -> None:
        stop[0] = True  # the user presses Stop after the first chapter

    server = FakeServer(DropAll())
    result = cleanup_pass.run_pass(
        BOOK,
        tmp_path,
        consent=lambda m, u: True,
        server=server,
        progress=progress,
        cancelled=lambda: stop[0],
    )
    assert result.book is BOOK and result.judged is None and result.note is None
    assert server.stopped == 1


def test_the_pass_files_are_not_installed_on_a_new_computer(tmp_path: Path) -> None:
    assert not cleanup_pass.is_installed(tmp_path)


def test_the_new_build_check_runs_whichever_llama_cpp_build_is_new(tmp_path: Path) -> None:
    folder = tmp_path / "vulkan"
    fake_server(folder)
    assert cleanup_pass.check_build({CARD_BUILD.slot: folder}, {}) is None
    missing = {CPU_BUILD.slot: tmp_path / "missing"}
    assert "didn't run" in (cleanup_pass.check_build(missing, {}) or "")
    assert cleanup_pass.check_build({}, {}) is None
