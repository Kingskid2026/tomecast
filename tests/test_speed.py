"""The speed test, the speeds it remembers, and the estimates made from them."""

import json
import math
import struct
import time
import wave
from pathlib import Path

import pytest
from fake_engine import write_fake_server

from tomecast import speed as speed_module
from tomecast.downloads import FAILURE_DAYS, Cancelled, build_folder
from tomecast.engines import audiocpp
from tomecast.engines.audiocpp import (
    AUDIOCPP_CPU,
    AUDIOCPP_VULKAN,
    ESPEAK_NG,
    KOKORO_Q8,
    EngineError,
    KokoroServer,
)
from tomecast.speed import (
    SAMPLE,
    WARM_UP,
    WORDS_PER_MINUTE,
    Speeds,
    audio_minutes,
    audiobook_bytes,
    engine_speed,
    forget_speeds,
    known_speed,
    make_minutes,
    measure,
    pieces_bytes,
    probe,
    remember_speed,
    speed_key,
    spoken_words,
)


class FakeClock:
    """Stands in for the ``time`` module in :mod:`tomecast.speed`, so the speed test's timing
    is exactly what the engine says it took, however busy the computer is."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


class TimedEngine:
    """A voice on a graphics card that makes one second of audio per sentence and takes
    ``seconds`` to do it on ``clock``. With ``first_time``, the first time it sees a text it
    takes that long instead, as a card with a cold shader cache does: its driver compiles the
    shaders a new length of text needs. Without it, the shaders are already compiled."""

    backend = "vulkan"

    def __init__(self, seconds: float, clock: FakeClock, first_time: float | None = None) -> None:
        self.voice = "bf_emma"
        self.speed = 1.25
        self.seconds = seconds
        self.clock = clock
        self.first_time = seconds if first_time is None else first_time
        self.asked: list[tuple[str, str, float]] = []

    def took(self, text: str) -> float:
        """How long voicing ``text`` takes now (before it's added to ``asked``)."""
        seen = any(text == asked for asked, _, _ in self.asked)
        return self.seconds if seen else self.first_time

    def synthesize(self, text: str, output: Path) -> None:
        self.clock.now += self.took(text)
        self.asked.append((text, self.voice, self.speed))
        with wave.open(str(output), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes(
                b"".join(struct.pack("<h", int(8000 * math.sin(i / 9))) for i in range(24000))
            )


class ScheduledEngine(TimedEngine):
    """A :class:`TimedEngine` whose requests take ``times`` in turn (the warm-up first)."""

    def __init__(self, times: list[float], clock: FakeClock) -> None:
        super().__init__(0.05, clock)
        self.times = iter(times)

    def took(self, text: str) -> float:
        return next(self.times)


def test_the_speed_test_divides_audio_by_time_and_leaves_out_the_warm_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(speed_module, "time", clock)
    engine = TimedEngine(seconds=0.05, clock=clock)

    speedup = measure(engine)

    # Two sentences, one second of audio each, 0.05 s each: 20x real time. The clock is the
    # engine's, so a busy computer (which once made it 9.7x) can't change it.
    assert len(SAMPLE) == 2
    assert speedup == pytest.approx(20.0)
    # A card whose shaders are compiled costs what it did before #110: the warm-up and two
    # passes through the sample.
    assert [text for text, _, _ in engine.asked] == [WARM_UP, *SAMPLE, *SAMPLE]
    assert {(voice, speed) for _, voice, speed in engine.asked} == {("af_heart", 1.0)}
    assert (engine.voice, engine.speed) == ("bf_emma", 1.25)  # put back afterwards


def test_a_new_engines_first_use_of_each_sentence_isnt_timed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # #68: the first speed test on a graphics card stored 0.8x, and `tomecast scan` measured
    # 7.3x a few minutes later. A warm-up sentence isn't enough: each new length of text can
    # need shaders the driver hasn't compiled yet. Here every first use of a text takes 2 s
    # (a cold card) and every later one 0.05 s. The first pass through the sample runs at
    # 0.5x and the second at 20x: still speeding up, so a third pass is timed, which agrees.
    clock = FakeClock()
    monkeypatch.setattr(speed_module, "time", clock)
    engine = TimedEngine(seconds=0.05, clock=clock, first_time=2.0)

    assert measure(engine) == pytest.approx(20.0)
    assert [text for text, _, _ in engine.asked] == [WARM_UP, *SAMPLE, *SAMPLE, *SAMPLE]


def test_a_slow_first_pass_is_never_the_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    # #110: a pass the card spent compiling shaders read 1.9x, against 13 to 17x warm. Here
    # the first pass is slow for no reason the test can see (no new text): it's followed by
    # a much faster one, so it isn't what's kept, and nor is it if it's only a bit slower.
    clock = FakeClock()
    monkeypatch.setattr(speed_module, "time", clock)
    cold = ScheduledEngine([0.5, 1.0, 1.0, 0.05, 0.05, 0.05, 0.05], clock)
    assert measure(cold) == pytest.approx(20.0)
    assert len(cold.asked) == 7  # the warm-up and three passes

    a_bit_slower = ScheduledEngine([0.5, 0.08, 0.08, 0.05, 0.05], clock)
    assert measure(a_bit_slower) == pytest.approx(20.0)
    assert len(a_bit_slower.asked) == 5  # settled after two passes


def test_the_cpu_always_takes_two_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    # #110: the CPU compiles nothing, so its speed test costs what it did: the warm-up and two
    # passes, even when other programs' work makes the second much faster than the first
    # (2.6x, at a load average of 24). The faster is kept.
    clock = FakeClock()
    monkeypatch.setattr(speed_module, "time", clock)
    engine = ScheduledEngine([0.5, 0.5, 0.5, 0.05, 0.05], clock)
    engine.backend = "cpu"

    assert measure(engine) == pytest.approx(20.0)
    assert [text for text, _, _ in engine.asked] == [WARM_UP, *SAMPLE, *SAMPLE]


def test_a_pass_slowed_by_other_work_isnt_the_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Another program's work only ever slows a pass down, so of two settled passes the faster
    # is the closer to the engine's own speed.
    clock = FakeClock()
    monkeypatch.setattr(speed_module, "time", clock)
    engine = ScheduledEngine([0.05, 0.05, 0.05, 0.08, 0.08], clock)

    assert measure(engine) == pytest.approx(20.0)
    assert len(engine.asked) == 5


def test_an_engine_still_speeding_up_is_timed_until_it_settles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The second pass is still four times as fast as the first, so it may still have been
    # setting up too: the third pass (five times as fast again) says it was, and the fourth
    # agrees with the third.
    clock = FakeClock()
    monkeypatch.setattr(speed_module, "time", clock)
    engine = ScheduledEngine([2.0, 1.0, 1.0, 0.25, 0.25, 0.05, 0.05, 0.05, 0.05], clock)

    assert measure(engine) == pytest.approx(20.0)
    assert len(engine.asked) == 9


def test_the_speed_test_stops_after_four_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    # An engine that never settles (each pass three times as fast as the one before) isn't
    # timed for ever: after four passes the faster of the last two is the speed.
    clock = FakeClock()
    monkeypatch.setattr(speed_module, "time", clock)
    times = [1.0] + [seconds for seconds in (1.0, 1 / 3, 1 / 9, 1 / 27) for _ in SAMPLE]
    engine = ScheduledEngine([*times, 1 / 81, 1 / 81], clock)

    assert speed_module.MAX_PASSES == 4
    assert measure(engine) == pytest.approx(27.0)
    assert len(engine.asked) == 1 + 4 * len(SAMPLE)


def test_the_speed_test_keeps_a_voice_the_engine_changed_to_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The premium voice's engine hands over to Kokoro partway through the test (the card
    # failed) and changes its own voice. Putting the premium voice's name back would have
    # Kokoro refuse every piece after it, so that voice is kept; the speed is still put back.
    class TakesOver(TimedEngine):
        def synthesize(self, text: str, output: Path) -> None:
            if len(self.asked) == 2:
                self.voice = "am_michael"
            super().synthesize(text, output)

    clock = FakeClock()
    monkeypatch.setattr(speed_module, "time", clock)
    engine = TakesOver(seconds=0.05, clock=clock)
    engine.voice = "US_James"

    measure(engine)

    assert [voice for _, voice, _ in engine.asked] == ["af_heart"] * 2 + ["am_michael"] * 3
    assert (engine.voice, engine.speed) == ("am_michael", 1.25)


def test_a_speed_test_that_makes_no_audio_is_an_engine_error(tmp_path: Path) -> None:
    class Silent(TimedEngine):
        def synthesize(self, text: str, output: Path) -> None:
            output.write_bytes(b"not a wav")

    engine = Silent(0, FakeClock())
    with pytest.raises(EngineError, match="speed test"):
        measure(engine)
    assert (engine.voice, engine.speed) == ("bf_emma", 1.25)


def test_speeds_are_remembered_per_build_and_device(tmp_path: Path) -> None:
    root = tmp_path / "data"
    build = tmp_path / "build"
    build.mkdir()
    (build / ".tomecast-sha256").write_text("a" * 64)
    on_cpu = speed_key(build, backend="cpu", gpu_description="", threads=8)
    on_card = speed_key(build, backend="vulkan", gpu_description="NVIDIA RTX", threads=8)
    assert (
        len({on_cpu, on_card, speed_key(build, backend="cpu", gpu_description="", threads=4)}) == 3
    )
    (build / ".tomecast-sha256").write_text("b" * 64)  # a new build: measured again
    assert speed_key(build, backend="cpu", gpu_description="", threads=8) != on_cpu

    remember_speed(root, on_cpu, 4.567)
    remember_speed(root, on_card, 19.8)

    assert known_speed(root, on_cpu) == 4.57
    assert known_speed(root, on_card) == 19.8
    saved = json.loads((root / "speeds.json").read_text())
    assert saved["speeds"][on_cpu]["speedup"] == 4.57
    forget_speeds(root)  # `tomecast scan`
    assert known_speed(root, on_cpu) is None
    forget_speeds(root)  # nothing to forget is fine


def test_a_damaged_speeds_file_is_ignored(tmp_path: Path) -> None:
    (tmp_path / "speeds.json").write_text("{not json")
    assert known_speed(tmp_path, "anything") is None
    remember_speed(tmp_path, "key", 3.0)
    assert known_speed(tmp_path, "key") == 3.0


@pytest.fixture
def installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data folder with both engine builds (the fake server), eSpeak and the model."""
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    root = tmp_path / "data"
    for asset in (AUDIOCPP_CPU, AUDIOCPP_VULKAN, ESPEAK_NG):
        folder = build_folder(asset, root)
        folder.mkdir(parents=True)
        (folder / ".tomecast-sha256").write_text(asset.sha256 + "\n")
        if asset is not ESPEAK_NG:
            write_fake_server(folder / "audiocpp_server")
    model = root / KOKORO_Q8.path
    model.parent.mkdir(parents=True)
    model.write_bytes(b"model")
    return root


def _starts(tmp_path: Path) -> list[dict[str, object]]:
    log = tmp_path / "fake.log"
    events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return [event for event in events if event["event"] == "start"]


NVIDIA = "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU"
DEVICES = json.dumps(
    {"devices": [{"backend": "vulkan", "index": 0, "name": "Vulkan0", "description": NVIDIA,
                  "type": "gpu", "memory": {"free_bytes": 7 * 2**30, "total_bytes": 8 * 2**30}}]}
)  # fmt: skip


def test_the_probe_measures_the_cpu_and_the_card_once(
    tmp_path: Path, installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_DEVICES", DEVICES)

    first = probe(installed, gpu=True)

    assert first.cpu is not None and first.cpu > 0
    assert first.gpu is not None and first.gpu > 0
    assert first.gpu_description == NVIDIA
    backends = [event["config"]["backend"] for event in _starts(tmp_path)]  # type: ignore[index]
    assert backends == ["cpu", "vulkan"]
    cpu_build = Path(str(_starts(tmp_path)[0]["exe"])).parent
    assert cpu_build == build_folder(AUDIOCPP_CPU, installed)  # the CPU build, for the CPU

    assert probe(installed, gpu=True) == first  # remembered: no engine started again
    assert len(_starts(tmp_path)) == 2


def test_the_probe_reads_the_thread_count_once_and_says_which_it_used(
    tmp_path: Path, installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The charger is pulled while the probe runs: the count it read first is the one it
    # measures with, files the speed under, and tells the window (#53).
    counts = iter([8, 4, 4, 4])
    monkeypatch.setattr(speed_module, "default_threads", lambda: next(counts))
    monkeypatch.setattr(audiocpp, "default_threads", lambda: 4)
    monkeypatch.setenv("FAKE_DEVICES", DEVICES)

    found = probe(installed, gpu=True)

    assert found.cpu is not None and found.cpu_threads == 8
    assert found.gpu is not None
    configs = [start["config"] for start in _starts(tmp_path)]
    assert [c["backend"] for c in configs] == ["cpu", "vulkan"]  # type: ignore[index]
    assert [c["threads"] for c in configs] == [8, 8]  # type: ignore[index]  # the card's too
    saved = json.loads((installed / "speeds.json").read_text())["speeds"]
    assert sorted(key.split("/", 1)[1] for key in saved) == ["cpu/8 threads", f"vulkan/{NVIDIA}"]


def test_the_probe_leaves_out_a_card_that_doesnt_work(
    tmp_path: Path, installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_DEVICES", DEVICES)
    monkeypatch.setenv("FAKE_CRASH_VULKAN", "1")

    speeds = probe(installed, gpu=True)

    assert speeds.cpu is not None
    assert (speeds.gpu, speeds.gpu_description) == (None, "")


def test_the_probe_needs_nothing_downloaded_and_never_downloads(tmp_path: Path) -> None:
    assert probe(tmp_path / "data", gpu=True) == Speeds()
    assert not (tmp_path / "data").exists()


def test_the_probe_uses_the_card_builds_cpu_side_when_that_is_all_there_is(
    tmp_path: Path, installed: Path
) -> None:
    import shutil

    shutil.rmtree(installed / AUDIOCPP_CPU.path)

    speeds = probe(installed, gpu=False)

    assert speeds.cpu is not None and speeds.gpu is None
    start = _starts(tmp_path)[0]
    assert Path(str(start["exe"])).parent == build_folder(AUDIOCPP_VULKAN, installed)
    assert start["config"]["backend"] == "cpu"  # type: ignore[index]


def test_engine_speed_measures_on_the_running_engine_once(tmp_path: Path, installed: Path) -> None:
    told: list[str] = []
    with KokoroServer(installed, startup_timeout=20) as engine:
        first = engine_speed(installed, engine, measuring=lambda: told.append("measuring"))
        again = engine_speed(installed, engine, measuring=lambda: told.append("measuring"))

    assert first is not None and first == again
    assert told == ["measuring"]
    assert len(_starts(tmp_path)) == 1  # measured on the engine that was already running


def test_engine_speed_never_stops_a_conversion(tmp_path: Path, installed: Path) -> None:
    with KokoroServer(installed, startup_timeout=20) as engine:
        engine.close()  # the engine is gone: the speed test fails
        assert engine_speed(installed, engine) is None


# --- A cold shader cache (#110) ----------------------------------------------------------------

# How long the fake engine's cold card takes over a text the first time it voices it.
COMPILING = 1.0


def _fastest_cold_pass() -> float:
    """The fastest a pass through the sample could be on the fake engine's cold card, where each
    sentence takes :data:`COMPILING` the first time (it voices ``len(text) / 15`` s of audio)."""
    return sum(len(text) / 15 for text in SAMPLE) / (COMPILING * len(SAMPLE))


def test_the_window_remembers_a_cold_cards_warm_speed(
    tmp_path: Path, installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #110: the card's first speed test, with the driver's shader cache empty, read 1.9x against
    # 13 to 17x warm, and that number was remembered for the build. The window's start-up
    # probe now remembers a speed no pass that paid for compiling could reach.
    monkeypatch.setenv("FAKE_DEVICES", DEVICES)
    monkeypatch.setenv("FAKE_FIRST_DELAY", str(COMPILING))

    found = probe(installed, gpu=True)

    assert found.gpu is not None and found.gpu > _fastest_cold_pass()
    on_card = speed_key(build_folder(AUDIOCPP_VULKAN, installed), backend="vulkan",
                        gpu_description=NVIDIA, threads=audiocpp.default_threads())  # fmt: skip
    assert known_speed(installed, on_card) == found.gpu
    # The CPU has no shaders to compile: measured as before, with the warm-up and two passes.
    assert found.cpu is not None
    events = [json.loads(line) for line in (tmp_path / "fake.log").read_text().splitlines()]
    voiced = [e for e in events if e["event"] == "voiced"]
    assert [e["body"]["input"] for e in voiced if e["backend"] == "cpu"] == [
        WARM_UP,
        *SAMPLE,
        *SAMPLE,
    ]


def test_the_command_line_remembers_a_cold_cards_warm_speed(
    tmp_path: Path, installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The command line measures on the engine it has just started for the book.
    monkeypatch.setenv("FAKE_FIRST_DELAY", str(COMPILING))
    with KokoroServer(installed, backend="vulkan", device=0, startup_timeout=20) as engine:
        speedup = engine_speed(installed, engine)
        key = speed_module._key_of(engine)

    assert speedup is not None and speedup > _fastest_cold_pass()
    assert "/vulkan/" in key and known_speed(installed, key) == speedup


def test_the_premium_voices_speed_is_its_warm_one_under_its_own_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The premium voice measures with its own default voice and files its speed under its
    # speed_tag (its flow steps); a cold first pass is no more what's kept for it than for
    # Kokoro.
    class Premium(TimedEngine):
        MODEL_ID = "ming"
        speed_tag = "ming/flow=5-uniform"
        default_voice = "US_James"
        gpu_description = NVIDIA
        threads = 8

        def __init__(self, clock: FakeClock, build: Path) -> None:
            super().__init__(0.5, clock, first_time=20.0)
            self.executable = build / "audiocpp_server"

    clock = FakeClock()
    monkeypatch.setattr(speed_module, "time", clock)
    build = tmp_path / "build"
    build.mkdir()
    (build / ".tomecast-sha256").write_text("c" * 64)
    engine = Premium(clock, build)

    speedup = engine_speed(tmp_path / "data", engine)  # type: ignore[arg-type]

    assert speedup == pytest.approx(2.0)  # 1 s of audio per 0.5 s, not 1 s per 20 s
    key = speed_key(build, backend="vulkan", gpu_description=NVIDIA, threads=8)
    assert known_speed(tmp_path / "data", f"{key}/ming/flow=5-uniform") == speedup
    assert {voice for _, voice, _ in engine.asked} == {"US_James"}


def test_the_estimates() -> None:
    hour = WORDS_PER_MINUTE * 60
    assert audio_minutes(hour) == 60
    assert audio_minutes(hour, speed=2.0) == 30
    assert make_minutes(hour, 1.0, 4.0) == 15
    # Making it stops getting quicker at 1.5x: faster than that is a quick time-stretch.
    assert make_minutes(hour, 3.0, 4.0) == make_minutes(hour, 1.5, 4.0) == 10
    assert make_minutes(hour, 1.0, 0) == 0


def test_the_disk_space_estimates() -> None:
    hour = WORDS_PER_MINUTE * 60
    # The voiced pieces are 16-bit mono WAVs: Kokoro's 24 kHz is 172.8 MB an hour.
    assert pieces_bytes(hour, 1.0) == 24_000 * 2 * 3600
    # Kokoro speaks at 1.5x at most; the rest is a time-stretch when the book is made.
    assert pieces_bytes(hour, 3.0) == pieces_bytes(hour, 1.5) == 24_000 * 2 * 2400
    # The premium voice's are 44.1 kHz, and always spoken at 1.0.
    assert pieces_bytes(hour, 1.0, premium=True) == pieces_bytes(hour, 2.0, premium=True)
    assert pieces_bytes(hour, 1.0, premium=True) == 44_100 * 2 * 3600
    # The audiobook is 64 kbps, M4B or MP3: 28.8 MB an hour, at the speed it's played.
    assert audiobook_bytes(hour, 1.0) == 28_800_000
    assert audiobook_bytes(hour, 2.0) == 14_400_000


def test_unspaced_scripts_count_each_character_as_a_word() -> None:
    assert spoken_words("It was a dark night.") == 5
    assert spoken_words("學而時習之，不亦說乎？") == 9  # not 1
    assert spoken_words("Chapter 1 學而第一") == 6
    assert spoken_words("ひらがなとカタカナ") == 9
    assert spoken_words("안녕하세요 세계") == 2  # Korean has spaces between words


def test_the_speed_test_sentences_fit_in_one_request() -> None:
    assert all(len(text) <= audiocpp.MAX_CHARS for text in (WARM_UP, *SAMPLE))


# --- After the review: failed measurements, time limits, the card switched off ---------------


def test_a_card_that_fails_the_speed_test_isnt_started_again_on_every_launch(
    tmp_path: Path, installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_DEVICES", DEVICES)
    monkeypatch.setenv("FAKE_CRASH_VULKAN", "1")

    for _ in range(3):  # three window launches
        assert probe(installed, gpu=True).gpu is None

    on_card = [s for s in _starts(tmp_path) if s["config"]["backend"] == "vulkan"]  # type: ignore[index]
    assert len(on_card) == 1  # remembered as failed: tried again in a few days, or on `scan`
    forget_speeds(installed)
    probe(installed, gpu=True)
    on_card = [s for s in _starts(tmp_path) if s["config"]["backend"] == "vulkan"]  # type: ignore[index]
    assert len(on_card) == 2


def test_a_failed_measurement_is_tried_again_after_a_few_days(
    tmp_path: Path, installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CRASH", "1")
    assert probe(installed, gpu=False).cpu is None
    monkeypatch.delenv("FAKE_CRASH")
    assert probe(installed, gpu=False).cpu is None  # not yet

    later = time.time() + (FAILURE_DAYS + 0.1) * 86400
    monkeypatch.setattr("time.time", lambda: later)
    assert probe(installed, gpu=False).cpu is not None


def test_the_probe_gives_a_hung_engine_short_time_limits(
    tmp_path: Path, installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_DELAY", "30")  # every request hangs
    monkeypatch.setattr(speed_module, "PROBE_REQUEST_TIMEOUT", 0.5)
    started = time.monotonic()

    assert probe(installed, gpu=False).cpu is None

    assert time.monotonic() - started < 10
    assert speed_module.PROBE_STARTUP_TIMEOUT <= 30 and speed_module.PROBE_REQUEST_TIMEOUT <= 30


def test_the_probe_never_restarts_an_engine_it_closes_straight_after(
    tmp_path: Path, installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The window's speed test runs its own engine and closes it at once. A request that runs
    # out of time used to restart it first (a wasted start, up to 30 s, and on the card the
    # model loaded again), and that start's own failure could become the reason remembered.
    monkeypatch.setenv("FAKE_SLOW_FIRST", "30")
    monkeypatch.setattr(speed_module, "PROBE_REQUEST_TIMEOUT", 0.5)

    assert probe(installed, gpu=False).cpu is None

    assert len(_starts(tmp_path)) == 1
    reason = json.dumps(json.loads((installed / "speeds.json").read_text())["speeds"])
    assert "took more than 1 second" in reason


def test_a_probe_stopped_by_the_user_records_nothing(
    tmp_path: Path, installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_START_DELAY", "30")
    stop_at = time.monotonic() + 0.5

    with pytest.raises(Cancelled):
        probe(installed, gpu=False, cancelled=lambda: time.monotonic() > stop_at)

    assert not (installed / "speeds.json").exists()


def test_without_the_card_the_probe_never_touches_it(
    tmp_path: Path, installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed: list[object] = []

    def list_devices(executable: object) -> list[object]:
        listed.append(executable)
        return []

    monkeypatch.setattr(speed_module, "list_devices", list_devices)

    probe(installed, gpu=False)

    assert listed == []
    assert all(s["config"]["backend"] == "cpu" for s in _starts(tmp_path))  # type: ignore[index]


def test_engine_speed_remembers_a_failure_too(tmp_path: Path, installed: Path) -> None:
    with KokoroServer(installed, startup_timeout=20) as engine:
        engine.close()
        assert engine_speed(installed, engine) is None
        told: list[str] = []
        assert engine_speed(installed, engine, measuring=lambda: told.append("x")) is None
        assert told == []  # not measured again


def test_a_speed_test_that_runs_out_of_time_leaves_a_fresh_engine_for_the_book(
    tmp_path: Path, installed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tomecast.book import Book, Chapter
    from tomecast.convert import convert_book

    # The speed test's first sentence takes 30 s on the first engine (a busy computer), which
    # can't cancel it and would answer the book "busy" (seen on the 3090 desktop).
    monkeypatch.setenv("FAKE_SLOW_FIRST", "30")
    monkeypatch.setenv("FAKE_SLOW_STARTS", "1")
    paragraphs = ("The Gift of the Magi", "One dollar and eighty-seven cents.")
    book = Book("Magi", ("O. Henry",), "en", (Chapter("One", paragraphs),))
    with KokoroServer(installed, startup_timeout=20, request_timeout=5) as engine:
        assert engine_speed(installed, engine) is None
        convert_book(book, engine, tmp_path / "book.m4b", workdir=tmp_path / "work")

    assert (tmp_path / "book.m4b").stat().st_size > 0
    voiced = [
        json.loads(line)["body"]["input"]
        for line in (tmp_path / "fake.log").read_text().splitlines()
        if '"event": "voiced"' in line
    ]
    assert WARM_UP not in voiced  # tried once only: the test is optional
    assert all(paragraph in voiced for paragraph in paragraphs)  # every sentence spoken
    assert len(_starts(tmp_path)) == 2  # one fresh engine, for the book
    reason = json.loads((installed / "speeds.json").read_text())["speeds"]
    assert "took more than 5 seconds" in json.dumps(reason)  # and the failure is remembered
    told: list[str] = []
    with KokoroServer(installed, startup_timeout=20) as engine:
        assert engine_speed(installed, engine, measuring=lambda: told.append("x")) is None
    assert told == []  # not tried again at once


def test_a_failed_measurement_dated_in_the_future_has_expired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = time.time()
    monkeypatch.setattr("time.time", lambda: now + 10 * 365 * 86400)  # the clock was years ahead
    speed_module.remember_failure(tmp_path, "build/vulkan/card", "it crashed")
    monkeypatch.setattr("time.time", lambda: now)  # put right

    assert not speed_module.failed_recently(tmp_path, "build/vulkan/card")  # measured again


def test_a_listened_back_voice_takes_longer_than_its_speed_test_says() -> None:
    """The premium voice's pieces are listened back to (speech recognition on the CPU, and
    pieces with words left out voiced again), which the speed test leaves out."""
    hour = WORDS_PER_MINUTE * 60
    plain = make_minutes(hour, 1.0, 3.0, voice_speed=1.0)
    assert plain == 20
    checked = make_minutes(hour, 1.0, 3.0, voice_speed=1.0, listen_back=True)
    assert checked == pytest.approx(20 * speed_module.LISTEN_BACK_OVERHEAD)
    # Measured on an RTX 3090: whole books took 1.5 to 2.1 times the speed test's time.
    assert 1.5 <= speed_module.LISTEN_BACK_OVERHEAD <= 2.1
    # Without the check (Kokoro), nothing changes.
    assert make_minutes(hour, 1.0, 4.0, listen_back=False) == make_minutes(hour, 1.0, 4.0) == 15
    assert make_minutes(hour, 1.0, 0, listen_back=True) == 0


def test_remembered_speeds_are_read_without_measuring(tmp_path: Path) -> None:
    card = "15b722d269f8/vulkan/NVIDIA GeForce RTX 3090"
    speed_module.remember_speed(tmp_path, f"{card}/ming/flow=5-uniform", 2.96)
    speed_module.remember_failure(
        tmp_path, "fa69068a2d37/cpu/8 threads", "couldn't reach the voice engine: timed out"
    )
    (tmp_path / "speeds.json").write_text(
        (tmp_path / "speeds.json").read_text().replace('"speeds": {', '"speeds": {"odd": [], ')
    )

    kept = speed_module.remembered(tmp_path)

    assert [entry.key for entry in kept] == [
        f"{card}/ming/flow=5-uniform",
        "fa69068a2d37/cpu/8 threads",
    ]
    assert kept[0].speedup == 2.96 and kept[0].measured and kept[0].failed_at is None
    assert kept[1].speedup is None
    assert kept[1].reason == "couldn't reach the voice engine: timed out"
    assert kept[1].held_back  # just failed: not tried again for a few days
    assert speed_module.remembered(tmp_path / "nothing-here") == []


def test_a_long_engine_failure_keeps_what_went_wrong(tmp_path: Path) -> None:
    """An engine's error is one line saying what went wrong, then the last 20 lines of its log.
    Keeping only the end of it kept only the log, so the doctor showed audio.cpp's start-up
    lines (its note that it's made for CUDA) as the reason, never "stopped while starting"."""
    log = "\n".join(
        f"audio.cpp is optimized for CUDA. The cpu server backend is intended for portability "
        f"and testing ({line})"
        for line in range(20)
    )
    reason = f"the voice engine stopped while starting:\n{log}"
    assert len(reason) > 2000
    speed_module.remember_failure(tmp_path, "build/vulkan/card", reason)

    [kept] = speed_module.remembered(tmp_path)

    assert kept.why == "the voice engine stopped while starting"
    assert kept.reason.startswith("the voice engine stopped while starting:\n")
    assert kept.reason.endswith("testing (19)")  # the log's last lines are kept too
    assert len(kept.reason) < 1000


def test_the_reason_drops_its_lead_in_to_the_log(tmp_path: Path) -> None:
    for reason, why in [
        (
            "the voice engine keeps crashing. Its log:\nline 1\nline 2",
            "the voice engine keeps crashing.",
        ),
        (
            "the voice engine didn't start within 30s:\naudio.cpp is optimized for CUDA",
            "the voice engine didn't start within 30s",
        ),
        (
            "couldn't reach the voice engine: timed out",
            "couldn't reach the voice engine: timed out",
        ),
        ("x" * 900, "x" * 300),
        ("", ""),
    ]:
        speed_module.remember_failure(tmp_path, "key", reason)
        [kept] = speed_module.remembered(tmp_path)
        assert kept.why == why


def test_remembered_leaves_out_a_time_it_cant_show(tmp_path: Path) -> None:
    """A damaged or hand-edited speeds.json mustn't crash the doctor: entries it can't read
    are left out (Tomecast only ever writes the time now)."""
    (tmp_path / "speeds.json").write_text(
        '{"format": 1, "speeds": {'
        '"a/cpu/8 threads": {"failed_at": NaN, "reason": "x"}, '
        '"b/cpu/8 threads": {"failed_at": 1e300, "reason": "x"}, '
        '"c/cpu/8 threads": {"failed_at": 1e20, "reason": "x"}, '
        '"d/cpu/8 threads": {"failed_at": -1e20, "reason": "x"}, '
        '"e/cpu/8 threads": {"speedup": Infinity}, '
        '"f/cpu/8 threads": {"speedup": NaN}, '
        '"g/cpu/8 threads": {"failed_at": 1797758025, "reason": "timed out"}}}'
    )

    kept = speed_module.remembered(tmp_path)

    assert [entry.key for entry in kept] == ["g/cpu/8 threads"]


def test_a_speeds_key_in_plain_words() -> None:
    describe = speed_module.describe_key
    assert describe("fa69068a2d37/cpu/8 threads") == (
        "Kokoro on the CPU with 8 threads, engine build fa69068a2d37"
    )
    assert describe("15b722d269f8/vulkan/NVIDIA GeForce RTX 3090/ming/flow=5-uniform") == (
        "the premium voice (flow=5-uniform) on NVIDIA GeForce RTX 3090, engine build 15b722d269f8"
    )
