"""How fast this computer voices, and the time estimates made from it.

A short speed test (:func:`measure`, a few seconds) voices a fixed passage and divides the
seconds of audio by the seconds it took: "4.7x real time". The result is kept in
``speeds.json`` in the data folder, once per engine build and device, so it is measured again
only when the engine build changes, on a new device, or after ``tomecast scan`` forgets them
all. The command line measures on the engine it has just started for a book; the window
measures in the background at start-up (:func:`probe`).

The estimates (:func:`audio_minutes`, :func:`make_minutes`) are the same everywhere: the
window's chapter summary, its drop screen, and the command line before converting.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal, Protocol

from tomecast import __version__
from tomecast.audio import wav_info
from tomecast.book import Book, Chapter
from tomecast.downloads import (
    FAILURE_DAYS,
    Cancelled,
    IsCancelled,
    build_in_use,
    build_sha256,
    local_path,
    recent,
)
from tomecast.engines import ming
from tomecast.engines.audiocpp import (
    AUDIOCPP_CPU,
    AUDIOCPP_VULKAN,
    DEFAULT_VOICE,
    ESPEAK_NG,
    EXECUTABLE,
    KOKORO_Q8,
    EngineError,
    GpuOutOfMemory,
    KokoroServer,
    WhenSlow,
    default_threads,
    split_speed,
)
from tomecast.engines.audiocpp import SAMPLE_RATE as KOKORO_SAMPLE_RATE
from tomecast.engines.ming import SAMPLE_RATE as MING_SAMPLE_RATE
from tomecast.hardware import GpuDevice, list_devices, pick_device

# Narration speed used for estimates (Kokoro at speed 1.0 reads about this fast).
WORDS_PER_MINUTE = 158

_SPEEDS = "speeds.json"
# From Alice's Adventures in Wonderland (1865, public domain). The first sentence warms the
# engine up and isn't timed; then each pass through the sample (about 15 s of audio) is. A new
# engine's first requests set things up: on a graphics card, the driver compiles the engine's
# shaders the first time each one is used, and each new length of text can need new ones.
# With a cold shader cache (the first run on a card), the first pass on the NVIDIA card here
# was voiced at 1.5 to 1.8x real time and the second at 15 to 19x (#68, #110), so a first
# pass is never the speed on its own: see :func:`measure`.
WARM_UP = "Alice was beginning to get very tired of sitting by her sister on the bank."
SAMPLE = (
    "So she was considering in her own mind, as well as she could, whether the pleasure of "
    "making a daisy-chain would be worth the trouble of getting up and picking the daisies.",
    "Suddenly a White Rabbit with pink eyes ran close by her.",
)
# On a graphics card, a pass at least this many times as fast as the one before it means the
# card was still setting up during that one, so another pass is timed. With a cold shader
# cache, the NVIDIA card's second pass was 9 to 11x as fast as its first; back-to-back passes
# of a warm card differed by 1.2x at most, with the load average at 15 to 20 (#110). A CPU
# has nothing to compile, and its passes can differ by more than this when other programs'
# work comes and goes (2.6x at a load average of 24), so it always stops after two.
STILL_SPEEDING_UP = 2.0
# Timed passes through the sample at most: two, unless a card is still speeding up.
MAX_PASSES = 4


class Tunable(Protocol):
    """An engine whose voice and speed can be changed between requests (as audio.cpp's)."""

    voice: str
    speed: float

    def synthesize(self, text: str, output: Path) -> None: ...


@dataclass(frozen=True, slots=True)
class Speeds:
    """What :func:`probe` found: how many times real time, on the CPU and on the graphics card."""

    cpu: float | None = None
    gpu: float | None = None
    gpu_description: str = ""  # the card the GPU speed was measured on
    # The CPU threads the CPU speed was measured with (0: not said). Read once by the probe,
    # so a charger pulled meanwhile doesn't file the speed under the new count.
    cpu_threads: int = 0


# --- Estimates ------------------------------------------------------------------------------


def word_count(chapter: Chapter) -> int:
    """Words in the chapter's text (the title isn't counted)."""
    return sum(len(paragraph.split()) for paragraph in chapter.paragraphs)


def words_in(book: Book, chapters: Sequence[int]) -> int:
    """Words in the chosen chapters of ``book``."""
    return sum(word_count(book.chapters[index]) for index in chapters)


def audio_minutes(words: int, speed: float = 1.0) -> float:
    """How long the audiobook of ``words`` will be at the speaking speed ``speed``."""
    return words / WORDS_PER_MINUTE / speed


# How much longer a book takes than the speed test's speed says, for a voice whose pieces are
# listened back to for skipped words (the premium voice: ``engine.listen_back``). The speed test
# times long sentences voiced once. A book's pieces are also heard by the speech recogniser on
# the CPU, pieces with words left out are voiced again (14 to 26% more requests), and short
# pieces are voiced more slowly (2.0x real time under 60 characters, against 2.6 to 2.8x over
# 120). Measured with Ming (UK_George, 5 flow steps) on an RTX 3090 whose speed test read
# 3.0x, at a load average of 50 to 100 (2026-12-20): The Gift of the Magi's 155 pieces took
# 524 s for 748 s of audio (1.43x, 2.1 times the speed test's time) in one run and 389 s
# (1.92x, 1.56 times) in another, and two Sherlock Holmes stories' 1,231 pieces took 3,302 s
# for 6,554 s (1.98x, 1.5 times). 1.75 is a middle value, not an upper bound: the slower Magi
# run's pieces took longer than it allows. Without it the estimates promised 4 and 40 min, and
# the books took 7 to 10.6 min and 58 min; with it, 8 and 71 min, so a book can still take
# longer than promised. (Start-up and packaging, about 2 min for that slower Magi run, are in
# no estimate.)
LISTEN_BACK_OVERHEAD = 1.75


def make_minutes(
    words: int,
    speed: float,
    speedup: float,
    *,
    voice_speed: float | None = None,
    listen_back: bool = False,
) -> float:
    """How long voicing ``words`` takes at ``speedup`` times real time. ``speedup`` is measured on
    the voice's own audio, so what counts is the voice's own speed: ``voice_speed`` if given
    (the premium voice's is always 1.0), else Kokoro's, which stops at 1.5x (the time-stretch
    on top is quick). ``listen_back``: the voice's pieces are listened back to for skipped
    words and ``speedup`` is the speed test's, which leaves that out, so the time is
    :data:`LISTEN_BACK_OVERHEAD` times as long."""
    own = split_speed(speed)[0] if voice_speed is None else voice_speed
    voiced = words / WORDS_PER_MINUTE / own
    minutes = voiced / speedup if speedup > 0 else 0.0
    return minutes * LISTEN_BACK_OVERHEAD if listen_back else minutes


# Chinese and Japanese characters, written without spaces between words (Hangul has spaces).
_UNSPACED = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def spoken_words(text: str) -> int:
    """Words in ``text`` for the disk-space estimate: those between spaces, but each Chinese
    or Japanese character counts as one, since they're written without spaces ("學而時習之"
    is five, not one). Kokoro's Chinese voice says about 130 of them a minute (the 36 that
    open the Analects took 17 s), close to :data:`WORDS_PER_MINUTE`."""
    unspaced = len(_UNSPACED.findall(text))
    if not unspaced:
        return len(text.split())
    return unspaced + sum(1 for word in text.split() if not _UNSPACED.search(word))


# The audiobook's bit rate, M4B or MP3 (64 kbps, see tomecast.packaging), in bytes a second.
AUDIOBOOK_BYTES_PER_SECOND = 64_000 // 8


def pieces_bytes(words: int, speed: float, *, premium: bool = False) -> int:
    """About how much disk the voiced pieces of ``words`` take in the work folder: 16-bit mono
    WAVs at the voice's own rate, 24 kHz for Kokoro (about 170 MB an hour of audio) and 44.1
    kHz for the premium voice (about 320 MB). They're spoken at the voice's own speed
    (Kokoro's stops at 1.5x, and the premium voice's is always 1.0): the rest of ``speed`` is
    a time-stretch, done when the audiobook is made."""
    rate, own = (MING_SAMPLE_RATE, 1.0) if premium else (KOKORO_SAMPLE_RATE, split_speed(speed)[0])
    return round(audio_minutes(words, own) * 60 * rate * 2)


def audiobook_bytes(words: int, speed: float) -> int:
    """About how big the audiobook of ``words`` is at the speaking speed ``speed`` (about 29 MB
    an hour)."""
    return round(audio_minutes(words, speed) * 60 * AUDIOBOOK_BYTES_PER_SECOND)


# --- Measuring --------------------------------------------------------------------------------


def measure(engine: Tunable) -> float:
    """Voice the sample on ``engine`` (already started) and return how many times real time
    it voices. After the warm-up sentence (see :data:`WARM_UP`), which isn't timed, each pass
    through the sample is, and the faster of the last two passes is the speed. On a graphics
    card, passes go on until one is less than :data:`STILL_SPEEDING_UP` times as fast as the
    one before it (at most :data:`MAX_PASSES`), so a pass the card spent compiling shaders
    (a cold shader cache) is followed by two that didn't, and is never the speed. Anything
    else that slows a pass, such as another program's work, only makes it slower, so the
    faster of two passes is the closer to the engine's own speed. The CPU always takes two
    passes (about 7 s at 4.6x), as does a card whose shaders are compiled (2 to 3 s); a cold
    card takes a third (about 30 s in all, almost all of it the warm-up sentence).

    Uses the default voice at speed 1.0, and puts the engine's own voice and speed back
    afterwards: the voice only if the engine is still using the one the test gave it. If the
    engine changed voice itself partway (Kokoro took over from the premium voice when the card
    failed), the new voice is its own, and the premium voice's name would be no use to Kokoro.

    Raises:
        EngineError: if the engine fails, or made no audio.
    """
    voice, speed = engine.voice, engine.speed
    # Another voice's engine (Ming) measures with its own default voice.
    testing = getattr(engine, "default_voice", DEFAULT_VOICE)
    engine.voice, engine.speed = testing, 1.0
    try:
        with tempfile.TemporaryDirectory(prefix="tomecast-speed-") as tmp:
            folder = Path(tmp)
            engine.synthesize(WARM_UP, folder / "warm-up.wav")
            passes = [_timed_pass(engine, folder)]
            while len(passes) < MAX_PASSES:
                passes.append(_timed_pass(engine, folder))
                if getattr(engine, "backend", "") == "cpu":
                    break  # nothing to compile on a CPU (see STILL_SPEEDING_UP)
                if passes[-1] < STILL_SPEEDING_UP * passes[-2]:
                    break  # the card has settled
    except (OSError, wave.Error, EOFError) as error:
        raise EngineError(f"the speed test failed: {error}") from error
    finally:
        if engine.voice == testing:  # else the engine changed voice itself (see above)
            engine.voice = voice
        engine.speed = speed
    return max(passes[-2:])


def _timed_pass(engine: Tunable, folder: Path) -> float:
    """Voice the sample once on ``engine`` and return how many times real time that was."""
    audio = 0.0
    started = time.monotonic()
    for index, text in enumerate(SAMPLE):
        wav = folder / f"{index}.wav"
        engine.synthesize(text, wav)
        audio += wav_info(wav).seconds
    taken = time.monotonic() - started
    if audio <= 0 or taken <= 0:
        raise EngineError("the speed test made no audio")
    return audio / taken


def speed_key(
    build: Path, *, backend: Literal["cpu", "vulkan"], gpu_description: str, threads: int
) -> str:
    """What a speed belongs to: the engine build (its folder), and the CPU with this many
    threads or the graphics card."""
    sha = build_sha256(build) or "unknown"
    device = f"vulkan/{gpu_description}" if backend == "vulkan" else f"cpu/{threads} threads"
    return f"{sha[:12]}/{device}"


def known_speed(root: Path, key: str) -> float | None:
    """The speed measured for ``key``, if it has been."""
    entry = _load(root).get(key)
    value = entry.get("speedup") if isinstance(entry, dict) else None
    return float(value) if isinstance(value, int | float) and value > 0 else None


def failed_recently(root: Path, key: str) -> bool:
    """True if the speed test for ``key`` failed less than :data:`FAILURE_DAYS` days ago, so
    it isn't tried again yet (a card that crashes isn't started on every launch)."""
    entry = _load(root).get(key)
    when = entry.get("failed_at") if isinstance(entry, dict) else None
    return isinstance(when, int | float) and recent(when)  # a future time counts as expired


# How an engine's error leads in to its log lines (see :class:`Remembered`'s ``why``).
_LOG_LEAD_INS = ("Its log:", "Its last lines of output:")


@dataclass(frozen=True, slots=True)
class Remembered:
    """A speed (or a failed speed test) kept in ``speeds.json``: see :func:`remembered`."""

    key: str
    speedup: float | None = None  # times real time, if it was measured
    measured: str = ""  # the day it was measured ("2026-12-20")
    failed_at: float | None = None  # when the speed test failed (seconds since 1970)
    reason: str = ""  # why it failed

    @property
    def held_back(self) -> bool:
        """The speed test failed recently, so it isn't tried again yet."""
        return self.failed_at is not None and recent(self.failed_at)

    @property
    def why(self) -> str:
        """Why the speed test failed, in one line: the reason's first line, without the lead-in
        to the engine's log after it ("Its log:", or a closing colon). The log lines are left
        in ``speeds.json``: they're the engine's last words, which may have nothing to do with
        what went wrong (audio.cpp's note that it's made for CUDA, say)."""
        first = self.reason.strip().partition("\n")[0].strip()
        shown = first
        for lead_in in _LOG_LEAD_INS:
            shown = shown.removesuffix(lead_in).rstrip()
        return shown.removesuffix(":").rstrip() or first


def remembered(root: Path) -> list[Remembered]:
    """Every speed and failed speed test kept in ``speeds.json``, sorted by key, read without
    measuring anything (for ``tomecast doctor``). Entries it can't read are left out."""
    found: list[Remembered] = []
    for key, entry in sorted(_load(root).items()):
        if not isinstance(entry, dict):
            continue
        speedup, when, reason = entry.get("speedup"), entry.get("failed_at"), entry.get("reason")
        if isinstance(speedup, int | float) and math.isfinite(speedup) and speedup > 0:
            measured = entry.get("measured")
            found.append(
                Remembered(
                    key, float(speedup), measured=measured if isinstance(measured, str) else ""
                )
            )
        elif isinstance(when, int | float) and _a_time(when):
            found.append(
                Remembered(
                    key, failed_at=float(when), reason=reason if isinstance(reason, str) else ""
                )
            )
    return found


def _a_time(when: float) -> bool:
    """``when`` (seconds since 1970, from ``speeds.json``) is a time this computer can show as
    a date, and so is :data:`~tomecast.downloads.FAILURE_DAYS` days later. Tomecast only
    writes the time now; a damaged or hand-edited file may hold NaN or 1e300, and the doctor
    must not crash on it."""
    try:
        datetime.fromtimestamp(when)
        datetime.fromtimestamp(when + FAILURE_DAYS * 86400)
    except (OverflowError, ValueError, OSError):
        return False
    return True


def describe_key(key: str) -> str:
    """A speed's key in plain words: ``"15b722d269f8/vulkan/NVIDIA GeForce RTX 3090/ming/
    flow=5-uniform"`` -> ``"the premium voice (flow=5-uniform) on NVIDIA GeForce RTX 3090,
    engine build 15b722d269f8"``, ``"…/cpu/8 threads"`` -> ``"Kokoro on the CPU with 8
    threads, engine build …"``."""
    build, _, rest = key.partition("/")
    voice = "Kokoro"
    head, found, tail = rest.partition(f"/{ming.MODEL_ID}/")
    if found:  # its speed_tag: the model and its flow steps
        rest, voice = head, f"the premium voice ({tail})"
    if rest.startswith("cpu/"):
        device = f"the CPU with {rest.removeprefix('cpu/')}"
    elif rest.startswith("vulkan/"):
        device = rest.removeprefix("vulkan/") or "the graphics card"
    else:
        device = rest or "an unknown device"
    return f"{voice} on {device}, engine build {build}"


def remember_speed(root: Path, key: str, speedup: float) -> None:
    speeds = _load(root)
    speeds[key] = {
        "speedup": round(speedup, 2),
        "measured": date.today().isoformat(),
        "tomecast": __version__,
    }
    _save(root, speeds)


def remember_failure(root: Path, key: str, reason: str) -> None:
    """The speed test for ``key`` failed: don't try it again for a few days. The reason is
    kept as :func:`_kept_reason` shortens it: its first line, which says what went wrong, and
    the end of the engine's log after it."""
    speeds = _load(root)
    speeds[key] = {
        "failed_at": round(time.time()),
        "reason": _kept_reason(reason),
        "tomecast": __version__,
    }
    _save(root, speeds)


# How much of a failed speed test's reason is kept: the first line (what went wrong, "the voice
# engine stopped while starting:") and the end of what follows it (the engine's log).
_REASON_FIRST_LINE = 300
_REASON_LOG = 500


def _kept_reason(reason: str) -> str:
    """``reason`` short enough to keep, never losing its first line. An engine's error is one
    line saying what went wrong, then the last 20 lines of its log; keeping only the end of
    the whole would keep only the log, and ``tomecast doctor`` would show that as the reason."""
    first, newline, rest = reason.strip().partition("\n")
    first = first.strip()[:_REASON_FIRST_LINE]
    rest = rest.strip()[-_REASON_LOG:]
    return f"{first}\n{rest}" if newline and rest else first


def forget_speeds(root: Path) -> None:
    """Forget every measured speed (and failed speed test), so each is measured again
    (``tomecast scan``)."""
    (root / _SPEEDS).unlink(missing_ok=True)


def engine_speed(
    root: Path, engine: KokoroServer, *, measuring: Callable[[], None] | None = None
) -> float | None:
    """How many times real time ``engine`` (already started) voices, on the build and device
    it uses: the speed measured before, or measured now on it (``measuring`` is called first).
    ``None`` if the speed test failed (now, or recently); that never stops a conversion.

    If the engine changes what it runs on during the test, so its speed belongs under another
    key, the mixed measurement is thrown away and nothing is remembered for what it ran on
    first; the result is the speed of what it runs on now, known or measured now. That
    happens when the graphics card runs out of memory and the engine carries on on the CPU
    (:class:`~tomecast.engines.audiocpp.AutoKokoro`; another program was using the card's
    memory, and the card isn't broken), and when the card fails under the premium voice and
    Kokoro takes over (:class:`~tomecast.engines.ming.AutoMing`), on the card or the CPU.

    A request that runs out of time (a busy or slow computer) ends the test at once, and the
    failure is remembered. The engine is left fresh and idle, so the book starts on it as if
    there had been no test (:meth:`~tomecast.engines.audiocpp.KokoroServer._request_with_recovery`);
    it's never left busy with the speed test's sentence."""
    announced = False
    for _attempt in range(2):  # a second time only after the engine has moved
        key = _key_of(engine)
        if (known := known_speed(root, key)) is not None:
            return known
        if failed_recently(root, key):
            return None
        if measuring and not announced:
            measuring()
            announced = True
        try:
            # As remembered, so every run shows the same. The book goes on with this engine.
            value = round(_measure_once(engine, "restart"), 2)
        except EngineError as error:
            if _key_of(engine) == key and not isinstance(error, GpuOutOfMemory):
                remember_failure(root, key, str(error))
            return None
        if _key_of(engine) == key:
            remember_speed(root, key, value)
            return value
    return None


def _measure_once(engine: KokoroServer, when_slow: WhenSlow) -> float:
    """:func:`measure`, but a request that runs out of time isn't sent again on a fresh
    engine: the test is optional, and the book shouldn't wait for it twice. ``when_slow`` is
    "restart" for an engine a book goes on with (it's left fresh and idle), and "stop" for
    one that is closed straight after (no start is wasted on it)."""
    engine.when_slow = when_slow
    try:
        return measure(engine)
    finally:
        engine.when_slow = "again"


def known_card_speed(root: Path, engine: KokoroServer) -> float | None:
    """The speed measured before for ``engine`` as it runs now on the graphics card (its
    build, card and voice model), if it has been. For the new estimate once Kokoro has taken
    over from the premium voice on the card."""
    return known_speed(root, _key_of(engine))


def known_cpu_speed(root: Path, engine: KokoroServer) -> float | None:
    """The speed measured before on the CPU for ``engine``'s build, or else for the CPU build
    (the same code: a CPU run hides the card from the graphics-card build), with the engine's
    threads. ``None`` if neither has been measured. For the new estimate once the graphics
    card has run out of memory partway through a book."""
    for build in (engine.executable.parent, build_in_use(AUDIOCPP_CPU, root)):
        if build is not None:
            key = speed_key(build, backend="cpu", gpu_description="", threads=engine.threads)
            key += _model_suffix(engine)
            if (known := known_speed(root, key)) is not None:
                return known
    return None


def _key_of(engine: KokoroServer) -> str:
    key = speed_key(
        engine.executable.parent,
        backend="vulkan" if engine.backend == "vulkan" else "cpu",
        gpu_description=getattr(engine, "gpu_description", ""),
        threads=engine.threads,
    )
    return key + _model_suffix(engine)


def _model_suffix(engine: KokoroServer) -> str:
    """``""`` for Kokoro (so its keys are as before); for another voice, which has speeds of
    its own on the same build and device, its ``speed_tag`` if it has one, else its model:
    ``"/ming/flow=5-uniform"``. The premium voice's tag holds its flow steps, which change its
    speed on the same build (about 1.7x), so a speed measured with other steps isn't used."""
    model = getattr(engine, "MODEL_ID", KokoroServer.MODEL_ID)
    if model == KokoroServer.MODEL_ID:
        return ""
    return f"/{getattr(engine, 'speed_tag', model)}"


def probe(
    root: Path,
    *,
    gpu: bool,
    cancelled: IsCancelled | None = None,
    devices: Sequence[GpuDevice] | None = None,
    listed: bool = False,
) -> Speeds:
    """The CPU's speed, and with ``gpu`` the graphics card's, using the builds in use. Each is
    the one measured before, or measured now (starting the engine, a few seconds, with short
    time limits). A failed measurement is remembered too, so it isn't tried again for a few
    days. Never downloads or raises, except :class:`~tomecast.downloads.Cancelled` when
    ``cancelled`` says the user stopped (closing the window); anything not installed, or not
    working, is left out. With ``gpu`` false it doesn't touch the graphics card at all.

    The CPU speed is the CPU build's, or the graphics-card build's CPU backend if that is the
    only one installed (they are the same code; a CPU run hides the card from it).

    With ``listed``, ``devices`` is what the Vulkan build already said it sees (``None``: it
    didn't answer), so they aren't listed twice in one scan.
    """
    if not (local_path(KOKORO_Q8, root).is_file() and build_in_use(ESPEAK_NG, root)):
        return Speeds()
    threads = default_threads()  # once: the CPU's speed is measured and filed with these
    cpu_build = build_in_use(AUDIOCPP_CPU, root) or build_in_use(AUDIOCPP_VULKAN, root)
    cpu = _speed_on(root, cpu_build, "cpu", None, "", cancelled, threads) if cpu_build else None
    cpu_threads = threads if cpu is not None else 0
    vulkan = build_in_use(AUDIOCPP_VULKAN, root) if gpu else None
    if vulkan is not None and not listed:
        devices = list_devices(vulkan / EXECUTABLE, cancelled=cancelled)
    device = pick_device(devices or []) if vulkan else None
    if vulkan is None or device is None:
        return Speeds(cpu=cpu, cpu_threads=cpu_threads)
    on_card = _speed_on(
        root, vulkan, "vulkan", device.index, device.description, cancelled, threads
    )
    return Speeds(
        cpu, on_card, device.description if on_card is not None else "", cpu_threads=cpu_threads
    )


# The probe runs at the window's start-up: an engine that hangs mustn't hold the window's
# worker for long (a real conversion gives it 120 s to start and 300 s per request).
PROBE_STARTUP_TIMEOUT = 30.0
PROBE_REQUEST_TIMEOUT = 30.0


def _speed_on(
    root: Path,
    build: Path,
    backend: Literal["cpu", "vulkan"],
    device: int | None,
    description: str,
    cancelled: IsCancelled | None,
    threads: int | None = None,
) -> float | None:
    threads = threads or default_threads()
    key = speed_key(build, backend=backend, gpu_description=description, threads=threads)
    if (known := known_speed(root, key)) is not None:
        return known
    if failed_recently(root, key):
        return None
    try:
        with KokoroServer(
            root,
            executable=build / EXECUTABLE,
            backend=backend,
            device=device,
            threads=threads,
            startup_timeout=PROBE_STARTUP_TIMEOUT,
            request_timeout=PROBE_REQUEST_TIMEOUT,
            cancelled=cancelled,
        ) as engine:
            value = round(_measure_once(engine, "stop"), 2)  # closed straight after
    except (EngineError, OSError) as error:
        if cancelled is not None and cancelled():
            raise Cancelled from error  # stopped, not failed: nothing to remember
        # Out of graphics memory isn't the card failing: other programs are using it now. It's
        # left out this time and tried again at the next start-up, not kept away for days.
        if not isinstance(error, GpuOutOfMemory):
            remember_failure(root, key, str(error))
        return None
    remember_speed(root, key, value)
    return value


def _load(root: Path) -> dict[str, object]:
    try:
        payload = json.loads((root / _SPEEDS).read_text())
    except (OSError, ValueError):
        return {}
    speeds = payload.get("speeds") if isinstance(payload, dict) else None
    return dict(speeds) if isinstance(speeds, dict) else {}


def _save(root: Path, speeds: dict[str, object]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=root, prefix=f".{_SPEEDS}.", delete=False, encoding="utf-8"
    ) as f:
        json.dump({"format": 1, "speeds": speeds}, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(f.name, root / _SPEEDS)
