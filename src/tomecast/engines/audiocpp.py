"""Kokoro through audio.cpp: which pinned files it needs, a client for its local server, and
the self-check a new engine build must pass before Tomecast switches to it.

audio.cpp (https://github.com/0xShug0/audio.cpp) runs the Kokoro voice model. Tomecast starts
its HTTP server once per conversion, so the model is loaded a single time, and sends it one
small chunk of text per request. Facts this module relies on were checked against v0.9.4 and
again against v0.9.8, the pinned version:

* upstream's prebuilt Linux binaries need a newer glibc (2.38 for 0.9.8, 2.43 for 0.9.4), so
  Tomecast uses its own build of the same release (.github/workflows/engine-build.yml), which
  needs glibc 2.28 and a CPU with AVX2, and changes nothing else unless one of its opt-in
  patches is turned on;
* the server's own thread count changed between them (1 up to 0.9.7, 4 from 0.9.8), so the
  config always sets ``threads``;
* Kokoro needs eSpeak NG at runtime for every sentence (found via environment variables);
* eSpeak's data path must be shorter than 160 bytes;
* more than 510 phonemes in one request is a hard error, not a silent cut;
* the server loads its bundled model files into ``$TMPDIR/audiocpp-gguf/<hash>``.
"""

from __future__ import annotations

import contextlib
import ctypes
import http.client
import json
import os
import platform
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import weakref
from collections.abc import Callable, Mapping
from pathlib import Path
from types import TracebackType
from typing import Literal, NoReturn

from tomecast.audio import concatenate_wavs
from tomecast.chunking import split_long
from tomecast.convert import audio_problem
from tomecast.downloads import (
    Asset,
    Cancelled,
    CheckResult,
    Consent,
    DownloadReporter,
    Inconclusive,
    IsCancelled,
    Prepared,
    SelfCheck,
    VoiceCheck,
    local_path,
    prepare,
)
from tomecast.hardware import (
    GpuDevice,
    cards_missing,
    index_in,
    list_devices,
    pick_device,
    same_card,
    short_name,
)
from tomecast.machine import voice_threads

# The pins live in tomecast.manifest; they're re-exported so callers can import them here.
from tomecast.manifest import AUDIOCPP_BUILD as AUDIOCPP_BUILD
from tomecast.manifest import AUDIOCPP_CPU as AUDIOCPP_CPU
from tomecast.manifest import AUDIOCPP_STRIPS_LANGUAGE_TAGS
from tomecast.manifest import AUDIOCPP_VERSION as AUDIOCPP_VERSION
from tomecast.manifest import AUDIOCPP_VULKAN as AUDIOCPP_VULKAN
from tomecast.manifest import ESPEAK_NG as ESPEAK_NG
from tomecast.manifest import KOKORO_Q8 as KOKORO_Q8

# Our engine build needs glibc 2.28; the eSpeak NG library from the espeakng-loader wheel
# needs 2.29 (its exp and pow), so that's the floor for voicing.
MIN_GLIBC = (2, 29)
# The engine's CPU kernels are built for x86-64-v3: Intel from 2013 (Haswell) and AMD from
# 2015 (Excavator) on. Without these, it would crash with "illegal instruction".
CPU_FEATURES = ("avx", "avx2", "fma", "f16c", "bmi2")
EXECUTABLE = "audiocpp_server"  # in each engine build's folder


def engine_asset(use_gpu: bool) -> Asset:
    """The engine build a run needs: the Vulkan one to use the graphics card, else the CPU one."""
    return AUDIOCPP_VULKAN if use_gpu else AUDIOCPP_CPU


def required_assets(use_gpu: bool) -> tuple[Asset, ...]:
    """Everything a run needs installed: the engine build, eSpeak and the Kokoro model."""
    return (engine_asset(use_gpu), ESPEAK_NG, KOKORO_Q8)


# Kokoro's built-in voices. The first letter is the language, the second the voice's gender.
# Not the Japanese ones (jf_alpha, jf_gongitsune, jf_nezumi, jf_tebukuro, jm_kumo): the pinned
# kokoro-82m-q8_0.gguf has no UniDic dictionary, and libmecab isn't bundled, so audio.cpp
# fails every Japanese request ("Kokoro UniDic resources are not bundled in this GGUF").
VOICES = (
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_heart",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
    "ef_dora",
    "em_alex",
    "em_santa",
    "ff_siwis",
    "hf_alpha",
    "hf_beta",
    "hm_omega",
    "hm_psi",
    "if_sara",
    "im_nicola",
    "pf_dora",
    "pm_alex",
    "pm_santa",
    "zf_xiaobei",
    "zf_xiaoni",
    "zf_xiaoxiao",
    "zf_xiaoyi",
    "zm_yunjian",
    "zm_yunxi",
    "zm_yunxia",
    "zm_yunyang",
)
DEFAULT_VOICE = "af_heart"
DEFAULT_SEED = 42  # fixed, so a resumed book sounds the same as one made in one go

# audio.cpp splits requests over 240 characters itself; staying under that keeps every
# request a single model pass, and well clear of the 510-phoneme limit for normal prose.
MAX_CHARS = 200
_ESPEAK_PATH_LIMIT = 150  # bytes; eSpeak NG 1.52 has a 160-byte path buffer
SAMPLE_RATE = 24_000  # Kokoro's output
_MAX_RESTARTS = 2  # in a row, on the same text, before giving up
# How long one request may take before Tomecast stops waiting (see KokoroServer._time_limit).
# audio.cpp can't cancel a request it's working on, so one that runs past this is ended by
# stopping the engine. On the graphics card a sentence takes seconds (under 30 s even with a
# cold shader cache), so 5 minutes there means the card has hung. On the CPU a busy computer
# can be very slow: at a load average of 90 on the maintainer's 32-core desktop, Kokoro took
# 104 s over a 15-character piece and 413 s over 171 characters (about 2.4 s a character), and
# Ming on the CPU voices at 0.06 to 0.08 times real time even when the computer is idle (about
# 1 s a character). So the CPU gets 5 minutes plus 6 s a character for Kokoro (25 minutes for a
# 200-character piece) and 15 s a character for Ming (55 minutes): more than twice the slowest
# seen, so a slow request that is still working isn't cut off.
CARD_REQUEST_TIMEOUT = 300.0
CPU_REQUEST_TIMEOUT = 300.0
CPU_SECONDS_PER_CHARACTER = 6.0
# The port is picked free, then released for the engine to take, so on a busy machine another
# program can grab it first. The engine then says so and exits; Tomecast tries a fresh port.
_PORT_ATTEMPTS = 3
_PORT_TAKEN = re.compile(
    r"could not bind|failed to bind ip|failed to listen|address already in use", re.IGNORECASE
)
_PHONEME_LIMIT_MESSAGE = "exceeds 510"
# audio.cpp reads a run of digits in Chinese as one number, and refuses one of more than 12
# digits ("Kokoro CJK number exceeds 12 digits; spell it out"). Checked with 0.9.8: a space
# between the digits makes each one a number of its own, read in turn with every zero
# ("9 7 8 0" is jiǔ qī bā líng). Written as Chinese numerals, every zero was dropped.
CHINESE_NUMBER_DIGITS = 12
_LONG_NUMBER = re.compile(rf"\d{{{CHINESE_NUMBER_DIGITS + 1},}}")

# How audio.cpp 0.9.4 says the graphics card is out of memory, seen on the maintainer's laptop
# with 7.1 of the NVIDIA card's 7.6 GiB in use by other programs (#49). Kokoro starts, then every
# request answers HTTP 500 "failed to allocate Kokoro predictor tail tensors" and the server
# stays up; Ming exits within a second of starting, with "audiocpp_server failed: failed to
# allocate ming3_tts.ar.weights backend weight buffer". Either way the log has these first:
#
#     ggml_vulkan: Device memory allocation of size 186707936 failed.
#     ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory
#     alloc_tensor_range: failed to allocate Vulkan0 buffer of size 186707936
#
# "failed to allocate" alone isn't enough: audio.cpp says it about things that aren't memory
# too ("failed to allocate a unique model installer temporary directory", when the disk is
# full), so it has to be about what lives in the card's memory: a buffer, memory, tensors,
# weights or a compute graph. (The binary's other Kokoro replies are all "failed to allocate
# Kokoro ... tensors" or "... graph".) The log written during the request is the surer sign.
# 0.9.8 logs ggml's lines the same way, but its Kokoro PL-BERT and generator reply "Kokoro
# PL-BERT scheduled allocation failed" (or "generator"), which only the log tells apart.
#
# The word must be a word of its own (not part of a path such as .../memory/...), and come
# within eight words of "failed to allocate", so one far along the line can't make it count.
# Of the 479 "failed to allocate" strings in the 0.9.4 and 0.9.8 binaries
# (tests/data/audiocpp-allocation-failures.txt), the furthest is five words on ("failed to
# allocate Kokoro tail shared LSTM block tensors").
_OUT_OF_MEMORY = re.compile(
    r"ErrorOutOfDeviceMemory|VK_ERROR_OUT_OF_DEVICE_MEMORY"
    r"|device memory allocation of size \d+ failed"
    r"|failed to allocate(?:\s+\S+){0,8}?\s+[(\"'\[]?"
    r"(?:buffers?|memory|tensors?|weights?|graph)\b(?![/\\])",
    re.IGNORECASE,
)
# The computer's own memory, which the CPU would need just the same: a CPU buffer, or
# bookkeeping ("metadata"). ggml names that buffer type "CPU" (or "CPU_Mapped"); " buffer" must
# follow it, so a path such as .../audiocpp-0.9.4-cpu/... doesn't count as one.
_COMPUTERS_MEMORY = re.compile(r"\bcpu(?:_\w+)? buffer\b|ggml_backend_cpu_|metadata", re.IGNORECASE)
# Not the card's memory either: ggml recovers from a failed pinned-memory allocation by using
# ordinary memory (it says so and carries on).
_PINNED_MEMORY = re.compile(r"pinned memory", re.IGNORECASE)

# How audio.cpp says the graphics card was lost (a GPU reset, or the driver crashed), checked
# against the 0.9.4 Vulkan build: Vulkan-Hpp names the error "ErrorDeviceLost", which ends a
# failed call's message ("vk::Device::waitForFences: ErrorDeviceLost", as the HTTP 500 reply or
# after "terminate called after throwing an instance of 'vk::DeviceLostError'") and ggml's own
# check ("ggml_vulkan: ... error ErrorDeviceLost at .../ggml-vulkan.cpp:<line>", then it exits).
# VK_ERROR_DEVICE_LOST is Vulkan's C name for it, which drivers and layers print.
_DEVICE_LOST = re.compile(r"ErrorDeviceLost|VK_ERROR_DEVICE_LOST|DeviceLostError")
# How ggml's Vulkan backend names each device as the server starts (audio.cpp 0.9.8 on an
# RTX 3090): "ggml_vulkan: 0 = NVIDIA GeForce RTX 3090 (NVIDIA) | uma: 0 | fp16: 1 | ...".
# The last bracket is the driver's name; the rest is the card list's description.
_GGML_DEVICE = re.compile(r"ggml_vulkan: (\d+) = (.+) \([^()]*\) \| uma:")


def out_of_graphics_memory(message: str) -> bool:
    """Whether ``message`` (an error reply from audio.cpp, or what it logged) says the
    graphics card ran out of memory. Only out-of-memory counts, not every failure: an engine
    that fails for another reason must not be moved to the CPU as if it were short of memory."""
    return any(
        _OUT_OF_MEMORY.search(line)
        and not _COMPUTERS_MEMORY.search(line)
        and not _PINNED_MEMORY.search(line)
        for line in message.splitlines()
    )


def out_of_computer_memory(log: str) -> bool:
    """Whether ``log`` says the computer's own memory (a CPU buffer) failed to allocate. Then
    an error reply that names only what couldn't be allocated isn't the card's memory."""
    return any(
        _OUT_OF_MEMORY.search(line) and _COMPUTERS_MEMORY.search(line) for line in log.splitlines()
    )


def graphics_card_lost(message: str) -> bool:
    """Whether ``message`` (an error reply from audio.cpp, or what it logged) says the
    graphics card was lost: reset by its driver, or the driver crashed."""
    return bool(_DEVICE_LOST.search(message))


def _whole_lines(text: str) -> str:
    """``text`` up to its last line break: the engine may be writing the last line still, and
    half a line could match what the whole one wouldn't (its "metadata" still to come)."""
    return text[: text.rfind("\n") + 1]


def digit_by_digit(text: str) -> str:
    """``text`` with each run of more than :data:`CHINESE_NUMBER_DIGITS` digits spaced out, one
    digit at a time, the way Chinese reads a long number (an ISBN, a phone number): the
    Chinese voices refuse a longer run. Only spaces are added, so every digit is still there.
    """
    return _LONG_NUMBER.sub(lambda match: " ".join(match.group()), text)


class EngineError(RuntimeError):
    """Raised when the voice engine can't start or can't voice a piece of text."""


class GpuUnavailable(EngineError):
    """The engine was asked to use the graphics card and couldn't (or used the CPU instead)."""


class GpuOutOfMemory(GpuUnavailable):
    """The graphics card ran out of memory: while the engine started, or on a request. Other
    programs using the card cause this, not the engine build, so it is never a crash or a
    failed build: the same build carries on on its CPU backend (:class:`AutoKokoro`)."""


class GpuDeviceLost(GpuUnavailable):
    """The graphics card was lost (``VK_ERROR_DEVICE_LOST``): its driver reset it, or crashed,
    while the engine started or on a request. Like running out of memory, a run never blames
    the engine build for it: the same build carries on on its CPU backend
    (:class:`AutoKokoro`). A self-check still fails a build the card is lost with while the
    build in use works there."""


class _PhonemeLimit(EngineError):
    """The engine's reply said the text had more than 510 phonemes for one request. Only its
    reply counts: an error that quotes the log (a crash, the card lost) may mention an earlier
    request's limit, and must not split this piece."""


class EngineCrashed(EngineError):
    """The engine's program died, hung or wouldn't start again, as opposed to answering a
    request with an error. On the graphics card, that's what a lost device looks like when
    the log doesn't say so: the premium voice treats it as the card failing
    (:mod:`tomecast.engines.ming`)."""


class EngineTooSlow(EngineCrashed):
    """The engine was still running but didn't answer within its time limit (``limit``
    seconds), on a fresh engine too (see :meth:`KokoroServer._request_with_recovery`).
    Nothing was skipped. On the CPU (``on_card`` False) the computer is too busy or too slow
    for it just now, which says nothing about the engine build: a run that ends with it never
    rolls a build back (:func:`too_slow_on_the_cpu`). On the graphics card a sentence takes
    seconds, so it's the card hanging: the book carries on on the CPU, as after losing the card
    (:class:`AutoKokoro`; :mod:`tomecast.engines.ming` treats it as the card failing).

    ``worth_retrying`` is for the conversion loop, which otherwise tries a failed piece once
    more: a voice's own two tries already took up to 50 minutes (110 for the premium voice)
    on the CPU, so a book stops there instead of waiting as long again. It's True for a text
    that was never sent, because the engine didn't start in time
    (:meth:`KokoroServer.synthesize`)."""

    def __init__(
        self, message: str, *, limit: float, on_card: bool, worth_retrying: bool = False
    ) -> None:
        super().__init__(message)
        self.limit = limit
        self.on_card = on_card
        self.worth_retrying = worth_retrying


def too_slow_on_the_cpu(error: BaseException) -> bool:
    """True if ``error``, or what caused it (a conversion's
    :class:`~tomecast.convert.MissingAudioError` keeps it as its cause), is
    :class:`EngineTooSlow` on the CPU: a busy computer, not the engine build's fault."""
    seen: set[int] = set()
    link: BaseException | None = error
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        if isinstance(link, EngineTooSlow) and not link.on_card:
            return True
        link = link.__cause__
    return False


class _ConnectionLost(EngineCrashed):
    """The engine didn't answer at all (as opposed to answering with an error)."""


class _TimedOut(_ConnectionLost):
    """The engine didn't answer within the request's time limit."""


class _StartTimedOut(EngineCrashed):
    """The engine was still starting when its start-up time ran out (no other reason known)."""


# What a request that runs out of time does (KokoroServer.when_slow): "again" stops the engine,
# starts it again and sends the same text there (a book); "restart" gives up on the text at
# once but leaves a fresh, idle engine for what comes next (the speed test before a book);
# "stop" gives up and only stops the engine, for one that is closed straight after (the
# window's speed test, the self-check).
WhenSlow = Literal["again", "restart", "stop"]


# Requests only ever go to the engine on 127.0.0.1, so never through a proxy: with
# ``http_proxy`` set, urllib would otherwise send the book's text to the proxy.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def glibc_version() -> tuple[int, int] | None:
    """This system's glibc version, or ``None`` if it isn't a glibc system."""
    try:
        reported = os.confstr("CS_GNU_LIBC_VERSION")  # e.g. "glibc 2.44"
    except (ValueError, OSError):
        return None
    if not reported:
        return None
    name, _, version = reported.partition(" ")
    if name != "glibc":
        return None
    major, _, minor = version.partition(".")
    try:
        return int(major), int(minor.split(".")[0])
    except ValueError:
        return None


def cpu_flags(cpuinfo: Path = Path("/proc/cpuinfo")) -> frozenset[str] | None:
    """The CPU's feature flags from ``/proc/cpuinfo``, or ``None`` if they can't be read."""
    try:
        with cpuinfo.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                name, _, value = line.partition(":")
                if name.strip() == "flags":
                    return frozenset(value.split())
    except OSError:
        pass
    return None


def check_system() -> None:
    """Raise :class:`EngineError` if this computer can't run the voice engine."""
    machine = platform.machine()
    if machine != "x86_64":
        raise EngineError(
            "The Kokoro voice engine needs a 64-bit Intel or AMD processor (x86-64), and this "
            f"computer has {machine or 'an unknown kind'}, which isn't supported yet."
        )
    found = glibc_version()
    if found is None or found < MIN_GLIBC:
        have = "a system without glibc" if found is None else f"glibc {found[0]}.{found[1]}"
        raise EngineError(
            f"The Kokoro voice engine needs glibc {MIN_GLIBC[0]}.{MIN_GLIBC[1]} or newer, and "
            f"this computer has {have}. Distros from 2019 on have it (Ubuntu 20.04, Debian 11, "
            "Fedora 30, RHEL 9 and newer); Alpine and other musl-based ones aren't supported."
        )
    flags = cpu_flags()
    if flags is None:
        return  # can't tell; let the engine try
    missing = [feature for feature in CPU_FEATURES if feature not in flags]
    if missing:
        raise EngineError(
            "The Kokoro voice engine needs a processor with AVX2 (Intel from 2013 or AMD from "
            f"2015 on), and this one is missing: {', '.join(missing)}."
        )


def default_threads() -> int:
    """The threads the hardware scan picks now: physical cores, roughly (audio.cpp was slower
    with every hyperthread in use), and fewer on battery or with little memory (see
    :func:`tomecast.machine.recommend`)."""
    return voice_threads()


MIN_SPEED, MAX_SPEED = 0.5, 3.0
# Kokoro's own ``speed`` is linear up to about 1.5 and then saturates: measured on one
# sentence, 2.0 only made it 1.87x faster and 3.0 only 2.12x. So the voice never goes past
# this, and the rest of a faster request is a pitch-preserving time-stretch of the audiobook.
VOICE_SPEED_LIMIT = 1.5


def split_speed(speed: float) -> tuple[float, float]:
    """Split a requested speed into ``(voice_speed, tempo)``, where
    ``voice_speed * tempo == speed``. The one place this is decided."""
    voice_speed = min(speed, VOICE_SPEED_LIMIT)
    return voice_speed, speed / voice_speed


def _checked_speed(speed: float) -> float:
    if not MIN_SPEED <= speed <= MAX_SPEED:
        raise EngineError(f"speed must be between {MIN_SPEED} and {MAX_SPEED}")
    return speed


class KokoroServer:
    """A running audio.cpp server with Kokoro loaded. Use it as a context manager."""

    # The model's id in the server config, requests and /v1/models. Another voice on the same
    # server (Ming, in tomecast.engines.ming) changes it with the config and the request.
    MODEL_ID = "kokoro"

    def __init__(
        self,
        root: Path,
        *,
        voice: str = DEFAULT_VOICE,
        speed: float = 1.0,
        threads: int | None = None,
        seed: int = DEFAULT_SEED,
        startup_timeout: float = 120.0,
        request_timeout: float | None = None,
        executable: Path | None = None,
        backend: Literal["cpu", "vulkan"] = "cpu",
        device: int | None = None,
        espeak: Path | None = None,
        builds: Mapping[str, Path] | None = None,
        cancelled: IsCancelled | None = None,
    ) -> None:
        if voice not in VOICES:
            raise EngineError(f"unknown voice {voice!r}; choose one of: {', '.join(VOICES)}")
        self.voice = voice
        self._speed = _checked_speed(speed)
        self.seed = seed
        self._root = root
        self._threads = threads or default_threads()
        self._startup_timeout = startup_timeout
        # None: the limit depends on the backend and the text (see _time_limit).
        self._request_timeout = request_timeout
        # What a request that runs out of time does (see WhenSlow, and tomecast.speed).
        self.when_slow: WhenSlow = "again"
        # It was stopped after giving up on a text (_give_up), or a restart on the CPU didn't
        # come up (_restart): start it before the next text.
        self._start_again = False
        # The request that went unanswered before that, if one did (its text and error): if the
        # next start runs out of time, it says the same (_start_once_more).
        self._unanswered: tuple[str, _ConnectionLost] | None = None
        self.backend = backend
        self.device = device
        # Which builds to run: given here (a self-check runs a new one), or pinned by
        # prepare() for this run, or else the ones in use when it first starts. Either way
        # they're decided once (see _resolve) and kept, so crash restarts and the CPU fallback
        # never start a different build in the middle of a book.
        self._chosen_executable = executable
        self._build = engine_asset(backend == "vulkan")  # kept when falling back to the CPU
        self._espeak = espeak
        self._pinned: dict[str, Path] = dict(builds or {})
        self._run: tuple[Path, Path] | None = None  # (program, eSpeak folder), once decided
        self._cancelled = cancelled
        self._aborted = threading.Event()
        self._reported_backend = ""
        self._process: subprocess.Popen[bytes] | None = None
        self._tempdir: tempfile.TemporaryDirectory[str] | None = None
        self._base_url = ""
        self._consecutive_restarts = 0
        self._log_offset = 0  # where the running process's part of the log starts

    @property
    def speed(self) -> float:
        """The speed the listener asked for, from MIN_SPEED to MAX_SPEED."""
        return self._speed

    @speed.setter
    def speed(self, value: float) -> None:
        self._speed = _checked_speed(value)

    @property
    def voice_speed(self) -> float:
        """The speed the voice itself speaks at: ``speed``, capped at VOICE_SPEED_LIMIT."""
        return split_speed(self._speed)[0]

    @property
    def tempo(self) -> float:
        """The time-stretch left over after the voice: ``speed / voice_speed``. The M4B is
        stretched by this much when it is encoded."""
        return split_speed(self._speed)[1]

    @property
    def label(self) -> str:
        return f"Kokoro ({self.voice})"

    @property
    def threads(self) -> int:
        """CPU threads the engine is told to use."""
        return self._threads

    @property
    def executable(self) -> Path:
        """The engine program this runs (its folder is the engine build): the one given, else
        the one pinned for this run, else the build in use of the engine it was made for (the
        Vulkan build even after falling back to its CPU backend). Decided at the first start
        and kept; before that it's what a start would use now, so an engine made before an
        update was switched to starts the new build."""
        return (self._run or self._resolve())[0]

    @property
    def builds(self) -> dict[str, Path]:
        """The engine and eSpeak NG builds this runs, by slot (decided at the first start)."""
        program, espeak = self._run or self._resolve()
        return {self._build.slot: program.parent, ESPEAK_NG.slot: espeak}

    def pin_builds(self, builds: Mapping[str, Path]) -> None:
        """Run exactly these builds (slot -> folder), as :func:`prepare_voice` chose them for
        this run and keyed its work folder by. Takes effect at the next start."""
        self._pinned = dict(builds)
        if self._process is None:
            self._run = None

    def abort(self) -> None:
        """Stop the engine now, from any thread: a start-up or request in progress fails at
        once with :class:`~tomecast.downloads.Cancelled`, and it isn't restarted or moved to
        the CPU (the window's Cancel and closing the window do this). It stays stopped: every
        later start or request raises ``Cancelled`` too. Like every stop, it's SIGKILL (see
        :meth:`_stop_process`)."""
        self._aborted.set()
        process = self._process
        if process is not None:
            with contextlib.suppress(OSError):
                process.kill()

    def _resolve(self) -> tuple[Path, Path]:
        program = self._chosen_executable or (
            self._pinned[self._build.slot] / EXECUTABLE
            if self._build.slot in self._pinned
            else local_path(self._build, self._root) / EXECUTABLE
        )
        espeak = (
            self._espeak or self._pinned.get(ESPEAK_NG.slot) or local_path(ESPEAK_NG, self._root)
        )
        return program, espeak

    @property
    def max_chars(self) -> int:
        return MAX_CHARS

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    def __enter__(self) -> KokoroServer:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def start(self) -> None:
        """Start the server and wait until the model is loaded."""
        if self._process is not None:
            return
        if self._run is None:
            self._run = self._resolve()
        # A private (0700) folder for the config, the log and the short eSpeak link.
        self._tempdir = tempfile.TemporaryDirectory(prefix="tomecast-audiocpp-")
        try:
            self._launch()
        except EngineError as error:
            self.close()
            # Stopped on purpose (Cancel) while it started: not the card or the build failing.
            if self._stopped():
                raise Cancelled from error
            if self.backend == "vulkan" and not isinstance(error, GpuUnavailable):
                raise GpuUnavailable(str(error)) from error
            raise
        except BaseException:  # including Ctrl-C while the model loads
            self.close()
            raise

    def close(self) -> None:
        """Stop the server and clean up its temporary files."""
        self._start_again = False
        self._unanswered = None
        self._stop_process()
        if self._tempdir is not None:
            self._tempdir.cleanup()
            self._tempdir = None

    def synthesize(self, text: str, output: Path) -> None:
        """Voice ``text`` into ``output`` (24 kHz mono 16-bit WAV)."""
        if self._process is None:
            if not self._start_again:
                raise EngineError("the voice engine isn't running")
            self._start_again = False
            try:
                self._start_once_more()  # it gave up on an earlier piece, and was stopped
            except EngineTooSlow as error:
                # The computer was too busy to start in time, and this text was never sent
                # (the speed test ran out of time, say): the book may try it once more.
                error.worth_retrying = True
                raise
        if self.voice.startswith("z"):
            text = digit_by_digit(text)  # or a Chinese voice refuses the whole piece
        try:
            data = self._request_with_recovery(text)
        except _PhonemeLimit:
            if len(text) < 2:
                raise
            # Too many sounds for one request (long numbers, mostly): split it and join.
            self._synthesize_in_parts(text, output)
            return
        output.write_bytes(data)

    def _synthesize_in_parts(self, text: str, output: Path) -> None:
        parts = split_long(text, max(1, len(text) // 2))
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".split-") as tmp:
            wavs = []
            for index, part in enumerate(parts):
                wav = Path(tmp) / f"{index}.wav"
                self.synthesize(part, wav)
                wavs.append(wav)
            concatenate_wavs(wavs, output, gap_seconds=0.05)

    def _request_with_recovery(self, text: str) -> bytes:
        """Send ``text``; if the engine has crashed, restart it and try once more.

        Restarts are counted per piece of text, so a long book survives an occasional crash,
        but an engine that crashes on the same text again and again gives up with its log.
        One that stopped because the graphics card ran out of memory, or was lost, hasn't
        crashed: that raises :class:`GpuOutOfMemory` or :class:`GpuDeviceLost` and is never
        counted or restarted on the card. A restart that comes back on another backend, or
        won't start on the card at all, raises :class:`GpuUnavailable`, as :meth:`start`
        does: the card stopped working, not the build.

        One still running that didn't answer within its time limit (:meth:`_time_limit`) is
        still working on the text, or stuck. audio.cpp can't cancel that, and answers every
        later request "busy" until it ends, so the engine is stopped and started again on the
        same backend and device, and the same text is sent again: nothing is skipped. That
        restart is counted like a crash's. If the fresh engine runs out of time too, it is
        stopped, and :class:`EngineTooSlow` says the computer is too busy or too slow. (It's
        started again only if there is another text: a book stops there.) Nothing sends the
        text a third time after that, so an engine that first crashed on it still gets both
        tries.
        """
        try:
            data = self._request(text)
        except _ConnectionLost as error:
            if self._process is None:
                raise
            if not _has_exited(self._process):
                return self._again_on_a_fresh_engine(text, error)
            # Stopped on purpose (Cancel, or closing the window): not a crash, so neither a
            # restart nor "keeps crashing", which could be blamed on the build.
            self._stop_if_asked()
            self._raise_if_the_card_gave_out(error)
            log = _tail(self._log_path)
            if self._consecutive_restarts >= _MAX_RESTARTS:
                raise EngineCrashed(f"the voice engine keeps crashing. Its log:\n{log}") from error
            self._consecutive_restarts += 1
            self._restart("crashed")
            try:
                data = self._request(text)
            except _ConnectionLost as retry_error:
                # The restarted engine stopped too: perhaps because the card ran out of memory
                # or was lost this time, which its own part of the log says.
                if self._process is not None and not _has_exited(self._process):
                    # It came back up, but didn't answer in time: never left busy with it.
                    return self._again_on_a_fresh_engine(text, retry_error)
                self._stop_if_asked()
                self._raise_if_the_card_gave_out(retry_error)
                raise EngineCrashed(
                    f"the voice engine crashed and didn't recover. Its log:\n"
                    f"{_tail(self._log_path)}"
                ) from retry_error
        self._consecutive_restarts = 0
        return data

    def _again_on_a_fresh_engine(self, text: str, error: _ConnectionLost) -> bytes:
        """The engine is running but didn't answer ``text`` (see
        :meth:`_request_with_recovery`): restart it, and send ``text`` again."""
        self._stop_if_asked()  # stopped on purpose, mid-request: nothing to restart
        if self.when_slow != "again" or self._consecutive_restarts >= _MAX_RESTARTS:
            self._give_up(text, error)
        self._consecutive_restarts += 1
        try:
            self._restart_after(text, error)
        except EngineTooSlow:
            # Too busy to start in time (on the CPU: on the card, that's the card failing). One
            # more start, since the text has had only one try and gets no other after this.
            self._stop_if_asked()
            self._start_again = False
            self._start_once_more()
        try:
            data = self._request(text)
        except _ConnectionLost as retry_error:
            if self._process is not None and _has_exited(self._process):
                self._stop_if_asked()
                self._raise_if_the_card_gave_out(retry_error)
                raise EngineCrashed(
                    f"the voice engine crashed and didn't recover. Its log:\n"
                    f"{_tail(self._log_path)}"
                ) from retry_error
            self._stop_if_asked()
            self._give_up(text, retry_error)
        self._consecutive_restarts = 0
        return data

    def _give_up(self, text: str, error: _ConnectionLost) -> NoReturn:
        """A running engine didn't answer ``text`` (``error``), and it isn't sent again: never
        leave it busy with it. Stop it, and (if :meth:`_idle_after_giving_up`) start it again
        so it's idle for what comes next, then raise :meth:`_gave_up`'s error.

        A text that ran out of time on both its tries (:class:`EngineTooSlow`) isn't tried
        again by the book, which stops, or moves off the card (:class:`AutoKokoro`). So the
        engine is then started only if another text comes (:meth:`synthesize`)."""
        failure = self._gave_up(text, error)
        if not self._idle_after_giving_up():
            self._stop_process()  # its owner closes or replaces it straight after
            raise failure from error
        if isinstance(failure, EngineTooSlow) and self.when_slow == "again":
            self._stop_process()
            self._start_again, self._unanswered = True, (text, error)
            raise failure from error
        self._restart_after(text, error)
        raise failure from error

    def _idle_after_giving_up(self) -> bool:
        """Whether :meth:`_give_up` starts the engine again: not when :attr:`when_slow` is
        "stop", for an engine that is closed straight after, so no start is wasted on it."""
        return self.when_slow != "stop"

    def _restart_after(self, text: str, error: _ConnectionLost) -> None:
        """:meth:`_restart` after a request that went unanswered (``error``). On the CPU, a
        computer busy enough for a request to run out of time can be too busy for the engine to
        start within its start-up time, too: that raises :meth:`_gave_up`'s plain error, not
        the start-up's, and the engine is started again before the next text
        (:meth:`_start_once_more`, which says the same if that start runs out of time too)."""
        try:
            self._restart("stopped answering")
        except _StartTimedOut as start_error:
            self._unanswered = (text, error)
            raise self._gave_up(text, error) from start_error

    def _start_once_more(self) -> None:
        """Start the engine that was left stopped (:attr:`_start_again`), before the
        next text. If that was after a request that went unanswered and this start runs
        out of time as well, the computer is still too busy: raise :meth:`_gave_up`'s plain
        error again (:class:`EngineTooSlow` on the CPU, never blamed on the build), not the
        start-up's, and leave it to be started before the next text once more."""
        try:
            self._restart("didn't start")
        except _StartTimedOut as start_error:
            if self._unanswered is None:
                raise
            raise self._gave_up(*self._unanswered) from start_error

    def _gave_up(self, text: str, error: _ConnectionLost) -> EngineCrashed:
        """What to raise when a running engine didn't answer ``text`` (``error``), and it
        isn't sent again: :class:`EngineTooSlow` if it ran out of time."""
        if not isinstance(error, _TimedOut):  # it refused the connection, say
            return EngineCrashed(
                f"the voice engine stopped answering ({error}). Its log:\n{_tail(self._log_path)}"
            )
        limit = self._time_limit(text)
        took = _duration(limit)
        if self.backend == "vulkan":
            return EngineTooSlow(
                f"the voice engine took more than {took} over one piece of text on the graphics "
                "card, so the card may have stopped responding. Nothing was skipped.",
                limit=limit,
                on_card=True,
            )
        return EngineTooSlow(
            f"the voice engine took more than {took} over one piece of text, so this computer "
            "is too busy or too slow for it just now. Nothing was skipped: try again when the "
            "computer is less busy.",
            limit=limit,
            on_card=False,
        )

    def _restart(self, what: str) -> None:
        """Stop the engine and start it again on the same backend and device (after it
        ``what``: "crashed", say). One that comes back up off the graphics card, or won't
        start on the card again, raises :class:`GpuUnavailable`, as :meth:`start` does. One
        that won't start again on the CPU is stopped, never left half-started, and is started
        again before the next text (:meth:`synthesize`)."""
        self._stop_process()
        try:
            self._launch()
        except GpuUnavailable:
            # It came back up, but not on the graphics card (or the card is out of
            # memory): stop it, as start() does, so it never voices the rest of the book
            # as if it were on the card. AutoKokoro carries on on the CPU and says so.
            self._stop_process()
            raise
        except EngineError as restart_error:
            self._stop_process()
            if self.backend != "vulkan":
                self._start_again = True
                raise
            # It ran on the card a moment ago and now won't start there (the card is
            # still being reset, say, without the log saying so): as start() does, that's
            # the card not working, so AutoKokoro carries on on the CPU.
            raise GpuUnavailable(
                f"the voice engine {what} and didn't start on the graphics card again: "
                f"{restart_error}"
            ) from restart_error
        self._unanswered = None  # it's up: a later start that runs out of time is its own

    def _time_limit(self, text: str) -> float:
        """How long, in seconds, a request to voice ``text`` may take: the ``request_timeout``
        given, else :data:`CARD_REQUEST_TIMEOUT` on the graphics card, and on the CPU
        :data:`CPU_REQUEST_TIMEOUT` plus :meth:`_cpu_seconds_per_character` for each
        character (see :data:`CPU_REQUEST_TIMEOUT` for why)."""
        if self._request_timeout is not None:
            return self._request_timeout
        if self.backend == "vulkan":
            return CARD_REQUEST_TIMEOUT
        return CPU_REQUEST_TIMEOUT + len(text) * self._cpu_seconds_per_character()

    def _cpu_seconds_per_character(self) -> float:
        return CPU_SECONDS_PER_CHARACTER

    def _raise_if_the_card_gave_out(self, error: Exception) -> None:
        """The running engine stopped: if its own part of the log says the graphics card ran
        out of memory or was lost, raise that (it isn't a crash, so it's never restarted on
        the card or counted towards "keeps crashing"). It has stopped, so every line is
        whole."""
        if self.backend != "vulkan":
            return
        said = self._log_since(self._log_offset)
        if out_of_graphics_memory(said):
            raise GpuOutOfMemory(
                f"the graphics card ran out of memory and the voice engine stopped. Its log:"
                f"\n{_tail(self._log_path)}"
            ) from error
        if graphics_card_lost(said):
            raise GpuDeviceLost(
                f"the graphics card was lost (reset by its driver) and the voice engine "
                f"stopped. Its log:\n{_tail(self._log_path)}"
            ) from error

    @property
    def _log_path(self) -> Path:
        assert self._tempdir is not None
        return Path(self._tempdir.name) / "server.log"

    def _log_size(self) -> int:
        try:
            return self._log_path.stat().st_size
        except (OSError, AssertionError):
            return 0

    def _log_since(self, offset: int) -> str:
        """What the engine logged from byte ``offset`` on (one process's part of the log)."""
        try:
            with self._log_path.open("rb") as log_file:
                log_file.seek(offset)
                return log_file.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def _launch(self) -> None:
        """Start the server process in the temp folder and wait until it's healthy.

        If the port was taken in the moment between picking and binding it, try a new one.
        """
        for attempt in range(1, _PORT_ATTEMPTS + 1):
            try:
                self._launch_once()
                return
            except _PortTaken as taken:
                self._process = None
                if attempt == _PORT_ATTEMPTS:
                    raise EngineError(
                        "the voice engine couldn't get a free network port on this computer "
                        f"after {_PORT_ATTEMPTS} tries:\n{taken}"
                    ) from None

    def _launch_once(self) -> None:
        assert self._tempdir is not None
        workdir = Path(self._tempdir.name)
        log_start = self._log_path.stat().st_size if self._log_path.exists() else 0
        self._log_offset = log_start
        port = _free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        config = workdir / "server.json"
        config.write_text(json.dumps(self._server_config(port)))
        self._stop_if_asked()
        with self._log_path.open("ab") as log:
            self._process = subprocess.Popen(
                [str(self.executable), "--config", str(config), "--no-ui"],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=self._environment(workdir),
                # Its own process group, so a Ctrl-C in the terminal reaches Tomecast, which
                # stops it, and never the engine itself (see _stop_process).
                process_group=0,
                preexec_fn=_stop_with_parent,  # only calls prctl, safe after fork
            )
        with _RUNNING_LOCK:
            _RUNNING.add(self)
        deadline = time.monotonic() + self._startup_timeout
        while time.monotonic() < deadline:
            self._stop_if_asked()
            if self._process.poll() is not None:
                this_start = self._log_since(log_start)
                if _PORT_TAKEN.search(this_start):
                    raise _PortTaken(this_start.strip()[-400:])
                said = _tail(self._log_path).strip()
                if not said:  # e.g. a damaged program, which dies before it can log anything
                    said = f"(no log; it exited with {_exit_status(self._process.returncode)})"
                if self.backend == "vulkan" and out_of_graphics_memory(this_start):
                    raise GpuOutOfMemory(
                        f"the graphics card ran out of memory while the voice engine started:"
                        f"\n{said}"
                    )
                if self.backend == "vulkan" and graphics_card_lost(this_start):
                    raise GpuDeviceLost(
                        f"the graphics card was lost while the voice engine started:\n{said}"
                    )
                raise EngineCrashed(f"the voice engine stopped while starting:\n{said}")
            if self._healthy():
                if self.backend == "vulkan" and self._reported_backend != "vulkan":
                    raise GpuUnavailable(
                        f"the voice engine reported the {self._reported_backend or 'unknown'} "
                        "backend, not the graphics card"
                    )
                return
            said = _whole_lines(self._log_since(log_start)) if self.backend == "vulkan" else ""
            # It said so and is still going (stuck, or about to exit): don't wait for the
            # whole start-up time. Only whole lines count: it may be writing the last one.
            if out_of_graphics_memory(said):
                raise GpuOutOfMemory(
                    f"the graphics card ran out of memory while the voice engine started:\n"
                    f"{_tail(self._log_path)}"
                )
            if graphics_card_lost(said):
                raise GpuDeviceLost(
                    f"the graphics card was lost while the voice engine started:\n"
                    f"{_tail(self._log_path)}"
                )
            time.sleep(0.2)
        problem = f"the voice engine didn't start within {self._startup_timeout:.0f}s"
        said = _whole_lines(self._log_since(log_start)) if self.backend == "vulkan" else ""
        if out_of_graphics_memory(said):
            # Still loading, or stuck, after the card ran out of memory (it said so).
            raise GpuOutOfMemory(
                f"the graphics card ran out of memory and {problem}:\n{_tail(self._log_path)}"
            )
        if graphics_card_lost(said):
            raise GpuDeviceLost(
                f"the graphics card was lost and {problem}:\n{_tail(self._log_path)}"
            )
        raise _StartTimedOut(f"{problem}:\n{_tail(self._log_path)}")

    def _stopped(self) -> bool:
        """The user stopped it: :meth:`abort` (closing the window), or ``cancelled``."""
        return self._aborted.is_set() or (self._cancelled is not None and self._cancelled())

    def _stop_if_asked(self) -> None:
        if self._stopped():
            raise Cancelled

    def _stop_process(self) -> None:
        """Stop the engine with SIGKILL, never SIGTERM or SIGINT, and reap it.

        audio.cpp 0.9.4's handler for those only sets a flag: once the model has loaded, the
        server stops listening and frees the model while a request may still be running on
        its own (detached) thread, which then crashes with SIGSEGV and leaves a core dump of
        hundreds of MB. While the model loads it doesn't look at the flag at all. 0.9.8 waits
        for the requests still running before it frees the model (audio.cpp#1480), so it no
        longer crashes, but a stop then waits for the sentence, and a user can still be on
        0.9.4 (a failed update or a rollback). SIGKILL runs none of that and never dumps core,
        and is instant on both. Nothing is lost: the engine keeps nothing worth
        saving. Its log is only read after a crash, not after a stop like this; the private
        folder with its config, log and eSpeak link is removed by :meth:`close`, once the
        process has gone; and the model files it unpacks under its TMPDIR are compared and
        rewritten at every start, so one cut off mid-write is put right the next time."""
        with _RUNNING_LOCK:
            _RUNNING.discard(self)
        if self._process is None:
            return
        self._process.kill()  # does nothing if it has already exited
        self._process.wait()
        self._process = None

    def _request_body(self, text: str) -> dict[str, object]:
        """The JSON body of one request to voice ``text``."""
        return {
            "model": "kokoro",
            "input": text,
            "voice": self.voice,
            "speed": self.voice_speed,
            "response_format": "wav",
            "options": {"seed": self.seed},
        }

    def _request(self, text: str) -> bytes:
        body = json.dumps(self._request_body(text)).encode()
        request = urllib.request.Request(
            f"{self._base_url}/v1/audio/speech",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        log_before = self._log_size()
        try:
            with _LOCAL.open(request, timeout=self._time_limit(text)) as response:
                data: bytes = response.read()
                return data
        except urllib.error.HTTPError as error:
            message = _error_message(error)
            if _PHONEME_LIMIT_MESSAGE in message:
                raise _PhonemeLimit(message) from error
            if self.backend != "vulkan":
                raise EngineError(message) from error
            # The reply names what it couldn't allocate ("Kokoro predictor tail tensors");
            # the log written during this request says why (ErrorOutOfDeviceMemory). The
            # reply doesn't say whose memory it was, so if the log says only the computer's
            # own (a CPU buffer), it isn't the card's. The server is still up, and may be
            # writing a line still: only whole ones count.
            log = _whole_lines(self._log_since(log_before))
            if out_of_graphics_memory(log) or (
                out_of_graphics_memory(message) and not out_of_computer_memory(log)
            ):
                raise GpuOutOfMemory(message) from error
            if graphics_card_lost(message) or graphics_card_lost(log):
                raise GpuDeviceLost(message) from error
            raise EngineError(message) from error
        except (OSError, http.client.HTTPException) as error:
            if isinstance(error, TimeoutError) or isinstance(
                getattr(error, "reason", None), TimeoutError
            ):  # while waiting for the reply, or (wrapped by urllib) for the connection
                raise _TimedOut(f"the voice engine didn't answer in time: {error}") from error
            raise _ConnectionLost(f"couldn't reach the voice engine: {error}") from error

    def loaded_device(self) -> int | None:
        """The device the server says the voice model is loaded on, or ``None`` if it doesn't
        say. ``/health`` only names the backend. Checked against audio.cpp 0.9.4 and 0.9.8 on
        this project's machines: ``GET /v1/models`` returns ``{"object": "list", "data": [{"id":
        "kokoro", "object": "model", "owned_by": "engine", "family": "kokoro_tts", "task":
        "tts", "mode": "offline", "device": 1, "loaded": true, "configured": true, "path":
        "..."}]}``, where ``device`` is the ``device`` index from the config (1 for the AMD
        860M after the NVIDIA card). On the CPU backend it says 0, which means nothing, so
        it's only read on Vulkan."""
        try:
            with _LOCAL.open(f"{self._base_url}/v1/models", timeout=5) as response:
                payload = json.loads(response.read())
        except (OSError, http.client.HTTPException, ValueError):
            return None
        models = payload.get("data") if isinstance(payload, dict) else None
        for model in models if isinstance(models, list) else ():
            if isinstance(model, dict) and model.get("id") == self.MODEL_ID and model.get("loaded"):
                device = model.get("device")
                return device if isinstance(device, int) and not isinstance(device, bool) else None
        return None

    def _healthy(self) -> bool:
        try:
            with _LOCAL.open(f"{self._base_url}/health", timeout=2) as response:
                payload = json.loads(response.read())
        except (OSError, http.client.HTTPException, ValueError):
            return False
        if not isinstance(payload, dict) or payload.get("status") != "ok":
            return False
        self._reported_backend = str(payload.get("backend", ""))
        return True

    def _server_config(self, port: int) -> dict[str, object]:
        return {
            "host": "127.0.0.1",
            "port": port,
            "backend": self.backend,  # the server defaults to CUDA, so always say
            **(
                {"device": self.device}
                if self.backend == "vulkan" and self.device is not None
                else {}
            ),
            "threads": self._threads,
            "lazy_load": False,
            "ui": False,
            "models": [
                {
                    "id": "kokoro",
                    "family": "kokoro_tts",
                    "path": str(local_path(KOKORO_Q8, self._root).resolve()),
                    "task": "tts",
                    "mode": "offline",
                    "default_voice_preset": {"voice_id": self.voice},
                    "default_request_options": {"speed": self.voice_speed},
                }
            ],
        }

    def _environment(self, private_dir: Path) -> dict[str, str]:
        espeak = (self._run or self._resolve())[1] / "espeakng_loader"
        data = espeak / "espeak-ng-data"
        if len(os.fsencode(data)) > _ESPEAK_PATH_LIMIT:
            # eSpeak can't take a long path; link to it from our private temp folder instead.
            link = private_dir / "espeak-ng-data"
            if not link.is_symlink():
                link.symlink_to(data.resolve(), target_is_directory=True)
            data = link
        cache = self._root / "cache" / "audiocpp-tmp"
        cache.mkdir(parents=True, exist_ok=True)
        return {
            **os.environ,
            "AUDIOCPP_ESPEAK_LIBRARY": str(espeak / "libespeak-ng.so.1"),
            "AUDIOCPP_ESPEAK_DATA": str(data),
            # The server unpacks model files under TMPDIR on every start and never removes
            # them; a fixed folder means they're reused instead of piling up in /tmp.
            "TMPDIR": str(cache),
            **(_NO_GRAPHICS_CARD if self.backend == "cpu" else {}),
            **(_STRIP_LANGUAGE_TAGS if AUDIOCPP_STRIPS_LANGUAGE_TAGS else {}),
        }


# eSpeak marks a word it reads in another language with tags ("(^k^o)" before a Korean word in
# English), which audio.cpp 0.9.8 leaves in, so Kokoro says their letters. Our patch to the
# engine build takes them out when this is set (manifest.AUDIOCPP_STRIPS_LANGUAGE_TAGS).
_STRIP_LANGUAGE_TAGS = {"AUDIOCPP_ESPEAK_STRIP_LANGUAGE_TAGS": "1"}


# On the CPU backend, the Vulkan build still starts Vulkan: the loader loads every graphics
# driver and ggml sets up each card it finds (checked on the maintainer's AMD 860M), though it
# never computes there. "Use graphics card" off means the card isn't touched at all, so a CPU
# run hides every device from ggml and gives the Vulkan loader no driver to load. (The CPU
# build has no Vulkan, so this changes nothing for it.)
_NO_GRAPHICS_CARD = {
    "GGML_VK_VISIBLE_DEVICES": "",
    "VK_DRIVER_FILES": "/nonexistent/tomecast-cpu-run.json",
    "VK_ICD_FILENAMES": "/nonexistent/tomecast-cpu-run.json",  # older loaders' name for it
}

# Every engine with a running process, so closing the window can stop them all at once.
_RUNNING: weakref.WeakSet[KokoroServer] = weakref.WeakSet()
_RUNNING_LOCK = threading.Lock()


def stop_all_engines() -> None:
    """Stop every engine this process is running, now (see :meth:`KokoroServer.abort`). The
    window calls this when it closes, so a long start-up or request can't hold it open."""
    with _RUNNING_LOCK:
        engines = list(_RUNNING)
    for engine in engines:
        engine.abort()


# Looked up once, here in the parent: loading a library in the forked child (before the
# engine starts) could deadlock if Tomecast has threads, as the desktop window will.
_PRCTL = ctypes.CDLL(None, use_errno=True).prctl
_PR_SET_PDEATHSIG = 1


def _stop_with_parent() -> None:
    """Runs in the engine's process before it starts: stop it if Tomecast itself dies.

    Linux sends the signal when the *thread* that started the engine exits, so the desktop
    window must start the engine from a thread that lives as long as the conversion. It's
    SIGKILL, like every other stop (see :meth:`KokoroServer._stop_process`).
    """
    _PRCTL(_PR_SET_PDEATHSIG, signal.SIGKILL)


def _has_exited(process: subprocess.Popen[bytes], grace: float = 2.0) -> bool:
    """Whether ``process`` has stopped. A crashed engine drops its connections a moment
    before the system reports it as exited, so this waits briefly instead of just looking."""
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        return False
    return True


class _PortTaken(Exception):
    """The engine exited at startup because its port was already in use."""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


def _duration(seconds: float) -> str:
    """``seconds`` in words: "25 minutes", or "30 seconds" under a minute and a half."""
    if seconds >= 90:
        return f"{round(seconds / 60)} minutes"
    whole = max(1, round(seconds))
    return f"{whole} second{'' if whole == 1 else 's'}"


def _error_message(error: urllib.error.HTTPError) -> str:
    try:
        payload = json.loads(error.read())
        message = str(payload["error"]["message"])
    except (ValueError, KeyError, TypeError):
        message = error.reason if isinstance(error.reason, str) else "unknown error"
    return f"the voice engine failed (HTTP {error.code}): {message}"


def _exit_status(code: int) -> str:
    """``"status 3"``, or the signal for a crash: ``"signal SIGSEGV"``."""
    if code < 0:
        try:
            return f"signal {signal.Signals(-code).name}"
        except ValueError:
            return f"signal {-code}"
    return f"status {code}"


def _tail(path: Path, lines: int = 20) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return "(no log)"


CPU_FALLBACK_NOTE = "The graphics card didn't work, so Tomecast used the CPU."
NO_DEVICE_NOTE = "No usable graphics card was found, so Tomecast used the CPU."
# The card ran out of memory (other programs were using it): as the engine started, or partway
# through a book. Each is one sentence for the command line, the window's banner and the done
# screen, so it reads right while the book is still being made and after.
OUT_OF_MEMORY_NOTE = (
    "The graphics card didn't have enough free memory, so Tomecast used the CPU (slower)."
)
RAN_OUT_OF_MEMORY_NOTE = (
    "The graphics card ran out of memory, so Tomecast carried on with the same voice on the "
    "CPU (slower)."
)
# The card was lost partway (its driver reset it, or crashed).
DEVICE_LOST_NOTE = (
    "The graphics card stopped working, so Tomecast carried on with the same voice on the CPU "
    "(slower)."
)


class AutoKokoro(KokoroServer):
    """Kokoro that picks its own hardware: the graphics card if it can, else the CPU.

    This is the one place the choice and the fallback live; the command line and the window
    both use it. With ``use_gpu`` it runs the Vulkan build, asks it which devices the installed
    drivers expose, and starts on the best one. If there is none, or the engine won't start on
    it (or reports another backend), it starts again on the CPU with the same build and sets
    :attr:`warning`. So does a crash restart partway through a book that comes back up on
    another backend, or won't start on the card again: the rest of the book, from the piece
    that failed, is voiced on the CPU. If the build doesn't answer when asked which devices
    there are (it waits up to :data:`~tomecast.hardware.LIST_TIMEOUT`: a busy machine's driver
    can take minutes), that isn't a card that doesn't work: it starts on the card anyway, on
    audio.cpp's own choice of device, and only that start failing moves it to the CPU.
    After :meth:`start`, :attr:`device_label` says what is in use ("CPU" or the card's name),
    :attr:`gpu_description` is the card's full description (or ``""``), and
    :attr:`fell_back` is True if the card was wanted and there is one, but the CPU is used
    because it didn't work, so the run says nothing about how a new build does on the card
    (it doesn't prove the engine build: :meth:`proves`). With no usable card (none listed, or
    a built-in GPU with too little free memory just then), the CPU is used as on a machine
    without one, so that isn't falling back. The self-check made sure the build sees every
    card the build in use sees.

    **Out of graphics memory.** If the card runs out of memory as the engine starts, or on a
    request partway through a book, the same build carries on on its CPU backend with the same
    voice, speed and seed, from the piece of text that failed (which is voiced again there, so
    nothing is skipped), and stays there until the engine is stopped: a book never goes back
    and forth. The next :meth:`start` (the next book) tries the card again.
    :attr:`out_of_memory` is then True and :attr:`warning` says so in one sentence. It isn't
    a crash or a broken build: it never counts towards "keeps crashing", a run that hit it
    never rolls a build back, and it proves only the builds other than the engine's
    (:meth:`proves`). None of this depends on the voice model: it's how audio.cpp's server
    reports the card's memory, so a second voice on the same server code
    (Ming, #11) gets it as it is.

    **The card lost** (``VK_ERROR_DEVICE_LOST``: its driver reset it, or crashed) is handled
    the same way, with :attr:`device_lost` set instead: a run never blames the build for it at
    once, but a just-switched build is rolled back once it has lost the card on 3 books
    (:func:`tomecast.downloads.lost_card`, #86).

    **The card hanging**, a piece of text that ran out of time there on a fresh engine too
    (:class:`EngineTooSlow`), is handled as the card lost, :attr:`device_lost` included. Not in
    the speed test (:attr:`when_slow` is "restart"), which gives a sentence one try: the book
    then starts on the card as if there had been no test.
    """

    def __init__(self, root: Path, *, use_gpu: bool = True, **kwargs: object) -> None:
        self.use_gpu = use_gpu
        self.warning: str | None = None
        self.fell_back = False
        self.out_of_memory = False
        self.device_lost = False
        self.device_label = "CPU"
        self.gpu_description = ""
        # Called once if the card list is slow to answer (hardware.SLOW_LISTING_SECS).
        self.on_slow_listing: Callable[[], None] | None = None
        super().__init__(root, backend="vulkan" if use_gpu else "cpu", **kwargs)  # type: ignore[arg-type]

    def __enter__(self) -> AutoKokoro:
        self.start()
        return self

    def start(self) -> None:
        if self._process is not None:
            return
        self.warning, self.fell_back = None, False
        self.out_of_memory = self.device_lost = False
        self.device_label, self.gpu_description = "CPU", ""
        if not self.use_gpu:
            super().start()
            return
        devices = self._list_devices()
        device = None
        if devices is not None:
            device = pick_device(devices)
            if device is None:
                # No usable card: the CPU side of this build, as on a machine without one, so
                # this isn't falling back, and a finished book proves the build. (The
                # self-check made sure the build sees every card the build in use sees.)
                self._use_cpu(NO_DEVICE_NOTE, fell_back=False)
                return
        # The card didn't answer when asked what it is (``None``: a busy machine's driver can
        # keep it waiting for minutes). That's neither "no card" nor a card that doesn't work,
        # so it's tried anyway, on audio.cpp's own choice of device, and the start decides.
        self.backend, self.device = "vulkan", device.index if device is not None else None
        try:
            super().start()
        except GpuOutOfMemory:
            self.out_of_memory = True  # before the CPU start, which could fail for its own reasons
            self._use_cpu(OUT_OF_MEMORY_NOTE)
            return
        except GpuDeviceLost:
            self.device_lost = True  # likewise
            self._use_cpu(CPU_FALLBACK_NOTE)
            return
        except GpuUnavailable:
            self._use_cpu(CPU_FALLBACK_NOTE)
            return
        description = device.description if device is not None else self._card_started_on()
        self.device_label = short_name(description)
        self.gpu_description = description

    def _card_started_on(self) -> str:
        """The card the server started on, when it was started without a device index (the
        card list didn't answer): the description ggml logged for the device the voice model
        is loaded on (:meth:`loaded_device`, else audio.cpp's default, device 0). It's the
        same description the card list gives, so speeds are kept under the same name. If the
        log doesn't say, the device's name as the card list would give it ("Vulkan0")."""
        loaded = self.loaded_device()
        index = loaded if loaded is not None else 0
        for line in self._log_since(self._log_offset).splitlines():
            if (found := _GGML_DEVICE.match(line.strip())) and int(found[1]) == index:
                return found[2].strip()
        return f"Vulkan{index}"

    def _list_devices(self) -> list[GpuDevice] | None:
        """The cards the build sees. Listed in :data:`_RUNNING`, so closing the window
        (:func:`stop_all_engines`) stops the listing at once instead of waiting it out; that
        raises :class:`~tomecast.downloads.Cancelled`, as a stopped start does. If the answer
        is slow, :attr:`on_slow_listing` is called once (the command line says why it waits)."""
        with _RUNNING_LOCK:
            _RUNNING.add(self)
        try:
            devices = list_devices(
                self.executable, cancelled=self._stopped, slow=self.on_slow_listing
            )
            self._stop_if_asked()
        finally:
            with _RUNNING_LOCK:
                _RUNNING.discard(self)
        return devices

    def _use_cpu(self, note: str, *, fell_back: bool = True) -> None:
        """Run on the CPU backend of the same build, and say why.

        :attr:`fell_back` is set before the CPU start, which could fail for its own reasons:
        the card was given up on either way, so a run that then fails on the CPU still says
        the card wasn't proven, and one that lost the card still counts against the build
        (:func:`tomecast.voices.lost_card_on`, #86)."""
        self.backend, self.device = "cpu", None
        self.fell_back = fell_back
        super().start()
        self.warning = note

    def proves(self, builds: Mapping[str, Path]) -> dict[str, Path]:
        """Which of ``builds`` (``Prepared.builds``) a book this engine finished proves: all of
        them, or after falling back from the card to the CPU (or once the card was lost or ran
        out of memory, even if the CPU start then failed), all but the engine build, which the
        card was never tried with (eSpeak NG and the rest worked as in any run)."""
        if not (self.fell_back or self.device_lost or self.out_of_memory):
            return dict(builds)
        return {slot: folder for slot, folder in builds.items() if slot != self._build.slot}

    def synthesize(self, text: str, output: Path) -> None:
        try:
            super().synthesize(text, output)
        except GpuOutOfMemory:
            self._stop_if_asked()  # stopped on purpose (Cancel): not the card failing
            self.out_of_memory = True  # before the CPU start, which could fail for its own reasons
            self._carry_on_on_cpu(RAN_OUT_OF_MEMORY_NOTE)
            super().synthesize(text, output)  # the same text again: nothing is skipped
        except GpuDeviceLost:  # before GpuUnavailable, which it is too
            self._stop_if_asked()
            self.device_lost = True  # likewise
            self._carry_on_on_cpu(DEVICE_LOST_NOTE)
            super().synthesize(text, output)  # the same text again: nothing is skipped
        except EngineTooSlow as error:
            if not error.on_card or self.when_slow != "again":
                raise
            # The card hung on this text twice, on a fresh engine too: as if it were lost.
            self._stop_if_asked()
            self.device_lost = True
            self._carry_on_on_cpu(DEVICE_LOST_NOTE)
            super().synthesize(text, output)  # the same text again: nothing is skipped
        except GpuUnavailable:
            # It crashed, and came back up on another backend or wouldn't start on the card
            # again (a driver reset, say).
            self._stop_if_asked()
            self._carry_on_on_cpu(CPU_FALLBACK_NOTE)
            super().synthesize(text, output)

    def _carry_on_on_cpu(self, note: str) -> None:
        """The card ran out of memory partway, was lost or hung, or a crash restart came back on
        another backend or wouldn't start on the card: start the same build again on its CPU
        backend (the voice, speed and seed are the engine's own, so they stay the same), keep
        it there for the rest of this run, and say why with ``note``. It's not a crash, so it
        isn't counted as one."""
        self.warning, self.fell_back = note, True
        self.device_label, self.gpu_description = "CPU", ""
        self._stop_process()
        self._start_again, self._unanswered = False, None  # what it gave up on was the card's
        self.backend, self.device = "cpu", None
        self._consecutive_restarts = 0
        self._launch()


# --- Installing, and checking a new build before switching to it ------------------------------

SELF_CHECK_TEXT = "Tomecast is checking that its voice works on this computer."


def check_build(
    root: Path,
    engine: Path,
    espeak: Path | None,
    *,
    backend: Literal["cpu", "vulkan"],
    device: int | None = None,
    cancelled: IsCancelled | None = None,
    server: type[KokoroServer] | None = None,
    listen: Callable[[Path, Path], CheckResult] | None = None,
) -> CheckResult:
    """Try the engine build in the folder ``engine``: ``None`` if it works, else why not.

    It must start with ``backend`` (and ``device``), ``/health`` must report that backend,
    the voice model must be loaded on ``device`` when the server says where it is, and
    :data:`SELF_CHECK_TEXT` must come out as audio that passes the same checks as a book's.
    ``espeak`` is the eSpeak NG build to use (``None``: the one in use). It gets the same
    time as a real run (a new build's first start on a graphics card compiles its shaders).
    If ``cancelled`` says the user stopped, this raises :class:`~tomecast.downloads.Cancelled`
    rather than report a failure. If the graphics card runs out of memory (other programs
    are using it), that says nothing about the build: the result is
    :class:`~tomecast.downloads.Inconclusive`, so nothing is switched or recorded. Nor does
    a check sentence that runs out of time on the CPU (:class:`EngineTooSlow`): a busy
    computer did that, not the build.
    ``server`` is the voice to check with (``None``: Kokoro; Ming's check passes its own).
    ``listen(engine, wav)``, if given, runs once the voice has stopped and its audio passed:
    the premium voice's check has the build's speech recogniser hear the WAV
    (:func:`tomecast.engines.recogniser.hears`), and what it returns is the verdict.
    """
    with tempfile.TemporaryDirectory(prefix="tomecast-check-") as folder:
        wav = Path(folder) / "check.wav"
        try:
            with (server or KokoroServer)(
                root,
                executable=engine / EXECUTABLE,
                espeak=espeak,
                backend=backend,
                device=device,
                cancelled=cancelled,
            ) as running:
                # A sentence that runs out of time fails the check at once: it's closed
                # straight after, so no fresh engine (and no second wait) is wasted on it.
                running.when_slow = "stop"
                if backend == "vulkan":
                    loaded = running.loaded_device()
                    if loaded is not None and loaded != device:
                        return (
                            f"the voice model was loaded on device {loaded}, not on the "
                            f"graphics card (device {device})"
                        )
                running.synthesize(SELF_CHECK_TEXT, wav)
        except (EngineError, OSError) as error:
            if cancelled is not None and cancelled():
                raise Cancelled from error
            if isinstance(error, GpuOutOfMemory):
                return Inconclusive(f"the graphics card ran out of memory: {error}")
            if isinstance(error, EngineTooSlow):  # its own words are for a book's run
                took = f"the voice engine took more than {_duration(error.limit)} to voice the"
                if not error.on_card:
                    # A busy computer, not the build (too_slow_on_the_cpu): no verdict.
                    return Inconclusive(
                        f"{took} check's sentence, so the computer was too busy to tell"
                    )
                return f"{took} check's sentence on the graphics card"
            return str(error) or type(error).__name__
        if problem := audio_problem(wav, SELF_CHECK_TEXT):
            return problem
        if listen is None:
            return None
        heard = listen(engine, wav)
        if heard is not None and cancelled is not None and cancelled():
            raise Cancelled  # stopped while listening, not a failure
        return heard


def self_check(
    root: Path,
    use_gpu: bool,
    cancelled: IsCancelled | None = None,
    *,
    server: type[KokoroServer] | None = None,
    listen: Callable[[Path, Path], CheckResult] | None = None,
) -> SelfCheck:
    """Kokoro's check of new engine and eSpeak builds, for a run with or without the card.
    (``server`` makes it another voice's check: Ming's, in :mod:`tomecast.engines.ming`,
    which also ``listen``s to the result: see :func:`check_build`.)

    Without the graphics card, the new builds must voice on the CPU. With it, they must voice
    on the card a run would use. If they fail there, the builds in use are tried on the card
    too: if those work, the new builds have failed; if those fail as well, the card (or its
    driver, or another program using it) is the problem, not the update, so the result is
    :class:`~tomecast.downloads.Inconclusive`: nothing is switched or recorded, and the next
    run checks again. A graphics-card build is never switched to on the strength of a CPU
    check while there's a card to use; only when no build has a usable card (so a run voices
    on that build's CPU side anyway) is it checked on the CPU.

    With the card, the new builds must first see every card the builds in use see: each
    ``gpu`` and ``igpu``, matched by its bus ID where both builds give one, else by what it
    is (:func:`~tomecast.hardware.same_card`), not by its index or its free memory just
    then. If one is missing, they have failed: runs would use another card, or the CPU, and
    a book made on the CPU because there's "no usable card" would prove builds the card was
    never tried with. So have new builds that don't
    answer at all (they crash or hang listing the cards) while the builds in use do: a run
    lists the cards first, so it would wait for them (up to 120 s) and couldn't pick the best
    card. Either way, the new build is asked once more on the retry before it counts. If no
    build answers, or the card runs out of memory (other programs are using it), there's no
    verdict. Otherwise each build's cards are listed once per check, retries included.

    When the builds in use are tried on the card the new ones failed on, it's by their own
    index for that card, found by its bus ID (:func:`~tomecast.hardware.index_in`): two
    builds can list two of the same card in different orders.
    """
    engine_slot = engine_asset(use_gpu).slot

    listed: dict[Path, list[GpuDevice] | None] = {}  # once per build, even when retried
    doubtful: set[Path] = set()  # new builds whose answer failed them: asked once more
    asked_again: set[Path] = set()

    def devices_of(engine: Path, *, again: bool = False) -> list[GpuDevice] | None:
        """The build's cards, listed once per check. With ``again``, a build whose answer
        failed it (no answer, or a card missing) is asked once more, on the check's retry, so
        one hiccup isn't a failure; never more than that."""
        retry = again and engine in doubtful and engine not in asked_again
        if engine not in listed or retry:
            if retry:
                asked_again.add(engine)
            listed[engine] = list_devices(engine / EXECUTABLE, cancelled=cancelled)
            if cancelled is not None and cancelled():
                raise Cancelled
        return listed[engine]

    def check(new: Mapping[str, Path], old: Mapping[str, Path]) -> CheckResult:
        new_engine, new_espeak = new[engine_slot], new.get(ESPEAK_NG.slot)
        old_engine, old_espeak = old.get(engine_slot), old.get(ESPEAK_NG.slot)
        if use_gpu:
            new_devices = devices_of(new_engine, again=True)
            # Always the build in use's cards too: the new build must see each of them.
            old_devices = devices_of(old_engine) if old_engine is not None else None
            if new_devices is None:
                if old_devices is not None:
                    # The build in use answered and this one didn't (it crashed or hung
                    # listing them, twice): that's this build failing, not the card. Every
                    # run lists the cards first, so it would wait for them (up to 120 s) and
                    # couldn't pick the best card, even if it voices on the card. Recorded,
                    # so it isn't asked again before every book until the failure expires.
                    doubtful.add(new_engine)
                    return (
                        "it couldn't list the graphics cards (it crashed or hung), and the "
                        "build in use could"
                    )
                # No build answered: that says nothing about whether there's a card, so a
                # CPU check couldn't stand in for one.
                return Inconclusive("the graphics card didn't answer when asked what it is")
            if missing := cards_missing(old_devices or [], new_devices):
                # A card the build in use sees (whatever its free memory just then) that this
                # one doesn't see at all. Runs would use another card, or the CPU, where "no
                # usable card" would prove a build the card was never tried with; and on a
                # built-in GPU the verdict would turn on its free memory. So it has failed.
                doubtful.add(new_engine)
                return f"it can't see the {missing[0].description} the build in use sees"
            device = pick_device(new_devices)
            seen = pick_device(old_devices or [])
            if device is None and seen is not None:
                # The build in use has a usable card, and this one sees it too (nothing is
                # missing), with less free memory just then: check it there all the same.
                device = next(card for card in new_devices if same_card(card, seen))
            elif not new_devices and old_engine is not None and old_devices is None:
                # This one sees nothing, and the build in use didn't answer: whether there's
                # a card is unknown, so a CPU check couldn't stand in for one.
                return Inconclusive("the graphics card didn't answer when asked what it is")
            if device is not None:
                problem = check_build(
                    root,
                    new_engine,
                    new_espeak,
                    backend="vulkan",
                    device=device.index,
                    cancelled=cancelled,
                    server=server,
                    listen=listen,
                )
                if problem is None or isinstance(problem, Inconclusive) or old_engine is None:
                    return problem  # out of memory on the card says nothing about any build
                # The same card, by the build in use's own index for it: two builds can list
                # two of the same card in different orders, and the build in use tried on the
                # other one would put the blame on the wrong thing.
                old_problem = check_build(
                    root,
                    old_engine,
                    old_espeak,
                    backend="vulkan",
                    device=index_in(old_devices, device),
                    cancelled=cancelled,
                    server=server,
                    listen=listen,
                )
                if old_problem is None:
                    return problem  # the card worked with the builds in use, not these
                return Inconclusive(f"the graphics card didn't work with any build: {problem}")
        return check_build(
            root, new_engine, new_espeak, backend="cpu", cancelled=cancelled, server=server,
            listen=listen,
        )  # fmt: skip

    return check


def kokoro_check(root: Path, use_gpu: bool, cancelled: IsCancelled | None = None) -> VoiceCheck:
    """Kokoro's :class:`~tomecast.downloads.VoiceCheck`: it runs on the engine build for the
    choice and on eSpeak NG. A voice added later (Ming, #11) adds its own, so a new engine
    build is switched to only once every installed voice that uses it has passed."""
    uses = frozenset({engine_asset(use_gpu).slot, ESPEAK_NG.slot})
    return VoiceCheck("Kokoro", uses, self_check(root, use_gpu, cancelled))


def prepare_voice(
    root: Path,
    use_gpu: bool,
    *,
    consent: Consent = lambda missing, updates: True,
    on_download: DownloadReporter | None = None,
    on_check: Callable[[], None] | None = None,
    cancelled: IsCancelled | None = None,
    take_over: bool = False,
    on_wait: Callable[[], None] | None = None,
) -> Prepared:
    """Install what a run needs (:func:`required_assets`), switching to new engine builds
    only once they pass :func:`kokoro_check`. See :func:`tomecast.downloads.prepare`; give
    its ``builds`` to the engine and the work folder."""
    return prepare(
        required_assets(use_gpu),
        root,
        check=[kokoro_check(root, use_gpu, cancelled)],
        consent=consent,
        on_download=on_download,
        on_check=on_check,
        cancelled=cancelled,
        take_over=take_over,
        on_wait=on_wait,
    )
