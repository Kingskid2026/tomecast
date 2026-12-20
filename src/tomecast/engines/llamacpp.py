"""Run a model with llama.cpp's ``llama-server``, for the AI add-ons (OCR and the cleanup
pass's judge). One small API, shared by every add-on:

* :class:`ServerConfig` says which program and model files to run, and how (threads, the
  graphics card, the context size, any extra options).
* :class:`LlamaServer` starts it, answers requests through it, and stops it. Use it as a
  context manager: it's always stopped on the way out, whatever happens.
* :meth:`LlamaServer.chat` sends one chat request and returns llama-server's JSON reply.
  :meth:`LlamaServer.stream_chat` streams the reply and can stop it part way (a ``guard``
  sees the text as it grows), which the OCR add-on's loop guard needs.
* :func:`placement` picks the build and the card: Tomecast's own llama.cpp build (manifest
  ``LLAMACPP_*``, #90), its Vulkan build on the graphics card the voice engine would use, and
  its CPU build otherwise. :func:`voice_card` and :func:`llama_device` are its two steps, for
  an add-on that must know the card before it downloads a build (the cleanup pass).

**Security.** The server listens on 127.0.0.1 only, on a free port, with a new random API key
for each run (llama.cpp's ``--api-key``, handed over in its environment variable
``LLAMA_API_KEY`` so other users can't read it from the process list). Every request carries
the key, so another program on the computer can't use the server. It's started tied to
Tomecast (:func:`tomecast.oslayer.start_tied`), so it never outlives it, in its own process
group, so a Ctrl-C in the terminal reaches Tomecast (which stops it) and never the server.
:func:`stop_all_servers` stops every running one at once (the window calls it when it
closes), a server still starting included.

**Errors are errors.** A server that doesn't start, an error reply, an error sent part way
through a streamed reply, and a stream that ends without saying it's finished all raise
:class:`LlamaServerError`, never a short reply: a caller can't mistake missing text for a
short answer.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from tomecast import manifest
from tomecast.downloads import Asset, build_in_use
from tomecast.engines.audiocpp import _NO_GRAPHICS_CARD
from tomecast.hardware import GpuDevice, list_devices, pick_device
from tomecast.oslayer import start_tied

# Only ever talks to its own server on 127.0.0.1, so any proxy settings are ignored.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
START_TIMEOUT = 180.0  # seconds to wait for the model to load
STOP_GRACE = 5.0  # seconds to wait after asking it to stop, before killing it
_KEY_VARIABLE = "LLAMA_API_KEY"  # llama-server reads --api-key from this too
_LOG_TAIL = 1500  # characters of the server's log quoted in an error


class LlamaServerError(RuntimeError):
    """llama-server didn't start, stopped, answered with an error, or broke a reply off."""


class LlamaServerTimeout(LlamaServerError):
    """llama-server didn't answer in time. It stops working on a request when the connection
    closes, so the next request starts straight away."""


@dataclass(frozen=True, slots=True)
class ServerConfig:
    """What :class:`LlamaServer` runs. ``gpu_layers=0`` keeps everything on the CPU: the
    server gets ``--device none`` and an environment that hides every card and gives the
    Vulkan loader no driver to load (see :func:`server_environment`), so a Vulkan build doesn't
    touch the card at all. Otherwise ``device`` names the card as llama-server lists it
    (``"Vulkan0"``, see :func:`placement`).
    """

    executable: Path  # llama-server
    model: Path  # the model (GGUF)
    mmproj: Path | None = None  # a vision model's picture part (GGUF), if it has one
    threads: int = 4
    context: int = 8192
    gpu_layers: int = 0  # 99 puts the whole model on the card
    device: str | None = None
    extra_args: tuple[str, ...] = ()  # more llama-server options, as the add-on needs them
    extra_env: Mapping[str, str] = field(default_factory=dict)
    log: Path | None = None  # keep the server's own log here; none: a temporary file
    start_timeout: float = START_TIMEOUT


def server_command(config: ServerConfig, port: int) -> list[str]:
    """The llama-server command line for ``config``, listening on 127.0.0.1:``port``. The API
    key isn't on it: it goes in the environment (see the module docstring)."""
    command = [
        str(config.executable),
        "--model", str(config.model),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--threads", str(config.threads),
        "--threads-batch", str(config.threads),
        "--ctx-size", str(config.context),
        "--parallel", "1",
        "--n-gpu-layers", str(config.gpu_layers),
        "--no-webui",
    ]  # fmt: skip
    if config.mmproj is not None:
        command += ["--mmproj", str(config.mmproj)]
    if config.gpu_layers == 0:
        command += ["--device", "none"]
        if config.mmproj is not None:
            command.append("--no-mmproj-offload")
    elif config.device:
        command += ["--device", config.device]
    return command + list(config.extra_args)


def server_environment(config: ServerConfig, key: str) -> dict[str, str]:
    """The environment llama-server starts with for ``config``, with the API key ``key``.

    ``--device none`` alone isn't enough on the CPU: a Vulkan build still starts the Vulkan
    loader, which loads every graphics driver and opens every card, so a broken or hung
    driver (often why the CPU is used) could still break the run. So a CPU run gets the same
    environment as audio.cpp's CPU runs: no card visible to ggml, and no driver for the loader
    to load. (The CPU build has no Vulkan, so this changes nothing for it.) ``extra_env``
    applies too, but can't bring a card back into a CPU run."""
    no_card = _NO_GRAPHICS_CARD if config.gpu_layers == 0 else {}
    return {**os.environ, **config.extra_env, **no_card, _KEY_VARIABLE: key}


@dataclass(slots=True)
class StreamedReply:
    """A streamed reply as read: its text, why the model finished (``"stop"``, ``"length"``),
    or why the ``guard`` stopped it (``stopped``), and llama-server's timings."""

    text: str = ""
    finish: str | None = None
    stopped: str | None = None
    timings: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def prompt_tokens(self) -> int:
        return _count(self.timings.get("prompt_n"))

    @property
    def generated_tokens(self) -> int:
        return _count(self.timings.get("predicted_n"))


def read_events(
    lines: Iterator[bytes],
    guard: Callable[[str], str | None] | None = None,
    check_every: int = 24,
) -> StreamedReply:
    """Read llama-server's streamed chat reply (server-sent events) until it ends or ``guard``
    names a reason to stop, which goes in ``stopped``. The guard sees the whole text so far
    every ``check_every`` characters, and once more at the end.

    Raises:
        LlamaServerError: if a piece isn't what llama-server sends, if it reports an error
            (it sends one part way through a reply as an ``error`` event, then ends the
            stream), or if the stream ends before the model said it had finished: then part
            of the reply is missing.
    """
    reply = StreamedReply()
    checked = 0
    for raw in lines:
        line = raw.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        try:
            event = json.loads(data)
            failure = event.get("error")
            choice = event["choices"][0] if event.get("choices") else {}
            delta = choice.get("delta") or {}
            piece = delta.get("content") if isinstance(delta, dict) else None
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            raise LlamaServerError(f"llama-server sent an unexpected reply: {error}") from error
        if failure is not None:
            if isinstance(failure, dict):
                failure = failure.get("message") or failure
            raise LlamaServerError(f"llama-server failed part way through a reply: {failure}")
        if isinstance(event.get("timings"), dict):
            reply.timings = event["timings"]
        if isinstance(piece, str):
            reply.text += piece
        if choice.get("finish_reason"):
            reply.finish = str(choice["finish_reason"])
        if guard is not None and len(reply.text) - checked >= check_every:
            checked = len(reply.text)
            if (reason := guard(reply.text)) is not None:
                reply.stopped = reason
                return reply
    if guard is not None and (reason := guard(reply.text)) is not None:
        reply.stopped = reason
        return reply
    if reply.finish is None:
        raise LlamaServerError("llama-server's reply broke off before the end")
    return reply


# Every server this process is running, so the window can stop them all when it closes.
_RUNNING: set[LlamaServer] = set()
_RUNNING_LOCK = threading.Lock()


def stop_all_servers() -> None:
    """Stop every llama-server this process is running, now (see :meth:`LlamaServer.abort`).
    A request in progress then fails with :class:`LlamaServerError`."""
    with _RUNNING_LOCK:
        servers = list(_RUNNING)
    for server in servers:
        server.abort()


class LlamaServer:
    """A running llama-server for one model: started on ``with`` (or :meth:`start`), stopped
    on the way out (or :meth:`stop`). One request at a time."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.port = 0
        self._key = ""
        self._process: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._log: Path | None = None
        self._own_log: Path | None = None  # a temporary folder this server made for its log
        self._aborted = False

    @property
    def pid(self) -> int | None:
        """The server's process ID while it runs (for measuring its memory)."""
        process = self._process
        return process.pid if process is not None else None

    @property
    def running(self) -> bool:
        process = self._process
        return process is not None and process.poll() is None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.stop()

    def start(self) -> None:
        """Start the server and wait until the model is loaded.

        It's known as running before its process is made, so :func:`stop_all_servers` can't
        miss one that's starting: a stop before the process is there stops it as soon as it
        is, and the start fails.

        Raises:
            LlamaServerError: if it can't be started, exits, or isn't ready within
                ``config.start_timeout`` seconds (it's stopped first), or if it was aborted
                before it started (:meth:`abort`, until :meth:`stop`): a Cancel that came
                first doesn't wait for the model to load.
        """
        if self._process is not None:
            return
        if self._aborted:
            raise LlamaServerError("llama-server was stopped")
        with _RUNNING_LOCK:
            _RUNNING.add(self)
        try:
            self._start()
        except BaseException:
            # Not ready, stopped, or interrupted while it waited (Ctrl-C): a server that
            # isn't handed to the caller is never left running.
            self.stop()
            raise

    def _start(self) -> None:
        self.port = _free_port()
        self._key = secrets.token_urlsafe(32)
        if self.config.log is not None:
            self._log = self.config.log
        else:
            self._own_log = Path(tempfile.mkdtemp(prefix="tomecast-llama-"))
            self._log = self._own_log / "server.log"
        env = server_environment(self.config, self._key)
        try:
            with self._log.open("ab") as log:
                process = start_tied(
                    server_command(self.config, self.port),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    # Its own process group, as for the voice engine: a Ctrl-C in the terminal
                    # reaches Tomecast, which stops it, and never the server itself (whose own
                    # shutdown would end a request as an error, not a stop). Windows has no
                    # process groups, and Popen ignores this there.
                    process_group=0,
                )
        except OSError as error:
            raise LlamaServerError(f"llama-server couldn't be started: {error}") from error
        with self._lock:
            self._process = process
            aborted = self._aborted
        if aborted:  # stopped while the process was being made: it never loads the model
            with contextlib.suppress(OSError):
                process.kill()
        self._wait_until_ready()

    def stop(self) -> None:
        """Stop the server and wait for it to exit. Safe to call more than once. A stopped
        server can be started again, even after :meth:`abort`."""
        with self._lock:
            process, self._process = self._process, None
        with _RUNNING_LOCK:
            _RUNNING.discard(self)
        if process is not None:
            _end(process)
        self._forget_log()
        self._aborted = False

    def abort(self) -> None:
        """Kill the server now, from any thread: a request in progress fails, and so does
        :meth:`start` if it hasn't started yet (it never loads the model). :meth:`stop` still
        tidies up afterwards."""
        self._aborted = True
        with self._lock:
            process = self._process
        if process is not None and process.poll() is None:
            with contextlib.suppress(OSError):
                process.kill()

    def chat(self, body: Mapping[str, Any], *, timeout: float) -> dict[str, Any]:
        """Send one chat request (``/v1/chat/completions``, not streamed) and return the
        reply's JSON.

        Raises:
            LlamaServerTimeout: if there's no answer within ``timeout`` seconds.
            LlamaServerError: if the server isn't running or answers with an error.
        """
        request = self._request(dict(body, stream=False))
        try:
            with _LOCAL.open(request, timeout=timeout) as response:
                payload = json.loads(response.read())
        except Exception as error:
            raise self._failure(error, timeout) from None
        if not isinstance(payload, dict):
            raise LlamaServerError(f"llama-server sent an unexpected reply: {payload!r:.300}")
        return payload

    def stream_chat(
        self,
        body: Mapping[str, Any],
        *,
        timeout: float,
        guard: Callable[[str], str | None] | None = None,
        check_every: int = 24,
    ) -> StreamedReply:
        """Send one chat request and stream the reply (see :func:`read_events`). If ``guard``
        names a reason to stop, the connection is closed, which makes llama-server stop
        generating, and the reply so far comes back with ``stopped`` set. ``timeout`` is the
        longest wait for the next piece of the reply.

        Raises:
            LlamaServerTimeout: if a piece doesn't come within ``timeout`` seconds.
            LlamaServerError: if the server isn't running, answers with an error, or the
                reply breaks off.
        """
        request = self._request(dict(body, stream=True), stream=True)
        started = time.monotonic()
        try:
            with _LOCAL.open(request, timeout=timeout) as response:
                reply = read_events(iter(response.readline, b""), guard, check_every)
        except LlamaServerError:
            self._settle()
            if self._aborted or not self.running:
                raise LlamaServerError(self._stopped_message()) from None
            raise
        except Exception as error:
            raise self._failure(error, timeout) from None
        reply.seconds = time.monotonic() - started
        return reply

    # --- Inside ------------------------------------------------------------------------------

    def _request(self, body: Mapping[str, Any], *, stream: bool = False) -> urllib.request.Request:
        if not self.running:
            raise LlamaServerError(self._stopped_message())
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}
        if stream:
            headers["Accept"] = "text/event-stream"
        return urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
        )

    def _failure(self, error: BaseException, timeout: float) -> LlamaServerError:
        if isinstance(error, urllib.error.HTTPError):
            detail = error.read().decode("utf-8", "replace")[:300]
            return LlamaServerError(f"llama-server answered {error.code}: {detail}")
        reason = error.reason if isinstance(error, urllib.error.URLError) else error
        if isinstance(reason, TimeoutError) and not self._aborted:
            return LlamaServerTimeout(f"llama-server didn't answer within {timeout:.0f} s")
        self._settle()
        if self._aborted or not self.running:
            return LlamaServerError(self._stopped_message())
        if isinstance(error, ValueError | OSError | http.client.HTTPException):
            return LlamaServerError(f"couldn't read llama-server's reply: {error}")
        return LlamaServerError(f"couldn't reach llama-server: {error}")

    def _settle(self, seconds: float = 1.0) -> None:
        """Give a server that's going (killed, or crashed) a moment to exit: its connection
        closes just before it does, and it should be seen as stopped, not as a bad reply."""
        process = self._process
        if process is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=seconds)

    def _stopped_message(self) -> str:
        if self._aborted:
            return "llama-server was stopped"
        tail = self._tail()
        return "llama-server isn't running" + (f":\n{tail}" if tail else "")

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + self.config.start_timeout
        url = f"http://127.0.0.1:{self.port}/health"
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {self._key}"})
        while time.monotonic() < deadline:
            process = self._process
            if self._aborted:
                raise LlamaServerError("llama-server was stopped")
            if process is None or process.poll() is not None:
                tail = self._tail()
                raise LlamaServerError(
                    "llama-server stopped while loading the model" + (f":\n{tail}" if tail else "")
                )
            try:
                with _LOCAL.open(request, timeout=2) as response:
                    ready = response.status == 200
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                ready = False
            # Ready, and still running: a server that couldn't have the port (another program
            # took it after _free_port looked) exits, and what answered isn't ours.
            if ready and process.poll() is None:
                return
            time.sleep(0.25)
        raise LlamaServerError(
            f"llama-server didn't load the model within {self.config.start_timeout:.0f} s"
        )

    def _tail(self) -> str:
        if self._log is None:
            return ""
        try:
            text = self._log.read_text("utf-8", "replace")
        except OSError:
            return ""
        return text[-_LOG_TAIL:].strip()

    def _forget_log(self) -> None:
        if self._own_log is not None:
            shutil.rmtree(self._own_log, ignore_errors=True)
            self._own_log = None
            self._log = None


def _end(process: subprocess.Popen[bytes]) -> None:
    """Stop ``process``: ask, then kill it if it hasn't gone within :data:`STOP_GRACE` (it
    finishes the reply in hand before obeying, which on a slow CPU can take a minute)."""
    if process.poll() is None:
        with contextlib.suppress(OSError):
            process.terminate()
        try:
            process.wait(timeout=STOP_GRACE)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                process.kill()
    with contextlib.suppress(subprocess.SubprocessError):
        process.wait(timeout=STOP_GRACE)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


# --- Which build, and which card ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LlamaDevice:
    """A card as ``llama-server --list-devices`` lists it."""

    name: str  # "Vulkan0": what --device takes
    description: str  # "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU"
    total_mib: int
    free_mib: int


_DEVICE_LINE = re.compile(r"^\s*(\w+\d+):\s+(.*?)\s+\((\d+) MiB, (\d+) MiB free\)\s*$")


def parse_devices(text: str) -> list[LlamaDevice]:
    """The cards in ``llama-server --list-devices``'s output (``Vulkan0: NVIDIA … (8151 MiB,
    7130 MiB free)``)."""
    devices = []
    for line in text.splitlines():
        if match := _DEVICE_LINE.match(line):
            name, description, total, free = match.groups()
            devices.append(LlamaDevice(name, description, int(total), int(free)))
    return devices


# How long to wait for a build to list the cards. It takes moments, but on a machine busy with
# other work, llama-server took up to 76 s and audio.cpp 43 s (two RTX 3090s, load ~120).
LISTING_TIMEOUT = 120.0

# Why the card that was wanted isn't used: the start of one sentence each, which
# on_the_cpu() ends with what Tomecast then does on the CPU. Said before the work starts.
CARD_NO_ANSWER = "The graphics card didn't answer in time"
CARD_NOT_LISTED = "The graphics cards couldn't be listed"
NO_CARD = "There's no graphics card worth using here"
NO_VOICE_BUILD = "The voice engine's graphics card build isn't installed"
NO_LLAMA_BUILD = "llama.cpp's graphics card build isn't installed"
CARD_NOT_SEEN = "llama.cpp doesn't see the graphics card the voice uses"

READING_PAGES = "reads the pages"  # what OCR does


def on_the_cpu(why: str, work: str = READING_PAGES) -> str:
    """The sentence for the user: ``why`` the card isn't used, so Tomecast does ``work`` on
    the CPU ("The graphics card didn't answer in time, so Tomecast reads the pages on the
    CPU.")."""
    return f"{why}, so Tomecast {work} on the CPU."


# OCR's sentences.
CARD_NO_ANSWER_NOTE = on_the_cpu(CARD_NO_ANSWER)
CARD_NOT_LISTED_NOTE = on_the_cpu(CARD_NOT_LISTED)
NO_CARD_NOTE = on_the_cpu(NO_CARD)
NO_VOICE_BUILD_NOTE = on_the_cpu(NO_VOICE_BUILD)
NO_LLAMA_BUILD_NOTE = on_the_cpu(NO_LLAMA_BUILD)
CARD_NOT_SEEN_NOTE = on_the_cpu(CARD_NOT_SEEN)


def llama_devices(
    executable: Path,
    timeout: float = LISTING_TIMEOUT,
    cancelled: Callable[[], bool] | None = None,
) -> list[LlamaDevice] | None:
    """The cards ``executable`` (llama-server) sees, or ``None`` if it couldn't tell (it's
    missing, failed, hung past ``timeout``, or ``cancelled`` said the user stopped). Never
    raises."""
    try:
        process = subprocess.Popen(
            [str(executable), "--list-devices"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                output, _ = process.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline or (cancelled is not None and cancelled()):
                    return None
    finally:
        if process.returncode is None:
            process.kill()
            with contextlib.suppress(subprocess.SubprocessError):
                process.wait(timeout=5)
        if process.stdout is not None:
            process.stdout.close()
    if process.returncode != 0:
        return None
    return parse_devices(output.decode(errors="replace"))


def device_for(
    card: GpuDevice | None,
    devices: Sequence[LlamaDevice],
    voice_devices: Sequence[GpuDevice] = (),
) -> LlamaDevice | None:
    """The llama.cpp device that is ``card`` (the voice engine's choice, from its listing
    ``voice_devices``), matched by its description, as two builds may number the cards
    differently. ``None`` if it isn't there.

    Two or more cards of the same model (two RTX 3090s) are told apart by their place among
    the cards of that model, which both builds list in the same order. If the two listings
    don't line up (not the same number of them), the one with the most free memory is used,
    as the voice engine picks."""
    if card is None:
        return None
    same = [device for device in devices if device.description == card.description]
    if len(same) <= 1:
        return same[0] if same else None
    twins = [device for device in voice_devices if device.description == card.description]
    places = [number for number, twin in enumerate(twins) if twin.index == card.index]
    if len(twins) == len(same) and len(places) == 1:
        return same[places[0]]
    return max(same, key=lambda device: device.free_mib)


def build_for(use_card: bool) -> Asset:
    """The llama.cpp build to download: the Vulkan build to use the graphics card (it also
    runs on the CPU, so it's never a dead end), else the smaller CPU build."""
    return manifest.LLAMACPP_VULKAN if use_card else manifest.LLAMACPP_CPU


def executable(asset: Asset, root: Path) -> Path | None:
    """llama-server in the build of ``asset`` in use under ``root``, if it's there."""
    folder = build_in_use(asset, root)
    if folder is None:
        return None
    program = folder / manifest.LLAMACPP_SERVER
    return program if program.is_file() and os.access(program, os.X_OK) else None


@dataclass(frozen=True, slots=True)
class Placement:
    """Where an add-on's model runs: ``executable`` is llama-server, ``device`` the card
    (``None``: the CPU) and ``description`` the card's full name (``""`` on the CPU).
    ``reason`` says why the CPU is used when the card was wanted (``None`` otherwise)."""

    executable: Path
    device: str | None = None
    description: str = ""
    reason: str | None = None


def placement(
    root: Path, use_gpu: bool, cancelled: Callable[[], bool] | None = None
) -> Placement | None:
    """Where to run: on the graphics card the voice engine would use (:func:`voice_card`),
    through llama.cpp's Vulkan build, when the card is wanted and that build sees it
    (:func:`llama_device`); otherwise on the CPU, with whichever build is installed (the CPU
    build, else the Vulkan build with ``--device none``), and with the ``reason`` if the card
    was wanted. ``None`` if no llama.cpp build is installed. Each listing waits up to
    :data:`LISTING_TIMEOUT` seconds, or until ``cancelled`` says the user stopped."""
    vulkan = executable(manifest.LLAMACPP_VULKAN, root)
    why: str | None = None
    if use_gpu and vulkan is None:
        why = NO_LLAMA_BUILD
    elif use_gpu and vulkan is not None:
        found = voice_card(root, cancelled)
        device = found if isinstance(found, str) else llama_device(vulkan, found, cancelled)
        if isinstance(device, LlamaDevice):
            return Placement(vulkan, device.name, device.description)
        why = device
    cpu = executable(manifest.LLAMACPP_CPU, root) or vulkan
    if cpu is None:
        return None
    return Placement(cpu, reason=None if why is None else on_the_cpu(why))


@dataclass(frozen=True, slots=True)
class VoiceCard:
    """The graphics card the voice engine would use (``card``, ``None`` if there's none worth
    using: :func:`tomecast.hardware.pick_device`), and every card its Vulkan build lists
    (``listed``), which tells two of the same card apart (:func:`device_for`)."""

    card: GpuDevice | None
    listed: tuple[GpuDevice, ...] = ()


def voice_card(root: Path, cancelled: Callable[[], bool] | None = None) -> VoiceCard | str:
    """The card the voice engine would use, as the voice engine's own Vulkan build lists the
    cards, or why that can't be told: :data:`NO_VOICE_BUILD`, :data:`CARD_NO_ANSWER` or
    :data:`CARD_NOT_LISTED`. The listing waits up to :data:`LISTING_TIMEOUT` seconds, or until
    ``cancelled`` says the user stopped."""
    from tomecast.engines.audiocpp import AUDIOCPP_VULKAN, EXECUTABLE

    folder = build_in_use(AUDIOCPP_VULKAN, root)
    if folder is None:
        return NO_VOICE_BUILD
    began = time.monotonic()
    cards = list_devices(folder / EXECUTABLE, timeout=LISTING_TIMEOUT, cancelled=cancelled)
    if cards is None:
        return _no_listing(began)
    return VoiceCard(pick_device(cards), tuple(cards))


def llama_device(
    vulkan: Path, found: VoiceCard, cancelled: Callable[[], bool] | None = None
) -> LlamaDevice | str:
    """The device that llama.cpp's Vulkan build (``vulkan``, its llama-server) has for the
    voice engine's card, or why there's none: :data:`NO_CARD`, :data:`CARD_NO_ANSWER`,
    :data:`CARD_NOT_LISTED` or :data:`CARD_NOT_SEEN`. Its listing waits as
    :func:`voice_card`'s does."""
    if found.card is None:
        return NO_CARD
    began = time.monotonic()
    devices = llama_devices(vulkan, LISTING_TIMEOUT, cancelled)
    if devices is None:
        return _no_listing(began)
    device = device_for(found.card, devices, found.listed)
    return device if device is not None else CARD_NOT_SEEN


def _no_listing(began: float) -> str:
    """Why a listing that gave no answer didn't: it ran out of time, or it failed."""
    if time.monotonic() - began >= LISTING_TIMEOUT:
        return CARD_NO_ANSWER
    return CARD_NOT_LISTED
