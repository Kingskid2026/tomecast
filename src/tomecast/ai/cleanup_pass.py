"""The AI cleanup pass: "Tidy up with AI" in the window, ``--ai-cleanup`` in the terminal.

Off by default. When the user turns it on, it runs on the book as its reader made it, before
the cleanup rules (:func:`tomecast.cleanup.clean`): it downloads LFM3-1.7B and a llama.cpp
build once (after the user has seen the licence), starts ``llama-server`` on this computer
(:mod:`tomecast.ai.llama`, on the shared runner :mod:`tomecast.engines.llamacpp`), has the
judge leave out stray lines and start chapters (:func:`tomecast.ai.judge.judge_book`, which
never changes a word), and stops the server.

**Where it runs.** On the graphics card when the card is wanted (``use_gpu``) and the voice
engine would use a discrete one: the same card, through llama.cpp's Vulkan build, with the
whole model on it. There the pass takes seconds where the CPU takes minutes
(docs/architecture.md, section 2). Otherwise, a built-in GPU included, on the CPU, with
llama.cpp's CPU build: the card is known before anything is downloaded
(:func:`tomecast.engines.llamacpp.voice_card`), so a computer without one never downloads the
Vulkan build for the pass. On the CPU it takes fewer threads when the computer is busy
(:func:`tomecast.machine.model_threads`). If the card's build is declined or its download
fails, or the card doesn't start (out of memory, say), the pass runs on the CPU; if it stops
working part way, the pass carries on on the CPU, asking the request that failed again there
(:class:`_CardThenCpu`). On the CPU after a card failure it runs the CPU build when that's here
(it loads no graphics driver). :attr:`PassResult.warning` says so; if the CPU fails too, the
note says both did.

It never stops a conversion. If the download is declined or fails, the server won't start,
or the model keeps timing out or stops, the book is cleaned by the rules alone (or keeps the
edits made before the pass stopped), and :attr:`PassResult.note` says so, for the user. So is
it after any error the pass didn't expect, including a failed safety check
(:class:`tomecast.ai.judge.EditCheckError`): the pass's edits are thrown away whole. Only the
user stopping it (``cancelled``) stops it without a note.
"""

from __future__ import annotations

import contextlib
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path

from tomecast import downloads
from tomecast.ai.judge import (
    JsonModel,
    JudgedBook,
    JudgeOptions,
    Message,
    ModelError,
    Reply,
    Stats,
    judge_book,
    request_timeout,
)
from tomecast.ai.llama import LlamaError, LlamaModel, judge_config
from tomecast.book import Book
from tomecast.downloads import Asset
from tomecast.engines import llamacpp
from tomecast.engines.llamacpp import LlamaDevice, ServerConfig, VoiceCard
from tomecast.machine import idle_cpus, model_threads, voice_threads
from tomecast.manifest import (
    AI_CLEANUP_ASSETS,
    LFM3_LICENCE,
    LFM3_QAD_Q4_0,
    LLAMACPP_ASSETS,
    LLAMACPP_CPU,
    LLAMACPP_SERVER,
    LLAMACPP_VULKAN,
)

# What the pass downloads on the CPU: llama.cpp's CPU build and the model. With a graphics
# card it's the Vulkan build instead of the CPU build (1.08 GB in all).
ASSETS = AI_CLEANUP_ASSETS
DOWNLOAD_BYTES = sum(asset.size for asset in ASSETS)  # 1.07 GB
LICENCE = LFM3_LICENCE
MODEL_NAME = "LFM3-1.7B by Liquid AI"

# What the user is told when the pass can't run or stops early. The book is still converted.
RULES_ALONE = "so the book is cleaned by the rules alone"
DECLINED_NOTE = f"The AI pass's files weren't downloaded, {RULES_ALONE}."

# Why the pass runs on the CPU when the card was wanted: llamacpp.on_the_cpu() ends each reason
# with this ("The graphics cards couldn't be listed, so Tomecast runs the AI pass on the CPU.").
ON_THE_CPU = "runs the AI pass"
CARD_FAILED_NOTE = "The graphics card didn't work for the AI pass, so Tomecast runs it on the CPU."
CARD_LOST_NOTE = (
    "The graphics card stopped working during the AI pass, so Tomecast carried on with it on "
    "the CPU."
)
# The card stopped working part way and the CPU couldn't take over: the judge's note then says
# the pass stopped, and why.
CARD_LOST_CPU_FAILED_NOTE = (
    "The graphics card stopped working during the AI pass, and the pass couldn't carry on on "
    "the CPU."
)
# Why the pass runs on the CPU when the card's files couldn't be downloaded (a network error,
# not a no): on_the_cpu() finishes the sentence.
CARD_FILES_FAILED = "The AI pass's graphics card files couldn't be downloaded"

# A server config -> a running model, as a context manager: LlamaModel, or a stand-in in the
# tests.
ServerFactory = Callable[[ServerConfig], AbstractContextManager[JsonModel]]


@dataclass(frozen=True, slots=True)
class Running:
    """Where the pass runs, said once the model is loaded: ``card`` is the graphics card's
    full name (``""``: the CPU), ``threads`` the CPU threads, and ``warning`` why the card
    isn't used when it was wanted (``None`` otherwise)."""

    card: str
    threads: int
    warning: str | None = None


@dataclass(frozen=True, slots=True)
class PassResult:
    """What the AI pass did."""

    book: Book  # the book to clean: the judged book, or the book as read if the pass didn't run
    judged: JudgedBook | None  # None when the pass didn't run
    note: str | None = None  # for the user: why the pass didn't run, or stopped early
    seconds: float = 0.0  # how long the judging took (the download and start-up aside)
    stats: Stats | None = None
    card: str = ""  # the graphics card it started on ("": the CPU)
    # For the user: why it ran on the CPU when the card was wanted, or moved there part way.
    warning: str | None = None


def gigabytes(size: int) -> str:
    """A download's size as the window and the terminal say it: "1.07 GB"."""
    return f"{size / 1_000_000_000:.2f} GB"


def is_installed(root: Path) -> bool:
    """Whether the pass's files are on this computer: the model and a llama.cpp build (a
    quick look: the files are checked when the pass runs). Turning the pass on then asks
    nothing; on a computer with a graphics card, the card's build may still be downloaded
    the first time, as the voice's builds are."""
    return not downloads.needs_download(LFM3_QAD_Q4_0, root, verify=False) and any(
        not downloads.needs_download(build, root, verify=False) for build in LLAMACPP_ASSETS
    )


def check_build(builds: Mapping[str, Path], current: Mapping[str, Path]) -> str | None:
    """The self-check for a new llama.cpp build (see :func:`tomecast.downloads.prepare`):
    its server must start and say its version."""
    for asset in LLAMACPP_ASSETS:
        folder = builds.get(asset.slot)
        if folder is None:
            continue
        try:
            result = subprocess.run(
                [str(folder / LLAMACPP_SERVER), "--version"],
                capture_output=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return f"llama-server didn't run: {error}"
        if result.returncode != 0:
            return f"llama-server --version failed: {result.stderr[-300:].decode(errors='replace')}"
    return None


@dataclass(frozen=True, slots=True)
class _Plan:
    """Where the pass is to run, as far as it can be known before anything is downloaded: on
    ``card`` (the voice engine's, a discrete one), or on the CPU, with ``why`` the card that
    was wanted isn't used (``None`` if it wasn't wanted, or is built in)."""

    card: VoiceCard | None = None
    why: str | None = None


def _plan(root: Path, use_gpu: bool, cancelled: Callable[[], bool] | None) -> _Plan:
    if not use_gpu:
        return _Plan()
    try:
        found = llamacpp.voice_card(root, cancelled)
    except Exception:  # a bug, or a data folder it can't read: never fatal
        return _Plan(why=llamacpp.CARD_NOT_LISTED)
    if isinstance(found, str):
        return _Plan(why=found)
    if found.card is None:
        return _Plan(why=llamacpp.NO_CARD)
    if found.card.kind != "gpu":
        # A built-in GPU shares the computer's memory and wasn't measured for the pass: the
        # CPU, as designed, so there's nothing to explain.
        return _Plan()
    return _Plan(card=found)


def assets_for(root: Path, card: bool) -> tuple[Asset, Asset]:
    """What the pass needs: a llama.cpp build and the model. For the card, the Vulkan build.
    On the CPU, the CPU build, unless only the Vulkan build is here (it runs on the CPU just
    the same), so nothing more is downloaded."""
    if card:
        return (LLAMACPP_VULKAN, LFM3_QAD_Q4_0)
    if not downloads.is_usable(LLAMACPP_CPU, root) and downloads.is_usable(LLAMACPP_VULKAN, root):
        return (LLAMACPP_VULKAN, LFM3_QAD_Q4_0)
    return (LLAMACPP_CPU, LFM3_QAD_Q4_0)


def _prepare(
    root: Path,
    plan: _Plan,
    *,
    consent: downloads.Consent,
    on_download: downloads.DownloadReporter | None,
    cancelled: Callable[[], bool] | None,
) -> tuple[Asset, downloads.Prepared, _Plan]:
    """Download what the pass needs where it's to run (see :func:`tomecast.downloads.prepare`)
    and return the llama.cpp build it runs. If the card's build was declined, or its download
    failed, the pass runs on the CPU with the files that are here, without asking again.

    Raises:
        DownloadDeclined: if the user said no to the files it can't run without.
        DownloadError: (or another error) if a download failed and the files that are here
            can't run the pass on the CPU either.
    """
    build, model = assets_for(root, plan.card is not None)
    failed: Exception | None = None
    try:
        prepared = downloads.prepare(
            (build, model),
            root,
            check=check_build,
            consent=consent,
            on_download=on_download,
            cancelled=cancelled,
        )
    except downloads.Cancelled:
        raise
    except downloads.DownloadDeclined:
        if plan.card is None:
            raise
        why = llamacpp.NO_LLAMA_BUILD
    except Exception as error:  # a failed download: the CPU may still run what's here
        if plan.card is None:
            raise
        failed = error
        why = f"{CARD_FILES_FAILED} ({_first_line(error)})"
    else:
        return build, prepared, plan
    build, model = assets_for(root, False)
    try:
        prepared = downloads.prepare(
            (build, model),
            root,
            check=check_build,
            consent=lambda missing, updates: False,  # asked once already
            cancelled=cancelled,
        )
    except downloads.DownloadDeclined:
        if failed is not None:  # the CPU's files aren't here either: the download's error
            raise failed from None
        raise
    return build, prepared, _Plan(why=why)


# The most characters of an error the user is shown (a failed check quotes the book's line).
_ERROR_CHARACTERS = 200


def _first_line(error: BaseException) -> str:
    text = str(error).strip()
    line = text.splitlines()[0] if text else type(error).__name__
    return line if len(line) <= _ERROR_CHARACTERS else line[: _ERROR_CHARACTERS - 1] + "\u2026"


def run_pass(
    book: Book,
    root: Path,
    *,
    consent: downloads.Consent,
    on_download: downloads.DownloadReporter | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    on_start: Callable[[], None] | None = None,
    threads: int | None = None,
    server: ServerFactory | None = None,
    use_gpu: bool = False,
    on_running: Callable[[Running], None] | None = None,
) -> PassResult:
    """Run the AI pass over the book (see the module docstring).

    ``consent`` is asked before anything is downloaded (with what's missing; see
    :func:`tomecast.downloads.prepare`), ``on_download`` reports each download's progress,
    ``on_start`` is called once the files are ready and the model is starting,
    ``on_running`` once it's loaded (where it runs), and ``progress`` after each chapter
    (done, total). ``use_gpu`` lets it run on the graphics card (see the module docstring).
    ``threads`` defaults to the hardware scan's count, fewer while the computer is busy, and
    ``server`` starts the model (llama-server).

    Any other error returns the book as read, with a note: the pass never stops a
    conversion.

    Raises:
        tomecast.downloads.Cancelled: if ``cancelled`` said so while files were being
            downloaded or installed. A stop while judging returns the book as read instead.
    """

    def stop() -> bool:
        return cancelled is not None and cancelled()

    plan = _plan(root, use_gpu, cancelled)
    if stop():
        return PassResult(book, None)
    try:
        build, prepared, plan = _prepare(
            root, plan, consent=consent, on_download=on_download, cancelled=cancelled
        )
    except downloads.Cancelled:
        raise
    except downloads.DownloadDeclined:
        return PassResult(book, None, DECLINED_NOTE)
    except Exception as error:  # a failed download, a full disk, or a bug: never fatal
        return PassResult(
            book, None, f"The AI pass's files couldn't be downloaded ({_first_line(error)}), "
            f"{RULES_ALONE}."
        )  # fmt: skip
    folder = prepared.builds.get(build.slot) or downloads.local_path(build, root)
    executable = folder / LLAMACPP_SERVER
    device: LlamaDevice | None = None
    why = plan.why
    if plan.card is not None:
        try:
            found = llamacpp.llama_device(executable, plan.card, cancelled)
        except Exception:  # a bug, or a build that won't run: never fatal, the CPU will do
            found = llamacpp.CARD_NOT_LISTED
        if isinstance(found, LlamaDevice):
            device = found
        else:
            why = found
    if stop():
        return PassResult(book, None)
    if on_start is not None:
        on_start()
    # The user's Stop is seen as each server starts, so one that comes as the model moves to
    # the CPU never waits for it to load (LlamaModel.start).
    start: ServerFactory = server or (lambda config: LlamaModel(config, cancelled=stop))
    warning = None if why is None else llamacpp.on_the_cpu(why, ON_THE_CPU)
    card = ""
    card_failed: list[BaseException] = []  # the card's start-up error, if it didn't start
    loaded = False  # a model started, on the card or the CPU
    stats = Stats()
    began = time.monotonic()
    try:
        # Fewer threads while the computer is busy: llama.cpp's threads stall when they have
        # to share their CPUs (machine.model_threads).
        count = threads or model_threads(voice_threads(), idle_cpus())
        config = judge_config(
            executable,
            downloads.local_path(LFM3_QAD_Q4_0, root),
            threads=count,
            device=device.name if device is not None else None,
        )
        with contextlib.ExitStack() as stack:
            if device is None:
                model: JsonModel = stack.enter_context(start(config))
            else:
                on_cpu = replace(
                    config, gpu_layers=0, device=None, executable=_cpu_build(root, executable)
                )
                model = _on_card(start, config, on_cpu, stack, stop, card_failed.append)
                card = device.description if isinstance(model, _CardThenCpu) else ""
                warning = None if card else CARD_FAILED_NOTE
            loaded = True
            if on_running is not None:
                on_running(Running(card, count, warning))
            try:
                judged = judge_book(
                    book, model, stats=stats, progress=progress, cancelled=cancelled
                )
            finally:
                if isinstance(model, _CardThenCpu) and model.moved:
                    warning = CARD_LOST_CPU_FAILED_NOTE if model.cpu_failed else CARD_LOST_NOTE
    except Exception as error:  # the server, the model, a failed check or a bug: never fatal
        if stop():
            return PassResult(book, None)
        reason = _first_line(error)
        if not isinstance(error, LlamaError | OSError):
            reason = f"{type(error).__name__}: {reason}"  # one it didn't expect: say what it was
        where = ""
        if card_failed and not loaded:  # the card didn't start, then the CPU didn't either
            where, warning = " on the graphics card or on the CPU", None
        note = f"The AI pass couldn't run{where} ({reason}), {RULES_ALONE}."
        return PassResult(book, None, note, card=card, warning=warning)
    seconds = time.monotonic() - began
    if stop():
        return PassResult(book, None, None, seconds, stats)  # stopped by the user: discarded
    return PassResult(judged.book, judged, judged.stopped, seconds, stats, card, warning)


def _cpu_build(root: Path, card_build: Path) -> Path:
    """The llama-server for the CPU when the card fails: the CPU build if it's here (it never
    loads a graphics driver, which may be what failed), or else the card's build, which runs
    on the CPU just the same with the card hidden from it (``--device none``, see
    :func:`tomecast.engines.llamacpp.server_environment`)."""
    try:
        folder = downloads.run_builds((LLAMACPP_CPU,), root).get(LLAMACPP_CPU.slot)
    except Exception:  # a data folder it can't read: the card's build will do
        return card_build
    if folder is None or not (folder / LLAMACPP_SERVER).is_file():
        return card_build
    return folder / LLAMACPP_SERVER


def _on_card(
    start: ServerFactory,
    config: ServerConfig,
    on_cpu: ServerConfig,
    stack: contextlib.ExitStack[bool | None],
    stop: Callable[[], bool],
    failed: Callable[[BaseException], None],
) -> JsonModel:
    """The model on the graphics card (``config``), ready to move to the CPU (``on_cpu``,
    :class:`_CardThenCpu`). If it doesn't start there (out of memory, say), ``failed`` is told
    why and the model starts on the CPU, at once. Both stop when ``stack`` closes."""
    card = contextlib.ExitStack()
    stack.enter_context(card)
    try:
        model = card.enter_context(start(config))
    except Exception as error:
        if stop():
            raise
        card.close()
        failed(error)
        return stack.enter_context(start(on_cpu))
    return _CardThenCpu(model, card, lambda: stack.enter_context(start(on_cpu)), stop)


class _CardThenCpu:
    """The judge's model on the graphics card (:class:`tomecast.ai.judge.JsonModel`).

    If the card stops working part way (an error, or no answer in time: the card was lost,
    or ran out of memory), its server is stopped, the model starts on the CPU, and the
    request is asked again there, so no line goes unasked. The time limits on the CPU start
    again from the slowest speeds (the card's would cut it short). An error on the CPU is the
    judge's to handle, as without a card: the pass stops and keeps what it judged."""

    def __init__(
        self,
        card: JsonModel,
        card_server: contextlib.ExitStack[bool | None],
        start_cpu: Callable[[], JsonModel],
        cancelled: Callable[[], bool],
    ) -> None:
        self._card = card
        self._card_server = card_server
        self._start_cpu = start_cpu
        self._cancelled = cancelled
        self._cpu: JsonModel | None = None
        self._cpu_stats = Stats()
        self._options = JudgeOptions()
        self.moved = False  # the card stopped working, and the pass went on on the CPU
        self.cpu_failed = False  # ... and the model didn't start on the CPU

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, object],
        max_tokens: int,
        timeout: float,
    ) -> Reply:
        if not self.moved:
            try:
                return self._card.generate_json(messages, schema, max_tokens, timeout)
            except ModelError:
                if self._cancelled():  # the user's stop ended it: not the card's fault
                    raise
            self.moved = True
            self._card_server.close()  # the card's server stops, and its memory is free again
            if not self._cancelled():  # a Stop that came meanwhile starts nothing
                try:
                    self._cpu = self._start_cpu()
                except BaseException:
                    self.cpu_failed = not self._cancelled()
                    raise
        # A Stop that came while the CPU's server started: the window's Stop may have found
        # no server to stop, so the request isn't asked (the pass is thrown away).
        if self._cancelled():
            raise LlamaError("the AI pass was stopped")
        if self._cpu is None:  # it didn't start on the CPU either (the judge has stopped)
            raise LlamaError("the model didn't start on the CPU")
        limit = request_timeout(messages, max_tokens, self._cpu_stats, self._options)
        reply = self._cpu.generate_json(messages, schema, max_tokens, max(timeout, limit))
        self._cpu_stats.add(reply)
        return reply
