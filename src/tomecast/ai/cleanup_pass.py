"""The AI cleanup pass: "Tidy up with AI" in the window, ``--ai-cleanup`` in the terminal.

Off by default. When the user turns it on, it runs on the book as its reader made it, before
the cleanup rules (:func:`tomecast.cleanup.clean`): it downloads llama.cpp's CPU build and
LFM3-1.7B once (1.07 GB, :data:`tomecast.manifest.AI_CLEANUP_ASSETS`, after the user has seen
the licence), starts ``llama-server`` on this computer, has the judge leave out stray lines
and start chapters (:func:`tomecast.ai.judge.judge_book`, which never changes a word), and
stops the server.

It never stops a conversion. If the download is declined or fails, the server won't start,
or the model keeps timing out or stops, the book is cleaned by the rules alone (or keeps the
edits made before the pass stopped), and :attr:`PassResult.note` says so, for the user. So is
it after any error the pass didn't expect, including a failed safety check
(:class:`tomecast.ai.judge.EditCheckError`): the pass's edits are thrown away whole. Only the
user stopping it (``cancelled``) stops it without a note.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

from tomecast import downloads
from tomecast.ai.judge import JsonModel, JudgedBook, Stats, judge_book
from tomecast.ai.llama import LlamaError, LlamaServer
from tomecast.book import Book
from tomecast.machine import voice_threads
from tomecast.manifest import (
    AI_CLEANUP_ASSETS,
    LFM3_LICENCE,
    LFM3_QAD_Q4_0,
    LLAMACPP_CPU,
    LLAMACPP_SERVER,
)

ASSETS = AI_CLEANUP_ASSETS
DOWNLOAD_BYTES = sum(asset.size for asset in ASSETS)  # 1.07 GB
LICENCE = LFM3_LICENCE
MODEL_NAME = "LFM3-1.7B by Liquid AI"

# What the user is told when the pass can't run or stops early. The book is still converted.
RULES_ALONE = "so the book is cleaned by the rules alone"
DECLINED_NOTE = f"The AI pass's files weren't downloaded, {RULES_ALONE}."

# (llama-server, model, threads) -> a running model, as a context manager: LlamaServer, or a
# stand-in in the tests.
ServerFactory = Callable[[Path, Path, int], AbstractContextManager[JsonModel]]


def _llama_server(executable: Path, model: Path, threads: int) -> LlamaServer:
    return LlamaServer(executable, model, threads=threads)


@dataclass(frozen=True, slots=True)
class PassResult:
    """What the AI pass did."""

    book: Book  # the book to clean: the judged book, or the book as read if the pass didn't run
    judged: JudgedBook | None  # None when the pass didn't run
    note: str | None = None  # for the user: why the pass didn't run, or stopped early
    seconds: float = 0.0  # how long the judging took (the download and start-up aside)
    stats: Stats | None = None


def gigabytes(size: int) -> str:
    """A download's size as the window and the terminal say it: "1.07 GB"."""
    return f"{size / 1_000_000_000:.2f} GB"


def is_installed(root: Path) -> bool:
    """Whether the pass's files are on this computer, so turning it on downloads nothing (a
    quick look: the files are checked when the pass runs)."""
    return not any(downloads.needs_download(asset, root, verify=False) for asset in ASSETS)


def check_build(builds: Mapping[str, Path], current: Mapping[str, Path]) -> str | None:
    """The self-check for a new llama.cpp build (see :func:`tomecast.downloads.prepare`):
    its server must start and say its version."""
    folder = builds.get(LLAMACPP_CPU.slot)
    if folder is None:
        return None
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
) -> PassResult:
    """Run the AI pass over the book (see the module docstring).

    ``consent`` is asked before anything is downloaded (with what's missing; see
    :func:`tomecast.downloads.prepare`), ``on_download`` reports each download's progress,
    ``on_start`` is called once the files are ready and the model is starting, and
    ``progress`` after each chapter (done, total). ``threads`` defaults to what the
    hardware scan picks, and ``server`` starts the model (llama-server).

    Any other error returns the book as read, with a note: the pass never stops a
    conversion.

    Raises:
        tomecast.downloads.Cancelled: if ``cancelled`` said so while files were being
            downloaded or installed. A stop while judging returns the book as read instead.
    """
    try:
        prepared = downloads.prepare(
            ASSETS,
            root,
            check=check_build,
            consent=consent,
            on_download=on_download,
            cancelled=cancelled,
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
    folder = prepared.builds.get(LLAMACPP_CPU.slot) or downloads.local_path(LLAMACPP_CPU, root)
    model = downloads.local_path(LFM3_QAD_Q4_0, root)
    if cancelled is not None and cancelled():
        return PassResult(book, None)
    if on_start is not None:
        on_start()
    stats = Stats()
    began = time.monotonic()
    try:
        start = server or _llama_server
        with start(folder / LLAMACPP_SERVER, model, threads or voice_threads()) as running:
            judged = judge_book(book, running, stats=stats, progress=progress, cancelled=cancelled)
    except Exception as error:  # the server, the model, a failed check or a bug: never fatal
        if cancelled is not None and cancelled():
            return PassResult(book, None)
        why = _first_line(error)
        if not isinstance(error, LlamaError | OSError):
            why = f"{type(error).__name__}: {why}"  # one it didn't expect: say what it was
        return PassResult(book, None, f"The AI pass couldn't run ({why}), {RULES_ALONE}.")
    seconds = time.monotonic() - began
    if cancelled is not None and cancelled():
        return PassResult(book, None, None, seconds, stats)  # stopped by the user: discarded
    return PassResult(judged.book, judged, judged.stopped, seconds, stats)
