"""Run a text model with llama.cpp's ``llama-server``, for the judge.

One server per job: it starts when the AI pass needs it, loads the model once, answers one
request at a time and stops afterwards (docs/architecture.md, section 9). Replies are forced
into a JSON schema by llama.cpp's grammar, so the model can't answer in any other shape.

Safety, as for the audio.cpp engine: the server listens on 127.0.0.1 only, on a free port,
and answers only requests that carry a random key made for this run (given to it in its
environment, ``LLAMA_API_KEY``, not on its command line, where other users could read it).
It's started tied to Tomecast (:func:`tomecast.oslayer.start_tied`), so it can't outlive
Tomecast, in its own process group, so a Ctrl-C in the terminal reaches Tomecast, which stops
it, and never the server. :func:`stop_all_servers` stops every one still running (the window
calls it when it closes), and a server that isn't ready, or whose start is interrupted, is
stopped before the error goes on.

This is the cleanup pass's own runner for now; the OCR add-on's shared runner
(``tomecast.engines.llamacpp``) will take its place when both have landed.

Memory: the context is capped (``context``) and the working memory (KV cache) is 8-bit
(``-ctk q8_0 -ctv q8_0``), as section 10 says. The thread count comes from the caller, which
uses the hardware scan's choice (fewer on battery or with little memory).
"""

from __future__ import annotations

import http.client
import json
import os
import secrets
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

from tomecast import oslayer
from tomecast.ai.judge import Message, ModelError, ModelTimeout, Reply

# Only ever talks to its own server on 127.0.0.1, so any proxy settings are ignored.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class LlamaError(ModelError):
    """llama-server didn't start, stopped, or answered with an error."""


class LlamaTimeout(LlamaError, ModelTimeout):
    """llama-server didn't answer within the request's time limit. It stops working on a
    request when the connection closes, so the next request starts straight away."""


# Liquid AI's recommended sampling for LFM3: nearly greedy, with a light repeat penalty.
# The seed is fixed, so the same lines always get the same answer.
LIQUID_SAMPLING: dict[str, float | int] = {
    "temperature": 0.1,
    "top_k": 50,
    "repeat_penalty": 1.1,
    "seed": 42,
}
GREEDY: dict[str, float | int] = {"temperature": 0.0}


def server_command(
    executable: Path,
    model: Path,
    *,
    port: int,
    threads: int,
    context: int,
    reasoning_budget: int | None = None,
    extra: Sequence[str] = (),
) -> list[str]:
    """The command line that starts ``llama-server`` for one model, on the CPU.

    ``reasoning_budget`` caps the tokens a thinking model may think for, when thinking is on.
    """
    budget = [] if reasoning_budget is None else ["--reasoning-budget", str(reasoning_budget)]
    return [
        str(executable),
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--threads",
        str(threads),
        "--threads-batch",
        str(threads),
        "--ctx-size",
        str(context),
        "--parallel",
        "1",
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--n-gpu-layers",
        "0",
        "--no-webui",
        *budget,
        *extra,
    ]


def request_body(
    messages: Sequence[Message],
    schema: Mapping[str, object],
    max_tokens: int,
    *,
    thinking: bool = False,
    sampling: Mapping[str, float | int] = LIQUID_SAMPLING,
) -> dict[str, object]:
    """The ``/v1/chat/completions`` request, held to ``schema`` by a grammar."""
    return {
        "messages": [dict(message) for message in messages],
        **sampling,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "verdicts", "strict": True, "schema": dict(schema)},
        },
        # LFM3 thinks first by default. For labels that only costs time, and in the
        # evaluation it was no better (docs/architecture.md, "The judge").
        "chat_template_kwargs": {"enable_thinking": thinking},
        "cache_prompt": True,
    }


def parse_response(payload: object) -> Reply:
    """Read llama-server's chat completion into a :class:`Reply`.

    Raises:
        LlamaError: if it isn't a chat completion.
    """
    unexpected = LlamaError(f"llama-server sent an unexpected reply: {payload!r:.300}")
    if not isinstance(payload, dict):
        raise unexpected
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise unexpected
    message = choices[0].get("message")
    text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(text, str):
        raise unexpected
    timings = payload.get("timings")
    if not isinstance(timings, dict):
        return Reply(text)

    def number(key: str) -> float:
        value = timings.get(key, 0)
        return float(value) if isinstance(value, int | float) else 0.0

    return Reply(
        text=text,
        prompt_tokens=int(number("prompt_n")),
        generated_tokens=int(number("predicted_n")),
        prompt_ms=number("prompt_ms"),
        generated_ms=number("predicted_ms"),
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


# Every server this process is running, so closing the window stops them all.
_RUNNING: weakref.WeakSet[LlamaServer] = weakref.WeakSet()
_RUNNING_LOCK = threading.Lock()


def stop_all_servers() -> None:
    """Stop every llama-server this process is running, now (see :meth:`LlamaServer.abort`).
    A request waiting on one fails at once, so the AI pass stops and the book is cleaned by
    the rules alone."""
    with _RUNNING_LOCK:
        servers = list(_RUNNING)
    for server in servers:
        server.abort()


class LlamaServer:
    """A running ``llama-server`` for one model. Use it as a context manager.

    It implements :class:`tomecast.ai.judge.JsonModel`. Start it from a thread that lives as
    long as it runs (:func:`tomecast.oslayer.start_tied` ties it to the starting thread).
    """

    def __init__(
        self,
        executable: Path,
        model: Path,
        *,
        threads: int,
        context: int = 16_384,
        startup_timeout: float = 120.0,
        thinking: bool = False,
        reasoning_budget: int | None = None,
        sampling: Mapping[str, float | int] = LIQUID_SAMPLING,
        log: Path | None = None,
    ) -> None:
        self.executable = executable
        self.model = model
        self.threads = threads
        self.context = context
        self.thinking = thinking
        self.reasoning_budget = reasoning_budget
        self.sampling = dict(sampling)
        self._startup_timeout = startup_timeout
        self._log = log
        self._process: subprocess.Popen[bytes] | None = None
        self._base_url = ""
        self._log_file: Path | None = None
        self._own_log = False  # the log is a temporary file this server made, removed on stop
        self._key = ""  # the random key every request must carry, made for each start
        self._lock = threading.Lock()
        self._aborted = False  # abort() came during this start, or since

    @property
    def pid(self) -> int | None:
        """The server's process ID while it runs (for measuring its memory)."""
        return self._process.pid if self._process is not None else None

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

        Without a ``log``, the server's output goes to a temporary file that :meth:`stop`
        removes.

        Raises:
            LlamaError: if it exits or doesn't get ready in time.
        """
        port = _free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        self._key = secrets.token_urlsafe(32)
        if self._log is not None:
            self._log_file, self._own_log = self._log, False
        else:
            with tempfile.NamedTemporaryFile(
                prefix="tomecast-llama-", suffix=".log", delete=False
            ) as handle:
                self._log_file, self._own_log = Path(handle.name), True
        command = server_command(
            self.executable,
            self.model,
            port=port,
            threads=self.threads,
            context=self.context,
            reasoning_budget=self.reasoning_budget if self.thinking else None,
        )
        environment = {**os.environ, "LLAMA_API_KEY": self._key}
        with self._lock:
            self._aborted = False
        # Known as running before it starts, so stop_all_servers() can't miss one that's
        # starting: an abort() before the process is there stops it as soon as it is.
        with _RUNNING_LOCK:
            _RUNNING.add(self)
        try:
            with self._log_file.open("ab") as log:
                process = oslayer.start_tied(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    # Its own process group, as for the voice engine: a Ctrl-C in the
                    # terminal reaches Tomecast, which stops it, and never the server itself
                    # (whose own shutdown would end a request as an error, not a stop).
                    # Windows has no process groups, and Popen ignores this there.
                    process_group=0,
                )
        except OSError as error:
            self.stop()
            raise LlamaError(f"llama-server couldn't start: {error}") from None
        with self._lock:
            self._process = process
            aborted = self._aborted
        if aborted:
            process.kill()
        try:
            self._wait_until_ready(process)
        except BaseException:
            # Not ready, stopped, or interrupted while it waited (Ctrl-C): a server that
            # isn't handed to the caller is never left running.
            self.stop()
            raise

    def _wait_until_ready(self, process: subprocess.Popen[bytes]) -> None:
        deadline = time.monotonic() + self._startup_timeout
        while time.monotonic() < deadline:
            with self._lock:
                aborted = self._aborted
            if aborted:
                raise LlamaError("llama-server was stopped while it was starting")
            if process.poll() is not None:
                raise LlamaError(f"llama-server stopped while starting:\n{self._tail()}")
            if self._ready():
                return
            time.sleep(0.25)
        raise LlamaError(f"llama-server didn't start within {self._startup_timeout:.0f}s")

    def _ready(self) -> bool:
        try:
            with _LOCAL.open(f"{self._base_url}/health", timeout=2) as response:
                return bool(response.status == 200)
        except (urllib.error.URLError, OSError):
            return False

    def _tail(self) -> str:
        if self._log_file is None or not self._log_file.exists():
            return ""
        return self._log_file.read_text("utf-8", "replace")[-2000:]

    def stop(self) -> None:
        """Stop the server (and wait for it to exit), and remove its temporary log."""
        with _RUNNING_LOCK:
            _RUNNING.discard(self)
        with self._lock:
            process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            finally:
                if process.poll() is None:  # didn't stop in time, or the wait was interrupted
                    process.kill()
                    process.wait()
        if self._own_log and self._log_file is not None:
            self._log_file.unlink(missing_ok=True)
            self._log_file, self._own_log = None, False

    def abort(self) -> None:
        """Kill the server now, from any thread: a request waiting on it fails at once
        (:class:`LlamaError`), and so does a :meth:`start` in progress, even one that hasn't
        made the process yet. The thread running it still calls :meth:`stop` to tidy up."""
        with self._lock:
            self._aborted = True
            process = self._process
        if process is not None:
            process.kill()  # does nothing if it has already exited

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, object],
        max_tokens: int,
        timeout: float,
    ) -> Reply:
        """Ask once; the reply is JSON held to ``schema``.

        Raises:
            LlamaTimeout: if there's no answer within ``timeout`` seconds.
            LlamaError: if the server isn't running or answers with an error.
        """
        with self._lock:
            process = self._process
        if process is None or process.poll() is not None:
            raise LlamaError(f"llama-server isn't running\n{self._tail()}")
        body = json.dumps(
            request_body(
                messages, schema, max_tokens, thinking=self.thinking, sampling=self.sampling
            )
        ).encode()
        request = urllib.request.Request(
            f"{self._base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"},
        )
        try:
            with _LOCAL.open(request, timeout=timeout) as response:
                payload = json.loads(response.read())
        except TimeoutError:
            raise LlamaTimeout(f"llama-server didn't answer within {timeout:.0f}s") from None
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:500]
            raise LlamaError(f"llama-server answered {error.code}: {detail}") from None
        except urllib.error.URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise LlamaTimeout(f"llama-server didn't answer within {timeout:.0f}s") from None
            raise LlamaError(f"couldn't reach llama-server: {error}\n{self._tail()}") from None
        except (OSError, http.client.HTTPException, ValueError) as error:
            # A connection that broke partway (IncompleteRead), or a reply that isn't JSON.
            raise LlamaError(f"couldn't reach llama-server: {error}\n{self._tail()}") from None
        return parse_response(payload)
