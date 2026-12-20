"""The judge's model on llama.cpp's ``llama-server``, through the shared runner
(:mod:`tomecast.engines.llamacpp`).

One server per job: it starts when the AI pass needs it, loads the model once, answers one
request at a time and stops afterwards (docs/architecture.md, section 9). Replies are forced
into a JSON schema by llama.cpp's grammar, so the model can't answer in any other shape.

The shared runner gives the safety (127.0.0.1 only, a random key per run kept off the command
line, tied to Tomecast and in its own process group, always stopped). This module adds what
the judge needs on top:

* :func:`judge_config` is the server for LFM3: a 16K context and an 8-bit working memory (KV
  cache, ``-ctk q8_0 -ctv q8_0``, section 10), on the CPU or on a graphics card with every
  layer there (``device``, as :func:`tomecast.engines.llamacpp.llama_device` names it).
* :class:`LlamaModel` runs it as a :class:`tomecast.ai.judge.JsonModel`: each request is held
  to the judge's schema, and the runner's errors become the judge's (:class:`LlamaError` and
  :class:`LlamaTimeout`), in one line.
* :func:`stop_all_servers` stops the AI pass's servers, and only those (the window's Stop and
  closing the window), a server still starting included.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

from tomecast.ai.judge import Message, ModelError, ModelTimeout, Reply
from tomecast.engines.llamacpp import (
    LlamaServer,
    LlamaServerError,
    LlamaServerTimeout,
    ServerConfig,
)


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

CONTEXT = 16_384  # tokens: a request is a run of short lines and a worked example
ALL_LAYERS = 99  # on a graphics card, the whole model goes there (LFM3-1.7B has 25 layers)


def judge_config(
    executable: Path,
    model: Path,
    *,
    threads: int,
    device: str | None = None,
    context: int = CONTEXT,
    reasoning_budget: int | None = None,
    log: Path | None = None,
) -> ServerConfig:
    """The llama-server for the judge's model: ``executable`` (llama-server) running ``model``
    with ``threads`` CPU threads, on the CPU (``--device none``) or with every layer on
    ``device`` (a card as llama-server lists it, ``"Vulkan0"``). Its working memory is 8-bit.

    ``reasoning_budget`` caps the tokens a thinking model may think for (for measuring: the
    pass never turns thinking on).
    """
    budget = () if reasoning_budget is None else ("--reasoning-budget", str(reasoning_budget))
    return ServerConfig(
        executable=executable,
        model=model,
        threads=threads,
        context=context,
        gpu_layers=ALL_LAYERS if device else 0,
        device=device,
        extra_args=("--cache-type-k", "q8_0", "--cache-type-v", "q8_0", *budget),
        log=log,
    )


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


def _one_line(error: BaseException) -> str:
    """The runner's error, without the server's log it may quote ("llama-server isn't
    running:", then the log): the judge puts it in a sentence for the user."""
    text = str(error).strip()
    return (text.splitlines()[0] if text else type(error).__name__).rstrip(":")


# Every AI pass model this process is running, so the window's Stop stops them all.
_RUNNING: weakref.WeakSet[LlamaModel] = weakref.WeakSet()
_RUNNING_LOCK = threading.Lock()


def stop_all_servers() -> None:
    """Stop every llama-server the AI pass is running, now (see :meth:`LlamaModel.abort`). A
    request waiting on one fails at once, so the AI pass stops and the book is cleaned by the
    rules alone. Other add-ons' servers (OCR's) are left alone:
    :func:`tomecast.engines.llamacpp.stop_all_servers` stops every one."""
    with _RUNNING_LOCK:
        models = list(_RUNNING)
    for model in models:
        model.abort()


class LlamaModel:
    """The judge's model in a running llama-server (:class:`tomecast.ai.judge.JsonModel`).
    Use it as a context manager. Start it from a thread that lives as long as it runs
    (:func:`tomecast.oslayer.start_tied` ties the server to the starting thread).

    ``cancelled`` is the user's Stop: the window sets it, then calls :func:`stop_all_servers`.
    A start checks it once the model is known as running, so a Stop that came just before
    never waits for the model to load (see :meth:`start`)."""

    def __init__(
        self,
        config: ServerConfig,
        *,
        thinking: bool = False,
        sampling: Mapping[str, float | int] = LIQUID_SAMPLING,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config
        self.thinking = thinking
        self.sampling = dict(sampling)
        self.cancelled = cancelled
        self.server = LlamaServer(config)

    @property
    def pid(self) -> int | None:
        """The server's process ID while it runs (for measuring its memory)."""
        return self.server.pid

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

        Raises:
            LlamaError: if it exits, doesn't get ready in time, or was stopped (:meth:`abort`,
                or ``cancelled`` before it started).
        """
        # Known as running before it starts, so stop_all_servers() can't miss one that's
        # starting (the runner then kills it as soon as its process is there).
        with _RUNNING_LOCK:
            _RUNNING.add(self)
        # A Stop that came before it was known as running found nothing to stop: it's seen
        # here instead. One that comes after finds it (the window sets the flag first).
        if self.cancelled is not None and self.cancelled():
            self._forget()
            raise LlamaError("the AI pass was stopped")
        try:
            self.server.start()
        except LlamaServerError as error:
            self._forget()
            raise LlamaError(_one_line(error)) from error
        except BaseException:
            self._forget()
            raise

    def stop(self) -> None:
        """Stop the server and wait for it to exit."""
        self._forget()
        self.server.stop()

    def abort(self) -> None:
        """Kill the server now, from any thread: a request waiting on it fails at once
        (:class:`LlamaError`), and so does a :meth:`start` in progress. The thread running it
        still calls :meth:`stop` to tidy up."""
        self.server.abort()

    def _forget(self) -> None:
        with _RUNNING_LOCK:
            _RUNNING.discard(self)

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
        body = request_body(
            messages, schema, max_tokens, thinking=self.thinking, sampling=self.sampling
        )
        try:
            payload = self.server.chat(body, timeout=timeout)
        except LlamaServerTimeout as error:
            raise LlamaTimeout(_one_line(error)) from None
        except LlamaServerError as error:
            raise LlamaError(_one_line(error)) from None
        return parse_response(payload)
