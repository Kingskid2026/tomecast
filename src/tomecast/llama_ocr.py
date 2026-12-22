"""MiniCPM-OCR 1.0 on llama.cpp, as a :class:`~tomecast.readers.scanned.BlockReader`.

The server is :mod:`tomecast.engines.llamacpp`'s shared one: one per book, kept for the whole
job so the model loads once, on 127.0.0.1 with a random key, stopped when the job ends. Each
text block goes to its chat endpoint as a PNG data URL with MiniCPM-OCR's plain-text prompt
(``Text Recognition:``), greedy.

The reply is streamed, so the loop guard (:func:`tomecast.readers.scanned.loop_reason`) sees
the text as it grows and can stop a model that has started repeating itself: closing the
connection makes llama-server stop generating. Without streaming, a loop would run on to the
token limit, which on a CPU can take minutes.

:func:`~tomecast.ocr_latex.plain_text` turns the LaTeX the model sometimes writes for
fractions, accents and formulas ("9.30\\(\\frac{1}{2}\\)") into plain text ("9.30½") before a
reply is returned, so the voice never reads markup out. Markup it can't turn into words is
the read's ``problem``: the text is kept as read, and its page flagged.

:func:`~tomecast.ocr_tables.plain_rows` first turns the table markup the model writes for many
tables ("<fcel>Metric<fcel>Range<nl>") into plain rows, a line each. Markup the format doesn't
have is taken out, and is the read's ``problem`` too.

:func:`minicpm_ocr` gives the pinned model files (:mod:`tomecast.manifest`), and refuses
cleanly if they or the server program aren't installed.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tomecast import downloads, manifest
from tomecast.engines.llamacpp import LlamaServer, LlamaServerError, ServerConfig
from tomecast.ocr_latex import plain_text
from tomecast.ocr_tables import plain_rows, untagged
from tomecast.readers.scanned import Crop, OcrUnavailable, ReadResult

PROMPT = "Text Recognition:"  # MiniCPM-OCR's prompt for a block of text
CONTEXT = 8192  # a block is up to ~2,500 picture tokens plus its text
READ_TIMEOUT = 900.0  # seconds to wait for the next piece of a reply (a slow CPU reading a block)
# Every block is a new picture, so there's nothing to reuse: don't keep old prompts. Plain
# text out, no thinking.
EXTRA_ARGS = ("--cache-ram", "0", "--jinja", "--reasoning", "off")


def minicpm_ocr(
    root: Path,
    server: Path | None,
    *,
    threads: int = 4,
    device: str | None = None,
    log: Path | None = None,
) -> ServerConfig:
    """MiniCPM-OCR 1.0 as pinned in :mod:`tomecast.manifest`, run by ``server``
    (llama-server) with ``threads`` CPU threads, or on ``device`` (a card as llama-server
    names it, ``"Vulkan0"``) with the whole model there.

    The files must already be downloaded (:func:`tomecast.ocr.prepare`, after asking).

    Raises:
        OcrUnavailable: if the model files aren't downloaded or llama-server isn't there, with
            a message for the user.
    """
    for asset in (manifest.MINICPM_OCR, manifest.MINICPM_OCR_VISION):
        if not downloads.is_installed(asset, root):
            raise OcrUnavailable(
                "Reading scanned PDFs needs the OCR add-on, which isn't downloaded yet"
            )
    if server is None or not server.is_file():
        raise OcrUnavailable("Reading scanned PDFs needs llama.cpp, which isn't installed yet")
    return ServerConfig(
        executable=server,
        model=downloads.local_path(manifest.MINICPM_OCR, root),
        mmproj=downloads.local_path(manifest.MINICPM_OCR_VISION, root),
        threads=threads,
        context=CONTEXT,
        gpu_layers=99 if device else 0,
        device=device,
        extra_args=EXTRA_ARGS,
        log=log,
    )


def request_body(
    crop: Crop, prompt: str, *, max_tokens: int, temperature: float, seed: int = 0
) -> dict[str, Any]:
    """The chat request for one block: greedy at temperature 0."""
    data_url = "data:image/png;base64," + base64.b64encode(crop.png).decode("ascii")
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": temperature,
        "top_k": 1 if temperature == 0 else 40,
        "top_p": 1.0 if temperature == 0 else 0.95,
        "seed": seed,
        "max_tokens": max_tokens,
        "cache_prompt": False,
    }


class LlamaOcrReader:
    """Reads blocks through a running :class:`~tomecast.engines.llamacpp.LlamaServer`."""

    def __init__(self, server: LlamaServer, prompt: str = PROMPT) -> None:
        self.server = server
        self.prompt = prompt

    def read(
        self,
        crop: Crop,
        *,
        max_tokens: int,
        temperature: float,
        guard: Callable[[str], str | None],
    ) -> ReadResult:
        """Read one block. Stops early if ``guard`` names a reason (a loop).

        Raises:
            LlamaServerError: if the server isn't running, doesn't answer, reports an error,
                or ends the reply without saying it's finished (so part of it may be missing).
        """
        body = request_body(crop, self.prompt, max_tokens=max_tokens, temperature=temperature)
        try:
            reply = self.server.stream_chat(
                body, timeout=READ_TIMEOUT, guard=lambda text: guard(untagged(text))
            )
        except LlamaServerError as error:
            raise type(error)(f"page {crop.page + 1}: {error}") from error
        stopped = reply.stopped
        if stopped is None and reply.finish == "length":
            stopped = "it reached the token limit"
        table = plain_rows(reply.text)
        plain = plain_text(table.text)
        return ReadResult(
            text=plain.text,
            seconds=reply.seconds,
            stopped=stopped,
            # Markup it couldn't turn into words: the read is kept and its page named, not
            # read again. A warmer read or the box's halves can lose a sign or put numbers out
            # of order, and nothing would show it.
            problem=table.problem or plain.problem,
            # A read is measured on what the model wrote, as before its LaTeX was plain text.
            # Table markup never counts: it's not text, and a table that stopped early can be
            # mostly tags.
            written=len(table.text.strip()) if plain.text != table.text else 0,
            prompt_tokens=reply.prompt_tokens,
            generated_tokens=reply.generated_tokens,
        )
