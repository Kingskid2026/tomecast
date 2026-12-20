"""Stand-ins for the OCR add-on's two models, for tests: the layout model finds one text box
on every page, and MiniCPM-OCR hands out canned text. No model runs, and no network.

:func:`no_real_ocr` puts them in place of the real ones (``tomecast.ocr``'s Heron and
llama-server), and makes the add-on look installed.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest

from tomecast import ocr
from tomecast.readers.pdf_layout import Label, Region
from tomecast.readers.scanned import BlockReader, Crop, ReadResult

BODY = Region(Label.TEXT, 0.9, 54, 300, 378, 594)
LOOP = "and the " * 40  # what a stuck model writes


class FakeReader:
    """MiniCPM-OCR's stand-in: hands out scripted replies in order, with the loop guard run on
    each as the real one does. ``before`` is called with the read's number (from 0) before
    each read: to cancel, or fail, part way through a job."""

    def __init__(self, replies: Sequence[str], before: Callable[[int], None] | None = None) -> None:
        self.replies = list(replies)
        self.calls = 0
        self.before = before

    def read(
        self,
        crop: Crop,
        *,
        max_tokens: int,
        temperature: float,
        guard: Callable[[str], str | None],
    ) -> ReadResult:
        if self.before is not None:
            self.before(self.calls)
        self.calls += 1
        text = self.replies.pop(0)
        return ReadResult(text, 2.0, stopped=guard(text))


class PageReader:
    """MiniCPM-OCR's stand-in that gives every read of a page the same reply (``replies`` by
    0-based page), with the loop guard run on each: a page that loops loops however many
    times, or in however many parts, it's read."""

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.calls = 0

    def read(
        self,
        crop: Crop,
        *,
        max_tokens: int,
        temperature: float,
        guard: Callable[[str], str | None],
    ) -> ReadResult:
        self.calls += 1
        text = self.replies[crop.page]
        return ReadResult(text, 2.0, stopped=guard(text))


class FakeDetector:
    """The layout model's stand-in: one text box on every page."""

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, page: Any, width: float, height: float) -> list[Region]:
        self.calls += 1
        return [BODY]


def opens(reader: BlockReader) -> ocr.ReaderFactory:
    """A :data:`tomecast.ocr.ReaderFactory` handing out ``reader``."""
    return lambda: contextlib.nullcontext(reader)


def no_real_ocr(
    monkeypatch: pytest.MonkeyPatch,
    reader: BlockReader,
    card: str = "",
    warning: str | None = None,
) -> None:
    """Read scans with ``reader`` and :class:`FakeDetector`, with nothing to download.
    ``card`` is the graphics card the stand-in says it runs on ("" for the CPU), ``warning``
    why it isn't on the card that was wanted. The fake
    detector stands in for Heron, so the ``layout`` extra isn't needed (CI's Python 3.15 has
    no ONNX Runtime)."""

    @contextlib.contextmanager
    def llama_reader(*args: Any, started: Any = None, **kwargs: Any) -> Iterator[BlockReader]:
        if started is not None:
            started.card, started.warning = card, warning
        yield reader

    monkeypatch.setattr(ocr, "layout_extra_missing", lambda: None)
    monkeypatch.setattr(ocr, "needs_download", lambda asset, root, verify=True: False)
    monkeypatch.setattr(ocr, "prepare_downloads", lambda *args, **kwargs: None)
    monkeypatch.setattr(ocr, "_detector", lambda root, threads: FakeDetector())
    monkeypatch.setattr(ocr, "llama_reader", llama_reader)
