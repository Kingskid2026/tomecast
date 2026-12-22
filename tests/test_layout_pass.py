"""The AI layout pass as the command line and the window run it (tomecast.layout_pass, #12).

No test here runs the real model or downloads anything: the pass gets a fake detector that
draws boxes by hand (as tests/test_pdf_layout.py does), and the "download" is a file:// URL.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from epub_factory import NavPoint, Page, build_epub
from pdf_factory import SAMPLE_CHAPTERS, build_sample_book, plain

from tomecast import layout_pass, manifest
from tomecast.book import Book
from tomecast.chunking import split_sentences
from tomecast.cleanup import CleanupResult, clean
from tomecast.downloads import AddOn, Asset, Cancelled, DownloadDeclined, is_installed
from tomecast.readers.heron import HeronModel, LayoutUnavailable
from tomecast.readers.pdf import read_pdf
from tomecast.readers.pdf_layout import HeronLayout, Label, Region


class WholePage:
    """A header band, a footer band and one text box over the rest of every page."""

    def __init__(self) -> None:
        self.pages: list[int] = []

    def detect(self, page: Any, width: float, height: float) -> list[Region]:
        self.pages.append(len(self.pages))
        return [
            Region(Label.PAGE_HEADER, 0.95, 0, height - 40, width, height - 20),
            Region(Label.PAGE_FOOTER, 0.95, 0, 20, width, 45),
            Region(Label.TEXT, 0.9, 0, 46, width, height - 41),
        ]


class Broken:
    def detect(self, page: Any, width: float, height: float) -> list[Region]:
        raise RuntimeError("the model crashed")


def _words(book: Book) -> Counter[str]:
    """Every word of the book as read (before cleanup leaves anything out)."""
    return Counter(
        word
        for chapter in book.chapters
        for paragraph in chapter.paragraphs
        for word in paragraph.split()
    )


def _layout(detector: Any) -> layout_pass.LayoutFactory:
    return lambda root, threads: HeronLayout(detector)


def test_the_pass_reads_every_page_and_says_how_far_it_got(tmp_path: Path) -> None:
    path = build_sample_book(tmp_path / "magi.pdf")
    reports: list[tuple[int, int, float | None]] = []

    result = layout_pass.read_with_layout(
        path, tmp_path, on_page=lambda *report: reports.append(report),
        make_layout=_layout(WholePage()),
    )  # fmt: skip

    assert result.pages == 7
    assert result.fallbacks == ()
    assert [(done, total) for done, total, _ in reports] == [(n, 7) for n in range(8)]
    # The time left shows once a few pages have been read.
    assert [left is None for _, _, left in reports] == [True] * 3 + [False] * 5
    assert reports[-1][2] == 0
    assert result.found.furniture > 0
    assert result.seconds > 0


@pytest.mark.parametrize("short_pages", [False, True])
def test_no_word_is_lost_or_doubled_by_the_pass(tmp_path: Path, short_pages: bool) -> None:
    """Every word the rules read is in the pass's reading exactly as often, and after cleanup
    every word of the story is still there to be spoken."""
    path = build_sample_book(tmp_path / "magi.pdf", short_pages=short_pages)

    result = layout_pass.read_with_layout(path, tmp_path, make_layout=_layout(WholePage()))

    assert result.fallbacks == ()
    assert _words(result.book) == _words(read_pdf(path))
    story = Counter(
        word
        for _, paragraphs in SAMPLE_CHAPTERS
        for paragraph in paragraphs
        for sentence in split_sentences(plain(paragraph))
        for word in sentence.split()
    )
    assert not story - _spoken_words(clean(result.book))
    assert not story - _spoken_words(clean(read_pdf(path)))  # as the rules read it


def _spoken_words(cleaned: CleanupResult) -> Counter[str]:
    return Counter(
        word
        for index in cleaned.kept
        for paragraph in cleaned.book.chapters[index].paragraphs
        for word in paragraph.split()
    )


def test_pages_the_model_fails_on_are_read_by_the_rules_and_nothing_is_lost(
    tmp_path: Path,
) -> None:
    path = build_sample_book(tmp_path / "magi.pdf")

    result = layout_pass.read_with_layout(path, tmp_path, make_layout=_layout(Broken()))

    assert [page for page, _ in result.fallbacks] == list(range(7))
    assert all(why == "layout model failed: the model crashed" for _, why in result.fallbacks)
    assert result.book.chapters == read_pdf(path).chapters
    assert clean(result.book).book.chapters == clean(read_pdf(path)).book.chapters
    assert result.found == layout_pass.Found()
    assert layout_pass.fallback_pages(result.fallbacks) == "pages 1–7"


def test_stopping_ends_the_pass_before_the_next_page(tmp_path: Path) -> None:
    path = build_sample_book(tmp_path / "magi.pdf")
    detector = WholePage()
    stop = threading.Event()

    def on_page(done: int, total: int, left: float | None) -> None:
        if done == 2:
            stop.set()

    with pytest.raises(Cancelled):
        layout_pass.read_with_layout(
            path, tmp_path, on_page=on_page, cancelled=stop.is_set,
            make_layout=_layout(detector),
        )  # fmt: skip

    assert detector.pages == [0, 1]


def test_the_time_left_doesnt_count_the_rules_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rules read the whole book before the pass's first page. Counted as the first
    pages' time, that made a few minutes look like an hour."""
    clock = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: clock[0])
    reports: list[float | None] = []

    class Timed(WholePage):
        def detect(self, page: Any, width: float, height: float) -> list[Region]:
            clock[0] += 1
            return super().detect(page, width, height)

    def slow_rules(path: Path, **options: Any) -> Book:
        clock[0] += 100
        return read_pdf(path, **options)

    monkeypatch.setattr(layout_pass, "read_pdf", slow_rules)
    layout_pass.read_with_layout(
        build_sample_book(tmp_path / "magi.pdf"), tmp_path,
        on_page=lambda done, total, left: reports.append(left), make_layout=_layout(Timed()),
    )  # fmt: skip

    assert reports == [None, None, None, 4.0, 3.0, 2.0, 1.0, 0.0]


def test_the_book_can_be_stopped_while_the_rules_read_it(tmp_path: Path) -> None:
    detector = WholePage()
    asked: list[None] = []

    def stop() -> bool:
        asked.append(None)
        return len(asked) > 3  # the rules are on the second page

    with pytest.raises(Cancelled):
        layout_pass.read_with_layout(
            build_sample_book(tmp_path / "magi.pdf"), tmp_path, cancelled=stop,
            make_layout=_layout(detector),
        )  # fmt: skip

    assert detector.pages == []


def test_a_stop_before_it_starts_loads_no_model(tmp_path: Path) -> None:
    path = build_sample_book(tmp_path / "magi.pdf")

    def no_model(root: Path, threads: int) -> HeronLayout:
        raise AssertionError("the model was loaded")

    with pytest.raises(Cancelled):
        layout_pass.read_with_layout(path, tmp_path, cancelled=lambda: True, make_layout=no_model)


def test_no_progress_is_reported_until_the_model_has_loaded(tmp_path: Path) -> None:
    path = build_sample_book(tmp_path / "magi.pdf")
    reports: list[tuple[int, int, float | None]] = []

    def unloadable(root: Path, threads: int) -> HeronLayout:
        raise LayoutUnavailable("The layout model docling-layout-heron.onnx can't be loaded: bad")

    with pytest.raises(LayoutUnavailable):
        layout_pass.read_with_layout(
            path, tmp_path, on_page=lambda *report: reports.append(report),
            make_layout=unloadable,
        )  # fmt: skip

    assert reports == []  # no "page 1 of 7" for a pass that never started

    def loads(root: Path, threads: int) -> HeronLayout:
        assert reports == []  # still nothing while it loads
        return HeronLayout(WholePage())

    layout_pass.read_with_layout(
        path, tmp_path, on_page=lambda *report: reports.append(report), make_layout=loads
    )
    assert reports[0] == (0, 7, None)


def test_the_real_pass_is_heron_from_the_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, int]] = []

    def heron(root: Path | None = None, *, threads: int = 4) -> HeronLayout:
        assert root is not None
        calls.append((root, threads))
        return HeronLayout(WholePage())

    monkeypatch.setattr(layout_pass, "heron_layout", heron)

    layout_pass.read_with_layout(build_sample_book(tmp_path / "magi.pdf"), tmp_path, threads=2)

    assert calls == [(tmp_path, 2)]


def test_it_is_only_for_pdfs(tmp_path: Path) -> None:
    pdf = build_sample_book(tmp_path / "magi.pdf")
    misnamed = pdf.rename(tmp_path / "magi.txt")
    epub = build_epub(tmp_path / "story.epub", [Page("a.xhtml", "<p>Hi.</p>")],
                      toc=[NavPoint("A", "a.xhtml")])  # fmt: skip

    assert layout_pass.is_pdf(misnamed)  # by its first bytes, as read_book decides
    assert not layout_pass.is_pdf(epub)
    assert layout_pass.page_count(misnamed) == 7
    assert layout_pass.page_count(epub) == 0


def test_what_it_found_reads_as_a_sentence() -> None:
    assert layout_pass.found_text(layout_pass.Found(186, 41, 12)) == (
        "186 headers and footers, 41 footnotes and 12 picture captions"
    )
    assert layout_pass.found_text(layout_pass.Found(1, 0, 1)) == (
        "1 header or footer and 1 picture caption"
    )
    assert layout_pass.found_text(layout_pass.Found(0, 1, 0)) == "1 footnote"
    assert layout_pass.found_text(layout_pass.Found()) == ""


def test_it_uses_the_voices_threads_up_to_four(monkeypatch: pytest.MonkeyPatch) -> None:
    for voice, expected in ((8, 4), (4, 4), (2, 2), (1, 1)):
        monkeypatch.setattr(layout_pass, "voice_threads", lambda voice=voice: voice)
        assert layout_pass.threads() == expected


# --- The add-on and its download ------------------------------------------------------------


def test_the_add_on_is_heron_and_stays_out_of_the_default_downloads() -> None:
    addon = layout_pass.ADDON
    assert addon in manifest.ADDONS
    assert addon.assets == (manifest.HERON_LAYOUT,)
    assert addon.switch == "--ai-layout"
    assert addon.licence == "Apache 2.0"
    assert addon.install_extra.startswith("uv tool install --managed-python --python 3.1")
    assert re.search(r" 'tomecast\[layout\]>=\d+\.\d+'$", addon.install_extra)
    assert addon.size == 171_220_471
    for every in manifest.ADDONS:
        assert all(asset.opt_in for asset in every.assets)
        assert not set(every.assets) & set(manifest.ASSETS)


def test_a_model_without_onnx_runtime_says_the_command_that_adds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # its import fails, as without it

    with pytest.raises(LayoutUnavailable) as raised:
        HeronModel(tmp_path / "model.onnx")

    assert str(raised.value) == (
        "The PDF layout add-on needs the 'layout' extra: " + layout_pass.ADDON.install_extra
    )


def test_the_extra_is_found_by_its_modules() -> None:
    assert layout_pass.ADDON.modules == ("numpy", "onnxruntime")
    # CI's Python 3.15 job has no ONNX Runtime (there's no build for it yet).
    has_onnxruntime = importlib.util.find_spec("onnxruntime") is not None
    assert layout_pass.ADDON.extra_installed() is has_onnxruntime
    there = AddOn("x", "--x", (), "MIT", "x", ("pypdfium2",))
    assert there.extra_installed()
    missing = AddOn("x", "--x", (), "MIT", "x", ("pypdfium2", "tomecast_no_such_module"))
    assert not missing.extra_installed()


def _model(tmp_path: Path) -> Asset:
    """A stand-in for the model, "downloaded" from a file:// URL."""
    source = tmp_path / "source.onnx"
    source.write_bytes(b"not really a model" * 100)
    return Asset(
        "Docling Heron page layout model", source.as_uri(),
        hashlib.sha256(source.read_bytes()).hexdigest(), source.stat().st_size,
        "models/docling-layout-heron.onnx", opt_in=True,
    )  # fmt: skip


def test_the_model_downloads_once_after_asking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model(tmp_path)
    monkeypatch.setattr(layout_pass, "MODEL", model)
    root = tmp_path / "data"
    asked: list[list[str]] = []

    def consent(missing: Any, updates: bool) -> bool:
        asked.append([asset.name for asset in missing])
        return True

    assert layout_pass.needs_download(root)
    layout_pass.download(root, consent=consent)
    layout_pass.download(root, consent=consent)

    assert asked == [["Docling Heron page layout model"]]
    assert is_installed(model, root)
    assert not layout_pass.needs_download(root)


def test_saying_no_downloads_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layout_pass, "MODEL", _model(tmp_path))
    root = tmp_path / "data"

    with pytest.raises(DownloadDeclined):
        layout_pass.download(root, consent=lambda missing, updates: False)

    assert layout_pass.needs_download(root)
    assert not (root / "models" / "docling-layout-heron.onnx").exists()
