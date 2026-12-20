"""`--ai-layout` on the command line: the AI layout pass for PDFs (#12).

The voice is test_cli's fake engine, the pass gets a fake detector (no real model), and the
model's "download" is a file:// URL, so nothing here touches the network.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from epub_factory import NavPoint, Page, build_epub
from fake_ocr import LOOP, FakeReader, PageReader, no_real_ocr
from pdf_factory import PAGE_HEIGHT, PAGE_WIDTH, PageBuilder, build_pdf, build_sample_book
from test_cli import FakeKokoro, no_real_engine  # noqa: F401  (the fixture makes the engine fake)

from tomecast import cli, layout_pass
from tomecast.downloads import Asset, is_installed
from tomecast.engines.audiocpp import EngineError
from tomecast.readers.heron import LayoutUnavailable
from tomecast.readers.pdf import read_pdf
from tomecast.readers.pdf_layout import HeronLayout, Label, Region


class WholePage:
    """A header band, a footer band and one text box over the rest of every page."""

    def __init__(self) -> None:
        self.pages = 0

    def detect(self, page: Any, width: float, height: float) -> list[Region]:
        self.pages += 1
        return [
            Region(Label.PAGE_HEADER, 0.95, 0, height - 40, width, height - 20),
            Region(Label.PAGE_FOOTER, 0.95, 0, 20, width, 45),
            Region(Label.TEXT, 0.9, 0, 46, width, height - 41),
        ]


class Broken:
    def detect(self, page: Any, width: float, height: float) -> list[Region]:
        raise RuntimeError("the model crashed")


class Pass:
    """Stands in for Docling Heron: records how it was made."""

    def __init__(self) -> None:
        self.detector: Any = WholePage()
        self.made: list[tuple[Path, int]] = []

    def __call__(self, root: Path | None = None, *, threads: int = 4) -> HeronLayout:
        assert root is not None
        self.made.append((root, threads))
        return HeronLayout(self.detector)


@pytest.fixture
def fake_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Pass:
    """No real model: a fake pass, and a model "downloaded" from a file:// URL."""
    source = tmp_path / "heron-source.onnx"
    source.write_bytes(b"a stand-in for the layout model" * 64)
    model = Asset(
        "Docling Heron page layout model (43M, FP32 ONNX)", source.as_uri(),
        hashlib.sha256(source.read_bytes()).hexdigest(), source.stat().st_size,
        "models/docling-layout-heron.onnx", opt_in=True,
    )  # fmt: skip
    monkeypatch.setattr(layout_pass, "MODEL", model)
    # The fake pass needs no ONNX Runtime, which CI's Python 3.15 job doesn't have.
    monkeypatch.setattr(layout_pass, "ADDON", dataclasses.replace(layout_pass.ADDON, modules=()))
    fake = Pass()
    monkeypatch.setattr(layout_pass, "heron_layout", fake)
    monkeypatch.setattr(layout_pass, "voice_threads", lambda: 8)
    return fake


def _pdf(tmp_path: Path) -> Path:
    return build_sample_book(tmp_path / "magi.pdf")


def _epub(tmp_path: Path) -> Path:
    return build_epub(
        tmp_path / "story.epub",
        [Page("one.xhtml", "<h1>Chapter One</h1><p>It began. It went on.</p>")],
        toc=[NavPoint("Chapter One", "one.xhtml")],
        title="A Story",
    )


def _at_a_terminal(monkeypatch: pytest.MonkeyPatch, answer: str | None) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("sys.stderr.isatty", lambda: True)

    def ask(prompt: object = "") -> str:
        if answer is None:
            raise EOFError  # Ctrl-D
        return answer

    monkeypatch.setattr("builtins.input", ask)


def test_convert_reads_a_pdf_with_the_ai_layout(
    tmp_path: Path, fake_pass: Pass, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _pdf(tmp_path)

    assert cli.main(["convert", str(book), "--ai-layout", "--yes"]) == 0

    captured = capsys.readouterr()
    # What it gets, on stderr with the rest of the pass's lines.
    assert "Docling Heron page layout model (43M, FP32 ONNX)" in captured.err
    assert "Licence: Apache 2.0." in captured.err
    assert re.search(
        r"^Read the layout with AI: 7 pages in \d+s; found \d+ headers and footers\.$",
        captured.err,
        re.MULTILINE,
    )
    assert fake_pass.made == [(tmp_path / "data", 4)]  # the voice's threads, at most 4
    assert fake_pass.detector.pages == 7
    assert is_installed(layout_pass.MODEL, tmp_path / "data")
    assert book.with_suffix(".m4b").is_file()
    # Every word the rules would voice was voiced: the pass lost nothing. (It may voice more:
    # this fake labels the footnote as text.)
    with_pass = Counter(" ".join(FakeKokoro.texts).split())
    FakeKokoro.texts = []
    assert cli.main(["convert", str(book), "--force"]) == 0
    by_the_rules = Counter(" ".join(FakeKokoro.texts).split())
    assert by_the_rules["Della"] > 0
    assert not by_the_rules - with_pass


def test_without_the_switch_nothing_is_downloaded_or_run(
    tmp_path: Path, fake_pass: Pass, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["convert", str(_pdf(tmp_path))]) == 0

    assert fake_pass.made == []
    assert not is_installed(layout_pass.MODEL, tmp_path / "data")
    assert "layout" not in capsys.readouterr().err


def test_a_book_that_isnt_a_pdf_is_read_as_usual(
    tmp_path: Path, fake_pass: Pass, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["convert", str(_epub(tmp_path)), "--ai-layout"]) == 0

    captured = capsys.readouterr()
    assert (
        "Note: --ai-layout only changes how PDFs are read, so story.epub is read as usual."
        in captured.err
    )
    assert "needs to download" not in captured.out + captured.err
    assert fake_pass.made == []
    assert (tmp_path / "story.m4b").is_file()


def test_nobody_to_ask_means_no_download(
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    book = _pdf(tmp_path)

    assert cli.main(["convert", str(book), "--ai-layout"]) == 1

    captured = capsys.readouterr()
    assert "Docling Heron page layout model (43M, FP32 ONNX) (0 MB)" in captured.err
    assert "run again with --yes to allow it, or without --ai-layout" in captured.err
    assert fake_pass.made == []
    assert not is_installed(layout_pass.MODEL, tmp_path / "data")
    assert not book.with_suffix(".m4b").exists()


@pytest.mark.parametrize("answer", ["y", "yes", "n", "", None])
def test_the_download_is_asked_about_at_a_terminal(
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answer: str | None,
) -> None:
    _at_a_terminal(monkeypatch, answer)
    agreed = answer in ("y", "yes")

    code = cli.main(["names", str(_pdf(tmp_path)), "--ai-layout"])

    captured = capsys.readouterr()
    # The listing and the question are on stderr: stdout is for the names.
    assert "Tomecast needs to download these once:" in captured.err
    assert "Download now? [y/N] " in captured.err
    assert "needs to download" not in captured.out
    assert "Download now?" not in captured.out
    assert is_installed(layout_pass.MODEL, tmp_path / "data") is agreed
    if agreed:
        assert code == 0
        assert "Dillingham" in captured.out
    else:
        assert code == 1
        assert "nothing was downloaded, so the book can't be read with --ai-layout" in (
            captured.err
        )
        assert "Traceback" not in captured.err


def test_once_downloaded_it_isnt_asked_again(
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    book = _pdf(tmp_path)
    assert cli.main(["names", str(book), "--ai-layout", "--yes"]) == 0
    capsys.readouterr()
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    assert cli.main(["names", str(book), "--ai-layout"]) == 0

    captured = capsys.readouterr()
    assert "needs to download" not in captured.out + captured.err
    assert "Read the layout with AI" in captured.err
    assert len(fake_pass.made) == 2


def test_without_the_layout_extra_it_says_how_to_add_it(
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    no_extra = dataclasses.replace(layout_pass.ADDON, modules=("tomecast_no_such_module",))
    monkeypatch.setattr(layout_pass, "ADDON", no_extra)

    assert cli.main(["convert", str(_pdf(tmp_path)), "--ai-layout", "--yes"]) == 1

    err = capsys.readouterr().err
    assert "--ai-layout needs Tomecast's layout extra (ONNX Runtime)" in err
    assert f"Add it with: {no_extra.install_extra}" in err
    assert " 'tomecast[layout]>=" in err
    assert not is_installed(layout_pass.MODEL, tmp_path / "data")  # nothing downloaded first


def test_pages_left_to_the_rules_are_reported_and_still_read(
    tmp_path: Path, fake_pass: Pass, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_pass.detector = Broken()
    book = _pdf(tmp_path)

    assert cli.main(["convert", str(book), "--ai-layout", "--yes"]) == 0

    err = capsys.readouterr().err
    assert (
        "Note: the layout model's boxes couldn't be trusted on pages 1–7, so the usual "
        "reader read them:" in err
    )
    assert "  page 1: layout model failed: the model crashed" in err
    assert "  …and 2 more." in err
    with_pass = list(FakeKokoro.texts)
    FakeKokoro.texts = []
    assert cli.main(["convert", str(book), "--force"]) == 0
    assert with_pass == FakeKokoro.texts  # the rules read every page: the same book


def _unloadable(root: Path | None = None, *, threads: int = 4) -> HeronLayout:
    # As onnxruntime says on a processor it can't run on, or of a model damaged after its check.
    raise LayoutUnavailable("The layout model docling-layout-heron.onnx can't be loaded: bad")


def _same_as_the_rules(book: Path) -> None:
    """The book voiced now is word for word what it is without --ai-layout."""
    with_switch = list(FakeKokoro.texts)
    FakeKokoro.texts = []
    assert cli.main(["convert", str(book), "--force"]) == 0
    assert with_switch == FakeKokoro.texts
    assert with_switch


def test_a_model_that_cant_be_loaded_leaves_the_book_to_the_usual_reader(
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(layout_pass, "heron_layout", _unloadable)
    book = _pdf(tmp_path)

    assert cli.main(["convert", str(book), "--ai-layout", "--yes"]) == 0

    err = capsys.readouterr().err
    assert (
        "Note: the AI layout model couldn't be used, so magi.pdf is read as usual:\n"
        "  The layout model docling-layout-heron.onnx can't be loaded: bad\n" in err
    )
    assert "Reading the layout with AI: page" not in err  # the pass never started
    assert "Read the layout with AI" not in err
    assert "tomecast: error" not in err
    assert book.with_suffix(".m4b").is_file()
    _same_as_the_rules(book)  # every sentence is still spoken


@pytest.mark.parametrize("problem", ["no connection", "wrong file"])
def test_a_model_that_cant_be_downloaded_leaves_the_book_to_the_usual_reader(
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    problem: str,
) -> None:
    model = layout_pass.MODEL
    if problem == "no connection":
        url = (tmp_path / "not-there.onnx").as_uri()
        model = dataclasses.replace(model, url=url)
    else:
        model = dataclasses.replace(model, sha256="0" * 64)
    monkeypatch.setattr(layout_pass, "MODEL", model)
    book = _pdf(tmp_path)

    assert cli.main(["convert", str(book), "--ai-layout", "--yes"]) == 0

    err = capsys.readouterr().err
    assert "Note: the AI layout model couldn't be used, so magi.pdf is read as usual:\n" in err
    reason = (
        f"couldn't download {model.name} from"
        if problem == "no connection"
        else f"{model.name} failed its checksum check"
    )
    assert f"read as usual:\n  {reason}" in err  # on a line of its own, under the note
    assert fake_pass.made == []
    assert not is_installed(layout_pass.MODEL, tmp_path / "data")
    assert book.with_suffix(".m4b").is_file()
    _same_as_the_rules(book)


def test_names_falls_back_too_and_keeps_its_stdout_for_the_names(
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(layout_pass, "heron_layout", _unloadable)

    assert cli.main(["names", str(_pdf(tmp_path)), "--ai-layout", "--yes"]) == 0

    captured = capsys.readouterr()
    assert "Dillingham" in captured.out
    assert "couldn't be used" in captured.err
    assert "AI layout" not in captured.out


def test_the_system_is_checked_before_the_pass(
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unsupported() -> None:
        raise EngineError("The Kokoro voice engine needs a 64-bit Intel or AMD processor")

    monkeypatch.setattr(cli, "check_system", unsupported)

    assert cli.main(["convert", str(_pdf(tmp_path)), "--ai-layout", "--yes"]) == 1

    assert "needs a 64-bit Intel or AMD processor" in capsys.readouterr().err
    assert fake_pass.made == []  # no pass to wait for first
    assert not is_installed(layout_pass.MODEL, tmp_path / "data")  # and nothing downloaded


def test_names_reads_a_pdf_with_the_ai_layout(
    tmp_path: Path, fake_pass: Pass, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _pdf(tmp_path)

    assert cli.main(["names", str(book), "--ai-layout", "--yes"]) == 0

    captured = capsys.readouterr()
    assert "Dillingham" in captured.out
    assert "Read the layout with AI: 7 pages" in captured.err
    # The download's listing went to stderr with the rest: stdout is the names and the hint.
    assert "Tomecast needs to download these once:" in captured.err
    for line in ("needs to download", "Total:", "Licence", "Docling Heron"):
        assert line not in captured.out
    assert read_pdf(book).chapters  # the book itself is untouched


def test_progress_shows_the_page_being_read(
    tmp_path: Path, fake_pass: Pass, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["names", str(_pdf(tmp_path)), "--ai-layout", "--yes"]) == 0

    lines = [line for line in capsys.readouterr().err.splitlines() if "AI: page" in line]
    # Not a terminal: one line a tenth of the way, never the finished page again.
    assert lines[0] == "Reading the layout with AI: page 1 of 7"
    assert lines[1] == "Reading the layout with AI: page 2 of 7"
    assert not any(line.startswith("Reading the layout with AI: page 8") for line in lines)


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_at_a_terminal_the_page_line_updates_in_place(
    tmp_path: Path, fake_pass: Pass, monkeypatch: pytest.MonkeyPatch
) -> None:
    terminal = _Terminal()
    monkeypatch.setattr("sys.stderr", terminal)

    assert cli.main(["names", str(_pdf(tmp_path)), "--ai-layout", "--yes"]) == 0

    shown = terminal.getvalue()
    assert "\rReading the layout with AI: page 1 of 7\x1b[K" in shown
    assert "\rReading the layout with AI: page 7 of 7, about " in shown
    assert "\\x1b" not in shown  # its own "clear the rest" isn't escaped by the filter
    assert "left\x1b[K\nRead the layout with AI: 7 pages in " in shown  # the line ends first


def test_doctor_lists_the_add_on_without_downloading_it(
    tmp_path: Path, fake_pass: Pass, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["doctor"]) == 0

    out = capsys.readouterr().out
    assert "Add-ons (off by default; each downloads its files only once it's turned on):" in out
    assert (
        "  --ai-layout, AI page layout for PDFs (Docling Heron): not installed (171 MB, "
        "Apache 2.0; downloaded when first used, after asking)" in out
    )
    assert "Docling Heron" not in out.split("Installed:")[1].split("Add-ons")[0]
    assert not (tmp_path / "data" / "models").exists()


def test_doctor_says_when_the_add_on_is_installed_or_lacks_its_extra(
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The fixture's add-on, whose extra counts as installed, with the fixture's model.
    addon = dataclasses.replace(layout_pass.ADDON, assets=(layout_pass.MODEL,))
    monkeypatch.setattr(cli, "ADDONS", (addon,))
    layout_pass.download(tmp_path / "data")

    assert cli.main(["doctor"]) == 0
    assert "--ai-layout, AI page layout for PDFs (Docling Heron): installed" in (
        capsys.readouterr().out
    )

    no_extra = dataclasses.replace(addon, modules=("tomecast_no_such_module",))
    monkeypatch.setattr(cli, "ADDONS", (no_extra,))
    assert cli.main(["doctor"]) == 0
    assert (
        "--ai-layout, AI page layout for PDFs (Docling Heron): downloaded, but needs the "
        f"layout extra: {no_extra.install_extra}\n" in capsys.readouterr().out
    )


@pytest.mark.parametrize("ai_layout", [True, False])
def test_ai_cleanup_judges_the_pdf_as_it_was_read(
    tmp_path: Path, fake_pass: Pass, monkeypatch: pytest.MonkeyPatch, ai_layout: bool
) -> None:
    """With both add-ons, the AI cleanup pass gets the layout pass's reading; without
    --ai-layout, the rules' reading."""
    from tomecast.ai import cleanup_pass

    judged: list[Any] = []

    def run_pass(book: Any, root: Path, **kwargs: object) -> cleanup_pass.PassResult:
        judged.append(book)
        return cleanup_pass.PassResult(book, None)

    monkeypatch.setattr(cleanup_pass, "run_pass", run_pass)
    book = _pdf(tmp_path)
    switches = ["--ai-layout"] if ai_layout else []
    assert cli.main(["convert", str(book), *switches, "--ai-cleanup", "--yes"]) == 0
    assert len(judged) == 1
    by_the_rules = read_pdf(book)
    if ai_layout:
        assert fake_pass.detector.pages == 7  # the layout was read first
        assert judged[0] != by_the_rules
    else:
        assert judged[0] == by_the_rules


# --- With --ocr: the pages OCR read, then the pass, once ---------------------------------------

SCANNED = [
    "One dollar and eighty-seven cents. That was all.",
    "Three times Della counted it. And the next day would be Christmas.",
    "There was clearly nothing to do but flop down on the shabby little couch and howl.",
]


def _plate_pdf(tmp_path: Path) -> tuple[Path, list[str]]:
    """A text PDF with one page that's a picture (page 3), and its pages' words."""
    words = ["It began.", "It went on.", "It ended.", "That was all."]
    pages = [PageBuilder().paragraph([text]).page for text in words]
    pages.insert(2, PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page)
    return build_pdf(tmp_path / "plate.pdf", pages, title="A Plate"), words


def test_ocr_reads_the_picture_pages_then_the_pass_reads_the_book_once_with_them(
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With --ocr and --ai-layout, the usual reader finds the picture page, OCR reads it, and
    the pass reads the book once, with that page as OCR read it: no word is lost, and the
    order is the book's."""
    path, words = _plate_pdf(tmp_path)
    no_real_ocr(monkeypatch, FakeReader(["Della counted it."]))

    assert cli.main(["convert", str(path), "--ocr", "--ai-layout", "--yes"]) == 0

    captured = capsys.readouterr()
    assert "Read 1 scanned page in" in captured.out
    assert re.search(r"^Read the layout with AI: 5 pages in \d+s", captured.err, re.MULTILINE)
    assert len(fake_pass.made) == 1  # the pass ran once, after OCR
    assert fake_pass.detector.pages == 4  # the pages with text: OCR read the picture
    expected = [*words[:2], "Della counted it.", *words[2:]]
    assert " ".join(FakeKokoro.texts).split() == " ".join(expected).split()


def test_a_page_ocr_read_only_in_part_is_still_named_after_the_pass(
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path, _ = _plate_pdf(tmp_path)
    no_real_ocr(monkeypatch, PageReader(["", "", LOOP]))

    assert cli.main(["convert", str(path), "--ocr", "--ai-layout", "--yes"]) == 0

    out = capsys.readouterr().out
    # Once when it's read, and once more in the notes at the end (the book's warnings).
    assert out.count("Scanned page 3 couldn't be read in full.") == 2


def test_with_ocr_a_pdf_without_picture_pages_is_read_by_the_pass_as_asked(
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    no_real_ocr(monkeypatch, FakeReader([]))

    assert cli.main(["convert", str(_pdf(tmp_path)), "--ocr", "--ai-layout", "--yes"]) == 0

    captured = capsys.readouterr()
    assert re.search(r"^Read the layout with AI: 7 pages in ", captured.err, re.MULTILINE)
    assert len(fake_pass.made) == 1
    assert "scanned page" not in captured.out


def test_on_a_whole_scan_the_pass_changes_nothing_and_says_so(
    tmp_path: Path,
    fake_pass: Pass,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    picture = PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page
    path = build_pdf(tmp_path / "scan.pdf", [picture] * 3, title="A Scan")
    no_real_ocr(monkeypatch, FakeReader(SCANNED))

    assert cli.main(["convert", str(path), "--ocr", "--ai-layout", "--yes"]) == 0

    captured = capsys.readouterr()
    assert (
        "Note: --ai-layout changes nothing on a scan: OCR reads each page by its layout already.\n"
    ) in captured.err
    assert fake_pass.made == []  # not run, and its model not downloaded for it
    assert " ".join(FakeKokoro.texts).split() == " ".join(SCANNED).split()
