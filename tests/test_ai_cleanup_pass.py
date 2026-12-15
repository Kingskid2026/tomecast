"""The AI cleanup pass as the window and the terminal run it: consent, the download, the
server, and that it never stops a conversion. No network and no model: the download step and
the server are stand-ins, and the "model" labels lines by a rule."""

from __future__ import annotations

import http.client
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import ClassVar

import pytest

from tomecast import downloads, manifest
from tomecast.ai import cleanup_pass, judge
from tomecast.ai.judge import EditCheckError, Message, ModelTimeout, Reply
from tomecast.ai.llama import LlamaError
from tomecast.book import Book, Chapter
from tomecast.cleanup import clean

JUNK = ("[Blank Page]", "TRANSCRIBER'S NOTE")
BOOK = Book(
    "A Story",
    ("Someone",),
    "en",
    (
        Chapter("CHAPTER I.", ("It began. It went on.", JUNK[0], "It ended.", JUNK[1])),
        Chapter("CHAPTER II.", ("More of it.",)),
    ),
)


class DropAll:
    """A model that labels every line it's asked about "drop" (the guards decide), or fails
    the way it's told to."""

    def __init__(self, fail: Exception | None = None) -> None:
        self.fail = fail
        self.asked = 0

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, object],
        max_tokens: int,
        timeout: float,
    ) -> Reply:
        self.asked += 1
        if self.fail is not None:
            raise self.fail
        keys = schema["properties"]
        assert isinstance(keys, dict)
        return Reply(json.dumps(dict.fromkeys(keys, "drop")))


class FakeServer:
    """Stands in for LlamaServer as a context manager, recording how it was started."""

    started: ClassVar[list[tuple[Path, Path, int]]] = []
    stopped: ClassVar[int] = 0

    def __init__(self, model: DropAll, fail_to_start: Exception | None = None) -> None:
        self.model = model
        self.fail_to_start = fail_to_start

    def __call__(self, executable: Path, model: Path, threads: int) -> FakeServer:
        FakeServer.started.append((executable, model, threads))
        return self

    def __enter__(self) -> DropAll:
        if self.fail_to_start is not None:
            raise self.fail_to_start
        return self.model

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        FakeServer.stopped += 1


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[list[downloads.Asset]]:
    """Replace the download step: it asks ``consent`` about the pass's files as prepare()
    does, and "installs" them only if the answer is yes."""
    questions: list[list[downloads.Asset]] = []
    FakeServer.started, FakeServer.stopped = [], 0

    def prepare(
        assets: Sequence[downloads.Asset],
        root: Path,
        *,
        consent: Callable[[Sequence[downloads.Asset], bool], bool],
        **kwargs: object,
    ) -> downloads.Prepared:
        questions.append(list(assets))
        if not consent(assets, False):
            raise downloads.DownloadDeclined("nothing was downloaded")
        return downloads.Prepared(builds={manifest.LLAMACPP_CPU.slot: tmp_path / "llamacpp"})

    monkeypatch.setattr(downloads, "prepare", prepare)
    return questions


def spoken(book: Book) -> list[str]:
    result = clean(book)
    return [p for i in result.kept for p in result.book.chapters[i].spoken_paragraphs()]


def test_the_pass_asks_first_then_leaves_out_junk_and_stops_its_server(
    asked: list[list[downloads.Asset]], tmp_path: Path
) -> None:
    model = DropAll()
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda missing, updates: True, server=FakeServer(model), threads=3
    )
    assert asked == [list(manifest.AI_CLEANUP_ASSETS)]
    assert cleanup_pass.gigabytes(cleanup_pass.DOWNLOAD_BYTES) == "1.07 GB"
    executable, model_file, threads = FakeServer.started[0]
    assert executable == tmp_path / "llamacpp" / manifest.LLAMACPP_SERVER
    assert model_file == tmp_path / manifest.LFM3_QAD_Q4_0.path
    assert threads == 3
    assert FakeServer.stopped == 1
    assert result.note is None and result.judged is not None
    assert result.judged.dropped == 2
    # Every other line is spoken, unchanged; only the junk is gone.
    assert spoken(result.book) == [line for line in spoken(BOOK) if line not in JUNK]


def test_saying_no_to_the_download_cleans_by_the_rules_alone(
    asked: list[list[downloads.Asset]], tmp_path: Path
) -> None:
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda missing, updates: False, server=FakeServer(DropAll())
    )
    assert result.book is BOOK and result.judged is None
    assert result.note == cleanup_pass.DECLINED_NOTE
    assert FakeServer.started == []


@pytest.mark.parametrize(
    "failure",
    [LlamaError("llama-server stopped while starting:\nerror: out of memory"), OSError("no")],
)
def test_a_server_that_wont_start_never_stops_the_conversion(
    asked: list[list[downloads.Asset]], tmp_path: Path, failure: Exception
) -> None:
    server = FakeServer(DropAll(), fail_to_start=failure)
    result = cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True, server=server)
    assert result.book is BOOK and result.judged is None
    assert result.note is not None and "rules alone" in result.note
    assert "\n" not in result.note  # one line for the user, not the server's log


def test_a_model_that_keeps_timing_out_stops_the_pass_not_the_conversion(
    asked: list[list[downloads.Asset]], tmp_path: Path
) -> None:
    model = DropAll(fail=ModelTimeout("too slow"))
    chapters = tuple(Chapter(f"CHAPTER {n}.", ("Text.", JUNK[0], "More text.")) for n in "123")
    book = Book("T", (), "en", chapters)
    result = cleanup_pass.run_pass(
        book, tmp_path, consent=lambda m, u: True, server=FakeServer(model)
    )
    assert result.note is not None and "took too long" in result.note
    assert model.asked == 2  # it stopped asking after 2 timeouts in a row
    assert spoken(result.book) == spoken(book)  # nothing judged, so nothing changed
    assert FakeServer.stopped == 1


@pytest.mark.parametrize(
    ("failure", "name"),
    [
        (http.client.IncompleteRead(b"{"), "IncompleteRead"),  # the connection broke partway
        (ValueError("a reply the runner didn't expect"), "ValueError"),
        (KeyError("properties"), "KeyError"),  # a bug
    ],
)
def test_an_error_the_model_raises_unexpectedly_never_stops_the_conversion(
    asked: list[list[downloads.Asset]], tmp_path: Path, failure: Exception, name: str
) -> None:
    """The review's finding: only the server's and the model's own errors were caught, so
    any other one stopped ``tomecast convert --ai-cleanup`` instead of falling back."""
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda m, u: True, server=FakeServer(DropAll(fail=failure))
    )
    assert result.book is BOOK and result.judged is None
    assert result.note is not None and "rules alone" in result.note and name in result.note
    assert "\n" not in result.note
    assert FakeServer.stopped == 1
    assert spoken(result.book) == spoken(BOOK)  # every line, as the rules alone read it


def test_a_failed_safety_check_throws_the_whole_pass_away(
    asked: list[list[downloads.Asset]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check that no kept line changed (check_chapters) is the pass's safety net: when
    it fails, none of the pass's edits are used, and the book is converted all the same."""
    seen: list[str] = []

    def check_chapters(*args: object) -> None:
        seen.append("checked")
        raise EditCheckError("kept line 3 changed: " + repr("It ended. " * 100))

    monkeypatch.setattr(judge, "check_chapters", check_chapters)
    result = cleanup_pass.run_pass(
        BOOK, tmp_path, consent=lambda m, u: True, server=FakeServer(DropAll())
    )
    assert seen  # the check ran, and failed
    assert result.book is BOOK and result.judged is None
    assert result.note is not None
    assert result.note.startswith("The AI pass couldn't run (EditCheckError: kept line 3")
    assert result.note.endswith("so the book is cleaned by the rules alone.")
    assert len(result.note) < 300  # the error is cut short, not the whole line it quotes
    assert FakeServer.stopped == 1


def test_a_bug_while_preparing_the_files_never_stops_the_conversion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def prepare(*args: object, **kwargs: object) -> downloads.Prepared:
        raise TypeError("unexpected keyword")

    monkeypatch.setattr(downloads, "prepare", prepare)
    result = cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True)
    assert result.book is BOOK and result.judged is None
    assert result.note is not None and "rules alone" in result.note


def test_stopping_while_preparing_the_files_still_stops_the_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The window's Stop during the download isn't an error to turn into a note."""

    def prepare(*args: object, **kwargs: object) -> downloads.Prepared:
        raise downloads.Cancelled

    monkeypatch.setattr(downloads, "prepare", prepare)
    with pytest.raises(downloads.Cancelled):
        cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True)


def test_a_download_that_fails_cleans_by_the_rules_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def prepare(*args: object, **kwargs: object) -> downloads.Prepared:
        raise downloads.DownloadError("the download didn't match its checksum")

    monkeypatch.setattr(downloads, "prepare", prepare)
    result = cleanup_pass.run_pass(BOOK, tmp_path, consent=lambda m, u: True)
    assert result.book is BOOK
    assert result.note is not None and "checksum" in result.note and "rules alone" in result.note


def test_stopping_the_pass_discards_it(asked: list[list[downloads.Asset]], tmp_path: Path) -> None:
    model = DropAll()
    stop = [False]

    def progress(done: int, total: int) -> None:
        stop[0] = True  # the user presses Stop after the first chapter

    result = cleanup_pass.run_pass(
        BOOK,
        tmp_path,
        consent=lambda m, u: True,
        server=FakeServer(model),
        progress=progress,
        cancelled=lambda: stop[0],
    )
    assert result.book is BOOK and result.judged is None and result.note is None
    assert FakeServer.stopped == 1


def test_the_pass_files_are_not_installed_on_a_new_computer(tmp_path: Path) -> None:
    assert not cleanup_pass.is_installed(tmp_path)
