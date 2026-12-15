"""Tests for the M4B packager, run against the real bundled ffmpeg on short generated tones."""

from __future__ import annotations

import array
import itertools
import math
import re
import struct
import subprocess
import sys
import wave
import zlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import imageio_ffmpeg  # type: ignore[import-untyped]
import pytest

from tomecast import packaging
from tomecast.book import Cover
from tomecast.packaging import (
    AudiobookInfo,
    ChapterAudio,
    OutputExistsError,
    PackagedChapter,
    PackagingError,
    cover_is_usable,
    write_m4b,
    write_mp3s,
)

FFMPEG: str = imageio_ffmpeg.get_ffmpeg_exe()
RATE = 24_000
TOLERANCE = 0.05  # seconds

INFO = AudiobookInfo(
    title="The Test Book",
    authors=("Ada Writer", "Bo Coauthor"),
    narrator="Kokoro (af_heart)",
    language="en",
    cover=None,
)


# --- Making input files -------------------------------------------------------------------


def write_tone(
    path: Path,
    seconds: float,
    *,
    rate: int = RATE,
    channels: int = 1,
    frequency: float = 440.0,
) -> Path:
    """Write a sine tone as a 16-bit PCM WAV file."""
    frames = round(seconds * rate)
    samples = array.array(
        "h",
        (
            round(8000 * math.sin(2 * math.pi * frequency * i / rate))
            for i in range(frames)
            for _ in range(channels)
        ),
    )
    if sys.byteorder == "big":
        samples.byteswap()  # WAV data is little-endian
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return path


def chapter(
    folder: Path, title: str, parts: list[tuple[float, float]], frequency: float = 440.0
) -> ChapterAudio:
    """A chapter of tones: ``parts`` is a list of (tone seconds, gap seconds after it)."""
    stem = re.sub(r"\W+", "-", title).strip("-") or "untitled"
    segments = tuple(
        write_tone(folder / f"{stem}-{i}.wav", seconds, frequency=frequency)
        for i, (seconds, _) in enumerate(parts)
    )
    return ChapterAudio(title, segments, tuple(gap for _, gap in parts))


def three_chapters(folder: Path) -> list[ChapterAudio]:
    """Chapters lasting 1.6 s, 1.3 s and 2.25 s, each ending in silence."""
    return [
        chapter(folder, "Prologue", [(0.5, 0.2), (0.3, 0.6)], frequency=330),
        chapter(folder, "The Road", [(0.8, 0.5)], frequency=440),
        chapter(folder, "Home", [(0.4, 0.1), (0.6, 0.25), (0.2, 0.7)], frequency=550),
    ]


THREE_CHAPTERS_EXPECTED = [("Prologue", 0.0, 1.6), ("The Road", 1.6, 2.9), ("Home", 2.9, 5.15)]


def png_chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind + data)
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def tiny_png() -> bytes:
    """A valid 2x2 red PNG, built by hand."""
    width = height = 2
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    rows = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + png_chunk(b"IDAT", zlib.compress(rows))
        + png_chunk(b"IEND", b"")
    )


def black_png(width: int, height: int) -> bytes:
    """A valid black PNG (8-bit grey), built by hand. Its rows of zeros compress to almost
    nothing, however big it is: 12000 x 12000 is 140 KB, and decodes to 144 MB."""
    compressor = zlib.compressobj(9)
    row = bytes(1 + width)  # each row's filter type (none), then its pixels
    pixels = b"".join(compressor.compress(row) for _ in range(height)) + compressor.flush()
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + png_chunk(b"IDAT", pixels)
        + png_chunk(b"IEND", b"")
    )


def tiny_jpeg(folder: Path, size: str = "16x16") -> bytes:
    """A valid red JPEG, 16x16 unless ``size`` says otherwise, made by the bundled ffmpeg."""
    path = folder / f"cover-{size}.jpg"
    run_ffmpeg("-f", "lavfi", "-i", f"color=red:s={size}", "-frames:v", "1", str(path))
    return path.read_bytes()


# --- Reading the result back --------------------------------------------------------------


def run_ffmpeg(*args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", *args],
        capture_output=True,
        check=check,
    )


@dataclass(frozen=True)
class Metadata:
    tags: dict[str, str]
    chapters: list[tuple[str, float, float]]  # (title, start seconds, end seconds)


_FFMETADATA_LINE = re.compile(r"(?:\\.|[^\\\n])*", re.DOTALL)  # a line, with escapes
_FFMETADATA_ENTRY = re.compile(r"((?:\\.|[^\\=])*)=(.*)", re.DOTALL)  # key=value


def _unescape(text: str) -> str:
    return re.sub(r"\\(.)", r"\1", text, flags=re.DOTALL)


def read_metadata(path: Path) -> Metadata:
    """Read tags and chapters with ``ffmpeg -i <file> -f ffmetadata -``."""
    text = run_ffmpeg("-i", str(path), "-f", "ffmetadata", "-").stdout.decode("utf-8")
    tags: dict[str, str] = {}
    chapters: list[dict[str, str]] = []
    section = tags
    for line in _FFMETADATA_LINE.findall(text):
        if not line or line.startswith((";", "#")):
            continue
        if line == "[CHAPTER]":
            section = {}
            chapters.append(section)
        elif entry := _FFMETADATA_ENTRY.fullmatch(line):
            section[_unescape(entry[1])] = _unescape(entry[2])

    def seconds(chapter: dict[str, str], key: str) -> float:
        return float(int(chapter[key]) * Fraction(chapter["TIMEBASE"]))

    return Metadata(
        tags,
        [(c.get("title", ""), seconds(c, "START"), seconds(c, "END")) for c in chapters],
    )


@dataclass(frozen=True)
class Probe:
    duration: float
    audio: list[str]  # stream descriptions, e.g. "aac (LC) (mp4a / ...), 24000 Hz, mono, ..."
    video: list[str]


def probe(path: Path) -> Probe:
    """Read the duration and streams from what ``ffmpeg -i <file>`` prints."""
    stderr = subprocess.run(
        [FFMPEG, "-hide_banner", "-nostdin", "-i", str(path)], capture_output=True, check=False
    ).stderr.decode("utf-8")
    duration = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    assert duration, stderr
    hours, minutes, secs = duration.groups()
    streams = re.findall(r"Stream #0:\d+\S*: (\w+): (.*)", stderr)
    return Probe(
        duration=int(hours) * 3600 + int(minutes) * 60 + float(secs),
        audio=[description for kind, description in streams if kind == "Audio"],
        video=[description for kind, description in streams if kind == "Video"],
    )


def decode(path: Path) -> array.array[int]:
    """Decode the audiobook's audio back to 16-bit mono samples."""
    pcm = run_ffmpeg("-i", str(path), "-map", "0:a", "-f", "s16le", "-ac", "1", "-").stdout
    samples = array.array("h")
    samples.frombytes(pcm)
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def extract_cover(path: Path) -> bytes:
    """The attached cover image, copied out unchanged."""
    return run_ffmpeg("-i", str(path), "-map", "0:v", "-c", "copy", "-f", "image2pipe", "-").stdout


# --- Running the packager -----------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    output: Path
    workdir: Path
    chapters: list[PackagedChapter]


def package(
    tmp_path: Path,
    chapters: list[ChapterAudio],
    info: AudiobookInfo = INFO,
    *,
    bitrate: str = "64k",
    ffmpeg: str | None = None,
    tempo: float = 1.0,
) -> Run:
    """Package ``chapters`` into ``tmp_path/out/book.m4b``, using ``tmp_path/work``."""
    output = tmp_path / "out" / "book.m4b"
    workdir = tmp_path / "work"
    output.parent.mkdir(exist_ok=True)
    packaged = write_m4b(
        chapters, info, output, workdir=workdir, bitrate=bitrate, ffmpeg=ffmpeg, tempo=tempo
    )
    return Run(output, workdir, packaged.chapters)


@pytest.fixture(scope="module")
def three_chapter_book(tmp_path_factory: pytest.TempPathFactory) -> Run:
    tmp_path = tmp_path_factory.mktemp("book")
    return package(tmp_path, three_chapters(tmp_path / "segments"))


# --- A normal book ------------------------------------------------------------------------


def test_returns_chapter_times_from_exact_frame_counts(three_chapter_book: Run) -> None:
    chapters = three_chapter_book.chapters

    assert all(isinstance(c, PackagedChapter) for c in chapters)
    assert [c.title for c in chapters] == [title for title, _, _ in THREE_CHAPTERS_EXPECTED]
    assert [c.start_seconds for c in chapters] == pytest.approx([0.0, 1.6, 2.9], abs=1e-9)
    assert [c.end_seconds for c in chapters] == pytest.approx([1.6, 2.9, 5.15], abs=1e-9)


# --- Tempo (the time-stretch for speeds the voice can't reach) -----------------------------


@pytest.fixture(scope="module")
def stretched_book(tmp_path_factory: pytest.TempPathFactory) -> Run:
    tmp_path = tmp_path_factory.mktemp("stretched")
    return package(tmp_path, three_chapters(tmp_path / "segments"), tempo=2.0)


def test_tempo_halves_the_duration_and_keeps_every_chapter(
    three_chapter_book: Run, stretched_book: Run
) -> None:
    normal = probe(three_chapter_book.output).duration
    fast = probe(stretched_book.output).duration
    assert fast == pytest.approx(normal / 2, rel=0.01)
    assert len(read_metadata(stretched_book.output).chapters) == 3


def test_tempo_moves_the_chapter_marks_and_the_returned_times(
    three_chapter_book: Run, stretched_book: Run
) -> None:
    returned = stretched_book.chapters
    assert [c.title for c in returned] == [t for t, _, _ in THREE_CHAPTERS_EXPECTED]
    assert [c.start_seconds for c in returned] == pytest.approx([0.0, 0.8, 1.45], abs=1e-9)
    assert [c.end_seconds for c in returned] == pytest.approx([0.8, 1.45, 2.575], abs=1e-9)
    marks = read_metadata(stretched_book.output).chapters
    assert [m[1] for m in marks] == pytest.approx([0.0, 0.8, 1.45], abs=TOLERANCE)
    assert marks[-1][2] == pytest.approx(probe(stretched_book.output).duration, abs=TOLERANCE)


def test_tempo_changes_the_speed_but_not_the_pitch(tmp_path: Path) -> None:
    tone = chapter(tmp_path / "s", "Tone", [(2.0, 0.0)], frequency=440)
    run = package(tmp_path, [tone], tempo=2.0)
    samples = decode(run.output)
    # Count rising zero crossings in the middle second: 440 Hz stays 440 Hz.
    middle = samples[RATE // 4 : RATE // 4 + RATE // 2]
    crossings = sum(1 for a, b in itertools.pairwise(middle) if a < 0 <= b)
    assert crossings / 0.5 == pytest.approx(440, rel=0.03)


@pytest.mark.parametrize("tempo", [0.4, 2.5, 0.0, float("nan")])
def test_tempo_outside_the_atempo_range_is_refused(tmp_path: Path, tempo: float) -> None:
    with pytest.raises(PackagingError, match="tempo"):
        package(tmp_path, three_chapters(tmp_path / "s"), tempo=tempo)
    assert not (tmp_path / "out" / "book.m4b").exists()


def test_stretch_wav_speeds_a_wav_up(tmp_path: Path) -> None:
    source = write_tone(tmp_path / "in.wav", 2.0)
    packaging.stretch_wav(source, tmp_path / "out.wav", 2.0)
    with wave.open(str(tmp_path / "out.wav"), "rb") as wav:
        assert wav.getnframes() / wav.getframerate() == pytest.approx(1.0, rel=0.02)
    with pytest.raises(PackagingError, match="tempo"):
        packaging.stretch_wav(source, tmp_path / "x.wav", 3.0)


def test_chapter_markers_have_the_right_titles_and_times(three_chapter_book: Run) -> None:
    chapters = read_metadata(three_chapter_book.output).chapters

    assert len(chapters) == 3
    for (title, start, end), (want_title, want_start, want_end) in zip(
        chapters, THREE_CHAPTERS_EXPECTED, strict=True
    ):
        assert title == want_title
        assert start == pytest.approx(want_start, abs=TOLERANCE)
        assert end == pytest.approx(want_end, abs=TOLERANCE)


def test_length_is_the_sum_of_segments_and_gaps(three_chapter_book: Run) -> None:
    assert probe(three_chapter_book.output).duration == pytest.approx(5.15, abs=TOLERANCE)
    # Decoded, it's sample-exact: AAC's encoder delay and padding are trimmed.
    assert len(decode(three_chapter_book.output)) == round(5.15 * RATE)


def test_each_chapter_starts_speaking_at_its_marker(three_chapter_book: Run) -> None:
    """No drift: each chapter's first sound is where its marker says, not later."""
    samples = decode(three_chapter_book.output)
    for packaged in three_chapter_book.chapters:
        marker = round(packaged.start_seconds * RATE)
        search_from = max(0, marker - RATE // 10)  # 0.1 s of the previous chapter's silence
        onset = next(i for i in range(search_from, len(samples)) if abs(samples[i]) > 4000)
        assert abs(onset - marker) / RATE < 0.005, packaged.title


def test_has_exactly_one_mono_aac_stream_and_no_cover(three_chapter_book: Run) -> None:
    streams = probe(three_chapter_book.output)

    assert len(streams.audio) == 1
    assert streams.audio[0].startswith("aac")
    assert "24000 Hz, mono" in streams.audio[0]
    assert streams.video == []


def test_writes_book_tags(three_chapter_book: Run) -> None:
    tags = read_metadata(three_chapter_book.output).tags

    assert tags["title"] == "The Test Book"
    assert tags["album"] == "The Test Book"
    assert tags["artist"] == "Ada Writer, Bo Coauthor"
    assert tags["album_artist"] == "Ada Writer, Bo Coauthor"
    assert tags["composer"] == "Kokoro (af_heart)"
    assert tags["genre"] == "Audiobook"
    assert tags["major_brand"].strip() == "M4B"


def test_success_leaves_no_temporary_files(three_chapter_book: Run) -> None:
    assert list(three_chapter_book.workdir.iterdir()) == []
    assert list(three_chapter_book.output.parent.iterdir()) == [three_chapter_book.output]


def test_replaces_an_existing_output(tmp_path: Path) -> None:
    old = tmp_path / "out" / "book.m4b"
    old.parent.mkdir()
    old.write_bytes(b"an older audiobook")

    run = package(tmp_path, [chapter(tmp_path, "Only", [(0.3, 0.1)])])

    assert len(probe(run.output).audio) == 1


def test_no_overwrite_uses_the_wanted_name_when_it_is_free(tmp_path: Path) -> None:
    output = tmp_path / "out" / "book.m4b"
    output.parent.mkdir()
    book = write_m4b(
        [chapter(tmp_path, "Only", [(0.3, 0.1)])], INFO, output, workdir=tmp_path / "w",
        overwrite=False,
    )  # fmt: skip
    assert book.output == output
    assert [p.name for p in output.parent.iterdir()] == ["book.m4b"]


def test_no_overwrite_moves_to_the_next_free_name_and_keeps_the_other_file(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "book.m4b").write_bytes(b"mine")
    (out / "book (2).m4b").write_bytes(b"also mine")
    book = write_m4b(
        [chapter(tmp_path, "Only", [(0.3, 0.1)])], INFO, out / "book.m4b",
        workdir=tmp_path / "w", overwrite=False,
    )  # fmt: skip
    assert book.output == out / "book (3).m4b"
    assert (out / "book.m4b").read_bytes() == b"mine"
    assert (out / "book (2).m4b").read_bytes() == b"also mine"
    assert len(probe(book.output).audio) == 1
    assert sorted(p.name for p in out.iterdir()) == ["book (2).m4b", "book (3).m4b", "book.m4b"]


def test_no_overwrite_survives_a_file_appearing_while_encoding(tmp_path: Path) -> None:
    """The name was free when the encode started, but taken by the time it finished."""
    out = tmp_path / "out"
    out.mkdir()
    target = out / "book.m4b"
    chapters = [chapter(tmp_path, "Only", [(0.3, 0.1)])]

    real = packaging._encode

    def encode_then_someone_saves(*args: Any, **kwargs: Any) -> None:
        real(*args, **kwargs)
        target.write_bytes(b"saved by someone else meanwhile")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(packaging, "_encode", encode_then_someone_saves)
        book = write_m4b(chapters, INFO, target, workdir=tmp_path / "w", overwrite=False)

    assert book.output == out / "book (2).m4b"
    assert target.read_bytes() == b"saved by someone else meanwhile"
    assert len(probe(book.output).audio) == 1


def test_no_overwrite_without_hard_links_still_never_replaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "book.m4b").write_bytes(b"mine")

    def no_links(src: object, dst: object) -> None:
        raise PermissionError("hard links aren't supported here")

    monkeypatch.setattr("os.link", no_links)
    book = write_m4b(
        [chapter(tmp_path, "Only", [(0.3, 0.1)])], INFO, out / "book.m4b",
        workdir=tmp_path / "w", overwrite=False,
    )  # fmt: skip
    assert book.output == out / "book (2).m4b"
    assert (out / "book.m4b").read_bytes() == b"mine"
    assert len(probe(book.output).audio) == 1
    assert sorted(p.name for p in out.iterdir()) == ["book (2).m4b", "book.m4b"]


@pytest.mark.parametrize("hard_links", [True, False])
def test_no_overwrite_no_rename_refuses_a_file_that_appeared_while_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hard_links: bool
) -> None:
    """The command line's mode: the name was free when the encode started, but taken by the
    time it finished, so nothing is written (and nothing replaced)."""
    out = tmp_path / "out"
    out.mkdir()
    target = out / "book.m4b"
    real = packaging._encode

    def encode_then_someone_saves(*args: Any, **kwargs: Any) -> None:
        real(*args, **kwargs)
        target.write_bytes(b"saved by someone else meanwhile")

    def no_links(src: object, dst: object) -> None:
        raise PermissionError("hard links aren't supported here")

    monkeypatch.setattr(packaging, "_encode", encode_then_someone_saves)
    if not hard_links:
        monkeypatch.setattr("os.link", no_links)
    with pytest.raises(OutputExistsError, match=r"book\.m4b already exists"):
        write_m4b(
            [chapter(tmp_path, "Only", [(0.3, 0.1)])], INFO, target, workdir=tmp_path / "w",
            overwrite=False, rename=False,
        )  # fmt: skip

    assert target.read_bytes() == b"saved by someone else meanwhile"
    assert [p.name for p in out.iterdir()] == ["book.m4b"]  # no partial file left behind


def test_no_overwrite_no_rename_uses_the_wanted_name_when_it_is_free(tmp_path: Path) -> None:
    output = tmp_path / "out" / "book.m4b"
    output.parent.mkdir()
    book = write_m4b(
        [chapter(tmp_path, "Only", [(0.3, 0.1)])], INFO, output, workdir=tmp_path / "w",
        overwrite=False, rename=False,
    )  # fmt: skip
    assert book.output == output
    assert len(probe(output).audio) == 1


# --- Covers and titles --------------------------------------------------------------------


@pytest.mark.parametrize(("media_type", "codec"), [("image/png", "png"), ("image/jpeg", "mjpeg")])
def test_cover_is_attached_as_cover_art(tmp_path: Path, media_type: str, codec: str) -> None:
    data = tiny_png() if media_type == "image/png" else tiny_jpeg(tmp_path)
    info = replace(INFO, cover=Cover(data, media_type))

    run = package(tmp_path, [chapter(tmp_path, "Only", [(0.3, 0.1)])], info)

    streams = probe(run.output)
    assert len(streams.audio) == 1
    assert len(streams.video) == 1
    assert streams.video[0].startswith(codec)
    assert "(attached pic)" in streams.video[0]
    assert extract_cover(run.output) == data


def test_empty_chapter_titles_become_chapter_n(tmp_path: Path) -> None:
    chapters = [
        chapter(tmp_path, "Opening", [(0.3, 0.1)]),
        chapter(tmp_path, "", [(0.3, 0.1)]),
        chapter(tmp_path, "   ", [(0.3, 0.1)]),
    ]

    run = package(tmp_path, chapters)

    expected = ["Opening", "Chapter 2", "Chapter 3"]
    assert [c.title for c in run.chapters] == expected
    assert [title for title, _, _ in read_metadata(run.output).chapters] == expected


def test_special_characters_in_titles_survive(tmp_path: Path) -> None:
    titles = ["Odds = evens; #1 \\ two", "Line one\nLine two", "Namárië"]
    chapters = [chapter(tmp_path, title, [(0.3, 0.1)]) for title in titles]
    info = replace(INFO, title="Q = A; #1 \\ Namárië")

    run = package(tmp_path, chapters, info)

    metadata = read_metadata(run.output)
    # A tag is one line: a line break in a title is a space there.
    expected = ["Odds = evens; #1 \\ two", "Line one Line two", "Namárië"]
    assert [title for title, _, _ in metadata.chapters] == expected
    assert metadata.tags["title"] == "Q = A; #1 \\ Namárië"


def test_control_characters_are_taken_out_of_the_tags(tmp_path: Path) -> None:
    """A NUL in a title cut its tag short ("Chapter 1. The "), as ffmpeg reads the tags as C
    strings. Control characters, lone surrogates and U+FFFD are taken out of every tag."""
    info = replace(
        INFO,
        title="The \x00Test\x7f Book\ufffd",
        authors=("Ada\x00 Writer", "\x00", "Bo\x9b Coauthor\ud800"),
        narrator="Kokoro\x1b (af_heart)",
    )
    titles = ["Chapter 1. The \x00Door opens", "\x00\x07"]
    chapters = [
        ChapterAudio(title, (write_tone(tmp_path / f"{n}.wav", 0.3),), (0.1,))
        for n, title in enumerate(titles)
    ]

    run = package(tmp_path, chapters, info)

    metadata = read_metadata(run.output)
    assert [title for title, _, _ in metadata.chapters] == [
        "Chapter 1. The Door opens",
        "Chapter 2",
    ]
    assert metadata.tags["title"] == metadata.tags["album"] == "The Test Book"
    assert metadata.tags["artist"] == metadata.tags["album_artist"] == "Ada Writer, Bo Coauthor"
    assert metadata.tags["composer"] == "Kokoro (af_heart)"


def test_a_huge_title_is_capped_in_the_tags(tmp_path: Path) -> None:
    """An unclosed <h1> made a 159 KB chapter title. Its tag ends in "…" at a word, within
    500 characters (1,000 for the book's title). Only the tags are capped: the audio of the
    title, voiced before packaging, is all there."""
    huge = "It was the best of times, it was the worst of times, " * 4000  # 212 KB
    info = replace(INFO, title=huge)

    run = package(
        tmp_path, [ChapterAudio(huge, (write_tone(tmp_path / "a.wav", 0.3),), (0.1,))], info
    )

    metadata = read_metadata(run.output)
    ((title, _, _),) = metadata.chapters
    for tag, limit in ((title, 500), (metadata.tags["title"], 1000)):
        assert len(tag) <= limit
        assert tag.endswith("…")
        assert huge.startswith(tag.removesuffix("…"))
        assert huge[len(tag) - 1] == " "  # cut between two words
    assert run.chapters[0].title == huge


# --- Bad input ----------------------------------------------------------------------------


def _stereo(folder: Path) -> list[ChapterAudio]:
    return [ChapterAudio("One", (write_tone(folder / "stereo.wav", 0.3, channels=2),), (0.1,))]


def _eight_bit(folder: Path) -> list[ChapterAudio]:
    path = folder / "eight-bit.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1)
        wav.setframerate(RATE)
        wav.writeframes(bytes([128]) * 1000)
    return [ChapterAudio("One", (path,), (0.1,))]


def _not_a_wav(folder: Path) -> list[ChapterAudio]:
    path = folder / "notes.wav"
    path.write_text("this is not audio")
    return [ChapterAudio("One", (path,), (0.1,))]


def _missing_file(folder: Path) -> list[ChapterAudio]:
    return [ChapterAudio("One", (folder / "missing.wav",), (0.1,))]


def _wrong_gap_count(folder: Path) -> list[ChapterAudio]:
    two = chapter(folder, "Two", [(0.3, 0.1), (0.3, 0.1)])
    return [chapter(folder, "One", [(0.3, 0.1)]), replace(two, gaps_after=(0.1,))]


def _negative_gap(folder: Path) -> list[ChapterAudio]:
    return [chapter(folder, "One", [(0.3, -0.5)])]


def _empty_chapter(folder: Path) -> list[ChapterAudio]:
    return [chapter(folder, "One", [(0.3, 0.1)]), ChapterAudio("Empty", (), ())]


def _silent_chapter(folder: Path) -> list[ChapterAudio]:
    return [chapter(folder, "One", [(0.0, 0.0)])]


def _no_chapters(folder: Path) -> list[ChapterAudio]:
    return []


@pytest.mark.parametrize(
    ("make_chapters", "message"),
    [
        (_stereo, r"stereo\.wav has 2 channels; segments must be mono"),
        (_eight_bit, r"eight-bit\.wav has 8-bit samples; segments must be 16-bit PCM"),
        (_not_a_wav, r"notes\.wav is not a readable PCM WAV file"),
        (_missing_file, r"audio segment not found: .*missing\.wav"),
        (_wrong_gap_count, r"chapter 2 \('Two'\) has 2 segments but 1 gaps_after values"),
        (_negative_gap, r"chapter 1 \('One'\): the gap after .*One-0\.wav must be .* >= 0"),
        (_empty_chapter, r"chapter 2 \('Empty'\) has no audio segments"),
        (_silent_chapter, r"chapter 1 \('One'\) has no audio"),
        (_no_chapters, r"no chapters"),
    ],
)
def test_bad_input_is_rejected_before_encoding(
    tmp_path: Path, make_chapters: Callable[[Path], list[ChapterAudio]], message: str
) -> None:
    segments = tmp_path / "segments"
    segments.mkdir()

    with pytest.raises(PackagingError, match=message):
        package(tmp_path, make_chapters(segments))

    assert list((tmp_path / "out").iterdir()) == []
    assert not (tmp_path / "work").exists()


def test_unsupported_cover_type_is_rejected(tmp_path: Path) -> None:
    info = replace(INFO, cover=Cover(b"GIF89a", "image/gif"))

    with pytest.raises(PackagingError, match="unsupported cover type 'image/gif'"):
        package(tmp_path, [chapter(tmp_path, "Only", [(0.3, 0.1)])], info)


# --- Failures part way through ------------------------------------------------------------


def test_ffmpeg_failure_reports_its_output_and_cleans_up(tmp_path: Path) -> None:
    old = tmp_path / "out" / "book.m4b"
    old.parent.mkdir()
    old.write_bytes(b"an older audiobook")
    chapters = three_chapters(tmp_path / "segments")

    with pytest.raises(PackagingError, match="ffmpeg failed") as error:
        package(tmp_path, chapters, bitrate="nonsense")

    assert "nonsense" in str(error.value)  # the tail of ffmpeg's output is included
    assert old.read_bytes() == b"an older audiobook"
    assert list(old.parent.iterdir()) == [old]
    assert list((tmp_path / "work").iterdir()) == []


def test_truncated_segment_stops_the_encode_and_cleans_up(tmp_path: Path) -> None:
    chapters = three_chapters(tmp_path / "segments")
    cut = chapters[1].segments[0]
    with cut.open("r+b") as wav_file:
        wav_file.truncate(cut.stat().st_size - 4000)

    with pytest.raises(PackagingError, match=r"The-Road-0\.wav ended 2000 frames early"):
        package(tmp_path, chapters)

    assert list((tmp_path / "out").iterdir()) == []
    assert list((tmp_path / "work").iterdir()) == []


def test_missing_ffmpeg_is_reported(tmp_path: Path) -> None:
    chapters = [chapter(tmp_path, "Only", [(0.3, 0.1)])]

    with pytest.raises(PackagingError, match="couldn't run ffmpeg"):
        package(tmp_path, chapters, ffmpeg=str(tmp_path / "no-such-ffmpeg"))

    assert list((tmp_path / "work").iterdir()) == []


def test_an_ffmpeg_failure_carries_its_exit_code_and_last_lines(tmp_path: Path) -> None:
    """The window says what went wrong from these, without reading the message, which the
    command line still prints as it was."""
    with pytest.raises(PackagingError) as error:
        package(tmp_path, three_chapters(tmp_path / "segments"), bitrate="nonsense")

    failure = error.value
    assert failure.exit_code is not None and failure.exit_code != 0
    assert failure.log_tail is not None and "nonsense" in failure.log_tail
    assert str(failure) == (
        f"ffmpeg failed (exit code {failure.exit_code}). Its last lines of output:\n"
        f"{failure.log_tail}"
    )
    # Other packaging errors have neither.
    with pytest.raises(PackagingError) as other:
        package(tmp_path, [chapter(tmp_path, "Only", [(0.3, 0.1)])], ffmpeg="/no/such/ffmpeg")
    assert (other.value.exit_code, other.value.log_tail) == (None, None)


def test_a_full_disk_shows_in_ffmpegs_last_lines(tmp_path: Path) -> None:
    """What ffmpeg prints when the book's folder fills up reaches ``log_tail`` (a stand-in for
    ffmpeg, so no disk has to fill up)."""
    script = (
        "import sys; sys.stdin.buffer.read(); "
        "sys.stderr.write('[out#0/ipod @ 0x55] Error closing file: No space left on device\\n'); "
        "sys.exit(228)"
    )
    with pytest.raises(PackagingError) as error:
        packaging._encode([sys.executable, "-c", script], [], log_path=tmp_path / "log")

    assert error.value.exit_code == 228
    assert error.value.log_tail == (
        "[out#0/ipod @ 0x55] Error closing file: No space left on device"
    )


@pytest.mark.parametrize("name", ["Dune: Messiah.m4b", "Re:Zero.m4b", "-dash first.m4b"])
def test_tricky_relative_output_names_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # ffmpeg reads "Dune:" as a protocol and "-dash" as an option unless paths are marked.
    chapters = [chapter(tmp_path, "One", [(0.3, 0.1)])]
    monkeypatch.chdir(tmp_path)

    write_m4b(chapters, INFO, Path(name), workdir=Path("work"))

    assert (tmp_path / name).is_file()
    assert read_metadata(tmp_path / name).chapters[0][0] == "One"


def test_cover_is_usable_accepts_real_images_and_rejects_damaged_ones(tmp_path: Path) -> None:
    assert cover_is_usable(Cover(tiny_png(), "image/png"))
    assert cover_is_usable(Cover(tiny_jpeg(tmp_path), "image/jpeg"))
    assert not cover_is_usable(Cover(tiny_png()[:30], "image/png"))  # cut off mid-file
    assert not cover_is_usable(Cover(b"\xff\xd8\xff" + b"\x00" * 40, "image/jpeg"))


@pytest.mark.parametrize("size", [(600, 900), (2, 2)])
def test_a_normal_cover_is_usable(tmp_path: Path, size: tuple[int, int]) -> None:
    width, height = size
    png = black_png(width, height)
    jpeg = tiny_jpeg(tmp_path, f"{width}x{height}")

    for data, media_type in ((png, "image/png"), (jpeg, "image/jpeg")):
        assert packaging._image_size(data) == size
        assert packaging.cover_problem(Cover(data, media_type)) is None


def test_a_huge_cover_is_refused_from_its_header_without_decoding_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 140 KB PNG of 12000 x 12000 pixels decodes to 144 MB (1.1 GB at 16-bit RGBA), and
    every player would decode it again. Its size is read from the header, and ffmpeg never
    runs."""
    jpeg = bytearray(tiny_jpeg(tmp_path, "600x900"))
    frame = jpeg.index(b"\xff\xc0")  # the baseline frame header: length, precision, size
    assert jpeg[frame + 5 : frame + 9] == struct.pack(">HH", 900, 600)
    jpeg[frame + 5 : frame + 9] = struct.pack(">HH", 12000, 12000)

    def ffmpeg_runs(*args: object, **kwargs: object) -> None:
        raise AssertionError("ffmpeg ran")

    monkeypatch.setattr(subprocess, "run", ffmpeg_runs)
    for data, media_type in ((black_png(12000, 12000), "image/png"), (bytes(jpeg), "image/jpeg")):
        cover = Cover(data, media_type)
        assert packaging.cover_problem(cover) == "too large (12000 by 12000 pixels)"
        assert not cover_is_usable(cover)


def test_ffmpeg_refuses_a_huge_cover_the_header_check_missed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(packaging, "_image_size", lambda data: None)
    assert packaging.cover_problem(Cover(black_png(12000, 12000), "image/png")) == "too large"


@pytest.mark.parametrize(
    ("width", "height", "too_large"),
    [
        (4096, 4096, False),  # 16.8 megapixels
        (3000, 4500, False),  # a big real cover
        (4097, 4096, True),
        (8192, 100, False),
        (8193, 100, True),  # no side over 8192
        (12000, 12000, True),
    ],
)
def test_the_cover_size_limit(width: int, height: int, too_large: bool) -> None:
    assert packaging._too_large(width, height) is too_large


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"GIF89a",
        b"\x89PNG\r\n\x1a\n",  # cut off before its header
        b"\xff\xd8\xff\xda" + b"\x00" * 20,  # image data before any frame header
        b"\xff\xd8\xff\xe0\x00\x10" + b"\x00" * 14,  # cut off before its frame header
        b"\xff\xd8\x00" * 10,  # not a marker where one should be
    ],
    ids=["empty", "gif", "png-cut-short", "jpeg-data-first", "jpeg-cut-short", "jpeg-no-marker"],
)
def test_an_unreadable_header_has_no_size(data: bytes) -> None:
    """ffmpeg then decides, with the pixel limit."""
    assert packaging._image_size(data) is None


# --- Tag text -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Chapter 1. The \x00Door opens", "Chapter 1. The Door opens"),
        ("  Line one\r\nline\ttwo\x85three  ", "Line one line two three"),
        ("Bad\ufffd \x1bbytes\x9b and \ud800DEL\x7f", "Bad bytes and DEL"),
        ("\x00 \x01", ""),
        ("Namárië 中文", "Namárië 中文"),
    ],
)
def test_tag_text_takes_out_control_characters(value: str, expected: str) -> None:
    assert packaging._tag_text(value, 100) == expected


@pytest.mark.parametrize(
    ("value", "limit", "expected"),
    [
        ("aaaa bbbb cccc", 14, "aaaa bbbb cccc"),  # fits
        ("aaaa bbbb cccc", 12, "aaaa bbbb…"),  # cut at the last space
        ("aaaa bbbb cccc", 10, "aaaa bbbb…"),  # the cut falls on a space
        ("x" * 20, 10, "x" * 9 + "…"),  # no space: cut at the limit
        ("ab " + "x" * 20, 10, "ab xxxxxx…"),  # the only space is too early
        ("一二三四五六七八九十", 5, "一二三四…"),
    ],
)
def test_tag_text_is_capped_at_a_word(value: str, limit: int, expected: str) -> None:
    assert packaging._tag_text(value, limit) == expected
    assert len(packaging._tag_text(value, limit)) <= limit


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("en", "eng"),
        (" en", "eng"),
        ("en-GB", "eng"),
        ("EN_us", "eng"),
        ("fr", "fre"),
        ("de", "ger"),
        ("zh-Hans", "chi"),
        ("ja", "jpn"),
        ("ko", "kor"),
        ("hi", "hin"),
        ("es", "spa"),
        ("it", "ita"),
        ("pt-BR", "por"),
        ("eng", "eng"),  # already ISO 639-2
        ("fra", "fra"),
        ("xx", ""),  # not one we know: no tag
        ("english", "eng"),  # an English name, read as text prep and routing read it
        ("French", "fre"),
        ("", ""),
        (None, ""),
    ],
)
def test_language_tag_is_iso_639_2(language: str | None, expected: str) -> None:
    assert packaging._language_tag(language) == expected


# --- Mixed sample rates: the premium voice, then Kokoro ------------------------------------------

PREMIUM_RATE = 44_100


def _premium_then_kokoro(folder: Path) -> list[ChapterAudio]:
    """What a book looks like after the graphics card failed partway under the premium voice:
    chapter 1 and the start of chapter 2 at 44.1 kHz (Ming), the rest at 24 kHz (Kokoro)."""
    ming = [write_tone(folder / f"ming-{i}.wav", 0.5, rate=PREMIUM_RATE) for i in range(3)]
    kokoro = [write_tone(folder / f"kokoro-{i}.wav", 0.4, rate=RATE) for i in range(2)]
    return [
        ChapterAudio("One", (ming[0], ming[1]), (0.2, 0.3)),
        ChapterAudio("Two", (ming[2], kokoro[0]), (0.25, 0.1)),
        ChapterAudio("Three", (kokoro[1],), (0.5,)),
    ]


def test_mixed_sample_rates_are_resampled_to_the_highest(tmp_path: Path) -> None:
    run = package(tmp_path, _premium_then_kokoro(tmp_path / "in"))

    streams = probe(run.output)
    assert "44100 Hz, mono" in streams.audio[0]
    # 1.5 + 1.25 + 0.9 s: every segment and gap at its own length, whatever its rate.
    assert [c.title for c in run.chapters] == ["One", "Two", "Three"]
    marks = [mark for c in run.chapters for mark in (c.start_seconds, c.end_seconds)]
    assert marks == pytest.approx([0.0, 1.5, 1.5, 2.75, 2.75, 3.65])
    assert len(decode(run.output)) == pytest.approx(3.65 * PREMIUM_RATE, abs=PREMIUM_RATE // 100)
    # Each Kokoro segment was resampled once, into the work folder; Ming's were used as is.
    assert len(list((run.workdir / "resampled-44100").glob("*.wav"))) == 2


def test_a_resampled_kokoro_segment_starts_where_its_marker_says(tmp_path: Path) -> None:
    run = package(tmp_path, _premium_then_kokoro(tmp_path / "in"))
    samples = decode(run.output)
    three = run.chapters[2]
    marker = round(three.start_seconds * PREMIUM_RATE)
    onset = next(
        i for i in range(marker - PREMIUM_RATE // 10, len(samples)) if abs(samples[i]) > 4000
    )
    assert abs(onset - marker) / PREMIUM_RATE < 0.005


def test_mixed_sample_rates_work_for_mp3s_too(tmp_path: Path) -> None:
    folder = tmp_path / "out" / "Book"
    (tmp_path / "out").mkdir()
    packaged = write_mp3s(
        _premium_then_kokoro(tmp_path / "in"), INFO, folder, workdir=tmp_path / "work"
    )
    files = sorted(packaged.output.glob("*.mp3"))
    assert len(files) == 3
    for file in files:
        assert "44100 Hz, mono" in probe(file).audio[0]
    assert probe(files[2]).duration == pytest.approx(0.9, abs=0.06)


def test_a_segment_voiced_again_is_resampled_again(tmp_path: Path) -> None:
    chapters = _premium_then_kokoro(tmp_path / "in")
    package(tmp_path, chapters)
    write_tone(tmp_path / "in" / "kokoro-1.wav", 0.8, rate=RATE)  # the same piece, voiced again
    (tmp_path / "out" / "book.m4b").unlink()
    run = package(tmp_path, chapters)
    assert run.chapters[2].end_seconds == pytest.approx(3.65 + 0.4)
