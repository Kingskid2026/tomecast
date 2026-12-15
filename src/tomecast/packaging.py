"""Package voiced chapters into one M4B audiobook with chapter markers, tags and a cover, or
into a folder of MP3 files, one per chapter (:func:`write_mp3s`, at the end of the M4B notes).

This is the packager from docs/architecture.md ("7. Packager"). Its input is the WAV files the
voice engine made, in reading order, plus how much silence goes after each one. Its output is
a single ``.m4b`` file: AAC, mono, with a chapter marker per chapter.

How it works:

1. Every segment's WAV header is checked first (mono, 16-bit PCM, one shared sample rate), so
   a bad file fails in seconds rather than after a long encode.
2. Chapter start and end times are computed from those exact frame counts and written to an
   FFmetadata file, together with the book's tags.
3. One ffmpeg process encodes the whole book. Its audio input is raw PCM on stdin: each
   segment's frames are copied across in small blocks, followed by its silence, so memory
   use stays flat however long the book is, and no intermediate audio is written to disk.
4. ffmpeg writes to a hidden temporary file next to the output, which is renamed into place
   only when everything succeeded, so a failed run never leaves a broken audiobook behind.

Why one encode for the whole book instead of one per chapter: every AAC encode starts with
1024 samples of encoder delay ("priming") and pads its last frame. Separately encoded
chapters joined with ``-c copy`` keep that delay and padding at every join, so the audio
drifts later than the chapter markers by roughly 40-85 ms per chapter at 24 kHz. A single
encode is gapless, and the MP4 edit list trims its one priming delay at the start.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import uuid
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import imageio_ffmpeg  # type: ignore[import-untyped]

from tomecast.book import Cover
from tomecast.language import normalize_language

_SAMPLE_WIDTH = 2  # bytes per sample: 16-bit PCM
_BLOCK_FRAMES = 32_768  # frames copied per step: 64 KiB of mono 16-bit audio
_STDERR_TAIL_LINES = 20
# MP3 speech: 64 kbps constant bit rate, mono, at the voice's own sample rate (24 kHz).
# CBR rather than VBR because it is predictable (about 28.8 MB per hour, the same as the
# M4B), every player and car stereo seeks and shows the time correctly with it, and speech
# gains little from VBR. MPEG-2 Layer III at 24 kHz supports 64 kbps mono.
_MP3_BITRATE = "64k"
_MP3_TITLE_BYTES = 100  # the chapter-title part of an MP3 file name, in UTF-8 bytes
_COVER_SUFFIXES = {"image/jpeg": ".jpg", "image/png": ".png"}
# The biggest cover that's embedded: 16.8 megapixels (4096 x 4096) and 8192 px on a side.
# Every player decodes the cover, and a picture's file can be tiny and still decode to
# gigabytes (a 1.1 MB PNG of 12000 x 12000 pixels). Real covers are 1400 x 2100 to about
# 3000 x 4500, well inside it.
_COVER_MAX_PIXELS = 4096 * 4096
_COVER_MAX_SIDE = 8192
# JPEG's start-of-frame markers (SOF0 to SOF15, but not DHT, JPG and DAC), whose segment
# holds the picture's size.
_JPEG_FRAME_MARKERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
# Characters the FFmetadata format needs escaped with a backslash.
_FFMETADATA_SPECIAL = re.compile(r"[=;#\\\n]")
# What a tag never holds: C0 and C1 control characters, DEL, lone surrogates (they can't be
# written as UTF-8) and U+FFFD (a character the reader couldn't decode).
_TAG_JUNK = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\ufffd]")
# The most characters a tag holds. Only the tags are capped: the spoken audio has the whole
# title. A heading that swallowed its chapter (an unclosed <h1>) can be 150 KB long.
_TAG_CHARS = 1_000  # title, album, artist, album artist, composer
_CHAPTER_TAG_CHARS = 500  # a chapter's title
# ISO 639-1 to ISO 639-2 for the language tag, which ID3v2.3 (TLAN) defines as ISO 639-2: the
# languages Kokoro and Ming voice. These are the B ("bibliographic") codes, the ones ISO 639-2
# lists first; the T codes differ only for French (fra), German (deu) and Chinese (zho).
_ISO_639_2 = {
    "en": "eng", "fr": "fre", "es": "spa", "it": "ita", "pt": "por",
    "hi": "hin", "ja": "jpn", "zh": "chi", "de": "ger", "ko": "kor",
}  # fmt: skip


class PackagingError(RuntimeError):
    """Raised when the audiobook can't be built: bad input audio, a bad cover, or ffmpeg failed.

    When ffmpeg itself failed, ``exit_code`` is its exit code and ``log_tail`` its last lines
    of output (both also in the message), so the window can say what went wrong in a sentence
    without reading the message. Otherwise both are ``None``.
    """

    def __init__(
        self, message: str, *, exit_code: int | None = None, log_tail: str | None = None
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.log_tail = log_tail


class OutputExistsError(PackagingError):
    """Raised with ``overwrite=False, rename=False`` when the output's name is taken (by
    something that appeared while the audiobook was made, say). Nothing was written."""


@dataclass(frozen=True, slots=True)
class ChapterAudio:
    """One chapter's audio: WAV segments in reading order, each followed by some silence.

    Every segment must be a mono, 16-bit PCM WAV file. A book's segments normally share one
    sample rate; when they don't (the premium voice at 44.1 kHz gave way to Kokoro at 24 kHz
    partway, because the graphics card failed), the others are resampled to the highest one
    first (:func:`resample_wav`). ``gaps_after[i]`` is the silence, in seconds, inserted after
    ``segments[i]``.
    """

    title: str
    segments: tuple[Path, ...]
    gaps_after: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class AudiobookInfo:
    """The book-level details written into the audiobook's tags."""

    title: str
    authors: tuple[str, ...]
    narrator: str  # e.g. "Kokoro (af_heart)"
    language: str | None
    cover: Cover | None


@dataclass(frozen=True, slots=True)
class PackagedChapter:
    """Where a chapter ended up in the finished audiobook."""

    title: str
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True, slots=True)
class PackagedBook:
    """The finished audiobook: where it was written, and where its chapters are."""

    output: Path
    chapters: list[PackagedChapter]


@dataclass(frozen=True, slots=True)
class _Segment:
    path: Path
    frames: int
    gap_frames: int


@dataclass(frozen=True, slots=True)
class _PlannedChapter:
    """A validated chapter, placed on the book's timeline in PCM frames."""

    title: str
    segments: tuple[_Segment, ...]
    start_frame: int
    end_frame: int


def write_m4b(
    chapters: Sequence[ChapterAudio],
    info: AudiobookInfo,
    output: Path,
    *,
    workdir: Path,
    bitrate: str = "64k",
    ffmpeg: str | None = None,
    overwrite: bool = True,
    rename: bool = True,
    tempo: float = 1.0,
) -> PackagedBook:
    """Encode ``chapters`` into an M4B audiobook at ``output`` and return where it ended up
    and its chapter list.

    The audio is encoded once, as mono AAC at ``bitrate``, with one chapter marker per
    chapter, iTunes-style tags from ``info`` (title, album, artist, album artist, composer
    as the narrator, and genre "Audiobook") and the cover, if there is one, as attached
    cover art. Chapter times come from exact PCM frame counts. A chapter with an empty
    title is called "Chapter N", counting from 1.

    Small temporary files (the FFmetadata file, the cover and ffmpeg's log) go in a private
    folder inside ``workdir``, which is removed afterwards. The audiobook is written to a
    temporary file next to ``output`` and renamed over it only on success, so if this raises,
    ``output`` is untouched.

    With ``overwrite=False`` an existing file is never replaced, even if it appears while
    the audiobook is being encoded: the finished file is published with a hard link, which
    fails if the name is taken, and the next free name ("Title (2).m4b", "Title (3).m4b"...)
    is used instead. The returned ``output`` is the name actually used. With ``rename=False``
    as well, a taken name raises :class:`OutputExistsError` instead, and nothing is written.

    ``tempo`` speeds the finished audio up (or slows it down) without changing its pitch,
    using ffmpeg's ``atempo`` filter in the same single encode. It must be from 0.5 to 2.0.
    Every chapter's start and end time, and so the returned chapters, are divided by it.

    ``ffmpeg`` is the ffmpeg executable to use. It defaults to the one bundled with
    imageio-ffmpeg.

    Raises:
        PackagingError: if a segment is missing or isn't mono 16-bit PCM WAV, the sample
            rates differ, a chapter has no segments or mismatched ``gaps_after``, the cover
            isn't JPEG or PNG, or ffmpeg fails (the message ends with ffmpeg's last lines
            of output).
    """
    if not 0.5 <= tempo <= 2.0:  # the range atempo handles in one step
        raise PackagingError(f"tempo must be between 0.5 and 2.0, not {tempo!r}")
    chapters = _one_rate(chapters, workdir, ffmpeg)
    sample_rate, planned = _plan(chapters)
    cover_suffix = _cover_suffix(info.cover)
    if not output.parent.is_dir():
        raise PackagingError(f"output folder does not exist: {output.parent}")
    executable = ffmpeg or _bundled_ffmpeg()

    workdir.mkdir(parents=True, exist_ok=True)
    # Hidden, so media libraries don't pick it up half-written, and ending in .m4b, so
    # ffmpeg's iPod muxer doesn't warn about the extension.
    partial = output.with_name(f".{output.stem}.{uuid.uuid4().hex[:8]}.partial.m4b")
    try:
        with tempfile.TemporaryDirectory(prefix="tomecast-m4b-", dir=workdir) as scratch:
            scratch_dir = Path(scratch)
            metadata = scratch_dir / "chapters.ffmetadata"
            metadata.write_text(_ffmetadata(info, planned, sample_rate, tempo), encoding="utf-8")
            cover: Path | None = None
            if info.cover is not None:
                cover = scratch_dir / f"cover{cover_suffix}"
                cover.write_bytes(info.cover.data)

            command = _ffmpeg_command(
                executable,
                sample_rate=sample_rate,
                metadata=metadata,
                cover=cover,
                bitrate=bitrate,
                tempo=tempo,
                output=partial,
            )
            _encode(command, planned, log_path=scratch_dir / "ffmpeg.log")
        if overwrite:
            partial.replace(output)
        else:
            output = _publish_without_overwriting(partial, output, rename=rename)
    finally:
        partial.unlink(missing_ok=True)  # only still there if something failed

    return PackagedBook(
        output,
        [
            PackagedChapter(
                c.title, c.start_frame / sample_rate / tempo, c.end_frame / sample_rate / tempo
            )
            for c in planned
        ],
    )


def write_mp3s(
    chapters: Sequence[ChapterAudio],
    info: AudiobookInfo,
    folder: Path,
    *,
    workdir: Path,
    tempo: float = 1.0,
    overwrite: bool = True,
    rename: bool = True,
    ffmpeg: str | None = None,
) -> PackagedBook:
    """Encode ``chapters`` as one MP3 file each, in a folder at ``folder``.

    Files are named ``NN - Chapter title.mp3`` (NN zero-padded to the number of chapters,
    and the title made safe for a file name), so any player sorts them in reading order.
    Each is mono MP3 at 64 kbps (about 28.8 MB per hour) at the voice's sample rate, with
    ID3v2.3 tags: title (the chapter), album (the book), artist and album artist (the
    authors), track ``n/total``, composer (the narrator), genre "Audiobook", and the cover,
    if there is one, as the front cover picture.

    The audio of each chapter is exactly what the M4B has for it (same segments, gaps,
    titles and ``tempo``). The returned chapters carry cumulative start and end times, so
    ``end - start`` is each file's length, and ``output`` is the folder.

    The files are first written to a hidden temporary folder next to ``folder``, so a
    failed run leaves nothing behind. With ``overwrite=False`` an existing ``folder`` is
    never touched: the finished folder is moved into place under the first free name
    ("Title (2)", "Title (3)"...), claimed atomically, and the returned ``output`` is the
    name used; with ``rename=False`` as well, a taken name raises :class:`OutputExistsError`
    instead, and nothing is written. With ``overwrite=True`` an existing folder keeps any
    files that aren't numbered MP3s, and its old numbered MP3s are replaced.

    Raises:
        PackagingError: for the same reasons as :func:`write_m4b`, or if ``folder`` exists
            and isn't a folder.
    """
    if not 0.5 <= tempo <= 2.0:
        raise PackagingError(f"tempo must be between 0.5 and 2.0, not {tempo!r}")
    chapters = _one_rate(chapters, workdir, ffmpeg)
    sample_rate, planned = _plan(chapters)
    cover_suffix = _cover_suffix(info.cover)
    if not folder.parent.is_dir():
        raise PackagingError(f"output folder does not exist: {folder.parent}")
    if overwrite and (folder.exists() or folder.is_symlink()) and not folder.is_dir():
        raise PackagingError(f"{folder} exists and isn't a folder")
    executable = ffmpeg or _bundled_ffmpeg()

    workdir.mkdir(parents=True, exist_ok=True)
    partial = folder.with_name(f".{folder.name}.{uuid.uuid4().hex[:8]}.partial")
    names = [mp3_file_name(n, len(planned), c.title) for n, c in enumerate(planned, start=1)]
    try:
        partial.mkdir()
        with tempfile.TemporaryDirectory(prefix="tomecast-mp3-", dir=workdir) as scratch:
            scratch_dir = Path(scratch)
            cover: Path | None = None
            if info.cover is not None:
                cover = scratch_dir / f"cover{cover_suffix}"
                cover.write_bytes(info.cover.data)
            for number, (chapter, name) in enumerate(zip(planned, names, strict=True), start=1):
                tags = scratch_dir / f"tags-{number}.ffmetadata"
                lines = _ffmetadata_tags(_id3_tags(info, chapter.title, number, len(planned)))
                tags.write_text("\n".join(lines) + "\n", encoding="utf-8")
                command = _mp3_command(
                    executable,
                    sample_rate=sample_rate,
                    metadata=tags,
                    cover=cover,
                    tempo=tempo,
                    output=partial / name,
                )
                _encode(command, [chapter], log_path=scratch_dir / f"ffmpeg-{number}.log")
        if overwrite:
            _replace_folder(partial, folder)
        else:
            folder = _publish_folder_without_overwriting(partial, folder, rename=rename)
    finally:
        shutil.rmtree(partial, ignore_errors=True)  # only still there if something failed

    return PackagedBook(
        folder,
        [
            PackagedChapter(
                c.title, c.start_frame / sample_rate / tempo, c.end_frame / sample_rate / tempo
            )
            for c in planned
        ],
    )


# Characters FAT32, exFAT and NTFS refuse (USB sticks for car stereos are usually FAT32 or
# exFAT): a colon reads naturally as " -", the rest are dropped or become a dash.
_NOT_PORTABLE = str.maketrans(
    {":": " -", '"': "'", "\\": "-", "|": "-", "*": "", "?": "", "<": "", ">": ""}
)
# Names Windows (and so most USB-stick tooling) reserves, with or without an extension.
_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"{p}{n}" for p in ("COM", "LPT") for n in range(1, 10)}


def portable_name(text: str, max_bytes: int = 200) -> str:
    """``text`` as a file or folder name that works on every common file system (ext4, FAT32,
    exFAT, NTFS): no slashes, ``\\ : * ? " < > |``, control characters, leading dots or
    trailing dots and spaces, not a reserved device name, and at most ``max_bytes`` bytes.
    Returns "" if nothing usable is left."""
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text).replace("/", "-").translate(_NOT_PORTABLE)
    text = " ".join(text.split()).lstrip(".").strip()
    encoded = text.encode()
    if len(encoded) > max_bytes:
        text = encoded[:max_bytes].decode(errors="ignore")
    text = text.rstrip(" .")
    if text.split(".", 1)[0].upper() in _RESERVED:
        text += "_"
    return text


def mp3_file_name(number: int, count: int, title: str) -> str:
    """``NN - Title.mp3``: NN has at least two digits (more for 100+ chapters), so every player
    sorts the files in order, and the title is made portable (see :func:`portable_name`)."""
    text = portable_name(title, _MP3_TITLE_BYTES)
    width = max(2, len(str(count)))
    return f"{number:0{width}d} - {text}.mp3" if text else f"{number:0{width}d}.mp3"


def _id3_tags(info: AudiobookInfo, title: str, number: int, count: int) -> dict[str, str]:
    """One MP3 file's tags, cleaned and capped (see :func:`_tag_text`); empty ones left out."""
    authors = _authors(info)
    tags = {
        "title": _tag_text(title, _CHAPTER_TAG_CHARS) or f"Chapter {number}",
        "album": _tag_text(info.title, _TAG_CHARS),
        "artist": authors,
        "album_artist": authors,
        "composer": _tag_text(info.narrator, _TAG_CHARS),
        "genre": "Audiobook",
        "track": f"{number}/{count}",
        "language": _language_tag(info.language),
    }
    return {key: value for key, value in tags.items() if value}


def _authors(info: AudiobookInfo) -> str:
    """The authors as one tag, "Ada Writer, Bo Coauthor", cleaned and capped."""
    names = (_tag_text(author, _TAG_CHARS) for author in info.authors)
    return _tag_text(", ".join(name for name in names if name), _TAG_CHARS)


def _tag_text(value: str, limit: int) -> str:
    """``value`` as a tag: control characters (C0, C1 and DEL), lone surrogates and U+FFFD
    taken out, whitespace (newlines and tabs too) made single spaces, and at most ``limit``
    characters. A longer one is cut at the last space before the limit (or at the limit,
    if that space is in the first half) and ends in "…"."""
    text = _TAG_JUNK.sub(lambda match: " " if match.group().isspace() else "", value)
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]  # room for the "…"
    space = cut.rfind(" ")
    if not text[limit - 1].isspace() and space > limit // 2:
        cut = cut[:space]
    return cut.rstrip() + "…"


def _language_tag(language: str | None) -> str:
    """The book's language as an ISO 639-2 code ("en", " en", "en-GB" and "English" are
    "eng"), or "" for none or one not in the table. A three-letter code already is ISO 639-2,
    so it's kept. Anything else is read by :func:`tomecast.language.normalize_language`, the
    one reader of language tags that text prep and routing use too."""
    primary = (language or "").strip().lower().replace("_", "-").split("-")[0]
    if len(primary) == 3 and primary.isascii() and primary.isalpha():
        return primary
    code = normalize_language(language)
    return "" if code is None else _ISO_639_2.get(code, "")


def _mp3_command(
    executable: str,
    *,
    sample_rate: int,
    metadata: Path,
    cover: Path | None,
    output: Path,
    tempo: float = 1.0,
) -> list[str]:
    """The ffmpeg command that encodes one chapter's PCM from stdin into an MP3 file, with the
    tags in the FFmetadata file ``metadata``.

    The tags never go on the command line: an argument can't hold a NUL, and the command
    line has a size limit.
    """
    command = [
        executable,
        "-hide_banner",
        "-nostats",
        "-loglevel", "warning",
        "-y",
        "-f", "s16le", "-ar", str(sample_rate), "-ch_layout", "mono", "-i", "pipe:0",
    ]  # fmt: skip
    if cover is not None:
        command += ["-i", _ffmpeg_path(cover)]  # input 1: the cover image
    command += ["-f", "ffmetadata", "-i", _ffmpeg_path(metadata)]  # the next input: the tags
    command += ["-map", "0:a", "-map_metadata", "2" if cover is not None else "1"]
    if cover is not None:
        command += [
            "-map", "1:v", "-c:v", "copy", "-disposition:v", "attached_pic",
            "-metadata:s:v", "title=Cover", "-metadata:s:v", "comment=Cover (front)",
        ]  # fmt: skip
    if tempo != 1.0:
        assert 0.5 <= tempo <= 2.0
        command += ["-af", f"atempo={tempo:.6f}"]
    command += [
        "-c:a", "libmp3lame", "-b:a", _MP3_BITRATE, "-ac", "1", "-ar", str(sample_rate),
        "-id3v2_version", "3",  # ID3v2.3: the version every player and car stereo reads
        "-f", "mp3",
        _ffmpeg_path(output),
    ]  # fmt: skip
    return command


def _replace_folder(partial: Path, target: Path) -> None:
    """Move the finished files in ``partial`` into ``target``, replacing its numbered MP3s
    (and nothing else), then remove ``partial``."""
    target.mkdir(exist_ok=True)
    for old in target.iterdir():
        if re.fullmatch(r"\d+(?: - .*)?\.mp3", old.name) and old.is_file():
            old.unlink()
    for new in sorted(partial.iterdir()):
        new.replace(target / new.name)
    shutil.rmtree(partial, ignore_errors=True)


def _publish_folder_without_overwriting(partial: Path, target: Path, *, rename: bool) -> Path:
    """Give the folder ``partial`` its final name: ``target``, or the first free
    "<name> (N)". The name is claimed with ``mkdir``, which fails if it exists (a symlink
    too), and the folder is then renamed over that empty claim; if somebody put something
    in the claimed folder meanwhile, the rename fails and the next name is tried. With
    ``rename=False``, raise :class:`OutputExistsError` instead of trying another name."""
    number = 1
    candidate = target
    while True:
        try:
            candidate.mkdir()
        except FileExistsError:
            if not rename:
                raise OutputExistsError(f"{target} already exists") from None
            number += 1
            candidate = target.with_name(f"{target.name} ({number})")
            continue
        try:
            partial.rename(candidate)
        except OSError as error:
            if error.errno not in {errno.ENOTEMPTY, errno.EEXIST}:
                with contextlib.suppress(OSError):
                    candidate.rmdir()
                raise
            if not rename:  # somebody filled the claimed folder: it's theirs now
                raise OutputExistsError(f"{target} already exists") from None
            number += 1
            candidate = target.with_name(f"{target.name} ({number})")
            continue
        return candidate


def _publish_without_overwriting(partial: Path, target: Path, *, rename: bool) -> Path:
    """Give ``partial`` its final name: ``target``, or the first free "<stem> (N)<suffix>"
    (with ``rename=False``, raise :class:`OutputExistsError` instead of trying another name).

    ``os.link`` fails if the name exists (it does not follow symlinks either), so claiming a
    name is atomic and a file that appears at any moment is never replaced. On a file system
    without hard links, the name is claimed with an exclusive create and the audiobook is
    then renamed over that empty placeholder.
    """
    number = 1
    candidate = target
    while True:
        try:
            os.link(partial, candidate)
        except FileExistsError:
            if not rename:
                raise OutputExistsError(f"{target} already exists") from None
            number += 1
            candidate = target.with_name(f"{target.stem} ({number}){target.suffix}")
            continue
        except OSError:  # no hard links here (FAT, some network shares)
            try:
                os.close(os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
            except FileExistsError:
                if not rename:
                    raise OutputExistsError(f"{target} already exists") from None
                number += 1
                candidate = target.with_name(f"{target.stem} ({number}){target.suffix}")
                continue
            partial.replace(candidate)
        else:
            partial.unlink(missing_ok=True)
        return candidate


def _one_rate(
    chapters: Sequence[ChapterAudio], workdir: Path, ffmpeg: str | None
) -> Sequence[ChapterAudio]:
    """``chapters`` with every segment at one sample rate, the highest any segment has.

    A book is voiced at one rate, except when the premium voice (44.1 kHz) gave way to Kokoro
    (24 kHz) partway because the graphics card failed. Then each segment at another rate is
    resampled with ffmpeg into ``workdir/resampled-<rate>/``, once: the copy is named after
    the segment's path, size and modification time, so packaging again (a retry, or MP3s
    after an M4B) reuses it, and a segment voiced again gets a new one. Upsampling Kokoro's
    24 kHz loses nothing it has. Anything unreadable is left for :func:`_plan` to report.
    """
    rates: dict[Path, int] = {}
    for chapter in chapters:
        for path in chapter.segments:
            try:
                rates[path] = _read_wav_header(path)[0]
            except PackagingError:
                return chapters
    if len(set(rates.values())) <= 1:
        return chapters
    target = max(rates.values())
    folder = workdir / f"resampled-{target}"
    folder.mkdir(parents=True, exist_ok=True)
    executable = ffmpeg or _bundled_ffmpeg()

    def at_target(path: Path) -> Path:
        if rates[path] == target:
            return path
        stat = path.stat()
        source = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
        copy = folder / f"{hashlib.sha256(source.encode()).hexdigest()[:16]}.wav"
        if not copy.is_file():
            resample_wav(path, copy, target, executable)
        return copy

    return [
        ChapterAudio(chapter.title, tuple(map(at_target, chapter.segments)), chapter.gaps_after)
        for chapter in chapters
    ]


def _plan(chapters: Sequence[ChapterAudio]) -> tuple[int, list[_PlannedChapter]]:
    """Validate every chapter and segment, and place the chapters on the timeline.

    Returns the book's sample rate and the chapters with their start and end frames.
    """
    if not chapters:
        raise PackagingError("there are no chapters to package")

    sample_rate: int | None = None
    first_segment: Path | None = None
    position = 0
    planned: list[_PlannedChapter] = []
    for number, chapter in enumerate(chapters, start=1):
        label = _describe(number, chapter.title)
        if not chapter.segments:
            raise PackagingError(f"{label} has no audio segments")
        if len(chapter.gaps_after) != len(chapter.segments):
            raise PackagingError(
                f"{label} has {len(chapter.segments)} segments but "
                f"{len(chapter.gaps_after)} gaps_after values; they must match"
            )

        start = position
        segments: list[_Segment] = []
        for path, gap in zip(chapter.segments, chapter.gaps_after, strict=True):
            if not (math.isfinite(gap) and gap >= 0):
                raise PackagingError(
                    f"{label}: the gap after {path} must be a number of seconds >= 0, not {gap!r}"
                )
            rate, frames = _read_wav_header(path)
            if sample_rate is None:
                sample_rate, first_segment = rate, path
            elif rate != sample_rate:
                raise PackagingError(
                    f"{path} is {rate} Hz, but {first_segment} is {sample_rate} Hz; "
                    "all segments must share one sample rate"
                )
            gap_frames = round(gap * sample_rate)
            segments.append(_Segment(path, frames, gap_frames))
            position += frames + gap_frames

        if position == start:
            raise PackagingError(f"{label} has no audio: its segments and gaps are all empty")
        title = chapter.title if chapter.title.strip() else f"Chapter {number}"
        planned.append(_PlannedChapter(title, tuple(segments), start, position))

    assert sample_rate is not None  # every chapter has at least one segment
    return sample_rate, planned


def _describe(number: int, title: str) -> str:
    """Name a chapter in an error message, e.g. ``chapter 3 ('The Road')``."""
    return f"chapter {number} ({title!r})" if title.strip() else f"chapter {number}"


def _read_wav_header(path: Path) -> tuple[int, int]:
    """Check that ``path`` is a mono 16-bit PCM WAV file. Return (sample rate, frame count)."""
    with _open_wav(path) as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frames = wav.getnframes()
    if channels != 1:
        raise PackagingError(f"{path} has {channels} channels; segments must be mono")
    if sample_width != _SAMPLE_WIDTH:
        raise PackagingError(
            f"{path} has {8 * sample_width}-bit samples; segments must be 16-bit PCM"
        )
    return sample_rate, frames


def _open_wav(path: Path) -> wave.Wave_read:
    """Open a WAV file for reading, turning every kind of failure into a PackagingError."""
    if not path.is_file():
        raise PackagingError(f"audio segment not found: {path}")
    try:
        return wave.open(str(path), "rb")
    except (wave.Error, EOFError, OSError) as error:
        raise PackagingError(f"{path} is not a readable PCM WAV file ({error})") from error


def _cover_suffix(cover: Cover | None) -> str:
    """The file extension for the cover image, or "" if there is no cover."""
    if cover is None:
        return ""
    suffix = _COVER_SUFFIXES.get(cover.media_type.lower())
    if suffix is None:
        raise PackagingError(
            f"unsupported cover type {cover.media_type!r}; expected image/jpeg or image/png"
        )
    return suffix


def _ffmetadata(
    info: AudiobookInfo, chapters: Sequence[_PlannedChapter], sample_rate: int, tempo: float = 1.0
) -> str:
    """Build the FFmetadata file that carries the tags and chapter markers into ffmpeg. The
    tags and chapter titles are cleaned and capped (see :func:`_tag_text`)."""
    title = _tag_text(info.title, _TAG_CHARS)
    authors = _authors(info)
    tags = {
        "title": title,
        "album": title,
        "artist": authors,
        "album_artist": authors,
        "composer": _tag_text(info.narrator, _TAG_CHARS),
        "genre": "Audiobook",
        # MP4 has no book-wide language tag (only a per-track ISO 639-2 code), so ffmpeg's
        # MP4 muxer drops this one. It's kept for other output formats.
        "language": _language_tag(info.language),
    }
    lines = _ffmetadata_tags(tags)
    for number, chapter in enumerate(chapters, start=1):
        chapter_title = _tag_text(chapter.title, _CHAPTER_TAG_CHARS) or f"Chapter {number}"
        lines += [
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={_frames_to_ms(chapter.start_frame, sample_rate, tempo)}",
            f"END={_frames_to_ms(chapter.end_frame, sample_rate, tempo)}",
            f"title={_escape(chapter_title)}",
        ]
    return "\n".join(lines) + "\n"


def _ffmetadata_tags(tags: dict[str, str]) -> list[str]:
    """The lines that start an FFmetadata file: its header, then the tags that have a value."""
    return [";FFMETADATA1", *(f"{key}={_escape(value)}" for key, value in tags.items() if value)]


def _escape(value: str) -> str:
    """Escape ``=``, ``;``, ``#``, ``\\`` and newlines with a backslash, as FFmetadata requires."""
    return _FFMETADATA_SPECIAL.sub(lambda match: "\\" + match.group(), value)


def _frames_to_ms(frames: int, sample_rate: int, tempo: float = 1.0) -> int:
    """Convert a frame position to whole milliseconds, rounding to the nearest one. With a
    ``tempo`` other than 1.0 the position is where it lands after the time-stretch."""
    if tempo == 1.0:
        return (frames * 1000 + sample_rate // 2) // sample_rate
    return round(frames * 1000 / sample_rate / tempo)


def _bundled_ffmpeg() -> str:
    """Path to the ffmpeg binary that ships with imageio-ffmpeg."""
    try:
        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except RuntimeError as error:
        raise PackagingError(f"no ffmpeg binary available: {error}") from error


def _ffmpeg_command(
    executable: str,
    *,
    sample_rate: int,
    metadata: Path,
    cover: Path | None,
    bitrate: str,
    output: Path,
    tempo: float = 1.0,
) -> list[str]:
    """The ffmpeg command that encodes PCM from stdin into the finished M4B."""
    command = [
        executable,
        "-hide_banner",
        "-nostats",
        "-loglevel", "warning",
        "-y",
        # Input 0: the whole book as raw 16-bit mono PCM, streamed on stdin.
        "-f", "s16le", "-ar", str(sample_rate), "-ch_layout", "mono", "-i", "pipe:0",
        # Input 1: the tags and chapter markers.
        "-f", "ffmetadata", "-i", _ffmpeg_path(metadata),
    ]  # fmt: skip
    if cover is not None:
        command += ["-i", _ffmpeg_path(cover)]  # input 2: the cover image
    command += ["-map", "0:a", "-map_metadata", "1", "-map_chapters", "1"]
    if cover is not None:
        # Copy the image unchanged, stored as cover art rather than as a video track.
        command += ["-map", "2:v", "-c:v", "copy", "-disposition:v", "attached_pic"]
    if tempo != 1.0:
        assert 0.5 <= tempo <= 2.0  # atempo's single-step range
        command += ["-af", f"atempo={tempo:.6f}"]
    command += [
        "-c:a", "aac", "-b:a", bitrate, "-ac", "1",
        "-f", "ipod",  # the MP4 flavour ffmpeg uses for .m4a/.m4b
        "-brand", "M4B ",  # the major brand players use to recognise audiobooks
        "-movflags", "+faststart",  # index at the front, so players can start right away
        _ffmpeg_path(output),
    ]  # fmt: skip
    return command


def _ffmpeg_path(path: Path) -> str:
    """A path ffmpeg can't misread: absolute and marked as a file.

    ffmpeg treats ``name:rest`` as a protocol (so ``Dune: Messiah.m4b`` fails) and names
    starting with ``-`` as options; ``file:`` plus an absolute path avoids both.
    """
    return f"file:{path.absolute()}"


def stretch_wav(source: Path, output: Path, tempo: float, ffmpeg: str | None = None) -> None:
    """Write ``source`` to ``output`` (a WAV file) played ``tempo`` times as fast, with the
    pitch unchanged. ``tempo`` must be from 0.5 to 2.0. Used for voice previews, so they
    sound the way the audiobook will."""
    if not 0.5 <= tempo <= 2.0:
        raise PackagingError(f"tempo must be between 0.5 and 2.0, not {tempo!r}")
    command = [
        ffmpeg or _bundled_ffmpeg(), "-hide_banner", "-nostats", "-loglevel", "error", "-y",
        "-i", _ffmpeg_path(source), "-af", f"atempo={tempo:.6f}",
        "-c:a", "pcm_s16le", "-f", "wav", _ffmpeg_path(output),
    ]  # fmt: skip
    try:
        result = subprocess.run(command, capture_output=True, check=False, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PackagingError(f"couldn't run ffmpeg: {error}") from error
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()[-500:]
        raise PackagingError(f"ffmpeg couldn't speed up the preview: {detail}")


def resample_wav(source: Path, output: Path, rate: int, ffmpeg: str | None = None) -> None:
    """Write ``source`` to ``output`` as a mono 16-bit WAV at ``rate`` Hz (ffmpeg's resampler).
    ``output`` only appears once it's complete."""
    partial = output.with_name(f".{output.name}.partial")
    command = [
        ffmpeg or _bundled_ffmpeg(), "-hide_banner", "-nostats", "-loglevel", "error", "-y",
        "-i", _ffmpeg_path(source), "-map_metadata", "-1", "-ac", "1", "-ar", str(rate),
        "-c:a", "pcm_s16le", "-f", "wav", _ffmpeg_path(partial),
    ]  # fmt: skip
    try:
        result = subprocess.run(command, capture_output=True, check=False, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as error:
        partial.unlink(missing_ok=True)
        raise PackagingError(f"couldn't run ffmpeg: {error}") from error
    if result.returncode != 0:
        partial.unlink(missing_ok=True)
        detail = result.stderr.decode(errors="replace").strip()[-500:]
        raise PackagingError(f"ffmpeg couldn't resample {source.name}: {detail}")
    partial.replace(output)


def cover_is_usable(cover: Cover, ffmpeg: str | None = None) -> bool:
    """True if ffmpeg can decode ``cover`` cleanly, so it's safe to embed.

    Checked before a book is voiced, so a damaged cover can't fail packaging at the very end.
    """
    return cover_problem(cover, ffmpeg) is None


def cover_problem(cover: Cover, ffmpeg: str | None = None) -> str | None:
    """Why ``cover`` can't be embedded, in words that finish "The book's cover image is…":
    "damaged", or "too large (12000 by 12000 pixels)". ``None`` if it's fine.

    A cover over 16.8 megapixels or 8192 px on a side is too large. Its size is read from the
    PNG or JPEG header first, so a huge one is refused without decoding it, and ffmpeg then
    decodes the rest with that pixel limit, for a header this misses.
    """
    size = _image_size(cover.data)
    if size is not None and _too_large(*size):
        return f"too large ({size[0]} by {size[1]} pixels)"
    try:
        result = subprocess.run(
            [ffmpeg or _bundled_ffmpeg(), "-hide_banner", "-v", "error",
             "-max_pixels", str(_COVER_MAX_PIXELS), "-i", "pipe:0", "-f", "null", "-"],
            input=cover.data,
            capture_output=True,
            check=False,
            timeout=60,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return "damaged"
    if b"exceeds specified max pixel count" in result.stderr:
        return "too large"
    if result.returncode != 0 or result.stderr.strip():
        return "damaged"
    return None


def _too_large(width: int, height: int) -> bool:
    return width * height > _COVER_MAX_PIXELS or max(width, height) > _COVER_MAX_SIDE


def _image_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a PNG's IHDR or a JPEG's frame header, or ``None`` if ``data`` is
    neither, or the header isn't where it should be (ffmpeg then decides)."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        if len(data) < 24 or data[12:16] != b"IHDR":
            return None
        width, height = struct.unpack(">II", data[16:24])
        return width, height
    if not data.startswith(b"\xff\xd8"):
        return None
    position = 2  # after the start-of-image marker, walk the segments to the frame header
    while position + 9 <= len(data):
        if data[position] != 0xFF:
            return None
        marker = data[position + 1]
        if marker == 0xFF:  # a fill byte before a marker
            position += 1
        elif marker == 0x01 or 0xD0 <= marker <= 0xD7:  # markers with no segment
            position += 2
        elif marker in _JPEG_FRAME_MARKERS:  # length, precision, height, width
            height, width = struct.unpack(">HH", data[position + 5 : position + 9])
            return width, height
        elif marker in (0xD9, 0xDA):  # the end of the image, or its data, came first
            return None
        else:
            position += 2 + int.from_bytes(data[position + 2 : position + 4], "big")
    return None


def _encode(command: list[str], chapters: Sequence[_PlannedChapter], *, log_path: Path) -> None:
    """Run the ffmpeg ``command`` and stream the book's audio into it.

    ffmpeg's output goes to ``log_path`` rather than a pipe, so it can never fill up and
    stall ffmpeg while we're busy writing audio. If anything goes wrong here (a bad segment,
    ffmpeg exiting early, Ctrl+C), ffmpeg is stopped before this returns or raises.
    """
    with log_path.open("wb") as log:
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log
            )
        except OSError as error:
            raise PackagingError(f"couldn't run ffmpeg ({command[0]}): {error}") from error

    assert process.stdin is not None  # always set with stdin=PIPE
    fed_everything = False
    try:
        try:
            _stream_pcm(chapters, process.stdin)
            process.stdin.close()
            fed_everything = True
        except BrokenPipeError:
            pass  # ffmpeg stopped reading; its log says why
        return_code = process.wait()
    finally:
        if process.poll() is None:  # still running, so we're leaving early
            process.kill()
            process.wait()
        with contextlib.suppress(BrokenPipeError):
            process.stdin.close()  # a no-op unless streaming stopped part way

    if return_code != 0 or not fed_everything:
        tail = _tail(log_path, _STDERR_TAIL_LINES)
        raise PackagingError(
            f"ffmpeg failed (exit code {return_code}). Its last lines of output:\n{tail}",
            exit_code=return_code,
            log_tail=tail,
        )


def _stream_pcm(chapters: Sequence[_PlannedChapter], sink: IO[bytes]) -> None:
    """Write every segment's frames, each followed by its silence, to ``sink``."""
    silence = bytes(_BLOCK_FRAMES * _SAMPLE_WIDTH)
    for chapter in chapters:
        for segment in chapter.segments:
            _copy_frames(segment, sink)
            remaining = segment.gap_frames
            while remaining > 0:
                step = min(remaining, _BLOCK_FRAMES)
                sink.write(silence[: step * _SAMPLE_WIDTH])
                remaining -= step


def _copy_frames(segment: _Segment, sink: IO[bytes]) -> None:
    """Copy a segment's frames to ``sink`` a block at a time, checking none are missing."""
    with _open_wav(segment.path) as wav:
        remaining = segment.frames
        while remaining > 0:
            data = wav.readframes(min(remaining, _BLOCK_FRAMES))
            if not data:
                raise PackagingError(
                    f"{segment.path} ended {remaining} frames early; its header says "
                    f"{segment.frames} frames, so the file is probably truncated"
                )
            sink.write(data)
            remaining -= len(data) // _SAMPLE_WIDTH


def _tail(path: Path, count: int) -> str:
    """The last ``count`` lines of a text file, or a note if it is empty."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-count:]) if lines else "(ffmpeg printed nothing)"
