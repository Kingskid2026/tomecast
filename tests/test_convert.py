import array
import hashlib
import math
import os
import subprocess
import threading
import time
import unicodedata
import wave
from pathlib import Path
from typing import Literal

import imageio_ffmpeg  # type: ignore[import-untyped]
import pytest
from epub_factory import Page, build_epub
from test_packaging import black_png, read_metadata

from tomecast import language
from tomecast.audio import write_silence
from tomecast.book import Book, Chapter, Cover
from tomecast.chunking import Boundary, normalize_whitespace, verify_coverage
from tomecast.convert import (
    ConversionCancelled,
    ConversionControl,
    ConversionProgress,
    MissingAudioError,
    UnreadableTextError,
    audio_problem,
    convert_book,
    plan_chunks,
)
from tomecast.readers import read_epub
from tomecast.textprep import TextPrep, words_lost
from tomecast.textprep_en import EnglishRules

SAMPLE_RATE = 24000
CHARS_PER_SECOND = 15.0


def _write_speech_like(path: Path, text: str, chars_per_second: float = CHARS_PER_SECOND) -> None:
    """Stand-in for real speech: a tone whose length depends on the text, like a voice."""
    frames = round(len(text) / chars_per_second * SAMPLE_RATE)
    samples = array.array(
        "h", (round(8000 * math.sin(2 * math.pi * 220 * i / SAMPLE_RATE)) for i in range(frames))
    )
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(samples.tobytes())


class FakeEngine:
    """Records every text it's asked to voice."""

    label = "Fake voice"
    max_chars = 60
    sample_rate = SAMPLE_RATE

    def __init__(self) -> None:
        self.texts: list[str] = []

    def synthesize(self, text: str, output: Path) -> None:
        self.texts.append(text)
        _write_speech_like(output, text)


class SilentEngine(FakeEngine):
    def synthesize(self, text: str, output: Path) -> None:
        self.texts.append(text)
        write_silence(output, seconds=2.0, sample_rate=SAMPLE_RATE)


class TruncatingEngine(FakeEngine):
    """Like a model that stops early: long text gets far too little audio."""

    def synthesize(self, text: str, output: Path) -> None:
        self.texts.append(text)
        _write_speech_like(output, text[:5])


class FlakyEngine(FakeEngine):
    """Fails on the first attempt at every chunk, then works."""

    def __init__(self) -> None:
        super().__init__()
        self.failed: set[str] = set()

    def synthesize(self, text: str, output: Path) -> None:
        if text not in self.failed:
            self.failed.add(text)
            raise RuntimeError("engine crashed")
        super().synthesize(text, output)


def _book() -> Book:
    return Book(
        title="A Test Book",
        authors=("Ada Writer",),
        language="en",
        chapters=(
            Chapter("Chapter One", ("It was a dark night. The wind howled.", "Then it stopped")),
            Chapter(
                "Chapter Two",
                (
                    "A much longer sentence that goes on and on, past the engine's limit, "
                    "so it has to be split into several parts before anyone voices it.",
                    "The last page ends mid-sentence and",
                ),
            ),
        ),
    )


def _chapter_titles(m4b: Path) -> list[str]:
    result = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(m4b), "-f", "ffmetadata", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.removeprefix("title=") for line in result.stdout.splitlines()
            if line.startswith("title=")][1:]  # fmt: skip


def test_every_sentence_is_voiced_and_packaged(tmp_path: Path) -> None:
    book = _book()
    engine = FakeEngine()
    output = tmp_path / "book.m4b"

    result = convert_book(book, engine, output, workdir=tmp_path / "work")

    spoken = "".join("".join(t.split()) for t in engine.texts)
    source = "".join(
        "".join(p.split()) for chapter in book.chapters for p in chapter.spoken_paragraphs()
    )
    assert spoken == source  # every character, in order, was sent to the voice
    assert all(len(t) <= engine.max_chars for t in engine.texts)
    assert engine.texts[-1] == "The last page ends mid-sentence and"
    assert output.is_file()
    assert [c.title for c in result.chapters] == ["Chapter One", "Chapter Two"]
    assert result.reused_chunks == 0
    assert result.warnings == ()
    assert _chapter_titles(output) == ["Chapter One", "Chapter Two"]


def test_progress_is_reported_for_every_chunk(tmp_path: Path) -> None:
    seen: list[tuple[int, int]] = []
    convert_book(
        _book(),
        FakeEngine(),
        tmp_path / "book.m4b",
        workdir=tmp_path / "work",
        progress=lambda p: seen.append((p.chunks_done, p.chunks_total)),
    )
    total = seen[0][1]
    # once at the start, after every chunk, and once more for packaging
    assert seen == [(i, total) for i in range(total + 1)] + [(total, total)]


def test_silent_audio_stops_the_conversion(tmp_path: Path) -> None:
    with pytest.raises(MissingAudioError, match="silent"):
        convert_book(_book(), SilentEngine(), tmp_path / "book.m4b", workdir=tmp_path / "w")
    assert not (tmp_path / "book.m4b").exists()


def test_cut_off_audio_stops_the_conversion(tmp_path: Path) -> None:
    with pytest.raises(MissingAudioError, match="cut off"):
        convert_book(_book(), TruncatingEngine(), tmp_path / "book.m4b", workdir=tmp_path / "w")


def test_a_failed_chunk_is_retried(tmp_path: Path) -> None:
    engine = FlakyEngine()
    convert_book(_book(), engine, tmp_path / "book.m4b", workdir=tmp_path / "w", retries=1)
    assert (tmp_path / "book.m4b").is_file()


def test_retries_can_run_out(tmp_path: Path) -> None:
    with pytest.raises(MissingAudioError, match="engine crashed"):
        convert_book(_book(), FlakyEngine(), tmp_path / "b.m4b", workdir=tmp_path / "w", retries=0)


@pytest.mark.parametrize(
    ("setup", "problem"),
    [
        ("missing", "no file"),
        ("garbage", "not a valid WAV"),
        ("empty", "empty"),
        ("emptied", "not a valid WAV"),
        ("cut short", "cut short"),
        ("odd length", "cut short"),
    ],
)
def test_audio_problem_explains_bad_files(tmp_path: Path, setup: str, problem: str) -> None:
    wav = tmp_path / "x.wav"
    if setup == "garbage":
        wav.write_bytes(b"not audio")
    elif setup == "empty":
        write_silence(wav, seconds=0, sample_rate=SAMPLE_RATE)
    elif setup != "missing":  # whole audio, then damaged on disk (a power cut, say)
        _write_speech_like(wav, "Hello. " * 10)
        _damage(wav, setup)
    assert problem in audio_problem(wav, "Hello.")


def _damage(wav: Path, how: str) -> None:
    """What a power cut can leave of a file whose name reached the disk before its data."""
    data = wav.stat().st_size - _WAV_HEADER
    if how == "emptied":
        wav.write_bytes(b"")
    elif how == "cut short":  # the header promises more frames than are there
        os.truncate(wav, _WAV_HEADER + data // 4 * 2)
    elif how == "odd length":  # cut off in the middle of a sample
        os.truncate(wav, _WAV_HEADER + data // 4 * 2 + 1)
    else:
        raise ValueError(how)


_WAV_HEADER = 44  # the size of the header Python's wave module writes


def test_audio_problem_accepts_good_audio(tmp_path: Path) -> None:
    wav = tmp_path / "x.wav"
    text = normalize_whitespace("A perfectly normal sentence.")
    _write_speech_like(wav, text)
    assert audio_problem(wav, text) == ""


@pytest.mark.parametrize("speed", [1.0, 1.25, 1.5])
def test_audio_problem_allows_fast_audio_at_a_fast_speed(tmp_path: Path, speed: float) -> None:
    wav = tmp_path / "x.wav"
    text = "x" * 60
    _write_speech_like(wav, text, chars_per_second=40.0 * speed * 0.95)  # a little under the limit
    assert audio_problem(wav, text, speed) == ""
    if speed > 1.0:  # the same audio is too short for normal speed
        assert "cut off" in audio_problem(wav, text)


@pytest.mark.parametrize("speed", [0.5, 1.0, 1.5, 3.0])
def test_audio_problem_still_catches_truncated_audio_at_every_speed(
    tmp_path: Path, speed: float
) -> None:
    wav = tmp_path / "x.wav"
    text = "A sentence long enough that five characters of audio cannot be all of it."
    _write_speech_like(wav, text[:5])
    assert "cut off" in audio_problem(wav, text, speed)


def test_slow_speeds_do_not_weaken_the_audio_check(tmp_path: Path) -> None:
    wav = tmp_path / "x.wav"
    text = "x" * 60
    _write_speech_like(wav, text, chars_per_second=60.0)  # 1.0 s: too short for 60 characters
    assert audio_problem(wav, text, 0.5) == audio_problem(wav, text, 1.0) != ""


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("Name " + "_" * 90 + " and nothing else.", "Name and nothing else."),
        ("Name: " + "_" * 190, "Name:"),
        ("1. " + "_" * 190, "one."),
        ("Total " + "-" * 150 + " nine", "Total nine"),
        ("Total " + "=" * 150, "Total"),
        ("Total " + "~" * 150, "Total"),
        ("Total" + " ." * 90, "Total"),
        ("table" + " |" * 90, "table"),
        ("The ___ is ___ on the ___ of ___ in ___ or ___.", "The is on the of in or."),
    ],
)
def test_marks_that_make_no_sound_dont_make_good_audio_too_short(
    tmp_path: Path, text: str, spoken: str
) -> None:
    """A form's blank to fill in was "cut off" on every run, so the book was never finished."""
    wav = tmp_path / "x.wav"
    _write_speech_like(wav, spoken)
    assert audio_problem(wav, text) == ""


@pytest.mark.parametrize("marks", ["_" * 90, "-" * 90, ". " * 45, "=" * 90, "| " * 45])
def test_audio_cut_off_beside_a_row_of_marks_is_still_too_short(tmp_path: Path, marks: str) -> None:
    wav = tmp_path / "x.wav"
    text = f"A sentence long enough that five characters {marks} of audio cannot be all of it."
    _write_speech_like(wav, text[:5])
    assert "cut off" in audio_problem(wav, text)


@pytest.mark.parametrize(
    "text",
    [
        "A perfectly normal sentence.",
        "“Oh!”",
        "“I’m a—I’m a—”",
        "‘It is K. K. K.,’ said I.",
        "Wait . . . what?",
        "नमस्ते, आप कैसे हैं? मैं ठीक हूँ।",
        "Doc., P. L. G., F. T. C. D., F. R. U. I., F. R. C. P. I. and F. R. C. S. I.",
        "Name ___ of ___",
        "क़िताब पढ़ो।",  # NFC writes these letters as two characters
    ],
)
def test_ordinary_text_needs_as_much_audio_as_before(tmp_path: Path, text: str) -> None:
    """One second for every 40 characters of it, marks and spaces included."""
    wav = tmp_path / "x.wav"
    _write_speech_like(wav, text, chars_per_second=39.0)
    assert audio_problem(wav, text) == ""
    _write_speech_like(wav, text, chars_per_second=41.0)
    assert audio_problem(wav, text).endswith(f"for {len(text)} characters (text was cut off?)")


def test_an_accent_written_apart_isnt_counted_twice(tmp_path: Path) -> None:
    wav = tmp_path / "x.wav"
    text = "\u00e9\u00e8\u00ea\u00eb" * 20
    _write_speech_like(wav, text, chars_per_second=39.0)
    assert audio_problem(wav, text) == audio_problem(wav, unicodedata.normalize("NFD", text)) == ""


def test_text_with_no_letter_or_digit_still_needs_whole_audible_audio(tmp_path: Path) -> None:
    wav, text = tmp_path / "x.wav", "_" * 150
    _write_speech_like(wav, "one.")
    assert audio_problem(wav, text) == ""
    _damage(wav, "cut short")
    assert "cut short" in audio_problem(wav, text)
    write_silence(wav, seconds=2.0, sample_rate=SAMPLE_RATE)
    assert "silent" in audio_problem(wav, text)
    write_silence(wav, seconds=0, sample_rate=SAMPLE_RATE)
    assert "empty" in audio_problem(wav, text)


class FastEngine(FakeEngine):
    """Voices at 1.5x and asks for a 2x tempo, as KokoroServer does at speed 3.0."""

    voice_speed = 1.5
    tempo = 2.0

    def synthesize(self, text: str, output: Path) -> None:
        self.texts.append(text)
        _write_speech_like(output, text, chars_per_second=CHARS_PER_SECOND * 3.0)  # 45 > 40


def test_a_fast_speed_loses_no_text_and_halves_the_book(tmp_path: Path) -> None:
    book = _book()
    unstretched = FastEngine()
    unstretched.tempo = 1.0
    normal = convert_book(book, unstretched, tmp_path / "a.m4b", workdir=tmp_path / "wa")
    fast_engine = FastEngine()
    fast = convert_book(book, fast_engine, tmp_path / "b.m4b", workdir=tmp_path / "wb")

    spoken = "".join("".join(t.split()) for t in fast_engine.texts)
    source = "".join(
        "".join(p.split()) for chapter in book.chapters for p in chapter.spoken_paragraphs()
    )
    assert spoken == source  # every character still reached the voice (and passed its check)
    assert [c.title for c in fast.chapters] == ["Chapter One", "Chapter Two"]
    assert _chapter_titles(tmp_path / "b.m4b") == ["Chapter One", "Chapter Two"]
    # The tempo halves everything, silences included; chapter 2 starts at the halved time.
    assert fast.chapters[-1].end_seconds == pytest.approx(normal.chapters[-1].end_seconds / 2)
    assert fast.chapters[1].start_seconds == pytest.approx(normal.chapters[1].start_seconds / 2)


class CountingEngine(FakeEngine):
    """Fails once it has voiced ``limit`` chunks, like a run that gets interrupted."""

    def __init__(self, limit: int | None = None) -> None:
        super().__init__()
        self.limit = limit

    def synthesize(self, text: str, output: Path) -> None:
        if self.limit is not None and len(self.texts) >= self.limit:
            raise RuntimeError("interrupted")
        super().synthesize(text, output)


def test_scene_breaks_become_silence_instead_of_failing(tmp_path: Path) -> None:
    book = Book("B", ("A",), "en", (Chapter("One", ("Before.", "* * *", "\u2042", "After.")),))
    engine = FakeEngine()
    convert_book(book, engine, tmp_path / "b.m4b", workdir=tmp_path / "w")
    assert engine.texts == ["One", "Before.", "After."]  # scene breaks aren't sent to the voice
    assert (tmp_path / "b.m4b").is_file()


def test_a_transliteration_table_is_voiced_row_by_row(tmp_path: Path) -> None:
    """A paragraph that is only an apostrophe-like mark (a sign in a transliteration table) is
    voiced as written: made an apostrophe, it would say nothing and become a silent pause."""
    paragraphs = ("\u02be", "hamza", "\u02bf", "ayin", "The sign \u02bc. Next one.")
    book = Book("B", ("A",), "en", (Chapter("Table", paragraphs),))
    engine = FakeEngine()
    result = convert_book(book, engine, tmp_path / "b.m4b", workdir=tmp_path / "w")
    assert engine.texts == [
        "Table", "\u02be", "hamza", "\u02bf", "ayin", "The sign \u02bc.", "Next one."
    ]  # fmt: skip
    assert all(chunk.speakable for chunk in plan_chunks(book, engine.max_chars)[0])
    assert result.warnings == ()


def test_ellipses_nested_quotes_and_abbreviations_stay_in_their_sentences(
    tmp_path: Path,
) -> None:
    """Spaced ellipses, a quote closing a nested quote after a hair space (how Standard Ebooks
    write it) and abbreviations text prep leaves as written used to end sentences early, and
    each lone ".", "”" or "!”" became a chunk with no letters, voiced as a scene break's
    silence. Read from an EPUB, each now stays in its sentence, and nothing is lost."""
    paragraphs = [
        "while he, Passepartout. . . . This thought haunted him.",  # Gutenberg #103
        "\u2026 He paused . . . and then spoke.",
        "\u201cTell me about this new science you call \u2018strategy.\u2019\u200a\u201d",
        "\u201cOh, my bower\u200a\u2026\u200a!\u201d Then she wept.",
        # Text prep says "Messrs." and "Mme." in full before a name now, so these two stand in.
        "MM. Smith and Jones met Wm. Bovary in the U.S. Army camp; Smith v. Jones.",
    ]
    body = "".join(f"<p>{paragraph}</p>" for paragraph in paragraphs)
    book = read_epub(build_epub(tmp_path / "book.epub", [Page("book.xhtml", body)]))
    assert [p for chapter in book.chapters for p in chapter.paragraphs] == [
        normalize_whitespace(paragraph) for paragraph in paragraphs
    ]

    plan = [chunk for chapter in plan_chunks(book, 200) for chunk in chapter]
    assert [chunk.text for chunk in plan] == [
        "while he, Passepartout. . . .",
        "This thought haunted him.",
        "\u2026 He paused . . . and then spoke.",
        "\u201cTell me about this new science you call \u2018strategy.\u2019 \u201d",
        "\u201cOh, my bower \u2026 !\u201d",
        "Then she wept.",
        "MM. Smith and Jones met Wm. Bovary in the U.S. Army camp; Smith v. Jones.",
    ]
    assert all(chunk.speakable for chunk in plan)

    engine = FakeEngine()
    convert_book(book, engine, tmp_path / "b.m4b", workdir=tmp_path / "w")
    # Every piece went to the voice (none became a silence), and every word with it.
    voiced = [chunk for chapter in plan_chunks(book, engine.max_chars) for chunk in chapter]
    assert engine.texts == [chunk.text for chunk in voiced]
    assert all(any(character.isalnum() for character in text) for text in engine.texts)
    verify_coverage(book.chapters[0].paragraphs, voiced)


def test_an_interrupted_conversion_resumes_without_redoing_work(tmp_path: Path) -> None:
    book = _book()
    workdir = tmp_path / "work"
    first = CountingEngine(limit=3)
    with pytest.raises(MissingAudioError, match="interrupted"):
        convert_book(book, first, tmp_path / "b.m4b", workdir=workdir, retries=0)
    assert not list(workdir.glob("chunks/*.partial"))  # no half-written audio is left behind

    second = CountingEngine()
    result = convert_book(book, second, tmp_path / "b.m4b", workdir=workdir)

    assert result.reused_chunks == 3
    assert len(first.texts) == 3
    spoken = "".join("".join(t.split()) for t in first.texts[:3] + second.texts)
    source = "".join("".join(p.split()) for c in book.chapters for p in c.spoken_paragraphs())
    assert spoken == source  # together, the two runs voiced every character exactly once


def test_progress_says_how_many_pieces_an_earlier_run_had_made(tmp_path: Path) -> None:
    book = _book()
    workdir = tmp_path / "work"
    with pytest.raises(MissingAudioError, match="interrupted"):
        convert_book(book, CountingEngine(limit=3), tmp_path / "b.m4b", workdir=workdir, retries=0)
    seen: list[ConversionProgress] = []

    engine = CountingEngine()
    result = convert_book(book, engine, tmp_path / "b.m4b", workdir=workdir, progress=seen.append)

    # Reused pieces take no voicing time, so whoever measures the speed must leave them out.
    voicing = [p for p in seen if p.stage == "voicing"]
    assert [p.chunks_reused for p in voicing[:5]] == [0, 1, 2, 3, 3]
    assert all(p.chunks_reused == 3 for p in seen[4:])
    assert voicing[-1].chunks_done - voicing[-1].chunks_reused == len(engine.texts)
    assert result.reused_chunks == 3


@pytest.mark.parametrize("damage", ["emptied", "cut short", "odd length"])
@pytest.mark.parametrize("which", ["spoken", "scene break"])
def test_a_chunk_damaged_on_disk_is_voiced_again_on_resume(
    tmp_path: Path, which: str, damage: str
) -> None:
    paragraphs = ("It was a dark night and the wind howled.", "* * *", "Then it stopped.")
    book = Book("B", ("A",), "en", (Chapter("One", paragraphs),))
    workdir = tmp_path / "work"
    first = FakeEngine()
    whole = convert_book(book, first, tmp_path / "a.m4b", workdir=workdir)
    files = sorted((workdir / "chunks").glob("*.wav"))
    hashes = {text: hashlib.sha256(text.encode()).hexdigest()[:12] for text in first.texts}
    spoken = first.texts[1]
    if which == "spoken":
        target = next(path for path in files if hashes[spoken] in path.name)
    else:
        (target,) = (p for p in files if not any(h in p.name for h in hashes.values()))
    _damage(target, damage)

    second = FakeEngine()
    resumed = convert_book(book, second, tmp_path / "b.m4b", workdir=workdir)

    # Only the damaged piece is made again (a scene break's silence isn't voiced), and the
    # book is whole: every piece is there, at its full length.
    assert second.texts == ([spoken] if which == "spoken" else [])
    assert resumed.reused_chunks == len(files) - 1
    assert resumed.chapters[-1].end_seconds == pytest.approx(whole.chapters[-1].end_seconds)
    assert (tmp_path / "b.m4b").is_file()
    third = FakeEngine()
    assert convert_book(book, third, tmp_path / "c.m4b", workdir=workdir).reused_chunks == len(
        files
    )
    assert third.texts == []  # and it's reused from then on


def test_changed_text_is_voiced_again_on_resume(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    convert_book(_book(), FakeEngine(), tmp_path / "b.m4b", workdir=workdir)
    edited = Book("B", ("A",), "en", (Chapter("Chapter One", ("It was a bright day.",)),))

    engine = FakeEngine()
    convert_book(edited, engine, tmp_path / "b2.m4b", workdir=workdir)

    assert engine.texts == ["It was a bright day."]  # the title was reused, the new text wasn't


class _TextPrepBeforeTheFix:
    """English text prep as it was before #67: "the the twenty-first of May"."""

    language = "en"
    consumed_words = EnglishRules.consumed_words
    bare_abbreviations = EnglishRules.bare_abbreviations

    def heading(self, text: str) -> str:
        return EnglishRules().heading(text)

    def body(self, text: str) -> str:
        return EnglishRules().body(text).replace("the twenty-first", "the the twenty-first")


def test_a_book_started_with_older_text_prep_resumes(tmp_path: Path) -> None:
    # Text prep isn't part of the work folder's key, and a chunk's audio file is named by
    # its ID and a hash of its text. After a text prep change, a resumed book voices again
    # only the chunks whose text changed, and reuses the rest.
    book = Book(
        "B", ("A",), "en",
        (Chapter("One", ("He left. It rained on the 21st of May. All quiet.", "The end.")),),
    )  # fmt: skip
    workdir = tmp_path / "work"
    before = FakeEngine()
    convert_book(
        book, before, tmp_path / "b.m4b", workdir=workdir, prep=TextPrep(_TextPrepBeforeTheFix())
    )
    assert before.texts == [
        "One", "He left.", "It rained on the the twenty-first of May.", "All quiet.", "The end.",
    ]  # fmt: skip

    after = FakeEngine()
    result = convert_book(book, after, tmp_path / "b2.m4b", workdir=workdir)

    assert after.texts == ["It rained on the twenty-first of May."]
    assert result.reused_chunks == 4  # the title, "He left.", "All quiet." and "The end."


def test_a_damaged_cover_is_dropped_with_a_warning(tmp_path: Path) -> None:
    damaged = Cover(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20, "image/png")
    book = Book("B", ("A",), "en", (Chapter("One", ("Hello.",)),), cover=damaged)

    result = convert_book(book, FakeEngine(), tmp_path / "b.m4b", workdir=tmp_path / "w")

    assert result.warnings == ("The book's cover image is damaged, so the audiobook has no cover.",)
    assert (tmp_path / "b.m4b").is_file()


def test_a_cover_too_large_to_decode_is_dropped_with_a_note(tmp_path: Path) -> None:
    huge = Cover(black_png(12000, 12000), "image/png")  # 140 KB that decodes to 144 MB
    book = Book("B", ("A",), "en", (Chapter("One", ("Hello.",)),), cover=huge)

    result = convert_book(book, FakeEngine(), tmp_path / "b.m4b", workdir=tmp_path / "w")

    assert result.warnings == (
        "The book's cover image is too large (12000 by 12000 pixels), "
        "so the audiobook has no cover.",
    )
    assert (tmp_path / "b.m4b").is_file()


@pytest.mark.parametrize("format", ["mp3", "m4b"])
def test_titles_with_control_characters_or_no_end_are_voiced_whole_and_packaged(
    tmp_path: Path, format: Literal["mp3", "m4b"]
) -> None:
    """A NUL in a title stopped the MP3s after the whole book was voiced (and cut the M4B's
    chapter title short), and so did a title too long for the command line. Only the tags are
    cleaned and capped: every word of the titles is still voiced."""
    long_title = "Chapter Two, in which " + "the heading goes on and on " * 30  # 832 characters
    book = Book(
        "The \x00Book",
        ("Ada\x00 Writer",),
        "en",
        (
            Chapter("Chapter One. The \x00Door opens", ("It rained.",)),
            Chapter(long_title, ("The end.",)),
        ),
    )
    engine = FakeEngine()
    output = tmp_path / ("Book" if format == "mp3" else "Book.m4b")

    result = convert_book(book, engine, output, workdir=tmp_path / "w", format=format)

    spoken = "".join("".join(t.split()) for t in engine.texts)
    source = "".join(
        "".join(p.split()) for chapter in book.chapters for p in chapter.spoken_paragraphs()
    )
    assert spoken == source  # every word, the long title's too
    if format == "mp3":
        first, second = (read_metadata(path).tags for path in sorted(output.glob("*.mp3")))
        titles = [first["title"], second["title"]]
        assert first["album"] == "The Book"
    else:
        titles = _chapter_titles(output)
    assert titles[0] == "Chapter One. The Door opens"
    assert len(titles[1]) <= 500
    assert titles[1].endswith("…")
    assert [c.title for c in result.chapters] == [c.title for c in book.chapters]


def test_what_the_reader_couldnt_read_is_in_the_warnings(tmp_path: Path) -> None:
    """A page the reader couldn't read is named in the conversion's warnings, which the
    command line and the window show, so no text goes missing without a word."""
    lost = "Page 2 of the PDF can't be read (the file seems to be damaged there)."
    book = Book("B", ("A",), "en", (Chapter("One", ("Hello.",)),), warnings=(lost,))

    result = convert_book(book, FakeEngine(), tmp_path / "b.m4b", workdir=tmp_path / "w")

    assert result.warnings == (lost,)


def test_progress_reports_the_text_being_spoken_and_audio_made(tmp_path: Path) -> None:
    seen: list[ConversionProgress] = []
    convert_book(
        _book(), FakeEngine(), tmp_path / "b.m4b", workdir=tmp_path / "w", progress=seen.append
    )

    assert seen[0].chunks_done == 0
    assert seen[0].now_speaking == "Chapter One"  # the first chunk, about to be voiced
    assert seen[1].now_speaking == "It was a dark night."
    assert [p.audio_seconds for p in seen] == sorted(p.audio_seconds for p in seen)
    assert seen[-2].audio_seconds > 0
    assert seen[-1].stage == "packaging"
    assert seen[-1].now_speaking == ""


def test_a_conversion_can_be_cancelled_and_then_resumed(tmp_path: Path) -> None:
    control = ConversionControl()
    engine = FakeEngine()

    def cancel_after_two(p: ConversionProgress) -> None:
        if p.chunks_done == 2:
            control.cancel()

    with pytest.raises(ConversionCancelled):
        convert_book(_book(), engine, tmp_path / "b.m4b", workdir=tmp_path / "w",
                     progress=cancel_after_two, control=control)  # fmt: skip
    assert len(engine.texts) == 2
    assert not (tmp_path / "b.m4b").exists()

    result = convert_book(_book(), FakeEngine(), tmp_path / "b.m4b", workdir=tmp_path / "w")
    assert result.reused_chunks == 2


def test_a_paused_conversion_waits_until_resumed(tmp_path: Path) -> None:
    control = ConversionControl()
    control.pause()
    engine = FakeEngine()
    worker = threading.Thread(
        target=convert_book,
        args=(_book(), engine, tmp_path / "b.m4b"),
        kwargs={"workdir": tmp_path / "w", "control": control},
    )
    worker.start()
    time.sleep(0.3)
    assert engine.texts == []  # nothing voiced while paused
    control.resume()
    worker.join(timeout=30)
    assert not worker.is_alive()
    assert (tmp_path / "b.m4b").is_file()


# --- Cancel stops the piece being voiced ------------------------------------------------------


class StuckEngine(FakeEngine):
    """Like audio.cpp on a slow CPU: the ``stuck_at``-th request runs until the engine is
    stopped (``abort``, from another thread), and then fails the way a killed engine's request
    does, with an engine error (which convert would otherwise retry)."""

    def __init__(self, stuck_at: int) -> None:
        super().__init__()
        self.stuck_at = stuck_at
        self.stuck = threading.Event()  # set while the stuck request runs
        self.aborted = threading.Event()
        self.aborts = 0

    def abort(self) -> None:
        self.aborts += 1
        self.aborted.set()

    def synthesize(self, text: str, output: Path) -> None:
        self.texts.append(text)
        if self.aborted.is_set():
            raise RuntimeError("the voice engine isn't running")
        if len(self.texts) == self.stuck_at:
            output.write_bytes(b"RIFF")  # half a file, as a request cut off leaves
            self.stuck.set()
            if not self.aborted.wait(timeout=60):  # the real one: up to 25 or 55 minutes
                raise AssertionError("never stopped")
            raise RuntimeError("couldn't reach the voice engine: Connection reset by peer")
        _write_speech_like(output, text)


def _voice_in_thread(
    engine: FakeEngine, control: ConversionControl, workdir: Path, output: Path
) -> tuple[threading.Thread, list[BaseException]]:
    raised: list[BaseException] = []

    def run() -> None:
        try:
            convert_book(_book(), engine, output, workdir=workdir, control=control)
        except BaseException as error:
            raised.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, raised


def test_cancel_stops_the_piece_being_voiced_at_once(tmp_path: Path) -> None:
    """A request stuck on a slow CPU can run for 25 minutes (Kokoro) or 55 (the premium
    voice). Cancel stops it at once through the engine's abort, the run ends as cancelled (not
    as an engine failure, and with no retry), every finished piece is kept, and starting again
    voices the rest: no text is lost."""
    workdir, output = tmp_path / "w", tmp_path / "b.m4b"
    every_piece = [c.text for chunks in plan_chunks(_book(), FakeEngine.max_chars) for c in chunks]
    control = ConversionControl()
    engine = StuckEngine(stuck_at=3)
    thread, raised = _voice_in_thread(engine, control, workdir, output)
    assert engine.stuck.wait(timeout=10)

    started = time.monotonic()
    assert control.cancel() is True
    cancelled_in = time.monotonic() - started
    thread.join(timeout=5)
    stopped_in = time.monotonic() - started

    assert not thread.is_alive(), "Cancel waited for the stuck piece"
    assert cancelled_in < 1 and stopped_in < 5
    assert engine.aborts == 1
    assert len(raised) == 1 and isinstance(raised[0], ConversionCancelled)
    assert isinstance(raised[0].__cause__, RuntimeError)  # the engine's error, kept as the cause
    assert engine.texts == every_piece[:3]  # the stuck piece wasn't tried again after Cancel
    kept = sorted(p.name for p in (workdir / "chunks").iterdir())
    assert len(kept) == 2 and all(name.endswith(".wav") for name in kept)  # no half file
    assert not output.exists()

    again = FakeEngine()
    result = convert_book(_book(), again, output, workdir=workdir)
    assert result.reused_chunks == 2
    assert engine.texts[:2] + again.texts == every_piece  # each piece, once, in order
    assert output.is_file()


def test_a_cancel_while_paused_stops_without_voicing_more(tmp_path: Path) -> None:
    """Pause still lets the piece being voiced finish and holds before the next one; a Cancel
    then stops there, and the engine is stopped too (it may be busy with nothing)."""
    control = ConversionControl()
    engine = StuckEngine(stuck_at=100)  # never stuck
    seen: list[int] = []

    def pause_after_two(p: ConversionProgress) -> None:
        seen.append(p.chunks_done)
        if p.chunks_done == 2:
            control.pause()

    def run() -> None:
        with pytest.raises(ConversionCancelled):
            convert_book(_book(), engine, tmp_path / "b.m4b", workdir=tmp_path / "w",
                         progress=pause_after_two, control=control)  # fmt: skip

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while seen[-1:] != [2] and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.2)
    assert len(engine.texts) == 2  # held at the checkpoint, not aborted
    assert engine.aborts == 0
    control.cancel()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert len(engine.texts) == 2 and engine.aborts == 1


def test_an_abort_hook_is_called_on_cancel_and_only_while_registered() -> None:
    control = ConversionControl()
    calls: list[str] = []
    # None: an engine that can't be stopped that way.
    with control.abort_on_cancel(lambda: calls.append("engine")), control.abort_on_cancel(None):
        pass
    control.pause()
    control.resume()
    assert calls == []  # pause doesn't abort, and the hook is gone after its block

    with control.abort_on_cancel(lambda: calls.append("engine")):
        assert control.cancel() is True
    assert calls == ["engine"]

    with control.abort_on_cancel(lambda: calls.append("late")):
        pass  # already cancelled: called at once
    assert calls == ["engine", "late"]


def test_no_abort_once_packaging_has_begun() -> None:
    control = ConversionControl()
    calls: list[str] = []
    with control.abort_on_cancel(lambda: calls.append("engine")):
        control.commit()
        assert control.cancel() is False
    assert calls == []


def test_a_failing_abort_hook_still_cancels() -> None:
    """The hook runs on the window's thread: it must never break Cancel itself."""
    control = ConversionControl()

    def broken() -> None:
        raise OSError("no such process")

    with control.abort_on_cancel(broken):
        assert control.cancel() is True
    with pytest.raises(ConversionCancelled):
        control.checkpoint()


# --- Cancelling at the last moment ---------------------------------------------------------


def test_cancelling_during_the_last_piece_stops_before_packaging(tmp_path: Path) -> None:
    control = ConversionControl()
    seen: list[ConversionProgress] = []

    def cancel_on_the_last_piece(p: ConversionProgress) -> None:
        seen.append(p)
        if p.stage == "voicing" and p.chunks_done == p.chunks_total:
            control.cancel()

    with pytest.raises(ConversionCancelled):
        convert_book(_book(), FakeEngine(), tmp_path / "b.m4b", workdir=tmp_path / "w",
                     progress=cancel_on_the_last_piece, control=control)  # fmt: skip

    assert not (tmp_path / "b.m4b").exists()  # nothing was written, so "Stopped" is true
    assert not list(tmp_path.glob(".*"))
    assert all(p.stage == "voicing" for p in seen)  # packaging never started

    # Everything was voiced and kept: starting again reuses all of it.
    again = convert_book(_book(), FakeEngine(), tmp_path / "b.m4b", workdir=tmp_path / "w")
    assert again.reused_chunks == seen[-1].chunks_total


def test_a_pause_on_the_last_piece_holds_before_packaging(tmp_path: Path) -> None:
    control = ConversionControl()
    stages: list[str] = []

    def pause_on_the_last_piece(p: ConversionProgress) -> None:
        stages.append(p.stage)
        if p.stage == "voicing" and p.chunks_done == p.chunks_total:
            control.pause()

    worker = threading.Thread(
        target=convert_book,
        args=(_book(), FakeEngine(), tmp_path / "b.m4b"),
        kwargs={"workdir": tmp_path / "w", "control": control, "progress": pause_on_the_last_piece},
    )
    worker.start()
    time.sleep(0.5)
    assert "packaging" not in stages and not (tmp_path / "b.m4b").exists()
    control.resume()
    worker.join(timeout=30)
    assert (tmp_path / "b.m4b").is_file()


def test_cancel_and_pause_do_nothing_once_packaging_has_begun(tmp_path: Path) -> None:
    control = ConversionControl()
    answers: list[tuple[bool, bool]] = []

    def try_to_stop(p: ConversionProgress) -> None:
        if p.stage == "packaging":
            answers.append((control.cancel(), control.pause()))

    convert_book(_book(), FakeEngine(), tmp_path / "b.m4b", workdir=tmp_path / "w",
                 progress=try_to_stop, control=control)  # fmt: skip

    assert answers == [(False, False)]  # refused, so nobody is told "Stopped"
    assert control.committed and not control.cancelled and not control.paused
    assert (tmp_path / "b.m4b").is_file()


# --- Never overwriting ----------------------------------------------------------------------


def test_overwrite_false_gives_way_to_a_file_that_appears_meanwhile(tmp_path: Path) -> None:
    target = tmp_path / "b.m4b"

    def someone_saves_a_file(p: ConversionProgress) -> None:
        if p.stage == "packaging":
            target.write_bytes(b"not ours")

    result = convert_book(_book(), FakeEngine(), target, workdir=tmp_path / "w",
                          progress=someone_saves_a_file, overwrite=False)  # fmt: skip

    assert result.output == tmp_path / "b (2).m4b"
    assert target.read_bytes() == b"not ours"
    assert _chapter_titles(result.output) == ["Chapter One", "Chapter Two"]


def test_overwrite_is_the_default_and_the_result_names_the_file(tmp_path: Path) -> None:
    target = tmp_path / "b.m4b"
    target.write_bytes(b"old")

    result = convert_book(_book(), FakeEngine(), target, workdir=tmp_path / "w")

    assert result.output == target
    assert _chapter_titles(target) == ["Chapter One", "Chapter Two"]


# --- Choosing chapters ----------------------------------------------------------------------


def _four_chapters() -> Book:
    return Book(
        title="Four",
        authors=("Ada Writer",),
        language="en",
        chapters=(
            Chapter("Contents", ("Part one. Part two. Part three.",)),
            Chapter("Preface", ("Why this book exists. It is short.",)),
            Chapter("The Start", ("It began. Then it went on, and on, and on past the limit.",
                                  "A second paragraph for the start.")),
            Chapter("The End", ("It ended. Everyone went home, tired but glad.",)),
        ),
    )  # fmt: skip


def _source_text(book: Book, indices: list[int]) -> str:
    return "".join(
        "".join(p.split()) for i in indices for p in book.chapters[i].spoken_paragraphs()
    )


def test_a_window_style_run_reuses_the_chunks_of_a_full_run(tmp_path: Path) -> None:
    book = _four_chapters()
    workdir = tmp_path / "w"
    convert_book(book, FakeEngine(), tmp_path / "full.m4b", workdir=workdir)
    files_after_full = sorted(p.name for p in (workdir / "chunks").iterdir())

    engine = FakeEngine()
    result = convert_book(book, engine, tmp_path / "some.m4b", workdir=workdir, chapters=[2, 3])

    assert engine.texts == []  # nothing voiced again: the IDs match the full run's
    assert result.reused_chunks == sum(
        len(chunks) for chunks in plan_chunks(book, FakeEngine.max_chars, [2, 3])
    )
    assert sorted(p.name for p in (workdir / "chunks").iterdir()) == files_after_full


def test_a_full_run_reuses_the_chunks_of_a_window_style_run(tmp_path: Path) -> None:
    book = _four_chapters()
    workdir = tmp_path / "w"
    first = FakeEngine()
    convert_book(book, first, tmp_path / "some.m4b", workdir=workdir, chapters=[2, 3])
    second = FakeEngine()
    convert_book(book, second, tmp_path / "full.m4b", workdir=workdir)

    assert "".join("".join(t.split()) for t in first.texts + second.texts) == _source_text(
        book, [2, 3, 0, 1]
    )  # the later chapters once, then only the earlier ones: nothing voiced twice
    assert not set(first.texts) & set(second.texts)


def test_changing_the_ticks_voices_only_what_is_new(tmp_path: Path) -> None:
    book = _four_chapters()
    workdir = tmp_path / "w"
    convert_book(book, FakeEngine(), tmp_path / "a.m4b", workdir=workdir, chapters=[1, 2, 3])

    engine = FakeEngine()
    convert_book(book, engine, tmp_path / "b.m4b", workdir=workdir, chapters=[0, 2, 3])

    assert "".join("".join(t.split()) for t in engine.texts) == _source_text(book, [0])


@pytest.mark.parametrize("selection", [[0], [2, 3], [1, 3], [3, 1, 3], [0, 1, 2, 3]])
def test_every_sentence_of_every_selected_chapter_is_voiced(
    tmp_path: Path, selection: list[int]
) -> None:
    book = _four_chapters()
    engine = FakeEngine()
    output = tmp_path / "b.m4b"

    result = convert_book(book, engine, output, workdir=tmp_path / "w", chapters=selection)

    chosen = sorted(set(selection))
    assert "".join("".join(t.split()) for t in engine.texts) == _source_text(book, chosen)
    for chunks, index in zip(plan_chunks(book, engine.max_chars, selection), chosen, strict=True):
        verify_coverage(book.chapters[index].spoken_paragraphs(), chunks)
        assert {chunk.chapter for chunk in chunks} == {index}  # IDs keep the book's numbering
    titles = [book.chapters[i].title for i in chosen]
    assert [c.title for c in result.chapters] == titles  # unselected chapters have no marker
    assert _chapter_titles(output) == titles  # …in the file, in book order


def test_unselected_chapters_make_no_audio(tmp_path: Path) -> None:
    book = _four_chapters()
    workdir = tmp_path / "w"
    engine = FakeEngine()

    convert_book(book, engine, tmp_path / "b.m4b", workdir=workdir, chapters=[2])

    names = [p.name for p in (workdir / "chunks").iterdir()]
    assert names and all(name.startswith("c002-") for name in names)
    skipped = {"Contents", "Preface", "The End"}
    assert not skipped & {t for t in engine.texts}


def test_progress_counts_only_the_selected_chapters(tmp_path: Path) -> None:
    seen: list[ConversionProgress] = []
    book = _four_chapters()

    convert_book(book, FakeEngine(), tmp_path / "b.m4b", workdir=tmp_path / "w",
                 progress=seen.append, chapters=[1, 3])  # fmt: skip

    expected = sum(len(c) for c in plan_chunks(book, FakeEngine.max_chars, [1, 3]))
    assert seen[0].chunks_total == expected == seen[-1].chunks_done
    assert {p.chapter_count for p in seen} == {2}
    assert {p.chapter_index for p in seen} == {0, 1}  # positions among the chosen, not the book's


def test_a_chapter_that_isnt_in_the_book_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no such chapter index 9"):
        convert_book(_four_chapters(), FakeEngine(), tmp_path / "b.m4b", workdir=tmp_path / "w",
                     chapters=[1, 9])  # fmt: skip


# --- MP3 output -----------------------------------------------------------------------------


def test_mp3_format_writes_a_folder_with_every_sentence(tmp_path: Path) -> None:
    book = _book()
    engine = FakeEngine()
    target = tmp_path / "A Test Book"

    result = convert_book(book, engine, target, workdir=tmp_path / "work", format="mp3")

    assert result.output == target
    assert sorted(p.name for p in target.iterdir()) == [
        "01 - Chapter One.mp3",
        "02 - Chapter Two.mp3",
    ]
    assert [c.title for c in result.chapters] == ["Chapter One", "Chapter Two"]
    spoken = "".join("".join(t.split()) for t in engine.texts)
    source = "".join(
        "".join(p.split()) for chapter in book.chapters for p in chapter.spoken_paragraphs()
    )
    assert spoken == source


# On Windows a folder can't be renamed over the empty folder that claims its name, so
# _publish_folder_without_overwriting tries "(2)", "(3)"... forever (#39).
@pytest.mark.posix_only
def test_mp3_format_never_overwrites_a_folder_that_appears_meanwhile(tmp_path: Path) -> None:
    target = tmp_path / "Book"

    def folder_appears(p: ConversionProgress) -> None:
        if p.stage == "packaging":
            target.mkdir()

    result = convert_book(_book(), FakeEngine(), target, workdir=tmp_path / "w",
                          progress=folder_appears, overwrite=False, format="mp3")  # fmt: skip

    assert result.output == tmp_path / "Book (2)"
    assert list(target.iterdir()) == []


# --- text prep ---------------------------------------------------------------------------------


def _prep_book(language: str | None = "en") -> Book:
    return Book(
        title="Prep",
        authors=(),
        language=language,
        chapters=(
            Chapter(
                "Chapter XII",
                (
                    "Dr. Smith paid $5.50 on 4 July 1776.",
                    "Hermione left at 3:45 p.m. Then it rained.",
                ),
            ),
        ),
    )


def test_every_paragraph_is_prepared_just_before_chunking() -> None:
    chunks = [c.text for c in plan_chunks(_prep_book(), 200)[0]]
    assert chunks == [
        "Chapter twelve",
        "Doctor Smith paid five dollars and fifty cents on the fourth of July, "
        "seventeen seventy-six.",
        "Hermione left at three forty-five pee em.",
        "Then it rained.",
    ]


def test_pronunciation_fixes_reach_the_voice() -> None:
    from tomecast.pronunciations import Pronunciation, Pronunciations
    from tomecast.textprep import TextPrep

    prep = TextPrep.for_language(
        "en", Pronunciations((Pronunciation("Hermione", "her-MY-oh-nee"),))
    )
    texts = [c.text for c in plan_chunks(_prep_book(), 200, prep=prep)[0]]
    assert "Her-my-oh-nee left at three forty-five pee em." in texts


def test_a_respelling_that_starts_a_sentence_keeps_it_a_sentence() -> None:
    # #68: a fix for "Della" ran "Jim was never late." and the next sentence together in one
    # piece ("late. dell-uh doubled"), since a lowercase word after a full stop carries the
    # sentence on. With the book's capital kept, each sentence is its own piece, as written.
    from tomecast.pronunciations import Pronunciation, Pronunciations
    from tomecast.textprep import TextPrep

    # From "The Gift of the Magi" (O. Henry, 1905, public domain).
    paragraph = (
        "Jim was never late. Della doubled the fob chain in her hand. "
        "Then she heard his step on the stair."
    )
    book = Book("Magi", (), "en", (Chapter("", (paragraph,)),))
    for written in ("Della", "della"):  # a capitalised left side, and an any-case one
        prep = TextPrep.for_language("en", Pronunciations((Pronunciation(written, "DELL-uh"),)))
        chunks = plan_chunks(book, 200, prep=prep)[0]  # checks every character is in a chunk
        assert [c.text for c in chunks] == [
            "Jim was never late.",
            "Dell-uh doubled the fob chain in her hand.",
            "Then she heard his step on the stair.",
        ]
        assert [(c.sentence, c.boundary) for c in chunks] == [
            (0, Boundary.SENTENCE),
            (1, Boundary.SENTENCE),
            (2, Boundary.PARAGRAPH),
        ]
        # No text is lost: the chunks are the paragraph, with only the fixed word respelled.
        assert " ".join(c.text for c in chunks) == paragraph.replace("Della", "Dell-uh")


@pytest.mark.parametrize(
    ("written", "spoken", "said"),
    [
        ("Ivan", "i-vahn", "i-vahn"),
        ("Isaiah", "i-ZAY-uh", "i-zay-uh"),
        ("Vivian", "v-vee-an", "v-vee-an"),
        ("Lara", "l-ah-ra", "l-ah-ra"),
    ],
)
def test_a_fixed_name_is_never_read_as_a_roman_numeral(
    written: str, spoken: str, said: str
) -> None:
    # #68 review: with the book's capital, "i-vahn" became "I-vahn", and text prep read that
    # I as a number: a chapter titled "Ivan" was "one-vahn", "Book Ivan" was "Book one-vahn"
    # and "George Vivian" was "George the fifth-vee-an".
    from tomecast.pronunciations import Pronunciation, Pronunciations
    from tomecast.textprep import TextPrep

    paragraphs = (
        f"{written} came home.",
        f"Book {written} was read.",
        f"Volume {written} was read.",
        f"George {written} came.",
        f"Jim was late. {written} was not.",
    )
    book = Book("Names", (), "en", (Chapter(written, paragraphs),))
    prep = TextPrep.for_language("en", Pronunciations((Pronunciation(written, spoken),)))
    chunks = plan_chunks(book, 200, prep=prep)[0]  # checks every character is in a chunk
    # No text is lost, and none turns into a number: only the name is respelled. Where it
    # starts a sentence after a clear end, it gets its capital once the rules have run (#85),
    # so no rule reads it as a numeral and the sentence still ends where the book's does.
    expected = [said, *(paragraph.replace(written, said) for paragraph in paragraphs)]
    expected[-1] = f"Jim was late. {said[0].upper()}{said[1:]} was not."
    assert " ".join(c.text for c in chunks) == " ".join(expected)
    assert [c.text for c in chunks if c.paragraph == len(paragraphs)] == [
        "Jim was late.",
        f"{said[0].upper()}{said[1:]} was not.",
    ]


@pytest.mark.parametrize(
    ("written", "spoken"), [("Senn", "sen"), ("Kohl", "col"), ("Mizz", "ms"), ("Dorr", "dr")]
)
def test_a_fixed_name_is_never_read_as_an_abbreviation(written: str, spoken: str) -> None:
    # #91 review: "Senn -> sen" became "Sen.", and text prep said "Senator" and dropped the
    # full stop: "They met Senator Then they left."
    from tomecast.pronunciations import Pronunciation, Pronunciations
    from tomecast.textprep import TextPrep

    paragraphs = (f"They met {written}. Then they left.", f"He said {written}")
    book = Book("Names", (), "en", (Chapter("One", paragraphs),))
    prep = TextPrep.for_language("en", Pronunciations((Pronunciation(written, spoken),)))
    chunks = plan_chunks(book, 200, prep=prep)[0]  # checks every character is in a chunk
    expected = ["One", *(paragraph.replace(written, spoken) for paragraph in paragraphs)]
    assert " ".join(c.text for c in chunks) == " ".join(expected)


def test_a_book_in_another_language_is_voiced_as_written() -> None:
    texts = [c.text for c in plan_chunks(_prep_book("fr"), 200)[0]]
    assert texts[0] == "Chapter XII"
    assert texts[1].startswith("Dr. Smith paid $5.50")


def test_prepared_text_reaches_the_engine_and_nothing_is_lost(tmp_path: Path) -> None:
    book = _prep_book()
    engine = FakeEngine()
    convert_book(book, engine, tmp_path / "prep.m4b", workdir=tmp_path / "work")
    spoken = " ".join(engine.texts)
    assert "Doctor Smith paid five dollars and fifty cents" in spoken
    assert "$" not in spoken
    assert not any(c.isdigit() for c in spoken)
    # Every word the author wrote is still there, or is what a rule said it should become.
    for word in ("paid", "July", "left", "rained", "Hermione", "Chapter"):
        assert word in spoken


def test_the_audiobook_keeps_the_written_chapter_title(tmp_path: Path) -> None:
    output = tmp_path / "titles.m4b"
    result = convert_book(_prep_book(), FakeEngine(), output, workdir=tmp_path / "work")
    assert [c.title for c in result.chapters] == ["Chapter XII"]


def _dictionary(numbered: bool) -> Book:
    """A book with a section for each letter, like The Devil's Dictionary (Gutenberg #972), or
    with its sections numbered I, II, III, like Lady Susan (#946)."""
    titles = ("I", "II", "V", "X") if numbered else ("A", "B", "C", "I", "L", "V", "X")
    return Book(
        "Dictionary", ("A",), "en",
        tuple(
            Chapter(title, (f"{title}, n. A word. The War I fought in was long; see vol. iii.",))
            for title in titles
        ),
    )  # fmt: skip


def test_a_book_titled_by_letter_keeps_its_letters_and_loses_no_text() -> None:
    book = _dictionary(numbered=False)
    plan = plan_chunks(book, 200)
    assert [chunks[0].text for chunks in plan] == ["A", "B", "C", "I", "L", "V", "X"]
    prep = TextPrep.for_language("en")
    for chapter, chunks in zip(book.chapters, plan, strict=True):
        prepared = prep.chapter(chapter, by_letter=True)
        verify_coverage(prepared, chunks)  # every character of the prepared text is chunked
        assert prepared[1].endswith("The War I fought in was long; see volume three.")
        written = " ".join(chapter.spoken_paragraphs())
        spoken = " ".join(chunk.text for chunk in chunks)
        assert words_lost(written, spoken, EnglishRules.consumed_words) == []


def test_a_numbered_book_says_its_numerals_as_numbers() -> None:
    plan = plan_chunks(_dictionary(numbered=True), 200)
    assert [chunks[0].text for chunks in plan] == ["one", "two", "five", "ten"]


def test_a_section_numeral_on_its_own_line_is_voiced_as_a_number(tmp_path: Path) -> None:
    # A PDF's section numbers come through as paragraphs of their own ("III."). They were
    # sent to the voice as written, and Kokoro said "Roman three".
    paragraphs = ("It began well.", "III.", "Then it went on.", "iv")
    book = Book("Sections", ("A",), "en", (Chapter("One", paragraphs),))
    engine = FakeEngine()
    convert_book(book, engine, tmp_path / "sections.m4b", workdir=tmp_path / "work")
    assert engine.texts == ["One", "It began well.", "three.", "Then it went on.", "four"]
    spoken = " ".join(engine.texts)
    written = " ".join(book.chapters[0].spoken_paragraphs())
    assert words_lost(written, spoken, EnglishRules.consumed_words) == []


def _numbered_poems(titles: tuple[str, ...]) -> Book:
    """A book of poems numbered past 1000, as Dickinson's are in Johnson's numbering, or of
    sections titled by year, as a diary's are."""
    return Book(
        "Poems", ("A",), "en",
        tuple(Chapter(title, ("Because I could not stop for Death.",)) for title in titles),
    )  # fmt: skip


def test_a_book_numbered_past_a_thousand_says_its_titles_as_numbers() -> None:
    book = _numbered_poems(("998", "999", "1000", "1001", "1263"))
    plan = plan_chunks(book, 200)
    assert [chunks[0].text for chunks in plan] == [
        "nine hundred ninety-eight", "nine hundred ninety-nine", "one thousand",
        "one thousand one", "one thousand two hundred sixty-three",
    ]  # fmt: skip
    for chapter, chunks in zip(book.chapters, plan, strict=True):
        written = " ".join(chapter.spoken_paragraphs())
        spoken = " ".join(chunk.text for chunk in chunks)
        assert words_lost(written, spoken, EnglishRules.consumed_words) == []
    # A book titled by year still says its titles as years.
    plan = plan_chunks(_numbered_poems(("1914", "1915", "1916")), 200)
    assert [chunks[0].text for chunks in plan] == [
        "nineteen fourteen", "nineteen fifteen", "nineteen sixteen",
    ]  # fmt: skip


# --- The voice check: text the voice can't say is found before anything is voiced ----------

_ANALECTS = (  # 論語 (the Analects), public domain
    "學而時習之，不亦說乎？有朋自遠方來，不亦樂乎？人不知而不慍，不亦君子乎？",
    "巧言令色，鮮矣仁！",
)


def _one_chapter(language: str | None, *paragraphs: str, title: str = "Chapter One") -> Book:
    return Book(title="Test", authors=(), language=language, chapters=(Chapter(title, paragraphs),))


def test_a_book_mostly_in_a_script_the_voice_cant_read_is_refused() -> None:
    book = _one_chapter("zh", *_ANALECTS, title="學而第一")

    with pytest.raises(UnreadableTextError) as error:
        plan_chunks(book, 200, voice="af_heart")

    assert str(error.value) == (
        "this book (Chinese, zh) is mostly Chinese characters (Han), but the voice af_heart "
        "reads American English, so it can't read the words: they'd come out as letter names "
        "or noise. The Mandarin Chinese voices read it (see `tomecast voices`)."
    )
    assert isinstance(error.value, MissingAudioError)  # what the window already catches


_MANDARIN = "The Mandarin Chinese voices read it (see `tomecast voices`)."


@pytest.mark.parametrize(
    ("language", "others"),
    [
        ("zh", _MANDARIN),
        # Written in Chinese characters too, but not Chinese: not sent to the Chinese voices.
        ("ja", "No voice reads Japanese yet."),
        (None, _MANDARIN),  # it doesn't say: the voices that read the script
        ("en", _MANDARIN),  # its tag is wrong: English isn't written in Chinese characters
        ("ko", _MANDARIN),  # no Korean voice, and Korean isn't known here
    ],
)
def test_a_refused_book_is_pointed_to_the_voices_for_its_own_language(
    language: str | None, others: str
) -> None:
    book = _one_chapter(language, *_ANALECTS, title="學而第一")

    with pytest.raises(UnreadableTextError) as error:
        plan_chunks(book, 200, voice="af_heart")

    assert str(error.value).endswith(f"letter names or noise. {others}")


def test_a_premium_voice_is_checked_as_the_english_voice_it_is() -> None:
    """The premium voice reads only English so far: a book mostly in another script is
    refused before its 1.8 GB download, and a Greek stretch gets the warning."""
    with pytest.raises(UnreadableTextError, match="the voice UK_George reads British English"):
        plan_chunks(_one_chapter(None, *_ANALECTS), 200, voice="UK_George")
    warnings: list[str] = []
    book = _one_chapter("en", "As Homer wrote, ἐπὶ οἴνοπα πόντον, it was dark.")
    plan_chunks(book, 200, voice="US_Emma", warn=warnings.append)
    assert warnings == [
        "“Chapter One” has Greek text that the voice US_Emma can't read, so it will come out "
        "as letter names or noise: “επι οινοπα πόντον”."
    ]


@pytest.mark.parametrize("voice", ["zf_xiaobei", "zm_yunxi", None])
def test_a_voice_that_reads_the_script_gets_every_character(voice: str | None) -> None:
    book = _one_chapter("zh", *_ANALECTS, title="學而第一")
    warnings: list[str] = []

    (chunks,) = plan_chunks(book, 200, voice=voice, warn=warnings.append)

    verify_coverage([book.chapters[0].title, *_ANALECTS], chunks)
    assert warnings == []


def test_a_latin_script_book_in_another_language_loses_no_word() -> None:
    # A French book with an English voice: read with English sounds (the CLI says so), but
    # every word is planned, as written.
    paragraphs = (
        "Où êtes-vous allés, ô mes amis ? Ça m'a coûté 5,50 € le 14 juillet.",
        "« Hélas ! » dit-il.",
    )
    book = _one_chapter("fr", *paragraphs)
    warnings: list[str] = []

    (chunks,) = plan_chunks(book, 200, voice="af_heart", warn=warnings.append)

    verify_coverage(["Chapter One", *paragraphs], chunks)
    spoken = " ".join(chunk.text for chunk in chunks)
    assert words_lost(" ".join(paragraphs), spoken) == []
    assert warnings == []


def test_stretches_the_voice_cant_read_are_kept_with_a_warning() -> None:
    quote = "ἐπὶ οἴνοπα πόντον"
    voiced = "επι οινοπα πόντον"  # the English rules make polytonic Greek plain (marks.folded)
    book = _one_chapter("en", f"As Homer wrote, {quote}, the sea was dark.",
                        "The letter α was small.", title="The Sea")  # fmt: skip
    warnings: list[str] = []

    (chunks,) = plan_chunks(book, 200, voice="af_heart", warn=warnings.append)

    assert warnings == [  # the lone alpha is said by its name, rightly, so it's not counted
        "Chapter 1, “The Sea”, has Greek text that the voice af_heart can't read, so it will "
        f"come out as letter names or noise: “{voiced}”."
    ]
    assert voiced in chunks[1].text  # kept: the warning is all
    assert "α" in chunks[2].text


# Words eSpeak reads in their own language. The Korean is article 1 of the Constitution of the
# Republic of Korea, which isn't under copyright.
_KOREAN = (
    "대한민국은 민주공화국이다. 대한민국의 주권은 국민에게 있고, 모든 권력은 국민으로부터 나온다."
)
_SAID_AS_WORDS = (
    "He bowed and said 안녕하세요 to the old man.",
    "The word नमस्ते, the Tamil வணக்கம் and the Georgian გამარჯობა all mean hello.",
)


def test_words_espeak_reads_in_their_own_language_are_kept_without_a_warning() -> None:
    """eSpeak reads a Korean, Hindi or Tamil word in that language, and the engine build takes
    its language tags out, so the word is said, with the voice's accent: no warning. A Greek
    word in the same chapter still gets one. Every word is planned either way."""
    book = _one_chapter("en", *_SAID_AS_WORDS, "And Homer: λόγος.", title="Hello")
    warnings: list[str] = []

    (chunks,) = plan_chunks(book, 200, voice="af_heart", warn=warnings.append)

    verify_coverage(["Hello", *_SAID_AS_WORDS, "And Homer: λόγος."], chunks)
    assert warnings == [
        "Chapter 1, “Hello”, has Greek text that the voice af_heart can't read, so it will come "
        "out as letter names or noise: “λόγος”."
    ]


def test_english_words_in_a_hindi_book_are_kept_without_a_warning() -> None:
    paragraphs = ("मैंने कहा hello world, और Shakespeare पढ़ा।", "यह NASA की कहानी है।")
    book = _one_chapter("hi", *paragraphs, title="पहला")
    warnings: list[str] = []

    (chunks,) = plan_chunks(book, 200, voice="hf_alpha", warn=warnings.append)

    verify_coverage(["पहला", *paragraphs], chunks)
    assert warnings == []


@pytest.mark.parametrize("voice", ["af_heart", "bf_emma", "ff_siwis", "hf_alpha"])
def test_a_book_mostly_in_a_script_espeak_reads_as_words_is_read_whole(voice: str) -> None:
    """A Korean book with a Kokoro voice that reads through eSpeak isn't refused: each word is
    read as Korean, with the voice's accent (routing's note says Kokoro doesn't speak Korean)."""
    book = _one_chapter("ko", _KOREAN, title="제1장")
    warnings: list[str] = []

    (chunks,) = plan_chunks(book, 200, voice=voice, warn=warnings.append)

    verify_coverage(["제1장", _KOREAN], chunks)
    assert warnings == []


@pytest.mark.parametrize("voice", ["UK_George", "zf_xiaobei"])
def test_voices_that_dont_read_through_espeak_still_refuse_a_korean_book(voice: str) -> None:
    """A premium voice reads text itself, and what it makes of Korean isn't measured; the
    Chinese voices' own G2P knows only Chinese characters."""
    with pytest.raises(UnreadableTextError, match="mostly Korean Hangul"):
        plan_chunks(_one_chapter("ko", _KOREAN), 200, voice=voice)


def test_a_latin_word_the_hindi_voices_spell_out_still_gets_a_warning() -> None:
    """Hindi text prep keeps transliterated Sanskrit's accents, and eSpeak's Hindi reads "ṛ"
    out by code, so "Kṛṣṇa" isn't read as English: the chapter is named, every word kept."""
    paragraphs = ("अर्जुन ने कृष्ण (Kṛṣṇa) से पूछा, और ऋग्वेद (Ṛgveda) की बात की।",)
    book = _one_chapter("hi", *paragraphs, title="पहला")
    warnings: list[str] = []

    (chunks,) = plan_chunks(book, 200, voice="hf_alpha", warn=warnings.append)

    verify_coverage(["पहला", *paragraphs], chunks)
    assert warnings == [
        "Chapter 1, “पहला”, has Latin letters that the voice hf_alpha can't read, so it will "
        "come out as letter names or noise: “Kṛṣṇa”, and 1 more place."
    ]


def test_old_georgian_in_an_english_book_still_gets_a_warning() -> None:
    paragraphs = ("The old letters ႫႺႾႤႧႠ are not the new გამარჯობა.",)
    warnings: list[str] = []

    (chunks,) = plan_chunks(
        _one_chapter("en", *paragraphs), 200, voice="af_heart", warn=warnings.append
    )

    verify_coverage(["Chapter One", *paragraphs], chunks)
    assert warnings == [
        "“Chapter One” has Georgian text that the voice af_heart can't read, so it will come "
        "out as letter names or noise: “ႫႺႾႤႧႠ”."
    ]


def test_a_book_mostly_in_words_espeak_spells_out_is_still_refused() -> None:
    """Assamese writes ৰ and ৱ in most sentences, and eSpeak spells out every letter of a
    word with one ("Bengali letter..."), though it reads other Bengali words as Bengali."""
    book = _one_chapter("as", "গুৱাহাটী অসমৰ ৰাজধানী। ভাৰতৰ উত্তৰ-পূৱ অঞ্চলত আছে।")

    with pytest.raises(UnreadableTextError, match="mostly Bengali text"):
        plan_chunks(book, 200, voice="af_heart")


_RIGVEDA = "अ॒ग्निमी॑ळे पु॒रोहि॑तं य॒ज्ञस्य॑ दे॒वमृ॒त्विज॑म् । होता॑रं रत्न॒धात॑मम् ॥"


@pytest.mark.parametrize("voice", ["af_heart", "ff_siwis"])
def test_a_word_with_a_vedic_accent_still_gets_a_warning(voice: str) -> None:
    """eSpeak spells out a word with the Vedic accents (udatta, anudatta) letter by letter,
    "Hindi a, Hindi anudatta, Hindi ga...", though it reads the same word without them."""
    paragraphs = ("The Rigveda opens with अ॒ग्निमी॑ळे पु॒रोहि॑तं, praise of Agni, the priest.",)
    warnings: list[str] = []

    (chunks,) = plan_chunks(_one_chapter("en", *paragraphs), 200, voice=voice, warn=warnings.append)

    verify_coverage(["Chapter One", *paragraphs], chunks)
    assert warnings == [
        f"“Chapter One” has Devanagari text that the voice {voice} can't read, so it will come "
        "out as letter names or noise: “अ॒ग्निमी॑ळे पु॒रोहि॑तं”."
    ]


@pytest.mark.parametrize("voice", ["af_heart", "ff_siwis"])
def test_a_book_of_accented_vedic_verse_is_still_refused(voice: str) -> None:
    with pytest.raises(UnreadableTextError, match="mostly Devanagari text"):
        plan_chunks(_one_chapter("sa", _RIGVEDA), 200, voice=voice)
    # Without the accents, eSpeak reads the words as Hindi.
    plain = "".join(c for c in _RIGVEDA if c not in "\u0951\u0952")
    plan_chunks(_one_chapter("sa", plain), 200, voice=voice)


@pytest.mark.parametrize(
    ("code", "voice", "paragraph", "quoted"),
    [
        ("fr", "ff_siwis", "La non-violence, la notion d’अहिंसा, est au cœur du jaïnisme.",
         "अहिंसा"),
        ("it", "if_sara", "Il concetto dell’अहिंसा è centrale.", "अहिंसा"),
        ("en", "af_heart", "He loved the word नमस्ते's sound.", "नमस्ते"),
        ("en", "af_heart", "Copied from a PDF: theनमस्ते greeting.", "नमस्ते"),
    ],
)  # fmt: skip
def test_a_word_that_joins_two_scripts_still_gets_a_warning(
    code: str, voice: str, paragraph: str, quoted: str
) -> None:
    """eSpeak spells out "d'अहिंसा" or "theनमस्ते" letter by letter ("D, apostrophe, Hindi a,
    Hindi ha..."), though it reads "अहिंसा" alone as Hindi: the chapter is named, every word
    kept."""
    warnings: list[str] = []

    (chunks,) = plan_chunks(_one_chapter(code, paragraph), 200, voice=voice, warn=warnings.append)

    verify_coverage(["Chapter One", paragraph], chunks)
    assert len(warnings) == 1
    assert f"has Devanagari text that the voice {voice} can't read" in warnings[0]
    assert f": “{quoted}”." in warnings[0]


@pytest.mark.parametrize(
    ("code", "voice", "paragraph", "script", "quoted"),
    [
        # eSpeak keeps the ideographic zero in the word and spells it out: "Hangul giyeok...".
        ("en", "af_heart", "The witness 김〇〇 said so.", "Hangul", "김"),
        ("fr", "ff_siwis", "Le témoin 김〇〇 a parlé.", "Hangul", "김"),
        ("hi", "hf_alpha", "गवाह 김〇〇 ने कहा।", "Hangul", "김"),
        ("en", "af_heart", "Say नमस्ते𒑒 now.", "Devanagari", "नमस्ते"),
        # A vowel syllable on its own is named ("Hangul ui"), in quotes or before "?" too.
        ("en", "bf_emma", "The possessive particle ‘의’ marks ownership.", "Hangul", "의"),
        ("es", "ef_dora", "La partícula '이' marca el sujeto.", "Hangul", "이"),
        ("fr", "ff_siwis", "Est-ce 의?", "Hangul", "의"),
        # The Hindi voices spell out "THE" in quotes too.
        ("hi", "hf_alpha", "उसने ‘THE’ लिखा।", "Latin", "THE"),
    ],
)  # fmt: skip
def test_a_word_espeak_spells_out_for_what_is_around_it_still_gets_a_warning(
    code: str, voice: str, paragraph: str, script: str, quoted: str
) -> None:
    """eSpeak reads these words alone, between spaces, but not next to a character it keeps in
    the word, nor a Hangul vowel syllable or "THE" (for the Hindi voices) with nothing else in
    its word: the chapter is named, every word kept."""
    warnings: list[str] = []

    (chunks,) = plan_chunks(_one_chapter(code, paragraph), 200, voice=voice, warn=warnings.append)

    verify_coverage(["Chapter One", paragraph], chunks)
    assert len(warnings) == 1
    assert f"has {language.script_text(script)} that the voice {voice} can't read" in warnings[0]
    assert f": “{quoted}”." in warnings[0]


def test_a_book_mostly_in_words_that_join_two_scripts_is_still_refused() -> None:
    book = _one_chapter("fr", " ".join(["d’अहिंसा l’अहिंसा d’सत्य."] * 20))

    with pytest.raises(UnreadableTextError, match="mostly Devanagari text"):
        plan_chunks(book, 200, voice="ff_siwis")


def test_english_words_the_hindi_voices_spell_out_in_capitals_get_a_warning() -> None:
    """Their eSpeak reads "THE" as "T, H, E", so a chapter that opens "NOT all that..." or
    ends "THE END" is named, every word kept. "BBC" is meant as letters: no warning."""
    paragraphs = ("मैंने कहा कि THE END लिखा था।", "BBC और NASA की खबर।")
    warnings: list[str] = []

    (chunks,) = plan_chunks(
        _one_chapter("hi", *paragraphs), 200, voice="hf_alpha", warn=warnings.append
    )

    verify_coverage(["Chapter One", *paragraphs], chunks)
    assert warnings == [
        "“Chapter One” has Latin letters that the voice hf_alpha can't read, so it will come "
        "out as letter names or noise: “THE”."
    ]


def test_accented_vedic_verse_gets_a_warning_with_a_hindi_voice_but_isnt_refused() -> None:
    """The Hindi voices read Devanagari themselves, but their eSpeak spells out a word with a
    Vedic accent all the same ("a, anudatta, ga, halant..."). Every word is kept."""
    warnings: list[str] = []

    (chunks,) = plan_chunks(
        _one_chapter("sa", _RIGVEDA), 200, voice="hf_alpha", warn=warnings.append
    )

    verify_coverage(["Chapter One", _RIGVEDA], chunks)
    assert len(warnings) == 1
    assert "has Devanagari text that the voice hf_alpha can't read" in warnings[0]


def test_without_the_engine_builds_tag_fix_the_old_warnings_come_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A build that leaves eSpeak's language tags in says their letters around each word."""
    monkeypatch.setattr(language, "AUDIOCPP_STRIPS_LANGUAGE_TAGS", False)
    warnings: list[str] = []
    plan_chunks(_one_chapter("en", _SAID_AS_WORDS[0]), 200, voice="af_heart", warn=warnings.append)
    assert warnings == [
        "“Chapter One” has Korean Hangul that the voice af_heart can't read, so it will come out "
        "as letter names or noise: “안녕하세요”."
    ]
    with pytest.raises(UnreadableTextError, match="mostly Korean Hangul"):
        plan_chunks(_one_chapter("ko", _KOREAN), 200, voice="af_heart")


def test_without_a_place_to_send_them_the_warnings_are_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    book = _one_chapter("en", "He wrote “שָׁלוֹם עֲלֵיכֶם” on the wall, and left.")
    with caplog.at_level("WARNING", logger="tomecast.convert"):
        plan_chunks(book, 200, voice="bf_emma")
    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert "has Hebrew text that the voice bf_emma can't read" in record.getMessage()


def test_after_ten_chapters_the_rest_are_counted_in_one_warning() -> None:
    line = "The old man said ἐπὶ οἴνοπα πόντον and smiled at the sea."
    book = Book(
        title="Test",
        authors=(),
        language="en",
        chapters=tuple(Chapter(f"Part {n}", (line,)) for n in range(1, 13)),
    )
    warnings: list[str] = []

    plan_chunks(book, 200, voice="af_heart", warn=warnings.append)

    assert len(warnings) == 11
    assert warnings[0].startswith("Chapter 1, “Part 1”, has Greek text")
    assert warnings[9].startswith("Chapter 10, “Part 10”, has Greek text")
    assert warnings[10] == "2 more chapters have text the voice af_heart can't read too."


@pytest.mark.parametrize("voice", ["af_heart", "ff_siwis", None])
def test_a_piece_the_voice_has_no_sound_for_is_refused_by_name(voice: str | None) -> None:
    # Cherokee: eSpeak NG has no sound for any of it, so Kokoro would get no phonemes and the
    # book would stop at this piece, hours in.
    book = _one_chapter("en", "It began.", "ᏣᎳᎩ", "It ended.")
    with pytest.raises(UnreadableTextError, match=r"nothing to say for c000-p0002-s000-k00 \("):
        plan_chunks(book, 200, voice=voice)


def test_a_piece_with_no_sound_stops_the_conversion_before_any_voicing(tmp_path: Path) -> None:
    engine = FakeEngine()
    book = _one_chapter("en", "It began.", "ᏣᎳᎩ", "It ended.")
    with pytest.raises(UnreadableTextError, match="c000-p0002-s000-k00"):
        convert_book(book, engine, tmp_path / "book.m4b", workdir=tmp_path / "work")
    assert engine.texts == []
    assert not (tmp_path / "book.m4b").exists()


@pytest.mark.parametrize(
    ("language", "voice", "refused"),
    [
        ("en", None, False),  # the English rules say "one"
        ("fr", None, True),  # as written: eSpeak has no sound for ①
        ("fr", "ff_siwis", True),
    ],
)
def test_a_circled_number_is_said_or_refused(
    language: str, voice: str | None, refused: bool
) -> None:
    book = _one_chapter(language, "It began.", "①", "It ended.")
    if refused:
        with pytest.raises(UnreadableTextError, match="c000-p0002-s000-k00"):
            plan_chunks(book, 200, voice=voice)
    else:
        (chunks,) = plan_chunks(book, 200, voice=voice)
        assert chunks[2].text == "one"


def test_the_letters_a_voice_has_no_sound_for_depend_on_its_language() -> None:
    # Devanagari digits: the Hindi voices say them, the English ones say nothing.
    hindi = _one_chapter("hi", "भारत १९४७ में स्वतंत्र हुआ।", "१९४७", title="इतिहास")
    (chunks,) = plan_chunks(hindi, 200, voice="hf_alpha")
    assert chunks[2].text == "१९४७"
    with pytest.raises(UnreadableTextError, match="c000-p0002-s000-k00"):
        plan_chunks(_one_chapter("hi", "It began.", "१९४७"), 200, voice="af_heart")


def test_every_rare_chinese_character_is_left_out_by_the_chinese_voices_and_said_so() -> None:
    """audio.cpp's Chinese G2P knows only U+4E00 to U+9FFF: Extension A, B and on and the
    compatibility ideographs pass through without a sound. A piece made only of them is
    refused by its ID, and a chapter with some gets the warning."""
    with pytest.raises(UnreadableTextError, match="c000-p0003-s000-k00"):
        plan_chunks(_one_chapter("zh", *_ANALECTS, "\U00020000\U0002a6a5"), 200, voice="zf_xiaobei")
    warnings: list[str] = []
    book = _one_chapter("zh", "天\U00020000地，豈﨎也。", title="第一")
    (chunks,) = plan_chunks(book, 200, voice="zf_xiaobei", warn=warnings.append)
    verify_coverage(["第一", "天\U00020000地，豈﨎也。"], chunks)  # still in the plan
    assert warnings == [
        "Chapter 1, “第一”, has rare Chinese characters (outside the main CJK block) that the "
        "voice zf_xiaobei has no sound for, so it will be left out: “\U00020000”, and 1 more "
        "place."
    ]
