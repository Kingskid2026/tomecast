"""Turn a :class:`~tomecast.book.Book` into an audiobook file.

This is the second half of the "every sentence gets spoken" guarantee (the first is
:mod:`tomecast.chunking`): every chunk must come back from the voice engine with real audio of
a believable length, or it's retried, and if it still fails, conversion stops with an error
naming the exact text. A book is never packaged with a hole in it.

Chunk audio is kept in a work folder under a name that includes a hash of the chunk's text,
so an interrupted conversion can be resumed: audio that still matches its text and passes
the checks is reused, and anything else is voiced again.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import logging
import re
import shutil
import tempfile
import threading
import unicodedata
import wave
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from tomecast import language
from tomecast.audio import concatenate_wavs, read_wav, wav_info, write_silence
from tomecast.book import Book
from tomecast.chunking import Boundary, Chunk, chunk_paragraphs
from tomecast.packaging import (
    AudiobookInfo,
    ChapterAudio,
    PackagedChapter,
    cover_problem,
    write_m4b,
    write_mp3s,
)
from tomecast.textprep import TextPrep, titled_by_letter, titled_by_number

# Seconds of silence after each kind of chunk.
GAP_AFTER = {Boundary.PART: 0.1, Boundary.SENTENCE: 0.3, Boundary.PARAGRAPH: 0.6}
GAP_AFTER_TITLE = 1.0
GAP_AFTER_CHAPTER = 1.5
# Text with no letters or digits (a ``* * *`` scene break) becomes this much silence.
SCENE_BREAK_SECONDS = 0.8

# Even very fast narration stays well under this, so shorter audio means text was cut off.
MAX_CHARS_PER_SECOND = 40.0
# In a text's length for that, a stretch with no letter or digit in it counts as at most this
# many characters: a row of marks (a blank to fill in, dot leaders) makes no sound. Ordinary
# punctuation is shorter, a spaced ellipsis too, so ordinary text is counted whole.
_LONGEST_GAP = 8
_LONG_GAP = re.compile(rf"[\W_]{{{_LONGEST_GAP + 1},}}")
# Audio quieter than this (as a fraction of full scale) counts as silence.
SILENCE_LEVEL = 0.01


class VoiceEngine(Protocol):
    """Anything that can turn a short piece of text into a mono 16-bit WAV file."""

    @property
    def label(self) -> str:
        """How the narrator is credited in the audiobook, e.g. ``Kokoro (af_heart)``."""
        ...

    @property
    def max_chars(self) -> int:
        """The longest text the engine reliably voices in one call."""
        ...

    @property
    def sample_rate(self) -> int:
        """The sample rate of the WAV files the engine writes."""
        ...

    def synthesize(self, text: str, output: Path) -> None:
        """Write ``text`` as speech to ``output`` (mono, 16-bit PCM WAV)."""
        ...


# The listen-back check, for a voice that needs one (:mod:`tomecast.listen_back`): (the chunk's
# ID, its text, a way to voice any text into a new WAV) -> the WAVs that make up the chunk, in
# reading order, which are joined. It runs in the conversion loop, not inside the engine, and
# when nothing fixes a chunk it raises MissingAudioError (spoken_check's WordsSkippedError),
# which isn't retried here: the check has already run its whole retry plan.
CheckedVoicing = Callable[[str, str, Callable[[str], Path]], Sequence[Path]]
# The short silence between the pieces of a chunk the check had to voice in parts, the same as
# the engine's own split for audio.cpp's phoneme limit.
PIECE_GAP_SECONDS = 0.05


class MissingAudioError(RuntimeError):
    """Raised when a chunk still has no usable audio after retrying."""


class UnreadableTextError(MissingAudioError):
    """Raised by :func:`plan_chunks`, before anything is downloaded or voiced, for text the
    voice can't say: a piece whose letters it has no sound for at all, or a book mostly in a
    script the voice can't read. Without this the engine would fail on that piece hours into
    the book, or read the whole book as letter names."""


class ConversionCancelled(Exception):
    """Raised inside :func:`convert_book` when its :class:`ConversionControl` is cancelled.

    Everything voiced so far stays in the work folder, so the conversion can be resumed.
    """


class ConversionControl:
    """Pause, resume and cancel a running conversion from another thread (the window).

    :func:`convert_book` checks it before each chunk and once more just before packaging:
    while paused it waits, and once cancelled it raises :class:`ConversionCancelled`.

    Cancel doesn't wait for the chunk being voiced: :func:`convert_book` registers the
    engine's ``abort`` (:meth:`abort_on_cancel`), and :meth:`cancel` calls it, so a request
    that could run for many minutes on a slow CPU stops at once. What the engine raises then
    comes out as :class:`ConversionCancelled`, never as an engine failure, and the chunk that
    was cut off is voiced again on the next run. Pause still waits for the chunk being voiced:
    it finishes, and the conversion holds before the next one.

    Packaging itself can't be stopped: once it has begun (:meth:`commit`), :meth:`cancel` and
    :meth:`pause` do nothing and say so.
    """

    def __init__(self) -> None:
        self._running = threading.Event()
        self._running.set()
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._committed = False
        self._aborts: list[Callable[[], None]] = []  # see abort_on_cancel

    @property
    def paused(self) -> bool:
        return not self._running.is_set()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    @property
    def committed(self) -> bool:
        """True once packaging has begun, which can no longer be paused or cancelled."""
        return self._committed

    def pause(self) -> bool:
        """Pause before the next chunk. Returns False (doing nothing) once packaging began."""
        with self._lock:
            if self._committed:
                return False
            self._running.clear()
            return True

    def resume(self) -> None:
        self._running.set()

    def cancel(self) -> bool:
        """Stop the conversion. Returns False (doing nothing) once packaging began, because
        the audiobook is then written regardless."""
        with self._lock:
            if self._committed:
                return False
            self._cancelled.set()
            self._running.set()  # wake a paused conversion so it can stop
            aborts = list(self._aborts)
        for abort in aborts:  # outside the lock: an abort may take a moment
            _abort_quietly(abort)
        return True

    @contextlib.contextmanager
    def abort_on_cancel(self, abort: Callable[[], None] | None) -> Iterator[None]:
        """While in this block, :meth:`cancel` also calls ``abort``, which stops the work in
        flight (an engine's request, say) from any thread. If the conversion is cancelled
        already, ``abort`` is called at once. ``None`` does nothing, for an engine that can't
        be stopped that way."""
        if abort is None:
            yield
            return
        with self._lock:
            self._aborts.append(abort)
            cancelled = self._cancelled.is_set()
        try:
            if cancelled:
                _abort_quietly(abort)
            yield
        finally:
            with self._lock:
                self._aborts.remove(abort)

    def commit(self) -> None:
        """Called by :func:`convert_book` right after its last checkpoint, as packaging
        begins: from here on the book is written, so cancelling is refused rather than
        reported as a stop that never happened. Raises if cancelled in the meantime."""
        with self._lock:
            if self._cancelled.is_set():
                raise ConversionCancelled
            self._committed = True

    def checkpoint(self) -> None:
        """Wait while paused; raise :class:`ConversionCancelled` once cancelled."""
        self._running.wait()
        if self._cancelled.is_set():
            raise ConversionCancelled


def _abort_quietly(abort: Callable[[], None]) -> None:
    """Call an abort hook from :meth:`ConversionControl.cancel`. It runs on the window's
    thread, so a hook that fails is logged, not raised: the conversion still stops at its next
    checkpoint."""
    try:
        abort()
    except Exception:
        _log.exception("stopping the work in flight failed")


def abort_of(thing: object) -> Callable[[], None] | None:
    """``thing.abort``, if it has one (a voice engine, or the listen-back check): what
    :meth:`ConversionControl.abort_on_cancel` takes. Test fakes may have none."""
    abort = getattr(thing, "abort", None)
    return abort if callable(abort) else None


@dataclass(frozen=True, slots=True)
class ConversionProgress:
    """Passed to the progress callback: once at the start, after every chunk, and once
    more when packaging begins. ``chapter_index`` counts the chapters being voiced (the
    selected ones), not the whole book."""

    chunks_done: int
    chunks_total: int
    chapter_index: int
    chapter_count: int
    now_speaking: str = ""  # the text being voiced next ("" once all of it is voiced)
    audio_seconds: float = 0.0  # length of the audio made so far
    stage: Literal["voicing", "packaging"] = "voicing"
    # Of ``chunks_done``, how many an earlier run had already made (reused, so not voiced
    # now): a speed or time left measured on this run leaves them out.
    chunks_reused: int = 0


ProgressCallback = Callable[[ConversionProgress], None]


@dataclass(frozen=True, slots=True)
class ConversionResult:
    """What :func:`convert_book` made: the chapters, and anything the user should know."""

    chapters: list[PackagedChapter]
    reused_chunks: int
    warnings: tuple[str, ...]
    output: Path  # the audiobook file, or the MP3 folder (not ``output`` if that name was taken)


def select_chapters(book: Book, chapters: Sequence[int] | None) -> list[int]:
    """The indices into ``book.chapters`` to voice, in book order (``None`` means all)."""
    if chapters is None:
        return list(range(len(book.chapters)))
    bad = [i for i in chapters if not 0 <= i < len(book.chapters)]
    if bad:
        raise ValueError(f"no such chapter index {bad[0]} (the book has {len(book.chapters)})")
    return sorted(set(chapters))


def plan_chunks(
    book: Book,
    max_chars: int,
    chapters: Sequence[int] | None = None,
    prep: TextPrep | None = None,
    voice: str | None = None,
    warn: Callable[[str], None] | None = None,
) -> list[list[Chunk]]:
    """Chunk the chapters of ``book`` (title first), one list per chapter.

    ``chapters`` picks which ones, by index into ``book.chapters`` (``None``: all). Chunk
    IDs always carry the chapter's index in the *whole* book, so the same chapter has the
    same chunk IDs (and so reusable audio) however the others are ticked.

    This is the one place text prep happens: every paragraph goes through ``prep`` (numbers,
    abbreviations, pronunciation fixes) just before chunking. Without a ``prep``, the book's
    own language rules are used and no pronunciation lists.

    The text is then checked against the voice (:func:`check_voice`): a piece the voice has
    no sound for, or with ``voice`` given, a book mostly in a script it can't read, raises
    :class:`UnreadableTextError`. Stretches of such a script in a book it can read are kept,
    and each chapter that has them gets a warning, passed to ``warn`` (by default, logged).
    """
    prep = prep or TextPrep.for_language(book.language)
    by_letter = titled_by_letter(book.chapters)
    by_number = titled_by_number(book.chapters)
    selected = select_chapters(book, chapters)
    plan = [
        chunk_paragraphs(
            index,
            prep.chapter(book.chapters[index], by_letter=by_letter, by_number=by_number),
            max_chars,
        )
        for index in selected
    ]
    for warning in check_voice(book, selected, plan, voice):
        (warn or _log_warning)(warning)
    return plan


_log = logging.getLogger(__name__)
# Warnings about text a voice can't read, after this many chapters, are summed up in one.
MAX_SCRIPT_WARNINGS = 10


def _log_warning(message: str) -> None:
    _log.warning("%s", message)


def check_voice(
    book: Book, selected: Sequence[int], plan: Sequence[Sequence[Chunk]], voice: str | None
) -> list[str]:
    """Check the planned text against the voice that will read it, before anything is voiced,
    and return warnings for the user. ``voice`` is the voice the book is read in once it's
    routed (:func:`tomecast.voices.route`), not always the one chosen: a premium voice gives
    a book in another language to a Kokoro voice. ``selected`` are the chapters of ``plan``,
    by index into ``book.chapters``.

    Every piece must have something the voice can say: a piece whose letters are all ones
    eSpeak NG has no sound for (Cherokee, a circled number in a book without English rules)
    raises :class:`UnreadableTextError`, naming the piece, rather than stopping the book
    there hours in. Without a ``voice`` only the letters no voice has a sound for count.

    With a ``voice``, a book mostly in a script the voice can't read (Chinese characters for
    an English voice) is refused too: it would come out as letter names or noise. In a book it
    can read, every word is still kept, and a warning names each chapter with stretches of
    such a script (a Greek quotation in an English book), and the script. A script whose words
    the voice's eSpeak reads in their own language (a Korean word in an English book, an
    English one in a Hindi book) isn't one of them (:func:`tomecast.language.garbles`), but a
    word with one of its letters that eSpeak spells out still is ("Kṛṣṇa" in a Hindi book,
    :func:`tomecast.language.spelled_out`), and so is one with a mark it spells out (the Vedic
    accents of "अ॒ग्निमी॑ळे" in an English book).
    """
    reading = language.voice_language(voice) if voice is not None else None
    for chunks in plan:
        for chunk in chunks:
            if chunk.speakable and language.has_no_sound(chunk.text, reading):
                raise UnreadableTextError(
                    f"the voice has nothing to say for {chunk.id} ({chunk.text[:80]!r}): it "
                    "has no sound for any of its letters. Add a pronunciation fix for it (see "
                    "the README), or take it out of the book"
                )
    if voice is None or reading is None:
        return []

    espeak = language.reads_through_espeak(voice)
    whole = " ".join(c.text for chunks in plan for c in chunks)
    counts = language.script_counts(whole)
    unreadable = language.unreadable_counts(whole, reading, espeak=espeak)
    if unreadable and unreadable.total() * 2 > counts.total():
        raise UnreadableTextError(_unreadable_book(book, voice, unreadable.most_common(1)[0][0]))

    warnings: list[tuple[int, str]] = []  # (chapter, warning)
    for index, chunks in zip(selected, plan, strict=True):
        text = " ".join(chunk.text for chunk in chunks)
        runs = language.unreadable_runs(text, reading, espeak=espeak)
        by_script: dict[str, list[str]] = {}
        for run in runs:
            by_script.setdefault(run.script, []).append(run.text)
        for script, texts in by_script.items():
            warning = _unreadable_runs(book, index, voice, script, texts, reading)
            warnings.append((index, warning))
    said = [warning for _, warning in warnings[:MAX_SCRIPT_WARNINGS]]
    if rest := {index for index, _ in warnings[MAX_SCRIPT_WARNINGS:]}:
        chapters = f"{len(rest)} more {'chapter has' if len(rest) == 1 else 'chapters have'}"
        said.append(f"{chapters} text the voice {voice} can't read too.")
    return said


def _unreadable_book(book: Book, voice: str, script: str) -> str:
    """Why a book mostly in ``script`` can't be read by ``voice``."""
    code = language.normalize_language(book.language)
    said = f" ({language.language_name(code)}, {code})" if code else ""
    readers = [other for other in language.LANGUAGE_NAMES if language.reads(other, script)]
    if code is not None and script in language.written_in(code):
        readers = [code]  # the book's own language's voices, if there are any
    if voices := language.voices_for(*readers):
        others = f"{voices[0].upper()}{voices[1:]} read it (see `tomecast voices`)."
    elif code is not None and readers == [code]:
        others = f"No voice reads {language.language_name(code)} yet."
    else:
        others = f"No voice reads {language.script_text(script)} yet."
    return (
        f"this book{said} is mostly {language.script_text(script)}, but the voice {voice} "
        f"reads {language.voice_reads(voice)}, so it can't read the words: they'd come out "
        f"as letter names or noise. {others}"
    )


def _unreadable_runs(
    book: Book, index: int, voice: str, script: str, texts: list[str], reading: str
) -> str:
    """The warning for a chapter with stretches of ``script`` that ``voice`` can't read."""
    title = book.chapters[index].title
    if not title:
        chapter = f"Chapter {index + 1}"
    elif title.casefold().startswith("chapter"):  # not "Chapter 1, “Chapter 1”,"
        chapter = f"“{title}”"
    else:
        chapter = f"Chapter {index + 1}, “{title}”,"
    first = texts[0] if len(texts[0]) <= 60 else texts[0][:59].rstrip() + "…"
    more = len(texts) - 1
    places = f", and {more} more {'place' if more == 1 else 'places'}" if more else ""
    if all(language.has_no_sound(text, reading) for text in texts):
        problem = "has no sound for, so it will be left out"
    else:
        problem = "can't read, so it will come out as letter names or noise"
    return (
        f"{chapter} has {language.script_text(script)} that the voice {voice} {problem}: "
        f"“{first}”{places}."
    )


def convert_book(
    book: Book,
    engine: VoiceEngine,
    output: Path,
    *,
    workdir: Path,
    progress: ProgressCallback | None = None,
    control: ConversionControl | None = None,
    retries: int = 1,
    chapters: Sequence[int] | None = None,
    overwrite: bool = True,
    rename: bool = True,
    format: Literal["m4b", "mp3"] = "m4b",
    prep: TextPrep | None = None,
    checked: CheckedVoicing | None = None,
) -> ConversionResult:
    """Voice ``book`` with ``engine`` and write an M4B audiobook to ``output``.

    Chunk audio is written to ``workdir``. Running again with the same ``workdir`` after an
    interruption reuses the chunks that were already voiced. ``control`` lets another thread
    pause, resume or cancel the conversion between chunks (and just before packaging). A
    cancel also stops the chunk being voiced at once, through the engine's ``abort`` (and the
    listen-back check's), if it has one: see :class:`ConversionControl`.

    ``chapters`` are the indices into ``book.chapters`` to voice (``None``: all). Chunk IDs
    keep each chapter's index in the whole book, so a run with some chapters unticked reuses
    the audio of a run with all of them, and the audiobook holds only the chosen chapters,
    in book order.

    ``prep`` is the text prep (see :func:`plan_chunks`); the default is the book's language
    rules without pronunciation lists.

    ``overwrite=False`` never replaces an existing file: if ``output`` is taken, even by a
    file that appeared while voicing, the book is written to "name (2).m4b" and so on. The
    path used is in the result. With ``rename=False`` as well, a taken ``output`` raises
    :class:`~tomecast.packaging.OutputExistsError` instead (the voiced chunks stay in
    ``workdir``, so a run with another name or ``overwrite=True`` reuses them).

    ``format="mp3"`` writes a folder of MP3 files, one per chapter, at ``output`` (which is
    then the folder's name) instead of an M4B file. Everything else is the same.

    ``checked`` voices each chunk through the listen-back check (:data:`CheckedVoicing`), for
    a voice that needs one (:class:`tomecast.listen_back.SpokenTextCheck`).
    """
    warnings = list(book.warnings)  # what the reader couldn't read: a damaged page, say
    cover = book.cover
    problem = cover_problem(cover) if cover is not None else None
    if problem is not None:  # "damaged", or "too large (12000 by 12000 pixels)"
        warnings.append(f"The book's cover image is {problem}, so the audiobook has no cover.")
        cover = None

    voice_speed = getattr(engine, "voice_speed", 1.0)  # test fakes may not have one
    selected = select_chapters(book, chapters)
    plan = plan_chunks(book, engine.max_chars, selected, prep)
    total = sum(len(chunks) for chunks in plan)
    chunk_dir = workdir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    # Pieces Kokoro made before the premium voice had voiced any (see _is_reusable), which the
    # premium voice reads again. They're deleted once it has voiced a piece, so a later run
    # doesn't take them for a takeover, and not before: if the card fails again, Kokoro picks
    # them up.
    starting_over = bool(_pieces_below(chunk_dir, engine.sample_rate))

    queue = [chunk for chunks in plan for chunk in chunks]
    chapter_count = len(selected)

    def report(done: int, chapter_index: int, seconds: float, stage: str = "voicing") -> None:
        if progress:
            upcoming = queue[done].text if done < total else ""
            progress(
                ConversionProgress(
                    done, total, chapter_index, chapter_count, upcoming, seconds,
                    "packaging" if stage == "packaging" else "voicing", reused,
                )
            )  # fmt: skip

    def cancelled() -> bool:
        return control is not None and control.cancelled

    audio: list[ChapterAudio] = []
    done = reused = 0
    audio_seconds = 0.0
    report(0, next((i for i, chunks in enumerate(plan) if chunks), 0), 0.0)
    with contextlib.ExitStack() as stops:
        if control:
            # Cancel stops the engine's request in flight (and the listen-back check's), so
            # it never waits for a chunk that can take many minutes on a slow CPU.
            stops.enter_context(control.abort_on_cancel(abort_of(engine)))
            stops.enter_context(control.abort_on_cancel(abort_of(checked)))
        for chapter_index, (book_index, chunks) in enumerate(zip(selected, plan, strict=True)):
            chapter = book.chapters[book_index]
            if not chunks:
                continue
            segments: list[Path] = []
            gaps: list[float] = []
            for position, chunk in enumerate(chunks):
                if control:
                    control.checkpoint()
                wav = chunk_dir / _chunk_file_name(chunk)
                if _is_reusable(wav, chunk, voice_speed, engine.sample_rate):
                    reused += 1
                elif chunk.speakable:
                    try:
                        _voice_chunk(engine, chunk, wav, retries, voice_speed, checked, cancelled)
                    except ConversionCancelled:
                        raise
                    except Exception as error:
                        # Whatever the engine raised once Cancel stopped it (its request cut
                        # off, the engine killed) is the stop, not a failure: no retry, no
                        # rollback, no "the card failed". The chunk is voiced again next time.
                        if cancelled():
                            raise ConversionCancelled from error
                        raise
                    if starting_over:  # none is below it if Kokoro has just taken over again
                        for old in _pieces_below(chunk_dir, engine.sample_rate):
                            old.unlink(missing_ok=True)
                        starting_over = False
                else:
                    partial = wav.with_name(wav.name + ".partial")
                    write_silence(partial, SCENE_BREAK_SECONDS, engine.sample_rate)
                    partial.replace(wav)
                segments.append(wav)
                is_last = position == len(chunks) - 1
                gaps.append(_gap_after(chunk, is_title=bool(chapter.title), is_last=is_last))
                done += 1
                audio_seconds += wav_info(wav).seconds
                report(done, chapter_index, audio_seconds)
            audio.append(ChapterAudio(chapter.title, tuple(segments), tuple(gaps)))

    # The last chance to stop: once packaging starts the book is written, so a cancel that
    # comes later is refused (see ConversionControl.commit) instead of being reported as a stop.
    if control:
        control.checkpoint()
        control.commit()
    report(done, max(0, chapter_count - 1), audio_seconds, stage="packaging")

    info = AudiobookInfo(
        title=book.title,
        authors=book.authors,
        narrator=engine.label,
        language=book.language,
        cover=cover,
    )
    tempo = getattr(engine, "tempo", 1.0)
    write = write_mp3s if format == "mp3" else write_m4b
    packaged = write(
        audio, info, output, workdir=workdir, overwrite=overwrite, rename=rename, tempo=tempo
    )
    return ConversionResult(packaged.chapters, reused, tuple(warnings), packaged.output)


def _chunk_file_name(chunk: Chunk) -> str:
    """The chunk's ID plus a hash of its text, so stale audio is never reused for new text."""
    digest = hashlib.sha256(chunk.text.encode()).hexdigest()[:12]
    return f"{chunk.id}-{digest}.wav"


def _is_reusable(wav: Path, chunk: Chunk, speed: float, sample_rate: int) -> bool:
    """True if a previous run already made good audio for exactly this chunk. It gets the
    same checks as new audio (a scene break's silence is checked to be whole), because a
    power cut or a system crash can leave a file with its name on disk but not all its data:
    anything that fails them is made again rather than reused.

    Speech at a lower rate than the engine's isn't its own: Kokoro made it when the premium
    voice's card failed before anything was voiced. The premium voice reads it again, so the
    book doesn't change voice partway. The other way round, a higher rate (the premium voice's
    pieces, once Kokoro has taken over), is reused."""
    if not wav.is_file():
        return False
    if not chunk.speakable:
        return _is_whole_silence(wav, sample_rate)
    if audio_problem(wav, chunk.text, speed):
        return False
    return wav_info(wav).sample_rate >= sample_rate


def _pieces_below(chunk_dir: Path, sample_rate: int) -> list[Path]:
    """The pieces in ``chunk_dir`` at a lower sample rate than ``sample_rate``."""
    found = []
    for wav in chunk_dir.glob("*.wav"):
        with contextlib.suppress(wave.Error, EOFError, OSError, ValueError):
            if wav_info(wav).sample_rate < sample_rate:
                found.append(wav)
    return found


def _is_whole_silence(wav: Path, sample_rate: int) -> bool:
    """True if ``wav`` is a readable mono 16-bit WAV at ``sample_rate`` holding every frame
    its header says it has (what :func:`convert_book` writes for a scene break)."""
    try:
        info = wav_info(wav)
        if (info.channels, info.sample_width, info.sample_rate) != (1, 2, sample_rate):
            return False
        return 0 < info.frames <= read_wav(wav).frames
    except (wave.Error, EOFError, OSError, ValueError):
        return False


def _gap_after(chunk: Chunk, *, is_title: bool, is_last: bool) -> float:
    if is_last:
        return GAP_AFTER_CHAPTER
    if is_title and chunk.paragraph == 0 and chunk.boundary is Boundary.PARAGRAPH:
        return GAP_AFTER_TITLE
    return GAP_AFTER[chunk.boundary]


def _voice_chunk(
    engine: VoiceEngine,
    chunk: Chunk,
    wav: Path,
    retries: int,
    speed: float = 1.0,
    checked: CheckedVoicing | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> None:
    """Voice ``chunk`` into ``wav`` (through the listen-back check ``checked``, if given). The
    file only appears once its audio, all of it, passed the checks, so a resumed run never
    picks up half a chunk. Once ``cancelled`` says so, a failed try isn't tried again: the
    engine was stopped on purpose, and :class:`ConversionCancelled` is raised. Nor is one whose
    error says it isn't ``worth_retrying``: the engine gave the piece its second try itself,
    and each can take many minutes
    (:class:`~tomecast.engines.audiocpp.EngineTooSlow`)."""
    partial = wav.with_name(wav.name + ".partial")
    problem = ""
    failure: RuntimeError | None = None  # the engine's own error, kept as the cause
    for _attempt in range(retries + 1):
        partial.unlink(missing_ok=True)
        if failure is not None and cancelled is not None and cancelled():
            raise ConversionCancelled from failure
        try:
            if checked is None:
                engine.synthesize(chunk.text, partial)
            else:
                _voice_checked(engine, chunk, partial, checked)
        except MissingAudioError:
            partial.unlink(missing_ok=True)
            raise  # the listen-back check's verdict, after its whole retry plan
        except RuntimeError as error:
            problem, failure = str(error), error
            if not getattr(error, "worth_retrying", True):
                break
            continue
        except BaseException:  # stopped (Cancel, Ctrl-C): no half-made file is left behind
            partial.unlink(missing_ok=True)
            raise
        problem, failure = audio_problem(partial, chunk.text, speed), None
        if not problem:
            partial.replace(wav)
            return
    partial.unlink(missing_ok=True)
    message = f"no usable audio for {chunk.id} ({chunk.text[:80]!r}): {problem}"
    raise MissingAudioError(message) from failure


def _voice_checked(
    engine: VoiceEngine, chunk: Chunk, output: Path, checked: CheckedVoicing
) -> None:
    """Voice ``chunk`` through the listen-back check into ``output``: its pieces, in reading
    order, joined with a short gap. Every piece is a new file in a private folder next to
    ``output``, removed afterwards."""
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".checked-") as folder:
        numbers = itertools.count()

        def voice(text: str) -> Path:
            piece = Path(folder) / f"{next(numbers)}.wav"
            engine.synthesize(text, piece)
            return piece

        pieces = list(checked(chunk.id, chunk.text, voice))
        if not pieces:
            raise MissingAudioError(f"no audio for {chunk.id} ({chunk.text[:80]!r})")
        if len(pieces) == 1:
            shutil.copyfile(pieces[0], output)
        else:
            concatenate_wavs(pieces, output, gap_seconds=PIECE_GAP_SECONDS)


def _characters_said(text: str) -> int:
    """How many characters of ``text`` its audio must be long enough for: all of them, but for
    long rows of marks (:data:`_LONGEST_GAP`), and none if it has no letter or digit. An accent
    written apart from its letter isn't counted again."""
    if not any(character.isalnum() for character in text):
        return 0
    composed = unicodedata.normalize("NFC", text)
    return min(len(text), len(_LONG_GAP.sub(" " * _LONGEST_GAP, composed)))


def audio_problem(wav: Path, text: str, speed: float = 1.0) -> str:
    """Describe what's wrong with ``wav`` as audio for ``text``, or return "" if it's fine.

    ``speed`` is how fast the voice was asked to speak: faster narration is allowed to be
    proportionally shorter. Slower than 1.0 gets no extra allowance, so the check never
    weakens below its strength at normal speed.

    A long row of marks (a blank to fill in, dot leaders, empty table cells) makes no sound, so
    it hardly counts (:func:`_characters_said`). Text with no letter or digit at all has no
    shortest length: its audio only has to be whole and not silent.

    The file is read to its end, so one holding fewer frames than its header says (cut
    short, by a power cut say) fails too: packaging needs every frame the header promises."""
    if not wav.is_file():
        return "the engine wrote no file"
    try:
        info = wav_info(wav)
    except (wave.Error, EOFError, OSError) as error:
        return f"not a valid WAV file ({error})"
    if info.channels != 1 or info.sample_width != 2:
        return "expected mono 16-bit audio"
    if info.frames == 0:
        return "the audio is empty"
    characters = _characters_said(text)
    if info.seconds < characters / MAX_CHARS_PER_SECOND / max(1.0, speed):
        return f"only {info.seconds:.2f}s of audio for {characters} characters (text was cut off?)"
    try:
        data = read_wav(wav)
    except (wave.Error, EOFError, OSError) as error:
        return f"the audio can't be read ({error})"
    if data.frames < info.frames:
        # The header can't be trusted for the length: packaging needs every frame it promises.
        return (
            f"the file holds {data.frames} of the {info.frames} frames its header says "
            "(it was cut short)"
        )
    if data.peak < SILENCE_LEVEL:
        return "the audio is silent"
    return ""
