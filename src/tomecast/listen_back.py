"""The listen-back check during a conversion (docs/architecture.md, "Core guarantee", point 5).

:mod:`tomecast.spoken_check` decides whether a chunk's audio has every word; this module runs
it on a real book. :func:`for_engine` builds a :class:`SpokenTextCheck` for an engine that asks
for one (``engine.listen_back``): Kokoro doesn't, because it doesn't skip words; the premium
voice (Ming, #11) does. The check is handed to :func:`tomecast.convert.convert_book` as
``checked`` and runs from the conversion loop for every chunk, never from inside the engine
(where convert's own retry would run its whole plan again). It brings:

* the speech recogniser, an audio.cpp server on the CPU from the voice's own engine build
  (:class:`~tomecast.engines.recogniser.RecogniserServer`), started and stopped with the
  conversion;
* the retry plan: new seeds, then smaller pieces, each checked
  (:func:`~tomecast.spoken_check.speak_checked`);
* and what happens to a chunk nothing fixes (``on_unfixable``). By default **Kokoro reads
  that whole chunk**, on the CPU of the same build (started only if it's needed, so the
  graphics card stays the voice's), and :attr:`SpokenTextCheck.note` tells the user. This
  matches what happens when the graphics card fails under the premium voice: Kokoro finishes.
  ``"stop"`` stops the book with the error instead (the audio made so far is kept).
  Kokoro also reads the odd chunk the check can't read at all (a line of Greek in an English
  book), so one doesn't keep a whole book from the premium voice.

Nothing here counts against the engine build: words the voice kept leaving out, and text the
check can't read, are the voice's (:func:`~tomecast.spoken_check.not_the_builds_fault`).
"""

from __future__ import annotations

import itertools
import json
import logging
import tempfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Literal, Protocol, cast

from tomecast import spoken_check
from tomecast.audio import wav_info
from tomecast.convert import MissingAudioError, chunk_key
from tomecast.engines.audiocpp import KokoroServer
from tomecast.engines.recogniser import RecogniserServer, language_supported
from tomecast.packaging import resample_wav
from tomecast.pronunciations import respelling
from tomecast.textprep import TextPrep

# What happens to a chunk the voice still leaves words out of after every retry.
Unfixable = Literal["kokoro", "stop"]
DEFAULT_UNFIXABLE: Unfixable = "kokoro"  # the maintainer's choice (2026-12-14)
FALLBACK_VOICE = "af_heart"  # Kokoro's voice for an engine that doesn't name a closer one
# Before the recogniser has heard a single word in a book, this many transcripts in a row
# with nothing in them mean it isn't working (or the voice makes no sound): stop, rather than
# run the whole retry plan, and then Kokoro, on every chunk.
DEAF_AFTER = 3
# A book with more than this share of chunks the check can't read (another script) is refused:
# the fallback voice would read too much of it.
MAX_UNCHECKABLE = 0.2
# The note in the work folder of the chunks the fallback voice read, and why, so that the run
# that finishes a stopped book can tell the user about all of them.
FALLBACK_NOTE = "read-by-fallback.json"
# Why the fallback voice read a chunk.
Reason = Literal["words", "script"]  # words kept missing; the check can't read its script

_log = logging.getLogger(__name__)


class UncheckablePiece(MissingAudioError):
    """A chunk the check can't read (another script): it isn't voiced unchecked. Like
    ``WordsSkippedError``, it's the voice's problem, never the engine build's: always raise it
    ``from`` an ``UncheckableTextError``, the cause that
    :func:`~tomecast.spoken_check.not_the_builds_fault` looks for."""


class RecogniserDeaf(MissingAudioError):
    """The recogniser heard nothing at all in the first chunks of a book."""


class _VoiceChanged(Exception):
    """The engine stopped asking for the check while it voiced a piece of a chunk (Kokoro
    took over from the premium voice). ``wav`` is that piece's audio when the piece was the
    whole chunk, else ``None``. Raised and caught inside :class:`SpokenTextCheck` only."""

    def __init__(self, wav: Path | None) -> None:
        super().__init__("the voice changed partway through a chunk")
        self.wav = wav


def _listening(engine: object) -> bool:
    """Whether ``engine`` wants its chunks listened back to now (an engine that doesn't say
    always does)."""
    return bool(getattr(engine, "listen_back", True))


class ListeningEngine(Protocol):
    """What the check needs of the engine whose chunks it checks (KokoroServer has it all,
    and so has the premium voice's engine, which is one)."""

    seed: int  # set for each request, and put back: the retries need new seeds

    @property
    def label(self) -> str: ...

    @property
    def sample_rate(self) -> int: ...


class Fallback(Protocol):
    """Another voice that reads a whole chunk the checked voice kept leaving words out of, or
    that the check can't read."""

    @property
    def name(self) -> str:
        """How the note names it: ``"Kokoro (bm_george)"``."""
        ...

    def __call__(self, text: str) -> Path:
        """Voice ``text`` into a new WAV at the checked voice's sample rate."""
        ...

    def close(self) -> None: ...


class KokoroFallback:
    """Kokoro reading the chunks the checked voice kept leaving words out of. It starts the
    first time it's needed, on the CPU backend of the voice's own engine build, so the
    graphics card stays the voice's; its audio is resampled to ``sample_rate`` so the chunk
    matches the book. It isn't listened to: Kokoro doesn't skip words, and its audio gets the
    same length check as every Kokoro chunk."""

    def __init__(
        self,
        root: Path,
        *,
        voice: str,
        sample_rate: int,
        speed: float = 1.0,
        executable: Path | None = None,
        builds: Mapping[str, Path] | None = None,
        threads: int | None = None,
        name: str | None = None,
    ) -> None:
        self._root = root
        self.voice = voice
        self._sample_rate = sample_rate
        self._speed = speed
        self._executable = executable
        self._builds = dict(builds or {})
        self._threads = threads
        self._name = name or f"Kokoro ({voice})"
        self._engine: KokoroServer | None = None
        self._scratch: tempfile.TemporaryDirectory[str] | None = None
        self._numbers = itertools.count()
        self._aborted = False  # see abort

    @property
    def name(self) -> str:
        return self._name

    def __call__(self, text: str) -> Path:
        if self._engine is None:
            self._scratch = tempfile.TemporaryDirectory(prefix="tomecast-fallback-")
            engine = KokoroServer(
                self._root,
                voice=self.voice,
                speed=self._speed,
                executable=self._executable,
                backend="cpu",
                builds=self._builds,
                threads=self._threads,
            )
            self._engine = engine  # before the start, so abort() can stop it
            if self._aborted:
                engine.abort()  # its start then raises Cancelled
            try:
                engine.start()
            except BaseException:
                self._engine = None  # the next chunk that needs it starts it again
                raise
        assert self._scratch is not None
        number = next(self._numbers)
        spoken = Path(self._scratch.name) / f"{number}.wav"
        self._engine.synthesize(text, spoken)
        if wav_info(spoken).sample_rate == self._sample_rate:
            return spoken
        matched = Path(self._scratch.name) / f"{number}-{self._sample_rate}.wav"
        resample_wav(spoken, matched, self._sample_rate)
        return matched

    def abort(self) -> None:
        """Stop Kokoro's start-up or request in flight, from any thread (the window's Cancel):
        it raises :class:`~tomecast.downloads.Cancelled`, and so does every later call."""
        self._aborted = True
        engine = self._engine
        if engine is not None:
            engine.abort()

    def close(self) -> None:
        if self._engine is not None:
            self._engine.close()
            self._engine = None
        if self._scratch is not None:
            self._scratch.cleanup()
            self._scratch = None


class _Ears:
    """The recogniser, watched: :class:`RecogniserDeaf` if it hears nothing at all in the
    first :data:`DEAF_AFTER` transcripts of a book."""

    def __init__(self, transcriber: spoken_check.Transcriber) -> None:
        self._transcriber = transcriber
        self._heard_something = False
        self._nothing_in_a_row = 0

    def transcribe(self, wav: Path) -> str:
        text = self._transcriber.transcribe(wav)
        if self._heard_something:
            return text
        if spoken_check.spoken_words(text):
            self._heard_something = True
            return text
        self._nothing_in_a_row += 1
        if self._nothing_in_a_row >= DEAF_AFTER:
            raise RecogniserDeaf(
                f"the listen-back check heard nothing in the first {DEAF_AFTER} tries, so "
                "either its speech recogniser isn't working or the voice makes no sound"
            )
        return text


class SpokenTextCheck:
    """The listen-back check for one book: a :data:`tomecast.convert.CheckedVoicing`. Use it
    as a context manager (it starts the recogniser and stops everything it started), or call
    :meth:`start` and :meth:`close`.

    For each chunk it runs :func:`~tomecast.spoken_check.speak_checked`: voice and listen; if
    words are missing, new seeds, then smaller pieces, each checked. The engine's ``seed`` is
    set for each request and put back. While ``engine.listen_back`` is False (Kokoro took over
    from the premium voice when the card failed, say), chunks are voiced once, unchecked; when
    it turns False partway through a chunk, the new voice reads all of that chunk.

    When nothing fixes a chunk, ``on_unfixable`` decides (:data:`Unfixable`): ``"kokoro"``
    (the default) has ``fallback`` read the whole chunk, and :attr:`note` says so; ``"stop"``
    raises ``WordsSkippedError``, a ``MissingAudioError``, so the book stops and keeps what it
    made. A chunk the check can't read goes straight to ``fallback`` too, or with ``"stop"``
    raises :class:`UncheckablePiece` before it's voiced; check the whole book first with
    :meth:`uncheckable`.

    :func:`~tomecast.convert.convert_book` calls :meth:`resume` with the work folder, where the
    chunks ``fallback`` read are noted (:data:`FALLBACK_NOTE`) for a run that picks the book up.
    """

    def __init__(
        self,
        engine: ListeningEngine,
        listener: spoken_check.Listener,
        *,
        fallback: Fallback | None,
        on_unfixable: Unfixable = DEFAULT_UNFIXABLE,
        plan: spoken_check.RetryPlan = spoken_check.DEFAULT_PLAN,
        language: str | None = "en",
        voice_name: str | None = None,
        recogniser: RecogniserServer | None = None,
    ) -> None:
        if on_unfixable == "kokoro" and fallback is None:
            raise ValueError("on_unfixable='kokoro' needs a fallback voice")
        self._engine = engine
        self._listener = listener
        self._fallback = fallback
        self._plan = plan
        self._language = language
        self._voice_name = voice_name or engine.label
        self._recogniser = recogniser
        self.on_unfixable: Unfixable = on_unfixable
        # The chunks the fallback read, by convert.chunk_key: (ID, why). Some may be an earlier
        # run's that aren't in this one (a chapter that is unticked now): _read leaves them out.
        self._fallback_read: dict[str, tuple[str, Reason]] = {}
        self._book: frozenset[str] | None = None  # this run's chunks, once resume says
        self._note_path: Path | None = None

    def __enter__(self) -> SpokenTextCheck:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start(self) -> None:
        """Start the recogniser (if this check runs one)."""
        if self._recogniser is not None:
            try:
                self._recogniser.start()
            except BaseException:
                self.close()
                raise

    def abort(self) -> None:
        """Stop the recogniser's and the fallback voice's start-up or request in flight, from
        any thread (the window's Cancel, through :meth:`ConversionControl.abort_on_cancel
        <tomecast.convert.ConversionControl.abort_on_cancel>`). Each raises
        :class:`~tomecast.downloads.Cancelled`; the conversion then stops as cancelled."""
        if self._recogniser is not None:
            self._recogniser.abort()
        abort = getattr(self._fallback, "abort", None)
        if callable(abort):
            abort()

    def close(self) -> None:
        """Stop the recogniser and the fallback voice, if they were started."""
        if self._recogniser is not None:
            self._recogniser.close()
        if self._fallback is not None:
            self._fallback.close()

    @property
    def _reads_the_rest(self) -> Fallback | None:
        """The voice that reads what the checked voice can't, if it may."""
        return self._fallback if self.on_unfixable == "kokoro" else None

    def resume(self, workdir: Path, chunks: Iterable[tuple[str, str]]) -> None:
        """Keep the note of what the fallback read in ``workdir``, and take up what an earlier
        run left there. ``chunks`` are the (ID, text) of the book's chunks: only those count in
        :attr:`note`. A damaged note is started again: it only says who read what."""
        self._book = frozenset(chunk_key(chunk_id, text) for chunk_id, text in chunks)
        self._note_path = workdir / FALLBACK_NOTE
        self._fallback_read = {**_read_note(self._note_path), **self._fallback_read}

    def _remember(self, chunk_id: str, text: str, reason: Reason | None) -> None:
        """Note that the fallback read a chunk, and why, or (``None``) that it's being voiced
        again, so an earlier note of it no longer holds."""
        key = chunk_key(chunk_id, text)
        if reason is None:
            if self._fallback_read.pop(key, None) is None:
                return
        else:
            self._fallback_read[key] = (chunk_id, reason)
        if self._note_path is not None:
            _write_note(self._note_path, self._fallback_read)

    def _read(self, *reasons: Reason) -> list[str]:
        return [
            chunk_id
            for key, (chunk_id, reason) in self._fallback_read.items()
            if reason in reasons and (self._book is None or key in self._book)
        ]

    @property
    def read_by_fallback(self) -> list[str]:
        """The IDs of the book's chunks the fallback read, in this run or an earlier one whose
        audio is reused."""
        return self._read("words", "script")

    def uncheckable(self, texts: Iterable[str]) -> str:
        """Why the check can't read the book whose chunks are ``texts``, or "" if it can: so a
        book is refused before anything is voiced, not at one of its chunks. A few chunks in
        another script are no reason when the fallback can read them: only a book with more
        than :data:`MAX_UNCHECKABLE` of them is refused."""
        advice = "; a standard voice can make this book"
        if not language_supported(self._language):
            return f"the listen-back check only hears English so far{advice}"
        reasons = [spoken_check.uncheckable(text) for text in texts]
        unreadable = [reason for reason in reasons if reason]
        allowed = MAX_UNCHECKABLE * len(reasons) if self._reads_the_rest is not None else 0
        return f"{unreadable[0]}{advice}" if len(unreadable) > allowed else ""

    def __call__(self, chunk_id: str, text: str, voice: Callable[[str], Path]) -> list[Path]:
        """The WAVs that make up the chunk, in reading order (convert joins them).
        ``voice(text)`` voices any text into a new WAV with the engine as it is now.

        If the engine stops asking for the check partway through the chunk (the graphics card
        failed under the premium voice, and Kokoro took over), the new voice reads the whole
        chunk, once and unchecked, as it reads every chunk from then on: the parts the old
        voice made are dropped, so no chunk is in two voices or at two sample rates."""
        self._remember(chunk_id, text, None)
        if not _listening(self._engine):
            return [voice(text)]
        engine = self._engine
        fallback = self._reads_the_rest
        if fallback is not None and spoken_check.uncheckable(text):
            wav = fallback(text)
            self._remember(chunk_id, text, "script")
            return [wav]

        def seeded(piece: str, seed: int) -> Path:
            previous = engine.seed
            engine.seed = seed
            try:
                wav = voice(piece)
            finally:
                engine.seed = previous
            if not _listening(engine):
                raise _VoiceChanged(wav if piece == text else None)
            return wav

        strategy: spoken_check.OnUnfixable = spoken_check.stop
        if fallback is not None:
            strategy = spoken_check.UseOtherVoice(fallback, voice=fallback.name)
        try:
            checked = spoken_check.speak_checked(
                chunk_id, text, seeded, self._listener, seed=engine.seed, plan=self._plan,
                on_unfixable=strategy,
            )  # fmt: skip
        except spoken_check.UncheckableTextError as error:
            raise UncheckablePiece(
                f"the listen-back check can't read {chunk_id} ({text[:80]!r}): {error}"
            ) from error
        except _VoiceChanged as changed:
            # The whole chunk, if that's what the new voice was reading; else all of it again.
            return [changed.wav if changed.wav is not None else voice(text)]
        if checked.fallback is not None:
            self._remember(chunk_id, text, "words")
        return [piece.wav for piece in checked.pieces]

    @property
    def note(self) -> str | None:
        """What to tell the user when the fallback read chunks, in this run or an earlier one
        whose audio is reused: one sentence, or ``None``."""
        words, script = len(self._read("words")), len(self._read("script"))
        if self._fallback is None or not words + script:
            return None
        who, voice = self._fallback.name, self._voice_name
        if not script:
            return f"{who} read {_pieces(words)} of text that {voice} kept leaving words out of."
        if not words:
            return (
                f"{who} read {_pieces(script)} of text in another alphabet, which can't be "
                f"checked for skipped words in {voice}."
            )
        return (
            f"{who} read {_pieces(words + script)} of text: {words} that {voice} kept leaving "
            f"words out of, and {script} in another alphabet, which can't be checked for skipped "
            "words."
        )


def _pieces(count: int) -> str:
    return "1 piece" if count == 1 else f"{count} pieces"


def _read_note(path: Path) -> dict[str, tuple[str, Reason]]:
    """What :func:`_write_note` wrote to ``path``. Nothing if there is no such file, and
    whatever of it makes sense if it's damaged."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as error:
        _log.warning("the note of what the fallback voice read is damaged (%s)", error)
        return {}
    found: dict[str, tuple[str, Reason]] = {}
    for key, entry in saved.items() if isinstance(saved, dict) else ():
        match entry:
            case [str(chunk_id), "words" | "script" as reason]:
                found[key] = (chunk_id, reason)
    return found


def _write_note(path: Path, read: Mapping[str, tuple[str, Reason]]) -> None:
    """Write the note whole or not at all. Failing to is no reason to stop a book: the next
    chunk's audio says so if the disk is full."""
    partial = path.with_name(path.name + ".partial")
    try:
        partial.write_text(json.dumps(read, indent=1) + "\n", encoding="utf-8")
        partial.replace(path)
    except OSError as error:
        _log.warning("can't note what the fallback voice read (%s)", error)


def listener_for(transcriber: spoken_check.Transcriber, prep: TextPrep) -> spoken_check.Listener:
    """How a book's chunks are judged: the transcript goes through the book's language rules
    first (so "1865" matches "eighteen sixty-five"), and the spoken sides of its pronunciation
    lists count as heard when anything was heard in their place."""
    return spoken_check.Listener(
        _Ears(transcriber),
        prepare_heard=TextPrep(prep.rules).body,  # the language's rules, without the fixes
        respellings=tuple(respelling(entry.spoken) for entry in prep.pronunciations.entries),
    )


def for_engine(
    root: Path,
    engine: object,
    *,
    prep: TextPrep,
    language: str | None,
    on_unfixable: Unfixable = DEFAULT_UNFIXABLE,
    voice_name: str | None = None,
    fallback_name: str | None = None,
    builds: Mapping[str, Path] | None = None,
) -> SpokenTextCheck | None:
    """The listen-back check for a book voiced by ``engine`` (already started), or ``None``
    when the engine doesn't ask for one (``engine.listen_back``; Kokoro doesn't).

    The recogniser and the Kokoro fallback run on the CPU of the engine's own build
    (``engine.executable``; ``builds``, the run's builds by slot as prepared, else
    ``engine.builds``: give the run's own when the engine's leave out eSpeak, which Kokoro
    needs). The fallback speaks ``engine.fallback_voice`` (the closest Kokoro voice) at
    ``engine.voice_speed`` with ``engine.threads``. ``voice_name`` and ``fallback_name`` are
    how :attr:`SpokenTextCheck.note` names the two voices. Call
    :meth:`SpokenTextCheck.uncheckable` on the book's chunks, then :meth:`~SpokenTextCheck.start`
    (or use it as a context manager)."""
    if not getattr(engine, "listen_back", False):
        return None
    voiced = cast(ListeningEngine, engine)
    executable: Path | None = getattr(engine, "executable", None)
    if builds is None:
        builds = getattr(engine, "builds", {})
    recogniser = RecogniserServer(root, executable=executable, builds=dict(builds))
    fallback = KokoroFallback(
        root,
        voice=getattr(engine, "fallback_voice", FALLBACK_VOICE),
        sample_rate=voiced.sample_rate,
        speed=getattr(engine, "voice_speed", 1.0),
        executable=executable,
        builds=builds,
        threads=getattr(engine, "threads", None),
        name=fallback_name,
    )
    return SpokenTextCheck(
        voiced,
        listener_for(recogniser, prep),
        fallback=fallback,
        on_unfixable=on_unfixable,
        language=language,
        voice_name=voice_name,
        recogniser=recogniser,
    )
