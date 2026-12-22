"""Ming-3.0-tts, the premium voice (issue #11), on the same audio.cpp server as Kokoro.

Ming runs on Tomecast's own audio.cpp builds (the Vulkan one: it's offered only with a
graphics card, since it is far too slow on a CPU), from audio.cpp's official Q8_0 file
(:data:`~tomecast.manifest.MING_Q8`, about 1.74 GB, downloaded only after the user chooses
it). It needs no eSpeak. Everything else is Kokoro's: the same server, chunk size, sentence
IDs, crash restarts, graphics-card choice and CPU fallback (:class:`AutoMing` is an
:class:`~tomecast.engines.audiocpp.AutoKokoro`), and the same packaging, at 44.1 kHz.

Facts this module relies on, found on audio.cpp v0.9.4 (``local/ming-test/report.md``). On
the pinned build, audiocpp-v0.9.8-tc1, the request, the voices, the speed and the output were
checked again (2026-12-15), and the real runs saw it skip words as before. The piece size
wasn't measured again.

* the model's family is ``ming3_tts``; a request is ``{"model": "ming", "input": ...,
  "response_format": "wav", "options": {"template_name": "ip", "voice_id": ..., "language":
  ..., "seed": ...}}``. A top-level ``speed`` (even 1.0) is an HTTP 500 ("unsupported Ming
  IP control: speed"), and a top-level ``voice`` is ignored (the audio is the same, byte for
  byte), so neither is sent;
* unknown voice ids are accepted silently, so the voice is checked here;
* there's no speed of its own: all of it is the packager's pitch-preserving ``atempo``, which
  goes up to 2.0;
* one model pass holds about 22 s of speech; text is complete up to 350 characters, so
  Kokoro's 200-character chunks fit with room to spare;
* output is 44.1 kHz mono 16-bit;
* **it skips words** in about 1-2% of text (whole repeated phrases, mostly), the same words
  whatever the seed, guidance or thread count, and audio that's merely shorter isn't caught
  by :func:`~tomecast.convert.audio_problem`. (On 0.9.8-tc1, the listen-back check's
  recogniser counted 2-3% of the words in 20 chunks of *Alice* left out, with 5 flow steps
  and with 10.) So the engine asks for the listen-back check
  (:attr:`MingServer.listen_back`; :mod:`tomecast.listen_back` runs it from the conversion
  loop, never from inside the engine): a speech recogniser hears every chunk, a failing one
  is voiced again with a new seed, then in smaller pieces, and if nothing fixes it, the
  closest Kokoro voice (:attr:`MingServer.fallback_voice`) reads that chunk and the user is
  told;
* **it speaks rows of marks**: a spaced ellipsis (". . .") comes out as "pond" or "point
  point", and a row of dot leaders as many seconds of it. The listen-back check never counts
  extra words, so the request has each row as one "\u2026", which is a clean pause
  (:func:`plain_marks`).

**If the graphics card fails** (it runs out of memory, the device is lost, or the engine
build won't run on it, as the book starts or partway), :class:`AutoMing` does what
:data:`CardPolicy` says, chosen by the user (``--if-card-fails``; the window always uses the
default):

* ``"kokoro"`` (the default): say so, and voice the rest of the book with the Kokoro voice
  closest to the premium one by accent and gender (:data:`KOKORO_MATCH`), at the same speed,
  on the card if Kokoro works there and else on the CPU. The pieces Ming already voiced are
  kept, and each remaining one is voiced once, by Kokoro (all of the chunk the listen-back
  check was retrying, if it was: no chunk is in two voices);
* ``"cpu"``: carry on with Ming on the CPU, much slower;
* ``"stop"``: stop (:class:`CardStopped`), keeping every finished piece, so the same book
  resumes on a working card.

None of these counts against the engine build: no rollback, no "keeps crashing". An error
the engine *answers* with (an HTTP error about the text), and the listen-back check failing,
aren't the card failing: they fail the piece as before. A book that Kokoro took over partway
finishes in Kokoro when it's started again (:func:`kokoro_took_over`), so its voice changes
once at most. If the card failed before the premium voice had voiced anything, the premium
voice is tried again, and reads Kokoro's pieces again too (:func:`kokoro_started`).

It reads only English for now (:data:`CHECKED_LANGUAGES`): the languages its piece size has
been measured for, and that the listen-back check's recogniser hears. A piece cut short in
another language would go unnoticed.
"""

from __future__ import annotations

import contextlib
import re
import wave
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from tomecast.audio import is_silence, wav_info, write_silence
from tomecast.chunking import Chunk
from tomecast.downloads import Asset, CheckResult, IsCancelled, VoiceCheck, local_path
from tomecast.engines import audiocpp, recogniser
from tomecast.engines.audiocpp import (
    MIN_SPEED,
    SELF_CHECK_TEXT,
    AutoKokoro,
    EngineCrashed,
    EngineError,
    EngineTooSlow,
    GpuUnavailable,
    KokoroServer,
    engine_asset,
    self_check,
)
from tomecast.manifest import AUDIOCPP_MING_FLOW_STEPS, MING_Q8

# Ming's built-in voices. The default is UK_George, which upstream labels "audiobooks"
# (US_Emma: "narration"); the maintainer chose it (issue #11).
VOICES = ("UK_George", "US_Emma", "UK_Charlotte", "US_James")
DEFAULT_VOICE = "UK_George"

# The Kokoro voice that takes over from each premium voice when the graphics card fails: the
# same accent and gender, and then Kokoro's best-rated voice of that kind (the first of its
# group in the window's voice list). (Kokoro voice, its name, its accent.)
KOKORO_MATCH: dict[str, tuple[str, str, str]] = {
    "UK_George": ("bm_george", "George", "British"),  # British male: the same name, too
    "UK_Charlotte": ("bf_emma", "Emma", "British"),  # British female
    "US_Emma": ("af_heart", "Heart", "American"),  # American female (Kokoro's default)
    "US_James": ("am_michael", "Michael", "American"),  # American male
}

# What to do when the graphics card fails under the premium voice (see the module's docs).
CardPolicy = Literal["kokoro", "cpu", "stop"]
CARD_POLICIES: tuple[CardPolicy, ...] = ("kokoro", "cpu", "stop")
DEFAULT_CARD_POLICY: CardPolicy = "kokoro"
# Primary language subtags Ming speaks. The request names one of them.
LANGUAGES = frozenset({"en", "zh", "de", "es", "fr", "ko", "ja"})
# The ones Tomecast lets it read: those whose piece size has been measured, and that the
# listen-back check's recogniser hears (recogniser.LANGUAGES: English only, so far). MAX_CHARS
# (200) was measured on English, where Ming is complete up to about 350 characters; nothing
# checks that a piece in another language (Chinese, Japanese or Korean especially, with far
# more sound per character) isn't cut short, and audio_problem wouldn't notice. German is the
# next to measure: one 133-character sentence came out whole for UK_George and US_Emma (8
# Nov). It also needs a recogniser that hears German.
CHECKED_LANGUAGES = frozenset({"en"}) & recogniser.LANGUAGES

MODEL_ID = "ming"
FAMILY = "ming3_tts"
SAMPLE_RATE = 44_100
MAX_CHARS = 200  # the same cap as Kokoro's: complete up to 350, so well clear of the limit
MAX_SPEED = 2.0  # all of it is the packager's atempo, which goes up to 2.0
# On the CPU, Ming voices at 0.06 to 0.08 times real time even on an idle computer (about 1 s a
# character), so a request gets this long a character, on top of audiocpp.CPU_REQUEST_TIMEOUT,
# before Tomecast stops waiting: 55 minutes for a 200-character piece.
CPU_SECONDS_PER_CHARACTER = 15.0
# Fewer flow steps: our own patch, in Tomecast's engine builds from audiocpp-v0.9.8-tc1 (not
# upstream). 5 uniform Euler steps measured 6.5x real time against 4.2x for upstream's 10 on
# CUDA, with the closest spectrum of every reduced setting. On Vulkan with the 0.9.8-tc1 build
# (2026-12-15), they ran at 3.1x against 1.8x on the RTX PRO 1000 and 1.6x against 0.9x on the
# Radeon 860M, losing the same words as 10 steps (fewer on the 860M), with every frequency band
# within 0.7 dB. Used while manifest.AUDIOCPP_MING_FLOW_STEPS says the pinned build reads them.
FLOW_SETTINGS = {"AUDIOCPP_MING_FLOW_STEPS": "5", "AUDIOCPP_MING_FLOW_SCHEDULE": "uniform"}
CAPPED_NOTE = "The premium voice goes up to 2\u00d7, so this book is made at 2\u00d7."


# Characters of no width: Standard Ebooks puts U+FEFF beside dashes, inside a row of them too.
_NO_WIDTH = "\\u200b-\\u200d\\u2060\\ufeff"


def _row(marks: str, at_least: int) -> str:
    """A regular expression for ``at_least`` or more of ``marks``, with nothing between them
    but spaces (no-break and thin ones too)."""
    return f"[{marks}](?:[\\s{_NO_WIDTH}]*[{marks}]){{{at_least - 1},}}"


# The rows of marks that Ming says as made-up words, from the fewest marks it was heard to
# (docs/spoken-check.md, "Rows of marks"): four or more of the marks used for leaders, scene
# breaks, blanks to fill in, lines and empty table cells; "==" and "~~"; dots with spaces
# between them; and the characters that draw a table's lines, even one. Marks that are read
# as words ("+", "%", "@", "\u00b0") aren't here.
_ROWS = (
    _row(r"\-\u2010-\u2015\u2212_*=~|.\u2026\u00b7\u2022\u2219\u22c5\u2500-\u257f", 4),
    _row(",:^#>/", 4),  # apart, so the comma before a row of dots stays
    _row("=~", 2),
    _row(r".\u2026", 2),
    _row(r"\u2500-\u257f", 1),
)
_ROW_OF_MARKS = re.compile(f"[{_NO_WIDTH}]*(?:{'|'.join(_ROWS)})[{_NO_WIDTH}]*")
# But an ellipsis typed as dots with no space between them is clean, so it's sent as written.
_CLEAN_ROW = re.compile(f"[{_NO_WIDTH}]*[.]{{2,4}}[{_NO_WIDTH}]*")
_PAUSE = "\u2026"
_OPENING = "\"'\u201c\u2018([{"  # opening quotes and brackets: the row goes right after them
# A closing quote with a space before it, which Ming says as a word too: a ditto mark in a
# table ("one hundred \u201d"), or the outer quote of a nested pair ("\u2019 \u201d").
_LONE_QUOTE = re.compile(f"(?:^|(?<=\\S))[\\s{_NO_WIDTH}]*\u201d(?=\\s|$)")
# Text with no word in it (marks split off from a long row of them) becomes this much silence:
# Ming says a word for "\u2026" on its own.
_WORDLESS_SECONDS = 0.3


def plain_marks(text: str) -> str:
    """``text`` as Ming is sent it: each row of marks that Ming would say as made-up words
    ("He paused . . . then", dot leaders, blanks to fill in) as one ellipsis, which it reads as
    a clean pause and which ends a sentence as the row did, and a closing quote that stands
    alone moved to the word before it. Only marks and the spaces beside them change, never a
    letter or a digit, and a row between two words still keeps them apart. A single mark, and
    a short row Ming reads cleanly ("...", "\u2014\u2014", "* * *"), stays as it is."""

    def pause(row: re.Match[str]) -> str:
        if _CLEAN_ROW.fullmatch(row.group()):
            return row.group()
        before, after = text[: row.start()][-1:], text[row.end() :][:1]
        # Clean after a word or a space, but ",\u2026" isn't: a space keeps them apart.
        apart = before and not (before.isalnum() or before.isspace() or before in _OPENING)
        joined = before.isalnum() and after.isalnum()
        return f"{' ' if apart else ''}{_PAUSE}{' ' if joined else ''}"

    said = _ROW_OF_MARKS.sub(pause, text)
    return _LONE_QUOTE.sub(lambda quote: "\u201d" if quote.start() else "", said).lstrip()


def capped_speed(speed: float) -> float:
    """``speed`` as the premium voice can make it: at most :data:`MAX_SPEED`."""
    return min(speed, MAX_SPEED)


CPU_NOTE = (
    "The graphics card stopped working, so Tomecast carried on with the premium voice on the "
    "CPU, which is much slower: the time left is measured again from here."
)
STOPPED_NOTE = "The graphics card stopped working, so Tomecast stopped."
# As the book starts, why the card wasn't used: from AutoKokoro's own note for it. The premium
# voice isn't offered without a card, so each is the card failing.
_WHY_AT_START = {
    audiocpp.NO_DEVICE_NOTE: "No usable graphics card was found",
    audiocpp.OUT_OF_MEMORY_NOTE: "The graphics card didn't have enough free memory",
}
_DIDNT_WORK = "The graphics card didn't work"


def cpu_at_start_note(note: str) -> str:
    """The sentence for a book that starts on the CPU with the premium voice (``"cpu"``),
    from AutoKokoro's ``note`` for why the card wasn't used. It says the CPU is much slower:
    the premium voice there is many times slower than on a card, and AutoKokoro's own notes
    say only "used the CPU"."""
    why = _WHY_AT_START.get(note, _DIDNT_WORK)
    return f"{why}, so Tomecast used the premium voice on the CPU, which is much slower."


def stopped_at_start_note(note: str) -> str:
    """The sentence for a book stopped (``"stop"``) as it starts, from AutoKokoro's ``note``
    for why the card wasn't used: the card never worked in this run, so it didn't "stop
    working", and nothing was voiced in it. "This time": a book picked up again has pieces
    from earlier runs, which are kept."""
    why = _WHY_AT_START.get(note, _DIDNT_WORK)
    return f"{why}, so Tomecast stopped before voicing anything this time."


# How the notes name the premium voice (the listen-back check's note, for one).
VOICE_NAME = "the premium voice"


def kokoro_name(premium: str) -> str:
    """How the notes name the Kokoro voice that stands in for ``premium``:
    ``"Kokoro's George (similar British voice)"``."""
    _kokoro, name, accent = KOKORO_MATCH[premium]
    return f"Kokoro's {name} (similar {accent} voice)"


def resumed_note(premium: str) -> str:
    """The sentence for a book Kokoro took over before, started again: it finishes in
    Kokoro, so the voice changes once at most."""
    return (
        f"The graphics card stopped working the last time, so {kokoro_name(premium)} reads "
        "the rest of this book, as it started to."
    )


def started_over_note(premium: str) -> str:
    """The sentence for a book Kokoro read from its first piece on the last run (the card
    failed before the premium voice had voiced anything), now that the premium voice works."""
    return (
        f"The graphics card didn't work the last time, so {kokoro_name(premium)} had started "
        "this book. The premium voice reads all of it this time, from the beginning."
    )


def kokoro_took_over(workdir: Path) -> bool:
    """True if Kokoro took over a premium-voice book partway in ``workdir`` (its work folder)
    on an earlier run: some pieces there are at Kokoro's sample rate, and others aren't. The
    premium voice's pieces are at 44.1 kHz, and so are those Kokoro read for the listen-back
    check (they're resampled to match); only a takeover leaves Kokoro's own 24 kHz. A scene
    break's silence is no voice's, so it doesn't count. Unreadable files are left for the
    conversion to judge."""
    rates = _speech_rates(workdir)
    return audiocpp.SAMPLE_RATE in rates and len(rates) > 1


def kokoro_started(workdir: Path) -> bool:
    """True if every spoken piece in ``workdir`` is Kokoro's own: the card failed on an earlier
    run before the premium voice had voiced anything, so there's no voice to keep to."""
    return _speech_rates(workdir) == {audiocpp.SAMPLE_RATE}


def premium_voice_started(workdir: Path) -> bool:
    """True if any spoken piece in ``workdir`` is at the premium voice's sample rate: if Kokoro
    reads on from here, it reads the rest of the book, not all of it."""
    return SAMPLE_RATE in _speech_rates(workdir)


def _speech_rates(workdir: Path) -> set[int]:
    """The sample rates of the pieces a voice read. A scene break's silence is left out: it's
    written at the rate of whichever engine is running, before that has read anything if the
    book opens with one."""
    rates: set[int] = set()
    for wav in (workdir / "chunks").glob("*.wav"):
        with contextlib.suppress(wave.Error, EOFError, OSError, ValueError):
            rate = wav_info(wav).sample_rate
            if rate not in rates and not is_silence(wav):
                rates.add(rate)
    return rates


class CardStopped(Exception):
    """The graphics card failed under the premium voice and the user chose ``"stop"``. Not a
    :class:`RuntimeError`, so a conversion doesn't retry the piece: it stops at once, keeping
    the pieces already made, and it never counts against the engine build."""


def switch_note(premium: str, *, chapters_done: int | None = 0, partway: bool = False) -> str:
    """The sentence for the user when Kokoro takes over from the premium voice ``premium``:
    which Kokoro voice, and which chapters are in the premium voice. ``chapters_done`` is how
    many of the audiobook's chapters were finished before the switch (``None``: not known, so
    nothing is said about them), ``partway`` whether it came in the middle of the next one.
    Before anything was voiced, it says so instead."""
    voice = kokoro_name(premium)
    if chapters_done == 0 and not partway:
        return (
            f"The graphics card didn't work, so this book uses {voice} instead of the premium "
            "voice."
        )
    said = f"The graphics card stopped working, so the rest of this book uses {voice}."
    if chapters_done is None:
        return said
    if chapters_done == 0:
        return f"{said} The start of chapter 1 is in the premium voice."
    whole = "Chapter 1" if chapters_done == 1 else f"Chapters 1\u2013{chapters_done}"
    if partway:
        start = f"the start of chapter {chapters_done + 1}"
        return f"{said} {whole} and {start} are in the premium voice."
    return f"{said} {whole} {'is' if chapters_done == 1 else 'are'} in the premium voice."


class BookPosition:
    """Which chapter a conversion is in, for :func:`switch_note`: given the pieces it will go
    through, in order, and told after each one how many are done (as progress reports say),
    it knows where the piece being voiced now is. Chapters are counted as the audiobook has
    them: those with something to say, in order."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._chapters = 0
        # For each piece: its chapter, as the audiobook counts them, and whether any of that
        # chapter is read before it (a scene break's silence isn't: no voice reads it).
        self._pieces: list[tuple[int, bool]] = []
        previous: int | None = None
        partway = False
        for chunk in chunks:
            if chunk.chapter != previous:
                self._chapters += 1
                previous, partway = chunk.chapter, False
            self._pieces.append((self._chapters - 1, partway))
            partway = partway or chunk.speakable
        self.done = 0

    def update(self, chunks_done: int) -> None:
        self.done = chunks_done

    def where(self) -> tuple[int, bool]:
        """(chapters finished before the piece being voiced now, whether that piece is
        partway into its chapter)."""
        if self.done >= len(self._pieces):
            return self._chapters, False
        return self._pieces[self.done]


def is_ming_voice(voice: str) -> bool:
    """True for Ming's voices; every other voice name is Kokoro's."""
    return voice in VOICES


def required_assets(use_gpu: bool) -> tuple[Asset, ...]:
    """What the premium voice itself needs installed: the engine build, the Ming model and
    the listen-back check's recogniser. (A run also needs Kokoro's files, for the chunks
    Kokoro reads: :func:`tomecast.voices.required_assets` adds them.)"""
    return (engine_asset(use_gpu), MING_Q8, *recogniser.required_assets())


def flow_settings() -> dict[str, str]:
    """The environment that makes Ming take fewer flow steps, if the pinned engine build
    reads it (:data:`~tomecast.manifest.AUDIOCPP_MING_FLOW_STEPS`), else nothing."""
    return dict(FLOW_SETTINGS) if AUDIOCPP_MING_FLOW_STEPS else {}


def work_key(voice: str) -> str:
    """What the work folder is keyed by in place of a Kokoro voice name: the voice, the flow
    steps, which change the audio (so a book is never half one setting, half the other), and
    ``spoken-check=on``: every piece in it was checked for left-out words, so pieces made
    before the check (keyed ``off``, or without it) are never reused as if they had been.
    ``marks=plain`` does the same for pieces made before :func:`plain_marks`: some have made-up
    words in them, and the check passed them. (The speed isn't in it: the premium voice always
    speaks at 1.0 and the whole book is stretched afterwards, so a book resumes at any
    speed.)"""
    return f"{MODEL_ID}/{voice}/{flow_key()}/spoken-check=on/marks=plain"


def flow_key() -> str:
    """The flow steps Ming takes, as work-folder and speed keys name them:
    ``"flow=5-uniform"``, or ``"flow=default"`` (upstream's 10)."""
    steps = flow_settings()
    if not steps:
        return "flow=default"
    return f"flow={steps['AUDIOCPP_MING_FLOW_STEPS']}-{steps['AUDIOCPP_MING_FLOW_SCHEDULE']}"


def _checked_speed(speed: float) -> float:
    if not MIN_SPEED <= speed <= MAX_SPEED:
        raise EngineError(f"the premium voice's speed must be between {MIN_SPEED} and {MAX_SPEED}")
    return speed


class MingServer(KokoroServer):
    """A running audio.cpp server with Ming loaded. Use it as a context manager.

    ``language`` is the book's language (a code from :data:`CHECKED_LANGUAGES`). The listen-back
    check isn't in here: the engine asks for it (:attr:`listen_back`), and the conversion loop
    runs it (:func:`tomecast.listen_back.for_engine`), setting :attr:`seed` for each retry.
    """

    MODEL_ID = MODEL_ID

    def __init__(
        self,
        root: Path,
        *,
        voice: str = DEFAULT_VOICE,
        language: str = "en",
        speed: float = 1.0,
        **kwargs: object,
    ) -> None:
        if voice not in VOICES:
            raise EngineError(
                f"unknown premium voice {voice!r}; choose one of: {', '.join(VOICES)}"
            )
        if language not in CHECKED_LANGUAGES:
            raise EngineError(f"the premium voice hasn't been checked for {language!r} yet")
        super().__init__(root, speed=_checked_speed(speed), **kwargs)  # type: ignore[arg-type]
        self.voice = voice  # after Kokoro's set-up, which only knows Kokoro's voices
        self.premium_voice = voice  # kept when Kokoro takes over (AutoMing)
        self.language = language
        # Set once Kokoro has taken over from the premium voice (the graphics card failed):
        # from then on this server runs Kokoro, with this voice, as KokoroServer does.
        self.switched_to: str | None = None

    @property
    def default_voice(self) -> str:
        """What the speed test voices with: this engine's own default."""
        return DEFAULT_VOICE if self.switched_to is None else audiocpp.DEFAULT_VOICE

    @property
    def speed(self) -> float:
        """The speed the listener asked for, from MIN_SPEED to :data:`MAX_SPEED`."""
        return self._speed

    @speed.setter
    def speed(self, value: float) -> None:
        self._speed = _checked_speed(value)

    @property
    def voice_speed(self) -> float:
        """Always 1.0: Ming has no speed of its own."""
        return 1.0

    @property
    def tempo(self) -> float:
        """All of the speed, applied by the packager."""
        return self._speed

    @property
    def speed_tag(self) -> str:
        """What keeps the premium voice's measured speeds apart (:mod:`tomecast.speed`): the
        model and its flow steps, which change its speed on the same build and card. (Once
        Kokoro has taken over, ``MODEL_ID`` is Kokoro's and Kokoro's own speeds are used.)"""
        return f"{MODEL_ID}/{flow_key()}"

    @property
    def listen_back(self) -> bool:
        """Whether each chunk is to be listened back to for skipped words
        (:mod:`tomecast.listen_back`): while the premium voice speaks. Once Kokoro has taken
        over (the card failed), chunks are voiced once, unchecked: Kokoro doesn't skip."""
        return self.switched_to is None

    @property
    def fallback_voice(self) -> str:
        """The Kokoro voice that reads a chunk the premium voice kept leaving words out of:
        the closest one (:data:`KOKORO_MATCH`), the same one that takes over if the card
        fails. It speaks at 1.0, as the premium voice does (:attr:`voice_speed`): the whole
        book is stretched afterwards."""
        return KOKORO_MATCH[self.premium_voice][0]

    @property
    def label(self) -> str:
        """How the narrator is credited: both voices once Kokoro has taken over."""
        if self.switched_to is not None:
            return f"Ming ({self.premium_voice}) and Kokoro ({self.switched_to})"
        return f"Ming ({self.voice})"

    @property
    def max_chars(self) -> int:
        return MAX_CHARS  # Kokoro's cap too, so a takeover never changes how text is split

    @property
    def sample_rate(self) -> int:
        """44.1 kHz; Kokoro's 24 kHz once it has taken over (the packager makes them one)."""
        return SAMPLE_RATE if self.switched_to is None else audiocpp.SAMPLE_RATE

    @property
    def builds(self) -> dict[str, Path]:
        """The engine build this runs, by slot. Ming uses no eSpeak; Kokoro does."""
        if self.switched_to is not None:
            return super().builds
        return {self._build.slot: self.executable.parent}

    def _cpu_seconds_per_character(self) -> float:
        if self.switched_to is not None:
            return super()._cpu_seconds_per_character()
        return CPU_SECONDS_PER_CHARACTER

    def synthesize(self, text: str, output: Path) -> None:
        """Voice ``text`` into ``output``. A piece with no letter or digit is silence, as a
        scene break is: the listen-back check can split one off a chunk with a long row of
        marks in it."""
        if self.switched_to is None and not any(character.isalnum() for character in text):
            write_silence(output, _WORDLESS_SECONDS, SAMPLE_RATE)
            return
        super().synthesize(text, output)

    def _request_body(self, text: str) -> dict[str, object]:
        if self.switched_to is not None:
            return super()._request_body(text)
        return {
            "model": MODEL_ID,
            "input": plain_marks(text),
            "response_format": "wav",
            "options": {
                "template_name": "ip",
                "voice_id": self.voice,
                "language": self.language,
                "seed": self.seed,
            },
        }

    def _server_config(self, port: int) -> dict[str, object]:
        config = super()._server_config(port)
        if self.switched_to is not None:
            return config
        config["models"] = [
            {
                "id": MODEL_ID,
                "family": FAMILY,
                "path": str(local_path(MING_Q8, self._root).resolve()),
                "task": "tts",
                "mode": "offline",
            }
        ]
        return config

    def _environment(self, private_dir: Path) -> dict[str, str]:
        environment = super()._environment(private_dir)
        if self.switched_to is not None:
            return environment
        # Ming reads text itself: none of eSpeak's settings (its library, data, language tags).
        espeak = [name for name in environment if name.startswith("AUDIOCPP_ESPEAK_")]
        for name in espeak:
            del environment[name]
        return {**environment, **flow_settings()}


class AutoMing(MingServer, AutoKokoro):
    """Ming that picks its own hardware as :class:`AutoKokoro` does (the best graphics card),
    and does what ``if_card_fails`` says if the card fails, as it starts or partway: Kokoro
    takes over (the default), Ming carries on on the CPU, or it stops (see the module's docs).

    ``where`` tells it which chapter the book is in (:meth:`BookPosition.where`), so the note
    can say which chapters are in the premium voice. After a takeover or a move to the CPU,
    :attr:`warning` says what happened, :attr:`fell_back` is True (the run proves nothing
    about the build) and so is :attr:`out_of_memory` (whatever failed afterwards is never
    blamed on the build, as after #49), and :attr:`switched_to` is the Kokoro voice in use.
    """

    def __init__(
        self,
        root: Path,
        *,
        use_gpu: bool = True,
        if_card_fails: CardPolicy = DEFAULT_CARD_POLICY,
        **kwargs: object,
    ) -> None:
        super().__init__(root, use_gpu=use_gpu, **kwargs)  # type: ignore[arg-type]
        self.if_card_fails: CardPolicy = if_card_fails
        self.where: Callable[[], tuple[int, bool]] | None = None
        self._takeover_failed: EngineError | None = None
        self._starting_over = False  # Kokoro had started this book (resume_from)
        self._premium_started = False  # the premium voice has read some of it (resume_from)

    def __enter__(self) -> AutoMing:
        self.start()
        return self

    def start(self) -> None:
        if self._process is not None:
            return
        if self.switched_to is not None:
            self._start_kokoro()  # a later start of the same book's engine: still Kokoro
            return
        super().start()
        if self._starting_over and self.switched_to is None:  # the premium voice is up
            again = started_over_note(self.premium_voice)
            self.warning = f"{self.warning} {again}" if self.warning else again

    def resume_from(self, workdir: Path) -> None:
        """Before :meth:`start`: if Kokoro took over this book partway on an earlier run (the
        pieces in ``workdir``, its work folder, say so: :func:`kokoro_took_over`), Kokoro reads
        the rest of it too, so the book changes voice once at most. :attr:`warning` says why.
        Otherwise the premium voice carries on. If Kokoro had read the book from its first
        piece (:func:`kokoro_started`), the premium voice reads those pieces again
        (:func:`~tomecast.convert.convert_book` replaces them), and :attr:`warning` says so
        once it has started; if the card fails again first, Kokoro keeps them. If the premium
        voice has read some of the book, and the card then fails as it starts, the note says
        that Kokoro reads the rest of it."""
        if self.switched_to is not None:
            return
        self._starting_over = kokoro_started(workdir)
        self._premium_started = premium_voice_started(workdir)
        if not kokoro_took_over(workdir):
            return
        self._become_kokoro()
        self.warning = resumed_note(self.premium_voice)

    def _idle_after_giving_up(self) -> bool:
        # Ming on the card that ran out of time is the card failing: synthesize() hands it to
        # _card_failed, which replaces this server whatever if_card_fails says (Kokoro, Ming on
        # the CPU, or a stop), so starting Ming on that card again would be thrown away.
        if self.switched_to is None and self.backend == "vulkan":
            return False
        return super()._idle_after_giving_up()

    def synthesize(self, text: str, output: Path) -> None:
        if self.switched_to is not None or self.backend != "vulkan":
            if self._takeover_failed is not None:
                raise self._takeover_failed
            super().synthesize(text, output)
            return
        try:
            super().synthesize(text, output)
            return
        except _CardFailed as failure:  # out of memory, or back off the card (_carry_on_on_cpu)
            reason = str(failure)
        except (GpuUnavailable, EngineCrashed) as error:  # the engine died or hung on the card
            if isinstance(error, EngineTooSlow) and not error.on_card:
                raise  # already moved to the CPU ("cpu"), and too slow there twice as well
            reason = str(error)
        self._stop_if_asked()  # stopped on purpose (Cancel): not the card failing
        self._card_failed(reason, at_start=False)
        self.synthesize(text, output)  # the same piece again, once, on what runs now

    def _use_cpu(self, note: str, *, fell_back: bool = True) -> None:
        """As the book starts, the card didn't work or isn't there (AutoKokoro would use the
        CPU). The premium voice isn't offered without a card, so either is the card failing."""
        if self.switched_to is not None:
            super()._use_cpu(note, fell_back=fell_back)  # Kokoro, as AutoKokoro does
            return
        if self.if_card_fails == "cpu":
            # The premium voice on the CPU is much slower than AutoKokoro's "used the CPU"
            # says: say so, with why the card wasn't used.
            super()._use_cpu(cpu_at_start_note(note), fell_back=fell_back)
            return
        self._card_failed(note, at_start=True)

    def _carry_on_on_cpu(self, note: str) -> None:
        """Partway, the card ran out of memory or a crash restart came back off the card
        (AutoKokoro would carry on on the CPU)."""
        if self.switched_to is not None:
            # Kokoro, as AutoKokoro does. The takeover's note stays: it may have come a moment
            # ago (a card that hangs for both voices), and says who reads the book.
            said = f"{self.warning} {note}" if self.warning else note
            super()._carry_on_on_cpu(said)
            return
        if self.if_card_fails == "cpu":
            # The premium voice on the CPU is much slower than "slower": say so, whatever the
            # card did (AutoKokoro has already marked it out of memory or lost).
            super()._carry_on_on_cpu(CPU_NOTE)
            return
        raise _CardFailed(note)

    def _card_failed(self, reason: str, *, at_start: bool) -> None:
        if self.if_card_fails == "stop":
            self._stop_process()
            # As the book starts, the card never worked: "stopped working" would be wrong.
            raise CardStopped(stopped_at_start_note(reason) if at_start else STOPPED_NOTE)
        if self.if_card_fails == "cpu":
            self._ming_on_cpu()
            return
        if at_start and not self._premium_started:  # nothing in the premium voice yet
            note = switch_note(self.premium_voice)
        elif at_start or self.where is None:  # partway, but where in the book isn't known
            note = switch_note(self.premium_voice, chapters_done=None)
        else:
            done, partway = self.where()
            note = switch_note(self.premium_voice, chapters_done=done, partway=partway)
        self._become_kokoro()
        self.close()  # Ming's server and its temporary files: one model at a time
        try:
            self._start_kokoro()
        except EngineError as error:
            self._takeover_failed = EngineError(
                f"the graphics card stopped working, and Kokoro couldn't take over: {error}"
            )
            raise self._takeover_failed from error
        finally:
            self.warning, self.fell_back, self.out_of_memory = note, True, True

    def _become_kokoro(self) -> None:
        """From now on this engine is Kokoro, with the closest voice."""
        self.switched_to = KOKORO_MATCH[self.premium_voice][0]
        self.voice = self.switched_to
        self.MODEL_ID = KokoroServer.MODEL_ID

    def _start_kokoro(self) -> None:
        """Kokoro, wherever Kokoro runs: the card if it works, else the CPU (AutoKokoro)."""
        warning = self.warning
        self.backend, self.device = ("vulkan" if self.use_gpu else "cpu"), None
        self._consecutive_restarts = 0
        AutoKokoro.start(self)
        if warning is not None:
            self.warning = warning
        self.fell_back = self.out_of_memory = True

    def _ming_on_cpu(self) -> None:
        """Carry on with Ming on the CPU backend of the same build ("cpu"), as AutoKokoro
        does after running out of memory, and never blame the build for what follows."""
        AutoKokoro._carry_on_on_cpu(self, CPU_NOTE)
        self.out_of_memory = True


class _CardFailed(GpuUnavailable):
    """The card ran out of memory partway under the premium voice, and the user's choice
    isn't to carry on with it on the CPU (raised inside :class:`AutoMing` only)."""


def ming_check(root: Path, use_gpu: bool, cancelled: IsCancelled | None = None) -> VoiceCheck:
    """Ming's :class:`~tomecast.downloads.VoiceCheck` of a new engine build: the same check
    as Kokoro's (:func:`~tomecast.engines.audiocpp.self_check`), voiced by Ming, and then the
    listen-back check's recogniser, run by the same build on its CPU, must hear the check
    sentence (:func:`~tomecast.engines.recogniser.hears`). It fails the build only when the
    recogniser doesn't run or hears next to nothing: a few words the premium voice left out
    of the sentence are the voice's, not the build's. It runs on the engine build alone."""

    def heard(engine: Path, wav: Path) -> CheckResult:
        return recogniser.hears(root, engine, wav, SELF_CHECK_TEXT, cancelled=cancelled)

    uses = frozenset({engine_asset(use_gpu).slot})
    return VoiceCheck(
        "Ming", uses, self_check(root, use_gpu, cancelled, server=MingServer, listen=heard)
    )
