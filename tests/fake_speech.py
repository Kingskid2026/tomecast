"""Fake speech that a fake recogniser reads back exactly: a stand-in for a voice and a speech
recogniser in tests of the listen-back check, with no model and no network.

:func:`write_speech` writes a mono 16-bit WAV whose samples spell out the words, between two
markers, then a loud constant tone long enough for :func:`tomecast.convert.audio_problem` (15
characters a second, like the other fakes). :func:`heard` reads back every stretch of words
in a WAV, in order. Joining WAVs (as the conversion does with the pieces of a chunk, with
silence between them) keeps every sample, so :func:`heard` reads a whole chunk's audio too:
a test can check exactly which words ended up in the book. Resampling doesn't keep them.
"""

from __future__ import annotations

import array
import wave
from pathlib import Path
from typing import ClassVar

START, END, TONE = 32001, 32002, 32003  # above every character the tests use
CHARS_PER_SECOND = 15.0


def write_speech(path: Path, words: str, sample_rate: int) -> None:
    """Write ``words`` as fake speech to ``path``."""
    if any(ord(c) >= START for c in words):
        raise ValueError("fake speech only spells characters below U+7D01")
    samples = array.array("h", [START, *(ord(c) for c in words), END])
    total = max(len(samples) + 1, round(max(len(words), 1) / CHARS_PER_SECOND * sample_rate))
    samples.extend([TONE] * (total - len(samples)))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())


def heard(path: Path) -> str:
    """Every stretch of words in ``path``, in order, joined with spaces ("" for none)."""
    with wave.open(str(path), "rb") as wav:
        samples = array.array("h", wav.readframes(wav.getnframes()))
    stretches: list[str] = []
    current: list[str] | None = None
    for sample in samples:
        if sample == START:
            current = []
        elif sample == END and current is not None:
            stretches.append("".join(current))
            current = None
        elif current is not None:
            current.append(chr(sample))
    return " ".join(stretch for stretch in stretches if stretch)


class Ears:
    """A recogniser that hears fake speech exactly (a ``spoken_check.Transcriber``)."""

    def __init__(self) -> None:
        self.heard: list[str] = []

    def transcribe(self, wav: Path) -> str:
        text = heard(wav)
        self.heard.append(text)
        return text


# What the fake premium voice gets wrong. Like Ming, it depends on the text, mostly:
FIXED_BY_A_SEED = "Hatter"  # drops the 3 words after this, but only with the first seed
FIXED_BY_SPLITTING = "Queen"  # drops the 3 words after this in any text over 80 characters
NEVER_FIXED = "Jabberwock"  # says only the first word of any text with this in it


def skipping(text: str, seed: int, first_seed: int = 42) -> str:
    """What the fake premium voice says for ``text`` with ``seed``."""
    words = text.split()
    for index, word in enumerate(words):
        if FIXED_BY_A_SEED in word and seed == first_seed:
            return " ".join(words[: index + 1] + words[index + 4 :])
        if FIXED_BY_SPLITTING in word and len(text) > 80:
            return " ".join(words[: index + 1] + words[index + 4 :])
    if NEVER_FIXED in text:
        return words[0]
    return text


class FakeKokoroServer:
    """Stands in for KokoroServer as the listen-back check's fallback (patch it into
    ``tomecast.listen_back``): says every word, at ``rate``."""

    rate = 44_100
    made: ClassVar[list[FakeKokoroServer]] = []

    def __init__(self, root: Path, *, voice: str, backend: str, **kwargs: object) -> None:
        self.voice, self.backend, self.kwargs = voice, backend, kwargs
        self.texts: list[str] = []
        self.started = self.closed = False
        FakeKokoroServer.made.append(self)

    def start(self) -> None:
        self.started = True

    def close(self) -> None:
        self.closed = True

    def synthesize(self, text: str, output: Path) -> None:
        assert self.started and not self.closed
        self.texts.append(text)
        write_speech(output, text, self.rate)


class FakeRecogniserServer:
    """Stands in for RecogniserServer (patch it into ``tomecast.listen_back``): hears fake
    speech exactly, and records being started and stopped."""

    made: ClassVar[list[FakeRecogniserServer]] = []

    def __init__(self, root: Path, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.started = self.closed = False
        FakeRecogniserServer.made.append(self)

    def start(self) -> None:
        self.started = True

    def close(self) -> None:
        self.closed = True

    def transcribe(self, wav: Path) -> str:
        assert self.started and not self.closed
        return heard(wav)
