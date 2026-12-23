"""The listen-back check in a real conversion (convert_book), with a fake voice that skips
words, a fake recogniser and a fake Kokoro: no model, no network.

The fake speech (tests/fake_speech.py) spells its words into the audio, so these tests read
back exactly which words each chunk's finished audio holds, and prove that none is lost.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from fake_speech import (
    NEVER_FIXED,
    Ears,
    FakeKokoroServer,
    FakeRecogniserServer,
    heard,
    skipping,
    write_speech,
)

from tomecast import listen_back, spoken_check
from tomecast.audio import wav_info
from tomecast.book import Book, Chapter
from tomecast.chunking import Chunk
from tomecast.convert import (
    ConversionCancelled,
    ConversionControl,
    ConversionProgress,
    MissingAudioError,
    convert_book,
    plan_chunks,
)
from tomecast.spoken_check import UncheckableTextError, WordsSkippedError, spoken_words
from tomecast.textprep import TextPrep

RATE = 44_100  # the checked voice's (Ming's) sample rate
KOKORO_RATE = 24_000


class SkippingVoice:
    """A premium voice that asks for the listen-back check and skips words like
    :func:`fake_speech.skipping`."""

    label = "Fake premium (UK_George)"
    max_chars = 200
    sample_rate = RATE
    listen_back = True
    fallback_voice = "bm_george"
    voice_speed = 1.0
    threads = 4
    executable = Path("/nonexistent/audiocpp_server")
    builds: Mapping[str, Path] = {}

    def __init__(self) -> None:
        self.seed = 42
        self.requests: list[tuple[str, int]] = []

    def synthesize(self, text: str, output: Path) -> None:
        self.requests.append((text, self.seed))
        write_speech(output, skipping(text, self.seed), self.sample_rate)


@pytest.fixture(autouse=True)
def fake_kokoro(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(listen_back, "KokoroServer", FakeKokoroServer)
    FakeKokoroServer.rate = RATE
    FakeKokoroServer.made = []
    FakeRecogniserServer.made = []


PREP = TextPrep.for_language("en")


def make_check(
    tmp_path: Path,
    voice: SkippingVoice,
    ears: spoken_check.Transcriber | None = None,
    **kwargs: Any,
) -> listen_back.SpokenTextCheck:
    fallback = listen_back.KokoroFallback(
        tmp_path / "data", voice=voice.fallback_voice, sample_rate=voice.sample_rate
    )
    return listen_back.SpokenTextCheck(
        voice,
        listen_back.listener_for(ears or Ears(), PREP),
        fallback=fallback,
        **kwargs,
    )


def book(*paragraphs: str) -> Book:
    return Book(title="A Test", authors=("Ann Author",), language="en",
                chapters=(Chapter("One", paragraphs),))  # fmt: skip


def chunks_of(b: Book) -> list[Chunk]:
    return [chunk for chapter in plan_chunks(b, 200, prep=PREP) for chunk in chapter]


def chunk_audio(workdir: Path, chunk: Chunk) -> Path:
    (found,) = (workdir / "chunks").glob(f"{chunk.id}-*.wav")
    return found


def assert_every_word_is_in_the_book(b: Book, workdir: Path) -> None:
    """Each chunk's finished audio says every word of the chunk's text, in order: no sentence
    (or word) is lost, whoever voiced it."""
    for chunk in chunks_of(b):
        if chunk.speakable:
            said = heard(chunk_audio(workdir, chunk))
            assert spoken_words(said) == spoken_words(chunk.text), chunk.id


# --- Retrying, then Kokoro -------------------------------------------------------------------

STUBBORN = (
    "Beware the Jabberwock, my son, the jaws that bite and the claws that catch, and shun "
    "the frumious Bandersnatch."
)


def test_a_chunk_with_skipped_words_is_retried_then_read_by_kokoro_and_the_user_is_told(
    tmp_path: Path,
) -> None:
    voice = SkippingVoice()
    b = book("It was a fine day.", STUBBORN)
    with make_check(tmp_path, voice) as check:
        convert_book(b, voice, tmp_path / "book.m4b", workdir=tmp_path / "work", checked=check)

    stubborn = next(c for c in chunks_of(b) if NEVER_FIXED in c.text)
    tries = [text for text, _seed in voice.requests if text != "One" and "fine day" not in text]
    assert tries[:2] == [STUBBORN, STUBBORN]  # the first seed, then a new one...
    assert len(tries) > 4 and all(len(t) <= 80 for t in tries[2:])  # ...then pieces
    seeds = [seed for _text, seed in voice.requests]
    assert len(set(seeds)) > 2 and voice.seed == 42  # new seeds, and the engine's put back

    (kokoro,) = FakeKokoroServer.made
    assert kokoro.voice == "bm_george" and kokoro.backend == "cpu"  # the card stays Ming's
    assert kokoro.texts == [STUBBORN]  # the whole chunk, once
    assert kokoro.closed  # stopped with the check
    assert check.read_by_fallback == [stubborn.id]
    assert check.note == (
        "Kokoro (bm_george) read 1 piece of text that Fake premium (UK_George) kept leaving "
        "words out of."
    )
    assert_every_word_is_in_the_book(b, tmp_path / "work")
    assert (tmp_path / "book.m4b").is_file()


def test_no_sentence_is_ever_lost(tmp_path: Path) -> None:
    """A book where the voice gets some chunks right, and the rest are fixed by a new seed,
    by splitting, or by Kokoro: every word of every chunk is in the finished audio, once,
    in order, and the book is packaged."""
    paragraphs = (
        "Alice sat by the river. The sun was warm.",
        "The Hatter poured the tea without a word.",
        "The Queen of Hearts, she made some tarts, all on a summer day, and then the Knave of "
        "Hearts, he stole those tarts, and took them quite away.",
        STUBBORN,
        "Yes.",
        "* * *",
        "It ended without a period",
    )
    b = book(*paragraphs)
    voice = SkippingVoice()
    with make_check(tmp_path, voice) as check:
        result = convert_book(
            b, voice, tmp_path / "book.m4b", workdir=tmp_path / "work", checked=check
        )

    assert len(check.read_by_fallback) == 1
    assert_every_word_is_in_the_book(b, tmp_path / "work")
    assert result.chapters and (tmp_path / "book.m4b").is_file()


def test_a_skip_fixed_by_a_new_seed_keeps_the_chunk_whole(tmp_path: Path) -> None:
    voice = SkippingVoice()
    b = book("The Hatter poured the tea without a word.")
    with make_check(tmp_path, voice) as check:
        convert_book(b, voice, tmp_path / "book.m4b", workdir=tmp_path / "work", checked=check)

    texts = [text for text, _seed in voice.requests if "Hatter" in text]
    assert texts == ["The Hatter poured the tea without a word."] * 2
    assert check.note is None and not FakeKokoroServer.made  # Kokoro was never started
    assert_every_word_is_in_the_book(b, tmp_path / "work")


def test_a_chunk_voiced_in_pieces_is_joined_in_reading_order(tmp_path: Path) -> None:
    voice = SkippingVoice()
    text = (
        "The Queen of Hearts, she made some tarts, all on a summer day, and then the Knave "
        "of Hearts, he stole those tarts, and took them quite away."
    )
    b = book(text)
    with make_check(tmp_path, voice) as check:
        convert_book(b, voice, tmp_path / "book.m4b", workdir=tmp_path / "work", checked=check)

    (chunk,) = [c for c in chunks_of(b) if "Queen" in c.text]
    said = heard(chunk_audio(tmp_path / "work", chunk))
    assert said.count("Queen") == 1 and said.startswith("The Queen of Hearts")
    assert spoken_words(said) == spoken_words(text)
    assert check.note is None


def test_kokoro_audio_is_made_at_the_voice_s_sample_rate(tmp_path: Path) -> None:
    FakeKokoroServer.rate = KOKORO_RATE
    voice = SkippingVoice()
    b = book(STUBBORN)
    with make_check(tmp_path, voice) as check:
        convert_book(b, voice, tmp_path / "book.m4b", workdir=tmp_path / "work", checked=check)

    (chunk,) = [c for c in chunks_of(b) if c.speakable and NEVER_FIXED in c.text]
    audio = wav_info(chunk_audio(tmp_path / "work", chunk))
    assert audio.sample_rate == RATE and audio.channels == 1
    assert audio.seconds == pytest.approx(len(STUBBORN) / 15, abs=0.05)
    assert check.read_by_fallback == [chunk.id]


def test_stop_ends_the_book_with_the_error_and_keeps_what_was_made(tmp_path: Path) -> None:
    voice = SkippingVoice()
    b = book("It was a fine day.", STUBBORN)
    with (
        make_check(tmp_path, voice, on_unfixable="stop") as check,
        pytest.raises(MissingAudioError) as raised,
    ):
        convert_book(b, voice, tmp_path / "book.m4b", workdir=tmp_path / "work", checked=check)

    assert isinstance(raised.value, WordsSkippedError)
    assert spoken_check.not_the_builds_fault(raised.value)
    assert not FakeKokoroServer.made
    fine = next(c for c in chunks_of(b) if "fine day" in c.text)
    assert heard(chunk_audio(tmp_path / "work", fine)) == "It was a fine day."  # kept
    assert not list((tmp_path / "work" / "chunks").glob("*Jabber*"))
    assert not list((tmp_path / "work" / "chunks").glob("*.partial"))


def test_the_whole_retry_plan_runs_once_not_twice(tmp_path: Path) -> None:
    """convert retries a chunk the engine fails on, but not the check's verdict: the plan
    already ran."""
    voice = SkippingVoice()
    b = book(STUBBORN)
    with (
        make_check(tmp_path, voice, on_unfixable="stop") as check,
        pytest.raises(WordsSkippedError),
    ):
        convert_book(b, voice, tmp_path / "book.m4b", workdir=tmp_path / "work", checked=check)
    first_tries = [text for text, _seed in voice.requests if text == STUBBORN]
    assert len(first_tries) == 2  # the first seed and one reseed, once


def test_a_resumed_book_reuses_checked_chunks(tmp_path: Path) -> None:
    b = book("It was a fine day.", "The Hatter poured the tea without a word.")
    first = SkippingVoice()
    with make_check(tmp_path, first) as check:
        convert_book(b, first, tmp_path / "a.m4b", workdir=tmp_path / "work",
                     checked=check)  # fmt: skip
    again = SkippingVoice()
    with make_check(tmp_path, again) as check:
        result = convert_book(b, again, tmp_path / "b.m4b", workdir=tmp_path / "work",
                              checked=check)  # fmt: skip
    assert again.requests == [] and result.reused_chunks == len(chunks_of(b))


def test_with_no_other_voice_text_the_check_cant_read_is_refused_before_anything_is_voiced(
    tmp_path: Path,
) -> None:
    voice = SkippingVoice()
    russian = "Она сказала, что никогда не вернётся домой."
    check = make_check(tmp_path, voice, on_unfixable="stop")
    reason = check.uncheckable([*["Fine."] * 99, russian])  # however little of it there is
    assert "Latin-script" in reason and "a standard voice can make this book" in reason
    assert check.uncheckable(["Fine.", "All good here."]) == ""

    with pytest.raises(listen_back.UncheckablePiece) as raised:
        convert_book(book(russian), voice, tmp_path / "b.m4b", workdir=tmp_path / "w",
                     checked=check)  # fmt: skip
    assert all(russian not in text for text, _seed in voice.requests)  # never voiced unchecked
    assert isinstance(raised.value.__cause__, UncheckableTextError)
    assert spoken_check.not_the_builds_fault(raised.value)


GREEK = "Εν αρχη ην ο λόγος."  # as text prep leaves it: no ancient accents
MIXED = (
    "It was a fine day.",
    GREEK,
    "The sun was warm.",
    "She wrote λόγος on the wall.",
    "It was late.",
    "They all went home.",
)


def test_a_few_lines_in_another_script_are_read_by_kokoro_and_the_book_is_whole(
    tmp_path: Path,
) -> None:
    """One line of Greek used to keep the premium voice from a whole English book."""
    voice = SkippingVoice()
    b = book(*MIXED)
    with make_check(tmp_path, voice) as check:
        assert check.uncheckable(c.text for c in chunks_of(b)) == ""
        convert_book(b, voice, tmp_path / "book.m4b", workdir=tmp_path / "work", checked=check)

    (kokoro,) = FakeKokoroServer.made
    assert kokoro.texts == [GREEK]
    assert all(GREEK not in text for text, _seed in voice.requests)  # never voiced unchecked
    greek = next(c for c in chunks_of(b) if c.text == GREEK)
    assert check.read_by_fallback == [greek.id]
    assert check.note == (
        "Kokoro (bm_george) read 1 piece of text in another alphabet, which can't be checked "
        "for skipped words in Fake premium (UK_George)."
    )
    assert_every_word_is_in_the_book(b, tmp_path / "work")


def test_a_book_with_too_much_in_another_script_is_refused(tmp_path: Path) -> None:
    check = make_check(tmp_path, SkippingVoice())
    assert check.uncheckable([GREEK, *["Fine."] * 4]) == ""  # one piece in five
    reason = check.uncheckable([GREEK, GREEK, *["Fine."] * 7])
    assert "Latin-script" in reason and "a standard voice can make this book" in reason
    assert check.uncheckable([GREEK]) != ""
    assert check.uncheckable([]) == ""


# --- The note, over a stop and a resume ------------------------------------------------------


def _run_until(b: Book, tmp_path: Path, stop_after: int | None) -> listen_back.SpokenTextCheck:
    """Make ``b`` in ``tmp_path / "work"`` as a new run of the program would, stopping once
    ``stop_after`` pieces are done (``None``: to the end)."""
    voice, control = SkippingVoice(), ConversionControl()

    def progress(report: ConversionProgress) -> None:
        if report.chunks_done == stop_after:
            control.cancel()

    stopped = pytest.raises(ConversionCancelled) if stop_after else contextlib.nullcontext()
    with make_check(tmp_path, voice) as check, stopped:
        convert_book(b, voice, tmp_path / "book.m4b", workdir=tmp_path / "work",
                     checked=check, control=control, progress=progress)  # fmt: skip
    return check


def test_the_note_counts_what_kokoro_read_before_a_stop(tmp_path: Path) -> None:
    b = book(STUBBORN, GREEK, *MIXED[2:], STUBBORN)
    stubborn, greek, last = (c.id for c in chunks_of(b) if c.text in (STUBBORN, GREEK))
    first = _run_until(b, tmp_path, stop_after=4)
    assert first.read_by_fallback == [stubborn, greek]
    check = _run_until(b, tmp_path, None)
    assert check.read_by_fallback == [stubborn, greek, last]
    assert check.note == (
        "Kokoro (bm_george) read 3 pieces of text: 2 that Fake premium (UK_George) kept leaving "
        "words out of, and 1 in another alphabet, which can't be checked for skipped words."
    )
    # A run that voices nothing still says who read what.
    assert _run_until(b, tmp_path, None).note == check.note
    assert_every_word_is_in_the_book(b, tmp_path / "work")


def test_a_piece_voiced_again_is_no_longer_counted(tmp_path: Path) -> None:
    b = book("It was a fine day.", STUBBORN)
    stubborn = next(c for c in chunks_of(b) if c.text == STUBBORN)
    assert _run_until(b, tmp_path, None).note is not None
    chunk_audio(tmp_path / "work", stubborn).unlink()

    voice = SkippingVoice()  # this time the voice says every word
    voice.synthesize = lambda text, output: write_speech(output, text, RATE)  # type: ignore[method-assign]
    for _run in range(2):  # and the run after that knows
        with make_check(tmp_path, voice) as check:
            convert_book(b, voice, tmp_path / "b.m4b", workdir=tmp_path / "work", checked=check)
        assert check.read_by_fallback == [] and check.note is None


def test_only_this_book_s_pieces_are_counted(tmp_path: Path) -> None:
    """The work folder may hold pieces of chapters that are unticked now, or of a text that a
    pronunciation fix has changed since."""
    _run_until(book("It was a fine day.", STUBBORN), tmp_path, None)
    changed = book("It was a fine day.", STUBBORN.replace("Jabberwock", "Walrus"))
    assert _run_until(changed, tmp_path, None).note is None
    assert _run_until(book("It was a fine day."), tmp_path, None).note is None
    # Back to the first text: its audio is reused, and it's still Kokoro's.
    assert _run_until(book("It was a fine day.", STUBBORN), tmp_path, None).note is not None


@pytest.mark.parametrize(
    "damage",
    [b"", b"{", b"\xff\xfe\x00", b"[1, 2]", b'{"a": 1, "b": ["c", "why"], "d": [2, "words"]}',
     b"[" * 100_000],
)  # fmt: skip
def test_a_damaged_note_never_stops_the_book(tmp_path: Path, damage: bytes) -> None:
    b = book("It was a fine day.", STUBBORN)
    _run_until(b, tmp_path, stop_after=2)
    (tmp_path / "work" / listen_back.FALLBACK_NOTE).write_bytes(damage)
    check = _run_until(b, tmp_path, None)
    assert len(check.read_by_fallback) == 1  # the one read in this run
    assert_every_word_is_in_the_book(b, tmp_path / "work")


def test_a_note_that_cant_be_written_never_stops_the_book(tmp_path: Path) -> None:
    b = book(STUBBORN)
    (tmp_path / "work" / listen_back.FALLBACK_NOTE).mkdir(parents=True)
    check = _run_until(b, tmp_path, None)
    assert len(check.read_by_fallback) == 1 and check.note is not None
    assert_every_word_is_in_the_book(b, tmp_path / "work")


def test_a_chunk_with_a_quote_in_another_script_is_read_by_kokoro_not_stopped(
    tmp_path: Path,
) -> None:
    """A mostly English chunk with a short quote in another script passes the check up front,
    but the quote on its own can't be checked. When the voice keeps skipping words in the
    chunk, Kokoro reads all of it, and the book goes on: it doesn't stop partway."""
    voice = SkippingVoice()
    quoted = (
        "The Queen of Hearts made some tarts on a summer day, and said: «Москва Ленинград Киев "
        "Минск»."
    )
    b = book("It was a fine day.", quoted)
    chunk = next(c for c in chunks_of(b) if "Queen" in c.text)
    with make_check(tmp_path, voice) as check:
        assert check.uncheckable(c.text for c in chunks_of(b) if c.speakable) == ""
        convert_book(b, voice, tmp_path / "book.m4b", workdir=tmp_path / "work", checked=check)

    (kokoro,) = FakeKokoroServer.made
    assert kokoro.texts == [chunk.text]  # the whole chunk, once
    assert [text for text, _seed in voice.requests if "Москва" in text] == [chunk.text] * 2
    assert check.read_by_fallback == [chunk.id]
    assert check.note is not None
    assert_every_word_is_in_the_book(b, tmp_path / "work")
    assert (tmp_path / "book.m4b").is_file()


def test_a_book_in_another_language_is_refused(tmp_path: Path) -> None:
    check = make_check(tmp_path, SkippingVoice(), language="de")
    assert check.uncheckable(["Guten Tag."]) == (
        "the listen-back check only hears English so far; a standard voice can make this book"
    )
    assert make_check(tmp_path, SkippingVoice(), language="en-GB").uncheckable(["Hi."]) == ""
    assert make_check(tmp_path, SkippingVoice(), language=None).uncheckable(["Hi."]) == ""


def test_a_recogniser_that_hears_nothing_stops_the_book_early(tmp_path: Path) -> None:
    class Deaf:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe(self, wav: Path) -> str:
            self.calls += 1
            return ""

    deaf = Deaf()
    voice = SkippingVoice()
    check = make_check(tmp_path, voice, deaf)
    with pytest.raises(listen_back.RecogniserDeaf) as raised:
        convert_book(book("It was a fine day, and the sun was warm."), voice,
                     tmp_path / "b.m4b", workdir=tmp_path / "w", checked=check)  # fmt: skip
    assert deaf.calls == listen_back.DEAF_AFTER  # not the whole plan for every chunk
    assert len(check.read_by_fallback) <= 1  # at most the one-word title, before it's clear
    assert not spoken_check.not_the_builds_fault(raised.value)


def test_once_the_recogniser_has_heard_words_silence_is_a_skip_not_deafness(
    tmp_path: Path,
) -> None:
    class SilentAfterFirst(Ears):
        def transcribe(self, wav: Path) -> str:
            return super().transcribe(wav) if not self.heard else ""

    voice = SkippingVoice()
    check = make_check(tmp_path, voice, SilentAfterFirst())
    convert_book(book("It was a fine day.", "The sun was warm and bright."), voice,
                 tmp_path / "b.m4b", workdir=tmp_path / "w", checked=check)  # fmt: skip
    assert len(check.read_by_fallback) == 2  # each retried, then read by Kokoro: not "deaf"


def test_a_voice_that_stops_asking_for_the_check_is_voiced_once(tmp_path: Path) -> None:
    """After Kokoro takes over from the premium voice (the card failed), ``listen_back`` is
    False: chunks are voiced once, unchecked."""
    ears = Ears()
    voice = SkippingVoice()
    voice.listen_back = False
    with make_check(tmp_path, voice, ears) as check:
        convert_book(book("It was a fine day."), voice, tmp_path / "b.m4b",
                     workdir=tmp_path / "w", checked=check)  # fmt: skip
    assert ears.heard == [] and len(voice.requests) == 2  # the title and the sentence


def test_kokoro_fallback_needs_a_fallback_voice() -> None:
    with pytest.raises(ValueError, match="fallback"):
        listen_back.SpokenTextCheck(
            SkippingVoice(), listen_back.listener_for(Ears(), PREP), fallback=None
        )


def test_the_listener_uses_the_book_s_numbers_and_respellings(tmp_path: Path) -> None:
    from tomecast.pronunciations import Pronunciation, Pronunciations

    prep = TextPrep.for_language(
        "en", Pronunciations((Pronunciation("Hermione", "her-MY-oh-nee"),))
    )

    class Recogniser:  # writes digits and the name, as real recognisers do
        def transcribe(self, wav: Path) -> str:
            return re.sub("her-my-oh-nee", "Hermione",
                          heard(wav).replace("eighteen sixty-five", "1865"))  # fmt: skip

    listener = listen_back.listener_for(Recogniser(), prep)
    wav = tmp_path / "a.wav"
    text = prep.body("In 1865 Hermione left the house at once.")
    write_speech(wav, text, RATE)
    passed, comparison = listener.check(text, wav)
    assert passed, comparison.describe()


@pytest.mark.parametrize("letter", ["V", "X", "v", "x"])
def test_a_letter_kept_as_written_passes_when_heard_with_a_full_stop(
    tmp_path: Path, letter: str
) -> None:
    # Moonshine writes a lone "V" as "V.", which the book's text prep would read as "five."
    # On a 3090 that failed every try of the premium voice, and Kokoro read the chunk.
    class Recogniser:
        def transcribe(self, wav: Path) -> str:
            return heard(wav).upper() + "."

    listener = listen_back.listener_for(Recogniser(), PREP)
    wav = tmp_path / "a.wav"
    assert PREP.body(letter) == letter
    write_speech(wav, letter, RATE)
    passed, comparison = listener.check(letter, wav)
    assert passed, comparison.describe()


# --- Building the check for an engine ---------------------------------------------------------


def test_for_engine_builds_nothing_for_kokoro(tmp_path: Path) -> None:
    class Kokoro:
        label = "Kokoro (af_heart)"
        sample_rate = 24_000
        seed = 42

    assert listen_back.for_engine(tmp_path, Kokoro(), prep=PREP, language="en") is None


def test_for_engine_runs_the_recogniser_and_kokoro_on_the_voice_s_own_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(listen_back, "RecogniserServer", FakeRecogniserServer)
    voice = SkippingVoice()
    voice.builds = {"audiocpp-vulkan": Path("/builds/v"), "espeak-ng": Path("/builds/e")}
    check = listen_back.for_engine(tmp_path, voice, prep=PREP, language="en")
    assert check is not None and check.on_unfixable == "kokoro"  # the default
    (recogniser,) = FakeRecogniserServer.made
    assert recogniser.kwargs == {"executable": voice.executable, "builds": voice.builds}
    assert not recogniser.started  # started with the conversion...

    with check:
        assert recogniser.started
        convert_book(book(STUBBORN), voice, tmp_path / "b.m4b", workdir=tmp_path / "w",
                     checked=check)  # fmt: skip
    assert recogniser.closed  # ...and stopped with it
    (kokoro,) = FakeKokoroServer.made
    assert kokoro.backend == "cpu" and kokoro.closed
    assert kokoro.kwargs["executable"] == voice.executable
    assert kokoro.kwargs["builds"] == voice.builds and kokoro.kwargs["threads"] == 4


def test_for_engine_can_be_given_the_run_s_builds_and_the_names_for_the_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The premium voice's own builds leave out eSpeak (it doesn't use it), but Kokoro does:
    the run's builds, as prepared, are given instead."""
    monkeypatch.setattr(listen_back, "RecogniserServer", FakeRecogniserServer)
    voice = SkippingVoice()
    voice.builds = {"audiocpp-vulkan": Path("/builds/v")}
    run = {"audiocpp-vulkan": Path("/builds/v"), "espeak-ng": Path("/builds/e")}
    check = listen_back.for_engine(
        tmp_path, voice, prep=PREP, language="en", builds=run,
        voice_name="the premium voice", fallback_name="Kokoro's George (similar British voice)",
    )  # fmt: skip
    assert check is not None
    with check:
        convert_book(book(STUBBORN), voice, tmp_path / "b.m4b", workdir=tmp_path / "w",
                     checked=check)  # fmt: skip
    (kokoro,) = FakeKokoroServer.made
    assert kokoro.kwargs["builds"] == run
    assert check.note == (
        "Kokoro's George (similar British voice) read 1 piece of text that the premium voice "
        "kept leaving words out of."
    )


def test_a_recogniser_that_wont_start_stops_nothing_else_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken(FakeRecogniserServer):
        def start(self) -> None:
            raise MissingAudioError("no")

    monkeypatch.setattr(listen_back, "RecogniserServer", Broken)
    check = listen_back.for_engine(tmp_path, SkippingVoice(), prep=PREP, language="en")
    assert check is not None
    with pytest.raises(MissingAudioError):
        check.start()
    assert FakeRecogniserServer.made[-1].closed
