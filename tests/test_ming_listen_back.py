"""The premium voice plugged into the listen-back check (#65's tomecast.listen_back): Ming asks
for it, the conversion loop runs it for every chunk, and Kokoro reads a chunk nothing fixes.
Against the fake audio.cpp server, for the voice, the speech recogniser beside it (the same
build, on its CPU) and Kokoro: the recogniser hears what the voice said last, less the words
a test says the voice left out (``FAKE_HEARD_LAST``, ``FAKE_LEAVES_OUT``)."""

import json
from pathlib import Path

import pytest
from epub_factory import NavPoint, Page, build_epub
from fake_engine import write_fake_server
from fake_speech import write_speech

from tomecast import listen_back, spoken_check, voices
from tomecast.audio import wav_info, write_silence
from tomecast.book import Book
from tomecast.convert import (
    ConversionCancelled,
    ConversionControl,
    ConversionProgress,
    MissingAudioError,
    convert_book,
    plan_chunks,
)
from tomecast.downloads import Cancelled
from tomecast.engines import ming, recogniser
from tomecast.engines.audiocpp import AUDIOCPP_VULKAN, ESPEAK_NG, KokoroServer
from tomecast.engines.ming import AutoMing, MingServer
from tomecast.readers import read_book
from tomecast.textprep import TextPrep

QUEEN = "Alice saw the Queen of Hearts walking slowly across the croquet ground."
_DEVICES = json.dumps(
    {
        "schema_version": 1,
        "devices": [
            {"backend": "vulkan", "index": 0, "name": "Vulkan0", "type": "gpu",
             "description": "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU",
             "memory": {"free_bytes": 7_000_000_000, "total_bytes": 8_000_000_000}},
        ],
    }
)  # fmt: skip


@pytest.fixture
def fake_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    monkeypatch.setenv("FAKE_HEARD_LAST", "1")
    monkeypatch.setenv("FAKE_DEVICES", _DEVICES)
    build = tmp_path / "engine"
    build.mkdir()
    return write_fake_server(build / "audiocpp_server")


@pytest.fixture
def builds(tmp_path: Path, fake_server: Path) -> dict[str, Path]:
    """The run's builds as prepared: the engine, and eSpeak, which only Kokoro uses."""
    espeak = tmp_path / "espeak"
    (espeak / "espeakng_loader" / "espeak-ng-data").mkdir(parents=True)
    return {AUDIOCPP_VULKAN.slot: fake_server.parent, ESPEAK_NG.slot: espeak}


def leaves_out(monkeypatch: pytest.MonkeyPatch, words: str, longer_than: int) -> None:
    """Ming leaves ``words`` out of any text longer than ``longer_than`` characters."""
    monkeypatch.setenv("FAKE_LEAVES_OUT", json.dumps([["ming", words, longer_than]]))


def _events(tmp_path: Path, kind: str) -> list[dict[str, object]]:
    lines = (tmp_path / "fake.log").read_text().splitlines()
    return [event for event in map(json.loads, lines) if event["event"] == kind]


def _voiced(tmp_path: Path, model: str = "ming") -> list[dict[str, object]]:
    return [event for event in _events(tmp_path, "voiced") if event["model"] == model]


def _inputs(tmp_path: Path, model: str = "ming") -> list[str]:
    return [str(event["body"]["input"]) for event in _voiced(tmp_path, model)]  # type: ignore[index]


def _starts(tmp_path: Path, model: str) -> list[dict[str, object]]:
    return [
        start
        for start in _events(tmp_path, "start")
        if start["config"]["models"][0]["id"] == model  # type: ignore[index]
    ]


@pytest.fixture
def book(tmp_path: Path) -> Book:
    pages = [
        Page("c1.xhtml", "<p>It was a bright day. The garden was full of roses.</p>"),
        Page("c2.xhtml", f"<p>{QUEEN} Everyone bowed low.</p>"),
    ]
    toc = [NavPoint("Chapter 1", "c1.xhtml"), NavPoint("Chapter 2", "c2.xhtml")]
    return read_book(build_epub(tmp_path / "alice.epub", pages, toc=toc, title="Alice"))


def _ming(tmp_path: Path, script: Path, builds: dict[str, Path]) -> MingServer:
    return MingServer(tmp_path / "data", executable=script, builds=builds, startup_timeout=20)


def _check(tmp_path: Path, engine: object, builds: dict[str, Path]) -> listen_back.SpokenTextCheck:
    """The check as the command line and the window make it, for UK_George."""
    check = voices.listen_back_check(
        tmp_path / "data", engine, ming.DEFAULT_VOICE, prep=TextPrep.for_language("en"),
        language="en", builds=builds,
    )  # fmt: skip
    assert check is not None
    return check


def _every_chunk(book: Book) -> list[str]:
    return [c.text for chunks in plan_chunks(book, ming.MAX_CHARS) for c in chunks if c.speakable]


# --- Asking for the check ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("premium", "kokoro", "named"),
    [
        ("UK_George", "bm_george", "Kokoro's George (similar British voice)"),
        ("UK_Charlotte", "bf_emma", "Kokoro's Emma (similar British voice)"),
        ("US_Emma", "af_heart", "Kokoro's Heart (similar American voice)"),
        ("US_James", "am_michael", "Kokoro's Michael (similar American voice)"),
    ],
)
def test_the_premium_voice_asks_for_the_check_with_its_closest_kokoro_voice(
    tmp_path: Path, fake_server: Path, premium: str, kokoro: str, named: str
) -> None:
    engine = MingServer(tmp_path / "data", voice=premium, executable=fake_server)
    assert engine.listen_back
    assert engine.fallback_voice == kokoro  # the same voice that takes over if the card fails
    assert engine.voice_speed == 1.0  # so Kokoro speaks at 1.0 too: the book is stretched later
    assert ming.kokoro_name(premium) == named
    engine.switched_to = kokoro  # Kokoro took over: it doesn't skip, so nothing is checked
    assert not engine.listen_back


def test_kokoro_doesnt_ask_for_the_check(tmp_path: Path, fake_server: Path) -> None:
    kokoro = KokoroServer(tmp_path / "data", executable=fake_server)
    check = voices.listen_back_check(
        tmp_path / "data", kokoro, "af_heart", prep=TextPrep.for_language("en"), language="en"
    )
    assert check is None


def test_the_check_and_the_premium_voice_agree_on_languages() -> None:
    """The premium voice reads only what the recogniser hears, so no book it reads is refused
    by the check for its language (and routing sends the others to Kokoro first)."""
    assert ming.CHECKED_LANGUAGES <= recogniser.LANGUAGES
    assert {"en"} == ming.CHECKED_LANGUAGES


def test_pieces_made_before_the_check_are_never_reused_as_checked() -> None:
    assert ming.work_key("UK_George").endswith("/spoken-check=on")
    # 0.2.x and the preview keyed them "off" (or not at all): another work folder.
    assert "spoken-check=off" not in ming.work_key("UK_George")


# --- A whole book --------------------------------------------------------------------------------


def test_a_chunk_that_skips_is_voiced_again_in_pieces_until_every_word_is_heard(
    tmp_path: Path,
    fake_server: Path,
    builds: dict[str, Path],
    book: Book,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leaves_out(monkeypatch, "of Hearts ", 40)
    engine = _ming(tmp_path, fake_server, builds)
    with engine:
        with _check(tmp_path, engine, builds) as check:
            result = convert_book(
                book, engine, tmp_path / "alice.m4b", workdir=tmp_path / "work", checked=check
            )
        assert check.note is None  # nothing went to Kokoro
    assert result.output.is_file()

    # The recogniser: the voice's own build, on its CPU, started and stopped with the book.
    (ears,) = _starts(tmp_path, recogniser.MODEL_ID)
    assert ears["exe"] == str(fake_server)
    assert ears["config"]["backend"] == "cpu"  # type: ignore[index]
    assert ears["config"]["models"][0]["family"] == "moonshine_asr"  # type: ignore[index]
    voiced = _inputs(tmp_path)
    assert len(_events(tmp_path, "transcribed")) == len(voiced)  # every voicing was heard
    # The whole chunk, again with a new seed, then (80 characters is still too long) pieces
    # of at most 40, which come out whole: nothing lost, nothing voiced twice.
    queen = [i for i, text in enumerate(voiced) if "Queen" in text or "croquet" in text]
    attempts = [voiced[i] for i in queen]
    assert attempts[:2] == [QUEEN, QUEEN]
    assert all(len(piece) <= 40 for piece in attempts[2:])
    assert " ".join(attempts[2:]) == QUEEN
    seeds = [_voiced(tmp_path)[i]["body"]["options"]["seed"] for i in queen]  # type: ignore[index]
    assert len(set(seeds)) == len(seeds)  # no seed twice for one chunk
    assert engine.seed == 42  # put back after every retry
    # Every other chunk once, and every chunk of the book reached the audio.
    others = [text for i, text in enumerate(voiced) if i not in queen]
    assert sorted(others) == sorted(t for t in _every_chunk(book) if t != QUEEN)
    assert _voiced(tmp_path, "kokoro") == []


def test_a_chunk_nothing_fixes_is_read_by_the_closest_kokoro_voice(
    tmp_path: Path,
    fake_server: Path,
    builds: dict[str, Path],
    book: Book,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The maintainer's choice (#65): Kokoro reads that one whole chunk, and the user is told."""
    leaves_out(monkeypatch, "of Hearts ", 0)  # however short the piece
    engine = _ming(tmp_path, fake_server, builds)
    with engine:
        with _check(tmp_path, engine, builds) as check:
            assert check.on_unfixable == "kokoro"
            result = convert_book(
                book, engine, tmp_path / "alice.m4b", workdir=tmp_path / "work", checked=check
            )
        assert check.note == (
            "Kokoro's George (similar British voice) read 1 piece of text that the premium "
            "voice kept leaving words out of."
        )
    assert result.output.is_file()

    # That one chunk, whole, once, at 1.0, on the CPU of the same build, with eSpeak from the
    # run's builds (the premium voice's own leave it out).
    (kokoro,) = _voiced(tmp_path, "kokoro")
    body = kokoro["body"]
    assert (body["input"], body["voice"], body["speed"]) == (QUEEN, "bm_george", 1.0)  # type: ignore[index]
    assert kokoro["backend"] == "cpu"
    (started,) = _starts(tmp_path, "kokoro")  # only when it was needed
    assert started["exe"] == str(fake_server)
    # (The library, not the data folder: a long data path is linked from a temp folder.)
    library = started["env"]["AUDIOCPP_ESPEAK_LIBRARY"]  # type: ignore[index]
    assert library.startswith(str(builds[ESPEAK_NG.slot]))
    # Every other chunk is the premium voice's, once, and every chunk is at its 44.1 kHz
    # (Kokoro's is resampled to match).
    for text in _every_chunk(book):
        if text != QUEEN:
            assert _inputs(tmp_path).count(text) == 1
    rates = {wav_info(w).sample_rate for w in (tmp_path / "work" / "chunks").glob("*.wav")}
    assert rates == {44_100}
    assert not ming.kokoro_took_over(tmp_path / "work")  # this isn't a takeover


def test_a_number_the_voice_keeps_cutting_is_read_by_kokoro(
    tmp_path: Path,
    fake_server: Path,
    builds: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ming says "one miles" for "one thousand miles": one word lost, which on its own would
    pass as the recogniser's noise, but it changed the number. The chunk is voiced again, in
    pieces, and then Kokoro reads all of it: no word of the book is lost."""
    road = "The old road ran for 1,000 miles across the plain."
    pages = [
        Page("c1.xhtml", "<p>It was a bright day. The garden was full of roses.</p>"),
        Page("c2.xhtml", f"<p>{road}</p>"),
    ]
    toc = [NavPoint("Chapter 1", "c1.xhtml"), NavPoint("Chapter 2", "c2.xhtml")]
    book = read_book(build_epub(tmp_path / "road.epub", pages, toc=toc, title="Road"))
    sent = TextPrep.for_language("en").body(road)
    assert "one thousand miles" in sent
    leaves_out(monkeypatch, "thousand ", 0)  # however short the piece
    engine = _ming(tmp_path, fake_server, builds)
    with engine:
        with _check(tmp_path, engine, builds) as check:
            result = convert_book(
                book, engine, tmp_path / "road.m4b", workdir=tmp_path / "work", checked=check
            )
        assert check.note == (
            "Kokoro's George (similar British voice) read 1 piece of text that the premium "
            "voice kept leaving words out of."
        )
    assert result.output.is_file()
    tries = [text for text in _inputs(tmp_path) if "miles" in text or "road" in text]
    assert tries[:2] == [sent, sent]  # the whole chunk, then again with a new seed
    assert len(tries) > 2  # then in pieces
    (kokoro,) = _voiced(tmp_path, "kokoro")
    assert kokoro["body"]["input"] == sent  # type: ignore[index]  # every word of it
    for text in _every_chunk(book):
        if text != sent:
            assert _inputs(tmp_path).count(text) == 1


def test_with_stop_a_chunk_nothing_fixes_stops_the_book_and_isnt_retried_twice(
    tmp_path: Path,
    fake_server: Path,
    builds: dict[str, Path],
    book: Book,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leaves_out(monkeypatch, "of Hearts ", 0)
    engine = _ming(tmp_path, fake_server, builds)
    with engine:
        check = listen_back.for_engine(
            tmp_path / "data", engine, prep=TextPrep.for_language("en"), language="en",
            on_unfixable="stop", builds=builds,
        )  # fmt: skip
        assert check is not None
        with check, pytest.raises(spoken_check.WordsSkippedError) as raised:
            convert_book(
                book, engine, tmp_path / "alice.m4b", workdir=tmp_path / "work", checked=check
            )
    assert isinstance(raised.value, MissingAudioError)
    assert spoken_check.not_the_builds_fault(raised.value)  # never rolls a build back
    # The check ran its whole plan once: convert's own retry didn't run it all again.
    assert _inputs(tmp_path).count(QUEEN) == 2  # the whole chunk, and one new seed
    assert not (tmp_path / "alice.m4b").exists()
    made = [wav.name for wav in (tmp_path / "work" / "chunks").glob("*.wav")]
    assert made  # the chunks before it are kept, for a resume
    assert not any(name.endswith(".partial") for name in made)


def test_with_stop_text_the_check_cant_read_is_refused_before_anything_is_voiced(
    tmp_path: Path, fake_server: Path, builds: dict[str, Path]
) -> None:
    engine = _ming(tmp_path, fake_server, builds)
    greek = "Ἐν ἀρχῇ ἦν ὁ λόγος, καὶ ὁ λόγος ἦν πρὸς τὸν θεόν."
    with engine, _check(tmp_path, engine, builds) as check:
        check.on_unfixable = "stop"
        assert check.uncheckable(["It began.", greek]) != ""
        assert check.uncheckable(["It began.", "The word was λόγος."]) == ""
        with pytest.raises(listen_back.UncheckablePiece) as raised:
            check("c001-p0001-s01", greek, lambda text: tmp_path / "never.wav")
    assert spoken_check.not_the_builds_fault(raised.value)
    assert _events(tmp_path, "transcribed") == []
    assert _events(tmp_path, "voiced") == []


def test_text_the_check_cant_read_is_read_by_kokoro_and_never_by_the_premium_voice(
    tmp_path: Path, fake_server: Path, builds: dict[str, Path]
) -> None:
    engine = _ming(tmp_path, fake_server, builds)
    greek = "Ἐν ἀρχῇ ἦν ὁ λόγος, καὶ ὁ λόγος ἦν πρὸς τὸν θεόν."
    with engine, _check(tmp_path, engine, builds) as check:
        (wav,) = check("c001-p0001-s01", greek, lambda text: tmp_path / "never.wav")
        assert wav_info(wav).sample_rate == 44_100  # matched to the premium voice's
        assert check.note == (
            "Kokoro's George (similar British voice) read 1 piece of text in another alphabet, "
            "which can't be checked for skipped words in the premium voice."
        )
    (kokoro,) = _voiced(tmp_path, "kokoro")
    assert kokoro["body"]["input"] == greek  # type: ignore[index]
    assert _voiced(tmp_path, "ming") == [] and _events(tmp_path, "transcribed") == []


def test_once_kokoro_has_taken_over_chunks_are_voiced_once_and_not_checked(
    tmp_path: Path,
    fake_server: Path,
    builds: dict[str, Path],
    book: Book,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The card fails partway: Ming's pieces were listened to, Kokoro's aren't. Every piece is
    still voiced exactly once, in order."""
    monkeypatch.setenv("FAKE_ONLY_MODEL", "ming")
    monkeypatch.setenv("FAKE_OOM_VULKAN_AFTER", "3")
    engine = AutoMing(tmp_path / "data", executable=fake_server, builds=builds, startup_timeout=20)
    with engine, _check(tmp_path, engine, builds) as check:
        convert_book(book, engine, tmp_path / "alice.m4b", workdir=tmp_path / "work", checked=check)
        assert check.note is None

    assert engine.switched_to == "bm_george" and not engine.listen_back
    pieces = _every_chunk(book)
    voiced = [(e["model"], e["body"]["input"]) for e in _events(tmp_path, "voiced")]  # type: ignore[index]
    assert [text for _, text in voiced] == pieces  # each once, in order
    assert [model for model, _ in voiced] == ["ming"] * 3 + ["kokoro"] * (len(pieces) - 3)
    # Ming's three were heard; from the piece the card failed on (which Kokoro read, whole),
    # nothing.
    assert len(_events(tmp_path, "transcribed")) == 3
    assert ming.kokoro_took_over(tmp_path / "work")


@pytest.mark.parametrize(
    ("ming_after", "premium_tries", "kokoro_tries"),
    [
        # The card fails on the chunk's second whole try: Kokoro's try is the whole chunk.
        (5, [QUEEN], [QUEEN]),
        # It fails on the second of the chunk's smaller pieces, the first having passed in the
        # premium voice: Kokoro reads that piece as the card fails, and then the whole chunk.
        (
            7,
            [QUEEN, QUEEN, "Alice saw the Queen of Hearts walking"],
            ["slowly across the croquet ground.", QUEEN],
        ),
    ],
)
def test_when_the_card_fails_inside_a_checked_chunk_kokoro_reads_all_of_that_chunk(
    tmp_path: Path,
    fake_server: Path,
    builds: dict[str, Path],
    book: Book,
    monkeypatch: pytest.MonkeyPatch,
    ming_after: int,
    premium_tries: list[str],
    kokoro_tries: list[str],
) -> None:
    """The check was retrying a chunk the premium voice left words out of when the card failed
    and Kokoro took over. That chunk is all Kokoro's, at Kokoro's 24 kHz: never part one voice,
    part the other, at two sample rates (which couldn't be joined). So its file says Kokoro
    took over, and a book stopped right after it finishes in Kokoro: the voice changes once."""
    leaves_out(monkeypatch, "of Hearts ", 40)  # QUEEN, whole; its smaller pieces come out whole
    monkeypatch.setenv("FAKE_ONLY_MODEL", "ming")
    monkeypatch.setenv("FAKE_OOM_VULKAN_AFTER", str(ming_after))
    workdir = tmp_path / "work"
    output = tmp_path / "alice.m4b"
    before, after = _every_chunk(book)[:4], _every_chunk(book)[5:]
    assert _every_chunk(book)[4] == QUEEN
    control = ConversionControl()

    def stop_after_the_queen(report: ConversionProgress) -> None:
        if report.chunks_done == 5:
            control.cancel()

    engine = AutoMing(tmp_path / "data", executable=fake_server, builds=builds, startup_timeout=20)
    with engine, _check(tmp_path, engine, builds) as check, pytest.raises(ConversionCancelled):
        convert_book(
            book, engine, output, workdir=workdir, checked=check, control=control,
            progress=stop_after_the_queen,
        )  # fmt: skip
    assert engine.switched_to == "bm_george"
    assert check.note is None  # a takeover, not a chunk the check gave to Kokoro
    assert _inputs(tmp_path) == before + premium_tries
    assert _inputs(tmp_path, "kokoro") == kokoro_tries
    # Only the premium voice's tries were heard.
    assert len(_events(tmp_path, "transcribed")) == len(before) + len(premium_tries)
    chunks = [chunk for chapter in plan_chunks(book, ming.MAX_CHARS) for chunk in chapter]
    (queen,) = [chunk for chunk in chunks if chunk.text == QUEEN]
    (made,) = (workdir / "chunks").glob(f"{queen.id}-*.wav")
    assert wav_info(made).sample_rate == 24_000
    assert ming.kokoro_took_over(workdir)

    # Started again (the card works now): Kokoro reads the rest, and everything made is kept.
    monkeypatch.delenv("FAKE_OOM_VULKAN_AFTER")
    again = AutoMing(tmp_path / "data", executable=fake_server, builds=builds, startup_timeout=20)
    again.resume_from(workdir)
    with again:
        assert voices.listen_back_check(
            tmp_path / "data", again, ming.DEFAULT_VOICE, prep=TextPrep.for_language("en"),
            language="en", builds=builds,
        ) is None  # fmt: skip
        result = convert_book(book, again, output, workdir=workdir)
    assert result.reused_chunks == 5
    assert _inputs(tmp_path) == before + premium_tries  # the premium voice never came back
    assert _inputs(tmp_path, "kokoro") == kokoro_tries + after
    assert result.output.is_file()


# --- Cancel while the check listens ---------------------------------------------------------------


def test_cancel_stops_the_recogniser_in_flight_and_the_book_resumes(
    tmp_path: Path,
    fake_server: Path,
    builds: dict[str, Path],
    book: Book,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transcript can take up to 2 minutes on a busy CPU (twice over, with its retry). Cancel
    stops the recogniser at once, the run ends as cancelled, and starting again voices the
    rest: nothing is lost."""
    import threading
    import time

    monkeypatch.setenv("FAKE_ONLY_MODEL", "asr")
    monkeypatch.setenv("FAKE_HANG_AT", "3")  # the third transcript hangs for 10 minutes
    workdir, output = tmp_path / "work", tmp_path / "alice.m4b"
    control = ConversionControl()
    engine = AutoMing(tmp_path / "data", executable=fake_server, builds=builds, startup_timeout=20)
    raised: list[BaseException] = []

    def run() -> None:
        try:
            with engine, _check(tmp_path, engine, builds) as check:
                convert_book(book, engine, output, workdir=workdir, checked=check, control=control)
        except BaseException as error:
            raised.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not ((tmp_path / "fake.log").exists() and _events(tmp_path, "hang")) and not raised:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    started = time.monotonic()
    control.cancel()
    thread.join(timeout=5)

    assert not thread.is_alive(), "Cancel waited for the recogniser"
    assert time.monotonic() - started < 5
    assert [type(error) for error in raised] == [ConversionCancelled]
    assert not _events(tmp_path, "signal")
    assert len(_starts(tmp_path, "asr")) == 1  # not restarted as if it had crashed
    assert engine.switched_to is None and not engine.fell_back
    every = _every_chunk(book)
    assert _inputs(tmp_path) == every[:3]  # the third was voiced; its transcript was cut off
    assert len(list((workdir / "chunks").glob("*.wav"))) == 2

    monkeypatch.delenv("FAKE_HANG_AT")
    again = AutoMing(tmp_path / "data", executable=fake_server, builds=builds, startup_timeout=20)
    with again, _check(tmp_path, again, builds) as check:
        result = convert_book(book, again, output, workdir=workdir, checked=check)
    assert result.reused_chunks == 2
    assert _inputs(tmp_path) == every[:3] + every[2:]  # the cut-off piece again, then the rest
    assert result.output.is_file()


def test_a_stopped_kokoro_fallback_never_starts(tmp_path: Path, fake_server: Path) -> None:
    fallback = listen_back.KokoroFallback(
        tmp_path / "data", voice="bm_george", sample_rate=44_100, executable=fake_server
    )
    fallback.abort()
    with pytest.raises(Cancelled):
        fallback("Everyone bowed low.")
    fallback.close()
    assert not (tmp_path / "fake.log").exists() or not _events(tmp_path, "start")


# --- Which voice finishes a book that's started again -------------------------------------------


def _chunks(tmp_path: Path, *rates: int) -> Path:
    workdir = tmp_path / "work"
    (workdir / "chunks").mkdir(parents=True)
    for number, rate in enumerate(rates):
        write_speech(workdir / "chunks" / f"c{number}.wav", "Hello.", rate)
    return workdir


def test_only_kokoros_own_pieces_say_it_took_over(tmp_path: Path) -> None:
    assert not ming.kokoro_took_over(tmp_path / "nothing yet")
    # The premium voice's pieces, and those Kokoro read for the check (resampled to match).
    premium = _chunks(tmp_path / "a", 44_100, 44_100)
    (premium / "chunks" / "broken.wav").write_bytes(b"RIFF")  # left for convert to judge
    assert not ming.kokoro_took_over(premium)
    assert ming.kokoro_took_over(_chunks(tmp_path / "b", 44_100, 24_000))


def test_only_kokoros_pieces_say_it_started_the_book(tmp_path: Path) -> None:
    kokoro = _chunks(tmp_path / "a", 24_000, 24_000)
    assert ming.kokoro_started(kokoro) and not ming.kokoro_took_over(kokoro)
    assert not ming.kokoro_started(tmp_path / "nothing yet")
    assert not ming.kokoro_started(_chunks(tmp_path / "b", 44_100, 24_000))
    assert not ming.kokoro_started(_chunks(tmp_path / "c", 44_100))


def test_a_scene_breaks_silence_is_no_voices(tmp_path: Path) -> None:
    kokoro = _chunks(tmp_path / "a", 24_000, 24_000)
    write_silence(kokoro / "chunks" / "break.wav", 0.8, 44_100)
    assert ming.kokoro_started(kokoro) and not ming.kokoro_took_over(kokoro)
    mixed = _chunks(tmp_path / "b", 44_100, 24_000)
    write_silence(mixed / "chunks" / "break.wav", 0.8, 24_000)
    assert ming.kokoro_took_over(mixed) and not ming.kokoro_started(mixed)
    only = _chunks(tmp_path / "c")
    write_silence(only / "chunks" / "break.wav", 0.8, 24_000)
    assert not ming.kokoro_started(only) and not ming.kokoro_took_over(only)
