"""The graphics card failing under the premium voice (Ming, issue #11): Kokoro takes over (the
default), Ming carries on on the CPU, or the book stops and resumes later. Whichever it is,
every sentence is spoken: the pieces Ming made are kept, each other piece is voiced exactly
once, in order, and a book of mixed voices (44.1 and 24 kHz) is packaged as one.

All against the fake audio.cpp server, which can fail one model on the card only, or lose the
card altogether."""

import json
import re
import subprocess
from pathlib import Path

import imageio_ffmpeg  # type: ignore[import-untyped]
import pytest
from epub_factory import NavPoint, Page, build_epub
from fake_engine import write_fake_server

from tomecast import speed
from tomecast.audio import wav_info
from tomecast.book import Book, Chapter
from tomecast.chunking import Chunk
from tomecast.convert import (
    ConversionCancelled,
    ConversionControl,
    ConversionProgress,
    convert_book,
    plan_chunks,
)
from tomecast.engines import audiocpp, ming
from tomecast.engines.audiocpp import CPU_FALLBACK_NOTE, EngineError
from tomecast.engines.ming import AutoMing, BookPosition, CardStopped, switch_note
from tomecast.readers import read_book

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
    monkeypatch.setenv("FAKE_DEVICES", _DEVICES)
    return write_fake_server(tmp_path / "audiocpp_server")


@pytest.fixture
def book(tmp_path: Path) -> Book:
    """Three chapters of a few sentences each: one piece per sentence, with titles."""
    sentences = [
        "Alice sat by the river. The sun was warm. Her sister read a book.",
        "A white rabbit ran past. It looked at a watch. It said it was late.",
        "Alice ran after it. She fell down a deep hole. She fell for a long time.",
    ]
    pages = [Page(f"c{i}.xhtml", f"<p>{text}</p>") for i, text in enumerate(sentences, 1)]
    toc = [NavPoint(f"Chapter {i}", f"c{i}.xhtml") for i in range(1, 4)]
    return read_book(build_epub(tmp_path / "alice.epub", pages, toc=toc, title="Alice"))


def _pieces(book: Book) -> list[Chunk]:
    """The pieces the book is voiced in, in order (the titles included)."""
    return [c for chunks in plan_chunks(book, ming.MAX_CHARS) for c in chunks if c.speakable]


def _events(tmp_path: Path, kind: str = "voiced") -> list[dict[str, object]]:
    path = tmp_path / "fake.log"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    return [event for event in events if event["event"] == kind]


def _starts(tmp_path: Path) -> list[str]:
    """The model each engine start loaded, in order."""
    return [str(e["config"]["models"][0]["id"]) for e in _events(tmp_path, "start")]  # type: ignore[index]


def _voiced(tmp_path: Path) -> list[tuple[str, str, str]]:
    """(model, backend, text) of each piece voiced, in order."""
    return [
        (str(e["model"]), str(e["backend"]), str(e["body"]["input"]))  # type: ignore[index]
        for e in _events(tmp_path)
    ]


def _engine(tmp_path: Path, script: Path, **kwargs: object) -> AutoMing:
    return AutoMing(tmp_path / "data", executable=script, startup_timeout=20, **kwargs)  # type: ignore[arg-type]


def _convert(
    book: Book, engine: AutoMing, output: Path, workdir: Path, **kwargs: object
) -> tuple[list[ConversionProgress], object]:
    """Convert as the command line and the window do: the engine knows where the book is,
    and a book Kokoro took over before finishes in Kokoro."""
    position = BookPosition(_pieces_all(book))
    engine.where = position.where
    engine.resume_from(workdir)
    seen: list[ConversionProgress] = []

    def progress(report: ConversionProgress) -> None:
        position.update(report.chunks_done)
        seen.append(report)

    with engine:
        result = convert_book(book, engine, output, workdir=workdir, progress=progress, **kwargs)  # type: ignore[arg-type]
    return seen, result


def _pieces_all(book: Book) -> list[Chunk]:
    """Every piece convert_book goes through, speakable or not (progress counts them all)."""
    return [c for chunks in plan_chunks(book, ming.MAX_CHARS) for c in chunks]


def _sample_rate(path: Path) -> int:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True).stderr
    found = re.search(rb"Audio: .*?, (\d+) Hz", out)
    assert found, out
    return int(found.group(1))


def _duration(path: Path) -> float:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True).stderr
    found = re.search(rb"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", out)
    assert found, out
    hours, minutes, seconds = found.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


# --- Kokoro takes over (the default) ------------------------------------------------------------


def test_kokoro_takes_over_when_the_card_runs_out_of_memory_mid_book(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    pieces = [c.text for c in _pieces(book)]
    premium = 6  # Ming voices the first six pieces; the card is full from the seventh
    monkeypatch.setenv("FAKE_ONLY_MODEL", "ming")
    monkeypatch.setenv("FAKE_OOM_VULKAN_AFTER", str(premium))
    engine = _engine(tmp_path, fake_server, speed=1.5)
    workdir = tmp_path / "work"

    _seen, result = _convert(book, engine, tmp_path / "alice.m4b", workdir)

    voiced = _voiced(tmp_path)
    # Every piece exactly once, in order: Ming's six, then Kokoro for each of the rest.
    assert [text for _, _, text in voiced] == pieces
    assert [model for model, _, _ in voiced] == ["ming"] * premium + ["kokoro"] * (
        len(pieces) - premium
    )
    # The one Ming request the card refused was voiced again by Kokoro, not skipped.
    (refused,) = _events(tmp_path, "out of memory")
    assert refused["body"]["input"] == pieces[premium]  # type: ignore[index]
    # Kokoro runs where it would: here the card still works for it.
    assert {backend for model, backend, _ in voiced if model == "kokoro"} == {"vulkan"}
    kokoro_bodies = [e["body"] for e in _events(tmp_path) if e["model"] == "kokoro"]
    # The closest Kokoro voice, at voice speed 1.0: the user's 1.5x is the stretch, as for Ming.
    assert {(b["voice"], b["speed"]) for b in kokoro_bodies} == {("bm_george", 1.0)}  # type: ignore[index]
    assert (engine.voice_speed, engine.tempo) == (1.0, 1.5)

    # Said once, naming the voice and the chapters in the premium voice. Six pieces are
    # chapter 1 (title and three sentences) and the first two of chapter 2.
    assert engine.switched_to == "bm_george"
    assert engine.warning == (
        "The graphics card stopped working, so the rest of this book uses Kokoro's George "
        "(similar British voice). Chapter 1 and the start of chapter 2 are in the premium voice."
    )
    assert engine.fell_back and engine.out_of_memory  # proves nothing, never blamed on it
    assert engine.label == "Ming (UK_George) and Kokoro (bm_george)"

    # Mixed voices, packaged as one: the pieces stay at their own rates in the work folder,
    # and the book is one 44.1 kHz file as long as all of them.
    rates = sorted(wav_info(wav).sample_rate for wav in (workdir / "chunks").glob("*.wav"))
    assert rates == [24_000] * (len(pieces) - premium) + [44_100] * premium
    assert _sample_rate(result.output) == 44_100  # type: ignore[attr-defined]
    length = result.chapters[-1].end_seconds  # type: ignore[attr-defined]
    assert _duration(result.output) == pytest.approx(length, abs=0.1)  # type: ignore[attr-defined]


def test_kokoro_takes_over_on_the_cpu_when_the_card_is_lost(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    pieces = [c.text for c in _pieces(book)]
    monkeypatch.setenv("FAKE_CARD_LOST_AFTER", "3")  # the device is lost, for everything
    engine = _engine(tmp_path, fake_server)

    _convert(book, engine, tmp_path / "alice.m4b", tmp_path / "work")

    voiced = _voiced(tmp_path)
    assert [text for _, _, text in voiced] == pieces  # each once, in order
    assert voiced[:3] == [("ming", "vulkan", text) for text in pieces[:3]]
    assert voiced[3:] == [("kokoro", "cpu", text) for text in pieces[3:]]
    assert engine.warning is not None
    assert "Kokoro's George" in engine.warning
    assert "keeps crashing" not in engine.warning
    assert engine.fell_back and engine.out_of_memory


def test_kokoro_takes_over_from_the_start_if_the_premium_voice_wont_run_on_the_card(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_ONLY_MODEL", "ming")
    monkeypatch.setenv("FAKE_CRASH_VULKAN", "1")
    engine = _engine(tmp_path, fake_server, voice="US_Emma")

    _convert(book, engine, tmp_path / "alice.m4b", tmp_path / "work")

    voiced = _voiced(tmp_path)
    assert [text for _, _, text in voiced] == [c.text for c in _pieces(book)]
    assert {(model, backend) for model, backend, _ in voiced} == {("kokoro", "vulkan")}
    assert engine.warning == (
        "The graphics card didn't work, so this book uses Kokoro's Heart (similar American "
        "voice) instead of the premium voice."
    )


def test_kokoro_takes_over_during_the_speed_test(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first premium run on a build, card and flow-step setting measures the speed first,
    as the command line does. The card runs out of memory two requests into the test: Kokoro
    takes over with its own voice (never the premium voice's name, which Kokoro's server
    refuses), its speed is the one remembered, under its own key, nothing is filed under the
    premium voice's, and the book is made, every piece once, by Kokoro."""
    pieces = [c.text for c in _pieces(book)]
    monkeypatch.setenv("FAKE_ONLY_MODEL", "ming")
    monkeypatch.setenv("FAKE_OOM_VULKAN_AFTER", "2")
    root = tmp_path / "data"
    engine = _engine(tmp_path, fake_server, voice="US_James", speed=1.5)
    position = BookPosition(_pieces_all(book))
    engine.where = position.where

    def progress(report: ConversionProgress) -> None:
        position.update(report.chunks_done)

    with engine:
        premium_key = speed._key_of(engine)
        assert premium_key.endswith("/ming/flow=5-uniform")
        measured = speed.engine_speed(root, engine)
        assert engine.switched_to == "am_michael"
        # Kokoro's voice and the user's speed, as the takeover left them: the speed test put
        # back only what it changed itself.
        assert (engine.voice, engine.speed, engine.tempo) == ("am_michael", 1.5, 1.5)
        kokoro_key = speed._key_of(engine)
        convert_book(book, engine, tmp_path / "alice.m4b", workdir=tmp_path / "work",
                     progress=progress)  # fmt: skip

    # Kokoro's speed on the card, measured again after the takeover; nothing for the premium
    # voice, whose speed the mixed test didn't show.
    saved = json.loads((root / "speeds.json").read_text())["speeds"]
    assert list(saved) == [kokoro_key]
    assert kokoro_key.endswith("/vulkan/NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU")
    assert saved[kokoro_key]["speedup"] == measured
    # Every Kokoro request, the test's and the book's, named a Kokoro voice.
    kokoro_voices = {e["body"]["voice"] for e in _events(tmp_path) if e["model"] == "kokoro"}  # type: ignore[index]
    assert kokoro_voices == {audiocpp.DEFAULT_VOICE, "am_michael"}
    book_voiced = _voiced(tmp_path)[-len(pieces) :]
    assert book_voiced == [("kokoro", "vulkan", text) for text in pieces]  # each once, in order
    book_bodies = [e["body"] for e in _events(tmp_path)][-len(pieces) :]
    assert {(b["voice"], b["speed"]) for b in book_bodies} == {("am_michael", 1.0)}  # type: ignore[index]
    # Nothing of the book was voiced before the takeover, and the note says so.
    assert engine.warning == (
        "The graphics card didn't work, so this book uses Kokoro's Michael (similar American "
        "voice) instead of the premium voice."
    )
    assert engine.fell_back and engine.out_of_memory  # never blamed on the build


@pytest.mark.parametrize(
    ("premium", "kokoro"),
    [
        ("UK_George", "bm_george"),
        ("UK_Charlotte", "bf_emma"),
        ("US_Emma", "af_heart"),
        ("US_James", "am_michael"),
    ],
)
def test_each_premium_voice_has_a_close_kokoro_voice(premium: str, kokoro: str) -> None:
    voice, name, accent = ming.KOKORO_MATCH[premium]
    assert voice == kokoro
    # Same accent and gender: the prefix says both (b = British, a = American; f/m).
    assert voice[0] == ("b" if premium.startswith("UK") else "a")
    assert accent == ("British" if premium.startswith("UK") else "American")
    assert name.lower() == voice.split("_")[1]
    assert set(ming.KOKORO_MATCH) == set(ming.VOICES)


# --- What isn't the card failing ----------------------------------------------------------------


def test_an_error_the_engine_answers_with_isnt_the_card_failing(
    tmp_path: Path, fake_server: Path
) -> None:
    with _engine(tmp_path, fake_server) as engine, pytest.raises(EngineError, match="broke"):
        engine.synthesize("It EXPLODEs.", tmp_path / "out.wav")
    assert engine.switched_to is None


# --- Ming on the CPU ("cpu") --------------------------------------------------------------------


def test_with_cpu_the_premium_voice_carries_on_on_the_cpu(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    pieces = [c.text for c in _pieces(book)]
    monkeypatch.setenv("FAKE_ONLY_MODEL", "ming")
    monkeypatch.setenv("FAKE_OOM_VULKAN_AFTER", "4")
    engine = _engine(tmp_path, fake_server, if_card_fails="cpu")

    _convert(book, engine, tmp_path / "alice.m4b", tmp_path / "work")

    voiced = _voiced(tmp_path)
    assert [text for _, _, text in voiced] == pieces
    assert [(m, b) for m, b, _ in voiced] == [("ming", "vulkan")] * 4 + [("ming", "cpu")] * (
        len(pieces) - 4
    )
    assert engine.warning == ming.CPU_NOTE  # "much slower", whatever the card did
    assert engine.out_of_memory  # and never blamed on the build
    assert engine.switched_to is None


def test_with_cpu_a_lost_card_also_carries_on_on_the_cpu(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CARD_LOST_AFTER", "2")
    engine = _engine(tmp_path, fake_server, if_card_fails="cpu")
    _convert(book, engine, tmp_path / "alice.m4b", tmp_path / "work")
    voiced = _voiced(tmp_path)
    assert {(m, b) for m, b, _ in voiced[2:]} == {("ming", "cpu")}
    assert engine.warning == ming.CPU_NOTE


def test_with_cpu_a_card_that_wont_start_means_the_cpu(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CRASH_VULKAN", "1")
    with _engine(tmp_path, fake_server, if_card_fails="cpu") as engine:
        assert engine.backend == "cpu"
        assert engine.warning == ming.cpu_at_start_note(CPU_FALLBACK_NOTE)  # "much slower"


# --- Stopping, and resuming on a working card ("stop") ------------------------------------------


def test_with_stop_the_book_stops_and_resumes_on_a_working_card(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    pieces = [c.text for c in _pieces(book)]
    monkeypatch.setenv("FAKE_ONLY_MODEL", "ming")
    monkeypatch.setenv("FAKE_OOM_VULKAN_AFTER", "5")
    workdir = tmp_path / "work"
    output = tmp_path / "alice.m4b"

    with pytest.raises(CardStopped, match="stopped working"):
        _convert(book, _engine(tmp_path, fake_server, if_card_fails="stop"), output, workdir)
    assert not output.exists()
    assert len(list((workdir / "chunks").glob("*.wav"))) == 5  # what was made is kept
    assert [text for _, _, text in _voiced(tmp_path)] == pieces[:5]

    monkeypatch.delenv("FAKE_OOM_VULKAN_AFTER")  # the card works again
    _seen, result = _convert(
        book, _engine(tmp_path, fake_server, if_card_fails="stop"), output, workdir
    )

    assert result.reused_chunks == 5  # type: ignore[attr-defined]
    # Across both runs, every piece voiced exactly once, in order, all by Ming.
    assert _voiced(tmp_path) == [("ming", "vulkan", text) for text in pieces]
    assert _sample_rate(output) == 44_100


def test_a_book_kokoro_took_over_finishes_in_kokoro_when_started_again(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stopped after Kokoro took over, then started again on a working card: the pieces made so
    far (Ming's and Kokoro's) are kept, nothing is voiced twice, and Kokoro reads the rest, so
    the book changes voice once, not back and forth."""
    pieces = [c.text for c in _pieces(book)]
    monkeypatch.setenv("FAKE_ONLY_MODEL", "ming")
    monkeypatch.setenv("FAKE_OOM_VULKAN_AFTER", "4")
    workdir = tmp_path / "work"
    output = tmp_path / "alice.m4b"
    control = ConversionControl()
    engine = _engine(tmp_path, fake_server)
    position = BookPosition(_pieces_all(book))
    engine.where = position.where

    def stop_two_pieces_after_the_switch(report: ConversionProgress) -> None:
        position.update(report.chunks_done)
        if engine.switched_to and len(_events(tmp_path)) >= 6:
            control.cancel()

    with engine, pytest.raises(ConversionCancelled):
        convert_book(
            book, engine, output, workdir=workdir, control=control,
            progress=stop_two_pieces_after_the_switch,
        )  # fmt: skip
    first = _voiced(tmp_path)
    assert [m for m, _, _ in first] == ["ming"] * 4 + ["kokoro"] * 2

    monkeypatch.delenv("FAKE_OOM_VULKAN_AFTER")  # the card works again
    again = _engine(tmp_path, fake_server)
    _seen, result = _convert(book, again, output, workdir)

    assert result.reused_chunks == 6  # type: ignore[attr-defined]
    voiced = _voiced(tmp_path)
    assert [text for _, _, text in voiced] == pieces  # each once, in order, across both runs
    assert [m for m, _, _ in voiced] == ["ming"] * 4 + ["kokoro"] * (len(pieces) - 4)
    assert {b for m, b, _ in voiced if m == "kokoro"} == {"vulkan"}  # on the card that works
    assert _starts(tmp_path)[-1] == "kokoro"  # Ming wasn't even started the second time
    assert again.switched_to == "bm_george" and not again.listen_back
    assert again.warning == (
        "The graphics card stopped working the last time, so Kokoro's George (similar British "
        "voice) reads the rest of this book, as it started to."
    )
    assert again.label == "Ming (UK_George) and Kokoro (bm_george)"  # the narrators credited
    assert _sample_rate(output) == 44_100


def _start_in_kokoro(
    tmp_path: Path, script: Path, book: Book, workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first run where the premium voice never voiced anything: it won't start on the card, so
    Kokoro reads from the first piece, and the run is stopped after four."""
    monkeypatch.setenv("FAKE_ONLY_MODEL", "ming")
    monkeypatch.setenv("FAKE_CRASH_VULKAN", "1")
    _stopped_after(4, tmp_path, script, book, workdir)
    monkeypatch.delenv("FAKE_CRASH_VULKAN")
    assert ming.kokoro_started(workdir) and not ming.kokoro_took_over(workdir)


def _stopped_after(
    pieces: int, tmp_path: Path, script: Path, book: Book, workdir: Path
) -> AutoMing:
    """A run cancelled once it has voiced this many pieces itself."""
    before = len(_events(tmp_path)) if (tmp_path / "fake.log").exists() else 0
    control = ConversionControl()
    engine = _engine(tmp_path, script)
    engine.resume_from(workdir)

    def stop(report: ConversionProgress) -> None:
        if (tmp_path / "fake.log").exists() and len(_events(tmp_path)) >= before + pieces:
            control.cancel()

    with engine, pytest.raises(ConversionCancelled):
        convert_book(
            book, engine, tmp_path / "alice.m4b", workdir=workdir, control=control, progress=stop
        )
    return engine


def _rates(workdir: Path) -> list[int]:
    """The sample rate of each piece in the work folder, in reading order."""
    return [wav_info(wav).sample_rate for wav in sorted((workdir / "chunks").glob("*.wav"))]


def test_a_book_kokoro_started_is_read_again_by_the_premium_voice_once_it_works(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The card failed before the premium voice had voiced anything. That kept the book in
    Kokoro for good; now the next run reads all of it in the premium voice, and says so."""
    pieces = [c.text for c in _pieces(book)]
    workdir, output = tmp_path / "work", tmp_path / "alice.m4b"
    _start_in_kokoro(tmp_path, fake_server, book, workdir, monkeypatch)
    assert _rates(workdir) == [24_000] * 4

    again = _engine(tmp_path, fake_server)
    _seen, result = _convert(book, again, output, workdir)

    assert _voiced(tmp_path) == [
        *(("kokoro", "vulkan", text) for text in pieces[:4]),
        *(("ming", "vulkan", text) for text in pieces),  # each once, from the beginning
    ]
    assert result.reused_chunks == 0  # type: ignore[attr-defined]
    assert _rates(workdir) == [44_100] * len(pieces)  # one voice in the finished book
    assert again.switched_to is None and again.label == "Ming (UK_George)"
    assert again.warning == (
        "The graphics card didn't work the last time, so Kokoro's George (similar British "
        "voice) had started this book. The premium voice reads all of it this time, from the "
        "beginning."
    )


@pytest.mark.parametrize("fails", ["as it starts", "on the first piece"])
def test_kokoro_keeps_what_it_read_if_the_card_fails_again_first(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    pieces = [c.text for c in _pieces(book)]
    workdir = tmp_path / "work"
    _start_in_kokoro(tmp_path, fake_server, book, workdir, monkeypatch)
    if fails == "as it starts":
        monkeypatch.setenv("FAKE_CRASH_VULKAN", "1")
    else:
        monkeypatch.setenv("FAKE_OOM_VULKAN_AFTER", "0")

    again = _engine(tmp_path, fake_server)
    _convert(book, again, tmp_path / "alice.m4b", workdir)

    voiced = _voiced(tmp_path)
    assert {model for model, _, _ in voiced} == {"kokoro"}
    # Starting: Kokoro's four are reused. On the first piece: Kokoro reads that one again (the
    # premium voice was to replace it), and reuses the other three.
    repeated = [] if fails == "as it starts" else pieces[:1]
    assert [text for _, _, text in voiced] == pieces[:4] + repeated + pieces[4:]
    assert _rates(workdir) == [24_000] * len(pieces)
    assert again.warning == switch_note("UK_George")  # not that the premium voice reads it


def test_a_book_the_premium_voice_started_over_stays_in_it_when_stopped_again(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stopped while the premium voice was reading Kokoro's pieces again: those it hadn't got
    to are gone, or the third run would take them for a takeover and finish in Kokoro."""
    pieces = [c.text for c in _pieces(book)]
    workdir = tmp_path / "work"
    _start_in_kokoro(tmp_path, fake_server, book, workdir, monkeypatch)
    _stopped_after(2, tmp_path, fake_server, book, workdir)
    assert _rates(workdir) == [44_100] * 2

    third = _engine(tmp_path, fake_server)
    _convert(book, third, tmp_path / "alice.m4b", workdir)

    assert [t for m, _, t in _voiced(tmp_path) if m == "ming"] == pieces  # each once
    assert _rates(workdir) == [44_100] * len(pieces)
    assert third.switched_to is None and third.warning is None


def test_a_card_that_fails_partway_after_starting_over_changes_the_voice_once(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    pieces = _pieces(book)
    workdir = tmp_path / "work"
    _start_in_kokoro(tmp_path, fake_server, book, workdir, monkeypatch)
    monkeypatch.setenv("FAKE_OOM_VULKAN_AFTER", "2")

    again = _engine(tmp_path, fake_server)
    _convert(book, again, tmp_path / "alice.m4b", workdir)

    assert _rates(workdir) == [44_100] * 2 + [24_000] * (len(pieces) - 2)
    assert [t for _, _, t in _voiced(tmp_path)[4:]] == [c.text for c in pieces]  # each once
    assert again.warning is not None and "The start of chapter 1 is in the premium voice" in (
        again.warning
    )


def test_a_book_that_opens_with_a_scene_break_starts_over_too(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The silence made again for the scene break is the book's, never swept up with Kokoro's."""
    paragraphs = ("* * *", "Alice sat by the river.", "A rabbit ran past.", "* * *", "The end.")
    book = Book("Alice", (), "en", (Chapter("", paragraphs),))
    workdir = tmp_path / "work"
    monkeypatch.setenv("FAKE_ONLY_MODEL", "ming")
    monkeypatch.setenv("FAKE_CRASH_VULKAN", "1")
    _stopped_after(2, tmp_path, fake_server, book, workdir)
    monkeypatch.delenv("FAKE_CRASH_VULKAN")

    _convert(book, _engine(tmp_path, fake_server), tmp_path / "alice.m4b", workdir)

    spoken = [text for text in paragraphs if text != "* * *"]
    assert [t for m, _, t in _voiced(tmp_path) if m == "ming"] == spoken
    assert _rates(workdir) == [44_100] * len(paragraphs)


def test_a_silent_scene_break_never_keeps_a_book_in_kokoro(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A book that opens with a scene break: its silence is written at the premium voice's rate
    before that has read a word. If the card then fails on the first spoken piece, the silence
    was taken for the premium voice's, so Kokoro read the whole book on every later run."""
    paragraphs = ("* * *", "Alice sat by the river.", "A rabbit ran past.", "The end.")
    book = Book("Alice", (), "en", (Chapter("", paragraphs),))
    workdir, output = tmp_path / "work", tmp_path / "alice.m4b"
    monkeypatch.setenv("FAKE_ONLY_MODEL", "ming")
    monkeypatch.setenv("FAKE_OOM_VULKAN_AFTER", "0")
    first = _engine(tmp_path, fake_server)
    _convert(book, first, output, workdir)
    assert _rates(workdir) == [44_100, 24_000, 24_000, 24_000]
    # No voice read the silence, so the note doesn't say the premium voice read the start.
    assert first.warning == switch_note("UK_George")
    assert ming.kokoro_started(workdir) and not ming.kokoro_took_over(workdir)

    # Started again, and the card fails on the same piece: still nothing to keep to.
    _convert(book, _engine(tmp_path, fake_server), output, workdir)
    assert ming.kokoro_started(workdir)

    monkeypatch.delenv("FAKE_OOM_VULKAN_AFTER")
    third = _engine(tmp_path, fake_server)
    _convert(book, third, output, workdir)
    assert [t for m, _, t in _voiced(tmp_path) if m == "ming"] == list(paragraphs[1:])
    assert _rates(workdir) == [44_100] * len(paragraphs)
    assert third.switched_to is None
    assert third.warning == ming.started_over_note("UK_George")


# --- A card, or a CPU, too slow for a piece -----------------------------------------------------


def test_a_card_that_hangs_for_both_voices_says_who_reads_the_book_and_where(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The premium voice runs out of time twice on the card, Kokoro takes over there, and it
    runs out of time twice as well: Kokoro carries on on the CPU, and the note still says that
    Kokoro reads the rest of the book."""
    pieces = [c.text for c in _pieces(book)]
    monkeypatch.setenv("FAKE_HANG_CARD_AFTER", "3")
    engine = _engine(tmp_path, fake_server, request_timeout=2)
    _convert(book, engine, tmp_path / "alice.m4b", tmp_path / "work")

    assert _voiced(tmp_path) == [
        *(("ming", "vulkan", text) for text in pieces[:3]),
        *(("kokoro", "cpu", text) for text in pieces[3:]),
    ]
    assert _starts(tmp_path) == ["ming", "ming", "kokoro", "kokoro", "kokoro"]
    note = switch_note("UK_George", chapters_done=0, partway=True)
    assert engine.warning == f"{note} {audiocpp.DEVICE_LOST_NOTE}"


def test_with_cpu_a_piece_too_slow_there_as_well_gets_two_tries_not_four(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The premium voice moved to the CPU partway, and is too slow there (55 minutes a try):
    that isn't the card failing once more."""
    monkeypatch.setenv("FAKE_SLOW_FIRST", "30")  # every start's first request
    engine = _engine(tmp_path, fake_server, if_card_fails="cpu", request_timeout=1)
    with engine, pytest.raises(audiocpp.EngineTooSlow) as raised:
        engine.synthesize("Hello.", tmp_path / "out.wav")
    assert not raised.value.on_card and "too busy or too slow" in str(raised.value)
    backends = [e["config"]["backend"] for e in _events(tmp_path, "start")]  # type: ignore[index]
    assert backends == ["vulkan", "vulkan", "cpu", "cpu"]  # and none started only to be closed


@pytest.mark.parametrize("premium", [0, 1, 7, 12])
def test_a_resumed_book_whose_card_wont_start_says_the_rest_is_in_kokoro(
    tmp_path: Path, fake_server: Path, book: Book, monkeypatch: pytest.MonkeyPatch, premium: int
) -> None:
    """The note said the book was in Kokoro "instead of the premium voice", with most of it in
    the premium voice already."""
    pieces = [c.text for c in _pieces(book)]
    assert len(pieces) == 12
    workdir = tmp_path / "work"
    if premium == len(pieces):
        _convert(book, _engine(tmp_path, fake_server), tmp_path / "first.m4b", workdir)
    elif premium:
        _stopped_after(premium, tmp_path, fake_server, book, workdir)
    assert (_rates(workdir) if premium else []) == [44_100] * premium
    monkeypatch.setenv("FAKE_ONLY_MODEL", "ming")
    monkeypatch.setenv("FAKE_CRASH_VULKAN", "1")

    again = _engine(tmp_path, fake_server)
    _convert(book, again, tmp_path / "alice.m4b", workdir)

    # Each piece once: the premium voice's are kept, and Kokoro reads the others.
    assert [text for _, _, text in _voiced(tmp_path)] == pieces
    assert _rates(workdir) == [44_100] * premium + [24_000] * (12 - premium)
    if premium:
        assert again.warning == (
            "The graphics card stopped working, so the rest of this book uses Kokoro's George "
            "(similar British voice)."
        )
    else:
        assert again.warning == (
            "The graphics card didn't work, so this book uses Kokoro's George (similar British "
            "voice) instead of the premium voice."
        )


def test_a_book_kokoro_never_took_over_carries_on_in_the_premium_voice(
    tmp_path: Path, fake_server: Path, book: Book
) -> None:
    """Started again with only the premium voice's pieces (and none at all): still Ming."""
    engine = _engine(tmp_path, fake_server)
    engine.resume_from(tmp_path / "no work folder yet")
    assert engine.switched_to is None and engine.listen_back and engine.warning is None


# --- The note ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("done", "partway", "says"),
    [
        (0, True, "The start of chapter 1 is in the premium voice."),
        (1, False, "Chapter 1 is in the premium voice."),
        (1, True, "Chapter 1 and the start of chapter 2 are in the premium voice."),
        (3, False, "Chapters 1–3 are in the premium voice."),
        (3, True, "Chapters 1–3 and the start of chapter 4 are in the premium voice."),
    ],
)
def test_the_note_says_which_chapters_are_premium(done: int, partway: bool, says: str) -> None:
    note = switch_note("UK_Charlotte", chapters_done=done, partway=partway)
    assert note == (
        "The graphics card stopped working, so the rest of this book uses Kokoro's Emma "
        f"(similar British voice). {says}"
    )


def test_the_note_names_no_chapters_when_it_doesnt_know_them() -> None:
    assert switch_note("US_James", chapters_done=None) == (
        "The graphics card stopped working, so the rest of this book uses Kokoro's Michael "
        "(similar American voice)."
    )


def test_the_position_counts_chapters_as_the_audiobook_has_them(book: Book) -> None:
    chunks = _pieces_all(book)
    position = BookPosition(chunks)
    starts = [i for i, c in enumerate(chunks) if i == 0 or c.chapter != chunks[i - 1].chapter]
    position.update(0)
    assert position.where() == (0, False)
    position.update(starts[1])
    assert position.where() == (1, False)
    position.update(starts[1] + 1)
    assert position.where() == (1, True)
    position.update(len(chunks))
    assert position.where() == (3, False)


def test_a_scene_break_before_anything_is_read_isnt_partway() -> None:
    paragraphs = ("* * *", "Alice sat by the river.", "A rabbit ran past.")
    position = BookPosition(_pieces_all(Book("Alice", (), "en", (Chapter("", paragraphs),))))
    where = []
    for done in range(4):
        position.update(done)
        where.append(position.where())
    assert where == [(0, False), (0, False), (0, True), (1, False)]
