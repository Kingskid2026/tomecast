"""The premium voice, Ming-3.0-tts on audio.cpp (issue #11), against the fake engine: what it
sends, what it needs, and that no text is lost when its spoken-text check fails."""

import json
import re
from pathlib import Path

import pytest
from epub_factory import NavPoint, Page, build_epub
from fake_engine import write_fake_server

from tomecast import manifest
from tomecast.audio import is_silence, wav_info
from tomecast.chunking import split_sentences
from tomecast.convert import convert_book, plan_chunks
from tomecast.downloads import Cancelled
from tomecast.engines import audiocpp, ming
from tomecast.engines.audiocpp import AUDIOCPP_CPU, AUDIOCPP_VULKAN, EngineError, KokoroServer
from tomecast.engines.ming import AutoMing, MingServer, plain_marks
from tomecast.manifest import ASSETS, MING_Q8, RECOGNISER
from tomecast.readers import read_book
from tomecast.speed import engine_speed
from tomecast.spoken_check import spoken_words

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

LONG = (
    "Alice was beginning to get very tired of sitting by her sister on the bank, and of "
    "having nothing to do: once or twice she had peeped into the book her sister was reading."
)


@pytest.fixture
def fake_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    monkeypatch.setenv("FAKE_RATE", "44100")  # Ming's output
    return write_fake_server(tmp_path / "audiocpp_server")


def _events(tmp_path: Path, kind: str) -> list[dict[str, object]]:
    lines = (tmp_path / "fake.log").read_text().splitlines()
    return [event for event in map(json.loads, lines) if event["event"] == kind]


def _voiced(tmp_path: Path) -> list[str]:
    return [str(event["body"]["input"]) for event in _events(tmp_path, "voiced")]  # type: ignore[index]


def _server(tmp_path: Path, script: Path, **kwargs: object) -> MingServer:
    return MingServer(tmp_path / "data", executable=script, startup_timeout=20, **kwargs)  # type: ignore[arg-type]


# --- The pin -------------------------------------------------------------------------------


def test_the_model_is_pinned_and_downloaded_only_when_chosen() -> None:
    assert MING_Q8.opt_in
    assert MING_Q8 in ASSETS
    assert re.fullmatch(r"[0-9a-f]{64}", MING_Q8.sha256)
    assert MING_Q8.size == 1_742_280_896
    # An exact upstream commit, never a branch that can move.
    assert "/resolve/2eb8d37c7f10672e69c8aa33091baa04c461b66c/" in MING_Q8.url
    assert MING_Q8.url.startswith("https://huggingface.co/audio-cpp/")


def test_the_premium_voice_needs_the_engine_the_model_and_the_recogniser_but_no_espeak() -> None:
    assert ming.required_assets(True) == (AUDIOCPP_VULKAN, MING_Q8, RECOGNISER)
    assert ming.required_assets(False) == (AUDIOCPP_CPU, MING_Q8, RECOGNISER)


# --- What it sends -------------------------------------------------------------------------


def test_voices_a_sentence_with_mings_request_and_config(tmp_path: Path, fake_server: Path) -> None:
    output = tmp_path / "out.wav"
    with _server(tmp_path, fake_server, voice="US_Emma", language="en") as engine:
        engine.synthesize("Hello, Alice.", output)
        assert engine.sample_rate == 44_100
        assert engine.label == "Ming (US_Emma)"

    assert wav_info(output).sample_rate == 44_100
    (start,) = _events(tmp_path, "start")
    config = start["config"]
    assert isinstance(config, dict)
    (model,) = config["models"]
    assert model["id"] == "ming"
    assert model["family"] == "ming3_tts"
    assert model["path"].endswith(MING_Q8.path)
    assert "default_request_options" not in model  # no speed: Ming has none
    (request,) = _events(tmp_path, "voiced")
    # Never a top-level speed (an HTTP 500) or voice (ignored): the voice is an option.
    assert request["body"] == {
        "model": "ming",
        "input": "Hello, Alice.",
        "response_format": "wav",
        "options": {"template_name": "ip", "voice_id": "US_Emma", "language": "en", "seed": 42},
    }


def test_ming_needs_no_espeak(tmp_path: Path, fake_server: Path) -> None:
    with _server(tmp_path, fake_server):
        pass
    environment = _events(tmp_path, "start")[0]["env"]
    assert isinstance(environment, dict)
    assert not any(name.startswith("AUDIOCPP_ESPEAK") for name in environment)


def test_the_pinned_build_takes_five_uniform_flow_steps() -> None:
    # Measured on Vulkan with the listen-back check (2026-12-15): about 1.7x as fast as
    # upstream's 10, losing the same words. The pinned build carries the patch.
    assert manifest.AUDIOCPP_MING_FLOW_STEPS
    assert ming.flow_settings() == {
        "AUDIOCPP_MING_FLOW_STEPS": "5",
        "AUDIOCPP_MING_FLOW_SCHEDULE": "uniform",
    }


def test_fewer_flow_steps_only_with_an_engine_build_that_reads_them(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _server(tmp_path, fake_server):
        pass
    monkeypatch.setattr(ming, "AUDIOCPP_MING_FLOW_STEPS", False)  # a build without the patch
    with _server(tmp_path, fake_server):
        pass
    patched, unpatched = (start["env"] for start in _events(tmp_path, "start"))
    assert isinstance(patched, dict)
    assert isinstance(unpatched, dict)
    assert patched["AUDIOCPP_MING_FLOW_STEPS"] == "5"
    assert patched["AUDIOCPP_MING_FLOW_SCHEDULE"] == "uniform"
    assert not any(name.startswith("AUDIOCPP_MING_FLOW") for name in unpatched)


def test_kokoro_never_gets_the_flow_steps(tmp_path: Path, fake_server: Path) -> None:
    # After a takeover, the same engine runs Kokoro: its server isn't told about Ming's steps.
    engine = AutoMing(tmp_path / "data", executable=fake_server, use_gpu=False, startup_timeout=20)
    with engine:
        engine._become_kokoro()
        engine.close()
        engine._start_kokoro()
    first, kokoro = (start["env"] for start in _events(tmp_path, "start"))
    assert isinstance(first, dict)
    assert isinstance(kokoro, dict)
    assert first["AUDIOCPP_MING_FLOW_STEPS"] == "5"
    assert not any(name.startswith("AUDIOCPP_MING_FLOW") for name in kokoro)


def test_the_flow_steps_are_part_of_the_work_folder_key(monkeypatch: pytest.MonkeyPatch) -> None:
    five = ming.work_key("UK_George")
    assert "/flow=5-uniform/" in five
    monkeypatch.setattr(ming, "AUDIOCPP_MING_FLOW_STEPS", False)
    assert ming.work_key("UK_George") == ("ming/UK_George/flow=default/spoken-check=on/marks=plain")
    assert ming.work_key("UK_George") != five
    assert ming.work_key("UK_George") != ming.work_key("US_Emma")


def test_a_speed_measured_with_other_flow_steps_isnt_used(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 10 steps are about 1.7x slower than 5 on the same build and card, so a speed measured
    # with one setting would give the other wrong estimates. Kokoro's keys are as before.
    root = tmp_path / "data"
    told: list[str] = []
    with _server(tmp_path, fake_server) as engine:
        assert engine_speed(root, engine, measuring=lambda: told.append("5")) is not None
        assert engine_speed(root, engine, measuring=lambda: told.append("5 again")) is not None
    monkeypatch.setattr(ming, "AUDIOCPP_MING_FLOW_STEPS", False)
    with _server(tmp_path, fake_server) as engine:
        assert engine_speed(root, engine, measuring=lambda: told.append("10")) is not None
    assert told == ["5", "10"]  # measured once per setting
    keys = json.loads((root / "speeds.json").read_text())["speeds"]
    assert sorted(key.split("/", 3)[-1] for key in keys) == [
        "ming/flow=5-uniform",
        "ming/flow=default",
    ]


def test_unknown_voices_languages_and_speeds_are_refused(tmp_path: Path, fake_server: Path) -> None:
    # The server would take any voice id silently, so it's checked here.
    with pytest.raises(EngineError, match="unknown premium voice"):
        _server(tmp_path, fake_server, voice="af_heart")
    # It speaks French and Chinese, but only English is checked for its piece size so far.
    for language in ("it", "fr", "zh"):
        with pytest.raises(EngineError, match="hasn't been checked"):
            _server(tmp_path, fake_server, language=language)
    with pytest.raises(EngineError, match=r"between 0\.5 and 2\.0"):
        _server(tmp_path, fake_server, speed=2.5)


def test_all_of_the_speed_is_the_packagers_stretch(tmp_path: Path, fake_server: Path) -> None:
    engine = _server(tmp_path, fake_server, speed=1.75)
    assert (engine.voice_speed, engine.tempo) == (1.0, 1.75)
    engine.speed = 0.5
    assert engine.tempo == 0.5
    with pytest.raises(EngineError):
        engine.speed = 3.0


# --- Rows of marks ------------------------------------------------------------------------

# Forms Ming was heard to say as made-up words ("pond", "point point"), and what it's sent.
_ROWS = [
    ("He paused . . . then he went on.", "He paused … then he went on."),
    ("He paused . . . . Then he went on.", "He paused … Then he went on."),
    ("He paused\xa0.\xa0.\xa0. then he went on.", "He paused\xa0… then he went on."),
    ("He paused\u2009.\u2009.\u2009. then.", "He paused\u2009… then."),
    ("He stopped. . . . Then he went on.", "He stopped… Then he went on."),
    ("She waited for him . . .", "She waited for him …"),
    ("She waited for him. . . .", "She waited for him…"),
    ("“Perhaps . . .” said the old man.", "“Perhaps …” said the old man."),
    ("“Who . . . ?” he asked.", "“Who … ?” he asked."),
    (". . . and then he went on.", "… and then he went on."),
    ("He paused . . then.", "He paused … then."),
    ("He paused..... then.", "He paused… then."),
    ("He paused ... ... then.", "He paused … then."),
    ("Total.....nine", "Total… nine"),
    ("He paused …… then.", "He paused … then."),
    ("He paused … … then.", "He paused … then."),
    ("Rice,................... one dollar", "Rice, … one dollar"),
    ("The additional......three hundred", "The additional… three hundred"),
    ("Preface" + "." * 150 + "nine", "Preface… nine"),
    ("For the poor" + " ." * 40 + " six thousand livres", "For the poor … six thousand livres"),
    ("Pearlash ………………….", "Pearlash …"),
    ("Name " + "_" * 90 + " and nothing else.", "Name … and nothing else."),
    ("Dear Mister ____________,", "Dear Mister …,"),
    ("He stopped ---------- and went on.", "He stopped … and went on."),
    ("He stopped - - - - - and went on.", "He stopped … and went on."),
    ("one half ————There are left", "one half …There are left"),
    ("He paused————then he went on.", "He paused… then he went on."),
    ("vivendo, —\ufeff—\ufeff— —\ufeff—\ufeff— manducando", "vivendo, … manducando"),
    ("as ****\ufeff—And if", "as …And if"),
    ("to **** *** ** *** ******?", "to …?"),
    ("said my father, * * * * * *—nay", "said my father, …nay"),
    ("Tea ········ two pence", "Tea … two pence"),
    ("Tea • • • • two pence", "Tea … two pence"),
    ("Total ==== nine", "Total … nine"),
    ("Total == nine", "Total … nine"),
    ("Total ~~~~~~ nine", "Total … nine"),
    ("| one | | | | | | |", "| one …"),
    ("Total ──────── nine", "Total … nine"),
    ("│ one │ two │", "… one … two …"),
    ("He paused─then he went on.", "He paused… then he went on."),
    ("What?. . . No.", "What? … No."),
    ("one hundred ” Seminary for missions", "one hundred” Seminary for missions"),
    ("” For the poor . . . . fifty ”", "For the poor … fifty”"),
    ("“You call that ‘strategy.’ ”", "“You call that ‘strategy.’”"),
    ("Total ,,,,,, nine", "Total … nine"),
    ("Total :::: nine", "Total … nine"),
    ("Total ^^^^ nine", "Total … nine"),
    ("Total #### nine", "Total … nine"),
    ("Total >>>> nine", "Total … nine"),
    ("Total //// nine", "Total … nine"),
    ("Well, . . . no.", "Well, … no."),
]


@pytest.mark.parametrize(("written", "sent"), _ROWS)
def test_marks_ming_says_as_words_are_sent_as_ones_it_reads_cleanly_and_no_word_changes(
    written: str, sent: str
) -> None:
    assert plain_marks(written) == sent
    assert spoken_words(sent) == spoken_words(written)
    assert [c for c in sent if c.isalnum()] == [c for c in written if c.isalnum()]
    # A row that ended a sentence still does.
    assert len(split_sentences(sent)) == len(split_sentences(written))
    assert plain_marks(sent) == sent


@pytest.mark.parametrize(
    "text",
    [
        "Hello, Alice.",
        "He paused … then he went on.",
        "He paused... then. He paused .... Then. Wait...what? “Who...?” The additional....three",
        "He paused.. then, and \ufeff...\ufeff so on.",
        "Mr. J. R. R. Tolkien, of the U.S.A., paid 5.50.",
        "“I’m a—I’m a—”",
        "And when a village curate came to D——, the Bishop",
        "a pause———then --- and - - - and *** and * * * and · · ·",
        "Name ___ and | one | two | | |",
        "a = b, about ~5, and/or, e.g. this",
        "What?! No!!!! “‘Yes.’”",
        "C++ and A++++, 5%%%%, @@@@",
        "",
    ],
)
def test_marks_ming_reads_cleanly_are_sent_as_written(text: str) -> None:
    assert plain_marks(text) == text


def test_only_mings_request_has_plain_marks(tmp_path: Path, fake_server: Path) -> None:
    """The book's text, the pieces' names and Kokoro's request keep the marks as written."""
    text = "He paused . . . then he went on. Name ____________ and nothing else."
    path = build_epub(tmp_path / "s.epub", [Page("one.xhtml", f"<p>{text}</p>")], title="S")
    book = read_book(path)
    planned = [c for chunks in plan_chunks(book, ming.MAX_CHARS) for c in chunks]
    written = [c.text for c in planned]
    assert " ".join(written).endswith(text)

    with _server(tmp_path, fake_server) as engine:
        convert_book(book, engine, tmp_path / "s.m4b", workdir=tmp_path / "work")
    assert _voiced(tmp_path) == [plain_marks(t) for t in written]
    assert "He paused … then he went on." in _voiced(tmp_path)
    kokoro = KokoroServer(tmp_path / "data", executable=fake_server, startup_timeout=20)
    with kokoro:
        convert_book(book, kokoro, tmp_path / "k.m4b", workdir=tmp_path / "kokoro")
    assert _voiced(tmp_path)[len(written) :] == written
    names = [
        sorted(w.name for w in (tmp_path / d / "chunks").iterdir()) for d in ("work", "kokoro")
    ]
    assert names[0] == names[1]


def test_marks_on_their_own_are_silence_not_a_made_up_word(
    tmp_path: Path, fake_server: Path
) -> None:
    """The listen-back check splits a chunk it isn't happy with, and 40 characters of a long
    row can be a piece of its own."""
    with _server(tmp_path, fake_server) as engine:
        for marks in ("_" * 40, ". . . .", "\u2026"):
            engine.synthesize(marks, tmp_path / "out.wav")
            assert is_silence(tmp_path / "out.wav")
            assert wav_info(tmp_path / "out.wav").sample_rate == 44_100
        engine.synthesize("I . . . .", tmp_path / "out.wav")
    assert _voiced(tmp_path) == ["I \u2026"]


def test_kokoro_gets_the_marks_as_written_after_a_takeover(
    tmp_path: Path, fake_server: Path
) -> None:
    text = "He paused . . . then he went on."
    engine = AutoMing(tmp_path / "data", executable=fake_server, use_gpu=False, startup_timeout=20)
    engine._become_kokoro()
    with engine:
        engine.synthesize(text, tmp_path / "out.wav")
    assert _voiced(tmp_path) == [text]


# --- A whole book ----------------------------------------------------------------------


def test_every_sentence_of_a_book_is_voiced_by_ming(tmp_path: Path, fake_server: Path) -> None:
    """The same guarantees as Kokoro: size-capped chunks, and the trailing fragment kept.
    (The listen-back check runs from the conversion loop: tests/test_ming_listen_back.py.)"""
    path = build_epub(
        tmp_path / "story.epub",
        [
            Page("one.xhtml", f"<h1>Chapter One</h1><p>{LONG} {LONG}</p>"),
            Page("two.xhtml", "<h1>Chapter Two</h1><p>It ended without a period</p>"),
        ],
        toc=[NavPoint("Chapter One", "one.xhtml"), NavPoint("Chapter Two", "two.xhtml")],
        title="A Story",
    )
    book = read_book(path)
    with _server(tmp_path, fake_server) as engine:
        result = convert_book(book, engine, tmp_path / "story.m4b", workdir=tmp_path / "work")
    assert result.output.is_file()
    voiced = " ".join(_voiced(tmp_path))
    assert "It ended without a period" in voiced
    for chunks in plan_chunks(book, ming.MAX_CHARS, list(range(len(book.chapters)))):
        for chunk in chunks:
            assert len(chunk.text) <= ming.MAX_CHARS
            assert chunk.text in voiced
    wavs = list((tmp_path / "work" / "chunks").glob("*.wav"))
    assert wavs
    assert {wav_info(wav).sample_rate for wav in wavs} == {44_100}


# --- Hardware ------------------------------------------------------------------------------


def test_auto_ming_uses_the_card_like_kokoro(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_DEVICES", _DEVICES)
    with AutoMing(tmp_path / "data", executable=fake_server, startup_timeout=20) as engine:
        assert engine.backend == "vulkan"
        assert engine.device_label == "NVIDIA RTX PRO 1000"
        assert engine.warning is None
    config = _events(tmp_path, "start")[0]["config"]
    assert isinstance(config, dict)
    assert config["models"][0]["id"] == "ming"


def test_a_card_that_doesnt_answer_keeps_the_premium_voice_for_the_whole_book(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On a busy machine the card list didn't answer in time. That used to count as a dead
    # card: Kokoro's George read the whole book, and its 24 kHz pieces kept every later run
    # in Kokoro too (kokoro_took_over). Now the card is tried anyway, and Ming reads it all.
    monkeypatch.setenv("FAKE_LIST_FAIL", "1")
    monkeypatch.setenv("FAKE_GGML_DEVICES", json.dumps(["NVIDIA GeForce RTX 3090"]))
    path = build_epub(
        tmp_path / "story.epub",
        [
            Page("one.xhtml", f"<h1>Chapter One</h1><p>{LONG} {LONG}</p>"),
            Page("two.xhtml", "<h1>Chapter Two</h1><p>It ended without a period</p>"),
        ],
        toc=[NavPoint("Chapter One", "one.xhtml"), NavPoint("Chapter Two", "two.xhtml")],
        title="A Story",
    )
    book = read_book(path)
    work = tmp_path / "work"
    engine = AutoMing(tmp_path / "data", voice="UK_George", executable=fake_server)
    engine.resume_from(work)
    with engine:
        assert (engine.backend, engine.device) == ("vulkan", None)
        assert engine.switched_to is None and engine.voice == "UK_George"
        assert engine.warning is None and engine.fell_back is False
        assert engine.gpu_description == "NVIDIA GeForce RTX 3090"
        result = convert_book(book, engine, tmp_path / "story.m4b", workdir=work)

    assert result.output.is_file()
    voiced = " ".join(_voiced(tmp_path))
    for chunks in plan_chunks(book, ming.MAX_CHARS, list(range(len(book.chapters)))):
        for chunk in chunks:
            assert chunk.text in voiced  # every piece, in the premium voice
    assert {event["model"] for event in _events(tmp_path, "voiced")} == {"ming"}
    assert {event["backend"] for event in _events(tmp_path, "voiced")} == {"vulkan"}
    assert {wav_info(wav).sample_rate for wav in (work / "chunks").glob("*.wav")} == {44_100}
    assert not ming.kokoro_took_over(work)  # the next run isn't locked into Kokoro


def test_with_if_card_fails_cpu_auto_ming_falls_back_to_the_cpu_like_kokoro(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_DEVICES", _DEVICES)
    monkeypatch.setenv("FAKE_CRASH_VULKAN", "1")
    with AutoMing(
        tmp_path / "data", executable=fake_server, startup_timeout=20, if_card_fails="cpu"
    ) as engine:
        assert engine.backend == "cpu"
        assert engine.fell_back
        assert engine.warning
        assert engine.voice == ming.DEFAULT_VOICE  # still Ming, on the same build
    starts = _events(tmp_path, "start")
    assert [start["config"]["models"][0]["id"] for start in starts] == ["ming", "ming"]  # type: ignore[index]


# As the book starts, why the card wasn't used, and AutoKokoro's own note for it.
_AT_START = [
    pytest.param({"FAKE_DEVICES": _DEVICES, "FAKE_CRASH_VULKAN": "1"},
                 "The graphics card didn't work", id="wont-start"),
    pytest.param({"FAKE_DEVICES": _DEVICES, "FAKE_OOM_VULKAN_START": "1"},
                 "The graphics card didn't have enough free memory", id="out-of-memory"),
    pytest.param({"FAKE_DEVICES": _DEVICES, "FAKE_LOST_VULKAN_START": "1"},
                 "The graphics card didn't work", id="lost"),
    pytest.param({}, "No usable graphics card was found", id="no-card"),
]  # fmt: skip


@pytest.mark.parametrize(("env", "why"), _AT_START)
def test_with_cpu_at_the_start_the_note_says_the_premium_voice_on_the_cpu_is_much_slower(
    tmp_path: Path,
    fake_server: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    why: str,
) -> None:
    # AutoKokoro's own note ("...so Tomecast used the CPU.") hid that the premium voice runs
    # many times slower there than on a card: about 0.08x real time on a busy machine.
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with AutoMing(
        tmp_path / "data", executable=fake_server, startup_timeout=20, if_card_fails="cpu"
    ) as engine:
        assert (engine.backend, engine.switched_to) == ("cpu", None)  # still Ming
        assert engine.warning == (
            f"{why}, so Tomecast used the premium voice on the CPU, which is much slower."
        )
        assert engine.warning == ming.cpu_at_start_note(
            {
                "The graphics card didn't work": audiocpp.CPU_FALLBACK_NOTE,
                "The graphics card didn't have enough free memory": audiocpp.OUT_OF_MEMORY_NOTE,
                "No usable graphics card was found": audiocpp.NO_DEVICE_NOTE,
            }[why]
        )
        engine.synthesize("Every sentence is spoken.", tmp_path / "out.wav")
    assert _voiced(tmp_path) == ["Every sentence is spoken."]  # nothing lost to the note


@pytest.mark.parametrize(("env", "why"), _AT_START)
def test_with_stop_at_the_start_the_note_says_the_card_didnt_work_not_that_it_stopped(
    tmp_path: Path,
    fake_server: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    why: str,
) -> None:
    # "The graphics card stopped working" was wrong here: it never worked in this run.
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    engine = AutoMing(
        tmp_path / "data", executable=fake_server, startup_timeout=20, if_card_fails="stop"
    )
    with pytest.raises(ming.CardStopped) as stopped:
        engine.start()
    assert str(stopped.value) == f"{why}, so Tomecast stopped before voicing anything this time."
    assert "stopped working" not in str(stopped.value)
    assert engine._process is None  # nothing left running
    assert not _events(tmp_path, "voiced")


def test_the_notes_when_the_card_fails_partway_stay_the_same(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_DEVICES", _DEVICES)
    monkeypatch.setenv("FAKE_OOM_VULKAN_AFTER", "1")
    texts = ["The first sentence.", "The second sentence.", "The third sentence."]
    with AutoMing(
        tmp_path / "data", executable=fake_server, startup_timeout=20, if_card_fails="cpu"
    ) as engine:
        assert (engine.backend, engine.warning) == ("vulkan", None)
        for number, text in enumerate(texts):
            engine.synthesize(text, tmp_path / f"cpu-{number}.wav")
        assert engine.backend == "cpu"
        assert engine.warning == ming.CPU_NOTE  # "stopped working": it worked, then didn't
    assert _voiced(tmp_path) == texts  # each once: the failed one again, on the CPU

    (tmp_path / "fake.log").unlink()
    with AutoMing(
        tmp_path / "data", executable=fake_server, startup_timeout=20, if_card_fails="stop"
    ) as engine:
        engine.synthesize(texts[0], tmp_path / "stop-0.wav")
        with pytest.raises(ming.CardStopped) as stopped:
            engine.synthesize(texts[1], tmp_path / "stop-1.wav")
    assert str(stopped.value) == ming.STOPPED_NOTE
    assert ming.STOPPED_NOTE == "The graphics card stopped working, so Tomecast stopped."


def test_ming_on_the_cpu_restarts_after_a_request_that_runs_out_of_time(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No card, and --if-card-fails cpu: Ming on the CPU, where one piece can take minutes. The
    # first engine's first request runs past the time limit (seen on the 3090 desktop at a
    # load average of 99 to 121), so Ming is started again on the CPU and voices it there.
    monkeypatch.setenv("FAKE_SLOW_FIRST", "30")
    monkeypatch.setenv("FAKE_SLOW_STARTS", "1")
    with AutoMing(
        tmp_path / "data",
        executable=fake_server,
        startup_timeout=20,
        request_timeout=5,
        if_card_fails="cpu",
    ) as engine:
        assert engine.backend == "cpu"
        engine.synthesize("Part One", tmp_path / "part-one.wav")
        assert engine.switched_to is None  # still the premium voice

    assert wav_info(tmp_path / "part-one.wav").frames > 0
    starts = _events(tmp_path, "start")
    assert [start["config"]["models"][0]["id"] for start in starts] == ["ming", "ming"]  # type: ignore[index]
    assert all(start["config"]["backend"] == "cpu" for start in starts)  # type: ignore[index]
    voiced = [event["body"]["input"] for event in _events(tmp_path, "voiced")]  # type: ignore[index]
    assert voiced == ["Part One"]


def test_ming_too_slow_on_the_card_isnt_started_there_again_before_kokoro_takes_over(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ming ran out of time on the card, and again on a fresh Ming there: the card failing.
    # Kokoro takes over and replaces it, so Ming isn't loaded onto that card a third time.
    monkeypatch.setenv("FAKE_DEVICES", _DEVICES)
    monkeypatch.setenv("FAKE_SLOW_FIRST", "30")
    monkeypatch.setenv("FAKE_SLOW_STARTS", "2")  # both Ming starts; Kokoro's is fine
    with AutoMing(
        tmp_path / "data", executable=fake_server, startup_timeout=20, request_timeout=2
    ) as engine:
        assert engine.backend == "vulkan"
        engine.synthesize("Part One", tmp_path / "part-one.wav")
        assert engine.switched_to is not None and engine.warning

    assert wav_info(tmp_path / "part-one.wav").frames > 0
    starts = _events(tmp_path, "start")
    models = [start["config"]["models"][0]["id"] for start in starts]  # type: ignore[index]
    assert models == ["ming", "ming", "kokoro"]


def test_ming_checks_a_new_engine_build_with_its_own_voice(tmp_path: Path) -> None:
    check = ming.ming_check(tmp_path / "data", use_gpu=False)
    assert check.name == "Ming"
    assert check.uses == frozenset({AUDIOCPP_CPU.slot})


# --- The self-check of a new engine build: Ming's voice, then the recogniser -------------------


@pytest.fixture
def new_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A new engine build's folder, its server the fake one."""
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    monkeypatch.setenv("FAKE_RATE", "44100")
    build = tmp_path / "new-build"
    build.mkdir()
    write_fake_server(build / "audiocpp_server")
    return build


def _ming_check(tmp_path: Path, build: Path) -> object:
    check = ming.ming_check(tmp_path / "data", use_gpu=False)
    return check.run({AUDIOCPP_CPU.slot: build}, {})


def test_a_new_build_passes_when_its_recogniser_hears_mings_check_sentence(
    tmp_path: Path, new_build: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_HEARD_LAST", "1")
    assert _ming_check(tmp_path, new_build) is None
    voice, ears = _events(tmp_path, "start")
    assert voice["config"]["models"][0]["id"] == "ming"  # type: ignore[index]
    # The recogniser from the same new build, on its CPU, once Ming has stopped.
    assert ears["config"]["models"][0]["id"] == "asr"  # type: ignore[index]
    assert ears["config"]["backend"] == "cpu"  # type: ignore[index]
    assert ears["exe"] == voice["exe"] == str(new_build / "audiocpp_server")
    (heard,) = _events(tmp_path, "transcribed")
    assert heard["backend"] == "cpu"


def test_a_few_words_ming_left_out_of_the_check_sentence_dont_fail_the_build(
    tmp_path: Path, new_build: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Those are the premium voice's skips, not the build's (in a book, the check fixes them)."""
    monkeypatch.setenv("FAKE_HEARD_LAST", "1")
    monkeypatch.setenv("FAKE_LEAVES_OUT", json.dumps([["ming", "that its voice works ", 0]]))
    assert _ming_check(tmp_path, new_build) is None


@pytest.mark.parametrize(
    ("setting", "value", "says"),
    [
        ("FAKE_HEARD", "", "didn't hear the check sentence"),  # it hears nothing
        ("FAKE_TRANSCRIBE_FAIL", "no such model family", "speech recogniser didn't work"),
    ],
    ids=["hears nothing", "won't run"],
)
def test_a_new_build_whose_recogniser_doesnt_work_fails_mings_check(
    tmp_path: Path,
    new_build: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    value: str,
    says: str,
) -> None:
    monkeypatch.setenv(setting, value)
    result = _ming_check(tmp_path, new_build)
    assert isinstance(result, str) and says in result


def test_stopping_while_the_recogniser_listens_isnt_a_failed_check(
    tmp_path: Path, new_build: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_HEARD", "")  # would fail the build, but the user stopped first
    log = tmp_path / "fake.log"

    def stopped() -> bool:  # once the recogniser has answered
        return log.is_file() and bool(_events(tmp_path, "transcribed"))

    check = ming.ming_check(tmp_path / "data", use_gpu=False, cancelled=stopped)
    with pytest.raises(Cancelled):
        check.run({AUDIOCPP_CPU.slot: new_build}, {})
