"""The speech recogniser's server (tomecast.engines.recogniser), against the fake audio.cpp
server: how it's started, what it's asked, and what happens when it fails. No model, no
network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fake_engine import write_fake_server

from tomecast.downloads import local_path
from tomecast.engines import recogniser
from tomecast.engines.audiocpp import EngineError
from tomecast.engines.recogniser import RecogniserServer, hears, language_supported
from tomecast.manifest import RECOGNISER

SENTENCE = "Tomecast is checking that its voice works on this computer."


@pytest.fixture
def fake_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    build = tmp_path / "engine"
    build.mkdir()
    return write_fake_server(build / "audiocpp_server")


def _events(tmp_path: Path, kind: str) -> list[dict[str, object]]:
    lines = (tmp_path / "fake.log").read_text().splitlines()
    return [event for event in map(json.loads, lines) if event["event"] == kind]


def _wav(tmp_path: Path, heard: str | None = None) -> Path:
    wav = tmp_path / "piece.wav"
    wav.write_bytes(b"RIFF")  # the fake doesn't read it
    if heard is not None:
        Path(f"{wav}.heard").write_text(heard)
    return wav


def _server(tmp_path: Path, script: Path) -> RecogniserServer:
    return RecogniserServer(tmp_path / "data", executable=script, startup_timeout=20)


def test_it_runs_the_recogniser_on_the_cpu_with_no_graphics_card(
    tmp_path: Path, fake_server: Path
) -> None:
    with _server(tmp_path, fake_server) as server:
        assert server.label == "the speech recogniser"
    (start,) = _events(tmp_path, "start")
    config, env = start["config"], start["env"]
    assert isinstance(config, dict) and isinstance(env, dict)
    assert config["backend"] == "cpu" and config["threads"] == recogniser.THREADS
    (model,) = config["models"]
    assert model == {
        "id": "asr", "family": "moonshine_asr", "task": "asr", "mode": "offline",
        "path": str(local_path(RECOGNISER, tmp_path / "data").resolve()),
    }  # fmt: skip
    assert env["GGML_VK_VISIBLE_DEVICES"] == ""  # every graphics device hidden
    assert "AUDIOCPP_ESPEAK_DATA_PATH" not in env  # it doesn't speak


def test_it_asks_for_a_transcript_of_the_wav(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_HEARD", "It was a dark night.")
    wav = _wav(tmp_path)
    with _server(tmp_path, fake_server) as server:
        assert server.transcribe(wav) == "It was a dark night."
        assert server.transcribe(_wav(tmp_path, "")) == ""  # nothing heard is an answer
    first = _events(tmp_path, "transcribed")[0]
    assert first["body"] == {"model": "asr", "audio": str(wav.resolve()), "language": "en"}
    assert first["backend"] == "cpu"
    assert len(_events(tmp_path, "start")) == 1  # one server for every piece


def test_a_crash_is_restarted_once(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_HEARD", "hello there")
    monkeypatch.setenv("FAKE_DIE_AFTER", "1")
    monkeypatch.setenv("FAKE_DIE_STARTS", "1")  # only the first server crashes
    with _server(tmp_path, fake_server) as server:
        assert server.transcribe(_wav(tmp_path)) == "hello there"
        assert server.transcribe(_wav(tmp_path)) == "hello there"  # it crashed: started again
    assert len(_events(tmp_path, "start")) == 2


def test_a_recogniser_that_keeps_crashing_is_an_engine_error(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_DIE_AFTER", "0")
    monkeypatch.setenv("FAKE_DIE_SAYING", "GGML_ASSERT failed")
    with (
        _server(tmp_path, fake_server) as server,
        pytest.raises(EngineError, match="crashed and didn't recover"),
    ):
        server.transcribe(_wav(tmp_path))


def test_a_transcript_that_runs_out_of_time_restarts_the_recogniser(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # audio.cpp can't cancel a request: a recogniser left busy with one answers every later
    # piece "busy". So it's started again, and asked again.
    monkeypatch.setenv("FAKE_HEARD", "hello there")
    monkeypatch.setenv("FAKE_SLOW_FIRST", "30")
    monkeypatch.setenv("FAKE_SLOW_STARTS", "1")
    with RecogniserServer(
        tmp_path / "data", executable=fake_server, startup_timeout=20, request_timeout=5
    ) as server:
        assert server.transcribe(_wav(tmp_path)) == "hello there"
        assert server.transcribe(_wav(tmp_path)) == "hello there"
    assert len(_events(tmp_path, "start")) == 2


def test_a_recogniser_too_slow_twice_says_so_plainly_and_starts_afresh(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_HEARD", "hello there")
    monkeypatch.setenv("FAKE_SLOW_FIRST", "30")
    monkeypatch.setenv("FAKE_SLOW_STARTS", "2")  # the first two servers are too slow
    with RecogniserServer(
        tmp_path / "data", executable=fake_server, startup_timeout=20, request_timeout=5
    ) as server:
        with pytest.raises(EngineError) as raised:
            server.transcribe(_wav(tmp_path))
        message = str(raised.value)
        assert "took more than 5 seconds over one piece of audio" in message
        assert "too busy or too slow" in message and "stopped answering" not in message
        assert server.transcribe(_wav(tmp_path)) == "hello there"  # a fresh one, not left busy
    assert len(_events(tmp_path, "start")) == 3


def test_an_error_reply_is_an_engine_error(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_TRANSCRIBE_FAIL", "unsupported audio")
    with (
        _server(tmp_path, fake_server) as server,
        pytest.raises(EngineError, match="unsupported audio"),
    ):
        server.transcribe(_wav(tmp_path))


def test_it_never_speaks(tmp_path: Path, fake_server: Path) -> None:
    with _server(tmp_path, fake_server) as server, pytest.raises(EngineError):
        server.synthesize("Hello.", tmp_path / "out.wav")


@pytest.mark.parametrize(
    ("language", "supported"),
    [(None, True), ("", True), ("en", True), ("en-GB", True), ("EN_us", True), ("de", False),
     ("zh-Hans", False), ("eng", True), ("English", True), ("und", True), ("fra", False)],
)  # fmt: skip
def test_it_hears_english_only(language: str | None, supported: bool) -> None:
    assert language_supported(language) is supported


def test_the_self_check_passes_a_build_whose_recogniser_hears_the_sentence(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_HEARD", SENTENCE)
    assert hears(tmp_path / "data", fake_server.parent, _wav(tmp_path), SENTENCE) is None
    # Words missing are the voice's (the premium voice skips), not the build's.
    monkeypatch.setenv("FAKE_HEARD", "Tomecast is checking on this computer.")
    assert hears(tmp_path / "data", fake_server.parent, _wav(tmp_path), SENTENCE) is None
    assert all(event["backend"] == "cpu" for event in _events(tmp_path, "transcribed"))


@pytest.mark.parametrize("heard", ["", "Quantum fields at small scales."])
def test_the_self_check_fails_a_build_whose_recogniser_hears_next_to_nothing(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch, heard: str
) -> None:
    monkeypatch.setenv("FAKE_HEARD", heard)
    result = hears(tmp_path / "data", fake_server.parent, _wav(tmp_path), SENTENCE)
    assert isinstance(result, str) and "didn't hear the check sentence" in result


def test_the_self_check_fails_a_build_whose_recogniser_wont_start(
    tmp_path: Path, fake_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CRASH", "1")
    result = hears(tmp_path / "data", fake_server.parent, _wav(tmp_path), SENTENCE)
    assert isinstance(result, str) and result.startswith("the speech recogniser didn't work")
