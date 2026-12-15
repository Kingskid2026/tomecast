"""The llama-server runner's command line, request and reply handling. No server runs here."""

from __future__ import annotations

import os
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import pytest

from tomecast import manifest
from tomecast.ai.judge import ModelError, ModelTimeout, Reply, schema
from tomecast.ai.llama import (
    GREEDY,
    LIQUID_SAMPLING,
    LlamaError,
    LlamaServer,
    LlamaTimeout,
    parse_response,
    request_body,
    server_command,
    stop_all_servers,
)

CHAT = [{"role": "system", "content": "sys"}, {"role": "user", "content": "lines"}]


def test_server_command_runs_on_cpu_with_an_8_bit_cache_and_a_capped_context() -> None:
    command = server_command(
        Path("/x/llama-server"), Path("/m/model.gguf"), port=4321, threads=2, context=8192
    )
    pairs = dict(zip(command[1::2], command[2::2], strict=False))
    assert command[0] == "/x/llama-server"
    assert pairs["--model"] == "/m/model.gguf"
    assert pairs["--host"] == "127.0.0.1"
    assert pairs["--threads"] == pairs["--threads-batch"] == "2"
    assert pairs["--ctx-size"] == "8192"
    assert pairs["--cache-type-k"] == pairs["--cache-type-v"] == "q8_0"
    assert pairs["--n-gpu-layers"] == "0"
    assert pairs["--parallel"] == "1"


def test_server_command_caps_thinking_only_when_asked() -> None:
    plain = server_command(Path("s"), Path("m"), port=1, threads=1, context=512)
    assert "--reasoning-budget" not in plain
    capped = server_command(
        Path("s"), Path("m"), port=1, threads=1, context=512, reasoning_budget=256
    )
    assert capped[capped.index("--reasoning-budget") + 1] == "256"


def test_request_uses_liquids_sampling_the_schema_and_no_thinking() -> None:
    body = request_body(CHAT, schema([1, 2, 3]), 50)
    assert body["temperature"] == 0.1
    assert body["top_k"] == 50
    assert body["repeat_penalty"] == 1.1
    assert body["seed"] == LIQUID_SAMPLING["seed"]  # the same lines always get the same answer
    assert body["max_tokens"] == 50
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "verdicts", "strict": True, "schema": schema([1, 2, 3])},
    }
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"] == CHAT


def test_request_can_be_greedy_and_think() -> None:
    body = request_body(CHAT, schema([1, 2, 3]), 50, thinking=True, sampling=GREEDY)
    assert body["temperature"] == 0.0 and "top_k" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": True}


def test_parse_response_reads_the_text_and_timings() -> None:
    payload = {
        "choices": [{"message": {"role": "assistant", "content": '{"drop": []}'}}],
        "timings": {"prompt_n": 120, "prompt_ms": 400.5, "predicted_n": 9, "predicted_ms": 90},
    }
    assert parse_response(payload) == Reply('{"drop": []}', 120, 9, 400.5, 90.0)


def test_parse_response_without_timings() -> None:
    payload = {"choices": [{"message": {"content": "{}"}}]}
    assert parse_response(payload) == Reply("{}")


@pytest.mark.parametrize(
    "payload",
    [None, [], {}, {"choices": []}, {"choices": [{}]}, {"choices": [{"message": {}}]}],
)
def test_parse_response_refuses_other_shapes(payload: object) -> None:
    with pytest.raises(LlamaError):
        parse_response(payload)


def test_asking_a_server_that_isnt_running_is_an_error() -> None:
    server = LlamaServer(Path("/nonexistent/llama-server"), Path("/m.gguf"), threads=1)
    with pytest.raises(LlamaError, match="isn't running"):
        server.generate_json(CHAT, schema([1]), 10, timeout=5)


def test_llama_errors_are_model_errors_for_the_judge() -> None:
    assert issubclass(LlamaError, ModelError)
    assert issubclass(LlamaTimeout, ModelTimeout) and issubclass(LlamaTimeout, LlamaError)


def _fake_server(folder: Path, answer: str) -> Path:
    """A stand-in for llama-server on 127.0.0.1: healthy, and answers chats after a pause
    (``answer`` is a Python expression run before replying, such as ``time.sleep(30)``)."""
    script = folder / "llama-server"
    script.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import http.server, json, os, sys, time

            port = int(sys.argv[sys.argv.index("--port") + 1])
            key = os.environ["LLAMA_API_KEY"]  # as llama-server reads it
            assert len(key) >= 32 and key not in " ".join(sys.argv)

            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_GET(self):
                    self.send_response(200)  # /health needs no key
                    self.end_headers()
                    self.wfile.write(b"ok")

                def do_POST(self):
                    self.rfile.read(int(self.headers["Content-Length"]))
                    if self.headers.get("Authorization") != "Bearer " + key:
                        self.send_response(401)
                        self.end_headers()
                        self.wfile.write(b"Invalid API Key")
                        return
                    {answer}
                    body = json.dumps({{"choices": [{{"message": {{"content": "{{}}"}}}}]}})
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(body.encode())

            http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
            """
        )
    )
    script.chmod(0o755)
    return script


def test_a_request_that_takes_too_long_times_out(tmp_path: Path) -> None:
    fake = _fake_server(tmp_path, "time.sleep(30)")
    server = LlamaServer(fake, tmp_path / "m.gguf", threads=1, log=tmp_path / "log.txt")
    with server, pytest.raises(LlamaTimeout, match="didn't answer within"):
        server.generate_json(CHAT, schema([1]), 10, timeout=0.5)


def test_a_request_answered_in_time_is_read(tmp_path: Path) -> None:
    fake = _fake_server(tmp_path, "pass")
    with LlamaServer(fake, tmp_path / "m.gguf", threads=1, log=tmp_path / "log.txt") as server:
        assert server.generate_json(CHAT, schema([1]), 10, timeout=10) == Reply("{}")
    with pytest.raises(LlamaError, match="isn't running"):
        server.generate_json(CHAT, schema([1]), 10, timeout=10)


@pytest.mark.parametrize(
    "answer",
    [
        # The connection breaks partway through the reply (http.client.IncompleteRead).
        'self.send_response(200); self.send_header("Content-Length", "100"); '
        "self.end_headers(); self.wfile.write(b'{\"choi'); return",
        # A reply that isn't JSON at all.
        "self.send_response(200); self.end_headers(); self.wfile.write(b'<html>'); return",
    ],
)
def test_a_broken_reply_is_a_model_error_the_judge_handles(tmp_path: Path, answer: str) -> None:
    """Anything wrong with a reply is a LlamaError, so the judge stops the pass with a
    message (and keeps what it did) instead of an error escaping it."""
    fake = _fake_server(tmp_path, answer)
    server = LlamaServer(fake, tmp_path / "m.gguf", threads=1, log=tmp_path / "log.txt")
    with server, pytest.raises(LlamaError, match="couldn't reach llama-server"):
        server.generate_json(CHAT, schema([1]), 10, timeout=10)


def test_each_run_has_its_own_key_and_requests_without_it_are_refused(tmp_path: Path) -> None:
    """Only Tomecast can use the server: another program on this computer can reach
    127.0.0.1, but not without the key, which is never on the command line."""
    import json
    import urllib.request

    fake = _fake_server(tmp_path, "pass")
    with LlamaServer(fake, tmp_path / "m.gguf", threads=1, log=tmp_path / "log.txt") as server:
        first_key = server._key
        assert server.generate_json(CHAT, schema([1]), 10, timeout=10) == Reply("{}")
        stranger = urllib.request.Request(
            f"{server._base_url}/v1/chat/completions", data=json.dumps({}).encode()
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with pytest.raises(urllib.error.HTTPError) as refused:
            opener.open(stranger, timeout=10)
        assert refused.value.code == 401
        assert server._base_url.startswith("http://127.0.0.1:")
    with LlamaServer(fake, tmp_path / "m.gguf", threads=1, log=tmp_path / "log.txt") as server:
        assert server._key != first_key


def test_stop_all_servers_stops_a_request_at_once(tmp_path: Path) -> None:
    """Closing the window stops a server mid-request: the request fails as a model error,
    so the AI pass stops and the book is cleaned by the rules alone."""
    import threading
    import time

    fake = _fake_server(tmp_path, "time.sleep(30)")
    with LlamaServer(fake, tmp_path / "m.gguf", threads=1, log=tmp_path / "log.txt") as server:
        pid = server.pid
        threading.Timer(0.5, stop_all_servers).start()
        began = time.monotonic()
        with pytest.raises(LlamaError):
            server.generate_json(CHAT, schema([1]), 10, timeout=20)
        assert time.monotonic() - began < 10
    assert pid is not None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.parametrize("when", ["before the process", "after the process"])
def test_stop_all_servers_stops_a_server_that_is_starting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """The review's finding: a stop that came between making the process and recording it as
    running was missed, so the server loaded its model anyway. Now it's known as running
    before it starts, and a stop at any point ends the start."""
    import time

    from tomecast import oslayer

    start_tied = oslayer.start_tied
    made: list[int] = []

    def stopped_meanwhile(*args: Any, **kwargs: Any) -> Any:
        if when == "before the process":
            stop_all_servers()
        process = start_tied(*args, **kwargs)
        made.append(process.pid)
        if when == "after the process":
            stop_all_servers()
        return process

    monkeypatch.setattr(oslayer, "start_tied", stopped_meanwhile)
    fake = _fake_server(tmp_path, "pass")
    server = LlamaServer(fake, tmp_path / "m.gguf", threads=1, log=tmp_path / "log.txt")
    began = time.monotonic()
    with pytest.raises(LlamaError, match="was stopped while it was starting"):
        server.start()
    assert time.monotonic() - began < 10
    assert server.pid is None
    with pytest.raises(ProcessLookupError):
        os.kill(made[0], 0)
    # The next start isn't stopped by the last one's stop.
    monkeypatch.setattr(oslayer, "start_tied", start_tied)
    with server:
        assert server.generate_json(CHAT, schema([1]), 10, timeout=10) == Reply("{}")


def test_a_server_that_exits_at_once_is_reported(tmp_path: Path) -> None:
    fake = tmp_path / "llama-server"
    fake.write_text("#!/bin/sh\necho 'error: model not found' >&2\nexit 1\n")
    fake.chmod(0o755)
    server = LlamaServer(fake, tmp_path / "m.gguf", threads=1, log=tmp_path / "log.txt")
    with pytest.raises(LlamaError, match="model not found"):
        server.start()
    assert (tmp_path / "log.txt").exists()  # a log the caller asked for stays


def _temporary_logs(folder: Path) -> set[Path]:
    return set(folder.glob("tomecast-llama-*.log"))


def test_a_server_without_a_log_leaves_no_file_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp = tmp_path / "tmp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    fake = _fake_server(tmp_path, "pass")
    with LlamaServer(fake, tmp_path / "m.gguf", threads=1) as server:
        assert server.generate_json(CHAT, schema([1]), 10, timeout=10) == Reply("{}")
        assert len(_temporary_logs(temp)) == 1  # the output goes somewhere while it runs
    assert _temporary_logs(temp) == set()
    # Nor does one that fails to start: its output is in the error, and the file is gone.
    failing = tmp_path / "failing"
    failing.mkdir()
    broken = failing / "llama-server"
    broken.write_text("#!/bin/sh\necho 'error: model not found' >&2\nexit 1\n")
    broken.chmod(0o755)
    with pytest.raises(LlamaError, match="model not found"):
        LlamaServer(broken, tmp_path / "m.gguf", threads=1).start()
    assert _temporary_logs(temp) == set()


def _gone(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return state in ("Z", "X")  # exited, and only waiting to be reaped


def test_a_start_that_is_interrupted_leaves_no_server_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Ctrl-C (or any other error) while the model loads stops the server it started: the
    caller never got it, so nothing else would."""
    fake = _fake_server(tmp_path, "pass")
    server = LlamaServer(fake, tmp_path / "m.gguf", threads=1, log=tmp_path / "log.txt")
    started: list[int] = []

    def interrupted(self: LlamaServer) -> bool:
        assert self.pid is not None
        started.append(self.pid)
        raise KeyboardInterrupt

    monkeypatch.setattr(LlamaServer, "_ready", interrupted)
    try:
        with pytest.raises(KeyboardInterrupt):
            server.start()
        assert server.pid is None
        assert _gone(started[0])
    finally:
        if started and not _gone(started[0]):
            os.kill(started[0], 9)


# Stands in for llama-server, and notes a SIGINT (a Ctrl-C) if one ever reaches it.
_NOTES_CTRL_C = textwrap.dedent(
    f"""\
    #!{sys.executable}
    import http.server, os, signal, sys

    def noted(signum, frame):
        with open(os.environ["FAKE_SIGNALS"], "a") as notes:
            notes.write("SIGINT\\n")
        os._exit(0)

    signal.signal(signal.SIGINT, noted)
    port = int(sys.argv[sys.argv.index("--port") + 1])

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()

    http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
    """
)

# Tomecast, in short: starts the server and works until it's stopped.
_RUNS_THE_SERVER = textwrap.dedent(
    """\
    import sys, time
    from pathlib import Path
    from tomecast.ai.llama import LlamaServer

    fake, log = Path(sys.argv[1]), Path(sys.argv[2])
    with LlamaServer(fake, fake.parent / "m.gguf", threads=1, log=log) as server:
        print(server.pid, flush=True)
        time.sleep(60)
    """
)


@pytest.mark.skipif(sys.platform != "linux", reason="process groups and PR_SET_PDEATHSIG")
@pytest.mark.parametrize("stop", ["ctrl-c", "tomecast killed"])
def test_the_server_never_gets_ctrl_c_and_never_outlives_tomecast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    """Tied to Tomecast's lifetime, as the voice engine is: a Ctrl-C in the terminal reaches
    Tomecast, which stops the server, and never the server itself; and if Tomecast is killed
    (``kill -9``, the out-of-memory killer), the server dies with it."""
    import signal
    import subprocess
    import time

    fake = tmp_path / "llama-server"
    fake.write_text(_NOTES_CTRL_C)
    fake.chmod(0o755)
    notes = tmp_path / "signals.txt"
    monkeypatch.setenv("FAKE_SIGNALS", str(notes))
    script = tmp_path / "run_the_server.py"
    script.write_text(_RUNS_THE_SERVER)
    pid = 0
    # A session of its own, like a terminal's foreground job, so the Ctrl-C below can go to its
    # whole process group (as a terminal sends it) without reaching pytest.
    child = subprocess.Popen(
        [sys.executable, str(script), str(fake), str(tmp_path / "log.txt")],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    try:
        assert child.stdout is not None
        pid = int(child.stdout.readline())  # the server is ready
        if stop == "ctrl-c":
            os.killpg(child.pid, signal.SIGINT)  # what a terminal does on Ctrl-C
        else:
            child.kill()
        child.wait(timeout=20)
        deadline = time.monotonic() + 10
        while not _gone(pid):
            assert time.monotonic() < deadline, "llama-server outlived Tomecast"
            time.sleep(0.05)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        if pid and not _gone(pid):
            os.kill(pid, signal.SIGKILL)
        if child.stdout is not None:
            child.stdout.close()
    assert not notes.exists()  # the Ctrl-C reached Tomecast alone


def test_judge_downloads_are_pinned_opt_in_and_not_in_the_default_set() -> None:
    for asset in manifest.AI_CLEANUP_ASSETS:
        assert asset.opt_in
        assert len(asset.sha256) == 64
        assert asset not in manifest.ASSETS
        assert "/resolve/main/" not in asset.url  # pinned to a commit, never "latest"
    # The judge runs Tomecast's own llama.cpp build, the one the other AI add-ons use.
    assert manifest.AI_CLEANUP_ASSETS[0] is manifest.LLAMACPP_CPU
    # 1.07 GB together, as the window and the terminal say.
    assert round(sum(asset.size for asset in manifest.AI_CLEANUP_ASSETS) / 1e9, 2) == 1.07


def test_the_lfm3_licence_notice_names_the_revenue_cap_and_the_pinned_licence() -> None:
    notice = manifest.LFM3_LICENCE
    assert "US$10 million" in notice.summary and "non-commercial" in notice.summary
    assert "US$10M" in notice.short
    commit = manifest.LFM3_QAD_Q4_0.url.split("/resolve/")[1].split("/")[0]
    assert notice.url.endswith(f"/blob/{commit}/LICENSE")
    # THIRD_PARTY.md links the same licence text, not whatever is on the main branch now.
    third_party = (Path(__file__).parent.parent / "THIRD_PARTY.md").read_text("utf-8")
    assert notice.url in third_party
    assert "LFM3-1.7B-GGUF/blob/main/" not in third_party
