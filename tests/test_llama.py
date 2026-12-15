"""The llama-server runner's command line, request and reply handling. No server runs here."""

from __future__ import annotations

import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

from tomecast.ai import assets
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
            import http.server, json, sys, time

            port = int(sys.argv[sys.argv.index("--port") + 1])

            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")

                def do_POST(self):
                    self.rfile.read(int(self.headers["Content-Length"]))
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


def test_judge_downloads_are_pinned_opt_in_and_not_in_the_default_set() -> None:
    from tomecast import manifest

    for asset in assets.JUDGE_ASSETS:
        assert asset.opt_in
        assert len(asset.sha256) == 64
        assert asset not in manifest.ASSETS
        assert "/resolve/main/" not in asset.url  # pinned to a commit, never "latest"
    # The judge runs Tomecast's own llama.cpp build, the one the other AI add-ons use.
    assert assets.JUDGE_ASSETS[0] is manifest.LLAMACPP_CPU
    assert assets.LLAMA_SERVER == manifest.LLAMACPP_SERVER


def test_the_lfm3_licence_notice_names_the_revenue_cap_and_the_pinned_licence() -> None:
    notice = assets.LFM3_LICENCE
    assert "US$10 million" in notice.summary and "non-commercial" in notice.summary
    commit = assets.LFM3_QAD_Q4_0.url.split("/resolve/")[1].split("/")[0]
    assert notice.url.endswith(f"/blob/{commit}/LICENSE")
    # THIRD_PARTY.md links the same licence text, not whatever is on the main branch now.
    third_party = (Path(__file__).parent.parent / "THIRD_PARTY.md").read_text("utf-8")
    assert notice.url in third_party
    assert "LFM3-1.7B-GGUF/blob/main/" not in third_party
