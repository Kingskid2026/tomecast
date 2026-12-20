"""The judge's model on the shared llama-server runner (tomecast.ai.llama): its server's
options on the CPU and on a graphics card, the request and the reply, and the runner's errors
as the judge's. The runner itself (security, always stopping) is tested in test_llamacpp.py.

No model runs here: a stand-in server (tests/fake_llama.py) answers with canned text.
"""

from __future__ import annotations

import itertools
import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fake_llama import fake_server

from tomecast import manifest, oslayer
from tomecast.ai.judge import ModelError, ModelTimeout, Reply, schema
from tomecast.ai.llama import (
    CONTEXT,
    GREEDY,
    LIQUID_SAMPLING,
    LlamaError,
    LlamaModel,
    LlamaTimeout,
    judge_config,
    parse_response,
    request_body,
    stop_all_servers,
)
from tomecast.engines import llamacpp
from tomecast.engines.llamacpp import LlamaServer, ServerConfig, server_command

CHAT = [{"role": "system", "content": "sys"}, {"role": "user", "content": "lines"}]


def _pairs(command: list[str]) -> dict[str, str]:
    return dict(itertools.pairwise(command))


def test_on_the_cpu_it_runs_with_an_8_bit_cache_a_16k_context_and_no_card() -> None:
    config = judge_config(Path("/x/llama-server"), Path("/m/model.gguf"), threads=2)
    command = server_command(config, 4321)
    pairs = _pairs(command)
    assert command[0] == "/x/llama-server"
    assert pairs["--model"] == "/m/model.gguf"
    assert pairs["--host"] == "127.0.0.1"
    assert pairs["--threads"] == pairs["--threads-batch"] == "2"
    assert pairs["--ctx-size"] == str(CONTEXT) == "16384"
    assert pairs["--cache-type-k"] == pairs["--cache-type-v"] == "q8_0"
    assert pairs["--n-gpu-layers"] == "0"
    assert pairs["--device"] == "none"  # a Vulkan build leaves the card alone
    assert pairs["--parallel"] == "1"


def test_on_a_graphics_card_the_whole_model_goes_there() -> None:
    config = judge_config(Path("s"), Path("m"), threads=4, device="Vulkan1")
    pairs = _pairs(server_command(config, 1))
    assert pairs["--n-gpu-layers"] == "99"  # LFM3-1.7B has 25 layers: all of them
    assert pairs["--device"] == "Vulkan1"
    assert pairs["--cache-type-k"] == pairs["--cache-type-v"] == "q8_0"


def test_thinking_is_capped_only_when_asked() -> None:
    plain = server_command(judge_config(Path("s"), Path("m"), threads=1), 1)
    assert "--reasoning-budget" not in plain
    capped = server_command(judge_config(Path("s"), Path("m"), threads=1, reasoning_budget=256), 1)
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


def test_llama_errors_are_model_errors_for_the_judge() -> None:
    assert issubclass(LlamaError, ModelError)
    assert issubclass(LlamaTimeout, ModelTimeout) and issubclass(LlamaTimeout, LlamaError)


# --- The model in a running server ------------------------------------------------------------


def _model(tmp_path: Path, **env: str) -> LlamaModel:
    """The judge's model in the stand-in server, which answers every question "drop"."""
    record = tmp_path / "record.jsonl"
    config = judge_config(fake_server(tmp_path), tmp_path / "m.gguf", threads=1)
    environment = {"FAKE_RECORD": str(record), "FAKE_JSON_LABEL": "drop", **env}
    return LlamaModel(replace(config, extra_env=environment))


def _records(tmp_path: Path) -> list[dict[str, Any]]:
    lines = (tmp_path / "record.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_a_question_is_held_to_the_schema_and_answered(tmp_path: Path) -> None:
    with _model(tmp_path) as model:
        reply = model.generate_json(CHAT, schema([1, 2]), 10, timeout=30)
    assert json.loads(reply.text) == {"1": "drop", "2": "drop"}
    assert (reply.prompt_tokens, reply.generated_tokens) == (786, 1)
    body = _records(tmp_path)[-1]["body"]
    assert body["stream"] is False
    assert body["response_format"]["json_schema"]["schema"] == schema([1, 2])
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_asking_a_model_whose_server_isnt_running_is_an_error(tmp_path: Path) -> None:
    model = _model(tmp_path)
    with pytest.raises(LlamaError, match="isn't running"):
        model.generate_json(CHAT, schema([1]), 10, timeout=5)
    with model:
        pass
    with pytest.raises(LlamaError, match="isn't running"):
        model.generate_json(CHAT, schema([1]), 10, timeout=5)


def test_a_request_that_takes_too_long_times_out(tmp_path: Path) -> None:
    with _model(tmp_path, FAKE_REPLY_DELAY="30") as model:
        began = time.monotonic()
        with pytest.raises(LlamaTimeout, match="didn't answer within"):
            model.generate_json(CHAT, schema([1]), 10, timeout=0.5)
        assert time.monotonic() - began < 10


@pytest.mark.parametrize("broken", ["short", "html"])
def test_a_broken_reply_is_a_model_error_the_judge_handles(tmp_path: Path, broken: str) -> None:
    """Anything wrong with a reply (the connection breaking part way, a reply that isn't
    JSON) is a LlamaError, so the judge stops the pass with a message (and keeps what it
    did) instead of an error escaping it."""
    with (
        _model(tmp_path, FAKE_BROKEN=broken) as model,
        pytest.raises(LlamaError, match="llama-server") as failed,
    ):
        model.generate_json(CHAT, schema([1]), 10, timeout=10)
    assert "\n" not in str(failed.value)


def test_a_model_that_will_not_load_is_one_line_for_the_user(tmp_path: Path) -> None:
    """The runner's error quotes the server's log on the lines after the first: the judge
    puts the error in a sentence for the user, so only its first line is kept."""
    model = _model(tmp_path, FAKE_FAIL_START="1")
    with pytest.raises(LlamaError) as failed:
        model.start()
    assert str(failed.value) == "llama-server stopped while loading the model"
    assert "out of device memory" in str(failed.value.__cause__)  # the log, for whoever looks


def test_stop_all_servers_stops_a_request_at_once(tmp_path: Path) -> None:
    """The window's Stop, or closing it, stops a server mid-request: the request fails as a
    model error, so the AI pass stops and the book is cleaned by the rules alone."""
    with _model(tmp_path, FAKE_REPLY_DELAY="30") as model:
        pid = model.pid
        threading.Timer(0.5, stop_all_servers).start()
        began = time.monotonic()
        with pytest.raises(LlamaError, match="was stopped"):
            model.generate_json(CHAT, schema([1]), 10, timeout=20)
        assert time.monotonic() - began < 10
    assert pid is not None and model.pid is None


def test_stop_all_servers_leaves_other_add_ons_servers_alone(tmp_path: Path) -> None:
    """The AI pass's Stop is for its own server: an OCR server reading pages goes on."""
    ocr_folder = tmp_path / "ocr"
    ocr = LlamaServer(ServerConfig(fake_server(ocr_folder), ocr_folder / "m.gguf", threads=1))
    with ocr, _model(tmp_path, FAKE_REPLY_DELAY="30") as model:
        threading.Timer(0.5, stop_all_servers).start()
        with pytest.raises(LlamaError, match="was stopped"):
            model.generate_json(CHAT, schema([1]), 10, timeout=20)
        assert ocr.running
        assert ocr.chat({"messages": []}, timeout=30)["choices"]


@pytest.mark.parametrize("when", ["before the process", "after the process"])
def test_stop_all_servers_stops_a_model_that_is_starting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """A stop that came while the server was being started was missed once, so the model
    loaded anyway. It's known as running before it starts, and a stop at any point ends the
    start. The next start isn't stopped by the last one's stop."""
    start_tied = oslayer.start_tied  # what the runner starts servers with
    made: list[int] = []

    def stopped_meanwhile(*args: Any, **kwargs: Any) -> Any:
        if when == "before the process":
            stop_all_servers()
        process = start_tied(*args, **kwargs)
        made.append(process.pid)
        if when == "after the process":
            stop_all_servers()
        return process

    monkeypatch.setattr(llamacpp, "start_tied", stopped_meanwhile)
    model = _model(tmp_path)
    began = time.monotonic()
    with pytest.raises(LlamaError, match="was stopped"):
        model.start()
    assert time.monotonic() - began < 10
    assert model.pid is None and made and not _alive(made[0])
    monkeypatch.setattr(llamacpp, "start_tied", start_tied)
    with model:
        assert json.loads(model.generate_json(CHAT, schema([1]), 10, timeout=30).text)


def test_a_stop_that_came_before_the_model_was_known_never_waits_for_it_to_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The window sets the pass's Stop, then stops every server it knows of. A model that
    starts just after that list was taken (the pass moving to the CPU after a lost card)
    wasn't on it: it sees the Stop itself and never starts its server."""
    made: list[object] = []
    monkeypatch.setattr(llamacpp, "start_tied", lambda *args, **kwargs: made.append(args))
    config = judge_config(fake_server(tmp_path), tmp_path / "m.gguf", threads=1)
    stop_all_servers()  # the window's Stop, before the model is known
    model = LlamaModel(config, cancelled=lambda: True)
    with pytest.raises(LlamaError, match="was stopped"):
        model.start()
    assert made == [] and model.pid is None


def test_a_stop_after_the_model_is_known_stops_it_as_it_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other order: the flag isn't set yet when the start looks, so the window's list
    must find the model (it's known as running first), and its Stop ends the start."""
    stop = [False]
    start_tied = oslayer.start_tied

    def the_window_stops(*args: Any, **kwargs: Any) -> Any:
        stop[0] = True
        stop_all_servers()
        return start_tied(*args, **kwargs)

    monkeypatch.setattr(llamacpp, "start_tied", the_window_stops)
    model = _model(tmp_path)
    model.cancelled = lambda: stop[0]
    began = time.monotonic()
    with pytest.raises(LlamaError, match="was stopped"):
        model.start()
    assert time.monotonic() - began < 10 and model.pid is None


def _alive(pid: int) -> bool:
    status = Path(f"/proc/{pid}/status")
    try:
        return "zombie" not in status.read_text()
    except OSError:
        return False


# --- The files --------------------------------------------------------------------------------


def test_judge_downloads_are_pinned_opt_in_and_not_in_the_default_set() -> None:
    for asset in (*manifest.AI_CLEANUP_ASSETS, *manifest.LLAMACPP_ASSETS):
        assert asset.opt_in
        assert len(asset.sha256) == 64
        assert asset not in manifest.ASSETS
        assert "/resolve/main/" not in asset.url  # pinned to a commit, never "latest"
    # The judge runs Tomecast's own llama.cpp builds, the ones the other AI add-ons use: the
    # CPU build without a graphics card, 1.07 GB with the model, as the window and the
    # terminal say. With a card, the Vulkan build instead: 1.08 GB.
    assert manifest.AI_CLEANUP_ASSETS == (manifest.LLAMACPP_CPU, manifest.LFM3_QAD_Q4_0)
    assert round(sum(asset.size for asset in manifest.AI_CLEANUP_ASSETS) / 1e9, 2) == 1.07
    on_card = manifest.LLAMACPP_VULKAN.size + manifest.LFM3_QAD_Q4_0.size
    assert round(on_card / 1e9, 2) == 1.08
    # `tomecast doctor` counts the add-on installed once its model is: the build depends on
    # the card, as for OCR.
    assert manifest.AI_CLEANUP_ADDON.assets == (manifest.LFM3_QAD_Q4_0,)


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
