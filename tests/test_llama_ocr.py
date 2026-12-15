"""MiniCPM-OCR on llama.cpp (tomecast.llama_ocr): its settings, its requests, and reading
blocks through the shared llama-server runner.

No model runs here: a stand-in server (tests/fake_llama.py) streams back canned text, the way
the real one does.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from fake_llama import fake_server

from tomecast import downloads, manifest
from tomecast.engines.llamacpp import LlamaServer, LlamaServerError, server_command
from tomecast.llama_ocr import PROMPT, LlamaOcrReader, minicpm_ocr, request_body
from tomecast.readers.scanned import Crop, OcrUnavailable, loop_reason

CROP = Crop(3, 1, 1, b"\x89PNG")


def _never(text: str) -> str | None:
    return None


def test_the_request_sends_the_block_as_a_png_with_the_ocr_prompt() -> None:
    body = request_body(CROP, PROMPT, max_tokens=512, temperature=0.0)
    content = body["messages"][0]["content"]
    assert content[0]["image_url"]["url"] == "data:image/png;base64,iVBORw=="
    assert content[1] == {"type": "text", "text": "Text Recognition:"}
    assert body["max_tokens"] == 512 and body["cache_prompt"] is False
    assert (body["temperature"], body["top_k"]) == (0.0, 1)
    warmer = request_body(CROP, PROMPT, max_tokens=512, temperature=0.4)
    assert (warmer["temperature"], warmer["top_k"], warmer["top_p"]) == (0.4, 40, 0.95)


def _installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(downloads, "is_installed", lambda asset, root: True)


def test_ocr_is_refused_cleanly_until_it_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = fake_server(tmp_path)
    with pytest.raises(OcrUnavailable, match="needs the OCR add-on, which isn't downloaded"):
        minicpm_ocr(tmp_path, server)
    _installed(monkeypatch)
    with pytest.raises(OcrUnavailable, match=r"needs llama\.cpp"):
        minicpm_ocr(tmp_path, None)
    with pytest.raises(OcrUnavailable, match=r"needs llama\.cpp"):
        minicpm_ocr(tmp_path, tmp_path / "missing")


def test_the_model_runs_on_the_cpu_or_wholly_on_the_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _installed(monkeypatch)
    server = fake_server(tmp_path)
    config = minicpm_ocr(tmp_path, server, threads=2)
    assert config.model == tmp_path / manifest.MINICPM_OCR.path
    assert config.mmproj == tmp_path / manifest.MINICPM_OCR_VISION.path
    assert (config.executable, config.threads, config.gpu_layers, config.device) == (
        server,
        2,
        0,
        None,
    )
    command = server_command(config, 8123)
    assert command[-5:] == ["--cache-ram", "0", "--jinja", "--reasoning", "off"]
    assert "--no-mmproj-offload" in command and "--device" in command
    on_card = minicpm_ocr(tmp_path, server, device="Vulkan0")
    assert (on_card.gpu_layers, on_card.device) == (99, "Vulkan0")


def _reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **env: str) -> LlamaServer:
    _installed(monkeypatch)
    config = minicpm_ocr(tmp_path, fake_server(tmp_path))
    return LlamaServer(replace(config, extra_env=env))


def test_a_block_is_read_through_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _reader(tmp_path, monkeypatch, FAKE_PIECES='["So Della ", "did it."]') as server:
        result = LlamaOcrReader(server).read(CROP, max_tokens=64, temperature=0.0, guard=_never)
    assert (result.text, result.stopped) == ("So Della did it.", None)
    assert (result.prompt_tokens, result.generated_tokens) == (786, 2)


def test_the_reader_stops_a_loop_and_marks_a_reply_cut_at_the_token_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pieces = json.dumps(["and the "] * 300)
    with _reader(tmp_path, monkeypatch, FAKE_PIECES=pieces) as server:
        result = LlamaOcrReader(server).read(
            CROP, max_tokens=4096, temperature=0.0, guard=lambda text: loop_reason(text, 9999)
        )
    assert result.stopped == "it kept repeating 'and the'" and len(result.text) < 300
    with _reader(tmp_path, monkeypatch, FAKE_PIECES='["One"]', FAKE_FINISH="length") as server:
        result = LlamaOcrReader(server).read(CROP, max_tokens=2, temperature=0.0, guard=_never)
    assert result.stopped == "it reached the token limit"


def test_a_reply_that_fails_or_breaks_off_is_an_error_naming_the_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        _reader(tmp_path, monkeypatch, FAKE_PIECES='["Della "]', FAKE_ERROR="slot failed") as s,
        pytest.raises(LlamaServerError, match=r"page 4: .*slot failed"),
    ):
        LlamaOcrReader(s).read(CROP, max_tokens=64, temperature=0.0, guard=_never)
    with (
        _reader(tmp_path, monkeypatch, FAKE_PIECES='["Della "]', FAKE_FINISH="none") as s,
        pytest.raises(LlamaServerError, match=r"page 4: .*broke off"),
    ):
        LlamaOcrReader(s).read(CROP, max_tokens=64, temperature=0.0, guard=_never)


def test_the_ocr_files_are_pinned_and_opt_in() -> None:
    for asset in manifest.OCR_ASSETS:
        assert asset.opt_in and len(asset.sha256) == 64 and asset.size > 100_000_000
        assert "/resolve/" in asset.url and asset.url.startswith("https://huggingface.co/")
    assert not set(manifest.OCR_ASSETS) & set(manifest.ASSETS)
