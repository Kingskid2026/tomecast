"""The shared llama-server runner (tomecast.engines.llamacpp): its command line, its security
(127.0.0.1, a random key per run), replies and errors, always stopping, and picking the build
and the card.

No model runs here: a stand-in server (tests/fake_llama.py) answers with canned text.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fake_llama import fake_server

from tomecast import manifest, oslayer
from tomecast.engines import llamacpp
from tomecast.engines.llamacpp import (
    LlamaDevice,
    LlamaServer,
    LlamaServerError,
    Placement,
    ServerConfig,
    device_for,
    parse_devices,
    read_events,
    server_command,
    stop_all_servers,
)
from tomecast.hardware import GpuDevice


def _config(**changes: Any) -> ServerConfig:
    return replace(ServerConfig(Path("llama-server"), Path("m.gguf"), threads=4), **changes)


# --- The command line -------------------------------------------------------------------------


def test_the_server_listens_on_127_0_0_1_only_and_keeps_its_key_off_the_command_line() -> None:
    command = server_command(_config(), 8123)
    assert command[:3] == ["llama-server", "--model", "m.gguf"]
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == "8123"
    assert "--api-key" not in command and "0.0.0.0" not in command
    assert command[command.index("--threads") + 1] == "4"
    assert command[-2:] == ["--device", "none"]  # the CPU: a Vulkan build leaves the card alone


def test_a_vision_model_brings_its_picture_part_and_keeps_it_off_the_card_on_the_cpu() -> None:
    command = server_command(_config(mmproj=Path("v.gguf")), 8123)
    assert command[command.index("--mmproj") + 1] == "v.gguf"
    assert command[-3:] == ["--device", "none", "--no-mmproj-offload"]


def test_on_the_card_the_command_names_it_and_takes_the_add_on_s_own_options() -> None:
    config = _config(gpu_layers=99, device="Vulkan0", extra_args=("--jinja",))
    command = server_command(config, 8123)
    assert command[command.index("--n-gpu-layers") + 1] == "99"
    assert command[command.index("--device") + 1] == "Vulkan0"
    assert command[-1] == "--jinja"
    assert "--device" not in server_command(_config(gpu_layers=99), 8123)


_HIDDEN = {
    "GGML_VK_VISIBLE_DEVICES": "",
    "VK_DRIVER_FILES": "/nonexistent/tomecast-cpu-run.json",
    "VK_ICD_FILENAMES": "/nonexistent/tomecast-cpu-run.json",
}


def _started_env(monkeypatch: pytest.MonkeyPatch, config: ServerConfig) -> dict[str, str]:
    """The environment :meth:`LlamaServer.start` gives the process it starts for ``config``."""
    seen: dict[str, str] = {}

    def start(command: list[str], **kwargs: Any) -> Any:
        seen.update(kwargs["env"])
        raise OSError("not really started")

    monkeypatch.setattr(llamacpp, "start_tied", start)
    for name in _HIDDEN:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(LlamaServerError, match="couldn't be started"):
        LlamaServer(config).start()
    assert seen
    return seen


def test_on_the_cpu_the_server_can_t_see_or_load_a_graphics_driver(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # --device none alone still lets a Vulkan build load the NVIDIA driver and open the cards.
    env = _started_env(monkeypatch, _config(log=tmp_path / "server.log"))
    assert {name: env[name] for name in _HIDDEN} == _HIDDEN
    assert not Path(_HIDDEN["VK_DRIVER_FILES"]).exists()


def test_on_the_card_the_server_sees_the_cards_as_usual(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = _config(gpu_layers=99, device="Vulkan0", log=tmp_path / "server.log")
    env = _started_env(monkeypatch, config)
    assert not set(_HIDDEN) & set(env)


def test_the_add_on_s_environment_applies_but_can_t_show_the_card_to_a_cpu_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    extra = {"LLAMA_ARG_JINJA": "1", "GGML_VK_VISIBLE_DEVICES": "0"}
    log = tmp_path / "server.log"
    env = _started_env(monkeypatch, _config(extra_env=extra, log=log))
    assert env["LLAMA_ARG_JINJA"] == "1"
    assert env["GGML_VK_VISIBLE_DEVICES"] == ""
    on_card = _config(gpu_layers=99, device="Vulkan0", extra_env=extra, log=log)
    env = _started_env(monkeypatch, on_card)
    assert env["LLAMA_ARG_JINJA"] == "1" and env["GGML_VK_VISIBLE_DEVICES"] == "0"


# --- Reading a streamed reply -----------------------------------------------------------------


def _events(pieces: list[str], finish: str | None = "stop") -> Iterator[bytes]:
    for piece in pieces:
        yield b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode()
        yield b""
    if finish is not None:
        end = {"choices": [{"delta": {}, "finish_reason": finish}], "timings": {"prompt_n": 786}}
        yield b"data: " + json.dumps(end).encode()
        yield b"data: [DONE]"


def test_a_streamed_reply_is_put_together() -> None:
    reply = read_events(_events(["One dollar ", "and eighty-seven cents."]))
    assert (reply.text, reply.finish, reply.stopped) == (
        "One dollar and eighty-seven cents.",
        "stop",
        None,
    )
    assert (reply.prompt_tokens, reply.generated_tokens) == (786, 0)


def test_the_guard_stops_reading_a_reply_part_way() -> None:
    events = _events(["So Della did it. "] + ["and the "] * 500)
    reply = read_events(events, lambda text: "loop" if text.count("and the") > 5 else None)
    assert reply.stopped == "loop" and reply.finish is None and len(reply.text) < 200
    assert len(list(events)) > 100  # the rest was never read


def test_a_garbled_stream_is_an_error() -> None:
    with pytest.raises(LlamaServerError, match="unexpected reply"):
        read_events(iter([b"data: {not json"]))


def test_an_error_part_way_through_a_reply_is_an_error_not_a_short_reply() -> None:
    # How llama-server reports a failure once streaming has started, then ends the stream.
    events = [
        b"data: " + json.dumps({"choices": [{"delta": {"content": "Della "}}]}).encode(),
        b"",
        b"data: " + json.dumps({"error": {"code": 500, "message": "slot failed"}}).encode(),
    ]
    with pytest.raises(LlamaServerError, match="part way through a reply: slot failed"):
        read_events(iter(events))


def test_a_stream_that_just_ends_is_an_error_not_a_short_reply() -> None:
    with pytest.raises(LlamaServerError, match="broke off"):
        read_events(_events(["Della "], finish=None))
    # Unless the guard had already stopped it: then the reply is what it read, marked.
    reply = read_events(_events(["Della "], finish=None), lambda text: "enough")
    assert reply.stopped == "enough"


# --- A running server -------------------------------------------------------------------------


def _server(tmp_path: Path, **env: str) -> LlamaServer:
    record = tmp_path / "record.jsonl"
    environment = {"FAKE_RECORD": str(record), **env}
    return LlamaServer(_config(executable=fake_server(tmp_path), extra_env=environment))


def _records(tmp_path: Path) -> list[dict[str, Any]]:
    lines = (tmp_path / "record.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_each_run_gets_its_own_random_key_and_every_request_carries_it(tmp_path: Path) -> None:
    for _ in range(2):
        with _server(tmp_path, FAKE_PIECES='["So Della ", "did it."]') as server:
            reply = server.stream_chat({"messages": []}, timeout=30)
            assert reply.text == "So Della did it."
            assert server.chat({"messages": []}, timeout=30)["choices"][0]["message"] == {
                "content": "So Della did it."
            }
    starts = [entry for entry in _records(tmp_path) if "key" in entry]
    keys = [entry["key"] for entry in starts]
    assert len(keys) == 2 and keys[0] != keys[1] and all(len(key) >= 40 for key in keys)
    for entry in starts:
        assert entry["key"] not in " ".join(entry["argv"])  # not readable from the process list
        assert entry["argv"][entry["argv"].index("--host") + 1] == "127.0.0.1"
    bodies = [entry["body"] for entry in _records(tmp_path) if "body" in entry]
    assert [body["stream"] for body in bodies] == [True, False, True, False]


def test_a_request_without_the_key_is_refused(tmp_path: Path) -> None:
    import urllib.error
    import urllib.request

    with _server(tmp_path) as server:
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.port}/v1/chat/completions", data=b"{}"
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with pytest.raises(urllib.error.HTTPError) as refused:
            opener.open(request, timeout=10)
        assert refused.value.code == 401


def test_the_server_is_stopped_on_the_way_out_even_after_an_error(tmp_path: Path) -> None:
    server = _server(tmp_path, FAKE_PIECES='["Della "]', FAKE_ERROR="slot failed")
    with pytest.raises(LlamaServerError, match="slot failed"), server:
        pid = server.pid
        server.stream_chat({"messages": []}, timeout=30)
    assert pid is not None and not server.running and server.pid is None
    assert not _alive(pid)
    with pytest.raises(LlamaServerError, match="isn't running"):
        server.stream_chat({"messages": []}, timeout=30)


def test_a_reply_that_breaks_off_is_an_error(tmp_path: Path) -> None:
    with (
        _server(tmp_path, FAKE_PIECES='["Della "]', FAKE_FINISH="none") as server,
        pytest.raises(LlamaServerError, match="broke off"),
    ):
        server.stream_chat({"messages": []}, timeout=30)


def test_a_server_that_will_not_start_is_an_error_with_its_log(tmp_path: Path) -> None:
    server = _server(tmp_path, FAKE_FAIL_START="1")
    with pytest.raises(LlamaServerError, match="stopped while loading the model") as failed:
        server.start()
    assert "out of device memory" in str(failed.value)
    assert not server.running


def test_a_missing_program_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(LlamaServerError, match="couldn't be started"):
        LlamaServer(_config(executable=tmp_path / "nowhere")).start()


def test_a_server_aborted_before_it_starts_never_loads_the_model(tmp_path: Path) -> None:
    """A Cancel can land between making the server and starting it: then it isn't started at
    all (loading the model would only keep the user waiting). Once stopped, it can start."""
    server = _server(tmp_path)
    server.abort()
    with pytest.raises(LlamaServerError, match="was stopped"):
        server.start()
    assert server.pid is None and not (tmp_path / "record.jsonl").exists()
    server.stop()
    with server:
        assert server.running
    assert len(_records(tmp_path)) == 1  # started once, after the stop


def test_aborting_stops_a_reply_part_way_as_an_error(tmp_path: Path) -> None:
    pieces = json.dumps(["and the "] * 2000)
    with _server(tmp_path, FAKE_PIECES=pieces, FAKE_DELAY="0.01") as server:
        threading.Timer(0.3, stop_all_servers).start()
        started = time.monotonic()
        with pytest.raises(LlamaServerError, match="was stopped"):
            server.stream_chat({"messages": []}, timeout=30)
        assert time.monotonic() - started < 10
        assert not server.running


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie (not reaped yet) counts as stopped, and so does "X (dead)", which it shows for a
    # moment while it is being reaped. The process can be reaped between the
    # check above and this read (/proc/<pid> then vanishes, or raises ProcessLookupError on
    # read): that counts as stopped too.
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return False
    return re.search(r"^State:\s*[ZXx]\b", status, re.M) is None


@pytest.mark.skipif(sys.platform != "linux", reason="/proc")
def test_a_server_reaped_while_it_is_checked_counts_as_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The process can be reaped between ``os.kill(pid, 0)`` and the read of its status: the
    read then raises (ProcessLookupError), which must mean "stopped", not fail the test."""
    real = Path.read_text

    def reaped(self: Path, *args: object, **kwargs: object) -> str:
        if self.name == "status" and self.parent.name == str(os.getpid()):
            raise ProcessLookupError(3, "No such process")
        return real(self, *args, **kwargs)  # type: ignore[arg-type]

    assert _alive(os.getpid())
    monkeypatch.setattr(Path, "read_text", reaped)
    assert not _alive(os.getpid())


@pytest.mark.skipif(sys.platform != "linux", reason="/proc")
@pytest.mark.parametrize(
    ("state", "alive"),
    [("S (sleeping)", True), ("R (running)", True), ("Z (zombie)", False), ("X (dead)", False)],
)
def test_a_server_being_reaped_counts_as_stopped(
    monkeypatch: pytest.MonkeyPatch, state: str, alive: bool
) -> None:
    """A killed server is a zombie, then "X (dead)" for a moment while it is reaped, when
    ``os.kill(pid, 0)`` can still find it: stopped both times, not stopped and then alive."""
    monkeypatch.setattr(
        Path, "read_text", lambda _self: f"Name:\tllama-server\nState:\t{state}\nTgid:\t1\n"
    )
    assert _alive(os.getpid()) is alive


@pytest.mark.parametrize("when", ["before the process", "after the process"])
def test_a_stop_while_the_server_starts_ends_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """The window's Stop can come while the server is being started. It's known as running
    before its process is made, so the stop is never missed: the start fails at once, without
    loading the model, and no server is left. The next start isn't stopped by it."""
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
    server = _server(tmp_path, FAKE_LIST_DELAY="0")
    began = time.monotonic()
    with pytest.raises(LlamaServerError, match="was stopped"):
        server.start()
    assert time.monotonic() - began < 10
    assert server.pid is None and made and not _alive(made[0])
    monkeypatch.setattr(llamacpp, "start_tied", start_tied)
    with server:
        assert server.chat({"messages": []}, timeout=30)["choices"]


def _temporary_logs(folder: Path) -> set[Path]:
    return set(folder.glob("tomecast-llama-*"))


def test_a_server_without_a_log_leaves_no_file_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp = tmp_path / "tmp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    with _server(tmp_path) as server:
        assert server.chat({"messages": []}, timeout=30)["choices"]
        assert len(_temporary_logs(temp)) == 1  # the output goes somewhere while it runs
    assert _temporary_logs(temp) == set()
    # Nor does one that fails to start: its output is in the error, and the file is gone.
    with pytest.raises(LlamaServerError, match="out of device memory"):
        _server(tmp_path, FAKE_FAIL_START="1").start()
    assert _temporary_logs(temp) == set()
    with pytest.raises(LlamaServerError, match="couldn't be started"):
        LlamaServer(_config(executable=tmp_path / "nowhere")).start()
    assert _temporary_logs(temp) == set()


def test_a_start_that_is_interrupted_leaves_no_server_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Ctrl-C (or any other error) while the model loads stops the server it started: the
    caller never got it, so nothing else would."""
    server = _server(tmp_path)
    started: list[int] = []

    def interrupted(self: LlamaServer) -> None:
        assert self.pid is not None
        started.append(self.pid)
        raise KeyboardInterrupt

    monkeypatch.setattr(LlamaServer, "_wait_until_ready", interrupted)
    try:
        with pytest.raises(KeyboardInterrupt):
            server.start()
        assert server.pid is None
        assert not _alive(started[0])
    finally:
        if started and _alive(started[0]):
            os.kill(started[0], signal.SIGKILL)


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
    from tomecast.engines.llamacpp import LlamaServer, ServerConfig

    fake, log = Path(sys.argv[1]), Path(sys.argv[2])
    with LlamaServer(ServerConfig(fake, fake.parent / "m.gguf", threads=1, log=log)) as server:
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
    Tomecast, which stops the server, and never the server itself (its own shutdown would end
    a request as an error, not a stop); and if Tomecast is killed (``kill -9``, the
    out-of-memory killer), the server dies with it."""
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
        while _alive(pid):
            assert time.monotonic() < deadline, "llama-server outlived Tomecast"
            time.sleep(0.05)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        if pid and _alive(pid):
            os.kill(pid, signal.SIGKILL)
        if child.stdout is not None:
            child.stdout.close()
    assert not notes.exists()  # the Ctrl-C reached Tomecast alone


# --- Which build, and which card --------------------------------------------------------------

LISTING = """\
load_backend: loaded Vulkan backend
Available devices:
  Vulkan0: NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU (8151 MiB, 7130 MiB free)
  Vulkan1: AMD Radeon 860M Graphics (RADV KRACKAN1) (16136 MiB, 14475 MiB free)
"""
NVIDIA = GpuDevice(1, "Vulkan1", "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU", "gpu", 7, 8)


def test_the_cards_llama_server_lists_are_read() -> None:
    devices = parse_devices(LISTING)
    assert [device.name for device in devices] == ["Vulkan0", "Vulkan1"]
    assert devices[1].description == "AMD Radeon 860M Graphics (RADV KRACKAN1)"
    assert (devices[0].total_mib, devices[0].free_mib) == (8151, 7130)
    assert parse_devices("Available devices:\n") == []


def test_the_card_is_the_voice_engine_s_matched_by_name_not_number() -> None:
    devices = parse_devices(LISTING)
    # audio.cpp numbers the NVIDIA card 1, llama.cpp 0: the name decides.
    assert device_for(NVIDIA, devices) == devices[0]
    assert device_for(None, devices) is None
    assert device_for(replace(NVIDIA, description="Intel Arc A770"), devices) is None


RTX_3090 = "NVIDIA GeForce RTX 3090"


def _twin(index: int, free_gb: int, description: str = RTX_3090, kind: str = "gpu") -> GpuDevice:
    return GpuDevice(index, f"Vulkan{index}", description, kind, free_gb * 10**9, 26 * 10**9)


def test_two_of_the_same_card_are_told_apart() -> None:
    """Two RTX 3090s: the voice engine picked Vulkan1 (the most free memory), so OCR goes
    there too, not to the first card of that name, which may be nearly full."""
    devices = [
        LlamaDevice("Vulkan0", RTX_3090, 24822, 2000),
        LlamaDevice("Vulkan1", RTX_3090, 24822, 22800),
    ]
    voice = _twin(1, 23)
    # The bug report's repro: no listing from the voice engine to line them up with.
    assert device_for(voice, devices) == devices[1]
    # With it, by place among the cards of that model, whatever their free memory says.
    listed = [_twin(0, 2), voice]
    assert device_for(voice, devices, listed) == devices[1]
    assert device_for(listed[0], devices, listed) == devices[0]
    roomy_first = [LlamaDevice("Vulkan0", RTX_3090, 24822, 22800), devices[0]]
    assert device_for(voice, roomy_first, listed) == roomy_first[1]


def test_twin_cards_are_matched_by_place_when_the_builds_number_them_differently() -> None:
    """audio.cpp lists a built-in GPU first, llama.cpp skips it: the second 3090 is Vulkan2
    to one and Vulkan1 to the other. Its place among the 3090s says which it is."""
    listed = [_twin(0, 14, "AMD Radeon 860M Graphics", "igpu"), _twin(1, 20), _twin(2, 23)]
    devices = [
        LlamaDevice("Vulkan0", RTX_3090, 24822, 20000),
        LlamaDevice("Vulkan1", RTX_3090, 24822, 23000),
    ]
    assert device_for(listed[2], devices, listed) == devices[1]
    assert device_for(listed[1], devices, listed) == devices[0]
    # Not as many as the voice engine lists: they can't be lined up, so the most free memory.
    assert device_for(listed[1], devices[:1] + devices, listed) == devices[1]


def test_a_single_card_still_matches_by_its_name() -> None:
    devices = parse_devices(LISTING)
    assert device_for(NVIDIA, devices, [NVIDIA]) == devices[0]
    assert device_for(NVIDIA, devices[1:], [NVIDIA]) is None


def test_the_vulkan_build_is_downloaded_for_the_card_and_the_cpu_build_otherwise() -> None:
    assert llamacpp.build_for(True) is manifest.LLAMACPP_VULKAN
    assert llamacpp.build_for(False) is manifest.LLAMACPP_CPU
    for asset in manifest.LLAMACPP_ASSETS:
        assert asset.opt_in and asset.archive == "tar.gz" and len(asset.sha256) == 64
        assert "/releases/download/llamacpp-v" in asset.url


def _builds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, cpu: bool, vulkan: bool) -> None:
    programs = {
        manifest.LLAMACPP_CPU: fake_server(tmp_path / "cpu") if cpu else None,
        manifest.LLAMACPP_VULKAN: fake_server(tmp_path / "vulkan") if vulkan else None,
    }
    monkeypatch.setattr(llamacpp, "executable", lambda asset, root: programs[asset])


def _voice_lists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cards: list[GpuDevice] | None
) -> None:
    """The voice engine's Vulkan build is installed and lists ``cards``."""
    monkeypatch.setattr(llamacpp, "build_in_use", lambda asset, root: tmp_path / "audiocpp")
    monkeypatch.setattr(llamacpp, "list_devices", lambda *args, **kwargs: cards)


def test_placement_follows_the_voice_engine_s_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _builds(tmp_path, monkeypatch, cpu=False, vulkan=True)
    _voice_lists(monkeypatch, tmp_path, [NVIDIA])
    monkeypatch.setattr(llamacpp, "llama_devices", lambda *args: parse_devices(LISTING))
    vulkan = tmp_path / "vulkan" / "llama-server"
    assert llamacpp.placement(tmp_path, True) == Placement(vulkan, "Vulkan0", NVIDIA.description)
    # Not wanted: the CPU, with the build that's there, and nothing to explain.
    assert llamacpp.placement(tmp_path, False) == Placement(vulkan)
    # No card the voice engine would use: the CPU, and why.
    _voice_lists(monkeypatch, tmp_path, [])
    assert llamacpp.placement(tmp_path, True) == Placement(vulkan, reason=llamacpp.NO_CARD_NOTE)


def test_placement_says_why_the_card_wanted_isn_t_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _builds(tmp_path, monkeypatch, cpu=True, vulkan=True)
    cpu = tmp_path / "cpu" / "llama-server"
    monkeypatch.setattr(llamacpp, "llama_devices", lambda *args: parse_devices(LISTING))
    _voice_lists(monkeypatch, tmp_path, None)  # the voice engine's listing failed at once
    assert llamacpp.placement(tmp_path, True) == Placement(
        cpu, reason=llamacpp.CARD_NOT_LISTED_NOTE
    )
    _voice_lists(monkeypatch, tmp_path, [replace(NVIDIA, description="Intel Arc A770")])
    assert llamacpp.placement(tmp_path, True) == Placement(cpu, reason=llamacpp.CARD_NOT_SEEN_NOTE)
    monkeypatch.setattr(llamacpp, "build_in_use", lambda asset, root: None)
    assert llamacpp.placement(tmp_path, True) == Placement(cpu, reason=llamacpp.NO_VOICE_BUILD_NOTE)
    _builds(tmp_path, monkeypatch, cpu=True, vulkan=False)
    assert llamacpp.placement(tmp_path, True) == Placement(cpu, reason=llamacpp.NO_LLAMA_BUILD_NOTE)


def test_a_card_listing_past_its_time_limit_reads_on_the_cpu_and_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a busy machine llama-server took 41-76 s to list the cards: past the limit, the
    CPU is used and the reason is given, instead of a silent fall back."""
    _builds(tmp_path, monkeypatch, cpu=False, vulkan=True)
    _voice_lists(monkeypatch, tmp_path, [NVIDIA])
    monkeypatch.setattr(llamacpp, "LISTING_TIMEOUT", 0.3)
    monkeypatch.setenv("FAKE_DEVICES", LISTING)
    monkeypatch.setenv("FAKE_LIST_DELAY", "30")
    began = time.monotonic()
    where = llamacpp.placement(tmp_path, True)
    assert time.monotonic() - began < 10  # stopped at the limit, not after 30 s
    vulkan = tmp_path / "vulkan" / "llama-server"
    assert where == Placement(vulkan, reason=llamacpp.CARD_NO_ANSWER_NOTE)
    # The same listing in time: the card.
    monkeypatch.setenv("FAKE_LIST_DELAY", "0")
    monkeypatch.setattr(llamacpp, "LISTING_TIMEOUT", 60.0)
    assert llamacpp.placement(tmp_path, True) == Placement(vulkan, "Vulkan0", NVIDIA.description)


def test_the_card_listing_waits_long_enough_for_a_busy_machine() -> None:
    assert llamacpp.LISTING_TIMEOUT >= 100  # 76 s was seen at a load average of ~120


def test_a_cancel_stops_the_card_listing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    program = fake_server(tmp_path)
    monkeypatch.setenv("FAKE_LIST_DELAY", "30")
    began = time.monotonic()
    assert llamacpp.llama_devices(program, 60, cancelled=lambda: True) is None
    assert time.monotonic() - began < 10


def test_placement_prefers_the_cpu_build_on_the_cpu_and_needs_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _builds(tmp_path, monkeypatch, cpu=True, vulkan=True)
    assert llamacpp.placement(tmp_path, False) == Placement(tmp_path / "cpu" / "llama-server")
    _builds(tmp_path, monkeypatch, cpu=False, vulkan=False)
    assert llamacpp.placement(tmp_path, True) is None


def test_the_listing_comes_from_the_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = fake_server(tmp_path)
    monkeypatch.setenv("FAKE_DEVICES", "  Vulkan0: Some Card (4096 MiB, 4000 MiB free)")
    assert llamacpp.llama_devices(program) == [LlamaDevice("Vulkan0", "Some Card", 4096, 4000)]
    assert llamacpp.llama_devices(tmp_path / "missing") is None


def test_the_voice_engine_s_card_is_found_before_any_llama_cpp_build_is_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cleanup pass asks which card the voice engine would use before it downloads a
    llama.cpp build: a computer without one never needs the Vulkan build."""
    _builds(tmp_path, monkeypatch, cpu=False, vulkan=False)
    built_in = _twin(0, 14, "AMD Radeon 860M Graphics", "igpu")
    _voice_lists(monkeypatch, tmp_path, [built_in, _twin(1, 20)])
    found = llamacpp.voice_card(tmp_path)
    assert isinstance(found, llamacpp.VoiceCard)
    assert found.card == _twin(1, 20) and found.listed == (built_in, _twin(1, 20))
    _voice_lists(monkeypatch, tmp_path, [])
    assert llamacpp.voice_card(tmp_path) == llamacpp.VoiceCard(None)
    _voice_lists(monkeypatch, tmp_path, None)  # the listing failed at once
    assert llamacpp.voice_card(tmp_path) == llamacpp.CARD_NOT_LISTED
    monkeypatch.setattr(llamacpp, "build_in_use", lambda asset, root: None)
    assert llamacpp.voice_card(tmp_path) == llamacpp.NO_VOICE_BUILD


def test_llama_cpp_names_the_voice_engine_s_card_or_says_why_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    devices = [
        LlamaDevice("Vulkan0", RTX_3090, 24822, 2000),
        LlamaDevice("Vulkan1", RTX_3090, 24822, 22800),
    ]
    monkeypatch.setattr(llamacpp, "llama_devices", lambda *args: devices)
    listed = (_twin(0, 2), _twin(1, 23))
    vulkan = Path("vulkan/llama-server")
    # Twin cards: by place, as the voice engine numbers them (#157).
    assert llamacpp.llama_device(vulkan, llamacpp.VoiceCard(listed[1], listed)) == devices[1]
    assert llamacpp.llama_device(vulkan, llamacpp.VoiceCard(listed[0], listed)) == devices[0]
    assert llamacpp.llama_device(vulkan, llamacpp.VoiceCard(None, listed)) == llamacpp.NO_CARD
    other = _twin(0, 7, "Intel Arc A770")
    found = llamacpp.VoiceCard(other, (other,))
    assert llamacpp.llama_device(vulkan, found) == llamacpp.CARD_NOT_SEEN
    monkeypatch.setattr(llamacpp, "llama_devices", lambda *args: None)
    assert llamacpp.llama_device(vulkan, llamacpp.VoiceCard(listed[1], listed)) == (
        llamacpp.CARD_NOT_LISTED
    )


def test_each_reason_is_one_sentence_naming_what_runs_on_the_cpu() -> None:
    assert llamacpp.CARD_NO_ANSWER_NOTE == (
        "The graphics card didn't answer in time, so Tomecast reads the pages on the CPU."
    )
    assert llamacpp.on_the_cpu(llamacpp.NO_CARD, "runs the AI pass") == (
        "There's no graphics card worth using here, so Tomecast runs the AI pass on the CPU."
    )
