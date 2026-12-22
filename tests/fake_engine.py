"""A stand-in for audio.cpp's ``audiocpp_server``: the same command line and HTTP API, no
model. Tests run it as the engine, alone or packed into a fake engine build's tarball.

It writes one JSON line per start and per voiced request to ``$FAKE_LOG``, and these
environment variables (or ``env`` given to :func:`write_fake_server`, which a build carries
with it) change how it behaves:

``FAKE_DEVICES``          what ``--list-devices --json`` prints (default: no devices)
``FAKE_LIST_FAIL``        ``--list-devices`` crashes; ``FAKE_LIST_HANG``: it hangs;
                          ``FAKE_LIST_EXIT``: it prints the list, then exits with this status
``FAKE_CRASH``            exit at start-up; ``FAKE_CRASH_VULKAN``: only on the Vulkan backend;
                          ``FAKE_CRASH_CPU``: only on the CPU backend
``FAKE_FAILS_FROM_START`` ``FAKE_CRASH_VULKAN``, ``FAKE_OOM_VULKAN_START`` and
                          ``FAKE_LOST_VULKAN_START`` happen only from this start on (1, the
                          first, by default): a crash restart that won't start on the card
``FAKE_REPORT_BACKEND``   the backend ``/health`` reports (default: the configured one)
``FAKE_LOADED_DEVICE``    the device ``/v1/models`` says the model is on (default: the config's)
``FAKE_SILENT``           voice silence instead of a tone
``FAKE_DIE_AFTER``        crash mid-request after this many requests (``FAKE_SLOW_EXIT``: slowly;
                          ``FAKE_DIE_SAYING``: logging this first; ``FAKE_DIE_SAYING_LATER``:
                          logging this instead after a restart; ``FAKE_DIE_STARTS``: only in
                          the first this many starts)
``FAKE_DELAY``            seconds each request takes
``FAKE_HANG_AT``          this server's Nth request (voicing or transcribing) logs a ``hang``
                          event and then hangs for ``FAKE_HANG`` seconds (600 by default): a
                          request stuck on a slow CPU, which only stopping the engine ends
``FAKE_HANG_CARD_AFTER``  on the Vulkan backend, once this many requests have been voiced on it
                          (counted across restarts), every request logs a ``hang`` event and
                          hangs as above, on a fresh server too: a card that stopped responding
``FAKE_SLOW_FIRST``       seconds the first request to each of the first ``FAKE_SLOW_STARTS``
                          starts (every start, by default) takes; while it runs, every other
                          request gets HTTP 503 "model ... is busy", as audio.cpp's busy guard
                          answers once the request it is running has overrun
``FAKE_FIRST_DELAY``      on the Vulkan backend, seconds a text takes the first time this server
                          voices it: a graphics card whose driver hasn't compiled the engine's
                          shaders yet (an empty shader cache, #110)
``FAKE_START_DELAY``      seconds before it starts serving (a slow first start)
``FAKE_LIST_DELAY``       seconds ``--list-devices`` waits before it answers (a busy driver)
``FAKE_GGML_DEVICES``     a JSON list of card descriptions ggml logs at a Vulkan start, as
                          ``ggml_vulkan: 0 = <description> (<driver>) | uma: 0 | ...``
``FAKE_OOM_VULKAN_AFTER`` on the Vulkan backend, requests after this many log ggml's lines and
                          fail with HTTP 500, and the server stays up: what Kokoro did when the
                          graphics card was out of memory (``OOM_KOKORO_*``);
                          ``FAKE_OOM_CPU_TOO``: on the CPU backend too; ``FAKE_OOM_MESSAGE``:
                          another reply; ``FAKE_OOM_QUIET``: the reply alone, nothing logged;
                          ``FAKE_OOM_SAYING``: log this instead of ggml's lines
``FAKE_OOM_VULKAN_START`` on the Vulkan backend, log what Ming did when it ran out while
                          loading (``OOM_MING_START``) and exit; ``FAKE_OOM_HANG``: log it
                          and keep running without ever serving
``FAKE_OOM_LOG``          log this at start-up (a warning the engine carries on after)
``FAKE_BUSY``             a file it creates as each request begins (one is under way)
``FAKE_SLOW_LINE``        at start-up, log the first half of this JSON pair, then the second
                          half (ending the line) a second later (or after the third item's
                          seconds)
``FAKE_OOM_UNFINISHED``   with ``FAKE_OOM_SAYING``: log it without ending the line
``FAKE_LOST_VULKAN_AFTER`` on the Vulkan backend, requests after this many fail with HTTP 500
                          and the reply audio.cpp gives when the card is lost (``LOST_REPLY``),
                          and the server stays up
``FAKE_LOST_VULKAN_START`` on the Vulkan backend, log ggml's line for a lost card and exit
                          (``FAKE_LOST_HANG``: and keep running without ever serving)
``FAKE_RATE``             the sample rate it voices at (default: the model's, 44100 for Ming and
                          24000 for Kokoro)
``FAKE_ONLY_MODEL``       the failures above (crashes, out of memory) only happen to this model
                          (``ming``, ``kokoro`` or ``asr``), so one voice fails on the card and
                          the other doesn't
``FAKE_CARD_LOST_AFTER``  the graphics card is lost after this many requests voiced on the
                          Vulkan backend, counted across restarts: the next one crashes the
                          engine, and from then on every Vulkan start exits and
                          ``--list-devices`` fails (as with a lost device), until the test ends
``FAKE_HEARD``            what a transcription request hears (``/v1/audio/transcriptions``,
                          the speech recogniser), unless a file next to the WAV, its name plus
                          ``.heard``, says otherwise; ``FAKE_TRANSCRIBE_FAIL``: fail with this
``FAKE_HEARD_LAST``       instead, it hears the text of the last request voiced by any server
                          logging to the same ``$FAKE_LOG`` (the voice beside it), less what
                          ``FAKE_LEAVES_OUT`` says the voice left out: a JSON list of
                          ``[model, words, longer_than]``, that model leaving ``words`` out of
                          any text longer than ``longer_than`` characters

Each voiced request is logged with the backend that voiced it. A Kokoro request naming a voice
Kokoro hasn't got fails with HTTP 500, as audio.cpp's does (audiocpp-v0.9.8-tc1 replies
``unknown Kokoro voice id: UK_George``).

SIGINT and SIGTERM are handled the way audio.cpp 0.9.4 handles them (its handler only sets a
flag, app/server/main.cpp): each is logged as a ``signal`` event; while the model loads nothing
happens until loading ends, and then it exits without serving; an idle server exits at once;
and one in the middle of a request crashes with SIGSEGV, as audio.cpp does when it frees the
model under the request's own thread. It never writes a core dump. SIGKILL is the stop that
runs none of this, so a test that finds no ``signal`` event knows the engine never got one.
"""

from __future__ import annotations

import json
import stat
import sys
import textwrap
from collections.abc import Mapping
from pathlib import Path

from tomecast.engines import audiocpp

# Copied from audio.cpp 0.9.4's own output on the maintainer's laptop, with 7.1 of the NVIDIA
# card's 7.6 GiB in use by other programs (#49). Kokoro started, then answered every request
# with HTTP 500 and this reply, logging these lines, and stayed up:
OOM_KOKORO_REPLY = "failed to allocate Kokoro predictor tail tensors"
OOM_KOKORO_LOG = (
    "ggml_vulkan: Device memory allocation of size 186707936 failed.",
    "ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory",
    "alloc_tensor_range: failed to allocate Vulkan0 buffer of size 186707936",
)
# The graphics card lost (a GPU reset, or the driver crashed), as audio.cpp 0.9.4's Vulkan build
# words it: Vulkan-Hpp's message for a failed call ends "ErrorDeviceLost" (checked in the
# binary's vk::ErrorCategoryImpl::message), which the server sends as the HTTP 500 reply, or
# which ends the program when it isn't caught; ggml's own check prints the last line and exits.
LOST_REPLY = "vk::Device::waitForFences: ErrorDeviceLost"
LOST_CRASH = (
    "terminate called after throwing an instance of 'vk::DeviceLostError'\n"
    "  what():  vk::Device::waitForFences: ErrorDeviceLost"
)
LOST_GGML = (
    "ggml_vulkan: ctx->device->device.waitForFences({ ctx->fence }, true, UINT64_MAX) error "
    "ErrorDeviceLost at /home/runner/work/audio.cpp/audio.cpp/external/ggml/src/ggml-vulkan/"
    "ggml-vulkan.cpp:5215"
)
# Ming exited (status 1) 0.9 s after starting, having logged:
OOM_MING_START = (
    "ggml_vulkan: Device memory allocation of size 652936336 failed.",
    "ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory",
    "alloc_tensor_range: failed to allocate Vulkan0 buffer of size 652936336",
    "audiocpp_server failed: failed to allocate ming3_tts.ar.weights backend weight buffer",
)

FAKE_SERVER = textwrap.dedent(
    """
    import http.server, json, math, os, socket, struct, sys, time, wave, io

    CARD_LOST = os.environ.get("FAKE_LOG", "fake.log") + ".card-lost"
    if "--list-devices" in sys.argv:
        if os.path.exists(CARD_LOST):
            sys.exit(3)  # the driver has lost the device
        if os.environ.get("FAKE_LOG"):
            with open(os.environ["FAKE_LOG"], "a") as listed:
                listed.write(json.dumps({"event": "list", "exe": sys.argv[0]}) + "\\n")
        if os.environ.get("FAKE_LIST_HANG"):
            time.sleep(60)
        time.sleep(float(os.environ.get("FAKE_LIST_DELAY", "0")))  # a busy driver
        if os.environ.get("FAKE_LIST_FAIL"):
            sys.exit(3)  # crashed while asking the driver
        print("ggml_vulkan: Found 2 Vulkan devices", file=sys.stderr)
        print(os.environ.get("FAKE_DEVICES", '{"devices": []}'), flush=True)
        sys.exit(int(os.environ.get("FAKE_LIST_EXIT", "0")))  # e.g. failed shutting down
    config = json.load(open(sys.argv[sys.argv.index("--config") + 1]))
    log = open(os.environ["FAKE_LOG"], "a")
    log.write(json.dumps({"event": "start", "exe": sys.argv[0], "config": config, "env": {
        k: v for k, v in os.environ.items()
        if k.startswith(("AUDIOCPP_", "TMPDIR", "GGML_", "VK_"))
    }}) + "\\n")
    log.flush()
    with open(os.environ["FAKE_LOG"]) as earlier:  # which start this is (1 for the first)
        START = sum(1 for line in earlier if '"event": "start"' in line)
    if config["backend"] == "vulkan" and os.environ.get("FAKE_GGML_DEVICES"):
        cards = json.loads(os.environ["FAKE_GGML_DEVICES"])
        print(f"ggml_vulkan: Found {len(cards)} Vulkan devices:", file=sys.stderr)
        for number, card in enumerate(cards):
            print(f"ggml_vulkan: {number} = {card} (fake) | uma: 0 | fp16: 1 | warp size: 32",
                  file=sys.stderr, flush=True)

    import ctypes, signal
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0: its crashes write no core dump
    STATE = {"serving": False, "busy": 0, "stop": False}
    SIGNAL_LOG = os.open(os.environ["FAKE_LOG"], os.O_WRONLY | os.O_APPEND)

    def on_signal(signum, frame):  # audio.cpp 0.9.4's request_shutdown, and what follows it
        event = {"event": "signal", "signal": signal.Signals(signum).name}
        os.write(SIGNAL_LOG, (json.dumps(event) + "\\n").encode())
        if STATE["busy"]:  # the model is freed under the running request
            signal.signal(signal.SIGSEGV, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGSEGV)
        STATE["stop"] = True
        if STATE["serving"]:
            os._exit(0)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    time.sleep(float(os.environ.get("FAKE_START_DELAY", "0")))  # a slow first start
    MODEL = config["models"][0]["id"]
    TARGETED = os.environ.get("FAKE_ONLY_MODEL", MODEL) == MODEL
    if config["backend"] == "vulkan" and os.path.exists(CARD_LOST):
        print("ggml_vulkan: vk::DeviceLostError", flush=True)
        sys.exit(1)
    ON_THE_CARD = config["backend"] == "vulkan" and START >= int(
        os.environ.get("FAKE_FAILS_FROM_START", "1"))  # the start-up failures on the card
    if TARGETED and (os.environ.get("FAKE_CRASH") or (
        os.environ.get("FAKE_CRASH_VULKAN") and ON_THE_CARD
    ) or (os.environ.get("FAKE_CRASH_CPU") and config["backend"] == "cpu")):
        print("model failed to load", flush=True)
        sys.exit(3)
    if os.environ.get("FAKE_OOM_LOG"):
        print(os.environ["FAKE_OOM_LOG"], file=sys.stderr, flush=True)
    if os.environ.get("FAKE_SLOW_LINE"):
        first, rest, *wait = json.loads(os.environ["FAKE_SLOW_LINE"])
        print(first, end="", file=sys.stderr, flush=True)
        time.sleep(float(wait[0]) if wait else 1)
        print(rest, file=sys.stderr, flush=True)
    if os.environ.get("FAKE_LOST_VULKAN_START") and ON_THE_CARD:
        print(LOST_GGML, file=sys.stderr, flush=True)
        if os.environ.get("FAKE_LOST_HANG"):
            time.sleep(60)
        sys.exit(1)
    if TARGETED and os.environ.get("FAKE_OOM_VULKAN_START") and ON_THE_CARD:
        print("\\n".join(OOM_MING_START), file=sys.stderr, flush=True)
        if os.environ.get("FAKE_OOM_HANG"):
            time.sleep(60)
        sys.exit(1)
    if STATE["stop"]:  # asked to stop while loading: audio.cpp only looks once it has loaded
        sys.exit(0)

    def wav_for(text):
        rate = int(os.environ.get("FAKE_RATE") or (44100 if MODEL == "ming" else 24000))
        frames = max(1, int(len(text) / 15 * rate))
        loud = 0 if os.environ.get("FAKE_SILENT") else 8000
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
            w.writeframes(b"".join(
                struct.pack("<h", int(loud * math.sin(i / 10))) for i in range(frames)))
        return buf.getvalue()

    REQUESTS = [0]
    SLOW_FIRST = float(os.environ.get("FAKE_SLOW_FIRST", "0")) if START <= int(
        os.environ.get("FAKE_SLOW_STARTS", "1000")) else 0
    SEEN = set()  # the texts this server has voiced (FAKE_FIRST_DELAY)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                device = int(os.environ.get("FAKE_LOADED_DEVICE", config.get("device", 0)))
                # audio.cpp 0.9.4's reply, checked on the AMD 860M (device 1) and the CPU.
                models = {"object": "list", "data": [{
                    "id": "kokoro", "object": "model", "owned_by": "engine",
                    "family": "kokoro_tts", "task": "tts", "mode": "offline",
                    "device": device, "loaded": True, "configured": True,
                    "path": config["models"][0]["path"]}]}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(models).encode())
                return
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()
            # The real audio.cpp 0.9.4 reply (checked against the binary).
            backend = os.environ.get("FAKE_REPORT_BACKEND") or config["backend"]
            self.wfile.write(
                json.dumps({"status": "ok", "backend": backend, "version": "0.9.4"}).encode())

        def do_POST(self):
            STATE["busy"] += 1
            try:
                self.speak()
            finally:
                STATE["busy"] -= 1

        def speak(self):
            REQUESTS[0] += 1
            if SLOW_FIRST and STATE["busy"] > 1:  # the slow first request is still running
                self.rfile.read(int(self.headers["Content-Length"]))
                return self.fail(
                    "model '" + MODEL + "' is busy: current inference has run 302114 ms "
                    "(busy_timeout_ms=300000); the previous request has likely wedged and "
                    "cannot be cancelled", status=503)
            if SLOW_FIRST and REQUESTS[0] == 1:
                time.sleep(SLOW_FIRST)
            hang_at = os.environ.get("FAKE_HANG_AT")
            if TARGETED and hang_at is not None and REQUESTS[0] == int(hang_at):
                log.write(json.dumps({"event": "hang", "model": MODEL}) + "\\n")
                log.flush()
                time.sleep(float(os.environ.get("FAKE_HANG", "600")))
            hang_after = os.environ.get("FAKE_HANG_CARD_AFTER")
            if TARGETED and hang_after is not None and config["backend"] == "vulkan":
                with open(os.environ["FAKE_LOG"]) as events:
                    on_card = [e for e in map(json.loads, events)
                               if e["event"] == "voiced" and e["backend"] == "vulkan"]
                if len(on_card) >= int(hang_after):
                    log.write(json.dumps({"event": "hang", "model": MODEL}) + "\\n")
                    log.flush()
                    time.sleep(600)
            if os.environ.get("FAKE_BUSY"):
                open(os.environ["FAKE_BUSY"], "a").close()
            time.sleep(float(os.environ.get("FAKE_DELAY", "0")))
            lost_after = os.environ.get("FAKE_CARD_LOST_AFTER")
            if lost_after is not None and config["backend"] == "vulkan":
                counter = CARD_LOST + ".count"
                done = int(open(counter).read()) if os.path.exists(counter) else 0
                if done >= int(lost_after):
                    open(CARD_LOST, "w").close()
                    print("ggml_vulkan: vk::DeviceLostError", file=sys.stderr, flush=True)
                    os._exit(1)
                with open(counter, "w") as count:
                    count.write(str(done + 1))
            die_after = os.environ.get("FAKE_DIE_AFTER")
            if (
                TARGETED
                and die_after is not None
                and REQUESTS[0] > int(die_after)
                and START <= int(os.environ.get("FAKE_DIE_STARTS", "1000"))
            ):
                saying = os.environ.get("FAKE_DIE_SAYING")
                if START > 1 and os.environ.get("FAKE_DIE_SAYING_LATER"):
                    saying = os.environ["FAKE_DIE_SAYING_LATER"]
                if saying:
                    print(saying, file=sys.stderr, flush=True)
                if os.environ.get("FAKE_SLOW_EXIT"):
                    # The connection drops first, and the process only ends a bit later.
                    self.connection.shutdown(socket.SHUT_RDWR)
                    time.sleep(float(os.environ["FAKE_SLOW_EXIT"]))
                os._exit(1)  # crash mid-request, like an engine running out of memory
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/audio/transcriptions":
                return self.transcribe(body)
            text = body["input"]
            if "DIGITS" in text and len(text) > 12:
                return self.fail("Kokoro phoneme string exceeds 510 symbols")
            # As audio.cpp does, a Chinese voice refuses a number of more than 12 digits.
            runs = "".join(c if c.isdigit() else " " for c in text).split()
            if str(body.get("voice")).startswith("z") and max(map(len, runs), default=0) > 12:
                return self.fail("Kokoro CJK number exceeds 12 digits; spell it out")
            if "EXPLODE" in text:
                return self.fail("something broke")
            if MODEL == "kokoro" and body.get("voice") not in KOKORO_VOICES:
                return self.fail("unknown Kokoro voice id: " + str(body.get("voice")))
            oom_after = os.environ.get("FAKE_OOM_VULKAN_AFTER")
            if (
                TARGETED
                and oom_after is not None
                and (config["backend"] == "vulkan" or os.environ.get("FAKE_OOM_CPU_TOO"))
                and REQUESTS[0] > int(oom_after)
            ):
                log.write(json.dumps({"event": "out of memory", "body": body}) + "\\n")
                log.flush()
                if not os.environ.get("FAKE_OOM_QUIET"):
                    saying = os.environ.get("FAKE_OOM_SAYING") or "\\n".join(OOM_KOKORO_LOG)
                    end = "" if os.environ.get("FAKE_OOM_UNFINISHED") else "\\n"
                    print(saying, end=end, file=sys.stderr, flush=True)
                return self.fail(os.environ.get("FAKE_OOM_MESSAGE", OOM_KOKORO_REPLY))
            lost_after = os.environ.get("FAKE_LOST_VULKAN_AFTER")
            if (
                lost_after is not None
                and config["backend"] == "vulkan"
                and REQUESTS[0] > int(lost_after)
            ):
                log.write(json.dumps({"event": "lost", "body": body}) + "\\n")
                log.flush()
                return self.fail(LOST_REPLY)
            if config["backend"] == "vulkan" and text not in SEEN:
                time.sleep(float(os.environ.get("FAKE_FIRST_DELAY", "0")))  # compiling
            SEEN.add(text)
            log.write(json.dumps(
                {"event": "voiced", "body": body, "backend": config["backend"], "model": MODEL})
                + "\\n")
            log.flush()
            data = wav_for(text)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def transcribe(self, body):
            # A speech recogniser: it hears what FAKE_HEARD says, or the text in a file next
            # to the WAV (its name plus ".heard"). The real reply is {"text": ...}.
            log.write(json.dumps(
                {"event": "transcribed", "body": body, "backend": config["backend"]}) + "\\n")
            log.flush()
            if "FAKE_TRANSCRIBE_FAIL" in os.environ:
                return self.fail(os.environ["FAKE_TRANSCRIBE_FAIL"])
            sidecar = body["audio"] + ".heard"
            if os.path.exists(sidecar):
                heard = open(sidecar).read()
            elif os.environ.get("FAKE_HEARD_LAST"):
                heard = self.last_voiced()
            else:
                heard = os.environ.get("FAKE_HEARD", "")
            data = json.dumps({"text": heard}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def last_voiced(self):
            # What the voice beside it said last, less the words it leaves out.
            with open(os.environ["FAKE_LOG"]) as events:
                voiced = [json.loads(line) for line in events if '"event": "voiced"' in line]
            if not voiced:
                return ""
            text, model = voiced[-1]["body"]["input"], voiced[-1]["model"]
            for who, words, longer_than in json.loads(os.environ.get("FAKE_LEAVES_OUT", "[]")):
                if who == model and len(text) > longer_than:
                    text = text.replace(words, "")
            return text

        def fail(self, message, status=500):
            data = json.dumps({"error": {"message": message, "type": "server_error"}}).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    serving = http.server.ThreadingHTTPServer if SLOW_FIRST else http.server.HTTPServer
    listener = serving((config["host"], config["port"]), Handler)
    STATE["serving"] = True
    listener.serve_forever()
    """
)


def write_fake_server(path: Path, env: Mapping[str, str] | None = None) -> Path:
    """Write the fake server to ``path`` as an executable script. ``env`` is set inside it,
    so a build made from it behaves that way whatever the test's environment says."""
    header = f"import os; os.environ.update({json.dumps(dict(env or {}))})\n" if env else ""
    messages = (
        f"OOM_KOKORO_REPLY = {OOM_KOKORO_REPLY!r}\nOOM_KOKORO_LOG = {OOM_KOKORO_LOG!r}\n"
        f"OOM_MING_START = {OOM_MING_START!r}\nLOST_REPLY = {LOST_REPLY!r}\n"
        f"LOST_GGML = {LOST_GGML!r}\nKOKORO_VOICES = {frozenset(audiocpp.VOICES)!r}\n"
    )
    path.write_text(f"#!{sys.executable}\n{header}{messages}{FAKE_SERVER}")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path
