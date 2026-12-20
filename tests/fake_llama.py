"""A stand-in for llama.cpp's ``llama-server``, for tests: a small Python script answering on
127.0.0.1 the way the real one does, with canned text. No model, no network.

:func:`fake_server` writes it to a folder as an executable ``llama-server``. Its behaviour is
set through the environment (``ServerConfig.extra_env``):

* ``FAKE_PIECES``: a JSON list of the pieces a streamed reply sends (default ``["Hello."]``).
  ``FAKE_REPLIES``: a JSON list of such lists, one per request in turn (the last repeats).
* ``FAKE_FINISH``: the finish reason (``stop``; ``none`` ends the stream without one).
* ``FAKE_ERROR``: send this error part way through a streamed reply.
* ``FAKE_DELAY``: seconds between pieces (to stop a reply part way).
* ``FAKE_RECORD``: a file to write the command line, the API key it was given and each
  request's body to, as JSON lines.
* ``--version`` prints a version and exits, as the real one does.
* ``FAKE_DEVICES``: what ``--list-devices`` prints. ``FAKE_LIST_DELAY``: seconds to wait
  first (a busy machine).
* ``FAKE_FAIL_START``: exit at once, as if the model didn't load (``card``: only when it's
  given a graphics device, as when the card runs out of memory).
* ``FAKE_JSON_LABEL``: answer a request held to a JSON schema (the AI pass's judge) with this
  label for every key, instead of the pieces.
* ``FAKE_REPLY_DELAY``: seconds to wait before a reply that isn't streamed.
* ``FAKE_BROKEN``: break a reply that isn't streamed: ``short`` (the connection closes part
  way) or ``html`` (not JSON).
* ``FAKE_CARD_DIES_AFTER``: on a graphics device, answer this many requests, then exit while
  answering the next, as when the card is lost.

Every request must carry ``Authorization: Bearer <LLAMA_API_KEY>``, or it's refused (401).
"""

from __future__ import annotations

import stat
import sys
from pathlib import Path

_SCRIPT = r"""
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer

record = os.environ.get("FAKE_RECORD")


def note(entry):
    if record:
        with open(record, "a") as handle:
            handle.write(json.dumps(entry) + "\n")


if "--version" in sys.argv:
    print("version: 1 (fake)")
    sys.exit(0)

if "--list-devices" in sys.argv:
    time.sleep(float(os.environ.get("FAKE_LIST_DELAY", "0")))
    print("Available devices:")
    print(os.environ.get("FAKE_DEVICES", ""))
    sys.exit(0)

note({"argv": sys.argv[1:], "key": os.environ.get("LLAMA_API_KEY", "")})
fail = os.environ.get("FAKE_FAIL_START")
device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else ""
if fail and (fail != "card" or device not in ("", "none")):
    print("ggml_vulkan: out of device memory", file=sys.stderr)
    sys.exit(1)
port = int(sys.argv[sys.argv.index("--port") + 1])
host = sys.argv[sys.argv.index("--host") + 1]
key = os.environ.get("LLAMA_API_KEY", "")
replies = json.loads(os.environ.get("FAKE_REPLIES") or "null") or [
    json.loads(os.environ.get("FAKE_PIECES") or '["Hello."]')
]
finish = os.environ.get("FAKE_FINISH", "stop")
error = os.environ.get("FAKE_ERROR")
delay = float(os.environ.get("FAKE_DELAY", "0.001"))
label = os.environ.get("FAKE_JSON_LABEL")
reply_delay = float(os.environ.get("FAKE_REPLY_DELAY", "0"))
broken = os.environ.get("FAKE_BROKEN")
on_card = device not in ("", "none")
dies = os.environ.get("FAKE_CARD_DIES_AFTER")
dies_after = int(dies) if dies and on_card else None
served = 0


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _allowed(self):
        if key and self.headers.get("Authorization") == f"Bearer {key}":
            return True
        self.send_response(401)
        self.end_headers()
        self.wfile.write(b'{"error": {"code": 401, "message": "Invalid API Key"}}')
        return False

    def do_GET(self):
        if not self._allowed():
            return
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self):
        global served
        if not self._allowed():
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        note({"body": body})
        if dies_after is not None and served >= dies_after:
            os._exit(1)  # the card is gone: the server dies with the request in hand
        pieces = replies[min(served, len(replies) - 1)]
        served += 1
        timings = {"prompt_n": 786, "predicted_n": len(pieces)}
        if not body.get("stream"):
            time.sleep(reply_delay)
            content = "".join(pieces)
            if label:
                schema = body["response_format"]["json_schema"]["schema"]
                content = json.dumps(dict.fromkeys(schema["properties"], label))
            reply = {
                "choices": [{"message": {"content": content}, "finish_reason": finish}],
                "timings": timings,
            }
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if broken == "short":
                self.wfile.write(data[:10])
            elif broken == "html":
                self.wfile.write(b"<html>" + b" " * (len(data) - 6))
            else:
                self.wfile.write(data)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            for piece in pieces:
                event = {"choices": [{"delta": {"content": piece}}]}
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(delay)
            if error:
                failure = {"error": {"code": 500, "message": error, "type": "server_error"}}
                self.wfile.write(b"data: " + json.dumps(failure).encode() + b"\n\n")
            elif finish != "none":
                end = {"choices": [{"delta": {}, "finish_reason": finish}], "timings": timings}
                self.wfile.write(b"data: " + json.dumps(end).encode() + b"\n\ndata: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


HTTPServer((host, port), Handler).serve_forever()
"""


def fake_server(folder: Path, name: str = "llama-server") -> Path:
    """Write the stand-in into ``folder`` as an executable ``name`` and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / "fake_llama_server.py"
    script.write_text(_SCRIPT)
    launcher = folder / name
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR)
    return launcher
