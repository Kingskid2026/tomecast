"""The speech recogniser for the listen-back check (:mod:`tomecast.spoken_check`).

The voice that needs the check (Ming, #11) runs in its own audio.cpp server, on the graphics
card. The recogniser runs in a second server from **the same engine build**, on its CPU
backend, so the card stays the voice's and nothing new is installed but one model file
(:data:`RECOGNISER`, about 60 MB, downloaded with the voice that needs it). Tomecast's build
of audio.cpp keeps upstream's default ``full`` model set, so the recogniser's model family is
already in it. The choice of model, and the numbers behind it, are in docs/spoken-check.md.

:class:`RecogniserServer` is started and stopped with the conversion, like the voice's own
server, and is a :class:`~tomecast.spoken_check.Transcriber`: it writes down what a WAV file
says. Facts this relies on were checked against audio.cpp 0.9.4 and 0.9.8: ``POST
/v1/audio/transcriptions`` takes JSON ``{"model", "audio": <a WAV's path>, "language"}`` and
answers ``{"text": ...}``; the model family is ``moonshine_asr``, task ``asr``.
"""

from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from tomecast import spoken_check
from tomecast.downloads import Asset, CheckResult, Inconclusive, IsCancelled, local_path
from tomecast.engines.audiocpp import (
    _LOCAL,
    _NO_GRAPHICS_CARD,
    EXECUTABLE,
    EngineError,
    EngineTooSlow,
    KokoroServer,
    _ConnectionLost,
    _duration,
    _error_message,
    _has_exited,
    _StartTimedOut,
    _tail,
    _TimedOut,
    too_slow_on_the_cpu,
)
from tomecast.language import normalize_language
from tomecast.manifest import RECOGNISER

FAMILY = "moonshine_asr"  # audio.cpp's name for the recogniser's model family
MODEL_ID = "asr"
# Moonshine Streaming is English only: a book in another language can't be checked yet.
LANGUAGES = frozenset({"en"})
# CPU threads: the voice beside it on the graphics card still needs the CPU to drive the card
# (Ming's loop slows down when the CPU is busy), and two keep up with it (spoken-check.md).
THREADS = 2
# A new engine build's recogniser must hear at least this many words of the voice's check
# sentence (see hears()).
HEARD_AT_LEAST = 3


def required_assets() -> tuple[Asset, ...]:
    """What the listen-back check needs installed, beside the voice's own files: the
    recogniser's model. It's ``opt_in``: downloaded with the voice that needs it, never with
    Kokoro."""
    return (RECOGNISER,)


def language_supported(language: str | None) -> bool:
    """Whether the recogniser hears ``language``, however the book writes it (``"en"``,
    ``"en-GB"``, ``"eng"``, ``"English"``). A book that doesn't say is treated as English, as
    text prep treats it."""
    return (normalize_language(language) or "en") in LANGUAGES


class RecogniserServer(KokoroServer):
    """A running audio.cpp server with the speech recogniser loaded, on the CPU. Use it as a
    context manager. It's a :class:`~tomecast.spoken_check.Transcriber`.

    ``executable`` and ``builds`` are the voice's own engine build (``engine.executable``,
    ``engine.builds``), so a book never runs two builds; the recogniser uses only its CPU
    side, with every graphics device hidden. A crash is restarted once per transcript, and
    so is a request that runs out of time while the server is still running: audio.cpp can't
    cancel it, and would answer every later request "busy" (as the voice does,
    :meth:`~tomecast.engines.audiocpp.KokoroServer._request_with_recovery`).
    """

    def __init__(
        self,
        root: Path,
        *,
        threads: int = THREADS,
        language: str = "en",
        executable: Path | None = None,
        builds: dict[str, Path] | None = None,
        cancelled: IsCancelled | None = None,
        startup_timeout: float = 60.0,
        request_timeout: float = 120.0,
    ) -> None:
        super().__init__(
            root,
            threads=threads,
            executable=executable,
            backend="cpu",
            builds=builds,
            cancelled=cancelled,
            startup_timeout=startup_timeout,
            request_timeout=request_timeout,
        )
        self.language = language

    def __enter__(self) -> RecogniserServer:
        self.start()
        return self

    @property
    def label(self) -> str:
        return "the speech recogniser"

    def synthesize(self, text: str, output: Path) -> None:
        raise EngineError("the speech recogniser doesn't speak")

    def transcribe(self, wav: Path) -> str:
        """What ``wav`` says, as plain text ("" if nothing was heard)."""
        if self._process is None:
            if not self._start_again:
                raise EngineError("the speech recogniser isn't running")
            self._start_again = False
            try:
                self._restart("didn't start")  # it gave up on a piece of audio, and was stopped
            except _StartTimedOut as start_error:
                if self._unanswered is None:
                    raise
                # It gave up because the computer was too busy, and still is: say that.
                raise self._too_slow() from start_error
        try:
            return self._transcribe_once(wav)
        except _ConnectionLost as error:
            if self._process is None:
                raise EngineError(f"the speech recogniser stopped answering: {error}") from error
            self._stop_if_asked()  # stopped on purpose (Cancel): not a crash
            crashed = _has_exited(self._process)
            log = _tail(self._log_path)
            # Crashed, or still busy with a request that ran out of time: start afresh.
            try:
                self._restart("crashed" if crashed else "stopped answering")
            except _StartTimedOut as start_error:
                if crashed or not isinstance(error, _TimedOut):
                    raise
                # Too busy to answer in time, and to start again in time: say that, not the
                # start-up's error. It's started before the next piece (as above).
                self._unanswered = ("", error)
                raise self._too_slow() from start_error
            try:
                return self._transcribe_once(wav)
            except _ConnectionLost as again:
                self._stop_if_asked()
                running = self._process is not None and not _has_exited(self._process)
                if running:  # never left busy with it: started afresh for the next piece
                    self._stop_process()
                    self._start_again = True
                if running and isinstance(again, _TimedOut):
                    self._unanswered = ("", again)
                    raise self._too_slow() from again
                if running:
                    raise EngineError(
                        f"the speech recogniser stopped answering: {again}"
                    ) from again
                raise EngineError(
                    "the speech recogniser crashed and didn't recover. Its log:\n"
                    f"{log if crashed else _tail(self._log_path)}"
                ) from again

    def _too_slow(self) -> EngineTooSlow:
        """A piece of audio ran out of time on a fresh recogniser too, or it couldn't start
        again in time after one did: the computer is too busy, which says nothing about the
        build (:func:`~tomecast.engines.audiocpp.too_slow_on_the_cpu`). It's worth another try
        by the book: its time limit is 2 minutes, not a slow voice's 25 or 55."""
        limit = self._time_limit("")
        return EngineTooSlow(
            f"the speech recogniser took more than {_duration(limit)} over one piece of audio, "
            "so this computer is too busy or too slow for it just now. Nothing was skipped: try "
            "again when the computer is less busy.",
            limit=limit,
            on_card=False,
            worth_retrying=True,
        )

    def _transcribe_once(self, wav: Path) -> str:
        body = json.dumps(
            {"model": MODEL_ID, "audio": str(wav.resolve()), "language": self.language}
        ).encode()
        request = urllib.request.Request(
            f"{self._base_url}/v1/audio/transcriptions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _LOCAL.open(request, timeout=self._time_limit("")) as response:
                payload = json.loads(response.read())
        except urllib.error.HTTPError as error:
            message = _error_message(error).replace("the voice engine", "the speech recogniser")
            raise EngineError(message) from error
        except ValueError as error:
            raise EngineError(f"the speech recogniser's answer wasn't JSON: {error}") from error
        except (OSError, http.client.HTTPException) as error:
            if isinstance(error, TimeoutError) or isinstance(
                getattr(error, "reason", None), TimeoutError
            ):  # while waiting for the reply, or (wrapped by urllib) for the connection
                raise _TimedOut(f"the speech recogniser didn't answer in time: {error}") from error
            raise _ConnectionLost(f"couldn't reach the speech recogniser: {error}") from error
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str):
            raise EngineError("the speech recogniser's answer had no text")
        return text

    def _server_config(self, port: int) -> dict[str, object]:
        return {
            "host": "127.0.0.1",
            "port": port,
            "backend": "cpu",
            "threads": self.threads,
            "lazy_load": False,
            "ui": False,
            "models": [
                {
                    "id": MODEL_ID,
                    "family": FAMILY,
                    "path": str(local_path(RECOGNISER, self._root).resolve()),
                    "task": "asr",
                    "mode": "offline",
                }
            ],
        }

    def _environment(self, private_dir: Path) -> dict[str, str]:
        # No eSpeak: the recogniser doesn't speak. Model files unpack under the same fixed
        # folder as the voice's (see KokoroServer._environment), and no graphics device is
        # touched, whatever the build.
        cache = self._root / "cache" / "audiocpp-tmp"
        cache.mkdir(parents=True, exist_ok=True)
        return {**os.environ, "TMPDIR": str(cache), **_NO_GRAPHICS_CARD}


def hears(
    root: Path,
    engine: Path,
    wav: Path,
    text: str,
    *,
    cancelled: IsCancelled | None = None,
) -> CheckResult:
    """``None`` if the recogniser, run by the engine build in the folder ``engine``, hears
    ``text`` in ``wav``; else why not. For a voice's self-check of a new engine build: the
    voice says its check sentence into ``wav``, and this proves the build can still run the
    recogniser, so a broken one is caught before a book starts, not by a book whose every
    chunk seems to skip.

    Only a recogniser that doesn't run, or hears next to nothing of the sentence (fewer than
    :data:`HEARD_AT_LEAST` of its words), fails the build. A few words missing pass: the
    premium voice itself sometimes leaves words out, and that's the voice's, not the build's
    (in a book, the check voices such a piece again)."""
    try:
        with RecogniserServer(root, executable=engine / EXECUTABLE, cancelled=cancelled) as server:
            heard = server.transcribe(wav)
    except (EngineError, OSError) as error:
        if too_slow_on_the_cpu(error):  # a busy computer, not the build
            return Inconclusive(f"the computer was too busy for the speech recogniser: {error}")
        return f"the speech recogniser didn't work: {error}"
    comparison = spoken_check.compare(text, heard)
    unheard = sum(len(gap.expected) for gap in comparison.gaps)
    if len(comparison.expected) - unheard >= min(HEARD_AT_LEAST, len(comparison.expected)):
        return None
    return f"the speech recogniser didn't hear the check sentence (it heard {heard!r})"
