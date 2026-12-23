"""Start the desktop window: the Qt application, fonts, Python types for QML, and Main.qml."""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import socket
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TextIO

from PySide6.QtCore import QSocketNotifier, QTimer, QUrl
from PySide6.QtGui import QFontDatabase, QGuiApplication, QIcon
from PySide6.QtQml import (
    QQmlApplicationEngine,
    QQmlImageProviderBase,
    qmlRegisterSingletonInstance,
)

from tomecast.gui.backend import Backend
from tomecast.gui.images import CoverSink
from tomecast.gui.settings import use_settings_file

_HERE = Path(__file__).resolve().parent
QML_MAIN = _HERE / "qml" / "Main.qml"
FONTS = _HERE / "fonts"
# The 256 px PNG: the window icon, for window managers that don't use the desktop entry.
WINDOW_ICON = _HERE / "icons" / "png" / "tomecast-256.png"


def load_fonts(folder: Path = FONTS) -> int:
    """Load every bundled .ttf (a missing or empty folder is fine). Returns how many loaded."""
    loaded = 0
    for font in sorted(folder.glob("*.ttf")) if folder.is_dir() else ():
        if QFontDatabase.addApplicationFont(str(font)) != -1:
            loaded += 1
    return loaded


def _register_dot_grid() -> None:
    try:
        from tomecast.gui.dotgrid import register_types
    except ImportError:
        return
    register_types()


def _image_provider() -> tuple[QQmlImageProviderBase | None, CoverSink | None]:
    """The ``dots`` image provider and its ``set_cover``, or ``(None, None)`` if missing."""
    try:
        from tomecast.gui.images import DotImageProvider
    except ImportError:
        return None, None
    provider = DotImageProvider()
    return provider, provider.set_cover


class _AfterHangUp:
    """``sys.stdout`` or ``sys.stderr`` after a hang-up: the terminal it wrote to may be gone, so
    a write or flush that fails (EIO, EPIPE) is dropped instead of raised. Otherwise the first
    thing said while quitting (a warning, a traceback) would stop the quit half-way, and a book
    being packaged would be left half-written. Once a write fails, the stream's file descriptor
    goes to the null device, so Python's own flush as it exits doesn't fail either. A stream
    that is still there (``2> log``) keeps getting everything."""

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        # The command line's own terminal streams (cli._TerminalText) know about hang-ups:
        # told, each drops its own errors, so one stream's dead terminal can't silence the other.
        if isinstance(getattr(stream, "hung_up", None), bool):
            with contextlib.suppress(Exception):
                stream.hung_up = True  # type: ignore[attr-defined]

    def write(self, text: str) -> int:
        with self._unless_gone():
            self.stream.write(text)
        return len(text)

    def flush(self) -> None:
        with self._unless_gone():
            self.stream.flush()

    def __getattr__(self, name: str) -> object:  # encoding, fileno, isatty and the rest
        return getattr(self.stream, name)

    @contextlib.contextmanager
    def _unless_gone(self) -> Iterator[None]:
        try:
            yield
        except (OSError, ValueError):  # ValueError: the stream was closed
            with contextlib.suppress(OSError, ValueError, AttributeError):
                nowhere = os.open(os.devnull, os.O_WRONLY)
                try:
                    os.dup2(nowhere, self.stream.fileno())
                finally:
                    os.close(nowhere)


@contextlib.contextmanager
def quit_on_signals(app: QGuiApplication) -> Iterator[None]:
    """Quit cleanly on SIGTERM (logout, ``kill``), Ctrl-C and a hang-up (SIGHUP: the terminal
    that started the window closed, an ssh session dropped) while the window runs.

    Python only runs signal handlers between bytecodes, and Qt's event loop keeps it inside C++,
    so without this the signals would be ignored until the system gave up and killed Tomecast
    (leaving no chance to stop the voice engine tidily). Python's C-level handler writes a byte
    to a socket that Qt watches; reading that byte runs Python again, and so the handler. A
    hang-up would otherwise end the process at once: a book being packaged wouldn't be written,
    and its hidden ``.partial`` file would stay in the book's folder.

    The quit is queued, so a signal that comes before the event loop runs (while the window
    starts) quits as soon as it does: ``app.quit()`` on its own does nothing until then.

    A hang-up under ``nohup`` (SIGHUP ignored from the start) stays ignored. After a hang-up,
    ``sys.stdout`` and ``sys.stderr`` drop write errors (:class:`_AfterHangUp`) until the
    ``with`` block ends. The previous handlers are put back as it ends.
    """
    reader, writer = socket.socketpair()
    reader.setblocking(False)
    writer.setblocking(False)
    notifier = QSocketNotifier(reader.fileno(), QSocketNotifier.Type.Read)

    def drain() -> None:
        with contextlib.suppress(OSError):
            while reader.recv(256):
                pass

    notifier.activated.connect(drain)
    streams: dict[str, TextIO] = {}  # what sys.stdout and sys.stderr were before a hang-up

    def ask_to_quit(signum: int, _frame: object) -> None:
        if sys.platform != "win32" and signum == signal.SIGHUP and not streams:
            for name in ("stdout", "stderr"):
                stream = getattr(sys, name)
                if stream is not None:
                    streams[name] = stream
                    setattr(sys, name, _AfterHangUp(stream))
        QTimer.singleShot(0, app.quit)

    signals = [signal.SIGTERM, signal.SIGINT]
    if sys.platform != "win32" and signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:
        signals.append(signal.SIGHUP)
    previous_fd = signal.set_wakeup_fd(writer.fileno(), warn_on_full_buffer=False)
    previous = {sig: signal.signal(sig, ask_to_quit) for sig in signals}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, signal.SIG_DFL if handler is None else handler)
        signal.set_wakeup_fd(previous_fd)
        notifier.setEnabled(False)
        reader.close()
        writer.close()
        for name, stream in streams.items():
            guarded = getattr(sys, name)
            if isinstance(guarded, _AfterHangUp) and guarded.stream is stream:
                guarded.flush()  # what's left goes now, or nowhere if the terminal is gone
                setattr(sys, name, stream)


def run(argv: Sequence[str] | None = None) -> int:
    """Open the window (optionally with a book) and return the exit code."""
    parser = argparse.ArgumentParser(prog="tomecast gui", description="Open Tomecast's window.")
    parser.add_argument("book", nargs="?", type=Path, help="an ebook to open")
    args, qt_args = parser.parse_known_args(list(sys.argv[1:] if argv is None else argv))

    app = QGuiApplication([sys.argv[0], *qt_args])
    app.setApplicationName("Tomecast")
    app.setOrganizationName("Tomecast")
    use_settings_file()  # an INI file on Windows, not the registry
    app.setDesktopFileName("tomecast")  # the Wayland app-id, which finds the launcher icon
    app.setWindowIcon(QIcon(str(WINDOW_ICON)))
    load_fonts()

    provider, cover_sink = _image_provider()
    # From before the backend starts its worker thread until finish() has stopped it, SIGTERM,
    # Ctrl-C and a hang-up ask the window to quit. Python's defaults (KeyboardInterrupt, or
    # ending at once) would otherwise leave run() with the thread still running, for Qt to
    # destroy (SIGABRT and a core dump), or leave a book half-packaged.
    with quit_on_signals(app):
        # The backend is created before the QML engine and outlives it.
        backend = Backend(cover_sink=cover_sink)
        app.aboutToQuit.connect(backend.shutdown)
        # The stubs say bytes for the name, but PySide6 only accepts str here.
        qmlRegisterSingletonInstance(Backend, "TomecastNative", 1, 0, "Backend", backend)  # type: ignore[arg-type]
        _register_dot_grid()

        engine = QQmlApplicationEngine()
        if provider is not None:
            engine.addImageProvider("dots", provider)
        engine.load(QUrl.fromLocalFile(str(QML_MAIN)))
        if not engine.rootObjects():
            print(f"tomecast: error: couldn't load the window from {QML_MAIN}", file=sys.stderr)
            del engine
            return finish(backend, 1)
        if args.book is not None:
            # os.path, not Path: Path.expanduser raises for a user that doesn't exist, and
            # Path.resolve for a link that points to itself (Python 3.12). openBook says why
            # such a book can't be opened.
            book = os.path.realpath(os.path.expanduser(args.book))
            backend.openBook(QUrl.fromLocalFile(book))
        code = app.exec()
        del engine  # the QML engine goes first, while the backend it uses still exists
        return finish(backend, code)


def finish(backend: Backend, code: int) -> int:
    """Shut ``backend`` down and return ``code``. If its worker is still busy even so (an
    engine stuck in a graphics driver, a download read that stalled), leave the process at
    once instead: returning would let Qt destroy a running thread, which aborts with a core
    dump. Settings and output are written first; the engines get SIGKILL anyway, from the
    parent-death signal each one was started with."""
    backend.shutdown()
    if backend.worker_thread.isRunning():
        with contextlib.suppress(Exception):
            backend.save_settings()
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(Exception):
                stream.flush()
        os._exit(code)
    return code
