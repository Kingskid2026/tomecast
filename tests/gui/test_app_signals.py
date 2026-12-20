"""The window quits cleanly on SIGTERM, Ctrl-C and a hang-up (Qt's event loop would otherwise
hide the first two, and a hang-up would end it at once)."""

from __future__ import annotations

import errno
import io
import os
import select
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from tomecast.gui import app as app_module

TESTS = Path(__file__).resolve().parents[1]
# Every signal the window quits on. A hang-up (SIGHUP) doesn't exist on Windows.
STOPS = [signal.SIGTERM, signal.SIGINT] + ([] if sys.platform == "win32" else [signal.SIGHUP])
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no hang-up signal")


def _environment(tmp_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        QT_QPA_PLATFORM="offscreen",
        QT_QUICK_BACKEND="software",
        QT_QPA_PLATFORMTHEME="",
        XDG_CONFIG_HOME=str(tmp_path / "config"),  # keep the window's settings out of ~
        XDG_DATA_HOME=str(tmp_path / "data"),
        TOMECAST_REDUCE_MOTION="1",
    )
    return env


def _wait_for(path: Path, child: subprocess.Popen[bytes], what: str = "started") -> None:
    deadline = time.monotonic() + 60
    while not path.exists():
        assert child.poll() is None, f"the window exited before it {what}"
        assert time.monotonic() < deadline, f"the window never {what}"
        time.sleep(0.05)


@pytest.mark.parametrize("sig", STOPS, ids=lambda sig: sig.name)
def test_window_quits_on_signal(tmp_path: Path, sig: signal.Signals) -> None:
    env = _environment(tmp_path)
    ready = tmp_path / "ready"
    shut_down = tmp_path / "shut-down"
    # Start the real window in a child process and tell the test once its event loop runs.
    code = (
        "import sys, pathlib\n"
        "from PySide6.QtCore import QTimer\n"
        "from tomecast.gui import app, backend\n"
        "shutdown = backend.Backend.shutdown\n"
        "def recorded(self):\n"
        "    shutdown(self)\n"
        f"    pathlib.Path({str(shut_down)!r}).touch()\n"
        "backend.Backend.shutdown = recorded\n"
        f"QTimer.singleShot(0, lambda: pathlib.Path({str(ready)!r}).touch())\n"
        "sys.exit(app.run([]))\n"
    )
    child = subprocess.Popen([sys.executable, "-c", code], env=env)
    try:
        deadline = time.monotonic() + 60
        while not ready.exists():
            assert child.poll() is None, "the window exited before it was ready"
            assert time.monotonic() < deadline, "the window never started"
            time.sleep(0.05)
        child.send_signal(sig)
        assert child.wait(timeout=20) == 0  # not killed by the signal (-1 for a hang-up)
        assert shut_down.exists()  # through the backend's own shutdown
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


@pytest.mark.parametrize("sig", STOPS, ids=lambda sig: sig.name)
def test_a_signal_as_the_window_starts_quits_cleanly(tmp_path: Path, sig: signal.Signals) -> None:
    """Ctrl-C (or `kill`) just after `tomecast gui` starts: the worker thread is running, and
    neither the window nor its event loop is there yet. It quits as soon as the loop runs,
    instead of leaving the thread for Qt to destroy (SIGABRT and a core dump)."""
    code = (
        "import ctypes, os, sys\n"
        "ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0: no core dump if it aborts\n"
        "from tomecast import cli\n"
        "from tomecast.gui import app\n"
        "made = app._register_dot_grid  # called just after the backend is made\n"
        "def signalled():\n"
        f"    os.kill(os.getpid(), {int(sig)})\n"
        "    made()\n"
        "app._register_dot_grid = signalled\n"
        "sys.exit(cli.main(['gui']))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=_environment(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert done.returncode == 0, done.stderr  # not 130 and then SIGABRT, and not left running
    assert "Destroyed while thread" not in done.stderr
    assert "KeyboardInterrupt" not in done.stderr


@posix_only
def test_a_hang_up_under_nohup_stays_ignored(tmp_path: Path) -> None:
    """`nohup tomecast gui`: SIGHUP is ignored from the start, so the window carries on."""
    seen, carried_on = tmp_path / "seen", tmp_path / "carried-on"
    code = textwrap.dedent(
        f"""
        import os, pathlib, signal, sys
        from PySide6.QtCore import QTimer
        from tomecast import cli

        def hang_up():
            pathlib.Path({str(seen)!r}).write_text(signal.getsignal(signal.SIGHUP).name)
            os.kill(os.getpid(), signal.SIGHUP)
            QTimer.singleShot(500, carry_on)

        def carry_on():
            pathlib.Path({str(carried_on)!r}).touch()
            os.kill(os.getpid(), signal.SIGTERM)

        QTimer.singleShot(0, hang_up)
        code = cli.main(["gui"])
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN, "not left ignored"
        sys.exit(code)
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=_environment(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN),  # as nohup does
    )

    assert done.returncode == 0, done.stderr
    assert seen.read_text() == "SIG_IGN"  # the window didn't take it over
    assert carried_on.exists()  # it went on running after the hang-up


@posix_only
@pytest.mark.parametrize("via_cli", [True, False], ids=["tomecast gui", "app.run"])
def test_the_window_quits_when_its_terminal_closes(tmp_path: Path, via_cli: bool) -> None:
    """The terminal that started the window closes: the kernel hangs up on the window, and
    from then on every write to the terminal fails (EIO). Whatever is said while the window
    quits mustn't stop the quit half-way, nor make its exit code an error."""
    ready, shut_down = tmp_path / "ready", tmp_path / "shut-down"
    run = 'cli.main(["gui"])' if via_cli else "app.run([])"
    code = textwrap.dedent(
        f"""
        import fcntl, pathlib, sys, termios
        # Take the terminal as this session's controlling terminal, as a shell's job has it.
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)
        from PySide6.QtCore import QTimer
        from tomecast import cli
        from tomecast.gui import app, backend

        shutdown = backend.Backend.shutdown

        def talkative(self):
            print("closing the window", flush=True)
            print("tomecast: something to say while quitting", file=sys.stderr)
            shutdown(self)
            print("closed", file=sys.stderr)
            pathlib.Path({str(shut_down)!r}).touch()

        backend.Backend.shutdown = talkative
        QTimer.singleShot(0, lambda: pathlib.Path({str(ready)!r}).touch())
        code = {run}
        print("and after the window", flush=True)
        print("tomecast: one more line", file=sys.stderr)
        sys.exit(code)
        """
    )
    terminal, window_side = os.openpty()
    child = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=window_side,
        stdout=window_side,
        stderr=window_side,
        env=_environment(tmp_path),
        start_new_session=True,
    )
    os.close(window_side)
    said = b""
    try:
        deadline = time.monotonic() + 60
        while not ready.exists():
            assert child.poll() is None, f"the window exited before it started: {said!r}"
            assert time.monotonic() < deadline, "the window never started"
            if select.select([terminal], [], [], 0.05)[0]:
                said += os.read(terminal, 65536)  # so the terminal never fills up
        os.close(terminal)  # the terminal window closes
        terminal = -1

        assert child.wait(timeout=30) == 0  # not killed by the hang-up, nor failing to write
        assert shut_down.exists()  # the shutdown ran to its end
    finally:
        if terminal != -1:
            os.close(terminal)
        if child.poll() is None:
            child.kill()
            child.wait()


PACKAGING = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path

    folder, tests = Path(sys.argv[1]), sys.argv[2]
    sys.path[:0] = [tests + "/gui", tests]
    from PySide6.QtCore import QSettings, QTimer
    from tomecast import packaging
    from tomecast.gui import app, backend as backend_module
    from tomecast.speed import Speeds
    from test_backend import Engines, _short_book

    book = _short_book(folder)
    encode = packaging._encode

    def slow_encode(*args, **kwargs):
        encode(*args, **kwargs)  # ffmpeg has written the hidden .partial.m4b
        (folder / "packaging").touch()
        deadline = time.monotonic() + 20
        while not (folder / "hung-up").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.5)  # the window is quitting meanwhile

    packaging._encode = slow_encode

    class Window(backend_module.Backend):
        def __init__(self, cover_sink=None):
            super().__init__(
                engine_factory=Engines(),
                gpu_check=lambda: False,
                device_scanner=lambda root, cancelled: [],
                speed_probe=lambda root, card, cancelled, devices: Speeds(),
                assets=(),
                data_root=folder / "data",
                player=None,
                settings=QSettings(str(folder / "settings.ini"), QSettings.Format.IniFormat),
                system_check=lambda: None,
                cover_sink=cover_sink,
            )
            self._starter = QTimer(self)
            self._starter.timeout.connect(self._start_when_read)
            self._starter.start(50)

        def _start_when_read(self):
            if self.screen == "chapters":
                self._starter.stop()
                self.goTo("voice")
                self.startConversion()

        def shutdown(self):
            super().shutdown()
            (folder / "shut-down").touch()

    app.Backend = Window
    sys.exit(app.run([str(book)]))
    """
)


@posix_only
def test_a_hang_up_while_packaging_finishes_the_audiobook(tmp_path: Path) -> None:
    """The terminal closes while the audiobook is being packaged. The window waits for the
    packaging to finish, as closing it does, so the book is written and no hidden
    ``.partial.m4b`` is left in the book's folder."""
    script = tmp_path / "hang_up_while_packaging.py"
    script.write_text(PACKAGING)
    folder = tmp_path / "books"
    folder.mkdir()
    log = (tmp_path / "log").open("w+")
    child = subprocess.Popen(
        [sys.executable, str(script), str(folder), str(TESTS)],
        env=_environment(tmp_path),
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for(folder / "packaging", child, "packaged")
        assert list(folder.glob(".*.partial.m4b"))  # half-written when the hang-up comes

        child.send_signal(signal.SIGHUP)
        (folder / "hung-up").touch()
        code = child.wait(timeout=60)

        log.seek(0)
        assert code == 0, log.read()  # not killed by the hang-up
        assert (folder / "shut-down").exists()
        assert (folder / "Short Book.m4b").is_file()  # the audiobook was written
        assert not list(folder.glob(".*partial*"))  # and nothing half-written left behind
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        log.close()


@posix_only
def test_the_previous_handlers_come_back(qapp: QApplication) -> None:
    def mine(signum: int, frame: object) -> None:
        pass

    before = signal.signal(signal.SIGHUP, mine)
    try:
        with app_module.quit_on_signals(qapp):
            assert signal.getsignal(signal.SIGHUP) is not mine  # the window's, meanwhile
        assert signal.getsignal(signal.SIGHUP) is mine
    finally:
        signal.signal(signal.SIGHUP, before)


class _GoneTerminal(io.StringIO):
    """A stream whose terminal has gone: every write fails, as after a hang-up."""

    def __init__(self, fileno: int) -> None:
        super().__init__()
        self._fileno = fileno

    def write(self, text: str) -> int:
        raise OSError(errno.EIO, "Input/output error")

    def flush(self) -> None:
        raise OSError(errno.EIO, "Input/output error")

    def fileno(self) -> int:
        return self._fileno


def test_after_a_hang_up_writes_that_fail_are_dropped(tmp_path: Path) -> None:
    with (tmp_path / "terminal").open("w") as terminal:
        stream = app_module._AfterHangUp(_GoneTerminal(terminal.fileno()))

        print("tomecast: something to say", file=stream)
        stream.flush()

        # What follows goes to the null device, so Python's flush as it exits can't fail.
        assert os.path.samestat(os.fstat(terminal.fileno()), os.stat(os.devnull))


def test_after_a_hang_up_a_stream_still_there_gets_everything() -> None:
    log = io.StringIO()  # `tomecast gui 2> log`: the terminal went, the log didn't
    stream = app_module._AfterHangUp(log)

    print("kept", file=stream)

    assert log.getvalue() == "kept\n"
