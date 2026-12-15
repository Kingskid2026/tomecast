"""The window's settings are a file on every system, never the Windows registry (#39).

These load only QtCore, so they run on the Windows CI job too, before the window can."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QSettings

from tomecast import oslayer
from tomecast.gui.settings import INI_NAME, use_settings_file


def _ini_user_path() -> str:
    """The folder ``QSettings`` puts user INI files under now (Qt has no getter for it)."""
    probe = QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "org", "app")
    return str(Path(probe.fileName()).parent.parent)


@pytest.fixture
def qt_settings_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Tomecast's names, the config folder in ``tmp_path``, and Qt's global settings state
    put back afterwards, so no other test sees the change."""
    names = QCoreApplication.organizationName(), QCoreApplication.applicationName()
    default_format = QSettings.defaultFormat()
    ini_path = _ini_user_path()
    QCoreApplication.setOrganizationName("Tomecast")
    QCoreApplication.setApplicationName("Tomecast")
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    try:
        yield
    finally:
        QCoreApplication.setOrganizationName(names[0])
        QCoreApplication.setApplicationName(names[1])
        QSettings.setDefaultFormat(default_format)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, ini_path)


def _check_ini_file(tmp_path: Path) -> None:
    settings = QSettings()
    assert settings.format() == QSettings.Format.IniFormat  # not the registry
    expected = oslayer.config_dir() / INI_NAME
    assert expected.parent == tmp_path / "Tomecast"
    assert Path(settings.fileName()) == expected
    settings.setValue("outputFormat", "mp3")
    settings.sync()
    assert settings.status() == QSettings.Status.NoError
    assert "outputFormat=mp3" in expected.read_text(encoding="utf-8")


@pytest.mark.usefixtures("qt_settings_state")
def test_windows_keeps_the_settings_in_an_ini_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Run Windows' branch here too, so Linux CI checks it as well as the Windows job.
    monkeypatch.setattr(oslayer, "IS_WINDOWS", True)
    use_settings_file()
    _check_ini_file(tmp_path)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only behaviour")
@pytest.mark.usefixtures("qt_settings_state")
def test_the_settings_file_on_windows_is_under_app_data(tmp_path: Path) -> None:
    use_settings_file()
    _check_ini_file(tmp_path)
    assert oslayer.config_dir() == tmp_path / "Tomecast"  # %APPDATA%\Tomecast


@pytest.mark.skipif(sys.platform == "win32", reason="Linux and other POSIX systems")
@pytest.mark.usefixtures("qt_settings_state")
def test_linux_keeps_the_settings_file_it_always_had() -> None:
    use_settings_file()
    settings = QSettings()
    # Qt's native format on Linux is already a file, ~/.config/Tomecast/Tomecast.conf.
    assert settings.format() == QSettings.Format.NativeFormat
    assert Path(settings.fileName()).name == "Tomecast.conf"
    assert QSettings.defaultFormat() == QSettings.Format.NativeFormat
