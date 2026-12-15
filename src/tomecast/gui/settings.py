"""Where the window keeps its settings: always in a file, never in the Windows registry.

On Windows, ``QSettings`` writes to the registry unless it's told otherwise. Tomecast keeps
an INI file in :func:`tomecast.oslayer.config_dir` instead (#39), so the settings are easy to
find, copy and delete. Linux keeps its settings in a file already, so nothing changes there.

This module loads nothing but ``QtCore``, so it can be tested on Windows before the rest of
the window can load there.
"""

from __future__ import annotations

from PySide6.QtCore import QSettings

from tomecast import oslayer

INI_NAME = "Tomecast.ini"


def use_settings_file() -> None:
    """On Windows, make every ``QSettings()`` (the backend's, and QML's ``Settings``) use
    ``config_dir()/Tomecast.ini``. On Linux it does nothing: ``QSettings`` already keeps
    ``config_dir()/Tomecast.conf``.

    Call it after the organization and application names are set to "Tomecast", and before
    the first ``QSettings`` is made. Qt names the file ``<path>/<organization>/<application>
    .ini``, so the path it's given is the folder above ``config_dir()``.
    """
    if not oslayer.IS_WINDOWS:
        return
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(
        QSettings.Format.IniFormat,
        QSettings.Scope.UserScope,
        str(oslayer.config_dir().parent),
    )
