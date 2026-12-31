"""Resolve the shared application-data location without creating it."""

from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths


def app_data_dir(*, local: bool = False) -> Path:
    """Return the platform's app-data directory, with non-roaming storage when local."""
    locations = QStandardPaths.StandardLocation
    location = locations.AppLocalDataLocation if local else locations.AppDataLocation
    return Path(QStandardPaths.writableLocation(location))


def redirect_settings(directory: Path) -> None:
    """Keep every later ``QSettings()`` in *directory*, away from the user's own settings."""
    # Native macOS and Windows stores are not files, so only a named format can be moved.
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
        QSettings.setPath(QSettings.Format.IniFormat, scope, str(directory))
