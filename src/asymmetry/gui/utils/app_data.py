"""Resolve the shared application-data location without creating it."""

from pathlib import Path

from PySide6.QtCore import QStandardPaths


def app_data_dir(*, local: bool = False) -> Path:
    """Return the platform's app-data directory, with non-roaming storage when local."""
    locations = QStandardPaths.StandardLocation
    location = locations.AppLocalDataLocation if local else locations.AppDataLocation
    return Path(QStandardPaths.writableLocation(location))
