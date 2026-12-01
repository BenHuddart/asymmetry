"""Remembered export and project locations for GUI file dialogs."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings

_EXPORT_DIR_KEY = "io/last_export_dir"
_OPEN_DIR_KEY = "io/last_open_dir"
_PROJECT_DIR_KEY = "io/last_project_dir"


def _default_path(directory_key: str, default_name: str) -> str:
    settings = QSettings()
    base_dir = settings.value(directory_key, "", str) or settings.value(_OPEN_DIR_KEY, "", str)
    return str((Path(base_dir) if base_dir else Path.home()) / default_name)


def _remember_path(directory_key: str, selected_path: str) -> None:
    path = Path(selected_path).expanduser()
    try:
        parent = path.resolve().parent
    except (OSError, RuntimeError):
        parent = path.absolute().parent
    QSettings().setValue(directory_key, str(parent))


def default_export_path(default_name: str) -> str:
    """Suggest a filename in the export folder, then the data folder or home."""
    return _default_path(_EXPORT_DIR_KEY, default_name)


def remember_export_path(selected_path: str) -> None:
    """Remember the parent directory of a completed export."""
    _remember_path(_EXPORT_DIR_KEY, selected_path)


def default_project_path(default_name: str = "") -> str:
    """Suggest a project directory or filename, falling back to data or home."""
    return _default_path(_PROJECT_DIR_KEY, default_name)


def remember_project_path(selected_path: str) -> None:
    """Remember the parent directory of a successfully opened or saved project."""
    _remember_path(_PROJECT_DIR_KEY, selected_path)


def resolve_gle_export_paths(
    selected_path: str | Path,
    *,
    folder: bool = True,
) -> tuple[Path, Path]:
    """Resolve the final `.gle` path and export directory for GLE exports."""
    output_path = Path(selected_path).expanduser()
    export_dir = output_path.parent

    if folder:
        if output_path.suffix == ".gleplot":
            export_dir = output_path
        else:
            export_dir = output_path.parent / f"{output_path.stem}.gleplot"
        output_path = export_dir / f"{export_dir.stem}.gle"

    return output_path, export_dir
