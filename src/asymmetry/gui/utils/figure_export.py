"""Export a figure folder through the shared export sequence."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from PySide6.QtCore import QFile
from PySide6.QtWidgets import QMessageBox, QWidget

from asymmetry.figure_export import FORMATS, Figure, export_folder
from asymmetry.gui.tasks import TaskWorker, check_task_cancelled
from asymmetry.gui.utils.plot_export import start_export
from asymmetry.gui.windows.export_preview import ExportResult

_SUFFIX = ".mplplot"
_FILTERS = {f"{name.upper()} figure folder (*{_SUFFIX})": name for name in FORMATS}


class FigureBuild(Protocol):
    """Write a figure's data files to a folder and return the figure."""

    def __call__(self, folder: Path, *, cancelled: Callable[[], bool]) -> Figure: ...


def _generate(
    worker: TaskWorker, *, build: FigureBuild, folder: Path, output_format: str, replace: bool
) -> ExportResult:
    """Write, draw and publish the folder, then move the one it replaced to the trash."""
    start = written = time.perf_counter()

    def write(staged: Path) -> Figure:
        nonlocal written
        figure = build(staged, cancelled=worker.is_cancelled)
        written = time.perf_counter()
        worker.progress.emit(0, 0, "Drawing figure…")
        return figure

    exported = export_folder(
        folder,
        write,
        output_format=output_format,
        poll=lambda: check_task_cancelled(worker),
        replace=replace,
    )
    summary = f"Figure exported to {folder}"
    if exported.replaced is not None and not QFile.moveToTrash(str(exported.replaced)):
        summary += (
            "\nThe folder it replaced could not be moved to the trash. "
            f"It is now {exported.replaced}"
        )
    return ExportResult(
        exported.files, exported.preview, summary, written - start, time.perf_counter() - written
    )


def _resolve_paths(path: Path) -> tuple[Path, Path]:
    folder = path if path.suffix == _SUFFIX else path.with_name(f"{path.stem}{_SUFFIX}")
    return folder / f"{folder.stem}.py", folder


def _confirm_replacement(parent: QWidget, folder: Path) -> bool:
    """Ask before replacing a folder that holds anything."""
    answer = QMessageBox.question(
        parent,
        "Replace figure folder?",
        f"{folder.name} already exists. Replace it and move the existing one, "
        "with everything in it, to the trash?",
    )
    return answer == QMessageBox.StandardButton.Yes


def run_figure_export(
    parent: QWidget, *, default_name: str, prepare: Callable[[], FigureBuild]
) -> None:
    """Ask for a destination and format, then write and draw the figure on a worker.

    ``prepare`` runs on the GUI thread and returns a builder that holds no widgets or artists.
    """

    def capture(_script: Path, folder: Path, file_filter: str):
        replace = folder.exists() and not (folder.is_dir() and not any(folder.iterdir()))
        if replace and not _confirm_replacement(parent, folder):
            return None
        build = prepare()
        output_format = _FILTERS.get(file_filter, FORMATS[0])
        return lambda worker: _generate(
            worker, build=build, folder=folder, output_format=output_format, replace=replace
        )

    start_export(
        parent,
        dialog_title="Export Figure",
        default_name=f"{default_name}{_SUFFIX}",
        file_filter=";;".join(_FILTERS),
        resolve_paths=_resolve_paths,
        preview_title="Figure Preview",
        script_label="Python script",
        prepare=capture,
    )
