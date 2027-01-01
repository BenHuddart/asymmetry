"""The export sequence, file names and dialogs shared by every plot exporter."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from asymmetry.gui.export_paths import default_export_path, remember_export_path
from asymmetry.gui.styles.metrics import dialog_width, row_height
from asymmetry.gui.tasks import TaskWorker
from asymmetry.gui.windows.export_preview import ExportPreview, ExportResult


def _test_mode() -> bool:
    """True under pytest: suppress warning and information dialogs."""
    return bool(os.environ.get("PYTEST_CURRENT_TEST"))


def safe_file_token(value: str, fallback: str = "dataset") -> str:
    """Sanitize a string for use in an exported filename."""
    token = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(value).strip())
    token = "_".join(part for part in token.split("_") if part)
    return token or fallback


def dedup_export_token(base: str, used: set[str] | None) -> str:
    """Return a token unique within *used*, suffixing ``_2``, ``_3`` on clash.

    Tokens differing only in case clash: Windows and macOS disks fold it. Guards against two exported series whose labels sanitize to the same
    token silently overwriting each other's ``.dat``/``.fit`` files.
    """
    if used is None:
        return base
    token = base
    n = 2
    while token.casefold() in used:
        token = f"{base}_{n}"
        n += 1
    used.add(token.casefold())
    return token


def show_warning(parent: QWidget, title: str, message: str) -> None:
    if _test_mode():
        return
    QMessageBox.warning(parent, title, message)


def show_export_result_dialog(parent: QWidget, title: str, summary: str, details: str) -> None:
    """Show export results with scrollable details and a fixed bottom button."""
    if _test_mode():
        return
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setModal(True)
    dialog.resize(dialog_width(105), row_height() * 16)

    layout = QVBoxLayout(dialog)
    summary_label = QLabel(summary)
    summary_label.setWordWrap(True)
    layout.addWidget(summary_label)

    details_view = QTextEdit()
    details_view.setReadOnly(True)
    details_view.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
    details_view.setPlainText(details)
    details_view.setMinimumHeight(row_height() * 6)
    details_view.setMaximumHeight(row_height() * 10)
    layout.addWidget(details_view)

    button_row = QHBoxLayout()
    button_row.addStretch()
    close_btn = QPushButton("OK")
    close_btn.clicked.connect(dialog.accept)
    button_row.addWidget(close_btn)
    layout.addLayout(button_row)

    dialog.exec()


def start_export(
    parent: QWidget,
    *,
    dialog_title: str,
    default_name: str,
    file_filter: str,
    resolve_paths: Callable[[Path], tuple[Path, Path]],
    preview_title: str,
    script_label: str,
    prepare: Callable[[Path, Path, str], Callable[[TaskWorker], ExportResult | None] | None],
) -> None:
    """Choose a destination, capture widget state, then export on the preview's worker.

    ``resolve_paths`` turns the chosen path into the script and its folder. ``prepare`` receives
    both and the chosen filter on the GUI thread, and returns ``None`` to cancel. The callable it
    returns runs on the worker and must retain no widgets, artists or panel callbacks. An export
    already writing to the folder is shown instead.
    """
    path, chosen_filter = QFileDialog.getSaveFileName(
        parent, dialog_title, default_export_path(default_name), file_filter
    )
    if not path:
        return
    remember_export_path(path)
    script, folder = (resolved.absolute() for resolved in resolve_paths(Path(path)))
    destination = folder.resolve()
    for active in QApplication.topLevelWidgets():
        if (
            isinstance(active, ExportPreview)
            and active.destination == destination
            and active.tasks.active_count
        ):
            active.show()
            active.raise_()
            active.activateWindow()
            return
    export = prepare(script, folder, chosen_filter)
    if export is None:
        return
    owner = parent
    while not isinstance(owner, QMainWindow) and owner.parentWidget() is not None:
        owner = owner.parentWidget()
    preview = ExportPreview(owner, title=preview_title, destination=destination)
    preview.details.setPlainText(f"{script_label}: {script}")
    preview.show()
    preview.tasks.start(
        export,
        on_finished=preview.export_finished,
        on_error=preview.export_failed,
        on_progress=preview.export_progress,
    )
