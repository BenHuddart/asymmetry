"""Collect a folder + run-number range for the "Load run range…" workflow.

The native Open dialog's File-name field truncates a long quoted list, so a
contiguous run series (e.g. BiSCCO 1276–1289) had to be loaded in batches. This
dialog gathers a folder, an optional prefix, and an inclusive first/last run;
the main window then calls :func:`asymmetry.core.io.resolve_run_range` to expand
that into the existing files and loads them through the usual batch path.

The dialog prefills the prefix and inclusive bounds from the run filenames
found in the chosen folder. Prefix edits reuse that folder scan.
"""

from __future__ import annotations

from collections import Counter
from functools import partial
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from asymmetry.core.io import scan_run_files
from asymmetry.core.io.run_range import ScanRunFilesResult
from asymmetry.gui.styles import tokens
from asymmetry.gui.tasks import TaskRunner, TaskWorker, check_task_cancelled

_MAX_RUN = 99_999_999


class RunRangeDialog(QDialog):
    """Collect ``(folder, first, last, prefix)`` for a run-range load."""

    def __init__(self, parent=None, *, initial_dir: str | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Load Run Range")
        self._tasks = TaskRunner(self)
        self._scan_worker: TaskWorker | None = None
        self._scan_revision = 0
        self._committed_folder: Path | None = None
        self._scan_result: ScanRunFilesResult | None = None
        self._bounds_prefix: str | None = None

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Load a contiguous run series by folder and run number, bypassing "
                "the Open dialog's file-name length limit. Missing runs in the range "
                "are skipped."
            )
        )

        form = QFormLayout()

        folder_row = QHBoxLayout()
        self._folder_edit = QLineEdit(self)
        self._folder_edit.setPlaceholderText("Folder containing the run files")
        if initial_dir:
            self._folder_edit.setText(initial_dir)
        browse = QPushButton("Browse…", self)
        browse.clicked.connect(self._on_browse)
        folder_row.addWidget(self._folder_edit, 1)
        folder_row.addWidget(browse)
        form.addRow("Folder:", folder_row)

        self._prefix_edit = QLineEdit(self)
        self._prefix_edit.setPlaceholderText("e.g. MUSR (blank = auto-detect)")
        form.addRow("Prefix:", self._prefix_edit)

        self._first_spin = QSpinBox(self)
        self._first_spin.setRange(0, _MAX_RUN)
        form.addRow("First run:", self._first_spin)

        self._last_spin = QSpinBox(self)
        self._last_spin.setRange(0, _MAX_RUN)
        form.addRow("Last run:", self._last_spin)

        layout.addLayout(form)

        self._scan_warning_label = QLabel()
        self._scan_warning_label.setStyleSheet(f"color: {tokens.WARN};")
        self._scan_warning_label.setWordWrap(True)
        self._scan_warning_label.hide()
        layout.addWidget(self._scan_warning_label)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self._buttons.accepted.connect(self._on_accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        self._folder_edit.editingFinished.connect(self._prefill_from_folder)
        self._prefix_edit.editingFinished.connect(self._on_prefix_edited)
        if initial_dir:
            self._prefill_from_folder()

    # ── interaction ──────────────────────────────────────────────────────

    def _on_browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select run folder", self.folder())
        if folder:
            self._folder_edit.setText(folder)
            self._prefill_from_folder(retry_failed=True)

    def _prefill_from_folder(self, *, retry_failed: bool = False) -> None:
        """Scan a new folder or retry a failed scan on explicit confirmation."""
        text = self.folder()
        folder = Path(text) if text else None
        if folder == self._committed_folder and (
            not retry_failed or self._scan_worker is not None or self._scan_result is not None
        ):
            return
        if self._scan_worker is not None:
            self._scan_worker.cancel()
            self._scan_worker = None
        self._scan_revision += 1
        self._committed_folder = folder
        self._scan_result = None
        self._bounds_prefix = None
        self._prefix_edit.clear()
        self._first_spin.setValue(0)
        self._last_spin.setValue(0)
        if folder is None:
            self._set_scan_controls(True)
            self._scan_warning_label.setText("Choose a folder containing the run files.")
            self._scan_warning_label.show()
            return

        def scan(worker: TaskWorker) -> ScanRunFilesResult | str:
            try:
                return scan_run_files(folder, cancel_check=partial(check_task_cancelled, worker))
            except ValueError:
                return "The chosen folder does not exist."
            except OSError:
                return "The chosen folder could not be scanned."

        self._set_scan_controls(False)
        self._scan_warning_label.setText("Scanning run files…")
        self._scan_warning_label.show()
        apply_scan = partial(self._apply_scan, self._scan_revision)
        self._scan_worker = self._tasks.start(scan, on_finished=apply_scan, on_error=apply_scan)

    def _set_scan_controls(self, enabled: bool) -> None:
        self._buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(enabled)
        for widget in (self._prefix_edit, self._first_spin, self._last_spin):
            widget.setEnabled(enabled)

    def _apply_scan(self, revision: int, result: ScanRunFilesResult | str) -> None:
        if revision != self._scan_revision:
            return
        self._scan_worker = None
        self._set_scan_controls(True)
        if isinstance(result, str):
            self._scan_warning_label.setText(result)
            return
        self._scan_result = result
        self._prefill_run_bounds(result)

    def _on_prefix_edited(self) -> None:
        prefix = self.prefix()
        if (
            self._scan_result is not None
            and (prefix.lower() if prefix else None) != self._bounds_prefix
        ):
            self._prefill_run_bounds(self._scan_result)

    def _prefill_run_bounds(self, result: ScanRunFilesResult) -> None:
        """Use only runs matching the prefix in the last scan."""
        entries = result.entries
        prefix = self.prefix()
        if prefix is None:
            prefixes = Counter(name.lower() for name, _, _ in entries if name)
            if prefixes:
                common = prefixes.most_common(1)[0][0]
                prefix = next(name for name, _, _ in entries if name.lower() == common)
                self._prefix_edit.setText(prefix)
        self._bounds_prefix = prefix.lower() if prefix else None
        runs = [run for name, run, _ in entries if name.lower() == (self._bounds_prefix or "")]
        self._first_spin.setValue(min(runs, default=0))
        self._last_spin.setValue(max(runs, default=0))

        if result.truncated:
            self._scan_warning_label.setText(
                f"This folder has too many files to scan in full — showing the first "
                f"{len(result.entries)} run files found. Adjust the range by hand if "
                "runs are missing."
            )
        elif not entries:
            self._scan_warning_label.setText("No run files were found in the chosen folder.")
        elif not runs:
            self._scan_warning_label.setText("No run files match the chosen prefix.")
        self._scan_warning_label.setVisible(result.truncated or not runs)

    def _on_accept(self) -> None:
        self._prefill_from_folder(retry_failed=True)
        if self._scan_result is None:
            return
        self._on_prefix_edited()
        if self.first_run() > self.last_run():
            self._warn("The first run must not be after the last run.")
            return
        self.accept()

    def done(self, result: int) -> None:
        """Dismiss the dialog and let Qt drain queued worker cleanup."""
        self._scan_revision += 1
        self._scan_worker = None
        self._tasks.shutdown(timeout_ms=0)
        super().done(result)
        self.deleteLater()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.reject()
        event.accept()

    def _warn(self, message: str) -> None:
        from PySide6.QtWidgets import QMessageBox

        QMessageBox.warning(self, "Load Run Range", message)

    # ── results ──────────────────────────────────────────────────────────

    def folder(self) -> str:
        return self._folder_edit.text().strip()

    def prefix(self) -> str | None:
        text = self._prefix_edit.text().strip()
        return text or None

    def first_run(self) -> int:
        return int(self._first_spin.value())

    def last_run(self) -> int:
        return int(self._last_spin.value())
