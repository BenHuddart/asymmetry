"""Tests for folder and prefix prefill in the run-range dialog."""

from __future__ import annotations

import os
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton

from asymmetry.core.io import run_range
from asymmetry.gui.tasks import TaskCancelledError
from asymmetry.gui.windows.run_range_dialog import RunRangeDialog
from tests._qt_helpers import wait_for


def _touch(folder: Path, name: str) -> None:
    (folder / name).write_bytes(b"")


def _wait_for_prefill(dialog: RunRangeDialog, qapp: QApplication) -> None:
    ok = dialog._buttons.button(dialog._buttons.StandardButton.Ok)
    wait_for(ok.isEnabled, qapp)


@pytest.fixture
def mixed_folder(tmp_path: Path) -> Path:
    for prefix, first, last in (("EMU", 20882, 20890), ("ARGUS", 76935, 76961)):
        for run in range(first, last + 1):
            _touch(tmp_path, f"{prefix}{run:08d}.nxs")
    return tmp_path


def test_prefill_and_prefix_edit_use_only_matching_runs(
    qapp: QApplication, mixed_folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan = Mock(wraps=run_range.scan_run_files)
    monkeypatch.setattr("asymmetry.gui.windows.run_range_dialog.scan_run_files", scan)
    dialog = RunRangeDialog(initial_dir=str(mixed_folder))
    _wait_for_prefill(dialog, qapp)

    assert (dialog.prefix(), dialog.first_run(), dialog.last_run()) == ("ARGUS", 76935, 76961)

    dialog._prefix_edit.setText("emu")
    dialog._prefix_edit.editingFinished.emit()
    assert (dialog.prefix(), dialog.first_run(), dialog.last_run()) == ("emu", 20882, 20890)
    assert run_range.resolve_run_range(
        dialog.folder(), dialog.first_run(), dialog.last_run(), prefix=dialog.prefix()
    ) == sorted(mixed_folder.glob("EMU*.nxs"))

    dialog._prefix_edit.clear()
    dialog._prefix_edit.editingFinished.emit()
    assert (dialog.prefix(), dialog.first_run(), dialog.last_run()) == ("ARGUS", 76935, 76961)
    scan.assert_called_once()
    assert scan.call_args.args == (mixed_folder,)
    dialog.close()


@pytest.mark.parametrize("entry_method", ["type", "paste", "browse"])
def test_changing_folder_replaces_prefix_and_bounds(
    qapp: QApplication, mixed_folder: Path, monkeypatch: pytest.MonkeyPatch, entry_method: str
) -> None:
    second = mixed_folder / "second"
    second.mkdir()
    for run in (400, 410):
        _touch(second, f"MUSR{run:08d}.nxs")

    dialog = RunRangeDialog(initial_dir=str(mixed_folder))
    dialog.show()
    _wait_for_prefill(dialog, qapp)
    assert dialog.prefix() == "ARGUS"

    if entry_method == "browse":
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(second))
        button = next(
            button for button in dialog.findChildren(QPushButton) if button.text() == "Browse…"
        )
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    else:
        folder_edit = dialog._folder_edit
        folder_edit.setFocus()
        folder_edit.selectAll()
        if entry_method == "type":
            QTest.keyClicks(folder_edit, str(second))
        else:
            clipboard = qapp.clipboard()
            original = clipboard.text()
            clipboard.setText(str(second))
            QTest.keyClick(folder_edit, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
            clipboard.setText(original)
        QTest.keyClick(folder_edit, Qt.Key.Key_Tab)

    _wait_for_prefill(dialog, qapp)
    assert (dialog.folder(), dialog.prefix(), dialog.first_run(), dialog.last_run()) == (
        str(second),
        "MUSR",
        400,
        410,
    )
    dialog.close()


def test_unchanged_folder_and_prefix_keep_manual_range(
    qapp: QApplication, mixed_folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan = Mock(wraps=run_range.scan_run_files)
    monkeypatch.setattr("asymmetry.gui.windows.run_range_dialog.scan_run_files", scan)
    dialog = RunRangeDialog(initial_dir=str(mixed_folder))
    _wait_for_prefill(dialog, qapp)
    dialog._first_spin.setValue(76940)
    dialog._last_spin.setValue(76950)

    dialog._folder_edit.setText(f"{mixed_folder}/")
    dialog._folder_edit.editingFinished.emit()
    dialog._prefix_edit.setText("aRgUs")
    dialog._prefix_edit.editingFinished.emit()

    assert (dialog.first_run(), dialog.last_run()) == (76940, 76950)
    scan.assert_called_once()
    assert scan.call_args.args == (mixed_folder,)
    dialog.close()


@pytest.mark.parametrize("retry_with", ["browse", "ok"])
def test_a_failed_folder_scan_can_be_retried(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retry_with: str
) -> None:
    folder = tmp_path / "runs"
    dialog = RunRangeDialog()
    dialog.show()
    qapp.processEvents()
    dialog._folder_edit.setFocus()
    QTest.keyClicks(dialog._folder_edit, str(folder))
    QTest.keyClick(dialog._folder_edit, Qt.Key.Key_Tab)
    wait_for(lambda: dialog._scan_warning_label.text() == "The chosen folder does not exist.", qapp)

    folder.mkdir()
    _touch(folder, "MUSR00000012.nxs")
    if retry_with == "browse":
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(folder))
        button = next(
            button for button in dialog.findChildren(QPushButton) if button.text() == "Browse…"
        )
    else:
        button = dialog._buttons.button(dialog._buttons.StandardButton.Ok)
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)

    wait_for(lambda: dialog.prefix() == "MUSR", qapp)
    assert (dialog.first_run(), dialog.last_run()) == (12, 12)
    assert dialog.isVisible()
    assert dialog._scan_warning_label.isHidden()
    dialog.close()


def test_unreadable_folder_cannot_be_accepted(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan = Mock(side_effect=PermissionError("denied"))
    monkeypatch.setattr("asymmetry.gui.windows.run_range_dialog.scan_run_files", scan)
    dialog = RunRangeDialog(initial_dir=str(tmp_path))
    dialog.show()
    wait_for(
        lambda: dialog._scan_warning_label.text() == "The chosen folder could not be scanned.", qapp
    )

    QTest.mouseClick(
        dialog._buttons.button(dialog._buttons.StandardButton.Ok), Qt.MouseButton.LeftButton
    )
    assert dialog.isVisible()
    assert dialog.result() == RunRangeDialog.DialogCode.Rejected
    _wait_for_prefill(dialog, qapp)
    assert scan.call_count == 2
    assert dialog._scan_warning_label.text() == "The chosen folder could not be scanned."
    dialog.close()


def test_new_folder_supersedes_cancellable_scan(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale, current = tmp_path / "old", tmp_path / "new"
    stale.mkdir()
    current.mkdir()
    _touch(stale, "EMU00000001.nxs")
    _touch(current, "MUSR00000012.nxs")
    parked, resume, cancelled = Event(), Event(), Event()

    def scan(folder, *, cancel_check):
        if folder == stale:
            parked.set()
            assert resume.wait(5)
            try:
                cancel_check()
            except TaskCancelledError:
                cancelled.set()
        return run_range.scan_run_files(folder)

    monkeypatch.setattr("asymmetry.gui.windows.run_range_dialog.scan_run_files", scan)
    dialog = RunRangeDialog(initial_dir=str(stale))
    try:
        wait_for(parked.is_set, qapp)
        heartbeat = Event()
        QTimer.singleShot(0, heartbeat.set)
        wait_for(heartbeat.is_set, qapp)
        assert not dialog._buttons.button(dialog._buttons.StandardButton.Ok).isEnabled()

        dialog._folder_edit.setText(str(current))
        dialog._folder_edit.editingFinished.emit()
        _wait_for_prefill(dialog, qapp)
        assert dialog.prefix() == "MUSR"

        resume.set()
        wait_for(lambda: dialog._tasks.active_count == 0, qapp)
        assert cancelled.is_set()
        assert (dialog.prefix(), dialog.first_run(), dialog.last_run()) == ("MUSR", 12, 12)
    finally:
        resume.set()
        dialog.close()


def test_cancel_dismisses_dialog_while_scan_is_blocked(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parked, resume, cancelled = Event(), Event(), Event()

    def scan(folder, *, cancel_check):
        parked.set()
        assert resume.wait(5)
        try:
            cancel_check()
        except TaskCancelledError:
            cancelled.set()
            raise
        return run_range.scan_run_files(folder)

    monkeypatch.setattr("asymmetry.gui.windows.run_range_dialog.scan_run_files", scan)
    dialog = RunRangeDialog(initial_dir=str(tmp_path))
    dialog.show()
    try:
        wait_for(parked.is_set, qapp)
        cancel = dialog._buttons.button(dialog._buttons.StandardButton.Cancel)
        QTest.mouseClick(cancel, Qt.MouseButton.LeftButton)
        assert not dialog.isVisible()
        assert dialog.result() == RunRangeDialog.DialogCode.Rejected
    finally:
        resume.set()
    wait_for(cancelled.is_set, qapp)


def test_nonmatching_prefix_clears_bounds_until_a_match(
    qapp: QApplication, mixed_folder: Path
) -> None:
    dialog = RunRangeDialog(initial_dir=str(mixed_folder))
    _wait_for_prefill(dialog, qapp)
    dialog._prefix_edit.setText("HIFI")
    dialog._prefix_edit.editingFinished.emit()

    assert (dialog.first_run(), dialog.last_run()) == (0, 0)
    assert not dialog._scan_warning_label.isHidden()
    assert dialog._scan_warning_label.text() == "No run files match the chosen prefix."

    dialog._prefix_edit.setText("EmU")
    dialog._prefix_edit.editingFinished.emit()
    assert (dialog.first_run(), dialog.last_run()) == (20882, 20890)
    assert dialog._scan_warning_label.isHidden()
    dialog.close()


@pytest.mark.parametrize(
    ("folder_name", "warning"),
    [
        ("", "Choose a folder containing the run files."),
        ("missing", "The chosen folder does not exist."),
        ("empty", "No run files were found in the chosen folder."),
    ],
)
def test_folder_without_runs_clears_prefill_until_recovery(
    qapp: QApplication, mixed_folder: Path, folder_name: str, warning: str
) -> None:
    (mixed_folder / "empty").mkdir()
    dialog = RunRangeDialog(initial_dir=str(mixed_folder))
    _wait_for_prefill(dialog, qapp)
    dialog._folder_edit.setText(str(mixed_folder / folder_name) if folder_name else "")
    dialog._folder_edit.editingFinished.emit()
    _wait_for_prefill(dialog, qapp)

    assert (dialog.prefix(), dialog.first_run(), dialog.last_run()) == (None, 0, 0)
    assert not dialog._scan_warning_label.isHidden()
    assert dialog._scan_warning_label.text() == warning

    dialog._folder_edit.setText(str(mixed_folder))
    dialog._folder_edit.editingFinished.emit()
    _wait_for_prefill(dialog, qapp)
    assert (dialog.prefix(), dialog.first_run(), dialog.last_run()) == ("ARGUS", 76935, 76961)
    assert dialog._scan_warning_label.isHidden()
    dialog.close()


@pytest.mark.parametrize("prefix", ["MUSR", ""])
def test_prefill_hides_truncation_notice_within_cap(
    qapp: QApplication, tmp_path: Path, prefix: str
) -> None:
    for run in range(5):
        _touch(tmp_path, f"{prefix}{run:08d}.nxs")

    dialog = RunRangeDialog(initial_dir=str(tmp_path))
    _wait_for_prefill(dialog, qapp)

    assert dialog._scan_warning_label.isHidden()
    assert dialog.prefix() == (prefix or None)
    assert dialog.first_run() == 0
    assert dialog.last_run() == 4
    dialog.close()


def test_prefill_shows_truncation_notice_when_folder_exceeds_cap(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_range, "DEFAULT_MAX_SCAN_ENTRIES", 50)

    for run in range(60):
        _touch(tmp_path, f"MUSR{run:08d}.nxs")

    dialog = RunRangeDialog(initial_dir=str(tmp_path))
    _wait_for_prefill(dialog, qapp)

    warning = dialog._scan_warning_label.text()
    assert not dialog._scan_warning_label.isHidden()
    assert "showing the first 50 run files found" in warning

    dialog._prefix_edit.setText("EMU")
    dialog._prefix_edit.editingFinished.emit()
    assert (dialog.first_run(), dialog.last_run()) == (0, 0)
    assert not dialog._scan_warning_label.isHidden()
    assert dialog._scan_warning_label.text() == warning

    dialog._prefix_edit.setText("MUSR")
    dialog._prefix_edit.editingFinished.emit()
    dialog._last_spin.setValue(100)
    dialog._folder_edit.editingFinished.emit()
    dialog._prefix_edit.editingFinished.emit()
    ok = dialog._buttons.button(dialog._buttons.StandardButton.Ok)
    QTimer.singleShot(0, dialog, ok.click)
    assert dialog.exec() == RunRangeDialog.DialogCode.Accepted
    assert dialog.last_run() == 100
