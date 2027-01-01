"""The folded log: severity of its entries and the status-bar button that reports them."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from asymmetry.core.fourier.phase_fit import PhaseFitCancelled, PhaseFitRejectedError
from asymmetry.core.representation.base import RepresentationType
from asymmetry.core.representation.frequency import FrequencyFFT
from asymmetry.gui.crash_log import session_log
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.panels.log_panel import LogPanel
from asymmetry.gui.windows.grouping.dialog import GroupingDialog
from tests._qt_helpers import wait_for
from tests.gui.test_grouping_preview_pane import _histogram_dataset
from tests.gui.test_mainwindow_additional import (
    _compute_fourier_sync,
    _make_fourier_ready_dataset,
)

pytestmark = [pytest.mark.gui, pytest.mark.styled]


@pytest.fixture
def window(qapp: QApplication):
    win = MainWindow()
    win.resize(1440, 815)
    win.show()
    qapp.processEvents()
    yield win
    win._clear_dirty()
    win.close()


def _button(window: MainWindow) -> str:
    return window._dock_log.status_button.text()


@pytest.mark.parametrize(
    ("level", "label"), [(logging.WARNING, "[WARNING]"), (logging.ERROR, "[ERROR]")]
)
def test_severity_is_shown_beside_the_category_and_kept_in_the_session_log(
    qapp: QApplication, monkeypatch, level: int, label: str
) -> None:
    recorded = []
    monkeypatch.setattr(session_log, "log", lambda level, *_args: recorded.append(level))
    panel = LogPanel()
    panel.log("ordinary", tag="load")
    panel.log("a problem", tag="load", level=level)
    ordinary, problem = panel.to_plain_text().splitlines()
    assert label not in ordinary
    assert label in problem and "[LOAD]" in problem
    assert recorded == [logging.INFO, level]


def test_log_is_folded_at_start_up_and_by_reset_layout(window: MainWindow) -> None:
    assert window._dock_log.isHidden()
    assert _button(window) == "Show log"
    window._on_show_log()
    window._reset_layout()
    assert window._dock_log.isHidden()
    assert _button(window) == "Show log"


def test_button_counts_unread_entries_and_names_the_worst_severity(window: MainWindow) -> None:
    log = window._log_panel.log
    log("one")
    log("two")
    assert _button(window) == "Show log (2)"
    log("careful", level=logging.WARNING)
    assert _button(window) == "⚠ Show log (1 warning)"
    log("broken", level=logging.ERROR)
    log("broken again", level=logging.ERROR)
    log("three")
    assert _button(window) == "⚠ Show log (2 errors)"
    assert "6 unread messages" in window._dock_log.status_button.toolTip()
    assert "1 warning" in window._dock_log.status_button.toolTip()


@pytest.mark.parametrize("route", ["button", "menu", "dock"])
def test_showing_the_log_by_any_route_clears_the_alert(
    window: MainWindow, qapp: QApplication, route: str
) -> None:
    window._log_panel.log("broken", level=logging.ERROR)
    button = window._dock_log.status_button
    if route == "button":
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    elif route == "menu":
        window._on_show_log()
    else:
        window._dock_log.show()
    qapp.processEvents()
    assert window._dock_log.isVisible()
    assert _button(window) == "Hide log"

    window._log_panel.log("read as it arrives", level=logging.ERROR)
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert window._dock_log.isHidden()
    assert _button(window) == "Show log"


def test_start_up_keeps_only_problems_unread(qapp: QApplication, monkeypatch) -> None:
    from asymmetry.core import plugins

    failure = SimpleNamespace(name="broken.py", error="synthetic failure")
    report = SimpleNamespace(
        sources=[failure], failures=[failure], summary=lambda: "1 source, 1 failed"
    )
    monkeypatch.setattr(plugins, "last_load_report", lambda: report)
    win = MainWindow()
    assert "1 source, 1 failed" in win._log_panel.to_plain_text()
    assert _button(win) == "⚠ Show log (1 error)"
    assert "1 unread message:" in win._dock_log.status_button.toolTip()
    win.close()


@pytest.mark.parametrize("operation", ["save", "open", "load"])
def test_failed_file_operations_raise_the_alert(
    window: MainWindow, monkeypatch, tmp_path, operation: str
) -> None:
    monkeypatch.setattr(QMessageBox, "critical", lambda *_args: None)
    broken = tmp_path / "broken.asymp"
    broken.write_text("{broken")
    if operation == "save":

        def refuse(*_args, **_kwargs):
            raise ValueError("synthetic failure")

        monkeypatch.setattr(window, "collect_project_state", refuse)
        window._write_project(str(tmp_path / "project.asymp"))
    elif operation == "open":
        window._open_project_file(str(broken))
    else:
        window._load_files([str(tmp_path / "missing.nxs")])
    assert "⚠ Show log (1 error)" == _button(window)


def test_log_opens_with_room_for_six_lines(window: MainWindow, qapp: QApplication) -> None:
    QTest.mouseClick(window._dock_log.status_button, Qt.MouseButton.LeftButton)
    for _ in range(6):
        qapp.processEvents()
    text = window._log_panel._text
    assert text.viewport().height() >= (
        6 * text.fontMetrics().lineSpacing() + 2 * text.document().documentMargin()
    )


@pytest.mark.parametrize(
    ("outcome", "alert"),
    [("failed", "⚠ Show log (1 error)"), ("refused", "⚠ Show log (1 error)"), ("cancelled", None)],
)
def test_recompute_outcome_reported_after_leaving_the_view(
    window: MainWindow, qapp: QApplication, monkeypatch, outcome: str, alert: str | None
) -> None:
    """A cancelled calculation is no problem; a failed or refused one is an error."""
    dataset = _make_fourier_ready_dataset(1, with_grouping=True)
    window._data_browser.add_dataset(dataset)
    window._on_dataset_selected(1)
    _compute_fourier_sync(window)
    rep_type = RepresentationType.FREQ_FFT
    rep = window._project_model.representation(1, rep_type)
    rep.invalidate()
    window._frequency_cache(rep_type).pop(1)
    window._dock_log.discard_unread_information()
    error = {
        "failed": RuntimeError("synthetic failure"),
        "refused": PhaseFitRejectedError(SimpleNamespace(message="synthetic refusal")),
        "cancelled": PhaseFitCancelled(),
    }[outcome]
    monkeypatch.setattr(type(rep), "compute", Mock(side_effect=error))

    window._ensure_frequency_spectra_for_runs_async(
        [1], rep_type, lambda: None, presentation=window._frequency_presentation_context()
    )
    monkeypatch.setattr(window, "_frequency_presentation_context", lambda: ("another view",))
    wait_for(lambda: not window._frequency_recompute_active, qapp)

    assert _button(window) == (alert or "Show log (1)")


def test_fft_that_skips_a_selected_run_is_a_warning(window: MainWindow, monkeypatch) -> None:
    runs = [_make_fourier_ready_dataset(n, with_grouping=n == 1) for n in (1, 2)]
    for dataset in runs:
        window._data_browser.add_dataset(dataset)
    window._on_dataset_selected(1)
    monkeypatch.setattr(window._data_browser, "get_selected_datasets", lambda: runs)
    _compute_fourier_sync(window)
    assert "[WARNING]  Computed 1 spectrum (1 skipped)." in window._log_panel.to_plain_text()


def test_explicit_fft_failure_raises_an_error(window: MainWindow, monkeypatch) -> None:
    window._data_browser.add_dataset(_make_fourier_ready_dataset(1, with_grouping=True))
    window._on_dataset_selected(1)
    monkeypatch.setattr(FrequencyFFT, "compute", Mock(side_effect=RuntimeError("synthetic")))
    _compute_fourier_sync(window)
    assert "synthetic" in window._log_panel.to_plain_text()
    assert _button(window) == "⚠ Show log (1 error)"


def test_grouping_without_a_requested_correction_is_a_warning(
    window: MainWindow, qapp: QApplication, monkeypatch
) -> None:
    """A tail with too few counts leaves the run reduced but without its background."""
    dataset = _histogram_dataset(
        forward=np.full(200, 100.0), backward=np.r_[np.full(99, 80.0), np.zeros(101)]
    )
    dataset.run.grouping.update(background_correction=True, background_mode="tail_fit", alpha=1.17)
    window._data_browser.add_dataset(dataset)
    window._on_dataset_selected(dataset.run_number)

    def accept(dialog):
        wait_for(dialog._apply_btn.isEnabled, qapp)
        dialog._apply_btn.click()
        return dialog.result()

    monkeypatch.setattr(GroupingDialog, "exec", accept)
    window._open_shared_grouping_dialog(selected_run_number=dataset.run_number)
    assert "background=on (applied=0, missing=1)" in window._log_panel.to_plain_text()
    assert _button(window) == "⚠ Show log (1 warning)"
