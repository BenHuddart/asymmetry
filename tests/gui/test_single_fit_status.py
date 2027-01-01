"""The permanent statistic belongs to the applicable Single fit."""

from __future__ import annotations

from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.project import save_project
from asymmetry.gui.mainwindow import MainWindow
from tests.gui.bunch_helpers import histogram_run_dataset
from tests.gui.test_saved_single_fits import _EXP, _fit, _fit_set, _hint, _tab
from tests.gui.test_saved_single_fits import mw as mw
from tests.gui.test_saved_single_fits import unprofiled_run as unprofiled_run

pytestmark = pytest.mark.gui


def test_single_fit_status_tracks_two_fitted_runs_and_an_unfitted_run(mw):
    first = mw._current_dataset.run_number
    second, unfitted = first + 1, first + 2
    browser = mw._data_browser
    for run in (second, unfitted):
        browser.add_dataset(
            histogram_run_dataset(np.full(24, 200.0), np.full(24, 150.0), run_number=run)
        )
    model = CompositeModel(["Constant"])
    browser.select_runs({first})
    _fit(mw, model, chi_squared=72.0)
    browser.select_runs({second})
    _fit(mw, model, chi_squared=126.0)

    for run, expected_status, expected_chip in (
        (first, "χ²/ν = 1.20", "χ²ᵣ 1.2"),
        (unfitted, "", ""),
        (second, "χ²/ν = 2.10", "χ²ᵣ 2.1"),
        (unfitted, "", ""),
        (first, "χ²/ν = 1.20", "χ²ᵣ 1.2"),
    ):
        browser.select_runs({run})
        assert f"Run {run}" in mw._status_sel_label.text()
        chip = _tab(mw)._chi2_chip
        assert ("" if chip.isHidden() else chip.text()) == expected_chip
        assert mw._status_chi2_label.text() == expected_status

    # An applicable entry can have no statistic in an older result payload.
    rep, _ = _fit_set(mw)
    del rep.fit.result["reduced_chi_squared"]
    browser.select_runs({second})
    browser.select_runs({first})
    assert not mw._saved_fit_catalogue().open_entry().stale_reason
    assert _tab(mw)._chi2_chip.isHidden()
    assert not mw._status_chi2_label.text()


def test_single_fit_status_follows_open_and_deleted_saved_fits(mw):
    _fit(mw, CompositeModel(["Constant"]), chi_squared=72.0)
    _fit(mw, CompositeModel(["Exponential"]), chi_squared=126.0)
    _, fit_set = _fit_set(mw)
    first, second = fit_set.fits
    assert mw._status_chi2_label.text() == "χ²/ν = 2.10"

    tab = _tab(mw)
    tab.saved_fit_open_requested.emit(first.fit_id)
    assert tab._chi2_chip.text() == "χ²ᵣ 1.2"
    assert mw._status_chi2_label.text() == "χ²/ν = 1.20"
    tab.saved_fit_delete_requested.emit(first.fit_id)
    assert tab._chi2_chip.text() == "χ²ᵣ 2.1"
    assert mw._status_chi2_label.text() == "χ²/ν = 2.10"
    tab.saved_fit_delete_requested.emit(second.fit_id)
    assert tab._chi2_chip.isHidden()
    assert not mw._status_chi2_label.text()


def test_new_fit_keeps_the_open_fits_verdict_marked_as_outdated(unprofiled_run):
    _, window, dataset = unprofiled_run
    window._data_browser.select_runs({dataset.run_number})
    _fit(window, CompositeModel(["Constant"]), chi_squared=72.0)
    tab = _tab(window)
    status = tab._footer.setup_status

    window._view_bunch_spin.setValue(4)
    tab._new_fit_btn.click()
    assert status.text() == "Historical" and not status.isHidden()
    assert tab._footer.card_status.isHidden()

    window._view_bunch_spin.setValue(1)
    tab._new_fit_btn.click()
    assert status.isHidden() and not tab._chi2_chip.isHidden()
    tab._set_composite_model(CompositeModel(["Exponential"]))
    assert tab.records_new_fit()
    assert status.text() == "Edited" and not status.isHidden()
    assert tab._chi2_chip.isHidden()


@pytest.mark.parametrize("factor", [1, 4], ids=["matching", "historical"])
def test_single_fit_status_tracks_bunch_rebind_and_project_reset(unprofiled_run, tmp_path, factor):
    _, window, dataset = unprofiled_run
    window._data_browser.select_runs({dataset.run_number})
    bunch = window._view_bunch_spin
    bunch.setValue(1)
    _fit(window, CompositeModel(["Constant"]), chi_squared=72.0)
    assert window._status_chi2_label.text() == "χ²/ν = 1.20"
    assert not _tab(window)._chi2_chip.isHidden()

    bunch.setValue(4)
    assert _hint(window).startswith("Historical fit:")
    assert _tab(window)._chi2_chip.isHidden()
    assert _tab(window)._footer.card_status.isHidden()
    status = _tab(window)._footer.setup_status
    assert (status.text(), status.toolTip()) == ("Historical", _hint(window))
    assert not status.isHidden()
    assert not window._status_chi2_label.text()

    bunch.setValue(1)
    assert not _hint(window)
    assert status.isHidden()
    assert not _tab(window)._chi2_chip.isHidden()
    assert window._status_chi2_label.text() == "χ²/ν = 1.20"

    bunch.setValue(factor)
    project = tmp_path / "fit.asymp"
    save_project(window.collect_project_state(), project)
    reopened = MainWindow()
    assert reopened._open_project_file(str(project))
    assert _tab(reopened)._chi2_chip.isHidden() == (factor == 4)
    assert reopened._status_chi2_label.text() == ("χ²/ν = 1.20" if factor == 1 else "")

    reopened._clear_dirty()
    reopened._on_new_project()
    assert _tab(reopened)._chi2_chip.isHidden()
    assert not reopened._status_chi2_label.text()


def test_single_fit_status_follows_representation(mw):
    mw._data_browser.select_runs({mw._current_dataset.run_number})
    _fit(mw, CompositeModel(["Constant"]), chi_squared=72.0)
    for view, expected in (
        ("integral_scan", ""),
        ("fb_asymmetry", "χ²/ν = 1.20"),
        ("frequency", ""),
        ("fb_asymmetry", "χ²/ν = 1.20"),
    ):
        mw._plot_workspace.set_active_view(view)
        assert mw._plot_workspace.active_view() == view
        assert mw._status_chi2_label.text() == expected


def test_single_fit_status_reports_unavailable_reduced_statistic(unprofiled_run):
    _, window, dataset = unprofiled_run
    window._data_browser.select_runs({dataset.run_number})
    _fit(window, CompositeModel(["Constant"]), chi_squared=1.5, dof=0)
    assert _tab(window)._chi2_chip.text() == "χ²ᵣ unavailable"
    assert window._status_chi2_label.text() == "χ²/ν = unavailable"


def test_late_fit_completion_leaves_the_current_runs_statistic(mw, qapp: QApplication):
    first = mw._current_dataset.run_number
    second = first + 1
    browser = mw._data_browser
    browser.add_dataset(
        histogram_run_dataset(np.full(24, 200.0), np.full(24, 150.0), run_number=second)
    )
    browser.select_runs({second})
    _fit(mw, CompositeModel(["Constant"]), chi_squared=72.0)
    tab = _tab(mw)
    engine = tab._fit_engine
    release = Event()

    def delayed_fit(*args, **kwargs):
        assert release.wait(10)
        result = engine.fit(*args, **kwargs)
        result.chi_squared = 180.0
        result.reduced_chi_squared = 3.0
        return result

    browser.select_runs({first})
    tab._fit_engine = SimpleNamespace(fit=delayed_fit)
    tab._fit_btn.click()
    assert tab._fit_worker is not None
    try:
        browser.select_runs({second})
        assert tab._chi2_chip.text() == "χ²ᵣ 1.2"
        assert mw._status_chi2_label.text() == "χ²/ν = 1.20"
    finally:
        release.set()
        assert tab.wait_for_fit()

    qapp.processEvents()
    assert not tab._chi2_chip.isHidden()
    assert mw._status_chi2_label.text() == "χ²/ν = 1.20"


def test_the_menu_buttons_hold_the_other_actions_and_take_the_keyboard(mw) -> None:
    _fit(mw, _EXP)
    for button, labels in (
        (_tab(mw)._fit_menu_btn, ["Rename…", "Compare…", "", "Delete…"]),
        (mw._fit_panel._global_tab._series_menu_btn, ["Duplicate", "Rename…", "", "Delete…"]),
    ):
        assert button.isEnabled()
        assert button.focusPolicy() & Qt.FocusPolicy.TabFocus
        assert [action.text() for action in button.menu().actions()] == labels
