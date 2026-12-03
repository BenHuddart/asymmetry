"""The Batch tab's fit window belongs to its series, not to the plot (D8).

``SingleFitTab``'s spinbox <-> plot round-trip is covered by
``tests/test_fit_panel_phase5_range.py`` and is unchanged: the Single tab edits
the project-wide range the plot owns. ``GlobalFitTab`` shares the same
``FloatLimitField`` widgets but no longer shares that range — its window is the
open series' ``recipe["fit_range"]``, so a
commit there reports ``batch_fit_range_changed`` and moves only the plot's range
*guides*, and a plot-side range change never writes back into the tab.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QFileDialog

import asymmetry.gui.mainwindow as mw_module
from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.project import save_project
from asymmetry.core.representation import RepresentationType
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.panels.fit_panel import GlobalFitTab
from asymmetry.gui.widgets.axis_limits import FloatLimitField
from tests.gui.test_saved_single_fits import _hint, _load_unprofiled_run


@pytest.fixture
def tab(qapp: QApplication) -> GlobalFitTab:
    return GlobalFitTab()


@pytest.fixture
def win(qapp: QApplication) -> MainWindow:
    settings = QSettings()
    settings.setValue(mw_module._UI_SCALE_SETTINGS_KEY, 1.0)
    w = MainWindow()
    w.show()
    qapp.processEvents()
    return w


# ── Unit tests on GlobalFitTab ────────────────────────────────────────────────


def test_global_fit_range_spinboxes_exist(tab: GlobalFitTab) -> None:
    assert isinstance(tab._fit_range_min_spin, FloatLimitField)
    assert isinstance(tab._fit_range_max_spin, FloatLimitField)


def test_global_set_fit_range_display_updates_spinboxes(tab: GlobalFitTab) -> None:
    tab.set_fit_range_display(0.15, 7.50)
    assert abs(tab._fit_range_min_spin.value() - 0.15) < 1e-6
    assert abs(tab._fit_range_max_spin.value() - 7.50) < 1e-6


def test_global_set_fit_range_display_does_not_emit_signal(tab: GlobalFitTab) -> None:
    emitted: list[tuple[float, float]] = []
    tab.batch_fit_range_changed.connect(lambda a, b: emitted.append((a, b)))
    tab.set_fit_range_display(0.20, 8.00)
    assert emitted == [], "set_fit_range_display must not report a user edit"


def test_global_set_fit_range_display_none_disables_spinboxes(tab: GlobalFitTab) -> None:
    tab.set_fit_range_display(None, None)
    assert not tab._fit_range_min_spin.isEnabled()
    assert not tab._fit_range_max_spin.isEnabled()


def test_global_spinbox_commit_reports_the_batch_window(
    tab: GlobalFitTab, qapp: QApplication
) -> None:
    emitted: list[tuple[float, float]] = []
    tab.batch_fit_range_changed.connect(lambda a, b: emitted.append((a, b)))
    tab.set_fit_range_display(0.10, 5.00)
    # A programmatic setValue commits on its own (commit_on_set_value).
    tab._fit_range_min_spin.setValue(0.25)
    qapp.processEvents()
    assert len(emitted) == 1
    assert abs(emitted[0][0] - 0.25) < 1e-6
    assert abs(emitted[0][1] - 5.00) < 1e-6


def test_global_spinbox_commit_reports_both_bounds(tab: GlobalFitTab, qapp: QApplication) -> None:
    emitted: list[tuple[float, float]] = []
    tab.batch_fit_range_changed.connect(lambda a, b: emitted.append((a, b)))
    tab.set_fit_range_display(0.10, 5.00)
    tab._fit_range_max_spin.setValue(6.00)
    qapp.processEvents()
    assert len(emitted) == 1
    assert abs(emitted[0][0] - 0.10) < 1e-6
    assert abs(emitted[0][1] - 6.00) < 1e-6


def test_global_spinbox_commit_never_moves_the_project_range(
    tab: GlobalFitTab, qapp: QApplication
) -> None:
    """D8: the runs surface does not speak the plot-owned range's signal at all."""
    emitted: list[tuple[float, float]] = []
    tab.fit_range_edit_committed.connect(lambda a, b: emitted.append((a, b)))
    tab.set_fit_range_display(0.10, 5.00)
    tab._fit_range_min_spin.setValue(0.25)
    qapp.processEvents()
    assert emitted == []


# ── Integration tests via MainWindow (Batch tab) ──────────────────────────────


def _global_tab(win: MainWindow) -> GlobalFitTab:
    """Return the GlobalFitTab ("Batch" tab) from the FitPanel wrapper."""
    return win._fit_panel._global_tab


def test_plot_fit_range_change_leaves_the_batch_window_alone(
    win: MainWindow, qapp: QApplication
) -> None:
    gt = _global_tab(win)
    gt.set_fit_range_display(0.20, 8.00)
    win._plot_panel.set_fit_range(0.30, 6.50)
    qapp.processEvents()
    assert abs(gt._fit_range_min_spin.value() - 0.20) < 1e-3
    assert abs(gt._fit_range_max_spin.value() - 8.00) < 1e-3


def test_batch_spinbox_commit_leaves_the_plot_fit_range_alone(
    win: MainWindow, qapp: QApplication
) -> None:
    win._plot_panel.set_fit_range(0.10, 5.00)
    qapp.processEvents()
    gt = _global_tab(win)
    gt._fit_range_min_spin.setValue(0.40)
    gt._fit_range_max_spin.setValue(6.25)
    qapp.processEvents()
    lo, hi = win._plot_panel.get_fit_range()
    assert lo is not None and abs(lo - 0.10) < 1e-3
    assert hi is not None and abs(hi - 5.00) < 1e-3


def test_range_guides_follow_the_visible_tab(win: MainWindow, qapp: QApplication) -> None:
    """The guides show whichever window is being edited, and hand back on exit."""
    win._plot_panel.set_fit_range(0.10, 5.00)
    gt = _global_tab(win)
    win._fit_panel._tabs.setCurrentWidget(gt)
    gt._fit_range_min_spin.setValue(0.40)
    gt._fit_range_max_spin.setValue(6.25)
    qapp.processEvents()
    assert win._plot_panel._fit_guide_window() == pytest.approx((0.40, 6.25))

    win._fit_panel._tabs.setCurrentWidget(win._fit_panel._single_tab)
    qapp.processEvents()
    assert win._plot_panel._fit_guide_window() == pytest.approx((0.10, 5.00))


def test_project_open_binds_single_to_the_saved_plot_range(qapp, tmp_path, monkeypatch):
    _, window, dataset = _load_unprofiled_run(tmp_path)
    run = dataset.run_number
    window._data_browser.select_runs({run})
    window._on_fit()
    tab = window._fit_panel._single_tab
    tab._set_composite_model(CompositeModel(["Constant"]))
    tab._fit_btn.click()
    assert tab.wait_for_fit()
    kind = RepresentationType.TIME_FB_ASYMMETRY
    full = window._project_model.representation(run, kind).fit
    full_range = window._plot_panel.get_fit_range()
    full_text = tab.current_fit_range_text()

    # The requested upper bound is between acquired bin centres.
    end = dataset.n_points // 2
    short_max = round(float(np.mean(dataset.time[end - 1 : end + 1])), 3)
    tab._fit_range_max_spin.setValue(short_max)
    tab._fit_btn.click()
    assert tab.wait_for_fit()
    short = window._project_model.representation(run, kind).fit
    short_range = (full_range[0], short_max)
    short_text = tab.current_fit_range_text()
    assert full.result["input_attribution"]["n"] == dataset.n_points
    assert short.result["input_attribution"]["n"] == end
    assert short.result["input_attribution"]["max"] == pytest.approx(dataset.time[end - 1])
    assert short.result["ndof"] == end - 1
    assert short.fit_range == pytest.approx({"min": short_range[0], "max": short_range[1]})
    assert short.fit_id != full.fit_id
    project = tmp_path / "two-fits.asymp"
    save_project(window.collect_project_state(), project)

    reopened = MainWindow()
    reopened.show()
    assert reopened._open_project_file(str(project))
    qapp.processEvents()
    tab = reopened._fit_panel._single_tab
    rep = reopened._project_model.representation(run, kind)
    fit_set = rep.fit_set(None)
    assert fit_set.open_id == short.fit_id
    assert reopened._saved_fit_catalogue().open_id == short.fit_id
    assert reopened._plot_panel.get_fit_range() == pytest.approx(short_range)
    assert (tab._fit_range_min_spin.value(), tab._fit_range_max_spin.value()) == pytest.approx(
        short_range
    )
    assert not _hint(reopened)
    reopened._fit_panel.set_batch_fit_range(0.12, 0.18)
    crop = reopened._fit_panel.single_dataset()
    assert crop.metadata["fit_range"] == pytest.approx(short_range)
    np.testing.assert_array_equal(crop.time, dataset.time[:end])

    tab._fit_btn.click()
    assert tab.wait_for_fit()
    repeated = fit_set.open_fit()
    assert repeated.fit_id == short.fit_id
    assert len(fit_set.fits) == 2
    assert repeated.fit_range == short.fit_range
    assert repeated.result["input_attribution"] == short.result["input_attribution"]
    assert repeated.result["ndof"] == short.result["ndof"]
    assert repeated.result["fit_range"] == short_text
    curves = reopened._plot_panel._shown_fit_curves_for_dataset(
        reopened._data_browser.get_dataset(run)
    )
    ((_, (curve_time, _, *_)),) = curves
    assert curve_time[[0, -1]] == pytest.approx(short_range)

    # The edit is a draft until Fit is pressed, including across project open.
    tab._fit_range_max_spin.setValue(full_range[1])
    assert _hint(reopened).startswith("Edited:")
    assert reopened._fit_panel.batch_fit_range() == pytest.approx((0.12, 0.18))
    edited_project = tmp_path / "edited.asymp"
    save_project(reopened.collect_project_state(), edited_project)
    edited = MainWindow()
    assert edited._open_project_file(str(edited_project))
    qapp.processEvents()
    tab = edited._fit_panel._single_tab
    fit_set = edited._project_model.representation(run, kind).fit_set(None)
    assert fit_set.open_id == short.fit_id
    assert tab._fit_range_max_spin.value() == pytest.approx(full_range[1])
    assert edited._plot_panel.get_fit_range() == pytest.approx(full_range)
    assert _hint(edited).startswith("Edited:")
    tab._fit_btn.click()
    assert tab.wait_for_fit()
    expanded = fit_set.open_fit()
    assert expanded.fit_id == full.fit_id
    assert expanded.result["input_attribution"] == full.result["input_attribution"]
    assert expanded.result["ndof"] == dataset.n_points - 1
    assert expanded.fit_range == full.fit_range
    assert expanded.result["fit_range"] == full_text
    curves = edited._plot_panel._shown_fit_curves_for_dataset(edited._data_browser.get_dataset(run))
    ((_, (curve_time, _, *_)),) = curves
    assert curve_time[[0, -1]] == pytest.approx(full_range)
    assert curve_time[-1] > short_max

    report = tmp_path / "report.txt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(report), ""))
    edited._on_export_fit_report()
    ranges = [
        line.split(maxsplit=1)[1]
        for line in report.read_text().splitlines()
        if line.startswith("Range:")
    ]
    assert ranges == [full_text, short_text]

    tab._compare_fits_btn.click()
    compare = edited._saved_fit_compare_window
    compare.panel.set_a(short.fit_id)
    compare.panel.continue_requested.emit(compare.panel.a_key())
    assert fit_set.open_id == short.fit_id
    assert edited._plot_panel.get_fit_range() == pytest.approx(short_range)
    assert tab._fit_range_max_spin.value() == pytest.approx(short_max)
    assert not _hint(edited)


@pytest.mark.parametrize(
    ("frequency_view", "time_view", "spectrum_type"),
    [
        ("frequency", "fb_asymmetry", RepresentationType.FREQ_FFT),
        ("maxent", "fb_asymmetry", RepresentationType.FREQ_MAXENT),
        ("frequency", "groups", RepresentationType.FREQ_FFT),
    ],
)
def test_returning_to_time_restores_the_open_single_fit_range(
    win: MainWindow, frequency_view: str, time_view: str, spectrum_type: RepresentationType
) -> None:
    run_number = 500
    bin_width = 0.016
    time = np.arange(640) * bin_width
    asymmetry = 0.2 * np.exp(-time / 2.0)
    run = Run(
        run_number=run_number,
        histograms=[
            Histogram(1e4 * (1 + asymmetry), bin_width, 0),
            Histogram(1e4 * (1 - asymmetry), bin_width, 0),
        ],
        grouping={
            "groups": {1: [1], 2: [2]},
            "forward_group": 1,
            "backward_group": 2,
            "alpha": 1.0,
            "first_good_bin": 0,
            "last_good_bin": time.size - 1,
        },
    )
    win._data_browser.add_dataset(
        MuonDataset(time, asymmetry, np.full_like(time, 0.01), {"run_number": run_number}, run)
    )
    win._data_browser.select_runs([run_number])
    win._plot_panel.set_fit_range(0.168, 8.0)
    tab = win._fit_panel._single_tab
    tab._set_composite_model(CompositeModel(["Exponential"]))
    tab._run_fit()
    assert tab.wait_for_fit()
    rep = win._project_model.representation(run_number, RepresentationType.TIME_FB_ASYMMETRY)
    fit_set = rep.fit_set(None)
    (saved_fit,) = fit_set.fits
    assert fit_set.open_id == saved_fit.fit_id
    assert saved_fit.fit_range == {"min": 0.168, "max": 8.0}
    assert not tab._saved_fit_hint.text().startswith("Edited")
    win._fit_panel.set_batch_fit_range(0.4, 6.25)

    # A cached spectrum exercises the real view render without a transform worker.
    frequency = np.linspace(0.0, 31.25, 64)
    win._frequency_cache(spectrum_type)[run_number] = [
        MuonDataset(
            frequency,
            np.ones_like(frequency),
            np.full_like(frequency, 0.01),
            {
                "run_number": run_number,
                "plot_domain": "frequency",
                "fourier_display": "(Power)^1/2",
            },
        )
    ]
    win._domain_buttons_by_token[frequency_view].click()
    assert win._plot_workspace.active_view() == frequency_view
    assert win._fit_panel.single_fit_window() == {"min": 0.0, "max": 31.25}
    if time_view == "groups":
        win._frequency_plot_panel.set_fit_range(0.25, 29.5)

    win._domain_buttons_by_token[time_view].click()
    assert win._plot_workspace.active_view() == time_view
    assert win._fit_panel.single_fit_window() == saved_fit.fit_range
    assert not tab._saved_fit_hint.text().startswith("Edited")
    assert fit_set.open_id == saved_fit.fit_id
    assert tuple(fit_set.fits) == (saved_fit,)
    assert win._fit_panel.batch_fit_range() == pytest.approx((0.4, 6.25))
    if time_view == "groups":
        grouped = win._multi_group_fit_window
        assert win._fit_stack.currentWidget() is grouped
        for grouped_tab in grouped._grouped_tabs():
            assert grouped_tab.fit_range_bounds() == pytest.approx((0.168, 8.0))
