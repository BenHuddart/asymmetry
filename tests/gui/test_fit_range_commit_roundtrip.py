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

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QCheckBox, QFileDialog

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.parameters import AffineTie
from asymmetry.core.project import save_project
from asymmetry.core.representation import RepresentationType
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.panels.fit.single_tab import ADD_TO_SERIES_ACTION
from asymmetry.gui.panels.fit.tab_base import FitParameterTable
from asymmetry.gui.panels.fit_panel import GlobalFitTab
from asymmetry.gui.widgets.axis_limits import FloatLimitField
from tests.gui.test_saved_single_fits import _hint, _load_unprofiled_run


@pytest.fixture
def tab(qapp: QApplication) -> GlobalFitTab:
    return GlobalFitTab()


@pytest.fixture
def win(qapp: QApplication) -> MainWindow:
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


@pytest.mark.time_limit(60)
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

    tab._compare_fits_action.trigger()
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


def _make_time_run(run_number: int, *, rate: float = 0.4, offset: float = 2.0) -> MuonDataset:
    bin_width = 0.016
    time = np.arange(500) * bin_width
    asymmetry_frac = 0.22 * np.exp(-rate * time) + offset / 100.0
    run = Run(
        run_number=run_number,
        histograms=[
            Histogram(1e4 * (1.0 + asymmetry_frac), bin_width, 0),
            Histogram(1e4 * (1.0 - asymmetry_frac), bin_width, 0),
        ],
        metadata={"field": 100.0},
        grouping={
            "groups": {1: [1], 2: [2]},
            "forward_group": 1,
            "backward_group": 2,
            "alpha": 1.0,
            "first_good_bin": 0,
            "last_good_bin": time.size - 1,
        },
    )
    return MuonDataset(
        time,
        asymmetry_frac * 100.0,
        np.full_like(time, 0.2),
        {"run_number": run_number, "field": 100.0},
        run,
    )


def _param_row_index(table: FitParameterTable, param_name: str) -> int:
    for row in range(table.rowCount()):
        item = table.item(row, FitParameterTable.COL_NAME)
        if item is not None and item.data(Qt.ItemDataRole.UserRole) == param_name:
            return row
    raise AssertionError(f"Parameter {param_name!r} not found in table")


def _edit_param_row(
    table: FitParameterTable,
    param_name: str,
    *,
    value: float | None = None,
    min_text: str | None = None,
    max_text: str | None = None,
    fixed: bool | None = None,
) -> None:
    row = _param_row_index(table, param_name)
    if value is not None:
        table.item(row, FitParameterTable.COL_VALUE).setText(f"{value:.6f}")
    if min_text is not None:
        table.item(row, FitParameterTable.COL_MIN).setText(min_text)
    if max_text is not None:
        table.item(row, FitParameterTable.COL_MAX).setText(max_text)
    if fixed is not None:
        checkbox = table.cellWidget(row, FitParameterTable.COL_FIX).findChild(QCheckBox)
        assert checkbox is not None
        checkbox.setChecked(fixed)


def _read_param_row(table: FitParameterTable, param_name: str) -> tuple[float, str, str, bool]:
    row = _param_row_index(table, param_name)
    value = float(table.item(row, FitParameterTable.COL_VALUE).text())
    min_text = table.item(row, FitParameterTable.COL_MIN).text()
    max_text = table.item(row, FitParameterTable.COL_MAX).text()
    checkbox = table.cellWidget(row, FitParameterTable.COL_FIX).findChild(QCheckBox)
    assert checkbox is not None
    return value, min_text, max_text, checkbox.isChecked()


def test_range_change_on_carried_single_form_keeps_model_and_parameter_edits(
    win: MainWindow, qapp: QApplication
) -> None:
    """Changing the fit range on an unfit run keeps edits instead of reverting to carried form."""
    run_source = _make_time_run(3372, rate=0.5, offset=2.0)
    run_target = _make_time_run(3373, rate=0.35, offset=3.0)
    win._data_browser.add_dataset(run_source)
    win._data_browser.add_dataset(run_target)
    win._data_browser.select_runs({3372})
    win._on_fit()
    tab = win._fit_panel._single_tab

    two_osc = CompositeModel(
        ["Oscillatory", "Exponential", "Oscillatory", "Exponential", "Constant"],
        operators=["*", "+", "*", "+"],
    )
    tab._set_composite_model(two_osc)
    tab._fit_btn.click()
    assert tab.wait_for_fit()

    # Switching to the unfit run carries the two-oscillator model.
    win._data_browser.select_runs({3373})
    qapp.processEvents()
    assert tab._composite_model.component_names == two_osc.component_names

    # Open the expanded parameter table so edits and survival are checked while popped out.
    tab._show_param_table_dialog()
    qapp.processEvents()
    assert tab._param_table_dialog.isVisible()

    # Replace the carried model and edit seeds, bounds, and fixed flags.
    edited_model = CompositeModel(["Exponential", "Constant"], operators=["+"])
    tab._set_composite_model(edited_model)
    _edit_param_row(tab._param_table, "A_1", value=19.25, min_text="0.5", max_text="45")
    _edit_param_row(tab._param_table, "Lambda", value=0.42, min_text="0.01", max_text="5")
    _edit_param_row(tab._param_table, "A_bg", value=3.0, min_text="-10", max_text="10", fixed=True)
    qapp.processEvents()

    # 1. Commit a new range via the Fit panel's spinboxes.
    tab._fit_range_min_spin.setValue(0.20)
    tab._fit_range_max_spin.setValue(5.00)
    qapp.processEvents()

    assert tab._composite_model.component_names == ["Exponential", "Constant"]
    assert _read_param_row(tab._param_table, "A_1") == (pytest.approx(19.25), "0.5", "45", False)
    assert _read_param_row(tab._param_table, "Lambda") == (
        pytest.approx(0.42),
        "0.01",
        "5",
        False,
    )
    assert _read_param_row(tab._param_table, "A_bg") == (
        pytest.approx(3.0),
        "-10",
        "10",
        True,
    )
    assert tab._current_dataset is not None
    assert tab._current_dataset.metadata["fit_range"] == pytest.approx((0.20, 5.00))

    # 2. Change the range via a plot-guide drag (PlotPanel.set_fit_range).
    win._plot_panel.set_fit_range(0.32, 4.16)
    qapp.processEvents()

    assert tab._composite_model.component_names == ["Exponential", "Constant"]
    assert _read_param_row(tab._param_table, "A_1") == (pytest.approx(19.25), "0.5", "45", False)
    assert _read_param_row(tab._param_table, "Lambda") == (
        pytest.approx(0.42),
        "0.01",
        "5",
        False,
    )
    assert _read_param_row(tab._param_table, "A_bg") == (
        pytest.approx(3.0),
        "-10",
        "10",
        True,
    )
    assert tab._current_dataset.metadata["fit_range"] == pytest.approx((0.32, 4.16))

    # 3. Clicking Fit uses the edited model, fixed parameter, and new interval.
    tab._fit_btn.click()
    assert tab.wait_for_fit()
    rep = win._project_model.representation(3373, RepresentationType.TIME_FB_ASYMMETRY)
    saved = rep.fit
    assert saved is not None
    assert CompositeModel.from_dict(saved.model).component_names == ["Exponential", "Constant"]
    assert saved.fit_range == pytest.approx({"min": 0.32, "max": 4.16})
    assert saved.result["input_attribution"]["min"] >= 0.32 - 1e-12
    assert saved.result["input_attribution"]["max"] <= 4.16 + 1e-12
    assert saved.result["parameters"]["A_bg"] == pytest.approx(3.0)

    tab._param_table_dialog.close()


def test_range_change_on_recorded_single_fit_keeps_model_and_parameter_edits(
    win: MainWindow, qapp: QApplication
) -> None:
    """Changing the fit range on a run with a recorded fit keeps unsaved edits."""
    dataset = _make_time_run(3374, rate=0.4, offset=2.5)
    win._data_browser.add_dataset(dataset)
    win._data_browser.select_runs({3374})
    win._on_fit()
    tab = win._fit_panel._single_tab

    # Record an initial Single fit.
    tab._set_composite_model(CompositeModel(["Exponential", "Constant"], operators=["+"]))
    tab._fit_btn.click()
    assert tab.wait_for_fit()
    rep = win._project_model.representation(3374, RepresentationType.TIME_FB_ASYMMETRY)
    initial_fit_id = rep.fit_set(None).open_id

    # Edit the model, seeds, bounds, and Fix checkbox before changing the range.
    tab._set_composite_model(CompositeModel(["Gaussian", "Constant"], operators=["+"]))
    _edit_param_row(tab._param_table, "A_1", value=18.5, min_text="1", max_text="40")
    _edit_param_row(tab._param_table, "sigma", value=0.65, min_text="0.05", max_text="4")
    _edit_param_row(tab._param_table, "A_bg", value=2.5, min_text="-5", max_text="10", fixed=True)
    qapp.processEvents()

    # Commit via spinbox, then via plot guide.
    tab._fit_range_min_spin.setValue(0.16)
    tab._fit_range_max_spin.setValue(6.00)
    qapp.processEvents()
    assert tab._composite_model.component_names == ["Gaussian", "Constant"]
    assert _read_param_row(tab._param_table, "A_1") == (pytest.approx(18.5), "1", "40", False)
    assert _read_param_row(tab._param_table, "sigma") == (
        pytest.approx(0.65),
        "0.05",
        "4",
        False,
    )
    assert _read_param_row(tab._param_table, "A_bg") == (
        pytest.approx(2.5),
        "-5",
        "10",
        True,
    )
    assert _hint(win).startswith("Edited:")

    win._plot_panel.set_fit_range(0.24, 5.12)
    qapp.processEvents()
    assert tab._composite_model.component_names == ["Gaussian", "Constant"]
    assert _read_param_row(tab._param_table, "A_1") == (pytest.approx(18.5), "1", "40", False)
    assert _read_param_row(tab._param_table, "sigma") == (
        pytest.approx(0.65),
        "0.05",
        "4",
        False,
    )
    assert _read_param_row(tab._param_table, "A_bg") == (
        pytest.approx(2.5),
        "-5",
        "10",
        True,
    )
    assert tab._current_dataset.metadata["fit_range"] == pytest.approx((0.24, 5.12))
    assert _hint(win).startswith("Edited:")

    # Clicking Fit records the edited model on the new interval beside the original fit.
    tab._fit_btn.click()
    assert tab.wait_for_fit()
    fit_set = rep.fit_set(None)
    assert len(fit_set.fits) == 2
    assert fit_set.open_id != initial_fit_id
    new_fit = fit_set.open_fit()
    assert CompositeModel.from_dict(new_fit.model).component_names == ["Gaussian", "Constant"]
    assert new_fit.fit_range == pytest.approx({"min": 0.24, "max": 5.12})
    assert new_fit.result["parameters"]["A_bg"] == pytest.approx(2.5)


def test_frequency_range_change_keeps_edited_single_model_and_parameters(
    win: MainWindow, qapp: QApplication
) -> None:
    """Changing the frequency-domain fit range keeps the edited model and parameters."""
    run_number = 3375
    dataset = _make_time_run(run_number)
    win._data_browser.add_dataset(dataset)
    win._data_browser.select_runs({run_number})
    win._on_fit()

    freq = np.linspace(0.0, 20.0, 201)
    peak = 8.0 * np.exp(-0.5 * ((freq - 10.0) / 0.8) ** 2) + 0.5
    win._frequency_cache(RepresentationType.FREQ_FFT)[run_number] = [
        MuonDataset(
            freq,
            peak,
            np.full_like(freq, 0.1),
            {
                "run_number": run_number,
                "plot_domain": "frequency",
                "fourier_display": "(Power)^1/2",
            },
        )
    ]
    win._domain_buttons_by_token["frequency"].click()
    qapp.processEvents()
    tab = win._fit_panel._single_tab
    assert tab.domain() == "frequency"

    # Record an initial Lorentzian peak fit.
    tab._set_composite_model(CompositeModel(["LorentzianPeak", "Constant"], operators=["+"]))
    tab._fit_btn.click()
    assert tab.wait_for_fit()

    # Edit to a Gaussian peak and adjust seeds, bounds, and fixed flags.
    tab._set_composite_model(CompositeModel(["GaussianPeak", "Constant"], operators=["+"]))
    _edit_param_row(tab._param_table, "height", value=7.5, min_text="0.1", max_text="30")
    _edit_param_row(tab._param_table, "nu0", value=10.1, min_text="5", max_text="15")
    _edit_param_row(tab._param_table, "fwhm", value=1.8, min_text="0.05", max_text="5")
    _edit_param_row(tab._param_table, "A_bg", value=0.5, min_text="-2", max_text="5", fixed=True)
    qapp.processEvents()

    # Change frequency range via spinbox, then via frequency plot panel.
    tab._fit_range_min_spin.setValue(4.0)
    tab._fit_range_max_spin.setValue(16.0)
    qapp.processEvents()
    assert tab._composite_model.component_names == ["GaussianPeak", "Constant"]
    assert _read_param_row(tab._param_table, "nu0") == (pytest.approx(10.1), "5", "15", False)
    assert _read_param_row(tab._param_table, "A_bg") == (pytest.approx(0.5), "-2", "5", True)

    win._frequency_plot_panel.set_fit_range(6.0, 14.0)
    qapp.processEvents()
    assert tab._composite_model.component_names == ["GaussianPeak", "Constant"]
    assert _read_param_row(tab._param_table, "height") == (pytest.approx(7.5), "0.1", "30", False)
    assert _read_param_row(tab._param_table, "nu0") == (pytest.approx(10.1), "5", "15", False)
    assert _read_param_row(tab._param_table, "fwhm") == (
        pytest.approx(1.8),
        "0.05",
        "5",
        False,
    )
    assert _read_param_row(tab._param_table, "A_bg") == (pytest.approx(0.5), "-2", "5", True)
    assert tab._current_dataset is not None
    assert tab._current_dataset.metadata["fit_range"] == pytest.approx((6.0, 14.0))

    tab._fit_btn.click()
    assert tab.wait_for_fit()
    rep = win._project_model.representation(run_number, RepresentationType.FREQ_FFT)
    saved = rep.fit_set(None).open_fit()
    assert CompositeModel.from_dict(saved.model).component_names == ["GaussianPeak", "Constant"]
    assert saved.fit_range == pytest.approx({"min": 6.0, "max": 14.0})
    assert saved.result["parameters"]["A_bg"] == pytest.approx(0.5)


def test_range_change_preserves_custom_expression_links_ties_and_new_fit_flag(
    win: MainWindow, qapp: QApplication
) -> None:
    """Custom expressions, links, affine ties, and New fit survive range commits without reseeding."""
    dataset = _make_time_run(3376, rate=0.4, offset=2.0)
    win._data_browser.add_dataset(dataset)
    win._data_browser.select_runs({3376})
    win._on_fit()
    tab = win._fit_panel._single_tab

    tab._set_composite_model(CompositeModel(["Exponential", "Constant"], operators=["+"]))
    tab._fit_btn.click()
    assert tab.wait_for_fit()

    # Arm "New fit", enter a custom multi-component expression, add a link group and an affine tie.
    tab._new_fit_btn.click()
    assert tab.records_new_fit()
    custom = CompositeModel.from_expression("Exponential + Exponential + Constant")
    tab._set_composite_model(custom)
    rows = {row["name"]: row for row in tab._param_table.parameters_state()}
    rows["Lambda_1"]["link_group"] = 1
    rows["Lambda_2"]["link_group"] = 1
    rows["A_2"]["tie"] = AffineTie(main="A_1", scale=0.5, const=1.0).to_dict()
    tab._param_table.restore_parameters(rows)
    before_state = tab._param_table.parameters_state()

    # Commit via spinbox and plot guide — neither may reseed or strip constraints.
    tab._fit_range_min_spin.setValue(0.32)
    tab._fit_range_max_spin.setValue(5.60)
    qapp.processEvents()
    win._plot_panel.set_fit_range(0.48, 4.80)
    qapp.processEvents()

    assert tab._composite_model.formula_string() == custom.formula_string()
    assert tab._param_table.parameters_state() == before_state
    assert tab.records_new_fit()
    assert tab._current_dataset is not None
    assert tab._current_dataset.metadata["fit_range"] == pytest.approx((0.48, 4.80))


def test_frequency_range_change_keeps_edits_with_multi_select_overlay_off(
    win: MainWindow, qapp: QApplication
) -> None:
    """With multiple runs selected and frequency Overlay off, range edits keep Single edits."""
    run_a, run_b = 3377, 3378
    win._data_browser.add_dataset(_make_time_run(run_a))
    win._data_browser.add_dataset(_make_time_run(run_b))
    win._data_browser.select_runs({run_a})
    win._on_fit()

    freq = np.linspace(0.0, 20.0, 201)
    for run_number, center in ((run_a, 9.5), (run_b, 11.5)):
        peak = 8.0 * np.exp(-0.5 * ((freq - center) / 0.8) ** 2) + 0.4
        win._frequency_cache(RepresentationType.FREQ_FFT)[run_number] = [
            MuonDataset(
                freq,
                peak,
                np.full_like(freq, 0.1),
                {
                    "run_number": run_number,
                    "plot_domain": "frequency",
                    "fourier_display": "(Power)^1/2",
                },
            )
        ]

    win._domain_buttons_by_token["frequency"].click()
    qapp.processEvents()
    assert not win._frequency_plot_panel.is_overlay_enabled()

    tab = win._fit_panel._single_tab
    tab._set_composite_model(CompositeModel(["LorentzianPeak", "Constant"], operators=["+"]))
    tab._fit_btn.click()
    assert tab.wait_for_fit()

    # Select both runs with frequency Overlay off: Single still fits the displayed run.
    win._data_browser.select_runs({run_a, run_b})
    qapp.processEvents()
    assert not win._frequency_plot_panel.is_overlay_enabled()

    tab._set_composite_model(CompositeModel(["GaussianPeak", "Constant"], operators=["+"]))
    _edit_param_row(tab._param_table, "nu0", value=9.6, min_text="4", max_text="16")
    _edit_param_row(tab._param_table, "A_bg", value=0.4, min_text="-2", max_text="4", fixed=True)
    qapp.processEvents()

    tab._fit_range_min_spin.setValue(4.0)
    tab._fit_range_max_spin.setValue(15.0)
    qapp.processEvents()
    assert tab._composite_model.component_names == ["GaussianPeak", "Constant"]
    assert _read_param_row(tab._param_table, "nu0") == (pytest.approx(9.6), "4", "16", False)
    assert _read_param_row(tab._param_table, "A_bg") == (pytest.approx(0.4), "-2", "4", True)

    win._frequency_plot_panel.set_fit_range(5.5, 13.5)
    qapp.processEvents()
    assert tab._composite_model.component_names == ["GaussianPeak", "Constant"]
    assert _read_param_row(tab._param_table, "nu0") == (pytest.approx(9.6), "4", "16", False)
    assert _read_param_row(tab._param_table, "A_bg") == (pytest.approx(0.4), "-2", "4", True)
    assert tab._current_dataset is not None
    assert tab._current_dataset.metadata["fit_range"] == pytest.approx((5.5, 13.5))

    tab._fit_btn.click()
    assert tab.wait_for_fit()
    rep = win._project_model.representation(
        int(tab._current_dataset.run_number), RepresentationType.FREQ_FFT
    )
    saved = rep.fit_set(None).open_fit()
    assert CompositeModel.from_dict(saved.model).component_names == ["GaussianPeak", "Constant"]
    assert saved.fit_range == pytest.approx({"min": 5.5, "max": 13.5})
    assert saved.result["parameters"]["A_bg"] == pytest.approx(0.4)


def test_add_to_series_stays_enabled_after_first_fit_and_range_change(
    win: MainWindow, qapp: QApplication
) -> None:
    """Changing the fit range after a run's first recorded fit keeps Add to series enabled."""
    dataset = _make_time_run(3379, rate=0.4, offset=2.0)
    win._data_browser.add_dataset(dataset)
    win._data_browser.select_runs({3379})
    win._on_fit()
    tab = win._fit_panel._single_tab
    add_action = tab._results_card._actions[ADD_TO_SERIES_ACTION]

    # Before any fit is recorded on this run, changing the range keeps Add to series disabled.
    assert not add_action.isEnabled()
    tab._fit_range_max_spin.setValue(6.0)
    qapp.processEvents()
    assert not add_action.isEnabled()

    # After recording the run's first Single fit, changing the range keeps Add to series enabled.
    tab._set_composite_model(CompositeModel(["Exponential", "Constant"], operators=["+"]))
    tab._fit_btn.click()
    assert tab.wait_for_fit()
    assert add_action.isEnabled()

    tab._fit_range_min_spin.setValue(0.24)
    tab._fit_range_max_spin.setValue(5.0)
    qapp.processEvents()
    assert add_action.isEnabled()

    win._plot_panel.set_fit_range(0.32, 4.5)
    qapp.processEvents()
    assert add_action.isEnabled()
