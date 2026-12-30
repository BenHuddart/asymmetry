"""Settings and captured fits at integral-scan replacement."""

import numpy as np
import pytest

from asymmetry.core.project import save_project
from asymmetry.core.project.json_values import encode_non_finite
from asymmetry.gui.mainwindow import MainWindow
from tests.gui.scan_fit_helpers import load_scan_selection, wait_for_fit
from tests.gui.test_integral_scan_gui import _ds, _gauss, _set_regions

pytestmark = pytest.mark.gui


def test_alc_rebuild_keeps_definitions_and_detaches_saved_fits(qapp, tmp_path):
    mw = MainWindow()
    mw._plot_workspace.set_active_view("integral_scan")
    datasets = []
    for number, field in enumerate(np.linspace(50.0, 350.0, 15), start=11):
        asymmetry = 0.1 + _gauss(field, -0.05, 200.0, 20.0)
        datasets.append(_ds(number, 100 * (1 + asymmetry), 100 * (1 - asymmetry), float(field)))
    load_scan_selection(mw, *datasets)
    mw._plot_panel.set_fit_range(0.0, 0.03)
    mw._alc_fit_panel.build_requested.emit()
    old_id = mw._scan.series_id
    view = mw._alc_scan_view
    view.point_toggled.emit(11)
    view._baseline_model_combo.setCurrentText("Constant")
    _set_regions(view, [(50.0, 125.0), (275.0, 350.0)])
    mw._on_fit_baseline()
    wait_for_fit(mw)
    view._add_peak("Gaussian")
    mw._on_fit_peaks()
    wait_for_fit(mw)
    assert view.fit_history.active == {"baseline": 0, "peaks": 1}
    assert mw._scan.baseline.corrected is not None
    assert view._baseline_curve is not None and view._fit_curve is not None
    assert view.fit_controls.progress_label.text() == "Fit complete."
    definitions = view.analysis_state()
    records = encode_non_finite(view.fit_history.to_dict()["records"])

    mw._clear_dirty()
    mw._plot_panel.set_fit_range(0.01, 0.03)
    mw._alc_fit_panel.build_requested.emit()

    assert view.analysis_state() == definitions
    assert mw._dirty
    assert mw._scan.series_id == old_id
    assert list(mw._project_model.batches) == [old_id]
    rebuilt = mw._project_model.batch(mw._scan.series_id)
    assert rebuilt.extra["time_window_us"] == [0.01, 0.03]
    assert rebuilt.extra["fit_history"]["active"] == {}
    assert view._last_plot["excluded"].tolist() == [True] + [False] * 14
    assert view.fit_controls.progress_label.isHidden()
    assert "Kept the baseline and peak settings. Refit the rebuilt scan to update the results." in (
        mw._log_panel.to_plain_text()
    )
    project = tmp_path / "rebuilt-scan.asymp"
    save_project(mw.collect_project_state(), project)
    restored = MainWindow()
    restored._open_project_file(str(project))
    assert restored._alc_scan_view.analysis_state() == definitions
    assert not restored._dirty
    assert restored._scan.excluded_runs == {11}
    for window in (mw, restored):
        current = window._alc_scan_view
        assert current.fit_history.active == {}
        assert encode_non_finite(current.fit_history.to_dict()["records"]) == records
        assert window._scan.baseline is None
        assert current._baseline_curve is None
        assert current._fit_curve is None


def test_alc_rebuild_preserves_definitions_when_axis_has_no_values(qapp, tmp_path):
    window = MainWindow()
    window._plot_workspace.set_active_view("integral_scan")
    load_scan_selection(
        window,
        _ds(11, 110.0, 90.0, 100.0),
        _ds(12, 110.0, 90.0, 200.0),
    )
    window._alc_fit_panel.build_requested.emit()
    view = window._alc_scan_view
    view._baseline_model_combo.setCurrentText("Constant")
    _set_regions(view, [(50.0, 250.0)])
    view._add_peak("Lorentzian")
    window._on_fit_baseline()
    wait_for_fit(window)
    assert view._baseline_curve is not None
    definitions = view.analysis_state()

    load_scan_selection(
        window,
        _ds(13, 110.0, 90.0, float("nan")),
        _ds(14, 110.0, 90.0, float("nan")),
    )
    window._alc_fit_panel.build_requested.emit()

    rebuilt = window._project_model.batch(window._scan.series_id)
    assert rebuilt.member_run_numbers == [13, 14]
    assert view.point_count() == 0
    assert view.analysis_state() == definitions
    assert window._scan.baseline is None
    assert view._baseline_curve is None
    assert not view.fit_history.active
    project = tmp_path / "missing-field.asymp"
    save_project(window.collect_project_state(), project)
    restored = MainWindow()
    restored._open_project_file(str(project))
    assert restored._alc_scan_view.point_count() == 0
    assert restored._alc_scan_view.analysis_state() == definitions
    assert restored._alc_scan_view._baseline_curve is None
    assert not restored._alc_scan_view.fit_history.active


@pytest.mark.parametrize("derivative", [True, False], ids=["derivative", "original"])
def test_alc_rebuild_after_derivative_preview(qapp, tmp_path, derivative):
    window = MainWindow()
    window._plot_workspace.set_active_view("integral_scan")
    datasets = (
        _ds(11, 110.0, 90.0, 100.0),
        _ds(12, 105.0, 95.0, 200.0),
        _ds(13, 110.0, 90.0, 300.0),
    )
    load_scan_selection(window, *datasets)
    window._alc_fit_panel.build_requested.emit()
    view = window._alc_scan_view
    _set_regions(view, [(50.0, 150.0)])
    view._add_peak("Lorentzian")
    view._derivative_check.setChecked(True)
    preview = view.analysis_state()
    assert preview["regions"] and preview["peaks"]

    project = tmp_path / "derivative-preview.asymp"
    save_project(window.collect_project_state(), project)
    restored = MainWindow()
    restored._open_project_file(str(project))
    view = restored._alc_scan_view
    assert view.analysis_state() == preview
    load_scan_selection(restored, *datasets)
    view._derivative_check.setChecked(derivative)
    definitions = view.analysis_state()
    restored._plot_panel.set_fit_range(0.01, 0.03)
    restored._alc_fit_panel.build_requested.emit()

    if derivative:
        definitions["regions"] = []
        definitions["peaks"] = []
    assert view.analysis_state() == definitions
    if derivative:
        assert "Cleared baseline regions and peak definitions for the derivative view." in (
            restored._log_panel.to_plain_text()
        )
    rebuilt = restored._project_model.batch(restored._scan.series_id)
    assert rebuilt.extra["time_window_us"] == [0.01, 0.03]
    assert rebuilt.extra["regions"] == definitions["regions"]
    assert rebuilt.extra["peaks"] == definitions["peaks"]
