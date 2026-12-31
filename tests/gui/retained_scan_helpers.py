"""A cold and a warm integral scan retained in one window, for tests of several scans."""

import json

from asymmetry.gui.mainwindow import MainWindow
from tests.gui.scan_fit_helpers import load_scan_selection, wait_for_fit
from tests.gui.test_integral_scan_gui import _ds, _enter_alc, _set_regions

COLD, WARM = range(11, 26), range(31, 46)


def field_scan(numbers, centre):
    """A field scan with a Gaussian dip at *centre* on a flat 10 % baseline."""
    for i, run in enumerate(numbers):
        field = 50.0 + 25.0 * i
        dip = 5.0 * 2.718281828 ** (-((field - centre) ** 2) / (2 * 30.0**2))
        yield _ds(run, 110.0 - dip, 90.0 + dip, field, temperature=float(numbers[0]))


def scan_window(monkeypatch) -> MainWindow:
    """An Integral scan view with the cold and the warm runs loaded."""
    window = MainWindow()
    _enter_alc(window, monkeypatch)
    load_scan_selection(window, *field_scan(COLD, 200.0), *field_scan(WARM, 250.0))
    return window


def build_scan(window, runs, *, new=False, bounds=(0.0, 0.04)):
    window._data_browser.select_runs(runs)
    window._plot_panel.set_fit_range(*bounds)
    panel = window._alc_fit_panel
    (panel._new_btn if new else panel._build_btn).click()


def fit_scan(window, centre):
    view = window._alc_scan_view
    view._baseline_model_combo.setCurrentText("Constant")
    _set_regions(view, [(40.0, 105.0), (345.0, 410.0)])
    window._on_fit_baseline()
    wait_for_fit(window)
    if not view._peaks_table.rowCount():
        view._add_peak("Gaussian")
    for column, text in ((1, str(centre)), (2, "30"), (3, "-5")):
        view._peaks_table.item(0, column).setText(text)
    window._on_fit_peaks()
    wait_for_fit(window)
    assert set(view.fit_history.active) == {"baseline", "peaks"}


def shown_state(window):
    """Everything on show that belongs to the active scan."""
    view, scan = window._alc_scan_view, window._scan
    return {
        "state": view.analysis_state(),
        "history": json.dumps(view.fit_history.to_dict()),
        "readout": view._peaks_results.text(),
        "overlay": view._fit_curve[1].tolist(),
        "points": scan.points,
        "excluded": set(scan.excluded_runs),
        "provenance": view._provenance_label.text(),
        "status": view._fit_history_status.text(),
        "rf": (scan.rf_mode, window._alc_fit_panel.rf_difference_enabled()),
        "window": window._plot_panel.get_fit_range(),
        "runs": {d.run_number for d in window._data_browser.get_selected_datasets()},
    }


def reopen(project):
    """Open *project*, whose synthetic runs have no source files to select."""
    window = MainWindow()
    window._open_project_file(str(project))
    assert not window._dirty
    return window


def scan_chips(window):
    return window._integral_scan_panel.scan_chips


def two_fitted_scans(window):
    """A fitted cold scan and a fitted warm one, built over different windows."""
    build_scan(window, COLD)
    fit_scan(window, 210.0)
    window._scan.toggle_point(COLD[0])
    fit_scan(window, 210.0)
    cold = shown_state(window)
    build_scan(window, WARM, new=True, bounds=(0.01, 0.03))
    fit_scan(window, 240.0)
    return window, cold, shown_state(window)
