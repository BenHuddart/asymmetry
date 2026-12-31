"""Replay the four TCNQ field scans of the muon-school corpus in one project."""

import pytest

from asymmetry.core.io import load
from asymmetry.core.project.schema import save_project
from asymmetry.gui.mainwindow import MainWindow
from docs.workflows.alc_scan_examples import TCNQ_BASELINE_MODEL, TCNQ_BASELINE_REGIONS, TCNQ_RUNS
from tests.corpus import corpus_path, requires_corpus
from tests.gui.retained_scan_helpers import reopen
from tests.gui.scan_fit_helpers import load_scan_selection, wait_for_fit
from tests.gui.test_integral_scan_gui import _set_regions

DATA = corpus_path("Chemistry/ALC resonance in TCNQ/Data")

pytestmark = [pytest.mark.gui, requires_corpus(DATA)]


def test_four_temperatures_reopen_with_their_fits_and_width_trend(qapp, tmp_path):
    window = MainWindow()
    window._plot_workspace.set_active_view("integral_scan")
    view, panel = window._alc_scan_view, window._alc_fit_panel
    for number, (temperature, runs) in enumerate(TCNQ_RUNS.items(), start=1):
        load_scan_selection(window, *(load(str(DATA / f"emu000{run}.nxs")) for run in runs))
        window._data_browser.select_runs(runs)
        (panel._build_btn if number == 1 else panel._new_btn).click()
        window._on_series_rename_requested(f"scan-{number}", f"{temperature} K")
        if number == 1:
            view._baseline_model_combo.setCurrentText(TCNQ_BASELINE_MODEL)
            _set_regions(view, TCNQ_BASELINE_REGIONS)
            view._add_peak("Lorentzian")
        for column, text in ((1, "3050"), (2, "140"), (3, "-5")):
            view._peaks_table.item(0, column).setText(text)
        window._on_fit_baseline()
        wait_for_fit(window)
        window._on_fit_peaks()
        wait_for_fit(window)
    window._scan_trends.collect()

    project = tmp_path / "tcnq.asymp"
    save_project(window.collect_project_state(), project)
    reopened = reopen(project)
    scans = {scan.label: scan for scan in reopened._scan.scans()}
    assert list(scans) == ["350 K", "100 K", "50 K", "10 K"]
    for scan in scans.values():
        reopened._scan.activate(scan.batch_id)
        assert "Lorentzian" in reopened._alc_scan_view._peaks_results.text()

    trend = next(s for s in reopened._project_model.batches.values() if s.member_kind == "trend")
    widths = {
        row["run_label"].split(" K")[0]: row["parameters"]["FWHM (G)"]
        for row in trend.results_by_run.values()
    }
    assert {t: round(width) for t, width in widths.items()} == {
        "10": 431,
        "50": 448,
        "100": 396,
        "350": 325,
    }
