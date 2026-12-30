"""ALC mode: a synthetic field scan with baseline and peak fits.

A data-free companion to the corpus walkthrough
:doc:`/workflows/alc_scan_tcnq`: a synthetic longitudinal-field scan whose
integral asymmetry dips at an avoided-level-crossing resonance near 3100 G,
taken through the ALC workflow — Build Scan, fit a baseline over the
non-resonant edges, then fit a Gaussian peak to the resonance.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidgetItem, QWidget

from ..data import make_alc_field_scan
from ._base import Scenario, _process_events_for, pump_until, register


class AlcFieldScanScenario(Scenario):
    name = "alc_field_scan"
    description = "ALC integral-asymmetry field scan with baseline and Gaussian peak fits."
    size = (1500, 920)
    requires_fit = True

    def build(self) -> QWidget:
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        window.resizeDocks([window._dock_data_browser], [340], Qt.Orientation.Horizontal)

        from asymmetry.core.simulate import reduce_run_to_dataset

        runs = [ds.run for ds in make_alc_field_scan()]
        # An explicitly supplied zero variance preserves the defined ratio but
        # removes its Gaussian weight; the remaining edge points fit the baseline.
        runs[0] = replace(
            runs[0],
            histograms=[replace(h, count_variance=np.zeros(h.n_bins)) for h in runs[0].histograms],
        )
        datasets = [reduce_run_to_dataset(run) for run in runs]
        for dataset in datasets:
            window._data_browser.add_dataset(dataset)
        window._data_browser.create_data_group(
            [int(ds.run_number) for ds in datasets], name="ALC scan — 2000–5000 G"
        )
        # Build Scan uses the Data Browser selection.
        window._data_browser._table.selectAll()
        _process_events_for(milliseconds=200)

        # Enter ALC mode (the integral-scan view) and build the scan — one
        # count-integral point per run through the cancellable worker.
        window._plot_workspace.set_active_view("integral_scan")
        _process_events_for(milliseconds=150)
        window._alc_fit_panel.build_requested.emit()
        _process_events_for(milliseconds=300)

        assert "Count integral" in window._alc_scan_view._provenance_label.text()
        assert "1 without Gaussian uncertainty" in window._alc_scan_view._provenance_label.text()
        view = window._alc_scan_view
        view._derivative_check.setChecked(True)
        assert "fit the original scan" in view._derivative_check.toolTip()
        assert window._scan.baseline is None
        assert "rf" not in window._alc_scan_view.fit_history.active
        view._derivative_check.setChecked(False)

        # Baseline: a linear fit over the two non-resonant edges (the dip is
        # near 3100 G). Await numerical completion before seeding its dependent peak.
        view._baseline_model_combo.setCurrentText("Linear")
        view._add_region()
        view._regions_table.setItem(0, 0, QTableWidgetItem("2000"))
        view._regions_table.setItem(0, 1, QTableWidgetItem("2700"))
        view._add_region()
        view._regions_table.setItem(1, 0, QTableWidgetItem("3500"))
        view._regions_table.setItem(1, 1, QTableWidgetItem("5000"))
        _process_events_for(milliseconds=120)
        view.baseline_fit_requested.emit()
        pump_until(lambda: window._scan_fits.idle)
        assert window._scan.baseline is not None

        # Peak: a Gaussian seeded a little off the resonance so the fit moves.
        assert view._peaks_table.horizontalHeaderItem(2).text() == "B_wid (G)"
        view._add_peak("Gaussian")
        view._peaks_table.setItem(0, 1, QTableWidgetItem("3000"))
        view._peaks_table.setItem(0, 2, QTableWidgetItem("300"))
        view._peaks_table.setItem(0, 3, QTableWidgetItem("-5"))
        _process_events_for(milliseconds=120)
        view.peaks_fit_requested.emit()
        pump_until(lambda: window._scan_fits.idle)
        assert "peaks" in view.fit_history.active
        summary = view._peaks_results.text()
        fwhm = float(summary.split("FWHM = ")[1].split(" ±")[0])
        assert np.isclose(
            fwhm, 2 * np.sqrt(2 * np.log(2)) * view.peak_specs()[0]["Bwid"], rtol=0.001
        )
        assert summary.count("±") == 3
        assert "Uncertainties include the fitted baseline." in summary
        return window


register(AlcFieldScanScenario())


class AlcDerivativeScenario(AlcFieldScanScenario):
    name = "alc_derivative"
    description = "Adjacent midpoint derivatives in %/G, for display and export."

    def build(self) -> QWidget:
        window = super().build()
        window._alc_scan_view._derivative_check.setChecked(True)
        assert window._scan.baseline is None
        assert "rf" not in window._alc_scan_view.fit_history.active
        return window


register(AlcDerivativeScenario())


class AlcRetainedScansScenario(AlcFieldScanScenario):
    name = "alc_retained_scans"
    description = "Two retained integral scans, the second built with New Scan and active."

    def build(self) -> QWidget:
        from asymmetry.core.simulate import reduce_run_to_dataset

        window = super().build()
        window._on_series_rename_requested("scan-1", "300 K")
        view = window._alc_scan_view
        view._peaks_table.item(0, 4).setText("D1")
        colder = [
            reduce_run_to_dataset(ds.run)
            for ds in make_alc_field_scan(222, first_run=6101, temperature_k=100.0, b0_g=3060.0)
        ]
        for dataset in colder:
            window._data_browser.add_dataset(dataset)
        window._data_browser.create_data_group(
            [int(ds.run_number) for ds in colder], name="ALC scan at 100 K"
        )
        window._data_browser.select_runs([int(ds.run_number) for ds in colder])
        _process_events_for(milliseconds=150)
        window._alc_fit_panel._new_btn.click()
        window._on_series_rename_requested("scan-2", "100 K")
        # Keep the whole resonance outside the regions so its tails do not bias the baseline.
        view._regions_table.item(0, 1).setText("2200")
        view._regions_table.item(1, 0).setText("4000")
        view.baseline_fit_requested.emit()
        pump_until(lambda: window._scan_fits.idle)
        view.peaks_fit_requested.emit()
        pump_until(lambda: window._scan_fits.idle)
        assert "D1 (Gaussian): B₀" in view._peaks_results.text()
        assert list(window._integral_scan_panel.scan_chips.buttons()) == ["scan-1", "scan-2"]
        return window


register(AlcRetainedScansScenario())


class AlcScanTrendScenario(AlcRetainedScansScenario):
    name = "alc_scan_trend"
    description = "Two overlaid integral scans and the trend of their shared peak."

    def build(self) -> QWidget:
        window = super().build()
        window._scan.overlaid = {"scan-1", "scan-2"}
        window._scan.activate("scan-1")
        view = window._alc_scan_view
        view._regions_table.item(0, 1).setText("2200")
        view._regions_table.item(1, 0).setText("4000")
        view.baseline_fit_requested.emit()
        pump_until(lambda: window._scan_fits.idle)
        view.peaks_fit_requested.emit()
        pump_until(lambda: window._scan_fits.idle)
        window._scan_trends.collect_button.click()
        chips = window._fit_parameters_panel._y_chips
        chips["FWHM (G)"].setChecked(True)
        chips["Amplitude (%)"].setChecked(False)
        window._show_panel("fit_parameters")
        _process_events_for(milliseconds=600)
        (trend,) = [s for s in window._project_model.batches.values() if s.member_kind == "trend"]
        assert trend.label == "D1 vs temperature" and len(trend.results_by_run) == 2
        return window


register(AlcScanTrendScenario())


class AlcLegacyFitHistoryScenario(AlcFieldScanScenario):
    name = "alc_legacy_fit_history"
    description = "Restored settings-only scan with explicit missing-result guidance."
    size = (440, 560)

    def build(self) -> QWidget:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from asymmetry.core.project import save_project
        from asymmetry.gui.mainwindow import MainWindow

        original = super().build()
        state = original.collect_project_state()
        state["schema_version"] = 39
        state.pop("view_modes_state")
        extra = next(b["extra"] for b in state["batches"] if b["extra"].get("kind") == "alc_scan")
        extra.pop("fit_history")
        extra["peaks"] = [peak[:4] for peak in extra["peaks"]]
        del state["active_scan"]
        extra.update(baseline_fitted=True, peaks_fitted=True)
        original._clear_dirty()
        original.close()
        restored = MainWindow()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "owned-scan.asymp"
            save_project(state, path)
            restored._open_project_file(str(path))
        assert "no captured numerical result" in restored._alc_scan_view._fit_history_status.text()
        assert restored._alc_scan_view._fit_curve is None
        panel = restored._alc_scan_view.analysis_widget()
        panel.setParent(None)
        restored._clear_dirty()
        restored.close()
        restored.deleteLater()
        return panel


register(AlcLegacyFitHistoryScenario())


class AlcFitProgressScenario(AlcFieldScanScenario):
    name = "alc_fit_progress"
    description = "Owned scalar baseline refit with responsive progress and Stop."

    def capture(self, ctx):
        from contextlib import ExitStack
        from threading import Event

        self._release = Event()
        self._window = None
        with ExitStack() as resources:
            self._resources = resources
            try:
                return super().capture(ctx)
            finally:
                self._release.set()
                if self._window is not None:
                    self._window._scan_fits.shutdown()
                    self._window._clear_dirty()
                    self._window.close()
                    self._window.deleteLater()

    def build(self):
        from threading import Event
        from unittest.mock import patch

        from asymmetry.core.fitting.parameter_models import ParameterCompositeModel

        window = super().build()
        self._window = window
        entered = Event()
        original = ParameterCompositeModel.function

        def held(model, *args, **kwargs):
            value = original(model, *args, **kwargs)
            if not entered.is_set():
                entered.set()
                if not self._release.wait(30):
                    raise TimeoutError("Documentation fit capture did not release its worker")
            return value

        self._resources.enter_context(patch.object(ParameterCompositeModel, "function", held))
        window._alc_scan_view._fit_baseline_btn.click()
        pump_until(entered.is_set)
        assert entered.is_set()
        assert window._alc_scan_view.fit_controls.button.text() == "Stop"
        return window

    def teardown(self, widget):
        self._release.set()
        pump_until(lambda: widget._scan_fits.idle)
        assert widget._scan_fits.idle
        # capture's finally owns window deletion after the worker has exited.


register(AlcFitProgressScenario())
