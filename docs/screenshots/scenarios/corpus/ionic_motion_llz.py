"""Capture the Al-LLZ calibration, three-field Keren fits, and Arrhenius trend."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.workflow.calibration import CalibrationOptions, calibrate_run
from asymmetry.core.workflow.reduction import (
    ReductionSettings,
    reduce_run,
    resolve_reduction_grouping,
)

from .._base import CaptureContext, _grab_at_dpr, _optimize_png
from ._corpus import CorpusScenario, _process_events_for, load_corpus_datasets, register

EXAMPLE = "Nuclear magnetism and ionic motion/Ionic motion in a solid electrolyte"
_DATA = EXAMPLE + "/Data"
CALIBRATION_RUN = 51315
CALIBRATION_METHOD = "diamagnetic"
FIRST_TEMPERATURE = 160

# ZF run number that opens each temperature's triplet; triplet = (zf, zf+1, zf+2)
# = (0 G, 5 G, 10 G).  Setpoint temperatures from GROUND_TRUTH.md §3.
TRIPLETS: dict[int, int] = {
    160: 51341,
    180: 51344,
    200: 51347,
    220: 51350,
    240: 51353,
    264: 51356,
    284: 51359,
    304: 51362,
    324: 51365,
    344: 51368,
    364: 51371,
    384: 51374,
    404: 51377,
}

# Seed, limits, and Batch classification for each time-domain parameter.
FIT_PARAMETERS = {
    "A_1": (15.0, 0.0, 40.0, "Global"),
    "Delta": (0.3, 0.0, 2.0, "Global"),
    "nu": (0.2, 0.0, 8.0, "Global"),
    "B_L": (0.0, -float("inf"), float("inf"), "File"),
    "A_bg": (5.0, -10.0, 20.0, "Global"),
}
FIT_TMAX = 12.0  # µs
ACTIVATED_MIN_T = 264.0  # K, nominal setpoint


def _calibration_dataset() -> MuonDataset:
    return load_corpus_datasets([f"{_DATA}/emu000{CALIBRATION_RUN}.nxs"])[0]


def _llz_reduction() -> ReductionSettings:
    outcome = calibrate_run(
        _calibration_dataset(), ReductionSettings(), CalibrationOptions(CALIBRATION_METHOD)
    )
    return ReductionSettings(alpha=outcome.result)


def _load_triplet(temperature: int, settings: ReductionSettings) -> list[MuonDataset]:
    first_run = TRIPLETS[temperature]
    datasets = load_corpus_datasets(
        [f"{_DATA}/emu000{run}.nxs" for run in range(first_run, first_run + 3)]
    )
    reduced = []
    for dataset in datasets:
        run = dataset.run
        grouped = replace(run, grouping=resolve_reduction_grouping(run, settings))
        reduced.append(replace(reduce_run(run, settings), run=grouped))
    return reduced


def _keren_model():
    from asymmetry.core.fitting.composite import CompositeModel

    return CompositeModel(["Keren", "Constant"])


class LlzCalibrationScenario(CorpusScenario):
    """TF 20 G calibration run 51315 — estimate α before the science fits."""

    name = "corpus_llz_calibration"
    description = (
        "Alpha calibration on the Al-LLZ TF 20 G run 51315: the data-prep step "
        "that fixes the detector balance α before the LF triplet fits."
    )
    example = EXAMPLE
    size = (1220, 760)

    def capture(self, ctx: CaptureContext) -> Path:  # noqa: D401
        # The quick result updates the draft coefficient and its preview.
        from asymmetry.gui.windows.grouping.dialog import GroupingDialog

        dataset = _calibration_dataset()
        dialog = GroupingDialog([dataset], selected_run_number=int(dataset.run_number))
        dialog.resize(*self.size)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        dialog.show()
        section = dialog._alpha_section
        section._method_combo.setCurrentIndex(section._method_combo.findData(CALIBRATION_METHOD))
        section._on_estimate()
        preview = dialog._preview_pane
        _wait_until(
            lambda: section._tasks.active_count == 0 and preview.corrections_complete,
            "calibrated grouping preview",
        )
        dialog._corrections_scroll.ensureWidgetVisible(section)
        _process_events_for(milliseconds=100)

        pix = dialog.grab()
        out_path = ctx.output_dir / f"{self.name}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not pix.save(str(out_path), "PNG"):
            raise RuntimeError(f"Failed to save screenshot to {out_path}")
        # Release workers without entering a headless discard prompt.
        dialog._teardown_workers()
        dialog.deleteLater()
        _process_events_for(milliseconds=40)
        return out_path


class LlzLfTripletScenario(CorpusScenario):
    """Raw 0/5/10 G overlay at 160 K — the weak-LF-decoupling signature."""

    name = "corpus_llz_lf_triplet"
    description = (
        "Al-LLZ 160 K longitudinal-field triplet (0/5/10 G) overlaid: the raw "
        "signature of weak LF decoupling of the muon from Li nuclear fields."
    )
    example = EXAMPLE
    size = (1400, 880)

    def build(self) -> QWidget:
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        window.resizeDocks([window._dock_data_browser], [300], Qt.Orientation.Horizontal)
        window._dock_fit.hide()
        window._dock_fit_parameters.hide()
        window._dock_log.hide()

        datasets = _load_triplet(FIRST_TEMPERATURE, _llz_reduction())
        self.add_to_browser(window, datasets)

        run_numbers = [int(ds.run_number) for ds in datasets]
        window._data_browser.create_data_group(run_numbers, name="Al-LLZ 160 K (0/5/10 G)")

        window._plot_panel.set_overlay_enabled(True, emit_signal=True)
        window._plot_panel.set_bunch_factor(6, emit_signal=True)
        window._data_browser._table.selectAll()
        window._on_dataset_selected(run_numbers[0])
        _process_events_for(milliseconds=120)
        # Clip to the 12 µs analysis window: past ~13 µs the F–B asymmetry
        # diverges as the counts vanish and swamps the decoupling signature.
        window._plot_panel.set_view_limits(0.0, FIT_TMAX, 0.0, 22.0)
        _process_events_for(milliseconds=120)
        return window


class LlzGlobalSetupScenario(CorpusScenario):
    """Batch/global-fit panel with the triplet loaded and parameters tied."""

    name = "corpus_llz_global_setup"
    description = (
        "Batch setup on the Al-LLZ 160 K triplet with Keren + Constant, "
        "Δ, ν and amplitudes set to Global, and the measured B_L set to File."
    )
    example = EXAMPLE
    size = (1680, 1000)

    def build(self) -> QWidget:
        return _triplet_fit_window(self)

    def settle(self, widget: QWidget) -> None:
        _settle_triplet_fit_window(widget)


class LlzGlobalResultScenario(CorpusScenario):
    """Converged simultaneous Keren fit of the triplet."""

    name = "corpus_llz_global_result"
    description = "Batch fit of the three fields at 160 K, showing the curve on the 0 G run."
    example = EXAMPLE
    size = (1680, 1000)
    requires_fit = True

    def build(self) -> QWidget:
        window = _triplet_fit_window(self)
        global_tab = window._fit_panel._global_tab
        fitted_runs = []
        global_tab.global_fit_completed.connect(lambda results, _: fitted_runs.extend(results))
        global_tab._fit_btn.click()
        _wait_until(lambda: global_tab._fit_worker is None, "160 K Batch fit")

        if len(fitted_runs) != 3:
            raise RuntimeError(f"Expected all three fitted fields at 160 K, got {fitted_runs!r}")
        window._dock_fit.raise_()
        return window

    def settle(self, widget: QWidget) -> None:
        _settle_triplet_fit_window(widget)


class LlzNuArrheniusScenario(CorpusScenario):
    """One fitted rate per triplet, with a linear fit to the activated branch."""

    name = "corpus_llz_nu_arrhenius"
    description = (
        "The ν trend card in Fit Parameters shows ln(ν − plateau) against reciprocal setpoint "
        "temperature, with a Linear fit to the eight setpoints from 264 to 404 K."
    )
    example = EXAMPLE
    size = (1680, 1040)
    requires_fit = True

    def capture(self, ctx: CaptureContext) -> Path:
        window = self.build()
        try:
            window.resize(*self.size)
            card = window._fit_parameters_panel._card_stack.card("nu")
            card.canvas.setMinimumHeight(self.size[1] // 3)
            window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
            window.show()
            self.settle(window)
            pixmap = _grab_at_dpr(card, ctx.device_pixel_ratio)
            path = ctx.output_dir / f"{self.name}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not pixmap.save(str(path), "PNG"):
                raise RuntimeError(f"Failed to save screenshot to {path}")
            _optimize_png(path)
            return path
        finally:
            self.teardown(window)

    def build(self) -> QWidget:
        from tempfile import TemporaryDirectory

        import numpy as np

        from asymmetry.core.fitting.axis_transforms import AxisTransform
        from asymmetry.core.project import save_project
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        window._on_fit()
        sources_by_temperature = _fit_llz_triplets(window, self)
        trend_id = _collect_nu_trend(window, set(sources_by_temperature.values()))
        trend = window._project_model.batch(trend_id)
        saved = trend.to_dict()
        panel = window._fit_parameters_panel
        with TemporaryDirectory(prefix="asymmetry-llz-") as directory:
            project = Path(directory) / "Al-LLZ.asymp"
            save_project(window.collect_project_state(), project)
            window._clear_dirty()
            if not window._open_project_file(str(project)):
                raise RuntimeError("The Al-LLZ project did not reopen")
            _wait_until(lambda: trend_id in panel._group_fit_results, "restored Al-LLZ trend")
        panel.select_series([trend_id])
        trend = window._project_model.batch(trend_id)
        if trend is None or trend.to_dict() != saved:
            raise RuntimeError(
                "Reopening must retain every Al-LLZ trend row and source publication"
            )

        rows = trend.results_by_run
        if [row["temperature"] for row in rows.values()] != sorted(TRIPLETS):
            raise RuntimeError("Expected one Al-LLZ trend row at each acquired file setpoint")
        for member, row in rows.items():
            reference = trend.shared_trend_sources[member]
            source = window._project_model.batch(sources_by_temperature[row["temperature"]])
            shared = source.shared_parameters()["nu"]
            if (
                reference.series_id != source.batch_id
                or reference.publication_id != source.fit_publication_id
                or row["parameters"]["nu"] != shared["value"]
                or row["uncertainties"]["nu"] != shared["error"]
            ):
                raise RuntimeError("The Al-LLZ trend must retain each source Batch result exactly")

        plateau = [
            row["parameters"]["nu"] for row in rows.values() if row["temperature"] < ACTIVATED_MIN_T
        ]
        baseline = float(f"{np.mean(plateau):.6g}")
        if abs(baseline - 0.273517) > 5e-5:
            raise RuntimeError("The mean of the five low-temperature rates must match the plateau")
        y_transform = AxisTransform.custom(f"log(x - {baseline:g})")
        panel._subplots_button.setChecked(True)
        panel._y_chips["nu"].setChecked(True)
        panel._card_stack.card("nu").set_expanded(True)
        panel._set_y_transform("nu", y_transform)
        panel._set_x_transform(AxisTransform.preset("reciprocal"))
        for member, row in rows.items():
            if row["temperature"] < ACTIVATED_MIN_T:
                panel.member_trend_inclusion_changed.emit(trend_id, member, False)

        _fit_arrhenius_trend(panel, rows.values(), baseline)
        window._dock_fit.hide()
        window._dock_log.hide()
        window._dock_data_browser.hide()
        window._dock_fit_parameters.show()
        window._dock_fit_parameters.raise_()
        return window

    def settle(self, widget: QWidget) -> None:
        import numpy as np

        panel = widget._fit_parameters_panel
        card = panel._card_stack.card("nu")
        fit_range = panel._model_fits["nu"].ranges[0]
        result = fit_range.result
        if result is None or not result.success or not card.canvas.isVisible():
            raise RuntimeError("The visible ν plot must contain the accepted Arrhenius fit")

        def fitted_lines():
            return [
                line
                for ax in card.figure.axes
                for line in ax.get_lines()
                if line.get_visible() and line.get_linestyle() == "-" and len(line.get_xdata()) > 2
            ]

        _wait_until(fitted_lines, "fitted ν curve on the Arrhenius plot")
        (line,) = fitted_lines()
        xs = line.get_xdata()
        np.testing.assert_allclose(xs[[0, -1]], (fit_range.x_min, fit_range.x_max), rtol=1e-11)
        np.testing.assert_allclose(
            line.get_ydata(), result.parameters["m"].value * xs + result.parameters["b"].value
        )
        card.canvas.draw()


def _configure_triplet_batch(tab, seeds) -> None:
    tab._set_composite_model(_keren_model())
    table = tab._param_table
    for row in range(table.rowCount()):
        name = table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        _, lower, upper, role = FIT_PARAMETERS[name]
        if role != "File":
            table.item(row, 1).setText(f"{seeds[name]:g}")
            table.item(row, 3).setText(f"{lower:g}")
            table.item(row, 4).setText(f"{upper:g}")
        table.cellWidget(row, 2).setCurrentText(role)


def _triplet_fit_window(scenario: CorpusScenario) -> QWidget:
    from asymmetry.gui.mainwindow import MainWindow

    window = MainWindow()
    window._on_fit()
    window.resizeDocks([window._dock_data_browser], [280], Qt.Orientation.Horizontal)
    datasets = _load_triplet(FIRST_TEMPERATURE, _llz_reduction())
    scenario.add_to_browser(window, datasets)
    run_numbers = [int(ds.run_number) for ds in datasets]
    browser = window._data_browser
    browser.create_data_group(run_numbers, name="Al-LLZ 160 K (0/5/10 G)")
    browser.select_runs([run_numbers[0]])

    fit_panel = window._fit_panel
    global_tab = fit_panel._global_tab
    fit_panel._tabs.setCurrentWidget(global_tab)
    fit_panel.set_batch_fit_range(0.0, FIT_TMAX)
    browser.select_runs(run_numbers)
    if {ds.run_number for ds in fit_panel.batch_datasets()} != set(run_numbers):
        raise RuntimeError("The Al-LLZ Batch setup must include all three runs.")
    _configure_triplet_batch(
        global_tab, {name: values[0] for name, values in FIT_PARAMETERS.items()}
    )

    window._plot_panel.set_view_limits(0.0, FIT_TMAX, 0.0, 22.0)
    return window


def _settle_triplet_fit_window(window: QWidget) -> None:
    window._dock_log.hide()
    window.resizeDocks([window._dock_fit], [565], Qt.Orientation.Horizontal)
    _process_events_for(milliseconds=100)


def _fit_llz_triplets(window, scenario: CorpusScenario) -> dict[int, str]:
    """Run each Batch fit in ascending temperature, carrying its shared seeds."""
    reduction = _llz_reduction()
    seeds = {name: values[0] for name, values in FIT_PARAMETERS.items()}
    source_ids = {}
    browser = window._data_browser
    fit_panel = window._fit_panel
    tab = fit_panel._global_tab
    for temperature in sorted(TRIPLETS):
        datasets = _load_triplet(temperature, reduction)
        scenario.add_to_browser(window, datasets)
        runs = [int(dataset.run_number) for dataset in datasets]
        group = browser.create_data_group(runs, name=f"Al-LLZ {temperature} K")
        fit_panel.set_batch_fit_range(0.0, FIT_TMAX)
        window._on_fit_group_requested(group)
        _configure_triplet_batch(tab, seeds)
        tab._fit_btn.click()
        if not tab.wait_for_fit():
            raise RuntimeError("Al-LLZ Batch fit timed out")
        source_id = window._project_model.active_series_id(window._active_representation_type())
        source = window._project_model.batch(source_id)
        if source is None or set(source.results_by_run) != set(runs):
            raise RuntimeError("The Al-LLZ Batch fit must publish all three field runs")
        source_ids[temperature] = source_id
        seeds.update({name: fit["value"] for name, fit in source.shared_parameters().items()})
    return source_ids


def _collect_nu_trend(window, source_ids: set[str]) -> str:
    """Select the sources and rate through the Fit Parameters trend picker."""
    from unittest.mock import patch

    from PySide6.QtWidgets import QComboBox, QDialogButtonBox, QListWidget

    from asymmetry.gui.panels.shared_parameter_trend_dialog import SharedParameterTrendDialog

    def pick_sources(dialog):
        series = dialog.findChild(QListWidget, "sharedTrendSeries")
        for row in range(series.count()):
            item = series.item(row)
            if item.data(Qt.ItemDataRole.UserRole) in source_ids:
                item.setCheckState(Qt.CheckState.Checked)
        parameter = dialog.findChild(QComboBox, "sharedTrendParameter")
        parameter.setCurrentIndex(parameter.findData("nu"))
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
        return dialog.result()

    panel = window._fit_parameters_panel
    action = next(
        action
        for action in panel._add_menu.actions()
        if action.text() == "Trend shared Batch parameter…"
    )
    with patch.object(SharedParameterTrendDialog, "exec", pick_sources):
        action.trigger()
    (trend_id,) = set(window._project_model.batches) - source_ids
    return trend_id


def _fit_arrhenius_trend(panel, rows, baseline: float) -> None:
    """Fit the activated branch with the panel's weighted Linear model dialog."""
    from math import isclose
    from unittest.mock import patch

    import numpy as np
    from PySide6.QtWidgets import QDialogButtonBox

    from asymmetry.core.fitting.trend_result import ErrorMode
    from asymmetry.gui.panels.model_fit_dialog import ModelFitDialog, _store_last_model_expression

    points = [
        (row["temperature"], row["parameters"]["nu"], row["uncertainties"]["nu"])
        for row in rows
        if ACTIVATED_MIN_T <= row["temperature"] <= 404
    ]
    if [point[0] for point in points] != list(range(264, 405, 20)):
        raise RuntimeError("Expected all eight activated points, including both endpoints")
    temperature, rate, rate_error = np.asarray(points).T
    x = 1 / temperature
    y = np.log(rate - baseline)
    error_y = rate_error / (rate - baseline)
    weights = error_y**-2
    centred_x = x - np.average(x, weights=weights)
    variance = 1 / np.sum(weights * centred_x**2)
    slope_wls = variance * np.sum(weights * centred_x * y)

    _store_last_model_expression("nu", "temperature", "Linear", panel._trend_model_memory)

    def run_linear_fit(dialog):
        order = np.argsort(dialog._x)
        for actual, expected in zip(
            (dialog._x, dialog._y, dialog._yerr), (x, y, error_y), strict=True
        ):
            np.testing.assert_allclose(actual[order], expected[::-1], rtol=1e-11)
        dialog.show()
        picker = dialog._error_mode_combo
        picker.setCurrentIndex(picker.findData(ErrorMode.COLUMN.value))
        dialog._run_fit(0)
        _wait_until(lambda: not dialog._fit_in_progress, "Al-LLZ Arrhenius fit")
        result = dialog.get_model_fit().ranges[0].result
        if result is None or not result.success:
            raise RuntimeError("Al-LLZ Arrhenius fit failed")
        slope = result.parameters["m"].value
        error = result.uncertainties["m"]
        np.testing.assert_allclose([slope, error], [slope_wls, np.sqrt(variance)], rtol=2e-3)
        limits = (dialog.get_model_fit().ranges[0].x_min, dialog.get_model_fit().ranges[0].x_max)
        np.testing.assert_allclose(limits, (x.min(), x.max()), rtol=1e-11)
        if not (isclose(slope, -2577, abs_tol=5) and isclose(error, 96, abs_tol=5)):
            raise RuntimeError("The Al-LLZ Arrhenius fit must reproduce the documented slope")
        dialog._buttons.button(QDialogButtonBox.StandardButton.Ok).click()
        return dialog.result()

    with patch.object(ModelFitDialog, "exec", run_linear_fit):
        panel._open_model_fit_dialog("nu")


def _wait_until(predicate, description: str) -> None:
    for _ in range(200):
        if predicate():
            return
        _process_events_for(milliseconds=50)
    raise RuntimeError(f"Timed out waiting for {description}")


register(LlzCalibrationScenario())
register(LlzLfTripletScenario())
register(LlzGlobalSetupScenario())
register(LlzGlobalResultScenario())
register(LlzNuArrheniusScenario())
