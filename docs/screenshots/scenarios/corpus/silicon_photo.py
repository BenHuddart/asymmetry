"""Photo-μSR in silicon on the two-period HiFi runs from the Rigi school."""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from typing import TYPE_CHECKING, ClassVar, Literal

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel, QWidget

from docs.workflows.silicon_lifetime import (
    CALIBRATION_RUNS,
    DELAY_RUNS,
    EXAMPLE_RUN,
    RATE_FIT_END_US,
    RATE_MODEL,
    analyze_rates,
    fit_school_rates,
    plot_calibration,
    plot_decay,
)

from ._corpus import CorpusScenario, _process_events_for, corpus_path, register

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from asymmetry.core.representation import FitSeries
    from asymmetry.gui.mainwindow import MainWindow

EXAMPLE = "Semiconductors/Photo-muSR in silicon"
_DATA = EXAMPLE + "/Data"
_RUN_FILE = f"{_DATA}/HIFI00{EXAMPLE_RUN}.nxs"


class SiGroupingScenario(CorpusScenario):
    name = "corpus_si_grouping_rg"
    description = "The Grouping window's RG Mode choices on two-period silicon run 103277."
    example = EXAMPLE
    size = (1220, 760)

    def build(self) -> QWidget:
        from asymmetry.core.io import load
        from asymmetry.gui.windows.grouping.dialog import GroupingDialog

        run = load(str(corpus_path(_RUN_FILE)))
        return GroupingDialog([run], selected_run_number=int(run.run_number))

    def settle(self, widget: QWidget) -> None:
        widget._grouping_scroll.ensureWidgetVisible(widget._period_row_widget)
        _settle_grouping(widget)

    def teardown(self, widget: QWidget) -> None:
        widget._teardown_workers()
        widget.deleteLater()
        _process_events_for(milliseconds=40)


class SiLambdaFitScenario(CorpusScenario):
    name = "corpus_si_lambda_fit"
    description = "The Red Batch series held at the amplitude shared by the Green periods."
    example = EXAMPLE
    size = (1500, 920)
    requires_fit = True

    def build(self) -> QWidget:
        runs = [*CALIBRATION_RUNS, *DELAY_RUNS]
        window = _open_runs(runs)
        window._on_fit()
        window.resizeDocks([window._dock_data_browser], [300], Qt.Orientation.Horizontal)
        panel = window._fit_panel
        batch = panel._global_tab
        panel._tabs.setCurrentWidget(batch)

        window._data_browser.select_periods(runs, (2,))
        batch._set_composite_model(RATE_MODEL)
        dark = _run_batch(window, "Global")

        window._data_browser.select_periods(runs, (1,))
        batch._request_series_from_selection()
        light = _run_batch(window, "Fixed")
        shared = dark.shared_parameters()["A_1"]["value"]
        held = {result["parameters"]["A_1"] for result in light.results_by_run.values()}
        if len(held) != 1 or abs(held.pop() - shared) > 1e-3:
            raise RuntimeError("The Red series did not hold the shared Green amplitude")

        example = window._data_browser.get_dataset(light.member_run_numbers[0])
        if example.run_label != f"{EXAMPLE_RUN}/1":
            raise RuntimeError(f"Expected the Red period of {EXAMPLE_RUN}, got {example.run_label}")
        window._data_browser.select_runs([example.run_number])
        batch._hide_selection_hint()
        window._plot_panel.set_view_limits(0.0, 2.5, -2.0, 18.0)
        _process_events_for(milliseconds=80)
        return window


def _run_batch(window: MainWindow, amplitude_type: str) -> FitSeries:
    """Run the open Batch draft over the first microsecond with ``A_1`` in the given role."""
    batch = window._fit_panel._global_tab
    batch._fit_range_min_spin.setValue(0.0)
    batch._fit_range_max_spin.setValue(RATE_FIT_END_US)
    rows = batch._parameter_rows_state()
    for row in rows:
        row["type"] = amplitude_type if row["name"] == "A_1" else "Local"
    batch._apply_parameter_rows(rows)
    batch._fit_btn.click()
    if not batch.wait_for_fit(timeout_ms=120_000):
        raise RuntimeError("Timed out waiting for the silicon Batch fit")
    _wait_until(lambda: batch.open_series_id() is not None, "the recorded silicon series")
    series = window._project_model.batches[batch.open_series_id()]
    if len(series.results_by_run) != len(CALIBRATION_RUNS) + len(DELAY_RUNS):
        raise RuntimeError("The Batch fit did not converge for every silicon run")
    return series


def _open_runs(runs: Sequence[int]) -> MainWindow:
    from asymmetry.gui.mainwindow import MainWindow

    window = MainWindow()
    window._load_files([str(corpus_path(f"{_DATA}/HIFI00{run}.nxs")) for run in runs])
    _wait_until(lambda: window._current_dataset is not None, "silicon run load")
    return window


class _SiPlotScenario(CorpusScenario):
    """Render the same figures as the downloadable script's --plots option."""

    example = EXAMPLE
    size = (960, 600)

    requires_fit = True
    plot: ClassVar[Literal["calibration", "decay"]]

    def build(self) -> QWidget:
        _, rates = fit_school_rates(corpus_path(_DATA))
        calibration, decay = analyze_rates(rates)
        figure = (
            plot_calibration(rates, calibration)
            if self.plot == "calibration"
            else plot_decay(decay)
        )
        return _plot_widget(figure, self.size[0])


class SiOnOffOverlayScenario(CorpusScenario):
    name = "corpus_si_on_off_overlay"
    description = "The Red and Green rows of silicon run 103277, overlaid on the main plot."
    example = EXAMPLE
    size = (1500, 920)

    def build(self) -> QWidget:
        window = _open_runs([EXAMPLE_RUN])
        window.resizeDocks([window._dock_data_browser], [400], Qt.Orientation.Horizontal)
        window._plot_panel.set_overlay_enabled(True, emit_signal=True)
        window._data_browser.select_periods([EXAMPLE_RUN], (1, 2))
        shown = [dataset.run_label for dataset in window._plot_panel._current_datasets]
        if shown != [f"{EXAMPLE_RUN}/1", f"{EXAMPLE_RUN}/2"]:
            raise RuntimeError(f"Expected both periods of run {EXAMPLE_RUN}, plotted {shown}")
        window._plot_panel.set_view_limits(0.0, 8.0, -5.0, 20.0)
        return window


class SiLambdaVsDnScenario(_SiPlotScenario):
    name = "corpus_si_lambda_vs_dn"
    description = "Weighted illuminated-rate calibration."
    plot = "calibration"


class SiTauDecayScenario(_SiPlotScenario):
    name = "corpus_si_tau_decay"
    description = "Inferred carrier densities and their early-delay fit."
    plot = "decay"


def _plot_widget(figure: Figure, width: int) -> QWidget:
    """Use the script figure as the image in the corpus capture."""
    image = BytesIO()
    figure.savefig(image, format="png", dpi=width / figure.get_figwidth())
    pixmap = QPixmap()
    if not pixmap.loadFromData(image.getvalue(), "PNG"):
        raise RuntimeError("Could not render the silicon example figure")
    label = QLabel()
    label.setPixmap(pixmap)
    return label


def _settle_grouping(dialog: QWidget) -> None:
    preview = dialog._preview_pane
    _wait_until(
        lambda: preview._last_result is not None and preview.corrections_complete,
        "silicon grouping preview",
    )


def _wait_until(predicate, description: str) -> None:
    for _ in range(200):
        if predicate():
            return
        _process_events_for(milliseconds=50)
    raise RuntimeError(f"Timed out waiting for {description}")


register(SiGroupingScenario())
register(SiLambdaFitScenario())
register(SiOnOffOverlayScenario())
register(SiLambdaVsDnScenario())
register(SiTauDecayScenario())
