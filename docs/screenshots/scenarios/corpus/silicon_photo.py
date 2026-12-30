"""Photo-μSR in silicon on the two-period HiFi runs from the Rigi school."""

from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING, ClassVar, Literal

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QCheckBox, QDialog, QLabel, QWidget

from docs.workflows.silicon_lifetime import (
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
    description = "The Red Single fit after fixing its amplitude to the Green fit of run 103277."
    example = EXAMPLE
    size = (1500, 920)
    requires_fit = True

    def build(self) -> QWidget:
        window = _open_example_run()
        window._on_fit()
        window.resizeDocks([window._dock_data_browser], [300], Qt.Orientation.Horizontal)
        single_tab = window._fit_panel._single_tab

        _apply_period(window, "green")
        single_tab._set_composite_model(RATE_MODEL)
        single_tab._fit_range_min_spin.setValue(0.0)
        single_tab._fit_range_max_spin.setValue(RATE_FIT_END_US)
        single_tab._fit_btn.click()
        single_tab.wait_for_fit()
        dark = single_tab._last_fit_result
        if dark is None or not dark.success:
            raise RuntimeError("Run 103277 Green Single fit failed")
        amplitude = dark.parameters["A_1"].value

        _apply_period(window, "red")
        single_tab._fit_range_min_spin.setValue(0.0)
        single_tab._fit_range_max_spin.setValue(RATE_FIT_END_US)
        table = single_tab._param_table
        rows = {name: row for row, name in table._iter_parameter_rows()}
        table.item(rows["A_1"], table.COL_VALUE).setText(str(amplitude))
        table.cellWidget(rows["A_1"], table.COL_FIX).findChild(QCheckBox).setChecked(True)
        table.item(rows["Lambda"], table.COL_VALUE).setText("0.3")
        single_tab._fit_btn.click()
        single_tab.wait_for_fit()
        light = single_tab._last_fit_result
        if (
            light is None
            or not light.success
            or not light.parameters["A_1"].fixed
            or light.parameters["A_1"].value != amplitude
        ):
            raise RuntimeError("Run 103277 Red Single fit did not retain the Green amplitude")

        from asymmetry.core.fitting.fit_log import FitLog

        blocks = [
            FitLog().format_record(record, title=title)
            for title, record, _ in window._collect_latest_fit_records()
        ]
        green_blocks = [b for b in blocks if "Period green (coefficient 1):" in b]
        red_blocks = [b for b in blocks if "Period red (coefficient 1):" in b]
        if (
            len(green_blocks) != 1
            or "    Data period: 2\n    DAE period: 2\n" not in green_blocks[0]
            or "Data period: 1" in green_blocks[0]
        ):
            raise RuntimeError("Run 103277 Green fit report did not identify Data/DAE period 2")
        if (
            len(red_blocks) != 1
            or "    Data period: 1\n    DAE period: 1\n" not in red_blocks[0]
            or "Data period: 2" in red_blocks[0]
        ):
            raise RuntimeError("Run 103277 Red fit report did not identify Data/DAE period 1")

        window._plot_panel.set_view_limits(0.0, 2.5, -2.0, 18.0)
        _process_events_for(milliseconds=80)
        return window


def _open_example_run() -> MainWindow:
    from asymmetry.gui.mainwindow import MainWindow

    window = MainWindow()
    window._load_files([str(corpus_path(_RUN_FILE))])
    _wait_until(lambda: window._current_dataset is not None, "silicon run load")
    return window


def _apply_period(window: MainWindow, period: str) -> None:
    """Switch the loaded file using the Grouping dialog's RG Mode controls."""
    from asymmetry.gui.windows.grouping.dialog import GroupingDialog

    def select() -> None:
        dialog = window.findChildren(GroupingDialog)[-1]
        try:
            dialog._period_mode_buttons[period].click()
            _settle_grouping(dialog)
            dialog._apply_btn.click()
        finally:
            if dialog.isVisible():
                dialog.done(QDialog.DialogCode.Rejected)

    QTimer.singleShot(0, select)
    window._on_grouping_current()
    if window._current_dataset.run.grouping["period_mode"] != period:
        raise RuntimeError(f"Could not apply the {period} reduction to run 103277")


class _SiPlotScenario(CorpusScenario):
    """Render the same figures as the downloadable script's --plots option."""

    example = EXAMPLE
    size = (960, 600)

    requires_fit = True
    plot: ClassVar[Literal["calibration", "decay"]]

    def build(self) -> QWidget:
        rates = fit_school_rates(corpus_path(_DATA))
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
        window = _open_example_run()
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
