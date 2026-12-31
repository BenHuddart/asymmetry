"""A Batch fit whose amplitude is shared by the runs of each temperature."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from ..data import make_temperature_field_grid
from ._base import Scenario, _process_events_for, register


class BatchTabPerSetScenario(Scenario):
    name = "batch_tab_per_set"
    description = "The Batch tab with a Per set amplitude and its runs grouped by temperature."
    size = (1500, 1000)
    requires_fit = True

    def build(self) -> QWidget:
        from asymmetry.core.fitting.composite import CompositeModel
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        window._on_fit()
        window._dock_log.hide()
        window._dock_fit.setMinimumWidth(560)
        window.resizeDocks([window._dock_data_browser], [300], Qt.Orientation.Horizontal)
        datasets = make_temperature_field_grid()
        for dataset in datasets:
            window._data_browser.add_dataset(dataset)
        window._data_browser.select_runs([int(ds.run_number) for ds in datasets])
        _process_events_for(milliseconds=80)

        tab = window._fit_panel._global_tab
        window._fit_panel._tabs.setCurrentWidget(tab)
        tab._set_composite_model(CompositeModel(["Exponential"]))
        tab._param_table.cellWidget(0, 2).setCurrentText("Per set")
        axis = tab._run_set_row._axis_combo
        axis.setCurrentIndex(axis.findData("temperature"))
        tab._run_global_fit()
        tab.wait_for_fit()
        _process_events_for(milliseconds=80)
        window._dock_fit.raise_()
        window._fit_panel._tabs.setCurrentWidget(tab)
        _process_events_for(milliseconds=80)
        return window


register(BatchTabPerSetScenario())
