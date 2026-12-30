"""Both periods of one run as Data Browser rows, overlaid on the main plot."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from ..data import make_silicon_photomusr_run
from ._base import Scenario, register


class DataBrowserPeriodsScenario(Scenario):
    name = "data_browser_periods"
    description = "A two-period run expanded into its Red and Green rows, both selected."
    size = (1500, 920)

    def build(self) -> QWidget:
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        window.resizeDocks([window._dock_data_browser], [400], Qt.Orientation.Horizontal)
        window._data_browser.add_dataset(make_silicon_photomusr_run())
        window._plot_panel.set_overlay_enabled(True, emit_signal=True)
        window._data_browser.select_periods([103277], (1, 2))
        window._plot_panel.set_view_limits(0.0, 8.0, -5.0, 25.0)
        return window


register(DataBrowserPeriodsScenario())
