"""Batch results after recording a synthetic longitudinal-field decoupling series."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt

from asymmetry.core.fitting.composite import CompositeModel

from ._base import Scenario, _process_events_for, register

if TYPE_CHECKING:
    from asymmetry.gui.mainwindow import MainWindow


class GlobalFitLfktScenario(Scenario):
    name = "global_fit_lfkt"
    description = "Recorded Batch fit with a warning chip for each converged member."
    size = (1500, 1150)
    requires_fit = True

    def build(self) -> MainWindow:
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        window._on_generate_preset("ag_lf_decoupling")
        runs = [int(dataset.run_number) for dataset in window._data_browser.get_all_datasets()]
        window._on_dataset_selected(runs[0])
        window._plot_workspace.set_active_view("fb_asymmetry")
        window._data_browser.select_runs(runs)
        window._on_fit()
        tab = window._fit_panel._global_tab
        window._fit_panel._tabs.setCurrentWidget(tab)
        return window

    def settle(self, window: MainWindow) -> None:
        tab = window._fit_panel._global_tab
        _process_events_for(milliseconds=150)
        model = CompositeModel(["LongitudinalFieldKT", "Constant"])
        tab._set_composite_model(
            model, seed_values={"A_1": "24", "Delta": "0.4", "B_L": "0", "A_bg": "0.3"}
        )
        for row, name in enumerate(model.param_names):
            tab._param_table.cellWidget(row, 2).setCurrentText(
                "File" if name == "B_L" else "Global"
            )
        tab._fit_range_min_spin.setValue(0.0)
        tab._fit_range_max_spin.setValue(10.0)
        tab._on_fit_range_spinbox_committed()
        tab._fit_btn.click()
        if not tab.wait_for_fit() or tab._results_card.tag_text() != "Batch ⚠":
            raise RuntimeError("The LF decoupling Batch fit did not record a series.")
        window._show_panel("fit")
        window.resizeDocks(
            [window._dock_data_browser, window._dock_fit], [340, 520], Qt.Orientation.Horizontal
        )
        plot = window._plot_panel
        _, _, y_min, y_max = plot.get_view_limits()
        plot.set_view_limits(0.0, 10.0, y_min, y_max)
        super().settle(window)
        window._dock_fit.widget().ensureWidgetVisible(tab._results_card)
        _process_events_for(milliseconds=50)


register(GlobalFitLfktScenario())
