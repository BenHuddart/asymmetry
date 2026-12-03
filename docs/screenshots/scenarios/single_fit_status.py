"""The status bar follows a fitted and an unfitted synthetic ZF run."""

from __future__ import annotations

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ..data import make_generic_zf_gkt
from ._base import Scenario, _process_events_for, register


class SingleFitStatusScenario(Scenario):
    name = "single_fit_status"
    description = "Permanent status bar for a fitted run and an unfitted run."
    size = (900, 58)
    requires_fit = True

    def build(self) -> QWidget:
        from asymmetry.core.fitting.composite import CompositeModel
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        window.resize(900, 680)
        window.show()
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        try:
            fitted = make_generic_zf_gkt()
            unfitted = make_generic_zf_gkt(seed=24)
            unfitted.metadata["run_number"] = fitted.run_number + 1
            for dataset in (fitted, unfitted):
                window._data_browser.add_dataset(dataset)

            window._data_browser.select_runs([fitted.run_number])
            single = window._fit_panel._single_tab
            single._set_composite_model(
                CompositeModel(["StaticGKT_ZF", "Constant"], operators=["+"])
            )
            single._run_fit()
            assert single.wait_for_fit()

            for dataset in (fitted, unfitted):
                window._data_browser.select_runs([dataset.run_number])
                window.statusBar().clearMessage()
                _process_events_for(milliseconds=25)
                assert bool(window._status_chi2_label.text()) == (dataset is fitted)
                row = QLabel()
                row.setPixmap(window.statusBar().grab())
                layout.addWidget(row)
        finally:
            window._clear_dirty()
            window.close()
            window.deleteLater()
        return panel


register(SingleFitStatusScenario())
