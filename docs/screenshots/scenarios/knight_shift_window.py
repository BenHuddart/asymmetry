"""Fit the gallery's two-site orientation scan and capture the Knight shift window."""

from __future__ import annotations

from PySide6.QtWidgets import QSplitter, QWidget

from ._base import Scenario, pump_until, register


class KnightShiftWindowScenario(Scenario):
    name = "knight_shift_window"
    description = "Knight shift analysis after fitting the twelve-run preset from the File menu."
    size = (1040, 1230)
    requires_fit = True

    def build(self) -> QWidget:
        from asymmetry.core.fitting.composite import CompositeModel
        from asymmetry.gui.mainwindow import MainWindow

        main = MainWindow()
        main._on_generate_preset("knight_shift_angle")
        browser = main._data_browser
        datasets = browser.all_datasets()
        angle_column = browser.add_angle_column()
        for dataset in datasets:
            title = dataset.metadata["title"]
            angle = title.rpartition(", ")[2].removesuffix("°")
            browser._set_custom_column_value(dataset, angle_column.id, angle)
        group = browser.create_data_group(
            [int(dataset.run_number) for dataset in datasets], name="Two-site angle scan"
        )
        main._on_fit_group_requested(group)

        batch = main._fit_panel._global_tab
        model = CompositeModel.from_expression(
            "Oscillatory * Exponential + Oscillatory * Exponential"
        )
        batch._set_composite_model(model)
        starts = {
            "A_1": 16.0,
            "frequency_1": 27.21,
            "phase_1": 0.0,
            "Lambda_2": 0.03,
            "A_3": 8.0,
            "frequency_3": 27.22,
            "phase_3": 0.0,
            "Lambda_4": 0.30,
        }
        table = batch._param_table
        for row, name in enumerate(model.param_names):
            local = name in {"frequency_1", "frequency_3"}
            table.item(row, 1).setText(str(starts[name]))
            table.cellWidget(row, 2).setCurrentText("Local" if local else "Fixed")
            if local:
                table.item(row, 3).setText("27")
                table.item(row, 4).setText("27.5")
        batch._fit_range_min_spin.setValue(0)
        batch._fit_range_max_spin.setValue(9)
        batch.set_batch_seeding_mode("as_provided")
        batch._fit_btn.click()
        assert batch.wait_for_fit(), "The two-site batch fit did not finish"

        main._on_show_group_series_requested(group)
        trend = main._fit_parameters_panel
        trend._x_combo.setCurrentIndex(trend._x_combo.findData(angle_column.id))
        main._on_knight_shift_analysis()
        window = main._knight_shift_window
        assert len(window._snapshot.points) == 12
        window._unit_combo.setCurrentText("percent")
        window._fit_btn.click()
        pump_until(lambda: not window._joint_running)
        joint = window._state.joint
        assert joint is not None and joint.converged, "The joint K(θ) fit did not converge"

        splitter = window.centralWidget().findChild(QSplitter)
        assert splitter is not None
        splitter.setSizes([365, self.size[0] - 365])
        window._suggest_section.setExpanded(True)
        window._suggest_btn.click()
        assert window._last_suggestion is not None
        return window

    def teardown(self, widget: QWidget) -> None:
        main = widget.parentWidget()
        super().teardown(widget)
        main._clear_dirty()
        main.close()
        main.deleteLater()


register(KnightShiftWindowScenario())
