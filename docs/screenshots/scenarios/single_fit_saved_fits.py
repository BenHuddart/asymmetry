"""Saved single fits and historical execution of one ZF generic run: the Saved fits row and the Compare window.

The ZF Gaussian-field (static Gaussian Kubo–Toyabe, Δ ≈ 0.39 μs⁻¹; Kubo &
Toyabe 1966, Blundell et al. Ch 5.2) is fitted three times on the Single tab
with the real engine: ``StaticGKT_ZF + Constant`` and ``Gaussian + Constant``
over 0.05–8 μs, then the Kubo–Toyabe again over 0.5–6 μs. The two full-window
fits have verified matching observations and objectives, so Compare ranks them; the narrow one saw
different data and is listed without a Δ. A Gaussian cannot recover to 1/3 after the Kubo–Toyabe dip near
t = √3/Δ ≈ 4.4 μs, so its residuals against the data carry that structure.

The Saved fits row and the Compare window are two windows, so the figure is
composed from the reopened project's Single tab on the left and its Compare
window on the right.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

from ._base import Scenario, _process_events_for, register


class SingleFitSavedFitsScenario(Scenario):
    name = "single_fit_saved_fits"
    description = "Current and historical saved fits of one generic run in Compare saved fits."
    size = (1500, 760)
    requires_fit = True

    def build(self) -> QWidget:
        from asymmetry.core.fitting.composite import CompositeModel
        from asymmetry.core.io.nexus_writer import write_nexus_v1
        from asymmetry.core.project import save_project
        from asymmetry.core.representation.base import FitSlot
        from asymmetry.core.simulate_presets import build_preset_runs
        from asymmetry.gui.mainwindow import MainWindow

        self._directory = TemporaryDirectory()
        directory = Path(self._directory.name)
        (run,) = build_preset_runs("ag_zf_kt")
        source = directory / "Gaussian-fields.nxs"
        write_nexus_v1(run, source)
        window = MainWindow()
        window.resize(1500, 920)
        window._load_files([str(source)])
        window._data_browser.select_runs({run.run_number})
        window._on_fit()
        _process_events_for(milliseconds=80)

        single_tab = window._fit_panel._single_tab
        kubo_toyabe = CompositeModel(["StaticGKT_ZF", "Constant"], operators=["+"])
        gaussian = CompositeModel(["Gaussian", "Constant"], operators=["+"])
        for model, (t_min, t_max) in (
            (gaussian, (0.05, 8.0)),
            (kubo_toyabe, (0.05, 8.0)),
            (kubo_toyabe, (0.5, 6.0)),
        ):
            # Set the model before committing the range to exercise in-place range updates.
            single_tab._set_composite_model(model)
            single_tab._fit_range_min_spin.setValue(t_min)
            single_tab._fit_range_max_spin.setValue(t_max)
            _process_events_for(milliseconds=40)
            single_tab._run_fit()
            single_tab.wait_for_fit()
            _process_events_for(milliseconds=40)

        representation = window._project_model.representation(
            run.run_number, window._active_representation_type()
        )
        fit_set = representation.fit_set(None)
        gaussian_fit, full_fit, short_fit = fit_set.fits
        assert gaussian_fit.data_key() == full_fit.data_key()
        assert short_fit.data_key() != full_fit.data_key()

        historical = FitSlot.from_dict(full_fit.to_dict())
        historical.fit_id = "historical-execution"
        historical.label = "Historical execution"
        historical.result["computation_revision"] = None
        fit_set.fits.append(historical)
        assert historical.data_key() is None

        project = directory / "Saved fits.asymp"
        save_project(window.collect_project_state(), project)
        window._clear_dirty()
        window.close()
        window.deleteLater()
        window = MainWindow()
        window.resize(1500, 920)
        window.show()
        assert window._open_project_file(str(project))
        _process_events_for(milliseconds=80)
        single_tab = window._fit_panel._single_tab
        assert window._saved_fit_catalogue().open_id == short_fit.fit_id
        assert single_tab.fit_window() == short_fit.fit_range
        assert single_tab._saved_fit_hint.isHidden()

        single_tab._compare_fits_action.trigger()
        compare = window._saved_fit_compare_window
        compare.panel.set_a(full_fit.fit_id)
        compare.panel.set_b(gaussian_fit.fit_id)
        for _ in range(100):
            _process_events_for(milliseconds=30)
            if len(compare._curves) >= 2:
                break

        container = QWidget()
        container.setStyleSheet(window.styleSheet())
        layout = QHBoxLayout(container)
        layout.setContentsMargins(8, 8, 8, 8)
        tab_shot = QLabel()
        # From the dock, whose background shows behind the tab's footer.
        origin = single_tab.mapTo(window._dock_fit, QPoint(0, 0))
        tab_shot.setPixmap(window._dock_fit.grab(QRect(origin, single_tab.size())))
        tab_shot.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(tab_shot, 0)
        compare.setParent(container, Qt.WindowType.Widget)
        layout.addWidget(compare, 1)
        self._main_window = window
        return container

    def teardown(self, widget: QWidget) -> None:
        self._main_window._dirty = False
        self._main_window.close()
        self._main_window.deleteLater()
        self._directory.cleanup()
        super().teardown(widget)


register(SingleFitSavedFitsScenario())
