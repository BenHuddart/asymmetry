"""MaxEnt deadtime calibration with no positive counts in one detector window."""

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QScrollArea

from asymmetry.core.data.dataset import Histogram
from asymmetry.core.simulate import reduce_run_to_dataset

from ..data.calibration import calibration_control
from ._base import CaptureContext, Scenario, _grab_at_dpr, _optimize_png, pump_until, register
from .fourier_tf import _raise_inspector_tab


class MaxEntDeadtimeFailureScenario(Scenario):
    name = "maxent_deadtime_failure"
    description = "MaxEnt calibration identifies the first detector without positive counts."
    size = (1400, 900)
    requires_fit = True

    def capture(self, ctx: CaptureContext) -> Path:
        from asymmetry.gui.mainwindow import MainWindow

        run = calibration_control(relaxing=True).run
        run.grouping["good_frames"] = 1e6
        histogram = run.histograms[0]
        run.histograms.append(Histogram(np.zeros_like(histogram.counts), histogram.bin_width))
        dataset = reduce_run_to_dataset(run)
        window = MainWindow()
        panel = window._maxent_panel
        section = panel._calibration_section
        expanded = section.isExpanded()
        try:
            window.resize(*self.size)
            window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
            window.show()
            window._data_browser.add_dataset(dataset)
            window._data_browser.select_runs([dataset.run_number])
            window._on_fit()
            window._domain_buttons_by_token["maxent"].click()
            self.settle(window)
            _raise_inspector_tab(window, window._dock_fourier.windowTitle())
            window.resizeDocks([window._dock_fourier], [420], Qt.Orientation.Horizontal)
            section.setExpanded(True)
            panel._fit_deadtime_btn.click()
            pump_until(lambda: window._tasks.active_count == 0)
            message = panel._deadtime_label.text()
            if (
                not message.startswith(
                    "Deadtime fit failed for detector 3 because only 0 of 400 bins"
                )
                or panel._apply_deadtime_btn.isEnabled()
            ):
                raise RuntimeError(f"Expected an incomplete detector calibration, got {message!r}")

            panel.findChild(QScrollArea).ensureWidgetVisible(section)
            self.settle(window)
            output = ctx.output_dir / f"{self.name}.png"
            output.parent.mkdir(parents=True, exist_ok=True)
            if not _grab_at_dpr(section, ctx.device_pixel_ratio).save(str(output), "PNG"):
                raise RuntimeError("Could not save the MaxEnt calibration failure")
            _optimize_png(output)
            return output
        finally:
            section.setExpanded(expanded)
            self.teardown(window)


register(MaxEntDeadtimeFailureScenario())
