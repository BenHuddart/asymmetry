"""Maximum-entropy spectrum of a YBCO vortex-lattice TF μSR signal.

Companion to :mod:`docs.screenshots.scenarios.fourier_tf`: the *same*
vortex-state dataset reconstructed with the maximum-entropy method instead of
the FFT, for the side-by-side comparison in ``reference/fourier_analysis.rst``.

The scenario loads the YBCO vortex-lattice run, opens **Fit**, clicks
**MaxEnt** in the toolbar, and waits for the worker to finish. The screenshot
shows the retained spectrum and its cycle diagnostics. The scenario
then frames the reconstructed line (excluding the spectral-leakage spikes at
the transform boundary) and raises the **MaxEnt** inspector tab — the
reconstruction's own cycle/convergence controls, which are what the
embedding pages discuss — rather than the Fit tab, whose carried-over model
state is irrelevant to these pages.
"""

from __future__ import annotations

import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QScrollArea, QWidget

from ..data import make_ybco_vortex_lattice
from ..data.required_observations import with_unused_saturated_detector
from ._base import Scenario, _process_events_for, register
from .fourier_tf import _raise_inspector_tab


class MaxEntYbcoScenario(Scenario):
    name = "maxent_ybco"
    description = "MaxEnt reconstruction of a YBCO vortex-lattice TF μSR signal."
    size = (1500, 920)
    requires_fit = True  # MaxEnt uses the numba-backed solver (numpy < 2.3)
    show_time_domain = False

    def build(self) -> QWidget:
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        window.resizeDocks([window._dock_data_browser], [320], Qt.Orientation.Horizontal)

        dataset = with_unused_saturated_detector(make_ybco_vortex_lattice())
        window._data_browser.add_dataset(dataset)
        window._data_browser.select_runs([dataset.run_number])
        _process_events_for(milliseconds=120)

        window._on_fit()
        window._domain_buttons_by_token["maxent"].click()
        _process_events_for(milliseconds=120)

        # Capture the retained iterate and its stop status after refinement.
        run_number = int(dataset.run_number)
        window._maxent_panel._pulse_section.setExpanded(True)
        window._on_compute_maxent(50)
        self._wait_for_maxent(window, run_number, timeout_s=120)
        _process_events_for(milliseconds=250)

        if self.show_time_domain:
            panel = window._maxent_panel
            panel._show_reconstruction_check.click()
            panel._combine_reconstruction_check.click()
            assert window._plot_workspace.active_view() == "reconstruction"
            assert window._plot_panel._header_title_label.text() == (
                f"MaxEnt reconstruction — run {run_number} · 2 detector groups"
            )
            return window

        # The reconstructed spectrum's own transform-boundary bins carry sharp
        # spectral-leakage spikes (≈4x the physical line's height) right at
        # its extreme edges (~23.04 and ~31.17 MHz), so an Auto X / Auto Y
        # pair that frames the *full* data extent leaves the real
        # vortex-lattice line squashed into a quarter of the plot height.
        # Hold the X range inside those artifacts through the panel's real
        # X-range pathway (the same toolbar fields a user would type into) —
        # set_view_limits holds both axes and clears both Auto buttons — then
        # click Auto Y back on (the real button path, not a programmatic
        # setChecked, which would not trigger the re-render) so it reframes
        # from that narrower held window instead of the full extent.
        freq_panel = window._frequency_plot_panel
        freq_panel.set_view_limits(23.5, 30.5, 0.0, 1.0)
        freq_panel._auto_y_btn.click()
        _process_events_for(milliseconds=120)
        return window

    def settle(self, widget: QWidget) -> None:
        # Bring the MaxEnt tab of the inspector deck to the front so the
        # screenshot shows the reconstruction's own controls (cycle buttons,
        # convergence diagnostics) — the settings the embedding pages
        # actually discuss (the caption instructs "click Compute MaxEnt") —
        # not the Fit tab, whose carried-over model state ("Model carried —
        # not fitted for this run") is irrelevant to these pages. Done here,
        # not in build(): the deck's tab bar only exists once the window is
        # shown and laid out; see _raise_inspector_tab for why raise_() is
        # not enough.
        _process_events_for(milliseconds=100)
        _raise_inspector_tab(widget, widget._dock_fourier.windowTitle())
        super().settle(widget)
        panel = widget._maxent_panel
        control = (
            panel._combine_reconstruction_check
            if self.show_time_domain
            else panel._pulse_separation_edit
        )
        panel.findChild(QScrollArea).ensureWidgetVisible(control, 0, 120)
        _process_events_for(milliseconds=80)

    def _wait_for_maxent(self, window, run_number: int, timeout_s: int = 120) -> None:
        deadline = time.monotonic() + timeout_s
        while window._maxent_active and time.monotonic() < deadline:
            _process_events_for(milliseconds=100)
        if window._maxent_active or run_number not in window._maxent_result_by_run:
            raise RuntimeError("MaxEnt reconstruction did not finish before capture.")


register(MaxEntYbcoScenario())


class MaxEntTimeReconstructionScenario(MaxEntYbcoScenario):
    name = "maxent_time_reconstruction"
    description = "Combined MaxEnt time-domain reconstruction of a YBCO vortex-lattice run."
    show_time_domain = True


register(MaxEntTimeReconstructionScenario())
