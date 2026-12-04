"""Run-metadata logbook view backed by the synthetic EuO temperature scan.

The data browser doubles as the logbook in the Asymmetry GUI — there is
no separate logbook panel — so this scenario foregrounds the data browser
populated with the six-temperature synthetic EuO scan, sorted by T (K), with
illustrative ``Steering current (A)`` and ``Angle (°)`` custom columns scrolled
into view while the ``Run`` column stays pinned on the left.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from ..data import make_euo_tf_tscan
from ._base import Scenario, _process_events_for, register

_SYNTHETIC_STEERING_A = {
    3001: "0.00",
    3002: "0.20",
    3003: "0.40",
    3004: "0.60",
    3005: "0.80",
    3006: "1.00",
}
_SYNTHETIC_ANGLES_DEG = {
    3001: "0",
    3002: "15",
    3003: "30",
    3004: "45",
    3005: "60",
    3006: "90",
}


class LogbookViewScenario(Scenario):
    name = "logbook_view"
    description = (
        "Data-browser logbook view of an EuO temperature scan sorted by T (K) with "
        "custom columns scrolled into view beside the pinned Run column."
    )
    size = (1180, 640)

    def build(self) -> QWidget:
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        # Hide the Fit/Parameters inspector deck and the log pane: this page
        # is about the logbook metadata, not fitting, and reclaiming their
        # space lets the data browser dominate the frame instead of a large
        # empty plot flanked by an unrelated fit form.
        window._dock_fit.hide()
        window._dock_fourier.hide()
        window._dock_fit_parameters.hide()
        window._dock_log.hide()
        browser = window._data_browser
        for dataset in make_euo_tf_tscan():
            browser.add_dataset(dataset)
        steering_col = browser.add_custom_column("Steering current (A)")
        angle_col = browser.add_angle_column()
        assert steering_col is not None and angle_col is not None
        for dataset in browser.get_all_datasets():
            rn = int(dataset.run_number)
            browser._set_custom_column_value(dataset, steering_col.id, _SYNTHETIC_STEERING_A[rn])
            browser._set_custom_column_value(dataset, angle_col.id, _SYNTHETIC_ANGLES_DEG[rn])
        # Sort by temperature column (index 2) so the scan reads top-to-bottom.
        browser._current_sort_column = 2
        browser._current_sort_order = Qt.SortOrder.AscendingOrder
        browser._sort_table(rebuild=True)
        # Select the 65 K run through the real pathway so the central plot
        # shows actual data — a blank 0–1 axis reads as a broken session.
        # 3003 rather than the 30 K run: ν(30 K) ≈ 22 MHz aliases into a
        # braided moiré at the full 6.3 µs view, while the slower 65 K
        # precession renders as a legible decaying signal at this zoom.
        # select_runs performs a true browser-table selection (row highlight
        # + selection count); _on_dataset_selected is the same MainWindow
        # slot the browser's own signal drives, and binds the run to the plot.
        browser.select_runs([3003])
        window._on_dataset_selected(3003)
        return window

    def settle(self, widget: QWidget) -> None:
        # MainWindow re-applies its own default dock widths from a
        # QTimer.singleShot(0, ...) queued on its first showEvent (see
        # MainWindow._apply_default_dock_sizes / showEvent) — a resize
        # issued in build(), before the window is shown, or even here before
        # that deferred call has run, is silently clobbered once it fires.
        # Pump the event loop first so MainWindow's own pass completes, then
        # size the browser dock to a laptop-realistic width so the extra
        # columns scroll horizontally behind the pinned Run column.
        _process_events_for(milliseconds=50)
        widget.resizeDocks([widget._dock_data_browser], [452], Qt.Orientation.Horizontal)
        _process_events_for(milliseconds=50)
        widget._data_browser._scroll_to_last_column()
        super().settle(widget)


register(LogbookViewScenario())
