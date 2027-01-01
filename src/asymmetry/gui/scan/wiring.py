"""Signal connections between the integral-scan widgets and their controllers."""

from functools import partial


def connect_scan(window) -> None:
    """Connect *window*'s scan panels to its scan session, builder and fits."""
    window._alc_fit_panel.build_requested.connect(window._on_scan_requested)
    window._alc_fit_panel.new_scan_requested.connect(partial(window._on_scan_requested, new=True))
    window._integral_scan_panel.scan_chips.chip_clicked.connect(window._scan.press_chip)
    window._integral_scan_panel.scan_chips.chip_context_menu_requested.connect(
        window._scan.show_chip_menu
    )
    window._alc_scan_view.provenance_changed.connect(window._alc_fit_panel.set_scan_summary)
    window._alc_scan_view.peak_renamed.connect(window._scan.peaks_renamed)
    window._alc_fit_panel.fit_range_edit_committed.connect(window._on_fit_range_edit_committed)
    window._fit_panel.members_changed.connect(window._scan_fits.stop)
    window._data_browser.selection_changed.connect(window._scan_controller.selection_changed)
    window._data_browser.selection_changed.connect(window._scan_fits.stop)
    window._plot_panel.fit_range_changed.connect(window._scan_fits.stop)
    window._alc_fit_panel._rf_difference_check.toggled.connect(window._scan_fits.stop)
    window._alc_scan_view.fit_invalidated.connect(window._scan_fits.invalidate)
    window._alc_scan_view.fit_controls.button.clicked.connect(window._scan_fits.stop)
    window._alc_scan_view.options_changed.connect(window._scan.redraw)
    window._alc_scan_view.options_changed.connect(window._scan_trends.refresh)
    window._alc_scan_view.baseline_fit_requested.connect(window._on_fit_baseline)
    window._alc_scan_view.peaks_fit_requested.connect(window._on_fit_peaks)
    window._alc_scan_view.rf_fit_requested.connect(window._on_fit_rf)
    window._alc_scan_view.baseline_invalidated.connect(window._scan.invalidate_baseline)
    window._alc_scan_view.point_toggled.connect(window._scan.toggle_point)
    window._alc_scan_view.point_toggled.connect(window._scan_trends.refresh)
    window._alc_scan_view.baseline_invalidated.connect(window._scan_trends.refresh)
    window._alc_scan_view.fit_invalidated.connect(window._scan_trends.refresh)
    # Dragging the strip's window edges routes through the time plot panel,
    # which stays the canonical fit-range owner; fit_range_changed then
    # echoes back into the strip and the build panel's spinboxes.
    window._integral_time_strip.window_edited.connect(window._plot_panel.set_fit_range)
