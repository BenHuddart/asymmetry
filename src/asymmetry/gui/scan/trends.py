"""The Parameters dock while a scan is on show: its analysis, or trends across scans."""

from __future__ import annotations

from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from asymmetry.core.workflow.scan_trends import PEAK_TREND_KIND, scan_peak_trends
from asymmetry.gui.styles.widgets import build_segmented_button_qss


class ScanTrendPages(QWidget):
    """Switch the dock between the scan's analysis and the project's trend panel.

    Outside the Integral scan view the switch is hidden and the trend panel shows.
    """

    def __init__(self, window, stack, analysis_page: QWidget, trend_page: QWidget) -> None:
        super().__init__()
        self._window = window
        self._stack = stack
        self._analysis_page, self._trend_page = analysis_page, trend_page

        self._switch = QWidget()
        row = QHBoxLayout(self._switch)
        row.setContentsMargins(8, 4, 8, 0)
        self.analysis_button = QPushButton("Analysis")
        self.trends_button = QPushButton("Trends")
        self._pages = QButtonGroup(self)
        for button in (self.analysis_button, self.trends_button):
            button.setCheckable(True)
            button.setStyleSheet(build_segmented_button_qss())
            self._pages.addButton(button)
            row.addWidget(button)
        self.analysis_button.setChecked(True)
        row.addStretch(1)
        self.collect_button = QPushButton("Trend peaks")
        self.collect_button.setToolTip(
            "Plot each named peak's B0, FWHM and amplitude against temperature. "
            "Uses the scans drawn on the plot when others are overlaid, otherwise every scan "
            "with a current peak fit. Pressing it again replaces the trends of the same peaks."
        )
        row.addWidget(self.collect_button)
        self._switch.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._switch)
        layout.addWidget(stack, 1)
        self.trends_button.toggled.connect(self._on_page_changed)
        self.collect_button.clicked.connect(self.collect)

    def sync(self, *, scan_mode: bool) -> None:
        """Follow the workspace into or out of the Integral scan view."""
        if not scan_mode and not self._switch.isHidden():
            # Another view's trends read the saved scan, so save what was edited here.
            self._window._scan.save_to_series()
        self._switch.setVisible(scan_mode)
        analysis = scan_mode and self.analysis_button.isChecked()
        self._stack.setCurrentWidget(self._analysis_page if analysis else self._trend_page)

    def _on_page_changed(self) -> None:
        self.sync(scan_mode=True)
        self.refresh()

    def refresh(self) -> None:
        """Update which trends are out of date, while they are on show beside the scan."""
        if self._switch.isHidden() or not self.trends_button.isChecked():
            return
        self._window._scan.save_to_series()
        self._window._refresh_trend_panel(surface=False, preserve_selection=True)

    def collect(self) -> None:
        """Replace the peak trends with the scans' current fits, and show them."""
        window = self._window
        project = window._project_model
        window._scan.save_to_series()
        scans = window._scan.shown_scans()
        earlier = {
            series.extra["peak"]: series
            for series in project.batches.values()
            if series.extra.get("kind") == PEAK_TREND_KIND
        }
        try:
            trends, skipped = scan_peak_trends(
                scans,
                {scan.batch_id: scan.display_name(scan.batch_id) for scan in scans},
                lambda name: earlier[name].batch_id if name in earlier else window._next_batch_id(),
            )
        except ValueError as exc:
            window._alc_notify("Trend peaks", str(exc))
            return
        for trend in trends:
            if (previous := earlier.get(trend.extra["peak"])) is not None:
                trend.label = previous.label
                sources = previous.shared_trend_sources
                excluded = {sources[row].series_id for row in previous.trend_excluded_runs}
                trend.trend_excluded_runs = [
                    row
                    for row, source in trend.shared_trend_sources.items()
                    if source.series_id in excluded
                ]
            project.add_batch(trend)
        for reason in skipped:
            window._log_panel.warning(f"Trend peaks: left out {reason}.")
        self.trends_button.setChecked(True)
        window._refresh_trend_panel(select_batch_id=trends[0].batch_id)
        window._mark_dirty()
