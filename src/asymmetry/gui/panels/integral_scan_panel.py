"""The central integral-scan page: the scan plot above a time-domain preview strip."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from asymmetry.core.representation.naming import compact_run_range
from asymmetry.core.representation.series import FitSeries
from asymmetry.gui.export_paths import default_export_path, remember_export_path
from asymmetry.gui.panels.alc_panel import ALCScanView
from asymmetry.gui.panels.draggable_handles import nearest_handle
from asymmetry.gui.styles import tokens
from asymmetry.gui.styles.plots import draw_empty_state_message, draw_fit_range_span, style_axes
from asymmetry.gui.widgets.mpl_canvas import create_canvas
from asymmetry.gui.widgets.series_chip_strip import (
    SeriesChipSection,
    SeriesChipSpec,
    SeriesChipStrip,
)


class IntegralTimeStrip(QWidget):
    """Slim, collapsible time-domain strip carrying the integration window.

    In the integral-scan view the per-run time spectra leave the centre; this
    strip keeps the one interaction they hosted — dragging the shaded
    integration window — next to the scan plot. A committed drag emits
    :attr:`window_edited` (µs); the main window pushes it into the time plot
    panel (which stays the canonical fit-range owner) and echoes changes back
    via :meth:`set_window`, so the strip, the time plot, and the build panel's
    spinboxes can never disagree.
    """

    #: (t_min, t_max) committed by dragging a window edge, already normalised.
    window_edited = Signal(float, float)

    #: Cap on preview points — the strip is a context view, not the analysis
    #: surface, so heavy spectra are strided down before plotting.
    _MAX_PREVIEW_POINTS = 4000

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._time: NDArray[np.float64] | None = None
        self._asym: NDArray[np.float64] | None = None
        self._run_label = ""
        self._window: tuple[float | None, float | None] = (None, None)
        #: Active drag: 0 = min edge, 1 = max edge.
        self._drag_edge: int | None = None
        #: Edge index → drawn Line2D, rebuilt by each _render.
        self._edge_artists: dict[int, object] = {}
        #: A render was requested while the canvas was hidden (collapsed strip
        #: or inactive view); flushed when the canvas shows again.
        self._render_pending = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        header = QHBoxLayout()
        self._toggle_btn = QToolButton()
        self._toggle_btn.setArrowType(Qt.ArrowType.DownArrow)
        self._toggle_btn.setCheckable(True)
        self._toggle_btn.setChecked(True)
        self._toggle_btn.setAutoRaise(True)
        self._toggle_btn.setToolTip("Collapse/expand the time-spectrum preview.")
        self._toggle_btn.toggled.connect(self._on_toggled)
        header.addWidget(self._toggle_btn)
        title = QLabel("Integration window")
        title.setStyleSheet("font-weight: 600;")
        header.addWidget(title)
        self._window_label = QLabel("")
        self._window_label.setStyleSheet(f"color: {tokens.TEXT_MUTED};")
        header.addWidget(self._window_label)
        header.addStretch()
        layout.addLayout(header)

        self._figure, self._canvas = create_canvas(layout="constrained")
        self._canvas.setMinimumHeight(110)
        self._canvas.setMaximumHeight(160)
        self._ax = self._figure.add_subplot(111)
        self._canvas.mpl_connect("button_press_event", self._on_press)
        self._canvas.mpl_connect("motion_notify_event", self._on_motion)
        self._canvas.mpl_connect("button_release_event", self._on_release)
        layout.addWidget(self._canvas)
        self._render()

    def _on_toggled(self, checked: bool) -> None:
        """Collapse to just the header row (the window read-out stays visible)."""
        self._canvas.setVisible(checked)
        self._toggle_btn.setArrowType(
            Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
        )
        if checked and self._render_pending:
            self._render()

    def showEvent(self, event) -> None:  # noqa: N802 — Qt override
        """Flush a render skipped while the strip's canvas was hidden."""
        super().showEvent(event)
        if self._render_pending and self._canvas.isVisible():
            self._render()

    # --- data / window state --------------------------------------------------

    def show_dataset(self, time, asymmetry, label: str = "") -> None:
        """Show *time* vs *asymmetry* as the preview spectrum (strided if heavy)."""
        t = np.asarray(time, dtype=float)
        a = np.asarray(asymmetry, dtype=float)
        if t.size > self._MAX_PREVIEW_POINTS:
            step = t.size // self._MAX_PREVIEW_POINTS
            idx = np.arange(0, t.size, step)
            if idx[-1] != t.size - 1:
                idx = np.append(idx, t.size - 1)  # keep the spectrum's true end
            t, a = t[idx], a[idx]
        self._time, self._asym = t, a
        self._run_label = str(label)
        self._update_window_label()
        self._render()

    def clear(self) -> None:
        """Drop the preview spectrum (the window itself mirrors the plot panel)."""
        self._time = None
        self._asym = None
        self._run_label = ""
        self._update_window_label()
        self._render()

    def set_window(self, t_min: float | None, t_max: float | None) -> None:
        """Echo the canonical integration window into the strip (no re-emit).

        A no-op when unchanged: the time plot emits ``fit_range_changed`` on
        every motion event of its own fit-range drag, and this echo must not
        pay a full strip re-render per event.
        """
        window = (None, None) if t_min is None or t_max is None else (float(t_min), float(t_max))
        if window == self._window:
            return
        self._window = window
        self._update_window_label()
        if self._drag_edge is None:  # don't fight an in-flight drag
            self._render()

    def window(self) -> tuple[float | None, float | None]:
        """Return the currently displayed (t_min, t_max) window."""
        return self._window

    def _update_window_label(self) -> None:
        lo, hi = self._window
        if lo is not None and hi is not None:
            mn, mx = (lo, hi) if lo <= hi else (hi, lo)  # readable mid-drag too
            window_text = f"{mn:.4g} ≤ t ≤ {mx:.4g} µs"
        else:
            window_text = ""
        parts = [p for p in (self._run_label, window_text) if p]
        self._window_label.setText("   ·   ".join(parts))

    # --- window-edge drag -------------------------------------------------------

    def _on_press(self, event: object) -> None:
        lo, hi = self._window
        if event.inaxes is not self._ax or event.button != 1 or lo is None or hi is None:
            return
        handles = [(float(lo), 0), (float(hi), 1)]
        # 12 device px ≈ 6 logical px on a 2× display.
        self._drag_edge = nearest_handle(self._ax, handles, event.x, tolerance_px=12.0)

    def _on_motion(self, event: object) -> None:
        if self._drag_edge is None or event.inaxes is not self._ax or event.xdata is None:
            return
        x = float(event.xdata)
        lo, hi = self._window
        self._window = (x, hi) if self._drag_edge == 0 else (lo, x)
        self._update_window_label()
        line = self._edge_artists.get(self._drag_edge)
        if line is not None:
            line.set_xdata([x, x])
            self._canvas.draw_idle()
        else:
            self._render()

    def _on_release(self, event: object) -> None:
        # Only a left-button release ends the drag and commits the window; a
        # right/middle release mid-gesture (left still held) is ignored so it
        # cannot push a stray window into the canonical time plot.
        if self._drag_edge is None or getattr(event, "button", None) != 1:
            return
        self._drag_edge = None
        lo, hi = self._window
        if lo is None or hi is None:
            return
        mn, mx = (float(lo), float(hi)) if lo <= hi else (float(hi), float(lo))
        self._window = (mn, mx)
        self._update_window_label()
        self._render()  # restore the shaded span at the final edges
        self.window_edited.emit(mn, mx)

    # --- rendering ---------------------------------------------------------------

    def _render(self) -> None:
        if not self._canvas.isVisible():
            # Collapsed strip / inactive view: defer to the next show. State
            # (data, window, label) is already up to date, so nothing is lost.
            self._render_pending = True
            return
        self._render_pending = False
        self._ax.clear()
        self._edge_artists = {}
        if self._time is None or self._time.size == 0:
            draw_empty_state_message(self._ax, "Select a run to preview the integration window")
            self._canvas.draw_idle()
            return
        self._ax.plot(self._time, self._asym, ".", markersize=2, color=tokens.PLOT_LOW_COUNT)
        lo, hi = self._window
        if lo is not None and hi is not None:
            # Same styled span as the time plot's fit range — it IS that range.
            _span, left_line, right_line = draw_fit_range_span(self._ax, lo, hi)
            self._edge_artists = {0: left_line, 1: right_line}
        style_axes(self._ax)
        self._ax.set_xlabel("t (µs)", fontsize=8)
        self._ax.tick_params(labelsize=7)
        self._canvas.draw_idle()


class IntegralScanPanel(QWidget):
    """Central workspace page for the integral-scan (ALC) representation.

    A chip per retained scan sits at the top: the filled one is active, and
    clicking another activates it, and Shift+click overlays it.

    Hosts the scan view's plot section (the ALC curve with its view controls
    and draggable baseline/peak handles) above a slim, collapsible time strip
    carrying the draggable integration window. The scan view's analysis
    section (Baseline/Peaks/RF) stays in the Parameters dock; ALCScanView
    remains the single owner of all scan state and logic.
    """

    def __init__(self, scan_view: ALCScanView, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scan_view = scan_view
        self._time_strip = IntegralTimeStrip()
        self.scan_chips = SeriesChipStrip(
            self,
            gesture_hint="Click to make this the active scan · Shift+click to overlay it · "
            "Right-click to rename or delete it.",
        )
        self.scan_chips.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.addWidget(self.scan_chips)
        layout.addWidget(scan_view.plot_widget(), 1)
        layout.addWidget(self._time_strip)

    def time_strip(self) -> IntegralTimeStrip:
        """The integration-window strip (the main window wires and feeds it)."""
        return self._time_strip

    def show_scans(
        self, scans: list[FitSeries], active_id: str | None, colours: Mapping[str, str]
    ) -> None:
        """Offer *scans* as chips in creation order, with *active_id* filled.

        *colours* holds the plot colour of each scan drawn together with others.
        """
        chips = tuple(self._chip(scan, colours.get(scan.batch_id)) for scan in scans)
        self.scan_chips.set_sections([SeriesChipSection("Standalone", None, chips)])
        self.scan_chips.set_selection(active_id, set(colours))

    @staticmethod
    def _chip(scan: FitSeries, colour: str | None) -> SeriesChipSpec:
        name = scan.display_name(scan.batch_id)
        runs = scan.member_run_numbers
        return SeriesChipSpec(
            scan.batch_id,
            name,
            name,
            run_range=compact_run_range(runs),
            run_count=len(runs),
            phase_color=colour,
        )

    def clear(self) -> None:
        """Clear the scan and the strips (PlotWorkspacePanel.clear calls this)."""
        self.show_scans([], None, {})
        self._scan_view.clear()
        self._time_strip.clear()

    def export_current_plot(self) -> None:
        """Save the scan figure to an image file."""
        path, _selected = QFileDialog.getSaveFileName(
            self,
            "Export scan plot",
            default_export_path("alc_scan.png"),
            "PNG image (*.png);;PDF document (*.pdf);;SVG image (*.svg)",
        )
        if not path:
            return
        try:
            # savefig raises ValueError (not OSError) for an unsupported
            # extension typed into the free-text dialog field.
            self._scan_view.figure().savefig(path, dpi=200)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Export scan plot", f"Could not save the plot: {exc}")
            return
        remember_export_path(path)
