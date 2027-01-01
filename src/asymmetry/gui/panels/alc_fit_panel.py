"""The Fit dock's integral-scan page: choose the window and build the scan."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from asymmetry.gui.styles.fonts import mono_font
from asymmetry.gui.styles.metrics import field_width_for
from asymmetry.gui.styles.widgets import build_primary_button_qss
from asymmetry.gui.widgets.action_footer import ActionFooter
from asymmetry.gui.widgets.inspector_page import InspectorPage
from asymmetry.gui.widgets.no_scroll_spin import NoScrollDoubleSpinBox
from asymmetry.gui.widgets.panel_section import PanelSection


class ALCFitPanel(QWidget):
    """Build controls for an integral-asymmetry field scan (ALC mode).

    The integration window IS the time-spectrum fit-range, mirroring the regular
    fitting machinery: the user can drag the shaded range on the plot, or set it
    precisely with the spinboxes here (the two stay in sync). Editing a spinbox
    emits :attr:`fit_range_edit_committed`; *Build Scan* emits
    :attr:`build_requested` and *New Scan* :attr:`new_scan_requested`.
    """

    build_requested = Signal()
    new_scan_requested = Signal()
    #: (x_min, x_max) committed from the spinboxes — pushed to the plot fit-range.
    fit_range_edit_committed = Signal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        page = InspectorPage(self)
        layout = page.content

        title = QLabel("Integral scan (ALC)")
        title.setStyleSheet("font-weight: 600;")
        layout.addWidget(title)

        intro = QLabel(
            "Integrate the asymmetry over the window for each selected run to "
            "build a field scan (ALC / repolarisation / QLCR)."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        window_section = PanelSection(
            "Integration window",
            hint="Drag the shaded range on the time plot, or set it here.",
        )
        range_row = QHBoxLayout()
        range_row.setContentsMargins(6, 4, 6, 4)
        range_row.setSpacing(4)
        self._min_spin = self._make_time_spin()
        mid_label = QLabel("≤ <i>t</i> ≤")
        mid_label.setTextFormat(Qt.TextFormat.RichText)
        self._max_spin = self._make_time_spin()
        range_row.addWidget(self._min_spin)
        range_row.addWidget(mid_label)
        range_row.addWidget(self._max_spin)
        range_row.addWidget(QLabel("µs"))
        range_row.addStretch()
        window_section.addLayout(range_row)
        layout.addWidget(window_section)

        self._min_spin.editingFinished.connect(self._on_spin_committed)
        self._max_spin.editingFinished.connect(self._on_spin_committed)

        self._rf_difference_check = QCheckBox("RF resonance (Green − Red)")
        self._rf_difference_check.setToolTip(
            "Build the RF-µSR observable: integrate the (Green − Red) period "
            "difference per run (Green = RF-off, Red = RF-on), giving the "
            "resonance curve vs field. Requires two-period (red/green) runs."
        )
        layout.addWidget(self._rf_difference_check)

        layout.addStretch()

        self._build_btn = QPushButton("Build Scan")
        self._build_btn.setStyleSheet(build_primary_button_qss())
        self._build_btn.setToolTip("Build the active scan again from the selected runs.")
        self._build_btn.clicked.connect(self.build_requested.emit)
        self._new_btn = QPushButton("New Scan")
        self._new_btn.setToolTip(
            "Build another scan from the selected runs and keep the others. "
            "It starts with the active scan's baseline and peak settings."
        )
        self._new_btn.clicked.connect(self.new_scan_requested.emit)
        self._footer = ActionFooter()
        self._footer.add_compact_row(self._build_btn, self._new_btn)
        page.pin(self._footer)

    def set_scan_summary(self, text: str, tooltip: str) -> None:
        """Repeat under the buttons what the active scan holds."""
        self._footer.set_status(text, tooltip)

    def rf_difference_enabled(self) -> bool:
        """Return True when the scan should be built as a (Green − Red) RF scan."""
        return self._rf_difference_check.isChecked()

    @staticmethod
    def _make_time_spin() -> QDoubleSpinBox:
        """A µs fit-range spinbox configured like the regular fit panel's."""
        spin = NoScrollDoubleSpinBox()
        spin.setDecimals(3)
        spin.setRange(-1000.0, 1000.0)
        spin.setSingleStep(0.1)
        spin.setFont(mono_font())
        spin.setMinimumWidth(field_width_for(8, spin))
        spin.setEnabled(False)
        return spin

    def set_fit_range_display(self, x_min: float | None, x_max: float | None) -> None:
        """Update the spinboxes from the plot fit-range without re-emitting.

        Mirrors ``SingleFitTab.set_fit_range_display``; the spinboxes are
        disabled until the plot has a fit-range.
        """
        have_range = x_min is not None and x_max is not None
        self._min_spin.setEnabled(have_range)
        self._max_spin.setEnabled(have_range)
        if not have_range:
            return
        with QSignalBlocker(self._min_spin):
            self._min_spin.setValue(float(x_min))
        with QSignalBlocker(self._max_spin):
            self._max_spin.setValue(float(x_max))

    def _on_spin_committed(self) -> None:
        self.fit_range_edit_committed.emit(self._min_spin.value(), self._max_spin.value())
