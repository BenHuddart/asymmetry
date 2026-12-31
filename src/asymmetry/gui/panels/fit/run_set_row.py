"""The Batch tab line that says which runs share a Per set parameter's value."""

from __future__ import annotations

from collections.abc import Mapping

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from asymmetry.core.fitting.run_sets import SET_AXES, group_runs
from asymmetry.gui.styles import tokens
from asymmetry.gui.widgets.flow_layout import FlowLayout
from asymmetry.gui.widgets.no_scroll_spin import NoScrollComboBox, NoScrollDoubleSpinBox


class RunSetRow(QWidget):
    """Choose the coordinate that defines the sets, and preview the sets it gives."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._run_sets: dict[int, int] = {}
        self._axis_combo = NoScrollComboBox()
        for key, axis in SET_AXES.items():
            self._axis_combo.addItem(axis.label, key)
        self._axis_combo.setToolTip("Runs with the same value of this share one fitted value.")
        self._tolerance_label = QLabel("within")
        self._tolerance_spin = NoScrollDoubleSpinBox()
        self._tolerance_spin.setRange(0.0, 1e6)
        self._tolerance_spin.setDecimals(3)
        self._tolerance_spin.setToolTip(
            "The most that the highest and lowest values in one set may differ.\n"
            "The values are those the Data Browser shows, logged or recorded."
        )
        controls = QWidget()
        flow = FlowLayout(controls)
        flow.setContentsMargins(0, 0, 0, 0)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        controls.setSizePolicy(policy)
        for widget in (
            QLabel("Per set: runs with the same"),
            self._axis_combo,
            self._tolerance_label,
            self._tolerance_spin,
        ):
            flow.addWidget(widget)
        self._summary = QLabel()
        self._summary.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(controls)
        layout.addWidget(self._summary)

        self._on_axis_changed()
        self._axis_combo.currentIndexChanged.connect(self._on_axis_changed)
        self._tolerance_spin.valueChanged.connect(self.changed)
        self.hide()

    def sets(self) -> dict[str, object]:
        """The recipe's ``sets`` block for the current choice."""
        return {"by": self._axis_combo.currentData(), "tolerance": self._tolerance_spin.value()}

    def set_sets(self, sets: Mapping[str, object] | None) -> None:
        """Show a recipe's ``sets`` block; ``None`` leaves the current choice."""
        if sets is None:
            return
        with QSignalBlocker(self):
            self._axis_combo.setCurrentIndex(self._axis_combo.findData(sets["by"]))
            self._tolerance_spin.setValue(sets["tolerance"])

    def run_sets(self) -> dict[int, int]:
        """The previewed sets as ``{run: set key}``; empty while nothing is shared."""
        return dict(self._run_sets)

    def preview(
        self, coordinates: Mapping[int, Mapping[str, float | None]], labels: Mapping[int, str]
    ) -> None:
        """Group the member runs and describe the sets, or say why they cannot be grouped."""
        try:
            self._run_sets = group_runs(**self.sets(), coordinates=coordinates, labels=labels)
        except ValueError as exc:
            self._run_sets = {}
            self._describe(f"{exc}.", "", warn=True)
            return
        members: dict[int, list[str]] = {}
        for run, key in self._run_sets.items():
            members.setdefault(key, []).append(labels[run])
        sizes = sorted({len(runs) for runs in members.values()})
        if not sizes or sizes[-1] == 1:
            self._describe("No two runs share a value.", "", warn=True)
            return
        count = f"{len(members)} set{'' if len(members) == 1 else 's'}"
        span = f"{sizes[0]}" if len(sizes) == 1 else f"{sizes[0]}–{sizes[-1]}"
        listing = "\n".join(
            f"Set {index}: {', '.join(runs)}" for index, runs in enumerate(members.values(), 1)
        )
        self._describe(f"{count} of {span} runs", listing, warn=False)

    def clear(self) -> None:
        """Hide the line when no parameter is shared within sets."""
        self._run_sets = {}
        self.hide()

    def _describe(self, text: str, tooltip: str, *, warn: bool) -> None:
        self._summary.setText(text)
        self._summary.setStyleSheet(f"color: {tokens.WARN if warn else tokens.TEXT_MUTED};")
        self._summary.setToolTip(tooltip)
        self.show()

    def _on_axis_changed(self, _index: int = 0) -> None:
        """Offer the new coordinate's own tolerance; a run number must match exactly."""
        axis = SET_AXES[self._axis_combo.currentData()]
        measured = bool(axis.unit)
        self._tolerance_label.setVisible(measured)
        self._tolerance_spin.setVisible(measured)
        with QSignalBlocker(self._tolerance_spin):
            self._tolerance_spin.setSuffix(f" {axis.unit}")
            self._tolerance_spin.setValue(axis.tolerance)
        self.changed.emit()
