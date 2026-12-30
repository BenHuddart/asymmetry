"""The integral scan's peak definitions, one named row per resonance."""

from __future__ import annotations

from itertools import count

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QHeaderView, QTableWidget, QTableWidgetItem, QWidget

#: Peak-row "Type" → core component name.
PEAK_COMPONENTS = {"Gaussian": "GaussianLCR", "Lorentzian": "LorentzianLCR"}

NAME_COLUMN = 4


class PeakTable(QTableWidget):
    """Editable peak rows whose names stay unique and never blank within the scan.

    A name identifies the same resonance in other scans, so it follows its row:
    removing another peak does not renumber it, and renaming leaves fits valid.
    """

    #: A type, centre, width or amplitude changed, so a peak fit no longer applies.
    definition_edited = Signal()
    renamed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(0, 5, parent)
        self.setHorizontalHeaderLabels(["Type", "B0 (G)", "B_wid (G)", "Amp (%)", "Name"])
        self.horizontalHeaderItem(2).setToolTip(
            "Lorentzian HWHM (half width at half maximum) or Gaussian σ (standard deviation). "
            "The fit readout reports FWHM (full width at half maximum)."
        )
        self.horizontalHeaderItem(NAME_COLUMN).setToolTip(
            "Double-click to rename. Give the same resonance the same name in every scan. "
            "A blank name, or one already used in this scan, is not accepted."
        )
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(NAME_COLUMN, QHeaderView.ResizeMode.Stretch)
        header.moveSection(NAME_COLUMN, 0)
        self.verticalHeader().hide()
        self.itemChanged.connect(self._on_item_changed)

    def add_peak(self, peak_type: str, values: list[str], name: str = "") -> None:
        """Append a peak from its B0, B_wid and Amp cell texts, naming it if *name* is unusable."""
        if not self._usable(name):
            name = next(n for i in count(1) if self._usable(n := f"Peak {i}"))
        row = self.rowCount()
        self.insertRow(row)
        with QSignalBlocker(self):
            type_item = QTableWidgetItem(peak_type)
            type_item.setFlags(type_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.setItem(row, 0, type_item)
            for column, text in enumerate(values, start=1):
                self.setItem(row, column, QTableWidgetItem(text))
            name_item = QTableWidgetItem()
            self.setItem(row, NAME_COLUMN, name_item)
            self._store_name(name_item, name)

    def peak_name(self, row: int) -> str:
        """The accepted name of the peak in *row*."""
        return self.item(row, NAME_COLUMN).data(Qt.ItemDataRole.UserRole)

    def _usable(self, name: str) -> bool:
        return bool(name) and name not in map(self.peak_name, range(self.rowCount()))

    def _store_name(self, item: QTableWidgetItem, name: str) -> None:
        with QSignalBlocker(self):
            item.setText(name)
            item.setData(Qt.ItemDataRole.UserRole, name)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != NAME_COLUMN:
            self.definition_edited.emit()
            return
        name = item.text().strip()
        accepted = self._usable(name)
        self._store_name(item, name if accepted else self.peak_name(item.row()))
        if accepted:
            self.renamed.emit()
