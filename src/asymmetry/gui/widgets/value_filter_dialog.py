"""Choose which of a table column's values stay visible."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from asymmetry.gui.styles import metrics


class FilterDialog(QDialog):
    """Excel-style filter dialog with checkboxes for unique values."""

    def __init__(
        self,
        column_name: str,
        unique_values: list[str],
        current_selection: set[str] | None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"Filter - {column_name}")
        self.setMinimumWidth(metrics.char_width(40))
        self.setMinimumHeight(16 * metrics.row_height())

        self._checkboxes: list[QCheckBox] = []

        layout = QVBoxLayout(self)

        self._all_checkbox = QCheckBox("(Select All)")
        self._all_checkbox.setChecked(current_selection is None)
        self._all_checkbox.stateChanged.connect(self._on_all_changed)
        layout.addWidget(self._all_checkbox)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)
        scroll_layout.setContentsMargins(0, 0, 0, 0)

        for value in unique_values:
            checkbox = QCheckBox(value)
            checkbox.setChecked(current_selection is None or value in current_selection)
            checkbox.stateChanged.connect(self._on_checkbox_changed)
            self._checkboxes.append(checkbox)
            scroll_layout.addWidget(checkbox)

        scroll_layout.addStretch()
        scroll.setWidget(scroll_widget)
        layout.addWidget(scroll)

        button_layout = QHBoxLayout()
        button_layout.addStretch()

        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self.accept)
        button_layout.addWidget(ok_btn)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(cancel_btn)

        clear_btn = QPushButton("Clear Filter")
        clear_btn.clicked.connect(self._clear_filter)
        button_layout.addWidget(clear_btn)

        layout.addLayout(button_layout)

    def _on_all_changed(self, state: int) -> None:
        checked = state == Qt.CheckState.Checked.value
        for checkbox in self._checkboxes:
            checkbox.blockSignals(True)
            checkbox.setChecked(checked)
            checkbox.blockSignals(False)

    def _on_checkbox_changed(self) -> None:
        all_checked = all(cb.isChecked() for cb in self._checkboxes)
        none_checked = not any(cb.isChecked() for cb in self._checkboxes)

        self._all_checkbox.blockSignals(True)
        if all_checked:
            self._all_checkbox.setCheckState(Qt.CheckState.Checked)
        elif none_checked:
            self._all_checkbox.setCheckState(Qt.CheckState.Unchecked)
        else:
            self._all_checkbox.setCheckState(Qt.CheckState.PartiallyChecked)
        self._all_checkbox.blockSignals(False)

    def _clear_filter(self) -> None:
        self._all_checkbox.setChecked(True)
        self.done(QDialog.DialogCode.Accepted)

    def get_selected_values(self) -> set[str] | None:
        if all(cb.isChecked() for cb in self._checkboxes):
            return None
        return {checkbox.text() for checkbox in self._checkboxes if checkbox.isChecked()}
