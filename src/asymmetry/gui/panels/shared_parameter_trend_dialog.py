"""Select the fitted Batch series and their common fitted parameter."""

from collections.abc import Mapping

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
)

from asymmetry.gui.utils.formatting import format_param_label


class SharedParameterTrendDialog(QDialog):
    def __init__(
        self,
        choices: Mapping[str, tuple[str, set[str]]],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("sharedParameterTrendDialog")
        self.setWindowTitle("Trend shared Batch parameter")
        self._choices = choices
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Batch series (check at least two)"))
        self._series = QListWidget(self)
        self._series.setObjectName("sharedTrendSeries")
        for key, (label, _parameters) in choices.items():
            item = QListWidgetItem(label, self._series)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
        layout.addWidget(self._series)

        form = QFormLayout()
        self._parameter = QComboBox(self)
        self._parameter.setObjectName("sharedTrendParameter")
        form.addRow("Shared parameter", self._parameter)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        layout.addWidget(buttons)
        self._accept_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._accept_button.setText("Create trend")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._series.itemChanged.connect(self._update_parameters)
        self._update_parameters()

    def series_ids(self) -> list[str]:
        return [
            item.data(Qt.ItemDataRole.UserRole)
            for row in range(self._series.count())
            if (item := self._series.item(row)).checkState() == Qt.CheckState.Checked
        ]

    def parameter(self) -> str:
        return self._parameter.currentData()

    def _update_parameters(self) -> None:
        selected = self.series_ids()
        common = (
            set.intersection(*(self._choices[key][1] for key in selected)) if selected else set()
        )
        previous = self._parameter.currentData()
        self._parameter.clear()
        for name in sorted(common):
            self._parameter.addItem(format_param_label(name), name)
        previous_index = self._parameter.findData(previous)
        if previous_index >= 0:
            self._parameter.setCurrentIndex(previous_index)
        self._accept_button.setEnabled(len(selected) >= 2 and bool(common))
