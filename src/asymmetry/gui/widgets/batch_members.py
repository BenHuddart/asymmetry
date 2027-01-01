"""A batch's members: the one-line summary on the page and the dialog behind it."""

from __future__ import annotations

import html
from collections.abc import Collection, Mapping, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from asymmetry.gui.styles import metrics, tokens
from asymmetry.gui.styles.typography import footer_font
from asymmetry.gui.styles.widgets import build_segmented_button_qss
from asymmetry.gui.widgets.elided_label import ElidedLabel
from asymmetry.gui.widgets.panel_section import PanelSection


class BatchMembersSection(PanelSection):
    """Say how many runs a batch fits, leaves out or cannot use."""

    choose_requested = Signal()

    def __init__(self) -> None:
        super().__init__("Batch members")
        # Elided to the room the heading leaves, so a long name never widens the page.
        self.group = ElidedLabel()
        self.group.setTextFormat(Qt.TextFormat.PlainText)
        self.group.setFont(footer_font())
        self.group.set_pen_color(tokens.TEXT_MUTED)
        self.group.hide()
        self._header_row.layout().addWidget(self.group)
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.summary = ElidedLabel()
        self.choose_button = QPushButton("Choose…")
        self.choose_button.setStyleSheet(build_segmented_button_qss())
        self.choose_button.setToolTip("Choose which of these runs this series fits.")
        self.choose_button.clicked.connect(self.choose_requested)
        layout.addWidget(self.summary, 1)
        layout.addWidget(self.choose_button)
        self.addWidget(row)

    def show_counts(self, *, included: int, excluded: int, unavailable: Mapping[int, str]) -> None:
        """Summarise the members; *unavailable* maps a run to why it cannot be fitted."""
        parts = [f"{included} included"]
        if excluded:
            parts.append(f"{excluded} excluded")
        if unavailable:
            parts.append(f"{len(unavailable)} unavailable")
        text = ", ".join(parts)
        self.summary.setText(text)
        reasons = [f"{run}: {reason}" for run, reason in unavailable.items()]
        self.summary.set_hover_text("\n".join([text, *reasons]) if reasons else "")

    def show_group(self, name: str | None) -> None:
        """Name the data group being fitted beside the heading."""
        self.group.setText(name or "")
        self.group.set_hover_text(
            f"<span>Fitting group: {html.escape(name)}</span>" if name else ""
        )
        self.group.setVisible(name is not None)


class MemberChooser(QDialog):
    """Tick the runs a batch fits; runs that cannot be fitted show their reason."""

    def __init__(
        self,
        members: Sequence[tuple[int, str]],
        excluded: Collection[int],
        unavailable: Mapping[int, str],
        *,
        group: str | None,
        parent: QWidget,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Choose batch members")
        self.setMinimumWidth(metrics.char_width(48))
        layout = QVBoxLayout(self)
        intro = "Untick a run to leave it out of this series."
        if group:
            intro += f" It stays in the group {group}."
        label = QLabel(intro)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        layout.addWidget(label)

        self._list = QListWidget()
        self._list.setWordWrap(True)
        self._list.setSpacing(2)
        self._items: dict[int, QListWidgetItem] = {}
        for run, text in members:
            item = QListWidgetItem(text, self._list)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            self._items[run] = item
        for run, reason in unavailable.items():
            item = QListWidgetItem(f"{run}: {reason}", self._list)
            item.setFlags(Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            item.setToolTip(reason)
        self.set_excluded(excluded)
        layout.addWidget(self._list, 1)

        everything = QPushButton("Select all")
        everything.clicked.connect(lambda: self.set_excluded(()))
        nothing = QPushButton("Select none")
        nothing.clicked.connect(lambda: self.set_excluded(self._items))
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        row = QHBoxLayout()
        row.addWidget(everything)
        row.addWidget(nothing)
        row.addStretch(1)
        row.addWidget(buttons)
        layout.addLayout(row)

    def set_excluded(self, runs: Collection[int]) -> None:
        """Untick *runs* and tick every other run that can be fitted."""
        for run, item in self._items.items():
            item.setCheckState(Qt.CheckState.Unchecked if run in runs else Qt.CheckState.Checked)

    def excluded(self) -> set[int]:
        """The fittable runs left unticked."""
        return {
            run for run, item in self._items.items() if item.checkState() != Qt.CheckState.Checked
        }

    def row_texts(self) -> list[str]:
        """Every row as shown, fittable runs first."""
        return [self._list.item(row).text() for row in range(self._list.count())]
