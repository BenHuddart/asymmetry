"""The bar above the Data Browser's run table."""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QMenu, QWidget

from asymmetry.gui.styles.widgets import make_menu_button


class BrowserBar(QWidget):
    """Controls that act on the whole table; the panel fills :attr:`column_menu`."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.column_menu = QMenu(self)
        self.column_menu.setToolTipsVisible(True)
        self.column_button = make_menu_button(
            "+ Column", "Add a column to fill in yourself", self.column_menu
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 3, 4, 3)
        layout.setSpacing(4)
        layout.addStretch(1)
        layout.addWidget(self.column_button)
