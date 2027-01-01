"""The bar above the Data Browser's run table, and the line below it."""

from __future__ import annotations

import sys

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from asymmetry.gui.styles import tokens
from asymmetry.gui.styles.widgets import make_menu_button

#: Typing pauses this long before the table is filtered, because a filter that
#: hides a selected run redraws the plot.
_TYPING_PAUSE_MS = 250


class BrowserBar(QWidget):
    """Controls that act on the whole table; the panel fills :attr:`column_menu`."""

    #: The text changed and typing has paused, or Return was pressed.
    text_filter_changed = Signal()
    clear_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.filter_field = QLineEdit()
        self.filter_field.setPlaceholderText("Filter by run or title")
        self.filter_field.setToolTip("Show the runs whose number or title contains every word")
        self._typing_pause = QTimer(self)
        self._typing_pause.setSingleShot(True)
        self._typing_pause.setInterval(_TYPING_PAUSE_MS)
        self._typing_pause.timeout.connect(self.text_filter_changed)
        self.filter_field.textChanged.connect(lambda _text: self._typing_pause.start())
        self.filter_field.returnPressed.connect(self._apply_now)

        self.clear_button = QPushButton("Clear")
        self.clear_button.setToolTip("Remove the text filter and every column filter")
        self.clear_button.clicked.connect(self.clear_requested)
        self.clear_button.hide()

        self.column_menu = QMenu(self)
        self.column_menu.setToolTipsVisible(True)
        self.column_button = make_menu_button(
            "+ Column", "Add a column to fill in yourself", self.column_menu
        )
        # Its own padding would make the whole bar taller than the filter field.
        self.column_button.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 3, 4, 3)
        layout.setSpacing(4)
        layout.addWidget(self.filter_field, 1)
        layout.addWidget(self.clear_button)
        layout.addWidget(self.column_button)

    def _apply_now(self) -> None:
        self._typing_pause.stop()
        self.text_filter_changed.emit()

    def filter_words(self) -> list[str]:
        """Return the words that a run must contain, in lower case."""
        return self.filter_field.text().casefold().split()

    def clear_text(self) -> None:
        """Empty the filter field without announcing it."""
        self._typing_pause.stop()
        with QSignalBlocker(self.filter_field):
            self.filter_field.clear()


class BrowserFooter(QWidget):
    """One line that says what filters the table or, unfiltered, how to select runs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dataBrowserFooter")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet(
            f"#dataBrowserFooter {{ background-color: {tokens.SURFACE_ALT};"
            f" border-top: 1px solid {tokens.BORDER}; }}"
        )
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.addWidget(self.hint)

    def show_filters(self, names: list[str], *, shown: int, total: int) -> None:
        """Name the active filters and how many runs pass, or give the selection hint."""
        add_key = "⌘" if sys.platform == "darwin" else "Ctrl"
        self.hint.setText(
            f"Showing {shown} of {total} runs, filtered by {', '.join(names)}"
            if names
            else f"{add_key}-click adds · shift-click ranges"
        )
        color, weight = (tokens.ACCENT, 600) if names else (tokens.TEXT_MUTED, 400)
        self.hint.setStyleSheet(
            f"QLabel {{ background: transparent; color: {color};"
            f" font-size: 10px; font-weight: {weight}; }}"
        )
