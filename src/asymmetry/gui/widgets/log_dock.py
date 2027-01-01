"""The Log dock and the status-bar button that opens it and reports unread problems."""

from __future__ import annotations

import logging
from collections import Counter

from PySide6.QtWidgets import QDockWidget, QMainWindow, QPushButton

from asymmetry.gui.panels.log_panel import LogPanel
from asymmetry.gui.styles import tokens
from asymmetry.gui.styles.typography import status_font
from asymmetry.gui.widgets.dock_header import DockHeader

#: Severities that raise the alert, worst first: level, noun, text and fill colours.
_ALERTS = (
    (logging.ERROR, "error", tokens.ERROR, tokens.ERROR_BG),
    (logging.WARNING, "warning", tokens.WARN_BANNER_TEXT, tokens.WARN_BANNER_BG),
)


def _counted(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


class LogDock(QDockWidget):
    """Folded by default; entries logged while it is out of sight count as unread."""

    def __init__(self, panel: LogPanel, parent: QMainWindow) -> None:
        super().__init__("Log", parent)
        self._unread: Counter[int] = Counter()
        self.setWidget(panel)
        self.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable)
        header = DockHeader("LOG", self)
        self.setTitleBarWidget(header)
        panel.entry_count_changed.connect(lambda n: header.set_meta(f"{n} entries"))

        self.status_button = QPushButton()
        self.status_button.setFont(status_font())
        self.status_button.clicked.connect(self._toggle)
        panel.entry_logged.connect(self._on_entry_logged)
        self.visibilityChanged.connect(self._on_visibility_changed)
        self.hide()
        self._refresh_button()

    def discard_unread_information(self) -> None:
        """Forget ordinary unread entries; unread warnings and errors stay."""
        del self._unread[logging.INFO]
        self._refresh_button()

    def _toggle(self) -> None:
        self.setVisible(not self.isVisible())

    def _on_entry_logged(self, level: int) -> None:
        if not self.isVisible():
            self._unread[level] += 1
            self._refresh_button()

    def _on_visibility_changed(self, visible: bool) -> None:
        if visible:
            self._unread.clear()
        self._refresh_button()

    def _refresh_button(self) -> None:
        total = self._unread.total()
        problems = [
            (_counted(self._unread[level], noun), colour, fill)
            for level, noun, colour, fill in _ALERTS
            if self._unread[level]
        ]
        text = "Hide log" if self.isVisible() else "Show log"
        colour, fill = tokens.TEXT_MUTED, "transparent"
        if problems:
            worst, colour, fill = problems[0]
            text = f"⚠ {text} ({worst})"
        elif total:
            text = f"{text} ({total})"
        tip = "Show or hide the log of messages, warnings and errors."
        if total:
            detail = ", ".join(problem[0] for problem in problems) or "no warnings or errors"
            tip += f"\n{_counted(total, 'unread message')}: {detail}."
        self.status_button.setText(text)
        self.status_button.setToolTip(tip)
        self.status_button.setStyleSheet(
            f"QPushButton {{ color: {colour}; background: {fill}; padding: 0 6px;"
            " border: 1px solid transparent; border-radius: 3px; }"
            f"QPushButton:hover {{ background: {tokens.SURFACE_HI}; }}"
            f"QPushButton:focus {{ border-color: {tokens.ACCENT}; }}"
        )
