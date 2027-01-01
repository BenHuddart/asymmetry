"""Log / message panel — displays status messages with timestamp and category tags."""

from __future__ import annotations

import html as _html
import logging
from datetime import datetime
from math import ceil

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtGui import QKeyEvent, QKeySequence
from PySide6.QtWidgets import QPushButton, QTextEdit, QVBoxLayout, QWidget

from asymmetry.gui.crash_log import session_log
from asymmetry.gui.styles import tokens
from asymmetry.gui.styles.typography import status_font

# Tag → text colour mapping (from BENCH tokens)
_TAG_COLOURS: dict[str, str] = {
    "load": tokens.ACCENT,
    "fit": tokens.OK,
}

#: Label and colour of entries that report a problem.
_LEVEL_LABELS: dict[int, tuple[str, str]] = {
    logging.WARNING: ("WARNING", tokens.WARN),
    logging.ERROR: ("ERROR", tokens.ERROR),
}

#: Ring-buffer cap on retained log lines (``QTextDocument`` blocks). Once the
#: document holds this many blocks, appending further entries drops the
#: oldest ones automatically. ``to_plain_text()`` (and any "save log" /
#: copy-from-panel feature) only ever sees the most recent
#: ``_MAX_LOG_BLOCKS`` entries — earlier history is gone, not just hidden.
_MAX_LOG_BLOCKS = 5000
_DEFAULT_VISIBLE_LINES = 6


def _label_span(label: str, colour: str) -> str:
    text = _html.escape(f"[{label}]")
    return f'<span style="color:{colour};font-weight:600;">{text}</span>&nbsp;&nbsp;'


class _LogText(QTextEdit):
    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 — Qt override
        super().keyPressEvent(event)
        key = QKeySequence.StandardKey
        scroll = self.verticalScrollBar()
        # Qt moves to the caret and leaves the document margin outside the viewport.
        if event.matches(key.MoveToStartOfDocument) or event.matches(key.SelectStartOfDocument):
            scroll.setValue(scroll.minimum())
        elif event.matches(key.MoveToEndOfDocument) or event.matches(key.SelectEndOfDocument):
            scroll.setValue(scroll.maximum())


class LogPanel(QWidget):
    """Scrollable log with per-category tag colouring.

    Capped to the most recent ``asymmetry.gui.panels.log_panel._MAX_LOG_BLOCKS`` entries via
    ``QTextDocument.setMaximumBlockCount`` so a long-running session's log
    cannot grow the widget (and the app's memory footprint) without bound.
    """

    #: Emitted with the running entry count (feeds the dock header's badge).
    entry_count_changed = Signal(int)
    #: Emitted with the ``logging`` level of each new entry.
    entry_logged = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._entry_count = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._text = _LogText()
        self._text.setObjectName("logText")
        self._text.setReadOnly(True)
        self._text.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self._text.setFont(status_font())
        self._text.document().setMaximumBlockCount(_MAX_LOG_BLOCKS)
        layout.addWidget(self._text)

        viewport = self._text.viewport()
        self._latest = QPushButton("↓ Latest", viewport)
        self._latest.hide()
        self._latest.clicked.connect(self._jump_to_latest)
        overlay = QVBoxLayout(viewport)
        overlay.setContentsMargins(0, 4, 4, 0)
        overlay.addWidget(self._latest, alignment=Qt.AlignmentFlag.AlignRight)
        overlay.addStretch()
        scroll = self._text.verticalScrollBar()
        scroll.valueChanged.connect(self._update_latest_visibility)
        scroll.rangeChanged.connect(self._update_latest_visibility)

    def sizeHint(self) -> QSize:  # noqa: N802 — Qt override
        hint = super().sizeHint()
        frame = self._text.contentsMargins()
        hint.setHeight(
            _DEFAULT_VISIBLE_LINES * self._text.fontMetrics().lineSpacing()
            + ceil(2 * self._text.document().documentMargin())
            + frame.top()
            + frame.bottom()
        )
        return hint

    def log(self, message: str, *, tag: str = "", level: int = logging.INFO) -> None:
        """Append a timestamped entry with its category *tag* and ``logging`` severity *level*."""
        message = str(message)
        session_log.log(level, "%s%s", f"[{tag.upper()}] " if tag else "", message)
        timestamp = datetime.now().strftime("%H:%M:%S")
        ts_html = f'<span style="color:{tokens.TEXT_MUTED};">{timestamp}</span>'
        tag_html = _label_span(*_LEVEL_LABELS[level]) if level in _LEVEL_LABELS else ""
        if tag:
            tag_html += _label_span(tag.upper(), _TAG_COLOURS.get(tag.lower(), tokens.TEXT_MUTED))
        msg_html = _html.escape(message)
        scroll = self._text.verticalScrollBar()
        following = scroll.value() == scroll.maximum()
        if not following:
            # Track the visible text when the bounded document drops an old block.
            anchor = self._text.cursorForPosition(QPoint())
            top = self._text.cursorRect(anchor).top()
        self._text.append(f"{ts_html}&nbsp;&nbsp;{tag_html}{msg_html}")
        if following:
            scroll.setValue(scroll.maximum())
        else:
            scroll.setValue(scroll.value() + self._text.cursorRect(anchor).top() - top)
        self._entry_count += 1
        self.entry_count_changed.emit(self._entry_count)
        self.entry_logged.emit(level)

    def warning(self, message: str, *, tag: str = "") -> None:
        """Log a problem that leaves a usable but reduced result."""
        self.log(message, tag=tag, level=logging.WARNING)

    def error(self, message: str, *, tag: str = "") -> None:
        """Log an operation that failed."""
        self.log(message, tag=tag, level=logging.ERROR)

    def _update_latest_visibility(self) -> None:
        scroll = self._text.verticalScrollBar()
        self._latest.setVisible(scroll.value() < scroll.maximum())

    def _jump_to_latest(self) -> None:
        self._text.setFocus()
        scroll = self._text.verticalScrollBar()
        scroll.setValue(scroll.maximum())

    def entry_count(self) -> int:
        """Return the number of entries logged since the last clear."""
        return self._entry_count

    def clear(self) -> None:
        """Clear all log entries."""
        self._text.clear()
        self._entry_count = 0
        self.entry_count_changed.emit(0)

    def to_plain_text(self) -> str:
        return self._text.toPlainText()
