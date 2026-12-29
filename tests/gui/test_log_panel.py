"""Tests for log entry retention, keyboard navigation and viewport following."""

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from asymmetry.gui.panels.log_panel import LogPanel

pytestmark = [pytest.mark.gui, pytest.mark.styled]


def test_log_panel_appends_message(qapp: QApplication) -> None:
    panel = LogPanel()
    panel.log("hello world")
    text = panel._text.toPlainText()
    assert "hello world" in text


def test_log_panel_follows_only_at_latest(qapp: QApplication) -> None:
    panel = LogPanel()
    panel.resize(600, 140)
    panel.show()
    qapp.processEvents()
    scroll = panel._text.verticalScrollBar()

    for index in range(200):
        panel.log(f"entry {index}")
    assert scroll.value() == scroll.maximum() > 0

    scroll.setValue(scroll.minimum())
    panel.log("new entry while reading")
    assert scroll.value() == scroll.minimum()
    latest = next(
        button for button in panel.findChildren(QPushButton) if button.text() == "↓ Latest"
    )
    assert latest.isVisible()

    qapp.processEvents()
    QTest.mouseClick(latest, Qt.MouseButton.LeftButton)
    assert scroll.value() == scroll.maximum()
    assert not latest.isVisible()
    panel.log("new entry while following")
    assert scroll.value() == scroll.maximum()

    scroll.setValue(scroll.minimum())
    panel.clear()
    assert not latest.isVisible()


def test_log_panel_keyboard_navigation_and_selection(qapp: QApplication) -> None:
    panel = LogPanel()
    panel.resize(600, 140)
    panel.show()
    panel._text.setFocus()
    qapp.processEvents()
    for index in range(200):
        panel.log(f"entry {index}")

    text = panel._text
    scroll = text.verticalScrollBar()
    control = Qt.KeyboardModifier.ControlModifier
    shift = Qt.KeyboardModifier.ShiftModifier
    try:
        scroll.setValue(scroll.minimum())
        QTest.keyClick(text, Qt.Key.Key_End, control)
        assert text.textCursor().atEnd()
        assert scroll.value() == scroll.maximum()
        QTest.keyClick(text, Qt.Key.Key_Home, control)
        assert text.textCursor().atStart()
        assert scroll.value() == scroll.minimum()

        QTest.keyClick(text, Qt.Key.Key_End, control | shift)
        assert text.textCursor().selectedText().endswith("entry 199")
        QTest.keyClick(text, Qt.Key.Key_Home, control)
        QTest.keyClick(text, Qt.Key.Key_Down, shift)
        selected = text.textCursor().selectedText()
    finally:
        QTest.keyRelease(text, Qt.Key.Key_Shift)
        QTest.keyRelease(text, Qt.Key.Key_Control)
    assert qapp.keyboardModifiers() == Qt.KeyboardModifier.NoModifier
    assert "entry 0" in selected
    position = scroll.value()
    panel.log("new entry while selecting")
    assert text.textCursor().selectedText() == selected
    assert scroll.value() == position


def test_log_panel_preserves_visible_entry_when_oldest_entry_expires(qapp: QApplication) -> None:
    panel = LogPanel()
    panel.resize(600, 120)
    panel.show()
    qapp.processEvents()
    text = panel._text
    text.document().setMaximumBlockCount(30)
    for index in range(30):
        panel.log(f"entry {index}")

    scroll = text.verticalScrollBar()
    scroll.setValue(scroll.maximum() // 2)
    anchor = text.cursorForPosition(QPoint())
    visible_entry = anchor.block().text()
    offset = text.cursorRect(anchor).top()
    panel.log("entry 30")

    preserved = text.cursorForPosition(QPoint())
    assert preserved.block().text() == visible_entry
    assert text.cursorRect(preserved).top() == offset


def test_log_panel_caps_block_count_on_unbounded_growth(qapp: QApplication) -> None:
    """A long-running session logging thousands of lines must not grow the
    document without bound — QTextDocument's maximumBlockCount ring-buffers
    it (see log_panel._MAX_LOG_BLOCKS)."""
    from asymmetry.gui.panels.log_panel import _MAX_LOG_BLOCKS

    panel = LogPanel()
    for i in range(6000):
        panel.log(f"line {i}")
    assert panel._text.document().blockCount() <= _MAX_LOG_BLOCKS
    # The most recent entry survives the trim; early entries are dropped.
    assert "line 5999" in panel._text.toPlainText()
    assert "line 0" not in panel._text.toPlainText()
