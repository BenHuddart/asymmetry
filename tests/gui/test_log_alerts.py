"""The folded log: severity of its entries and the status-bar button that reports them."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from asymmetry.gui.crash_log import session_log
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.panels.log_panel import LogPanel

pytestmark = [pytest.mark.gui, pytest.mark.styled]


@pytest.fixture
def window(qapp: QApplication):
    win = MainWindow()
    win.resize(1440, 815)
    win.show()
    qapp.processEvents()
    yield win
    win._clear_dirty()
    win.close()


def _button(window: MainWindow) -> str:
    return window._dock_log.status_button.text()


@pytest.mark.parametrize(
    ("level", "label"), [(logging.WARNING, "[WARNING]"), (logging.ERROR, "[ERROR]")]
)
def test_severity_is_shown_beside_the_category_and_kept_in_the_session_log(
    qapp: QApplication, monkeypatch, level: int, label: str
) -> None:
    recorded = []
    monkeypatch.setattr(session_log, "log", lambda level, *_args: recorded.append(level))
    panel = LogPanel()
    panel.log("ordinary", tag="load")
    panel.log("a problem", tag="load", level=level)
    ordinary, problem = panel.to_plain_text().splitlines()
    assert label not in ordinary
    assert label in problem and "[LOAD]" in problem
    assert recorded == [logging.INFO, level]


def test_log_is_folded_at_start_up_and_by_reset_layout(window: MainWindow) -> None:
    assert window._dock_log.isHidden()
    assert _button(window) == "Show log"
    window._on_show_log()
    window._reset_layout()
    assert window._dock_log.isHidden()
    assert _button(window) == "Show log"


def test_button_counts_unread_entries_and_names_the_worst_severity(window: MainWindow) -> None:
    log = window._log_panel.log
    log("one")
    log("two")
    assert _button(window) == "Show log (2)"
    log("careful", level=logging.WARNING)
    assert _button(window) == "⚠ Show log (1 warning)"
    log("broken", level=logging.ERROR)
    log("broken again", level=logging.ERROR)
    log("three")
    assert _button(window) == "⚠ Show log (2 errors)"
    assert "6 unread messages" in window._dock_log.status_button.toolTip()
    assert "1 warning" in window._dock_log.status_button.toolTip()


@pytest.mark.parametrize("route", ["button", "menu", "dock"])
def test_showing_the_log_by_any_route_clears_the_alert(
    window: MainWindow, qapp: QApplication, route: str
) -> None:
    window._log_panel.log("broken", level=logging.ERROR)
    button = window._dock_log.status_button
    if route == "button":
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    elif route == "menu":
        window._on_show_log()
    else:
        window._dock_log.show()
    qapp.processEvents()
    assert window._dock_log.isVisible()
    assert _button(window) == "Hide log"

    window._log_panel.log("read as it arrives", level=logging.ERROR)
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert window._dock_log.isHidden()
    assert _button(window) == "Show log"


def test_start_up_keeps_only_problems_unread(qapp: QApplication, monkeypatch) -> None:
    from asymmetry.core import plugins

    failure = SimpleNamespace(name="broken.py", error="synthetic failure")
    report = SimpleNamespace(
        sources=[failure], failures=[failure], summary=lambda: "1 source, 1 failed"
    )
    monkeypatch.setattr(plugins, "last_load_report", lambda: report)
    win = MainWindow()
    assert "1 source, 1 failed" in win._log_panel.to_plain_text()
    assert _button(win) == "⚠ Show log (1 error)"
    assert "1 unread message:" in win._dock_log.status_button.toolTip()
    win.close()


@pytest.mark.parametrize("operation", ["save", "open", "load"])
def test_failed_file_operations_raise_the_alert(
    window: MainWindow, monkeypatch, tmp_path, operation: str
) -> None:
    monkeypatch.setattr(QMessageBox, "critical", lambda *_args: None)
    broken = tmp_path / "broken.asymp"
    broken.write_text("{broken")
    if operation == "save":

        def refuse(*_args, **_kwargs):
            raise ValueError("synthetic failure")

        monkeypatch.setattr(window, "collect_project_state", refuse)
        window._write_project(str(tmp_path / "project.asymp"))
    elif operation == "open":
        window._open_project_file(str(broken))
    else:
        window._load_files([str(tmp_path / "missing.nxs")])
    assert "⚠ Show log (1 error)" == _button(window)


def test_log_opens_with_room_for_six_lines(window: MainWindow, qapp: QApplication) -> None:
    QTest.mouseClick(window._dock_log.status_button, Qt.MouseButton.LeftButton)
    for _ in range(6):
        qapp.processEvents()
    text = window._log_panel._text
    assert text.viewport().height() >= (
        6 * text.fontMetrics().lineSpacing() + 2 * text.document().documentMargin()
    )
