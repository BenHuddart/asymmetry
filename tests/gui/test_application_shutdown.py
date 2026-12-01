"""Real-process application teardown must finish while Qt is still running."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.gui


@pytest.mark.parametrize("mode", ["normal", "smoke", "cancel"])
def test_application_destroys_shell_before_return(tmp_path, mode):
    script = """
import atexit
import sys
from pathlib import Path
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid
from asymmetry.gui import app, shell
from asymmetry.gui.utils import app_data

test_dir = Path(sys.argv[2])
app_data.app_data_dir = lambda *, local=False: test_dir / ("local-data" if local else "data")
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(test_dir / "settings"))

atexit.register(lambda: print("interpreter-exit", flush=True))
class ClosingShell(shell.ProjectShell):
    def __init__(self):
        super().__init__()
        self.destroyed.connect(lambda: print("shell-destroyed", flush=True))
        QApplication.instance().aboutToQuit.connect(
            lambda: print("about-to-quit", flush=True))
    def show(self):
        super().show()
        if sys.argv[0] == "cancel":
            QTimer.singleShot(0, self.cancel_then_close)
        elif sys.argv[0] == "normal":
            QTimer.singleShot(0, self.close)
    def cancel_then_close(self):
        page = self.pages()[0]
        page._mark_dirty()
        QTimer.singleShot(
            0, self, lambda: QTest.keyClick(QApplication.activeModalWidget(), Qt.Key.Key_Escape)
        )
        assert not self.close()
        assert isValid(self) and self.isVisible()
        assert self.pages() == [page]
        print("close-cancelled", flush=True)
        page._clear_dirty()
        QTimer.singleShot(0, self.close)
shell.ProjectShell = ClosingShell
sys.argv = [sys.argv[1]] + (["--smoke-test"] if sys.argv[1] == "smoke" else [])
try:
    app.main()
except SystemExit as exc:
    assert exc.code == 0
print("application-returned", flush=True)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, mode, str(tmp_path)],
        env={
            **os.environ,
            "QT_QPA_PLATFORM": "offscreen",
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "XDG_DATA_HOME": str(tmp_path / "data"),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    markers = result.stdout.splitlines()
    assert set(markers[-4:-2]) == {"shell-destroyed", "about-to-quit"}
    assert markers[-2:] == ["application-returned", "interpreter-exit"]
    if mode == "cancel":
        assert "close-cancelled" in markers
    assert "Traceback (most recent call last):" not in result.stderr
    assert "Exception ignored" not in result.stderr
    assert "screen_guard:" not in result.stderr
