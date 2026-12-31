"""Real-process application teardown must finish while Qt is still running."""

from __future__ import annotations

import json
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


@pytest.mark.time_limit(60)
def test_startup_uses_display_scaling_with_legacy_settings(tmp_path):
    script = """
import json
import sys

from pathlib import Path
from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QApplication
from asymmetry.gui import app, shell
from asymmetry.gui.utils import app_data

test_dir = Path(sys.argv[1])
preference = sys.argv[2]
app_data.app_data_dir = lambda *, local=False: test_dir / ("local-data" if local else "data")
settings_format = QSettings.Format.IniFormat
QSettings.setDefaultFormat(settings_format)
for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
    QSettings.setPath(settings_format, scope, str(test_dir / "settings"))

settings = QSettings(settings_format, QSettings.Scope.UserScope, "Asymmetry", "Asymmetry")
settings.setFallbacksEnabled(False)
if preference:
    settings.setValue("ui/scale", float(preference))
settings.sync()

class InspectingShell(shell.ProjectShell):
    def show(self):
        super().show()
        first, = self.pages()
        second = self.add_project()
        qapp = QApplication.instance()
        qapp.processEvents()
        for page in (first, second):
            assert page._settings.fileName() == settings.fileName()
            view = next(a.menu() for a in page.menuBar().actions() if a.text() == "&View")
            assert "UI Scale" not in [action.text() for action in view.actions()]
            assert page._dock_fit.isVisibleTo(page)
        assert settings.contains("ui/scale") == bool(preference)
        if preference:
            assert settings.value("ui/scale", type=float) == float(preference)
        print(json.dumps({
            "device_pixel_ratio": self.devicePixelRatioF(),
            "body_pt": qapp.font().pointSizeF(),
            "value_pt": first._fit_panel._single_tab._fit_range_min_spin.font().pointSizeF(),
            "toolbar_height": first._main_toolbar.height(),
            "browser_minimum": first._dock_data_browser.minimumWidth(),
            "stylesheet": qapp.styleSheet(),
            "tabs": len(self.pages()),
        }))
        QTimer.singleShot(0, self.close)

shell.ProjectShell = InspectingShell
sys.argv = ["asymmetry-gui"]
app.main()
"""
    results = []
    for index, (preference, factor) in enumerate(
        (("", "1"), ("0.8", "1"), ("1.2", "1"), ("1.2", "2"))
    ):
        test_dir = tmp_path / str(index)
        process = subprocess.run(
            [sys.executable, "-c", script, str(test_dir), preference],
            env={
                **os.environ,
                "QT_QPA_PLATFORM": "offscreen",
                "QT_SCALE_FACTOR": factor,
                "XDG_CONFIG_HOME": str(test_dir / "config"),
                "XDG_DATA_HOME": str(test_dir / "data"),
            },
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert process.returncode == 0, (
            f"Legacy scale {preference or 'unset'}, Qt scale factor {factor}\n"
            + process.stdout
            + process.stderr
        )
        results.append(json.loads(process.stdout.splitlines()[-1]))

    fresh, smaller, larger, high_dpi = results
    assert smaller == larger == fresh
    assert fresh["device_pixel_ratio"] == 1
    assert high_dpi["device_pixel_ratio"] == 2
    assert high_dpi["body_pt"] == fresh["body_pt"]
    assert high_dpi["value_pt"] == pytest.approx(9.9)
    assert high_dpi["stylesheet"] == fresh["stylesheet"]
    assert high_dpi["tabs"] == fresh["tabs"] == 2
