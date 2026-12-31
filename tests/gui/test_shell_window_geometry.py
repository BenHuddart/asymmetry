"""The main window reopens at the size, state and position it was closed with."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.gui, pytest.mark.styled]
pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QRect, QSettings  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from asymmetry.gui.shell import _SHELL_WINDOW_GEOMETRY, ProjectShell  # noqa: E402
from asymmetry.gui.widgets import screen_sizing  # noqa: E402

_WORK_AREA = QRect(0, 0, 1920, 1080)


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore onto a desktop screen; the offscreen one is narrower than the window's minimum."""
    screen = SimpleNamespace(availableGeometry=lambda: _WORK_AREA)
    monkeypatch.setattr(screen_sizing, "screen_for", lambda *args, **kwargs: screen)


def _launch() -> ProjectShell:
    """Open a shell in the order the application does."""
    shell = ProjectShell()
    shell.add_project()
    shell.restore_window()
    shell.show()
    QTest.qWait(40)
    return shell


def _store(normal: QRect, *, maximised: bool = False) -> None:
    QSettings().setValue(_SHELL_WINDOW_GEOMETRY, {"normal": normal, "maximised": maximised})


@pytest.mark.parametrize("maximised", [False, True])
def test_main_window_reopens_as_it_was_closed(qapp: QApplication, desktop, maximised: bool) -> None:
    first = _launch()
    normal = QRect(first.pos(), first.minimumSize()).adjusted(5, 3, 25, 13)
    first.setGeometry(normal)
    QTest.qWait(40)
    if maximised:
        first.showMaximized()
        QTest.qWait(40)
    assert first.close()

    reopened = _launch()
    assert reopened.isMaximized() is maximised
    if maximised:
        reopened.showNormal()
        QTest.qWait(40)
    assert reopened.geometry() == normal
    assert reopened.close()


def test_window_maximised_on_another_monitor_reopens_there(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    second = _WORK_AREA.translated(_WORK_AREA.width(), 0)

    def screen_at(_window, *, position=None):
        area = second if position is not None and second.contains(position) else _WORK_AREA
        return SimpleNamespace(availableGeometry=lambda: area)

    monkeypatch.setattr(screen_sizing, "screen_for", screen_at)
    first = _launch()
    normal = QRect(QPoint(40, 60), first.minimumSize())
    first.setGeometry(normal)
    QTest.qWait(40)
    first.showMaximized()
    QTest.qWait(40)
    # The desktop can move a maximised window to another monitor without un-maximising it.
    monkeypatch.setattr(first, "geometry", lambda: second)
    assert first.close()

    reopened = _launch()
    assert reopened.isMaximized()
    reopened.showNormal()
    QTest.qWait(40)
    assert reopened.geometry() == normal.translated(second.topLeft())
    assert reopened.close()


def test_window_saved_on_a_missing_monitor_opens_on_an_available_screen(
    qapp: QApplication, desktop
) -> None:
    probe = _launch()
    size = probe.minimumSize()
    assert probe.close()
    _store(QRect(20000, 9000, size.width(), size.height()))

    shell = _launch()
    assert _WORK_AREA.contains(shell.frameGeometry())
    assert shell.size() == size
    assert shell.close()


def test_saved_size_below_the_minimum_opens_at_the_minimum(qapp: QApplication, desktop) -> None:
    _store(QRect(0, 0, 50, 40))
    shell = ProjectShell()
    shell.add_project()
    shell.restore_window()
    before_show = shell.size()
    shell.show()
    QTest.qWait(40)
    assert shell.minimumWidth() > 50 and shell.minimumHeight() > 40
    assert before_show == shell.size() == shell.minimumSize()
    assert shell.close()


@pytest.mark.parametrize("stored", [None, "not a rectangle", {"normal": QRect()}])
def test_missing_or_unreadable_geometry_uses_the_default_placement(
    qapp: QApplication, stored: object
) -> None:
    default = ProjectShell()
    default.add_project()
    default.show()
    if stored is not None:
        QSettings().setValue(_SHELL_WINDOW_GEOMETRY, stored)
    shell = ProjectShell()
    shell.add_project()
    shell.restore_window()
    shell.show()
    assert shell.geometry() == default.geometry()
    assert not shell.isMaximized()


@pytest.mark.real_save_guard
def test_cancelled_quit_does_not_save_geometry(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    shell = _launch()
    page = shell.current_page()
    page._mark_dirty()

    def cancel(box: QMessageBox) -> int:
        box.button(QMessageBox.StandardButton.Cancel).click()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", cancel)
    assert not shell.close()
    assert not QSettings().contains(_SHELL_WINDOW_GEOMETRY)
    page._clear_dirty()
    assert shell.close()
    assert QSettings().contains(_SHELL_WINDOW_GEOMETRY)


def test_unmaximising_waits_for_the_desktop_to_deliver_the_normal_size(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Shorter than the offscreen screen, so clamping the maximised rectangle would change it.
    screen = SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 1920, 700))
    monkeypatch.setattr(screen_sizing, "screen_for", lambda *args, **kwargs: screen)
    first = _launch()
    normal = QRect(QPoint(40, 60), first.minimumSize())
    assert first.close()
    _store(normal, maximised=True)
    shell = _launch()
    maximised = shell.geometry()

    # Report the old rectangle for longer than the clamp's first check, as a slow desktop does.
    with monkeypatch.context() as late:
        late.setattr(shell, "geometry", lambda: maximised)
        shell.showNormal()
        QTest.qWait(60)
    QTest.qWait(300)
    assert shell.geometry() == normal
    assert shell.close()


def test_inspector_takes_its_default_width_from_a_late_maximised_size(
    qapp: QApplication, desktop, monkeypatch: pytest.MonkeyPatch
) -> None:
    shell = ProjectShell()
    page = shell.add_project()
    _store(QRect(40, 60, 1200, 760))
    # Report the state alone, so the test and not the platform delivers the maximised size.
    monkeypatch.setattr(shell, "isMaximized", lambda: True)
    shell.restore_window()
    shell.show()
    QTest.qWait(40)
    shell.resize(_WORK_AREA.size())
    for _ in range(100):
        QTest.qWait(40)
        width = page._dock_fit.width()
        if width == page._inspector_default_width():
            break
    assert width == page._inspector_default_width()

    # Later size changes leave the panels as the user has them.
    shell.resize(_WORK_AREA.width() - 400, _WORK_AREA.height())
    QTest.qWait(40)
    assert page._dock_fit.width() == width != page._inspector_default_width()
    assert shell.close()


def test_smoke_test_leaves_the_users_settings_unchanged(tmp_path) -> None:
    script = """
import sys
from pathlib import Path
from PySide6.QtCore import QSettings
from asymmetry.gui import app, shell
from asymmetry.gui.utils import app_data

test_dir = Path(sys.argv[1])
app_data.app_data_dir = lambda *, local=False: test_dir / "data"
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
    QSettings.setPath(QSettings.Format.IniFormat, scope, str(test_dir / "settings"))
user = QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "Asymmetry", "Asymmetry")
user.setValue("sentinel", "kept")
user.sync()
before = Path(user.fileName()).read_bytes()

class Checked(shell.ProjectShell):
    def closeEvent(self, event):
        super().closeEvent(event)
        smoke = QSettings()
        assert smoke.contains(shell._SHELL_WINDOW_GEOMETRY)
        assert not smoke.contains("sentinel")
        smoke.sync()
        print("smoke settings:", smoke.fileName(), flush=True)

shell.ProjectShell = Checked
sys.argv = ["asymmetry-gui", "--smoke-test"]
try:
    app.main()
except SystemExit as exc:
    assert exc.code == 0
assert Path(user.fileName()).read_bytes() == before
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    path = result.stdout.split("smoke settings:", 1)[1].splitlines()[0].strip()
    assert not os.path.exists(path), "The temporary settings outlived the smoke test"


def test_geometry_and_panel_widths_survive_a_real_restart(tmp_path) -> None:
    script = """
import json
import sys
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtTest import QTest
from asymmetry.gui import app, shell
from asymmetry.gui.utils import app_data

test_dir = Path(sys.argv[1])
app_data.app_data_dir = lambda *, local=False: test_dir / ("local-data" if local else "data")
app_data.redirect_settings(test_dir / "settings")

class Observed(shell.ProjectShell):
    def show(self):
        super().show()
        QTimer.singleShot(0, self, self.check)

    def settle(self, done):
        for _ in range(200):
            if done():
                break
            QTest.qWait(25)
        QTest.qWait(100)

    def check(self):
        page = self.current_page()
        report = {}
        if first_launch:
            self.settle(lambda: self.isVisible())
            self.setGeometry(150, 120, 1200, 760)
            self.settle(lambda: self.width() == 1200)
            report["normal"] = self.geometry().getRect()
            self.showMaximized()
            self.settle(lambda: self.width() > 1800)
        else:
            self.settle(lambda: self.width() > 1800)
            report["maximised"] = self.isMaximized()
            report["inspector"] = page._dock_fit.width()
            report["default"] = page._inspector_default_width()
            self.showNormal()
            self.settle(lambda: self.width() < 1800)
            report["normal"] = self.geometry().getRect()
        print(json.dumps(report), flush=True)
        self.close()

shell.ProjectShell = Observed
first_launch = sys.argv[2] == "first"
sys.argv = ["asymmetry-gui"]
app.main()
"""
    screen = {"name": "desktop", "x": 0, "y": 0, "width": 1920, "height": 1080}
    screen |= {"logicalDpi": 96, "logicalBaseDpi": 96, "dpr": 1}
    config = tmp_path / "screens.json"
    config.write_text(json.dumps({"screens": [screen]}))
    reports = []
    for launch in ("first", "second"):
        result = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path), launch],
            env={**os.environ, "QT_QPA_PLATFORM": f"offscreen:configfile={config}"},
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        reports.append(json.loads(result.stdout.splitlines()[-1]))
    first, second = reports
    assert second["maximised"]
    assert second["normal"] == first["normal"] == [150, 120, 1200, 760]
    assert second["inspector"] == second["default"]
