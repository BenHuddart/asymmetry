"""Real-process tests for startup arbitration and project window activation."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import ExitStack
from time import monotonic, sleep

import pytest

pytestmark = pytest.mark.gui

_LAUNCH = """
import sys
from pathlib import Path
from time import monotonic, sleep

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QMessageBox

from asymmetry.gui import app
from asymmetry.gui.utils import app_data

root = Path(sys.argv[1])
launch = sys.argv[2]
check_tabs = launch == "two-projects"
app_data.app_data_dir = lambda: root / "data"
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(root / "settings"))

def record(event):
    with (root / launch).open("a") as stream:
        print(event, file=stream, flush=True)

def prompt(box):
    record(f"prompt: {box.windowTitle()}")
    return QMessageBox.StandardButton.Cancel.value

def show_splash(*args):
    record("splash")
    return original_splash(*args)

def wait_for_file(marker):
    deadline = monotonic() + 30
    while not (root / marker).exists():
        assert monotonic() < deadline, marker
        sleep(0.02)

def listen(server, name):
    if launch == "listen-failure":
        return False
    if launch == "startup":
        record("elected")
        wait_for_file("listen")
    return original_listen(server, name)

def connect(client, *args):
    (root / f"{launch}.contact").touch()
    return original_connect(client, *args)

def prepare(worker):
    if launch == "startup":
        wait_for_file("prepare")
    shell, stylesheet = original_prepare(worker)

    class InstrumentedShell(shell):
        def __init__(self):
            super().__init__()
            self.watcher = QTimer(self)
            self.watcher.timeout.connect(self.check_close)
            self.watcher.start(20)
            QTimer.singleShot(0, self, self.ready)

        def ready(self):
            if check_tabs:
                first = self.current_page()
                self.add_project()
                self._tabs.setCurrentIndex(0)
                first._mark_dirty()
                self.projects_before_activation = self.pages()
                self.selected_before_activation = first
                self.showMaximized()
                self.showMinimized()
            record("ready")

        def raise_(self):
            super().raise_()
            if check_tabs:
                assert self.isVisible() and not self.isMinimized() and self.isMaximized()
                assert self.pages() == self.projects_before_activation
                assert self.current_page() is self.selected_before_activation
                assert self.current_page()._dirty
            record("raised")

        def check_close(self):
            if (root / f"{launch}.close").exists():
                for page in self.pages():
                    page._clear_dirty()
                assert self.close()

    return InstrumentedShell, stylesheet

QMessageBox.exec = prompt
original_listen, QLocalServer.listen = QLocalServer.listen, listen
original_connect, QLocalSocket.connectToServer = QLocalSocket.connectToServer, connect
original_splash = app._create_splash_screen
app._create_splash_screen = show_splash
original_prepare = app._prepare_startup
app._prepare_startup = prepare

record("waiting")
wait_for_file("start")
sys.argv = ["asymmetry-gui"]
try:
    app.main()
except SystemExit as error:
    if error.code:
        raise
except OSError as error:
    record(str(error))
    raise
record("returned")
"""


@pytest.fixture
def launches(tmp_path):
    script = tmp_path / "launch.py"
    script.write_text(_LAUNCH, encoding="utf-8")
    with ExitStack() as stack:
        processes = {}

        def launch(name):
            log = stack.enter_context((tmp_path / f"{name}.log").open("wb"))
            process = subprocess.Popen(
                [sys.executable, str(script), str(tmp_path), name],
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            )
            stack.callback(process.wait, 5)
            stack.callback(process.kill)
            processes[name] = process
            return process

        def events(name):
            marker = tmp_path / name
            return marker.read_text().splitlines() if marker.exists() else []

        def wait_for(check):
            deadline = monotonic() + 20
            while monotonic() < deadline:
                if check():
                    return
                sleep(0.02)
            evidence = [
                (
                    name,
                    process.poll(),
                    events(name),
                    (tmp_path / f"{name}.log").read_text(encoding="utf-8", errors="replace"),
                )
                for name, process in processes.items()
            ]
            pytest.fail(str(evidence))

        yield launch, events, wait_for


def test_relaunch_restores_the_existing_project_window(tmp_path, launches):
    launch, events, wait_for = launches
    (tmp_path / "start").touch()
    primary = launch("two-projects")
    wait_for(lambda: "ready" in events("two-projects"))
    secondary = launch("relaunch")
    wait_for(lambda: "returned" in events("relaunch") or "splash" in events("relaunch"))
    assert secondary.poll() in (None, 0)
    assert events("relaunch") == ["waiting", "returned"]
    assert secondary.wait(5) == 0
    wait_for(lambda: "raised" in events("two-projects"))
    (tmp_path / "two-projects.close").touch()
    assert primary.wait(5) == 0
    assert events("two-projects") == ["waiting", "splash", "ready", "raised", "returned"]


def test_simultaneous_launches_elect_one_primary(tmp_path, launches):
    launch, events, wait_for = launches
    names = ("left", "right")
    for name in names:
        launch(name)
    wait_for(lambda: all("waiting" in events(name) for name in names))
    (tmp_path / "start").touch()
    wait_for(
        lambda: (
            any("returned" in events(name) for name in names)
            or all("splash" in events(name) for name in names)
        )
    )
    primary, secondary = sorted(names, key=lambda name: "returned" in events(name))
    assert events(secondary) == ["waiting", "returned"]
    wait_for(lambda: {"ready", "raised"} <= set(events(primary)))
    (tmp_path / f"{primary}.close").touch()
    wait_for(lambda: "returned" in events(primary))
    assert events(primary).count("raised") == 1


def test_relaunch_recovers_after_primary_crash(tmp_path, launches):
    launch, events, wait_for = launches
    (tmp_path / "start").touch()
    first = launch("crashed")
    wait_for(lambda: "ready" in events("crashed"))
    first.kill()
    assert first.wait(5) != 0
    lock = tmp_path / "data" / "gui-instance.lock"
    assert lock.is_file()

    second = launch("replacement")
    wait_for(lambda: "ready" in events("replacement"))
    (tmp_path / "replacement.close").touch()
    assert second.wait(5) == 0
    assert events("replacement") == ["waiting", "splash", "ready", "returned"]

    assert not lock.exists()


def test_activation_waits_for_listen_and_survives_startup(tmp_path, launches):
    launch, events, wait_for = launches
    (tmp_path / "start").touch()
    primary = launch("startup")
    wait_for(lambda: "elected" in events("startup"))
    secondary = launch("early")
    wait_for(lambda: (tmp_path / "early.contact").exists())
    (tmp_path / "listen").touch()
    wait_for(lambda: "returned" in events("early"))
    assert secondary.wait(5) == 0
    assert events("early") == ["waiting", "returned"]
    assert "ready" not in events("startup")
    (tmp_path / "prepare").touch()
    wait_for(lambda: {"ready", "raised"} <= set(events("startup")))
    (tmp_path / "startup.close").touch()
    assert primary.wait(5) == 0
    assert events("startup").count("raised") == 1


def test_listen_failure_releases_the_instance_lock(tmp_path, launches):
    launch, events, wait_for = launches
    (tmp_path / "start").touch()
    first = launch("listen-failure")
    assert first.wait(5) != 0
    waiting, error = events("listen-failure")
    assert waiting == "waiting"
    assert error.startswith("Could not listen for Asymmetry launches:")
    assert not (tmp_path / "data" / "gui-instance.lock").exists()

    second = launch("after-listen-failure")
    wait_for(lambda: "ready" in events("after-listen-failure"))
    (tmp_path / "after-listen-failure.close").touch()
    assert second.wait(5) == 0
