"""Real-process tests for startup arbitration and project window activation."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from asymmetry.gui import single_instance

pytestmark = pytest.mark.gui

_LAUNCH = """
import sys
from pathlib import Path
from time import monotonic, sleep

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QMessageBox

from asymmetry.gui import app, single_instance
from asymmetry.gui.utils import app_data

root = Path(sys.argv[1])
launch = sys.argv[2]
runtime = Path(sys.argv[3])
single_instance._runtime_directory = lambda: runtime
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

def next_connection(server):
    connection = original_next_connection(server)
    if connection is not None:
        QTimer.singleShot(0, server, (root / f"{launch}.accepted").touch)
    return connection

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

        def activate_existing(self, *args):
            if launch == "token-primary":
                assert args == (b"synthetic-wayland-token",)
            super().activate_existing(*args)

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
original_next_connection = QLocalServer.nextPendingConnection
QLocalServer.nextPendingConnection = next_connection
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
if launch == "early":
    assert "raised" in (root / "startup").read_text().splitlines()
record("returned")
"""


@pytest.fixture
def launches(tmp_path):
    script = tmp_path / "launch.py"
    script.write_text(_LAUNCH, encoding="utf-8")
    with ExitStack() as stack:
        runtime = Path(stack.enter_context(TemporaryDirectory(prefix="asym870-")))
        processes = {}

        def launch(name, **environment):
            log = stack.enter_context((tmp_path / f"{name}.log").open("wb"))
            process = subprocess.Popen(
                [sys.executable, str(script), str(tmp_path), name, str(runtime)],
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "QT_QPA_PLATFORM": "offscreen",
                    "XDG_ACTIVATION_TOKEN": "",
                    **environment,
                },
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

        yield launch, events, wait_for, runtime


def test_relaunch_restores_the_existing_project_window(tmp_path, launches):
    launch, events, wait_for, _ = launches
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
    launch, events, wait_for, _ = launches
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
    launch, events, wait_for, runtime = launches
    (tmp_path / "start").touch()
    first = launch("crashed")
    wait_for(lambda: "ready" in events("crashed"))
    first.kill()
    assert first.wait(5) != 0
    (lock,) = runtime.glob("*.lock")
    assert not list((tmp_path / "data").glob("*.lock"))

    second = launch("replacement")
    wait_for(lambda: "ready" in events("replacement"))
    (tmp_path / "replacement.close").touch()
    assert second.wait(5) == 0
    assert events("replacement") == ["waiting", "splash", "ready", "returned"]

    assert not lock.exists()


def test_activation_waits_for_listen_and_survives_startup(tmp_path, launches):
    launch, events, wait_for, _ = launches
    (tmp_path / "start").touch()
    primary = launch("startup")
    wait_for(lambda: "elected" in events("startup"))
    secondary = launch("early")
    wait_for(lambda: (tmp_path / "early.contact").exists())
    (tmp_path / "listen").touch()
    wait_for(lambda: (tmp_path / "startup.accepted").exists())
    assert "ready" not in events("startup")
    (tmp_path / "prepare").touch()
    assert secondary.wait(10) == 0
    assert events("early") == ["waiting", "returned"]
    wait_for(lambda: {"ready", "raised"} <= set(events("startup")))
    (tmp_path / "startup.close").touch()
    assert primary.wait(5) == 0
    assert events("startup").count("raised") == 1


def test_listen_failure_releases_the_instance_lock(tmp_path, launches):
    launch, events, wait_for, runtime = launches
    (tmp_path / "start").touch()
    first = launch("listen-failure")
    assert first.wait(5) != 0
    waiting, error = events("listen-failure")
    assert waiting == "waiting"
    assert error.startswith("Could not listen for Asymmetry launches:")
    assert not list(runtime.glob("*.lock"))

    second = launch("after-listen-failure")
    wait_for(lambda: "ready" in events("after-listen-failure"))
    (tmp_path / "after-listen-failure.close").touch()
    assert second.wait(5) == 0


def test_waiting_relaunch_becomes_primary_if_startup_crashes(tmp_path, launches):
    launch, events, wait_for, runtime = launches
    (tmp_path / "start").touch()
    (tmp_path / "listen").touch()
    primary = launch("startup")
    wait_for(lambda: "splash" in events("startup"))
    replacement = launch("waiting-relaunch")
    wait_for(lambda: (tmp_path / "startup.accepted").exists())
    primary.kill()
    assert primary.wait(5) != 0

    wait_for(lambda: {"ready", "returned"} & set(events("waiting-relaunch")))
    assert events("waiting-relaunch") == ["waiting", "splash", "ready"]
    (tmp_path / "waiting-relaunch.close").touch()
    assert replacement.wait(5) == 0
    assert not list(runtime.glob("*.lock"))


def test_relaunch_delivers_only_the_optional_wayland_token(tmp_path, launches):
    launch, events, wait_for, _ = launches
    (tmp_path / "start").touch()
    primary = launch("token-primary")
    wait_for(lambda: "ready" in events("token-primary"))
    secondary = launch("token-launch", XDG_ACTIVATION_TOKEN="synthetic-wayland-token")
    assert secondary.wait(10) == 0
    assert events("token-launch") == ["waiting", "returned"]
    assert events("token-primary").count("raised") == 1
    (tmp_path / "token-primary.close").touch()
    assert primary.wait(5) == 0


@pytest.mark.parametrize("old_qt", [False, True])
@pytest.mark.parametrize("peer_pid", [321, 456, None])
def test_windows_requires_the_pipe_owner_to_match_the_lock(monkeypatch, old_qt, peer_pid):
    owner = (321, "localhost", "Asymmetry")
    lock = SimpleNamespace(getLockInfo=lambda: (True, *owner) if old_qt else owner)
    socket = SimpleNamespace(socketDescriptor=lambda: 0x100000001)

    def read_pid(descriptor, pid):
        assert descriptor == socket.socketDescriptor()
        if peer_pid is None:
            return False
        pid._obj.value = peer_pid
        return True

    allow_focus = Mock(return_value=False)
    win_dlls = SimpleNamespace(
        kernel32=SimpleNamespace(GetNamedPipeServerProcessId=Mock(side_effect=read_pid)),
        user32=SimpleNamespace(AllowSetForegroundWindow=allow_focus),
    )
    monkeypatch.setattr(ctypes, "windll", win_dlls, raising=False)

    assert single_instance._authorize_windows_pipe(socket, lock) is (peer_pid == owner[0])
    assert allow_focus.call_args_list == ([call(owner[0])] if peer_pid == owner[0] else [])


@pytest.mark.parametrize("consumed", [False, True], ids=["present", "consumed"])
def test_wayland_token_is_present_only_during_the_activation_request(qapp, monkeypatch, consumed):
    from PySide6.QtCore import QProcessEnvironment
    from PySide6.QtWidgets import QApplication

    from asymmetry.gui.shell import ProjectShell

    key = "XDG_ACTIVATION_TOKEN"
    monkeypatch.setenv(key, "existing-token")
    if consumed:
        os.unsetenv(key)
    monkeypatch.setattr(QApplication, "platformName", lambda: "wayland")
    shell = ProjectShell()
    try:
        shell.show()
        observed = []
        monkeypatch.setattr(shell, "activateWindow", lambda: observed.append(os.environ[key]))
        shell.activate_existing(b"forwarded-token")
        assert observed == ["forwarded-token"]
        environment = QProcessEnvironment.systemEnvironment()
        assert environment.contains(key) is not consumed
        assert os.environ.get(key) == (None if consumed else "existing-token")
    finally:
        shell.close()
