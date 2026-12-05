"""Real-process tests for startup arbitration and project window activation."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from asymmetry.core.project.schema import CURRENT_SCHEMA_VERSION, save_project
from asymmetry.gui import single_instance

pytestmark = pytest.mark.gui

_LAUNCH = """
import json
import sys
from pathlib import Path
from time import monotonic, sleep

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QMessageBox

from asymmetry.core import plugins
from asymmetry.gui import app, single_instance
from asymmetry.gui.utils import app_data

root = Path(sys.argv[1])
launch = sys.argv[2]
runtime = Path(sys.argv[3])
cli_args = sys.argv[4:]
single_instance._runtime_directory = lambda: runtime
check_tabs = launch == "two-projects"
plugins.USER_FUNCTIONS_DIR = root / "plugins"
app_data.app_data_dir = lambda *, local=False: root / ("local-data" if local else "data")
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
    QSettings.setPath(QSettings.Format.IniFormat, scope, str(root / "settings"))

def record(event):
    with (root / launch).open("a") as stream:
        print(event, file=stream, flush=True)

def prompt(box):
    record(f"prompt: {box.windowTitle()}")
    return QMessageBox.StandardButton.Cancel.value

def critical(_parent, title, text):
    record(f"critical: {title}")
    if (root / f"{launch}.block-modal").exists():
        wait_for_file(f"{launch}.release-modal")
    return QMessageBox.StandardButton.Ok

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
            self._last_snapshot = None
            self.watcher = QTimer(self)
            self.watcher.timeout.connect(self.check_state)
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
                assert args == (b"synthetic-wayland-token", ())
            elif launch == "token-and-paths-primary":
                token, paths = args
                record("activated: " + json.dumps([token.decode("utf-8"), [str(p) for p in paths]]))
            super().activate_existing(*args)

        def raise_(self):
            super().raise_()
            if check_tabs:
                assert self.isVisible() and not self.isMinimized() and self.isMaximized()
                assert self.pages() == self.projects_before_activation
                assert self.current_page() is self.selected_before_activation
                assert self.current_page()._dirty
            record("raised")

        def check_state(self):
            snapshot = {
                "paths": [page._current_project_path for page in self.pages()],
                "current": self._tabs.currentIndex(),
            }
            if snapshot != self._last_snapshot:
                self._last_snapshot = snapshot
                with (root / f"{launch}.tabs.jsonl").open("a", encoding="utf-8") as stream:
                    print(json.dumps(snapshot), file=stream, flush=True)
            if (root / f"{launch}.close").exists():
                for page in self.pages():
                    page._clear_dirty()
                assert self.close()

    return InstrumentedShell, stylesheet

QMessageBox.exec = prompt
QMessageBox.critical = staticmethod(critical)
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
sys.argv = ["asymmetry-gui", *cli_args]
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

        def launch(name, cli_args=(), *, cwd=None, **environment):
            log = stack.enter_context((tmp_path / f"{name}.log").open("wb"))
            env = {
                **os.environ,
                "QT_QPA_PLATFORM": "offscreen",
                "XDG_ACTIVATION_TOKEN": "",
                "XDG_CONFIG_HOME": str(tmp_path / "config"),
                "XDG_DATA_HOME": str(tmp_path / "xdg-data"),
                **environment,
            }
            if env.get("PYTHONPATH"):
                env["PYTHONPATH"] = os.pathsep.join(
                    os.path.abspath(entry) for entry in env["PYTHONPATH"].split(os.pathsep) if entry
                )
            process = subprocess.Popen(
                [sys.executable, str(script), str(tmp_path), name, str(runtime), *cli_args],
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=cwd,
                env=env,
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


def _minimal_project_state() -> dict:
    return {"schema_version": CURRENT_SCHEMA_VERSION, "datasets": []}


def _read_tabs(tmp_path: Path, name: str) -> dict | None:
    path = tmp_path / f"{name}.tabs.jsonl"
    if not path.exists():
        return None
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads(lines[-1]) if lines else None


@contextmanager
def _listening_primary(runtime: Path, name: str):
    from PySide6.QtCore import QLockFile

    lock = QLockFile(str(runtime / f"{name}.lock"))
    assert lock.tryLock(0)
    server = single_instance.PrimaryInstance(lock)
    endpoint = f"asymmetry-test-{os.getpid()}-{name}" if os.name == "nt" else str(runtime / name)
    try:
        assert server.listen(endpoint)
        yield server, endpoint
    finally:
        server.release()


def test_relaunch_with_project_paths_opens_and_focuses_existing_tabs(tmp_path, launches):
    launch, events, wait_for, _ = launches
    projects_dir = tmp_path / "projects"
    other_cwd = tmp_path / "caller_cwd"
    projects_dir.mkdir()
    other_cwd.mkdir()
    first = projects_dir / "first.asymp"
    second = projects_dir / "second.asymp"
    save_project(_minimal_project_state(), first)
    save_project(_minimal_project_state(), second)

    (tmp_path / "start").touch()
    primary = launch("primary-open", cli_args=[str(first)])
    wait_for(lambda: _read_tabs(tmp_path, "primary-open") == {"paths": [str(first)], "current": 0})

    # Warm-start from a different CWD with a relative path opens in tab 1.
    rel_second = os.path.relpath(second, other_cwd)
    secondary = launch("open-second", cli_args=[rel_second], cwd=str(other_cwd))
    assert secondary.wait(10) == 0
    assert events("open-second") == ["waiting", "returned"]
    wait_for(
        lambda: (
            _read_tabs(tmp_path, "primary-open")
            == {"paths": [str(first), str(second)], "current": 1}
        )
    )

    # Warm-start with an already-open path focuses its tab instead of duplicating it.
    rel_first = os.path.relpath(first, other_cwd)
    refocus = launch("refocus-first", cli_args=[rel_first], cwd=str(other_cwd))
    assert refocus.wait(10) == 0
    assert events("refocus-first") == ["waiting", "returned"]
    wait_for(
        lambda: (
            _read_tabs(tmp_path, "primary-open")
            == {"paths": [str(first), str(second)], "current": 0}
        )
    )

    (tmp_path / "primary-open.close").touch()
    assert primary.wait(5) == 0


def test_relaunch_forwards_wayland_token_and_multiple_paths_together(tmp_path, launches):
    launch, events, wait_for, _ = launches
    first = tmp_path / "one.asymp"
    second = tmp_path / "two.asymp"
    save_project(_minimal_project_state(), first)
    save_project(_minimal_project_state(), second)

    (tmp_path / "start").touch()
    primary = launch("token-and-paths-primary")
    wait_for(lambda: "ready" in events("token-and-paths-primary"))

    secondary = launch(
        "token-and-paths-launch",
        cli_args=[str(first), str(second)],
        XDG_ACTIVATION_TOKEN="wayland-open-token",
    )
    assert secondary.wait(10) == 0
    assert events("token-and-paths-launch") == ["waiting", "returned"]
    wait_for(
        lambda: (
            _read_tabs(tmp_path, "token-and-paths-primary")
            == {"paths": [str(first), str(second)], "current": 1}
        )
    )
    expected_activation = "activated: " + json.dumps(
        ["wayland-open-token", [str(first), str(second)]]
    )
    assert expected_activation in events("token-and-paths-primary")

    (tmp_path / "token-and-paths-primary.close").touch()
    assert primary.wait(5) == 0


def test_relaunch_acknowledges_without_waiting_for_modal_project_open(tmp_path, launches):
    launch, events, wait_for, _ = launches
    bad = tmp_path / "measurement.nxs"
    bad.write_bytes(b"\x89HDF\r\n\x1a\n")
    (tmp_path / "modal-primary.block-modal").touch()

    (tmp_path / "start").touch()
    primary = launch("modal-primary")
    wait_for(lambda: "ready" in events("modal-primary"))

    secondary = launch("modal-open", cli_args=[str(bad)])
    # Secondary exits promptly while primary's modal error dialog is still blocked.
    assert secondary.wait(10) == 0
    assert events("modal-open") == ["waiting", "returned"]
    wait_for(lambda: "critical: Could Not Open Project" in events("modal-primary"))

    (tmp_path / "modal-primary.release-modal").touch()
    (tmp_path / "modal-primary.close").touch()
    assert primary.wait(5) == 0


def test_relaunch_with_invalid_cli_path_exits_without_contacting_primary(tmp_path, launches):
    launch, events, wait_for, _ = launches
    missing = tmp_path / "does-not-exist.asymp"

    (tmp_path / "start").touch()
    primary = launch("quiet-primary")
    wait_for(lambda: "ready" in events("quiet-primary"))

    secondary = launch("bad-cli", cli_args=[str(missing)])
    assert secondary.wait(10) == 1
    assert not (tmp_path / "bad-cli.contact").exists()
    assert "raised" not in events("quiet-primary")
    log_text = (tmp_path / "bad-cli.log").read_text(encoding="utf-8", errors="replace")
    assert "project file not found" in log_text

    (tmp_path / "quiet-primary.close").touch()
    assert primary.wait(5) == 0


def test_activation_frame_encoding_and_decoding_validation(tmp_path):
    first = tmp_path / "a.asymp"
    second = tmp_path / "b.asymp"

    # Empty project paths keep the legacy b"A" (!cH) wire format.
    plain = single_instance._encode_activation_request(b"tok", ())
    assert plain == single_instance._ACTIVATE_HEADER.pack(b"A", 3) + b"tok"

    # Non-empty project paths use b"P" (!cHI) followed by token and length-prefixed paths.
    frame = single_instance._encode_activation_request(b"tok", (first, second))
    command, token_size, paths_size = single_instance._PATHS_HEADER.unpack_from(frame, 0)
    assert command == single_instance._ACTIVATE_PATHS
    assert token_size == 3
    assert paths_size == len(frame) - single_instance._PATHS_HEADER.size - token_size
    paths_blob = frame[single_instance._PATHS_HEADER.size + token_size :]
    assert single_instance._decode_paths_payload(paths_blob) == (first, second)

    # NUL or oversized Wayland tokens are dropped cleanly.
    dropped = single_instance._encode_activation_request(b"bad\x00tok", (first,))
    assert single_instance._PATHS_HEADER.unpack_from(dropped, 0)[1] == 0
    oversized = single_instance._encode_activation_request(
        b"x" * (single_instance._MAX_TOKEN_BYTES + 1), ()
    )
    assert oversized == single_instance._ACTIVATE_HEADER.pack(b"A", 0)

    # Invalid paths or payloads are rejected explicitly.
    with pytest.raises(ValueError, match="Invalid project path"):
        single_instance._encode_activation_request(b"", (Path("bad\x00.asymp"),))
    with pytest.raises(ValueError, match="Too many project files"):
        single_instance._encode_activation_request(
            b"", tuple(Path(f"p{i}.asymp") for i in range(single_instance._MAX_PATH_COUNT + 1))
        )

    assert single_instance._decode_paths_payload(b"") == ()
    assert single_instance._decode_paths_payload(b"\x00\x00") is None
    assert single_instance._decode_paths_payload(single_instance._PATH_LENGTH.pack(0)) is None
    assert (
        single_instance._decode_paths_payload(single_instance._PATH_LENGTH.pack(10) + b"short")
        is None
    )
    assert (
        single_instance._decode_paths_payload(single_instance._PATH_LENGTH.pack(4) + b"a\x00b!")
        is None
    )


def test_primary_instance_accepts_legacy_and_paths_activation_frames(qapp, tmp_path):
    from PySide6.QtNetwork import QLocalSocket

    from tests._qt_helpers import wait_for

    project = tmp_path / "sample.asymp"
    with (
        TemporaryDirectory(prefix="asym977-") as runtime_dir,
        _listening_primary(Path(runtime_dir), "legacy-modern") as (server, endpoint),
    ):
        delivered = []
        server.route_activation_to(lambda token, paths: delivered.append((token, paths)))
        for frame in (
            single_instance._ACTIVATE_HEADER.pack(b"A", 6) + b"legacy",
            single_instance._encode_activation_request(b"modern", (project,)),
        ):
            client = QLocalSocket()
            try:
                client.connectToServer(endpoint)
                assert client.waitForConnected(2000)
                client.write(frame)
                client.flush()
                wait_for(lambda c=client: c.bytesAvailable() >= 1, qapp)
                assert bytes(client.read(1)) == single_instance._ACKNOWLEDGEMENT
            finally:
                client.abort()
        assert delivered == [(b"legacy", ()), (b"modern", (project,))]


@pytest.mark.parametrize(
    "payload",
    [
        single_instance._ACTIVATE_HEADER.pack(b"X", 0),
        single_instance._ACTIVATE_HEADER.pack(b"A", single_instance._MAX_TOKEN_BYTES + 1),
        single_instance._ACTIVATE_HEADER.pack(b"A", 0) + b"extra",
        single_instance._ACTIVATE_HEADER.pack(b"A", 3) + b"a\x00b",
        single_instance._PATHS_HEADER.pack(b"P", 0, single_instance._MAX_PATHS_BYTES + 1),
        single_instance._PATHS_HEADER.pack(b"P", 0, 0) + b"extra",
        single_instance._PATHS_HEADER.pack(b"P", 3, 0) + b"a\x00b",
        single_instance._PATHS_HEADER.pack(b"P", 0, 7)
        + single_instance._PATH_LENGTH.pack(3)
        + b"a\x00b",
    ],
    ids=[
        "bad-command",
        "oversized-legacy-token",
        "legacy-trailing-byte",
        "legacy-nul-token",
        "oversized-paths",
        "paths-trailing-byte",
        "paths-nul-token",
        "paths-nul-path",
    ],
)
def test_primary_instance_aborts_malformed_activation_frames(qapp, payload):
    from PySide6.QtNetwork import QLocalSocket

    from tests._qt_helpers import wait_for

    with (
        TemporaryDirectory(prefix="asym977-") as runtime_dir,
        _listening_primary(Path(runtime_dir), "malformed") as (server, endpoint),
    ):
        delivered = []
        server.route_activation_to(lambda token, paths: delivered.append((token, paths)))
        client = QLocalSocket()
        try:
            client.connectToServer(endpoint)
            assert client.waitForConnected(2000)
            client.write(payload)
            client.flush()
            wait_for(lambda: client.state() == QLocalSocket.LocalSocketState.UnconnectedState, qapp)
            assert delivered == []
        finally:
            client.abort()


def test_startup_with_project_and_early_forwarded_project_preserves_order(tmp_path, launches):
    launch, events, wait_for, _ = launches
    first = tmp_path / "startup-first.asymp"
    second = tmp_path / "forwarded-second.asymp"
    save_project(_minimal_project_state(), first)
    save_project(_minimal_project_state(), second)

    (tmp_path / "start").touch()
    (tmp_path / "listen").touch()
    primary = launch("startup", cli_args=[str(first)])
    wait_for(lambda: "splash" in events("startup"))
    secondary = launch("early", cli_args=[str(second)])
    wait_for(lambda: (tmp_path / "startup.accepted").exists())
    (tmp_path / "prepare").touch()

    assert secondary.wait(10) == 0
    assert events("early") == ["waiting", "returned"]
    wait_for(
        lambda: (
            _read_tabs(tmp_path, "startup") == {"paths": [str(first), str(second)], "current": 1}
        )
    )
    (tmp_path / "startup.close").touch()
    assert primary.wait(5) == 0


def test_legacy_primary_rejecting_paths_fails_fast_with_explicit_error(tmp_path, monkeypatch):
    legacy_script = """
import os
import sys
from hashlib import blake2s
from pathlib import Path
from struct import Struct

from PySide6.QtCore import QCoreApplication, QLockFile, QTimer
from PySide6.QtNetwork import QLocalServer

data_dir = Path(sys.argv[1])
runtime = Path(sys.argv[2])
ready = Path(sys.argv[3])
stop = Path(sys.argv[4])

app = QCoreApplication([])
digest = blake2s(os.fsencode(os.path.normcase(data_dir.resolve())), digest_size=12).hexdigest()
name = f"asymmetry-{digest}" if os.name == "nt" else str(runtime / digest)
lock = QLockFile(str(runtime / f"{digest}.lock"))
lock.setStaleLockTime(0)
assert lock.tryLock(0)
QLocalServer.removeServer(name)
server = QLocalServer()
assert server.listen(name)
header = Struct("!cH")

def on_connection():
    while (client := server.nextPendingConnection()) is not None:
        def handle(c=client):
            if c.bytesAvailable() < header.size:
                return
            cmd, token_size = header.unpack(bytes(c.peek(header.size)))
            if cmd != b"A":
                c.abort()
                return
            if c.bytesAvailable() < header.size + token_size:
                return
            c.read(header.size + token_size)
            c.write(b"\\x01")
        client.readyRead.connect(handle)
        handle()

server.newConnection.connect(on_connection)
watcher = QTimer()
watcher.timeout.connect(lambda: app.quit() if stop.exists() else None)
watcher.start(20)
ready.touch()
try:
    app.exec()
finally:
    server.close()
    lock.unlock()
"""
    project = tmp_path / "sample.asymp"
    save_project(_minimal_project_state(), project)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    ready = tmp_path / "legacy.ready"
    stop = tmp_path / "legacy.stop"

    with TemporaryDirectory(prefix="asym977-") as runtime_dir:
        runtime = Path(runtime_dir)
        monkeypatch.setattr(single_instance, "_runtime_directory", lambda: runtime)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                legacy_script,
                str(data_dir),
                str(runtime),
                str(ready),
                str(stop),
            ],
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = monotonic() + 10
            while not ready.exists():
                assert proc.poll() is None, proc.communicate()
                assert monotonic() < deadline
                sleep(0.02)

            # Plain activation still works against an older instance.
            assert single_instance.claim_primary(data_dir, ()) is None

            # Forwarding project paths fails fast with an explicit compatibility error.
            started = monotonic()
            with pytest.raises(
                single_instance.UnsupportedInstanceProtocolError,
                match="older version that cannot open project files from the command line",
            ):
                single_instance.claim_primary(data_dir, (project,))
            assert monotonic() - started < 3.0
        finally:
            stop.touch()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(5)
