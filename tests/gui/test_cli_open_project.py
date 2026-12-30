"""CLI argument parsing, path validation, and cold-start project opening for asymmetry-gui."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from asymmetry.core.project.schema import CURRENT_SCHEMA_VERSION, save_project
from asymmetry.gui import app as app_module

pytestmark = pytest.mark.gui


def _minimal_project_state() -> dict:
    return {"schema_version": CURRENT_SCHEMA_VERSION, "datasets": []}


def test_parse_cli_args_preserves_qt_options_and_positional_paths():
    parsed = app_module._parse_cli_args(
        [
            "asymmetry-gui",
            "-platform",
            "offscreen",
            "-style",
            "Fusion",
            "--stylesheet",
            "custom.qss",
            "-platformtheme",
            "gtk3",
            "-platformpluginpath",
            "/plugins",
            "-plugin",
            "evdev",
            "-qwindowtitle",
            "Custom Title",
            "-qwindowicon",
            "icon.png",
            "-qwindowgeometry",
            "800x600",
            "-session",
            "sess1",
            "-display",
            ":0",
            "-geometry",
            "100x100+0+0",
            "-fn",
            "monospace",
            "-bg",
            "white",
            "-fg",
            "black",
            "-btn",
            "gray",
            "-name",
            "asym",
            "-title",
            "Asym",
            "-visual",
            "TrueColor",
            "-ncols",
            "256",
            "-cmap",
            "-im",
            "xim",
            "-inputstyle",
            "overthespot",
            "--platform=offscreen",
            "-reverse",
            "-widgetcount",
            "-psn_0_12345",
            "first.asymp",
            "second.asymp",
        ]
    )
    assert parsed.raw_project_paths == ("first.asymp", "second.asymp")
    assert parsed.smoke_test is False
    assert parsed.root_smoke_test is False
    assert parsed.show_help is False
    assert parsed.qt_argv[0] == "asymmetry-gui"
    assert "-platform" in parsed.qt_argv and "offscreen" in parsed.qt_argv
    assert "-cmap" in parsed.qt_argv
    assert "-psn_0_12345" in parsed.qt_argv
    assert "first.asymp" not in parsed.qt_argv
    assert "second.asymp" not in parsed.qt_argv


def test_parse_cli_args_supports_end_of_options_and_flags():
    parsed = app_module._parse_cli_args(
        [
            "asymmetry-gui",
            "--smoke-test",
            "--smoke-test-root",
            "--",
            "-leading-dash.asymp",
            "--help",
            "--smoke-test",
        ]
    )
    assert parsed.smoke_test is True
    assert parsed.root_smoke_test is True
    assert parsed.show_help is False
    assert parsed.raw_project_paths == ("-leading-dash.asymp", "--help", "--smoke-test")
    assert parsed.qt_argv == ["asymmetry-gui"]

    help_parsed = app_module._parse_cli_args(["asymmetry-gui", "--help", "missing.asymp"])
    assert help_parsed.show_help is True


def test_validate_project_paths_normalizes_and_deduplicates_preserving_order(tmp_path, monkeypatch):
    sub = tmp_path / "sub"
    sub.mkdir()
    first = sub / "first.asymp"
    second = tmp_path / "second.asymp"
    first.write_text("{}", encoding="utf-8")
    second.write_text("{}", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    validated = app_module._validate_project_paths(
        ["sub/first.asymp", "./sub/first.asymp", "sub/../sub/first.asymp", str(second)]
    )
    assert validated == (
        first.parent.resolve() / first.name,
        second.parent.resolve() / second.name,
    )


def test_validate_project_paths_symlink_handling(tmp_path, monkeypatch):
    sub = tmp_path / "sub"
    sub.mkdir()
    target = sub / "first.asymp"
    target.write_text("{}", encoding="utf-8")

    archive_run = tmp_path / "archive" / "run"
    archive_run.mkdir(parents=True)
    archive_sample = tmp_path / "archive" / "sample.asymp"
    archive_sample.write_text("{}", encoding="utf-8")

    link = tmp_path / "alias.asymp"
    dir_link = tmp_path / "run_link"
    broken = tmp_path / "broken.asymp"
    try:
        link.symlink_to(target)
        dir_link.symlink_to(archive_run)
        broken.symlink_to(tmp_path / "missing.asymp")
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable in this environment: {exc}")

    monkeypatch.chdir(tmp_path)
    # Cross-directory project symlinks keep the caller's parent directory, while
    # symlinked directory traversal with ``..`` follows OS symlink semantics.
    validated = app_module._validate_project_paths(
        ["sub/first.asymp", "alias.asymp", "./alias.asymp", "run_link/../sample.asymp"]
    )
    assert validated == (
        target.parent.resolve() / target.name,
        link.parent.resolve() / link.name,
        archive_sample.parent.resolve() / archive_sample.name,
    )

    with pytest.raises(ValueError, match="project file not found"):
        app_module._validate_project_paths([str(broken)])


def test_validate_project_paths_rejects_missing_dir_invalid_and_unreadable(tmp_path):
    missing = tmp_path / "missing.asymp"
    with pytest.raises(ValueError, match="project file not found"):
        app_module._validate_project_paths([str(missing)])

    with pytest.raises(ValueError, match="cannot open directory"):
        app_module._validate_project_paths([str(tmp_path)])

    with pytest.raises(ValueError, match="invalid project path"):
        app_module._validate_project_paths([""])

    with pytest.raises(ValueError, match="invalid project path"):
        app_module._validate_project_paths(["bad\x00name.asymp"])

    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe.asymp"
        os.mkfifo(fifo)
        with pytest.raises(ValueError, match="not a regular file"):
            app_module._validate_project_paths([str(fifo)])

    if os.name != "nt" and os.geteuid() != 0:
        unreadable = tmp_path / "secret.asymp"
        unreadable.write_text("{}", encoding="utf-8")
        unreadable.chmod(0)
        try:
            with pytest.raises(ValueError, match="permission denied"):
                app_module._validate_project_paths([str(unreadable)])
        finally:
            unreadable.chmod(stat.S_IRUSR | stat.S_IWUSR)


def _run_cli_subprocess(script: str, *args: str, cwd: Path | None = None, tmp_path: Path):
    env = {
        **os.environ,
        "QT_QPA_PLATFORM": "offscreen",
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
    }
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(
            os.path.abspath(entry) for entry in env["PYTHONPATH"].split(os.pathsep) if entry
        )
    return subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize("null_stderr", [False, True], ids=["stderr-present", "stderr-none"])
def test_cli_invalid_path_exits_before_importing_qt(tmp_path, null_stderr):
    script = """
import sys
from asymmetry.gui import app

if sys.argv[2] == "1":
    sys.stderr = None
sys.argv = ["asymmetry-gui", sys.argv[1]]
try:
    app.main()
except SystemExit as exc:
    assert "PySide6" not in sys.modules, "Qt must not be imported before path validation"
    raise
"""
    missing = tmp_path / "does-not-exist.asymp"
    result = _run_cli_subprocess(
        script,
        str(missing),
        "1" if null_stderr else "0",
        tmp_path=tmp_path,
    )
    assert result.returncode == 1
    if not null_stderr:
        assert "project file not found" in result.stderr
    assert "Traceback (most recent call last):" not in result.stderr


@pytest.mark.parametrize("null_stdout", [False, True], ids=["stdout-present", "stdout-none"])
def test_cli_help_exits_cleanly_without_importing_qt(tmp_path, null_stdout):
    script = """
import sys
from asymmetry.gui import app

if sys.argv[1] == "1":
    sys.stdout = None
sys.argv = ["asymmetry-gui", "--help"]
try:
    app.main()
except SystemExit as exc:
    assert "PySide6" not in sys.modules
    raise
"""
    result = _run_cli_subprocess(script, "1" if null_stdout else "0", tmp_path=tmp_path)
    assert result.returncode == 0
    if not null_stdout:
        assert "Usage: asymmetry-gui" in result.stdout


@pytest.mark.parametrize(
    ("error_kind", "expected_fragment"),
    [
        ("oversized", "asymmetry-gui: Too many project files"),
        ("legacy", "asymmetry-gui: The running Asymmetry instance is an older version"),
    ],
)
@pytest.mark.parametrize("null_stderr", [False, True], ids=["stderr-present", "stderr-none"])
def test_cli_handoff_errors_report_cleanly_and_exit_one(
    tmp_path, error_kind, expected_fragment, null_stderr
):
    project = tmp_path / "sample.asymp"
    save_project(_minimal_project_state(), project)
    script = """
import sys
from asymmetry.gui import app, single_instance

kind = sys.argv[3]

def reject_handoff(_directory, project_paths=()):
    if kind == "legacy":
        raise single_instance.UnsupportedInstanceProtocolError(
            "The running Asymmetry instance is an older version that cannot open "
            "project files from the command line. Close it and try again."
        )
    raise ValueError("Too many project files to forward to the running Asymmetry instance")

single_instance.claim_primary = reject_handoff
if sys.argv[2] == "1":
    sys.stderr = None
sys.argv = ["asymmetry-gui", sys.argv[1]]
app.main()
"""
    result = _run_cli_subprocess(
        script, str(project), "1" if null_stderr else "0", error_kind, tmp_path=tmp_path
    )
    assert result.returncode == 1
    if not null_stderr:
        assert expected_fragment in result.stderr
    assert "Traceback (most recent call last):" not in result.stderr


@pytest.mark.time_limit(60)
def test_cold_start_opens_single_and_multiple_projects_without_stray_untitled(tmp_path):
    first = tmp_path / "alpha.asymp"
    second = tmp_path / "beta.asymp"
    save_project(_minimal_project_state(), first)
    save_project(_minimal_project_state(), second)

    script = """
import json
import sys
from pathlib import Path
from PySide6.QtCore import QSettings, QTimer
from asymmetry.core import plugins
from asymmetry.gui import app, shell, single_instance
from asymmetry.gui.utils import app_data

test_dir = Path(sys.argv[1])
runtime = Path(sys.argv[2])
expected = json.loads(sys.argv[3])
cli_args = sys.argv[4:]

single_instance._runtime_directory = lambda: runtime
plugins.USER_FUNCTIONS_DIR = test_dir / "plugins"
app_data.app_data_dir = lambda *, local=False: test_dir / ("local-data" if local else "data")
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
    QSettings.setPath(QSettings.Format.IniFormat, scope, str(test_dir / "settings"))

splash_visible_when_opened = []
original_splash = app._create_splash_screen
splash_ref = []

def track_splash(qapp, logo):
    widget = original_splash(qapp, logo)
    splash_ref.append(widget)
    return widget

class ObservingShell(shell.ProjectShell):
    def __init__(self):
        super().__init__()
        self._poll = QTimer(self)
        self._poll.timeout.connect(self._check_done)
        self._poll.start(20)

    def start_project_opens(self):
        splash_visible_when_opened.append(bool(splash_ref and splash_ref[0].isVisible()))
        super().start_project_opens()

    def _check_done(self):
        paths = [page._current_project_path for page in self.pages()]
        if paths == expected:
            self._poll.stop()
            print(json.dumps({
                "paths": paths,
                "tabs": [self._tabs.tabText(i) for i in range(self._tabs.count())],
                "current": self._tabs.currentIndex(),
                "splash_visible_at_open": splash_visible_when_opened,
            }), flush=True)
            self.close()

app._create_splash_screen = track_splash
shell.ProjectShell = ObservingShell
sys.argv = ["asymmetry-gui", *cli_args]
app.main()
"""
    with TemporaryDirectory(prefix="asym977-") as runtime:
        # Single project opens directly in tab 0.
        single = _run_cli_subprocess(
            script,
            str(tmp_path / "single"),
            runtime,
            json.dumps([str(first)]),
            first.name,
            cwd=tmp_path,
            tmp_path=tmp_path,
        )
        assert single.returncode == 0, single.stdout + single.stderr
        single_out = json.loads(single.stdout.splitlines()[-1])
        assert single_out == {
            "paths": [str(first)],
            "tabs": ["alpha"],
            "current": 0,
            "splash_visible_at_open": [False],
        }

        # Multiple projects (with duplicate) open in order with no stray Untitled tab.
        multi = _run_cli_subprocess(
            script,
            str(tmp_path / "multi"),
            runtime,
            json.dumps([str(first), str(second)]),
            first.name,
            second.name,
            str(first),
            cwd=tmp_path,
            tmp_path=tmp_path,
        )
        assert multi.returncode == 0, multi.stdout + multi.stderr
        multi_out = json.loads(multi.stdout.splitlines()[-1])
        assert multi_out == {
            "paths": [str(first), str(second)],
            "tabs": ["alpha", "beta"],
            "current": 1,
            "splash_visible_at_open": [False],
        }


def test_cold_start_opens_cli_projects_before_untitled_autosave_recovery(tmp_path):
    project = tmp_path / "named.asymp"
    save_project(_minimal_project_state(), project)
    test_dir = tmp_path / "run"
    autosave_dir = test_dir / "data" / "autosave"
    autosave_dir.mkdir(parents=True)
    save_project(_minimal_project_state(), autosave_dir / "untitled-crash.autosave.asymp")

    script = """
import json
import sys
from pathlib import Path
from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QMessageBox
from asymmetry.core import plugins
from asymmetry.gui import app, shell, single_instance
from asymmetry.gui.utils import app_data
from tests._qt_helpers import keep_message_box_titles

test_dir = Path(sys.argv[1])
runtime = Path(sys.argv[2])
project = sys.argv[3]

single_instance._runtime_directory = lambda: runtime
plugins.USER_FUNCTIONS_DIR = test_dir / "plugins"
app_data.app_data_dir = lambda *, local=False: test_dir / ("local-data" if local else "data")
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
    QSettings.setPath(QSettings.Format.IniFormat, scope, str(test_dir / "settings"))

events = []
shell_ref = []
keep_message_box_titles()
orig_exec = QMessageBox.exec

def observe_exec(box):
    if box.windowTitle() == "Recover Untitled Projects":
        paths = [page._current_project_path for page in shell_ref[0].pages()]
        events.append(("recovery_prompt", paths))
        later = next(b for b in box.buttons() if b.text() == "Later")
        QTimer.singleShot(0, later, later.click)
        QTimer.singleShot(0, shell_ref[0], shell_ref[0].close)
    return orig_exec(box)

class ObservingShell(shell.ProjectShell):
    def __init__(self):
        super().__init__()
        shell_ref.append(self)

QMessageBox.exec = observe_exec
shell.ProjectShell = ObservingShell
sys.argv = ["asymmetry-gui", project]
try:
    app.main()
except SystemExit as exc:
    assert exc.code == 0
print(json.dumps(events), flush=True)
"""
    with TemporaryDirectory(prefix="asym977-") as runtime:
        result = _run_cli_subprocess(
            script, str(test_dir), runtime, str(project), tmp_path=tmp_path
        )
        assert result.returncode == 0, result.stdout + result.stderr
        events = json.loads(result.stdout.splitlines()[-1])
        assert events == [["recovery_prompt", [str(project)]]]


def test_cold_start_measurement_file_surfaces_normal_could_not_open_dialog(tmp_path):
    measurement = tmp_path / "SYNTH00000001.nxs"
    measurement.write_bytes(b"\x89HDF\r\n\x1a\n")

    script = """
import json
import sys
from pathlib import Path
from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QMessageBox
from asymmetry.core import plugins
from asymmetry.gui import app, shell, single_instance
from asymmetry.gui.utils import app_data

test_dir = Path(sys.argv[1])
runtime = Path(sys.argv[2])
target = sys.argv[3]

single_instance._runtime_directory = lambda: runtime
plugins.USER_FUNCTIONS_DIR = test_dir / "plugins"
app_data.app_data_dir = lambda *, local=False: test_dir / ("local-data" if local else "data")
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
    QSettings.setPath(QSettings.Format.IniFormat, scope, str(test_dir / "settings"))

errors = []
shell_ref = []

def record_critical(_parent, title, text):
    errors.append([title, text])
    QTimer.singleShot(0, shell_ref[0], shell_ref[0].close)
    return QMessageBox.StandardButton.Ok

class ObservingShell(shell.ProjectShell):
    def __init__(self):
        super().__init__()
        shell_ref.append(self)

QMessageBox.critical = staticmethod(record_critical)
shell.ProjectShell = ObservingShell
sys.argv = ["asymmetry-gui", target]
try:
    app.main()
except SystemExit as exc:
    assert exc.code == 0
print(json.dumps(errors), flush=True)
"""
    with TemporaryDirectory(prefix="asym977-") as runtime:
        result = _run_cli_subprocess(
            script, str(tmp_path / "meas"), runtime, str(measurement), tmp_path=tmp_path
        )
        assert result.returncode == 0, result.stdout + result.stderr
        errors = json.loads(result.stdout.splitlines()[-1])
        assert len(errors) == 1
        assert errors[0][0] == "Could Not Open Project"
        assert "To load measurement data, use File → Open Data File(s)…" in errors[0][1]
