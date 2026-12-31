"""Startup autosave results wait for the current shell operation to finish."""

from threading import Event

import pytest
from PySide6.QtCore import QAbstractEventDispatcher, QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from asymmetry.core.project.schema import save_project
from asymmetry.gui import app as app_module
from asymmetry.gui import shell as shell_module
from asymmetry.gui.utils import project_preparation
from tests._qt_helpers import wait_for

pytestmark = [pytest.mark.gui, pytest.mark.real_save_guard]


@pytest.fixture
def startup(qapp, monkeypatch):
    shell = shell_module.ProjectShell()
    page = shell.add_project()
    shell.show()
    path = page._autosave.path()
    path.parent.mkdir(parents=True)
    save_project(page.collect_project_state(), path)
    release_scan = Event()
    discover = shell_module.recoverable_autosaves

    def pause_scan(*args, **kwargs):
        assert release_scan.wait(5)
        return discover(*args, **kwargs)

    monkeypatch.setattr(shell_module, "recoverable_autosaves", pause_scan)
    loop = QEventLoop()
    steps = []
    exec_message_box = QMessageBox.exec

    def observe_offer(box):
        if box.windowTitle() == "Recover Untitled Projects":
            steps.append("recovery offered")
            QTimer.singleShot(0, box, box.reject)
            QTimer.singleShot(0, loop, loop.quit)
        return exec_message_box(box)

    monkeypatch.setattr(QMessageBox, "exec", observe_offer)
    watchdog = QTimer(loop)
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(loop.quit)

    def finish_discovery():
        release_scan.set()
        wait_for(lambda: shell._startup_tasks.active_count == 0, qapp)

    watchdog.start(5000)
    try:
        yield shell, page, path, loop, steps, finish_discovery
    finally:
        watchdog.stop()
        release_scan.set()
        page._clear_dirty()
        shell.close()


@pytest.mark.parametrize("accepted", [False, True], ids=["refuse", "accept"])
def test_discovery_waits_for_quit_prompt(startup, accepted):
    shell, page, snapshot, loop, steps, finish_discovery = startup
    page._mark_dirty()
    choice = QMessageBox.StandardButton.Discard if accepted else QMessageBox.StandardButton.Cancel
    dispatcher = QAbstractEventDispatcher.instance()

    def stop_after_idle():
        dispatcher.aboutToBlock.disconnect(stop_after_idle)
        loop.quit()

    def answer_quit():
        prompt = QApplication.activeModalWidget()
        assert prompt.windowTitle() == "Unsaved Changes"
        finish_discovery()
        steps.append("quit answered")
        prompt.button(choice).click()

    def start_quit():
        shell.recover_untitled_autosaves()
        QTimer.singleShot(0, shell, answer_quit)
        closed = shell.close()
        steps.append(("quit returned", closed))
        if closed:
            dispatcher.aboutToBlock.connect(stop_after_idle)

    QTimer.singleShot(0, shell, start_quit)
    loop.exec()

    expected = ["quit answered", ("quit returned", accepted)]
    if not accepted:
        expected.append("recovery offered")
    assert steps == expected
    assert shell.pages() == [page]
    assert shell.isVisible() is not accepted
    assert snapshot.is_file()


def test_discovery_waits_for_delayed_project_preparation(startup, tmp_path, monkeypatch):
    shell, page, _snapshot, loop, steps, finish_discovery = startup
    project = tmp_path / "named.asymp"
    save_project(page.collect_project_state(), project)
    read_started, release_read = Event(), Event()
    read_project = project_preparation._read_project

    def pause_read(worker, path):
        read_started.set()
        assert release_read.wait(10)
        return read_project(worker, path)

    def record_open_error(_parent, title, message):
        steps.append(("project error", title, message))

    monkeypatch.setattr(project_preparation, "_read_project", pause_read)
    monkeypatch.setattr(QMessageBox, "critical", record_open_error)
    observe_read = QTimer(loop)

    def finish_during_preparation():
        if not read_started.is_set():
            return
        observe_read.stop()
        try:
            dialog = page._project_restore
            progress_visible = dialog is not None and QApplication.activeModalWidget() is dialog
            cancel = page._bulk_load_cancel
            finish_discovery()
            steps.append(
                (
                    "preparation kept",
                    progress_visible,
                    page._bulk_load_active,
                    page._bulk_load_cancel is cancel,
                    QApplication.activeModalWidget() is dialog,
                )
            )
        finally:
            release_read.set()

    def open_project():
        shell.recover_untitled_autosaves()
        observe_read.start(5)
        shell.open_project(str(project))
        steps.append("project opened")

    observe_read.timeout.connect(finish_during_preparation)
    QTimer.singleShot(0, shell, open_project)
    try:
        loop.exec()
    finally:
        observe_read.stop()
        release_read.set()

    assert steps == [
        ("preparation kept", True, True, True, True),
        "project opened",
        "recovery offered",
    ]
    assert page._current_project_path == str(project)


@pytest.mark.parametrize("smoke", [False, True])
def test_startup_recovery_runs_once_after_first_paint(qapp, monkeypatch, smoke):
    splash = app_module._create_splash_screen(qapp)
    observed = []

    class Window(QWidget):
        def add_project(self):
            observed.append("project")

        def restore_window(self):
            observed.append("restore")

        def paintEvent(self, event):  # noqa: N802 — Qt override
            observed.append("paint")
            super().paintEvent(event)

        def recover_untitled_autosaves(self):
            observed.append("recovery while splash visible" if splash.isVisible() else "recovery")
            self.close()

    monkeypatch.setattr(app_module, "_prepare_startup", lambda worker: (Window, ""))
    timeout = QTimer(splash)
    timeout.setSingleShot(True)
    timeout.timeout.connect(lambda: qapp.exit(2))
    timeout.start(5000)
    try:
        assert app_module._start_project_window(qapp, splash, smoke_test=smoke) == 0
    finally:
        timeout.stop()
    assert observed[:2] == ["project", "restore"]
    if smoke:
        assert "recovery" not in observed
        assert "recovery while splash visible" not in observed
    else:
        assert observed.count("recovery") == 1
        assert observed.index("paint") < observed.index("recovery")
