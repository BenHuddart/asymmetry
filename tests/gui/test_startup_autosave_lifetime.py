"""Startup autosave results wait for the current shell operation to finish."""

from threading import Event

import pytest
from PySide6.QtCore import QAbstractEventDispatcher, QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from asymmetry.core.project.schema import save_project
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
    release_read = Event()
    read_project = project_preparation._read_project

    def pause_read(worker, path):
        assert release_read.wait(5)
        return read_project(worker, path)

    monkeypatch.setattr(project_preparation, "_read_project", pause_read)

    def finish_during_preparation():
        assert page._bulk_load_active
        assert QApplication.activeModalWidget() is None
        cancel = page._bulk_load_cancel
        try:
            finish_discovery()
            steps.append(("preparation kept", page._bulk_load_cancel is cancel))
        finally:
            release_read.set()

    def open_project():
        shell.recover_untitled_autosaves()
        QTimer.singleShot(0, shell, finish_during_preparation)
        shell.open_project(str(project))
        steps.append("project opened")

    QTimer.singleShot(0, shell, open_project)
    loop.exec()

    assert steps == [("preparation kept", True), "project opened", "recovery offered"]
    assert page._current_project_path == str(project)
