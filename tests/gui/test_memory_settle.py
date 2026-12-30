"""``gui/utils/memory.py`` — garbage collection in the GUI process."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import weakref

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

import asymmetry.gui.mainwindow as mw_module  # noqa: E402
from asymmetry.gui.mainwindow import MainWindow  # noqa: E402
from asymmetry.gui.shell import ProjectShell  # noqa: E402
from asymmetry.gui.utils import memory  # noqa: E402
from tests._qt_helpers import flush_deferred_deletes  # noqa: E402
from tests.grouping_datasets import long_run_dataset  # noqa: E402

pytestmark = [pytest.mark.gui]


def test_settle_memory_collects_then_freezes_survivors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ASYMMETRY_GC_FREEZE", raising=False)
    try:
        stats = memory.settle_memory()
        assert stats is not None
        assert stats["frozen"] > 0
        assert gc.get_freeze_count() == stats["frozen"]
        # A repeat first unfreezes, so nothing frozen earlier is left uncollectable.
        again = memory.settle_memory()
        assert again is not None and again["frozen"] > 0
    finally:
        gc.unfreeze()


def test_settle_memory_is_disabled_by_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASYMMETRY_GC_FREEZE", "0")
    assert memory.gc_freeze_enabled() is False
    assert memory.settle_memory() is None


def test_schedule_memory_settle_coalesces_onto_one_event_loop_turn(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow()
    try:
        qapp.processEvents()  # drain the settle the constructor's clear-all scheduled
        calls: list[int] = []
        monkeypatch.setattr(mw_module, "settle_memory", lambda: calls.append(1) or None)

        window._schedule_memory_settle()
        window._schedule_memory_settle()
        assert calls == []  # deferred, never synchronous
        qapp.processEvents()
        assert calls == [1]
    finally:
        window.close()
        window.deleteLater()


@pytest.mark.parametrize("other_tab_open", [True, False])
def test_closing_a_tab_releases_its_frozen_runs(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, other_tab_open: bool
) -> None:
    monkeypatch.delenv("ASYMMETRY_GC_FREEZE", raising=False)
    shell = ProjectShell()
    if other_tab_open:
        shell.add_project()
    page = shell.add_project()
    dataset = long_run_dataset(100)
    page._data_browser.add_dataset(dataset)
    run = weakref.ref(dataset.run)
    del dataset
    qapp.processEvents()  # drain the settles the constructors scheduled
    try:
        memory.settle_memory()
        shell.close_page(page)
        del page
        flush_deferred_deletes(qapp)
        assert run() is None
    finally:
        gc.unfreeze()


_TRAPPED_WIDGET_SCRIPT = """
import gc, json, sys, threading, time, weakref
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QWidget
from asymmetry.gui import app
from asymmetry.gui.tasks import TaskRunner
from asymmetry.gui.utils import app_data

data_dir = Path(sys.argv[1])
app_data.app_data_dir = lambda *, local=False: data_dir
gui_thread = threading.get_ident()
freed_on_gui_thread = []

def freed(_ref):
    freed_on_gui_thread.append(threading.get_ident() == gui_thread)

def trap_widget():
    widget = QWidget()
    try:
        raise ValueError
    except ValueError as error:
        kept = error  # The traceback holds this frame, which holds the widget.
    return weakref.ref(widget, freed)

def allocate(_worker):
    deadline = time.monotonic() + 10
    while not freed_on_gui_thread and time.monotonic() < deadline:
        cycles = [[] for _ in range(5000)]
        for cycle in cycles:
            cycle.append(cycle)
        time.sleep(0.001)

def run(qapp, *_args, **_kwargs):
    runner = TaskRunner(qapp)
    refs = []
    def start():
        refs.extend(trap_widget() for _ in range(5))
        runner.start(allocate, on_finished=lambda _result: qapp.quit())
        # The worker allocates while the GUI thread is busy, as during a paint.
        time.sleep(0.3)
    QTimer.singleShot(0, start)
    code = qapp.exec()
    runner.shutdown()
    print(json.dumps(freed_on_gui_thread), flush=True)
    return code

app._start_project_window = run
sys.argv = ["asymmetry-gui", "--smoke-test"]
app.main()
"""


def test_worker_allocations_never_free_a_widget_off_the_gui_thread(tmp_path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", _TRAPPED_WIDGET_SCRIPT, str(tmp_path)],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == [True] * 5
