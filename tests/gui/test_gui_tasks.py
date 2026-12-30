"""TaskRunner / TaskWorker lifecycle tests.

These pin the threading contract every background feature relies on:
exactly one terminal signal per task, results marshalled to the GUI thread,
cooperative cancellation (generic and engine-specific exception types), and
a shutdown that never leaves live threads behind.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import pytest
from PySide6.QtCore import QEvent, QEventLoop, QObject, Qt, QThread, QTimer

from asymmetry.gui.tasks import TaskCancelledError, TaskRunner, TaskWorker

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]


def _wait_until(predicate, timeout_ms: int = 30_000) -> None:
    """Run a real nested event loop until *predicate* is true.

    Inter-thread queued signals need the loop to be entered, not just poked
    with processEvents().

    The timeout is a backstop, not part of any timing contract: the loop exits
    the instant *predicate* holds, so a generous ceiling never slows the passing
    path. It only bounds how long a genuinely stuck task waits before failing.
    Under heavy `-n auto` CPU contention on Windows a worker thread can take
    several seconds just to get scheduled and deliver its first queued signal, so
    the default is set well above that worst case (with pytest's --timeout=120 as
    the ultimate guard) to keep these tests from flaking.
    """
    if predicate():
        return
    loop = QEventLoop()
    check = QTimer()
    check.timeout.connect(lambda: loop.quit() if predicate() else None)
    check.start(10)
    # Named (not singleShot) so guard.stop() can release loop.quit before return.
    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(loop.quit)
    guard.start(timeout_ms)
    loop.exec()
    check.stop()
    guard.stop()
    assert predicate(), "timed out waiting for background task"


def test_finished_result_marshalled_to_gui_thread():
    runner = TaskRunner()
    results: list[object] = []
    task_thread: list[QThread] = []

    def fn(worker: TaskWorker):
        task_thread.append(QThread.currentThread())
        return {"answer": 42}

    runner.start(fn, on_finished=results.append)
    _wait_until(lambda: bool(results) and runner.active_count == 0)

    assert results == [{"answer": 42}]
    assert task_thread[0] is not QThread.currentThread()
    runner.shutdown()


def test_error_emits_message_not_finished():
    runner = TaskRunner()
    errors: list[str] = []
    results: list[object] = []

    def fn(worker: TaskWorker):
        raise ValueError("bad alpha")

    runner.start(fn, on_finished=results.append, on_error=errors.append)
    _wait_until(lambda: bool(errors) and runner.active_count == 0)

    assert errors == ["bad alpha"]
    assert results == []
    runner.shutdown()


def test_cooperative_cancel_generic_and_custom_exception():
    class EngineCancelledError(Exception):
        pass

    for raise_type in (TaskCancelledError, EngineCancelledError):
        runner = TaskRunner()
        cancelled: list[bool] = []
        started = threading.Event()

        def fn(worker: TaskWorker, _raise=raise_type):
            started.set()
            while not worker.is_cancelled():
                time.sleep(0.005)
            raise _raise()

        worker = runner.start(
            fn,
            on_cancelled=lambda: cancelled.append(True),
            cancel_exceptions=(EngineCancelledError,),
        )
        assert started.wait(10.0)
        worker.cancel()
        _wait_until(lambda: bool(cancelled) and runner.active_count == 0)
        assert cancelled == [True]
        runner.shutdown()


def test_progress_signals_arrive_in_order():
    runner = TaskRunner()
    seen: list[tuple[int, int, str]] = []
    done: list[object] = []

    def fn(worker: TaskWorker):
        for i in range(5):
            worker.progress.emit(i + 1, 5, f"step {i + 1}")
        return None

    runner.start(
        fn,
        on_progress=lambda c, t, m: seen.append((c, t, m)),
        on_finished=done.append,
    )
    _wait_until(lambda: bool(done) and runner.active_count == 0)

    assert seen == [(i + 1, 5, f"step {i + 1}") for i in range(5)]
    runner.shutdown()


def test_plain_callable_callbacks_run_on_gui_thread():
    """Lambdas/closures passed as callbacks must be relayed to the GUI thread.

    A signal connected directly to a bare callable has no receiver QObject and
    is delivered in the emitting (worker) thread — the classic cross-thread
    widget-access bug. TaskRunner's relay must prevent it by construction.
    """
    runner = TaskRunner()
    gui_thread = QThread.currentThread()
    callback_threads: list[QThread] = []
    done: list[object] = []

    def fn(worker: TaskWorker):
        worker.progress.emit(1, 1, "tick")
        return "ok"

    runner.start(
        fn,
        on_progress=lambda *_: callback_threads.append(QThread.currentThread()),
        on_finished=lambda result: (
            callback_threads.append(QThread.currentThread()),
            done.append(result),
        ),
    )
    _wait_until(lambda: bool(done) and runner.active_count == 0)

    assert done == ["ok"]
    assert callback_threads and all(t is gui_thread for t in callback_threads)
    runner.shutdown()


def test_worker_destroyed_on_gui_thread():
    """Thread completion schedules worker destruction on the GUI event loop."""
    runner = TaskRunner()
    gui_thread = QThread.currentThread()
    # Record the identity comparison as a bool, not the QThread itself: the worker
    # QThread's C++ object is deleted during teardown, so holding a reference to
    # it here would break the assertion's repr.
    destroyed_on_gui: list[bool] = []
    done: list[object] = []
    release = threading.Event()

    def fn(worker: TaskWorker):
        # Gate completion until after we have connected ``destroyed`` below, so a
        # trivially-fast worker cannot be reaped before the probe is attached.
        release.wait(10.0)
        return "ok"

    worker = runner.start(fn, on_finished=done.append)
    worker.destroyed.connect(
        lambda *_: destroyed_on_gui.append(QThread.currentThread() is gui_thread)
    )
    release.set()

    _wait_until(lambda: bool(destroyed_on_gui) and runner.active_count == 0)

    assert done == ["ok"]
    assert destroyed_on_gui == [True]
    runner.shutdown()


def test_shutdown_cancels_running_task():
    runner = TaskRunner()
    started = threading.Event()
    outcomes: list[str] = []

    def fn(worker: TaskWorker):
        started.set()
        while not worker.is_cancelled():
            time.sleep(0.005)
        raise TaskCancelledError()

    runner.start(fn, on_cancelled=lambda: outcomes.append("cancelled"))
    assert started.wait(10.0)
    runner.shutdown(timeout_ms=10_000)

    assert runner.active_count == 0
    # The cancelled signal may or may not be delivered after shutdown
    # (the receiver loop is still alive here, so normally it is) — the hard
    # requirement is that shutdown returned with no live threads.


def test_two_tasks_run_concurrently_and_both_finish():
    runner = TaskRunner()
    results: list[str] = []
    # A 2-party barrier is the deterministic overlap proof: neither fn can return
    # until *both* workers have reached barrier.wait(), so the assertion below can
    # only pass if the two tasks were inside their threads at the same instant —
    # no wall-clock timing or sleeps involved. (TaskRunner.start spawns a fresh,
    # uncapped QThread per call, so the barrier can never deadlock on internal
    # serialization.)
    #
    # The barrier timeout is only a teardown safety net, NOT part of the timing
    # contract: it must outlast the worst-case delay for a starved worker thread
    # to get scheduled under heavy `-n auto` CPU contention on Windows. The old
    # 10s value occasionally lost that race and flaked; 60s gives a wide margin
    # while staying bounded (so a genuine regression unwedges the threads instead
    # of hanging), with pytest's --timeout=120 as the ultimate backstop.
    barrier = threading.Barrier(2, timeout=60.0)

    def make(tag: str):
        def fn(worker: TaskWorker):
            barrier.wait()
            return tag

        return fn

    runner.start(make("a"), on_finished=results.append)
    runner.start(make("b"), on_finished=results.append)
    _wait_until(lambda: len(results) == 2 and runner.active_count == 0, timeout_ms=60_000)

    assert sorted(results) == ["a", "b"]
    runner.shutdown()


def test_shutdown_keeps_unjoinable_thread_alive_until_it_finishes():
    """A worker that outlasts the shutdown wait is parked, not dropped.

    Dropping the last Python reference to a still-running QThread lets GC
    destroy the C++ object mid-run, which qFatal-aborts the process — the very
    failure the unparent/keep-alive path exists to prevent. The reaper must
    hold the thread until it genuinely finishes, then prune it.
    """
    from asymmetry.gui import tasks as tasks_mod

    runner = TaskRunner()
    started = threading.Event()
    release = threading.Event()

    def fn(worker: TaskWorker):
        started.set()
        # Ignores cancellation; only stops when the test releases it. Models a
        # worker wedged between cancel polls when shutdown's wait times out.
        release.wait(10.0)
        return "done"

    runner.start(fn)
    assert started.wait(10.0)

    reaper_before = tasks_mod._orphan_reaper
    parked_before = len(reaper_before._threads) if reaper_before is not None else 0

    # Short timeout so wait() expires while the worker is still running.
    runner.shutdown(timeout_ms=200)
    assert runner.active_count == 0

    reaper = tasks_mod._orphan_reaper
    assert reaper is not None
    # The running thread is held by the reaper (strong ref), not dropped.
    assert len(reaper._threads) == parked_before + 1

    # Let it finish; the reaper prunes it on the GUI thread via finished.
    release.set()
    _wait_until(lambda: len(reaper._threads) == parked_before)


def test_destroying_parent_without_shutdown_parks_running_worker():
    """A runner destroyed via its parent (no shutdown()) must not abort.

    A ``TaskRunner`` parented to a window/dialog owns its worker ``QThread``\\ s
    as children. When the parent is destroyed by C++ destruction rather than
    ``close()``/``done()`` — a parented *child* dialog reaped through its
    parent's destruction, or a test's teardown ``deleteLater``-ing a window —
    the runner's ``closeEvent``/``done`` never run, so ``shutdown()`` is never
    called. Destroying a running child ``QThread`` qFatal-aborts the process, so
    the ``destroyed`` safety net must instead park it in the reaper. This is the
    tightest regression for the alpha-calibration child-dialog teardown crash.
    """
    from PySide6.QtCore import QEvent, QObject
    from PySide6.QtWidgets import QApplication

    from asymmetry.gui import tasks as tasks_mod

    app = QApplication.instance()
    assert app is not None
    parent = QObject()
    runner = TaskRunner(parent)
    started = threading.Event()
    release = threading.Event()

    def fn(worker: TaskWorker):
        started.set()
        # Gated mid-flight and ignores cancellation, modelling a worker still
        # inside a numpy call when its owner is torn down.
        release.wait(10.0)
        return "done"

    runner.start(fn)
    assert started.wait(10.0)

    reaper_before = tasks_mod._orphan_reaper
    parked_before = len(reaper_before._threads) if reaper_before is not None else 0
    # Keep the thread wrapper alive so we can assert on it after the runner is gone.
    live_thread = runner._live[0][0]

    # Destroy the parent WITHOUT shutdown()/close()/done() — exactly the
    # test-teardown / child-dialog path. deleteLater + a DeferredDelete drain
    # destroys parent -> runner (its child), firing runner.destroyed while the
    # worker still runs. Without the safety net this line aborts the process.
    del runner
    parent.deleteLater()
    del parent
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    app.processEvents()

    reaper = tasks_mod._orphan_reaper
    assert reaper is not None
    # The still-running thread was parked in the reaper, not destroyed with us.
    assert len(reaper._threads) == parked_before + 1
    assert live_thread.isRunning()

    # Release the gate; the reaper prunes the now-finished thread on the GUI
    # thread via finished (isRunning() False -> deleteLater), draining back to
    # the baseline. Reaching the baseline is the proof it finished cleanly.
    release.set()
    _wait_until(lambda: len(reaper._threads) == parked_before)


def test_drain_orphan_threads_joins_a_leaked_worker():
    """``drain_orphan_threads`` bounded-joins a worker orphaned without shutdown.

    The reaper deliberately keeps an orphaned worker *running* (destroying a
    live QThread aborts the process), so between tests that compute bleeds CPU
    into the next test and flakes GUI tests on the sharded 2-core CI runners.
    The autouse Qt-cleanup fixture calls this to join them. Here we reproduce the
    exact leak (an owner destroyed without ``shutdown()``) with a non-cooperative
    worker that ignores cancellation, prove it is still running, then prove the
    drain joins it.
    """
    from PySide6.QtCore import QEvent, QObject
    from PySide6.QtWidgets import QApplication

    from asymmetry.gui.tasks import drain_orphan_threads

    app = QApplication.instance()
    assert app is not None
    parent = QObject()
    runner = TaskRunner(parent)
    started = threading.Event()

    def slow(worker: TaskWorker):
        started.set()
        # Ignores the cancel the orphan path requests, so it is still running
        # when we assert the leak — the drain must wait it out, not cancel it.
        QThread.msleep(500)

    runner.start(slow)
    assert started.wait(10.0)
    live_thread = runner._live[0][0]

    # Orphan it the way a GC'd panel does: destroy the owner without shutdown().
    del runner
    parent.deleteLater()
    del parent
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    app.processEvents()

    # The leak: the worker thread outlives its runner, still running.
    assert live_thread.isRunning()

    # The fix: a bounded join drains it (the 500 ms body completes inside 5 s).
    joined = drain_orphan_threads(5000)
    assert joined >= 1
    assert not live_thread.isRunning()

    # And it is a cheap no-op once nothing is left running.
    assert drain_orphan_threads(5000) == 0


def test_worker_keeps_gui_affinity_during_background_execution():
    """Computation must not require QObject affinity changes on a live thread."""
    runner = TaskRunner()
    gui_thread = QThread.currentThread()
    observed: list[tuple[bool, bool]] = []
    release = threading.Event()
    started = threading.Event()

    def compute(worker: TaskWorker):
        observed.append((worker.thread() is gui_thread, QThread.currentThread() is gui_thread))
        started.set()
        release.wait(10.0)

    worker = runner.start(compute)
    try:
        assert started.wait(10.0)
        assert worker.thread() is gui_thread
        assert observed == [(True, False)]
    finally:
        release.set()
        runner.shutdown()


@pytest.mark.parametrize(
    "outcome", ["finished", "error", "cancelled", "shutdown", "timeout", "orphan"]
)
def test_worker_affinity_and_destruction_across_lifecycle(qapp, outcome):
    from asymmetry.gui import tasks

    parent = QObject()
    runner = TaskRunner(parent)
    gui_thread = QThread.currentThread()
    started = threading.Event()
    release = threading.Event()
    execution: list[tuple[bool, bool]] = []
    callbacks: list[tuple[str, bool]] = []
    destroyed: list[bool] = []
    gui_ident = threading.get_ident()

    def compute(worker: TaskWorker):
        execution.append((worker.thread() is gui_thread, QThread.currentThread() is gui_thread))
        started.set()
        assert release.wait(10.0)
        worker.progress.emit(1, 1, "done")
        if outcome == "error":
            raise ValueError("expected failure")
        if worker.is_cancelled():
            raise TaskCancelledError
        return "done"

    def record(kind):
        callbacks.append((kind, QThread.currentThread() is gui_thread))

    worker = runner.start(
        compute,
        on_finished=lambda _: record("finished"),
        on_error=lambda _: record("error"),
        on_cancelled=lambda: record("cancelled"),
        on_progress=lambda *_: record("progress"),
    )
    worker.destroyed.connect(
        lambda *_: destroyed.append(threading.get_ident() == gui_ident),
        Qt.ConnectionType.DirectConnection,
    )
    try:
        assert started.wait(10.0)
        assert worker.thread() is gui_thread
        assert execution == [(True, False)]
        if outcome == "cancelled":
            worker.cancel()
        if outcome in {"timeout", "orphan"}:
            if outcome == "timeout":
                runner.shutdown(timeout_ms=1)
            parent.deleteLater()
            qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
            assert tasks._orphan_reaper is not None
            assert any(w is worker for _, w in tasks._orphan_reaper._threads)
            assert worker.thread() is gui_thread
        release.set()
        if outcome == "shutdown":
            runner.shutdown()
        _wait_until(lambda: bool(destroyed))
        assert destroyed == [True]
        if outcome in {"timeout", "orphan"}:
            assert callbacks == []
            _wait_until(lambda: all(w is not worker for _, w in tasks._orphan_reaper._threads))
        else:
            terminal = "cancelled" if outcome == "shutdown" else outcome
            # shutdown requests cancellation before joining, but a task released
            # just before the call can already have produced its result.
            if outcome == "shutdown":
                assert callbacks[0] == ("progress", True)
                assert callbacks[1] in [("finished", True), ("cancelled", True)]
            else:
                assert callbacks == [("progress", True), (terminal, True)]
    finally:
        release.set()
        if outcome not in {"timeout", "orphan"}:
            runner.shutdown()
            parent.deleteLater()


def test_completion_cleanup_stress():
    """Exercise overlapping completion/deletion; run with an external watchdog."""
    runner = TaskRunner()
    loop = QEventLoop()
    timer = QTimer()
    guard = QTimer()
    sent = 0
    done: list[object] = []
    destroyed: list[bool] = []
    gui_ident = threading.get_ident()

    def tick():
        nonlocal sent
        if sent < 1500 and runner.active_count < 6:
            for _ in range(min(3, 1500 - sent)):
                worker = runner.start(lambda worker: None, on_finished=done.append)
                worker.destroyed.connect(
                    lambda *_: destroyed.append(threading.get_ident() == gui_ident),
                    Qt.ConnectionType.DirectConnection,
                )
                sent += 1
        if sent == len(done) == len(destroyed) == 1500 and runner.active_count == 0:
            loop.quit()

    timer.timeout.connect(tick)
    guard.setSingleShot(True)
    guard.timeout.connect(loop.quit)
    timer.start(0)
    guard.start(20_000)
    try:
        loop.exec()
        assert sent == len(done) == len(destroyed) == 1500
        assert all(destroyed)
    finally:
        timer.stop()
        guard.stop()
        runner.shutdown()


_LAST_REFERENCE_SCRIPT = """
import gc
from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QApplication, QWidget
from asymmetry.gui.tasks import TaskRunner

class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.tasks = TaskRunner(self)

    def on_finished(self, _result):
        windows.clear()  # From here only the task's callback holds this window.

app = QApplication([])
gc.disable()  # Only reference counting may free the window.
for _ in range(20):
    windows = [Window()]
    loop = QEventLoop()
    windows[0].destroyed.connect(loop.quit)
    windows[0].tasks.start(lambda _worker: None, on_finished=windows[0].on_finished)
    loop.exec()
print("released")
"""


def test_finished_task_can_release_the_last_reference_to_its_window() -> None:
    result = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", _LAST_REFERENCE_SCRIPT],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "released"
