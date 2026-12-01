"""D9: crash-safe autosave — timer arming, the write itself, and recovery on open.

``_mark_dirty`` arms a single-shot ``QTimer`` (interval from the
``project/autosave_interval_minutes`` QSettings key, default 5 minutes, ``0``
disables); firing it writes ``<stem>.autosave.asymp`` beside the project
through the same ``save_project`` used for a real save, without touching
``_current_project_path``, the window title or the dirty flag. A real save
deletes any stale autosave; opening a project whose autosave is newer offers
to recover it.
"""

from __future__ import annotations

import os
import time

import pytest

pytestmark = [pytest.mark.gui, pytest.mark.real_save_guard]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QLockFile, QSettings, QThread, QTimer  # noqa: E402
from PySide6.QtGui import QCloseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

import asymmetry.gui.mainwindow as mw_module  # noqa: E402
import asymmetry.gui.utils.project_autosave as autosave_module  # noqa: E402
import asymmetry.gui.utils.project_preparation as preparation_module  # noqa: E402
from asymmetry.core.project.schema import save_project as core_save_project  # noqa: E402
from asymmetry.gui.mainwindow import MainWindow  # noqa: E402
from asymmetry.gui.shell import ProjectShell  # noqa: E402
from asymmetry.gui.utils.untitled_autosave import (  # noqa: E402
    UntitledAutosave,
    recoverable_autosaves,
)
from tests._qt_helpers import wait_for  # noqa: E402


@pytest.fixture
def untitled_shell(qapp):
    shell = ProjectShell()
    shell.add_project()
    yield shell
    for page in shell.pages():
        page._clear_dirty()
    shell.close()


def _run_startup_recovery(shell):
    shell.show()
    shell.recover_untitled_autosaves()
    wait_for(lambda: shell._startup_tasks.active_count == 0, QApplication.instance())


def _select_startup_recovery(monkeypatch, shell, choice="Recover", before_click=None):
    execute = QMessageBox.exec

    def run_dialog(box):
        def click():
            if before_click is not None:
                before_click(box)
            button = next((button for button in box.buttons() if button.text() == choice), None)
            if button is None:
                box.reject()
            else:
                button.click()

        QTimer.singleShot(0, box, click)
        return execute(box)

    with monkeypatch.context() as patch:
        patch.setattr(QMessageBox, "exec", run_dialog)
        _run_startup_recovery(shell)


@pytest.mark.parametrize("legacy", [False, True])
def test_startup_recovers_runs_and_fits_into_a_dirty_untitled_tab(
    qapp, tmp_path, monkeypatch, untitled_shell, legacy
) -> None:
    from tests.project.test_source_decisions import owned_project

    source, state = owned_project(tmp_path)
    run = state["datasets"][0]["run_number"]
    directory = tmp_path / "app-data" / "autosave"
    directory.mkdir(parents=True)
    original = directory / ("untitled.autosave.asymp" if legacy else "untitled-run.autosave.asymp")
    core_save_project(state, original)
    original_snapshot = original.read_bytes()
    start = untitled_shell.current_page()

    _select_startup_recovery(monkeypatch, untitled_shell)

    recovered = untitled_shell.current_page()
    wait_for(lambda: not recovered._project_save_active, qapp)
    assert untitled_shell.pages() == [start, recovered]
    assert recovered._dirty and recovered._current_project_path is None
    assert recovered._data_browser.get_dataset(run).run.source_file == str(source)
    datasets = recovered.collect_project_state()["datasets"]
    fits = datasets[0]["representations"]["time_fb_asymmetry"]["single_fits"][""]["fits"]
    assert fits[0]["fit_id"] == "original"
    active = recovered._autosave.path()
    assert active.read_bytes() == original_snapshot
    assert original.exists() == (not legacy)
    assert recoverable_autosaves(directory) == []

    target = tmp_path / "recovered.asymp"
    monkeypatch.setattr(recovered, "_prompt_save_project_path", lambda: str(target))
    recovered._on_save_project()
    wait_for(lambda: not recovered._project_save_active, qapp)
    assert target.exists()
    assert not active.exists()


def test_failed_startup_recovery_keeps_snapshot_available(
    qapp, tmp_path, monkeypatch, untitled_shell
) -> None:
    directory = tmp_path / "app-data" / "autosave"
    directory.mkdir(parents=True)
    snapshot = directory / "untitled-malformed.autosave.asymp"
    snapshot.write_text("{broken")
    start = untitled_shell.current_page()
    messages = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: messages.append(args[-1]))

    _select_startup_recovery(monkeypatch, untitled_shell)

    assert messages
    assert untitled_shell.pages() == [start]
    assert snapshot.read_text() == "{broken"
    assert [candidate.path for candidate in recoverable_autosaves(directory)] == [snapshot]


def test_restore_error_keeps_failed_snapshot_and_recovers_next(
    tmp_path, monkeypatch, untitled_shell
):
    from asymmetry.core.project import CURRENT_SCHEMA_VERSION
    from tests.project.test_source_decisions import owned_project

    initial = untitled_shell.current_page()
    directory = initial._autosave.path().parent
    directory.mkdir(parents=True)
    valid = directory / "untitled-valid.autosave.asymp"
    malformed = directory / "untitled-invalid-plot.autosave.asymp"
    _source, state = owned_project(tmp_path)
    core_save_project(state, valid)
    core_save_project(
        {
            "schema_version": CURRENT_SCHEMA_VERSION,
            "datasets": [],
            "plot_state": {"fit_components": [{"y": ["bad"]}]},
        },
        malformed,
    )
    os.utime(valid, (1, 1))
    original = malformed.read_bytes()
    messages = []
    monkeypatch.setattr(initial._log_panel, "log", messages.append)

    _select_startup_recovery(monkeypatch, untitled_shell)

    recovered = untitled_shell.current_page()
    assert untitled_shell.pages() == [initial, recovered]
    assert recovered._dirty
    assert recovered._data_browser.get_dataset(state["datasets"][0]["run_number"]) is not None
    assert recovered._autosave.path() == valid
    assert any(malformed.name in message and "bad" in message for message in messages)
    assert malformed.read_bytes() == original
    assert [candidate.path for candidate in recoverable_autosaves(directory)] == [malformed]


@pytest.mark.parametrize("stage", ["discovery", "claim"])
def test_lock_error_on_one_snapshot_keeps_other_candidates(
    monkeypatch, untitled_shell, stage
) -> None:
    initial = untitled_shell.current_page()
    directory = initial._autosave.path().parent
    directory.mkdir(parents=True)
    unavailable = directory / "untitled-unlockable.autosave.asymp"
    valid = directory / "untitled-good.autosave.asymp"
    for path in (unavailable, valid):
        core_save_project(initial.collect_project_state(), path)
    original = unavailable.read_bytes()
    claim = UntitledAutosave.claim
    blocked = iter((stage == "discovery", True))
    messages = []

    def claim_snapshot(path):
        if path == unavailable and next(blocked):
            raise OSError("Could not create lock sidecar")
        return claim(path)

    monkeypatch.setattr(UntitledAutosave, "claim", claim_snapshot)
    monkeypatch.setattr(initial._log_panel, "log", messages.append)
    _select_startup_recovery(monkeypatch, untitled_shell)

    recovered = untitled_shell.current_page()
    assert untitled_shell.pages() == [initial, recovered]
    assert recovered._autosave.path() == valid
    assert any(unavailable.name in message and "lock sidecar" in message for message in messages)
    assert unavailable.read_bytes() == original


def test_legacy_move_keeps_committed_lease_when_cancelled_after_rename(
    qapp, monkeypatch, win
) -> None:
    from threading import Event

    destination = win._autosave.path()
    directory = destination.parent
    directory.mkdir(parents=True)
    legacy = directory / "untitled.autosave.asymp"
    original = b'{"legacy": true}'
    legacy.write_bytes(original)
    snapshot = UntitledAutosave.claim(legacy)
    assert snapshot is not None
    moved, deliver = Event(), Event()
    ran_on_gui = []
    gui_thread = qapp.thread()
    move_to = UntitledAutosave.move_to

    def pause_after_move(claim, path):
        ran_on_gui.append(QThread.currentThread() == gui_thread)
        owned = move_to(claim, path)
        moved.set()
        deliver.wait(5)
        return owned

    monkeypatch.setattr(UntitledAutosave, "move_to", pause_after_move)
    win._autosave._move_legacy_snapshot(snapshot)
    _, worker = win._tasks._live[-1]
    try:
        wait_for(moved.is_set, qapp)
        worker.cancel()
    finally:
        deliver.set()
    wait_for(lambda: not win._project_save_active, qapp)

    assert ran_on_gui == [False]
    assert not legacy.exists()
    assert destination.read_bytes() == original
    assert recoverable_autosaves(directory) == []


def test_combined_recovery_reuses_snapshot_for_next_autosave(
    qapp, tmp_path, monkeypatch, untitled_shell
) -> None:
    from asymmetry.core.io import load
    from asymmetry.core.io.nexus_writer import write_nexus_v1
    from asymmetry.core.project import CURRENT_SCHEMA_VERSION
    from tests.core.test_workflow_reduction import _continuous_run

    datasets = []
    for number in (7, 8):
        run = _continuous_run(0)
        run.run_number = number
        run.metadata["run_number"] = number
        source = tmp_path / f"run-{number}.nxs"
        write_nexus_v1(run, source)
        loaded = load(str(source))
        assert loaded.run_number == number
        datasets.append(
            {
                "run_number": number,
                "source_file": str(source),
                "source_binding": loaded.run.source_binding.to_dict(),
            }
        )
    directory = untitled_shell.current_page()._autosave.path().parent
    directory.mkdir(parents=True)
    original = directory / "untitled-combined.autosave.asymp"
    core_save_project(
        {
            "schema_version": CURRENT_SCHEMA_VERSION,
            "datasets": datasets,
            "combined_datasets": [{"combined_run_number": -1, "source_run_numbers": [7, 8]}],
        },
        original,
    )

    _select_startup_recovery(monkeypatch, untitled_shell)
    page = untitled_shell.current_page()
    assert page._dirty
    browser = page._data_browser
    assert [dataset.run_number for dataset in browser.all_datasets()] == [-1]
    assert [dataset.run_number for dataset in browser.get_combined_source_datasets(-1)] == [7, 8]
    assert page._autosave.path() == original
    page._autosave.timer.stop()
    page._autosave.write()
    wait_for(lambda: not page._project_save_active, qapp)
    assert list(directory.glob("*.asymp")) == [original]


def test_history_only_recovery_keeps_original_bytes_until_a_real_save(
    qapp, tmp_path, monkeypatch, untitled_shell
) -> None:
    from tests.io.test_acquisition_content import acquisition
    from tests.project.test_source_decisions import owned_project

    _source, state = owned_project(tmp_path)
    directory = tmp_path / "app-data" / "autosave"
    directory.mkdir(parents=True)
    original = directory / "untitled-history.autosave.asymp"
    core_save_project(state, original)
    original_bytes = original.read_bytes()
    acquisition(tmp_path, 5)

    def choose(box):
        label = {
            "Recover Untitled Projects": "Recover",
            "Source Content Changed": "Open History Only",
        }[box.windowTitle()]
        box._selected = next(button for button in box.buttons() if button.text() == label)
        return 0

    monkeypatch.setattr(QMessageBox, "exec", choose)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: box._selected)
    _run_startup_recovery(untitled_shell)

    recovered = untitled_shell.current_page()
    assert recovered._dirty and not recovered._data_browser.all_datasets()
    active = recovered._autosave.path()
    assert active != original
    recovered._autosave.timer.stop()
    recovered._autosave.write()
    wait_for(lambda: not recovered._project_save_active, qapp)
    assert active.is_file()
    assert original.read_bytes() == original_bytes
    assert recoverable_autosaves(directory) == []

    target = tmp_path / "history.asymp"
    monkeypatch.setattr(recovered, "_prompt_save_project_path", lambda: str(target))
    recovered._on_save_project()
    wait_for(lambda: not recovered._project_save_active, qapp)
    assert target.is_file()
    assert not original.exists()
    assert not active.exists()


def test_quit_keeps_live_leases_until_all_tabs_accept(qapp, monkeypatch, untitled_shell) -> None:
    first = untitled_shell.current_page()
    second = untitled_shell.add_project()
    for page in (first, second):
        page._mark_dirty()
        page._autosave.timer.stop()
        page._autosave.write()
        wait_for(lambda: not page._project_save_active, qapp)
    first_path = first._autosave.path()
    second_path = second._autosave.path()
    buttons = QMessageBox.StandardButton
    choices = iter((buttons.Discard, buttons.Cancel))
    monkeypatch.setattr(QMessageBox, "exec", lambda box: box.button(next(choices)).click())
    assert not untitled_shell.close()
    assert recoverable_autosaves(first_path.parent) == []

    def discard_all(box):
        next(button for button in box.buttons() if button.text() == "Discard All").click()

    monkeypatch.setattr(QMessageBox, "exec", discard_all)
    assert untitled_shell.close()
    assert {entry.path for entry in recoverable_autosaves(first_path.parent)} == {
        first_path,
        second_path,
    }


def test_save_as_outrun_by_an_edit_keeps_untitled_snapshot_locked(qapp, tmp_path, win) -> None:
    win._mark_dirty()
    original = win._autosave.path()
    win._autosave.write()
    wait_for(lambda: not win._project_save_active, qapp)
    assert original.is_file()
    target = str(tmp_path / "named.asymp")

    win._write_project(target)
    win._mark_dirty()
    wait_for(lambda: not win._project_save_active, qapp)
    assert win._current_project_path == target
    assert win._dirty
    assert original.is_file()
    assert recoverable_autosaves(original.parent) == []

    win._on_save_project()
    wait_for(lambda: not win._project_save_active, qapp)
    assert not original.exists()


@pytest.mark.parametrize("route", ["save", "save_as", "close"])
def test_named_save_refuses_to_replace_managed_snapshot(
    qapp, tmp_path, monkeypatch, win, route
) -> None:
    win._mark_dirty()
    snapshot = win._autosave.path()
    win._autosave.write()
    wait_for(lambda: not win._project_save_active, qapp)
    original = snapshot.read_bytes()
    messages = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: messages.append(args[-1]))
    monkeypatch.setattr(win, "_prompt_save_project_path", lambda: str(snapshot))
    if route == "save":
        win._current_project_path = str(snapshot)
        win._on_save_project()
        win._current_project_path = None
    elif route == "save_as":
        win._on_save_project_as()
    else:
        monkeypatch.setattr(QMessageBox, "warning", lambda *args: QMessageBox.StandardButton.Save)
        assert not win.close()
    assert any("untitled autosave namespace" in message for message in messages)
    assert not win._project_save_active
    assert win._dirty
    assert snapshot.read_bytes() == original


def test_named_save_refuses_aliases_into_managed_autosaves(tmp_path, monkeypatch, win) -> None:
    directory = win._autosave.path().parent
    directory.mkdir(parents=True)
    legacy = directory / "untitled.autosave.asymp"
    legacy.write_text("{}")
    directory_alias = tmp_path / "directory-alias"
    file_alias = tmp_path / "file-alias.asymp"
    try:
        directory_alias.symlink_to(directory, target_is_directory=True)
        file_alias.symlink_to(legacy)
    except OSError:
        pytest.skip("Filesystem symlinks unavailable")
    messages = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: messages.append(args[-1]))
    for path in (directory_alias / "untitled.asymp", file_alias):
        win._write_project(str(path))
    assert len(messages) == 2
    assert all("untitled autosave namespace" in message for message in messages)
    assert not (directory / "untitled.asymp").exists()
    assert file_alias.is_symlink()
    assert legacy.read_text() == "{}"


def test_save_as_to_old_named_sibling_keeps_committed_file(qapp, tmp_path, win) -> None:
    win._current_project_path = str(tmp_path / "project.asymp")
    win._mark_dirty()
    target = win._autosave.path()

    win._write_project(str(target))
    wait_for(lambda: not win._project_save_active, qapp)

    assert win._current_project_path == str(target)
    assert target.is_file()


@pytest.mark.parametrize("action", ["close", "save_as"])
def test_untitled_tab_cleanup_keeps_other_tabs_snapshot(
    qapp, tmp_path, monkeypatch, untitled_shell, action
) -> None:
    dirty = untitled_shell.current_page()
    other = untitled_shell.add_project()
    for page in (dirty, other):
        page._mark_dirty()
        page._autosave.timer.stop()
        page._autosave.write()
        wait_for(lambda: not page._project_save_active, qapp)
    dirty_snapshot = dirty._autosave.path()
    other_snapshot = other._autosave.path()
    assert dirty_snapshot != other_snapshot
    assert dirty_snapshot.is_file() and other_snapshot.is_file()

    if action == "close":
        other._clear_dirty()
        untitled_shell.close_page(other)
        assert untitled_shell.pages() == [dirty]
    else:
        target = tmp_path / "saved.asymp"
        monkeypatch.setattr(other, "_prompt_save_project_path", lambda: str(target))
        other._on_save_project_as()
        wait_for(lambda: not other._project_save_active, qapp)
        assert target.is_file()
    assert not other_snapshot.exists()
    assert dirty_snapshot.exists()


def test_discovery_offers_legacy_and_unlocked_snapshots_only(tmp_path) -> None:
    names = (
        "untitled.autosave.asymp",
        "untitled-first.autosave.asymp",
        "untitled-live.autosave.asymp",
        "untitled-first.autosave.asymp.bak",
        "saved.autosave.asymp",
    )
    for name in names:
        (tmp_path / name).write_text("{}")
    live = QLockFile(str(tmp_path / "untitled-live.autosave.asymp.lock"))
    live.setStaleLockTime(0)
    assert live.tryLock(0)
    try:
        offered = recoverable_autosaves(tmp_path)
        assert {snapshot.path.name for snapshot in offered} == set(names[:2])
    finally:
        live.unlock()


def test_recovery_reclaims_snapshot_and_checks_it_is_still_the_offered_file(tmp_path) -> None:
    path = tmp_path / "untitled-project.autosave.asymp"
    path.write_text("{}")
    (candidate,) = recoverable_autosaves(tmp_path)
    claim = candidate.claim()
    assert claim is not None
    try:
        assert candidate.claim() is None
        assert recoverable_autosaves(tmp_path) == []
    finally:
        claim.release()
    second = candidate.claim()
    assert second is not None
    second.release()

    original_time = path.stat().st_mtime_ns
    path.write_text('{"replacement": true}')
    os.utime(path, ns=(original_time + 1_000_000_000, original_time + 1_000_000_000))
    assert candidate.claim() is None
    assert path.exists()


def test_legacy_snapshot_moves_without_releasing_the_live_lease(tmp_path) -> None:
    legacy = tmp_path / "untitled.autosave.asymp"
    legacy.write_text('{"previous": true}')
    (candidate,) = recoverable_autosaves(tmp_path)
    claim = candidate.claim()
    assert claim is not None
    path = tmp_path / "untitled-new.autosave.asymp"
    moved = claim.move_to(path)
    try:
        assert not legacy.exists()
        assert path.read_text() == '{"previous": true}'
        assert recoverable_autosaves(tmp_path) == []
    finally:
        moved.release()
        claim.release()
    assert [candidate.path for candidate in recoverable_autosaves(tmp_path)] == [path]


@pytest.mark.parametrize("choice", ["Discard", "Later"])
def test_shell_startup_dialog_keeps_live_snapshots(qapp, tmp_path, monkeypatch, choice) -> None:
    import asymmetry.gui.shell as shell_module

    directory = tmp_path / "app-data" / "autosave"
    directory.mkdir(parents=True)
    legacy = directory / "untitled.autosave.asymp"
    legacy.write_text("{}")
    offered_but_claimed = directory / "untitled-claimed.autosave.asymp"
    offered_but_claimed.write_text("{}")
    live_lock = QLockFile(f"{offered_but_claimed}.lock")
    live_lock.setStaleLockTime(0)
    shell = ProjectShell()
    start = shell.add_project()
    shown = []
    ran_on_gui = []
    scan = shell_module.recoverable_autosaves
    act = shell_module.act_on_autosaves

    def record_scan(*args, **kwargs):
        ran_on_gui.append(QThread.currentThread() == qapp.thread())
        return scan(*args, **kwargs)

    def record_action(*args, **kwargs):
        ran_on_gui.append(QThread.currentThread() == qapp.thread())
        return act(*args, **kwargs)

    monkeypatch.setattr(shell_module, "recoverable_autosaves", record_scan)
    monkeypatch.setattr(shell_module, "act_on_autosaves", record_action)

    def claim_after_listing(dialog):
        shown.append(dialog.windowTitle())
        live_lock.tryLock(0)

    try:
        _select_startup_recovery(monkeypatch, shell, choice, claim_after_listing)

        assert shown == ["Recover Untitled Projects"]
        assert ran_on_gui == ([False, False] if choice == "Discard" else [False])
        assert live_lock.isLocked()
        assert shell.pages() == [start]
        assert offered_but_claimed.exists()
        assert legacy.exists() == (choice == "Later")
    finally:
        live_lock.unlock()


def test_cancelled_batch_releases_already_claimed_snapshots(tmp_path) -> None:
    from types import SimpleNamespace

    from asymmetry.gui.tasks import TaskCancelledError
    from asymmetry.gui.utils.untitled_autosave import act_on_autosaves

    for name in ("untitled-one.autosave.asymp", "untitled-two.autosave.asymp"):
        (tmp_path / name).write_text("{}")
    candidates = recoverable_autosaves(tmp_path)
    checkpoints = iter([False, True])
    worker = SimpleNamespace(is_cancelled=lambda: next(checkpoints))
    with pytest.raises(TaskCancelledError):
        act_on_autosaves(worker, candidates, discard=False)
    assert recoverable_autosaves(tmp_path) == candidates


def test_cancelled_dialog_releases_batch_delivered_after_cancel(qapp, tmp_path, win) -> None:
    from threading import Event

    from asymmetry.gui.utils.untitled_autosave import (
        AutosaveBatch,
        act_on_autosaves,
    )

    (tmp_path / "untitled-delayed.autosave.asymp").write_text("{}")
    candidates = recoverable_autosaves(tmp_path)
    dialog = preparation_module.ProjectPreparation(win, on_abandoned=AutosaveBatch.release)
    ready = Event()
    deliver = Event()

    def prepare(worker):
        batch = act_on_autosaves(worker, candidates, discard=False)
        ready.set()
        deliver.wait(5)
        return batch

    def cancel_when_claimed():
        if ready.is_set():
            cancel_timer.stop()
            dialog.cancel_preparation()

    cancel_timer = QTimer(dialog)
    cancel_timer.timeout.connect(cancel_when_claimed)
    cancel_timer.start(1)
    try:
        assert dialog.run(win._tasks, operation=prepare) is None
        assert recoverable_autosaves(tmp_path) == []
    finally:
        cancel_timer.stop()
        deliver.set()
    wait_for(lambda: recoverable_autosaves(tmp_path) == candidates, qapp)


@pytest.fixture
def win(qapp: QApplication) -> MainWindow:
    settings = QSettings()
    settings.setValue(mw_module._UI_SCALE_SETTINGS_KEY, 1.0)
    w = MainWindow()
    w.show()
    qapp.processEvents()
    return w


def _patch_recovery_choice(monkeypatch, choice: str) -> None:
    """Patch the D9 recovery dialog in mainwindow to auto-select *choice*.

    *choice* is ``load`` / ``open`` / ``cancel``, matching the "Load
    autosave" / "Open saved file" / "Cancel" buttons.
    """
    label = {
        "load": "Load autosave",
        "open": "Open saved file",
        "cancel": "Cancel",
    }[choice]

    class _Box:
        Icon = QMessageBox.Icon
        ButtonRole = QMessageBox.ButtonRole
        StandardButton = QMessageBox.StandardButton

        def __init__(self, *args, **kwargs) -> None:
            self._buttons: dict[str, object] = {}
            self._clicked: object = None

        def setIcon(self, *a) -> None: ...  # noqa: N802
        def setWindowTitle(self, *a) -> None: ...  # noqa: N802
        def setText(self, *a) -> None: ...  # noqa: N802
        def setDefaultButton(self, *a) -> None: ...  # noqa: N802

        def addButton(self, arg, role=None) -> object:  # noqa: N802
            btn = object()
            key = arg if isinstance(arg, str) else "Cancel"
            self._buttons[key] = btn
            return btn

        def exec(self) -> int:  # noqa: A003
            self._clicked = self._buttons[label]
            return 0

        def clickedButton(self) -> object:  # noqa: N802
            return self._clicked

    monkeypatch.setattr(mw_module, "QMessageBox", _Box)


# ── timer arming ──────────────────────────────────────────────────────────


def test_mark_dirty_arms_first_snapshot_then_uses_configured_interval(
    win: MainWindow, qapp: QApplication, monkeypatch
) -> None:
    monkeypatch.setattr(autosave_module, "autosave_interval_minutes", lambda: 7)
    assert not win._autosave.timer.isActive()

    win._mark_dirty()

    assert win._autosave.timer.isActive()
    assert win._autosave.timer.interval() == 60_000
    win._autosave.timer.stop()
    win._autosave.write()
    wait_for(lambda: not win._project_save_active, qapp)
    assert win._autosave.timer.isActive()
    assert win._autosave.timer.interval() == 7 * 60_000


def test_mark_dirty_does_not_rearm_an_already_running_timer(win: MainWindow, monkeypatch) -> None:
    monkeypatch.setattr(autosave_module, "autosave_interval_minutes", lambda: 5)
    win._mark_dirty()
    win._autosave.timer.start(123)  # simulate a timer already ticking down

    win._mark_dirty()

    assert win._autosave.timer.interval() == 123


def test_interval_zero_never_arms_the_timer(win: MainWindow, monkeypatch) -> None:
    monkeypatch.setattr(autosave_module, "autosave_interval_minutes", lambda: 0)

    win._mark_dirty()

    assert not win._autosave.timer.isActive()


def test_clear_dirty_stops_the_timer(win: MainWindow, monkeypatch) -> None:
    monkeypatch.setattr(autosave_module, "autosave_interval_minutes", lambda: 5)
    win._mark_dirty()
    assert win._autosave.timer.isActive()

    win._clear_dirty()

    assert not win._autosave.timer.isActive()


# ── firing the timer ────────────────────────────────────────────────────


def test_autosave_timeout_writes_snapshot_and_leaves_session_unchanged(
    win: MainWindow, qapp: QApplication, tmp_path, monkeypatch
) -> None:
    proj_path = tmp_path / "proj.asymp"
    win._current_project_path = str(proj_path)
    win._mark_dirty()
    original_title = win.windowTitle()

    recorded: list[str] = []

    def _record(state, path, **kwargs):
        recorded.append(str(path))
        assert kwargs == {"backup": False}
        core_save_project(state, path, **kwargs)

    monkeypatch.setattr(autosave_module, "save_project", _record)

    win._autosave.write()
    wait_for(lambda: not win._project_save_active, qapp, timeout_s=5.0)

    expected = tmp_path / "proj.autosave.asymp"
    assert recorded == [str(expected)]
    assert expected.exists()
    assert not proj_path.exists(), "autosave must never touch the real project file"
    assert win._dirty is True
    assert win._current_project_path == str(proj_path)
    assert win.windowTitle() == original_title


def test_autosave_timeout_does_nothing_when_clean(win: MainWindow, monkeypatch) -> None:
    called = []
    monkeypatch.setattr(autosave_module, "save_project", lambda *a, **k: called.append(1))

    win._autosave.write()

    assert called == []


def test_autosave_timeout_skips_and_rearms_when_a_save_is_active(
    win: MainWindow, monkeypatch
) -> None:
    win._current_project_path = "unused.asymp"
    win._mark_dirty()
    win._project_save_active = True
    called = []
    monkeypatch.setattr(win, "collect_project_state", lambda: called.append(1))
    win._autosave.timer.stop()

    win._autosave.write()

    assert called == [], "must not collect/write while a real save is in flight"
    assert win._autosave.timer.isActive(), "must retry once the active save clears"


# ── interaction with a real save ────────────────────────────────────────


def test_successful_save_deletes_existing_autosave(
    win: MainWindow, qapp: QApplication, tmp_path, monkeypatch
) -> None:
    proj_path = tmp_path / "proj.asymp"
    autosave_path = tmp_path / "proj.autosave.asymp"
    autosave_path.write_text("{}")
    monkeypatch.setattr(mw_module, "save_project", lambda *a, **k: None)

    win._write_project(str(proj_path))
    wait_for(lambda: not win._project_save_active, qapp, timeout_s=5.0)

    assert not autosave_path.exists()


def test_clean_close_deletes_leftover_autosave(win: MainWindow, tmp_path) -> None:
    win._current_project_path = str(tmp_path / "proj.asymp")
    autosave_path = tmp_path / "proj.autosave.asymp"
    autosave_path.write_text("{}")
    assert win._dirty is False

    event = QCloseEvent()
    win.closeEvent(event)

    assert not autosave_path.exists()


def test_dirty_close_via_discard_leaves_autosave_in_place(
    win: MainWindow, tmp_path, monkeypatch
) -> None:
    win._current_project_path = str(tmp_path / "proj.asymp")
    autosave_path = tmp_path / "proj.autosave.asymp"
    autosave_path.write_text("{}")
    win._mark_dirty()
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Discard),
    )

    event = QCloseEvent()
    win.closeEvent(event)

    assert autosave_path.exists()


def test_save_as_deletes_the_autosave_the_session_actually_wrote(
    win: MainWindow, qapp: QApplication, tmp_path, monkeypatch
) -> None:
    """The untitled session's app-data snapshot goes, not only the new path's sibling.

    An untitled session autosaves under the app-data directory; ``Save As``
    then moves ``_current_project_path``, so deleting "this session's autosave"
    after the move looked beside the *new* file and left the real one behind.
    """
    monkeypatch.setattr(autosave_module, "autosave_interval_minutes", lambda: 5)
    assert win._current_project_path is None
    win._mark_dirty()
    untitled_autosave = win._autosave.path()

    win._autosave.write()
    wait_for(lambda: not win._project_save_active, qapp, timeout_s=5.0)
    assert untitled_autosave.exists()

    target = tmp_path / "new.asymp"
    win._write_project(str(target))
    wait_for(lambda: not win._project_save_active, qapp, timeout_s=5.0)

    assert win._current_project_path == str(target)
    assert target.exists()
    assert not untitled_autosave.exists()


def test_a_save_the_session_outruns_leaves_it_dirty_and_keeps_the_autosave(
    win: MainWindow, tmp_path, monkeypatch
) -> None:
    """Work done while a write is in flight is not in the file, so it stays unsaved."""
    monkeypatch.setattr(autosave_module, "autosave_interval_minutes", lambda: 5)
    proj_path = tmp_path / "proj.asymp"
    win._current_project_path = str(proj_path)
    autosave_path = tmp_path / "proj.autosave.asymp"
    autosave_path.write_text("{}")
    win._mark_dirty()

    finished_callbacks: list = []
    monkeypatch.setattr(
        win._tasks,
        "start",
        lambda _fn, on_finished=None, on_error=None: finished_callbacks.append(on_finished),
    )
    monkeypatch.setattr(mw_module, "save_project", lambda *a, **k: None)

    win._write_project(str(proj_path))
    # The user keeps working while the write is in flight.
    win._mark_dirty()
    finished_callbacks[0](None)

    assert win._dirty is True, "the edit made mid-write is not in the saved file"
    assert autosave_path.exists(), "…so its only other record must survive"
    assert win._autosave.timer.isActive()
    assert win._project_save_active is False
    assert win._current_project_path == str(proj_path)


# ── recovery on open ─────────────────────────────────────────────────────


def _write_project_pair(win: MainWindow, tmp_path):
    """Write a real project file and a newer autosave sibling; return their paths."""
    proj_path = tmp_path / "proj.asymp"
    autosave_path = tmp_path / "proj.autosave.asymp"
    state = win.collect_project_state()
    core_save_project(state, proj_path)
    core_save_project(state, autosave_path)
    future = time.time() + 10
    os.utime(autosave_path, (future, future))
    return proj_path, autosave_path


def test_open_with_newer_autosave_prompts_and_load_reads_the_autosave(
    win: MainWindow, qapp: QApplication, tmp_path, monkeypatch
) -> None:
    proj_path, autosave_path = _write_project_pair(win, tmp_path)
    real_load_project = preparation_module.load_prepared_project
    calls: list[str] = []

    def _recording_load(path, **kwargs):
        calls.append(str(path))
        return real_load_project(path, **kwargs)

    monkeypatch.setattr(preparation_module, "load_prepared_project", _recording_load)
    _patch_recovery_choice(monkeypatch, "load")

    win._open_project_file(str(proj_path))
    qapp.processEvents()

    assert calls == [str(autosave_path)]
    assert win._current_project_path == str(proj_path)
    assert win._dirty is True


def test_open_with_newer_autosave_open_saved_file_reads_the_project(
    win: MainWindow, qapp: QApplication, tmp_path, monkeypatch
) -> None:
    proj_path, autosave_path = _write_project_pair(win, tmp_path)
    real_load_project = preparation_module.load_prepared_project
    calls: list[str] = []

    def _recording_load(path, **kwargs):
        calls.append(str(path))
        return real_load_project(path, **kwargs)

    monkeypatch.setattr(preparation_module, "load_prepared_project", _recording_load)
    _patch_recovery_choice(monkeypatch, "open")

    win._open_project_file(str(proj_path))
    qapp.processEvents()

    assert calls == [str(proj_path)]
    assert win._current_project_path == str(proj_path)
    assert win._dirty is False
    assert autosave_path.exists(), "declining recovery must leave the autosave in place"


def test_open_with_newer_autosave_cancel_aborts_the_open(
    win: MainWindow, qapp: QApplication, tmp_path, monkeypatch
) -> None:
    proj_path, _autosave_path = _write_project_pair(win, tmp_path)
    calls: list[str] = []
    monkeypatch.setattr(
        preparation_module, "load_prepared_project", lambda path: calls.append(path)
    )
    _patch_recovery_choice(monkeypatch, "cancel")
    win._current_project_path = None

    win._open_project_file(str(proj_path))
    qapp.processEvents()

    assert calls == []
    assert win._current_project_path is None


def test_open_without_a_newer_autosave_opens_normally_without_prompting(
    win: MainWindow, qapp: QApplication, tmp_path, monkeypatch
) -> None:
    proj_path = tmp_path / "solo.asymp"
    core_save_project(win.collect_project_state(), proj_path)

    class _NoPromptExpected:
        def __init__(self, *a, **k) -> None:
            raise AssertionError("must not prompt when there is no autosave to recover")

    monkeypatch.setattr(mw_module, "QMessageBox", _NoPromptExpected)

    win._open_project_file(str(proj_path))
    qapp.processEvents()

    assert win._current_project_path == str(proj_path)
    assert win._dirty is False
