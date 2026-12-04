"""Project rejection must precede replacement of unsaved analysis state."""

import json

import pytest
from PySide6.QtWidgets import QMessageBox

from asymmetry.core.project.schema import CURRENT_SCHEMA_VERSION, save_project
from asymmetry.gui.mainwindow import MainWindow
from tests.gui.test_project_shell import _ds

pytestmark = pytest.mark.gui


@pytest.mark.parametrize("datasets", ["invalid", {}, [{"run_number": 7, "source_file": []}]])
def test_malformed_open_preserves_unsaved_work(qapp, tmp_path, monkeypatch, datasets):
    window = MainWindow()
    dataset = _ds(11)
    window._data_browser.add_dataset(dataset)
    window._mark_dirty()
    model = window._project_model
    profiles = window._grouping_profiles
    window._current_project_path = str(tmp_path / "existing.asymp")
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    path = tmp_path / "malformed.asymp"
    path.write_text(json.dumps({"schema_version": CURRENT_SCHEMA_VERSION, "datasets": datasets}))

    window._open_project_file(str(path))

    assert window._data_browser.get_dataset(11) is dataset
    assert window._project_model is model
    assert window._grouping_profiles is profiles
    assert window._dirty
    assert window._current_project_path == str(tmp_path / "existing.asymp")
    assert len(errors) == 1
    assert "datasets" in errors[0]
    window._clear_dirty()
    window.close()


def test_direct_restore_rejects_before_mutation(qapp, tmp_path):
    window = MainWindow()
    window._data_browser.add_dataset(_ds())
    profiles = window._grouping_profiles
    with pytest.raises(ValueError, match="datasets"):
        window.restore_project_state(
            {"schema_version": CURRENT_SCHEMA_VERSION, "datasets": "bad"},
            str(tmp_path / "bad.asymp"),
        )
    assert window._data_browser.get_dataset(11) is not None
    assert window._grouping_profiles is profiles
    assert window._dirty


@pytest.mark.parametrize("action", ["cancel", "close", "new", "supersede"])
@pytest.mark.parametrize("phase", ["prepare", "verify", "decide"])
def test_pre_apply_cancel_retains_work_and_discards_late_result(
    qapp, tmp_path, monkeypatch, action, phase
):
    import threading
    from time import monotonic

    from PySide6.QtCore import QTimer

    import asymmetry.gui.utils.project_preparation as module
    from tests._qt_helpers import wait_for

    window = MainWindow()
    dataset = _ds()
    window._data_browser.add_dataset(dataset)
    window._mark_dirty()
    state = window.collect_project_state()
    path = tmp_path / "valid.asymp"
    path.write_text(json.dumps(state))
    release = threading.Event()
    entered = threading.Event()
    if phase != "prepare":
        import asymmetry.gui.utils.project_sources as module
    attribute = {
        "prepare": "load_prepared_project",
        "verify": "verify_project_sources",
        "decide": "apply_source_decisions",
    }[phase]
    real_load = getattr(module, attribute)

    def delayed(*args, **kwargs):
        entered.set()
        release.wait(5)
        return real_load(*args)  # Deliberately finish despite cancellation.

    monkeypatch.setattr(module, attribute, delayed)
    beats = []
    visible = []
    timer = QTimer(window)
    timer.setInterval(1)
    timer.timeout.connect(lambda: beats.append(1))
    timer.start()
    visibility_deadline = None

    def cancel():
        nonlocal visibility_deadline

        if not entered.is_set() or len(beats) < 3:
            QTimer.singleShot(1, window, cancel)
            return
        from asymmetry.gui.utils.project_preparation import ProjectPreparation

        dialogs = window.findChildren(ProjectPreparation)
        dialog = next(d for d in dialogs if d._loop.isRunning())
        if visibility_deadline is None:
            visibility_deadline = monotonic() + 2
        if not dialog.isVisible() and monotonic() < visibility_deadline:
            QTimer.singleShot(1, window, cancel)
            return
        visible.append(dialog.isVisible())
        if action == "close":
            assert not window.close()
        elif action == "new":
            window._on_new_project()
        elif action == "supersede":
            window._open_project_file(str(path))
            window._bulk_load_cancel()
        else:
            window._bulk_load_cancel()

    QTimer.singleShot(0, window, cancel)
    window._open_project_file(str(path))
    assert len(beats) > 2
    assert visible == [True]
    assert window._data_browser.get_dataset(11) is dataset
    assert window._dirty
    assert window._current_project_path is None
    assert not window._bulk_load_active
    assert "existing work retained" in window.statusBar().currentMessage()
    release.set()
    wait_for(lambda: window._tasks.active_count == 0, qapp, timeout_s=5)
    assert window._data_browser.get_dataset(11) is dataset
    assert window._current_project_path is None
    timer.stop()


def test_malformed_autosave_retains_work(qapp, tmp_path, monkeypatch):
    from tests.gui.test_project_autosave import _patch_recovery_choice, _write_project_pair

    window = MainWindow()
    dataset = _ds()
    window._data_browser.add_dataset(dataset)
    window._mark_dirty()
    project, autosave = _write_project_pair(window, tmp_path)
    autosave.write_text(json.dumps({"schema_version": CURRENT_SCHEMA_VERSION, "datasets": "bad"}))
    _patch_recovery_choice(monkeypatch, "load")
    errors = []
    import asymmetry.gui.mainwindow as module

    monkeypatch.setattr(
        module.QMessageBox, "critical", lambda *args: errors.append(args[-1]), raising=False
    )
    window._open_project_file(str(project))
    assert window._data_browser.get_dataset(11) is dataset
    assert window._dirty
    assert autosave.exists()
    assert errors and "datasets" in errors[0]


def test_shell_rejection_retains_other_tabs(qapp, tmp_path, monkeypatch):
    from asymmetry.gui.shell import ProjectShell

    shell = ProjectShell()
    page = shell.add_project()
    dataset = _ds()
    page._data_browser.add_dataset(dataset)
    path = tmp_path / "bad.asymp"
    path.write_text(json.dumps({"schema_version": CURRENT_SCHEMA_VERSION, "datasets": "bad"}))
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    shell.open_project(str(path))
    assert page._data_browser.get_dataset(11) is dataset
    assert page._dirty
    assert errors and "datasets" in errors[0]


def test_project_model_round_trips_browser_group_kind(qapp):
    from asymmetry.core.representation.project_model import ProjectModel
    from asymmetry.gui.panels.data_browser import DataBrowserPanel

    model = ProjectModel()
    panel = DataBrowserPanel()
    panel.set_project_model(model)
    for number in (1, 2, 3):
        panel.add_dataset(_ds(number))
    user = panel.create_data_group([1, 2], name="User group")
    automatic = panel.create_data_group([2, 3], name="Auto group", kind="auto")
    state = {
        "schema_version": CURRENT_SCHEMA_VERSION,
        "datasets": [{"run_number": number} for number in (1, 2, 3)],
    }
    model.write_to_project_state(state)
    restored = ProjectModel.from_project_state(state)
    assert restored.data_group(user).kind == "user"
    assert restored.data_group(automatic).kind == "auto"
    assert sorted(restored.data_group(automatic).member_run_numbers) == [2, 3]


@pytest.mark.parametrize(
    "path,value",
    [
        (("plot_state", "rotating_frame"), []),
        (("plot_state", "rotating_frame"), None),
        (("plot_state", "projection_memory"), ["bad"]),
        (("plot_state", "projection_memory"), {"x": None}),
        (("plot_state", "fit_curves"), ["bad"]),
        (("plot_state", "fit_curves"), None),
        (("plot_state", "fit_curve"), {"t": [1], "y": []}),
        (("browser_state", "filters"), ["bad"]),
        (("browser_state", "filters"), None),
        (("browser_state", "filters"), {"bad": []}),
        (("browser_state", "filters"), {"1": [{}]}),
        (("browser_state", "sort_column"), "1.5"),
        (("fourier_state", "padding"), ["bad"]),
        (("fourier_state", "auto_phase_method"), []),
        (("fourier_state", "auto_phase_method"), None),
        (("fourier_state", "phase_fit_tolerance_degrees"), None),
        (("fourier_state", "exclusion_ranges"), [[[], 0]]),
        (("fit_parameters_state", "inferred_x_key"), []),
        (("plot_state", "axis_limits"), {}),
        (("plot_state", "axis_limits"), {"axes": None}),
        (("plot_state", "axis_limits"), {"axes": {"x": {}}}),
        (
            ("plot_state", "axis_limits"),
            {"axes": {"x": {"auto": True, "held": [None, 1], "quantity": None}}},
        ),
        (("fit_states", "time", "global_fit_state", "parameters"), [{"name": "A", "value": []}]),
        (
            ("plot_state", "axis_limits"),
            {"axes": {"x": {"auto": False, "held": [float("nan"), 1.0], "quantity": None}}},
        ),
        (
            ("plot_state", "axis_limits"),
            {"axes": {"x": {"auto": False, "held": [float("inf"), 1.0], "quantity": None}}},
        ),
        (
            ("plot_state", "axis_limits"),
            {"axes": {"x": {"auto": False, "held": [-float("inf"), 1.0], "quantity": None}}},
        ),
        (("fit_states", "time", "domain"), "frequency"),
        (("fit_states", "time", "fit_ui_state"), None),
    ],
)
def test_collected_owned_state_rejects_before_clear(qapp, tmp_path, monkeypatch, path, value):
    window = MainWindow()
    dataset = _ds()
    window._data_browser.add_dataset(dataset)
    state = window.collect_project_state()
    target = state
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    project = tmp_path / "malformed.asymp"
    save_project(state, project)
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    window._open_project_file(str(project))
    assert window._data_browser.get_dataset(11) is dataset
    assert window._dirty
    assert window._current_project_path is None
    assert errors and path[0] in errors[0] and path[-1] in errors[0]


def test_global_blank_draft_restores_without_numeric_default(qapp, tmp_path):
    from asymmetry.core.fitting.composite import CompositeModel

    window = MainWindow()
    state = window.collect_project_state()
    state["fit_states"]["time"]["global_fit_state"].update(
        composite_model=CompositeModel.from_expression("Exponential").to_dict(),
        parameters=[{"name": "A_1", "value": ""}],
    )
    window.restore_project_state(state, str(tmp_path / "draft.asymp"))
    table = window._fit_panel._global_tab._param_table
    row = next(i for i in range(table.rowCount()) if table.item(i, 0).data(256) == "A_1")
    assert table.item(row, 1).text() == ""


def _pump_event_loop(duration_ms: int) -> None:
    from PySide6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    QTimer.singleShot(duration_ms, loop.quit)
    loop.exec()


def _visible_progress_dialogs(widget):
    from PySide6.QtWidgets import QProgressDialog

    return [dialog for dialog in widget.findChildren(QProgressDialog) if dialog.isVisible()]


def test_discard_untitled_autosaves_does_not_reopen_progress_sheet(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    import asymmetry.gui.shell as shell_module
    from asymmetry.gui.shell import ProjectShell
    from asymmetry.gui.utils.untitled_autosave import recoverable_autosaves
    from tests.gui.test_project_autosave import _select_startup_recovery

    directory = tmp_path / "app-data" / "autosave"
    directory.mkdir(parents=True)
    snapshots = [
        directory / "untitled-first.autosave.asymp",
        directory / "untitled-second.autosave.asymp",
    ]
    for path in snapshots:
        path.write_text("{}")

    calls = 0
    real_act = shell_module.act_on_autosaves

    def counted_act(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_act(*args, **kwargs)

    monkeypatch.setattr(shell_module, "act_on_autosaves", counted_act)
    shell = ProjectShell()
    start = shell.add_project()
    try:
        _select_startup_recovery(monkeypatch, shell, choice="Discard")
        assert calls == 1
        assert all(not path.exists() for path in snapshots)
        assert recoverable_autosaves(directory) == []
        assert shell.pages() == [start]
        assert not start._bulk_load_active

        # Run past QProgressDialog's 400 ms minimumDuration to ensure the timer is disarmed.
        _pump_event_loop(550)

        assert QApplication.activeModalWidget() is None
        assert _visible_progress_dialogs(shell) == []
        assert _visible_progress_dialogs(start) == []
        assert shell.isEnabled()
        dataset = _ds(21)
        start._data_browser.add_dataset(dataset)
        assert start._data_browser.get_dataset(21) is dataset
    finally:
        for page in shell.pages():
            page._clear_dirty()
        shell.close()


def test_recover_untitled_autosaves_does_not_reopen_claim_sheet(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    import asymmetry.gui.shell as shell_module
    from asymmetry.gui.shell import ProjectShell
    from asymmetry.gui.utils.untitled_autosave import recoverable_autosaves
    from tests._qt_helpers import wait_for
    from tests.gui.test_project_autosave import _select_startup_recovery

    shell = ProjectShell()
    start = shell.add_project()
    state = start.collect_project_state()
    directory = tmp_path / "app-data" / "autosave"
    directory.mkdir(parents=True)
    for name in ("untitled-first.autosave.asymp", "untitled-second.autosave.asymp"):
        save_project(state, directory / name)

    calls = 0
    real_act = shell_module.act_on_autosaves

    def counted_act(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_act(*args, **kwargs)

    monkeypatch.setattr(shell_module, "act_on_autosaves", counted_act)
    try:
        _select_startup_recovery(monkeypatch, shell, choice="Recover")
        for page in shell.pages():
            wait_for(lambda p=page: not p._project_save_active, qapp)
        assert calls == 1
        assert len(shell.pages()) == 3
        assert recoverable_autosaves(directory) == []

        _pump_event_loop(550)

        assert QApplication.activeModalWidget() is None
        assert _visible_progress_dialogs(shell) == []
        for page in shell.pages():
            assert not page._bulk_load_active
            assert _visible_progress_dialogs(page) == []
        recovered = shell.current_page()
        dataset = _ds(22)
        recovered._data_browser.add_dataset(dataset)
        assert recovered._data_browser.get_dataset(22) is dataset
    finally:
        for page in shell.pages():
            page._clear_dirty()
        shell.close()


def test_project_preparation_fast_task_disarms_delayed_show(qapp):
    from PySide6.QtWidgets import QApplication

    from asymmetry.gui.utils.project_preparation import ProjectPreparation

    window = MainWindow()
    window.show()
    dialog = ProjectPreparation(window)
    try:
        result = dialog.run(window._tasks, operation=lambda _worker: "fast-result")
        assert result == "fast-result"
        assert not dialog.wasCanceled()
        assert not dialog.isVisible()

        _pump_event_loop(550)

        assert not dialog.isVisible()
        assert not dialog.wasCanceled()
        assert QApplication.activeModalWidget() is None
    finally:
        window.close()


def test_project_preparation_slow_task_shows_then_dismisses_and_supports_cancel(qapp):
    import threading

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QPushButton

    from asymmetry.gui.utils.project_preparation import ProjectPreparation
    from tests._qt_helpers import wait_for

    window = MainWindow()
    window.show()
    try:
        # Slower completion: shows once minimumDuration elapses, then hides and stays disarmed.
        slow_dialog = ProjectPreparation(window)
        slow_dialog.setMinimumDuration(50)
        release_slow = threading.Event()
        saw_visible = []

        def watch_slow():
            if slow_dialog.isVisible():
                saw_visible.append(True)
                release_slow.set()
            elif not release_slow.is_set():
                QTimer.singleShot(10, window, watch_slow)

        QTimer.singleShot(10, window, watch_slow)
        result = slow_dialog.run(
            window._tasks,
            operation=lambda _worker: (release_slow.wait(5), "slow-result")[1],
        )
        assert result == "slow-result"
        assert saw_visible == [True]
        assert not slow_dialog.isVisible()
        assert not slow_dialog.wasCanceled()
        _pump_event_loop(120)
        assert not slow_dialog.isVisible()
        assert QApplication.activeModalWidget() is None

        # Slower task cancelled once visible: preserves wasCanceled() and blocks re-run.
        cancel_dialog = ProjectPreparation(window)
        cancel_dialog.setMinimumDuration(50)
        release_cancel = threading.Event()
        cancelled_visible = []

        def watch_and_cancel():
            if cancel_dialog.isVisible():
                cancelled_visible.append(True)
                cancel_dialog.findChild(QPushButton).click()
            elif not cancel_dialog.wasCanceled():
                QTimer.singleShot(10, window, watch_and_cancel)

        QTimer.singleShot(10, window, watch_and_cancel)
        cancelled_result = cancel_dialog.run(
            window._tasks,
            operation=lambda _worker: (release_cancel.wait(5), "late-result")[1],
        )
        assert cancelled_result is None
        assert cancelled_visible == [True]
        assert cancel_dialog.wasCanceled()
        assert not cancel_dialog.isVisible()
        release_cancel.set()
        wait_for(lambda: window._tasks.active_count == 0, qapp, timeout_s=5)
        _pump_event_loop(120)
        assert cancel_dialog.wasCanceled()
        assert not cancel_dialog.isVisible()
        assert QApplication.activeModalWidget() is None
        ran_after_cancel = []
        assert (
            cancel_dialog.run(window._tasks, operation=lambda _worker: ran_after_cancel.append(1))
            is None
        )
        assert ran_after_cancel == []
    finally:
        window.close()


def test_project_preparation_multiphase_keep_open_and_project_open_disarm(qapp, tmp_path):
    from PySide6.QtWidgets import QApplication

    from asymmetry.gui.utils.project_preparation import ProjectPreparation

    window = MainWindow()
    window.show()
    try:
        # Direct multi-phase keep_open sequence disarms cleanly on hide().
        dialog = ProjectPreparation(window)
        dialog.setMinimumDuration(50)
        assert dialog.run(window._tasks, keep_open=True, operation=lambda _w: "phase-1") == (
            "phase-1"
        )
        assert dialog.isVisible()
        assert not dialog.wasCanceled()
        dialog.prepare_phase("Phase 2…")
        assert dialog.run(window._tasks, keep_open=True, operation=lambda _w: "phase-2") == (
            "phase-2"
        )
        assert dialog.isVisible()
        dialog.hide()
        assert not dialog.isVisible()
        assert not dialog.wasCanceled()
        _pump_event_loop(120)
        assert not dialog.isVisible()
        assert QApplication.activeModalWidget() is None

        # A failing keep_open phase also hides and disarms before raising.
        failing = ProjectPreparation(window)
        failing.setMinimumDuration(50)
        with pytest.raises(ValueError, match="boom"):
            failing.run(window._tasks, keep_open=True, operation=lambda _w: ValueError("boom"))
        assert not failing.isVisible()
        assert not failing.wasCanceled()
        _pump_event_loop(120)
        assert not failing.isVisible()

        # Full multi-phase project open disarms cleanly and leaves workspace usable.
        state = window.collect_project_state()
        project = tmp_path / "valid.asymp"
        save_project(state, project)
        assert window._open_project_file(str(project))
        _pump_event_loop(550)
        assert QApplication.activeModalWidget() is None
        assert _visible_progress_dialogs(window) == []
        assert not window._bulk_load_active
        dataset = _ds(23)
        window._data_browser.add_dataset(dataset)
        assert window._data_browser.get_dataset(23) is dataset
    finally:
        window._clear_dirty()
        window.close()
