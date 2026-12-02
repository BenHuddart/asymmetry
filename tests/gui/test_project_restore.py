"""Test worker preparation and GUI publication through normal project opening."""

import numpy as np
import pytest
from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QApplication, QProgressDialog, QPushButton

from asymmetry.core.data.dataset import Histogram, MuonDataset
from asymmetry.core.project import grouping_application as grouping
from asymmetry.core.project import save_project
from tests.gui.source_replay import sample_method
from tests.gui.test_project_autosave import untitled_shell as untitled_shell

pytestmark = pytest.mark.gui


class TestProjectRestore:
    """Open saved acquisitions through detached preparation and GUI publication."""

    @staticmethod
    def _two_run_project(tmp_path, monkeypatch, qapp):
        """Save-side: two groupable runs from one file, plus their co-add."""
        import asymmetry.gui.mainwindow as mw_module
        from asymmetry.core.data.dataset import Run

        source_files = {
            6001: tmp_path / "run6001.nxs",
            6002: tmp_path / "run6002.nxs",
        }
        for path in source_files.values():
            path.write_bytes(b"\x00")

        def _make_run(run_number: int) -> MuonDataset:
            h0 = Histogram(counts=np.array([10.0, 20.0, 30.0, 40.0]), bin_width=1.0)
            h1 = Histogram(counts=np.array([5.0, 10.0, 15.0, 20.0]), bin_width=1.0)
            run = Run(
                run_number=run_number,
                histograms=[h0, h1],
                source_file=str(source_files[run_number]),
                grouping={
                    "groups": {1: [1], 2: [2]},
                    "forward_group": 1,
                    "backward_group": 2,
                    "alpha": 1.0,
                    "first_good_bin": 0,
                    "last_good_bin": 3,
                    "bunching_factor": 1,
                    "deadtime_correction": False,
                },
            )
            t = np.array([0.0, 1.0, 2.0, 3.0], dtype=float)
            return MuonDataset(
                time=t,
                asymmetry=np.zeros_like(t),
                error=np.ones_like(t),
                metadata={"title": f"Run {run_number}"},
                run=run,
            )

        window1 = mw_module.MainWindow()
        window1._data_browser.add_dataset(_make_run(6001))
        window1._data_browser.add_dataset(_make_run(6002))
        combined_id = window1._data_browser.add_combined_dataset(
            [6001, 6002], sign=1, combined_run_number=-1
        )
        assert combined_id is not None
        state = window1.collect_project_state()
        window1._clear_dirty()
        window1.close()

        runs_by_path = {str(path): rn for rn, path in source_files.items()}

        monkeypatch.setattr(
            mw_module.MainWindow,
            "_load_file",
            sample_method(lambda path_str: _make_run(runs_by_path[path_str])),
        )
        return mw_module, state

    def test_open_keeps_prior_project_and_progress_during_reduction(
        self, monkeypatch, qapp, tmp_path
    ):
        from threading import Event, get_ident

        from PySide6.QtCore import QTimer

        mw_module, state = self._two_run_project(tmp_path, monkeypatch, qapp)
        path = tmp_path / "saved.asymp"
        save_project(state, path)
        window = mw_module.MainWindow()
        window.show()
        prior = MuonDataset(np.arange(3.0), np.zeros(3), np.ones(3), metadata={"run_number": 123})
        window._data_browser.add_dataset(prior)
        window._clear_dirty()
        entered, release = Event(), Event()
        gui_thread = get_ident()
        reduction_threads = []
        heartbeats = []
        real_selection = grouping.grouping_selection

        def held_selection(*args, **kwargs):
            if not entered.is_set():
                reduction_threads.append(get_ident())
                entered.set()
                release.wait(1)
            return real_selection(*args, **kwargs)

        def inspect_pending_open():
            if entered.is_set() and not release.is_set():
                heartbeats.append(
                    (
                        window._data_browser.get_dataset(123) is prior,
                        any(dialog.isVisible() for dialog in window.findChildren(QProgressDialog)),
                    )
                )
                release.set()

        monkeypatch.setattr(grouping, "grouping_selection", held_selection)
        timer = QTimer(window)
        timer.timeout.connect(inspect_pending_open)
        timer.start(10)
        try:
            assert window._open_project_file(str(path))
            assert reduction_threads and reduction_threads[0] != gui_thread
            assert heartbeats == [(True, True)]
            assert window._data_browser.get_dataset(123) is None
            assert window._data_browser.get_dataset(-1) is not None
        finally:
            release.set()
            timer.stop()
            window.close()

    def test_restore_runs_items_in_order_through_progress_runner(
        self, monkeypatch: pytest.MonkeyPatch, qapp: QApplication, tmp_path
    ) -> None:
        mw_module, state = self._two_run_project(tmp_path, monkeypatch, qapp)

        window2 = mw_module.MainWindow()
        browser = window2._data_browser
        captured = []
        add = browser.add_dataset
        combine = browser.install_combined_dataset

        def add_run(dataset):
            captured.append(dataset.run_number)
            return add(dataset)

        def combine_runs(dataset, *args):
            captured.append(dataset.run_number)
            return combine(dataset, *args)

        monkeypatch.setattr(browser, "add_dataset", add_run)
        monkeypatch.setattr(browser, "install_combined_dataset", combine_runs)
        window2.restore_project_state(state, str(tmp_path / "p.asymp"))

        assert captured == [6001, 6002, -1]
        # Co-add CONSUMES its source rows (add_combined_dataset removes them
        # after building the combined row) — so a fully-restored project shows
        # the combined dataset only, exactly like the saved session did.
        combined_by_id = {
            crn: sorted(src) for crn, src in window2._data_browser._combined_datasets.items()
        }
        assert [6001, 6002] in combined_by_id.values(), (
            "the co-added dataset was not recreated through the runner"
        )
        combined_id = next(crn for crn, src in combined_by_id.items() if src == [6001, 6002])
        assert window2._data_browser.get_dataset(combined_id) is not None
        assert window2._data_browser.get_dataset(6001) is None  # consumed into the co-add
        assert window2._data_browser.get_dataset(6002) is None
        window2.close()

    def test_cancel_mid_restore_keeps_completed_items_and_flags_partial(
        self, monkeypatch: pytest.MonkeyPatch, qapp: QApplication, tmp_path
    ) -> None:

        mw_module, state = self._two_run_project(tmp_path, monkeypatch, qapp)

        window2 = mw_module.MainWindow()
        browser = window2._data_browser
        add = browser.add_dataset

        def add_then_cancel(dataset):
            result = add(dataset)
            dialog = next(
                child for child in window2.findChildren(QProgressDialog) if child.isVisible()
            )
            QTimer.singleShot(0, dialog.cancel)
            return result

        monkeypatch.setattr(browser, "add_dataset", add_then_cancel)
        window2.restore_project_state(state, str(tmp_path / "p.asymp"))

        # Exactly the first item (run 6001) applied; the rest were skipped.
        assert window2._data_browser.get_dataset(6001) is not None
        assert window2._data_browser.get_dataset(6002) is None
        # The partial state is flagged so a save hard-confirms, and the tail
        # of the restore (browser/plot state) still completed without error.
        assert window2._project_load_incomplete is True
        window2.close()


@pytest.mark.parametrize(
    ("terminal", "hosted"), [("finished", False), ("error", True), ("cancelled", True)]
)
def test_replacement_open_fences_abandoned_worker(terminal, hosted, monkeypatch, qapp, tmp_path):
    import sys
    from threading import Event

    from PySide6.QtWidgets import QMessageBox

    import asymmetry.gui.mainwindow as mainwindow
    from asymmetry.gui.shell import ProjectShell
    from asymmetry.gui.tasks import TaskCancelledError
    from tests._qt_helpers import flush_deferred_deletes, wait_for

    _, state = TestProjectRestore._two_run_project(tmp_path, monkeypatch, qapp)
    first = tmp_path / "first.asymp"
    save_project(state, first)
    shell = ProjectShell() if hosted else None
    window = shell.add_project() if hosted else mainwindow.MainWindow()
    top = shell if hosted else window
    top.show()
    second = tmp_path / "second.asymp"
    save_project(window.collect_project_state(), second)
    prior = MuonDataset(np.arange(3.0), np.zeros(3), np.ones(3), metadata={"run_number": 123})
    window._data_browser.add_dataset(prior)
    window._clear_dirty()
    real_prepare = mainwindow.prepare_project_acquisitions
    held, release = Event(), Event()
    errors, seen = [], []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args))
    monkeypatch.setattr(sys, "excepthook", lambda *args: errors.append(args))

    def hold_completed_preparation(application, *args, **kwargs):
        result = real_prepare(application, *args, **kwargs)
        if application.prepared.state["datasets"]:
            held.set()
            release.wait(5)
            if terminal == "error":
                raise OSError("late restore error")
            if terminal == "cancelled":
                raise TaskCancelledError
        return result

    monkeypatch.setattr(mainwindow, "prepare_project_acquisitions", hold_completed_preparation)
    timer = QTimer(window)

    def request_replacement_while_held():
        if held.is_set():
            timer.stop()
            seen.append(window._data_browser.get_dataset(123))
            window._open_project_request(str(second))

    timer.timeout.connect(request_replacement_while_held)
    timer.start(10)
    try:
        assert not window._open_project_file(str(first))
        assert held.is_set() and not release.is_set()
        assert len(seen) == 1 and seen[0] is prior
        assert window._data_browser.get_dataset(123) is prior
        wait_for(lambda: window._current_project_path == str(second), qapp)
        if hosted:
            assert shell.pages() == [window]
        model = window._project_model
        flush_deferred_deletes(qapp)
        release.set()
        wait_for(lambda: window._tasks.active_count == 0, qapp)
        assert window._current_project_path == str(second)
        assert window._project_model is model
        assert not window._data_browser.get_all_datasets()
        assert not errors
    finally:
        release.set()
        top.close()


def test_closing_tab_fences_late_worker_result(monkeypatch, qapp, tmp_path):
    import sys
    from threading import Event

    import asymmetry.gui.mainwindow as mainwindow
    from asymmetry.gui.shell import ProjectShell
    from tests._qt_helpers import flush_deferred_deletes

    _, state = TestProjectRestore._two_run_project(tmp_path, monkeypatch, qapp)
    path = tmp_path / "saved.asymp"
    save_project(state, path)
    shell = ProjectShell()
    shell.show()
    page = shell.add_project()
    survivor = shell.add_project()
    shell._tabs.setCurrentIndex(0)
    real_prepare = mainwindow.prepare_project_acquisitions
    held, release = Event(), Event()
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *args: errors.append(args))

    def hold_completed_preparation(*args, **kwargs):
        result = real_prepare(*args, **kwargs)
        held.set()
        release.wait(5)
        return result

    monkeypatch.setattr(mainwindow, "prepare_project_acquisitions", hold_completed_preparation)
    timer = QTimer(page)

    def close_while_held():
        if held.is_set():
            timer.stop()
            shell.close_page(page)

    timer.timeout.connect(close_while_held)
    timer.start(10)
    try:
        assert not page._open_project_file(str(path))
        assert held.is_set() and not release.is_set()
        assert page._current_project_path is None
        assert not page._data_browser.get_all_datasets()
        flush_deferred_deletes(qapp)
        shutdown = page._shutdown_workers

        def release_then_close():
            release.set()
            shutdown()

        monkeypatch.setattr(page, "_shutdown_workers", release_then_close)
        shell.close_page(page)
        flush_deferred_deletes(qapp)
        assert shell.pages() == [survivor]
        assert shell.current_page() is survivor
        assert not survivor._data_browser.get_all_datasets()
        assert not errors
    finally:
        release.set()
        shell.close()


def test_cancel_during_workspace_publication_retains_applied_workspace_owners(
    monkeypatch, qapp, tmp_path
):
    mw_module, state = TestProjectRestore._two_run_project(tmp_path, monkeypatch, qapp)
    window = mw_module.MainWindow()
    window.show()
    path = tmp_path / "saved.asymp"
    save_project(state, path)
    previous = tmp_path / "projects"
    previous.mkdir()
    settings = QSettings()
    settings.setValue("io/last_project_dir", str(previous))
    paint_beats = []
    plot_restore = window._plot_panel.restore_state

    def restore_plot_then_cancel(*args, **kwargs):
        plot_restore(*args, **kwargs)

        def cancel_next_phase():
            dialog = next(
                child for child in window.findChildren(QProgressDialog) if child.isVisible()
            )
            paint_beats.append(
                (dialog.windowTitle(), window._data_browser.get_dataset(-1) is not None)
            )
            dialog.findChild(QPushButton).click()

        QTimer.singleShot(0, window, cancel_next_phase)

    monkeypatch.setattr(window._plot_panel, "restore_state", restore_plot_then_cancel)
    try:
        assert window._open_project_file(str(path))
        assert paint_beats == [("Opening Project", True)]
        assert window._project_load_incomplete
        assert window._current_project_path == str(path)
        assert settings.value("io/last_project_dir", "", str) == str(previous)
        assert -1 in window._project_model.datasets
        assert window._data_browser.get_dataset(-1) is not None
        assert "Project workspace restoration cancelled" in window.statusBar().currentMessage()
    finally:
        window.close()


def test_curve_only_legacy_row_does_not_discard_other_acquisitions(monkeypatch, qapp, tmp_path):
    mw_module, state = TestProjectRestore._two_run_project(tmp_path, monkeypatch, qapp)
    state["combined_datasets"].clear()
    curve_only = state["datasets"][0]
    curve_only["source_binding"] = None
    number = curve_only["run_number"]
    window = mw_module.MainWindow()
    load_file = window._load_file

    def decode(path, *, replay, checkpoint):
        if path == curve_only["source_file"]:
            return MuonDataset(
                np.arange(3.0), np.zeros(3), np.ones(3), metadata={"run_number": number}
            )
        return load_file(path, replay=replay, checkpoint=checkpoint)

    monkeypatch.setattr(window, "_load_file", decode)
    try:
        window.restore_project_state(state, str(tmp_path / "curves.asymp"))
        assert window._data_browser.get_dataset(number) is None
        assert window._data_browser.get_dataset(state["datasets"][1]["run_number"]) is not None
        assert window._project_load_incomplete
        assert "has no acquisition" in window._log_panel.to_plain_text()
    finally:
        window.close()


def saved_vector_project(monkeypatch, tmp_path, *, projection, bunch_factor, with_histograms=True):
    """Write a workspace with a saved projection differing from acquired P_z."""
    import asymmetry.gui.mainwindow as mainwindow
    from tests.gui.test_mainwindow_additional import _make_two_period_vector_dataset

    source = tmp_path / "vector.nxs"
    source.write_bytes(b"synthetic vector acquisition")
    number = 7454

    def make_run(_path):
        dataset = _make_two_period_vector_dataset(number)
        dataset.run.source_file = str(source)
        if not with_histograms:
            dataset.run.histograms = []
            dataset.run.grouping = {
                key: value
                for key, value in dataset.run.grouping.items()
                if not key.startswith("period_") and key not in ("first_good_bin", "last_good_bin")
            }
            dataset.run.grouping.update(first_good_bin=1, last_good_bin=8, bunching_factor=2)
            dataset.time = np.arange(10.0)
            dataset.asymmetry = dataset.time * 2
            dataset.error = np.ones(10)
        return dataset

    monkeypatch.setattr(mainwindow.MainWindow, "_load_file", sample_method(make_run))
    first = mainwindow.MainWindow()
    unprojected = make_run(str(source))
    first._data_browser.add_dataset(unprojected)
    first._data_browser.select_runs({number})
    state = first.collect_project_state()
    plot_state = state["plot_state"]
    plot_state.update(
        current_run_number=number,
        bunch_factor=bunch_factor,
        polarization_axis=projection,
        projection_selection=["P_x", "P_y"] if projection == "ALL" else [projection],
        projection_memory={},
    )
    state["view_modes_state"] = None
    path = tmp_path / "vector.asymp"
    save_project(state, path)

    return mainwindow, first, path, make_run


@pytest.mark.parametrize("cancel", [False, True], ids=["complete", "cancel-while-bunching"])
def test_reopens_saved_projection_and_binning_on_the_project_worker(
    monkeypatch, qapp, tmp_path, cancel
):
    from threading import Event, get_ident

    mainwindow, first, path, make_run = saved_vector_project(
        monkeypatch, tmp_path, projection="P_x", bunch_factor=2
    )
    number = 7454
    expected = make_run(None)
    expected_payload = first._extract_grouping_overrides(expected)
    expected_payload.update(forward_group=5, backward_group=6, vector_axis="P_x")
    assert first._apply_grouping_settings_to_dataset(expected, expected_payload)[0]
    original_bunch = mainwindow.prepare_wizard_dataset
    expected_bunch = original_bunch(expected, 2)
    first._clear_dirty()
    first.close()

    gui_thread = get_ident()
    projection_threads, bunch_threads = [], []
    entered, release = Event(), Event()
    original_projection = mainwindow.prepare_workspace_grouping

    def project(*args, **kwargs):
        projection_threads.append(get_ident())
        return original_projection(*args, **kwargs)

    def bunch(*args, **kwargs):
        bunch_threads.append(get_ident())
        if cancel and not entered.is_set():
            entered.set()
            release.wait(5)
        return original_bunch(*args, **kwargs)

    monkeypatch.setattr(mainwindow, "prepare_workspace_grouping", project)
    monkeypatch.setattr(mainwindow, "prepare_wizard_dataset", bunch)
    window = mainwindow.MainWindow()
    window.show()
    timer = QTimer(window)

    def cancel_bunching():
        if entered.is_set():
            timer.stop()
            dialog = window._project_restore
            dialog.findChild(QPushButton).click()

    if cancel:
        timer.timeout.connect(cancel_bunching)
        timer.start(10)
    try:
        assert window._open_project_file(str(path))
        actual = window._data_browser.get_dataset(number)
        if cancel:
            assert entered.is_set()
            assert window._project_load_incomplete
            saved_bunch = window._plot_panel.get_bunch_factor()
            assert saved_bunch == 2
            release.set()
            rebound = window._get_fit_dataset(actual, fit_range=(0.0, 100.0))
            assert rebound is not actual
            assert rebound.n_points == expected_bunch.n_points
            return
        assert actual.run.grouping["vector_axis"] == "P_x"
        assert [dataset.run_number for dataset in window._data_browser.get_selected_datasets()] == [
            number
        ]
        assert projection_threads and all(thread != gui_thread for thread in projection_threads)
        assert bunch_threads and all(thread != gui_thread for thread in bunch_threads)
        np.testing.assert_array_equal(actual.asymmetry, expected.asymmetry)
        bunched = window._plot_panel.get_analysis_dataset(actual)
        np.testing.assert_array_equal(bunched.time, expected_bunch.time)
        np.testing.assert_array_equal(bunched.asymmetry, expected_bunch.asymmetry)
        np.testing.assert_array_equal(bunched.error, expected_bunch.error)
    finally:
        release.set()
        timer.stop()
        window.close()


def test_replacing_saved_all_workspace_retires_its_vector_worker(monkeypatch, qapp, tmp_path):
    import sys
    from threading import Event, get_ident

    from asymmetry.gui.utils import vector_projections
    from tests._qt_helpers import flush_deferred_deletes, wait_for

    mainwindow, first, path, _make_run = saved_vector_project(
        monkeypatch, tmp_path, projection="ALL", bunch_factor=1
    )
    first._clear_dirty()
    first.close()
    opened = mainwindow.MainWindow()
    opened.show()
    replacement = tmp_path / "replacement.asymp"
    save_project(opened.collect_project_state(), replacement)
    entered, release = Event(), Event()
    gui_thread = get_ident()
    threads, progress, errors = [], [], []
    reduce = vector_projections.reduce_selected_projections
    monkeypatch.setattr(sys, "excepthook", lambda *args: errors.append(args))

    def held_vector(*args, **kwargs):
        if not entered.is_set():
            threads.append(get_ident())
            entered.set()
            release.wait(5)
        kwargs["cancel_check"] = None
        return reduce(*args, **kwargs)

    monkeypatch.setattr(vector_projections, "reduce_selected_projections", held_vector)
    timer = QTimer(opened)

    def replace_held_vector():
        if entered.is_set():
            timer.stop()
            dialog = opened._project_restore
            progress.append((dialog.isVisible(), dialog.labelText()))
            opened._open_project_request(str(replacement))

    timer.timeout.connect(replace_held_vector)
    timer.start(10)
    try:
        assert opened._open_project_file(str(path))
        assert threads and threads[0] != gui_thread
        assert progress == [(True, "Preparing vector projections…")]
        assert opened._project_load_incomplete
        wait_for(lambda: opened._current_project_path == str(replacement), qapp)
        flush_deferred_deletes(qapp)
        release.set()
        wait_for(lambda: opened._tasks.active_count == 0, qapp)
        assert not opened._data_browser.get_all_datasets()
        assert not errors
    finally:
        release.set()
        timer.stop()
        opened.close()


def test_curve_backed_projection_keeps_original_window_and_binning(monkeypatch, qapp, tmp_path):
    mainwindow, first, path, _make_run = saved_vector_project(
        monkeypatch, tmp_path, projection="P_x", bunch_factor=1, with_histograms=False
    )
    first._clear_dirty()
    first.close()
    second = mainwindow.MainWindow()
    try:
        assert second._open_project_file(str(path))
        actual = second._data_browser.get_dataset(7454)
        assert actual.run.grouping["vector_axis"] == "P_x"
        np.testing.assert_array_equal(actual.time, [1.5, 3.5, 5.5, 7.5])
        restored_grouping = second._extract_grouping_overrides(actual)
        restored_grouping.update(bunching_factor=1, last_good_bin=6)
        assert second._apply_grouping_settings_to_dataset(actual, restored_grouping)[0]
        np.testing.assert_array_equal(actual.time, np.arange(1.0, 7.0))
        np.testing.assert_array_equal(actual.asymmetry, actual.time * 2)
    finally:
        second.close()


def test_direct_restore_uses_incoming_legacy_group_seed(monkeypatch, qapp, tmp_path):
    from copy import deepcopy

    mainwindow, state = TestProjectRestore._two_run_project(tmp_path, monkeypatch, qapp)
    state["combined_datasets"].clear()
    second = deepcopy(state)
    for draft, name in [(state, "outgoing"), (second, "incoming")]:
        draft["browser_state"].update(
            data_groups=[
                {
                    "group_id": name,
                    "name": name,
                    "kind": "user",
                    "member_run_numbers": [6001, 6002],
                }
            ],
            selected_group_ids=[name],
        )
    window = mainwindow.MainWindow()
    try:
        window.restore_project_state(state, str(tmp_path / "outgoing.asymp"))
        assert list(window._project_model.data_groups) == ["outgoing"]
        window.restore_project_state(second, str(tmp_path / "incoming.asymp"))
        assert list(window._project_model.data_groups) == ["incoming"]
        assert window._data_browser.get_selected_group_ids() == ["incoming"]
        assert [
            group["group_id"]
            for group in window.collect_project_state()["browser_state"]["data_groups"]
        ] == ["incoming"]
    finally:
        window.close()


@pytest.mark.real_save_guard
def test_named_open_supersedes_held_startup_recovery_without_consuming_snapshot(
    qapp, tmp_path, monkeypatch, untitled_shell
):
    from threading import Event

    import asymmetry.gui.mainwindow as mw_module
    from asymmetry.gui.utils.untitled_autosave import recoverable_autosaves
    from tests._qt_helpers import wait_for
    from tests.gui.test_project_autosave import _select_startup_recovery
    from tests.project.test_source_decisions import owned_project

    _source, state = owned_project(tmp_path)
    starter = untitled_shell.current_page()
    directory = starter._autosave.path().parent
    directory.mkdir(parents=True)
    original = directory / "untitled-held.autosave.asymp"
    save_project(state, original)
    before = original.read_bytes()
    named = tmp_path / "named.asymp"
    save_project(starter.collect_project_state(), named)
    entered, release = Event(), Event()
    real_prepare = mw_module.prepare_project_acquisitions
    pages = []

    def hold_recovery(application, *args, **kwargs):
        result = real_prepare(application, *args, **kwargs)
        if application.prepared.state["datasets"]:
            entered.set()
            release.wait(5)
        return result

    monkeypatch.setattr(mw_module, "prepare_project_acquisitions", hold_recovery)
    timer = QTimer(untitled_shell)

    def request_named_project():
        if entered.is_set():
            timer.stop()
            pages.append(untitled_shell.current_page())
            untitled_shell.open_project(str(named))

    timer.timeout.connect(request_named_project)
    timer.start(10)
    try:
        _select_startup_recovery(monkeypatch, untitled_shell)
        assert len(pages) == 1
        page = pages[0]
        assert untitled_shell.pages() == [starter, page]
        assert page._current_project_path == str(named)
        assert not page._dirty
        assert original.read_bytes() == before
        assert [item.path for item in recoverable_autosaves(directory)] == [original]
        release.set()
        wait_for(lambda: page._tasks.active_count == 0, qapp)
        assert not page._data_browser.get_all_datasets()
    finally:
        release.set()
        timer.stop()


@pytest.mark.real_save_guard
def test_autosave_claim_in_other_tab_keeps_dirty_tab_when_open_is_requested(
    qapp, tmp_path, untitled_shell
):
    from threading import Event

    from tests.gui.test_project_shell import _ds

    claiming = untitled_shell.current_page()
    dirty = untitled_shell.add_project()
    dataset = _ds()
    dirty._data_browser.add_dataset(dataset)
    assert dirty._dirty
    original_model = dirty._project_model
    named = tmp_path / "new.asymp"
    save_project(claiming.collect_project_state(), named)
    untitled_shell._tabs.setCurrentIndex(0)
    entered, release = Event(), Event()
    requests = []

    def claim(worker):
        entered.set()
        release.wait(5)
        return "Claim finished"

    timer = QTimer(untitled_shell)

    def request_open_on_other_page():
        if entered.is_set():
            timer.stop()
            untitled_shell._tabs.setCurrentIndex(1)
            untitled_shell.open_project(str(named))
            requests.append(dirty.statusBar().currentMessage())
            release.set()

    timer.timeout.connect(request_open_on_other_page)
    timer.start(10)
    try:
        assert untitled_shell._run_autosave_task("Claiming untitled autosaves…", claim) == (
            "Claim finished"
        )
        assert requests == ["Finish or cancel the current file load before opening a project."]
        assert untitled_shell.pages() == [claiming, dirty]
        assert dirty._project_model is original_model
        assert dirty._data_browser.get_dataset(dataset.run_number) is dataset
        assert dirty._dirty

        untitled_shell.open_project(str(named))
        opened = untitled_shell.current_page()
        assert untitled_shell.pages() == [claiming, dirty, opened]
        assert opened._current_project_path == str(named)
        assert dirty._data_browser.get_dataset(dataset.run_number) is dataset
    finally:
        release.set()
        timer.stop()


@pytest.mark.real_save_guard
@pytest.mark.parametrize("choice", ["load", "open"])
def test_workspace_cancel_preserves_newer_named_autosave(monkeypatch, qapp, tmp_path, choice):
    import os

    from PySide6.QtWidgets import QMessageBox

    from asymmetry.gui.utils import project_autosave
    from tests._qt_helpers import wait_for
    from tests.gui.test_project_autosave import _patch_recovery_choice

    mainwindow, state = TestProjectRestore._two_run_project(tmp_path, monkeypatch, qapp)
    window = mainwindow.MainWindow()
    window.show()
    path = tmp_path / "saved.asymp"
    snapshot = project_autosave.saved_autosave_path(path)
    save_project(window.collect_project_state(), path)
    save_project(state, snapshot)
    newer = path.stat().st_mtime + 10
    os.utime(snapshot, (newer, newer))
    complete = snapshot.read_bytes()
    monkeypatch.setattr(project_autosave, "autosave_interval_minutes", lambda: 5)
    plot = window._plot_panel.restore_state

    def stop_after_plot(*args, **kwargs):
        plot(*args, **kwargs)
        cancel = window._project_restore.findChild(QPushButton)
        QTimer.singleShot(0, cancel, cancel.click)

    monkeypatch.setattr(window._plot_panel, "restore_state", stop_after_plot)
    try:
        with monkeypatch.context() as recovery:
            _patch_recovery_choice(recovery, choice)
            assert window._open_project_file(str(path))
        assert window._current_project_path == str(path)
        assert window._project_load_incomplete
        if choice == "open":
            assert not window._dirty
            assert window.close()
            assert snapshot.read_bytes() == complete
            return
        assert window._dirty
        assert window._data_browser.get_dataset(-1) is not None
        window._autosave.write()
        wait_for(lambda: not window._project_save_active, qapp)
        assert snapshot.read_bytes() == complete
        monkeypatch.setattr(QMessageBox, "warning", lambda *args: QMessageBox.StandardButton.Save)
        window._write_project(str(path))
        wait_for(lambda: not window._project_save_active, qapp)
        assert not window._project_load_incomplete
        assert not snapshot.exists()
        window._data_browser.select_runs({-1})
        window._mark_dirty()
        window._autosave.write()
        wait_for(lambda: not window._project_save_active, qapp)
        assert snapshot.exists()
        assert snapshot.read_bytes() != complete
    finally:
        window._clear_dirty()
        window.close()


@pytest.mark.parametrize("reuse", [False, True], ids=["new-window", "reused-window"])
def test_project_reopens_single_rotating_projection_on_its_worker(
    monkeypatch, qapp, tmp_path, reuse
):
    from threading import Event, get_ident

    import asymmetry.gui.mainwindow as mainwindow
    from asymmetry.gui.utils import vector_projections
    from asymmetry.gui.widgets.rotating_frame_bar import FRAME_METADATA_KEY
    from tests.gui.test_rotating_frame_projection import _frame, _rotate, _show, _vector

    source = tmp_path / "rotating-source.nxs"
    source.write_bytes(b"synthetic rotating acquisition")
    number = 916

    def make_run(_path):
        dataset = _vector(number)
        dataset.run.source_file = str(source)
        return dataset

    monkeypatch.setattr(mainwindow.MainWindow, "_load_file", sample_method(make_run))
    first = mainwindow.MainWindow()
    saved_frame = _frame(rf_phase_deg=35.0)
    first._project_model.rotating_frames[number] = saved_frame
    dataset = make_run(str(source))
    applied, _ = first._apply_grouping_settings_to_dataset(
        dataset, first._extract_grouping_overrides(dataset)
    )
    assert applied
    panel = _show(first, dataset)
    _rotate(panel)
    bar = panel._projection_bar
    bar.set_selected(["P_x"])
    bar.selection_changed.emit(bar.selected_labels())
    (expected,) = panel._vector_subplot_datasets["P′_x"]
    state = first.collect_project_state()
    assert state["plot_state"]["projection_selection"] == ["P_x"]
    assert state["plot_state"]["rotating_frame"]["rotating"]
    path = tmp_path / "rotating.asymp"
    save_project(state, path)
    if reuse:
        first._project_model.rotating_frames[number] = _frame(rf_phase_deg=80.0)
        first._on_frames_changed()
        assert first._plot_panel.fit_target_projection() == "P′_x"
        reopened = first
    else:
        first._clear_dirty()
        first.close()
        reopened = mainwindow.MainWindow()

    rotate = vector_projections.rotate_selected_projections
    entered, release = Event(), Event()
    threads, heartbeats = [], []
    gui_thread = get_ident()

    def held_rotation(*args, **kwargs):
        if not entered.is_set():
            threads.append(get_ident())
            entered.set()
            release.wait(5)
        return rotate(*args, **kwargs)

    monkeypatch.setattr(vector_projections, "rotate_selected_projections", held_rotation)
    reopened.show()
    timer = QTimer(reopened)

    def observe_held_rotation():
        if entered.is_set() and not release.is_set():
            dialog = reopened._project_restore
            heartbeats.append((dialog.isVisible(), dialog.labelText()))
            release.set()

    timer.timeout.connect(observe_held_rotation)
    timer.start(10)
    try:
        assert reopened._open_project_file(str(path))
        assert threads and threads[0] != gui_thread
        assert heartbeats == [(True, "Preparing vector projections…")]
        assert reopened._plot_panel.frame_rotating()
        assert list(reopened._plot_panel._vector_subplot_datasets) == ["P′_x"]
        fitted = reopened._fit_panel.single_dataset()
        assert fitted.metadata["projection"] == "P′_x"
        assert fitted.metadata[FRAME_METADATA_KEY].frame == saved_frame
        (actual,) = reopened._plot_panel._vector_subplot_datasets["P′_x"]
        np.testing.assert_allclose(actual.time, expected.time)
        np.testing.assert_allclose(actual.asymmetry, expected.asymmetry)
        np.testing.assert_allclose(actual.error, expected.error)
    finally:
        release.set()
        timer.stop()
        reopened.close()
