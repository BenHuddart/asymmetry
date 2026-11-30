"""Test worker preparation and GUI publication through normal project opening."""

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QProgressDialog

from asymmetry.core.data.dataset import Histogram, MuonDataset
from asymmetry.core.project import grouping_application as grouping
from asymmetry.core.project import save_project
from tests.gui.source_replay import sample_method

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

        def held_selection(*args):
            if not entered.is_set():
                reduction_threads.append(get_ident())
                entered.set()
                release.wait(1)
            return real_selection(*args)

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
            dialog.cancel()

        QTimer.singleShot(0, window, cancel_next_phase)

    monkeypatch.setattr(window._plot_panel, "restore_state", restore_plot_then_cancel)
    try:
        assert window._open_project_file(str(path))
        assert paint_beats == [("Opening Project", True)]
        assert window._project_load_incomplete
        assert window._current_project_path == str(path)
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


def test_reopens_saved_projection_and_binning_on_the_project_worker(monkeypatch, qapp, tmp_path):
    from threading import get_ident

    import asymmetry.gui.mainwindow as mainwindow
    from tests.gui.test_mainwindow_additional import _make_two_period_vector_dataset

    source = tmp_path / "vector.nxs"
    source.write_bytes(b"synthetic vector acquisition")
    number = 7454

    def make_run(_path):
        dataset = _make_two_period_vector_dataset(number)
        dataset.run.source_file = str(source)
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
        bunch_factor=2,
        polarization_axis="P_x",
        projection_selection=["P_x"],
        projection_memory={},
    )
    state["view_modes_state"] = None
    path = tmp_path / "vector.asymp"
    save_project(state, path)

    expected = make_run(str(source))
    expected_payload = first._extract_grouping_overrides(expected)
    expected_payload.update(forward_group=5, backward_group=6, vector_axis="P_x")
    assert first._apply_grouping_settings_to_dataset(expected, expected_payload)[0]
    original_bunch = mainwindow.prepare_wizard_dataset
    expected_bunch = original_bunch(expected, 2)
    first._clear_dirty()
    first.close()

    gui_thread = get_ident()
    projection_threads, bunch_threads = [], []
    original_projection = mainwindow.prepare_workspace_grouping

    def project(*args, **kwargs):
        projection_threads.append(get_ident())
        return original_projection(*args, **kwargs)

    def bunch(*args, **kwargs):
        bunch_threads.append(get_ident())
        return original_bunch(*args, **kwargs)

    monkeypatch.setattr(mainwindow, "prepare_workspace_grouping", project)
    monkeypatch.setattr(mainwindow, "prepare_wizard_dataset", bunch)
    window = mainwindow.MainWindow()
    window.show()
    try:
        assert window._open_project_file(str(path))
        actual = window._data_browser.get_dataset(number)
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
        window.close()
