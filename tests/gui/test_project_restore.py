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


@pytest.mark.parametrize("terminal", ["finished", "error", "cancelled"])
def test_cancelled_preparation_cannot_publish_into_a_replacement_project(
    terminal, monkeypatch, qapp, tmp_path
):
    from threading import Event

    from PySide6.QtWidgets import QMessageBox

    import asymmetry.gui.mainwindow as mainwindow
    from asymmetry.gui.tasks import TaskCancelledError
    from tests._qt_helpers import wait_for

    _, state = TestProjectRestore._two_run_project(tmp_path, monkeypatch, qapp)
    first = tmp_path / "first.asymp"
    save_project(state, first)
    window = mainwindow.MainWindow()
    window.show()
    second = tmp_path / "second.asymp"
    save_project(window.collect_project_state(), second)
    real_prepare = mainwindow.prepare_project_acquisitions
    held, release = Event(), Event()
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args))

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

    def cancel_held_open():
        if held.is_set():
            timer.stop()
            window._bulk_load_cancel()

    timer.timeout.connect(cancel_held_open)
    timer.start(10)
    try:
        assert not window._open_project_file(str(first))
        assert held.is_set() and not release.is_set()
        assert window._open_project_file(str(second))
        model = window._project_model
        release.set()
        wait_for(lambda: window._tasks.active_count == 0, qapp, timeout_s=5)
        assert window._current_project_path == str(second)
        assert window._project_model is model
        assert not window._data_browser.get_all_datasets()
        assert not errors
    finally:
        release.set()
        window.close()


def test_closing_tab_fences_late_worker_result(monkeypatch, qapp, tmp_path):
    from threading import Event

    import asymmetry.gui.mainwindow as mainwindow
    from asymmetry.gui.shell import ProjectShell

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
        shutdown = page._shutdown_workers

        def release_then_close():
            release.set()
            shutdown()

        monkeypatch.setattr(page, "_shutdown_workers", release_then_close)
        shell.close_page(page)
        qapp.processEvents()
        assert shell.current_page() is survivor
        assert not survivor._data_browser.get_all_datasets()
    finally:
        release.set()
        shell.close()
