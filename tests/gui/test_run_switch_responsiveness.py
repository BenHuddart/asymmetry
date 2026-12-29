"""Run-switch cost pins: what a data-browser selection change may compute.

Switching the active run on fine-resolution data (~90k bins) used to stall
the GUI for 150–300 ms: matplotlib ``errorbar`` construction, four grouped
count-domain rebuilds of the same crop, a hidden grouped-fit window rebuilt
on every switch, the leaving run's fit form saved and restored, and periodic
full garbage collections. These tests pin each fix with an invocation count
driven through the real selection pipeline (``DataBrowserPanel.select_runs``
→ ``selection_changed`` → ``dataset_selected``).
"""

from __future__ import annotations

import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton, QWidget  # noqa: E402

import asymmetry.gui.panels.fit.grouped_preparation as grouped_fit_module  # noqa: E402
from asymmetry.core.data.dataset import Histogram, MuonDataset, Run  # noqa: E402
from asymmetry.core.fitting import grouped_time_domain  # noqa: E402
from asymmetry.core.representation import RepresentationType  # noqa: E402
from asymmetry.gui.mainwindow import MainWindow  # noqa: E402
from asymmetry.gui.tasks import TaskCancelledError, TaskWorker  # noqa: E402
from tests._qt_helpers import wait_for  # noqa: E402

pytestmark = [pytest.mark.gui]


@pytest.fixture
def mainwindow(qapp: QApplication) -> MainWindow:
    window = MainWindow()
    qapp.processEvents()
    yield window
    window.close()
    window.deleteLater()


def _grouped_dataset(run_number: int, n_bins: int = 64) -> MuonDataset:
    """A two-detector run with grouping, so grouped count domains can be built."""
    t = np.arange(n_bins, dtype=float) * 0.05
    counts_f = 1000.0 * np.exp(-t / 2.2) * (1.0 + 0.2 * np.cos(2.0 * t)) + 5.0
    counts_b = 900.0 * np.exp(-t / 2.2) * (1.0 - 0.2 * np.cos(2.0 * t)) + 5.0
    run = Run(
        run_number=run_number,
        histograms=[
            Histogram(counts=counts_f, bin_width=0.05),
            Histogram(counts=counts_b, bin_width=0.05),
        ],
        metadata={"run_number": run_number, "field": 100.0, "temperature": 5.0},
        grouping={
            "groups": {1: [1], 2: [2]},
            "group_names": {1: "F", 2: "B"},
            "forward_group": 1,
            "backward_group": 2,
            "alpha": 1.0,
            "first_good_bin": 0,
            "last_good_bin": n_bins - 1,
            "bunching_factor": 1,
            "deadtime_correction": False,
        },
    )
    asym = 100.0 * (counts_f - counts_b) / (counts_f + counts_b)
    return MuonDataset(
        time=t,
        asymmetry=asym,
        error=np.full_like(t, 0.5),
        metadata={"run_number": run_number, "field": 100.0, "temperature": 5.0},
        run=run,
    )


def _load_two_runs(mainwindow: MainWindow) -> tuple[MuonDataset, MuonDataset]:
    a, b = _grouped_dataset(9101), _grouped_dataset(9102)
    mainwindow._data_browser.add_dataset(a)
    mainwindow._data_browser.add_dataset(b)
    mainwindow._data_browser.select_runs({9101})
    QApplication.processEvents()
    return a, b


def _worker_sized_dataset(run_number: int) -> MuonDataset:
    dataset = _grouped_dataset(run_number, n_bins=256)
    # The detector arrays cross the worker boundary even though only 256 bins are good.
    for histogram in dataset.run.histograms:
        histogram.counts = np.resize(histogram.counts, 4097)
    return dataset


@pytest.mark.styled
def test_queued_view_switch_keeps_the_last_plot(
    mainwindow: MainWindow, qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _worker_sized_dataset(9101)
    mainwindow._data_browser.add_dataset(dataset)
    mainwindow._data_browser.select_runs({9101})
    mainwindow.show()
    qapp.processEvents()

    errors = []
    returned = []

    def click(view: str) -> None:
        mainwindow._domain_buttons_by_token[view].click()
        returned.append(view)

    monkeypatch.setattr(sys, "excepthook", lambda *args: errors.append(args))
    views = ("frequency", "groups", "fb_asymmetry")
    for view in views:
        QTimer.singleShot(0, mainwindow, lambda view=view: click(view))
    wait_for(lambda: len(returned) == len(views) and not mainwindow._tasks.active_count, qapp)

    workspace = mainwindow._plot_workspace
    assert not errors
    assert workspace.active_view() == "fb_asymmetry"
    assert [
        view for view, button in mainwindow._domain_buttons_by_token.items() if button.isChecked()
    ] == ["fb_asymmetry"]
    assert workspace._panel_stack.currentWidget() is mainwindow._plot_panel
    assert len(mainwindow._plot_panel._current_datasets) == 1
    assert mainwindow._plot_panel._current_datasets[0] is dataset
    assert not mainwindow._plot_panel._grouped_time_subplot_datasets
    assert mainwindow._fit_stack.currentWidget() is mainwindow._fit_panel
    assert {
        key for key, dock in mainwindow._inspector_dock_map().items() if dock.isVisible()
    } == set(mainwindow._INSPECTOR_DOMAIN_CONFIG["fb_asymmetry"][0])
    assert mainwindow._status_sel_label.text().endswith("F-B asymmetry view")
    assert mainwindow.statusBar().currentMessage() == "Viewing run 9101"
    assert returned == list(views)


@pytest.mark.styled
@pytest.mark.parametrize("view", ["groups", "fb_asymmetry"])
def test_visible_switch_prepares_only_the_requested_grouped_counts(
    mainwindow: MainWindow,
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    view: str,
) -> None:
    dataset = _worker_sized_dataset(9101)
    mainwindow._data_browser.add_dataset(dataset)
    mainwindow._data_browser.select_runs({9101})
    mainwindow.show()
    qapp.processEvents()

    calls = []
    original = grouped_time_domain.build_grouped_time_domain_groups

    def count(dataset, **kwargs):
        calls.append(dataset.run_number)
        return original(dataset, **kwargs)

    monkeypatch.setattr(grouped_time_domain, "build_grouped_time_domain_groups", count)
    monkeypatch.setattr(grouped_fit_module, "build_grouped_time_domain_groups", count)
    buttons = mainwindow._domain_buttons_by_token
    if view == "fb_asymmetry":
        buttons["frequency"].click()
        wait_for(lambda: not mainwindow._tasks.active_count, qapp)
    buttons[view].click()
    wait_for(lambda: not mainwindow._tasks.active_count, qapp)

    assert mainwindow._plot_workspace.active_view() == view
    assert buttons[view].isChecked()
    panel = mainwindow._plot_panel
    if view == "groups":
        assert [trace.run_label for trace in panel._grouped_time_subplot_datasets] == ["F", "B"]
        assert calls == [9101]
    else:
        assert len(panel._current_datasets) == 1
        assert panel._current_datasets[0] is dataset
        assert calls == []


@pytest.mark.styled
def test_groups_view_returns_while_worker_waits_and_switch_back_cancels_it(
    mainwindow: MainWindow, qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _worker_sized_dataset(9101)
    mainwindow._data_browser.add_dataset(dataset)
    mainwindow._data_browser.select_runs({9101})
    mainwindow.show()
    qapp.processEvents()

    working, released, cancelled = threading.Event(), threading.Event(), threading.Event()
    gui_thread = threading.get_ident()
    original = grouped_time_domain.build_grouped_time_domain_groups

    def gated(dataset, *, cancel_check, **kwargs):
        assert threading.get_ident() != gui_thread
        working.set()
        assert released.wait(30)
        try:
            cancel_check()
        except TaskCancelledError:
            cancelled.set()
            raise
        return original(dataset, cancel_check=cancel_check, **kwargs)

    monkeypatch.setattr(grouped_time_domain, "build_grouped_time_domain_groups", gated)
    buttons = mainwindow._domain_buttons_by_token
    try:
        buttons["groups"].click()
        wait_for(working.is_set, qapp)
        assert mainwindow._plot_workspace.active_view() == "groups"
        assert not mainwindow._grouped_display._overlay.isHidden()
        buttons["fb_asymmetry"].click()
        assert mainwindow._plot_workspace.active_view() == "fb_asymmetry"
        assert mainwindow._grouped_display._overlay.isHidden()
    finally:
        released.set()
    wait_for(lambda: cancelled.is_set() and not mainwindow._tasks.active_count, qapp)
    assert mainwindow._plot_panel._current_datasets == [dataset]
    assert not mainwindow._plot_panel._grouped_time_subplot_datasets


@pytest.mark.styled
@pytest.mark.parametrize("objective", ["poisson", "gaussian"])
def test_grouped_fit_preview_prepares_and_reuses_the_cropped_observation(
    mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch, objective: str
) -> None:
    dataset = _worker_sized_dataset(9101)
    source = dataset.run.histograms[0]
    source.count_variance = np.maximum(source.counts, 1.0)
    mainwindow._data_browser.add_dataset(dataset)
    mainwindow._data_browser.select_runs({9101})
    mainwindow.show()
    buttons = mainwindow._domain_buttons_by_token
    display_jobs = _hold_task_outcomes(mainwindow._tasks, monkeypatch)
    buttons["groups"].click()
    fingerprint = display_jobs[-1]
    fingerprint.finish(fingerprint.work(fingerprint.worker))
    display_job = display_jobs[-1]
    display_job.finish(display_job.work(display_job.worker))

    tab = mainwindow._multi_group_fit_window._single_fit_tab
    tab.set_current_dataset(
        replace(
            dataset,
            time=dataset.time[:30],
            asymmetry=dataset.asymmetry[:30],
            error=dataset.error[:30],
        )
    )
    tab.set_count_fit_cost(objective)
    table = tab._group_param_table
    background_row = next(
        row
        for row in range(table.rowCount())
        if table.item(row, 0).data(Qt.ItemDataRole.UserRole) == "background"
    )
    table.item(background_row, 1).setText("7.5")
    publication = []
    tab.grouped_preview_requested.connect(
        lambda datasets, plots: publication.append((datasets, plots))
    )
    jobs = _hold_task_outcomes(tab._fit_call_runner, monkeypatch)
    full_builds = []
    original = grouped_fit_module.build_grouped_time_domain_datasets

    def build_full(member, **kwargs):
        full_builds.append(member.run_number)
        return original(member, **kwargs)

    monkeypatch.setattr(grouped_fit_module, "build_grouped_time_domain_datasets", build_full)

    tab._preview_btn.click()
    capture = jobs[-1]
    assert not publication
    capture.finish(capture.work(capture.worker))
    prepare = jobs[-1]
    assert prepare is not capture
    result = prepare.work(prepare.worker)
    assert not full_builds
    groups = result.members[9101]
    assert len(groups) == 2
    np.testing.assert_allclose(groups[0].time, dataset.time[:30])
    raw_counts = source.counts[:30]
    raw_errors = np.sqrt(source.count_variance[:30])
    np.testing.assert_allclose(result.context[1][0].time, dataset.time)
    compact = groups[0].time
    from asymmetry.core.utils.constants import MUON_LIFETIME_US

    scale = np.exp(compact / MUON_LIFETIME_US) if objective == "gaussian" else 1.0
    np.testing.assert_allclose(groups[0].counts, raw_counts * scale)
    np.testing.assert_allclose(groups[0].error, raw_errors * scale)
    prepare.finish(result)
    assert table.item(background_row, 1).text() == "7.5"
    assert len(publication) == 1
    assert set(publication[0][1]) == {-9101001, -9101002}
    np.testing.assert_allclose(publication[0][0][0].time, dataset.time)

    tab._preview_btn.click()
    capture = jobs[-1]
    capture.finish(capture.work(capture.worker))
    assert len(publication) == 2
    assert jobs[-1] is capture

    source.count_variance[1] += 10.0
    tab._preview_btn.click()
    capture = jobs[-1]
    capture.finish(capture.work(capture.worker))
    assert jobs[-1] is not capture
    updater = jobs[-1]
    updated = updater.work(updater.worker)
    assert full_builds == [9101]
    assert updated.members[9101][0].error[1] > groups[0].error[1]
    updater.finish(updated)
    assert len(publication) == 3

    source.count_variance[1] += 10.0
    tab._preview_btn.click()
    capture = jobs[-1]
    capture.finish(capture.work(capture.worker))
    outdated = jobs[-1]
    source.count_variance[1] += 10.0
    with pytest.raises(TaskCancelledError):
        outdated.work(outdated.worker)
    outdated.cancel()
    assert len(publication) == 3
    assert tab._grouped_preparation._overlay.isHidden()

    source.count_variance[100] = np.nan
    dataset.run.grouping.update(
        background_correction=True, background_mode="range", background_range=[70, 80]
    )
    crop_options = {"t_min": float(compact[0]), "t_max": float(compact[-1])}
    assert grouped_time_domain.build_grouped_time_domain_groups(dataset, **crop_options)
    tab._preview_btn.click()
    capture = jobs[-1]
    capture.finish(capture.work(capture.worker))
    invalid = jobs[-1]
    invalid.finish(invalid.work(invalid.worker))
    assert len(publication) == 3
    assert "unknown independent count noise" in tab._results_card.content_html()

    dataset.run.grouping["background_range"] = [99, 101]
    with pytest.raises(ValueError, match="unknown independent count noise"):
        grouped_time_domain.build_grouped_time_domain_groups(dataset, **crop_options)


@pytest.mark.parametrize(("target", "fitter"), [(1, "fit_fb_alpha"), (2, "fit_single_histogram")])
def test_count_targets_accept_empty_grouped_nuisance_cells(
    mainwindow: MainWindow,
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    target: int,
    fitter: str,
) -> None:
    from asymmetry.gui.panels.fit import global_tab

    dataset = _grouped_dataset(9101)
    mainwindow._data_browser.add_dataset(dataset)
    mainwindow._data_browser.select_runs({9101})
    mainwindow._domain_buttons_by_token["groups"].click()
    window = mainwindow._multi_group_fit_window
    tab = window._single_fit_tab
    assert tab._group_param_table.item(0, 1).text() == ""
    window._target_combo.setCurrentIndex(target)
    seen = []
    gui_thread = threading.get_ident()

    def finish(*args, **_kwargs):
        assert threading.get_ident() != gui_thread
        params = args[-1]
        seen.append(params["N0"].value)
        return SimpleNamespace(success=False, message="Fit call captured")

    monkeypatch.setattr(global_tab, fitter, finish)
    tab._fit_btn.click()
    assert tab.wait_for_fit()
    wait_for(lambda: not mainwindow._tasks.active_count, qapp)
    assert seen == [dataset.run.histograms[0].counts[0]]


@pytest.mark.parametrize(
    ("change", "phase", "outcome"),
    [
        ("target", "capture", "success"),
        ("members", "prepare", "error"),
        ("view", "prepare", "cancel"),
    ],
)
def test_old_grouped_fit_preparation_leaves_new_request_and_display_intact(
    mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch, change: str, phase: str, outcome: str
) -> None:
    first = _grouped_dataset(9101)
    second = _grouped_dataset(9102)
    for dataset in (first, second):
        mainwindow._data_browser.add_dataset(dataset)
    mainwindow._data_browser.select_runs({9101})
    mainwindow.show()
    buttons = mainwindow._domain_buttons_by_token
    buttons["groups"].click()
    window = mainwindow._multi_group_fit_window
    tab = window._single_fit_tab
    if change == "members":
        window._tabs.setCurrentWidget(window._batch_fit_tab)
        tab = window._batch_fit_tab
    prepared = []
    jobs = _hold_task_outcomes(tab._fit_call_runner, monkeypatch)
    tab._prepare_grouped_action(prepared.append)
    capture = jobs[-1]
    result = capture.work(capture.worker)
    old = capture
    if phase == "prepare":
        capture.finish(result)
        old = jobs[-1]
        result = old.work(old.worker)

    if change == "target":
        window._target_combo.setCurrentIndex(1)
        window._target_combo.setCurrentIndex(0)
    elif change == "members":
        mainwindow._data_browser.select_runs({9102})
    else:
        buttons["fb_asymmetry"].click()
        buttons["groups"].click()
    assert old.worker.is_cancelled()
    tab._prepare_grouped_action(prepared.append)
    new = jobs[-1]
    loader = tab._grouped_preparation._overlay
    assert not loader.isHidden()
    if outcome == "success":
        old.finish(result)
    elif outcome == "error":
        old.error("Stale grouped fit error")
    else:
        old.cancel()
    assert jobs[-1] is new
    assert not loader.isHidden()
    assert not prepared
    assert "Stale grouped fit error" not in tab._results_card.content_html()
    traces = mainwindow._plot_panel._grouped_time_subplot_datasets
    assert {trace.metadata["source_run_number"] for trace in traces} == {
        9102 if change == "members" else 9101
    }

    cancel = next(btn for btn in loader.findChildren(QPushButton) if btn.text() == "Cancel")
    cancel.click()
    assert new.worker.is_cancelled()
    assert loader.isHidden()


@pytest.mark.styled
def test_reference_rebunch_does_not_replace_a_new_raw_counts_view(
    mainwindow: MainWindow, qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.core.test_reference_timing import timing_runs
    from tests.gui.test_reduction_cache import rebunch_current_operation

    sample, reference = timing_runs()
    reference.grouping["t0_policy"] = {"mode": "manual", "offset_bins": 2}
    for histogram in reference.histograms:
        histogram.counts = np.resize(histogram.counts.astype(float), 4097)
    sample.grouping["background_run"] = {
        "run_number": 2,
        "source_file": reference.source_file,
        "period_number": 1,
    }
    for run in (sample, reference):
        mainwindow._data_browser.add_dataset(
            MuonDataset(np.array([]), np.array([]), np.array([]), run=run)
        )
    dataset = mainwindow._data_browser.get_dataset(1)
    rebunch_current_operation(mainwindow, dataset, 2)
    mainwindow._data_browser.select_runs({1})
    mainwindow._plot_panel.set_bunch_factor(2, emit_signal=False)
    mainwindow.show()
    mainwindow._plot_workspace.set_active_view("integral_scan")

    errors, returned = [], []
    monkeypatch.setattr(sys, "excepthook", lambda *args: errors.append(args))

    def click(action) -> None:
        action()
        returned.append(action)

    for action in (
        mainwindow._domain_buttons_by_token["fb_asymmetry"].click,
        mainwindow._raw_counts_action.trigger,
    ):
        QTimer.singleShot(0, mainwindow, lambda action=action: click(action))
    wait_for(lambda: len(returned) == 2, qapp)

    assert not errors
    assert mainwindow._plot_workspace.active_view() == "raw_counts"
    assert mainwindow._raw_counts_action.isChecked()
    assert not mainwindow._plot_panel._current_datasets
    assert any(
        "reference-run subtraction is unsupported" in text.get_text()
        for text in mainwindow._plot_panel._ax.texts
    )
    assert mainwindow._status_sel_label.text().endswith("raw counts view")


@pytest.mark.styled
@pytest.mark.parametrize("rotating", [False, True], ids=["lab", "rotating"])
def test_vector_preparation_does_not_publish_after_raw_counts_click(
    mainwindow: MainWindow, qapp: QApplication, monkeypatch: pytest.MonkeyPatch, rotating: bool
) -> None:
    from tests.gui.test_rotating_frame_projection import _frame, _show, _vector

    dataset = _vector(9101)
    dataset.time = np.arange(8) * dataset.run.histograms[0].bin_width
    dataset.asymmetry = np.zeros_like(dataset.time)
    dataset.error = np.ones_like(dataset.time)
    for histogram in dataset.run.histograms:
        histogram.counts = np.resize(histogram.counts, 1500)
    panel = _show(mainwindow, dataset)
    if rotating:
        mainwindow._project_model.rotating_frames[9101] = _frame()
        panel._projection_bar._rotating_btn.click()
    assert len(panel._subplot_axes_by_polarization) >= 2
    mainwindow.show()
    mainwindow._plot_workspace.set_active_view("integral_scan")

    paints, publications, errors, returned = [], [], [], []
    plot_vectors = panel.plot_vector_subplots
    capture_time = mainwindow._capture_time_results

    def plot(axes):
        paints.append(mainwindow._plot_workspace.active_view())
        plot_vectors(axes)

    def capture(datasets):
        publications.append(mainwindow._plot_workspace.active_view())
        capture_time(datasets)

    monkeypatch.setattr(panel, "plot_vector_subplots", plot)
    monkeypatch.setattr(mainwindow, "_capture_time_results", capture)
    monkeypatch.setattr(sys, "excepthook", lambda *args: errors.append(args))

    def click(action):
        action()
        returned.append(action)

    for action in (
        mainwindow._domain_buttons_by_token["fb_asymmetry"].click,
        mainwindow._raw_counts_action.trigger,
    ):
        QTimer.singleShot(0, mainwindow, lambda action=action: click(action))
    wait_for(lambda: len(returned) == 2 and not mainwindow._tasks.active_count, qapp)

    assert not errors
    assert mainwindow._plot_workspace.active_view() == "raw_counts"
    assert mainwindow._raw_counts_action.isChecked()
    assert "raw_counts" not in paints
    assert "raw_counts" not in publications
    assert panel._grouped_time_subplot_datasets
    assert mainwindow._status_sel_label.text().endswith("raw counts view")


def _hold_task_outcomes(tasks, monkeypatch: pytest.MonkeyPatch):
    jobs = []

    def hold(work, *, on_finished, on_error, on_cancelled, **_options):
        worker = TaskWorker(work)
        jobs.append(
            SimpleNamespace(
                worker=worker, work=work, finish=on_finished, error=on_error, cancel=on_cancelled
            )
        )
        return worker

    monkeypatch.setattr(tasks, "start", hold)
    return jobs


@pytest.mark.styled
@pytest.mark.parametrize(
    ("change", "late_outcome"),
    [
        ("view", "success"),
        ("view", "error"),
        ("view", "cancel"),
        ("selection", "error"),
        ("run", "success"),
        ("names", "success"),
        ("project", "cancel"),
    ],
)
def test_grouped_plot_rejects_late_results_after_input_changes(
    mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch, change: str, late_outcome: str
) -> None:
    display = mainwindow._grouped_display
    jobs = _hold_task_outcomes(display._tasks, monkeypatch)
    source = _worker_sized_dataset(9101)
    for dataset in (source, _worker_sized_dataset(9102)):
        mainwindow._data_browser.add_dataset(dataset)
    select = mainwindow._data_browser.select_runs
    select({9101})
    buttons = mainwindow._domain_buttons_by_token
    buttons["groups"].click()
    fingerprint = jobs[-1]
    fingerprint.finish(fingerprint.work(fingerprint.worker))
    old_plot = jobs[-1]
    old_result = old_plot.work(old_plot.worker)

    if change == "view":
        buttons["fb_asymmetry"].click()
        buttons["groups"].click()
    elif change == "selection":
        select({9102})
        select({9101})
    elif change == "run":
        source.run = replace(source.run)
        mainwindow._render_current_selection_plot()
    elif change == "names":
        source.run.grouping["group_names"][1] = "Renamed F"
        mainwindow._render_current_selection_plot()
    else:
        mainwindow._clear_all_state()
        mainwindow._data_browser.add_dataset(_worker_sized_dataset(9101))
        select({9101})
        buttons["groups"].click()

    new_fingerprint = jobs[-1]
    assert new_fingerprint is not fingerprint
    assert old_plot.worker.is_cancelled()
    assert not display._overlay.isHidden()
    if late_outcome == "success":
        old_plot.finish(old_result)
    elif late_outcome == "error":
        old_plot.error("Old grouped display failed")
    else:
        old_plot.cancel()
    assert not display._overlay.isHidden()
    assert not mainwindow._plot_panel._grouped_time_subplot_datasets
    assert "Old grouped display failed" not in [
        text.get_text() for text in mainwindow._plot_panel._ax.texts
    ]

    new_fingerprint.finish(new_fingerprint.work(new_fingerprint.worker))
    new_plot = jobs[-1]
    new_plot.finish(new_plot.work(new_plot.worker))
    assert display._overlay.isHidden()
    assert [ds.run_label for ds in mainwindow._plot_panel._grouped_time_subplot_datasets] == [
        "Renamed F" if change == "names" else "F",
        "B",
    ]
    assert all(
        ds.metadata["source_run_number"] == 9101
        for ds in mainwindow._plot_panel._grouped_time_subplot_datasets
    )


@pytest.mark.styled
def test_grouped_plot_snapshots_acquired_counts_and_invalidates_the_cache(
    mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs = _hold_task_outcomes(mainwindow._tasks, monkeypatch)
    source = _grouped_dataset(9101, n_bins=256)
    acquired = _worker_sized_dataset(9101).run
    for histogram in acquired.histograms:
        histogram.count_variance = histogram.counts.copy()
    source.run.grouping.update(period_inputs=(acquired,), period_mapping={1: "red"})
    mainwindow._data_browser.add_dataset(source)
    mainwindow._data_browser.select_runs({9101})
    buttons = mainwindow._domain_buttons_by_token
    buttons["groups"].click()

    first = jobs[-1]
    captured = first.work(first.worker)
    snapshot, _fingerprint = captured
    original = acquired.histograms[0].counts
    captured_counts = snapshot.run.grouping["period_inputs"][0].histograms[0].counts
    assert not np.shares_memory(original, captured_counts)
    assert not captured_counts.flags.writeable

    original *= 2
    first.finish(captured)
    reduction = jobs[-1]
    reduction.finish(reduction.work(reduction.worker))
    old = mainwindow._plot_panel._grouped_time_subplot_datasets[0]

    buttons["fb_asymmetry"].click()
    buttons["groups"].click()
    fingerprint = jobs[-1]
    fingerprint.finish(fingerprint.work(fingerprint.worker))
    updated = jobs[-1]
    updated.finish(updated.work(updated.worker))
    new = mainwindow._plot_panel._grouped_time_subplot_datasets[0]
    np.testing.assert_allclose(new.asymmetry, 2 * old.asymmetry)


@pytest.mark.parametrize(("view", "outcome"), [("fb_asymmetry", "error"), ("maxent", "cancel")])
def test_late_automatic_fft_overlay_leaves_active_view_status(
    mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch, view: str, outcome: str
) -> None:
    jobs = _hold_task_outcomes(mainwindow._tasks, monkeypatch)
    for number in (9101, 9102):
        mainwindow._data_browser.add_dataset(_grouped_dataset(number, n_bins=256))
    mainwindow._data_browser.select_runs({9101, 9102})
    mainwindow._frequency_plot_panel.set_overlay_enabled(True)
    workspace = mainwindow._plot_workspace
    workspace.set_active_view("frequency")
    old_batch = jobs[0]

    if view == "maxent":
        monkeypatch.setattr(mainwindow, "_dataset_supports_maxent", lambda _dataset: True)
        monkeypatch.setattr(mainwindow, "_current_selection_supports_maxent", lambda: True)
        workspace.set_available_views(["maxent"])
    workspace.set_active_view(view)
    mainwindow.statusBar().showMessage("Current view message")
    if outcome == "error":
        old_batch.error("Older overlay failed")
    else:
        old_batch.cancel()
    assert workspace.active_view() == view
    assert mainwindow.statusBar().currentMessage() == "Current view message"
    assert mainwindow._frequency_overlay.isHidden()


# ── fit-range crop memo ────────────────────────────────────────────────────


class TestFitDatasetMemo:
    def test_same_source_yields_the_same_crop_object(self, mainwindow: MainWindow) -> None:
        a, _b = _load_two_runs(mainwindow)
        first = mainwindow._get_fit_dataset(a)
        assert mainwindow._get_fit_dataset(a) is first
        assert mainwindow._get_fit_dataset(a) is first

    def test_reassigned_arrays_invalidate_the_crop(self, mainwindow: MainWindow) -> None:
        a, _b = _load_two_runs(mainwindow)
        first = mainwindow._get_fit_dataset(a)
        a.asymmetry = a.asymmetry * 1.1  # a re-reduction reassigns, never mutates in place
        second = mainwindow._get_fit_dataset(a)
        assert second is not first
        np.testing.assert_allclose(second.asymmetry, first.asymmetry * 1.1)

    def test_fit_range_change_invalidates_the_crop(self, mainwindow: MainWindow) -> None:
        a, _b = _load_two_runs(mainwindow)
        first = mainwindow._get_fit_dataset(a)
        mainwindow._plot_panel.set_fit_range(0.5, 2.0)
        second = mainwindow._get_fit_dataset(a)
        assert second is not first
        assert second.time.min() >= 0.5 and second.time.max() <= 2.0

    def test_bunch_factor_change_invalidates_the_crop(self, mainwindow: MainWindow) -> None:
        a, _b = _load_two_runs(mainwindow)
        mainwindow._plot_panel.set_fit_range(0.0, 1.0)  # a genuine (copied) crop
        first = mainwindow._get_fit_dataset(a)
        mainwindow._plot_panel.set_bunch_factor(2, emit_signal=False)
        second = mainwindow._get_fit_dataset(a)
        assert second is not first
        assert second.n_points < first.n_points

    def test_metadata_edits_reach_the_cached_crop(self, mainwindow: MainWindow) -> None:
        a, _b = _load_two_runs(mainwindow)
        mainwindow._plot_panel.set_fit_range(0.0, 1.0)
        first = mainwindow._get_fit_dataset(a)
        assert first is not a
        a.metadata["field"] = 4321.0  # field overrides are edited in place
        assert mainwindow._get_fit_dataset(a) is first
        assert first.metadata["field"] == pytest.approx(4321.0)

    def test_cache_hit_keeps_the_requested_fit_range_stamp(self, mainwindow: MainWindow) -> None:
        """A memo hit refreshes ``crop.metadata`` from the source (see
        ``test_metadata_edits_reach_the_cached_crop``), which would otherwise wipe the
        literal fit-range boundary ``PlotPanel.get_fit_dataset`` stamps on first build —
        the source dataset never carries that key. Regression for a fit-curve overlay
        silently reverting to the crop's own (surviving-bin) extent after any second
        request for the same crop, which happens routinely on a run switch (see the
        module docstring).
        """
        a, _b = _load_two_runs(mainwindow)
        # No bin lands on 0.02 (bins are multiples of 0.05), so the crop's own
        # time.min() is strictly greater than the requested t_min.
        mainwindow._plot_panel.set_fit_range(0.02, 1.0)
        first = mainwindow._get_fit_dataset(a)
        assert first.time.min() > 0.02
        assert first.metadata["fit_range"] == pytest.approx((0.02, 1.0))

        second = mainwindow._get_fit_dataset(a)  # memo hit
        assert second is first
        assert second.metadata["fit_range"] == pytest.approx((0.02, 1.0))

    def test_no_fit_range_entry_never_pins_the_source(self, mainwindow: MainWindow) -> None:
        # Nothing plotted yet, so no fit range is seeded: the "crop" is the
        # source itself and the memo must not hold it strongly.
        assert mainwindow._plot_panel.get_fit_range() == (None, None)
        source = _grouped_dataset(9198)
        assert mainwindow._get_fit_dataset(source) is source
        prepared = mainwindow._fit_dataset_memo[id(source)].views[None]
        assert prepared.analysis is None and prepared.crop is None

    def test_dead_source_drops_its_entry(self, mainwindow: MainWindow) -> None:
        import gc

        _load_two_runs(mainwindow)
        mainwindow._plot_panel.set_fit_range(0.0, 1.0)
        source = _grouped_dataset(9199)
        crop = mainwindow._get_fit_dataset(source)
        assert crop is not source
        key = id(source)
        assert key in mainwindow._fit_dataset_memo
        del source
        gc.collect()
        assert key not in mainwindow._fit_dataset_memo


# ── what one switch computes ───────────────────────────────────────────────


class _CountingGroupedWindow(QWidget):
    """Stand-in for MultiGroupFitWindow that records every binding."""

    def __init__(self) -> None:
        super().__init__()
        self.datasets: list[object] = []
        self.members: list[list[object]] = []
        self._title = "Multi-Group Fit"

    def set_dataset(self, dataset) -> None:
        self.datasets.append(dataset)
        if dataset is not None:
            self._title = f"Multi-Group Fit — {dataset.run_number}"

    def set_member_datasets(self, datasets) -> None:
        self.members.append(list(datasets))

    def set_fit_blocked(self, blocked: bool, reason: str = "") -> None:
        return

    def set_fit_range_display(self, x_min, x_max) -> None:
        return

    def dock_title(self) -> str:
        return self._title


def _install_counting_window(mainwindow: MainWindow) -> _CountingGroupedWindow:
    stub = _CountingGroupedWindow()
    mainwindow._multi_group_fit_window = stub
    mainwindow._fit_stack.addWidget(stub)
    return stub


class TestRunSwitchWork:
    def test_switch_binds_the_fit_panel_exactly_once(
        self, mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _a, _b = _load_two_runs(mainwindow)
        bound: list[object] = []
        original = mainwindow._fit_panel.set_dataset
        monkeypatch.setattr(
            mainwindow._fit_panel,
            "set_dataset",
            lambda dataset: (bound.append(dataset), original(dataset))[1],
        )

        mainwindow._data_browser.select_runs({9102})

        # The leaving run is not re-bound first: one bind, to the new run.
        assert [getattr(d, "run_number", None) for d in bound] == [9102]

    def test_switch_builds_grouped_count_domains_for_the_crop_at_most_once(
        self, mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _a, _b = _load_two_runs(mainwindow)
        calls: list[int] = []
        original = grouped_fit_module.build_grouped_time_domain_groups

        def _counting(dataset, **kwargs):
            calls.append(int(dataset.run_number))
            return original(dataset, **kwargs)

        monkeypatch.setattr(grouped_fit_module, "build_grouped_time_domain_groups", _counting)

        mainwindow._data_browser.select_runs({9102})

        # Before the crop memo + same-object short-circuits this was four
        # rebuilds of the same run per switch (two visible-surface binds plus
        # the hidden window's two tabs).
        assert calls.count(9102) <= 1
        assert 9101 not in calls

    def test_switch_does_not_bind_the_hidden_grouped_window(self, mainwindow: MainWindow) -> None:
        _a, _b = _load_two_runs(mainwindow)
        stub = _install_counting_window(mainwindow)
        assert not mainwindow._should_launch_multi_group_fit_window()

        mainwindow._data_browser.select_runs({9102})
        mainwindow._data_browser.select_runs({9101})

        assert stub.datasets == []
        assert stub.members == []

    def test_entering_groups_view_binds_the_window_and_its_members(
        self, mainwindow: MainWindow
    ) -> None:
        a, b = _load_two_runs(mainwindow)
        stub = _install_counting_window(mainwindow)
        mainwindow._data_browser.select_runs({9102})
        assert stub.datasets == []

        mainwindow._plot_workspace.set_available_views(["fb_asymmetry", "groups"])
        mainwindow._plot_workspace.set_active_view("groups")
        assert mainwindow._should_launch_multi_group_fit_window()

        assert {d.run_number for d in stub.datasets if d is not None} == {9102}
        assert stub.members and [d.run_number for d in stub.members[-1]] == [9102]
        # While the window is the visible surface it tracks the selection.
        mainwindow._data_browser.select_runs({9101})
        assert [d.run_number for d in stub.datasets if d is not None][-1] == 9101


# ── in-flight spectrum recomputes ──────────────────────────────────────────


class TestRecomputeWaiters:
    def test_await_fires_immediately_when_nothing_is_in_flight(
        self, mainwindow: MainWindow
    ) -> None:
        fired: list[int] = []
        mainwindow._await_frequency_recomputes(
            [(1, RepresentationType.FREQ_FFT)], lambda: fired.append(1)
        )
        assert fired == [1]

    def test_ensure_waits_for_an_in_flight_run_instead_of_reporting_ready(
        self, mainwindow: MainWindow
    ) -> None:
        rep = RepresentationType.FREQ_FFT
        key = (4242, rep)  # no such run loaded: nothing to compute once it lands
        mainwindow._frequency_recompute_inflight.add(key)
        ready: list[int] = []

        mainwindow._ensure_frequency_spectra_for_runs_async([4242], rep, lambda: ready.append(1))

        assert ready == []  # parked behind the in-flight recompute
        mainwindow._frequency_recompute_inflight.discard(key)
        mainwindow._notify_frequency_recompute_done(key)
        assert ready == [1]
        assert mainwindow._frequency_recompute_waiters == []

    def test_superseded_recompute_result_is_dropped_and_waiters_released(
        self, mainwindow: MainWindow
    ) -> None:
        rep = RepresentationType.FREQ_FFT
        key = (4243, rep)
        cached: list[object] = []
        representation = SimpleNamespace(
            recipe={"fourier_config": {"padding": 8}},
            cache_datasets=lambda spectra: cached.append(spectra),
        )
        mainwindow._frequency_recompute_inflight.add(key)
        released: list[int] = []
        mainwindow._await_frequency_recomputes([key], lambda: released.append(1))

        mainwindow._on_frequency_recompute_finished(
            4243,
            rep,
            representation,
            [object()],
            0.0,
            recipe_at_start={"fourier_config": {"padding": 4}},  # recipe changed meanwhile
        )

        assert cached == []
        assert key not in mainwindow._frequency_recompute_inflight
        assert released == [1]
