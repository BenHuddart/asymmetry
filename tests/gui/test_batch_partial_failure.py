"""Batch completion reports failed fits and publishes only converged members."""

from __future__ import annotations

import os
from threading import Event

import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import numpy as np
from PySide6.QtCore import QSettings

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.engine import FitCancelledError, FitResult
from asymmetry.core.fitting.likelihood import Objective
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.panels.fit import global_tab
from asymmetry.gui.ui_manager import UI_SCALE_SETTINGS_KEY
from tests._qt_helpers import wait_for


@pytest.fixture
def mw(qapp):
    QSettings().setValue(UI_SCALE_SETTINGS_KEY, 1.0)
    return MainWindow()


def _dataset(run_number: int) -> MuonDataset:
    run = Run(
        run_number=run_number,
        histograms=[
            Histogram(np.array([10.0, 20.0, 30.0, 40.0]), 0.1, 0),
            Histogram(np.array([8.0, 16.0, 24.0, 32.0]), 0.1, 0),
        ],
        metadata={"field": 110.0},
        grouping={
            "groups": {1: [1], 2: [2]},
            "forward_group": 1,
            "backward_group": 2,
            "alpha": 1.0,
            "first_good_bin": 0,
            "last_good_bin": 3,
        },
    )
    return MuonDataset(
        np.array([0.0, 0.1, 0.2, 0.3]),
        np.array([0.1, 0.1, 0.1, 0.1]),
        np.array([0.01, 0.01, 0.01, 0.01]),
        {"run_number": run_number},
        run,
    )


def _batch_ready(mw, qapp):
    mw.show()
    qapp.processEvents()
    datasets = [_dataset(run) for run in (10, 11, 12)]
    for dataset in datasets:
        mw._data_browser.add_dataset(dataset)
    mw._plot_workspace.set_active_view("fb_asymmetry")
    mw._data_browser.select_runs([10])
    mw._fit_panel.set_datasets(datasets)
    qapp.processEvents()
    panel = mw._fit_panel._global_tab
    model = CompositeModel(["Exponential"])
    panel._set_composite_model(model)
    for row in range(panel._param_table.rowCount()):
        panel._param_table.cellWidget(row, 2).setCurrentText("Local")
    panel.set_batch_seeding_mode("chain")
    return panel, model


@pytest.mark.parametrize(
    ("failures", "successful", "completion"),
    [
        pytest.param(
            {11: "call limit reached, invalid parameters"},
            [10, 12],
            "Batch fit completed: 2 of 3 runs; run 11 failed: call limit reached, invalid parameters",
            id="partial",
        ),
        pytest.param(
            {10: "invalid parameters", 11: "call limit reached", 12: "invalid covariance"},
            [],
            "Batch fit completed: 0 of 3 runs; run 10 failed: invalid parameters; "
            "run 11 failed: call limit reached; run 12 failed: invalid covariance",
            id="all-failed",
        ),
    ],
)
def test_batch_completion_names_failures_and_stores_converged_members(
    mw, qapp, monkeypatch, failures, successful, completion
):
    panel, model = _batch_ready(mw, qapp)
    mw._clear_dirty()

    results_dict = {
        run: FitResult(objective=Objective.GAUSSIAN, success=False, message=failures[run])
        if run in failures
        else FitResult.from_computation(
            objective=Objective.GAUSSIAN,
            success=True,
            chi_squared=2.0,
            reduced_chi_squared=0.5,
            parameters=ParameterSet(
                [Parameter(name, value) for name, value in model.param_defaults.items()]
            ),
            uncertainties=dict.fromkeys(model.param_names, 0.01),
        )
        for run in (10, 11, 12)
    }
    release = [Event() for _ in results_dict]
    series = global_tab.fit_asymmetry_series

    def fit(dataset, *_args, **_kwargs):
        run = dataset.run_number
        if run > 10:
            assert release[run - 11].wait(15)
        return results_dict[run]

    def hold_finished_series(*args, **kwargs):
        result = series(*args, **kwargs)
        assert release[-1].wait(15)
        return result

    monkeypatch.setattr(panel._fit_engine, "fit", fit)
    monkeypatch.setattr(global_tab, "fit_asymmetry_series", hold_finished_series)
    assert panel._fit_btn.isEnabled()
    panel._fit_btn.click()
    try:
        for done, gate in enumerate(release, start=1):
            message = f"Fitting run {done} of 3"
            wait_for(lambda: panel._results_card.content_html() == message, qapp)
            assert panel._fit_worker is not None
            assert not mw._project_model.batches
            if done == 1:
                for dataset in panel.batch_datasets():
                    dataset.metadata["field"] = 220.0
                mw._data_browser.select_runs([10, 11])
                qapp.processEvents()
                assert {dataset.run_number for dataset in panel.batch_datasets()} == {10, 11}
                assert panel._results_card.content_html() == message
                selection_text = mw._status_sel_label.text()
            gate.set()
    finally:
        for gate in release:
            gate.set()
    wait_for(lambda: panel._fit_worker is None, qapp)
    assert panel._results_card.tag_text() == "No fit yet"
    assert panel._member_results == {}
    assert {dataset.run_number for dataset in panel.batch_datasets()} == {10, 11}
    assert panel.open_series_id() is None

    if successful:
        (recorded,) = mw._project_model.batches.values()
        assert recorded.member_run_numbers == successful
        assert {
            run: result["producing_field_gauss"] for run, result in recorded.results_by_run.items()
        } == dict.fromkeys(successful, 110.0)
        assert set(recorded.results_by_run) == set(successful)
        assert mw._dirty
    else:
        assert not mw._project_model.batches
        assert not mw._dirty
    assert not mw._status_chi2_label.text()

    log_messages = [
        line.partition("[FIT]  ")[2] for line in mw._log_panel.to_plain_text().splitlines()
    ]
    assert [message for message in log_messages if message.startswith("Batch fit completed")] == [
        completion
    ]
    qapp.processEvents()
    status = mw._status_sel_label
    assert not status.visibleRegion().isEmpty()
    assert status.text() == selection_text
    assert mw.statusBar().currentMessage() == completion
    message = mw._status_batch_message_label
    assert not message.visibleRegion().isEmpty()
    assert status.geometry().right() < message.geometry().left()
    assert message.text() == completion

    message.setMaximumWidth(200)
    qapp.processEvents()
    assert 0 < message.width() < message.fontMetrics().horizontalAdvance(completion)
    assert message.toolTip() == completion

    mw._plot_workspace.set_active_view("integral_scan")
    qapp.processEvents()
    assert status.text().endswith("integral scan view")
    assert not mw.statusBar().currentMessage()
    assert message.isHidden()

    mw._plot_workspace.set_active_view("fb_asymmetry")
    mw._data_browser.select_runs([12])
    qapp.processEvents()
    assert status.text() == "Run 12 · F-B asymmetry view"
    assert mw.statusBar().currentMessage() != completion


def test_batch_with_no_results_shows_a_transient_status(mw, qapp):
    _batch_ready(mw, qapp)
    mw._on_global_fit_started()
    selection_text = mw._status_sel_label.text()
    mw._fit_panel.global_fit_completed.emit({}, ParameterSet(), "")
    qapp.processEvents()

    assert mw._status_sel_label.text() == selection_text
    message = mw._status_batch_message_label
    assert not message.visibleRegion().isEmpty()
    assert message.text() == "Batch fit completed with no successful results"
    assert not mw._status_chi2_label.text()
    assert not mw._project_model.batches


def test_batch_queued_progress_does_not_override_stop(mw, qapp, monkeypatch):
    panel, _model = _batch_ready(mw, qapp)
    entered = Event()
    release = Event()

    def fit(*_args, cancel_callback, **_kwargs):
        entered.set()
        assert release.wait(15)
        assert cancel_callback()
        raise FitCancelledError("Fit cancelled.")

    monkeypatch.setattr(panel._fit_engine, "fit", fit)
    panel._fit_btn.click()
    try:
        wait_for(entered.is_set, qapp)
        panel._fit_worker.progress.emit(1, 3, "Fitting run 1 of 3")
        panel._stop_btn.click()
        qapp.processEvents()
        assert panel._results_card.content_html() == "Cancelling fit…"
        mw._data_browser.select_runs([10, 11])
        qapp.processEvents()
        assert panel._results_card.content_html() == "Cancelling fit…"
    finally:
        release.set()
    wait_for(lambda: panel._fit_worker is None, qapp)
    assert panel._results_card.content_html() == "Fit cancelled — no result recorded."
    assert not mw._project_model.batches


def test_shared_parameter_batch_keeps_indeterminate_card(mw, qapp, monkeypatch):
    panel, _model = _batch_ready(mw, qapp)
    panel._param_table.cellWidget(0, 2).setCurrentText("Global")
    entered = Event()
    release = Event()

    def global_fit(*_args, cancel_callback, **kwargs):
        assert "progress_callback" not in kwargs
        entered.set()
        assert release.wait(15)
        assert cancel_callback()
        raise FitCancelledError("Fit cancelled.")

    monkeypatch.setattr(panel._fit_engine, "global_fit", global_fit)
    panel._fit_btn.click()
    try:
        wait_for(entered.is_set, qapp)
        assert panel._results_card.content_html() == (
            "Fitting… This may take a moment for many datasets."
        )
        panel._stop_btn.click()
    finally:
        release.set()
    wait_for(lambda: panel._fit_worker is None, qapp)
