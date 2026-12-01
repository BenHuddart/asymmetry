"""Batch completion reports failed fits and publishes only converged members."""

from __future__ import annotations

import os

import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import numpy as np
from PySide6.QtCore import QSettings

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.engine import FitResult
from asymmetry.core.fitting.likelihood import Objective
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.panels.fit.global_tab import FitLaunch
from asymmetry.gui.ui_manager import UI_SCALE_SETTINGS_KEY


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
    mw, qapp, failures, successful, completion
):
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
    launch = FitLaunch(
        model=model,
        global_params=(),
        datasets=tuple(panel.batch_datasets()),
    )
    panel.global_fit_started.emit(None)
    mw._last_fit_chi2 = 1.25
    mw._set_status_chi2(1.25)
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
    panel._on_fit_finished(launch, results_dict, ParameterSet())

    if successful:
        (recorded,) = mw._project_model.batches.values()
        assert recorded.member_run_numbers == successful
        assert set(recorded.results_by_run) == set(successful)
        assert panel._member_results == results_dict
        assert mw._last_fit_chi2 == 0.5
        assert mw._status_chi2_label.text() == "χ²/ν = 0.50"
        assert mw._dirty
    else:
        assert not mw._project_model.batches
        assert mw._last_fit_chi2 == 1.25
        assert mw._status_chi2_label.text() == "χ²/ν = 1.25"
        assert not mw._dirty

    log_messages = [
        line.partition("[FIT]  ")[2] for line in mw._log_panel.to_plain_text().splitlines()
    ]
    assert [message for message in log_messages if message.startswith("Batch fit completed")] == [
        completion
    ]
    qapp.processEvents()
    status = mw._status_sel_label
    assert not status.visibleRegion().isEmpty()
    assert status.text() == completion

    status.setMaximumWidth(200)
    qapp.processEvents()
    assert 0 < status.width() < status.fontMetrics().horizontalAdvance(completion)
    assert status.toolTip() == completion

    mw._data_browser.select_runs([12])
    qapp.processEvents()
    assert status.text() == "Run 12 · F-B asymmetry view"
    assert status.toolTip() != completion
