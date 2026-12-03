"""Batch results survive recording and remain attached to the launching editor."""

from __future__ import annotations

import csv
from threading import Event

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog

from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.engine import FitResult
from asymmetry.core.fitting.likelihood import Objective
from asymmetry.core.fitting.parameters import ParameterSet
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.ui_manager import UI_SCALE_SETTINGS_KEY
from tests._qt_helpers import wait_for

pytestmark = pytest.mark.gui


@pytest.fixture
def batch_editor(qapp):
    QSettings().setValue(UI_SCALE_SETTINGS_KEY, 1.0)
    window = MainWindow()
    window.show()
    window._on_generate_preset("ag_lf_decoupling")
    runs = [int(dataset.run_number) for dataset in window._data_browser.get_all_datasets()]
    window._on_dataset_selected(runs[0])
    window._plot_workspace.set_active_view("fb_asymmetry")
    window._data_browser.select_runs(runs)
    window._on_fit()
    tab = window._fit_panel._global_tab
    window._fit_panel._tabs.setCurrentWidget(tab)
    qapp.processEvents()

    model = CompositeModel(["LongitudinalFieldKT", "Constant"])
    tab._set_composite_model(
        model, seed_values={"A_1": "24", "Delta": "0.4", "B_L": "0", "A_bg": "0.3"}
    )
    for row, parameter in enumerate(model.param_names):
        tab._param_table.cellWidget(row, 2).setCurrentText(
            "File" if parameter == "B_L" else "Global"
        )
    tab._fit_range_min_spin.setValue(0.0)
    tab._fit_range_max_spin.setValue(10.0)
    tab._on_fit_range_spinbox_committed()
    qapp.processEvents()
    return window, tab, runs


def _export_runs(trend, tmp_path, monkeypatch):
    path = tmp_path / "fit.tsv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(path), ""))
    trend._export_tsv()
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = csv.DictReader((line for line in lines if not line.startswith("#")), delimiter="\t")
    return {int(row["Run"]) for row in rows}, set(lines)


def test_first_recording_and_rerun_keep_the_real_lf_fit_summary(
    batch_editor, qapp, tmp_path, monkeypatch
):
    window, tab, runs = batch_editor
    card = tab._results_card
    assert not window._project_model.data_groups

    for expected_notice in ("Saved as a new series:", "Re-ran "):
        assert tab._fit_btn.isEnabled()
        tab._fit_btn.click()
        wait_for(lambda: tab._fit_worker is None, qapp, timeout_s=20)
        assert card.tag_text() == "Batch ⚠"
        assert card._headline.text() == "4 of 4 converged"
        assert "4 flagged" in card.content_html()
        assert set(tab._member_results) == set(runs)
        assert card._members_layout.count() == 4
        assert card._notice.text().startswith(expected_notice)
        (series,) = window._project_model.batches.values()
        assert tab.open_series_id() == series.batch_id
        assert set(series.results_by_run) == set(runs)
        assert all(row["quality_flags"] for row in series.results_by_run.values())

    window._data_browser.select_runs(runs[:1])
    qapp.processEvents()
    assert tab.open_series_id() == series.batch_id
    assert card.tag_text() == "Batch ⚠"
    assert card._headline.text() == "4 of 4 converged"
    assert card._members_layout.count() == 4

    trend = window._fit_parameters_panel
    flags = {run: row["quality_flags"] for run, row in series.results_by_run.items()}
    assert {row.run_number: row.quality_flags for row in trend._rows} == flags
    exported, lines = _export_runs(trend, tmp_path, monkeypatch)
    assert exported == set(runs)
    for run, member_flags in flags.items():
        assert f"# Quality flags [run {run}]: {', '.join(member_flags)}" in lines
    assert "4 flagged" in window._log_panel.to_plain_text()


@pytest.mark.parametrize(
    ("n_failed", "tag"),
    [(0, "Batch ✓"), (1, "Batch ⚠"), (4, "Batch ⚠")],
    ids=["clean", "partial", "failed"],
)
def test_card_trend_and_export_account_for_worker_members(
    batch_editor, qapp, monkeypatch, tmp_path, n_failed, tag
):
    window, tab, runs = batch_editor
    successful = runs[n_failed:]
    failed = runs[:n_failed]

    def fit(datasets, _function, _global, _local, initial_params, **_kwargs):
        results = {
            dataset.run_number: FitResult.from_computation(
                objective=Objective.GAUSSIAN,
                success=dataset.run_number in successful,
                message="invalid covariance" if dataset.run_number in failed else "",
                chi_squared=100.0,
                reduced_chi_squared=1.0,
                parameters=initial_params[dataset.run_number],
                uncertainties={"A_1": 0.05, "Delta": 0.008, "A_bg": 0.003},
            )
            for dataset in datasets
        }
        return results, ParameterSet()

    monkeypatch.setattr(tab._fit_engine, "global_fit", fit)
    tab._fit_btn.click()
    wait_for(lambda: tab._fit_worker is None, qapp)

    card = tab._results_card
    assert card.tag_text() == tag
    assert card._headline.text() == f"{len(successful)} of 4 converged"
    assert card._members_layout.count() == 4
    log = window._log_panel.to_plain_text()
    assert f"Batch fit completed: {len(successful)} of 4 runs" in log
    for run in failed:
        label = window._data_browser.get_dataset(run).run_label
        assert f"run {label} failed: invalid covariance" in log
    chips = [card._members_layout.itemAt(i).widget() for i in range(4)]
    assert sum("invalid covariance" in chip.toolTip() for chip in chips) == n_failed

    if not successful:
        assert not window._project_model.batches
        assert card._notice.text() == ""
        return

    (recorded,) = window._project_model.batches.values()
    assert set(recorded.results_by_run) == set(successful)
    assert all(not row["quality_flags"] for row in recorded.results_by_run.values())
    assert "0 flagged" in log
    assert card._notice.text().startswith("Saved as a new series:")
    trend = window._fit_parameters_panel
    assert {row.run_number for row in trend._rows} == set(successful)
    assert _export_runs(trend, tmp_path, monkeypatch)[0] == set(successful)


def test_worker_cannot_overwrite_a_different_draft(batch_editor, qapp, monkeypatch):
    window, tab, runs = batch_editor
    release = Event()
    global_fit = tab._fit_engine.global_fit

    def fit(*args, **kwargs):
        assert release.wait(15)
        return global_fit(*args, **kwargs)

    monkeypatch.setattr(tab._fit_engine, "global_fit", fit)
    tab._fit_btn.click()
    try:
        assert tab._fit_worker is not None
        window._data_browser.select_runs(runs[:2])
        tab._set_composite_model(CompositeModel(["Exponential"]))
        draft_recipe = tab.current_recipe()
    finally:
        release.set()
    wait_for(lambda: tab._fit_worker is None, qapp, timeout_s=20)

    assert tab.open_series_id() is None
    assert tab.current_recipe() == draft_recipe
    assert {dataset.run_number for dataset in tab.batch_datasets()} == set(runs[:2])
    card = tab._results_card
    assert card.tag_text() == "No fit yet"
    assert card._members_layout.count() == 0
    assert card._notice.text() == ""

    (recorded,) = window._project_model.batches.values()
    assert set(recorded.results_by_run) == set(runs)
    assert recorded.canonical_model == CompositeModel(["LongitudinalFieldKT", "Constant"]).to_dict()
