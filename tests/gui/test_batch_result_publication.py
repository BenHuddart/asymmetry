"""Batch results survive recording and remain attached to the launching editor."""

from __future__ import annotations

import csv
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog, QMessageBox

from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.engine import FitCancelledError, FitResult
from asymmetry.core.fitting.input_attribution import fit_input_attribution
from asymmetry.core.fitting.likelihood import Objective, dataset_observations
from asymmetry.core.fitting.parameters import ParameterSet
from asymmetry.core.project.schema import load_project, save_project
from asymmetry.core.representation import RepresentationType
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.panels.fit import global_tab
from asymmetry.gui.ui_manager import UI_SCALE_SETTINGS_KEY
from asymmetry.gui.utils import series_trends
from asymmetry.gui.windows.global_fit_wizard_window import _ModelTarget
from tests._qt_helpers import wait_for
from tests.gui.test_global_fit_wizard_window import _fake_recommendation
from tests.gui.test_series_workflow import _spectrum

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


@pytest.mark.parametrize("changed", ["projection", "samples"])
def test_worker_keeps_the_other_input_over_identical_runs(batch_editor, qapp, monkeypatch, changed):
    window, tab, runs = batch_editor
    release = Event()
    global_fit = tab._fit_engine.global_fit
    datasets = tab.batch_datasets()
    projection = "P_x"
    offset = 0.0

    def members_for_runs(_runs, _fit_range, _representation, target):
        return [
            replace(
                dataset,
                asymmetry=dataset.asymmetry + offset,
                metadata={**dataset.metadata, "projection": target},
            )
            for dataset in datasets
        ], {}

    monkeypatch.setattr(window, "_batch_members_for_runs", members_for_runs)
    monkeypatch.setattr(window, "_current_single_fit_projection", lambda: projection)
    window._follow_fit_target_in_batch_draft()

    def fit(*args, **kwargs):
        assert release.wait(15)
        return global_fit(*args, **kwargs)

    monkeypatch.setattr(tab._fit_engine, "global_fit", fit)
    tab._fit_btn.click()
    try:
        assert tab._fit_worker is not None
        recipe = tab.current_recipe()
        projection = "P_y" if changed == "projection" else "P_x"
        offset = 0.1 if changed == "samples" else 0.0
        window._follow_fit_target_in_batch_draft()
        assert tab.current_recipe() == recipe
    finally:
        release.set()
    wait_for(lambda: tab._fit_worker is None, qapp, timeout_s=20)

    assert tab.open_series_id() is None
    assert tab._results_card.tag_text() == "No fit yet"
    for actual, source in zip(tab.batch_datasets(), datasets, strict=True):
        assert actual.metadata["projection"] == projection
        np.testing.assert_array_equal(actual.asymmetry, source.asymmetry + offset)
    (recorded,) = window._project_model.batches.values()
    assert recorded.projection == "P_x"
    assert set(recorded.results_by_run) == set(runs)


def test_time_completion_preserves_the_frequency_single_editor(batch_editor, qapp, monkeypatch):
    window, tab, runs = batch_editor
    release = Event()
    global_fit = tab._fit_engine.global_fit
    panel = window._fit_panel

    def fit(*args, **kwargs):
        assert release.wait(15)
        return global_fit(*args, **kwargs)

    monkeypatch.setattr(tab._fit_engine, "global_fit", fit)
    tab._fit_btn.click()
    try:
        assert tab._fit_worker is not None
        spectra = {run: [_spectrum(run)] for run in runs}
        for (spectrum,) in spectra.values():
            spectrum.metadata["fourier_display"] = "(Power)^1/2"
        window._frequency_spectra_by_run.update(spectra)
        window._plot_workspace.set_available_views(["fb_asymmetry", "frequency"])
        window._plot_workspace.set_active_view("frequency")
        panel.set_domain("frequency")
        frequency = window._frequency_spectra_by_run[runs[0]][0]
        panel.set_dataset(frequency)
        assert panel.single_dataset().run_number == runs[0]
        before = panel.get_single_form_state()
        provenance = panel._single_fit_provenance
    finally:
        release.set()
    wait_for(lambda: tab._fit_worker is None, qapp, timeout_s=20)

    assert panel.get_single_form_state() == before
    assert panel._single_fit_provenance == provenance
    assert panel._last_fitted_single_form is None
    (recorded,) = window._project_model.batches.values()
    assert recorded.rep_type.domain == "time"
    assert set(recorded.results_by_run) == set(runs)

    window._plot_workspace.set_active_view("fb_asymmetry")
    window._on_dataset_selected(runs[0])
    assert panel.get_single_form_state()["composite_model"] == recorded.canonical_model
    assert panel._single_fit_provenance == "own_slot"


@pytest.mark.parametrize("terminal", ["error", "cancelled", "success"])
def test_pending_worker_messages_keep_a_restored_series_card(
    batch_editor, qapp, monkeypatch, tmp_path, terminal
):
    window, tab, runs = batch_editor
    tab._fit_btn.click()
    wait_for(lambda: tab._fit_worker is None, qapp, timeout_s=20)
    (saved,) = window._project_model.batches.values()

    window._data_browser.select_runs(runs[:-1])
    window._on_new_series_from_selection()
    for row in range(tab._param_table.rowCount()):
        role = tab._param_table.cellWidget(row, 2)
        if role.currentText() == "Global":
            role.setCurrentText("Local")

    entered = Event()
    release = Event()
    delivered = Event()
    chained = global_tab.fit_asymmetry_series

    def fit(*args, progress_callback, max_workers, **kwargs):
        entered.set()
        assert release.wait(15)
        if terminal == "cancelled":
            assert kwargs["cancel_callback"]()
            raise FitCancelledError("cancelled")
        if terminal == "error":
            raise ValueError("invalid covariance")
        return chained(*args, max_workers=1, **kwargs)

    monkeypatch.setattr(global_tab, "fit_asymmetry_series", fit)
    tab._fit_btn.click()
    try:
        wait_for(entered.is_set, qapp)
        window._open_series_in_batch_tab(saved.batch_id)
        card = tab._results_card
        restored = (card.tag_text(), card._headline.text(), card.content_html())
        assert restored[0] == "Batch ⚠"
        worker = tab._fit_worker
        worker.progress.connect(lambda *_args: delivered.set())
        worker.progress.emit(1, 4, "")
        wait_for(delivered.is_set, qapp)
        assert (card.tag_text(), card._headline.text(), card.content_html()) == restored
        if terminal == "cancelled":
            tab._stop_btn.click()
            assert (card.tag_text(), card._headline.text(), card.content_html()) == restored
    finally:
        release.set()
    wait_for(lambda: tab._fit_worker is None, qapp, timeout_s=20)
    assert tab.open_series_id() == saved.batch_id
    assert (card.tag_text(), card._headline.text(), card.content_html()) == restored
    assert set(saved.results_by_run) == set(runs)
    assert window._project_model.active_series_id(saved.rep_type) == saved.batch_id
    assert window._plot_panel.active_fit_id() == saved.batch_id
    trend = window._fit_parameters_panel
    assert trend._active_group_id == saved.batch_id
    assert trend._selected_group_ids_from_buttons() == [saved.batch_id]
    assert _export_runs(trend, tmp_path, monkeypatch)[0] == set(runs)
    if terminal == "success":
        (late,) = [series for series in window._project_model.batches.values() if series != saved]
        assert set(late.results_by_run) == set(runs[:-1])
        assert window._plot_panel.has_fits_for_series(late.batch_id)


def test_open_wizard_cannot_publish_while_batch_worker_runs(batch_editor, qapp, monkeypatch):
    window, tab, runs = batch_editor
    tab._open_fit_wizard()
    wizard = tab._fit_wizard_window
    recommendation = _fake_recommendation(tab.batch_datasets())
    wizard.set_cached_recommendation(recommendation)
    wizard._choose_apply_target(_ModelTarget(recommendation.recommended_key))

    release = Event()
    global_fit = tab._fit_engine.global_fit

    def fit(*args, **kwargs):
        assert release.wait(15)
        return global_fit(*args, **kwargs)

    monkeypatch.setattr(tab._fit_engine, "global_fit", fit)
    tab._fit_btn.click()
    try:
        assert tab._fit_worker is not None
        launch = window._global_fit_launch
        wizard._apply_btn.click()
        assert wizard.statusBar().currentMessage() == (
            "Wait for the running Batch fit to finish before applying."
        )
        assert window._global_fit_launch is launch
        assert not window._project_model.batches
    finally:
        release.set()
    wait_for(lambda: tab._fit_worker is None, qapp, timeout_s=20)

    (recorded,) = window._project_model.batches.values()
    assert recorded.canonical_model == launch.model
    assert set(recorded.results_by_run) == set(runs)

    wizard._apply_btn.click()
    assert wizard.statusBar().currentMessage().startswith("Applied:")
    assert len(window._project_model.batches) == 2


def _prepare_vector_spectra(window, runs, rep_type, *, source_projection="P_x"):
    spectra = {}
    for run in runs:
        source = window._data_browser.get_dataset(run).run
        dataset = _spectrum(run)
        spectra[run] = replace(
            dataset,
            run=replace(source, grouping={**source.grouping, "vector_axis": source_projection}),
            metadata={
                **dataset.metadata,
                "plot_domain": "frequency",
                "fourier_display": "(Power)^1/2",
            },
        )
        window._store_frequency_spectra_for_run(run, [spectra[run]], rep_type=rep_type)
        window._project_model.ensure_dataset(run).ensure(rep_type).cache_datasets([spectra[run]])
    return spectra


def _configure_frequency_batch(window, view, spectra):
    panel = window._fit_panel
    tab = panel._global_tab
    window._plot_workspace.set_available_views(["fb_asymmetry", "frequency", "maxent"])
    window._plot_workspace.set_active_view(view)
    panel.set_domain("frequency")
    panel.set_datasets(list(spectra.values()))
    panel.set_dataset(next(iter(spectra.values())))
    panel._tabs.setCurrentWidget(tab)
    tab._apply_recipe_fit_range({"min": 0.0, "max": 30.0})
    for row in range(tab._param_table.rowCount()):
        tab._param_table.cellWidget(row, 2).setCurrentText("Global")


def _fit_spectra(datasets, _function, _global, _local, initial_params, **_kwargs):
    return {
        dataset.run_number: FitResult.from_computation(
            objective=Objective.GAUSSIAN,
            success=True,
            chi_squared=3.0,
            reduced_chi_squared=1.0,
            parameters=initial_params[dataset.run_number],
            input_attribution=fit_input_attribution(dataset_observations(dataset), dataset),
        )
        for dataset in datasets
    }, ParameterSet()


@pytest.mark.parametrize(
    ("view", "rep_type"),
    [("frequency", RepresentationType.FREQ_FFT), ("maxent", RepresentationType.FREQ_MAXENT)],
)
def test_vector_source_spectra_record_on_the_frequency_slot(
    batch_editor, qapp, monkeypatch, tmp_path, view, rep_type
):
    window, tab, runs = batch_editor
    spectra = _prepare_vector_spectra(window, runs, rep_type)
    spectra.update(_prepare_vector_spectra(window, runs[-1:], rep_type, source_projection="P_y"))
    _configure_frequency_batch(window, view, spectra)
    panel = window._fit_panel
    monkeypatch.setattr(tab._fit_engine, "global_fit", _fit_spectra)
    assert tab._fit_btn.isEnabled()
    tab._fit_btn.click()
    wait_for(lambda: tab._fit_worker is None, qapp)

    (recorded,) = window._project_model.batches.values()
    assert recorded.rep_type == rep_type
    assert recorded.projection is None
    assert window._global_fit_launch.editor.inputs[runs[0]][0] == "P_x"
    assert panel._single_fit_provenance == "own_slot"
    assert (runs[0], None, recorded.batch_id) in window._frequency_plot_panel._fit_curves_by_key

    card = tab._results_card
    outcome = (card.tag_text(), card._headline.text(), card._members_layout.count())
    assert outcome[1:] == ("4 of 4 converged", 4)
    for selection in (runs[-1:], runs[:2]):
        window._data_browser.select_runs(selection)
        qapp.processEvents()
        assert tab.open_series_id() == recorded.batch_id
        assert (card.tag_text(), card._headline.text(), card._members_layout.count()) == outcome
        assert set(tab._member_results) == set(runs)
        assert {dataset.run_number for dataset in tab.batch_datasets()} == set(runs)
        assert not tab._selection_hint.isHidden()
    window._frequency_plot_panel.set_overlay_enabled(True, emit_signal=True)
    assert window._frequency_overlay_active
    assert tab.open_series_id() == recorded.batch_id
    assert (card.tag_text(), card._headline.text(), card._members_layout.count()) == outcome
    window._frequency_plot_panel.set_overlay_enabled(False, emit_signal=True)

    path = tmp_path / "frequency-series.asymp"
    legacy = window.collect_project_state()
    legacy["schema_version"] = 46
    (legacy_series,) = legacy["batches"]
    legacy_series["projection"] = "P_x"
    recorded_axes = {
        int(run): result.pop("spectrum_source_projection")
        for run, result in legacy_series["results_by_run"].items()
    }
    assert recorded_axes == dict.fromkeys(runs[:-1], "P_x") | {runs[-1]: "P_y"}
    legacy_plot = legacy["plot_state"]["frequency_plot_state"]
    for kind in ("fit_curves_by_key", "fit_components_by_key", "fit_metadata_by_key"):
        legacy_plot[kind] = {
            key.replace("||", "|P_x|"): value for key, value in legacy_plot[kind].items()
        }
    save_project(legacy, path)
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_kw: QMessageBox.StandardButton.No)
    restored = MainWindow()
    restored.restore_project_state(load_project(path), str(path))
    saved = restored._project_model.batch(recorded.batch_id)
    assert saved.rep_type == rep_type
    assert saved.projection is None
    assert saved.extra["legacy_frequency_plot_projection"] == "P_x"
    assert restored._project_model.active_series_id(rep_type) == recorded.batch_id
    for run, result in saved.results_by_run.items():
        assert "spectrum_source_projection" not in result
        assert result["input_attribution"] == recorded.results_by_run[run]["input_attribution"]
    assert (runs[0], None, recorded.batch_id) in restored._frequency_plot_panel._fit_curves_by_key
    # The in-memory preset source and the spectra have no array snapshot in the project.
    restored._plot_workspace.set_active_view("fb_asymmetry")
    for run, spectrum in spectra.items():
        if restored._data_browser.get_dataset(run) is None:
            restored._data_browser.add_dataset(window._data_browser.get_dataset(run))
        restored._store_frequency_spectra_for_run(run, [spectrum], rep_type=rep_type)
    restored._data_browser.select_runs(runs[:1])
    restored._on_dataset_selected(runs[0])
    assert restored._current_selection_supports_maxent()
    restored._plot_workspace.set_available_views(["fb_asymmetry", view])
    restored._plot_workspace.set_active_view(view)
    assert restored._active_representation_type() == rep_type
    restored._fit_panel.set_dataset(spectra[runs[0]])
    assert restored._fit_panel.get_single_form_state()["composite_model"] == saved.canonical_model
    assert restored._fit_panel._single_fit_provenance == "own_slot"

    restored._open_series_in_batch_tab(saved.batch_id)
    restored_tab = restored._fit_panel._global_tab
    all_x = _prepare_vector_spectra(restored, runs, rep_type)
    restored_tab.replace_member_datasets(list(all_x.values()), {})
    monkeypatch.setattr(restored_tab._fit_engine, "global_fit", _fit_spectra)
    assert restored_tab._fit_btn.isEnabled()
    restored_tab._fit_btn.click()
    wait_for(lambda: restored_tab._fit_worker is None, qapp)
    all_x_id = restored_tab.open_series_id()
    assert all_x_id != saved.batch_id
    assert restored_tab._results_card._notice.text().startswith("Saved as a new series:")
    all_x_series = restored._project_model.batch(all_x_id)
    for run, result in all_x_series.results_by_run.items():
        assert result["spectrum_source_projection"] == "P_x"
        assert result["input_attribution"] == saved.results_by_run[run]["input_attribution"]

    restored_tab._fit_btn.click()
    wait_for(lambda: restored_tab._fit_worker is None, qapp)
    assert restored_tab.open_series_id() == all_x_id
    assert restored_tab._results_card._notice.text().startswith("Re-ran ")

    # The same sampled values can come from another source projection.
    different = _prepare_vector_spectra(restored, runs, rep_type, source_projection="P_y")
    restored_tab.replace_member_datasets(list(different.values()), {})
    restored_tab._fit_btn.click()
    wait_for(lambda: restored_tab._fit_worker is None, qapp)
    second = restored._project_model.batch(restored_tab.open_series_id())
    assert second.batch_id not in {saved.batch_id, all_x_id}
    assert second.results_by_run[runs[0]]["spectrum_source_projection"] == "P_y"
    assert (
        second.results_by_run[runs[0]]["input_attribution"]
        == saved.results_by_run[runs[0]]["input_attribution"]
    )


def test_delayed_fft_batch_does_not_take_over_the_maxent_plot(batch_editor, qapp, monkeypatch):
    window, tab, runs = batch_editor
    maxent = _prepare_vector_spectra(window, runs, RepresentationType.FREQ_MAXENT)
    _configure_frequency_batch(window, "maxent", maxent)
    monkeypatch.setattr(tab._fit_engine, "global_fit", _fit_spectra)
    tab._fit_btn.click()
    wait_for(lambda: tab._fit_worker is None, qapp)
    (other,) = window._project_model.batches.values()
    assert other.rep_type == RepresentationType.FREQ_MAXENT

    fft = _prepare_vector_spectra(window, runs, RepresentationType.FREQ_FFT)
    _configure_frequency_batch(window, "frequency", fft)
    assert window._project_model.active_series_id(RepresentationType.FREQ_FFT) is None

    release = Event()

    def fit(*args, **kwargs):
        assert release.wait(15)
        return _fit_spectra(*args, **kwargs)

    monkeypatch.setattr(tab._fit_engine, "global_fit", fit)
    tab._fit_btn.click()
    try:
        assert tab._fit_worker is not None
        window._plot_workspace.set_active_view("maxent")
        window._open_series_in_batch_tab(other.batch_id)
        frequency_plot = window._frequency_plot_panel
        assert frequency_plot.active_fit_id() == other.batch_id
        assert frequency_plot.shown_fit_ids(runs[0]) == [other.batch_id]
    finally:
        release.set()
    wait_for(lambda: tab._fit_worker is None, qapp)

    assert tab.open_series_id() == other.batch_id
    assert window._fit_parameters_panel._active_group_id == other.batch_id
    assert frequency_plot.active_fit_id() == other.batch_id
    assert frequency_plot.shown_fit_ids(runs[0]) == [other.batch_id]
    recorded = window._project_model.active_series_id(RepresentationType.FREQ_FFT)
    assert recorded is not None
    assert not frequency_plot.has_fits_for_series(recorded)

    window._plot_workspace.set_active_view("frequency")
    assert frequency_plot.active_fit_id() == recorded
    assert frequency_plot.shown_fit_ids(runs[0]) == [recorded]


def test_delayed_fft_does_not_fill_the_uncached_maxent_batch_editor(
    batch_editor, qapp, monkeypatch
):
    window, tab, runs = batch_editor
    fft = _prepare_vector_spectra(window, runs, RepresentationType.FREQ_FFT)
    _configure_frequency_batch(window, "frequency", fft)
    release = Event()

    def fit(*args, **kwargs):
        assert release.wait(15)
        return _fit_spectra(*args, **kwargs)

    monkeypatch.setattr(tab._fit_engine, "global_fit", fit)
    tab._fit_btn.click()
    try:
        assert tab._fit_worker is not None
        window._plot_workspace.set_active_view("maxent")
        assert window._active_representation_type() == RepresentationType.FREQ_MAXENT
        assert not window._frequency_cache(RepresentationType.FREQ_MAXENT)
        assert not tab.batch_datasets()
        assert tab.open_series_id() is None
    finally:
        release.set()
    wait_for(lambda: tab._fit_worker is None, qapp)

    assert tab._results_card.tag_text() == "No fit yet"
    assert tab._results_card._members_layout.count() == 0
    assert not tab._fit_btn.isEnabled()
    assert not tab.batch_datasets()
    (published,) = window._project_model.batches.values()
    assert published.rep_type == RepresentationType.FREQ_FFT
    assert set(published.results_by_run) == set(runs)


def test_worker_progress_does_not_hash_member_arrays(batch_editor, qapp, monkeypatch):
    _window, tab, _runs = batch_editor
    for row in range(tab._param_table.rowCount()):
        role = tab._param_table.cellWidget(row, 2)
        if role.currentText() == "Global":
            role.setCurrentText("Local")

    fingerprints = []
    observation_identity = series_trends.wizard_observation_identity

    def fingerprint(dataset):
        fingerprints.append(dataset.run_number)
        return observation_identity(dataset)

    monkeypatch.setattr(series_trends, "wizard_observation_identity", fingerprint)
    release = Event()

    def fit(*_args, **_kwargs):
        assert release.wait(15)
        raise FitCancelledError("cancelled")

    monkeypatch.setattr(global_tab, "fit_asymmetry_series", fit)
    tab._fit_btn.click()
    try:
        assert tab._fit_worker is not None
        launch_hashes = list(fingerprints)
        for step in range(1, 5):
            tab._fit_worker.progress.emit(step, 4, "")
            wait_for(lambda: tab._results_card.content_html() == f"Fitting run {step} of 4", qapp)
        assert fingerprints == launch_hashes
    finally:
        release.set()
    wait_for(lambda: tab._fit_worker is None, qapp)
    assert fingerprints == [*launch_hashes, *(ds.run_number for ds in tab.batch_datasets())]
