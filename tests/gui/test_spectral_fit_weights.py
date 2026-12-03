"""FFT observations flow through both GUI fit entry points."""

from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog

import asymmetry
from asymmetry.core.fitting.likelihood import dataset_observations
from asymmetry.core.fitting.result_summary import fit_result_summary
from asymmetry.core.project.schema import load_project, save_project
from asymmetry.core.representation.base import RepresentationType
from asymmetry.core.representation.frequency import FrequencyFFT
from asymmetry.core.representation.project_model import ProjectModel
from asymmetry.gui.mainwindow import MainWindow
from tests._qt_helpers import wait_for
from tests.gui.test_fourier_staleness_gui import _computed_window

pytestmark = pytest.mark.gui
FFT = RepresentationType.FREQ_FFT


@pytest.fixture
def computed_fft(qapp):
    window, first_source = _computed_window(MainWindow())
    _, second_source = _computed_window(window, run_number=78)
    run = int(first_source.run_number)
    window._data_browser.select_runs([run])
    window._plot_workspace.set_active_view("frequency")
    spectrum = window._cached_frequency_spectra(run, FFT)[0]
    return window, run, int(second_source.run_number), spectrum


@pytest.mark.parametrize("context", ["empty-maxent", "multi-run-overlay"])
def test_fft_single_status_clears_when_the_active_view_has_no_single_spectrum(
    computed_fft, context
):
    window, earlier, fitted, _ = computed_fft
    browser = window._data_browser
    browser.select_runs([fitted])
    window._frequency_plot_panel._set_fit_range(2.2, 3.15, emit_signal=True, redraw=False)
    single = window._fit_panel._single_tab
    single._fit_btn.click()
    assert single.wait_for_fit()
    assert not single._chi2_chip.isHidden()
    expected_chip = single._chi2_chip.text()
    expected_status = window._status_chi2_label.text()
    assert expected_status.startswith("Residual sum of squares = ")

    if context == "empty-maxent":
        window._domain_buttons_by_token["maxent"].click()
        assert window._plot_workspace.active_view() == "maxent"
        assert window._frequency_plot_panel._current_dataset is None
    else:
        window._frequency_plot_panel.set_overlay_enabled(True, emit_signal=True)
        browser.select_runs([earlier, fitted])
        assert window._frequency_overlay_active
        assert window._frequency_plot_panel._current_dataset.run_number == fitted

    assert window._fit_panel.single_dataset() is None
    assert not single._fit_btn.isEnabled()
    assert single._chi2_chip.isHidden()
    assert not window._status_chi2_label.text()

    if context == "empty-maxent":
        window._domain_buttons_by_token["frequency"].click()
        assert window._plot_workspace.active_view() == "frequency"
    else:
        browser.select_runs([fitted])
        assert not window._frequency_overlay_active

    assert window._fit_panel.single_dataset().run_number == fitted
    assert single._fit_btn.isEnabled()
    assert not single._chi2_chip.isHidden()
    assert single._chi2_chip.text() == expected_chip
    assert window._status_chi2_label.text() == expected_status


@pytest.mark.parametrize("overlay", [False, True], ids=["single", "overlay"])
def test_pending_fft_drops_an_in_flight_maxent_single_fit(computed_fft, qapp, monkeypatch, overlay):
    window, run, other, spectrum = computed_fft
    plot = window._frequency_plot_panel
    plot._set_fit_range(2.2, 3.15, emit_signal=True, redraw=False)
    single = window._fit_panel._single_tab
    single._fit_btn.click()
    assert single.wait_for_fit()
    expected_fft_status = window._status_chi2_label.text()
    fft = window._project_model.representation(run, FFT)
    fft_fit = fft.fit
    fft.cache_datasets([])
    window._frequency_cache(FFT).pop(run)
    if overlay:
        window._project_model.representation(other, FFT).cache_datasets([])
        window._frequency_cache(FFT).pop(other)

    maxent = RepresentationType.FREQ_MAXENT
    window._store_frequency_spectra_for_run(
        run,
        [
            replace(
                spectrum,
                asymmetry=2 * spectrum.asymmetry,
                metadata=spectrum.metadata | {"frequency_representation": "maxent"},
            )
        ],
        rep_type=maxent,
    )
    workspace = window._plot_workspace
    window._domain_buttons_by_token["maxent"].click()
    assert workspace.active_view() == "maxent"
    if overlay:
        window._plot_panel.set_overlay_enabled(False, emit_signal=True)
        plot.set_overlay_enabled(True, emit_signal=True)
        window._data_browser.select_runs([run, other])
        assert workspace.active_view() == "maxent"
        assert {ds.run_number for ds in window._data_browser.get_selected_datasets()} == {
            run,
            other,
        }
    single._fit_btn.click()
    assert single.wait_for_fit()
    assert window._status_chi2_label.text().startswith("Residual sum of squares = ")
    maxent_rep = window._project_model.representation(run, maxent)
    maxent_fit = maxent_rep.fit
    maxent_input = window._fit_panel.single_dataset()

    fit_started, release_fit = Event(), Event()
    fft_started, release_fft = Event(), Event()
    original_fit = single._fit_engine.fit
    original_fft = FrequencyFFT.compute

    def hold_maxent_fit(*args, **kwargs):
        fit_started.set()
        assert release_fit.wait(15)
        return original_fit(*args, **kwargs)

    def hold_fft(*args, **kwargs):
        fft_started.set()
        assert release_fft.wait(15)
        return original_fft(*args, **kwargs)

    monkeypatch.setattr(single._fit_engine, "fit", hold_maxent_fit)
    monkeypatch.setattr(FrequencyFFT, "compute", hold_fft)
    single._fit_btn.click()
    try:
        wait_for(fit_started.is_set, qapp)
        window._domain_buttons_by_token["frequency"].click()
        assert workspace.active_view() == "frequency"
        wait_for(fft_started.is_set, qapp)
        if overlay:
            assert {(run, FFT), (other, FFT)} <= window._frequency_recompute_inflight
        release_fit.set()
        assert single.wait_for_fit()
        assert fft.fit is fft_fit
        assert maxent_rep.fit is maxent_fit
        assert window._fit_panel.single_dataset() is None
        assert window._active_frequency_fit_dataset() is None
        assert not single._fit_btn.isEnabled()
        assert single._chi2_chip.isHidden()
        assert not window._status_chi2_label.text()
        if overlay:
            assert window._frequency_display_key is None
    finally:
        release_fit.set()
        release_fft.set()
        wait_for(lambda: not window._frequency_recompute_active, qapp)

    if overlay:
        assert window._frequency_overlay_active
        assert {dataset.run_number for dataset in plot._current_datasets} == {run, other}
        assert window._fit_panel.single_dataset() is None
        assert window._status_chi2_label.text() == ""
        window._data_browser.select_runs([run])

    bound = window._fit_panel.single_dataset()
    assert bound is not maxent_input
    assert bound.run_number == run
    assert single._fit_btn.isEnabled()
    assert not single._chi2_chip.isHidden()
    assert window._status_chi2_label.text() == expected_fft_status


@pytest.mark.parametrize("shared", [False, True], ids=["batch", "global"])
def test_gui_default_fft_uses_unit_weights_in_single_and_batch(
    computed_fft, qapp, monkeypatch, tmp_path, shared
):
    window, run, other_run, spectrum = computed_fft
    other_spectrum = window._cached_frequency_spectra(other_run, FFT)[0]
    for member in (spectrum, other_spectrum):
        member.metadata["projection"] = "P_x"
    assert not np.any(spectrum.error > 0)
    fit_range = (2.2, 3.15)
    expected_time = spectrum.time[(spectrum.time >= fit_range[0]) & (spectrum.time <= fit_range[1])]
    window._frequency_plot_panel._set_fit_range(*fit_range, emit_signal=True, redraw=False)
    single = window._fit_panel._single_tab
    assert single._current_dataset.run_number == run
    assert np.array_equal(single._current_dataset.time, expected_time)
    assert np.array_equal(single._current_dataset.error, np.zeros_like(expected_time))

    monkeypatch.setattr(asymmetry, "__version__", "0.29.0")
    solved = []
    single.fit_completed.connect(
        lambda result, _curve, _components, source: solved.append((result, source))
    )
    single._run_fit()
    wait_for(lambda: bool(solved), qapp)
    single_result, source = solved[0]
    assert source.run_number == run
    assert source.field_gauss == 200.0
    assert window._project_model.representation(other_run, FFT).fit.result is None
    assert single_result.success
    assert single_result.parameters["nu0"].value == pytest.approx(2.7, abs=0.03)
    np.testing.assert_array_equal(single_result.residual_time, expected_time)
    assert single_result.residual_sigma is None
    assert not single_result.uncertainties
    assert single_result.covariance is None
    summary = fit_result_summary(single_result)
    assert summary["quality"] is None and summary["reduced_chi_squared"] is None
    assert single_result.chi_squared == pytest.approx(
        np.dot(single_result.residuals, single_result.residuals)
    )
    assert "Unit weights" in single._results_card.content_html()
    assert "Residual sum of squares" in single._results_card.content_html()
    assert single._chi2_chip.text().startswith("Residual sum of squares ")
    assert window._status_chi2_label.text() == (
        f"Residual sum of squares = {single_result.chi_squared:.2f}"
    )

    monkeypatch.setattr(asymmetry, "__version__", "0.30.0")
    window._fit_panel.restore_ui_state({"active_tab_index": 1})
    batch = window._fit_panel._global_tab
    window._data_browser.select_runs([run, other_run])
    assert {dataset.run_number for dataset in window._fit_panel.batch_datasets()} == {
        run,
        other_run,
    }
    if shared:
        table = batch._param_table
        (frequency_row,) = (
            row
            for row in range(table.rowCount())
            if table.item(row, 0).data(Qt.ItemDataRole.UserRole) == "nu0"
        )
        table.cellWidget(frequency_row, 2).setCurrentText("Global")
    monkeypatch.setattr("asymmetry.gui.panels.fit.global_tab.os.cpu_count", lambda: 1)
    batches = []
    batch.global_fit_completed.connect(lambda results, _: batches.append(results))
    batch._run_global_fit()
    wait_for(lambda: bool(batches), qapp)
    status = window._status_batch_message_label
    assert not status.isHidden()
    assert status.text() == "Batch fit completed for 2 datasets"
    batch_result = batches[0][run][0]
    assert batch_result.success
    np.testing.assert_array_equal(batch_result.residual_time, expected_time)
    assert batch_result.residual_sigma is None
    assert not batch_result.uncertainties
    assert batch_result.covariance is None
    assert batch_result.chi_squared == pytest.approx(
        np.dot(batch_result.residuals, batch_result.residuals)
    )
    series_id = window._project_model.active_series_id(FFT)
    assert series_id is not None
    assert window._project_model.batch(series_id).is_global() == shared
    window._open_series_in_batch_tab(series_id)
    assert "Unit weights" in batch._results_card._meta.text()

    project = tmp_path / "fits.asymp"
    save_project(window.collect_project_state(), project)
    monkeypatch.setattr(asymmetry, "__version__", "0.31.0")
    window._project_model = ProjectModel.from_project_state(load_project(project))
    slot = window._project_model.representation(run, FFT).fit
    series = window._project_model.batch(series_id)
    assert slot.result["producing_version"] == "0.29.0"
    assert {record["producing_version"] for record in series.results_by_run.values()} == {"0.30.0"}
    for record in (slot.result, *series.results_by_run.values()):
        assert record["producing_field_gauss"] == 200.0
        assert record["input_attribution"]["spectral_weighting"]["policy"] == "unit"
        assert record["quality"] is None and record["reduced_chi_squared"] is None
    report = tmp_path / "fit-report.txt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(report), "Text files"))
    window._on_export_fit_report()
    content = report.read_text()
    assert content.count("Asymmetry version: 0.29.0") == 1
    assert content.count("Asymmetry version: 0.30.0") == 2
    assert content.count("Unit weights on") == 3
    assert content.count("Residual sum of squares =") == 3
    assert "target" not in content
    assert "Status: historical" not in content

    recorded_statistics = {
        int(block.split()[1]): next(
            line for line in block.splitlines() if line.startswith("Residual sum of squares =")
        )
        for block in content.split("\n\n===")
        if "Asymmetry version: 0.30.0" in block
    }
    for replacement in (
        replace(other_spectrum, asymmetry=other_spectrum.asymmetry + 0.125),
        replace(other_spectrum, metadata={**other_spectrum.metadata, "projection": "P_y"}),
        other_spectrum,
    ):
        if replacement is other_spectrum:
            series.results_by_run[other_run].pop("spectrum_source_projection")
        window._store_frequency_spectra_for_run(other_run, [replacement], rep_type=FFT)
        window._on_export_fit_report()
        series_blocks = [
            block
            for block in report.read_text().split("\n\n===")
            if "Asymmetry version: 0.30.0" in block
        ]
        for member in (run, other_run):
            block = next(body for body in series_blocks if body.startswith(f" Run {member} · "))
            assert ("Status: historical" in block) == (shared or member == other_run)
            assert recorded_statistics[member] in block.splitlines()
            assert "Data: not recorded" in block


def test_gui_fft_weights_follow_positive_bins_when_window_changes(computed_fft, qapp):
    window, run, _, _ = computed_fft
    # Keep enough weighted bins after masking every fourth bin in the narrow window.
    window._fourier_panel._padding_spin.setValue(16)
    window._fourier_panel._estimate_average_error_check.setChecked(True)
    window._on_compute_fourier()
    wait_for(lambda: not window._fourier_compute_active, qapp)
    spectrum = window._cached_frequency_spectra(run, FFT)[0]
    selected = (spectrum.time >= 2.2) & (spectrum.time <= 3.15)
    positive = spectrum.error.copy()
    assert (positive[selected] > 0).all()
    single = window._fit_panel._single_tab
    solved = []
    single.fit_completed.connect(lambda result, *_: solved.append(result))
    prior_weights = None
    for index, (errors, bounds, expected_policy) in enumerate(
        [
            (positive, (2.2, 3.15), "diagonal"),
            (np.where(np.arange(positive.size) % 4, positive, 0.0), (2.2, 3.15), "positive_only"),
            (np.where(np.arange(positive.size) % 4, positive, 0.0), (2.4, 2.95), "positive_only"),
        ],
        start=1,
    ):
        spectrum.error = errors
        window._frequency_plot_panel._set_fit_range(*bounds, emit_signal=True, redraw=False)
        single._run_fit()
        wait_for(lambda: len(solved) == index, qapp)
        fit = solved[-1]
        wanted = (spectrum.time >= bounds[0]) & (spectrum.time <= bounds[1]) & (errors > 0)
        np.testing.assert_array_equal(fit.residual_time, spectrum.time[wanted])
        np.testing.assert_array_equal(fit.residual_sigma, positive[wanted])
        expected = np.sum((fit.residuals / positive[wanted]) ** 2)
        assert fit.chi_squared == pytest.approx(expected / spectrum.metadata["fourier_padding"])
        assert fit.input_attribution["spectral_weighting"]["policy"] == expected_policy
        summary = fit_result_summary(fit)
        assert summary["quality"] is None
        reduced = summary["reduced_chi_squared"]
        expected_status = "unavailable" if reduced is None else f"{reduced:.2f}"
        assert single._chi2_chip.text().startswith("Approximate χ²/ν ")
        assert window._status_chi2_label.text() == f"Approximate χ²/ν = {expected_status}"
        assert fit.uncertainties["nu0"] > 0
        used_weights = dict(zip(fit.residual_time, fit.residual_sigma, strict=True))
        if prior_weights is not None:
            assert all(
                weight == prior_weights[frequency] for frequency, weight in used_weights.items()
            )
        prior_weights = used_weights


def test_gui_batch_records_a_successful_fft_when_another_lacks_enough_weighted_bins(
    computed_fft, qapp, monkeypatch
):
    window, run, other_run, _ = computed_fft
    other_spectrum = window._cached_frequency_spectra(other_run, FFT)[0]
    other_spectrum.error[np.argmin(abs(other_spectrum.time - 2.7))] = 0.1
    window._fit_panel.restore_ui_state({"active_tab_index": 1})
    window._data_browser.select_runs([run, other_run])
    monkeypatch.setattr("asymmetry.gui.panels.fit.global_tab.os.cpu_count", lambda: 1)

    batch = window._fit_panel._global_tab
    published = []
    batch.global_fit_completed.connect(lambda results, _: published.append(results))
    batch._run_global_fit()
    wait_for(lambda: bool(published), qapp)

    assert set(published[0]) == {run}
    series = window._project_model.batch(window._project_model.active_series_id(FFT))
    assert list(series.results_by_run) == [run]


@pytest.mark.parametrize("historical_error", [{}, {"error": [0.0, 0.0, 0.0]}])
def test_old_spectrum_without_errors_restores_unit_fit_input(qapp, historical_error):
    window = MainWindow()
    window._restore_frequency_spectra_state(
        {"77": [{"time": [1.0, 2.0, 3.0], "asymmetry": [0.1, 1.4, 0.3], **historical_error}]}
    )
    spectrum = window._cached_frequency_spectra(77, FFT)[0]
    assert spectrum.metadata["plot_domain"] == "frequency"
    np.testing.assert_array_equal(spectrum.error, np.zeros(3))
    observations = dataset_observations(spectrum)
    assert observations.uses_unit_weights
    np.testing.assert_array_equal(observations.sigma, np.ones(3))
