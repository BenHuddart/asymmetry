"""MaxEnt promotes a validated total deadtime table with its source run."""

from __future__ import annotations

import os
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings, QThread
from PySide6.QtWidgets import QApplication

import asymmetry.gui.mainwindow as mw_module
from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.project.schema import save_project
from asymmetry.core.transform import deadtime
from asymmetry.core.transform.deadtime import DeadtimeCalibration, DeadtimeCalibrationFailure
from asymmetry.core.utils.constants import MUON_LIFETIME_US
from asymmetry.gui.mainwindow import MainWindow
from tests.gui.source_replay import sample_decoder
from tests.gui.test_gui_tasks import _wait_until


@pytest.fixture
def win(qapp: QApplication) -> MainWindow:
    settings = QSettings()
    settings.setValue(mw_module._UI_SCALE_SETTINGS_KEY, 1.0)
    w = MainWindow()
    w.show()
    qapp.processEvents()
    return w


def _dataset(run_number: int = 7) -> MuonDataset:
    bin_width = 0.04
    n = 64
    time = np.arange(n, dtype=float) * bin_width
    histograms = [
        Histogram(counts=np.full(n, 100.0), bin_width=bin_width, t0_bin=0),
        Histogram(counts=np.full(n, 100.0), bin_width=bin_width, t0_bin=0),
    ]
    run = Run(
        run_number=run_number,
        histograms=histograms,
        metadata={},
        grouping={
            "groups": {1: [1], 2: [2]},
            "forward_group": 1,
            "backward_group": 2,
            "good_frames": 100.0,
            "first_good_bin": 0,
            "last_good_bin": n - 1,
            "deadtime_correction": False,
        },
    )
    return MuonDataset(time=time, asymmetry=np.zeros(n), error=np.ones(n), run=run)


def test_maxent_apply_deadtime_writes_grouping_keys(win, qapp) -> None:
    """Pin the grouping keys written by the MaxEnt apply-deadtime handler."""
    ds = _dataset(run_number=7)
    win._data_browser.add_dataset(ds)
    win._current_dataset = ds
    win._maxent_deadtime._context = win._grouping_reduction_context(win._current_dataset)
    win._maxent_deadtime._calibration = DeadtimeCalibration(
        (0.012, 0.018), (None, None), "maxent_fit", 7
    )

    win._on_maxent_apply_deadtime()

    grouping = ds.run.grouping
    assert grouping["dead_time_us"] == [0.012, 0.018]
    assert grouping["deadtime_method"] == "maxent_fit"
    assert grouping["deadtime_correction"] is True
    assert ds.metadata["grouping_overrides"]
    saved = win.collect_project_state()["datasets"][0]["grouping_overrides"]
    assert saved["dead_time_us"] == [0.012, 0.018]
    assert saved["deadtime_method"] == "maxent_fit"
    assert saved["deadtime_errors_us"] == [None, None]


def test_maxent_apply_deadtime_shows_before_after_and_reduced_run(win, qapp) -> None:
    """Report the before/after mean and the completed reduction."""
    ds = _dataset(run_number=7)
    ds.run.grouping["dead_time_us"] = [0.0, 0.0]
    win._current_dataset = ds
    win._maxent_deadtime._context = win._grouping_reduction_context(win._current_dataset)
    win._maxent_deadtime._calibration = DeadtimeCalibration(
        (0.012, 0.018), (None, None), "maxent_fit", 7
    )

    captured: dict[str, object] = {}
    win._maxent_panel.set_deadtime_text = (  # type: ignore[method-assign]
        lambda text, can_apply=True: captured.update(text=text, can_apply=can_apply)
    )

    win._on_maxent_apply_deadtime()

    text = str(captured["text"])
    assert "→" in text  # before → after disclosed
    assert "Re-reduced run 7" in text
    assert captured["can_apply"] is False


def test_maxent_apply_deadtime_summarises_across_detectors(win, qapp) -> None:
    """Multi-detector deadtimes are summarised, not read off detector 0 alone."""
    ds = _dataset(run_number=7)
    win._current_dataset = ds
    # Detector 0 fits ~0, detector 1 fits a real value — a det-0 readout would
    # wrongly say "0.00 → 0.00".
    win._maxent_deadtime._context = win._grouping_reduction_context(win._current_dataset)
    win._maxent_deadtime._calibration = DeadtimeCalibration(
        (0.0, 0.018), (None, None), "maxent_fit", 7
    )

    captured: dict[str, object] = {}
    win._maxent_panel.set_deadtime_text = (  # type: ignore[method-assign]
        lambda text, can_apply=True: captured.update(text=text)
    )
    win._on_maxent_apply_deadtime()

    text = str(captured["text"])
    assert "0.00 → 9.00 ns" in text  # mean of [0, 18] ns
    assert "2 detector(s)" in text


def test_maxent_apply_deadtime_requires_matching_acquisition(win, qapp) -> None:
    dataset = _dataset(7)
    win._current_dataset = dataset
    win._maxent_deadtime._context = win._grouping_reduction_context(dataset)
    win._maxent_deadtime._calibration = DeadtimeCalibration(
        (0.012, 0.018), (None, None), "maxent_fit", 7
    )
    dataset.run = _dataset(7).run

    win._on_maxent_apply_deadtime()

    assert "dead_time_us" not in dataset.run.grouping


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("empty", "Deadtime fit failed because no detector histograms are available."),
        (
            "short",
            "Deadtime fit failed for detector 1 because at least 3 bins are required "
            "in the fit window (found 2).",
        ),
        (
            "no-positive",
            "Deadtime fit failed for detector 2 because only 0 of 64 bins in the fit window "
            "have positive counts (at least 3 required).",
        ),
        (
            "invalid-optimiser",
            "Deadtime fit failed for detector 1 because the optimiser did not return "
            "a valid coefficient and uncertainty.",
        ),
        (
            "validation",
            "Deadtime fit failed: Deadtime correction rejected: good frames must be finite and > 0",
        ),
        ("success", "Fitted deadtime: mean 10.00 ns across 2 detector(s)."),
    ],
)
def test_maxent_deadtime_displays_worker_outcome(win, monkeypatch, case, message):
    dataset = _dataset()
    win._current_dataset = dataset
    run = dataset.run
    true = 100 * np.exp(-dataset.time / MUON_LIFETIME_US)
    coefficient_us = 0.01
    for histogram in run.histograms:
        scale = histogram.bin_width * run.grouping["good_frames"]
        histogram.counts[:] = true / (1 + true * coefficient_us / scale)
    if case == "empty":
        run.histograms.clear()
    elif case == "short":
        run.grouping["last_good_bin"] = 1
    elif case == "no-positive":
        run.histograms[1].counts.fill(0)
    elif case == "invalid-optimiser":
        monkeypatch.setattr(deadtime, "_fit_deadtime_tau", lambda *args, **kwargs: None)
    elif case == "validation":
        run.grouping["good_frames"] = 0

    panel = win._maxent_panel
    panel._fit_deadtime_btn.click()
    assert not panel._apply_deadtime_btn.isEnabled()
    _wait_until(lambda: win._tasks.active_count == 0)

    assert panel._deadtime_label.text() == message
    assert panel._apply_deadtime_btn.isEnabled() is (case == "success")
    calibration = win._maxent_deadtime.current_calibration()
    if case == "success":
        assert calibration.tau_us == pytest.approx((coefficient_us, coefficient_us), abs=1e-9)
    else:
        assert calibration is None


@pytest.mark.parametrize("next_run", [7, 8], ids=["new-request", "new-run"])
def test_obsolete_calibration_completions_do_not_change_the_panel(win, monkeypatch, next_run):
    for run_number in (7, 8):
        win._data_browser.add_dataset(_dataset(run_number))
    win._data_browser.select_runs([7])
    callbacks = []

    def defer_fit(_task, **signals):
        callbacks.append(signals)
        return SimpleNamespace(cancel=lambda: None)

    monkeypatch.setattr(win._tasks, "start", defer_fit)
    panel = win._maxent_panel
    panel._fit_deadtime_btn.click()
    obsolete = callbacks[-1]
    diagnostic = DeadtimeCalibrationFailure(1, "the fit window contains no positive counts")
    old_calibration = DeadtimeCalibration((0.01, 0.02), (None, None), "maxent_fit", 7)
    if next_run == 8:
        win._data_browser.select_runs([next_run])
        obsolete["on_finished"](diagnostic)
        obsolete["on_finished"](old_calibration)
        assert panel._deadtime_label.text() == ""
        assert not panel._apply_deadtime_btn.isEnabled()

    panel._fit_deadtime_btn.click()
    current = callbacks[-1]
    obsolete["on_finished"](diagnostic)
    obsolete["on_finished"](old_calibration)
    obsolete["on_error"]("obsolete input error")
    assert panel._deadtime_label.text() == "Fitting deadtime…"
    assert not panel._apply_deadtime_btn.isEnabled()

    calibration = DeadtimeCalibration((0.02, 0.04), (None, None), "maxent_fit", next_run)
    current["on_finished"](calibration)
    obsolete["on_finished"](diagnostic)
    assert win._maxent_deadtime.current_calibration() is calibration
    assert panel._deadtime_label.text() == "Fitted deadtime: mean 30.00 ns across 2 detector(s)."
    assert panel._apply_deadtime_btn.isEnabled()


def test_promotion_reduces_only_the_active_run_and_reopens(win, monkeypatch, tmp_path):
    measured = {}
    active, control = _dataset(1277), _dataset(1278)
    for dataset in (active, control):
        run = dataset.run
        source = tmp_path / f"run_{run.run_number}.bin"
        source.write_bytes(b"synthetic acquisition")
        run.source_file = dataset.metadata["source_file"] = str(source)
        measured[str(source)] = deepcopy(dataset)
        assert win._apply_grouping_settings_to_dataset(dataset, run.grouping)[0]
        win._data_browser.add_dataset(dataset)
    win._data_browser.select_runs([1277])
    assert win._current_dataset is active
    control_recipe = control.effective_recipe
    control_curve = control.asymmetry
    taus = (0.012, 0.018)
    win._maxent_deadtime._context = win._grouping_reduction_context(win._current_dataset)
    win._maxent_deadtime._calibration = DeadtimeCalibration(taus, (None, None), "maxent_fit", 1277)
    reductions = []
    apply = mw_module.prepare_workspace_grouping

    def record(dataset, request, *args, **kwargs):
        assert QThread.currentThread() != win.thread()
        reductions.append(dataset.run_number)
        return apply(dataset, request, *args, **kwargs)

    monkeypatch.setattr(mw_module, "prepare_workspace_grouping", record)
    win._on_maxent_apply_deadtime()

    assert reductions == [1277]
    assert control.effective_recipe is control_recipe
    assert control.asymmetry is control_curve

    def assert_correction(dataset):
        # The raw count per bin is 100 and each bin spans 0.04 µs over 100 frames.
        forward, backward = [100 / (1 - 100 * tau / (0.04 * 100)) for tau in taus]
        np.testing.assert_allclose(
            dataset.asymmetry_fraction, (forward - backward) / (forward + backward), atol=1e-12
        )
        grouping = dataset.histogram_observation.source.grouping
        assert grouping["deadtime_correction"] is True
        assert grouping["deadtime_method"] == "maxent_fit"
        assert grouping["deadtime_reference_run"] == 1277
        assert grouping["dead_time_us"] == list(taus)
        for histogram in dataset.run.histograms:
            np.testing.assert_array_equal(histogram.counts, 100)

    assert_correction(active)
    assert "Re-reduced run 1277" in win._maxent_panel._deadtime_label.text()
    win._data_browser.select_runs([1278])
    assert win._maxent_panel._deadtime_label.text() == ""
    win._data_browser.select_runs([1277])
    project = tmp_path / "maxent.asymp"
    save_project(win.collect_project_state(), project)
    reopened = MainWindow()
    monkeypatch.setattr(
        reopened, "_load_file", sample_decoder(lambda path: deepcopy(measured[path]))
    )
    assert reopened._open_project_file(str(project))
    restored = reopened._data_browser.get_dataset(1277)
    assert_correction(restored)
    assert restored.effective_recipe.identity == active.effective_recipe.identity
    np.testing.assert_array_equal(reopened._data_browser.get_dataset(1278).asymmetry, control_curve)


def test_invalid_fitted_deadtime_keeps_the_live_reduction(win):
    dataset = _dataset()
    assert win._apply_grouping_settings_to_dataset(dataset, dataset.run.grouping)[0]
    win._current_dataset = dataset
    grouping = dataset.run.grouping
    curve = dataset.asymmetry
    win._maxent_deadtime._context = win._grouping_reduction_context(win._current_dataset)
    win._maxent_deadtime._calibration = DeadtimeCalibration(
        (0.05, 0.018), (None, None), "maxent_fit", 7
    )

    win._on_maxent_apply_deadtime()

    assert dataset.run.grouping is grouping
    assert dataset.asymmetry is curve
    assert "grouping_overrides" not in dataset.metadata


def test_maxent_clears_deadtime_on_source_switch_and_project_reset(win, monkeypatch):
    first = _dataset(7)
    second = _dataset(8)
    for dataset in (first, second):
        win._data_browser.add_dataset(dataset)
    win._data_browser.select_runs([7])
    callbacks = []
    cancelled = []
    monkeypatch.setattr(
        win._tasks,
        "start",
        lambda _task, **signals: (
            callbacks.append(signals),
            SimpleNamespace(cancel=lambda: cancelled.append(True)),
        )[1],
    )
    calibration = DeadtimeCalibration((0.01, 0.02), (None, None), "maxent_fit", 7)

    win._maxent_panel._fit_deadtime_btn.click()
    callbacks[-1]["on_finished"](calibration)
    assert win._maxent_panel._apply_deadtime_btn.isEnabled()
    win._data_browser.select_runs([8])
    assert not win._maxent_panel._apply_deadtime_btn.isEnabled()
    win._data_browser.select_runs([7])
    win._maxent_panel._fit_deadtime_btn.click()
    pending = callbacks[-1]
    win._clear_all_state()
    assert cancelled
    replacement = _dataset(7)
    win._data_browser.add_dataset(replacement)
    win._data_browser.select_runs([7])
    pending["on_finished"](calibration)
    assert not win._maxent_panel._apply_deadtime_btn.isEnabled()

    win._on_maxent_apply_deadtime()
    assert "grouping_overrides" not in replacement.metadata


def test_maxent_promotion_leaves_queued_grouping_edits_intact(win, monkeypatch):
    from PySide6.QtCore import QTimer

    dataset = _dataset()
    win._current_dataset = dataset
    win._maxent_deadtime._context = win._grouping_reduction_context(win._current_dataset)
    win._maxent_deadtime._calibration = DeadtimeCalibration(
        (0.01, 0.02), (None, None), "maxent_fit", 7
    )
    run = mw_module.ScientificInputDialog.run

    def run_with_edit(dialog, task, **kwargs):
        QTimer.singleShot(0, lambda: dataset.run.grouping.update(first_good_bin=1))
        return run(dialog, task, **kwargs)

    monkeypatch.setattr(mw_module.ScientificInputDialog, "run", run_with_edit)
    win._on_maxent_apply_deadtime()
    assert dataset.run.grouping["first_good_bin"] == 1
    assert "grouping_overrides" not in dataset.metadata


def test_maxent_promotion_uses_live_reference_context_after_open(win):
    dataset = _dataset()
    reference = _dataset(8)
    for histogram in reference.run.histograms:
        histogram.counts[:] = 20
    win._data_browser.add_dataset(reference)
    win._data_browser.add_dataset(dataset)
    win._data_browser.select_runs([dataset.run_number])
    dataset.run.grouping.update(
        background_mode="reference_run",
        background_correction=True,
        background_run={"run_number": 8},
    )
    win._maxent_deadtime._context = win._grouping_reduction_context(win._current_dataset)
    win._maxent_deadtime._calibration = DeadtimeCalibration(
        (0.01, 0.02), (None, None), "maxent_fit", 7
    )
    win._project_source_application = object()

    win._on_maxent_apply_deadtime()

    assert dataset.metadata["grouping_overrides"] is True
