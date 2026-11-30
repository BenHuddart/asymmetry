"""Resolved acquisition identity belongs to warm toolbar/wizard provenance."""

from dataclasses import replace

import numpy as np
import pytest

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.transform.corrections import BackgroundReference
from asymmetry.core.transform.preparation import histogram_observation, prepare_histogram_asymmetry
from asymmetry.core.transform.reference_scale import ReferenceExposure, ReferenceScaleRequest
from asymmetry.gui.mainwindow import MainWindow
from tests.core.test_reference_timing import timing_runs

pytestmark = pytest.mark.gui


def test_equal_reference_counts_from_another_acquisition_refresh_provenance(qapp, monkeypatch):
    mainwindow = MainWindow()
    sample, source = timing_runs()
    sample.grouping["background_run"] = {"run_number": 2, "period_number": 1}
    scale = ReferenceScaleRequest("manual", 1).resolve(ReferenceExposure(), ReferenceExposure())
    reference = BackgroundReference(
        source.histograms, scale, run_number=2, source_file="reference-a.nxs"
    )
    base = prepare_histogram_asymmetry(sample, merge=1, facility=None, reference=reference)
    dataset = MuonDataset(
        base.time,
        base.asymmetry,
        base.error,
        run=sample,
        histogram_observation=histogram_observation(sample, reference=reference),
    )
    selected = [reference]
    monkeypatch.setattr(mainwindow, "_resolve_background_reference", lambda grouping: selected[0])
    first = mainwindow._counts_first_rebunched_dataset(dataset, 2)
    selected[0] = replace(reference, source_file="reference-b.nxs")
    second = mainwindow._counts_first_rebunched_dataset(dataset, 2)
    np.testing.assert_array_equal(first.asymmetry, second.asymmetry)
    np.testing.assert_array_equal(first.error, second.error)
    outcome = second.metadata["correction_outcomes"]["red"]["background"]["effective"]
    assert outcome["reference"]["source_file"] == "reference-b.nxs"
    assert first.histogram_observation.identity != second.histogram_observation.identity


@pytest.mark.parametrize("nullable", [False, True, "ignored"])
def test_large_observation_snapshot_runs_on_existing_worker(qapp, monkeypatch, nullable):
    from PySide6.QtCore import QThread

    import asymmetry.core.transform.preparation as preparation
    from asymmetry.gui.utils.reduction_cache import capture_histogram_observation
    from tests.core.test_binning_entry_points import _run

    source = _run(np.full(8192, 100.0), np.full(8192, 80.0))
    if nullable == "ignored":
        from asymmetry.core.io.periods import combine_mapped_periods
        from tests.io.test_period_mapping import _four_periods

        periods = _four_periods()
        periods[3].run.histograms = source.histograms
        source = combine_mapped_periods(periods, {1: "red", 4: "ignore"}).run
    elif nullable:
        source.grouping["period_histograms"] = None
    original = preparation.histogram_observation
    worker_threads = []

    def record(*args, **kwargs):
        worker_threads.append(QThread.currentThread() != qapp.thread())
        assert kwargs["cancel_check"] is not None
        return original(*args, **kwargs)

    monkeypatch.setattr(preparation, "histogram_observation", record)
    result = capture_histogram_observation(source, facility=None, reference=None, parent=None)
    assert worker_threads == [True]
    assert not np.shares_memory(result.source.histograms[0].counts, source.histograms[0].counts)
    assert not result.source.histograms[0].counts.flags.writeable


def test_quick_worker_snapshot_does_not_show_progress(qapp, monkeypatch):
    from asymmetry.gui.utils import reduction_cache
    from asymmetry.gui.utils.scientific_input import ScientificInputDialog
    from tests.core.test_binning_entry_points import _run

    shown = []

    class ObservedDialog(ScientificInputDialog):
        def showEvent(self, event) -> None:  # noqa: N802 — Qt override
            shown.append(self.labelText())
            super().showEvent(event)

    monkeypatch.setattr(reduction_cache, "ScientificInputDialog", ObservedDialog)
    source = _run(np.full(8192, 100.0), np.full(8192, 80.0))
    result = reduction_cache.capture_histogram_observation(
        source, facility=None, reference=None, parent=None
    )

    assert result.identity == histogram_observation(source).identity
    assert shown == []


def test_snapshot_completion_wins_over_progress_timeout_in_same_event(qapp, monkeypatch):
    from types import SimpleNamespace

    from PySide6.QtCore import QTimer

    from asymmetry.gui.utils import scientific_input

    shown = []

    class ObservedDialog(scientific_input.ScientificInputDialog):
        def showEvent(self, event) -> None:  # noqa: N802 — Qt override
            shown.append(self.labelText())
            QTimer.singleShot(0, self._loop.quit)
            super().showEvent(event)

    dialog = ObservedDialog(None, "Recording histogram observation…", "Histogram observation")
    snapshot = object()

    class DeadlineTimer(QTimer):
        def start(self, _interval):
            QTimer.singleShot(0, self.complete_and_expire)

        def complete_and_expire(self):
            dialog._on_finished(snapshot)
            self.timeout.emit()

    worker = SimpleNamespace(is_cancelled=lambda: False)
    monkeypatch.setattr(dialog._tasks, "start", lambda *args, **kwargs: worker)
    monkeypatch.setattr(scientific_input, "QTimer", DeadlineTimer)

    assert dialog.run(None, show_after_ms=400) is snapshot
    assert shown == []


def test_large_observation_snapshot_cancels_without_publishing_context(qapp, monkeypatch):
    from threading import Event
    from time import monotonic

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QPushButton, QWidget

    import asymmetry.core.transform.preparation as preparation
    from asymmetry.gui.utils import reduction_cache
    from asymmetry.gui.utils.scientific_input import ScientificInputDialog
    from tests.core.test_binning_entry_points import _run

    source = _run(np.full(8192, 100.0), np.full(8192, 80.0))
    initially_modal = []
    shown = []

    def wait_for_cancel(*args, cancel_check, **kwargs):
        checkpoint = Event()
        deadline = monotonic() + 5
        while monotonic() < deadline:
            cancel_check()
            checkpoint.wait(0.005)
        raise AssertionError("Snapshot progress could not be cancelled")

    class CancellableDialog(ScientificInputDialog):
        def showEvent(self, event) -> None:  # noqa: N802 — Qt override
            if not shown:
                QTimer.singleShot(0, self.findChild(QPushButton).click)
            shown.append(self.labelText())
            super().showEvent(event)

    parent = QWidget()
    parent.show()
    monkeypatch.setattr(preparation, "histogram_observation", wait_for_cancel)
    monkeypatch.setattr(reduction_cache, "ScientificInputDialog", CancellableDialog)
    QTimer.singleShot(0, lambda: initially_modal.append(QApplication.activeModalWidget()))
    with pytest.raises(ValueError, match="snapshot cancelled"):
        reduction_cache.capture_histogram_observation(
            source, facility=None, reference=None, parent=parent
        )
    assert initially_modal == [None]
    assert shown[0] == "Recording histogram observation…"


def test_warm_toolbar_refreshes_current_metadata_and_copies_reduction_provenance(qapp):
    from asymmetry.core.transform.preparation import wizard_observation_identity
    from tests.core.test_binning_entry_points import _run
    from tests.core.test_wizard_preparation import observed

    window = MainWindow()
    dataset = observed(_run([90, 1] * 16, [10, 9] * 16))
    first = window._counts_first_rebunched_dataset(dataset, 2)
    dataset.metadata.update(field=100.0, title="CaF2", field_direction="LF")
    second = window._counts_first_rebunched_dataset(dataset, 2)
    assert second.metadata["field"] == 100.0
    assert second.metadata["title"] == "CaF2"
    assert second.metadata["field_direction"] == "LF"
    assert wizard_observation_identity(first) != wizard_observation_identity(second)
    second.metadata["field"] = 999.0
    second.metadata["correction_outcomes"]["red"]["background"]["status"] = "edited"
    third = window._counts_first_rebunched_dataset(dataset, 2)
    assert third.metadata["field"] == 100.0
    assert third.metadata["correction_outcomes"]["red"]["background"]["status"] != "edited"
    window.close()


@pytest.mark.parametrize("cancelled", [False, True])
def test_mapping_constructs_snapshot_on_worker_and_registers_only_completed_result(
    qapp, monkeypatch, cancelled
):
    import threading

    from PySide6.QtCore import QThread, QTimer
    from PySide6.QtWidgets import QApplication, QPushButton

    import asymmetry.core.io.periods as period_io
    from tests.io.test_period_mapping import _four_periods

    window = MainWindow()
    window.show()
    periods = _four_periods()
    for dataset in periods:
        window._data_browser.add_dataset(dataset)
    original = period_io.combine_mapped_periods
    worker_threads, applied = [], []

    def construct(*args, cancel_check, **kwargs):
        worker_threads.append(QThread.currentThread() != qapp.thread())
        if cancelled:
            while True:
                cancel_check()
                threading.Event().wait(0.005)
        return original(*args, cancel_check=cancel_check, **kwargs)

    def apply(dataset, grouping):
        assert QThread.currentThread() == qapp.thread()
        applied.append(dataset)

    def cancel():
        dialog = QApplication.activeModalWidget()
        assert dialog is not None
        dialog.findChild(QPushButton).click()

    monkeypatch.setattr(period_io, "combine_mapped_periods", construct)
    monkeypatch.setattr(window, "_apply_grouping_settings_to_dataset", apply)
    if cancelled:
        QTimer.singleShot(20, cancel)
    window._create_period_mapped_dataset(
        {
            "period_run_numbers": [ds.run_number for ds in periods],
            "source_run_number": 900,
            "mapping": {1: "red", 4: "ignore"},
        },
        {},
    )
    assert worker_threads == [True]
    mapped = window._data_browser.get_dataset(900)
    if cancelled:
        assert mapped is None
        assert applied == []
    else:
        assert applied == [mapped]
        assert len(mapped.histogram_observation.source.grouping["period_inputs"]) == 4


@pytest.mark.parametrize("mode", ["manual", "auto_detect"])
def test_project_vector_reduction_resolves_reference_timing_per_detector_pair(mode):
    from dataclasses import replace

    from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
    from asymmetry.core.instruments.source import SourceAssessment
    from asymmetry.core.transform.corrections import BackgroundReference
    from asymmetry.core.transform.preparation import (
        histogram_observation,
        prepare_histogram_asymmetry,
    )
    from asymmetry.core.transform.reference_scale import ReferenceExposure, ReferenceScaleRequest
    from asymmetry.core.transform.reference_timing import ReferenceTiming, resolve_reference_timing
    from asymmetry.core.transform.rotating_frame import (
        FrameSnapshot,
        RotatingFrame,
        rotate_transverse,
    )
    from asymmetry.gui.utils.vector_projections import rotated_vector_datasets, vector_axis_datasets

    bins = np.arange(80.0)
    reference_histograms = []
    for index in range(6):
        counts = 10 + bins * (index + 1) / 100
        counts[10 + 2 * index] = 500
        reference_histograms.append(
            Histogram(counts, bin_width=0.1, t0_bin=0 if index < 2 else 4 + index)
        )
    exposure = ReferenceExposure()
    reference = BackgroundReference(
        reference_histograms,
        ReferenceScaleRequest.from_payload(
            {"scale_request": {"mode": "manual", "coefficient": 0.1}}
        ).resolve(exposure, exposure),
        source_file="reference.nxs",
        run_number=12,
        timing=ReferenceTiming(
            mode=mode,
            offset_bins=2 if mode == "manual" else 0,
            file_sources=("missing", "missing", "file", "file", "file", "file"),
            source=SourceAssessment(False, "known", "metadata"),
        ),
    )
    pairs = {"P_z": (1, 2), "P_y": (3, 4), "P_x": (5, 6)}
    run = Run(
        run_number=42,
        source_file="sample.nxs",
        histograms=[
            Histogram(500 + 30 * index + bins * (index + 1), bin_width=0.1, t0_bin=6)
            for index in range(6)
        ],
        grouping={
            "groups": {index: [index] for index in range(1, 7)},
            "group_names": {
                1: "Pz Forward",
                2: "Pz Backward",
                3: "Py Top",
                4: "Py Bottom",
                5: "Px Left",
                6: "Px Right",
            },
            "forward_group": 1,
            "backward_group": 2,
            "t0_bin": 6,
            "first_good_bin": 10,
            "last_good_bin": 45,
            "alpha": 1.0,
            "background_mode": "reference_run",
            "background_correction": True,
        },
    )
    original_pair_reference = resolve_reference_timing(reference, ([0], [1]))
    dataset = MuonDataset(
        np.empty(0),
        np.empty(0),
        np.empty(0),
        run=run,
        histogram_observation=histogram_observation(run, reference=original_pair_reference),
    )

    def prepare_project(operation, *, label):
        return operation(cancel_check=lambda: None)

    def unexpected_reference_read(grouping):
        pytest.fail("A saved vector reduction should use its checked reference counts")

    def assert_curves(actual, expected):
        np.testing.assert_allclose(actual.time, expected.time, rtol=0, atol=1e-13)
        np.testing.assert_allclose(actual.asymmetry, expected.asymmetry, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual.error, expected.error, rtol=0, atol=1e-12)

    actual = vector_axis_datasets(
        [dataset],
        list(pairs),
        {label: [0] for label in pairs},
        unexpected_reference_read,
        None,
        prepare_project=prepare_project,
    )
    independently_reduced = {}
    for label, (forward, backward) in pairs.items():
        nearby_reference = resolve_reference_timing(reference, ([forward - 1], [backward - 1]))
        selected = replace(
            run,
            grouping=dict(
                run.grouping, forward_group=forward, backward_group=backward, vector_axis=label
            ),
        )
        expected = prepare_histogram_asymmetry(
            selected, merge=1, facility=None, reference=nearby_reference
        )
        (curve,) = actual[label]
        assert_curves(curve, expected)
        independently_reduced[label] = replace(
            curve, time=expected.time, asymmetry=expected.asymmetry, error=expected.error
        )

    frame = RotatingFrame.typed_frequency(0.1, 1)
    snapshot = FrameSnapshot(frame, (1.0,), "test")
    rotated = rotated_vector_datasets(
        dataset,
        snapshot,
        unexpected_reference_read,
        None,
        prepare_project=prepare_project,
    )
    expected_rotated = rotate_transverse(
        independently_reduced["P_x"], independently_reduced["P_y"], frame, weights=(1.0,)
    )
    for expected in expected_rotated:
        assert_curves(rotated[expected.metadata["projection"]], expected)
