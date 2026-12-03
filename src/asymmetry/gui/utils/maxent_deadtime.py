"""Fit MaxEnt deadtime on the shared worker and bind it to an acquisition."""

from concurrent.futures import CancelledError
from functools import partial

from asymmetry.core.project.profiles import grouping_request_payload
from asymmetry.core.transform.deadtime import (
    DeadtimeCalibration,
    DeadtimeCalibrationFailure,
    diagnose_deadtime_calibration,
)
from asymmetry.core.transform.t0 import effective_detector_t0_bins
from asymmetry.gui.tasks import TaskWorker


class MaxEntDeadtimeFit:
    def __init__(self, tasks, panel, active_dataset, reduction_context, report):
        self._tasks = tasks
        self._panel = panel
        self._active_dataset = active_dataset
        self._reduction_context = reduction_context
        self._report = report
        self._context: tuple | None = None
        self._generation = 0
        self._worker: TaskWorker | None = None
        self._calibration: DeadtimeCalibration | None = None

    def cancel(self):
        if self._worker is not None:
            self._worker.cancel()
            self._worker = None
        if self._context is not None:
            self._generation += 1
            self._context = self._calibration = None
        self._panel.set_deadtime_text("")

    def _is_current(self):
        dataset = self._active_dataset()
        return (
            self._context is not None
            and dataset is not None
            and dataset.run is not None
            and self._context == self._reduction_context(dataset)
        )

    def discard_stale(self):
        if self._context is not None and not self._is_current():
            self.cancel()

    def current_calibration(self) -> DeadtimeCalibration | None:
        self.discard_stale()
        return self._calibration

    def fit(self):
        dataset = self._active_dataset()
        if dataset is None or dataset.run is None:
            self._report("Select a grouped run before fitting deadtime.")
            return
        self.cancel()
        self._context = self._reduction_context(dataset)
        run_number = dataset.run_number
        histograms = list(dataset.run.histograms)
        grouping = grouping_request_payload(dataset.run.grouping)
        self._panel.set_deadtime_text("Fitting deadtime…")
        self._worker = self._tasks.start(
            lambda worker: diagnose_deadtime_calibration(
                histograms,
                num_good_frames=grouping.get("good_frames"),
                t_good_offset=int(grouping.get("t_good_offset", 0)),
                last_good_bin=grouping.get("last_good_bin"),
                detector_t0_bins=effective_detector_t0_bins(histograms, grouping),
                source_run=run_number,
                method="maxent_fit",
                cancel_callback=worker.is_cancelled,
            ),
            on_finished=partial(self._finished, generation=self._generation, source_run=run_number),
            on_error=partial(self._error, generation=self._generation),
            cancel_exceptions=(CancelledError,),
        )

    def _completion_is_current(self, generation):
        if generation != self._generation or self._context is None:
            return False
        self._worker = None
        if not self._is_current():
            self.cancel()
            return False
        return True

    def _finished(
        self, result: DeadtimeCalibration | DeadtimeCalibrationFailure, *, generation, source_run
    ):
        if not self._completion_is_current(generation):
            return
        if isinstance(result, DeadtimeCalibrationFailure):
            detector = result.detector_index
            location = "" if detector is None else f" for detector {detector + 1}"
            self._panel.set_deadtime_text(f"Deadtime fit failed{location} because {result.reason}.")
            return
        if result.source_run != source_run:
            raise ValueError("MaxEnt deadtime calibration must belong to the requested acquisition")
        self._calibration = result
        count = len(result.tau_us)
        mean_ns = 1000.0 * sum(result.tau_us) / count
        self._panel.set_deadtime_text(
            f"Fitted deadtime: mean {mean_ns:.2f} ns across {count} detector(s).",
            can_apply=True,
        )
        self._report(f"Fitted deadtime for run {source_run} (mean {mean_ns:.2f} ns).", success=True)

    def _error(self, message, *, generation):
        if self._completion_is_current(generation):
            self._panel.set_deadtime_text(f"Deadtime fit failed: {message}")
