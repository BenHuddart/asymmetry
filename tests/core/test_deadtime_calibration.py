"""Signed calibration against the published ISIS line and a recorded binary check."""

from concurrent.futures import CancelledError

import numpy as np
import pytest

from asymmetry.core.data.dataset import Histogram
from asymmetry.core.transform import deadtime
from asymmetry.core.transform.deadtime import (
    DeadtimeCorrectionError,
    apply_deadtime_correction,
    calibrate_deadtime_from_histograms,
    fit_deadtime_calibration,
)
from asymmetry.core.utils.constants import MUON_LIFETIME_US


@pytest.mark.parametrize(
    ("counts", "last_good_bin", "detector_index", "reason"),
    [
        (None, None, None, "no detector histograms are available"),
        (np.ones(10), 1, 0, "at least 3 bins are required in the fit window (found 2)"),
        (
            np.zeros(400),
            None,
            0,
            "only 0 of 400 bins in the fit window have positive counts (at least 3 required)",
        ),
        (
            np.array([9000, 8000, 7, 0, 0, 0, 4]),
            6,
            1,
            "only 2 of 5 bins in the fit window have positive counts (at least 3 required)",
        ),
    ],
)
def test_calibration_reports_insufficient_fit_data(counts, last_good_bin, detector_index, reason):
    histograms = [] if counts is None else [Histogram(counts, bin_width=0.02)]
    if detector_index == 1:
        true = 1e4 * np.exp(-np.arange(7) * 0.02 / MUON_LIFETIME_US)
        histograms.insert(0, Histogram(true, bin_width=0.02))
    options = {
        "num_good_frames": 1e6,
        "last_good_bin": last_good_bin,
        "detector_t0_bins": [0, 2] if detector_index == 1 else None,
    }

    result = deadtime.diagnose_deadtime_calibration(histograms, **options)
    assert result == deadtime.DeadtimeCalibrationFailure(detector_index, reason)
    assert fit_deadtime_calibration(histograms, **options) is None
    assert calibrate_deadtime_from_histograms(histograms, **options) is None


@pytest.mark.parametrize(
    ("valid", "coefficient", "error"),
    [(False, 0.02, 0.001), (True, np.nan, 0.001), (True, 0.02, np.inf)],
)
def test_calibration_reports_invalid_optimizer_output(monkeypatch, valid, coefficient, error):
    class Optimizer:
        LEAST_SQUARES = 1

        def __init__(self, objective, *, amplitude, tau_us):
            self.limits = {}
            self.valid = valid
            self.values = {"tau_us": coefficient}
            self.errors = {"tau_us": error}

        def migrad(self):
            pass

        def hesse(self):
            pass

    monkeypatch.setattr(deadtime, "Minuit", Optimizer)
    histograms = [Histogram(np.arange(10, 0, -1), bin_width=0.02)]

    result = deadtime.diagnose_deadtime_calibration(histograms, num_good_frames=1e6)
    assert result == deadtime.DeadtimeCalibrationFailure(
        0, "the optimiser did not return a valid coefficient and uncertainty"
    )
    assert fit_deadtime_calibration(histograms, num_good_frames=1e6) is None


def test_calibration_diagnostics_preserve_success_validation_and_cancellation():
    width, frames, coefficient = 0.02, 1e6, -0.02
    true = 1e4 * np.exp(-np.arange(200) * width / MUON_LIFETIME_US)
    counts = true / (1 + true * coefficient / (width * frames))
    histograms = [Histogram(counts, bin_width=width)]
    options = {"num_good_frames": frames, "source_run": 7, "method": "maxent_fit"}

    result = deadtime.diagnose_deadtime_calibration(histograms, **options)
    assert result == fit_deadtime_calibration(histograms, **options)
    assert result.tau_us == pytest.approx((coefficient,), abs=1e-9)
    assert result.errors_us[0] > 0
    assert result.source_run == 7
    assert result.method == "maxent_fit"
    with pytest.raises(CancelledError):
        deadtime.diagnose_deadtime_calibration(histograms, **options, cancel_callback=lambda: True)
    with pytest.raises(DeadtimeCorrectionError, match="good frames"):
        deadtime.diagnose_deadtime_calibration(histograms, num_good_frames=0)
    with pytest.raises(ValueError, match="one t0 per detector"):
        deadtime.diagnose_deadtime_calibration(histograms, **options, detector_t0_bins=[])


@pytest.mark.parametrize("rates", [(1.0, 1.0), (1.0, 0.25)])
def test_cal_and_estimate_recover_independent_detector_targets(rates):
    # The inverse and the local curvature supply independent value/error anchors.
    width, frames, offset, length = 0.05, 1e5, 4, 120
    coefficients = (-0.02, 0.06)
    histograms, truths, variances = [], [], []
    for index, (rate, coefficient) in enumerate(zip(rates, coefficients, strict=True)):
        time = np.arange(length) * width
        decay = np.exp(-time / MUON_LIFETIME_US)
        amplitude = 1e5 * rate
        true = amplitude * decay
        denominator = 1 + true * coefficient / (width * frames)
        measured = true / denominator
        start = index + offset
        histograms.append(
            Histogram(
                np.concatenate([np.full(start, 9e6), measured, np.full(10, 9e6)]),
                bin_width=width,
                t0_bin=index,
            )
        )
        truths.append(true)
        # At zero residual, H(chi²)/2 = Jᵀ W J for amplitude and d in µs.
        jacobian = np.column_stack(
            [decay / denominator**2, -(true**2) / (width * frames * denominator**2)]
        )
        covariance = np.linalg.inv(jacobian.T @ (jacobian / measured[:, None]))
        variances.append(covariance[1, 1])

    results = {
        method: fit_deadtime_calibration(
            histograms,
            num_good_frames=frames,
            t_good_offset=offset,
            max_bins=length,
            method=method,
            source_run=7,
        )
        for method in ("calibrate", "estimate")
    }
    cal, estimate = results["calibrate"], results["estimate"]
    assert cal.tau_us == pytest.approx(coefficients, abs=1e-9)
    assert cal.errors_us == pytest.approx(np.sqrt(variances), rel=5e-4)
    assert estimate.tau_us == pytest.approx([0.02, 0.02], abs=1e-9)
    assert estimate.errors_us == pytest.approx([np.sqrt(sum(variances)) / 2] * 2, rel=5e-4)
    assert estimate.source_run == cal.source_run == 7
    for index, (histogram, coefficient, true) in enumerate(
        zip(histograms, cal.tau_us, truths, strict=True)
    ):
        selected = histogram.counts[index + offset : index + offset + length]
        corrected = apply_deadtime_correction(selected, coefficient, width, num_good_frames=frames)
        np.testing.assert_allclose(corrected, true, rtol=1e-8)


@pytest.mark.parametrize("coefficient", [-0.02, 0.0, 0.02])
def test_cal_matches_mantid_6_16_1_signed_reference(coefficient):
    # Mantid 6.16.1 CalMuonDeadTime binary: issue #389 records this input and
    # recovery within 2e-12 µs. No third-party implementation source is used.
    width, frames = 0.016, 1e6
    time = 0.504 + np.arange(282) * width
    true = 1e4 * np.exp(-time / MUON_LIFETIME_US)
    observed = true / (1 + true * coefficient / (width * frames))
    result = calibrate_deadtime_from_histograms(
        [Histogram(observed, bin_width=width)], num_good_frames=frames, max_bins=282
    )
    assert result is not None
    assert result[0] == pytest.approx(coefficient, abs=1e-9)


def test_cal_matches_published_regression():
    # RUMDA (RAL-94-080), §4: M exp(t/τμ) = intercept + slope M;
    # d = -slope Δt F / intercept, with d and Δt both in µs.
    width, frames, coefficient = 0.02, 1000, 0.04
    time = (np.arange(180) + 0.5) * width
    true = 180 * np.exp(-time / MUON_LIFETIME_US)
    measured = true / (1 + true * coefficient / (width * frames))
    slope, intercept = np.polyfit(measured, measured * np.exp(time / MUON_LIFETIME_US), 1)
    independent = -slope * width * frames / intercept
    calibrated = calibrate_deadtime_from_histograms(
        [Histogram(measured, bin_width=width)], num_good_frames=frames
    )
    assert calibrated[0] == pytest.approx(independent, rel=1e-6)


@pytest.mark.parametrize("base", [0.0, 0.01])
def test_fit_promote_reduce_recovers_true_counts(base):
    from asymmetry.core.data.dataset import MuonDataset, Run
    from asymmetry.core.fitting.count_domain import fit_fb_alpha
    from asymmetry.core.fitting.parameters import Parameter, ParameterSet
    from asymmetry.core.transform import corrected_grouped_counts
    from asymmetry.core.transform.deadtime import promote_deadtime_to_grouping

    width, frames, true_coefficient = 0.01, 1e6, 0.02
    time = np.arange(1000) * width
    true = np.array(
        [1e5 * rate * np.exp(-time / MUON_LIFETIME_US) for rate in (1.0, 0.6, 0.8, 0.5)]
    )
    measured = true / (1 + true * true_coefficient / (width * frames))
    run = Run(
        run_number=72,
        histograms=[Histogram(values, bin_width=width) for values in measured],
        grouping={
            "groups": {1: [1, 2], 2: [3, 4]},
            "first_good_bin": 0,
            "last_good_bin": 999,
            "good_frames": frames,
            "deadtime_correction": bool(base),
            "deadtime_mode": "manual",
            "deadtime_method": "manual",
            "dead_time_us": [base] * 4,
        },
    )
    dataset = MuonDataset(
        time, np.zeros_like(time), np.ones_like(time), metadata={"run_number": 72}, run=run
    )
    params = ParameterSet(
        [
            Parameter("N0", 1.6e5, min=0),
            Parameter("alpha", 1.6 / 1.3),
            Parameter("background", 0, fixed=True),
            Parameter("background_b", 0, fixed=True),
            Parameter("DT0", 0.015),
        ]
    )
    result = fit_fb_alpha(dataset, 1, 2, lambda t: np.zeros_like(t), params, cost="gaussian")
    assert result.success
    fitted = result.group_results[1]
    assert fitted.parameters["DT0"].value == pytest.approx(true_coefficient - base, abs=1e-7)
    calibration = fitted.deadtime_calibration
    assert calibration == result.group_results[2].deadtime_calibration
    assert calibration.tau_us == pytest.approx([true_coefficient] * 4, abs=1e-7)
    assert calibration.source_run == 72 and calibration.method == "count_fit"
    # The captured base is immutable even if the live table changes before promotion.
    run.grouping["dead_time_us"] = [0.3] * 4
    promote_deadtime_to_grouping(run.grouping, calibration)
    reduced = corrected_grouped_counts(
        histograms=run.histograms,
        grouping=run.grouping,
        forward_idx=[0, 1],
        backward_idx=[2, 3],
        use_deadtime=True,
        deadtime_mode="manual",
        use_background=False,
    )
    np.testing.assert_allclose(reduced.forward.counts, np.sum(true[:2], axis=0), rtol=1e-6)
    np.testing.assert_allclose(reduced.backward.counts, np.sum(true[2:], axis=0), rtol=1e-6)


@pytest.mark.parametrize("frames", [None, 0.0, -1.0, np.nan])
def test_calibration_rejects_missing_or_invalid_exposure(frames):
    with pytest.raises(DeadtimeCorrectionError, match="good frames"):
        calibrate_deadtime_from_histograms(
            [Histogram(np.ones(10), bin_width=0.01)], num_good_frames=frames
        )


def test_calibration_record_errors_and_cooperative_cancel():
    from dataclasses import FrozenInstanceError

    width, frames = 0.02, 1e6
    time = np.arange(200) * width
    true = 1e4 * np.exp(-time / MUON_LIFETIME_US)
    histograms = [Histogram(true / (1 + true * 0.02 / (width * frames)), bin_width=width)]
    result = fit_deadtime_calibration(histograms, num_good_frames=frames, source_run=7)
    assert result.errors_us[0] > 0
    with pytest.raises(FrozenInstanceError):
        result.method = "estimate"
    with pytest.raises(CancelledError):
        fit_deadtime_calibration(histograms, num_good_frames=frames, cancel_callback=lambda: True)


def test_applied_base_outcome_survives_worker_serialization():
    import pickle

    from asymmetry.core.transform.corrections import CorrectionOutcome, CorrectionStatus

    original = CorrectionOutcome(
        "deadtime",
        "manual",
        CorrectionStatus.APPLIED,
        effective={"tau_us": [0.01, -0.02], "good_frames": 1e6, "source": "calibrate"},
        uncertainty="coefficient covariance unavailable",
    )
    restored = pickle.loads(pickle.dumps(original))
    assert restored == original
    with pytest.raises(TypeError):
        restored.effective["tau_us"] = [0.0, 0.0]


def test_scoped_residual_fit_keeps_success_when_unused_file_coefficients_prevent_promotion():
    from tests.core.test_deadtime_forward_model import _fit_deadtime, _rational_dataset

    dataset, n0 = _rational_dataset((0.5, 0.5), (0.5, 0.5))
    dataset.run.grouping.update(
        deadtime_correction=True, deadtime_mode="file", deadtime_file_us=[0.0, 0.0, None, None]
    )
    with pytest.warns(UserWarning, match="Deadtime promotion unavailable"):
        result = _fit_deadtime(dataset, n0)
    assert result.success
    assert result.parameters["DT0"].value == pytest.approx(0.02, rel=1e-4)
    assert result.deadtime_calibration is None
    assert result.warnings == [
        "Deadtime promotion unavailable: coefficients are unknown for detector(s) 3, 4. Fit results remain usable."
    ]
    assert dataset.run.grouping["deadtime_file_us"] == [0.0, 0.0, None, None]


def test_skipped_file_correction_keeps_residual_fit_but_withholds_promotion():
    from tests.core.test_deadtime_forward_model import _fit_deadtime, _rational_dataset

    dataset, n0 = _rational_dataset((0.5, 0.5), (0.5, 0.5))
    dataset.run.grouping.update(
        deadtime_correction=True, deadtime_mode="file", deadtime_file_us=[0.0, None, 0.0, 0.0]
    )
    with pytest.warns(UserWarning, match="File deadtime correction not applied"):
        result = _fit_deadtime(dataset, n0)
    assert result.success
    assert result.parameters["DT0"].value == pytest.approx(0.02, rel=1e-4)
    assert result.deadtime_calibration is None
    assert result.warnings == [
        "Deadtime promotion unavailable: File deadtime correction was skipped because required coefficients are unavailable. Fit results remain usable."
    ]


def test_skipped_base_cannot_construct_a_complete_calibration():
    from asymmetry.core.transform.corrections import CorrectionOutcome, CorrectionStatus
    from asymmetry.core.transform.deadtime import DeadtimeCalibration

    base = CorrectionOutcome(
        "deadtime",
        "from_file",
        CorrectionStatus.SKIPPED,
        "a complete per-detector deadtime table is unavailable.",
    )
    with pytest.raises(ValueError, match="skipped"):
        DeadtimeCalibration.from_increment(
            base, 0.02, n_histograms=4, detector_indices=[0, 1], error_us=0.001, source_run=7
        )
