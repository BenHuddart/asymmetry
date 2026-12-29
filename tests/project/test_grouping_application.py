"""Reduction, timing and background settings when a grouping request is applied to a run."""

from __future__ import annotations

import numpy as np
import pytest

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.project.grouping_application import (
    PER_RUN_NORMALISER_KEYS,
)
from asymmetry.core.project.grouping_request import persistent_grouping_for_run
from asymmetry.core.transform.asymmetry import compute_asymmetry
from asymmetry.core.utils.constants import PeriodMode
from tests.grouping_datasets import (
    apply_grouping,
    background_payload,
    detector_t0_dataset,
    forward_ring_hal_dataset,
    good_window_dataset,
    long_run_dataset,
    longitudinal_grouping,
    make_dataset,
    make_two_period_vector_dataset,
    octant_grouping,
)

REDUCTION_SETTINGS = {
    "background_mode": "tail_fit",
    "excluded_detectors": [2],
    "binning_mode": "variable",
    "bin0_us": 0.1,
    "bin10_us": 0.5,
    "alpha_method": "diamagnetic",
    "alpha_error": 0.01,
    "alpha_reference_run": 9001,
}


def _make_deadtime_dataset(run_number: int, *, good_frames: float) -> MuonDataset:
    """Two-detector dataset wired for File-mode deadtime correction.

    Counts and deadtime are chosen so the correction stays a tiny (<1%) bump
    when normalised by the *correct* ``good_frames`` but makes the
    ``1 - N*tau/(dt*good_frames)`` denominator clip — and the asymmetry saturate
    at +-100% — if ``good_frames`` is replaced by a much smaller value or lost.
    """
    counts_f = np.full(8, 20000.0)
    counts_b = np.full(8, 5000.0)
    run = Run(
        run_number=run_number,
        histograms=[
            Histogram(counts=counts_f, bin_width=0.01, t0_bin=0),
            Histogram(counts=counts_b, bin_width=0.01, t0_bin=0),
        ],
        metadata={"run_number": run_number, "field": 100.0},
        grouping={
            "groups": {1: [1], 2: [2]},
            "forward_group": 1,
            "backward_group": 2,
            "alpha": 1.0,
            "first_good_bin": 0,
            "last_good_bin": 7,
            "bunching_factor": 1,
            "deadtime_correction": True,
            "deadtime_method": "file",
            "deadtime_mode": "file",
            "dead_time_us": [0.01, 0.01],
            "good_frames": float(good_frames),
        },
    )
    t = np.arange(8, dtype=float) * 0.01
    return MuonDataset(
        time=t,
        asymmetry=np.zeros_like(t),
        error=np.full_like(t, 0.01),
        metadata={"run_number": run_number, "field": 100.0},
        run=run,
    )


def _configured_dataset() -> MuonDataset:
    dataset = make_dataset(9001, with_grouping=True)
    counts = dataset.run.histograms[0].counts
    dataset.run.histograms = [Histogram(counts=counts.copy(), bin_width=0.01) for _ in range(4)]
    dataset.run.grouping["groups"] = {1: [1, 2], 2: [3, 4]}
    dataset.run.grouping.update(REDUCTION_SETTINGS)
    dataset.run.grouping["background_correction"] = False
    dataset.run.grouping["background_run"] = {"run_number": 9002, "source_file": "/x.nxs"}
    dataset.run.grouping["period_mapping"] = {"1": "red", "2": "green"}
    return dataset


def _transverse_result() -> dict:
    # Transverse (opposed pairs): every group is one present forward detector.
    return {
        "groups": {k + 1: [2 + k] for k in range(8)},
        "group_names": {k + 1: f"F{k + 1}" for k in range(8)},
        "forward_group": 1,
        "backward_group": 5,
        "alpha": 1.0,
    }


def test_background_correction_subtracts_grouped_mean_before_asymmetry() -> None:
    """Background is subtracted from each summed group before the asymmetry is formed."""
    dataset = make_dataset(7398, with_grouping=False)
    dataset.metadata["facility"] = "PSI"
    dataset.run.metadata["facility"] = "PSI"
    dataset.run.histograms = [
        Histogram(np.array([10.0, 10.0, 100.0, 100.0]), bin_width=0.01, t0_bin=2),
        Histogram(np.array([20.0, 20.0, 80.0, 80.0]), bin_width=0.01, t0_bin=2),
    ]
    payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "t0_bin": 2,
        "first_good_bin": 2,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
        "background_correction": True,
        "background_range": [0, 1],
    }

    applied, dt_applied = apply_grouping(dataset, payload)

    assert applied is True
    assert all(item.deadtime.status == "off" for item in dt_applied.values())
    assert dataset.run.grouping["background_method"] == "estimated"
    assert dataset.run.grouping["background_values"] == pytest.approx([10.0, 20.0])
    assert dataset.run.grouping["background_range"] == [0, 1]
    assert "background_ranges" not in dataset.run.grouping
    np.testing.assert_allclose(dataset.asymmetry, [20.0, 20.0])
    expected_error = (
        2.0
        * np.sqrt((60.0 * np.sqrt(105.0)) ** 2 + (90.0 * np.sqrt(90.0)) ** 2)
        / (150.0**2)
        * 100.0
    )
    np.testing.assert_allclose(dataset.error, [expected_error, expected_error])


def test_explicit_background_for_non_psi_data_is_applied() -> None:
    """An explicit supported interval is available independently of facility."""
    dataset = make_dataset(7397, with_grouping=False)
    dataset.run.metadata["facility"] = "ISIS"
    dataset.metadata["facility"] = "ISIS"
    dataset.run.histograms = [
        Histogram(np.array([10.0, 10.0, 100.0, 100.0]), bin_width=0.01, t0_bin=2),
        Histogram(np.array([20.0, 20.0, 80.0, 80.0]), bin_width=0.01, t0_bin=2),
    ]
    payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "t0_bin": 2,
        "first_good_bin": 2,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
        "background_correction": True,
        "background_range": [0, 1],
    }

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    assert dataset.run.grouping["background_correction"] is True
    assert dataset.run.grouping["background_method"] == "estimated"
    np.testing.assert_allclose(dataset.asymmetry, [20.0, 20.0])


def test_background_off_preserves_raw_isis_grouping_behavior() -> None:
    """Leaving background off keeps the previous raw grouping calculation."""
    dataset = make_dataset(7399, with_grouping=False)
    dataset.run.metadata["instrument"] = "HIFI"
    dataset.metadata["instrument"] = "HIFI"
    dataset.run.histograms = [
        Histogram(np.array([10.0, 10.0, 100.0, 100.0]), bin_width=0.01, t0_bin=2),
        Histogram(np.array([20.0, 20.0, 80.0, 80.0]), bin_width=0.01, t0_bin=2),
    ]
    dataset.run.grouping["background_range"] = [0, 1]
    payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "t0_bin": 2,
        "first_good_bin": 2,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
        "background_correction": False,
    }

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    assert dataset.run.grouping["background_correction"] is False
    assert "background_method" not in dataset.run.grouping
    np.testing.assert_allclose(dataset.asymmetry, [100.0 / 9.0, 100.0 / 9.0])


def test_apply_grouping_does_not_auto_estimate_alpha_from_bunching_change() -> None:
    """Grouping apply should not recalculate alpha when bunching factor is changed."""
    dataset = make_dataset(7401, with_grouping=False)
    payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 0.0,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "bunching_factor": 3,
        "deadtime_correction": False,
    }

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    assert dataset.run is not None
    assert dataset.run.grouping["alpha"] == pytest.approx(1.0)


def test_apply_grouping_updates_t0_and_t_good_offset() -> None:
    """Applying grouping should persist and apply edited t0/offset controls.

    A manual t0 edit is now NON-DESTRUCTIVE: the run's histograms keep their
    file-derived ``t0_bin`` and the shift is published as per-detector
    effective-t0 overrides that reduction aligns on instead.
    """
    dataset = make_dataset(7406, with_grouping=False)
    assert dataset.run is not None
    dataset.run.grouping["bin_index_base"] = 1
    # File common t0 is 0 (default histograms); a t0 of 1 is a +1 shift.
    original_hist_t0 = [int(h.t0_bin) for h in dataset.run.histograms]

    payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "t0_bin": 1,
        "t_good_offset": 2,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
    }

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    assert dataset.run.grouping["t0_bin"] == 1
    assert dataset.run.grouping["t_good_offset"] == 2
    assert dataset.run.grouping["first_good_bin"] == 3
    assert dataset.run.grouping["bin_index_base"] == 1
    # Histograms are UNCHANGED; the +1 shift lives in the effective override.
    assert [int(h.t0_bin) for h in dataset.run.histograms] == original_hist_t0
    assert dataset.run.grouping["effective_detector_t0_bins"] == [t0 + 1 for t0 in original_hist_t0]


def test_apply_grouping_derives_the_good_window_per_run_from_the_policy() -> None:
    """One manual policy, two file t0s: equal offsets, different absolute bins.

    The payload deliberately carries no ``t0_bin``: the flat Apply payload's
    absolute t0 is the preview run's and is broadcast as-is to every
    follower, so each run keeps its own stored t0 here and the window is
    measured from that.
    """
    ds_a = good_window_dataset(7420, detector_t0=(6, 8))
    ds_b = good_window_dataset(7421, detector_t0=(11, 13))
    payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "bunching_factor": 1,
        "deadtime_correction": False,
        # The preview run's absolute window, as the dialog emits it.
        "t_good_offset": 7,
        "first_good_bin": 15,
        "last_good_bin": 30,
        "good_window_policy": {
            "mode": "manual",
            "first_offset_bins": 7,
            "last_offset_bins": 22,
        },
    }

    for dataset in (ds_a, ds_b):
        applied, _ = apply_grouping(dataset, dict(payload))
        assert applied is True

    assert ds_a.run is not None and ds_b.run is not None
    assert (ds_a.run.grouping["first_good_bin"], ds_a.run.grouping["last_good_bin"]) == (15, 30)
    assert (ds_b.run.grouping["first_good_bin"], ds_b.run.grouping["last_good_bin"]) == (20, 35)
    assert ds_a.run.grouping["t_good_offset"] == ds_b.run.grouping["t_good_offset"] == 7


def test_apply_grouping_from_file_policy_restores_each_runs_file_window() -> None:
    """A ``from_file`` policy ignores the broadcast absolutes and re-derives."""
    dataset = good_window_dataset(7422, detector_t0=(6, 8))
    payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "bunching_factor": 1,
        "deadtime_correction": False,
        "t_good_offset": 7,
        "first_good_bin": 15,
        "last_good_bin": 30,
        "good_window_policy": {"mode": "from_file"},
    }

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    assert dataset.run is not None
    # File window over the analysis pair: first = 8 + 3, last = 8 + 24.
    assert dataset.run.grouping["first_good_bin"] == 11
    assert dataset.run.grouping["last_good_bin"] == 32
    assert dataset.run.grouping["t_good_offset"] == 3


def test_apply_grouping_without_a_policy_keeps_the_absolute_window() -> None:
    """Override edits and legacy callers still get the payload's own values."""
    dataset = good_window_dataset(7423, detector_t0=(6, 8))
    payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "bunching_factor": 1,
        "deadtime_correction": False,
        "t_good_offset": 7,
        "first_good_bin": 15,
        "last_good_bin": 30,
    }

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    assert dataset.run is not None
    assert dataset.run.grouping["first_good_bin"] == 15
    assert dataset.run.grouping["last_good_bin"] == 30
    assert dataset.run.grouping["t_good_offset"] == 7


def test_apply_grouping_without_histograms_updates_bunching() -> None:
    """Datasets without raw histograms should still allow bunch-factor changes."""
    dataset = make_dataset(7405, with_grouping=False)
    assert dataset.run is not None
    dataset.run.source_file = "/tmp/run_7405.nxs"
    dataset.run.histograms = []
    original_points = len(dataset.time)

    payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "bunching_factor": 4,
        "deadtime_correction": False,
    }

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    assert len(dataset.time) < original_points
    assert dataset.run.grouping["bunching_factor"] == 4


def test_apply_grouping_without_histograms_restores_source_when_bunching_reduced() -> None:
    """Reducing bunching should rebuild from the original source arrays."""
    dataset = make_dataset(7406, with_grouping=False)
    assert dataset.run is not None
    dataset.run.source_file = "/tmp/run_7406.nxs"
    dataset.run.histograms = []
    original_time = dataset.time.copy()
    original_asymmetry = dataset.asymmetry.copy()
    original_error = dataset.error.copy()

    payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "deadtime_correction": False,
    }

    applied, _ = apply_grouping(
        dataset,
        {**payload, "bunching_factor": 4},
    )

    assert applied is True
    assert len(dataset.time) < len(original_time)

    applied, _ = apply_grouping(
        dataset,
        {**payload, "bunching_factor": 1},
    )

    assert applied is True
    np.testing.assert_array_equal(dataset.time, original_time)
    np.testing.assert_array_equal(dataset.asymmetry, original_asymmetry)
    np.testing.assert_array_equal(dataset.error, original_error)
    assert dataset.run.grouping["bunching_factor"] == 1


def test_apply_grouping_without_histograms_applies_first_good_bin() -> None:
    """Datasets without raw histograms should apply the requested good-bin window."""
    dataset = make_dataset(7407, with_grouping=False)
    assert dataset.run is not None
    dataset.run.source_file = "/tmp/run_7407.nxs"
    dataset.run.histograms = []
    original_time = dataset.time.copy()
    original_asymmetry = dataset.asymmetry.copy()
    original_error = dataset.error.copy()

    payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "first_good_bin": 2,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
    }

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    np.testing.assert_array_equal(dataset.time, original_time[2:4])
    np.testing.assert_array_equal(dataset.asymmetry, original_asymmetry[2:4])
    np.testing.assert_array_equal(dataset.error, original_error[2:4])
    assert dataset.run.grouping["first_good_bin"] == 2


def test_extract_grouping_overrides_includes_period_mode() -> None:
    dataset = make_two_period_vector_dataset(7452)
    dataset.run.grouping["period_mode"] = str(PeriodMode.GREEN)

    payload = persistent_grouping_for_run(dataset.run)

    assert payload is not None
    assert payload["period_mode"] == str(PeriodMode.GREEN)


def test_extract_grouping_overrides_includes_t0_and_t_good_offset() -> None:
    dataset = make_dataset(7453, with_grouping=True)
    assert dataset.run is not None
    dataset.run.grouping["t0_bin"] = 2
    dataset.run.grouping["t_good_offset"] = 3
    dataset.run.grouping["first_good_bin"] = 5

    payload = persistent_grouping_for_run(dataset.run)

    assert payload is not None
    assert payload["t0_bin"] == 2
    assert payload["t_good_offset"] == 3
    assert payload["first_good_bin"] == 5


def test_apply_grouping_period_mode_uses_selected_period_histograms() -> None:
    dataset = make_two_period_vector_dataset(7454)
    payload = persistent_grouping_for_run(dataset.run)

    assert payload is not None
    payload["period_mode"] = str(PeriodMode.GREEN)

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    np.testing.assert_allclose(dataset.asymmetry, np.full(4, -20.0))
    assert dataset.run is not None
    assert dataset.run.grouping["period_mode"] == str(PeriodMode.GREEN)


def test_apply_grouping_green_minus_red_combines_asymmetry_space() -> None:
    dataset = make_two_period_vector_dataset(7455)
    payload = persistent_grouping_for_run(dataset.run)

    assert payload is not None
    payload["period_mode"] = str(PeriodMode.GREEN_MINUS_RED)

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    red_asym, red_err = compute_asymmetry(
        np.full(4, 100.0),
        np.full(4, 50.0),
        alpha=1.0,
    )
    green_asym, green_err = compute_asymmetry(
        np.full(4, 60.0),
        np.full(4, 90.0),
        alpha=1.0,
    )
    np.testing.assert_allclose(dataset.asymmetry, (green_asym - red_asym) * 100.0)
    np.testing.assert_allclose(
        dataset.error,
        np.sqrt(np.square(green_err * 100.0) + np.square(red_err * 100.0)),
    )


def test_extract_grouping_overrides_includes_group_include_flags() -> None:
    dataset = make_dataset(7455, with_grouping=True)
    assert dataset.run is not None
    dataset.run.grouping["included_groups"] = {1: True, 2: False}

    payload = persistent_grouping_for_run(dataset.run)

    assert payload is not None
    assert payload["included_groups"] == {1: True, 2: False}


def test_extract_grouping_overrides_preserves_hist_t0_pairs() -> None:
    dataset = make_dataset(7454, with_grouping=True)
    assert dataset.run is not None
    dataset.run.source_file = "/tmp/run_7454.nxs"
    dataset.run.histograms = []
    dataset.run.grouping["groups"] = {
        1: [(1, 100), (2, 100)],
        2: [(3, 100), (4, 100)],
    }
    dataset.run.grouping["bunching_factor"] = 4

    payload = persistent_grouping_for_run(dataset.run)

    assert payload is not None
    assert payload["groups"] == {
        1: [(1, 100), (2, 100)],
        2: [(3, 100), (4, 100)],
    }
    assert payload["bunching_factor"] == 4


def test_extract_file_deadtime_overrides() -> None:
    dataset = make_dataset(7455, with_grouping=True)
    assert dataset.run is not None
    dataset.run.grouping["deadtime_correction"] = True
    dataset.run.grouping["deadtime_mode"] = "file"
    dataset.run.grouping["deadtime_method"] = "file"
    dataset.run.grouping["dead_time_us"] = [0.01, 0.02]

    payload = persistent_grouping_for_run(dataset.run)

    assert payload is not None
    assert payload["deadtime_mode"] == "from_file"
    assert payload["deadtime_method"] == "file"
    assert "dead_time_us" not in payload


def test_extract_grouping_overrides_preserves_manual_deadtime_values() -> None:
    dataset = make_dataset(7456, with_grouping=True)
    assert dataset.run is not None
    dataset.run.grouping.update(
        {
            "deadtime_correction": True,
            "deadtime_mode": "manual",
            "deadtime_method": "manual",
            "deadtime_manual_us": 0.025,
            "dead_time_us": [0.025, 0.025],
        }
    )

    payload = persistent_grouping_for_run(dataset.run)

    assert payload is not None
    assert payload["deadtime_mode"] == "manual"
    assert payload["deadtime_method"] == "manual"
    assert payload["deadtime_manual_us"] == pytest.approx(0.025)
    assert payload["dead_time_us"] == pytest.approx([0.025, 0.025])


def test_extract_grouping_overrides_preserves_calibrated_deadtime_values() -> None:
    dataset = make_dataset(7458, with_grouping=True)
    assert dataset.run is not None
    dataset.run.grouping.update(
        {
            "deadtime_correction": True,
            "deadtime_mode": "manual",
            "deadtime_method": "calibrate",
            "dead_time_us": [0.011, 0.022],
            "deadtime_reference_run": 7458,
        }
    )

    payload = persistent_grouping_for_run(dataset.run)

    assert payload is not None
    assert payload["deadtime_mode"] == "manual"
    assert payload["deadtime_method"] == "calibrate"
    assert payload["dead_time_us"] == pytest.approx([0.011, 0.022])
    assert payload["deadtime_reference_run"] == 7458


def test_apply_grouping_settings_uses_manual_deadtime_payload() -> None:
    dataset = make_dataset(7457, with_grouping=False)
    payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "deadtime_correction": True,
        "deadtime_mode": "manual",
        "deadtime_method": "manual",
        "deadtime_manual_us": 0.01,
        "dead_time_us": [0.01, 0.01],
        "good_frames": 1000.0,
    }

    applied, deadtime_applied = apply_grouping(dataset, payload)

    assert applied is True
    assert all(item.deadtime.status == "applied" for item in deadtime_applied.values())
    assert dataset.run is not None
    assert dataset.run.grouping["deadtime_correction"] is True
    assert dataset.run.grouping["deadtime_mode"] == "manual"
    assert dataset.run.grouping["deadtime_method"] == "manual"
    assert dataset.run.grouping["dead_time_us"] == pytest.approx([0.01, 0.01])


def test_file_deadtime_stays_bounded_when_good_frames_preserved() -> None:
    # Run B carries its own large good_frames; a template from another run
    # supplies a much smaller value that would clip the correction.
    dataset = _make_deadtime_dataset(34998, good_frames=1_395_561.0)
    template_from_other_run = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "first_good_bin": 0,
        "last_good_bin": 7,
        "bunching_factor": 1,
        "deadtime_correction": True,
        "deadtime_mode": "file",
        "good_frames": 11_299.0,  # a different run's normaliser
    }

    applied, deadtime_applied = apply_grouping(dataset, template_from_other_run)

    assert applied is True
    assert all(item.deadtime.status == "applied" for item in deadtime_applied.values())
    assert dataset.run is not None
    # The run keeps its own normaliser, not the template's.
    assert dataset.run.grouping["good_frames"] == pytest.approx(1_395_561.0)
    # Asymmetry is the physical 60% (20000 vs 5000), not a +-100% saturation.
    max_abs = float(np.max(np.abs(dataset.asymmetry)))
    assert max_abs < 90.0
    assert max_abs == pytest.approx(60.0, abs=1.0)


def test_apply_grouping_does_not_overwrite_own_good_frames() -> None:
    # Loading run B after run A: A's template must not clobber B's value.
    run_a = _make_deadtime_dataset(34997, good_frames=11_299.0)
    run_b = _make_deadtime_dataset(34998, good_frames=1_395_561.0)

    template = persistent_grouping_for_run(run_a.run)
    assert template["good_frames"] == pytest.approx(11_299.0)

    apply_grouping(run_b, template)

    assert run_b.run is not None
    assert run_b.run.grouping["good_frames"] == pytest.approx(1_395_561.0)


def test_auto_grouping_template_strips_per_run_normalisers() -> None:
    # The cross-run auto-grouping payload must not carry per-run scalars.
    template = persistent_grouping_for_run(_make_deadtime_dataset(34997, good_frames=11_299.0).run)
    payload = dict(template)
    for key in PER_RUN_NORMALISER_KEYS:
        payload.pop(key, None)

    assert "good_frames" not in payload
    # Group definitions and deadtime mode remain shareable template fields.
    assert payload["groups"] == {1: [1], 2: [2]}
    assert payload["deadtime_mode"] == "from_file"


def test_period_run_keeps_per_period_good_frames_through_regroup() -> None:
    dataset = make_two_period_vector_dataset(103277)
    dataset.run.grouping["period_good_frames"] = [28108.0, 27950.0]
    dataset.run.grouping["good_frames"] = 28108.0

    regroup_payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
        "period_mode": str(PeriodMode.RED),
    }

    applied, _ = apply_grouping(dataset, regroup_payload)

    assert applied is True
    assert dataset.run is not None
    # Per-period normalisers survive the grouping round-trip.
    assert dataset.run.grouping["period_good_frames"] == pytest.approx([28108.0, 27950.0])
    assert dataset.run.grouping["good_frames"] == pytest.approx(28108.0)


def test_tail_fit_mode_applies_on_pulsed_data() -> None:
    dataset = long_run_dataset(8101)
    payload = background_payload(background_mode="tail_fit")

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    assert dataset.run.grouping["background_correction"] is True
    assert dataset.run.grouping["background_mode"] == "tail_fit"
    assert dataset.run.grouping["background_method"] == "tail_fit"
    details = dataset.run.grouping["background_details"]
    # True flat rate is 2.0 counts/us in each group's source intensity.
    assert details["forward_rate_per_us"] == pytest.approx(
        2.0, abs=4 * (details["forward_rate_error_per_us"] or 1.0)
    )
    assert np.all(np.isfinite(dataset.asymmetry))


def test_extracted_request_holds_every_reduction_setting() -> None:
    dataset = _configured_dataset()
    payload = persistent_grouping_for_run(dataset.run)
    for key, value in REDUCTION_SETTINGS.items():
        assert payload[key] == value, key
    assert payload["background_run"]["run_number"] == 9002
    assert payload["period_mapping"] == {"1": "red", "2": "green"}


def test_extracted_payload_reapplies_without_erasing_settings() -> None:
    """The toolbar/vector/project flows apply extracted payloads; the
    settings must survive the round trip."""
    dataset = _configured_dataset()
    payload = persistent_grouping_for_run(dataset.run)
    payload["bunching_factor"] = 7  # what the toolbar flow changes

    applied, _ = apply_grouping(dataset, payload)

    assert applied is True
    grouping = dataset.run.grouping
    assert grouping["excluded_detectors"] == [2]
    assert grouping["binning_mode"] == "variable"
    assert grouping["bin0_us"] == pytest.approx(0.1)
    assert grouping["background_mode"] == "tail_fit"
    assert grouping["background_run"]["run_number"] == 9002
    assert grouping["alpha_method"] == "diamagnetic"
    assert grouping["bunching_factor"] == 7


def test_dialog_payload_without_keys_still_clears_them() -> None:
    """The pop-when-absent contract stays for dialog payloads, which
    always carry the keys they own — absence means 'cleared'."""
    dataset = _configured_dataset()
    payload = persistent_grouping_for_run(dataset.run)
    for key in ("binning_mode", "bin0_us", "bin10_us"):
        payload.pop(key)

    apply_grouping(dataset, payload)

    assert "binning_mode" not in dataset.run.grouping


@pytest.mark.parametrize("preset", [octant_grouping, longitudinal_grouping])
def test_incomplete_preset_is_rejected(preset):
    dataset = forward_ring_hal_dataset()
    original = dict(dataset.run.grouping)
    with pytest.raises(ValueError, match="do not exist"):
        apply_grouping(dataset, preset())
    assert dataset.run.grouping == original


def test_explicit_transverse_grouping_remains_available():
    dataset = forward_ring_hal_dataset()
    applied, _ = apply_grouping(dataset, _transverse_result())
    assert applied


def test_per_run_t0_override_shifts_the_exact_t0() -> None:
    """A released run's absolute t0 override moves ``t0_time_us`` with it."""
    dataset = detector_t0_dataset(9103)
    assert dataset.run is not None
    payload = dict(dataset.run.grouping)
    payload["t0_bin"] = 1  # file common t0 is 3 → delta = −2

    applied, _ = apply_grouping(dataset, payload)

    assert applied
    # The file exact t0 is detector 2's 0.033 µs (the one sitting on bin 3);
    # a −2 bin shift at 0.01 µs per bin lands on 0.013 µs.
    assert dataset.run.grouping["t0_time_us"] == pytest.approx(0.013)


def test_repeated_per_run_t0_override_does_not_compound_the_exact_t0() -> None:
    """Re-applying the same override is idempotent — the shift is re-derived."""
    dataset = detector_t0_dataset(9104)
    assert dataset.run is not None
    payload = dict(dataset.run.grouping)
    payload["t0_bin"] = 1

    apply_grouping(dataset, payload)
    apply_grouping(dataset, payload)

    assert dataset.run.grouping["t0_time_us"] == pytest.approx(0.013)
