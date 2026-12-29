"""Synthetic runs and grouping requests shared by the project and GUI grouping tests."""

from __future__ import annotations

import numpy as np

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.project.grouping_application import apply_grouping_to_dataset
from asymmetry.core.utils.constants import MUON_LIFETIME_US, PeriodMode


def make_dataset(run_number: int, *, with_grouping: bool) -> MuonDataset:
    counts = np.array([100.0, 95.0, 90.0, 85.0], dtype=float)
    run = Run(
        run_number=run_number,
        histograms=[
            Histogram(counts=counts, bin_width=0.01),
            Histogram(counts=counts * 0.8, bin_width=0.01),
        ],
        metadata={"run_number": run_number, "field": 100.0},
        grouping=(
            {
                "groups": {1: [1], 2: [2]},
                "forward_group": 1,
                "backward_group": 2,
                "alpha": 1.0,
                "first_good_bin": 0,
                "last_good_bin": 3,
                "bunching_factor": 1,
                "deadtime_correction": False,
            }
            if with_grouping
            else {}
        ),
    )
    t = np.array([0.0, 0.01, 0.02, 0.03])
    return MuonDataset(
        time=t,
        asymmetry=np.zeros_like(t),
        error=np.full_like(t, 0.01),
        metadata={"run_number": run_number, "field": 100.0},
        run=run,
    )


def good_window_dataset(
    run_number: int,
    *,
    detector_t0: tuple[int, int] = (6, 8),
    n_bins: int = 40,
) -> MuonDataset:
    """A PSI run with staggered per-detector t0 + good-bin tables.

    The tables put each detector's window 3 bins after its own t0 and 24 bins
    before its own end, so the run's file window over the analysis pair is
    ``[t0 + 3, t0 + 24]`` whatever the stagger.
    """
    histograms = [
        Histogram(counts=np.full(n_bins, 100.0), bin_width=0.016, t0_bin=t0_bin)
        for t0_bin in detector_t0
    ]
    common_t0 = max(detector_t0)
    run = Run(
        run_number=run_number,
        histograms=histograms,
        metadata={"run_number": run_number, "facility": "PSI"},
        grouping={
            "groups": {1: [1], 2: [2]},
            "forward_group": 1,
            "backward_group": 2,
            "alpha": 1.0,
            "t0_bin": common_t0,
            "first_good_bin": common_t0,
            "last_good_bin": n_bins - 1,
            "detector_t0_bins": list(detector_t0),
            "detector_first_good_bins": [t0 + 3 for t0 in detector_t0],
            "detector_last_good_bins": [t0 + 24 for t0 in detector_t0],
        },
    )
    t = np.arange(n_bins, dtype=float) * 0.016
    return MuonDataset(
        time=t,
        asymmetry=np.zeros_like(t),
        error=np.full_like(t, 0.01),
        metadata={"run_number": run_number, "facility": "PSI"},
        run=run,
    )


def make_two_period_vector_dataset(run_number: int) -> MuonDataset:
    time = np.arange(4, dtype=float) * 0.01

    def _hist(values: list[float]) -> Histogram:
        return Histogram(counts=np.asarray(values, dtype=float), bin_width=0.01, t0_bin=0)

    red_histograms = [
        _hist([100.0, 100.0, 100.0, 100.0]),
        _hist([50.0, 50.0, 50.0, 50.0]),
        _hist([80.0, 80.0, 80.0, 80.0]),
        _hist([20.0, 20.0, 20.0, 20.0]),
        _hist([70.0, 70.0, 70.0, 70.0]),
        _hist([30.0, 30.0, 30.0, 30.0]),
    ]
    green_histograms = [
        _hist([60.0, 60.0, 60.0, 60.0]),
        _hist([90.0, 90.0, 90.0, 90.0]),
        _hist([40.0, 40.0, 40.0, 40.0]),
        _hist([80.0, 80.0, 80.0, 80.0]),
        _hist([20.0, 20.0, 20.0, 20.0]),
        _hist([100.0, 100.0, 100.0, 100.0]),
    ]

    run = Run(
        run_number=run_number,
        histograms=[
            Histogram(
                counts=np.asarray(hist.counts, dtype=float).copy(),
                bin_width=float(hist.bin_width),
                t0_bin=int(hist.t0_bin),
                good_bin_start=int(hist.good_bin_start),
                good_bin_end=int(hist.good_bin_end),
            )
            for hist in red_histograms
        ],
        metadata={"run_number": run_number, "field": 100.0},
        grouping={
            "groups": {1: [1], 2: [2], 3: [3], 4: [4], 5: [5], 6: [6]},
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
            "vector_axis": "P_z",
            "alpha": 1.0,
            "alpha_x": 1.0,
            "alpha_y": 1.0,
            "alpha_z": 1.0,
            "first_good_bin": 0,
            "last_good_bin": 3,
            "bunching_factor": 1,
            "deadtime_correction": False,
            "period_histograms": [red_histograms, green_histograms],
            "period_mode": str(PeriodMode.RED),
            "period_good_frames": [1.0, 1.0],
            "period_dead_time_us": [[], []],
        },
    )
    return MuonDataset(
        time=time,
        asymmetry=np.zeros_like(time),
        error=np.ones_like(time),
        metadata={"run_number": run_number, "field": 100.0},
        run=run,
    )


def forward_ring_hal_dataset(run_number: int = 3687) -> MuonDataset:
    """Nine acquired channels; full-bank presets must remain unavailable."""
    counts = np.array([100.0, 95.0, 90.0, 85.0], dtype=float)
    labels = ["MV", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"]
    run = Run(
        run_number=run_number,
        histograms=[Histogram(counts=counts, bin_width=0.01) for _ in labels],
        metadata={"run_number": run_number, "instrument": "HIFI"},
        grouping={
            "groups": {i + 1: [i + 1] for i in range(len(labels))},
            "group_names": {i + 1: labels[i] for i in range(len(labels))},
            "histogram_labels": labels,
            "forward_group": 2,
            "backward_group": 6,
            "alpha": 1.0,
            "first_good_bin": 0,
            "last_good_bin": 3,
            "bunching_factor": 1,
            "deadtime_correction": False,
        },
    )
    t = np.array([0.0, 0.01, 0.02, 0.03])
    return MuonDataset(
        time=t,
        asymmetry=np.zeros_like(t),
        error=np.full_like(t, 0.01),
        metadata={"run_number": run_number, "instrument": "HIFI"},
        run=run,
    )


def detector_t0_dataset(run_number: int, *, detector_t0: tuple[int, int] = (2, 3)) -> MuonDataset:
    """A two-detector run whose file common t0 is ``max(detector_t0)``."""
    counts = np.array([100.0, 95.0, 90.0, 85.0], dtype=float)
    run = Run(
        run_number=run_number,
        histograms=[
            Histogram(counts=counts, bin_width=0.01, t0_bin=detector_t0[0], t0_time_us=0.021),
            Histogram(counts=counts * 0.8, bin_width=0.01, t0_bin=detector_t0[1], t0_time_us=0.033),
        ],
        metadata={"run_number": run_number, "instrument": "EMU"},
        grouping={
            "groups": {1: [1], 2: [2]},
            "forward_group": 1,
            "backward_group": 2,
            "alpha": 1.0,
            "t0_bin": max(detector_t0),
            "first_good_bin": max(detector_t0),
            "last_good_bin": 3,
            "bunching_factor": 1,
            "deadtime_correction": False,
            "detector_t0_bins": list(detector_t0),
            "detector_first_good_bins": list(detector_t0),
            "instrument": "EMU",
            "t0_time_us": 0.033,
        },
    )
    t = np.array([0.0, 0.01, 0.02, 0.03])
    return MuonDataset(
        time=t,
        asymmetry=np.zeros_like(t),
        error=np.full_like(t, 0.01),
        metadata={"run_number": run_number, "instrument": "EMU"},
        run=run,
    )


def long_run_dataset(run_number: int, *, scale: float = 1.0) -> MuonDataset:
    rng = np.random.default_rng(run_number)
    n, t0, width = 600, 5, 0.016
    t = (np.arange(n) - t0) * width
    intensity = 4000.0 * np.exp(-np.clip(t, 0.0, None) / MUON_LIFETIME_US) * (t >= 0) + 2.0
    counts_f = rng.poisson(np.clip(intensity * width * scale, 0.0, None)).astype(float)
    counts_b = rng.poisson(np.clip(intensity * width * scale * 0.8, 0.0, None)).astype(float)
    run = Run(
        run_number=run_number,
        histograms=[
            Histogram(counts=counts_f, bin_width=width, t0_bin=t0),
            Histogram(counts=counts_b, bin_width=width, t0_bin=t0),
        ],
        metadata={"run_number": run_number, "facility": "ISIS"},
        grouping={"good_frames": 1000.0 * scale},
    )
    time = (np.arange(n) - t0) * width
    return MuonDataset(
        time=time,
        asymmetry=np.zeros(n),
        error=np.full(n, 0.01),
        metadata={"run_number": run_number, "facility": "ISIS"},
        run=run,
    )


def background_payload(**extra) -> dict:
    payload = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "t0_bin": 5,
        "first_good_bin": 8,
        "last_good_bin": 599,
        "bunching_factor": 1,
        "deadtime_correction": False,
        "background_correction": True,
    }
    payload.update(extra)
    return payload


def octant_grouping() -> dict:
    # Per-octant preset: octant k pairs forward det (2+k-1) with backward
    # det (10+k-1); the backward ring is absent from a nine-histogram file.
    return {
        "groups": {k + 1: [2 + k, 10 + k] for k in range(8)},
        "group_names": {k + 1: f"Octant {k + 1}" for k in range(8)},
        "forward_group": 1,
        "backward_group": 5,
        "alpha": 1.0,
    }


def longitudinal_grouping() -> dict:
    # Longitudinal preset: analysis-forward = the (absent) backward ring.
    return {
        "groups": {1: list(range(2, 10)), 2: list(range(10, 18))},
        "group_names": {1: "Forward", 2: "Backward"},
        "forward_group": 2,
        "backward_group": 1,
        "alpha": 1.0,
    }


def apply_grouping(dataset: MuonDataset, request: dict):
    """Apply *request* with no reference run loaded and no automatic time-zero search."""

    def unexpected_search(*args, **kwargs):
        raise AssertionError("The request unexpectedly started a time-zero search.")

    return apply_grouping_to_dataset(
        dataset,
        request,
        reference_resolver=lambda *args, **kwargs: None,
        timing_search=unexpected_search,
        constituent_timing_search=unexpected_search,
    )
