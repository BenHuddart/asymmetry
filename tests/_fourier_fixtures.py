"""Shared synthetic spectral and grouped-count test observations."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from asymmetry.core.data.dataset import Histogram, Run
from asymmetry.core.project.profiles import (
    GoodWindowPolicy,
    GroupingProfile,
    ProfileFingerprint,
    T0Policy,
    resolve_effective_grouping,
)
from asymmetry.core.transform.rebin import BinningSpec
from asymmetry.core.utils.constants import MUON_LIFETIME_US


def synthetic_staggered_gps_observations(
    *, n_bins: int = 8192
) -> tuple[float, list[int], list[int], list[np.ndarray]]:
    """Return synthetic 4-detector GPS-like counts with unequal file time-zero anchors."""
    bin_width = 0.00125
    t0s = [130, 130, 124, 124]
    first_goods = [136, 136, 130, 130]
    amplitudes = [0.02, -0.02, 0.22, -0.22]
    freq_mhz = 5.4
    bins = np.arange(n_bins, dtype=float)
    rows: list[np.ndarray] = []
    for t0, amp in zip(t0s, amplitudes, strict=True):
        t = (bins - t0) * bin_width
        decay = np.where(bins >= t0, np.exp(-np.maximum(t, 0.0) / MUON_LIFETIME_US), 0.02)
        signal = 1.0 + amp * np.cos(2.0 * np.pi * freq_mhz * np.maximum(t, 0.0))
        rows.append(5000.0 * decay * signal)
    return bin_width, t0s, first_goods, rows


def synthetic_staggered_gps_run(
    *,
    forward_group: int = 3,
    backward_group: int = 4,
    good_window_policy: dict | None = None,
    t0_policy: T0Policy | None = None,
    bunching_factor: int = 10,
    n_bins: int = 8192,
) -> Run:
    """Synthetic four-detector GPS-like run with unequal file t0 anchors at the bin boundary."""
    bin_width, t0s, first_goods, count_rows = synthetic_staggered_gps_observations(n_bins=n_bins)
    last_goods = [n_bins - 1] * 4
    histograms = [
        Histogram(
            counts=counts,
            bin_width=bin_width,
            t0_bin=t0,
            good_bin_start=first_good,
            good_bin_end=last_good,
        )
        for t0, first_good, last_good, counts in zip(
            t0s, first_goods, last_goods, count_rows, strict=True
        )
    ]
    base_grouping = {
        "groups": {1: [1], 2: [2], 3: [3], 4: [4]},
        "group_names": {1: "Forw", 2: "Back", 3: "Up", 4: "Down"},
        "forward_group": 1,
        "backward_group": 2,
        "t0_bin": 130,
        "first_good_bin": 136,
        "last_good_bin": n_bins - 1,
        "detector_t0_bins": list(t0s),
        "detector_first_good_bins": list(first_goods),
        "detector_last_good_bins": list(last_goods),
        "deadtime_correction": False,
        "background_correction": False,
    }
    base_run = Run(
        run_number=9101,
        histograms=histograms,
        grouping=base_grouping,
        metadata={"field": 400.0, "instrument": "GPS", "facility": "PSI"},
    )
    profile = GroupingProfile(
        name="GPS Pair",
        fingerprint=ProfileFingerprint("psi.gps", 4),
        groups={1: [1], 2: [2], 3: [3], 4: [4]},
        group_names={1: "Forw", 2: "Back", 3: "Up", 4: "Down"},
        forward_group=forward_group,
        backward_group=backward_group,
        t0_policy=t0_policy or T0Policy(mode="from_file"),
        good_window_policy=GoodWindowPolicy.from_dict(good_window_policy),
        binning=BinningSpec(mode="fixed", factor=bunching_factor),
    )
    resolved = resolve_effective_grouping(profile, base_run)
    return replace(base_run, grouping=resolved)
