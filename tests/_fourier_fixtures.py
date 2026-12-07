"""Shared synthetic spectral test observations."""

from __future__ import annotations

import numpy as np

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
