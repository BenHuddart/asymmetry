"""Grouping preview inputs and count curves shared by its worker and display."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from asymmetry.core.data.bin_numbers import bin_index_base
from asymmetry.core.data.dataset import Histogram
from asymmetry.core.transform import ForwardBackwardCounts, resolve_background_mode
from asymmetry.core.transform.t0 import RunT0Search
from asymmetry.gui.utils.plot_decimation import preview_stride


@dataclass(frozen=True)
class PreviewPulseCheck:
    """Acquired histograms and selected detector membership for the t0 preview."""

    histograms: list[Histogram]
    grouping: dict[str, Any]
    search: RunT0Search


@dataclass(frozen=True)
class CountsCurves:
    """Decimated observed bin-centre spectra in μs, with undecimated marker edges."""

    #: Bin-centre times of the drawn bins, in µs after t0.
    time: np.ndarray
    forward: np.ndarray
    backward: np.ndarray
    #: Bin width in µs (undecimated — one histogram bin, not one drawn sample).
    bin_width: float
    #: Undecimated length; the view ends at the trailing acquisition-bin edge.
    n_bins: int
    #: Resolved common t0 bin, and the good window's inclusive bin bounds.
    t0_bin: int
    first_good: int
    last_good: int
    #: Constant F/B counts per bin; None for reference spectra or no subtraction.
    background_level: tuple[float, float] | None
    background_mode: str
    #: Only deadtime/background ghosts alter counts; all views share one stride.
    ghost_forward: np.ndarray | None = None
    ghost_backward: np.ndarray | None = None
    #: File numbering used only in labels. The marker indices above are zero-based.
    bin_index_base: int = 0

    def bin_edge_time(self, bin_index: int) -> float:
        """Leading edge of bin *bin_index*, on the same axis as :attr:`time`.

        ``time[0]`` is bin 0's centre (the stride always keeps sample 0), so the
        histogram's origin sits half a bin before it.
        """
        return (bin_index - 0.5) * self.bin_width + float(self.time[0])


def preview_counts(
    corrected: ForwardBackwardCounts,
    ghost: ForwardBackwardCounts | None,
    grouping: dict[str, Any],
    *,
    max_points: int,
) -> CountsCurves:
    """Keep observed centres (k + ½)w − t0 and undecimated window edges in μs."""
    n = int(corrected.forward.counts.size)
    step = preview_stride(n, max_points)
    bins = np.arange(0, n, step, dtype=np.float64)
    ghost_forward = (
        None if ghost is None else np.asarray(ghost.forward.counts[::step], dtype=np.float64)
    )
    ghost_backward = (
        None if ghost is None else np.asarray(ghost.backward.counts[::step], dtype=np.float64)
    )
    return CountsCurves(
        time=(bins + 0.5) * corrected.bin_width_us - corrected.t0_time_us,
        forward=np.asarray(corrected.forward.counts[::step], dtype=np.float64),
        backward=np.asarray(corrected.backward.counts[::step], dtype=np.float64),
        bin_width=float(corrected.bin_width_us),
        n_bins=n,
        t0_bin=int(corrected.common_t0_bin),
        first_good=corrected.window.first,
        last_good=corrected.window.last,
        background_level=corrected.background_level,
        background_mode=resolve_background_mode(grouping),
        bin_index_base=bin_index_base(grouping),
        ghost_forward=ghost_forward,
        ghost_backward=ghost_backward,
    )
