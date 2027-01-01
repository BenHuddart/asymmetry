"""Stacked bands for the additive components of a fitted parameter model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray


class ComponentBand(NamedTuple):
    """One component's share of a stack, between two cumulative curves."""

    name: str
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]


def _stacking_order(name: str, values: NDArray[np.float64]) -> tuple[bool, float, float]:
    """Sort backgrounds first, then by relative variation, then by mean."""
    is_signal = not any(word in name.lower() for word in ("bg", "background", "constant"))
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return is_signal, 0.0, 0.0
    mean = float(np.mean(finite))
    return is_signal, float(np.std(finite) / max(mean, 1e-12)), mean


def stack_components(components: Sequence[tuple[str, NDArray]]) -> list[ComponentBand]:
    """Stack component curves from the bottom up, drawing negative values as zero.

    Backgrounds and constants lie at the bottom, then the flattest curves, then the smallest.
    Equal components keep the order they were given in.
    """
    heights = [
        (name, np.maximum(np.asarray(values, dtype=float), 0.0)) for name, values in components
    ]
    bands: list[ComponentBand] = []
    for name, height in sorted(heights, key=lambda item: _stacking_order(*item)):
        lower = bands[-1].upper if bands else np.zeros_like(height)
        bands.append(ComponentBand(name, lower, lower + height))
    return bands
