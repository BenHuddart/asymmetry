"""Other scans drawn behind the active one, on its axes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ScanOverlay:
    """One retained scan's included points and its current fitted curve, in display units."""

    name: str
    colour: str
    x: NDArray[np.float64]
    value: NDArray[np.float64]
    error: NDArray[np.float64]
    #: Sampled ``(x, fit)``, or None when the scan has no current fit on this axis.
    curve: tuple[NDArray[np.float64], NDArray[np.float64]] | None

    def draw(self, axes) -> None:
        axes.errorbar(
            self.x,
            self.value,
            yerr=self.error,
            fmt="o",
            markersize=3,
            capsize=2,
            color=self.colour,
            alpha=0.8,
            label=self.name,
        )
        if self.curve is not None:
            axes.plot(*self.curve, color=self.colour, linewidth=1.2)
