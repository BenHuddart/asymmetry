"""One colour, marker and line pattern per displayed trace, on screen and in exports.

Colour names the run. Where an overlay shows different periods, the marker names
the period: filled for Red, open for Green, a cross for a difference or a sum. A
lone run has no other run to be told from, so its traces wear their period colours.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from asymmetry.core.data.dataset import MuonDataset, Run
from asymmetry.core.io.period_entries import bound_period_mode
from asymmetry.core.io.periods import held_period_count, source_run_of
from asymmetry.core.utils.constants import PeriodMode
from asymmetry.gui.styles import tokens
from asymmetry.gui.styles.plots import run_colors

_PERIOD_COLORS = {
    PeriodMode.RED: tokens.PERIOD_RED,
    PeriodMode.GREEN: tokens.PERIOD_GREEN,
    PeriodMode.GREEN_MINUS_RED: tokens.PERIOD_DIFF,
    PeriodMode.GREEN_PLUS_RED: tokens.PERIOD_SUM,
}


@dataclass(frozen=True)
class TraceStyle:
    """How one dataset is drawn: points in the time domain, a line in the frequency domain."""

    color: str
    marker: str = "."
    open: bool = False
    line: str = "-"

    def dots(self) -> dict[str, Any]:
        """Keywords for :func:`~asymmetry.gui.utils.errorbar_dots.add_errorbar_dots`."""
        face = {"markerfacecolor": tokens.SURFACE, "markeredgewidth": 0.9} if self.open else {}
        size = 3 if self.marker == "." else 3.5
        return {"fmt": self.marker, "markersize": size, "color": self.color, **face}

    def gle_points(self) -> dict[str, Any]:
        """Marker keywords for a gleplot series."""
        marker = "o" if self.marker == "." else self.marker
        return {"marker": marker, **({"markerfacecolor": "white"} if self.open else {})}


def shown_period(run: Run | None) -> PeriodMode | None:
    """The period or period arithmetic a two-period run displays, else ``None``."""
    if run is None:
        return None
    if (bound := bound_period_mode(run)) is not None:
        return PeriodMode(bound)
    if held_period_count(run) == 2:
        return PeriodMode(run.grouping.get("period_mode", PeriodMode.RED))
    return None


def period_color(run: Run | None) -> str | None:
    """The colour of the period a two-period run displays, else ``None``."""
    period = shown_period(run)
    return None if period is None else _PERIOD_COLORS[period]


def name_period(label: str, run: Run | None) -> str:
    """Add the period's name to the label of a run cut from one period."""
    bound = bound_period_mode(run)
    if bound is None or label.endswith(bound.capitalize()):
        return label
    return f"{label} {bound.capitalize()}"


def overlay_styles(datasets: list[MuonDataset]) -> list[TraceStyle]:
    """Style *datasets* as one overlay, in order.

    The two periods of a run share its colour, and so do the projections of a run.
    """
    runs = [
        source_run_of(dataset.run) if bound_period_mode(dataset.run) else dataset.run_number
        for dataset in datasets
    ]
    distinct = list(dict.fromkeys(runs))
    if len(distinct) == 1:
        colors = [period_color(dataset.run) or "C0" for dataset in datasets]
    else:
        by_run = dict(zip(distinct, run_colors(len(distinct)), strict=True))
        colors = [by_run[run] for run in runs]
    periods = [shown_period(dataset.run) for dataset in datasets]
    if len(set(periods) - {None}) < 2:
        return [TraceStyle(color) for color in colors]
    return [
        TraceStyle(color, "o", True, "--")
        if period is PeriodMode.GREEN
        else TraceStyle(color, "o")
        if period in (PeriodMode.RED, None)
        else TraceStyle(color, "x", False, ":")
        for color, period in zip(colors, periods, strict=True)
    ]
