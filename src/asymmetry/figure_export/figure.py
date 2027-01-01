"""What a figure shows: axes, and artists that name columns of exported data files.

Text is plain and drawn as written. Only :class:`MathText` is read as matplotlib mathtext.
"""

from __future__ import annotations

from dataclasses import dataclass


class MathText(str):
    """A label written by Asymmetry whose ``$…$`` parts are mathtext."""


@dataclass(frozen=True)
class Points:
    """Observations with error bars.

    ``gray`` names a column that is 1 where a point is drawn grey. ``segment`` names a column
    that numbers the runs of points joined by a dashed line, with -1 for one that is not joined.
    The points of one run are all grey or all not. Here and below, rows are left out where the
    column named by ``needs`` is not finite.
    """

    file: str
    x: str
    y: str
    yerr: str | None = None
    xerr: str | None = None
    color: str = "black"
    marker: str = "o"
    filled: bool = True
    size: float = 4.0
    offset: float = 0.0
    gray: str | None = None
    segment: str | None = None
    needs: str | None = None
    label: str | None = None


@dataclass(frozen=True)
class Curve:
    """A sampled line."""

    file: str
    x: str
    y: str
    color: str = "red"
    line: str = "-"
    width: float = 1.6
    offset: float = 0.0
    label: str | None = None
    needs: str | None = None


@dataclass(frozen=True)
class Band:
    """The range ``y`` ± ``error``, shaded."""

    file: str
    x: str
    y: str
    error: str
    color: str = "black"
    alpha: float = 0.25
    offset: float = 0.0
    needs: str | None = None


@dataclass(frozen=True)
class Stack:
    """Component curves stacked in the order given, the first lying on zero."""

    file: str
    x: str
    components: tuple[str, ...]
    colors: tuple[str, ...]
    labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        for names in (self.colors, self.labels):
            if names is not None and len(names) != len(self.components):
                raise ValueError("a stack needs one colour and one label for each component")


@dataclass(frozen=True)
class Guide:
    """A straight line across the axes at one value of ``axis``."""

    axis: str
    at: float
    color: str = "black"
    line: str = "-"
    width: float = 0.8


@dataclass(frozen=True)
class Span:
    """A shaded range of x."""

    low: float
    high: float
    color: str
    alpha: float = 0.12


@dataclass(frozen=True)
class Note:
    """Text at a point, in data units or as a fraction of the axes."""

    x: float
    y: float
    text: str
    in_axes: bool = False
    align: str = "left"
    valign: str = "baseline"


Artist = Points | Curve | Band | Stack | Guide | Span | Note


@dataclass(frozen=True)
class Axes:
    """One panel. matplotlib chooses limits that are ``None``. ``right`` holds artists drawn against a second y axis.

    The second axis shares x, so only the y settings of ``right`` are used.
    """

    artists: tuple[Artist, ...]
    xlim: tuple[float | None, float | None] | None = None
    ylim: tuple[float | None, float | None] | None = None
    xlabel: str = ""
    ylabel: str = ""
    title: str = ""
    xscale: str = "linear"
    yscale: str = "linear"
    legend: bool = False
    right: Axes | None = None


@dataclass(frozen=True)
class Figure:
    """Panels from top to bottom, and the figure's size in inches."""

    axes: tuple[Axes, ...]
    size: tuple[float, float] = (6.0, 4.2)
    share_x: bool = True
