"""The parameter trend plot as a figure folder: its table, fitted curves and artists."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from asymmetry.figure_export import (
    Axes,
    Curve,
    Figure,
    Guide,
    MathText,
    Note,
    Points,
    Span,
    Stack,
)
from asymmetry.gui.styles.plots import COMPONENT_COLORS
from asymmetry.gui.utils.parameter_export_data import (
    PhaseDecoration,
    _column_names,
    _x_param_name,
)
from asymmetry.gui.utils.trend_snapshot import (
    TrendSnapshot,
    fit_overlay_color,
    fit_overlay_label,
    series_color,
)


def _has_errors(errors: np.ndarray) -> bool:
    return bool(np.any(np.isfinite(errors) & (errors > 0)))


@dataclass(frozen=True)
class TrendFigure(TrendSnapshot):
    #: The colour of a series that is one phase of a divided scan, also where the axis
    #: has no place for the shading of ``phase``.
    phase_color: str | None

    def build(self, folder: Path, *, cancelled: Callable[[], bool]) -> Figure:
        """Write the table and curve files to *folder* and return the figure."""
        return replace(self, cancelled=cancelled)._figure(folder)

    def _figure(self, folder: Path) -> Figure:
        names = self.plotted_params
        # Several series overlaid on screen share one y axis.
        twin = self.plot_mode == "Overlay" and len(names) == 2 and not self.overlaid
        together = self.plot_mode == "Overlay" and not twin
        curves = self._curves(folder, names)
        points = self._points(folder, [names] if together else [(name,) for name in names])
        if self.plot_mode == "Subplots":
            panels = [
                self._axes([name], points, curves, tags={name}, last=name == names[-1])
                for name in names
            ]
        elif twin:
            left, right = names
            second = replace(self, phase=None)._axes([right], points, curves, tags={right})
            first = self._axes([left], points, curves, tags={"main", left})
            panels = [replace(first, right=second)]
        else:
            panels = [self._axes(names, points, curves, tags={"main"})]
        height = 3.0 * len(panels) if len(panels) > 1 else 4.2
        return Figure(tuple(panels), (5.8, height))

    def _axes(self, names, points, curves, *, tags: set[str], last: bool = True) -> Axes:
        artists = [] if self.phase is None else self._phase_artists(self.phase)
        for name in names:
            artists += [*curves[name], points[name]]
        artists += [
            Note(note["x"], note["y"], MathText(note["text"]))
            for note in self._plot_annotations
            if note["axis_tag"] in tags and note["text"].strip()
        ]
        return Axes(
            tuple(artists),
            ylim=(0.0, None) if self.show_components else None,
            xlabel=MathText(self.x_label) if last else "",
            ylabel=MathText(self.y_labels[names[0]] if len(names) == 1 else "Parameter value"),
            xscale="log" if self.log_x else "linear",
            yscale="log" if self._is_log_y(names) else "linear",
            legend=any(getattr(artist, "label", None) is not None for artist in artists),
        )

    def _is_log_y(self, names) -> bool:
        return not self.show_components and any(name in self.log_y for name in names)

    def _points(self, folder: Path, axes: list[Sequence[str]]) -> dict[str, Points]:
        """Write the table once and return the points of each parameter on the *axes*.

        A value without a place on a logarithmic axis stays in the table and is not drawn.
        """
        names = [name for group in axes for name in group]
        rows = sorted(self._rows, key=lambda row: self._x_value(row, self.x_key))
        extra = {}
        x_name = _x_param_name(self.x_key)
        if x_name is not None:
            values = np.array([row.values.get(x_name, np.nan) for row in rows], dtype=float)
            errors = np.array([row.errors.get(x_name, np.nan) for row in rows], dtype=float)
            _, errors = self._apply_x_transform(values, errors)
            if _has_errors(errors):
                extra["x_error"] = errors
        x_values = np.array([self._x_value(row, self.x_key) for row in rows], dtype=float)
        x_values, _ = self._apply_x_transform(x_values, None)
        for name in names:
            group = next(group for group in axes if name in group)
            placed = np.ones(len(rows), dtype=bool)
            if self.log_x:
                placed &= ~(x_values <= 0)
            if self._is_log_y(group):
                placed &= ~(self._series_y_arrays(rows, name)[0] <= 0)
            if not placed.all():
                extra[f"drawn_{name}"] = np.where(placed, 1.0, np.nan)
        excluded = np.array([not row.include_in_trend for row in rows])
        if excluded.any():
            extra["excluded"] = excluded
        file = f"{folder.stem}.dat"
        columns = self._write_gle_data_file(folder / file, extra_columns=extra)
        added = dict(zip(extra, columns[len(columns) - len(extra) :], strict=True))
        points = {}
        for index, name in enumerate(names):
            value, error = self._gle_effective_columns_for_param(name)
            single = self.plot_mode == "Subplots" or len(names) == 1
            points[name] = Points(
                file,
                columns[self._gle_effective_x_column(self.x_key) - 1],
                columns[value - 1],
                columns[error - 1] if _has_errors(self._series_y_arrays(rows, name)[1]) else None,
                added.get("x_error"),
                color=(self.phase_color or "black") if single else series_color(index),
                size=5.0,
                gray=added.get("excluded"),
                needs=added.get(f"drawn_{name}"),
                label=None if single else MathText(self.legend_labels[name]),
            )
        return points

    def _curves(self, folder: Path, names) -> dict[str, list[Stack | Curve]]:
        """Write each fitted range of the plotted parameters and return what draws it."""
        sampled = {name: self._sampled_fit_curves(name, self.x_key) for name in names}
        components = {}
        for name, curves in sampled.items():
            for number, xs, _ in curves:
                self.check_cancelled()
                bands = self.component_bands(name, number, xs) if self.show_components else []
                tokens = _column_names(["x", "fit", *(band.name for band in bands)])[2:]
                components[name, number] = {
                    token: band.upper - band.lower
                    for token, band in zip(tokens, bands, strict=True)
                }
        files = self._write_fit_files(
            folder / f"{folder.stem}.fit", self.x_key, names, components=components
        )
        single = self.plot_mode == "Subplots" or len(names) == 1
        artists = {}
        for index, name in enumerate(names):
            total = len(sampled[name])
            artists[name] = []
            for order, (number, *_) in enumerate(sampled[name]):
                file = files[name, number].name
                stacked = tuple(components[name, number])
                if stacked:
                    colors = tuple(
                        COMPONENT_COLORS[i % len(COMPONENT_COLORS)] for i in range(len(stacked))
                    )
                    artists[name].append(Stack(file, "x", stacked, colors))
                label = fit_overlay_label(self.legend_labels[name], order, total)
                artists[name].append(
                    Curve(
                        file,
                        "x",
                        "fit",
                        fit_overlay_color(order) if single else series_color(index),
                        label=MathText(label) if single and total > 1 else None,
                    )
                )
        return artists

    @staticmethod
    def _phase_artists(phase: PhaseDecoration) -> list[Span | Guide]:
        artists = [Span(*phase.range, phase.color)]
        for boundary in filter(None, (phase.lower, phase.upper)):
            estimate, half_gap = boundary
            artists += [
                Guide("x", estimate, phase.color, "--", 1.2),
                Span(estimate - half_gap, estimate + half_gap, phase.color, 0.08),
            ]
        return artists
