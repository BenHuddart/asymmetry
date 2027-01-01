"""The main plot as a figure folder: its data files and the artists that draw them."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from asymmetry.figure_export import (
    Axes,
    Band,
    Curve,
    Figure,
    Guide,
    MathText,
    Note,
    Points,
)
from asymmetry.gui.styles import tokens
from asymmetry.gui.styles.plots import EXTRA_FIT_COLORS
from asymmetry.gui.utils.connector_geometry import ConnectorGeometry
from asymmetry.gui.utils.plot_export import dedup_export_token, safe_file_token
from asymmetry.gui.utils.plot_export_data import (
    PROJECTION_SUFFIXES,
    PlotExportData,
    fit_sidecar_stems,
)


def _tidy_limits(limits: tuple[float, float]) -> tuple[float, float]:
    """Round axis limits to a ten-thousandth of their span, so the script reads well."""
    span = abs(limits[1] - limits[0])
    digits = 4 - math.floor(math.log10(span))
    return round(limits[0], digits), round(limits[1], digits)


def _drawn_offset(payload: dict) -> float:
    """Return a trace's waterfall offset to six figures, for its data, fit and zero line alike."""
    return float(f"{payload.get('waterfall_offset', 0.0):.6g}")


@dataclass(frozen=True)
class PlotFigurePanel:
    """One subplot as drawn. Labels are Asymmetry's own; the title can hold text from a file."""

    axis_key: str | None
    payloads: list[dict]
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    yscale: str
    xlabel: str
    ylabel: str
    title: str
    annotations: list[dict]


@dataclass(frozen=True)
class PlotFigure(PlotExportData):
    panels: tuple[PlotFigurePanel, ...] = ()
    size: tuple[float, float] = (6.0, 4.2)
    connect_points: bool = False

    def build(self, folder: Path, *, cancelled: Callable[[], bool]) -> Figure:
        """Write the data files of every panel to *folder* and return the figure."""
        return replace(self, cancelled=cancelled)._figure(folder)

    def _figure(self, folder: Path) -> Figure:
        used: set[str] = set()
        runs = [{payload["run_number"] for payload in panel.payloads} for panel in self.panels]
        # Detector groups have a subplot each, named by its title; other views name runs by colour.
        by_color = any(len(panel.payloads) > 1 for panel in self.panels) or (
            len(set().union(*runs)) > 1 and not any(panel.title for panel in self.panels)
        )
        axes = []
        for index, panel in enumerate(self.panels):
            several_fits = any(len(payload["fits"]) > 1 for payload in panel.payloads)
            legend = several_fits or (by_color and (index == 0 or runs[index] != runs[0]))
            artists = []
            for payload in panel.payloads:
                artists += self._series(folder, panel, payload, by_color, legend, used)
            artists += self._zero_lines(panel)
            artists += [
                Note(note["x"], note["y"], MathText(note["text"])) for note in panel.annotations
            ]
            axes.append(
                Axes(
                    tuple(artists),
                    _tidy_limits(panel.xlim),
                    panel.ylim if panel.yscale == "log" else _tidy_limits(panel.ylim),
                    xlabel=MathText(panel.xlabel),
                    ylabel=MathText(panel.ylabel),
                    title=panel.title,
                    yscale=panel.yscale,
                    legend=legend,
                )
            )
        return Figure(tuple(axes), self.size)

    @staticmethod
    def _zero_lines(panel: PlotFigurePanel) -> list[Guide]:
        """Return a line at zero, and at the shifted zero of each stacked time-domain trace."""
        if panel.yscale == "log":
            return []
        shifted = {
            _drawn_offset(payload)
            for payload in panel.payloads
            if payload["domain"] == "time" and "waterfall_offset" in payload
        }
        return [Guide("y", at, tokens.PLOT_ZERO_LINE) for at in sorted({0.0} | shifted)]

    def _series(
        self, folder, panel, payload, by_color, legend, used
    ) -> list[Points | Curve | Band]:
        """Write one dataset and its shown fits, and return what draws them."""
        suffix = PROJECTION_SUFFIXES.get(panel.axis_key, "main")
        text = payload["label"].encode("ascii", "ignore").decode("ascii")
        # A letter first and a bounded length keep the name usable on every disk.
        name = safe_file_token(text, f"run_{payload['run_number']}").lower()[:80]
        name = f"run_{name}" if name[0].isdigit() else name
        stem = dedup_export_token(f"{name}_{suffix}", used)
        style = payload["style"]
        color = style.color if by_color else "black"
        offset = _drawn_offset(payload)
        label = payload["label"] if legend else None
        extra = {} if payload["domain"] == "frequency" else self._bin_columns(payload)
        file = f"{stem}.dat"
        x, y, error, *_ = self._write_data_file(
            folder / file,
            payload,
            label_text=payload["label"],
            axis_key=panel.axis_key,
            bake_waterfall_offset=False,
            extra_columns=extra,
        )
        errors = payload["data"]["err"]
        has_errors = errors is not None and bool(np.any(np.isfinite(errors) & (errors > 0)))
        needs = error if errors is not None and not np.all(np.isfinite(errors)) else None
        if payload["domain"] == "frequency":
            artists = [
                Curve(
                    file,
                    x,
                    y,
                    color,
                    style.line,
                    1.2,
                    offset,
                    label,
                    needs,
                )
            ]
            if has_errors:
                artists.insert(0, Band(file, x, y, error, color, offset=offset, needs=needs))
        else:
            artists = [
                Points(
                    file,
                    x,
                    y,
                    error if has_errors else None,
                    color=color,
                    marker="o" if style.marker == "." else style.marker,
                    filled=not style.open,
                    offset=offset,
                    gray="low_count" if "low_count" in extra else None,
                    segment="segment" if "segment" in extra else None,
                    needs=needs,
                    label=label,
                )
            ]
        for order, (fit_stem, fit) in enumerate(fit_sidecar_stems(stem, payload["fits"])):
            file = f"{fit_stem}.fit"
            x, y = self._write_fit_file(
                folder / file,
                payload,
                fit,
                axis_key=panel.axis_key,
                bake_waterfall_offset=False,
                extra_columns={},
            )
            if order:
                fit_color = EXTRA_FIT_COLORS[order % len(EXTRA_FIT_COLORS)]
            else:
                fit_color = color if by_color else "red"
            fit_label = f"{payload['label']}: {fit['label']}" if by_color else fit["label"]
            # The first fit of an overlay shares its trace's colour, so the trace names both.
            shown = legend and (order > 0 or not by_color)
            artists.append(
                Curve(
                    file,
                    x,
                    y,
                    fit_color,
                    style.line,
                    offset=offset,
                    label=fit_label if shown else None,
                )
            )
        return artists

    def _bin_columns(self, payload: dict) -> dict[str, np.ndarray]:
        """Return the columns that say which bins are grey and which are joined by lines."""
        data = payload["data"]
        time, values = np.asarray(data["t"]), np.asarray(data["y"])
        error = np.zeros_like(values) if data["err"] is None else np.asarray(data["err"])
        finite = np.isfinite(time) & np.isfinite(values) & np.isfinite(error)
        low = payload["low_count"] & finite
        # The plot colours the low-count bins of a trace that has no others.
        low &= bool(np.any(finite & ~low))
        columns = {"low_count": low.astype(int)} if low.any() else {}
        if self.connect_points:
            segment = np.full(time.size, -1)
            for mask in (~low, low):
                geometry = ConnectorGeometry(time, values, error, mask)
                segment[geometry.indices] = geometry.spans + segment.max(initial=-1) + 1
            columns["segment"] = segment
        return columns
