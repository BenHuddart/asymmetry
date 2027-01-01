"""The fits and local parameters of a global parameter fit as figure folders."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from asymmetry.core.fitting.component_stack import stack_components
from asymmetry.figure_export import Axes, Curve, Figure, MathText, Note, Points, Stack
from asymmetry.gui.styles.plots import COMPONENT_COLORS
from asymmetry.gui.utils.global_snapshot import GlobalSnapshot
from asymmetry.gui.utils.parameter_export_data import _column_names
from asymmetry.gui.utils.trend_snapshot import series_color

#: Height of a group's axes, and the room for labels beside, below and above them, in inches.
_AXES_HEIGHT, _SIDE, _BELOW, _TITLE, _GAP = 2.4, 0.85, 0.6, 0.35, 0.1


@dataclass(frozen=True)
class GlobalFigure(GlobalSnapshot):
    """Labels are as on screen; ``group_labels`` are placed as fractions of each group's axes."""

    fit_x_label: str
    fit_y_label: str
    local_x_label: str
    local_labels: dict[str, str]
    group_labels: dict[str, tuple[float, float, str]]

    def build_fits(self, folder: Path, *, cancelled: Callable[[], bool]) -> Figure:
        """Write each group's data and curve to *folder* and return the figure of the fits."""
        return replace(self, cancelled=cancelled)._fits(folder)

    def build_local(self, folder: Path, *, cancelled: Callable[[], bool]) -> Figure:
        """Write the table and curves to *folder* and return the local-parameter figure."""
        return replace(self, cancelled=cancelled)._local(folder)

    def _fits(self, folder: Path) -> Figure:
        components = {group.group_id: self._components(group) for group in self._groups}
        files = self._write_fit_subplot_files(
            folder / f"{folder.stem}.dat",
            components={
                group: {
                    token: upper - lower
                    for token, (_, lower, upper) in zip(
                        _column_names(["x", "y", *(name for name, *_ in stacked)])[2:],
                        stacked,
                        strict=True,
                    )
                }
                for group, stacked in components.items()
            },
        )
        panels = []
        named: set[str] = set()
        for number, group in enumerate(self._groups, start=1):
            stacked = components[group.group_id] if group.group_id in files else []
            names = tuple(name for name, *_ in stacked)
            panels.append(
                self._group_axes(
                    group,
                    files.get(group.group_id),
                    names,
                    legend=bool(set(names) - named),
                    last=number == len(self._groups),
                )
            )
            named.update(names)
        count = len(panels)
        if self.share_x:
            height = count * _AXES_HEIGHT + (count - 1) * _GAP + _BELOW
        else:
            height = count * (_AXES_HEIGHT + _BELOW + _TITLE)
        size = (round(self.aspect * _AXES_HEIGHT + _SIDE, 2), round(height, 2))
        return Figure(tuple(panels), size, self.share_x)

    def _components(self, group) -> list[tuple[str, np.ndarray, np.ndarray]]:
        sampled = self._sample_group_fit_curve(group)
        if not self.show_components or self._model is None or sampled is None:
            return []
        kwargs = self._model_kwargs_for_group(group.group_id)
        return stack_components(
            self._model.evaluate_components(sampled[0], additive_only=True, **kwargs)
        )

    def _group_axes(
        self,
        group,
        files: dict[str, Any] | None,
        names: tuple[str, ...],
        *,
        legend: bool,
        last: bool,
    ) -> Axes:
        artists: list[Curve | Note | Points | Stack] = []
        if files is not None:
            if files["has_fit"]:
                file = files["fit_path"].name
                if names:
                    colors = tuple(
                        COMPONENT_COLORS[i % len(COMPONENT_COLORS)] for i in range(len(names))
                    )
                    columns = _column_names(["x", "y", *names])[2:]
                    artists.append(Stack(file, "x", columns, colors, names if legend else None))
                artists.append(Curve(file, "x", "y"))
            else:
                artists.append(Note(0.02, 0.05, "Fit curve unavailable", in_axes=True))
            artists.append(
                Points(files["data_path"].name, "x", "y", "yerr" if files["has_err"] else None)
            )
        if self.share_x and group.group_id in self.group_labels:
            x, y, text = self.group_labels[group.group_id]
            artists.append(Note(x, y, MathText(text), in_axes=True, valign="top"))
        artists += self._notes(self._plot_annotations, {group.group_id})
        return Axes(
            tuple(artists),
            xlabel=MathText(self.fit_x_label) if last or not self.share_x else "",
            ylabel=MathText(self.fit_y_label),
            title="" if self.share_x else group.group_name,
            xscale="log" if self.fit_log_x else "linear",
            yscale="log" if self.fit_log_y and not self.show_components else "linear",
            legend=legend,
        )

    def _local(self, folder: Path) -> Figure:
        traces = self.local_traces()
        every_name = [name for name, *_ in traces]
        if self.selected_local:
            traces = [trace for trace in traces if trace[0] in self.selected_local]
        names = [name for name, *_ in traces]
        path = folder / f"{folder.stem}.dat"
        separate = self.local_plot_mode == "Subplots" or len(names) == 1
        # Three or more parameters on one axis are never logarithmic, as on screen.
        log_y = self._local_param_log_y if separate or len(names) == 2 else frozenset()
        data_path, pairs, columns = self._write_local_parameter_data_file(
            path,
            every_name,
            undrawn={name: self._off_log_axes(name, name in log_y) for name in names},
        )
        fits = self._write_local_parameter_fit_files(path, names)
        artists = {}
        for index, (name, _, _, errors) in enumerate(traces):
            value, error = (columns[number - 1] for number in pairs[name])
            color = "black" if separate else series_color(index)
            artists[name] = [
                Points(
                    data_path.name,
                    columns[0],
                    value,
                    error if np.any(errors > 0) else None,
                    color=color,
                    size=5.0,
                    needs=pairs.get(f"drawn_{name}") and columns[pairs[f"drawn_{name}"][0] - 1],
                    label=None if separate else MathText(self.local_labels[name]),
                )
            ]
            if name in fits:
                line = "red" if separate else color
                artists[name].insert(0, Curve(fits[name].name, "x", "y", line))
        if separate:
            panels = [
                self._local_axes(
                    [name],
                    artists,
                    {"main"} if len(names) == 1 else {name},
                    name == names[-1],
                )
                for name in names
            ]
        elif len(names) == 2:
            left, right = names
            twin = self._local_axes([right], artists, {right})
            panels = [replace(self._local_axes([left], artists, {left}), right=twin)]
        else:
            panels = [self._local_axes(names, artists, {"main"})]
        height = 2.8 * len(panels) if len(panels) > 1 else 4.5
        return Figure(tuple(panels), (7.0, round(height, 2)))

    def _off_log_axes(self, name: str, log_y: bool) -> set[str]:
        """Name the groups whose value has no place on a logarithmic axis."""
        local = self._result.local_parameters
        return {
            group.group_id
            for group in self._groups
            if name in local.get(group.group_id, ())
            and (
                (self.local_log_x and group.group_variable_value <= 0)
                or (log_y and local[group.group_id][name].value <= 0)
            )
        }

    def _local_axes(self, names, artists, tags: set[str], last: bool = True) -> Axes:
        drawn = [artist for name in names for artist in artists[name]]
        one = len(names) == 1
        return Axes(
            (*drawn, *self._notes(self._local_plot_annotations, tags)),
            xlabel=MathText(self.local_x_label) if last else "",
            ylabel=MathText(self.local_labels[names[0]] if one else "Parameter Value"),
            xscale="log" if self.local_log_x else "linear",
            yscale="log" if one and names[0] in self._local_param_log_y else "linear",
            legend=any(getattr(artist, "label", None) is not None for artist in drawn),
        )

    @staticmethod
    def _notes(annotations, tags: set[str]) -> list[Note]:
        return [
            Note(note["x"], note["y"], MathText(note["text"]))
            for note in annotations
            if note["axis_tag"] in tags and not note.get("is_group_label") and note["text"].strip()
        ]
