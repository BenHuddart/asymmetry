"""What the GLE and figure exports of a global parameter fit both capture."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from asymmetry.gui.utils.global_export_data import GlobalExportData


@dataclass(frozen=True)
class GlobalSnapshot(GlobalExportData):
    share_x: bool
    aspect: float
    show_components: bool
    fit_log_x: bool
    fit_log_y: bool
    local_log_x: bool
    local_plot_mode: str
    selected_local: tuple[str, ...]
    _local_param_log_y: frozenset[str]
    _plot_annotations: Any
    _local_plot_annotations: Any
    _suppressed_group_label_tags: frozenset[str]

    @cached_property
    def sampled_groups(self):
        curves = {}
        for group in self._groups:
            self.check_cancelled()
            curves[group.group_id] = GlobalExportData._sample_group_fit_curve(self, group)
        return curves

    def _sample_group_fit_curve(self, group):
        return self.sampled_groups[group.group_id]

    def local_traces(self) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
        """Return every local parameter's name, group variable, values and errors, in order."""
        local_param_names = sorted(
            {p.name for pset in self._result.local_parameters.values() for p in pset}
        )
        traces: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        for pname in local_param_names:
            xs: list[float] = []
            ys: list[float] = []
            es: list[float] = []
            for group in self._groups:
                pset = self._result.local_parameters.get(group.group_id)
                if pset is None or pname not in pset:
                    continue
                xs.append(float(group.group_variable_value))
                ys.append(float(pset[pname].value))
                err = self._result.local_uncertainties.get(group.group_id, {}).get(pname)
                es.append(
                    float(err) if err is not None and np.isfinite(err) and err >= 0 else np.nan
                )
            if not xs:
                continue
            x_arr = np.asarray(xs, dtype=float)
            y_arr = np.asarray(ys, dtype=float)
            e_arr = np.asarray(es, dtype=float)
            order = np.argsort(x_arr)
            traces.append((pname, x_arr[order], y_arr[order], e_arr[order]))
        return traces
