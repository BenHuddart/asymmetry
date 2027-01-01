"""Captured global-fit data and shared export table writers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from asymmetry.core.fitting.axis_transforms import AxisTransform
from asymmetry.core.fitting.curve_record import (
    cross_group_record,
    cross_group_statistics,
    fitted_range_text,
    trend_record,
)
from asymmetry.core.fitting.fit_log import FitLog
from asymmetry.core.fitting.parameter_models import (
    CrossGroupFitResult,
    ParameterGroupData,
    evaluate_parameter_model_fit,
)
from asymmetry.gui.tasks import TaskCancelledError
from asymmetry.gui.utils.curve_records import write_curve_record
from asymmetry.gui.utils.formatting import (
    fitted_axis_label,
    fitted_observable_label,
    resolve_model_param_info,
    resolve_width_context_param_info,
    split_axis_label,
)
from asymmetry.gui.utils.parameter_export_data import (
    _PARAMETER_FIT_CURVE_SAMPLE_COUNT,
    _column_names,
)
from asymmetry.gui.utils.plot_export import (
    dedup_export_token,
    safe_file_token,
)
from asymmetry.gui.utils.recipe_export import write_comment, write_export_version

__all__ = ["GlobalExportData", "ParameterGroupData", "resolve_model_param_info"]

#: Acquisition coordinates have italic symbols in GLE; other labels are plain text.
GLE_AXIS_LABELS = {"B (G)": "{\\it B} (G)", "T (K)": "{\\it T} (K)"}


def scan_samples(x_min: float, x_max: float, scan_key: str, count: int) -> np.ndarray:
    """Sample a fit curve along its scan axis, geometrically over positive fields."""
    if scan_key == "field" and x_min > 0.0 and x_max > 0.0:
        return np.geomspace(x_min, x_max, count)
    return np.linspace(x_min, x_max, count)


def _producer(result: CrossGroupFitResult) -> str:
    return FitLog.producer_line(result.producing_version, result.computation_revision)


def _error_or_nan(error: float | None) -> float:
    return float(error) if error is not None and np.isfinite(error) and error >= 0 else np.nan


@dataclass(frozen=True)
class GlobalExportData:
    cancelled: Callable[[], bool] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )

    def check_cancelled(self):
        if self.cancelled is not None and self.cancelled():
            raise TaskCancelledError

    _groups: Any
    #: From every fitted group, as in the window, even when only some are exported.
    _width_contexts: Any
    _result: Any
    _model: Any
    _curve_cache: Any
    _parameter_name: Any
    _x_key: str
    _x_label_override: str
    #: The transforms the fit was made through; ``None`` if they were not recorded.
    _axis_transforms: tuple[AxisTransform, AxisTransform] | None
    _group_variable_label_override: str
    _local_model_fits: Any
    _fit_x_min: float
    _fit_x_max: float
    #: The windows that were fitted together; they replace the two bounds.
    _fit_windows: list[tuple[float, float]] | None

    def _write_local_parameter_fit_files(
        self,
        gle_path: Path,
        names: list[str],
    ) -> dict[str, Path]:
        fit_files: dict[str, Path] = {}
        used: set[str] = set()
        for pname in names:
            self.check_cancelled()
            fit = self._local_model_fits.get(pname)
            if fit is None or not fit.active or fit.x_key != self._local_group_x_key():
                continue

            curves = evaluate_parameter_model_fit(fit, num_points=200)
            if not curves:
                continue

            token = dedup_export_token(self._safe_data_name(pname), used)
            fit_path = gle_path.with_name(f"{gle_path.stem}_local_{token}.fit")
            info = resolve_model_param_info(self._model, pname)
            with open(fit_path, "w", encoding="utf-8") as f:
                write_comment(f, " Local parameter model fit curve")
                write_export_version(f)
                write_comment(f, f" parameter: {info.plain_label()}")
                write_comment(f, f" x-axis: {self._group_axis_label()}")
                unit = split_axis_label(self._group_axis_label())[1]
                for fit_range in fit.ranges:
                    if fit_range.result is not None and fit_range.result.success:
                        write_curve_record(f, trend_record(fit_range, fit_range.result, unit))
                write_comment(f, " columns: x y")
                for cidx, curve in enumerate(curves):
                    self.check_cancelled()
                    if cidx > 0:
                        f.write("nan nan\n")
                    for xv, yv in zip(curve.x, curve.y, strict=True):
                        self.check_cancelled()
                        f.write(f"{float(xv):.10g} {float(yv):.10g}\n")

            fit_files[pname] = fit_path

        return fit_files

    def _write_local_parameter_data_file(
        self, gle_path: Path, names: list[str], *, undrawn: Mapping[str, set[str]] | None = None
    ) -> tuple[Path, dict[str, tuple[int, ...]], tuple[str, ...]]:
        """Write one row per group; return each parameter's one-based columns and every name.

        A figure passes the ids of the groups it leaves ``undrawn`` for each parameter. They
        are ``nan`` in a ``drawn_<name>`` column, and the header names columns by single words.
        """
        data_path = gle_path.with_name(f"{gle_path.stem}_local_parameters.dat")
        result = self._result

        headers = [self._group_axis_label()]
        col_map: dict[str, tuple[int, ...]] = {}
        global_values: list[float] = []

        def add_columns(name: str) -> tuple[int, int]:
            info = resolve_model_param_info(self._model, name)
            unit = f" ({info.unit})" if info.unit else ""
            headers.extend([f"{name}{unit}", f"err_{name}{unit}"])
            return len(headers) - 1, len(headers)

        for name in names:
            col_map[name] = add_columns(name)
        for parameter in result.global_parameters:
            add_columns(parameter.name)
            error = result.global_uncertainties.get(parameter.name)
            global_values.extend([float(parameter.value), _error_or_nan(error)])
        headers.append("group")
        left_out = {name: ids for name, ids in (undrawn or {}).items() if ids}
        for name in left_out:
            headers.append(f"drawn_{name}")
            col_map[headers[-1]] = (len(headers),)
        columns = _column_names(headers)

        groups = sorted(
            (group for group in self._groups if group.group_id in result.local_parameters),
            key=lambda group: float(group.group_variable_value),
        )
        with open(data_path, "w", encoding="utf-8") as f:
            write_comment(f, " Local parameter trends")
            write_export_version(f)
            write_comment(f, f" {_producer(result)}")
            for line in self._global_parameter_table_lines(result, model=self._model):
                write_comment(f, line)
            write_comment(f)
            write_comment(f, f" columns: {' '.join(headers if undrawn is None else columns)}")
            write_comment(f, " Column map:")
            for column, header in enumerate(headers, start=1):
                write_comment(f, f"   c{column:>2} = {header}")
            write_comment(f, " Groups:")
            for number, group in enumerate(groups, start=1):
                write_comment(f, f"   group {number} = {group.group_name or group.group_id}")

            for number, group in enumerate(groups, start=1):
                self.check_cancelled()
                local = result.local_parameters[group.group_id]
                errors = result.local_uncertainties.get(group.group_id, {})
                row = [float(group.group_variable_value)]
                for name in names:
                    present = name in local
                    row.append(float(local[name].value) if present else np.nan)
                    row.append(_error_or_nan(errors.get(name)) if present else np.nan)
                drawn = (np.nan if group.group_id in ids else 1 for ids in left_out.values())
                values = (*row, *global_values, number, *drawn)
                f.write(" ".join(f"{v:.10g}" for v in values) + "\n")

        return data_path, col_map, columns

    def _write_fit_subplot_files(
        self, gle_path: Path, *, components: Mapping[str, Mapping[str, np.ndarray]] | None = None
    ) -> dict[str, dict[str, object]]:
        """Write each group's data and fit files, adding its named ``components`` to the fit."""
        written: dict[str, dict[str, object]] = {}
        header_lines = self._fit_metadata_header_lines()
        quality_lines = self._fit_quality_lines()
        x_axis_label, x_unit = self._scan_axis()
        fitted_range = fitted_range_text(
            self._fit_windows or [(self._fit_x_min, self._fit_x_max)], x_unit
        )
        axis_lines = [f" x-axis: {x_axis_label}"]
        if self._axis_transforms is None:
            axis_lines.append(" axis transforms: not recorded")
        used: set[str] = set()
        for group in self._groups:
            self.check_cancelled()
            token = dedup_export_token(
                self._safe_file_token(group.group_name or group.group_id), used
            )
            data_path = gle_path.with_name(f"{gle_path.stem}_{token}_data.dat")
            fit_path = gle_path.with_name(f"{gle_path.stem}_{token}_fit.fit")
            group_label = str(group.group_name or group.group_id)

            x = np.asarray(group.x, dtype=float)
            y = np.asarray(group.y, dtype=float)
            yerr = np.asarray(group.yerr, dtype=float)
            if yerr.shape != y.shape:
                yerr = np.full_like(y, np.nan, dtype=float)

            mask = np.isfinite(x) & np.isfinite(y)
            x = x[mask]
            y = y[mask]
            yerr = yerr[mask] if yerr.size else np.full_like(y, np.nan, dtype=float)
            if x.size == 0:
                continue
            order = np.argsort(x)
            x = x[order]
            y = y[order]
            yerr = yerr[order]

            with open(data_path, "w", encoding="utf-8") as f:
                write_comment(f, " Cross-group fit data")
                write_export_version(f)
                write_comment(f, f" group: {group_label}")
                for line in header_lines:
                    self.check_cancelled()
                    write_comment(f, line)
                for line in axis_lines:
                    write_comment(f, line)
                write_comment(f, " columns: x y yerr")
                for xv, yv, ev in zip(x, y, yerr, strict=True):
                    self.check_cancelled()
                    ev_out = ev if np.isfinite(ev) and ev > 0 else np.nan
                    f.write(f"{xv:.10g} {yv:.10g} {ev_out:.10g}\n")

            sampled = self._sample_group_fit_curve(group)
            fit_written = False
            if sampled is not None:
                curves = dict(zip(("x", "y"), sampled, strict=True))
                curves |= (components or {}).get(group.group_id, {})
                with open(fit_path, "w", encoding="utf-8") as f:
                    write_comment(f, " Cross-group fit model curve")
                    write_export_version(f)
                    write_comment(f, f" group: {group_label}")
                    write_curve_record(
                        f,
                        cross_group_record(
                            self._result, self._model, group.group_id, fit_range=fitted_range
                        ),
                    )
                    for line in quality_lines:
                        write_comment(f, line)
                    for line in axis_lines:
                        write_comment(f, line)
                    write_comment(f, f" columns: {' '.join(curves)}")
                    for values in zip(*curves.values(), strict=True):
                        self.check_cancelled()
                        f.write(" ".join(f"{value:.10g}" for value in values) + "\n")
                fit_written = True

            written[group.group_id] = {
                "data_path": data_path,
                "fit_path": fit_path,
                "has_fit": fit_written,
                "has_err": bool(np.any(np.isfinite(yerr) & (yerr > 0))),
            }

        return written

    def _fit_metadata_header_lines(self) -> list[str]:
        """Return shared provenance lines for GLE fit-subplot exports.

        Mirrors the comprehensive local-parameter export header so the fit-data
        and model-curve files record *which* model was fitted, the values (and
        uncertainties) of the shared global parameters, and the fit quality —
        not just bare ``x y yerr`` columns.
        """
        lines: list[str] = []
        if self._model is not None:
            try:
                formula = self._model.formula_string()
            except Exception:
                formula = ""
            if formula:
                lines.append(f" model: {formula}")

        result = self._result
        if result is not None:
            lines.extend(self._global_parameter_table_lines(result, model=self._model))
            lines.append(f" {_producer(result)}")
            lines.extend(f" {line}" for line in cross_group_statistics(result))
        return [*lines, *self._fit_quality_lines()]

    def _fit_quality_lines(self) -> list[str]:
        """Return the joint fit's weighting, per-group shares and correlations."""
        lines: list[str] = []
        result = self._result
        if result is not None:
            lines.append(f" error_mode: {result.error_mode}")
            if result.column_error_floor_applied is not None:
                lines.append(f" column_error_floor_applied: {result.column_error_floor_applied}")
            lines.append(f" uses_effective_variance: {result.uses_effective_variance}")
            for group, source in sorted(result.column_error_sources.items()):
                lines.append(f" column_error_source[{group}]: {source.value}")
            if result.n_points:
                lines.append(f" n_points: {int(result.n_points)}")
            if result.per_group_chi_squared:
                lines.append(" Per-group contributions to the statistic:")
                for gid in sorted(result.per_group_chi_squared):
                    chi = result.per_group_chi_squared[gid]
                    npts = result.per_group_n_points.get(gid)
                    npts_txt = f" (n={int(npts)})" if npts is not None else ""
                    lines.append(f"   {gid}: {float(chi):.8g}{npts_txt}")
            if result.global_correlations is not None:
                names, matrix = result.global_correlations
                lines.append(" Global parameter correlations:")
                lines.append("   " + " ".join(str(n) for n in names))
                for i, name in enumerate(names):
                    row = matrix[i] if i < len(matrix) else []
                    row_txt = " ".join(f"{float(v):+.3f}" for v in row)
                    lines.append(f"   {name}: {row_txt}")
        return lines

    @staticmethod
    def _global_parameter_table_lines(result, model=None) -> list[str]:
        """Return the ``Global parameter table`` provenance lines for a result.

        Shared by the fit-subplot and local-parameter exports so the global /
        fixed parameter formatting (units, precision, ``nan`` sentinel, ``[fixed]``
        flag) stays identical across both. Lines omit the leading ``!``.
        """
        lines: list[str] = []
        if not (len(result.global_parameters) or len(result.fixed_parameters)):
            return lines
        lines.append(" Global parameter table:")
        lines.append("   Parameter                     Value                Uncertainty")
        for p in result.global_parameters:
            info = resolve_model_param_info(model, p.name)
            unit = f" ({info.unit})" if info.unit else ""
            err = result.global_uncertainties.get(p.name)
            err_text = "nan"
            if err is not None and np.isfinite(err):
                err_text = f"{float(err):.10g}"
            lines.append(f"   {p.name}{unit:<24} {float(p.value):>16.10g} {err_text:>24}")
        for p in result.fixed_parameters:
            info = resolve_model_param_info(model, p.name)
            unit = f" ({info.unit})" if info.unit else ""
            lines.append(f"   {p.name}{unit} [fixed] = {float(p.value):.10g}")
        return lines

    def _sample_group_fit_curve(
        self, group: ParameterGroupData
    ) -> tuple[np.ndarray, np.ndarray] | None:
        # Reuse the warm curve cache when present (post-display it always is);
        # only fall back to an inline evaluation when the cache is cold.
        cached = self._cached_group_total_curve(group.group_id)
        if cached is not None:
            return cached
        if self._model is None:
            return None
        kwargs = self._model_kwargs_for_group(group.group_id)
        if not kwargs:
            return None

        xx = np.asarray(group.x, dtype=float)
        finite_x = xx[np.isfinite(xx)]
        if finite_x.size < 2:
            return None

        xx = np.sort(finite_x)
        if (
            np.isfinite(self._fit_x_min)
            and np.isfinite(self._fit_x_max)
            and self._fit_x_max > self._fit_x_min
        ):
            mask = (xx >= self._fit_x_min) & (xx <= self._fit_x_max)
            xx = xx[mask]
        if xx.size < 2:
            return None

        x_min = float(np.nanmin(xx))
        x_max = float(np.nanmax(xx))
        xs = scan_samples(x_min, x_max, self._x_key, _PARAMETER_FIT_CURVE_SAMPLE_COUNT)
        try:
            ys = np.asarray(self._model.function(xs, **kwargs), dtype=float)
        except KeyError:
            return None
        mask = np.isfinite(xs) & np.isfinite(ys)
        if not np.any(mask):
            return None
        return xs[mask], ys[mask]

    def _cached_group_total_curve(self, group_id: str) -> tuple[np.ndarray, np.ndarray] | None:
        """Return a group's cached total ``(xx, yy)`` curve, or ``None`` if cold.

        The total fit curve is identical across both components flags, so either
        cache entry serves the GLE export. Returns ``None`` when neither flag has
        been computed yet (cold cache) or the entry carries an error.
        """
        for flag in (False, True):
            entry = self._curve_cache.get(flag)
            if not entry:
                continue
            curve = entry.get(group_id)
            if isinstance(curve, dict) and "error" not in curve and curve.get("xx") is not None:
                return curve["xx"], curve["yy"]
        return None

    def _model_kwargs_for_group(self, group_id: str) -> dict[str, float]:
        if self._result is None:
            return {}
        return self._model_kwargs(self._result, self._model, group_id)

    @staticmethod
    def _model_kwargs(result, model, group_id: str) -> dict[str, float]:
        """Build a group's model kwargs (global + fixed + local, defaults-filled).

        Pure — takes ``result``/``model`` explicitly so it is safe to call from
        the off-thread fit-curve worker as well as the GUI thread.
        """
        kwargs = {p.name: p.value for p in result.global_parameters}
        for p in result.fixed_parameters:
            kwargs[p.name] = p.value
        local = result.local_parameters.get(group_id)
        if local is not None:
            for p in local:
                kwargs[p.name] = p.value
        # Backward-compatible restore support: older saved cross-group states may
        # miss newer model parameters (e.g. D_perp). Fill from model defaults.
        missing = [name for name in getattr(model, "param_names", []) if name not in kwargs]
        defaults = getattr(model, "param_defaults", {})
        for name in missing:
            if isinstance(defaults, dict) and name in defaults:
                kwargs[name] = float(defaults[name])
        return kwargs

    def _safe_file_token(self, value: str) -> str:
        return safe_file_token(value, fallback="group")

    def _safe_data_name(self, value: str) -> str:
        # Unlike filename tokens, data names feed gleplot ``data_name=``
        # identifiers: keep the historical strictness (no hyphens, lowercase).
        return safe_file_token(str(value).replace("-", "_"), fallback="series").lower()

    def _local_group_x_key(self) -> str:
        if self._x_key == "field":
            return "temperature"
        if self._x_key == "temperature":
            return "field"
        return "run"

    def _group_axis_label(self) -> str:
        """Name the displayed group variable, which need not be the other coordinate."""
        return self._group_variable_label_override or {
            "field": "T (K)",
            "temperature": "B (G)",
        }.get(self._x_key, "Group variable")

    def _scan_axis(self) -> tuple[str, str]:
        """Return the label and unit of the fitted x coordinate."""
        label = self._x_label_override or {
            "field": "B (G)",
            "temperature": "T (K)",
            "run": "Run Number",
        }.get(self._x_key, "x")
        if self._axis_transforms is None:
            return label, ""
        return fitted_axis_label(label, self._axis_transforms[0])

    def _parameter_label_gle(self, name: str | None, *, model_param: bool = True) -> str:
        if not name:
            return "y"
        if model_param:
            return resolve_model_param_info(self._model, name).gle_label()
        info = resolve_width_context_param_info(name, self._width_contexts)
        return fitted_observable_label(info, self._axis_transforms, info.gle_label())
