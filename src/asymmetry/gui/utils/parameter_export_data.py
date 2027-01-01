"""Data-only parameter export snapshots and shared table writers."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from asymmetry.core.fitting.axis_transforms import AxisTransform
from asymmetry.core.fitting.curve_record import trend_record
from asymmetry.core.fitting.fit_log import FitLog
from asymmetry.core.fitting.parameter_models import (
    ModelFitRange,
    ParameterModelFit,
    effective_range_bounds,
)
from asymmetry.core.fitting.parameters import ParamInfo, get_param_info
from asymmetry.core.fitting.sc.trend_width import TrendWidthContext
from asymmetry.core.fitting.trend_result import (
    ParameterModelFitResult,
    trend_statistic_labels,
)
from asymmetry.core.utils.angles import AngleFold, wrap_angle_deg
from asymmetry.gui.tasks import TaskCancelledError
from asymmetry.gui.utils.curve_records import write_curve_record
from asymmetry.gui.utils.formatting import (
    fitted_trend_axis_context,
    format_fit_statistic,
    resolve_fit_range_observable_info,
    resolve_model_param_info,
    resolve_row_param_info,
    split_axis_label,
    trend_coefficient_axis_unit,
)
from asymmetry.gui.utils.plot_export import dedup_export_token, safe_file_token
from asymmetry.gui.utils.recipe_export import comment_line, write_comment, write_export_version

_PARAMETER_FIT_CURVE_SAMPLE_COUNT = 800


_IDENTITY_TRANSFORM = AxisTransform.identity()


_UNSET = object()


def _safe_data_name(value: object) -> str:
    """Build a filesystem-safe stem for generated GLE data files."""
    text = "".join(ch.lower() if str(ch).isalnum() else "_" for ch in str(value))
    text = "_".join(part for part in text.split("_") if part)
    return text or "series"


def _column_names(headers: Iterable[str]) -> tuple[str, ...]:
    """Name each column by its header's words without its unit, adding a number to repeats."""
    used: set[str] = set()
    return tuple(
        dedup_export_token(
            re.sub(r"\W+", "_", re.sub(r" \([^()]*\)$", "", header)).strip("_") or "column", used
        )
        for header in headers
    )


def _normalize_x_key(value: object) -> str:
    """Normalize persisted x-axis key to an internal identifier.

    Recognises the reserved run-level axes (``field``/``temperature``/``run``),
    the first-class ``angle`` axis, the ``param:<name>`` namespace used for
    parameter-vs-parameter trending (item 1), and the ``custom:<id>`` namespace
    for data-browser custom columns. Anything else collapses to ``run``.
    """
    text = str(value or "").strip()
    if text in ("field", "temperature", "run", "angle"):
        return text
    if text.startswith("param:") and len(text) > len("param:"):
        return text
    if text.startswith("custom:") and len(text) > len("custom:"):
        return text
    return "run"


def _x_param_name(x_key: str) -> str | None:
    """Return the fitted-parameter name for a ``param:<name>`` x-key, else None."""
    if x_key.startswith("param:"):
        return x_key[len("param:") :]
    return None


@dataclass
class _FitRow:
    run_number: int
    run_label: str
    field: float
    temperature: float
    values: dict[str, float]
    errors: dict[str, float]
    combined_from: list[int] | None = None
    covariance: dict[str, dict[str, float]] | None = None
    #: Per-run data-browser custom-column values, keyed by column id
    #: (``custom:<hex>``). Stored as raw text — they are free-form and may be
    #: empty or non-numeric for some runs; coercion to a float abscissa (and the
    #: dropping of invalid points) happens lazily in :meth:`_x_value`.
    custom_values: dict[str, str] = field(default_factory=dict)
    #: Originating time-domain fit provenance, surfaced so parameter-plot exports
    #: record which model produced the values and each run's goodness of fit.
    #: ``model_name`` is the model formula/label; the χ² fields are ``None`` when
    #: the source path did not supply them (e.g. legacy projects).
    model_name: str = ""
    chi_squared: float | None = None
    reduced_chi_squared: float | None = None
    #: ``batch_id``/``trend_member_key`` identify the
    #: FitSlot this row's include-toggle writes; ``include_in_trend`` is the
    #: current gate; ``quality_flags`` are the advisory member-quality flags
    #: (``failed``/``large_rel_err``/``bound_pinned``/``spurious_reseeded``).
    batch_id: str | None = None
    trend_member_key: int | None = None
    include_in_trend: bool = True
    quality_flags: list[str] = field(default_factory=list)
    computation_revision: str | None = None
    producing_version: str | None = None
    parameter_sources: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    fixed_parameters: frozenset[str] = frozenset()
    is_acquisition: bool = True
    #: The run that a Red or Green row was cut from; ``None`` for every other row.
    recorded_run: int | None = None
    #: The set of runs that this row shares the values of ``set_parameters`` with.
    run_set: int | None = None
    set_parameters: frozenset[str] = frozenset()
    #: For a row that stands for a whole set: its runs and their mean run coordinate.
    set_members: tuple[_FitRow, ...] = ()
    mean_run: float | None = None

    @property
    def run_coordinate(self) -> float:
        """Position on a run axis; both periods of a run sit at the run's own number."""
        if self.mean_run is not None:
            return self.mean_run
        return self.run_number if self.recorded_run is None else self.recorded_run

    @property
    def identity(self) -> str:
        """The text that names this row alone in an exported table."""
        own_number = self.is_acquisition and self.recorded_run is None and not self.set_members
        return str(self.run_number) if own_number else self.run_label

    @property
    def source_label(self) -> str:
        return f"{'run' if self.is_acquisition else 'Batch series'} {self.identity}"


def varying_fit_parameters(rows: list[_FitRow], names: list[str]) -> list[str]:
    """Expose a collected parameter even when its between-series trend is flat."""
    varying = []
    for name in names:
        values = [row.values.get(name, np.nan) for row in rows]
        values = [value for value in values if np.isfinite(value)]
        if len(values) >= 2 and (
            not rows[0].is_acquisition
            or max(values) - min(values) > 1e-9 * max(1.0, max(abs(value) for value in values))
        ):
            varying.append(name)
    return varying


def _x_custom_id(x_key: str) -> str | None:
    """Return the custom-column id for a ``custom:<id>`` x-key, else None."""
    return x_key if isinstance(x_key, str) and x_key.startswith("custom:") else None


def format_x_label_gle(
    x_key: str,
    custom_labels: dict[str, str] | None = None,
    rows: Sequence[_FitRow] = (),
) -> str:
    """Return the GLE x-axis label for *x_key* using row-aware parameter units."""
    if x_key == "field":
        return "{\\it{B}} (G)"
    if x_key == "temperature":
        return "{\\it{T}} (K)"
    name = _x_param_name(x_key)
    if name is not None:
        return resolve_row_param_info(name, rows).gle_label()
    custom_id = _x_custom_id(x_key)
    if custom_id is not None:
        return str((custom_labels or {}).get(custom_id, custom_id))
    if custom_labels and x_key in custom_labels:
        return str(custom_labels[x_key])
    return "Run Number"


def infer_fit_trend_axis(rows: list[_FitRow]) -> str:
    """Choose the physical coordinate that varies across the fit rows."""
    if len(rows) < 2:
        return "run"
    fields = np.array([r.field for r in rows], dtype=float)
    temps = np.array([r.temperature for r in rows], dtype=float)
    # Count distinct values over finite coordinates only: a computed series
    # can mix real-axis rows with off-axis ones (NaN — e.g. the cross-group
    # 'globals' row or the Global summary series), and a phantom NaN bucket
    # would otherwise inflate the unique count and mis-infer the axis.
    field_unique = len(np.unique(np.round(fields[np.isfinite(fields)], 9)))
    temp_unique = len(np.unique(np.round(temps[np.isfinite(temps)], 9)))

    def _finite_span(arr: np.ndarray) -> float:
        # A computed series can sit entirely off an axis (every coordinate
        # NaN — e.g. the cross-fit Global summary). Span over finite values
        # only, defaulting to 0.0, so np.nanmax/min never warn on an all-NaN
        # slice.
        finite = arr[np.isfinite(arr)]
        return float(np.max(finite) - np.min(finite)) if finite.size else 0.0

    field_span = _finite_span(fields)
    temp_span = _finite_span(temps)
    if field_unique > 1 and (field_span > temp_span or temp_unique <= 1):
        return "field"
    if temp_unique > 1:
        return "temperature"
    return "run"


def recorded_fit_comments(rows, prefix):
    """Export the warnings and quality flags associated with each fitted member."""
    for row in rows:
        for warning in row.warnings:
            yield comment_line(f" Warning [{row.source_label}]: {warning}", prefix)
        if row.quality_flags:
            flags = ", ".join(row.quality_flags)
            yield comment_line(f" Quality flags [{row.source_label}]: {flags}", prefix)


def _coerce_abscissa(raw: object) -> float:
    """Coerce a free-text custom/Angle cell value to a numeric abscissa.

    Empty, non-numeric, and non-finite (``inf``/``nan``) values all map to NaN so
    the point is dropped (and counted in the skip note) rather than plotted at 0
    or corrupting the axis/fit.
    """
    text = str(raw).strip()
    if not text:
        return float("nan")
    try:
        value = float(text)
    except ValueError:
        return float("nan")
    return value if np.isfinite(value) else float("nan")


def execution_revision_comments(series_name: str, rows: list[_FitRow]):
    """Attribute each exported error to its recorded execution, including unknown history."""
    for row in rows:
        revision = "unknown" if row.computation_revision is None else row.computation_revision
        release = f"; fitted by Asymmetry {row.producing_version}" if row.producing_version else ""
        source = f"[{series_name or 'active series'!r}, {row.source_label}]"
        yield f"Computation revision {source}: {revision}{release}"


def _format_fitted_coefficient(label: str, value: float, error: float | None) -> str:
    uncertainty = f" +/- {error:.4g}" if error is not None and np.isfinite(error) else ""
    return f"{label} = {value:.8g}{uncertainty}"


def _trend_statistic_comments(result: ParameterModelFitResult) -> tuple[str, str, str]:
    effective_mode = result.effective_error_mode
    raw_label, reduced_label = trend_statistic_labels(
        effective_mode, result.column_error_source, result.uses_effective_variance
    )
    if result.shares_joint_parameters:
        raw_label += " (group contribution to joint fit)"
    reduced = None if result.shares_joint_parameters else result.reduced_chi_squared
    return (
        f"  {raw_label}: {format_fit_statistic(result.chi_squared, '.8g')}",
        f"  {reduced_label}: {format_fit_statistic(reduced, '.8g')}",
        f"  Effective y-error mode: {effective_mode or 'unknown'}",
    )


@dataclass(frozen=True)
class PhaseDecoration:
    """Identity of the phase (Global Fit Wizard transitions) a series belongs to.

    Built by :meth:`MainWindow._refresh_trend_panel` from the owning
    ``DataGroup`` (``asymmetry.core.representation.group``) for every series
    whose ``FitSeries.group_id`` names a phase group (``DataGroup.is_phase``);
    ``None`` on a plain (non-phase) series — a series belonging to no phase is
    a real, first-class case, not sniffed from an optional field.

    ``color``/``color_dark`` are the light/dark swatch colours
    (:func:`asymmetry.gui.utils.phase_colors.phase_color`); the app currently
    forces a single light palette everywhere (see
    ``gui/styles/palette.py::apply_bench_style`` — Fusion + the BENCH palette,
    specifically so an OS dark mode never shows through), so every consumer
    here resolves ``color`` and leaves ``color_dark`` unused until a real
    dark-theme toggle exists.
    """

    color: str
    color_dark: str
    ordinal: int
    name: str
    #: The order axis this phase is defined along (``"temperature"``,
    #: ``"field"``, or ``"run"`` — ``DataGroup.order_key``, inherited from the
    #: parent series group). The range/boundary shading only ever applies when
    #: the plot's *effective* x-axis matches this key.
    axis_key: str
    range: tuple[float, float]
    lower: tuple[float, float] | None
    upper: tuple[float, float] | None


@dataclass(frozen=True)
class FitParameterColumn:
    name: str
    from_file: bool
    uncertainty: bool = False
    info: ParamInfo | None = None

    def header(self, *, tsv: bool = False, transformed_label: str | None = None) -> str:
        resolved = self.info or get_param_info(self.name)
        if self.from_file:
            return f"{transformed_label or resolved.unicode_label()} (file)"
        if not tsv:
            label = resolved.unicode_label()
            return f"err {label}" if self.uncertainty else f"{label} (fit)"
        name = f"err_{self.name}" if self.uncertainty else self.name
        if transformed_label is not None:
            return f"err_{transformed_label}" if self.uncertainty else transformed_label
        unit = resolved.unit
        return f"{name} ({unit})" if unit else name

    def applies_to(self, file_names: frozenset[str]) -> bool:
        return self.from_file == (self.name in file_names)

    def value(self, row: _FitRow) -> float | None:
        return (row.errors if self.uncertainty else row.values).get(self.name)


def fit_parameter_columns(
    parameters: Sequence[str], sources: Sequence[tuple[frozenset[str], list[_FitRow]]]
) -> list[FitParameterColumn]:
    """Give a parameter separate columns when overlaid series use different roles."""
    present = [({name for row in rows for name in row.values}, files) for files, rows in sources]
    all_rows = [row for _, rows in sources for row in rows]
    columns = []
    for name in parameters:
        info = resolve_row_param_info(name, all_rows)
        roles = {name in files for names, files in present if name in names}
        if True in roles:
            columns.append(FitParameterColumn(name, from_file=True, info=info))
        if not roles or False in roles:
            columns.extend(
                [
                    FitParameterColumn(name, False, info=info),
                    FitParameterColumn(name, False, uncertainty=True, info=info),
                ]
            )
    return columns


@dataclass(frozen=True)
class ParameterExportData:
    cancelled: Callable[[], bool] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )

    def check_cancelled(self):
        if self.cancelled is not None and self.cancelled():
            raise TaskCancelledError

    _rows: Any
    _model_fits: Any
    _x_transform: Any
    _y_transforms: Any
    _global_params: Any
    _global_param_uncertainties: Any
    _angle_x_field: Any
    _angle_wrap_period: Any
    display_params: Any
    #: Composite parameters and Knight shifts, calculated from the fitted ones.
    derived_params: Any
    selected_params: Any
    x_key: str
    #: Of the untransformed abscissa; empty when it has none.
    x_unit: str
    abscissa: Any
    model_label: str
    series_name: str
    overlaid: bool
    x_header: str
    y_headers: Any

    def _display_y_parameters(self):
        return self.display_params

    def _selected_y_parameters(self):
        return self.selected_params

    def _effective_x_key(self):
        return self.x_key

    def _export_abscissa_column(self):
        return self.abscissa

    def _export_model_label(self):
        return self.model_label

    def _series_to_plot(self):
        return (0, 1) if self.overlaid else (0,)

    def _transformed_x_export_header(self, x_key):
        return self.x_header

    def _transformed_y_export_header(self, name):
        return self.y_headers[name]

    def trend_fit_tsv_comments(
        self, x_key: str, y_params: list[str], x_label: str, series_name: str
    ) -> Iterator[str]:
        """Describe successful ranges in their recorded fitting coordinates."""
        angle_x_key = self._angle_x_key()
        series = f", series {series_name!r}" if series_name else ""
        included_rows = [row for row in self._rows if row.include_in_trend]
        for name, index, fit_range in ParameterExportData._iter_active_fit_ranges(
            self, x_key, y_params, visible_only=False
        ):
            result = fit_range.result
            assert result is not None
            model = fit_range.model
            observable = resolve_fit_range_observable_info(name, fit_range, included_rows)
            x_coordinate, y_coordinate, fitted_x_unit, fitted_y_unit = fitted_trend_axis_context(
                x_key, x_label, angle_x_key, observable, self._model_fits[name].axis_transforms
            )

            if fit_range.windows:
                bounds = " ∪ ".join(f"[{lo:.10g}, {hi:.10g}]" for lo, hi in fit_range.windows)
            else:
                lo, hi = fit_range.x_min, fit_range.x_max
                lower = "(-inf" if lo is None else f"[{lo:.10g}"
                upper = "inf)" if hi is None else f"{hi:.10g}]"
                bounds = f"{lower}, {upper}"

            model_lines = [f"  Model: {model.component_expression_string()}"]
            if len(model.components) == 1:
                model_lines.append(f"  Formula: {model.formula_string()}")
            comments = (
                f"Trend fit [{name}, range {index + 1}{series}]",
                f"  X coordinate: {x_coordinate}",
                f"  Y coordinate: {y_coordinate}",
                f"  Fit range: {bounds}",
                *model_lines,
                f"  {FitLog.producer_line(result.producing_version, result.computation_revision)}",
                *_trend_statistic_comments(result),
            )
            for comment in comments:
                yield "# " + " ".join(comment.splitlines()) + "\n"
            if x_key == angle_x_key:
                yield f"#   X angle fold: {ParameterExportData._fitted_fold(self, name)}\n"
            for parameter in result.parameters:
                info = resolve_model_param_info(model, parameter.name)
                unit = None if info.unit in (None, "dimensionless") else info.unit
                unit = unit or trend_coefficient_axis_unit(
                    model, parameter.name, fitted_x_unit, fitted_y_unit
                )
                label = f"{parameter.name} ({unit})" if unit else parameter.name
                coefficient = _format_fitted_coefficient(
                    label, parameter.value, result.uncertainties.get(parameter.name)
                )
                yield "#   " + " ".join(coefficient.splitlines()) + "\n"

    def _write_fit_files(
        self,
        gle_path: Path,
        x_key: str,
        y_params: list[str],
        *,
        components: Mapping[tuple[str, int], Mapping[str, np.ndarray]] | None = None,
    ) -> dict[tuple[str, int], Path]:
        """Write model-fit sidecar files with metadata and sampled curve points.

        ``components`` holds the named component curves to add to each fit's file, which then
        ends its header with a ``columns:`` line.
        """
        entries = list(self._iter_active_fit_ranges(x_key, y_params))
        if not entries:
            return {}

        unique_params = sorted({pname for pname, _, _ in entries})
        include_param_name = len(unique_params) > 1

        def _safe_token(name: str) -> str:
            return safe_file_token(name, fallback="fit")

        base_names: list[str] = []
        for pname, _, _fit_range in entries:
            self.check_cancelled()
            if include_param_name:
                base_names.append(f"{gle_path.stem}_{_safe_token(pname)}")
            else:
                base_names.append(gle_path.stem)

        used: set[str] = set()
        written: dict[tuple[str, int], Path] = {}
        for (pname, r_idx, fit_range), base in zip(entries, base_names, strict=True):
            self.check_cancelled()
            fit_path = gle_path.with_name(f"{dedup_export_token(base, used)}.fit")

            result = fit_range.result
            assert result is not None

            sampled = self._sample_fit_range_curve(
                fit_range,
                x_key=x_key,
                num_points=_PARAMETER_FIT_CURVE_SAMPLE_COUNT,
            )
            if sampled is None:
                continue
            x_vals, y_vals = sampled

            with open(fit_path, "w", encoding="utf-8") as f:
                write_comment(f, " Parameter model fit curve")
                write_export_version(f)
                write_comment(f, f" parameter: {pname}")
                write_comment(f, f" x_variable: {x_key}")
                if x_key == self._angle_x_key():
                    write_comment(f, f" x_angle_fold: {self._fitted_fold(pname)}")
                if fit_range.windows:
                    windows_text = " ".join(f"[{lo:g}, {hi:g}]" for lo, hi in fit_range.windows)
                    write_comment(f, f" fit_windows: {windows_text}")
                    write_comment(f, f" x_min: {x_vals[0]:.10g}")
                    write_comment(f, f" x_max: {x_vals[-1]:.10g}")
                else:
                    write_comment(f, f" x_min: {fit_range.x_min}")
                    write_comment(f, f" x_max: {fit_range.x_max}")
                write_curve_record(f, trend_record(fit_range, result, self._fitted_x_unit(pname)))
                write_comment(f, f" requested_error_mode: {result.error_mode}")
                write_comment(
                    f, f" effective_y_error_mode: {result.effective_error_mode or 'unknown'}"
                )
                if result.column_error_source is not None:
                    write_comment(f, f" column_error_source: {result.column_error_source.value}")
                if result.column_error_floor_applied is not None:
                    write_comment(
                        f, f" column_error_floor_applied: {result.column_error_floor_applied}"
                    )
                if result.uses_effective_variance is not None:
                    write_comment(f, f" uses_effective_variance: {result.uses_effective_variance}")
                columns = {"x": x_vals, "fit": y_vals}
                if components is not None:
                    columns |= components[pname, r_idx]
                    write_comment(f, f" columns: {' '.join(columns)}")
                for values in zip(*columns.values(), strict=True):
                    self.check_cancelled()
                    f.write(" ".join(f"{value:.10g}" for value in values) + "\n")

            written[(pname, r_idx)] = fit_path

        return written

    def _fitted_fold(self, pname: str) -> str:
        """The fold *pname*'s Angle values were fitted under, in words."""
        fold = self._model_fits[pname].x_fold
        if fold is None:
            return "unknown"
        return "none" if fold.period_deg is None else f"{fold.period_deg:g}°"

    def _fitted_x_unit(self, pname: str) -> str:
        """Unit of the coordinate *pname*'s ranges were fitted in; empty when unknown."""
        transforms = self._model_fits[pname].axis_transforms
        if transforms is None:
            return ""
        return transforms[0].transformed_unit(self.x_unit) or ""

    def _parameter_role(self, name: str, rows: list[_FitRow]) -> str:
        """How the run fits treated *name*, or that it is derived from them."""
        if name in self.derived_params:
            return "derived"
        fitted = [row for row in rows if name in row.values]
        if fitted and all(name in row.fixed_parameters for row in fitted):
            return "fixed"
        if any(parameter.name == name for parameter in self._global_params or ()):
            return "global"
        if any(name in row.set_parameters for row in rows):
            return "per set"
        return "local"

    def _write_gle_data_file(
        self, data_path: Path, *, extra_columns: Mapping[str, np.ndarray] | None = None
    ) -> tuple[str, ...]:
        """Write the table of trend values, one row per run or set, in order of x.

        ``extra_columns`` follow the others and, even when empty, replace the line of headers
        by a ``columns:`` line of the names returned.
        """
        x_key = self._effective_x_key()
        rows = sorted(self._rows, key=lambda r: self._x_value(r, x_key))

        with open(data_path, "w", encoding="utf-8") as f:
            write_comment(
                f, f" Fit parameter data for {'GLE' if extra_columns is None else 'figure'} export"
            )
            write_export_version(f)
            f.writelines(recorded_fit_comments(rows, "!"))

            model_label = self._export_model_label()
            if model_label:
                write_comment(f, f" Model: {model_label}")
            for comment in execution_revision_comments(self.series_name, rows):
                self.check_cancelled()
                write_comment(f, f" {comment}")

            x_active = not self._x_transform.is_identity
            transformed_y = self._transformed_y_params()
            if x_active:
                write_comment(f, f" X transform: {self._x_transform.expression_text}")
            for name in transformed_y:
                self.check_cancelled()
                write_comment(
                    f, f" Y transform [{name}]: {self._y_transform_for(name).expression_text}"
                )
            if len(self._series_to_plot()) > 1:
                write_comment(f, " Note: overlaid series not exported; active series only.")

            if self._global_params is not None:
                write_comment(f, " Global fitting parameters:")
                for param in self._global_params:
                    self.check_cancelled()
                    unit = resolve_row_param_info(param.name, rows).unit
                    label = f"{param.name} ({unit})" if unit else param.name
                    err = self._global_param_uncertainties.get(param.name)
                    if err is not None:
                        write_comment(f, f"   {label} = {param.value:.6g} +/- {err:.6g}")
                    else:
                        write_comment(f, f"   {label} = {param.value:.6g}")

            write_comment(f, " Parameter roles:")
            for name in self._display_y_parameters():
                write_comment(f, f"   {name}: {self._parameter_role(name, rows)}")
            write_comment(f)

            identity_header = (
                "Run" if all(row.is_acquisition for row in rows) else "Batch_series_row"
            )
            headers = [identity_header, "B_field(G)", "Temperature(K)"]
            for name in self._display_y_parameters():
                self.check_cancelled()
                unit = resolve_row_param_info(name, rows).unit
                if unit:
                    headers.extend([f"{name} ({unit})", f"err_{name} ({unit})"])
                else:
                    headers.extend([name, f"err_{name}"])
            # A free-text x-axis (Angle/custom) is appended as a trailing column so
            # GLE can plot against it; param columns keep their fixed indices.
            abscissa = self._export_abscissa_column()
            abscissa_key = abscissa[0] if abscissa is not None else None
            if abscissa is not None:
                headers.append(abscissa[1])
            # Per-run goodness of fit as trailing columns. Appended *after* the
            # abscissa so the fixed parameter/abscissa column indices that
            # _gle_columns_for_param / _gle_x_column compute are unaffected.
            headers.extend(["reduced_chi2", "chi2"])
            # Transformed columns are appended *after* χ² for the same reason: the
            # raw-column indices stay put; the transformed indices are computed by
            # _gle_transformed_x_column / _gle_transformed_columns_for_param.
            if x_active:
                headers.append(self._transformed_x_export_header(x_key))
            for name in transformed_y:
                self.check_cancelled()
                header = self._transformed_y_export_header(name)
                headers.extend([header, f"err_{header}"])

            extra = extra_columns or {}
            headers.extend(extra)

            x_transformed = (
                self._apply_x_transform(
                    np.array([self._x_value(r, x_key) for r in rows], dtype=float), None
                )[0]
                if x_active
                else None
            )
            y_transformed = {name: self._series_y_arrays(rows, name) for name in transformed_y}

            write_comment(f, " Column map:")
            for col_idx, name in enumerate(headers, start=1):
                self.check_cancelled()
                write_comment(f, f"   c{col_idx:>2} = {name}")
            combined_rows = [row for row in rows if row.combined_from]
            if combined_rows:
                write_comment(f)
                write_comment(f, " Combined run mapping:")
                for row in combined_rows:
                    self.check_cancelled()
                    combined_label = " + ".join(str(v) for v in row.combined_from or [])
                    write_comment(f, f"   {row.run_number} = {combined_label}")
            if any(row.recorded_run is not None or row.set_members for row in rows):
                write_comment(f)
                write_comment(f, " Row labels, in order: " + ", ".join(r.run_label for r in rows))
            write_comment(f)
            names = _column_names(headers)
            write_comment(
                f,
                " " + " ".join(f"{h:>16}" for h in headers)
                if extra_columns is None
                else f" columns: {' '.join(names)}",
            )

            digits = 8 if extra_columns is None else 15
            for i, row in enumerate(rows):
                self.check_cancelled()
                values: list[float] = [
                    float(row.run_coordinate if row.is_acquisition else i + 1),
                    float(row.field),
                    float(row.temperature),
                ]
                for name in self._display_y_parameters():
                    self.check_cancelled()
                    values.append(row.values.get(name, np.nan))
                    values.append(row.errors.get(name, np.nan))
                if abscissa_key is not None:
                    values.append(self._x_value(row, abscissa_key))
                values.append(
                    row.reduced_chi_squared if row.reduced_chi_squared is not None else np.nan
                )
                values.append(row.chi_squared if row.chi_squared is not None else np.nan)
                if x_active:
                    values.append(float(x_transformed[i]))
                for name in transformed_y:
                    self.check_cancelled()
                    vals, errs = y_transformed[name]
                    values.extend([float(vals[i]), float(errs[i])])
                values.extend(float(column[i]) for column in extra.values())
                f.write(" ".join(f"{v:>16.{digits}g}" for v in values) + "\n")
        return names

    def _gle_x_column(self, x_key: str) -> int:
        name = _x_param_name(x_key)
        if name is not None:
            # Parameter-vs-parameter: x is the fitted parameter's value column,
            # which the data file already emits (with its error column alongside).
            cols = self._gle_columns_for_param(name)
            return cols[0] if cols is not None else 1
        if x_key == "run":
            return 1
        if x_key == "field":
            return 2
        if x_key == "temperature":
            return 3
        # Angle / custom column: the trailing column appended by _write_gle_data_file
        # (after Run/B/T and the 2-per-parameter columns).
        return 4 + 2 * len(self._display_y_parameters())

    def _gle_columns_for_param(self, name: str) -> tuple[int, int] | None:
        display_params = self._display_y_parameters()
        if name not in display_params:
            return None
        idx = display_params.index(name)
        value_col = 4 + idx * 2
        error_col = value_col + 1
        return value_col, error_col

    def _gle_base_column_count(self) -> int:
        """1-indexed count of raw columns (Run/B/T, params, abscissa, χ²ᵣ, χ²)."""
        count = 3 + 2 * len(self._display_y_parameters())
        if self._export_abscissa_column() is not None:
            count += 1
        return count + 2  # reduced_chi2, chi2

    def _gle_transformed_x_column(self) -> int | None:
        """1-indexed transformed-x column (``None`` when x is untransformed)."""
        if self._x_transform.is_identity:
            return None
        return self._gle_base_column_count() + 1

    def _gle_transformed_columns_for_param(self, name: str) -> tuple[int, int] | None:
        """1-indexed (value, err) transformed columns for a plotted param.

        ``None`` for a parameter plotted through the identity lens: the data file
        writes a transformed column pair only for the transformed parameters.
        """
        transformed = self._transformed_y_params()
        if name not in transformed:
            return None
        base = self._gle_base_column_count()
        if not self._x_transform.is_identity:
            base += 1  # the transformed-x column is written first
        value_col = base + 1 + transformed.index(name) * 2
        return value_col, value_col + 1

    def _transformed_y_params(self) -> list[str]:
        """Selected y parameters carrying a non-identity lens, in display order."""
        return [
            n for n in self._selected_y_parameters() if not self._y_transform_for(n).is_identity
        ]

    def _gle_effective_x_column(self, x_key: str) -> int:
        """The x column the GLE plot should read — transformed when active."""
        transformed = self._gle_transformed_x_column()
        return transformed if transformed is not None else self._gle_x_column(x_key)

    def _gle_effective_columns_for_param(self, name: str) -> tuple[int, int] | None:
        return self._gle_transformed_columns_for_param(name) or self._gle_columns_for_param(name)

    def _x_value(self, row: _FitRow, x_key: str, *, fold: bool = True) -> float:
        name = _x_param_name(x_key)
        if name is not None:
            return float(row.values.get(name, float("nan")))
        # The Angle field and the generic custom columns both store free text per
        # run under their key in ``custom_values``; coerce to a numeric abscissa
        # (empty/non-numeric/non-finite → NaN so the point is dropped and counted
        # rather than plotted at 0 or corrupting the axis/fit).
        value_key = x_key if x_key == self._angle_x_key() else _x_custom_id(x_key)
        if value_key is not None:
            value = _coerce_abscissa(row.custom_values.get(value_key, ""))
            # Fold the Angle axis into its chosen period so equivalent orientations
            # overlay (no-op for non-angle custom columns or when folding is off).
            # ``fold=False`` recovers the raw scan coordinate — used by crossing
            # detection, which must follow the true rotation order, not the folded
            # display (folding would collapse distinct orientations onto one x).
            if fold and x_key == self._angle_x_key() and self._angle_wrap_period is not None:
                return wrap_angle_deg(value, self._angle_wrap_period)
            return value
        if x_key == "field":
            return row.field
        if x_key == "temperature":
            return row.temperature
        if x_key == "run" and row.is_acquisition:
            return float(row.run_coordinate)
        return float("nan")

    def _trend_x_axis_terms(self, x_key: str, label: str) -> tuple[str, str]:
        """Return quantity and base unit without the Angle fold annotation."""
        return ("Angle", "°") if x_key == self._angle_x_key() else split_axis_label(label)

    def _angle_x_key(self) -> str | None:
        """Return the key identifying the first-class Angle x-axis, or None."""
        return self._angle_x_field[1] if self._angle_x_field is not None else None

    def _apply_x_transform(
        self,
        x_vals: np.ndarray,
        x_err: np.ndarray | None,
        transform: AxisTransform | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Transform an abscissa array (and its optional per-point error), by default as plotted."""
        transform = transform or self._x_transform
        if transform.is_identity:
            return x_vals, x_err
        vals, errs = transform.apply(x_vals, x_err if x_err is not None else None)
        # Run-level axes carry no uncertainty; keep it absent after transform.
        return vals, (errs if x_err is not None else None)

    def _series_y_arrays(
        self, rows: list[_FitRow], y_name: str, transform: AxisTransform | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build (and transform, by default as plotted) one parameter's values and errors."""
        y_vals = np.array([r.values.get(y_name, np.nan) for r in rows], dtype=float)
        y_err = np.array([r.errors.get(y_name, np.nan) for r in rows], dtype=float)
        transform = transform or self._y_transform_for(y_name)
        if transform.is_identity:
            return y_vals, y_err
        return transform.apply(y_vals, y_err)

    def _y_transform_for(self, name: str) -> AxisTransform:
        """The lens one y parameter is plotted through (identity by default)."""
        return self._y_transforms.get(name, _IDENTITY_TRANSFORM)

    def _iter_active_fit_ranges(
        self, x_key: str, y_params: list[str] | None = None, *, visible_only: bool = True
    ):
        """Yield (parameter_name, range_index, fit_range) for successful active fits."""
        allowed = set(y_params or self._display_y_parameters())
        for pname, fit in self._model_fits.items():
            if pname not in allowed:
                continue
            if not fit.active or fit.x_key != x_key:
                continue
            # A sampled sidecar must use the same coordinate as the exported plot.
            if visible_only and self._overlay_suppressed_for_transform(pname):
                continue
            for idx, fit_range in enumerate(fit.ranges):
                if fit_range.result is None or not fit_range.result.success:
                    continue
                yield pname, idx, fit_range

    def _sampled_fit_curves(
        self,
        param_name: str,
        x_key: str,
        num_points: int = _PARAMETER_FIT_CURVE_SAMPLE_COUNT,
    ) -> list[tuple[int, np.ndarray, np.ndarray]]:
        fit = self._model_fits.get(param_name)
        if (
            fit is None
            or not fit.active
            or fit.x_key != x_key
            or self._overlay_suppressed_for_transform(param_name)
        ):
            return []

        curves: list[tuple[int, np.ndarray, np.ndarray]] = []
        for idx, fit_range in enumerate(fit.ranges):
            sampled = self._sample_fit_range_curve(fit_range, x_key=x_key, num_points=num_points)
            if sampled is None:
                continue
            xs, ys = sampled
            curves.append((idx, xs, ys))
        return curves

    def _sample_fit_range_curve(
        self,
        fit_range: ModelFitRange,
        x_key: str,
        num_points: int = _PARAMETER_FIT_CURVE_SAMPLE_COUNT,
        *,
        x_domain: object = _UNSET,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Sample one fit range's overlay curve.

        ``x_domain`` lets the off-thread trend recompute pass a GUI-thread
        snapshot of the data x-range. When it is omitted (``_UNSET``) the
        GUI-thread callers read it live from the rows; when passed explicitly
        (even as ``None``) the snapshot is used as-is, so the worker thread never
        touches ``self._rows``.
        """
        result = fit_range.result
        if result is None or not result.success:
            return None

        try:
            # Window-union envelope when windows exist, else the plain bounds
            # — keeps the overlay span consistent with the fitted mask.
            x_min, x_max = effective_range_bounds(fit_range)
        except ValueError:
            return None
        if x_min is None or x_max is None:
            domain = self._x_domain_for_sampling(x_key) if x_domain is _UNSET else x_domain
            if domain is None:
                return None
            if x_min is None:
                x_min = domain[0]
            if x_max is None:
                x_max = domain[1]

        if x_max <= x_min:
            return None

        sample_count = max(2, int(num_points))
        # Geometric sampling suits a bare (untransformed) field axis; once the
        # abscissa is transformed the domain is no longer a raw field, so sample
        # it linearly.
        if (
            x_key == "field"
            and self._x_transform.is_identity
            and float(x_min) > 0.0
            and float(x_max) > 0.0
        ):
            xs = np.geomspace(float(x_min), float(x_max), num=sample_count, dtype=float)
        else:
            xs = np.linspace(float(x_min), float(x_max), num=sample_count, dtype=float)
        kwargs = {p.name: p.value for p in result.parameters}
        try:
            ys = fit_range.model.function(xs, **kwargs)
        except KeyError:
            return None
        mask = np.isfinite(xs) & np.isfinite(ys)
        if not np.any(mask):
            return None

        xs = xs[mask]
        ys = ys[mask]
        order = np.argsort(xs)
        return xs[order], ys[order]

    def _x_domain_for_sampling(self, x_key: str) -> tuple[float, float] | None:
        if not self._rows:
            return None
        x_vals = np.array([self._x_value(r, x_key) for r in self._rows], dtype=float)
        # Sample in the transformed coordinate the fit lives in (min/max of the
        # transformed values, robust to non-monotonic transforms).
        x_vals, _ = self._apply_x_transform(x_vals, None)
        finite = x_vals[np.isfinite(x_vals)]
        if finite.size == 0:
            return None
        return float(np.nanmin(finite)), float(np.nanmax(finite))

    def _overlay_suppressed_for_transform(self, param_name: str) -> bool:
        """Suppress a stored fit's overlay when this parameter's axes are
        displayed in a different coordinate from the recorded fit ranges.

        A fit with unknown saved transforms has no justified plot coordinates.
        """
        fit = self._model_fits.get(param_name)
        for fit_range in fit.ranges if fit is not None else ():
            context = TrendWidthContext.from_dict(
                fit_range.result.input_width_context if fit_range.result else None
            )
            if context is not None and context.transform != self._y_transform_for(param_name):
                return True
        return fit is not None and (
            fit.axis_transforms != self._transform_signature(param_name)
            or ParameterExportData._angle_fold_changed(self, fit)
        )

    def _angle_fold_changed(self, fit: ParameterModelFit) -> bool:
        """Whether the trend shows *fit*'s Angle axis under another fold than it was fitted with."""
        if fit.x_key != self._angle_x_key() or fit.x_fold is None:
            return False
        return fit.x_fold != AngleFold(self._angle_wrap_period)

    def _transform_signature(self, name: str) -> tuple[AxisTransform, AxisTransform]:
        """The transforms one parameter is plotted under."""
        return self._x_transform, self._y_transform_for(name)
