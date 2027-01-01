"""What an exported fit curve states about the fit that produced it."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from asymmetry.core.fitting.parameter_models import CrossGroupFitResult, ModelFitRange
from asymmetry.core.fitting.parameters import ParameterSet, get_param_info
from asymmetry.core.fitting.result_summary import fit_statistic_labels, recorded_reduced_statistic
from asymmetry.core.fitting.trend_result import (
    ParameterModelFitResult,
    joint_effective_error_mode,
    trend_statistic_labels,
)

FULL_RANGE = "all data"


@dataclass(frozen=True)
class CurveParameter:
    """One value the curve was drawn with; ``error`` is ``None`` when none is recorded."""

    name: str
    value: float
    error: float | None = None
    unit: str = ""
    role: str = ""


@dataclass(frozen=True)
class CurveRecord:
    """The provenance block of one curve file; ``None`` fields were not recorded."""

    model: str | None = None
    fit_range: str | None = None
    producing_version: str | None = None
    computation_revision: str | None = None
    statistics: tuple[str, ...] = ()
    parameters: tuple[CurveParameter, ...] = ()
    #: False for a preview, which has a model but no fit behind it.
    fitted: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CurveRecord:
        """Read a stored record, refusing fields that could not be exported."""
        record = cls(
            **{
                **payload,
                "statistics": tuple(payload["statistics"]),
                "parameters": tuple(CurveParameter(**entry) for entry in payload["parameters"]),
            }
        )
        optional = (
            record.model,
            record.fit_range,
            record.producing_version,
            record.computation_revision,
        )
        texts = [text for text in optional if text is not None] + list(record.statistics)
        numbers = []
        for parameter in record.parameters:
            texts += [parameter.name, parameter.unit, parameter.role]
            numbers += [parameter.value, 0.0 if parameter.error is None else parameter.error]
        if (
            isinstance(payload["statistics"], str)
            or not isinstance(record.fitted, bool)
            or not all(isinstance(text, str) for text in texts)
            or not all(isinstance(number, (int, float)) for number in numbers)
        ):
            raise ValueError("expected a curve record of text, numbers and a fitted flag")
        return record


def fitted_range_text(
    windows: Iterable[tuple[float | None, float | None]],
    unit: str,
    *,
    exclude: tuple[float, float] | None = None,
) -> str:
    """Describe the fitted windows, leaving an open side open."""
    parts = []
    for low, high in windows:
        low = None if low is None or not math.isfinite(low) else low
        high = None if high is None or not math.isfinite(high) else high
        if low is None and high is None:
            parts.append(FULL_RANGE)
        elif high is None:
            parts.append(f"from {low:g} {unit}".rstrip())
        elif low is None:
            parts.append(f"up to {high:g} {unit}".rstrip())
        else:
            parts.append(f"{low:g} to {high:g} {unit}".rstrip())
    text = ", ".join(parts)
    if exclude is not None:
        text += f", excluding {exclude[0]:g} to {exclude[1]:g} {unit}".rstrip()
    return text


def _unit(unit: str | None) -> str:
    return "" if unit in (None, "dimensionless") else unit


def _statistic(value: float | None) -> str:
    return "unavailable" if value is None or not math.isfinite(value) else f"{value:.8g}"


def _statistics(
    label: str,
    value: float | None,
    reduced_label: str | None,
    reduced: float | None,
    dof: int | None,
    reason: str | None,
) -> tuple[str, ...]:
    lines = [f"{label} = {_statistic(value)}"]
    if reduced_label is not None:
        count = "" if dof is None else f" (nu = {dof})"
        lines.append(f"{reduced_label} = {_statistic(reduced)}{count}")
    if reason:
        lines.append(reason)
    return tuple(lines)


def _curve_parameter(
    name: str, value: float, error: float | None, unit: str | None, role: str
) -> CurveParameter:
    known = role != "fixed" and error is not None and math.isfinite(error)
    return CurveParameter(name, float(value), float(error) if known else None, _unit(unit), role)


def summary_record(
    summary: Mapping[str, Any],
    *,
    model: str | None,
    fit_range: str | None,
    roles: Mapping[str, str] | None = None,
) -> CurveRecord:
    """Adapt a saved run-fit summary (:func:`.fit_result_summary`)."""
    roles = dict(roles or {}) | dict.fromkeys(summary.get("fixed_parameters") or (), "fixed")
    errors = summary.get("uncertainties") or {}
    statistics: tuple[str, ...] = ()
    if summary.get("chi_squared") is not None:
        label, reduced_label = fit_statistic_labels(summary, ascii=True)
        statistics = _statistics(
            label,
            summary["chi_squared"],
            reduced_label,
            recorded_reduced_statistic(summary),
            summary.get("ndof"),
            summary.get("quality_reason"),
        )
    return CurveRecord(
        model=model,
        fit_range=fit_range,
        producing_version=summary.get("producing_version"),
        computation_revision=summary.get("computation_revision"),
        statistics=statistics,
        parameters=tuple(
            _curve_parameter(
                name, value, errors.get(name), get_param_info(name).unit, roles.get(name, "")
            )
            for name, value in (summary.get("parameters") or {}).items()
        ),
    )


def _set_parameters(
    parameters: ParameterSet,
    errors: Mapping[str, float],
    unit_for: Callable[[str], str | None],
    role_for: Callable[[str], str],
) -> tuple[CurveParameter, ...]:
    return tuple(
        _curve_parameter(
            parameter.name,
            parameter.value,
            errors.get(parameter.name),
            unit_for(parameter.name),
            "fixed" if parameter.fixed else role_for(parameter.name),
        )
        for parameter in parameters
    )


def trend_record(
    fit_range: ModelFitRange, result: ParameterModelFitResult, unit: str
) -> CurveRecord:
    """Adapt one range of a parameter-trend fit, whose abscissa is in *unit*."""
    label, reduced_label = trend_statistic_labels(
        result.effective_error_mode, result.column_error_source, result.uses_effective_variance
    )
    if result.shares_joint_parameters:
        label += " (group contribution to joint fit)"
    model = fit_range.model

    def role_for(name: str) -> str:
        if not result.shares_joint_parameters:
            return ""
        if not result.shared_parameters:
            return "role not recorded"
        return "global" if name in result.shared_parameters else "local"

    return CurveRecord(
        model=model.formula_string(),
        fit_range=fitted_range_text(
            fit_range.windows or [(fit_range.x_min, fit_range.x_max)], unit
        ),
        computation_revision=result.computation_revision,
        producing_version=result.producing_version,
        statistics=_statistics(
            label,
            result.chi_squared,
            reduced_label,
            None if result.shares_joint_parameters else result.reduced_chi_squared,
            result.dof,
            result.quality_reason,
        ),
        parameters=_set_parameters(
            result.parameters,
            result.uncertainties,
            lambda name: model.param_info[name].unit,
            role_for,
        ),
    )


def cross_group_statistics(result: CrossGroupFitResult) -> tuple[str, ...]:
    """Name and state the joint statistic from the weights that were used."""
    effective_mode = joint_effective_error_mode(
        result.error_mode, result.column_error_sources.values(), result.uses_effective_variance
    )
    label, reduced_label = trend_statistic_labels(
        effective_mode, None, result.uses_effective_variance
    )
    return _statistics(
        f"{label} (all groups)",
        result.chi_squared,
        f"{reduced_label} (all groups)",
        result.reduced_chi_squared,
        result.dof,
        result.quality_reason,
    )


def cross_group_record(
    result: CrossGroupFitResult, model, group_id: str, *, fit_range: str | None
) -> CurveRecord:
    """Adapt one group's curve of a cross-group fit, with its shared and own values."""

    def unit_for(name: str) -> str | None:
        return model.param_info[name].unit

    return CurveRecord(
        model=model.formula_string(),
        fit_range=fit_range,
        computation_revision=result.computation_revision,
        producing_version=result.producing_version,
        statistics=cross_group_statistics(result),
        parameters=(
            *_set_parameters(
                result.global_parameters, result.global_uncertainties, unit_for, lambda _: "global"
            ),
            *_set_parameters(
                result.local_parameters.get(group_id, ParameterSet()),
                result.local_uncertainties.get(group_id, {}),
                unit_for,
                lambda _: "local",
            ),
            *_set_parameters(result.fixed_parameters, {}, unit_for, lambda _: "fixed"),
        ),
    )
