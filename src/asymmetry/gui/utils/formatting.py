"""Shared display-formatting helpers for fit parameters."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from asymmetry.core.fitting.composite import COMPONENTS
from asymmetry.core.fitting.parameter_models import PARAMETER_MODEL_COMPONENTS
from asymmetry.core.fitting.parameters import ParamInfo, get_param_info, split_parameter_name
from asymmetry.core.fitting.polynomial_extrema import POLYNOMIAL_TREND_COMPONENTS
from asymmetry.core.fitting.trend_result import ParameterModelFitResult, trend_statistic_labels
from asymmetry.core.utils.angles import fold_note, split_fold_note

if TYPE_CHECKING:
    from asymmetry.core.fitting.axis_transforms import AxisTransform
    from asymmetry.core.fitting.parameter_models import ParameterCompositeModel


_Y_UNIT_COMPONENTS = {
    "A1": {"FermiStep"},
    "A2": {"FermiStep"},
    "a": {"Arrhenius", "ExponentialDecay", "Lorentzian"},
    "b": {"Linear"},
    "c": {"Constant", "CriticalDivergence", "ExponentialDecay", "Lorentzian", "PowerLaw"},
    "y0": {"OrderParameter"},
}


def format_param_label(name: str, *, include_unit: bool = True) -> str:
    """Return a display label with Greek symbols, and units where applicable."""
    return get_param_info(name).unicode_label(include_unit=include_unit)


def resolve_model_param_info(model: Any, name: str) -> ParamInfo:
    """Resolve parameter metadata from *model*, or from the global registry when *model* is None."""
    if model is None:
        return get_param_info(name)
    if name not in model.param_info:
        expr = model.component_expression_string()
        raise KeyError(f"Parameter {name!r} is missing from model {expr!r} param_info")
    return model.param_info[name]


def _component_param_info(component_name: str, local_name: str) -> ParamInfo | None:
    for registry in (PARAMETER_MODEL_COMPONENTS, COMPONENTS):
        comp = registry.get(component_name)
        if comp is not None and local_name in comp.param_info:
            return comp.param_info[local_name]
    return None


def _finalize_resolved_param_info(
    base: ParamInfo, resolved: Sequence[tuple[str | None, str | None]]
) -> ParamInfo:
    base_unit = None if base.unit == "dimensionless" else base.unit
    if not resolved:
        return replace(base, unit=base_unit)
    units = {unit for unit, _ in resolved}
    if len(units) != 1:
        return replace(base, unit=None, description=None)
    (unit,) = units
    descriptions = {desc for _, desc in resolved if desc}
    if len(descriptions) == 1:
        description = next(iter(descriptions))
    else:
        description = base.description if unit == base_unit else None
    return replace(base, unit=unit, description=description)


def resolve_row_param_info(name: str, rows: Sequence[Any] = ()) -> ParamInfo:
    """Resolve *name*'s metadata from recorded ``parameter_sources`` on *rows*."""
    base = get_param_info(name)
    base_unit = None if base.unit == "dimensionless" else base.unit
    resolved: list[tuple[str | None, str | None]] = []
    for row in rows:
        source = row.parameter_sources.get(name) if row.parameter_sources else None
        if isinstance(source, dict):
            comp_name, local_name = source.get("component"), source.get("parameter")
            if isinstance(comp_name, str) and isinstance(local_name, str):
                comp_info = _component_param_info(comp_name, local_name)
                if comp_info is not None:
                    unit = None if comp_info.unit == "dimensionless" else comp_info.unit
                    resolved.append((unit, comp_info.description))
                    continue
        val = row.values.get(name) if row.values else None
        if val is not None and math.isfinite(float(val)):
            resolved.append((base_unit, base.description))
    return _finalize_resolved_param_info(base, resolved)


def resolve_width_context_param_info(name: str, contexts: Sequence[Any]) -> ParamInfo:
    """Resolve *name*'s ordinate metadata from captured ``TrendWidthContext`` records."""
    base = get_param_info(name)
    base_unit = None if base.unit == "dimensionless" else base.unit
    resolved: list[tuple[str | None, str | None]] = []
    for ctx in contexts:
        if ctx is None:
            resolved.append((base_unit, base.description))
            continue
        sources = ctx.get("sources", ()) if isinstance(ctx, dict) else ctx.sources
        for source in sources:
            if source is None:
                resolved.append((base_unit, base.description))
                continue
            comp_name, local_name = (
                (source.get("component"), source.get("parameter"))
                if isinstance(source, dict)
                else (source.component, source.parameter)
            )
            comp_info = (
                _component_param_info(comp_name, local_name)
                if isinstance(comp_name, str) and isinstance(local_name, str)
                else None
            )
            if comp_info is not None:
                unit = None if comp_info.unit == "dimensionless" else comp_info.unit
                resolved.append((unit, comp_info.description))
            else:
                resolved.append((base_unit, base.description))
    return _finalize_resolved_param_info(base, resolved)


def resolve_fit_range_observable_info(
    name: str, fit_range: Any, fallback_rows: Sequence[Any] = ()
) -> ParamInfo:
    """Resolve *name*'s ordinate metadata for a solved *fit_range*."""
    ctx = fit_range.result.input_width_context if fit_range.result is not None else None
    if ctx is not None:
        return resolve_width_context_param_info(name, [ctx])
    return resolve_row_param_info(name, fallback_rows)


def fitted_trend_axis_context(
    x_key: str,
    x_label: str,
    angle_x_key: str | None,
    observable: ParamInfo,
    axis_transforms: tuple[AxisTransform, AxisTransform] | None,
) -> tuple[str, str, str | None, str | None]:
    """Return ``(x_coordinate, y_coordinate, fitted_x_unit, fitted_y_unit)``."""
    if axis_transforms is None:
        return "unknown", "unknown", None, None
    x_transform, y_transform = axis_transforms
    x_symbol, raw_x_unit = ("Angle", "°") if x_key == angle_x_key else split_axis_label(x_label)
    y_symbol, raw_y_unit = (
        (observable.unicode, observable.unit)
        if observable.unit
        else split_axis_label(observable.unicode)
    )
    fit_x_unit = "run" if x_key == "run" else (raw_x_unit or None)
    return (
        x_transform.describe_with_unit(x_symbol, raw_x_unit),
        y_transform.describe_with_unit(y_symbol, raw_y_unit),
        x_transform.transformed_unit(fit_x_unit),
        y_transform.transformed_unit(raw_y_unit or None),
    )


def split_axis_label(label: str) -> tuple[str, str]:
    """Split a plain axis label such as ``λ (µs⁻¹)`` into a symbol and unit."""
    text = label.strip()
    match = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", text)
    if match:
        return (match.group(1).strip() or text), match.group(2).strip()
    return text, ""


def split_trend_x_label(label: str) -> tuple[str, str, str]:
    """Split a trend abscissa label, such as ``Angle (°) (folded 180°)``: symbol, unit, fold note."""
    base, period = split_fold_note(label)
    return *split_axis_label(base), fold_note(period)


def fitted_axis_label(label: str, transform: AxisTransform) -> tuple[str, str]:
    """Name a trend abscissa, and give its unit, in the coordinate *transform* produced."""
    symbol, unit, fold = split_trend_x_label(label)
    if transform.is_identity:
        return label, unit
    return transform.describe_with_unit(symbol, unit) + fold, transform.transformed_unit(unit) or ""


def fitted_observable_label(
    info: ParamInfo, axis_transforms: tuple[AxisTransform, AxisTransform] | None, plain: str
) -> str:
    """Name a fitted trend parameter under its y transform, or *plain* when it has none."""
    if axis_transforms is None or axis_transforms[1].is_identity:
        return plain
    return axis_transforms[1].describe_with_unit(*split_axis_label(info.unicode_label()))


def trend_coefficient_axis_unit(
    model: ParameterCompositeModel,
    name: str,
    x_unit: str | None,
    y_unit: str | None,
    *,
    show_placeholders: bool = False,
) -> str | None:
    """Resolve a coefficient unit that depends on the fitted axes."""
    base, _ = split_parameter_name(name)
    if base == "tau":
        return x_unit or ("(x units)" if show_placeholders else None)
    if any(operator in {"*", "/"} for operator in model.operators):
        return None
    component = next(
        (
            item.name
            for index, item in enumerate(model.components)
            if base in item.param_names and model.component_param_name(index, base) == name
        ),
        "",
    )
    if component == "Linear" and base == "m":
        if x_unit and y_unit:
            return f"{y_unit} / {x_unit}"
        if show_placeholders:
            return f"{y_unit} / x" if y_unit else "(y units / x unit)"
    if component in _Y_UNIT_COMPONENTS.get(base, ()):
        return y_unit or ("(y units)" if show_placeholders else None)
    if component in POLYNOMIAL_TREND_COMPONENTS and y_unit:
        # Each c_k x^k term has the same unit as the fitted ordinate.
        degree = int(base[1:])
        if degree == 0:
            return y_unit
        if x_unit:
            if degree == 1:
                return f"{y_unit} / {x_unit}"
            power = "⁰¹²³⁴⁵⁶"[degree]
            denominator = x_unit if x_unit.isalpha() else f"({x_unit})"
            return f"{y_unit} / {denominator}{power}"
    return None


def format_value_error(value: float, error: float, *, sig_error_digits: int = 2) -> str:
    """Format ``value ± error`` with the value's precision matched to the error.

    The error is shown to ``sig_error_digits`` significant digits and the value
    rounded to the same decimal place — the convention that keeps a quoted
    ``0.4667 ± 0.0016`` from misleadingly carrying more (or fewer) digits than
    the uncertainty supports. Falls back to a bare ``%.5g`` value when the
    error is zero, non-finite, or absurdly large relative to the value; a
    non-finite value renders as ``—``.
    """
    value = float(value)
    error = float(error)
    if not math.isfinite(value):
        return "—"
    if not math.isfinite(error) or error <= 0.0:
        return f"{value:.5g}"
    # Decimal place of the error's last shown significant digit.
    exponent = math.floor(math.log10(error))
    decimals = max(0, sig_error_digits - 1 - exponent)
    if decimals > 12 or exponent > 12:
        # Pathological scale mismatch — matched-precision formatting would
        # produce an unreadable string; fall back to independent rounding.
        return f"{value:.5g} ± {error:.{sig_error_digits}g}"
    return f"{value:.{decimals}f} ± {error:.{decimals}f}"


def format_value_uncertainty(value: float, error: float | None) -> str:
    """Format ``value`` with its uncertainty in the parenthesised convention.

    The digits in parentheses are the error's significant digits, aligned with
    the value's last shown decimals: ``35.8(5)`` is 35.8 ± 0.5, ``2.85(13)`` is
    2.85 ± 0.13, ``1.24(3)`` is 1.24 ± 0.03. The error keeps two significant
    digits only while its leading digit is 1 or 2 — rounding 0.13 to a single
    digit would throw away a quarter of the uncertainty, while 0.43 → 0.4 costs
    little — and the value is rounded to the error's last decimal place. With
    no usable error (``None``, non-finite, or non-positive) the value alone is
    rendered to four significant digits, and a non-finite value as ``—``.
    """
    value = float(value)
    if not math.isfinite(value):
        return "—"
    if error is None:
        return f"{value:.4g}"
    error = float(error)
    if not math.isfinite(error) or error <= 0.0:
        return f"{value:.4g}"
    # Read the leading digit and exponent off the scientific form rather than
    # log10: 0.3 / 10**floor(log10(0.3)) is 2.9999…, which reads as a 2.
    mantissa, exponent_text = f"{error:e}".split("e")
    decimals = max(0, (2 if mantissa[0] in "12" else 1) - 1 - int(exponent_text))
    return f"{value:.{decimals}f}({round(error, decimals) * 10**decimals:.0f})"


def format_reduced_chi_squared(value: float) -> str:
    """χ²ᵣ to two decimals, whole numbers from 100 up, and "—" when the fit has none."""
    if not math.isfinite(value):
        return "—"
    return f"{value:.0f}" if value >= 100 else f"{value:.2f}"


def format_fit_statistic(value: float | None, spec: str = ".4g") -> str:
    """Format a fit statistic with an explicit label for unavailable values."""
    return format(value, spec) if value is not None and math.isfinite(value) else "unavailable"


def format_fitted_coefficient(label: str, value: float, error: float | None) -> str:
    """Return ``label = value +/- error`` for an export comment."""
    uncertainty = f" +/- {error:.4g}" if error is not None and math.isfinite(error) else ""
    return f"{label} = {value:.8g}{uncertainty}"


def trend_statistic_comments(result: ParameterModelFitResult) -> tuple[str, str, str]:
    """Name a trend fit's statistics by the weighting that produced them."""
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
