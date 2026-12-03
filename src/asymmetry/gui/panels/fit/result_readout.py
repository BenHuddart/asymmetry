"""Fit statistics and parameter rows used by the fit results displays."""

from __future__ import annotations

import math
from collections.abc import Mapping

from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.fit_quality import format_fit_confidence
from asymmetry.core.fitting.parameters import ParameterSet, get_param_info
from asymmetry.core.fitting.result_payload import (
    _deserialize_fit_result,
    _deserialize_parameter_set,
)
from asymmetry.core.fitting.result_summary import fit_result_summary, fit_statistic_labels
from asymmetry.core.fitting.results import FitResult
from asymmetry.core.fitting.spectral_weights import spectral_weighting_detail
from asymmetry.core.representation.base import FitSlot
from asymmetry.gui.fit_settings import fit_quality_confidence
from asymmetry.gui.styles.widgets import fit_quality_chip_appearance, fit_quality_tooltip
from asymmetry.gui.utils.formatting import format_fit_statistic, format_param_label
from asymmetry.gui.windows.fit_results_window import FitParameterRow, FitRangeResults, FitResults


def fit_statistic_text(
    summary: Mapping,
    precision: str,
    *,
    short: bool = False,
    include_raw: bool = False,
    separator: str = " ",
) -> str:
    raw_label, label = fit_statistic_labels(summary)
    if label is None:
        return f"{raw_label}{separator}{summary['chi_squared']:{precision}}"
    reduced = summary.get("reduced_chi_squared")
    label = "χ²ᵣ" if short and label == "χ²/ν" else label
    text = f"{label}{separator}{format_fit_statistic(reduced, precision)}"
    if include_raw and reduced is None and summary.get("chi_squared") is not None:
        text += f" · {raw_label} {summary['chi_squared']:.6g}"
    return text


def fit_quality_band_text(quality: Mapping) -> str:
    """Describe the verdict, its reference band and any marginal reading."""
    if quality.get("marginal"):
        return fit_quality_tooltip(quality)
    band = f"{quality['band_low']:.2g}–{quality['band_high']:.2g}"
    percentage = format_fit_confidence(quality["confidence"])
    return f"{quality['verdict']} fit (band {band} at {percentage})"


def fit_results_snapshot(
    result: FitResult,
    *,
    title: str,
    model: str,
    fit_range: str,
    runs: str,
) -> FitResults:
    """Freeze fitted values and likelihoods; launch strings supply their provenance."""
    return _fit_results_snapshot(
        fit_result_summary(result, confidence=fit_quality_confidence()),
        _parameter_values(result.parameters),
        result.uncertainties,
        _held_parameter_names(result.parameters),
        title=title,
        model=model,
        fit_range=fit_range,
        runs=runs,
    )


def saved_fit_result_summary(slot: FitSlot) -> dict | None:
    """Read a verified slot with either a statistic or its explicit unavailability."""
    record = slot.result or {}
    _, reduced_label = fit_statistic_labels(record)
    raw = _recorded_number(record.get("chi_squared"))
    reduced = _recorded_number(record.get("reduced_chi_squared"))
    has_statistic = (raw if reduced_label is None else reduced) is not None
    dof = record.get("ndof", record.get("dof"))
    if reduced_label is not None and type(dof) is int and dof <= 0:
        has_statistic = (
            raw is not None
            and reduced is None
            and record.get("success") is True
            and record.get("quality") is None
            and bool(record.get("quality_reason"))
        )
    if record.get("success") is False or not has_statistic:
        return None
    return record | {"chi_squared": raw, "reduced_chi_squared": reduced}


def saved_fit_results_snapshot(slot: FitSlot, *, run: str) -> FitResults | None:
    """Read a verified slot using its recorded statistic and quality assessment."""
    record = saved_fit_result_summary(slot)
    if record is None:
        return None
    payload = record.get("parameters")
    rows = _readout_parameter_rows(payload)
    uncertainties = _recorded_numbers(record.get("uncertainties"))
    result = _deserialize_readout_result(
        record, rows, record["chi_squared"], record["reduced_chi_squared"], uncertainties
    )
    summary_fixed = set()
    if result is not None and result.parameters:
        parameters = result.parameters
        values = _parameter_values(parameters)
        uncertainties = result.uncertainties
    else:
        parameters = _deserialize_parameter_set(rows or _readout_parameter_rows(slot.parameters))
        values = _parameter_values(parameters) if rows else _recorded_numbers(payload)
        summary_fixed = set(record.get("fixed_parameters") or ())
    model = CompositeModel.from_dict(slot.model, allow_missing=True) if slot.model else None
    return _fit_results_snapshot(
        record,
        values,
        uncertainties,
        _held_parameter_names(parameters) | summary_fixed,
        title=f"Fit results — {run}",
        model=model.formula_string() if model else record.get("model_name") or "",
        fit_range=record.get("fit_range") or "",
        runs=run,
    )


def _deserialize_readout_result(record, rows, raw, reduced, uncertainties) -> FitResult | None:
    """Decode the compact result without materialising residuals or diagnostics."""
    dof = record.get("dof")
    if not rows or raw is None or (dof is not None and type(dof) is not int):
        return None
    return _deserialize_fit_result(
        {
            "success": record.get("success"),
            "dof": dof,
            "chi_squared": raw,
            "reduced_chi_squared": reduced,
            "parameters": rows,
            "uncertainties": uncertainties,
        }
    )


def _recorded_number(value: object) -> float | None:
    if not isinstance(value, (int, float, str)) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _recorded_numbers(payload: object) -> dict[str, float]:
    if not isinstance(payload, Mapping):
        return {}
    return {
        name: number
        for name, value in payload.items()
        if (number := _recorded_number(value)) is not None
    }


def _readout_parameter_rows(payload: object) -> list[dict]:
    """Keep recorded values and constraints; bounds do not affect held rows."""
    rows = []
    for row in payload if isinstance(payload, list) else ():
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            continue
        value = _recorded_number(row.get("value"))
        if value is None:
            continue
        tie, link = row.get("tie"), row.get("link_group")
        rows.append(
            {
                "name": row["name"],
                "value": value,
                "fixed": row.get("fixed", False),
                "expr": row.get("expr"),
                "tie": tie if isinstance(tie, dict) and isinstance(tie.get("main"), str) else None,
                "link_group": link if type(link) is int else None,
            }
        )
    return rows


def _parameter_values(parameters: ParameterSet) -> dict[str, float]:
    return {param.name: param.value for param in parameters}


def _held_parameter_names(parameters: ParameterSet) -> set[str]:
    return set(parameters.names) - {param.name for param in parameters.free_parameters}


def recorded_fit_parameter_values(record: Mapping) -> dict[str, float]:
    """Recorded fitted values from a summary mapping or a complete parameter list."""
    payload = record.get("parameters")
    if isinstance(payload, Mapping):
        return _recorded_numbers(payload)
    return _parameter_values(_deserialize_parameter_set(_readout_parameter_rows(payload)))


def _fit_results_snapshot(
    summary: Mapping,
    values: Mapping,
    uncertainties: Mapping,
    fixed: set[str],
    *,
    title: str,
    model: str,
    fit_range: str,
    runs: str,
) -> FitResults:
    rows = []
    for name, value in values.items():
        info = get_param_info(name)
        rows.append(
            FitParameterRow(
                name=name,
                symbol=info.unicode_label(include_unit=False),
                unit=info.unit or "",
                value=float(value),
                error=uncertainties.get(name),
                fixed=name in fixed,
            )
        )

    quality = summary.get("quality")
    _, colours = fit_quality_chip_appearance(quality)
    if quality is None:
        verdict = summary.get("quality_reason") or "no verdict"
        raw_label, reduced_label = fit_statistic_labels(summary)
        if reduced_label is not None and summary.get("reduced_chi_squared") is None:
            verdict = f"{verdict} {raw_label} = {summary['chi_squared']:.6g}."
    else:
        verdict = fit_quality_band_text(quality)

    return FitResults(
        title=title,
        # A run's asymmetry fit has neither a trended parameter nor an x axis of
        # its own: it is one run against the fitted range, named by `runs`.
        parameter_name="",
        x_label="",
        runs=runs,
        ranges=(
            FitRangeResults(
                model=model,
                chi_squared=fit_statistic_text(summary, ".3g", short=True),
                verdict=verdict,
                colours=colours,
                bounds=fit_range,
                error_mode=spectral_weighting_detail(summary.get("input_attribution")) or "",
                # Free parameters first ("sorted" is stable, as in the trend
                # panel's snapshot).
                parameters=tuple(sorted(rows, key=lambda row: row.fixed)),
            ),
        ),
    )


def fit_readout_html(record: Mapping, source: str) -> str:
    """Render values and their available statistical interpretation after fitting or reopening."""
    if record.get("success") is False:
        return f"<b>{source} failed:</b> {record.get('message', 'Fit failed')}"
    raw_label, reduced_label = fit_statistic_labels(record)
    lines = [f"<b>{source}</b>"]
    if (raw := _recorded_number(record.get("chi_squared"))) is not None:
        lines.append(f"<b>{raw_label} = {raw:.4f}</b>")
    if reduced_label is not None and "reduced_chi_squared" in record:
        reduced = _recorded_number(record.get("reduced_chi_squared"))
        label = "χ²ᵣ" if reduced_label == "χ²/ν" else reduced_label
        lines.append(f"<b>{label} = {format_fit_statistic(reduced, '.4f')}</b>")
    if weighting := spectral_weighting_detail(record.get("input_attribution")):
        lines.append(weighting)
    if reason := record.get("quality_reason"):
        lines.append(str(reason))
    lines.append("<br><b>Parameters:</b>")
    uncertainties = _recorded_numbers(record.get("uncertainties"))
    for name, value in recorded_fit_parameter_values(record).items():
        error = uncertainties.get(name)
        suffix = f" ± {error:.6f}" if error is not None else ""
        lines.append(f"  {format_param_label(name)} = {value:.6f}{suffix}")
    return "<br>".join(lines)
