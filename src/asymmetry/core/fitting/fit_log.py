"""Human-readable fit-record formatting (the persistent fit log).

The durable fit record in Asymmetry is structured and lives **in the ``.asymp``
project**: the latest fit per ``(dataset, representation)`` on ``FitSlot.result`` and
the latest batch on ``FitSeries.results_by_run`` — the structured equivalents of
WiMDA's overwrite ``.fit``/``.bfit`` snapshots (which are likewise latest-only, not
append logs). This module does **not** introduce a parallel append-to-file log; it
is a Qt-free *formatter* that turns one such record (an enriched
:func:`~asymmetry.core.fitting.result_summary.fit_result_summary` dict) into a
readable provenance block. The same formatter feeds the in-app activity log entry
and the on-demand "Export fit report" action.

The formatter is deliberately tolerant: it renders whatever keys are present, so a
legacy record (without the additive ``quality`` / ``uncertainties_asymmetric`` /
provenance keys) still produces a sensible block.

Provenance that the core cannot source without a clock or GUI context — the
timestamp, model name, fit range, and provenance label — is injected by the caller
via :func:`enrich_summary_provenance`, keeping this module clock-free and testable.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from ntpath import basename
from typing import Any

from asymmetry.core.data.reduction_recipe import (
    is_same_source_unit_constituent,
    recipe_source_declarations,
    recorded_data_period,
)
from asymmetry.core.fitting.curve_record import CurveRecord
from asymmetry.core.fitting.fit_quality import format_fit_confidence
from asymmetry.core.fitting.parameters import get_param_info
from asymmetry.core.fitting.result_summary import fit_statistic_labels
from asymmetry.core.fitting.spectral_weights import (
    SpectralWeightPolicy,
    spectral_weight_policy,
    spectral_weighting_detail,
)

#: Provenance keys this module reads/writes on a fit-summary dict. Additive — they
#: ride alongside the canonical summary fields and round-trip through ``.asymp``.
PROVENANCE_KEYS = ("model_name", "fit_range", "timestamp", "provenance", "npar", "ndof")
HISTORICAL_FIT_REASON = "observations, source context, or computation are different or unverified"


def enrich_summary_provenance(
    summary: dict,
    *,
    model_name: str | None = None,
    fit_range: str | None = None,
    timestamp: str | None = None,
    provenance: str | None = None,
    npar: int | None = None,
    ndof: int | None = None,
) -> dict:
    """Return ``summary`` with the additive provenance keys set (in place).

    Only non-``None`` values are written, so calling this twice never erases an
    earlier value. The timestamp is supplied by the caller (the core stays
    clock-free); pass an ISO-8601 string.
    """
    for key, value in (
        ("model_name", model_name),
        ("fit_range", fit_range),
        ("timestamp", timestamp),
        ("provenance", provenance),
        ("npar", npar),
        ("ndof", ndof),
    ):
        if value is not None:
            summary[key] = value
    return summary


def _fmt(value: float, spec: str) -> str:
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    return format(float(value), spec)


def _recorded(value: Any) -> str:
    return "not recorded" if value is None or value == "" else str(value)


def _reduction_data_lines(recipe: Mapping[str, Any], indent: str = "  ") -> list[str]:
    """Describe the recorded reduction, naming its sources by basename only."""
    missing = "not recorded"

    period_coefficients = recipe.get("period_coefficients") or {}
    periods = recipe.get("periods") or {}
    children = [
        (f"Period {name} (coefficient {_recorded(period_coefficients.get(name))})", child)
        if name in period_coefficients or len(periods) > 1
        else (f"Period {name}", child)
        for name, child in periods.items()
    ]
    children.extend(
        (f"Input {index}", child) for index, child in enumerate(recipe.get("inputs") or (), 1)
    )
    children.extend(("Input", recipe[key]) for key in ("input", "recipe") if key in recipe)
    if children:
        lines = []
        for label, child in children:
            if child:
                lines.append(f"{indent}{label}:")
                lines.extend(_reduction_data_lines(child, indent + "  "))
            else:
                lines.append(f"{indent}{label}: {missing}")
        return lines

    source = recipe.get("source") or {}
    source_file = source.get("source_file") or ""
    run = source.get("run_number")
    groups = recipe.get("groups") or {}
    t0_bin = (recipe.get("alignment") or {}).get("common_t0_bin")
    t0_time = recipe.get("t0_time_us")
    t0 = f"bin {t0_bin}" if t0_bin is not None else missing
    if t0_time is not None:
        time = f"{t0_time} µs"
        t0 = f"{t0} ({time})" if t0_bin is not None else time
    window = recipe.get("good_window") or {}
    lines = [
        f"{indent}Run: {_recorded(run)}",
        f"{indent}Source file: {_recorded(basename(source_file))}",
    ]
    constituents = recipe.get("constituents") or ()
    if len(constituents) > 1:
        data_period = None
        dae_period = None
        reduced_period = None
    elif len(constituents) == 1 and is_same_source_unit_constituent(source, constituents[0]):
        member_source = constituents[0].get("source") or {}
        data_period = member_source.get("data_period_number")
        dae_period = member_source.get("dae_period_number")
        reduced_period = source.get("reduced_period_number")
        if reduced_period is None:
            reduced_period = member_source.get("reduced_period_number")
    else:
        reduced_period = source.get("reduced_period_number")
        data_period = recorded_data_period(source)
        dae_period = source.get("dae_period_number")
    for name, number in (
        ("Data period", data_period),
        ("DAE period", dae_period),
        ("Reduced period", reduced_period if data_period is None else None),
    ):
        if number is not None:
            lines.append(f"{indent}{name}: {number}")
    lines.extend(
        [
            f"{indent}Pair: forward {_recorded(groups.get('forward'))}, backward {_recorded(groups.get('backward'))}",
            f"{indent}t0: {t0}",
            f"{indent}First good bin: {_recorded(window.get('first'))}",
            f"{indent}Last good bin: {_recorded(window.get('last'))}",
            f"{indent}α: {_recorded(recipe.get('alpha'))}",
        ]
    )
    corrections = recipe.get("corrections") or {}
    for name in ("deadtime", "background"):
        value = corrections.get(name)
        mode = _recorded(value.get("requested")) if isinstance(value, Mapping) else _recorded(value)
        if isinstance(value, Mapping) and value.get("status"):
            mode += f" ({value['status']})"
        lines.append(f"{indent}{name.capitalize()}: {mode}")
    for member in constituents:
        member_source = member.get("source") or {}
        facts = [
            "constituent",
            f"run {_recorded(member_source.get('run_number'))}",
            _recorded(basename(member_source.get("source_file") or "")),
        ]
        member_reduced = member_source.get("reduced_period_number")
        period = recorded_data_period(member_source)
        period_fact = (
            ("period", period) if period is not None else ("reduced period", member_reduced)
        )
        facts.extend(
            f"{label} {value}"
            for label, value in (
                period_fact,
                ("DAE period", member_source.get("dae_period_number")),
                ("input", member.get("input_number")),
            )
            if value is not None
        )
        facts.append(f"coefficient {_recorded(member.get('coefficient'))}")
        lines.append(f"{indent}Source term: {', '.join(facts)}")
    term_context = {
        key: recipe[key] for key in ("reference", "calibration", "corrections") if key in recipe
    }
    for term in recipe_source_declarations(term_context):
        facts = [
            term.role,
            f"run {_recorded(term.run_number)}",
            _recorded(basename(term.source_file)),
        ]
        period_fact = (
            ("period", term.period_number)
            if term.period_number is not None
            else ("reduced period", term.reduced_period_number)
        )
        facts.extend(
            f"{label} {value}"
            for label, value in (
                period_fact,
                ("DAE period", term.dae_period_number),
                ("input", term.input_number),
            )
            if value is not None
        )
        lines.append(f"{indent}Source term: {', '.join(facts)}")
    return lines


class FitLog:
    """Formats fit-result records into human-readable provenance blocks.

    Stateless apart from formatting preferences; one instance can format many
    records. ``value_format`` controls the numeric format of values and errors.
    """

    def __init__(self, *, value_format: str = ".6g") -> None:
        self._value_format = value_format

    # -- one record ---------------------------------------------------------

    def format_record(
        self,
        record: Mapping[str, Any],
        *,
        title: str | None = None,
        historical: bool = False,
    ) -> str:
        """Format one fit-summary record as a titled block.

        Recognised keys (all optional except for a graceful empty block):
        ``parameters``, ``uncertainties``, ``uncertainties_asymmetric``, ``quality``,
        ``chi_squared``, ``reduced_chi_squared``, ``success``, ``producing_version``,
        ``input_attribution``
        plus the provenance keys from :func:`enrich_summary_provenance`.
        """
        lines: list[str] = []
        heading = title or self._default_title(record)
        lines.append(f"=== {heading} ===")
        lines.append(f"Asymmetry version: {record.get('producing_version') or 'unknown'}")

        model_name = record.get("model_name")
        if model_name:
            lines.append(f"Model:  {model_name}")
        fit_range = record.get("fit_range")
        if fit_range:
            lines.append(f"Range:  {fit_range}")
        provenance = record.get("provenance")
        if provenance:
            lines.append(f"Source: {provenance}")
        if historical:
            lines.append(f"Status: historical — {HISTORICAL_FIT_REASON}")
        if record.get("success") is False:
            lines.append("Status: fit did not converge")

        attribution = record.get("input_attribution")
        if weighting := spectral_weighting_detail(attribution):
            lines.append(weighting)
        if (statistic := record.get("chi_squared")) is not None:
            label, _ = fit_statistic_labels(record, ascii=True)
            lines.append(f"{label} = {_fmt(statistic, self._value_format)}")
        if scope := (attribution or {}).get("uncertainty_scope"):
            lines.append(scope)
        chi_line = self._chi_line(record)
        if chi_line:
            lines.append(chi_line)

        recipe = (attribution or {}).get("effective_recipe")
        if recipe:
            lines.append("Data:")
            lines.extend(_reduction_data_lines(recipe))
        else:
            lines.append("Data: not recorded")

        param_lines = self._param_lines(record)
        if param_lines:
            lines.append("")
            lines.extend(param_lines)
        return "\n".join(lines)

    # -- one exported curve ---------------------------------------------------

    @staticmethod
    def producer_line(producing_version: str | None, computation_revision: str | None) -> str:
        """Name the release and computation revision that made a fit."""
        line = f"Fitted by: {_recorded(producing_version and f'Asymmetry {producing_version}')}"
        if computation_revision is None:
            return line
        return f"{line} (computation revision {computation_revision})"

    @staticmethod
    def curve_lines(record: CurveRecord) -> list[str]:
        """Describe the fit behind one exported curve, one fact per line."""
        if not record.fitted:
            return [f"Model: {_recorded(record.model)}", "Preview: not fitted"]
        lines = [
            FitLog.producer_line(record.producing_version, record.computation_revision),
            f"Model: {_recorded(record.model)}",
            f"Fitted range: {_recorded(record.fit_range)}",
            *(record.statistics or ("Fit statistic: not recorded",)),
        ]
        if not record.parameters:
            return [*lines, "Parameters: not recorded"]
        rows = []
        for parameter in record.parameters:
            error = f" +/- {parameter.error:.4g}" if parameter.error is not None else ""
            if parameter.error is None and parameter.role != "fixed":
                error = " +/- not recorded"
            rows.append((f"{parameter.value:.8g}{error} {parameter.unit}".rstrip(), parameter))
        name_width = max(len(parameter.name) for _, parameter in rows)
        value_width = max(len(text) for text, _ in rows)
        lines.append("Parameters:")
        lines.extend(
            f"  {parameter.name:<{name_width}} = {text:<{value_width}}  {parameter.role}".rstrip()
            for text, parameter in rows
        )
        return lines

    # -- many records (export report) ---------------------------------------

    def format_report(
        self,
        records: Iterable[Mapping[str, Any]],
        *,
        header: str | None = None,
        titles: Iterable[str] | None = None,
        historical: Iterable[bool] | None = None,
    ) -> str:
        """Format several records into one report, blank-line separated."""
        title_iter = iter(titles) if titles is not None else iter(())
        historical_iter = iter(historical) if historical is not None else iter(())
        blocks: list[str] = []
        if header:
            blocks.append(header)
        for record in records:
            blocks.append(
                self.format_record(
                    record, title=next(title_iter, None), historical=next(historical_iter, False)
                )
            )
        return "\n\n".join(blocks) + "\n"

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _default_title(record: Mapping[str, Any]) -> str:
        ts = record.get("timestamp")
        return f"Fit {ts}" if ts else "Fit"

    def _chi_line(self, record: Mapping[str, Any]) -> str:
        reduced = record.get("reduced_chi_squared")
        _, label = fit_statistic_labels(record, ascii=True)
        reason = record.get("quality_reason") or ""
        if label is None or "reduced_chi_squared" not in record:
            return str(reason)
        if (
            reduced is None
            and spectral_weight_policy(record.get("input_attribution"))
            is SpectralWeightPolicy.UNKNOWN
        ):
            reduced = record.get("historical_reduced_chi_squared")
        objective = record.get("objective")
        quality = (record.get("quality") or {}) if objective is not None else {}
        dof = record.get("ndof")
        if dof is None and isinstance(quality, Mapping):
            dof = quality.get("dof")
        value = (
            "unavailable"
            if reduced is None or not math.isfinite(float(reduced))
            else _fmt(reduced, ".4f")
        )
        line = f"{label} = {value}"
        if dof is not None:
            line += f"  (nu={int(dof)})"
        verdict = quality.get("verdict") if isinstance(quality, Mapping) else None
        if verdict:
            low = quality.get("band_low")
            high = quality.get("band_high")
            confidence = quality.get("confidence")
            band = ""
            if low is not None and high is not None and confidence is not None:
                percentage = format_fit_confidence(confidence, compact=True)
                band = f"; target {_fmt(low, '.3f')}-{_fmt(high, '.3f')} at {percentage}"
            line += f"  [{verdict}{band}]"
        if record.get("quality_reason"):
            line += f"  [{record['quality_reason']}]"
        return line

    def _param_lines(self, record: Mapping[str, Any]) -> list[str]:
        parameters = record.get("parameters") or {}
        if not parameters:
            return []
        uncertainties = record.get("uncertainties") or {}
        asymmetric = record.get("uncertainties_asymmetric") or {}
        width = max((len(str(name)) for name in parameters), default=0)
        out: list[str] = []
        for name, value in parameters.items():
            text = f"  {str(name):<{width}} = {_fmt(value, self._value_format)}"
            sigma = uncertainties.get(name)
            if sigma is not None and math.isfinite(float(sigma)):
                text += f" +/- {_fmt(sigma, self._value_format)}"
            interval = asymmetric.get(name)
            if interval is not None and len(interval) == 2:
                lo, hi = interval
                text += f"  (+{_fmt(hi, self._value_format)} / {_fmt(lo, self._value_format)})"
            if unit := get_param_info(str(name)).unit:
                text += f" {unit}"
            out.append(text)
        return out
