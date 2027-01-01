"""Read an exported curve's provenance from the saved fit that owns it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.curve_record import CurveRecord, fitted_range_text, summary_record
from asymmetry.core.representation.base import FitSlot
from asymmetry.core.representation.naming import DOMAIN_UNITS
from asymmetry.core.representation.series import FitSeries


def _formula(model: dict | None) -> str | None:
    if model is None:
        return None
    return CompositeModel.from_dict(model, allow_missing=True).formula_string()


def _range(window: Mapping[str, float | None] | None, domain: str) -> str | None:
    if window is None:
        return None
    return fitted_range_text([(window["min"], window["max"])], DOMAIN_UNITS[domain])


def slot_record(slot: FitSlot, domain: str) -> CurveRecord | None:
    """The saved single fit on a run's projection; ``None`` without a result."""
    if not slot.result or "parameters" not in slot.result:
        return None
    return summary_record(
        slot.result,
        model=_formula(slot.model),
        fit_range=_range(slot.fit_range, domain) or slot.result.get("fit_range"),
    )


def grouped_slot_record(slot: FitSlot, member: int) -> CurveRecord | None:
    """One detector group of a single run's grouped fit."""
    summary = ((slot.result or {}).get("groups") or {}).get(str(member))
    if summary is None:
        return None
    return summary_record(
        summary,
        model=_formula(slot.model),
        fit_range=summary.get("fit_range"),
        roles=slot.result.get("param_roles"),
    )


def series_record(series: FitSeries, member: int) -> CurveRecord | None:
    """One fitted member of a series, with the roles its parameters were fitted in."""
    summary: dict[str, Any] | None = series.results_by_run.get(member)
    if summary is None:
        return None
    roles = dict.fromkeys(series.nuisance_params, "local") | series.param_roles
    roles |= {
        name: "shared" if shared == name else f"shared as {shared}"
        for name, shared in series.shared_params.items()
    }
    window = series.recipe["fit_range"]
    # An unbounded recipe window means "as fitted, unknown" (see default_recipe).
    bounded = window["min"] is not None or window["max"] is not None
    text = _range(window, series.rep_type.domain) if bounded else summary.get("fit_range")
    return summary_record(
        summary, model=_formula(series.canonical_model), fit_range=text, roles=roles
    )
