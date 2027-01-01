"""Find the fit behind each displayed curve when a plot is exported."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.curve_record import CurveRecord, fitted_range_text, summary_record
from asymmetry.core.fitting.fit_log import FitLog
from asymmetry.core.fitting.result_summary import fit_result_summary
from asymmetry.core.representation import RepresentationType
from asymmetry.core.representation.curve_records import (
    grouped_slot_record,
    series_record,
    slot_record,
)
from asymmetry.gui.utils.recipe_export import write_comment

#: The fit ids of a run's open single fit, and the prefix of its other saved fits.
SINGLE_FIT_ID = "single"
SAVED_FIT_ID_PREFIX = "single:"

#: Instead of a place in the project: a completed fit it could not record, and a
#: curve drawn from the form without fitting.
UNSAVED = ""
PREVIEW = "preview"

CurveKey = tuple[int, str | None, str]
SavedFitRecord = Callable[[CurveKey, str | None], CurveRecord | None]


def write_curve_record(stream, record: CurveRecord) -> None:
    for line in FitLog.curve_lines(record):
        write_comment(stream, f" {line}")


def curve_metadata(
    fit_result: object | None,
    formula: str | None,
    grouped_bunch_factor: int | None,
    saved_in: str | None,
) -> dict[str, Any]:
    """Describe a drawn curve; a :class:`CurveRecord` belongs to a fit saved nowhere else.

    *saved_in* is where the project holds the fit when the curve's key does not
    settle it: a series id, the representation type of a single fit (one frequency
    plot shows FFT and MaxEnt fits), :data:`UNSAVED` or :data:`PREVIEW`.
    """
    meta: dict[str, Any] = {} if saved_in is None else {"saved_in": saved_in}
    if grouped_bunch_factor is not None:
        meta["grouped_bunch_factor"] = grouped_bunch_factor
    if isinstance(fit_result, CurveRecord):
        return meta | {"record": fit_result.to_dict()}
    if fit_result is not None:
        meta["chi_squared"] = float(fit_result.chi_squared)
        meta["reduced_chi_squared"] = float(fit_result.reduced_chi_squared)
        meta["parameters"] = [
            {
                "name": p.name,
                "value": float(p.value),
                "error": float(fit_result.uncertainties.get(p.name, float("nan"))),
            }
            for p in fit_result.parameters
        ]
    if formula:
        meta["fit_function"] = str(formula)
    return meta


def displayed_curve_record(
    key: CurveKey, label: str, metadata: dict[str, Any], saved: SavedFitRecord
) -> CurveRecord:
    """The provenance of one displayed curve, from its saved fit wherever there is one."""
    if "record" in metadata:
        return CurveRecord.from_dict(metadata["record"])
    formula = metadata.get("fit_function")
    saved_in = metadata.get("saved_in")
    # Older projects mark a preview only by its label, which a renamed fit can share.
    unmarked_preview = saved_in is None and key[2] == SINGLE_FIT_ID and label == "Preview"
    if saved_in == PREVIEW or unmarked_preview:
        return CurveRecord(model=formula, fitted=False)
    record = None if saved_in == UNSAVED else saved(key, saved_in)
    if record is not None:
        return record
    parameters = metadata.get("parameters") or []
    summary = {
        "chi_squared": metadata.get("chi_squared"),
        "reduced_chi_squared": metadata.get("reduced_chi_squared"),
        "parameters": {entry["name"]: entry["value"] for entry in parameters},
        "uncertainties": {entry["name"]: entry["error"] for entry in parameters},
    }
    return summary_record(summary, model=formula, fit_range=None)


@dataclass(frozen=True)
class CountFitSelection:
    """What a count fit was launched with; the controls may change while it runs."""

    model: CompositeModel
    t_min: float | None
    t_max: float | None
    exclude: tuple[float, float] | None

    def overlays(self, build, *fit) -> dict:
        """Curves that *build* samples over the fitted selection (empty on failure)."""
        try:
            return build(*fit, t_min=self.t_min, t_max=self.t_max, exclude=self.exclude)
        except ValueError:
            return {}

    def records(self, results: dict[int, Any], shared: tuple[str, ...] = ()) -> dict:
        """Describe the fit per detector group, naming what both groups *shared*."""
        window = fitted_range_text([(self.t_min, self.t_max)], "µs", exclude=self.exclude)
        return {
            group_id: summary_record(
                fit_result_summary(result),
                model=self.model.formula_string(),
                fit_range=window,
                roles={
                    name: "global" if name in shared else "local"
                    for name in result.parameters.names
                }
                if shared
                else None,
            )
            for group_id, result in results.items()
        }


def _grouped_record(project, member: int, saved_in: str | None) -> CurveRecord | None:
    """One detector group's fit; an older curve is attributed only when one fit matches."""
    # A group's synthetic key is -(1000 * source run + group).
    representation = project.representation(abs(member) // 1000, RepresentationType.TIME_GROUPS)
    records = {
        batch_id: series_record(series, member)
        for batch_id, series in project.batches.items()
        if series.member_kind == "groups"
    }
    if representation is not None:
        records[RepresentationType.TIME_GROUPS.value] = grouped_slot_record(
            representation.fit, member
        )
    if saved_in is not None:
        return records.get(saved_in)
    found = [record for record in records.values() if record is not None]
    return found[0] if len(found) == 1 else None


def saved_fit_record(window, panel, key: CurveKey, saved_in: str | None) -> CurveRecord | None:
    """Look up the project's fit for the curve *panel* stores under *key*."""
    run_number, axis_key, fit_id = key
    project = window._project_model
    if fit_id != SINGLE_FIT_ID and not fit_id.startswith(SAVED_FIT_ID_PREFIX):
        series = project.batch(fit_id)
        return series_record(series, run_number) if series is not None else None
    if run_number < 0:
        return _grouped_record(project, run_number, saved_in)
    for rep_type in RepresentationType:
        representation = project.representation(run_number, rep_type)
        if representation is None or window._plot_panel_for_rep(rep_type) is not panel:
            continue
        if fit_id != SINGLE_FIT_ID:
            for _, slot in representation.iter_fit_slots():
                if fit_id == SAVED_FIT_ID_PREFIX + slot.fit_id:
                    return slot_record(slot, rep_type.domain)
        elif rep_type == (saved_in or window._active_representation_type()):
            # A run with one detector pair saves its fits without a projection.
            slot = representation.fit_for(axis_key)
            if slot.is_empty():
                slot = representation.fit_for(None)
            return slot_record(slot, rep_type.domain)
    return None
