"""Point each stored fit curve at its saved fit instead of a second copy of it."""

import math

from asymmetry.core.fitting.curve_record import CurveRecord, summary_record
from asymmetry.core.representation.base import DOMAIN_OF

_SINGLE = "single"


def _curve_key(stored: str) -> str:
    """A ``run|axis|fit`` key; the earliest projects omit the fit of a single one."""
    run, axis, fit_id = (*stored.split("|", 2), "", "")[:3]
    return f"{run}|{axis}|{fit_id or _SINGLE}"


def _drawn_labels(plot: dict) -> dict[str, str]:
    """The label of every curve the panel restores, by its storage key."""
    curves = {
        f"{run}||{_SINGLE}": curve for run, curve in (plot.get("fit_curves") or {}).items()
    } | {_curve_key(key): curve for key, curve in (plot.get("fit_curves_by_key") or {}).items()}
    if plot.get("fit_curve") and plot.get("fit_curve_run_number") is not None:
        curves.setdefault(f"{plot['fit_curve_run_number']}||{_SINGLE}", plot["fit_curve"])
    return {key: str(curve.get("label", "")) for key, curve in curves.items()}


def _saved_slots(data: dict, run: str, axis: str, fit_id: str, domain: str) -> dict[str, dict]:
    """Results that *fit_id* can name on a run, by representation type."""
    found = {}
    entries = [
        entry
        for key, identity in (
            ("datasets", "run_number"),
            ("combined_datasets", "combined_run_number"),
        )
        for entry in data.get(key) or ()
        if str(entry.get(identity)) == run
    ]
    for entry in entries:
        for rep_type in (kind for kind, owner in DOMAIN_OF.items() if owner == domain):
            fit_sets = ((entry.get("representations") or {}).get(rep_type) or {}).get("single_fits")
            # A run with one detector pair saves its fits without a projection.
            for projection in (axis, "") if fit_id == _SINGLE else tuple(fit_sets or ()):
                fit_set = (fit_sets or {}).get(projection) or {}
                wanted = fit_set.get("open_id") if fit_id == _SINGLE else fit_id.split(":", 1)[1]
                for slot in fit_set.get("fits") or ():
                    result = slot.get("result") or {}
                    if slot["fit_id"] == wanted and "parameters" in result:
                        found.setdefault(rep_type.value, result)
    return found


def _agrees(result: dict, meta: dict) -> bool:
    """Whether a saved result states every value, error and statistic copied with the curve."""
    parameters = meta.get("parameters")
    if parameters is None:
        return True
    values, errors = result.get("parameters") or {}, result.get("uncertainties") or {}
    copied = [(values.get(entry["name"]), entry["value"]) for entry in parameters]
    copied += [(errors.get(entry["name"]), entry["error"]) for entry in parameters]
    copied.append((result.get("chi_squared"), meta.get("chi_squared")))
    return len(parameters) == len(values) and all(
        saved == value for saved, value in copied if value is not None and math.isfinite(value)
    )


def _location(data: dict, key: str, meta: dict, domain: str) -> dict | None:
    """Where the project holds the curve's fit; ``None`` when no saved fit agrees with it."""
    run, axis, fit_id = key.split("|", 2)
    if fit_id != _SINGLE and not fit_id.startswith(f"{_SINGLE}:"):
        for series in data.get("batches") or ():
            result = (series.get("results_by_run") or {}).get(run)
            if str(series.get("batch_id")) == fit_id and result is not None:
                return {} if _agrees(result, meta) else None
        return None
    # Both spectra of a run share one plot, so only equal values settle whose fit this is.
    owners = [
        rep_type
        for rep_type, result in _saved_slots(data, run, axis, fit_id, domain).items()
        if _agrees(result, meta)
    ]
    saved_in = meta.get("saved_in")
    if saved_in is not None:
        return {"saved_in": saved_in} if saved_in in owners else None
    if len(owners) == 1:
        return {"saved_in": owners[0]}
    return {} if owners and meta.get("parameters") is None else None


def _attribution(data: dict, key: str, label: str, meta: dict, domain: str) -> dict:
    """What the project itself cannot say about one curve."""
    kept = {name: meta[name] for name in ("grouped_bunch_factor", "record") if name in meta}
    if "record" in kept:
        return kept
    formula, marker = meta.get("fit_function"), meta.get("saved_in")
    if marker == "preview" or (
        marker is None and key.endswith(f"|{_SINGLE}") and label in ("Preview", "Grouped Preview")
    ):
        return kept | {"record": CurveRecord(model=formula, fitted=False).to_dict()}
    parameters = meta.get("parameters") or ()
    # An empty marker is a fit that the project could not record.
    location = None if marker == "" else _location(data, key, meta, domain)
    if location is not None:
        return kept | location
    summary = {
        "chi_squared": meta.get("chi_squared"),
        "reduced_chi_squared": meta.get("reduced_chi_squared"),
        "parameters": {entry["name"]: entry["value"] for entry in parameters},
        "uncertainties": {entry["name"]: entry["error"] for entry in parameters},
    }
    return kept | {"record": summary_record(summary, model=formula, fit_range=None).to_dict()}


def migrate_curve_metadata(data: dict) -> None:
    """Keep a fit's values beside its curve only where no saved fit holds them."""
    plot = data.get("plot_state")
    if not isinstance(plot, dict):
        return
    for panel, domain in ((plot, "time"), (plot.get("frequency_plot_state"), "frequency")):
        if not isinstance(panel, dict) or not panel.keys() & {
            "fit_metadata",
            "fit_metadata_by_key",
        }:
            continue
        metadata = {
            f"{run}||{_SINGLE}": meta
            for run, meta in (panel.pop("fit_metadata", None) or {}).items()
        } | {
            _curve_key(key): meta for key, meta in (panel.get("fit_metadata_by_key") or {}).items()
        }
        panel["fit_metadata_by_key"] = {
            key: _attribution(data, key, label, metadata[key], domain)
            for key, label in _drawn_labels(panel).items()
            if key in metadata
        }
