"""Point each stored fit curve at its saved fit instead of a second copy of it."""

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
    for entry in (*(data.get("datasets") or ()), *(data.get("combined_datasets") or ())):
        if str(entry.get("run_number")) != run:
            continue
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


def _attribution(data: dict, key: str, label: str, meta: dict, domain: str) -> dict:
    """What the project itself cannot say about one curve."""
    kept = {
        name: meta[name] for name in ("grouped_bunch_factor", "saved_in", "record") if name in meta
    }
    if "record" in kept:
        return kept
    run, axis, fit_id = key.split("|", 2)
    formula = meta.get("fit_function")
    if fit_id == _SINGLE and (label in ("Preview", "Grouped Preview") and "saved_in" not in kept):
        return kept | {"record": CurveRecord(model=formula, fitted=False).to_dict()}

    values = {entry["name"]: entry["value"] for entry in meta.get("parameters") or ()}
    if fit_id == _SINGLE or fit_id.startswith(f"{_SINGLE}:"):
        # Both spectra of a run share one plot, so only equal values settle whose fit this is.
        owners = [
            rep_type
            for rep_type, result in _saved_slots(data, run, axis, fit_id, domain).items()
            if not values or result["parameters"] == values
        ]
        if len(owners) == 1:
            return kept | {"saved_in": owners[0]}
        if owners and not values:
            return kept
    elif any(
        str(series.get("batch_id")) == fit_id and run in (series.get("results_by_run") or {})
        for series in data.get("batches") or ()
    ):
        return kept
    summary = {
        "chi_squared": meta.get("chi_squared"),
        "reduced_chi_squared": meta.get("reduced_chi_squared"),
        "parameters": values,
        "uncertainties": {entry["name"]: entry["error"] for entry in meta.get("parameters") or ()},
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
