"""Trend the fitted peaks of retained integral scans against temperature."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from statistics import fmean

from asymmetry.core.fitting.scan_history import ScanFitHistory
from asymmetry.core.project.json_values import encode_non_finite
from asymmetry.core.representation.series import FitPublicationRef, FitSeries

#: Marks a derived trend that follows one named peak across scans.
PEAK_TREND_KIND = "scan_peak_trend"

CENTRE = "B0 (G)"
FWHM = "FWHM (G)"
AMPLITUDE = "Amplitude (%)"


def scan_temperatures(scan: FitSeries) -> list[float | None]:
    """The recorded temperature (K) of each included run, None where the file has none."""
    excluded = set(scan.extra.get("excluded_runs", ()))
    return [
        (result.get("coordinates") or {}).get("temperature")
        for run, result in scan.results_by_run.items()
        if run not in excluded
    ]


def peak_fit_publication(scan: FitSeries) -> str | None:
    """Identify a scan's current peak fit and peak names, or None without a current fit.

    Equal inputs, results and names give equal identities, so reopening a project
    keeps a trend current while a refit or a renamed peak does not.
    """
    history = scan.extra.get("fit_history") or {"active": {}}
    if "peaks" not in history["active"]:
        return None
    names = [peak[4] for peak in scan.extra["peaks"]]
    fits = [history["records"][history["active"][kind]] for kind in ("baseline", "peaks")]
    text = json.dumps(encode_non_finite([names, fits]), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _peak_rows(scan: FitSeries, label: str) -> dict[str, dict] | str:
    """One trend row for each named peak of *scan*, or why it has none."""
    if peak_fit_publication(scan) is None:
        return "has no current peak fit"
    history = ScanFitHistory.from_dict(scan.extra["fit_history"])
    record = history.records[history.active["peaks"]]
    if record.support["order_key"] != "field":
        return "was not fitted against B (G)"
    temperatures = scan_temperatures(scan)
    if None in temperatures:
        return "has runs with no recorded temperature (rebuild an older scan to record it)"
    low, high = min(temperatures), max(temperatures)
    fit = record.fit_result()
    rows = {}
    for peak, estimate in zip(scan.extra["peaks"], record.peak_estimates(), strict=True):
        measured = {
            CENTRE: estimate.centre,
            FWHM: estimate.fwhm,
            AMPLITUDE: estimate.amplitude,
        }
        rows[peak[4]] = {
            "success": True,
            "computation_revision": record.support["computation_revision"],
            "run_label": label if low == high else f"{label} ({low:g}–{high:g} K)",
            "temperature": low if low == high else fmean(temperatures),
            "field": None,
            "parameters": {name: value for name, (value, _error) in measured.items()},
            "uncertainties": {name: error for name, (_value, error) in measured.items()},
            "chi_squared": fit.chi_squared,
            "reduced_chi_squared": fit.reduced_chi_squared,
        }
    return rows


def scan_peak_trends(
    scans: Sequence[FitSeries],
    labels: Mapping[str, str],
    batch_id_for: Callable[[str], str],
) -> tuple[list[FitSeries], list[str]]:
    """Collect one derived series per peak name, with one row per scan that has that peak.

    Peaks are matched by name, because lines can cross or vanish between scans.
    A scan's temperature is its runs' shared recorded value, or their mean when
    they differ. Returns the trends, and the reason each other scan was left out.
    Raises ``ValueError`` when fewer than two scans can contribute, or when two
    of them share a run and so are not independent.
    """
    collected: dict[str, list[tuple[FitSeries, dict]]] = {}
    skipped, owners, used = [], {}, 0
    for scan in scans:
        label = labels[scan.batch_id]
        rows = _peak_rows(scan, label)
        if isinstance(rows, str):
            skipped.append(f"{label} {rows}")
            continue
        for run in scan.member_run_numbers:
            if (owner := owners.setdefault(run, label)) != label:
                raise ValueError(f"{owner} and {label} share run {run}.")
        used += 1
        for name, row in rows.items():
            collected.setdefault(name, []).append((scan, row))
    if used < 2:
        raise ValueError(
            "; ".join(["Fit the peaks of at least two scans against B (G) first", *skipped]) + "."
        )
    trends = []
    for name, entries in collected.items():
        entries.sort(key=lambda entry: entry[1]["temperature"])
        keys = range(-1_100_000_000, -1_100_000_000 - len(entries), -1)
        trends.append(
            FitSeries(
                batch_id_for(name),
                scans[0].rep_type,
                label=f"{name} vs temperature",
                member_kind="trend",
                member_run_numbers=list(keys),
                order_key="temperature",
                results_by_run={key: row for key, (_scan, row) in zip(keys, entries, strict=True)},
                shared_trend_sources={
                    key: FitPublicationRef(scan.batch_id, peak_fit_publication(scan))
                    for key, (scan, _row) in zip(keys, entries, strict=True)
                },
                extra={"kind": PEAK_TREND_KIND, "peak": name},
            )
        )
    return trends, skipped
