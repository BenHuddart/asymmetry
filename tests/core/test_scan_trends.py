"""Peak trends collected from scripted scan fits, without the GUI."""

import json

import numpy as np
import pytest

from asymmetry.core.fitting.field_scan import (
    as_composite_model,
    fit_scan_baseline,
    fit_scan_peaks,
)
from asymmetry.core.fitting.scan_history import ScanFitHistory, ScanFitRecord
from asymmetry.core.representation import RepresentationType
from asymmetry.core.representation.series import FitSeries
from asymmetry.core.transform.integral import FieldScan
from asymmetry.core.transform.units import ASYMMETRY_PERCENT
from asymmetry.core.workflow.scan_trends import peak_fit_publication, scan_peak_trends

REGIONS = [(0.0, 300.0), (1200.0, 2000.0)]


def _scan(scan_id, first_run, peaks, temperatures, *, order_key="field"):
    """A fitted scan with one ``{name: (component, B0, FWHM)}`` dip per peak, depth 4 %."""
    x = np.arange(0.0, 2001.0, 20.0)
    runs = list(range(first_run, first_run + x.size))
    model = as_composite_model([component for component, _b0, _fwhm in peaks.values()])
    truth = {}
    for i, (_component, b0, fwhm) in enumerate(peaks.values()):
        values = {"f": -4.0, "B0": b0, "Bwid": fwhm / model.components[i].fwhm_factor}
        truth |= {model.component_param_name(i, key): value for key, value in values.items()}
    value = 20.0 + model.function(x, **truth)
    scan = FieldScan(
        x, value, np.full(x.size, 0.05), runs, order_key, "integral", units=ASYMMETRY_PERCENT
    )
    baseline = fit_scan_baseline(scan, REGIONS, model="Constant")
    fitted = fit_scan_peaks(baseline, model, initial=truth)
    constant = as_composite_model("Constant")
    history = ScanFitHistory()
    settings = {"regions": REGIONS}
    history.capture(
        ScanFitRecord.capture("baseline", scan, settings, constant, baseline.fit, baseline.baseline)
    )
    history.capture(
        ScanFitRecord.capture(
            "peaks",
            scan,
            {},
            model,
            fitted.fit,
            value,
            baseline_index=0,
            covariance=fitted.covariance,
            effective_dof=fitted.effective_dof,
        )
    )
    temperatures = np.broadcast_to(np.asarray(temperatures, dtype=object), x.size)
    return FitSeries(
        scan_id,
        RepresentationType.TIME_FB_ASYMMETRY,
        member_run_numbers=runs,
        results_by_run={
            run: {"success": True, "coordinates": {"temperature": t}}
            for run, t in zip(runs, temperatures, strict=True)
        },
        extra={
            "kind": "alc_scan",
            "peaks": [[c, str(b0), "", "", name] for name, (c, b0, _f) in peaks.items()],
            "fit_history": history.to_dict(),
        },
    ), fitted


def _collect(*scans):
    return scan_peak_trends(scans, {s.batch_id: s.batch_id for s in scans}, lambda name: name)


def test_peaks_are_matched_by_name_and_widths_are_comparable():
    # The lines cross, change order in the table and change line shape.
    hot, _ = _scan("hot", 1, {"A": ("GaussianLCR", 500, 90), "B": ("GaussianLCR", 900, 60)}, 300.0)
    cold, fitted = _scan(
        "cold", 1001, {"B": ("LorentzianLCR", 600, 60), "A": ("LorentzianLCR", 850, 90)}, 10.0
    )
    trends, skipped = _collect(hot, cold)
    assert skipped == []
    rows = {t.batch_id: list(t.results_by_run.values()) for t in trends}
    assert [r["temperature"] for r in rows["A"]] == [10.0, 300.0]
    assert [r["parameters"]["B0 (G)"] for r in rows["A"]] == pytest.approx([850, 500], abs=2)
    assert [r["parameters"]["FWHM (G)"] for r in rows["A"]] == pytest.approx([90, 90], abs=3)
    assert [r["parameters"]["B0 (G)"] for r in rows["B"]] == pytest.approx([600, 900], abs=2)
    # Errors carry the baseline covariance, and a Lorentzian FWHM is twice its fitted width.
    names, covariance = fitted.covariance
    width_error = np.sqrt(np.diag(covariance))[list(names).index("Bwid_2")]
    assert rows["A"][0]["uncertainties"]["FWHM (G)"] == pytest.approx(2 * width_error)


def test_a_vanished_peak_leaves_a_shorter_trend():
    both, _ = _scan("a", 1, {"A": ("GaussianLCR", 500, 90), "B": ("GaussianLCR", 900, 60)}, 300.0)
    one, _ = _scan("b", 1001, {"A": ("GaussianLCR", 500, 90)}, 10.0)
    trends, _ = _collect(both, one)
    assert {t.batch_id: len(t.results_by_run) for t in trends} == {"A": 2, "B": 1}


def test_unequal_temperatures_give_their_mean_and_show_the_range():
    peak = {"A": ("GaussianLCR", 700, 90)}
    drift = np.linspace(9.0, 11.0, 101)
    (trend,), _ = _collect(_scan("drift", 1, peak, drift)[0], _scan("hot", 1001, peak, 300.0)[0])
    row = next(iter(trend.results_by_run.values()))
    assert row["temperature"] == pytest.approx(10.0)
    assert row["run_label"] == "drift (9–11 K)"


def test_scans_that_cannot_contribute_are_explained():
    peak = {"A": ("GaussianLCR", 700, 90)}
    good, other = _scan("a", 1, peak, 10.0)[0], _scan("b", 1001, peak, 20.0)[0]
    bare = _scan("bare", 2001, peak, None)[0]
    axis = _scan("axis", 3001, peak, 30.0, order_key="temperature")[0]
    unfitted = _scan("raw", 4001, peak, 40.0)[0]
    unfitted.extra["fit_history"]["active"].pop("peaks")
    (trend,), skipped = _collect(good, other, bare, axis, unfitted)
    assert len(trend.results_by_run) == 2
    assert skipped == [
        "bare has runs with no recorded temperature (rebuild an older scan to record it)",
        "axis was not fitted against B (G)",
        "raw has no current peak fit",
    ]
    with pytest.raises(ValueError, match="at least two scans.*raw has no current peak fit"):
        _collect(good, unfitted)
    with pytest.raises(ValueError, match="a and copy share run 1"):
        _collect(good, _scan("copy", 1, peak, 50.0)[0])


def test_publication_survives_json_and_follows_fit_and_names():
    scan, _ = _scan("a", 1, {"A": ("GaussianLCR", 700, 90)}, 10.0)
    before = peak_fit_publication(scan)
    scan.extra = json.loads(json.dumps(scan.extra))
    assert peak_fit_publication(scan) == before
    scan.extra["peaks"][0][4] = "renamed"
    assert peak_fit_publication(scan) not in {before, None}
    del scan.extra["fit_history"]["active"]["peaks"]
    assert peak_fit_publication(scan) is None
