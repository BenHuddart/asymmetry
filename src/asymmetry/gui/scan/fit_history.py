"""Present captured scan executions without calling scientific optimizers."""

from html import escape

import numpy as np

from asymmetry.core.fitting.scan_history import ScanFitHistory

MISSING_RESULT = (
    "Saved fit settings have no captured numerical result. "
    "Use Fit baseline, Fit peaks, or Fit RF resonance explicitly to obtain a new result."
)


def fit_settings(view, kind):
    """Select the controls that determine this fit's applicability; peak names do not."""
    state = view.analysis_state()
    state["peaks"] = [peak[:4] for peak in state["peaks"]]
    keys = ["x_key", "derivative"]
    keys += {
        "baseline": ["regions", "baseline_model"],
        "peaks": ["peaks"],
        "rf": ["rf_nu", "rf_a_mu", "rf_a_p"],
    }[kind]
    return {key: state[key] for key in keys}


def present_fit(window, record):
    """Derive readouts from retained results and draw the sampled prediction."""
    view = window._alc_scan_view
    fit = record.fit_result()
    x = np.asarray(record.support["x"], dtype=float)
    curve = np.asarray(record.prediction, dtype=float)
    if record.kind == "baseline":
        window._scan.baseline = record.baseline_result()
        view.show_baseline_overlay(x, curve)
        view.set_rf_results("")
        return
    if record.kind == "rf":
        a_mu = fit.parameters["A_mu"].value
        a_p = fit.parameters["A_p"].value
        summary = (
            f"A_µ = {a_mu:.2f} ± {fit.uncertainties.get('A_mu', 0.0):.2f} MHz, "
            f"A_p = {a_p:.2f} ± {fit.uncertainties.get('A_p', 0.0):.2f} MHz "
            f"(χ²/dof = {fit.reduced_chi_squared:.2g})"
        )
        window._scan.baseline = None
        view._baseline_curve = None
        view._peaks_results.setText("")
        view.set_rf_results(summary)
    else:
        results, lines = [], []
        for i, peak in enumerate(record.peak_estimates()):
            (b0, b0_error), (fwhm, fwhm_error), (amp, amp_error) = (
                peak.centre,
                peak.fwhm,
                peak.amplitude,
            )
            label = {"GaussianLCR": "Gaussian", "LorentzianLCR": "Lorentzian"}[peak.component]
            results.append({"f": amp, "B0": b0, "Bwid": peak.width[0]})
            lines.append(
                f"{escape(view._peaks_table.peak_name(i))} ({label}): "
                f"B₀ = {b0:.4g} ± {b0_error:.2g} G, "
                f"FWHM = {fwhm:.4g} ± {fwhm_error:.2g} G, "
                f"amp = {amp:.3g} ± {amp_error:.2g} %"
            )
        lines.append("Uncertainties include the fitted baseline.")
        view.set_peak_results(results, "\n".join(lines))
        view.set_rf_results("")
    view.show_fit_overlay(x, curve)


def publish_fit(window, record):
    """Publish a current captured execution, retaining post-fit peak seed applicability."""
    from dataclasses import replace

    view = window._alc_scan_view
    kind = record.kind
    present_fit(window, record)
    # The peak table uses fitted values as the next request's seeds.
    record = replace(record, settings=fit_settings(view, kind))
    view.fit_history.capture(record)
    view.set_fit_history_status(MISSING_RESULT if view.fit_history.missing else "")


def restore_fits(window, data):
    """Restore applicable captured history; missing numbers remain unavailable."""
    view = window._alc_scan_view
    history = ScanFitHistory.from_dict(data)
    view.fit_history = history
    scan = window._scan.display_scan(view.x_key())
    for kind in ("baseline", "peaks", "rf"):
        index = history.active.get(kind)
        if index is None:
            continue
        record = history.records[index]
        if (
            scan is None
            or not record.matches(scan, fit_settings(view, kind))
            or (kind == "peaks" and record.baseline_index != history.active.get("baseline"))
        ):
            history.invalidate(kind)
            continue
        present_fit(window, record)
    view.set_fit_history_status(MISSING_RESULT if history.missing else "")
