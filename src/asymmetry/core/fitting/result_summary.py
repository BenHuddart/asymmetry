"""Shared, JSON-serialisable summary of a fit result.

Both the run-batch and grouped-series recording paths convert a
:class:`~asymmetry.core.fitting.engine.FitResult` into the same compact shape so
a :attr:`~asymmetry.core.representation.series.FitSeries.results_by_run` entry
has one canonical structure for parameter trending.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from asymmetry.core.fitting.engine import FitResult
from asymmetry.core.fitting.fit_quality import (
    assess_fit_quality,
    infer_historical_dof,
    quality_inapplicability_reason,
    recorded_statistic,
)
from asymmetry.core.fitting.likelihood import Objective
from asymmetry.core.fitting.member_quality import member_quality_flags, parameters_at_bound
from asymmetry.core.fitting.spectral_weights import (
    SpectralWeightPolicy,
    spectral_quality_reason,
    spectral_weight_policy,
)
from asymmetry.core.fitting.trend_result import ParameterModelFitResult, trend_fit_statistics

__all__ = [
    "fit_result_summary",
    "fit_result_covariance_map",
    "fit_result_fixed_parameters",
    "fit_result_uncertainties",
    "fit_statistic_labels",
    "parameters_at_bound",
    "recorded_fit_uncertainties",
    "reduced_statistic_label",
    "reduced_statistic_summary",
]

#: Default two-sided confidence level R for the χ² good/poor/overdone verdict.
#: Muon-tuned to 0.999 (WiMDA's own clamp ceiling): high-statistics muon fits
#: routinely sit at ν of several hundred to a few thousand, where the band is
#: narrow, and in muon practice χ²ᵣ ≈ 1.05–1.2 at large ν is excellent. At the
#: WiMDA algorithm default R = 0.95 the band at ν ≈ 500 is only ~[0.88, 1.13], so
#: a routine χ²ᵣ ≈ 1.2 was alarmed as "poor" in red (corpus finding #6). The band
#: *math* (``assess_fit_quality``) is unchanged and follows WiMDA — this is the
#: product default for the verdict shown, and it stays user-tunable in
#: Options ▸ "Fit quality confidence". The ``confidence`` argument below threads
#: the configured value through; the core helper keeps the 0.95 algorithm default.
FIT_QUALITY_CONFIDENCE = 0.999

#: A "poor"/"overdone" verdict whose χ²ᵣ is within this absolute margin of 1.0 is
#: numerically near-ideal and only flips out of the band because the confidence
#: interval tightens as ν grows (the cuprate χ²ᵣ=1.10/ν=1927 case). The verdict
#: itself is unchanged — this flag only lets the GUI soften an alarming chip into
#: a "marginal" reading. (Errors after ``rebin`` are propagated correctly, so a
#: genuinely high χ²ᵣ — e.g. 6–22 after bunching — is NOT within this margin and
#: stays a true "poor": we surface that honestly rather than rescale errors.)
_CHI2_MARGINAL_ABS_TOL = 0.2


# A display threshold for an asymptotic approximation, not a sparse-count calibration.
_POISSON_MIN_EXPECTED_COUNT = 5.0


def reduced_statistic_label(objective: Objective | str | None, *, ascii: bool = False) -> str:
    """Name the recorded objective without inferring it from a stored numeric field."""
    if objective is None:
        return "Fit statistic/nu" if ascii else "Fit statistic/ν"
    if Objective(objective) is Objective.POISSON:
        return "Poisson deviance/nu" if ascii else "Poisson deviance/ν"
    return "chi^2/nu" if ascii else "χ²/ν"


def fit_statistic_labels(summary: Mapping, *, ascii: bool = False) -> tuple[str, str | None]:
    """Label the objective value and any meaningful reduced statistic."""
    policy = spectral_weight_policy(summary.get("input_attribution"))
    if policy is SpectralWeightPolicy.UNIT:
        return "Residual sum of squares", None
    if policy is SpectralWeightPolicy.UNKNOWN:
        return (
            "Historical fit statistic",
            "Historical fit statistic/nu" if ascii else "Historical fit statistic/ν",
        )
    reduced = reduced_statistic_label(summary.get("objective"), ascii=ascii)
    if policy is not None:
        reduced = f"Approximate {reduced}"
    return reduced.removesuffix("/nu" if ascii else "/ν"), reduced


def reduced_statistic_summary(summaries: Sequence[Mapping], *, mean: bool = False) -> str:
    """Describe homogeneous reduced statistics without pooling unknown likelihoods."""
    if not summaries:
        return ""
    policies = {spectral_weight_policy(summary.get("input_attribution")) for summary in summaries}
    if SpectralWeightPolicy.UNIT in policies:
        if len(policies) == 1:
            return "Unit weights · residual sums of squares"
        return "Mixed spectral weights · see member results."
    if SpectralWeightPolicy.UNKNOWN in policies:
        return "Spectral weighting unknown."
    if None in policies and len(policies) > 1:
        return "Mixed fit objectives."
    objectives = {summary.get("objective") for summary in summaries}
    if len(objectives) != 1:
        return "Mixed fit objectives."
    objective = next(iter(objectives))
    if objective is None:
        return "Fit objective was not recorded."
    values = [
        float(summary["reduced_chi_squared"])
        for summary in summaries
        if isinstance(summary.get("reduced_chi_squared"), (int, float))
        and math.isfinite(summary["reduced_chi_squared"])
    ]
    if not values:
        return ""
    _, label = fit_statistic_labels(summaries[0])
    if mean:
        return f"average {label} = {sum(values) / len(values):.4f}"
    extent = f"{min(values):.3g}–{max(values):.3g}" if len(values) > 1 else f"{values[0]:.3g}"
    return f"{label} {extent}"


def _observation_quality_reason(fit_result: FitResult) -> str | None:
    """Explain when the selected likelihood has no displayed χ² approximation."""
    if reason := spectral_quality_reason(fit_result.input_attribution):
        return reason
    if fit_result.objective is Objective.POISSON:
        minimum = fit_result.minimum_expected_count
        if minimum is None:
            return "Poisson expected counts were not recorded; no χ² quality verdict is available."
        if minimum < _POISSON_MIN_EXPECTED_COUNT:
            return "Poisson deviance has no χ² quality verdict when any fitted expected count is below 5."
    return None


def _quality_summary(
    chi_squared: float, dof: int | None, confidence: float, objective: Objective
) -> dict | None:
    """Summarise the two-sided χ² band for an applicable objective."""
    if dof is None:
        return None
    quality = assess_fit_quality(chi_squared, dof, confidence)
    if quality.verdict is None or not all(
        math.isfinite(v) for v in (quality.chi2_reduced, quality.band_low, quality.band_high)
    ):
        return None
    chi2_reduced = float(quality.chi2_reduced)
    # Only soften "poor": a near-unity χ²ᵣ that reads poor purely because the band
    # tightens at high ν is the alarming case to defuse. "overdone" already renders
    # in a non-alarming accent ("suspicious, not bad"), so it is left as-is.
    marginal = quality.verdict == "poor" and abs(chi2_reduced - 1.0) <= _CHI2_MARGINAL_ABS_TOL
    return {
        "verdict": quality.verdict,
        "assumption": (
            "χ² laws are approximate for nonlinear or bounded fits."
            if objective is Objective.GAUSSIAN
            else "The Poisson deviance uses an approximate χ² law; fitted expected counts are at least 5."
        ),
        "chi2_reduced": chi2_reduced,
        "band_low": float(quality.band_low),
        "band_high": float(quality.band_high),
        "confidence": float(quality.confidence),
        "dof": int(quality.dof),
        # Additive presentation hint: χ²ᵣ is numerically near 1 and only reads
        # "poor" because the band is tight at this ν. Verdict itself unchanged.
        "marginal": bool(marginal),
    }


def fit_result_covariance_map(fit_result: FitResult) -> dict[str, dict[str, float]] | None:
    """Name a member covariance by parameter for persistence and propagation."""
    if fit_result.covariance is None:
        return None
    cov = np.asarray(fit_result.covariance, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        return None

    order = list(fit_result.covariance_parameters)
    if not order:
        order = [p.name for p in fit_result.parameters if p.name in fit_result.uncertainties]
    if len(order) != cov.shape[0]:
        return None

    out: dict[str, dict[str, float]] = {}
    for i, name_i in enumerate(order):
        row: dict[str, float] = {}
        for j, name_j in enumerate(order):
            val = float(cov[i, j])
            if np.isfinite(val):
                row[name_j] = val
        if row:
            out[name_i] = row
    return out or None


def fit_result_fixed_parameters(fit_result: FitResult) -> list[str]:
    """Identify fixed inputs without overriding a separately recorded uncertainty."""
    return [
        parameter.name
        for parameter in fit_result.parameters
        if parameter.fixed and fit_result.uncertainties.get(parameter.name, 0.0) == 0.0
    ]


def fit_result_uncertainties(fit_result: FitResult) -> dict[str, float]:
    """Preserve captured errors; fill missing free errors as unknown, fixed as exact."""
    return {str(name): float(value) for name, value in fit_result.uncertainties.items()} | {
        parameter.name: float(
            fit_result.uncertainties.get(parameter.name, 0.0 if parameter.fixed else math.nan)
        )
        for parameter in fit_result.parameters
    }


def recorded_fit_uncertainties(
    errors: Mapping[str, float | None] | None,
    names: Iterable[str] | None = None,
) -> dict[str, float]:
    """Read recorded errors, representing unavailable entries with NaN."""
    errors = errors or {}
    return {
        str(name): math.nan if (value := errors.get(name)) is None else float(value)
        for name in (errors if names is None else names)
    }


def recorded_reduced_statistic(summary: Mapping[str, Any]) -> float | None:
    """The reduced statistic, or the one a fit without a point count recorded."""
    reduced = summary.get("reduced_chi_squared")
    if reduced is None and summary.get("ndof") is None:
        return summary.get("historical_reduced_chi_squared")
    return reduced


def fit_result_summary(
    fit_result: FitResult | ParameterModelFitResult,
    *,
    confidence: float = FIT_QUALITY_CONFIDENCE,
    extra_flags: Sequence[str] = (),
) -> dict:
    """Record fit statistics and the quality verdict at the given confidence.

    A trend fit's effective weighting determines whether the verdict applies.
    For a run fit, this also records the likelihood and parameters. A Poisson
    fit's minimum fitted expectation covers the whole objective, including
    coupled members. MINOS intervals are signed offsets and HESSE uncertainties
    remain symmetric. Trend inclusion is independent of advisory member flags.
    """
    if isinstance(fit_result, ParameterModelFitResult):
        statistics = trend_fit_statistics(fit_result)
        return {
            **statistics,
            "quality": _quality_summary(
                fit_result.chi_squared, statistics["ndof"], confidence, Objective.GAUSSIAN
            )
            if statistics["quality_reason"] is None
            else None,
            "params_at_bound": list(fit_result.params_at_bound),
        }

    parameters = {parameter.name: float(parameter.value) for parameter in fit_result.parameters}
    uncertainties = fit_result_uncertainties(fit_result)
    asymmetric = {
        str(name): [float(lo), float(hi)]
        for name, (lo, hi) in (fit_result.minos_errors or {}).items()
    }
    dof = fit_result.dof
    if dof is None:
        dof = infer_historical_dof(fit_result.chi_squared, fit_result.reduced_chi_squared)
    reduced = recorded_statistic(fit_result.reduced_chi_squared)
    quality_reason = quality_inapplicability_reason(dof, _observation_quality_reason(fit_result))
    return {
        "success": bool(fit_result.success),
        "computation_revision": fit_result.computation_revision,
        **(
            {"producing_version": fit_result.producing_version}
            if fit_result.producing_version is not None
            else {}
        ),
        "input_attribution": fit_result.input_attribution,
        "spectral_residual_attribution": fit_result.spectral_residual_attribution,
        "observation_report": fit_result.observation_report.to_dict()
        if fit_result.observation_report is not None
        else None,
        "correction_metadata": dict(fit_result.correction_metadata),
        "warnings": list(fit_result.warnings),
        "objective": fit_result.objective.value,
        "minimum_expected_count": (
            None
            if fit_result.minimum_expected_count is None
            else float(fit_result.minimum_expected_count)
        ),
        "chi_squared": float(fit_result.chi_squared),
        "reduced_chi_squared": reduced if dof is not None and dof > 0 else None,
        **(
            {"historical_reduced_chi_squared": reduced}
            if dof is None and reduced is not None
            else {}
        ),
        "ndof": dof,
        "parameters": parameters,
        "fixed_parameters": fit_result_fixed_parameters(fit_result),
        "uncertainties": uncertainties,
        "covariance": fit_result_covariance_map(fit_result),
        "uncertainties_asymmetric": asymmetric,
        "quality": _quality_summary(fit_result.chi_squared, dof, confidence, fit_result.objective)
        if quality_reason is None
        else None,
        "quality_reason": quality_reason,
        "params_at_bound": parameters_at_bound(fit_result.parameters),
        "quality_flags": sorted(member_quality_flags(fit_result, extra_flags=extra_flags)),
    }
