"""The bounds a fit wizard gives a parameter that nothing measured on the run narrows."""

from __future__ import annotations

import math

from asymmetry.core.fitting.parameters import get_param_info

_EPS = 1e-12


def default_parameter_bounds(
    base_name: str,
    value: float,
    *,
    data_min: float,
    data_max: float,
    data_span: float,
    duration: float,
    nyquist: float,
) -> tuple[float, float]:
    if base_name == "A":
        return 0.0, max(4.0 * abs(value), 4.0 * data_span, 1.0)
    if base_name == "A_bg":
        lower = min(data_min - data_span, value - data_span)
        upper = max(data_max + data_span, value + data_span)
        return lower, upper
    if base_name in {"Lambda", "sigma", "Delta"}:
        # INVARIANT the damped-line seeding relies on: the interval must always
        # contain [seed/4, 4·seed]. A measured envelope rate is a seed, not a
        # certainty (the scan's λ is good to tens of percent), and a bound that
        # pinches it would turn a good seed into a railed fit — the same failure
        # the crop-derived seed hit from the other side, when 8×lambda_guess put
        # the true rate outside the bounds entirely. ``8·|value|`` clears 4× and
        # ``0.0`` clears seed/4 by construction; the ``20/T`` and ``1.0`` floors
        # only ever widen it further.
        upper = max(8.0 * abs(value), 20.0 / max(duration, _EPS), 1.0)
        return 0.0, upper
    if base_name == "frequency":
        upper = max(min(0.98 * nyquist, max(8.0 * abs(value), 0.5)), 0.5)
        # An oscillation must complete at least one cycle in the observation
        # window (the spectral resolution limit): below 1/T a free-phase cosine
        # degenerates into a smooth envelope and lets oscillatory templates
        # "cheat" on non-oscillatory data. Peak-derived bounds bypass this via
        # bounds_overrides.
        lower = min(1.0 / max(duration, _EPS), 0.5 * upper)
        return lower, upper
    if base_name == "phase":
        return -math.pi, math.pi
    if base_name == "ratio":
        # B_min/B_max: r = 0 is a single cut-off, r = 1 a sharp line.
        return 0.0, 1.0
    if base_name == "beta":
        return 0.1, 3.0
    if base_name in {"r_muF", "r1", "r2"}:
        return 0.0, max(10.0, 4.0 * abs(value))
    if base_name == "theta":
        return 0.0, 180.0
    if base_name in {"theta_h", "phi_h"}:
        # Only the squared direction cosines enter HelicalCrystal, so [0°, 90°]
        # covers every orientation once.
        return 0.0, 90.0
    if base_name == "Gamma":
        # Risch-Kehr 1D-diffusion rate (>= 0); a finite cap keeps the fit and
        # the χ²-quality verdict away from the degenerate Gamma -> 0 plateau.
        return 0.0, max(8.0 * abs(value), 20.0 / max(duration, _EPS), 1.0)
    if base_name == "B_L":
        # Longitudinal field magnitude (Gauss) >= 0; an unbounded-negative B_L
        # lets a Gaussian-broadened-KT candidate wander into a spurious
        # alternate minimum with structured residuals.
        return 0.0, max(8.0 * abs(value), 1000.0)
    if base_name == "w_rel":
        # Relative width of the Δ distribution (dimensionless, >= 0).
        return 0.0, max(4.0 * abs(value), 2.0)

    info = get_param_info(base_name)
    lower = float(info.default_min) if info.default_min is not None else -float("inf")
    upper = float("inf")
    return lower, upper
