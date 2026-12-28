"""Interior extrema of single-component polynomial trend fits."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import NDArray

from asymmetry.core.fitting.parameter_models import ParameterCompositeModel, windows_mask
from asymmetry.core.fitting.trend_result import (
    ErrorMode,
    ParameterModelFitResult,
    resolve_trend_weights,
)

POLYNOMIAL_TREND_COMPONENTS = frozenset(
    {"Quadratic", "Cubic", "Quartic", "Quintic", "Sextic", "Polynomial"}
)
_EPS = np.finfo(float).eps


@dataclass(frozen=True)
class PolynomialExtremum:
    """A turning point and its available standard error, in the fitted x units."""

    kind: Literal["minimum", "maximum"]
    x: float
    x_err: float | None


def prepare_polynomial_extrema(model: ParameterCompositeModel) -> None:
    """Resolve the root solver in the fit worker before publishing a displayable fit."""
    if _supports_extrema(model):
        from scipy.optimize import brentq  # noqa: F401


def fitted_polynomial_extrema(
    model: ParameterCompositeModel,
    result: ParameterModelFitResult | None,
    x: NDArray,
    y: NDArray,
    yerr: NDArray | None,
    *,
    x_min: float | None = None,
    x_max: float | None = None,
    windows: Sequence[tuple[float, float]] | None = None,
) -> tuple[PolynomialExtremum, ...]:
    """Report extrema of the captured solve when its fitted coordinates still match."""
    if result is None or not result.success or not _supports_extrema(model):
        return ()
    recorded = result.fitted_support
    if recorded is None:
        return ()
    if recorded.windows != tuple(tuple(window) for window in windows or ()):
        return ()
    weights = resolve_trend_weights(
        x,
        y,
        yerr,
        windows_mask(x, recorded.windows, x_min, x_max),
        ErrorMode(result.error_mode),
        result.error_value,
    )
    if not np.array_equal(x[weights.mask], recorded.x):
        return ()
    fitted_x = np.asarray(recorded.x)
    support = []
    for lo, hi in _interval_union(recorded.windows) if recorded.windows else [(-np.inf, np.inf)]:
        retained = fitted_x[(fitted_x >= lo) & (fitted_x <= hi)]
        if retained.size:
            support.append((float(retained.min()), float(retained.max())))
    return polynomial_extrema(model, result, support)


def polynomial_extrema(
    model: ParameterCompositeModel,
    result: ParameterModelFitResult,
    support: Sequence[tuple[float, float]],
) -> tuple[PolynomialExtremum, ...]:
    """Find polynomial minima and maxima strictly inside the supplied support."""
    if not result.success or not _supports_extrema(model):
        return ()
    if any(name not in result.parameters for name in model.param_names):
        return ()
    coefficients = [result.parameters[name].value for name in model.param_names]
    if not np.all(np.isfinite(coefficients)):
        return ()
    powers = [
        k for k, name in enumerate(model.param_names) if k and not result.parameters[name].fixed
    ]
    covariance = _location_covariance(result, [model.param_names[k] for k in powers])
    extrema: list[PolynomialExtremum] = []
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        derivative = Polynomial(coefficients).deriv().trim()
        largest = np.max(np.abs(derivative.coef))
        if not np.isfinite(largest) or largest == 0.0:
            return ()
        normalized = derivative / largest
        second_derivative = derivative.deriv()
        normalized_second = normalized.deriv()
        for lo, hi in _interval_union(support):
            scale = _evaluation_scale(normalized, max(abs(lo), abs(hi)))
            if not np.isfinite(scale):
                continue
            roots = _interior_roots(normalized, lo, hi)
            boundaries = [lo, *(root.x for root in roots), hi]
            for left, root, right in zip(boundaries[:-2], roots, boundaries[2:], strict=True):
                x = root.x
                before = _sign(normalized, left / 2.0 + x / 2.0)
                after = _sign(normalized, x / 2.0 + right / 2.0)
                if before * after != -1:
                    continue
                sigma = None
                if (
                    covariance is not None
                    and not root.repeated
                    and abs(normalized_second(x))
                    > np.sqrt(_EPS) * _evaluation_scale(normalized_second, x)
                ):
                    sigma = _location_uncertainty(x, second_derivative(x), powers, covariance)
                extrema.append(PolynomialExtremum("minimum" if before < 0 else "maximum", x, sigma))
    return tuple(extrema)


def _supports_extrema(model: ParameterCompositeModel) -> bool:
    return len(model.components) == 1 and model.components[0].name in POLYNOMIAL_TREND_COMPONENTS


def _interval_union(
    intervals: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Merge touching intervals before deciding where a root is interior."""
    union: list[tuple[float, float]] = []
    for lo, hi in sorted(
        (lo, hi) for lo, hi in intervals if np.isfinite([lo, hi]).all() and lo < hi
    ):
        if union and lo <= union[-1][1]:
            union[-1] = (union[-1][0], max(hi, union[-1][1]))
        else:
            union.append((lo, hi))
    return union


def _evaluation_scale(poly: Polynomial, x: float) -> float:
    """Bound roundoff from Horner evaluation in the fitted coefficient basis."""
    return np.polynomial.polynomial.polyval(abs(x), np.abs(poly.coef))


def _sign(poly: Polynomial, x: float) -> int:
    value = poly(x)
    return int(np.sign(value)) if abs(value) > 32.0 * _EPS * _evaluation_scale(poly, x) else 0


@dataclass(frozen=True)
class _InteriorRoot:
    x: float
    repeated: bool = False


def _interior_roots(poly: Polynomial, lo: float, hi: float) -> list[_InteriorRoot]:
    """Bracket real roots between stationary points, resolving repeats in place."""
    from scipy.optimize import brentq

    if poly.degree() == 0:
        return []
    # The derivative has a constant sign between its roots. For p′ and its
    # higher derivatives, keep the stored x basis when testing cancellation.
    boundaries = [lo, *(root.x for root in _interior_roots(poly.deriv(), lo, hi)), hi]
    signs = [_sign(poly, x) for x in boundaries]
    roots = [
        _InteriorRoot(x, repeated=True)
        for x, sign in zip(boundaries[1:-1], signs[1:-1], strict=True)
        if sign == 0
    ]
    xtol = max(np.nextafter(0.0, 1.0), _EPS * (hi / 2.0 - lo / 2.0))
    for start, end, left, right in zip(
        boundaries[:-1], boundaries[1:], signs[:-1], signs[1:], strict=True
    ):
        if left * right == -1:
            root = brentq(poly, start, end, xtol=xtol)
            if lo < root < hi:
                roots.append(_InteriorRoot(root))
    return sorted(roots, key=lambda root: root.x)


def _location_covariance(
    result: ParameterModelFitResult, varying_names: list[str]
) -> NDArray[np.float64] | None:
    """Align the covariance for free coefficients that enter the derivative."""
    if (
        result.covariance is None
        or not varying_names
        or result.effective_error_mode in (None, ErrorMode.NONE.value)
        or any(name in result.params_at_bound for name in varying_names)
    ):
        return None
    if result.error_mode == ErrorMode.SCATTER.value and not 0.0 < result.chi_squared < np.inf:
        return None
    names, matrix = result.covariance
    if (
        len(names) != len(set(names))
        or not set(varying_names).issubset(names)
        or len(matrix) != len(names)
        or any(len(row) != len(names) for row in matrix)
    ):
        return None
    indices = [names.index(name) for name in varying_names]
    covariance = np.asarray(matrix)[np.ix_(indices, indices)]
    if not np.all(np.isfinite(covariance)) or np.any(covariance.diagonal() <= 0):
        return None
    sigma = np.sqrt(covariance.diagonal())
    with np.errstate(over="ignore", invalid="ignore"):
        correlation = covariance / sigma[:, None] / sigma[None, :]
    if (
        not np.all(np.isfinite(correlation))
        or not np.allclose(correlation, correlation.T, atol=32.0 * _EPS, rtol=32.0 * _EPS)
        or np.linalg.eigvalsh(correlation)[0] < -32.0 * _EPS
    ):
        return None
    return covariance


def _location_uncertainty(
    x: float, curvature: float, powers: list[int], covariance: NDArray[np.float64]
) -> float | None:
    """First-order delta method (Oehlert 1992, doi:10.1080/00031305.1992.10475842)."""
    if not np.isfinite(curvature) or curvature == 0.0:
        return None
    k = np.asarray(powers)
    # Implicitly differentiate p′(x*, c) = 0 in the original fitted basis.
    gradient = -k * np.power(x, k - 1) / curvature
    variance = gradient @ covariance @ gradient
    return float(np.sqrt(variance)) if 0.0 < variance < np.inf else None
