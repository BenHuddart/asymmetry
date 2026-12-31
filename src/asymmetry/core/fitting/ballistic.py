"""Ballistic longitudinal-field relaxation model.

Implements field-dependent relaxation rates for ballistic spin excitations:

- lambda(B_LF) = lambda_ball(B_LF) + lambda_0D
- lambda_ball(B_LF) = (C^2 / 4) * J(omega)
- omega = gamma_e * B_LF

For dimension n in {1, 2, 3}, the transport autocorrelation follows

    S_nD(t) = [J0(2 D_hop t)]^(2 n)

where J0 is the zeroth-order Bessel function and D_hop is the hopping rate in
us^-1. The spectral density uses the same one-sided cosine-transform convention
as the diffusive LF transport models:

    J(omega) = 2 * integral_0^inf S(t) cos(omega t) dt

Numerics
--------
With kappa = omega / (2 D_hop), J(omega) = G_n(kappa) / D_hop, where

    G_n(kappa) = integral_0^inf J0(u)^(2 n) cos(kappa u) du

depends on kappa alone. Transforming Neumann's integral for J0(u)^2 (DLMF
10.9.26) term by term gives a complete elliptic integral, G_1 = K(m) / pi with
parameter m = 1 - (kappa / 2)^2 for kappa < 2, and exactly zero above. A product
in time is a convolution in frequency:

    G_n(kappa) = (1 / pi) * integral G_(n-1)(s) G_1(kappa - s) ds,

which vanishes for kappa > 2 n, i.e. omega > 4 n D_hop. G_2 and G_3 are
tabulated once per process and interpolated monotonically.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from asymmetry.core.utils.constants import ELECTRON_GYROMAGNETIC_RATIO_RAD_PER_US_PER_G

if TYPE_CHECKING:
    from scipy.interpolate import PchipInterpolator

# Double-exponential abscissa limit: it leaves a fraction 1e-13 of an interval
# beyond the outermost points.
_TAU_MAX = 2.95
_QUADRATURE_POINTS = 48
_TABLE_STEPS_PER_INTERVAL = 800
# (kappa / 2)^2 is still a normal floating-point number here.
_MIN_KAPPA = 1e-150


ArrayLikeFloat = NDArray[np.float64]


def _validate_dimension(n: int) -> None:
    if n not in {1, 2, 3}:
        raise ValueError("n must be one of {1, 2, 3}")


def _validate_non_negative(name: str, value: float) -> None:
    if value < 0.0:
        raise ValueError(f"{name} must be >= 0")


def _double_exponential_fraction(tau: ArrayLikeFloat) -> ArrayLikeFloat:
    """Map tau onto (0, 1), crowding points towards both ends."""
    from scipy.special import expit

    return expit(math.pi * np.sinh(tau))


def _scaled_spectrum(kappa: ArrayLikeFloat, n: int) -> ArrayLikeFloat:
    """Return G_n(kappa) = integral_0^inf J0(u)^(2n) cos(kappa u) du."""
    from scipy.special import ellipkm1, logit

    kappa = np.abs(kappa)
    if n == 1:
        # ellipkm1 takes 1 - m, which keeps the logarithm accurate as kappa -> 0.
        in_band = ellipkm1(np.minimum((kappa / 2.0) ** 2, 1.0)) / math.pi
    else:
        interval = np.clip(np.floor(kappa / 2.0), 0, n - 1)
        fraction = np.clip(kappa / 2.0 - interval, 0.0, 1.0)
        tau = np.clip(np.arcsinh(logit(fraction) / math.pi), -_TAU_MAX, _TAU_MAX)
        # Rounding in the last table step can fall just below zero.
        in_band = np.maximum(_spectrum_table(n)(interval + (tau / _TAU_MAX + 1.0) / 2.0), 0.0)
    # At a step, which only n = 1 has, the Fourier integral is the mean of both sides.
    return in_band * np.heaviside(2 * n - kappa, 0.5)


@lru_cache(maxsize=2)
def _spectrum_table(n: int) -> PchipInterpolator:
    """Tabulate G_n for n = 2 or 3 by convolving G_(n-1) with G_1.

    G_1 has a logarithm at kappa = 0 and steps at kappa = +-2, so G_n is
    non-analytic at every multiple of 2. Integration panels end at those points
    and the table coordinate, one unit per interval of width 2, crowds towards
    them; both use the double-exponential map. Monotone interpolation of
    positive, falling values keeps J non-negative and non-increasing.
    """
    from scipy.interpolate import PchipInterpolator

    tau = np.linspace(-_TAU_MAX, _TAU_MAX, _QUADRATURE_POINTS)
    fraction = _double_exponential_fraction(tau)
    weights = (tau[1] - tau[0]) * math.pi * np.cosh(tau) * fraction * (1.0 - fraction)

    coordinate = np.arange(n * _TABLE_STEPS_PER_INTERVAL + 1) / _TABLE_STEPS_PER_INTERVAL
    interval = np.minimum(np.floor(coordinate), n - 1)
    table_tau = _TAU_MAX * (2.0 * (coordinate - interval) - 1.0)
    kappa = 2.0 * (interval + _double_exponential_fraction(table_tau))[:, np.newaxis]

    previous_edge = 2 * (n - 1)
    fixed = np.broadcast_to(
        np.arange(-previous_edge, previous_edge + 1, 2), (kappa.size, 2 * n - 1)
    )
    breaks = np.hstack([fixed, kappa + np.array([-2.0, 0.0, 2.0])])
    breaks = np.sort(np.clip(breaks, kappa - 2.0, np.minimum(kappa + 2.0, previous_edge)))
    widths = np.diff(breaks)
    s = breaks[:, :-1, np.newaxis] + widths[..., np.newaxis] * fraction
    # Points of an empty or rounding-width panel can land on the integrable
    # logarithm; their weight is negligible, so only the infinity must be avoided.
    first, second = (
        np.maximum(np.abs(argument), _MIN_KAPPA) for argument in (s, kappa[..., np.newaxis] - s)
    )
    integrand = _scaled_spectrum(first, n - 1) * _scaled_spectrum(second, 1)
    values = np.sum(widths * (integrand @ weights), axis=1) / math.pi
    values[-1] = 0.0
    # G_n is even and unimodal; summation rounding must not make it rise.
    values = np.minimum.accumulate(values)
    return PchipInterpolator(coordinate, values)


def autocorrelation_nD(
    t: NDArray[np.float64] | list[float],
    D_hop: float,
    n: int = 1,
) -> ArrayLikeFloat:
    """Return S_nD(t) for n-dimensional ballistic transport.

    Parameters
    ----------
    t
        Time in microseconds.
    D_hop
        Hopping rate in us^-1.
    n
        Dimensionality, one of 1, 2, or 3.
    """
    _validate_dimension(n)
    _validate_non_negative("D_hop", D_hop)

    tt = np.asarray(t, dtype=float)
    if np.any(tt < 0.0):
        raise ValueError("t must be >= 0")

    if D_hop == 0.0:
        return np.ones_like(tt, dtype=float)

    from scipy.special import j0

    bessel = j0(2.0 * D_hop * tt)
    return np.asarray(np.power(bessel, 2 * n), dtype=float)


def spectral_density(
    omega: ArrayLikeFloat | list[float] | float, D_hop: float, n: int = 1
) -> ArrayLikeFloat | float:
    """Return one-sided cosine spectral density J(omega), elementwise.

    Uses the convention J(omega) = 2 * integral_0^inf S(t) cos(omega t) dt.
    J is zero above the band edge omega = 4 n D_hop; for n = 1 it falls to zero
    there in a step of 1 / (2 D_hop) and takes half that value at the edge. For
    n = 1 and omega = 0, the integral diverges logarithmically, so this function
    returns +inf. For D_hop = 0 and omega > 0, the transform tends to zero in the
    distributional sense, which is the value returned here.
    """
    _validate_dimension(n)
    _validate_non_negative("D_hop", D_hop)

    w = np.abs(np.asarray(omega, dtype=float))
    if D_hop == 0.0:
        return np.where(w == 0.0, np.inf, 0.0)[()]
    return (_scaled_spectrum(w / (2.0 * D_hop), n) / D_hop)[()]


def lambda_ball(
    B_LF: NDArray[np.float64] | list[float] | float,
    C: float,
    D_hop: float,
    n: int = 1,
) -> ArrayLikeFloat:
    """Return field-dependent ballistic relaxation rate lambda_ball(B_LF)."""
    omega = ELECTRON_GYROMAGNETIC_RATIO_RAD_PER_US_PER_G * np.asarray(B_LF, dtype=float)
    prefactor = (float(C) ** 2) / 4.0
    return np.asarray(prefactor * spectral_density(omega, D_hop=D_hop, n=n), dtype=float)


def lambda_total(
    B_LF: NDArray[np.float64] | list[float] | float,
    C: float,
    D_hop: float,
    lambda_0D: float = 0.0,
    n: int = 1,
) -> ArrayLikeFloat:
    """Return total LF relaxation lambda(B_LF) including field-independent term."""
    lam = lambda_ball(B_LF=B_LF, C=C, D_hop=D_hop, n=n)
    return np.asarray(lam + float(lambda_0D), dtype=float)


def is_scipy_available() -> bool:
    """Return whether SciPy is available.

    SciPy is a required dependency, so this always returns True.
    """
    return True
