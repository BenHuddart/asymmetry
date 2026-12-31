"""Diffusive longitudinal-field relaxation model.

Implements field-dependent relaxation rates for diffusive spin excitations:

- lambda(B_LF) = lambda_diff(B_LF) + lambda_0D
- lambda_diff(B_LF) = (C^2 / 4) * J(omega)
- omega = gamma_e * B_LF

The diffusion autocorrelation uses the nD form from Pratt et al. (J. Phys.:
Conf. Ser. 2462, 012038, 2023), with n in {1, 2, 3}:

S_nD(t) = [exp(-2 D_nD t) I0(2 D_nD t)]^n
          [exp(-2 D_perp t) I0(2 D_perp t)]^(3-n)

Numerics
--------
The spectral density is a one-sided cosine transform:

    J(omega) = 2 * integral_0^inf S(t) cos(omega t) dt

S(t) has an algebraic tail, t^(-n/2) for D_perp = 0, so cutting this integral at a
finite time leaves an oscillating error of order S(t_max) / omega, which can
exceed J itself. The transform is instead taken along the ray t = r exp(i pi/4)
in the complex time plane, where exp(i omega t) decays exponentially and nothing
is cut off. See ``_spectral_density_array``.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from asymmetry.core.utils.constants import ELECTRON_GYROMAGNETIC_RATIO_RAD_PER_US_PER_G

# Direction of the complex-time ray. Midway between the real axis, where
# exp(i omega t) stops decaying, and the imaginary axis, where S(t) does.
_RAY = complex(math.sqrt(0.5), math.sqrt(0.5))
# Trapezoidal step in ln(r). The integrand is analytic for |Im ln(r)| < pi/4, so
# the relative error scales as exp(-pi^2 / (2 * step)); it is below 1e-9 here.
_LOG_TIME_STEP = 0.2
# The integrand is of order (r * fastest rate)^3 per unit ln(r) at small r.
_EARLIEST_SCALED_TIME = 1e-6
# exp(i omega t) has decayed by exp(-50 / sqrt(2)), about 4e-16, at omega r = 50.
_LATEST_SCALED_TIME = 50.0
# Modulus above which the eight-term large-argument series for exp(-z) I0(z) is
# accurate to rounding error; the Bessel routine loses digits at large modulus.
_LARGE_BESSEL_ARGUMENT = 100.0
# Frequencies transformed together, which bounds the working memory to about 10 MB.
_OMEGA_BATCH = 2048


ArrayLikeFloat = NDArray[np.float64]


def _validate_dimension(n: int) -> None:
    if n not in {1, 2, 3}:
        raise ValueError("n must be one of {1, 2, 3}")


def _validate_non_negative(name: str, value: float) -> None:
    if value < 0.0:
        raise ValueError(f"{name} must be >= 0")


def autocorrelation_nD(
    t: NDArray[np.float64] | list[float],
    D_nD: float,
    D_perp: float = 0.0,
    n: int = 2,
) -> ArrayLikeFloat:
    """Return S_nD(t) for n-dimensional diffusion.

    Parameters
    ----------
    t
        Time in microseconds.
    D_nD
        In-plane diffusion rate in us^-1.
    D_perp
        Perpendicular diffusion rate in us^-1.
    n
        Dimensionality, one of 1, 2, or 3.
    """
    _validate_dimension(n)
    _validate_non_negative("D_nD", D_nD)
    _validate_non_negative("D_perp", D_perp)

    tt = np.asarray(t, dtype=float)
    if np.any(tt < 0.0):
        raise ValueError("t must be >= 0")

    from scipy.special import i0e

    in_plane = np.power(i0e(2.0 * D_nD * tt), n)
    if n == 3:
        return np.asarray(in_plane, dtype=float)

    perp_power = 3 - n
    perp = np.power(i0e(2.0 * D_perp * tt), perp_power)
    return np.asarray(in_plane * perp, dtype=float)


def _scaled_i0(z: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Return exp(-z) I0(z) for complex z on the ray arg(z) = pi/4."""
    from scipy.special import ive

    out = np.empty_like(z)
    large = np.abs(z) > _LARGE_BESSEL_ARGUMENT
    # ive scales by exp(-|Re z|), which leaves the phase exp(-i Im z) to apply.
    out[~large] = ive(0, z[~large]) * np.exp(-1j * z[~large].imag)

    # Abramowitz and Stegun, Handbook of Mathematical Functions, eq. 9.7.1.
    z_large = z[large]
    term = 1.0 / np.sqrt(2.0 * np.pi * z_large)
    series = term.copy()
    for k in range(1, 8):
        term = term * (2 * k - 1) ** 2 / (8.0 * k * z_large)
        series += term
    out[large] = series
    return out


def _spectral_density_array(
    omega: ArrayLikeFloat, D_nD: float, D_perp: float, n: int
) -> ArrayLikeFloat:
    """Evaluate J for an array of omega.

    omega == 0 maps to +inf, and a non-finite omega or rate to NaN.

    exp(-z) I0(z) is entire and bounded for Re z >= 0, so by Cauchy's theorem the
    real-time integral equals the one along t = r exp(i pi/4):

        J(omega) = 2 Re integral_0^inf S(t) exp(i omega t) dt

    There the integrand has no fast oscillation. An exponential with the same
    initial slope, exp(-Lambda t) with Lambda = 2 (n D_nD + (3 - n) D_perp), is
    transformed exactly and only the remainder is integrated numerically. It
    carries the high-frequency limit J -> 2 Lambda / omega^2, which would
    otherwise be a small difference between terms of order 1 / omega.

    The nodes are whole multiples of a fixed step in ln(r), so S is sampled once
    for every omega and J at one omega does not depend on the others requested.
    """
    omega = np.abs(np.asarray(omega, dtype=float))
    out = np.where(omega == 0.0, np.inf, np.nan)
    evaluated = (omega > 0.0) & np.isfinite(omega)
    initial_slope = 2.0 * (n * D_nD + (3 - n) * D_perp)
    if not evaluated.any() or not math.isfinite(initial_slope):
        return out
    w = omega[evaluated]

    fastest = max(initial_slope, float(w.max()))
    first = math.floor(math.log(_EARLIEST_SCALED_TIME / fastest) / _LOG_TIME_STEP)
    last = math.ceil(math.log(_LATEST_SCALED_TIME / float(w.min())) / _LOG_TIME_STEP)
    t = _RAY * np.exp(_LOG_TIME_STEP * np.arange(first, last + 1))

    correlation = _scaled_i0(2.0 * D_nD * t) ** n * _scaled_i0(2.0 * D_perp * t) ** (3 - n)
    remainder = _LOG_TIME_STEP * t * (correlation - np.exp(-initial_slope * t))
    transform = np.empty(w.size)
    for start in range(0, w.size, _OMEGA_BATCH):
        batch = slice(start, start + _OMEGA_BATCH)
        kernel = np.exp(1j * np.multiply.outer(w[batch], t))
        # einsum stays on this thread. A threaded BLAS product costs far more in
        # synchronisation than it saves on matrices this small.
        transform[batch] = np.einsum("jk,k->j", kernel, remainder).real
    out[evaluated] = 2.0 * ((1.0 / (initial_slope - 1j * w)).real + transform)
    return out


def spectral_density(omega: float, D_nD: float, D_perp: float = 0.0, n: int = 2) -> float:
    """Return one-sided cosine spectral density J(omega).

    Uses the convention J(omega) = 2 * integral_0^inf S(t) cos(omega t) dt.
    For omega = 0, this function returns +inf because the integral diverges for
    algebraic long-time tails relevant to low-dimensional diffusion.
    """
    _validate_dimension(n)
    _validate_non_negative("D_nD", D_nD)
    _validate_non_negative("D_perp", D_perp)

    w = abs(float(omega))
    if w == 0.0:
        return float("inf")

    result = _spectral_density_array(np.array([w], dtype=float), D_nD, D_perp, n)
    return float(result[0])


def lambda_diff(
    B_LF: NDArray[np.float64] | list[float] | float,
    C: float,
    D_nD: float,
    D_perp: float = 0.0,
    n: int = 2,
) -> ArrayLikeFloat:
    """Return field-dependent diffusive relaxation rate lambda_diff(B_LF)."""
    _validate_dimension(n)
    _validate_non_negative("D_nD", D_nD)
    _validate_non_negative("D_perp", D_perp)

    b_arr = np.asarray(B_LF, dtype=float)
    omega = np.abs(ELECTRON_GYROMAGNETIC_RATIO_RAD_PER_US_PER_G * b_arr)

    j = _spectral_density_array(omega, D_nD, D_perp, n)

    prefactor = (float(C) ** 2) / 4.0
    return np.asarray(prefactor * j, dtype=float)


def lambda_total(
    B_LF: NDArray[np.float64] | list[float] | float,
    C: float,
    D_nD: float,
    lambda_0D: float = 0.0,
    D_perp: float = 0.0,
    n: int = 2,
) -> ArrayLikeFloat:
    """Return total LF relaxation lambda(B_LF) including field-independent term."""
    lam = lambda_diff(B_LF=B_LF, C=C, D_nD=D_nD, D_perp=D_perp, n=n)
    return np.asarray(lam + float(lambda_0D), dtype=float)


def is_scipy_available() -> bool:
    """Return whether SciPy is available.

    SciPy is a required dependency, so this always returns True.
    """
    return True
