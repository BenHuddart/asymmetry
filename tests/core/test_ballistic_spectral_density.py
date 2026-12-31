"""Independent checks of the ballistic LF spectral density."""

from __future__ import annotations

from math import comb

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import hankel1e, hankel2e, j0

from asymmetry.core.fitting.ballistic import lambda_ball, spectral_density
from asymmetry.core.utils.constants import ELECTRON_GYROMAGNETIC_RATIO_RAD_PER_US_PER_G

# omega / D_hop, bracketing the non-analytic points at multiples of 4 and the
# low-frequency logarithm.
RATIOS = [1e-6, 0.002, 0.01, 0.2, 1.0, 1.99, 2.01, 3.9, 3.99, 3.99999]
RATIOS += [4.00001, 4.01, 5.0, 6.6, 7.9, 7.9999, 8.0001, 8.1, 10.0, 11.9, 11.999, 12.001, 13.0]
# Between them, clear of the exact 1D edge, where the contour below misses a half-residue.
RATIOS += list(np.linspace(0.033, 12.97, 80))


def _time_domain_reference(ratio: float, n: int) -> float:
    """Return D * J from the defining time integral, without truncating it.

    With u = 2Dt the integrand is J0(u)^(2n) cos(kappa u). Beyond u0 write
    J0 = (H1 + H2) / 2 (DLMF 10.4.4): each product H1^a H2^b exp(i kappa u) varies
    as exp(i nu u) with nu = a - b + kappa, so its contour turns parallel to the
    imaginary axis on the side where that exponential decays.
    """
    kappa, u0 = ratio / 2.0, 10.0
    nodes, weights = np.polynomial.legendre.leggauss(200)
    u = u0 * (nodes + 1.0) / 2.0
    total = u0 / 2.0 * np.sum(weights * j0(u) ** (2 * n) * np.cos(kappa * u))
    for a in range(2 * n + 1):
        b = 2 * n - a
        nu = a - b + kappa
        direction = 1j if nu >= 0.0 else -1j

        def tail(s: float, a=a, b=b, nu=nu, direction=direction) -> float:
            z = u0 * (1.0 + direction * s)
            phase = np.exp(1j * nu * u0 - abs(nu) * u0 * s)
            return (hankel1e(0, z) ** a * hankel2e(0, z) ** b * phase * u0 * direction).real

        integral = quad(tail, 0.0, np.inf, epsabs=1e-14, epsrel=1e-12, limit=1000)[0]
        total += comb(2 * n, a) / 4.0**n * integral
    return float(total)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_spectral_density_matches_the_untruncated_time_integral(n: int) -> None:
    d_hop = 3.0
    ratios = np.array(RATIOS if n == 1 else [0.0, *RATIOS])
    expected = np.array([_time_domain_reference(ratio, n) for ratio in ratios])
    actual = d_hop * np.array([spectral_density(ratio * d_hop, d_hop, n) for ratio in ratios])
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-8)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_spectral_density_vanishes_above_the_band_edge(n: int) -> None:
    d_hop = 0.7
    edge = 4.0 * n * d_hop
    assert spectral_density(edge * (1.0 - 1e-6), d_hop, n) > 0.0
    for factor in (1.0 + 1e-12, 1.0025, 2.0, 1e6):
        assert spectral_density(edge * factor, d_hop, n) == 0.0


def test_1d_low_frequency_logarithm_and_band_edge_step() -> None:
    # K(m) -> ln(4 / sqrt(1 - m)) as m -> 1 and K(0) = pi / 2 (DLMF 19.12.1, 19.6.1).
    d_hop = 3.0
    omega = 1e-5
    assert spectral_density(omega, d_hop, 1) == pytest.approx(
        np.log(16.0 * d_hop / omega) / (np.pi * d_hop), rel=1e-11
    )
    assert spectral_density(4.0 * d_hop * (1.0 - 1e-12), d_hop, 1) == pytest.approx(
        1.0 / (2.0 * d_hop), rel=1e-10
    )
    assert spectral_density(0.0, d_hop, 1) == np.inf
    # A Fourier integral takes the mean of the two sides of a step.
    assert spectral_density(4.0 * d_hop, d_hop, 1) == pytest.approx(1.0 / (4.0 * d_hop), rel=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_spectral_weight_is_the_equal_time_correlation(n: int) -> None:
    # Fourier inversion at t = 0: the integral of J over omega > 0 is pi S(0) = pi.
    d_hop = 2.0
    weight = sum(
        quad(
            lambda x, low=low: 4.0 * d_hop * spectral_density(4.0 * d_hop * (low + x), d_hop, n),
            0.0,
            1.0,
            epsabs=1e-9,
            limit=200,
        )[0]
        for low in range(n)
    )
    assert weight == pytest.approx(np.pi, abs=1e-7)


def test_rate_has_the_documented_units_and_prefactor() -> None:
    # g_e mu_B / hbar = 17.60859630 rad/us/G (CODATA 2018), so this field gives omega = D_hop.
    rate = lambda_ball(1.0 / 17.6085963023, C=0.8, D_hop=1.0, n=3)
    assert rate == pytest.approx(0.8**2 / 4.0 * _time_domain_reference(1.0, 3), abs=1e-8)


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("d_hop", [1e-3, 3.0, 1e4])
def test_rate_is_non_negative_and_never_rises_with_field(n: int, d_hop: float) -> None:
    edge_field = 4.0 * n * d_hop / ELECTRON_GYROMAGNETIC_RATIO_RAD_PER_US_PER_G
    fields = edge_field * np.concatenate(
        [np.geomspace(1e-16, 1e-3, 2000), np.linspace(1e-3, 1.1, 20001)]
    )
    just_below = edge_field * (1.0 - np.geomspace(1e-3, 2e-16, 2000))
    fields = np.sort(np.concatenate([fields, just_below]))
    rate = lambda_ball(fields, C=0.8, D_hop=d_hop, n=n)
    assert np.all(rate >= 0.0)
    assert np.all(rate[fields < 0.9999 * edge_field] > 0.0)
    # Room for the last few bits only.
    assert np.all(np.diff(rate) <= 1e-15 * rate[1])


@pytest.mark.parametrize("n", [1, 2, 3])
def test_spectral_density_accepts_arrays_and_keeps_undefined_fields_undefined(n: int) -> None:
    omega = np.array([[0.5, -0.5], [np.nan, 100.0]])
    actual = spectral_density(omega, 3.0, n)
    assert actual.shape == omega.shape
    assert actual[0, 0] == actual[0, 1] == spectral_density(0.5, 3.0, n)
    assert np.isnan(actual[1, 0])
    assert actual[1, 1] == 0.0
