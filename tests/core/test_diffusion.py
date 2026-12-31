"""Tests for diffusive LF relaxation model."""

from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pytest

from asymmetry.core.fitting.diffusion import (
    ELECTRON_GYROMAGNETIC_RATIO_RAD_PER_US_PER_G as GAMMA_E,
)
from asymmetry.core.fitting.diffusion import (
    autocorrelation_nD,
    lambda_diff,
    lambda_total,
    spectral_density,
)
from asymmetry.core.fitting.parameter_models import (
    PARAMETER_MODEL_COMPONENTS,
    component_names_for_x,
)


def test_autocorrelation_shape_and_t0_value() -> None:
    t = np.linspace(0.0, 10.0, 101)
    for n in (1, 2, 3):
        s = autocorrelation_nD(t, D_nD=1.2, D_perp=0.5, n=n)
        assert s.shape == t.shape
        assert np.isclose(s[0], 1.0)
        assert np.all(np.isfinite(s))


def test_autocorrelation_non_negative_and_decaying() -> None:
    t = np.linspace(0.0, 40.0, 300)
    s = autocorrelation_nD(t, D_nD=0.8, D_perp=0.2, n=2)
    assert np.all(s >= 0.0)
    # Numerical noise can produce tiny positive upticks; allow tolerance.
    assert np.all(np.diff(s) <= 1e-12)


def test_autocorrelation_2d_matches_reference_form_when_dperp_zero() -> None:
    t = np.linspace(0.0, 8.0, 200)
    d = 1.1
    expected = np.power(np.exp(-2.0 * d * t) * np.i0(2.0 * d * t), 2)
    got = autocorrelation_nD(t, D_nD=d, D_perp=0.0, n=2)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-14)


def test_autocorrelation_dimension_dependence() -> None:
    t = np.linspace(0.0, 20.0, 150)
    s1 = autocorrelation_nD(t, D_nD=1.0, D_perp=0.0, n=1)
    s2 = autocorrelation_nD(t, D_nD=1.0, D_perp=0.0, n=2)
    s3 = autocorrelation_nD(t, D_nD=1.0, D_perp=0.0, n=3)
    # At long times higher powers decay faster.
    assert s1[-1] > s2[-1] > s3[-1]


def test_autocorrelation_anisotropic_decay_is_faster() -> None:
    t = np.linspace(0.0, 20.0, 150)
    iso = autocorrelation_nD(t, D_nD=1.0, D_perp=0.0, n=2)
    aniso = autocorrelation_nD(t, D_nD=1.0, D_perp=0.8, n=2)
    assert aniso[-1] < iso[-1]


def test_autocorrelation_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="n must be one of"):
        autocorrelation_nD(np.array([0.0, 1.0]), D_nD=1.0, n=4)
    with pytest.raises(ValueError, match="D_nD must be >= 0"):
        autocorrelation_nD(np.array([0.0, 1.0]), D_nD=-0.1, n=2)
    with pytest.raises(ValueError, match="D_perp must be >= 0"):
        autocorrelation_nD(np.array([0.0, 1.0]), D_nD=1.0, D_perp=-0.1, n=2)


def test_spectral_density_positive_and_decreasing_with_field_frequency() -> None:
    j1 = spectral_density(omega=20.0, D_nD=2.0, D_perp=0.0, n=2)
    j2 = spectral_density(omega=60.0, D_nD=2.0, D_perp=0.0, n=2)
    j3 = spectral_density(omega=200.0, D_nD=2.0, D_perp=0.0, n=2)
    assert j1 > 0.0
    assert j1 > j2 > j3


def test_spectral_density_is_reproducible() -> None:
    j1 = spectral_density(omega=125.0, D_nD=1.7, D_perp=0.2, n=2)
    j2 = spectral_density(omega=125.0, D_nD=1.7, D_perp=0.2, n=2)
    assert np.isclose(j1, j2, rtol=1e-8, atol=1e-10)


def test_spectral_density_zero_frequency_returns_infinity() -> None:
    j0 = spectral_density(omega=0.0, D_nD=1.0, D_perp=0.0, n=2)
    assert np.isinf(j0)


def test_lambda_diff_vectorized_and_c_scaling() -> None:
    b = np.array([10.0, 40.0, 100.0, 300.0])
    lam1 = lambda_diff(b, C=0.5, D_nD=2.0, D_perp=0.0, n=2)
    lam2 = lambda_diff(b, C=1.0, D_nD=2.0, D_perp=0.0, n=2)
    assert lam1.shape == b.shape
    np.testing.assert_allclose(lam2, 4.0 * lam1, rtol=1e-8, atol=1e-12)


def test_lambda_diff_decreases_with_field() -> None:
    b = np.array([10.0, 50.0, 100.0, 300.0, 1000.0])
    lam = lambda_diff(b, C=1.0, D_nD=1.5, D_perp=0.0, n=2)
    assert np.all(np.diff(lam) < 0.0)


def test_lambda_total_fast_diffusion_has_no_spurious_high_field_cliff() -> None:
    # Regression guard: high D can trigger numerical artifacts if integration
    # window is forced much larger than correlation times.
    b = np.array([900.0, 930.0, 950.0, 970.0, 980.0, 990.0])
    lam = lambda_total(
        b,
        C=91.688705,
        D_nD=3897.362,
        D_perp=0.0,
        n=2,
        lambda_0D=0.091413373,
    )

    # The curve should decrease smoothly, not collapse abruptly between nearby fields.
    ratios = lam[1:] / lam[:-1]
    assert np.all(ratios > 0.8)


def test_lambda_total_adds_offset() -> None:
    b = np.array([20.0, 80.0, 200.0])
    lam_d = lambda_diff(b, C=1.2, D_nD=1.8, D_perp=0.3, n=2)
    lam_t = lambda_total(b, C=1.2, D_nD=1.8, D_perp=0.3, n=2, lambda_0D=0.07)
    np.testing.assert_allclose(lam_t, lam_d + 0.07, rtol=1e-10, atol=1e-12)


def test_lambda_diff_negative_c_has_same_result() -> None:
    b = np.array([20.0, 60.0, 200.0])
    pos = lambda_diff(b, C=1.1, D_nD=2.5, D_perp=0.0, n=3)
    neg = lambda_diff(b, C=-1.1, D_nD=2.5, D_perp=0.0, n=3)
    np.testing.assert_allclose(pos, neg, rtol=1e-12, atol=1e-14)


def test_lambda_invalid_inputs() -> None:
    b = np.array([10.0, 20.0])
    with pytest.raises(ValueError, match="n must be one of"):
        lambda_diff(b, C=1.0, D_nD=1.0, n=0)
    with pytest.raises(ValueError, match="D_nD must be >= 0"):
        lambda_diff(b, C=1.0, D_nD=-1.0, n=2)


def test_diffusion_components_registered_for_field_scope() -> None:
    names = component_names_for_x("field")
    assert "DiffusionLF_1D" in names
    assert "DiffusionLF_2D" in names
    assert "DiffusionLF_3D" in names

    names_temp = component_names_for_x("temperature")
    names_run = component_names_for_x("run")
    assert "DiffusionLF_2D" not in names_temp
    assert "DiffusionLF_2D" not in names_run


def test_diffusion_component_metadata_and_callable() -> None:
    comp = PARAMETER_MODEL_COMPONENTS["DiffusionLF_2D"]
    assert comp.param_names == ["A", "D_2D", "D_perp"]
    assert comp.param_defaults["D_perp"] == 0.0

    b = np.array([20.0, 50.0, 100.0])
    y = comp.function(b, A=1.0, D_2D=1.0, D_perp=0.0)
    assert y.shape == b.shape
    assert np.all(np.isfinite(y))


# Rate triples (D_nD, D_perp, n) spanning slow to fast and isotropic to strongly
# anisotropic motion.
_REFERENCE_CASES = [
    (0.1, 0.0, 1),
    (1.0, 0.0, 1),
    (10.0, 0.0, 1),
    (1000.0, 0.0, 1),
    (10.0, 0.1, 1),
    (1.0, 3.0, 1),
    (0.0, 2.0, 1),
    (0.1, 0.0, 2),
    (10.0, 0.0, 2),
    (1000.0, 0.0, 2),
    (10.0, 0.1, 2),
    (1.0, 3.0, 2),
    (0.1, 0.0, 3),
    (10.0, 0.0, 3),
    (1000.0, 0.0, 3),
]


def _brillouin_zone_spectral_density(
    omega: np.ndarray, D_nD: float, D_perp: float, n: int, points: int
) -> np.ndarray:
    """Exact J(omega) as a Brillouin-zone average, without any time integral.

    Each lattice mode decays at Lambda(k) = sum_j 2 D_j (1 - cos k_j), so
    J = 2 Re <1 / (Lambda + i omega)>. The fastest axis is averaged in closed form,
    1 / sqrt(s (s + 4 D)), and the others by the midpoint rule, which converges
    exponentially for these periodic analytic integrands.
    """
    rates = sorted((r for r in [D_nD] * n + [D_perp] * (3 - n) if r > 0.0), reverse=True)
    k = (np.arange(points) + 0.5) * np.pi / points
    decay = np.zeros(1)
    for rate in rates[1:]:
        decay = np.add.outer(decay, 4.0 * rate * np.sin(k / 2.0) ** 2).ravel()
    s = decay + 1j * omega[:, None]
    return 2.0 * np.mean((1.0 / np.sqrt(s) / np.sqrt(s + 4.0 * rates[0])).real, axis=1)


@pytest.mark.parametrize(("D_nD", "D_perp", "n"), _REFERENCE_CASES)
def test_rate_matches_independent_brillouin_zone_average(
    D_nD: float, D_perp: float, n: int
) -> None:
    b = np.geomspace(1.0, 1e4, 13)
    omega = GAMMA_E * b
    coarse = _brillouin_zone_spectral_density(omega, D_nD, D_perp, n, points=400)
    fine = _brillouin_zone_spectral_density(omega, D_nD, D_perp, n, points=800)
    np.testing.assert_allclose(coarse, fine, rtol=1e-10)

    lam = lambda_diff(b, C=1.0, D_nD=D_nD, D_perp=D_perp, n=n)
    np.testing.assert_allclose(lam, fine / 4.0, rtol=1e-8)


def test_1d_spectral_density_matches_closed_form_over_extreme_frequency_ratios() -> None:
    d = 1.0
    s = 1j * np.geomspace(1e-8, 1e6, 57)
    exact = 2.0 * (1.0 / np.sqrt(s) / np.sqrt(s + 4.0 * d)).real
    got = [spectral_density(w, D_nD=d, n=1) for w in s.imag]
    # Rounding error grows as omega / D: J is of order D / omega^2, while the
    # integrated remainder is rounded at a fraction of 1 / omega.
    np.testing.assert_allclose(got, exact, rtol=1e-8)


@pytest.mark.parametrize(("D_nD", "D_perp", "n"), _REFERENCE_CASES)
def test_rate_is_positive_and_falls_monotonically_with_field(
    D_nD: float, D_perp: float, n: int
) -> None:
    lam = lambda_diff(np.geomspace(0.1, 1e5, 2000), C=1.0, D_nD=D_nD, D_perp=D_perp, n=n)
    assert np.all(lam > 0.0)
    assert np.all(np.diff(lam) < 0.0)


def test_rate_at_a_field_does_not_depend_on_the_other_fields() -> None:
    b = np.geomspace(0.01, 1e5, 60)
    together = lambda_diff(b, C=1.0, D_nD=2.0, D_perp=0.1, n=2)
    alone = [float(lambda_diff(x, C=1.0, D_nD=2.0, D_perp=0.1, n=2)) for x in b]
    np.testing.assert_allclose(together, alone, rtol=1e-9)


def test_static_correlation_has_no_weight_at_finite_frequency() -> None:
    assert spectral_density(omega=5.0, D_nD=0.0, D_perp=0.0, n=2) == 0.0


def test_non_finite_field_or_rate_gives_nan() -> None:
    lam = lambda_diff([10.0, np.nan, np.inf], C=1.0, D_nD=1.0, n=2)
    np.testing.assert_array_equal(np.isnan(lam), [False, True, True])
    assert np.all(np.isnan(lambda_diff([10.0, 20.0], C=1.0, D_nD=np.nan, n=2)))


def test_long_field_sweep_uses_bounded_memory() -> None:
    b = np.linspace(1.0, 5000.0, 20_000)
    tracemalloc.start()
    try:
        lam = lambda_diff(b, C=1.0, D_nD=2.0, D_perp=0.1, n=2)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 30e6
    assert np.all(np.diff(lam) < 0.0)


def test_800_point_sweep_is_fast() -> None:
    # Generous bound for CI variance; a fit evaluates such a curve hundreds of times.
    b = np.linspace(10.0, 5000.0, 800)
    t0 = time.perf_counter()
    lambda_total(b, C=0.8, D_nD=2.0, D_perp=0.2, n=2, lambda_0D=0.05)
    assert time.perf_counter() - t0 < 1.0
