r"""Superconducting sigma(T) models for TF-muSR penetration-depth analysis.

This module provides two layers:

- ``rho_*`` functions for normalised superfluid density :math:`\rho_s(T)`
  (dimensionless, shape matching input temperature ``T`` in K).
- ``sc_*`` functions that map :math:`\rho_s(T)` to measured Gaussian rate
  :math:`\sigma(T)` in μs⁻¹.

Conventions
-----------

Temperature-law width parameters inherit the convention of the trended sigma;
these laws do not convert widths. Brandt field models return the second-moment
width of exp(-sigma^2*t^2/2).

Additive convention:

.. math::

    \sigma(T) = \sigma_0\,\rho_s(T) + \sigma_{bg}

Quadrature convention:

.. math::

    \sigma^2(T) = \sigma_{sc}^2\,\rho_s^2(T) + \sigma_{nm}^2

Gap magnitude can be supplied either as ``gap_ratio = Delta0/(k_B Tc)`` or as
``gap_mev``. If both are supplied, ``gap_mev`` takes precedence.

References
----------
[1] R. Prozorov and R. W. Giannetta, Supercond. Sci. Technol. 19, R41 (2006).
[2] A. Carrington and F. Manzano, Physica C 385, 205 (2003).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from asymmetry.core.fitting.sc import gaps
from asymmetry.core.fitting.sc.bcs import delta_generalized, resolve_gap_ratio
from asymmetry.core.fitting.sc.constants import GaussianWidth, lambda_nm_to_sigma_us
from asymmetry.core.fitting.sc.kernel import superfluid_density
from asymmetry.core.utils.constants import GAUSS_TO_TESLA

ArrayLikeFloat = NDArray[np.float64]

_D_WAVE_SHAPE_FACTOR = 4.0 / 3.0
_S_PLUS_G_SHAPE_FACTOR = 2.0

#: Powder-average length correction for the ab-plane penetration depth of a
#: uniaxial superconductor: the line width uses ``(3**0.25 * lambda_ab)**2`` in
#: the denominator (Pratt et al., PRB 79, 052508 (2009), Eq. (3)), i.e. the
#: powder sigma is the single-crystal value divided by ``sqrt(3)``.
_POWDER_LAMBDA_FACTOR = 3.0**0.25

#: Brandt field-dependence bracket evaluated at zero reduced field,
#: ``(1 - b) * [1 + 1.21 * (1 - sqrt(b))**3]`` at ``b = 0``. Used to normalise
#: the field factor so that ``brandt_field_factor(0) == 1`` and the ``b -> 0``
#: limit of the model reproduces :func:`lambda_nm_to_sigma_us`.
_BRANDT_BRACKET_AT_ZERO = 1.0 + 1.21
_EXTENDED_S_SHAPE_FACTOR = _D_WAVE_SHAPE_FACTOR


def _make_generalized_reduced_gap(
    *,
    gap_ratio: float,
    shape_factor: float,
) -> Callable[[ArrayLikeFloat], ArrayLikeFloat]:
    def reduced_gap(t_reduced: ArrayLikeFloat) -> ArrayLikeFloat:
        return delta_generalized(
            t_reduced,
            gap_ratio=gap_ratio,
            shape_factor=shape_factor,
        )

    return reduced_gap


def _optional_generalized_reduced_gap(
    *,
    gap_ratio: float,
    shape_factor_a: float,
) -> Callable[[ArrayLikeFloat], ArrayLikeFloat] | None:
    shape_factor = float(shape_factor_a)
    if not np.isfinite(shape_factor) or shape_factor <= 0.0:
        return None
    return _make_generalized_reduced_gap(
        gap_ratio=gap_ratio,
        shape_factor=shape_factor,
    )


def _as_temperature_array(T: NDArray[np.float64] | list[float] | float) -> ArrayLikeFloat:
    """Return temperature input as a float NumPy array."""
    return np.asarray(T, dtype=float)


def _sigma_additive(rho: ArrayLikeFloat, sigma_0: float, sigma_bg: float = 0.0) -> ArrayLikeFloat:
    """Apply additive sigma convention to a superfluid-density curve."""
    return np.asarray(float(sigma_0) * rho + float(sigma_bg), dtype=float)


def _sigma_quadrature(rho: ArrayLikeFloat, sigma_sc: float, sigma_nm: float) -> ArrayLikeFloat:
    """Apply quadrature sigma convention to a superfluid-density curve."""
    return np.asarray(
        np.sqrt((float(sigma_sc) * rho) ** 2 + float(sigma_nm) ** 2),
        dtype=float,
    )


def rho_s_wave(
    T: NDArray[np.float64] | list[float] | float,
    *,
    Tc: float,
    gap_ratio: float = 1.764,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Return :math:`\rho_s(T)` for isotropic s-wave gap, :math:`g(\phi)=1`.

    Parameters
    ----------
    T : array_like or float
        Temperature in K (scalar or array of shape ``(N,)``).
    Tc : float
        Critical temperature in K.
    gap_ratio : float, optional
        Dimensionless ratio :math:`\Delta_0/(k_B T_c)`.
    gap_mev : float or None, optional
        Optional :math:`\Delta_0` in meV. Overrides ``gap_ratio`` when given.

    Returns
    -------
    numpy.ndarray
        Dimensionless normalised superfluid density :math:`\rho_s(T)` with the
        same shape as ``T``.
    """
    ratio = resolve_gap_ratio(tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return superfluid_density(
        T,
        tc=float(Tc),
        gap_ratio=ratio,
        gap=gaps.GAP_FORMS["isotropic_s"],
    )


def rho_d_wave(
    T: NDArray[np.float64] | list[float] | float,
    *,
    Tc: float,
    gap_ratio: float = 2.14,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Return :math:`\rho_s(T)` for d-wave :math:`g(\phi)=\cos(2\phi)`.

    This model has line nodes and therefore stronger low-temperature variation
    than isotropic s-wave, typically close to linear-in-T in clean limits [1].
    The reduced gap amplitude uses the generalised weak-coupling form with the
    d-wave shape factor :math:`a=4/3`.

    Parameters
    ----------
    T : array_like or float
        Temperature in K (scalar or shape ``(N,)``).
    Tc : float
        Critical temperature in K.
    gap_ratio : float, optional
        Dimensionless :math:`\Delta_0/(k_B T_c)` (defaults to ``2.14``).
    gap_mev : float or None, optional
        Optional :math:`\Delta_0` in meV; overrides ``gap_ratio`` when given.

    Returns
    -------
    numpy.ndarray
        Dimensionless normalised :math:`\rho_s(T)` with the same shape as ``T``.
    """
    ratio = resolve_gap_ratio(tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return superfluid_density(
        T,
        tc=float(Tc),
        gap_ratio=ratio,
        gap=gaps.GAP_FORMS["d_wave"],
        reduced_gap_function=_make_generalized_reduced_gap(
            gap_ratio=ratio,
            shape_factor=_D_WAVE_SHAPE_FACTOR,
        ),
    )


def rho_anisotropic_s_cos4(
    T: NDArray[np.float64] | list[float] | float,
    *,
    Tc: float,
    gap_ratio: float = 1.764,
    a_anis: float = 0.2,
    shape_factor_a: float = 0.0,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Return :math:`\rho_s(T)` for anisotropic s-wave ``1 + a*cos(4phi)``.

    ``a_anis`` controls anisotropy. For ``abs(a_anis) < 1`` the gap remains
    nodeless; accidental nodes may appear when ``abs(a_anis) >= 1``.
    If ``shape_factor_a > 0``, use the generalised weak-coupling reduced-gap
    law with that value; otherwise fall back to the Carrington-Manzano
    interpolation.

    Parameters
    ----------
    T : array_like or float
        Temperature in K (scalar or shape ``(N,)``).
    Tc : float
        Critical temperature in K.
    gap_ratio : float, optional
        Dimensionless :math:`\Delta_0/(k_B T_c)`.
    a_anis : float, optional
        Dimensionless gap-anisotropy amplitude ``a``.
    shape_factor_a : float, optional
        Dimensionless weak-coupling shape factor (``<= 0`` uses Carrington-Manzano).
    gap_mev : float or None, optional
        Optional :math:`\Delta_0` in meV; overrides ``gap_ratio`` when given.

    Returns
    -------
    numpy.ndarray
        Dimensionless normalised :math:`\rho_s(T)` with the same shape as ``T``.
    """
    ratio = resolve_gap_ratio(tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return superfluid_density(
        T,
        tc=float(Tc),
        gap_ratio=ratio,
        gap=gaps.GAP_FORMS["anisotropic_s_cos4"],
        gap_params={"a_anis": float(a_anis)},
        reduced_gap_function=_optional_generalized_reduced_gap(
            gap_ratio=ratio,
            shape_factor_a=shape_factor_a,
        ),
    )


def rho_nonmonotonic_d(
    T: NDArray[np.float64] | list[float] | float,
    *,
    Tc: float,
    gap_ratio: float = 2.14,
    beta_nm: float = 0.8,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Return :math:`\rho_s(T)` for nonmonotonic d-wave.

    .. math::

        g(\phi)=\beta\cos(2\phi)+(1-\beta)\cos(6\phi).

    This form is commonly used as a phenomenological extension when a monotonic
    :math:`\cos(2\phi)` d-wave is insufficient [1]. The temperature-dependent
    gap amplitude uses the same d-wave weak-coupling shape factor
    :math:`a=4/3` as :func:`rho_d_wave`.

    Parameters
    ----------
    T : array_like or float
        Temperature in K (scalar or shape ``(N,)``).
    Tc : float
        Critical temperature in K.
    gap_ratio : float, optional
        Dimensionless :math:`\Delta_0/(k_B T_c)`.
    beta_nm : float, optional
        Dimensionless weight :math:`\beta` on :math:`\cos(2\phi)`.
    gap_mev : float or None, optional
        Optional :math:`\Delta_0` in meV; overrides ``gap_ratio`` when given.

    Returns
    -------
    numpy.ndarray
        Dimensionless normalised :math:`\rho_s(T)` with the same shape as ``T``.
    """
    ratio = resolve_gap_ratio(tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return superfluid_density(
        T,
        tc=float(Tc),
        gap_ratio=ratio,
        gap=gaps.GAP_FORMS["nonmonotonic_d_wave"],
        gap_params={"beta_nm": float(beta_nm)},
        reduced_gap_function=_make_generalized_reduced_gap(
            gap_ratio=ratio,
            shape_factor=_D_WAVE_SHAPE_FACTOR,
        ),
    )


def rho_p_wave_axial(
    T: NDArray[np.float64] | list[float] | float,
    *,
    Tc: float,
    gap_ratio: float = 2.0,
    shape_factor_a: float = 0.0,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Return :math:`\rho_s(T)` for 2D axial p-wave, :math:`g(\phi)=\cos\phi`.

    If ``shape_factor_a > 0``, use the generalised weak-coupling reduced-gap
    law with that value; otherwise fall back to the Carrington-Manzano
    interpolation.

    Parameters
    ----------
    T : array_like or float
        Temperature in K (scalar or shape ``(N,)``).
    Tc : float
        Critical temperature in K.
    gap_ratio : float, optional
        Dimensionless :math:`\Delta_0/(k_B T_c)`.
    shape_factor_a : float, optional
        Dimensionless weak-coupling shape factor (``<= 0`` uses Carrington-Manzano).
    gap_mev : float or None, optional
        Optional :math:`\Delta_0` in meV; overrides ``gap_ratio`` when given.

    Returns
    -------
    numpy.ndarray
        Dimensionless normalised :math:`\rho_s(T)` with the same shape as ``T``.
    """
    ratio = resolve_gap_ratio(tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return superfluid_density(
        T,
        tc=float(Tc),
        gap_ratio=ratio,
        gap=gaps.GAP_FORMS["p_wave_axial_2d"],
        reduced_gap_function=_optional_generalized_reduced_gap(
            gap_ratio=ratio,
            shape_factor_a=shape_factor_a,
        ),
    )


def rho_extended_s(
    T: NDArray[np.float64] | list[float] | float,
    *,
    Tc: float,
    gap_ratio: float = 2.14,
    signed: bool = False,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Return :math:`\rho_s(T)` for extended s-wave based on ``cos(2phi)``.

    Set ``signed=True`` to preserve sign of :math:`\cos(2\phi)`. The default
    uses magnitude because the quasiparticle excitation energy depends on
    :math:`|\Delta|`. The reduced gap amplitude uses the generalised
    weak-coupling form with :math:`a=4/3`, consistent with the
    :math:`\cos(2\phi)` basis tabulated in Ref. [1].

    Parameters
    ----------
    T : array_like or float
        Temperature in K (scalar or shape ``(N,)``).
    Tc : float
        Critical temperature in K.
    gap_ratio : float, optional
        Dimensionless :math:`\Delta_0/(k_B T_c)`.
    signed : bool, optional
        If ``True``, retain the sign of :math:`\cos(2\phi)`.
    gap_mev : float or None, optional
        Optional :math:`\Delta_0` in meV; overrides ``gap_ratio`` when given.

    Returns
    -------
    numpy.ndarray
        Dimensionless normalised :math:`\rho_s(T)` with the same shape as ``T``.
    """
    ratio = resolve_gap_ratio(tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return superfluid_density(
        T,
        tc=float(Tc),
        gap_ratio=ratio,
        gap=gaps.GAP_FORMS["extended_s"],
        gap_params={"signed": bool(signed)},
        reduced_gap_function=_make_generalized_reduced_gap(
            gap_ratio=ratio,
            shape_factor=_EXTENDED_S_SHAPE_FACTOR,
        ),
    )


def rho_p_wave_polar_3d(
    T: NDArray[np.float64] | list[float] | float,
    *,
    Tc: float,
    gap_ratio: float = 2.0,
    shape_factor_a: float = 0.0,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Return :math:`\rho_s(T)` for the spherical sin(theta) gap example.

    Uses :math:`g(\theta)=\sin\theta` with spherical angular averaging.
    If ``shape_factor_a > 0``, use the generalised weak-coupling reduced-gap
    law with that value; otherwise fall back to the Carrington-Manzano
    interpolation.

    Parameters
    ----------
    T : array_like or float
        Temperature in K (scalar or shape ``(N,)``).
    Tc : float
        Critical temperature in K.
    gap_ratio : float, optional
        Dimensionless :math:`\Delta_0/(k_B T_c)`.
    shape_factor_a : float, optional
        Dimensionless weak-coupling shape factor (``<= 0`` uses Carrington-Manzano).
    gap_mev : float or None, optional
        Optional :math:`\Delta_0` in meV; overrides ``gap_ratio`` when given.

    Returns
    -------
    numpy.ndarray
        Dimensionless normalised :math:`\rho_s(T)` with the same shape as ``T``.
    """
    ratio = resolve_gap_ratio(tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return superfluid_density(
        T,
        tc=float(Tc),
        gap_ratio=ratio,
        gap=gaps.GAP_FORMS["line_node_3d"],
        reduced_gap_function=_optional_generalized_reduced_gap(
            gap_ratio=ratio,
            shape_factor_a=shape_factor_a,
        ),
    )


def rho_s_plus_g(
    T: NDArray[np.float64] | list[float] | float,
    *,
    Tc: float,
    gap_ratio: float = 2.77,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Return :math:`\rho_s(T)` for s+g-wave anisotropic singlet gap.

    .. math::

       g(\theta,\phi)=\frac{1-\sin^4\theta\cos(4\phi)}{2}.

    The default ``gap_ratio=2.77`` follows the weak-coupling tabulation used
    in Ref. [1]. The reduced gap amplitude uses the generalised weak-coupling
    form with the s+g shape factor :math:`a=2`.

    Parameters
    ----------
    T : array_like or float
        Temperature in K (scalar or shape ``(N,)``).
    Tc : float
        Critical temperature in K.
    gap_ratio : float, optional
        Dimensionless ratio :math:`\Delta_0/(k_B T_c)`.
    gap_mev : float or None, optional
        Optional :math:`\Delta_0` in meV. Overrides ``gap_ratio`` when given.

    Returns
    -------
    numpy.ndarray
        Dimensionless normalised :math:`\rho_s(T)` with the same shape as ``T``.
    """
    ratio = resolve_gap_ratio(tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return superfluid_density(
        T,
        tc=float(Tc),
        gap_ratio=ratio,
        gap=gaps.GAP_FORMS["s_plus_g"],
        reduced_gap_function=_make_generalized_reduced_gap(
            gap_ratio=ratio,
            shape_factor=_S_PLUS_G_SHAPE_FACTOR,
        ),
    )


def sc_s_wave(
    T: NDArray[np.float64] | list[float] | float,
    sigma_0: float,
    Tc: float,
    gap_ratio: float = 1.764,
    sigma_bg: float = 0.0,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Additive isotropic s-wave model for measured :math:`\sigma(T)`.

    .. math::

       \sigma(T) = \sigma_0\,\rho_s(T) + \sigma_{bg}

    Parameters
    ----------
    T : array_like or float
        Temperature in K (scalar or shape ``(N,)``).
    sigma_0 : float
        Zero-temperature superconducting depolarisation rate in μs⁻¹.
    Tc : float
        Critical temperature in K.
    gap_ratio : float, optional
        Dimensionless :math:`\Delta_0/(k_B T_c)`.
    sigma_bg : float, optional
        Temperature-independent background rate in μs⁻¹.
    gap_mev : float or None, optional
        Optional :math:`\Delta_0` in meV; overrides ``gap_ratio`` when given.

    Returns
    -------
    numpy.ndarray
        Gaussian depolarisation rate :math:`\sigma(T)` in μs⁻¹, matching ``T``.
    """
    rho = rho_s_wave(T, Tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return _sigma_additive(rho, sigma_0=sigma_0, sigma_bg=sigma_bg)


def sc_d_wave(
    T: NDArray[np.float64] | list[float] | float,
    sigma_0: float,
    Tc: float,
    gap_ratio: float = 2.14,
    sigma_bg: float = 0.0,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Additive d-wave model for measured :math:`\sigma(T)`."""
    rho = rho_d_wave(T, Tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return _sigma_additive(rho, sigma_0=sigma_0, sigma_bg=sigma_bg)


def sc_anisotropic_s_cos4(
    T: NDArray[np.float64] | list[float] | float,
    sigma_0: float,
    Tc: float,
    gap_ratio: float = 1.764,
    a_anis: float = 0.2,
    shape_factor_a: float = 0.0,
    sigma_bg: float = 0.0,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Additive anisotropic-s model for measured :math:`\sigma(T)`."""
    rho = rho_anisotropic_s_cos4(
        T,
        Tc=Tc,
        gap_ratio=gap_ratio,
        a_anis=a_anis,
        shape_factor_a=shape_factor_a,
        gap_mev=gap_mev,
    )
    return _sigma_additive(rho, sigma_0=sigma_0, sigma_bg=sigma_bg)


def sc_nonmonotonic_d(
    T: NDArray[np.float64] | list[float] | float,
    sigma_0: float,
    Tc: float,
    gap_ratio: float = 2.14,
    beta_nm: float = 0.8,
    sigma_bg: float = 0.0,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Additive nonmonotonic-d model for measured :math:`\sigma(T)`."""
    rho = rho_nonmonotonic_d(
        T,
        Tc=Tc,
        gap_ratio=gap_ratio,
        beta_nm=beta_nm,
        gap_mev=gap_mev,
    )
    return _sigma_additive(rho, sigma_0=sigma_0, sigma_bg=sigma_bg)


def sc_p_wave_axial(
    T: NDArray[np.float64] | list[float] | float,
    sigma_0: float,
    Tc: float,
    gap_ratio: float = 2.0,
    shape_factor_a: float = 0.0,
    sigma_bg: float = 0.0,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Additive 2D axial p-wave model for measured :math:`\sigma(T)`."""
    rho = rho_p_wave_axial(
        T, Tc=Tc, gap_ratio=gap_ratio, shape_factor_a=shape_factor_a, gap_mev=gap_mev
    )
    return _sigma_additive(rho, sigma_0=sigma_0, sigma_bg=sigma_bg)


def sc_extended_s(
    T: NDArray[np.float64] | list[float] | float,
    sigma_0: float,
    Tc: float,
    gap_ratio: float = 2.14,
    signed_gap: float = 0.0,
    sigma_bg: float = 0.0,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Additive extended-s model for measured :math:`\sigma(T)`."""
    rho = rho_extended_s(
        T,
        Tc=Tc,
        gap_ratio=gap_ratio,
        signed=bool(signed_gap),
        gap_mev=gap_mev,
    )
    return _sigma_additive(rho, sigma_0=sigma_0, sigma_bg=sigma_bg)


def sc_s_plus_g(
    T: NDArray[np.float64] | list[float] | float,
    sigma_0: float,
    Tc: float,
    gap_ratio: float = 2.77,
    sigma_bg: float = 0.0,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Additive s+g model for measured :math:`\sigma(T)`.

    .. math::

       \sigma(T) = \sigma_0\,\rho_{s+g}(T) + \sigma_{bg}.
    """
    rho = rho_s_plus_g(T, Tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return _sigma_additive(rho, sigma_0=sigma_0, sigma_bg=sigma_bg)


def sc_alpha_model(
    T: NDArray[np.float64] | list[float] | float,
    sigma_0: float,
    Tc: float,
    alpha_sc: float = 1.0,
    sigma_bg: float = 0.0,
) -> ArrayLikeFloat:
    """Single-gap alpha model using isotropic BCS kernel.

    alpha_sc rescales the weak-coupling s-wave ratio 1.764.
    """
    effective_ratio = max(float(alpha_sc), 1e-6) * 1.764
    rho = rho_s_wave(T, Tc=Tc, gap_ratio=effective_ratio)
    return _sigma_additive(rho, sigma_0=sigma_0, sigma_bg=sigma_bg)


def sc_two_gap_ss(
    T: NDArray[np.float64] | list[float] | float,
    sigma_0: float,
    Tc: float,
    gap_ratio_1: float = 1.2,
    gap_ratio_2: float = 2.2,
    weight: float = 0.5,
    sigma_bg: float = 0.0,
) -> ArrayLikeFloat:
    r"""Two-gap isotropic model, weighted superfluid density sum.

    .. math::

        \rho_s(T) = w\rho_1(T) + (1-w)\rho_2(T),\quad 0\le w\le 1.

    This is the standard MgB₂-style alpha-model decomposition for multiband
    superconductors [2].
    """
    w = np.clip(float(weight), 0.0, 1.0)
    rho_1 = rho_s_wave(T, Tc=Tc, gap_ratio=gap_ratio_1)
    rho_2 = rho_s_wave(T, Tc=Tc, gap_ratio=gap_ratio_2)
    rho = w * rho_1 + (1.0 - w) * rho_2
    return _sigma_additive(rho, sigma_0=sigma_0, sigma_bg=sigma_bg)


def sc_two_gap_sd(
    T: NDArray[np.float64] | list[float] | float,
    sigma_0: float,
    Tc: float,
    gap_ratio_s: float = 1.764,
    gap_ratio_d: float = 2.14,
    weight: float = 0.5,
    sigma_bg: float = 0.0,
) -> ArrayLikeFloat:
    """Two-gap mixed-symmetry model (s + d weighted sum)."""
    w = np.clip(float(weight), 0.0, 1.0)
    rho_s = rho_s_wave(T, Tc=Tc, gap_ratio=gap_ratio_s)
    rho_d = rho_d_wave(T, Tc=Tc, gap_ratio=gap_ratio_d)
    rho = w * rho_s + (1.0 - w) * rho_d
    return _sigma_additive(rho, sigma_0=sigma_0, sigma_bg=sigma_bg)


def sc_s_wave_q(
    T: NDArray[np.float64] | list[float] | float,
    sigma_sc: float,
    sigma_nm: float,
    Tc: float,
    gap_ratio: float = 1.764,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Quadrature s-wave model for measured :math:`\sigma(T)`.

    Use this convention when independent Gaussian broadening channels combine
    at the second-moment level, motivating
    :math:`\sigma^2=(\sigma_{sc}\rho_s)^2+\sigma_{nm}^2`.
    """
    rho = rho_s_wave(T, Tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return _sigma_quadrature(rho, sigma_sc=sigma_sc, sigma_nm=sigma_nm)


def sc_d_wave_q(
    T: NDArray[np.float64] | list[float] | float,
    sigma_sc: float,
    sigma_nm: float,
    Tc: float,
    gap_ratio: float = 2.14,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Quadrature d-wave model for measured :math:`\sigma(T)`."""
    rho = rho_d_wave(T, Tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return _sigma_quadrature(rho, sigma_sc=sigma_sc, sigma_nm=sigma_nm)


def sc_s_plus_g_q(
    T: NDArray[np.float64] | list[float] | float,
    sigma_sc: float,
    sigma_nm: float,
    Tc: float,
    gap_ratio: float = 2.77,
    gap_mev: float | None = None,
) -> ArrayLikeFloat:
    r"""Quadrature s+g model for measured :math:`\sigma(T)`.

    This is useful when superconducting and non-superconducting linewidth
    channels are treated as independent Gaussian contributions that add in
    quadrature.
    """
    rho = rho_s_plus_g(T, Tc=Tc, gap_ratio=gap_ratio, gap_mev=gap_mev)
    return _sigma_quadrature(rho, sigma_sc=sigma_sc, sigma_nm=sigma_nm)


def brandt_field_factor(b: NDArray[np.float64] | list[float] | float) -> ArrayLikeFloat:
    r"""Return the normalised Brandt field-dependence factor :math:`g(b)`.

    .. math::

        g(b) = \frac{(1-b)\,[1 + 1.21\,(1-\sqrt{b})^3]}{1 + 1.21},
        \qquad b = B_0/B_{c2}.

    This is Brandt's Ginzburg-Landau result for the field dependence of the
    second moment of an ideal triangular vortex lattice
    (Brandt, Phys. Rev. B 68, 054506 (2003)), normalised so that
    :math:`g(0)=1`. For :math:`b \ge 1` (at or above :math:`B_{c2}` there is no
    vortex lattice) the factor is clamped to ``0``; negative ``b`` is clamped to
    ``0`` so the ``sqrt`` stays real.

    Parameters
    ----------
    b : array_like or float
        Dimensionless reduced field :math:`B_0 / B_{c2}` (scalar or shape ``(N,)``).

    Returns
    -------
    numpy.ndarray
        Dimensionless normalised field factor :math:`g(b)` matching ``b``.
    """
    bb = np.asarray(b, dtype=float)
    b_clipped = np.clip(bb, 0.0, 1.0)
    bracket = 1.0 + 1.21 * np.power(1.0 - np.sqrt(b_clipped), 3)
    factor = (1.0 - b_clipped) * bracket / _BRANDT_BRACKET_AT_ZERO
    # Above Bc2 (and at exactly Bc2) the vortex lattice is destroyed.
    return np.asarray(np.where(bb >= 1.0, 0.0, factor), dtype=float)


def brandt_field_width_sigma(
    B0: NDArray[np.float64] | list[float] | float,
    lambda_ab: float,
    Bc2: float,
    sigma_bg: float = 0.0,
    *,
    powder: bool = False,
) -> ArrayLikeFloat:
    r"""Brandt field-dependent vortex-lattice line width :math:`\sigma(B_0)`.

    Returns the second-moment width of a type-II superconductor
    as a function of applied transverse field, from which the magnetic
    penetration depth is extracted:

    .. math::

        \sigma(B_0) = \sigma_0(\lambda)\,g(b),
        \qquad b = B_0/B_{c2},

    where :math:`\sigma_0(\lambda)=\gamma_\mu\,C_B\,\Phi_0/\lambda^2` is the
    field-independent London limit (the :math:`b\to 0` maximum, supplied by
    :func:`asymmetry.core.fitting.sc.constants.lambda_nm_to_sigma_us`) and
    :math:`g(b)` is the normalised Brandt factor (:func:`~asymmetry.core.fitting.sc.models.brandt_field_factor`).
    Equivalently, in the commonly cited single-crystal form,

    .. math::

        \sigma(B_0)\,[\mu s^{-1}] \approx 4.85\times10^{4}\,(1-b)
        [1 + 1.21(1-\sqrt{b})^3]\,\lambda^{-2}\,[\mathrm{nm}^{-2}].

    Parameters
    ----------
    B0 : array_like or float
        Applied transverse field in **G** (scalar or shape ``(N,)``).
    lambda_ab : float
        Positive magnetic penetration depth in **nm**. For ``powder=True`` this
        is the ab-plane depth :math:`\lambda_{ab}`. Positive infinity gives
        zero vortex-lattice width; non-positive depths give ``NaN``.
    Bc2 : float
        Upper critical field :math:`B_{c2}` in **T**.
    sigma_bg : float, optional
        Optional field-independent (e.g. nuclear) second-moment width in
        μs⁻¹, added in quadrature
        :math:`\sigma=\sqrt{\sigma_{VL}^2+\sigma_{bg}^2}` (Pratt *et al.*,
        Phys. Rev. B **79**, 052508 (2009), Eq. (2)). Defaults to ``0.0``.
    powder : bool, optional
        When ``True``, apply the polycrystalline ab-plane average, replacing
        :math:`\lambda_{ab}` by :math:`3^{1/4}\lambda_{ab}` so the line width is
        the single-crystal value divided by :math:`\sqrt{3}` (Pratt Eq. (3)).

    Returns
    -------
    numpy.ndarray
        Second-moment width :math:`\sigma(B_0)` in μs⁻¹ (for
        ``exp(-sigma^2*t^2/2)``), matching the shape of ``B0``.

    References
    ----------
    E. H. Brandt, Phys. Rev. B 37, 2349 (1988); 68, 054506 (2003).
    """
    field_tesla = np.abs(np.asarray(B0, dtype=float)) * GAUSS_TO_TESLA
    bc2_safe = max(float(Bc2), 1e-12)
    b = field_tesla / bc2_safe

    effective_lambda = float(lambda_ab)
    if powder:
        effective_lambda *= _POWDER_LAMBDA_FACTOR

    sigma_0 = lambda_nm_to_sigma_us(effective_lambda, width=GaussianWidth.SECOND_MOMENT)
    sigma_vl = np.asarray(sigma_0 * brandt_field_factor(b), dtype=float)
    return np.hypot(sigma_vl, float(sigma_bg))


def brandt_field_width_sigma_powder(
    B0: NDArray[np.float64] | list[float] | float,
    lambda_ab: float,
    Bc2: float,
    sigma_bg: float = 0.0,
) -> ArrayLikeFloat:
    r"""Polycrystalline variant of :func:`brandt_field_width_sigma`.

    Thin wrapper with ``powder=True`` so it can be registered as its own
    parameter-trend component (the registry invokes ``function(x, **params)``
    with only the fitted parameters as keywords).
    """
    return brandt_field_width_sigma(
        B0, lambda_ab=lambda_ab, Bc2=Bc2, sigma_bg=sigma_bg, powder=True
    )


def rho_to_lambda_inv_sq(
    rho: NDArray[np.float64] | list[float] | float,
    *,
    lambda_0_nm: float,
) -> ArrayLikeFloat:
    r"""Convert normalised :math:`\rho_s(T)` to :math:`\lambda^{-2}(T)` in nm⁻².

    Parameters
    ----------
    rho : array_like or float
        Dimensionless superfluid density :math:`\rho_s(T)` (scalar or shape ``(N,)``).
    lambda_0_nm : float
        Zero-temperature penetration depth :math:`\lambda(0)` in nm.

    Returns
    -------
    numpy.ndarray
        Inverse squared penetration depth :math:`\lambda^{-2}(T)` in nm⁻²,
        matching the shape of ``rho``.
    """
    lam0 = max(float(lambda_0_nm), 1e-12)
    return np.asarray(np.asarray(rho, dtype=float) / (lam0 * lam0), dtype=float)


def rho_to_lambda(
    rho: NDArray[np.float64] | list[float] | float,
    *,
    lambda_0_nm: float,
) -> ArrayLikeFloat:
    r"""Convert normalised :math:`\rho_s(T)` to :math:`\lambda(T)` in nm.

    Parameters
    ----------
    rho : array_like or float
        Dimensionless superfluid density :math:`\rho_s(T)` (scalar or shape ``(N,)``).
    lambda_0_nm : float
        Zero-temperature penetration depth :math:`\lambda(0)` in nm.

    Returns
    -------
    numpy.ndarray
        Penetration depth :math:`\lambda(T)` in nm (``inf`` where
        ``rho <= 0``), matching the shape of ``rho``.
    """
    lam0 = max(float(lambda_0_nm), 1e-12)
    rho_arr = np.asarray(rho, dtype=float)
    out = np.full_like(rho_arr, np.inf, dtype=float)
    positive = rho_arr > 0.0
    out[positive] = lam0 / np.sqrt(rho_arr[positive])
    return out


def lambda_inv_sq_from_model(
    T: NDArray[np.float64] | list[float] | float,
    *,
    rho_function: Callable[..., ArrayLikeFloat],
    lambda_0_nm: float,
    **kwargs: float,
) -> ArrayLikeFloat:
    r"""Evaluate :math:`\lambda^{-2}(T)` in nm⁻² from any ``rho_function`` callable.

    Parameters
    ----------
    T : array_like or float
        Temperature in K (scalar or shape ``(N,)``).
    rho_function : callable
        Model callable returning dimensionless :math:`\rho_s(T)`.
    lambda_0_nm : float
        Zero-temperature penetration depth :math:`\lambda(0)` in nm.
    **kwargs : float
        Additional keyword arguments forwarded to ``rho_function``.

    Returns
    -------
    numpy.ndarray
        :math:`\lambda^{-2}(T)` in nm⁻², matching the shape of ``T``.
    """
    _ = _as_temperature_array(T)
    rho = np.asarray(rho_function(T, **kwargs), dtype=float)
    return rho_to_lambda_inv_sq(rho, lambda_0_nm=lambda_0_nm)


def lambda_from_model(
    T: NDArray[np.float64] | list[float] | float,
    *,
    rho_function: Callable[..., ArrayLikeFloat],
    lambda_0_nm: float,
    **kwargs: float,
) -> ArrayLikeFloat:
    r"""Evaluate :math:`\lambda(T)` in nm from any ``rho_function`` callable.

    Parameters
    ----------
    T : array_like or float
        Temperature in K (scalar or shape ``(N,)``).
    rho_function : callable
        Model callable returning dimensionless :math:`\rho_s(T)`.
    lambda_0_nm : float
        Zero-temperature penetration depth :math:`\lambda(0)` in nm.
    **kwargs : float
        Additional keyword arguments forwarded to ``rho_function``.

    Returns
    -------
    numpy.ndarray
        Penetration depth :math:`\lambda(T)` in nm, matching the shape of ``T``.
    """
    _ = _as_temperature_array(T)
    rho = np.asarray(rho_function(T, **kwargs), dtype=float)
    return rho_to_lambda(rho, lambda_0_nm=lambda_0_nm)
