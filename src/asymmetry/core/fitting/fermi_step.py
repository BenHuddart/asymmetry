"""Fermi-function step across a transition and its closed-form seeds."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def fermi_step(x: NDArray, A1: float, A2: float, Tc: float, dT: float) -> NDArray[np.float64]:
    """Fermi-function (logistic) step across a transition.

    ``y(T) = A2 + (A1 - A2) / (exp((T - Tc)/dT) + 1)``, which runs from the
    low-temperature plateau ``A1`` to the high-temperature plateau ``A2`` with
    midpoint ``Tc`` (where ``y = (A1 + A2)/2``) and width ``dT`` (the 10–90 %
    rise spans ``2 ln 9 · dT``). Plateaus rather than an amplitude + offset let
    one sign convention fit a rising step (the weak-transverse-field paramagnetic
    asymmetry) and a falling one (the zero-field 1/3 tail) alike.

    Evaluated through the logistic ``expit`` so a narrow width never overflows
    ``exp``. ``dT`` is kept strictly positive by its parameter floor (see
    ``PARAM_INFO_REGISTRY["dT"]``).
    """
    from scipy.special import expit

    tt = np.asarray(x, dtype=float)
    return A2 + (A1 - A2) * expit((Tc - tt) / dT)


def level_crossing(x: NDArray[np.float64], z: NDArray[np.float64], level: float) -> float | None:
    """x where the normalised step ``z`` first reaches ``level`` (linear interpolation).

    ``z`` is the trace rescaled so its cold plateau is 0 and its warm plateau 1;
    ``x`` is sorted ascending. Returns ``None`` when ``z`` never reaches
    ``level``.
    """
    reached = np.nonzero(z >= level)[0]
    if reached.size == 0:
        return None
    i = int(reached[0])
    if i == 0:
        return float(x[0])
    x0, x1, z0, z1 = x[i - 1], x[i], z[i - 1], z[i]
    return float(x0 + (level - z0) * (x1 - x0) / (z1 - z0))


def fermi_step_seeds(x: NDArray[np.float64], y: NDArray[np.float64]) -> dict[str, float]:
    """Closed-form ``FermiStep`` seeds from an x-sorted, finite trace.

    The plateaus ``A1``/``A2`` are the means of the coldest and warmest fifth of
    the points (at least one each). With the trace normalised to run 0 → 1
    between them, ``Tc`` is the half-step crossing and ``dT`` follows from the
    10–90 % crossings, which a logistic step places ``2 ln 9 · dT`` apart. A
    flat trace seeds only the plateaus.
    """
    if x.size < 2:
        return {}
    k = max(1, x.size // 5)
    a1 = float(np.mean(y[:k]))
    a2 = float(np.mean(y[-k:]))
    seeds = {"A1": a1, "A2": a2}
    if a2 == a1:
        return seeds
    z = (y - a1) / (a2 - a1)
    tc = level_crossing(x, z, 0.5)
    if tc is not None:
        seeds["Tc"] = tc
    x10 = level_crossing(x, z, 0.1)
    x90 = level_crossing(x, z, 0.9)
    if x10 is not None and x90 is not None and x90 > x10:
        seeds["dT"] = float((x90 - x10) / (2.0 * np.log(9.0)))
    return seeds
