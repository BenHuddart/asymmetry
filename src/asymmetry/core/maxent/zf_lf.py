"""Joint baseline normalisation and tied nuisance regression for ZF/LF MaxEnt.

In zero or longitudinal field, forward (0°) and backward (180°) detector groups
measure the same polarisation ``P(t)`` with opposite sign and relative count
efficiency ``α = N_{0,F} / N_{0,B}``:

``s_F(t) = α N_{0,B} (1 + A_0 P(t))``, ``s_B(t) = N_{0,B} (1 - A_0 P(t))``.

Estimating ``N_{0,B}`` jointly from the polarisation-cancelling combination
``0.5 * (s_F / α + s_B)`` preserves static tails (``P̄ ≠ 0``) and maps both
groups onto identical fractional-residual units ``y_F = +A_0 P(t)`` and
``y_B = -A_0 P(t)``. Because ``α`` is already removed at normalisation, the
per-cycle nuisance fit solves one joint ``1/σ``-whitened linear least-squares
problem enforcing equal fractional amplitude ``a_F = a_B = a`` and/or equal
fractional offset ``b_F = b_B = b``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from asymmetry.core.transform.grouping import grouping_balances

if TYPE_CHECKING:
    from asymmetry.core.maxent.engine import (
        GroupCountSignal,
        MaxEntConfig,
        MaxEntInput,
        MaxEntState,
    )


def resolve_zf_lf_pair(
    selected: Sequence[int],
    grouping: Mapping[str, object] | None,
) -> tuple[list[int], dict[int, float], float]:
    """Order a two-group ZF/LF selection as ``[forward, backward]`` and resolve ``α``.

    Parameters
    ----------
    selected : sequence of int
        Selected group IDs (must contain exactly two groups).
    grouping : Mapping or None
        Run grouping dictionary carrying optional ``forward_group``,
        ``backward_group``, and projection/scalar ``alpha`` balances.

    Returns
    -------
    tuple of (list of int, dict of int to float, float)
        ``(ordered_ids, phase_map, alpha)`` where ``ordered_ids`` puts forward
        first and backward second, ``phase_map`` pins them to ``0.0°`` and
        ``180.0°``, and ``alpha`` is the finite positive ``N_{0,F}/N_{0,B}``
        efficiency ratio for that pair.

    Raises
    ------
    ValueError
        If ``selected`` does not contain exactly two groups.
    """
    ordered = [int(gid) for gid in selected]
    if len(ordered) != 2:
        raise ValueError("ZF/LF mode requires exactly two selected groups (forward/backward).")
    grouping_dict = dict(grouping) if isinstance(grouping, Mapping) else {}
    # Order by forward/backward designation (not sorted id) so forward is pinned
    # to 0° and receives the α-scaled baseline even when backward has the lower id.
    forward_group = grouping_dict.get("forward_group")
    backward_group = grouping_dict.get("backward_group")
    if backward_group in ordered and forward_group not in ordered:
        ordered = [gid for gid in ordered if gid != backward_group] + [int(backward_group)]
    elif forward_group in ordered:
        ordered = [int(forward_group)] + [gid for gid in ordered if gid != forward_group]
    phase_map = {ordered[0]: 0.0, ordered[1]: 180.0}
    alpha, _ = grouping_balances(grouping_dict, pair=(ordered[0], ordered[1]))
    return ordered, phase_map, float(alpha)


def weighted_baseline(
    signal: NDArray[np.float64],
    sigma: NDArray[np.float64],
    mask: NDArray[np.bool_],
    *,
    min_positive: float,
) -> float:
    """Return the ``1/σ²``-weighted mean of ``signal[mask]``.

    Parameters
    ----------
    signal : numpy.ndarray
        1D lifetime-corrected count signal.
    sigma : numpy.ndarray
        1D 1σ uncertainties matching ``signal``.
    mask : numpy.ndarray
        Boolean mask of valid in-window bins (must contain at least one ``True``).
    min_positive : float
        Positive floor preventing division by zero in ``1/σ²``.

    Returns
    -------
    float
        Inverse-variance weighted mean (falling back to unweighted mean if
        total weight is non-positive or non-finite).
    """
    weights = 1.0 / np.square(np.maximum(sigma[mask], min_positive))
    weight_total = float(np.sum(weights))
    if np.isfinite(weight_total) and weight_total > 0.0:
        return float(np.sum(signal[mask] * weights) / weight_total)
    return float(np.nanmean(signal[mask]))


def inflate_excluded_sigma(
    time_us: NDArray[np.float64],
    sigma: NDArray[np.float64],
    *,
    exclude_t_min_us: float | None,
    exclude_t_max_us: float | None,
    inflation: float,
) -> NDArray[np.float64]:
    """Inflate ``sigma`` inside ``[exclude_t_min_us, exclude_t_max_us]`` (μs).

    Parameters
    ----------
    time_us : numpy.ndarray
        1D time axis in μs.
    sigma : numpy.ndarray
        1D 1σ uncertainties matching ``time_us``.
    exclude_t_min_us, exclude_t_max_us : float or None
        Inclusive interior de-weight window bounds in μs. Inactive when either
        bound is ``None`` or ``exclude_t_max_us <= exclude_t_min_us``.
    inflation : float
        Multiplicative inflation factor applied inside the exclusion window.

    Returns
    -------
    numpy.ndarray
        Original ``sigma`` when inactive, or a copy with interior bins scaled by
        ``inflation``.
    """
    if (
        exclude_t_min_us is not None
        and exclude_t_max_us is not None
        and exclude_t_max_us > exclude_t_min_us
    ):
        in_window = (time_us >= float(exclude_t_min_us)) & (time_us <= float(exclude_t_max_us))
        return np.where(in_window, sigma * inflation, sigma)
    return sigma


def estimate_zf_lf_baselines(
    *,
    forward_time_us: NDArray[np.float64],
    forward_signal: NDArray[np.float64],
    forward_sigma: NDArray[np.float64],
    forward_mask: NDArray[np.bool_],
    backward_time_us: NDArray[np.float64],
    backward_signal: NDArray[np.float64],
    backward_sigma: NDArray[np.float64],
    backward_mask: NDArray[np.bool_],
    alpha: float,
    exclude_t_min_us: float | None,
    exclude_t_max_us: float | None,
    exclusion_sigma_inflation: float,
    min_positive: float,
) -> tuple[float, float]:
    """Estimate joint α-coupled baselines ``(α N̂_{0,B}, N̂_{0,B})`` for ZF/LF mode.

    When both groups share an identical time grid and have overlapping valid
    bins, ``N̂_{0,B}`` is the inverse-variance weighted mean of the pointwise
    polarisation-cancelling average ``u_i = 0.5 * (s_F(t_i) / α + s_B(t_i))``
    with weights ``1 / (σ_{s,F}(t_i)² / α² + σ_{s,B}(t_i)²)``. Otherwise it
    falls back to ``0.5 * (s̄_F / α + s̄_B)`` from each group's ``1/σ²``-weighted
    baseline. Interior-exclusion inflation is applied to ``σ_{s,g}`` before
    weighting so glitches inside the de-weight window do not bias ``N̂_{0,B}``.

    Parameters
    ----------
    forward_time_us, backward_time_us : numpy.ndarray
        1D time axes in μs for the forward (0°) and backward (180°) groups.
    forward_signal, backward_signal : numpy.ndarray
        1D lifetime-corrected count signals.
    forward_sigma, backward_sigma : numpy.ndarray
        1D 1σ uncertainties on the lifetime-corrected signals.
    forward_mask, backward_mask : numpy.ndarray
        Boolean masks of valid in-window bins for each group.
    alpha : float
        Dimensionless forward/backward count efficiency ratio ``N_{0,F}/N_{0,B}``
        (must be finite and strictly positive).
    exclude_t_min_us, exclude_t_max_us : float or None
        Optional interior de-weight window bounds in μs.
    exclusion_sigma_inflation : float
        Multiplicative σ inflation factor for bins inside the de-weight window.
    min_positive : float
        Positive guard floor matching the MaxEnt engine.

    Returns
    -------
    tuple of (float, float)
        Pair ``(baseline_forward, baseline_backward) = (α * N̂_{0,B}, N̂_{0,B})``.

    Raises
    ------
    ValueError
        If ``alpha`` is not finite and strictly positive.
    """
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"ZF/LF mode requires a finite positive alpha; got {alpha!r}.")

    sigma_f = inflate_excluded_sigma(
        forward_time_us,
        forward_sigma,
        exclude_t_min_us=exclude_t_min_us,
        exclude_t_max_us=exclude_t_max_us,
        inflation=exclusion_sigma_inflation,
    )
    sigma_b = inflate_excluded_sigma(
        backward_time_us,
        backward_sigma,
        exclude_t_min_us=exclude_t_min_us,
        exclude_t_max_us=exclude_t_max_us,
        inflation=exclusion_sigma_inflation,
    )

    n0_b: float | None = None
    if forward_time_us.shape == backward_time_us.shape and np.allclose(
        forward_time_us, backward_time_us, rtol=0.0, atol=1.0e-12
    ):
        both = forward_mask & backward_mask
        if np.any(both):
            # Pointwise u_i = 0.5*(s_F/α + s_B) cancels ±A_0 P(t_i) exactly at
            # every bin, preserving static 1/3 tails and LF repolarisation.
            # Var(u_i) ∝ σ_F²/α² + σ_B² gives the minimum-variance weights.
            unpolarised = 0.5 * (forward_signal[both] / alpha + backward_signal[both])
            var_f = np.square(np.maximum(sigma_f[both], min_positive)) / (alpha * alpha)
            var_b = np.square(np.maximum(sigma_b[both], min_positive))
            weights = 1.0 / (var_f + var_b)
            weight_total = float(np.sum(weights))
            if np.isfinite(weight_total) and weight_total > 0.0:
                n0_b = float(np.sum(unpolarised * weights) / weight_total)
            else:
                n0_b = float(np.nanmean(unpolarised))

    if n0_b is None:
        s_bar_f = weighted_baseline(
            forward_signal, sigma_f, forward_mask, min_positive=min_positive
        )
        s_bar_b = weighted_baseline(
            backward_signal, sigma_b, backward_mask, min_positive=min_positive
        )
        n0_b = 0.5 * (s_bar_f / alpha + s_bar_b)

    if not np.isfinite(n0_b) or abs(n0_b) <= min_positive:
        n0_b = 1.0
    return float(alpha * n0_b), float(n0_b)


def resolve_group_baselines(
    prepared_signals: Sequence[tuple[GroupCountSignal, NDArray[np.bool_]]],
    config: MaxEntConfig,
    *,
    zf_lf_alpha: float | None,
    exclusion_sigma_inflation: float,
    min_positive: float,
) -> list[float]:
    """Return one baseline per prepared group for either ``general`` or ``zf_lf`` mode."""
    if config.mode == "zf_lf":
        if zf_lf_alpha is None:
            raise ValueError("ZF/LF mode requires a finite positive alpha; got None.")
        (forward_sig, forward_mask), (backward_sig, backward_mask) = prepared_signals
        return list(
            estimate_zf_lf_baselines(
                forward_time_us=forward_sig.time_us,
                forward_signal=forward_sig.signal,
                forward_sigma=forward_sig.sigma,
                forward_mask=forward_mask,
                backward_time_us=backward_sig.time_us,
                backward_signal=backward_sig.signal,
                backward_sigma=backward_sig.sigma,
                backward_mask=backward_mask,
                alpha=float(zf_lf_alpha),
                exclude_t_min_us=config.exclude_t_min_us,
                exclude_t_max_us=config.exclude_t_max_us,
                exclusion_sigma_inflation=exclusion_sigma_inflation,
                min_positive=min_positive,
            )
        )
    baselines: list[float] = []
    for group_signal, mask in prepared_signals:
        # 1/σ²-weighted mean pins the baseline to early high-statistics bins
        # rather than late e^{t/τ}-amplified bins.
        baseline = weighted_baseline(
            group_signal.signal, group_signal.sigma, mask, min_positive=min_positive
        )
        if not np.isfinite(baseline) or abs(baseline) <= min_positive:
            baseline = 1.0
        baselines.append(baseline)
    return baselines


def fit_zf_lf_nuisance(
    state: MaxEntState,
    maxent_input: MaxEntInput,
    config: MaxEntConfig,
    *,
    predictions: dict[int, NDArray[np.float64]],
    cancel_check: Callable[[], None] | None = None,
    amplitude_floor: float,
    amplitude_cap: float,
    min_positive: float,
) -> None:
    """Update shared ``(a, b)`` for a ZF/LF pair by joint ``1/σ``-whitened least squares.

    Enforces ``a_F = a_B = a`` (clipped to ``[amplitude_floor, amplitude_cap]``)
    when ``config.fit_amplitudes`` is enabled and ``b_F = b_B = b`` when either
    ``config.fit_backgrounds`` or ``config.fit_constant_background`` is enabled.
    Disabled parameters remain untouched at their current per-group state values
    and are subtracted from each group's regression target. Group phases stay
    pinned at ``0°`` / ``180°`` and are never modified.

    Parameters
    ----------
    state : MaxEntState
        Mutable solver state whose ``amplitudes`` and/or ``backgrounds`` are
        updated in place.
    maxent_input : MaxEntInput
        Prepared two-group ZF/LF input.
    config : MaxEntConfig
        Solver configuration controlling which nuisance parameters are fitted.
    predictions : dict of int to numpy.ndarray
        Current forward model predictions ``opus(state.spectrum, ...)`` keyed by
        group ID.
    cancel_check : callable or None, optional
        Zero-argument cooperative cancellation hook raising on cancel.
    amplitude_floor, amplitude_cap : float
        Lower and upper bounds applied to the fitted shared amplitude.
    min_positive : float
        Positive floor preventing division by zero in ``1/σ`` and bare-projection
        recovery.

    Raises
    ------
    ValueError
        If ``maxent_input`` does not contain exactly two groups.
    """
    if cancel_check is not None:
        cancel_check()

    fit_amp = bool(config.fit_amplitudes)
    fit_bg = bool(config.fit_backgrounds or config.fit_constant_background)
    if not fit_amp and not fit_bg:
        return

    if len(maxent_input.groups) != 2:
        raise ValueError("ZF/LF mode requires exactly two groups (forward/backward).")

    design_blocks: list[NDArray[np.float64]] = []
    rhs_blocks: list[NDArray[np.float64]] = []
    total_points = 0

    for group in maxent_input.groups:
        if cancel_check is not None:
            cancel_check()
        mask = group.mask if group.mask is not None else np.ones(group.time_us.size, dtype=bool)
        count = int(np.count_nonzero(mask))
        if count == 0:
            continue
        total_points += count

        y = np.asarray(group.signal, dtype=float)[mask]
        p = np.asarray(predictions[group.group_id], dtype=float)[mask]
        inv_sigma = 1.0 / np.maximum(np.asarray(group.sigma, dtype=float)[mask], min_positive)

        amplitude = float(state.amplitudes.get(group.group_id, group.amplitude))
        background = float(state.backgrounds.get(group.group_id, group.background))
        safe_amplitude = amplitude if abs(amplitude) > min_positive else 1.0
        # Recover the bare signed projection (±M_0 f) before joint regression so
        # forward (0°) and backward (180°) share one positive fractional amplitude.
        base = (p - background) / safe_amplitude
        target = y
        columns: list[NDArray[np.float64]] = []
        if fit_amp:
            columns.append(base)
        else:
            target = target - amplitude * base
        if fit_bg:
            columns.append(np.ones_like(base))
        else:
            target = target - background
        design_blocks.append((np.vstack(columns) * inv_sigma).T)
        rhs_blocks.append(target * inv_sigma)

    if total_points < 2 or not design_blocks:
        return

    design = np.vstack(design_blocks)
    rhs = np.concatenate(rhs_blocks)
    try:
        coeffs, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return
    if not np.all(np.isfinite(coeffs)):
        return

    idx = 0
    if fit_amp:
        shared_amplitude = float(np.clip(coeffs[idx], amplitude_floor, amplitude_cap))
        for group in maxent_input.groups:
            state.amplitudes[group.group_id] = shared_amplitude
        idx += 1
    if fit_bg:
        shared_background = float(coeffs[idx])
        for group in maxent_input.groups:
            state.backgrounds[group.group_id] = shared_background
