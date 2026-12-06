"""Joint baseline normalisation and tied nuisance regression for ZF/LF MaxEnt.

In zero or longitudinal field with equal analysing powers (``β = 1``), forward
(0°) and backward (180°) detector groups measure the same polarisation ``P(t)``
with opposite sign and relative count efficiency ``α = N_{0,F} / N_{0,B}``:

``s_F(t) = α N_{0,B} (1 + A_0 P(t))``, ``s_B(t) = N_{0,B} (1 - A_0 P(t))``.

Estimating ``N_{0,B}`` jointly on matched non-excluded physical time bins from
the polarisation-cancelling combination ``0.5 * (s_F / α + s_B)`` with exact
muon-decay exposure weights ``exp(-(t - t_ref) / τ_μ)`` preserves static tails
(``P̄ ≠ 0``), avoids observed-count Neyman bias in sparse Poisson data, and maps
both groups onto identical fractional-residual units ``y_F = +A_0 P(t)`` and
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
from asymmetry.core.utils.constants import MUON_LIFETIME_US

if TYPE_CHECKING:
    from asymmetry.core.maxent.engine import MaxEntConfig, MaxEntInput, MaxEntState

# Tolerance (μs) for pairing physical time bins between forward and backward
# groups when their grids differ by a t0 shift or floating-point rounding.
_TIME_MATCH_ATOL_US = 1.0e-9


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
        ``backward_group``, and projection/scalar ``alpha``/``beta`` balances.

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
        If ``selected`` does not contain exactly two groups, or if the resolved
        analysing-power balance ``β`` differs from unity.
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
    alpha, beta = grouping_balances(grouping_dict, pair=(ordered[0], ordered[1]))
    if not np.isclose(beta, 1.0, rtol=0.0, atol=1.0e-9):
        raise ValueError(
            "ZF/LF MaxEnt mode requires equal forward/backward analysing powers "
            f"(beta = 1); got beta = {beta:g}. Use General (multi-group) mode when beta != 1."
        )
    return ordered, phase_map, float(alpha)


def _match_physical_time_bins(
    forward_time_us: NDArray[np.float64],
    forward_mask: NDArray[np.bool_],
    backward_time_us: NDArray[np.float64],
    backward_mask: NDArray[np.bool_],
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Pair valid forward and backward indices with matching physical times (1-to-1)."""
    if forward_time_us.shape == backward_time_us.shape and np.allclose(
        forward_time_us, backward_time_us, rtol=0.0, atol=1.0e-12
    ):
        both = np.flatnonzero(forward_mask & backward_mask)
        return both, both

    f_indices = np.flatnonzero(forward_mask)
    b_indices = np.flatnonzero(backward_mask)
    if f_indices.size == 0 or b_indices.size == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty

    f_order = np.argsort(forward_time_us[f_indices], kind="mergesort")
    b_order = np.argsort(backward_time_us[b_indices], kind="mergesort")
    f_sorted_idx = f_indices[f_order]
    b_sorted_idx = b_indices[b_order]
    t_f_sorted = forward_time_us[f_sorted_idx]
    t_b_sorted = backward_time_us[b_sorted_idx]

    # Monotone 1-to-1 pairing via searchsorted: each backward bin can match at
    # most one forward bin within _TIME_MATCH_ATOL_US.
    positions = np.searchsorted(t_b_sorted, t_f_sorted, side="left")
    matched_f: list[int] = []
    matched_b: list[int] = []
    next_free_b = 0
    n_b = t_b_sorted.size
    for i_f, pos in enumerate(positions):
        t_val = float(t_f_sorted[i_f])
        best_j = -1
        best_diff = _TIME_MATCH_ATOL_US
        for cand in (int(pos) - 1, max(int(pos), next_free_b)):
            if next_free_b <= cand < n_b:
                diff = abs(float(t_b_sorted[cand]) - t_val)
                if diff <= best_diff:
                    best_diff = diff
                    best_j = cand
        if best_j >= 0:
            matched_f.append(int(f_sorted_idx[i_f]))
            matched_b.append(int(b_sorted_idx[best_j]))
            next_free_b = best_j + 1
    return np.asarray(matched_f, dtype=np.intp), np.asarray(matched_b, dtype=np.intp)


def estimate_zf_lf_baselines(
    *,
    forward_time_us: NDArray[np.float64],
    forward_signal: NDArray[np.float64],
    forward_mask: NDArray[np.bool_],
    backward_time_us: NDArray[np.float64],
    backward_signal: NDArray[np.float64],
    backward_mask: NDArray[np.bool_],
    alpha: float,
    exclude_t_min_us: float | None,
    exclude_t_max_us: float | None,
    min_positive: float,
) -> tuple[float, float]:
    """Estimate joint α-coupled baselines ``(α N̂_{0,B}, N̂_{0,B})`` for ZF/LF mode.

    Pairs valid non-excluded forward and backward bins by physical time (μs) and
    computes the muon-decay exposure weighted mean of the pointwise
    polarisation-cancelling combination ``u_i = 0.5 * (s_F(t_i) / α + s_B(t_i))``
    with weights ``w_i = exp(-(t_i - t_ref) / τ_μ)``. This equals
    ``0.5 * sum(N_F/α + N_B) / sum(exp(-t_i/τ_μ))`` in count space, avoiding
    observed-count Neyman bias on sparse Poisson runs while remaining exact for
    any polarisation ``P(t)`` including non-zero static tails.

    Parameters
    ----------
    forward_time_us, backward_time_us : numpy.ndarray
        1D time axes in μs for the forward (0°) and backward (180°) groups.
    forward_signal, backward_signal : numpy.ndarray
        1D lifetime-corrected count signals.
    forward_mask, backward_mask : numpy.ndarray
        Boolean masks of valid in-window bins for each group.
    alpha : float
        Dimensionless forward/backward count efficiency ratio ``N_{0,F}/N_{0,B}``
        (must be finite and strictly positive).
    exclude_t_min_us, exclude_t_max_us : float or None
        Optional inclusive interior de-weight window bounds in μs. Bins inside
        this window are excluded from the baseline estimate.
    min_positive : float
        Positive guard floor matching the MaxEnt engine.

    Returns
    -------
    tuple of (float, float)
        Pair ``(baseline_forward, baseline_backward) = (α * N̂_{0,B}, N̂_{0,B})``.

    Raises
    ------
    ValueError
        If ``alpha`` is not finite and strictly positive, if no overlapping
        non-excluded valid time bins exist between forward and backward groups,
        if exposure weights are unusable, or if the resulting baseline is not
        strictly positive and finite.
    """
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"ZF/LF mode requires a finite positive alpha; got {alpha!r}.")

    f_valid = np.asarray(forward_mask, dtype=bool)
    b_valid = np.asarray(backward_mask, dtype=bool)
    if (
        exclude_t_min_us is not None
        and exclude_t_max_us is not None
        and exclude_t_max_us > exclude_t_min_us
    ):
        ex_lo = float(exclude_t_min_us)
        ex_hi = float(exclude_t_max_us)
        f_valid = f_valid & ~((forward_time_us >= ex_lo) & (forward_time_us <= ex_hi))
        b_valid = b_valid & ~((backward_time_us >= ex_lo) & (backward_time_us <= ex_hi))

    f_idx, b_idx = _match_physical_time_bins(forward_time_us, f_valid, backward_time_us, b_valid)
    if f_idx.size == 0:
        raise ValueError(
            "ZF/LF mode requires overlapping non-excluded valid time bins between "
            "forward and backward groups to identify the polarisation-cancelling baseline."
        )

    matched_time = forward_time_us[f_idx]
    # Pointwise u_i = 0.5 * (s_F/α + s_B) cancels ±A_0 P(t_i) identically at
    # every matched bin, preserving static 1/3 tails and LF repolarisation.
    # Model-based decay weights exp(-(t_i - t_ref) / τ_μ) weight by muon-decay
    # exposure without introducing observed-count Neyman downward bias.
    unpolarised = 0.5 * (forward_signal[f_idx] / alpha + backward_signal[b_idx])
    t_ref = float(np.min(matched_time))
    weights = np.exp(-(matched_time - t_ref) / float(MUON_LIFETIME_US))
    weight_total = float(np.sum(weights))
    if not (np.all(np.isfinite(weights)) and np.isfinite(weight_total) and weight_total > 0.0):
        raise ValueError(
            "ZF/LF mode could not form finite positive decay-exposure weights on "
            "the overlapping time bins."
        )

    n0_b = float(np.sum(weights * unpolarised) / weight_total)
    baseline_f = float(alpha * n0_b)
    if not (
        np.isfinite(n0_b)
        and n0_b > min_positive
        and np.isfinite(baseline_f)
        and baseline_f > min_positive
    ):
        raise ValueError(
            "ZF/LF mode requires a finite strictly positive unpolarised baseline "
            f"(got N0_B={n0_b!r}, alpha*N0_B={baseline_f!r})."
        )
    return baseline_f, n0_b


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
    When both amplitude and offset are fitted and the amplitude hits a bound,
    the shared offset is refitted at the clamped amplitude so ``∂χ²/∂b = 0``
    holds on the active boundary. Disabled parameters remain untouched at their
    current per-group state values and are subtracted from each group's target.
    Group phases stay pinned at ``0°`` / ``180°`` and are never modified.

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
        If ``maxent_input`` does not contain exactly two groups, or if the
        joint nuisance regression fails to produce finite parameters.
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
    if not (np.all(np.isfinite(design)) and np.all(np.isfinite(rhs))):
        raise ValueError("ZF/LF joint nuisance regression failed to produce finite parameters.")
    try:
        coeffs, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "ZF/LF joint nuisance regression failed to produce finite parameters."
        ) from exc
    if not np.all(np.isfinite(coeffs)):
        raise ValueError("ZF/LF joint nuisance regression failed to produce finite parameters.")

    idx = 0
    shared_amplitude: float | None = None
    clamped = False
    if fit_amp:
        raw_amp = float(coeffs[idx])
        shared_amplitude = float(np.clip(raw_amp, amplitude_floor, amplitude_cap))
        clamped = shared_amplitude != raw_amp
        idx += 1

    shared_background: float | None = None
    if fit_bg:
        if fit_amp and clamped and shared_amplitude is not None:
            inv_sigma_col = design[:, 1]
            denom = float(np.dot(inv_sigma_col, inv_sigma_col))
            if not np.isfinite(denom) or denom <= 0.0:
                raise ValueError(
                    "ZF/LF joint nuisance regression failed to produce finite parameters."
                )
            shared_background = float(
                np.dot(inv_sigma_col, rhs - shared_amplitude * design[:, 0]) / denom
            )
            if not np.isfinite(shared_background):
                raise ValueError(
                    "ZF/LF joint nuisance regression failed to produce finite parameters."
                )
        else:
            shared_background = float(coeffs[idx])

    if shared_amplitude is not None:
        for group in maxent_input.groups:
            state.amplitudes[group.group_id] = shared_amplitude
    if shared_background is not None:
        for group in maxent_input.groups:
            state.backgrounds[group.group_id] = shared_background
