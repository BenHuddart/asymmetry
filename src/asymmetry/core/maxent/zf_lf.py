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
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from asymmetry.core.data.time_window import time_window_mask
from asymmetry.core.fourier.grouped import build_group_signal_dataset
from asymmetry.core.instrument import AsymmetryProjection, derive_projection_pairs
from asymmetry.core.transform.grouping import grouping_balances
from asymmetry.core.transform.rebin import binning_spec
from asymmetry.core.utils.constants import MUON_LIFETIME_US

if TYPE_CHECKING:
    from asymmetry.core.data.dataset import Run
    from asymmetry.core.maxent.backend import ProjectionBackend
    from asymmetry.core.maxent.engine import (
        GroupCountSignal,
        MaxEntConfig,
        MaxEntInput,
        MaxEntState,
    )

# Tolerance (μs) for pairing physical time bins between forward and backward
# groups when their grids differ by a t0 shift or floating-point rounding.
_TIME_MATCH_ATOL_US = 1.0e-9

_SAME_RUN_RATIO_METHODS = frozenset({"ratio", "integral_ratio", "count_ratio"})
_CANONICAL_ALPHA_KEYS = {"P_x": "alpha_x", "P_y": "alpha_y", "P_z": "alpha_z"}


@dataclass(frozen=True)
class ZfLfContext:
    """Resolved ZF/LF pair calibration and optional bunched raw-grid fallback."""

    alpha: float
    alpha_provenance: str
    phase_map: dict[int, float]
    raw_bunched_fallback: Callable[[], tuple[GroupCountSignal, GroupCountSignal, int]] | None = None


def resolve_zf_lf_counts_pair(
    group_ids: Sequence[int],
    alpha: object,
) -> ZfLfContext:
    """Validate two count-array group IDs and explicit ``alpha`` for ZF/LF mode."""
    if len(group_ids) != 2:
        raise ValueError("ZF/LF mode requires exactly two selected groups (forward/backward).")
    if alpha is None:
        resolved_alpha = 1.0
    else:
        _validate_explicit_positive(alpha, "alpha")
        resolved_alpha = float(alpha)
    return ZfLfContext(
        alpha=resolved_alpha,
        alpha_provenance="explicit",
        phase_map={int(group_ids[0]): 0.0, int(group_ids[1]): 180.0},
    )


def _validate_explicit_positive(value: object, label: str) -> None:
    """Reject explicitly supplied non-None values that are non-finite or non-positive."""
    if value is None:
        return
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ZF/LF mode requires a finite positive {label}; got {value!r}.") from exc
    if not np.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"ZF/LF mode requires a finite positive {label}; got {value!r}.")


def _classify_alpha_provenance(
    *,
    policy_mode: object,
    method: object,
    reference_run: object,
    run_number: int | None,
) -> str:
    """Classify effective α provenance as ``same_run_estimate``, ``calibrated``, or ``fixed``."""
    mode_text = str(policy_mode or "").strip().lower()
    method_text = str(method or "").strip().lower()
    ref_int: int | None = None
    if reference_run is not None:
        try:
            ref_int = int(reference_run)
        except (TypeError, ValueError):
            ref_int = None

    if mode_text == "per_run_estimate" or method_text == "per_run_estimate":
        return "same_run_estimate"
    if method_text in _SAME_RUN_RATIO_METHODS and (
        ref_int is None or (run_number is not None and ref_int == int(run_number))
    ):
        return "same_run_estimate"
    if mode_text == "calibrated" or bool(method_text) or ref_int is not None:
        return "calibrated"
    return "fixed"


def _projection_entry_map(
    grouping: Mapping[str, object],
) -> dict[str, Mapping[str, object] | AsymmetryProjection]:
    """Return declared projection entries keyed by label."""
    entries: dict[str, Mapping[str, object] | AsymmetryProjection] = {}
    projections = grouping.get("projections")
    if not isinstance(projections, Sequence) or isinstance(projections, (str, bytes)):
        return entries
    for proj in projections:
        if isinstance(proj, AsymmetryProjection):
            if proj.label:
                entries[str(proj.label)] = proj
        elif isinstance(proj, Mapping):
            label = proj.get("label")
            if label:
                entries[str(label)] = proj
    return entries


def _resolve_alpha_provenance(
    grouping: Mapping[str, object],
    matched_labels: tuple[str, ...],
    run_number: int | None,
) -> str:
    """Determine the effective α provenance for the resolved ZF/LF pair."""
    policy = grouping.get("alpha_policy")
    scalar_policy_mode = policy.get("mode") if isinstance(policy, Mapping) else None
    scalar_method = grouping.get("alpha_method")
    scalar_ref = grouping.get("alpha_reference_run")

    if matched_labels:
        entries = _projection_entry_map(grouping)
        has_explicit_proj_alpha = False
        for label in matched_labels:
            entry = entries.get(label)
            if isinstance(entry, Mapping):
                proj_policy = entry.get("alpha_policy")
                proj_policy_mode = (
                    proj_policy.get("mode") if isinstance(proj_policy, Mapping) else None
                )
                proj_method = entry.get("alpha_method")
                proj_ref = entry.get("alpha_reference_run")
                if proj_policy_mode is not None or proj_method is not None or proj_ref is not None:
                    return _classify_alpha_provenance(
                        policy_mode=proj_policy_mode,
                        method=proj_method,
                        reference_run=proj_ref,
                        run_number=run_number,
                    )
                if entry.get("alpha") is not None:
                    has_explicit_proj_alpha = True
            elif isinstance(entry, AsymmetryProjection) and entry.alpha is not None:
                has_explicit_proj_alpha = True
            legacy_key = _CANONICAL_ALPHA_KEYS.get(label)
            if legacy_key and grouping.get(legacy_key) is not None:
                has_explicit_proj_alpha = True
        if has_explicit_proj_alpha:
            return "fixed"

    return _classify_alpha_provenance(
        policy_mode=scalar_policy_mode,
        method=scalar_method,
        reference_run=scalar_ref,
        run_number=run_number,
    )


def resolve_zf_lf_pair(
    selected: Sequence[int],
    grouping: Mapping[str, object] | None,
    *,
    run_number: int | None = None,
) -> tuple[list[int], dict[int, float], float, str]:
    """Order a two-group ZF/LF selection as ``[forward, backward]`` and resolve ``α``.

    Resolves declared projection orientation first (honouring ``vector_axis``
    when multiple projections share the pair, and rejecting conflicting
    orientations), falling back to top-level ``forward_group``/``backward_group``
    only when no projection matches. Explicitly supplied invalid ``α`` or ``β``
    values and non-unit ``β`` raise ``ValueError``.

    Parameters
    ----------
    selected : sequence of int
        Selected group IDs (must contain exactly two groups).
    grouping : Mapping or None
        Run grouping dictionary carrying optional ``projections``,
        ``forward_group``, ``backward_group``, and ``alpha``/``beta`` balances.
    run_number : int or None, optional
        Run number used to detect same-run count-ratio α provenance.

    Returns
    -------
    tuple of (list of int, dict of int to float, float, str)
        ``(ordered_ids, phase_map, alpha, alpha_provenance)``.

    Raises
    ------
    ValueError
        If ``selected`` does not contain exactly two groups, if matching
        projections disagree on orientation, if an explicit ``α``/``β`` is
        non-finite or non-positive, or if ``β ≠ 1``.
    """
    ordered = [int(gid) for gid in selected]
    if len(ordered) != 2:
        raise ValueError("ZF/LF mode requires exactly two selected groups (forward/backward).")
    grouping_dict = dict(grouping) if isinstance(grouping, Mapping) else {}

    pairs = derive_projection_pairs(
        grouping_dict.get("groups"),
        grouping_dict.get("group_names"),
        grouping_dict.get("projections"),
    )
    selected_set = {ordered[0], ordered[1]}
    matching = [(label, pair) for label, pair in pairs.items() if set(pair) == selected_set]
    matched_labels: tuple[str, ...] = ()
    if matching:
        axis = grouping_dict.get("vector_axis")
        axis_matches = [(label, pair) for label, pair in matching if label == axis]
        if axis_matches:
            matching = axis_matches
        orientations = {pair for _, pair in matching}
        if len(orientations) > 1:
            labels_text = ", ".join(label for label, _ in matching)
            raise ValueError(
                f"Selected ZF/LF pair {ordered} matches projections with conflicting "
                f"orientations ({labels_text})."
            )
        ordered = list(orientations.pop())
        matched_labels = tuple(label for label, _ in matching)
    else:
        forward_group = grouping_dict.get("forward_group")
        backward_group = grouping_dict.get("backward_group")
        if backward_group in ordered and forward_group not in ordered:
            ordered = [gid for gid in ordered if gid != backward_group] + [int(backward_group)]
        elif forward_group in ordered:
            ordered = [int(forward_group)] + [gid for gid in ordered if gid != forward_group]

    # Reject explicit invalid balances before grouping_balances sanitises them.
    if matched_labels:
        entries = _projection_entry_map(grouping_dict)
        any_explicit_alpha = False
        for label in matched_labels:
            entry = entries.get(label)
            raw_proj_alpha = (
                entry.alpha
                if isinstance(entry, AsymmetryProjection)
                else entry.get("alpha")
                if isinstance(entry, Mapping)
                else None
            )
            if raw_proj_alpha is not None:
                _validate_explicit_positive(raw_proj_alpha, f"projection '{label}' alpha")
                any_explicit_alpha = True
            legacy_key = _CANONICAL_ALPHA_KEYS.get(label)
            if legacy_key and grouping_dict.get(legacy_key) is not None:
                _validate_explicit_positive(grouping_dict.get(legacy_key), legacy_key)
                any_explicit_alpha = True
        if not any_explicit_alpha:
            _validate_explicit_positive(grouping_dict.get("alpha"), "alpha")
    else:
        _validate_explicit_positive(grouping_dict.get("alpha"), "alpha")
        _validate_explicit_positive(grouping_dict.get("beta"), "beta")

    phase_map = {ordered[0]: 0.0, ordered[1]: 180.0}
    alpha, beta = grouping_balances(grouping_dict, pair=(ordered[0], ordered[1]))
    if not np.isclose(beta, 1.0, rtol=0.0, atol=1.0e-9):
        raise ValueError(
            "ZF/LF MaxEnt mode requires equal forward/backward analysing powers "
            f"(beta = 1); got beta = {beta:g}. Use General (multi-group) mode when beta != 1."
        )
    provenance = _resolve_alpha_provenance(grouping_dict, matched_labels, run_number)
    return ordered, phase_map, float(alpha), provenance


def _uniform_bin_width_us(time_us: NDArray[np.float64]) -> float | None:
    """Return the uniform positive bin width (μs) of ``time_us``, or ``None`` if size < 2."""
    finite_times = np.asarray(time_us, dtype=np.float64)
    finite_times = finite_times[np.isfinite(finite_times)]
    if finite_times.size < 2:
        return None
    diffs = np.diff(finite_times)
    dt = float(np.median(diffs))
    if not np.isfinite(dt) or dt <= 0.0 or not np.allclose(diffs, dt, rtol=1.0e-5, atol=1.0e-12):
        raise ValueError(
            "ZF/LF mode requires forward and backward groups to share matching time-bin widths."
        )
    return dt


def _require_matching_bin_widths(
    forward_time_us: NDArray[np.float64],
    backward_time_us: NDArray[np.float64],
) -> float | None:
    """Verify forward and backward grids share matching uniform bin widths (μs)."""
    dt_f = _uniform_bin_width_us(forward_time_us)
    dt_b = _uniform_bin_width_us(backward_time_us)
    if dt_f is not None and dt_b is not None and not np.isclose(dt_f, dt_b, rtol=1.0e-6, atol=0.0):
        raise ValueError(
            "ZF/LF mode requires forward and backward groups to share matching time-bin widths."
        )
    return dt_f if dt_f is not None else dt_b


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
    raw_bunched_fallback: Callable[[], tuple[GroupCountSignal, GroupCountSignal, int]]
    | None = None,
    t_min_us: float | None = None,
    t_max_us: float | None = None,
) -> tuple[float, float]:
    """Estimate joint α-coupled baselines ``(α N̂_{0,B}, N̂_{0,B})`` for ZF/LF mode.

    Requires matching forward/backward bin widths, pairs valid non-excluded bins
    by physical time (μs), and computes the muon-decay exposure weighted mean of
    ``u_i = 0.5 * (s_F(t_i) / α + s_B(t_i))`` with weights
    ``w_i = exp(-(t_i - t_ref) / τ_μ)``. When integer bunching of shifted raw
    detector grids staggers bunched bin centres, an optional
    ``raw_bunched_fallback`` computes the baseline on matched unbunched raw bins
    and scales by the exact muon-decay bunching exposure factor
    ``sinh(K Δt / (2 τ_μ)) / sinh(Δt / (2 τ_μ))``.

    Raises
    ------
    ValueError
        If ``alpha`` is invalid, bin widths differ, no overlapping non-excluded
        valid time bins exist, exposure weights are unusable, or the resulting
        baseline is not strictly positive and finite.
    """
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"ZF/LF mode requires a finite positive alpha; got {alpha!r}.")

    _require_matching_bin_widths(forward_time_us, backward_time_us)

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
        if raw_bunched_fallback is not None:
            raw_f, raw_b, bunch_factor = raw_bunched_fallback()
            if bunch_factor > 1:
                raw_f_mask = (
                    np.isfinite(raw_f.time_us)
                    & np.isfinite(raw_f.signal)
                    & np.isfinite(raw_f.sigma)
                    & (raw_f.sigma > 0.0)
                    & time_window_mask(raw_f.time_us, t_min_us, t_max_us)
                )
                raw_b_mask = (
                    np.isfinite(raw_b.time_us)
                    & np.isfinite(raw_b.signal)
                    & np.isfinite(raw_b.sigma)
                    & (raw_b.sigma > 0.0)
                    & time_window_mask(raw_b.time_us, t_min_us, t_max_us)
                )
                dt_raw = _require_matching_bin_widths(raw_f.time_us, raw_b.time_us)
                base_f_raw, base_b_raw = estimate_zf_lf_baselines(
                    forward_time_us=raw_f.time_us,
                    forward_signal=raw_f.signal,
                    forward_mask=raw_f_mask,
                    backward_time_us=raw_b.time_us,
                    backward_signal=raw_b.signal,
                    backward_mask=raw_b_mask,
                    alpha=alpha,
                    exclude_t_min_us=exclude_t_min_us,
                    exclude_t_max_us=exclude_t_max_us,
                    min_positive=min_positive,
                )
                if dt_raw is None or dt_raw <= 0.0:
                    raise ValueError(
                        "ZF/LF mode requires at least two raw bins to scale a bunched baseline."
                    )
                # Exact lifetime-corrected exposure sum for K summed bins centred at their mean:
                # sum_{j=0}^{K-1} exp(-(j - (K-1)/2) * dt / tau) = sinh(K dt / 2tau) / sinh(dt / 2tau).
                half_step = dt_raw / (2.0 * float(MUON_LIFETIME_US))
                exposure_scale = float(np.sinh(bunch_factor * half_step) / np.sinh(half_step))
                return float(base_f_raw * exposure_scale), float(base_b_raw * exposure_scale)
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


def make_zf_lf_raw_fallback(
    run: Run,
    selected: Sequence[int],
    names_by_group: Mapping[int, str],
    config: MaxEntConfig,
    reference_t0_bin: int | None,
) -> Callable[[], tuple[GroupCountSignal, GroupCountSignal, int]] | None:
    """Return a lazy unbunched raw-signal provider when ZF/LF bunching > 1."""
    total_bunch = binning_spec(run.grouping).factor
    if config.mode != "zf_lf" or total_bunch <= 1:
        return None
    from asymmetry.core.maxent.engine import GroupCountSignal

    use_deadtime = config.use_deadtime_correction and bool(
        run.grouping.get("deadtime_correction", False)
    )
    time_range = (config.t_min_us, config.t_max_us)

    def _raw_fallback() -> tuple[GroupCountSignal, GroupCountSignal, int]:
        unbunched = replace(run, grouping={**run.grouping, "bunching_factor": 1})
        raw_signals: list[GroupCountSignal] = []
        for group_id in selected:
            dataset = build_group_signal_dataset(
                unbunched,
                group_id,
                center_signal=False,
                apply_lifetime_correction=True,
                use_deadtime=use_deadtime,
                reference_t0_bin=reference_t0_bin,
                prepared=None,
                time_range=time_range,
            )
            raw_signals.append(
                GroupCountSignal(
                    group_id=int(group_id),
                    group_name=str(names_by_group.get(group_id, f"Group {group_id}")),
                    time_us=np.asarray(dataset.time, dtype=np.float64),
                    signal=np.asarray(dataset.asymmetry, dtype=np.float64),
                    sigma=np.asarray(dataset.error, dtype=np.float64),
                )
            )
        return raw_signals[0], raw_signals[1], total_bunch

    return _raw_fallback


def zf_lf_baselines_for_prepared(
    prepared_signals: Sequence[tuple[GroupCountSignal, NDArray[np.bool_]]],
    config: MaxEntConfig,
    *,
    zf_lf: ZfLfContext | None,
    min_positive: float,
) -> tuple[float, float]:
    """Resolve the ZF/LF baseline pair from two prepared ``(GroupCountSignal, mask)`` items."""
    if zf_lf is None:
        raise ValueError("ZF/LF mode requires a finite positive alpha; got None.")
    (f_sig, f_mask), (b_sig, b_mask) = prepared_signals
    return estimate_zf_lf_baselines(
        forward_time_us=f_sig.time_us,
        forward_signal=f_sig.signal,
        forward_mask=f_mask,
        backward_time_us=b_sig.time_us,
        backward_signal=b_sig.signal,
        backward_mask=b_mask,
        alpha=float(zf_lf.alpha),
        exclude_t_min_us=config.exclude_t_min_us,
        exclude_t_max_us=config.exclude_t_max_us,
        min_positive=min_positive,
        raw_bunched_fallback=zf_lf.raw_bunched_fallback,
        t_min_us=config.t_min_us,
        t_max_us=config.t_max_us,
    )


def fit_zf_lf_nuisance(
    state: MaxEntState,
    maxent_input: MaxEntInput,
    config: MaxEntConfig,
    *,
    predictions: dict[int, NDArray[np.float64]] | None = None,
    backend: ProjectionBackend | None = None,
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

    Raises
    ------
    ValueError
        If ``maxent_input`` does not contain exactly two groups, if any group
        has a zero/non-finite amplitude seed, or if the joint nuisance
        regression is rank-deficient or fails to produce finite parameters.
    """
    if cancel_check is not None:
        cancel_check()

    fit_amp = bool(config.fit_amplitudes)
    fit_bg = bool(config.fit_backgrounds or config.fit_constant_background)
    if not fit_amp and not fit_bg:
        return

    if len(maxent_input.groups) != 2:
        raise ValueError("ZF/LF mode requires exactly two groups (forward/backward).")

    if predictions is None:
        from asymmetry.core.maxent.engine import opus

        predictions = opus(
            state.spectrum,
            maxent_input,
            phases=state.phases,
            amplitudes=state.amplitudes,
            backgrounds=state.backgrounds,
            backend=backend,
        )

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
        if not np.isfinite(amplitude) or abs(amplitude) <= min_positive:
            raise ValueError(
                f"ZF/LF nuisance fit requires non-zero group amplitude for group {group.group_id}; "
                f"got {amplitude!r}."
            )
        # Recover the bare signed projection (±M_0 f) before joint regression so
        # forward (0°) and backward (180°) share one positive fractional amplitude.
        base = (p - background) / amplitude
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
        coeffs, _residuals, rank, _s = np.linalg.lstsq(design, rhs, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "ZF/LF joint nuisance regression failed to produce finite parameters."
        ) from exc
    if int(rank) < design.shape[1]:
        raise ValueError(
            "ZF/LF joint nuisance regression is rank-deficient; cannot identify tied parameters."
        )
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
