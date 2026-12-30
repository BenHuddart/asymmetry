"""Apply authored grouping and corrections to an acquired dataset."""

from dataclasses import replace
from functools import partial

import numpy as np

from asymmetry.core.instrument import CANONICAL_VECTOR_AXES
from asymmetry.core.instruments.resolution import InstrumentConflictError, resolve_instrument
from asymmetry.core.instruments.source import resolve_facility
from asymmetry.core.io import background_reference_for_grouping
from asymmetry.core.io.period_entries import bound_period_mode
from asymmetry.core.project.calibration import (
    CALIBRATION_PAYLOAD_KEYS,
    PreparedGrouping,
    calibration_values,
)
from asymmetry.core.project.grouping_request import (
    apply_acquired_quick_grouping,
    merge_grouping_request,
)
from asymmetry.core.project.grouping_timing import (
    apply_grouping_timing,
    grouping_bin_bounds,
    grouping_selection,
)
from asymmetry.core.transform.background import available_background_modes, resolve_background_mode
from asymmetry.core.transform.corrections import (
    CorrectionOutcomes,
    background_grouping_metadata,
    reference_observation_metadata,
)
from asymmetry.core.transform.deadtime import file_deadtime_table, normalise_deadtime_mode
from asymmetry.core.transform.grouping import InvalidGroupingError, grouping_balances
from asymmetry.core.transform.preparation import histogram_observation
from asymmetry.core.transform.rebin import binning_spec, merge_curve_bins
from asymmetry.core.transform.reduce import reduce_period_asymmetry
from asymmetry.core.utils.constants import PeriodMode

#: Grouping keys synced verbatim between dialog payloads and run.grouping:
#: present in the payload → copied, absent → removed. One list feeds the
#: apply paths AND the project-persistence extractor, so a new reduction
#: setting cannot be persisted on one path and silently erased on another.
ALPHA_PROVENANCE_KEYS = (
    *CALIBRATION_PAYLOAD_KEYS,
    "alpha_method",
    "alpha_error",
    "alpha_reference_run",
    # Per-axis provenance for vector mode (mirrors the scalar keys per axis).
    "alpha_x_error",
    "alpha_x_reference_run",
    "alpha_y_error",
    "alpha_y_reference_run",
    "alpha_z_error",
    "alpha_z_reference_run",
)
REDUCTION_SETTING_KEYS = (
    "t0_policy",
    "effective_t0_sources",
    "effective_t0_period",
    "t0_search_strategy",
    "t0_search_spread_bins",
    "good_window_policy",
    "background_mode",
    "background_run",
    "excluded_detectors",
    "binning_mode",
    "bin0_us",
    "bin10_us",
    # The intrinsic-asymmetry balance rides the copy-or-remove sync: a payload
    # without the key (beta = 1) removes any stale value from the run.
    "beta",
)
DEADTIME_SETTING_KEYS = (
    "deadtime_errors_us",
    "deadtime_manual_us",
    "deadtime_estimated_us",
    "deadtime_reference_run",
)


def _sync_grouping_keys(grouping: dict, payload: dict, keys: tuple[str, ...]) -> None:
    """Copy each key from payload into grouping, removing it when absent."""
    for key in keys:
        if key in payload:
            grouping[key] = payload.get(key)
        else:
            grouping.pop(key, None)


def merge_authored_grouping(existing: dict, request: dict) -> dict:
    """Merge acquired facts with a complete authored reduction request."""
    grouping = merge_grouping_request(existing, request)
    _sync_grouping_keys(grouping, request, REDUCTION_SETTING_KEYS)
    return grouping


def _vector_alpha_key(axis: str | None) -> str | None:
    """Return grouping alpha key for a canonical vector axis."""
    return {
        "P_x": "alpha_x",
        "P_y": "alpha_y",
        "P_z": "alpha_z",
    }.get(str(axis) if axis is not None else "")


def resolve_vector_alpha_values(
    grouping_result: dict,
    existing_grouping: dict | None,
) -> dict[str, float]:
    """Resolve projection views for a partial grouping edit.

    Canonical axes use their dedicated keys; other projections use their
    declared alpha. Missing values use the authored base fallback, and
    untouched settings come from the existing run.
    """
    existing = existing_grouping if isinstance(existing_grouping, dict) else {}
    try:
        base_alpha = float(grouping_result.get("alpha", existing.get("alpha", 1.0)))
    except (TypeError, ValueError):
        base_alpha = 1.0

    resolved: dict[str, float] = {}

    # Seed every declared projection with its own alpha. Prefer the freshly
    # applied projections, falling back to the persisted ones.
    projections = grouping_result.get("projections")
    if not (isinstance(projections, list) and projections):
        projections = existing.get("projections")
    if isinstance(projections, list):
        for proj in projections:
            if not isinstance(proj, dict):
                continue
            label = proj.get("label")
            if not label:
                continue
            try:
                resolved[str(label)] = float(proj.get("alpha", base_alpha))
            except (TypeError, ValueError):
                resolved[str(label)] = base_alpha

    # Canonical EMU axes override from their dedicated keys, falling back to
    # the base alpha (not the seeded projection alpha) so EMU is unchanged.
    for axis in CANONICAL_VECTOR_AXES:
        key = _vector_alpha_key(axis)
        raw = grouping_result.get(key, existing.get(key, base_alpha))
        try:
            resolved[axis] = float(raw)
        except (TypeError, ValueError):
            resolved[axis] = base_alpha
    return resolved


def _store_projections(grouping: dict, projections: list[dict] | None) -> None:
    """Write the resolved projections onto *grouping*, clearing when empty.

    ``projections`` is already a freshly built list of fresh dicts, so it is
    stored directly (no further copy). Shared by the time-domain and
    count/global apply branches.
    """
    if projections:
        grouping["projections"] = projections
    else:
        grouping.pop("projections", None)


def _store_vector_axis(grouping: dict, axis: str | None) -> None:
    """Write the active projection onto *grouping*, clearing it when ``None``."""
    if axis:
        grouping["vector_axis"] = axis
    else:
        grouping.pop("vector_axis", None)


def _grouping_source_arrays(
    dataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return immutable source arrays for regrouping datasets without histograms."""
    cached = dataset._grouping_source_arrays_cache
    if isinstance(cached, tuple) and len(cached) == 3:
        return cached

    cached = (
        np.asarray(dataset.time, dtype=float).copy(),
        np.asarray(dataset.asymmetry, dtype=float).copy(),
        np.asarray(dataset.error, dtype=float).copy(),
    )
    dataset._grouping_source_arrays_cache = cached
    return cached


# Acquisition facts preserve the units in N·τ/(Δt·F) and reference scaling.
PER_RUN_NORMALISER_KEYS = (
    "good_frames",
    "reference_exposure",
    "period_reference_exposure",
    "period_good_frames",
    "period_dead_time_us",
    "period_histograms",
    "period_inputs",
    "period_reduced",
    "period_t0_sources",
    "period_detector_t0_sources",
    "detector_t0_sources",
)


def _preserve_per_run_normalisers(
    target: dict, existing_grouping: dict, grouping_result: dict
) -> None:
    """Keep acquisition facts ahead of template exposure and period calibration."""
    for key in PER_RUN_NORMALISER_KEYS:
        own = existing_grouping.get(key)
        if own is not None:
            target[key] = own
        elif grouping_result.get(key) is not None:
            target[key] = grouping_result.get(key)


def apply_grouping_to_dataset(
    dataset,
    grouping_result: dict | PreparedGrouping,
    *,
    reference_resolver,
    timing_search,
    constituent_timing_search,
    authored_pair=False,
    capture_observation=histogram_observation,
    cancel_check=None,
) -> tuple[bool, dict[str, CorrectionOutcomes]]:
    """Apply atomically, returning success and each period's correction outcomes."""
    run = dataset.run
    if run is None:
        return False, {}
    candidate = run
    if isinstance(grouping_result, PreparedGrouping):
        if grouping_result.instrument_choice is not None:
            candidate = replace(run, instrument_choice=grouping_result.instrument_choice)
        grouping_result = grouping_result.payload
    else:
        grouping_result = calibration_values(grouping_result)
    context = resolve_instrument(candidate)
    if context.requires_choice:
        raise InvalidGroupingError(str(InstrumentConflictError(context)), grouping_result)
    if apply_acquired_quick_grouping(dataset, candidate, grouping_result):
        return True, {str(PeriodMode.RED): CorrectionOutcomes()}
    existing_grouping = dict(run.grouping) if isinstance(run.grouping, dict) else {}

    selection = grouping_selection(candidate, grouping_result, authored_pair=authored_pair)
    if selection is None:
        return False, {}
    groups = selection.groups
    forward_gid, backward_gid = selection.pair
    forward_idx, backward_idx = selection.indices
    group_names_for_axis, projections_to_store = selection.group_names, selection.projections
    axis_pairs, vector_axis = selection.axis_pairs, selection.axis
    vector_alphas = resolve_vector_alpha_values(
        grouping_result, None if authored_pair else existing_grouping
    )

    if not run.histograms:
        source_time, source_asymmetry, source_error = _grouping_source_arrays(dataset)
        t0_bin, first_good, last_good = grouping_bin_bounds(
            grouping_result, existing_grouping, max(0, len(source_time) - 1)
        )
        t_good_offset = first_good - t0_bin

    try:
        bin_index_base = (
            1
            if int(
                grouping_result.get("bin_index_base", existing_grouping.get("bin_index_base", 0))
            )
            == 1
            else 0
        )
    except (TypeError, ValueError):
        bin_index_base = 0

    if axis_pairs and vector_axis in vector_alphas:
        alpha = float(vector_alphas[vector_axis])
    else:
        try:
            alpha = float(grouping_result.get("alpha", existing_grouping.get("alpha", 1.0)))
        except (TypeError, ValueError):
            alpha = 1.0
    bunch_factor = binning_spec(existing_grouping | grouping_result).factor
    period_mode = bound_period_mode(run) or str(
        grouping_result.get(
            "period_mode",
            existing_grouping.get("period_mode", PeriodMode.RED),
        )
    )
    use_deadtime = bool(grouping_result.get("deadtime_correction", False))
    deadtime_mode = (
        str(
            grouping_result.get(
                "deadtime_mode",
                existing_grouping.get("deadtime_mode", "off"),
            )
        )
        .strip()
        .lower()
        or "off"
    )
    deadtime_mode = normalise_deadtime_mode(deadtime_mode)
    background_mode = resolve_background_mode(
        grouping_result if "background_mode" in grouping_result else existing_grouping
    )
    use_background = bool(
        grouping_result.get("background_correction", False)
        and background_mode != "none"
        and background_mode in available_background_modes()
    )

    if not run.histograms:
        grouping = dict(existing_grouping)
        if groups:
            grouping["groups"] = groups
            grouping["forward_group"] = forward_gid
            grouping["backward_group"] = backward_gid
        grouping["alpha"] = float(alpha if alpha > 0 else 1.0)
        _sync_grouping_keys(grouping, grouping_result, ALPHA_PROVENANCE_KEYS)
        if axis_pairs:
            grouping["alpha_x"] = float(vector_alphas.get("P_x", grouping["alpha"]))
            grouping["alpha_y"] = float(vector_alphas.get("P_y", grouping["alpha"]))
            grouping["alpha_z"] = float(vector_alphas.get("P_z", grouping["alpha"]))
        grouping["t0_bin"] = t0_bin
        grouping["t_good_offset"] = t_good_offset
        grouping["first_good_bin"] = first_good
        grouping["last_good_bin"] = last_good
        grouping["bin_index_base"] = bin_index_base
        grouping["bunching_factor"] = bunch_factor
        grouping["deadtime_correction"] = bool(grouping_result.get("deadtime_correction", False))
        grouping["deadtime_mode"] = deadtime_mode
        if grouping_result.get("deadtime_method"):
            grouping["deadtime_method"] = str(grouping_result.get("deadtime_method"))
        else:
            grouping.pop("deadtime_method", None)
        _sync_grouping_keys(grouping, grouping_result, DEADTIME_SETTING_KEYS)
        grouping.pop("deadtime_source_path", None)
        grouping.pop("deadtime_loaded_us", None)
        if deadtime_mode != "from_file":
            if isinstance(grouping_result.get("dead_time_us"), list):
                grouping["dead_time_us"] = list(grouping_result.get("dead_time_us", []))
        grouping["background_correction"] = use_background
        _sync_grouping_keys(grouping, grouping_result, REDUCTION_SETTING_KEYS)
        if not use_background:
            grouping.pop("background_method", None)
            grouping.pop("background_values", None)
        grouping["period_mode"] = period_mode
        group_names = grouping_result.get("group_names")
        if isinstance(group_names, dict) and group_names:
            grouping["group_names"] = {int(k): str(v) for k, v in group_names.items()}
        included_groups = grouping_result.get("included_groups")
        if isinstance(included_groups, dict):
            grouping["included_groups"] = {int(k): bool(v) for k, v in included_groups.items()}
        _store_vector_axis(grouping, vector_axis if axis_pairs else None)
        _store_projections(grouping, projections_to_store)
        preset_name = grouping_result.get("grouping_preset")
        if preset_name:
            grouping["grouping_preset"] = str(preset_name)
        else:
            grouping.pop("grouping_preset", None)
        grouping.pop("grouping_provenance", None)
        grouping = merge_grouping_request(existing_grouping, grouping_result) | grouping
        _preserve_per_run_normalisers(grouping, existing_grouping, grouping_result)
        lo, hi = max(0, first_good), min(len(source_time) - 1, last_good)
        if lo <= hi:
            time_out = source_time[lo : hi + 1].copy()
            asym_out = source_asymmetry[lo : hi + 1].copy()
            err_out = source_error[lo : hi + 1].copy()
            if bunch_factor > 1:
                time_out, asym_out, err_out = merge_curve_bins(
                    time_out,
                    asym_out,
                    err_out,
                    bunch_factor,
                )
            dataset.time, dataset.asymmetry, dataset.error = time_out, asym_out, err_out

        run.grouping, run.instrument_choice = grouping, candidate.instrument_choice
        dataset.metadata.pop("correction_error", None)
        return True, {str(period_mode): CorrectionOutcomes()}

    if not groups:
        return False, {}
    if not forward_idx or not backward_idx:
        return False, {}

    grouping = merge_authored_grouping(existing_grouping, grouping_result)
    grouping.update(selection.request_fields, period_mode=period_mode)
    t0_bin, first_good, last_good = apply_grouping_timing(
        candidate,
        grouping,
        grouping_result,
        (forward_idx, backward_idx),
        search_provider=timing_search,
    )
    t_good_offset = first_good - t0_bin

    grouping["deadtime_file_us"] = list(file_deadtime_table(existing_grouping))

    grouping["deadtime_mode"] = deadtime_mode
    if grouping_result.get("deadtime_method"):
        grouping["deadtime_method"] = str(grouping_result.get("deadtime_method"))
    else:
        grouping.pop("deadtime_method", None)
    _sync_grouping_keys(grouping, grouping_result, DEADTIME_SETTING_KEYS)
    grouping.pop("deadtime_source_path", None)
    grouping.pop("deadtime_loaded_us", None)

    if deadtime_mode == "from_file":
        if isinstance(grouping.get("deadtime_file_us"), list):
            grouping["dead_time_us"] = list(grouping.get("deadtime_file_us", []))
    elif isinstance(grouping_result.get("dead_time_us"), list):
        grouping["dead_time_us"] = list(grouping_result.get("dead_time_us", []))
    _preserve_per_run_normalisers(grouping, existing_grouping, grouping_result)
    for key in (
        "background_ranges",
        "background_range",
        "background_forward_range",
        "background_backward_range",
        "background_fixed_values",
    ):
        if key in grouping_result:
            grouping[key] = grouping_result.get(key)

    timing_values = {
        "t0_bin": t0_bin,
        "t_good_offset": t_good_offset,
        "first_good_bin": first_good,
        "last_good_bin": last_good,
    }
    reduction_grouping = dict(grouping)
    _sync_grouping_keys(grouping, grouping_result, ("excluded_detectors",))
    reduction_grouping.update(
        {
            "group_names": group_names_for_axis or {},
            "alpha": float(alpha if alpha > 0 else 1.0),
            **timing_values,
            "bin_index_base": bin_index_base,
            "bunching_factor": bunch_factor,
            "deadtime_correction": use_deadtime,
            "deadtime_mode": deadtime_mode,
            "background_correction": use_background,
        }
    )
    if axis_pairs:
        reduction_grouping["alpha_x"] = float(vector_alphas.get("P_x", alpha))
        reduction_grouping["alpha_y"] = float(vector_alphas.get("P_y", alpha))
        reduction_grouping["alpha_z"] = float(vector_alphas.get("P_z", alpha))

    if not use_deadtime:
        grouping.pop("deadtime_method", None)

    _store_projections(reduction_grouping, projections_to_store)
    _store_vector_axis(reduction_grouping, vector_axis if axis_pairs else None)
    run_alpha, run_beta = grouping_balances(reduction_grouping)
    outcomes: dict[str, CorrectionOutcomes] = {}
    facility = resolve_facility(
        metadata=run.metadata,
        grouping=reduction_grouping,
        instrument_choice=candidate.instrument_choice,
    ) or resolve_facility(metadata=dataset.metadata)
    reference = (
        reference_resolver(reduction_grouping)
        if use_background and resolve_background_mode(reduction_grouping) == "reference_run"
        else None
    )
    reduced = reduce_period_asymmetry(
        run.histograms,
        reduction_grouping,
        period_mode,
        binning=binning_spec(reduction_grouping),
        forward_idx=forward_idx,
        backward_idx=backward_idx,
        alpha=run_alpha,
        beta=run_beta,
        use_deadtime=use_deadtime,
        deadtime_mode=deadtime_mode,
        use_background=use_background,
        facility=facility,
        metadata=reference_observation_metadata(candidate),
        reference_resolver=partial(background_reference_for_grouping, reference),
        timing_search=timing_search,
        constituent_timing_search=constituent_timing_search,
        cancel_check=cancel_check,
    )
    if "period_inputs" in grouping and "t0_policy" in grouping_result:
        timing_values = reduced.native_timing()
        reduction_grouping.update(timing_values)
    outcomes = reduced.corrections
    for key in ("background_method", "background_values", "background_details"):
        grouping.pop(key, None)
    grouping.update(background_grouping_metadata(outcomes))

    # Inherited scope enters the snapshot after staged fields on both apply and replay.
    if "excluded_detectors" in reduction_grouping and "excluded_detectors" not in grouping_result:
        reduction_grouping["excluded_detectors"] = reduction_grouping.pop("excluded_detectors")
    observation = capture_observation(
        replace(candidate, grouping=reduction_grouping),
        facility=facility,
        reference=reference,
        cancel_check=cancel_check,
    )
    grouping.update(
        {
            "groups": groups,
            "forward_group": forward_gid,
            "backward_group": backward_gid,
            "alpha": float(grouping_result.get("alpha", run_alpha) if axis_pairs else run_alpha),
            **timing_values,
            "bin_index_base": bin_index_base,
            "bunching_factor": bunch_factor,
            "deadtime_correction": use_deadtime,
            "deadtime_mode": deadtime_mode,
            "background_correction": use_background,
            "period_mode": period_mode,
        }
    )
    _sync_grouping_keys(grouping, grouping_result, ALPHA_PROVENANCE_KEYS)
    if axis_pairs:
        grouping["alpha_x"] = float(vector_alphas.get("P_x", run_alpha))
        grouping["alpha_y"] = float(vector_alphas.get("P_y", run_alpha))
        grouping["alpha_z"] = float(vector_alphas.get("P_z", run_alpha))
    group_names = grouping_result.get("group_names")
    if isinstance(group_names, dict) and group_names:
        grouping["group_names"] = {int(k): str(v) for k, v in group_names.items()}
    included_groups = grouping_result.get("included_groups")
    if isinstance(included_groups, dict):
        grouping["included_groups"] = {int(k): bool(v) for k, v in included_groups.items()}
    _store_vector_axis(grouping, vector_axis if axis_pairs else None)
    _store_projections(grouping, projections_to_store)
    preset_name = grouping_result.get("grouping_preset")
    if preset_name:
        grouping["grouping_preset"] = str(preset_name)
    else:
        grouping.pop("grouping_preset", None)
    metadata = reduced.metadata_with_alignment(dataset.metadata)
    metadata.pop("correction_error", None)
    time, asymmetry, error = map(np.copy, (reduced.time, reduced.asymmetry, reduced.error))
    run.grouping, run.instrument_choice = grouping, candidate.instrument_choice
    dataset.metadata = metadata
    dataset.effective_recipe = reduced.effective_recipe
    dataset.computation_revision = reduced.computation_revision
    dataset.histogram_observation = observation
    dataset.ratio_validity = reduced.ratio_validity
    dataset.time, dataset.asymmetry, dataset.error = time, asymmetry, error
    return True, outcomes
