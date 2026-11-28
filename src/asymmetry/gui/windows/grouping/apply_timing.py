"""Resolve a grouping request against the acquisition being reduced."""

from collections.abc import Callable
from dataclasses import replace

from asymmetry.core.data.dataset import Run
from asymmetry.core.io.periods import (
    acquired_period_histograms,
    held_period_histograms,
    histogram_grouping_facts,
    period_acquisition_owner,
    select_period_grouping,
    selected_period_index,
)
from asymmetry.core.project.profiles import GoodWindowPolicy, T0Policy, resolve_run_good_window
from asymmetry.core.transform.corrections import reference_observation_metadata
from asymmetry.core.transform.grouping import common_t0_for_groups
from asymmetry.core.transform.t0 import (
    EFFECTIVE_DETECTOR_T0_KEY,
    RunT0Search,
    common_t0_time_us,
    resolve_selected_timing,
    selected_t0_reference,
)

_STAGED_TIMING_FACTS = (
    EFFECTIVE_DETECTOR_T0_KEY,
    "detector_t0_bins",
    "detector_first_good_bins",
    "detector_last_good_bins",
    "effective_t0_sources",
    "effective_t0_period",
    "t0_search_strategy",
    "t0_search_spread_bins",
    "t0_time_us",
)
RUN_TIMING_FACTS = (
    *_STAGED_TIMING_FACTS,
    "t0_source",
    "detector_t0_sources",
    "period_t0_sources",
    "period_detector_t0_sources",
)


def apply_grouping_timing(
    run: Run,
    grouping: dict,
    request: dict,
    pair: tuple[list[int], list[int]],
    bounds: tuple[int, int, int],
    *,
    search_provider: Callable[..., RunT0Search],
) -> tuple[int, int, int]:
    """Stage the selected clock and its good window on the requested acquisition grid."""
    t0_bin, first_good, last_good = bounds
    period = selected_period_index(grouping)
    histograms = run.histograms
    metadata = reference_observation_metadata(run)
    if period is not None:
        histograms = held_period_histograms(histograms, grouping, period)
        period_run = period_acquisition_owner(run, period)
        metadata = dict(
            reference_observation_metadata(period_run),
            raw_period_histograms_available=acquired_period_histograms(grouping, period)
            is not None,
        )
    elif "period_reduced" in grouping and "period_histograms" not in grouping:
        metadata["raw_period_histograms_available"] = False
    timing = dict(grouping)
    if period is not None:
        timing = histogram_grouping_facts(histograms, select_period_grouping(grouping, period))
    elif isinstance(timing.get("detector_t0_bins"), list) and len(
        timing["detector_t0_bins"]
    ) == len(histograms):
        timing["detector_t0_bins"] = [int(hist.t0_bin) for hist in histograms]
    selected = sorted(set(pair[0] + pair[1]))
    policy = T0Policy.from_dict(request.get("t0_policy"))
    uses_stored_bin = "t0_policy" not in request or (
        policy.mode == "manual" and policy.offset_bins is None
    )
    if EFFECTIVE_DETECTOR_T0_KEY in request:
        # A recorded explicit table preserves saved overrides and run-specific resolutions.
        timing[EFFECTIVE_DETECTOR_T0_KEY] = request[EFFECTIVE_DETECTOR_T0_KEY]
    elif not uses_stored_bin and "period_inputs" not in timing:
        resolve_selected_timing(
            histograms,
            timing,
            metadata,
            mode=policy.mode,
            offset_bins=policy.offset_bins or 0,
            selected_indices=selected,
            search_provider=search_provider,
        )
        first_good += timing["t0_bin"] - t0_bin
        t0_bin = timing["t0_bin"]
        for key in ("first_good_bin", "last_good_bin"):
            if key not in run.grouping:
                timing.pop(key, None)
    else:
        timing.pop(EFFECTIVE_DETECTOR_T0_KEY, None)
        if uses_stored_bin:
            delta = t0_bin - common_t0_for_groups(histograms, *pair, detector_t0_bins=None)
            if delta:
                timing[EFFECTIVE_DETECTOR_T0_KEY] = [
                    max(0, int(hist.t0_bin) + delta) for hist in histograms
                ]
    if "good_window_policy" in request:
        first_good, last_good = resolve_run_good_window(
            GoodWindowPolicy.from_dict(request["good_window_policy"]),
            replace(run, histograms=histograms),
            timing,
        )
    timing.pop("t0_time_us", None)
    reference = selected_t0_reference(histograms, timing, selected_indices=selected)
    if histograms[reference].t0_time_us is not None:
        timing["t0_time_us"] = common_t0_time_us(
            histograms, timing, t0_bin, selected_indices=selected
        )
    for key in _STAGED_TIMING_FACTS:
        if key in timing:
            grouping[key] = timing[key]
        else:
            grouping.pop(key, None)
    return t0_bin, first_good, last_good
