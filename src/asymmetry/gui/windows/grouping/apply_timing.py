"""Resolve a grouping request against the acquisition being reduced."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial

from asymmetry.core.data.dataset import Run
from asymmetry.core.instruments.source import SourceAssessment
from asymmetry.core.io.periods import (
    acquired_period_histograms,
    held_period_histograms,
    histogram_grouping_facts,
    normalise_period_mapping,
    period_acquisition_owner,
    select_period_grouping,
    selected_period_index,
)
from asymmetry.core.project.profiles import (
    GoodWindowPolicy,
    T0Policy,
    named_profile_for_run,
    resolve_run_good_window,
)
from asymmetry.core.transform.constituent_counts import (
    acquisition_grid,
    active_acquisitions,
    grouping_for_acquisition,
)
from asymmetry.core.transform.corrections import reference_observation_metadata
from asymmetry.core.transform.grouping import common_t0_for_groups
from asymmetry.core.transform.t0 import (
    EFFECTIVE_DETECTOR_T0_KEY,
    RunT0Search,
    acquired_t0_sources,
    common_t0_time_us,
    resolve_selected_timing,
    selected_t0_reference,
)
from asymmetry.core.utils.constants import PeriodMode


@dataclass(frozen=True)
class _AcquiredDetection:
    grid: tuple
    source: SourceAssessment
    search: RunT0Search

    def for_input(self, histograms, metadata):
        if (
            self.grid != acquisition_grid(histograms)
            or self.source != metadata["source_assessment"]
        ):
            raise ValueError("Prepared time zero belongs to another acquisition.")
        return self.search


def _scan(histograms, metadata, search):
    return _AcquiredDetection(
        acquisition_grid(histograms), metadata["source_assessment"], search(histograms, metadata)
    )


@dataclass
class GroupingTimingSearches:
    """Detached raw searches owned by one target, with independent period/original slots."""

    held: dict[int | None, _AcquiredDetection] = field(default_factory=dict)
    originals: dict[int, _AcquiredDetection] = field(default_factory=dict)

    def for_period(self, histograms, metadata, *, period_index=None, **_options):
        result = self.held.get(period_index)
        if result is None:
            raise ValueError("Selected period's time-zero search was not prepared.")
        return result.for_input(histograms, metadata)

    def for_profile(self, run, mode):
        index = selected_period_index(run.grouping, mode)
        if index is None and "period_histograms" in run.grouping:
            index = 0
        return partial(self.for_period, period_index=index)

    def for_original(self, histograms, metadata, *, acquisition_index, **_options):
        result = self.originals.get(acquisition_index)
        if result is None:
            raise ValueError("Selected original's time-zero search was not prepared.")
        return result.for_input(histograms, metadata)

    def prepare_original(self, index, original, facts, policy, search):
        if index not in self.originals and _needs_timing_search(original.histograms, facts, policy):
            self.originals[index] = _scan(
                original.histograms, reference_observation_metadata(original), search
            )

    def prepare(self, run, request, search):
        """Scan each required raw acquisition before any grouping edit is published."""
        if "t0_policy" not in request or not run.histograms:
            return
        grouping = run.grouping | request
        policy = T0Policy.from_dict(request["t0_policy"])
        mode = grouping.get("period_mode", PeriodMode.RED)
        combined = mode in {PeriodMode.GREEN_MINUS_RED, PeriodMode.GREEN_PLUS_RED}
        if "period_inputs" in run.grouping:
            modes = (PeriodMode.RED, PeriodMode.GREEN) if combined else (mode,)
            for target in modes:
                for number, original, _coefficient in active_acquisitions(
                    dict(grouping, period_mode=target)
                ):
                    self.prepare_original(
                        number - 1,
                        original,
                        grouping_for_acquisition(original, grouping),
                        policy,
                        search,
                    )
            return
        period = selected_period_index(grouping, mode)
        indices = (0, 1) if combined and "period_histograms" in grouping else (period,)
        explicit_period = request.get("effective_t0_period", indices[0])
        for index in indices:
            if index in self.held or (
                index == explicit_period and EFFECTIVE_DETECTOR_T0_KEY in request
            ):
                continue
            histograms, metadata = _acquired_timing(run, grouping, index)
            facts = select_period_grouping(grouping, index) if index is not None else grouping
            if metadata.get(
                "raw_period_histograms_available"
            ) is not False and _needs_timing_search(histograms, facts, policy):
                self.held[index] = _scan(histograms, metadata, search)


def _needs_timing_search(histograms, facts, policy):
    return policy.mode == "auto_detect" or "missing" in acquired_t0_sources(facts, len(histograms))


def _acquired_timing(run, grouping, period):
    if period is not None:
        return held_period_histograms(run.histograms, grouping, period), dict(
            reference_observation_metadata(period_acquisition_owner(run, period)),
            raw_period_histograms_available=acquired_period_histograms(grouping, period)
            is not None,
        )
    metadata = reference_observation_metadata(run)
    if "period_reduced" in grouping and "period_histograms" not in grouping:
        metadata["raw_period_histograms_available"] = False
    return run.histograms, metadata


def prepare_dialog_grouping_timing(
    datasets, request, result, profiles, *, search, mapping, all_datasets
):
    """Prepare all the accepted dialog's timing consumers against their own raw acquisitions."""
    result = result or {}
    assigned = result.get("assignments", {})
    moved = set(result.get("newly_assigned", {})) | set(result.get("newly_reattached", []))
    overrides = result.get("override_edits", {})
    edited = result.get("profile")
    available = [*(result.get("created_profiles") or ()), *profiles]
    selected = request.get("run_numbers")
    if selected is not None:
        selected = set(map(int, selected))
    timing = {}
    for dataset in datasets:
        run = dataset.run
        if run is None or not run.histograms:
            continue
        number = int(dataset.run_number)
        if number == result.get("instrument_choice_run_number"):
            run = replace(run, instrument_choice=result["instrument_choice"])
        requests = []
        if selected is None or number in selected:
            requests.append(request)
        if number in overrides:
            requests.append(overrides[number])
        name = assigned.get(number)
        if (
            edited is not None
            and name
            and number in moved
            and number not in result.get("released", ())
            and name != edited.name
        ):
            profile = named_profile_for_run(available, name, run)
            if profile is not None:
                requests.append(
                    {
                        "t0_policy": profile.t0_policy.to_dict(),
                        "period_mode": profile.period_mode
                        or run.grouping.get("period_mode", PeriodMode.RED),
                    }
                )
        typed = [item for item in requests if "t0_policy" in item]
        if typed:
            searches = GroupingTimingSearches()
            for item in typed:
                searches.prepare(run, item, search)
            timing[number] = searches
    mapped = (
        prepare_mapped_grouping_timing(
            mapping_siblings(all_datasets, mapping), mapping.get("mapping", {}), request, search
        )
        if mapping
        else None
    )
    return timing, mapped


def mapping_siblings(datasets, request):
    """Return the complete acquired sibling sequence expected by a mapping request."""
    by_number = {int(ds.run_number): ds for ds in datasets if ds.run is not None}
    numbers = list(map(int, request.get("period_run_numbers", ())))
    return (
        [by_number[number] for number in numbers]
        if len(numbers) >= 3 and set(numbers) <= by_number.keys()
        else []
    )


def prepare_mapped_grouping_timing(siblings, mapping, request, search):
    """Prepare future mapped timing on original inputs, before forming aggregate counts."""
    if not siblings or "t0_policy" not in request:
        return None
    policy = T0Policy.from_dict(request["t0_policy"])
    targets = normalise_period_mapping(mapping, len(siblings))
    mode = request.get("period_mode", PeriodMode.RED)
    used = (
        {"red", "green"}
        if mode in {PeriodMode.GREEN_MINUS_RED, PeriodMode.GREEN_PLUS_RED}
        else {mode}
    )
    searches = GroupingTimingSearches()
    for number, sibling in enumerate(siblings, 1):
        if targets.get(number) not in used:
            continue
        original = sibling.run
        if "period_inputs" in original.grouping:
            active = active_acquisitions(original.grouping)
            if len(active) != 1:
                continue
            original = active[0][1]
        searches.prepare_original(number - 1, original, original.grouping, policy, search)
    return searches


def timing_search_options(timing, run_number):
    """Supply the detached preparation associated with this apply target."""
    return (
        {"timing_searches": result}
        if (result := (timing or {}).get(run_number)) is not None
        else {}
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
    if period is None and "period_histograms" in grouping:
        period = 0
    histograms, metadata = _acquired_timing(run, grouping, period)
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
        if period is not None:
            timing["effective_t0_period"] = request.get("effective_t0_period", period)
    elif not uses_stored_bin and "period_inputs" not in timing:
        resolve_selected_timing(
            histograms,
            timing,
            metadata,
            mode=policy.mode,
            offset_bins=policy.offset_bins or 0,
            selected_indices=selected,
            search_provider=partial(search_provider, period_index=period),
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
