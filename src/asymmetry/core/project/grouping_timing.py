"""Resolve a grouping request against the acquisition being reduced."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial

from asymmetry.core.data.dataset import Run
from asymmetry.core.instrument import derive_projection_pairs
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
from asymmetry.core.project.grouping_request import merge_grouping_request
from asymmetry.core.project.profiles import (
    _PER_RUN_FACT_KEYS,
    GoodWindowPolicy,
    T0Policy,
    named_profile_for_run,
    profile_grouping_request,
    resolve_run_good_window,
)
from asymmetry.core.transform.constituent_counts import (
    acquisition_grid,
    active_acquisitions,
    grouping_for_acquisition,
)
from asymmetry.core.transform.corrections import reference_observation_metadata
from asymmetry.core.transform.grouping import common_t0_for_groups, effective_group_indices
from asymmetry.core.transform.period_reduction import prepare_period_observations
from asymmetry.core.transform.t0 import (
    EFFECTIVE_DETECTOR_T0_KEY,
    RunT0Search,
    common_t0_time_us,
    resolve_selected_timing,
    selected_t0_reference,
)
from asymmetry.core.utils.constants import PeriodMode


def normalize_grouping_axis(axis: object) -> str | None:
    """Normalize canonical polarization aliases and retain explicit projection labels."""
    raw = "" if axis is None else str(axis).strip()
    token = raw.lower().replace(" ", "").replace("_", "")
    return {
        "all": "ALL",
        "pall": "ALL",
        "px": "P_x",
        "x": "P_x",
        "py": "P_y",
        "y": "P_y",
        "pz": "P_z",
        "z": "P_z",
    }.get(token, raw or None)


@dataclass(frozen=True)
class GroupingSelection:
    groups: dict
    group_names: dict | None
    projections: list[dict] | None
    axis_pairs: dict
    axis: str | None
    pair: tuple[int, int]
    indices: tuple[list[int], list[int]]
    exclusion_fields: dict

    @property
    def request_fields(self):
        return {
            "groups": self.groups,
            "forward_group": self.pair[0],
            "backward_group": self.pair[1],
            **self.exclusion_fields,
        }


def grouping_selection(
    run: Run, request: dict, *, authored_pair: bool = False
) -> GroupingSelection | None:
    """Select the same independent detector legs during preparation and reduction."""
    existing = run.grouping if isinstance(run.grouping, dict) else {}
    groups = {}
    raw_groups = request.get("groups")
    for key, values in raw_groups.items() if isinstance(raw_groups, dict) else ():
        try:
            groups[int(key)] = deepcopy(values)
        except (TypeError, ValueError):
            continue
    try:
        pair = (int(request.get("forward_group", 1)), int(request.get("backward_group", 2)))
    except (TypeError, ValueError):
        return None
    names = request.get("group_names")
    if not isinstance(names, dict):
        names = existing.get("group_names")
    projections = request.get("projections")
    axes = derive_projection_pairs(groups, names, projections)
    inherited_axis = None if authored_pair else existing.get("vector_axis")
    axis = normalize_grouping_axis(request.get("vector_axis", inherited_axis))
    if authored_pair:
        matching = [label for label, projected in axes.items() if projected == pair]
        if axis not in matching:
            axis = matching[0] if len(matching) == 1 else None
    elif axes:
        if axis not in axes:
            axis = "P_z" if "P_z" in axes else next(iter(axes))
        pair = axes[axis]
    excluded = request.get("excluded_detectors", existing.get("excluded_detectors", []))
    exclusion_fields = {}
    if not isinstance(excluded, (list, tuple)) or excluded or "excluded_detectors" in request:
        exclusion_fields["excluded_detectors"] = excluded
    selection = {"groups": groups, **exclusion_fields}
    n_hist = len(run.histograms) or None
    indices = tuple(effective_group_indices(selection, gid, n_histograms=n_hist) for gid in pair)
    return GroupingSelection(
        groups,
        names,
        [dict(p) for p in projections if isinstance(p, dict)]
        if isinstance(projections, list) and projections
        else None,
        axes,
        axis,
        pair,
        indices,
        exclusion_fields,
    )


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

    def profile_options(self, run, mode):
        index = selected_period_index(run.grouping, mode)
        if index is None and "period_histograms" in run.grouping:
            index = 0
        return {
            "timing_search": partial(self.for_period, period_index=index),
            "period_timing_search": self.for_period,
            "constituent_timing_search": self.for_original,
        }

    def for_original(self, histograms, metadata, *, acquisition_index, **_options):
        result = self.originals.get(acquisition_index)
        if result is None:
            raise ValueError("Selected original's time-zero search was not prepared.")
        return result.for_input(histograms, metadata)

    def prepare_original(self, index, original, facts, policy, selected, search):
        resolve_selected_timing(
            original.histograms,
            facts,
            reference_observation_metadata(original),
            mode=policy.mode,
            offset_bins=policy.offset_bins or 0,
            selected_indices=selected,
            search_provider=partial(self._record, self.originals, index, search),
        )

    def prepare(self, run, request, search, *, authored_pair=False):
        """Resolve every selected clock before edits can be published."""
        if "t0_policy" not in request or not run.histograms:
            return
        scope = grouping_selection(run, request, authored_pair=authored_pair)
        if scope is None or not all(scope.indices):
            return
        selected = sorted(set(sum(scope.indices, [])))
        grouping = merge_grouping_request(run.grouping, request)
        policy = T0Policy.from_dict(request["t0_policy"])
        if policy.mode == "manual" and policy.offset_bins is None:
            return
        mode = grouping.get("period_mode", PeriodMode.RED)
        combined = mode in {PeriodMode.GREEN_MINUS_RED, PeriodMode.GREEN_PLUS_RED}
        if "period_inputs" in grouping:
            for target in (PeriodMode.RED, PeriodMode.GREEN) if combined else (mode,):
                for number, original, _coefficient in active_acquisitions(
                    dict(grouping, period_mode=target)
                ):
                    self.prepare_original(
                        number - 1,
                        original,
                        grouping_for_acquisition(original, grouping),
                        policy,
                        selected,
                        search,
                    )
        else:
            period = selected_period_index(grouping, mode)
            indices = (0, 1) if combined and "period_histograms" in grouping else (period,)
            explicit_period = request.get("effective_t0_period", indices[0])
            for index in indices:
                if index == explicit_period and EFFECTIVE_DETECTOR_T0_KEY in request:
                    continue
                histograms, metadata = _acquired_timing(run, grouping, index)
                facts = (
                    select_period_grouping(grouping, index) if index is not None else dict(grouping)
                )
                resolve_selected_timing(
                    histograms,
                    facts,
                    metadata,
                    mode=policy.mode,
                    offset_bins=policy.offset_bins or 0,
                    selected_indices=selected,
                    search_provider=partial(self._record, self.held, index, search),
                )

        grouping.update(scope.request_fields)
        t0, first, last = apply_grouping_timing(
            run, grouping, request, scope.indices, search_provider=self.for_period
        )
        if "period_histograms" in grouping or "period_inputs" in grouping:
            grouping.update(t0_bin=t0, first_good_bin=first, last_good_bin=last)
            _, observations, layouts = prepare_period_observations(
                run.histograms,
                grouping,
                mode,
                tuple(tuple(leg) for leg in scope.indices),
                metadata=reference_observation_metadata(run),
                timing_search=self.for_period,
                constituent_timing_search=self.for_original,
                copy_counts=False,
            )
            for label, observation in observations.items():
                if label not in layouts:
                    _ = observation.layout

    @staticmethod
    def _record(prepared, key, search, histograms, metadata, **_options):
        if key not in prepared:
            prepared[key] = _AcquiredDetection(
                acquisition_grid(histograms),
                metadata["source_assessment"],
                search(histograms, metadata),
            )
        return prepared[key].for_input(histograms, metadata)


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


class TimeZeroDetectionCancelledError(ValueError):
    """The user canceled preparation of acquired-channel timing."""


def profile_followers_to_reassign(result):
    """Run numbers and destinations that require a successful new reduction."""
    moved = set(result.get("newly_assigned", {})) | set(result.get("newly_reattached", ()))
    assignments = result.get("assignments", {})
    return {
        number: assignments.get(number) or result["profile"].name
        for number in moved.difference(result.get("released", ()))
    }


def prepare_profile_reassignment_timing(run, profile, search):
    """Prepare the target profile's clock using its authored pair on this run."""
    request = profile_grouping_request(profile, run, retain_acquired=False)
    searches = GroupingTimingSearches()
    searches.prepare(run, request, search, authored_pair=True)
    return searches


def prepare_dialog_grouping_timing(
    datasets, request, result, profiles, *, search, mapping, all_datasets
):
    """Prepare all the accepted dialog's timing consumers against their own raw acquisitions."""
    result = result or {}
    moved = profile_followers_to_reassign(result)
    overrides = result.get("override_edits", {})
    edited = result.get("profile")
    available = [*([edited] if edited else ()), *(result.get("created_profiles") or ()), *profiles]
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
        if number in moved:
            profile = named_profile_for_run(available, moved[number], run)
            if profile is not None:
                try:
                    timing[number] = prepare_profile_reassignment_timing(run, profile, search)
                except TimeZeroDetectionCancelledError:
                    raise
                except (ValueError, OSError) as exc:
                    timing[number] = exc
            continue
        if selected is None or number in selected:
            requests.append(request)
        if number in overrides:
            requests.append(overrides[number])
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
    base = next(siblings[number - 1].run for number, target in targets.items() if target == "red")
    scope = grouping_selection(base, request)
    if scope is None or not all(scope.indices):
        return None
    selected = sorted(set(sum(scope.indices, [])))
    for number, sibling in enumerate(siblings, 1):
        if targets.get(number) not in used:
            continue
        original = sibling.run
        if "period_inputs" in original.grouping:
            active = active_acquisitions(original.grouping)
            if len(active) != 1:
                continue
            original = active[0][1]
        searches.prepare_original(
            number - 1, original, dict(original.grouping), policy, selected, search
        )
    return searches


def timing_search_options(timing, run_number):
    """Supply the detached preparation associated with this apply target."""
    return (
        {"timing_searches": result}
        if (result := (timing or {}).get(run_number)) is not None
        else {}
    )


_EFFECTIVE_CLOCK_FACTS = (
    EFFECTIVE_DETECTOR_T0_KEY,
    "effective_t0_sources",
    "effective_t0_period",
    "t0_search_strategy",
    "t0_search_spread_bins",
)
_STAGED_TIMING_FACTS = (
    *_EFFECTIVE_CLOCK_FACTS,
    "detector_t0_bins",
    "detector_first_good_bins",
    "detector_last_good_bins",
    "t0_time_us",
)
RUN_TIMING_FACTS = (
    *_STAGED_TIMING_FACTS,
    "t0_source",
    "detector_t0_sources",
    "period_t0_sources",
    "period_detector_t0_sources",
)


def retained_override_clock(source: dict, request: dict) -> dict:
    """Reuse the recorded detector clock on the same pair, period and anchor."""
    if EFFECTIVE_DETECTOR_T0_KEY not in source or any(
        source.get(key, default) != request.get(key, default)
        for key, default in (
            ("t0_bin", None),
            ("groups", {}),
            ("forward_group", 1),
            ("backward_group", 2),
            ("excluded_detectors", []),
            ("period_mode", PeriodMode.RED),
        )
    ):
        return {}
    if "t0_policy" in source:
        previous = T0Policy.from_dict(source["t0_policy"])
        current = T0Policy.from_dict(request.get("t0_policy"))
        if previous.mode != current.mode:
            return {}
    return {key: source[key] for key in (*_EFFECTIVE_CLOCK_FACTS, "t0_policy") if key in source}


def profile_broadcast_request(payload):
    """Keep settings shared by followers and detach the preview run’s acquisition."""
    return {
        key: value
        for key, value in payload.items()
        if key not in _PER_RUN_FACT_KEYS and key not in RUN_TIMING_FACTS
    }


def grouping_bin_bounds(
    request: dict, existing: dict, max_bin: int, t0_default: int | None = None
) -> tuple[int, int, int]:
    """Read legacy scalar bins before a timing or window policy resolves them."""
    if t0_default is None:
        t0_default = int(existing.get("t0_bin", 0))
    try:
        t0_bin = int(request.get("t0_bin", existing.get("t0_bin", t0_default)))
    except (TypeError, ValueError):
        t0_bin = t0_default
    t0_bin = max(0, min(max_bin, t0_bin))

    raw_t_good_offset = request.get("t_good_offset")
    if raw_t_good_offset is None:
        try:
            raw_first_good = int(
                request.get(
                    "first_good_bin",
                    existing.get("first_good_bin", t0_bin),
                )
            )
            raw_t_good_offset = raw_first_good - t0_bin
        except (TypeError, ValueError):
            raw_t_good_offset = 0
    try:
        t_good_offset = int(raw_t_good_offset)
    except (TypeError, ValueError):
        t_good_offset = 0
    first_good = t0_bin + t_good_offset

    try:
        last_good = int(request.get("last_good_bin", max_bin))
    except (TypeError, ValueError):
        last_good = max_bin

    return t0_bin, first_good, last_good


def apply_grouping_timing(
    run: Run,
    grouping: dict,
    request: dict,
    pair: tuple[list[int], list[int]],
    *,
    search_provider: Callable[..., RunT0Search],
) -> tuple[int, int, int]:
    """Stage the selected clock and its good window on the requested acquisition grid."""
    t0_bin, first_good, last_good = grouping_bin_bounds(
        request, run.grouping, len(run.histograms[0].counts) - 1, int(run.histograms[0].t0_bin)
    )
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
    mapped_policy = "period_inputs" in timing and "t0_policy" in request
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
    if "good_window_policy" in request and not mapped_policy:
        first_good, last_good = resolve_run_good_window(
            GoodWindowPolicy.from_dict(request["good_window_policy"]),
            replace(run, histograms=histograms),
            timing,
        )
    timing.pop("t0_time_us", None)
    if not mapped_policy:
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
