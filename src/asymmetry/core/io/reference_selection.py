"""Source-bound selection of an acquired reference, before correction arithmetic."""

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from asymmetry.core.data.dataset import Run
from asymmetry.core.instruments.source import assess_source, source_for_run
from asymmetry.core.io.period_entries import bound_period_mode
from asymmetry.core.io.periods import (
    acquired_period_histograms,
    held_period_count,
    period_acquisition_owner,
    reference_mapping_requires_replay,
    select_period_grouping,
    selected_period_index,
    source_run_of,
)
from asymmetry.core.project.reference_restore import restore_reference_selection


def reference_source(source: str) -> str:
    """Normalise a declared path without reading acquisition data."""
    return str(Path(source).expanduser().resolve()) if source else ""


def reference_selection(run: Run) -> dict:
    """Declare the acquired period currently selected in a loaded run."""
    index = selected_period_index(run.grouping)
    return {
        "source_file": run.source_file,
        "run_number": source_run_of(run),
        "period_number": index + 1 if index is not None else run.metadata.get("period_number", 1),
    }


def reference_observations(run: Run, mode: str | None = None) -> frozenset[tuple[str, int, int]]:
    """Acquired selections represented by a live single-period or G±R view."""
    from asymmetry.core.utils.constants import PeriodMode

    if run.metadata.get("raw_period_histograms_available") is False:
        return frozenset()
    selection = reference_selection(run)
    active = mode or run.grouping.get("period_mode")
    if run.grouping.get("period_histograms") and active in {
        PeriodMode.GREEN_MINUS_RED,
        PeriodMode.GREEN_PLUS_RED,
    }:
        periods = (1, 2)
    else:
        index = selected_period_index(run.grouping, active)
        periods = (index + 1 if index is not None else selection["period_number"],)
    return frozenset(
        (reference_source(run.source_file) or f"memory:{id(run)}", selection["run_number"], period)
        for period in periods
    )


def select_reference_run(run: Run, payload: dict, *, advisory: bool = False) -> Run | None:
    """Match the declared source, acquisition, and period before consuming counts."""
    if advisory:
        for key in ("run_number", "legacy_run_number"):
            if payload.get(key) is not None:
                try:
                    int(payload[key])
                except (TypeError, ValueError, OverflowError):
                    return None
    source = str(payload.get("source_file") or "")
    if source and reference_source(source) != reference_source(run.source_file):
        return None
    selection = restore_reference_selection(payload, run)
    number = selection.get("run_number")
    if number is not None and int(number) != source_run_of(run):
        return None
    held = run.grouping.get("period_histograms")
    if "period_number" not in selection and held is not None and len(held) > 1:
        if advisory:
            return None
        raise ValueError("the reference acquired period is ambiguous; declare a period")
    if run.metadata.get("raw_period_histograms_available") is False:
        return None
    period = selection.get("period_number", run.metadata.get("period_number", 1))
    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        if advisory:
            return None
        raise ValueError("reference acquired period must be a positive integer")
    if held is not None:
        if period > len(held):
            return None
        histograms = acquired_period_histograms(run.grouping, period - 1)
        if histograms is None:
            if advisory:
                return None
            raise ValueError(
                "the reference acquired period has no raw histograms; reload its source"
            )
        # Reference resolution reads acquired counts; it never reduces a preview
        # or copies detector arrays on the GUI thread.
        grouping = select_period_grouping(run.grouping, period - 1)
        owner = period_acquisition_owner(run, period - 1)
        for key in ("period_histograms", "period_reduced", "period_mode", "period_inputs"):
            grouping.pop(key, None)
        return replace(
            run,
            histograms=histograms,
            grouping=grouping,
            instrument_choice=owner.instrument_choice,
            source_assessment=owner.source_assessment,
            source_binding=owner.source_binding,
            metadata=dict(run.metadata, source_run_number=source_run_of(run), period_number=period),
        )
    if period != run.metadata.get("period_number", 1):
        return None
    return run


def resolve_loaded_reference(
    runs: Iterable[Run], payload: dict, *, advisory: bool = False
) -> Run | None:
    """Prefer a live selected view of the same acquisition; reject ambiguity."""
    if reference_mapping_requires_replay(payload.get("period_mapping")):
        if advisory:
            return None
        raise ValueError("a mapped reference is not one acquired period; select an acquired period")
    runs = list(runs)
    matches, seen, mapped = {}, set(), set()
    # Without a file to name the acquisition, a loaded parent stands for its period rows.
    in_memory = {
        source_run_of(run) for run in runs if not run.source_file and held_period_count(run) == 2
    }
    for run in runs:
        if id(run) in seen:
            continue
        if (
            not run.source_file
            and bound_period_mode(run) is not None
            and source_run_of(run) in in_memory
        ):
            continue
        seen.add(id(run))
        selected = select_reference_run(run, payload, advisory=advisory)
        if selected is None:
            continue
        selection = reference_selection(selected)
        key = (
            reference_source(selected.source_file) or id(run),
            selection["run_number"],
            selection["period_number"],
        )
        if reference_mapping_requires_replay(
            selected.grouping.get("period_mapping", selected.metadata.get("period_mapping"))
        ):
            mapped.add(key)
            continue
        direct, held = matches.setdefault(key, ([], []))
        (direct if selected is run else held).append(selected)
    candidates = [run for direct, held in matches.values() for run in (direct or held)]
    if len(candidates) > 1 or len(matches.keys() | mapped) > 1:
        if advisory:
            return None
        raise ValueError(
            "the reference acquisition/period is ambiguous; declare a unique source and period"
        )
    if not candidates and mapped:
        if advisory:
            return None
        raise ValueError("a mapped reference is not one acquired period; select an acquired period")
    return candidates[0] if candidates else None


def refresh_reference_timing_requests(
    datasets, *, groupings=(), changed_run_numbers=()
) -> list[int]:
    """Capture uniquely resolved live timing in runtime and authored grouping requests."""
    from copy import deepcopy

    from asymmetry.core.transform.reference_timing import reference_timing_request

    runs = [dataset.run for dataset in datasets if dataset.run is not None]
    requests = [
        (grouping["background_run"], deepcopy(grouping["background_run"].get("timing")))
        for grouping in [*(run.grouping for run in runs), *groupings]
        if grouping.get("background_correction", True)
        and grouping.get("background_mode") == "reference_run"
        and isinstance(grouping.get("background_run"), dict)
        and (
            grouping["background_run"].get("source_file")
            or any(
                grouping["background_run"].get(key) is not None
                for key in ("run_number", "legacy_run_number")
            )
        )
    ]
    dependants = set()
    changed_sources = [run for run in runs if run.run_number in changed_run_numbers]
    for payload, _ in requests:
        selected = resolve_loaded_reference(runs, payload, advisory=True)
        if selected is not None:
            edited = resolve_loaded_reference(changed_sources, payload, advisory=True) is not None
            fresh = edited or "timing" not in payload
            payload["timing"] = reference_timing_request(
                selected.grouping,
                source_for_run(selected) if fresh else assess_source(selected.metadata),
                previous=None if fresh else payload.get("timing") or {},
            )
            if edited:
                dependants.add(id(payload))
    changed = {id(payload) for payload, previous in requests if payload.get("timing") != previous}
    return [
        run.run_number
        for run in runs
        if id(run.grouping.get("background_run")) in changed | dependants
    ]
