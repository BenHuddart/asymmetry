"""Reconstruct detached acquisitions for a verified project application."""

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Literal

from asymmetry.core.data.acquisition import restore_constituent_expectations
from asymmetry.core.data.combine import (
    CombineError,
    coadd_compatibility_error,
    combine_dataset_runs,
    dataset_condition_value,
    runs_with_dataset_metadata,
)
from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.wizard_scope import restore_user_field_direction
from asymmetry.core.instruments.resolution import resolve_instrument
from asymmetry.core.io import load_background_run, resolve_background_reference
from asymmetry.core.io.acquisition import restore_source_binding
from asymmetry.core.io.period_entries import PeriodSelection
from asymmetry.core.io.periods import combine_mapped_periods
from asymmetry.core.project.calibration import PreparedGrouping
from asymmetry.core.project.grouping_application import apply_grouping_to_dataset
from asymmetry.core.project.grouping_request import restore_instrument_state
from asymmetry.core.project.profiles import (
    assigned_profile_for_run,
    heal_t0_policies,
    profile_fingerprint_for_run,
    profile_grouping_request,
    resolve_effective_grouping,
)
from asymmetry.core.project.sources import (
    ProjectSourceApplication,
    apply_combined_condition_overrides,
    restored_field_overrides,
    sample_load_request,
    saved_combination_conditions,
)
from asymmetry.core.transform.grouping import InvalidGroupingError
from asymmetry.core.transform.reference_scale import ReferenceExposure
from asymmetry.core.transform.reference_timing import prepare_reference_timing
from asymmetry.core.transform.t0 import find_t0_for_run
from asymmetry.core.utils.perf import perf_logging_enabled


@dataclass(frozen=True)
class RestoreNotice:
    text: str
    tag: str = ""
    level: int = logging.INFO


@dataclass(frozen=True)
class RestoredAcquisition:
    dataset: MuonDataset | None
    notices: tuple[RestoreNotice, ...] = ()
    failure: Literal["sample", "combination"] | None = None
    reason: str = ""


@dataclass(frozen=True)
class ProjectAcquisitions:
    samples: tuple[RestoredAcquisition, ...]
    combinations: tuple[RestoredAcquisition, ...]
    notices: tuple[RestoreNotice, ...]
    reference_cache: dict


def _read_samples(requests, load_file, checkpoint, progress):
    results = {}
    timings = []
    for index, request in enumerate(requests, start=1):
        checkpoint()
        progress(index, len(requests), "Reading project data…")
        _, path, replay = request
        started = perf_counter()
        try:
            results[request] = load_file(path, replay=replay, checkpoint=checkpoint)
        except Exception as exc:  # The acquisition decoder is the file boundary.
            checkpoint()
            results[request] = exc
        else:
            if perf_logging_enabled():
                elapsed_ms = (perf_counter() - started) * 1000.0
                timings.append(
                    RestoreNotice(f"PERF load_file: {elapsed_ms:.1f} ms (file={Path(path).name})")
                )
    return results, timings


def prepare_project_acquisitions(
    application: ProjectSourceApplication,
    load_file: Callable,
    *,
    checkpoint: Callable[[], None],
    progress: Callable[[int, int, str], None],
) -> ProjectAcquisitions:
    """Build only scientific data, in the saved sample and combination order."""
    prepared = application.prepared
    requests = {
        fact.source.run_number: sample_load_request(prepared, fact)
        for index, fact in enumerate(application.verification)
        if fact.source.owner.active
        and fact.source.role == "sample"
        and application.available(index)
    }
    loaded, timings = _read_samples(requests.values(), load_file, checkpoint, progress)
    loaded = application.checked_samples(loaded)
    run_facts = {}
    for output in loaded.values():
        for dataset in output if isinstance(output, list) else (output,):
            if isinstance(dataset, MuonDataset) and dataset.run is not None:
                run_facts.setdefault(int(dataset.run_number), dataset.run)
    healed = heal_t0_policies(prepared.profiles, run_facts)
    notices = (*timings, *(RestoreNotice(message, "grouping", level) for level, message in healed))
    datasets = {}
    ref_cache = {}
    reference_resolver = partial(
        project_reference,
        application,
        datasets=datasets.values(),
        cache=ref_cache,
        checkpoint=checkpoint,
    )
    sample_rows = prepared.state.get("datasets", [])
    combined_rows = prepared.state.get("combined_datasets", [])
    samples = []
    combinations = []
    total = len(sample_rows) + len(combined_rows)
    for index, entry in enumerate(sample_rows):
        checkpoint()
        progress(index + 1, total, "Preparing project reductions…")
        number = entry["run_number"]
        item = _restore_sample(
            application, entry, index, requests.get(number), loaded, reference_resolver, checkpoint
        )
        if item.dataset is not None:
            datasets[number] = item.dataset
        samples.append(item)

    loaded_numbers = set(datasets)
    for index, entry in enumerate(combined_rows):
        checkpoint()
        progress(len(samples) + index + 1, total, "Preparing project reductions…")
        item = _restore_combination(
            application, entry, index, datasets, loaded_numbers, reference_resolver, checkpoint
        )
        if item.dataset is not None:
            for source in entry["source_run_numbers"]:
                del datasets[source]
            datasets[item.dataset.run_number] = item.dataset
        combinations.append(item)
    checkpoint()
    return ProjectAcquisitions(tuple(samples), tuple(combinations), notices, ref_cache)


def project_reference(
    application, grouping, *, datasets: Iterable, cache, checkpoint, source_request=None
):
    """Resolve reference timing, verifying persisted source ownership during project replay."""
    payload = grouping.get("background_run")
    indices = (
        application.reference_inputs(payload if source_request is None else source_request)
        if application is not None and payload
        else ()
    )
    reference = resolve_background_reference(
        payload,
        sample_exposure=ReferenceExposure.from_grouping(grouping),
        datasets=datasets,
        cache=cache,
        reference_loader=partial(load_background_run, checkpoint=checkpoint),
    )
    if application is not None:
        application.check_reference_capture(indices, reference)
    return prepare_reference_timing(reference, grouping, cancel_check=checkpoint)


def _search_project_t0(histograms, metadata, *, checkpoint, pulsed=None, **_options):
    return find_t0_for_run(histograms, metadata, pulsed=pulsed, cancel_check=checkpoint)


def prepare_workspace_grouping(dataset, request, reference_resolver, *, cancel_check):
    """Apply a reduction to a detached copy of the visible acquisition."""
    search = partial(_search_project_t0, checkpoint=cancel_check)
    applied, outcomes = apply_grouping_to_dataset(
        dataset,
        request,
        reference_resolver=reference_resolver,
        timing_search=search,
        constituent_timing_search=search,
        cancel_check=cancel_check,
    )
    return dataset, applied, outcomes


def restore_grouping_request(dataset, entry, prepared, *, reference_resolver, checkpoint):
    """Restore the requested profile, coefficients and any incomplete-correction diagnostic."""
    run = dataset.run
    grouping = prepared.groupings.get(int(dataset.run_number))
    request = entry.get("grouping_overrides")
    profile_name = entry.get("profile")
    fingerprint = profile_fingerprint_for_run(run) if run is not None else None
    has_profile = fingerprint is not None and any(
        profile.fingerprint.matches(fingerprint) for profile in prepared.profiles
    )
    if grouping is not None and (has_profile or profile_name):
        dataset.metadata["grouping_overrides"] = (
            has_profile and not resolve_instrument(run).requires_choice
        )
    else:
        dataset.metadata.pop("grouping_overrides", None)

    search = partial(_search_project_t0, checkpoint=checkpoint)

    apply = partial(
        apply_grouping_to_dataset,
        reference_resolver=reference_resolver,
        timing_search=search,
        constituent_timing_search=search,
        cancel_check=checkpoint,
    )
    notice = ()
    try:
        if grouping is not None:
            request = grouping.payload
            apply(dataset, grouping)
        elif run is not None:
            profile = assigned_profile_for_run(prepared.profiles, run, profile_name)
            if profile is not None:
                profile_name = profile.name
                request = resolve_effective_grouping(
                    profile,
                    run,
                    reference_resolver=reference_resolver,
                    timing_search=search,
                    period_timing_search=search,
                    constituent_timing_search=search,
                )
                apply(dataset, PreparedGrouping(request), authored_pair=True)
            elif profile_name:
                retained = next(
                    (
                        item
                        for item in prepared.profiles
                        if item.name == profile_name and item.fingerprint.matches(fingerprint)
                    ),
                    None,
                )
                if retained is not None:
                    request = profile_grouping_request(retained, run)
                raise InvalidGroupingError(
                    "The recorded grouping profile is unavailable for the current instrument identity; "
                    "choose Instrument identity… to review it. The assignment is retained.",
                    request or run.grouping,
                )
    except (ValueError, OSError) as exc:
        if isinstance(exc, InvalidGroupingError) and request is None:
            request = exc.grouping
        if request is not None and run is not None:
            run.grouping = dict(run.grouping) | request
        dataset.metadata["correction_error"] = str(exc)
        notice = (
            RestoreNotice(
                f"Run {dataset.run_number}: Corrections incomplete: {exc}",
                "grouping",
                level=logging.WARNING,
            ),
        )
    if profile_name:
        dataset.metadata["grouping_profile"] = str(profile_name)
    return notice


def _restore_sample(application, entry, index, request, loaded, reference_resolver, checkpoint):
    number = entry["run_number"]
    source_file = entry.get("source_file", "")
    if not source_file:
        return RestoredAcquisition(
            None,
            (RestoreNotice(f"Run {number} has no source file; skipping.", level=logging.WARNING),),
        )
    if request is None:
        return RestoredAcquisition(
            None,
            (
                RestoreNotice(
                    f"Source file not found: {source_file}; skipping.", level=logging.WARNING
                ),
            ),
        )
    result = loaded[request]
    if isinstance(result, Exception):
        return RestoredAcquisition(
            None,
            (RestoreNotice(f"Could not load {source_file}: {result}", level=logging.ERROR),),
            "sample",
        )
    if result is None:
        return RestoredAcquisition(None)
    candidates = (
        [candidate for candidate in result if candidate is not None]
        if isinstance(result, list)
        else [result]
    )
    dataset = None
    notices = ()
    if "period" in entry:
        try:
            dataset = PeriodSelection.from_dict(entry["period"]).restore(
                candidates, number, source_file=request[1], cancel_check=checkpoint
            )
        except ValueError as exc:
            notices = (
                RestoreNotice(f"Run {number} period not restored: {exc}", level=logging.WARNING),
            )
    else:
        dataset = next((item for item in candidates if item.run_number == number), None)
        overrides = entry.get("grouping_overrides") or {}
        mapping = overrides.get("period_mapping")
        if dataset is None and mapping and len(candidates) >= 2:
            try:
                dataset = combine_mapped_periods(
                    candidates,
                    mapping,
                    source_run_number=number,
                    source_file=request[1],
                    cancel_check=checkpoint,
                )
            except (TypeError, ValueError) as exc:
                notices = (
                    RestoreNotice(
                        f"Run {number} period mapping could not be rebuilt: {exc}",
                        level=logging.WARNING,
                    ),
                )
    if dataset is None:
        return RestoredAcquisition(
            None,
            (
                *notices,
                RestoreNotice(
                    f"Run {number} not found in loaded file {source_file}; skipping.",
                    level=logging.WARNING,
                ),
            ),
        )
    if dataset.run is None:
        return RestoredAcquisition(
            None,
            (
                RestoreNotice(
                    f"Could not load {source_file}: Run {number} has no acquisition.",
                    level=logging.ERROR,
                ),
            ),
            "sample",
        )
    try:
        source_index = application.input_for(("datasets", index))
        application.check_capture(source_index, dataset.run.source_binding.observed)
        dataset.run = restore_source_binding(dataset, entry.get("source_binding")).run
        overrides = dict(entry.get("metadata_overrides", {}))
        direction = overrides.pop("field_direction", None)
        overrides.pop("field_direction_source", None)
        overrides = restored_field_overrides(dataset.metadata, overrides)
        dataset.metadata.update(overrides)
        dataset.run.metadata.update(overrides)
        if direction is not None:
            restore_user_field_direction(dataset, direction)
        notices += restore_grouping_request(
            dataset,
            entry,
            application.prepared,
            reference_resolver=reference_resolver,
            checkpoint=checkpoint,
        )
    except (ValueError, OSError) as exc:
        return RestoredAcquisition(
            None,
            (RestoreNotice(f"Could not load {source_file}: {exc}", level=logging.ERROR),),
            "sample",
        )
    return RestoredAcquisition(dataset, notices)


def combination_operation(entry: dict) -> str:
    """Translate a saved legacy combination to its signed or co-add operation."""
    operation = entry.get("operation")
    return operation if operation in ("subtract_reference", "subtract_signed") else "coadd"


def _restore_combination(
    application, entry, index, datasets, loaded_numbers, reference_resolver, checkpoint
):
    numbers = entry["source_run_numbers"]
    missing = [number for number in numbers if number not in loaded_numbers]
    if missing:
        return RestoredAcquisition(
            None,
            (
                RestoreNotice(
                    f"Could not recreate combined dataset {numbers}; missing runs: {missing}",
                    level=logging.WARNING,
                ),
            ),
            "combination",
            "Source acquisitions unavailable",
        )
    operation = combination_operation(entry)
    try:
        application.check_constituents(index, datasets.values())
        sources = [datasets[number] for number in numbers if number in datasets]
        if (
            len(sources) != len(numbers)
            or len(sources) < 2
            or (operation == "subtract_reference" and len(sources) != 2)
        ):
            return RestoredAcquisition(
                None,
                (
                    RestoreNotice(
                        f"Could not recreate combined dataset {numbers}; missing source histograms.",
                        level=logging.WARNING,
                    ),
                ),
            )
        runs = runs_with_dataset_metadata(sources)
        if operation == "coadd" and (
            problem := coadd_compatibility_error([source.run for source in sources])
        ):
            raise CombineError(problem)
        for source, run in zip(sources, runs, strict=True):
            for key in ("temperature", "field"):
                run.metadata[key] = dataset_condition_value(source, key)
        recorded, overrides = saved_combination_conditions(entry.get("metadata_overrides"))
        if recorded and runs:
            runs[0].metadata.update(recorded)
        number = entry["combined_run_number"]
        # The combined reduction inherits the first acquisition's reference request.
        owner_request = sources[0].run.grouping.get("background_run")
        dataset = combine_dataset_runs(
            runs,
            numbers,
            run_number=number,
            operation=operation,
            reference_resolver=partial(reference_resolver, source_request=owner_request),
            cancel_check=checkpoint,
        )
        restore_constituent_expectations(dataset, entry.get("constituent_sources"))
        apply_combined_condition_overrides(dataset, overrides)
    except (CombineError, ValueError) as exc:
        return RestoredAcquisition(
            None,
            (
                RestoreNotice(
                    f"Could not recreate combined dataset {numbers}: {exc}", level=logging.WARNING
                ),
            ),
            "combination",
            str(exc),
        )
    notices = ()
    if any(
        key in entry
        for key in ("instrument_choice", "source_assessment", "grouping_overrides", "profile")
    ):
        prepared = application.prepared
        dataset.run = restore_instrument_state(
            dataset.run,
            prepared.instrument_choices.get(number),
            prepared.source_assessments.get(number),
        )
        notices = restore_grouping_request(
            dataset, entry, prepared, reference_resolver=reference_resolver, checkpoint=checkpoint
        )
    return RestoredAcquisition(dataset, notices)
