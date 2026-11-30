"""Prepare the grouped observations used by a fit or preview action."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import cast

import numpy as np

from asymmetry.core.data.combine import (
    CombineError,
    coadd_member_windows,
    combine_runs,
    reduce_combined_run,
    runs_with_dataset_metadata,
)
from asymmetry.core.data.dataset import MuonDataset, Run
from asymmetry.core.fitting.grouped_seeding import (
    seed_group_absolute_phases,
    seed_group_background_and_n0,
)
from asymmetry.core.fitting.grouped_time_domain import (
    GROUP_NUISANCE_PARAMS,
    GroupedTimeDomainGroup,
    build_grouped_time_domain_groups,
    grouped_datasets_from_groups,
)
from asymmetry.gui.tasks import TaskRunner, TaskWorker, check_task_cancelled
from asymmetry.gui.utils.grouped_display import GroupedSourceSnapshot, _grouped_recipe
from asymmetry.gui.utils.reduction_cache import ReductionCache
from asymmetry.gui.widgets.loading_overlay import LoadingOverlay

GroupSeeds = dict[int | None, dict[str, dict[str, float]]]
GroupedContext = tuple[list[GroupedTimeDomainGroup] | None, list[MuonDataset] | None, str]


@dataclass
class PreparedGroupedFit:
    members: dict[int, list[GroupedTimeDomainGroup]]
    context: GroupedContext
    seeds: GroupSeeds


def grouped_nuisance_seeds(members) -> GroupSeeds:
    """Seed each member from its own scoped observations and absolute phase."""
    seeds = {}
    for run, groups in members.items():
        phases = seed_group_absolute_phases(groups)
        values = {name: {} for name in GROUP_NUISANCE_PARAMS}
        for group in groups:
            gid = str(group.group_id)
            if group.counts.size:
                background, n0, amplitude = seed_group_background_and_n0(
                    group.counts, time=group.time
                )
                values["N0"][gid] = n0
                values["background"][gid] = background
                values["amplitude"][gid] = amplitude
            if gid in phases:
                values["relative_phase"][gid] = phases[gid]
        seeds[run] = values
    return seeds


def prepare_grouped_fit(
    members: list[MuonDataset],
    lifetime_corrected: bool,
    coadd_mode: str,
    coadd_window: int,
    *,
    cancel_check: Callable[[], None] = lambda: None,
    seed: bool = False,
) -> PreparedGroupedFit:
    members, coadd_note = coadd_grouped_members(members, coadd_mode, coadd_window, cancel_check)
    grouped_members = {}
    datasets = []
    seeds = {}
    skipped = []
    first_label = ""
    for dataset in members:
        cancel_check()
        bounds = grouped_fit_bounds(dataset)
        if bounds is None:
            continue
        run_label = dataset.run_label
        try:
            groups = build_grouped_time_domain_groups(
                dataset,
                t_min=bounds[0],
                t_max=bounds[1],
                lifetime_corrected=lifetime_corrected,
                cancel_check=cancel_check,
            )
        except ValueError as exc:
            skipped.append(f"{run_label}: {exc}")
            continue
        grouped_members[int(dataset.run_number)] = groups
        datasets.extend(
            grouped_datasets_from_groups(groups, lifetime_corrected=True, cancel_check=cancel_check)
        )
        if seed:
            seeds.update(grouped_nuisance_seeds({dataset.run_number: groups}))
        if not first_label:
            first_label = str(run_label)

    n_runs = len(grouped_members)
    if n_runs:
        label = first_label if n_runs == 1 else f"{n_runs} runs"
        message = f"{len(datasets)} grouped traces from {label} are ready for fitting."
        if skipped:
            message += f" (skipped {len(skipped)}: {'; '.join(skipped)})"
    else:
        message = (
            "; ".join(skipped) or "Grouped time-domain mode requires a non-empty active dataset."
        )
    if coadd_note:
        message = f"{coadd_note} {message}"
    context = (next(iter(grouped_members.values()), None), datasets or None, message)
    return PreparedGroupedFit(grouped_members, context, seeds)


def coadd_grouped_members(
    member_datasets: list[MuonDataset],
    mode: str,
    window: int,
    cancel_check: Callable[[], None] = lambda: None,
) -> tuple[list[MuonDataset], str]:
    """Co-add successive members per the Smooth/Bin control before fitting.

    Returns ``(transformed_members, note)``. With co-add off, fewer than two
    members, or no source histograms available, the members pass through
    unchanged. Each co-add window sums the raw histograms of its members via
    :func:`combine_runs` and reduces the combined run to a member dataset, so
    the chain-seeding and grouped-contract paths see ordinary runs.
    """
    if mode == "off" or len(member_datasets) < 2:
        return member_datasets, ""

    windows = coadd_member_windows(len(member_datasets), mode=mode, window=window)
    if not windows:
        return (
            member_datasets,
            f"Co-add window of {window} exceeds the "
            f"{len(member_datasets)} selected runs; co-add skipped.",
        )

    verb = "binned" if mode == "bin" else "smoothed"
    combined: list[MuonDataset] = []
    failures = 0
    for indices in windows:
        cancel_check()
        window_datasets = [member_datasets[i] for i in indices]
        # Ordered master labels include the displayed scalar overrides.
        runs = runs_with_dataset_metadata(window_datasets)
        if len(runs) != len(window_datasets):
            # A member without source histograms can't be co-added; keep the
            # window's members un-combined rather than silently dropping data.
            combined.extend(window_datasets)
            failures += 1
            continue
        try:
            combined_run = combine_runs(runs, sign=1, cancel_check=cancel_check)
            combined.append(reduce_combined_run(combined_run, cancel_check=cancel_check))
        except (CombineError, ValueError):
            combined.extend(window_datasets)
            failures += 1
    note = f"Co-add ({verb}, {window} runs/fit): {len(windows)} combined members."
    if failures:
        note += f" ({failures} window(s) left un-combined — no source histograms.)"
    return combined, note


def grouped_fit_bounds(dataset: MuonDataset) -> tuple[float, float] | None:
    finite = dataset.time[np.isfinite(dataset.time)]
    return (float(finite.min()), float(finite.max())) if finite.size else None


@dataclass(eq=False)
class _FitPreparationRequest:
    context_key: tuple
    anchor: Run | None
    recipe: tuple[bool, str, int]
    callback: Callable[[PreparedGroupedFit], None]
    worker: TaskWorker = field(init=False)


@dataclass
class _CapturedFitInputs:
    datasets: list[MuonDataset]
    key: tuple

    @classmethod
    def capture(cls, sources, worker: TaskWorker) -> _CapturedFitInputs:
        datasets = []
        key = []
        for source in sources:
            check_task_cancelled(worker)
            dataset, fingerprint = source.fingerprint(worker)
            dataset.time = dataset.time.copy()
            datasets.append(dataset)
            recipe = _grouped_recipe(dataset.run) if dataset.run is not None else None
            key.append((recipe, fingerprint, grouped_fit_bounds(dataset), repr(dataset.metadata)))
        return cls(datasets, tuple(key))

    def prepare(self, recipe: tuple[bool, str, int], worker: TaskWorker) -> PreparedGroupedFit:
        return prepare_grouped_fit(
            self.datasets, *recipe, cancel_check=partial(check_task_cancelled, worker), seed=True
        )


class GroupedFitPreparation:
    """Own the scoped observations required by one explicit fit form action."""

    def __init__(self, target, tasks: TaskRunner, cache: ReductionCache, context, publish_error):
        self._overlay = LoadingOverlay(target)
        self._tasks = tasks
        self._cache = cache
        self._context = context
        self._publish_error = publish_error
        self._request: _FitPreparationRequest | None = None

    def start(
        self,
        members: list[MuonDataset],
        lifetime_corrected: bool,
        coadd_mode: str,
        coadd_window: int,
        callback: Callable[[PreparedGroupedFit], None],
    ) -> None:
        self.cancel()
        request = _FitPreparationRequest(
            self._context(),
            next((ds.run for ds in members if ds.run is not None), None),
            (lifetime_corrected, coadd_mode, coadd_window),
            callback,
        )
        snapshots = [GroupedSourceSnapshot.borrowed(ds) for ds in members]
        self._start_stage(
            request,
            partial(_CapturedFitInputs.capture, snapshots),
            partial(self._captured, request),
        )
        self._request = request
        self._overlay.show_message("Preparing grouped fit observations…")

    def _start_stage(self, request, work, finished) -> None:
        request.worker = self._tasks.start(
            work,
            on_finished=finished,
            on_error=partial(self._error, request),
            on_cancelled=partial(self._cancelled, request),
        )

    def cancel(self) -> None:
        request = self._request
        if request is not None:
            self._cancelled(request)
            request.worker.cancel()

    def invalidate_stale(self) -> None:
        if self._request is not None and self._request.context_key != self._context():
            self.cancel()

    def _is_current(self, request: _FitPreparationRequest) -> bool:
        if self._request is request:
            self.invalidate_stale()
        return self._request is request

    def _captured(self, request: _FitPreparationRequest, captured: _CapturedFitInputs) -> None:
        if not self._is_current(request):
            return
        key = request.recipe, captured.key
        if request.anchor is not None:
            cached = cast(
                PreparedGroupedFit | None, self._cache.lookup(request.anchor, "grouped_fit", key)
            )
            if cached is not None:
                self._cancelled(request)
                request.callback(cached)
                return
        self._start_stage(
            request, partial(captured.prepare, request.recipe), partial(self._finish, request, key)
        )

    def _finish(
        self, request: _FitPreparationRequest, key: tuple, prepared: PreparedGroupedFit
    ) -> None:
        if not self._is_current(request):
            return
        if request.anchor is not None:
            count_bytes = sum(
                g.time.nbytes
                + g.counts.nbytes
                + g.error.nbytes
                + (g.detector_counts.nbytes if g.detector_counts is not None else 0)
                for groups in prepared.members.values()
                for g in groups
            )
            dataset_bytes = sum(
                ds.time.nbytes + ds.asymmetry.nbytes + ds.error.nbytes
                for ds in prepared.context[1] or ()
            )
            self._cache.store(
                request.anchor, "grouped_fit", key, prepared, count_bytes + dataset_bytes
            )
        self._cancelled(request)
        request.callback(prepared)

    def _error(self, request, message) -> None:
        if self._is_current(request):
            self._cancelled(request)
            self._publish_error(message)

    def _cancelled(self, request) -> None:
        if self._request is request:
            self._request = None
            self._overlay.hide()
