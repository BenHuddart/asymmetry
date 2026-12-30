"""Prepare the grouped observations used by a fit or preview action."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from sys import getsizeof
from typing import cast

import numpy as np

from asymmetry.core.data.combine import (
    coadd_member_windows,
    combine_runs,
    reduce_combined_run,
    runs_with_dataset_metadata,
)
from asymmetry.core.data.correspondence import correspondence_error
from asymmetry.core.data.dataset import MuonDataset, Run
from asymmetry.core.fitting.count_inputs import build_count_groups
from asymmetry.core.fitting.engine import FitCancelledError
from asymmetry.core.fitting.grouped_seeding import (
    seed_group_absolute_phases,
    seed_group_background_and_n0,
)
from asymmetry.core.fitting.grouped_time_domain import (
    GROUP_NUISANCE_PARAMS,
    GroupedTimeDomainGroup,
    build_grouped_time_domain_datasets,
    build_grouped_time_domain_groups,
)
from asymmetry.gui.panels.fit.tab_base import _fit_curve_time_bounds
from asymmetry.gui.tasks import TaskCancelledError, TaskRunner, TaskWorker, check_task_cancelled
from asymmetry.gui.utils.grouped_display import (
    GroupedSourceSnapshot,
    _copy_drawable,
    lookup_grouped_display,
)
from asymmetry.gui.utils.reduction_cache import ReductionCache
from asymmetry.gui.widgets.loading_overlay import LoadingOverlay

GroupSeeds = dict[int | None, dict[str, dict[str, float]]]
GroupedContext = tuple[list[GroupedTimeDomainGroup] | None, list[MuonDataset] | None, str]


@dataclass
class PreparedGroupedFit:
    members: dict[int, list[GroupedTimeDomainGroup]]
    context: GroupedContext
    seeds: GroupSeeds
    sole_member_span: tuple[float, float] | None = None


def _grouped_metadata_bytes(metadata: dict) -> int:
    containers = getsizeof(metadata) + sum(
        getsizeof(key) + getsizeof(value) for key, value in metadata.items()
    )
    windows = metadata.get("count_fit_raw_windows", ())
    return containers + len(windows) * (getsizeof((0, 0)) + 2 * getsizeof(0))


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
    correspondence: tuple[str | None, ...] | None = None,
    full_displays: dict[int, list[MuonDataset]] | None = None,
) -> PreparedGroupedFit:
    members, coadd_note = coadd_grouped_members(
        members, coadd_mode, coadd_window, cancel_check, correspondence=correspondence
    )
    grouped_members = {}
    datasets = []
    seeds = {}
    skipped = []
    first_label = ""
    first_span = None
    for dataset in members:
        cancel_check()
        bounds = grouped_fit_bounds(dataset)
        if bounds is None:
            continue
        run_label = dataset.run_label
        run_number = int(dataset.run_number)
        try:
            groups = build_grouped_time_domain_groups(
                dataset,
                t_min=bounds[0],
                t_max=bounds[1],
                lifetime_corrected=lifetime_corrected,
                cancel_check=cancel_check,
            )
            full_display = full_displays.get(run_number) if full_displays is not None else None
            if full_display is None:
                full_display = build_grouped_time_domain_datasets(
                    dataset, cancel_check=cancel_check
                )
        except ValueError as exc:
            skipped.append(f"{run_label}: {exc}")
            continue
        grouped_members[run_number] = groups
        datasets.extend(full_display)
        if seed:
            seeds.update(grouped_nuisance_seeds({dataset.run_number: groups}))
        if len(grouped_members) == 1:
            first_label = str(run_label)
            first_span = _fit_curve_time_bounds(dataset)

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
    return PreparedGroupedFit(grouped_members, context, seeds, first_span if n_runs == 1 else None)


def coadd_grouped_members(
    member_datasets: list[MuonDataset],
    mode: str,
    window: int,
    cancel_check: Callable[[], None] = lambda: None,
    *,
    correspondence: tuple[str | None, ...] | None = None,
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
    failures = []
    for index, indices in enumerate(windows):
        cancel_check()
        window_datasets = [member_datasets[i] for i in indices]
        runs = runs_with_dataset_metadata(window_datasets)
        error = correspondence[index] if correspondence else None
        if len(runs) != len(window_datasets):
            error = "no source histograms"
        if error is None:
            try:
                combined_run = combine_runs(runs, sign=1, cancel_check=cancel_check)
                combined.append(reduce_combined_run(combined_run, cancel_check=cancel_check))
                continue
            except ValueError as exc:
                error = str(exc)
        labels = ", ".join(str(dataset.run_label) for dataset in window_datasets)
        failures.append(f"{labels}: {error}")
        combined.extend(window_datasets)
    note = f"Co-add ({verb}, {window} runs/fit): {len(windows) - len(failures)} combined members."
    if failures:
        note += f" ({len(failures)} window(s) left un-combined: {'; '.join(failures)}.)"
    return combined, note


def fit_count_domain_with_seed(call, dataset, group_id, params, *, cancel_callback):
    """Establish the first-bin normalization on the count-fit worker."""

    def check_cancelled():
        if cancel_callback():
            raise FitCancelledError

    try:
        (group,) = build_count_groups(
            dataset, [group_id], lifetime_corrected=False, cancel_check=check_cancelled
        )
    except ValueError:
        # The fit still validates its own crop when the full range is unusable.
        pass
    else:
        if group.counts.size:
            params["N0"].value = float(group.counts[0])
    return call(cancel_callback=cancel_callback)


def grouped_fit_bounds(dataset: MuonDataset) -> tuple[float, float] | None:
    finite = dataset.time[np.isfinite(dataset.time)]
    return (float(finite.min()), float(finite.max())) if finite.size else None


@dataclass(eq=False)
class _FitPreparationRequest:
    context_key: tuple
    source_runs: tuple[Run | None, ...]
    recipe: tuple[bool, str, int]
    callback: Callable[[PreparedGroupedFit], None]
    worker: TaskWorker = field(init=False)


@dataclass
class _CapturedFitInputs:
    datasets: list[MuonDataset]
    key: tuple
    borrowed: list[GroupedSourceSnapshot]
    correspondence: tuple[str | None, ...] | None

    @classmethod
    def capture(
        cls, sources: list[GroupedSourceSnapshot], coadd: tuple[str, int], worker: TaskWorker
    ) -> _CapturedFitInputs:
        datasets = []
        key = []
        mode, window = coadd
        correspondence = None
        if mode != "off" and len(sources) > 1:
            conflicts = []
            for indices in coadd_member_windows(len(sources), mode=mode, window=window):
                check_task_cancelled(worker)
                runs = runs_with_dataset_metadata([sources[i].dataset for i in indices])
                conflicts.append(correspondence_error(runs))
            correspondence = tuple(conflicts)
        for source in sources:
            check_task_cancelled(worker)
            dataset, fingerprint = source.fingerprint(worker)
            dataset.time = dataset.time.copy()
            datasets.append(dataset)
            key.append(
                (source.recipe, fingerprint, grouped_fit_bounds(dataset), repr(dataset.metadata))
            )
        captured = cls(datasets, tuple(key), sources, correspondence)
        captured.require_unchanged_borrowed_inputs(worker)
        return captured

    def require_unchanged_borrowed_inputs(self, worker: TaskWorker) -> None:
        # Cache and publish the same frozen observations. Normal GUI edits replace
        # the source or recipe and are checked again at delivery.
        for source, (_, fingerprint, bounds, _) in zip(self.borrowed, self.key, strict=True):
            if fingerprint != source.content_key(worker) or bounds != grouped_fit_bounds(
                source.dataset
            ):
                raise TaskCancelledError

    def prepare(
        self,
        recipe: tuple[bool, str, int],
        full_displays: dict[int, list[MuonDataset]],
        worker: TaskWorker,
    ) -> PreparedGroupedFit:
        result = prepare_grouped_fit(
            self.datasets,
            *recipe,
            cancel_check=partial(check_task_cancelled, worker),
            seed=True,
            correspondence=self.correspondence,
            full_displays={
                run: _copy_drawable(displays, worker) for run, displays in full_displays.items()
            },
        )
        self.require_unchanged_borrowed_inputs(worker)
        return result


class GroupedFitPreparation:
    """Own the scoped observations required by one explicit fit form action."""

    def __init__(self, target, tasks: TaskRunner, cache: ReductionCache, context, publish_error):
        self._overlay = LoadingOverlay(target, on_cancel=self.cancel)
        self._tasks = tasks
        self._cache = cache
        self._context = context
        self._publish_error = publish_error
        self._request: _FitPreparationRequest | None = None
        self._published: tuple[tuple, str] | None = None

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
            tuple(ds.run for ds in members),
            (lifetime_corrected, coadd_mode, coadd_window),
            callback,
        )
        snapshots = [GroupedSourceSnapshot.borrowed(ds) for ds in members]
        self._start_stage(
            request,
            partial(_CapturedFitInputs.capture, snapshots, (coadd_mode, coadd_window)),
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
        key = request.recipe, captured.key, captured.correspondence
        anchor = next((run for run in request.source_runs if run is not None), None)
        if anchor is not None:
            cached = cast(PreparedGroupedFit | None, self._cache.lookup(anchor, "grouped_fit", key))
            if cached is not None:
                self._deliver(request, cached)
                return
        full_displays = {}
        if request.recipe[1] == "off":
            for run, dataset, (recipe, fingerprint, *_) in zip(
                request.source_runs, captured.datasets, captured.key, strict=True
            ):
                if run is not None:
                    display = lookup_grouped_display(self._cache, run, recipe, fingerprint, 1, True)
                    if display is not None:
                        full_displays[int(dataset.run_number)] = display
        self._start_stage(
            request,
            partial(captured.prepare, request.recipe, full_displays),
            partial(self._finish, request, key),
        )

    def _finish(
        self, request: _FitPreparationRequest, key: tuple, prepared: PreparedGroupedFit
    ) -> None:
        if not self._is_current(request):
            return
        anchor = next((run for run in request.source_runs if run is not None), None)
        if anchor is not None:
            count_bytes = sum(
                g.time.nbytes
                + g.counts.nbytes
                + g.error.nbytes
                + (g.detector_counts.nbytes if g.detector_counts is not None else 0)
                + (g.raw_counts.nbytes if g.raw_counts is not None else 0)
                + _grouped_metadata_bytes(g.metadata)
                for groups in prepared.members.values()
                for g in groups
            )
            dataset_bytes = sum(
                ds.time.nbytes
                + ds.asymmetry.nbytes
                + ds.error.nbytes
                + _grouped_metadata_bytes(ds.metadata)
                for ds in prepared.context[1] or ()
            )
            self._cache.store(anchor, "grouped_fit", key, prepared, count_bytes + dataset_bytes)
        self._deliver(request, prepared)

    def _deliver(self, request: _FitPreparationRequest, prepared: PreparedGroupedFit) -> None:
        self._cancelled(request)
        self._published = request.context_key, prepared.context[2]
        request.callback(prepared)

    def current_report(self) -> str | None:
        if self._published is not None:
            if self._published[0] == self._context():
                return self._published[1]
            self._published = None
        return None

    def _error(self, request, message) -> None:
        if self._is_current(request):
            self._cancelled(request)
            self._publish_error(message)

    def _cancelled(self, request) -> None:
        if self._request is request:
            self._request = None
            self._overlay.hide()
