"""Prepare grouped plots without entering a nested event loop during a view switch."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, cast

import numpy as np

from asymmetry.core.data.dataset import MuonDataset, Run
from asymmetry.core.fitting import build_grouped_time_domain_datasets
from asymmetry.core.fourier.grouping_identity import fourier_grouping_digest
from asymmetry.core.instruments.resolution import ACQUIRED_LABEL_KEYS
from asymmetry.core.transform.constituent_counts import acquisition_grid
from asymmetry.core.transform.preparation import observation_histograms
from asymmetry.core.transform.rebin import binning_spec
from asymmetry.core.transform.t0 import detector_t0_overrides
from asymmetry.gui.tasks import TaskRunner, TaskWorker, check_task_cancelled
from asymmetry.gui.utils.reduction_cache import (
    ReductionCache,
    histogram_array_fingerprints,
    histogram_arrays,
    histogram_content_key,
    histogram_scan_needs_worker,
)
from asymmetry.gui.widgets.loading_overlay import LoadingOverlay

if TYPE_CHECKING:
    from asymmetry.gui.panels.plot_panel import PlotPanel

_GROUPED_CACHE_KIND = "grouped_td"


def _included_groups_key(grouping: dict) -> tuple:
    """Key group visibility explicitly, which the numerical grouping digest omits."""
    raw = grouping.get("included_groups")
    if not isinstance(raw, dict):
        return ()
    items: list[tuple[int, bool]] = []
    for gid, shown in raw.items():
        try:
            items.append((int(gid), bool(shown)))
        except (TypeError, ValueError):
            continue
    return tuple(sorted(items))


def _grouped_recipe(run: Run) -> tuple:
    return (
        run.run_number,
        run.source_file,
        repr(run.source_binding),
        repr(run.source_assessment),
        fourier_grouping_digest(run, "fb_asymmetry"),
        acquisition_grid(observation_histograms(run)),
        tuple(
            (key, repr(run.grouping.get(key)))
            for key in sorted(ACQUIRED_LABEL_KEYS)
            if key in run.grouping
        ),
        tuple(
            (
                repr(source.instrument_choice),
                tuple(
                    (key, repr(source.grouping.get(key)), repr(source.metadata.get(key)))
                    for key in sorted(ACQUIRED_LABEL_KEYS)
                    if key in source.grouping or key in source.metadata
                ),
            )
            for source in run.grouping.get("period_inputs", ())
        ),
        repr(run.grouping.get("readout_set")),
        repr(run.grouping.get("histogram_labels")),
        repr(run.grouping.get("implicit_period_inputs")),
        repr(run.grouping.get("period_good_frames")),
        run.grouping.get("period_mode"),
        repr(run.grouping.get("good_window_policy")),
        repr(run.instrument_choice),
        repr(run.metadata),
        _included_groups_key(run.grouping),
        repr(run.grouping.get("group_names")),
        run.grouping.get("good_frames"),
        tuple(detector_t0_overrides(run.grouping, len(run.histograms)) or ()),
    )


def _grouped_source_descriptors(run: Run) -> Run:
    """Keep histogram inputs, dropping cached reductions unused by grouped counts."""
    grouping = {key: value for key, value in run.grouping.items() if key != "period_reduced"}
    if "period_inputs" in grouping:
        grouping["period_inputs"] = tuple(
            replace(
                member,
                grouping={
                    key: value
                    for key, value in member.grouping.items()
                    if key not in {"period_histograms", "period_reduced"}
                },
            )
            for member in grouping["period_inputs"]
        )
    return replace(run, grouping=grouping)


@dataclass(frozen=True)
class GroupedSourceSnapshot:
    """Detach acquisition descriptors, then freeze count buffers on a worker."""

    dataset: MuonDataset

    @classmethod
    def borrowed(cls, dataset: MuonDataset) -> GroupedSourceSnapshot:
        run = dataset.run
        if run is None:
            return cls(replace(dataset, metadata=dict(dataset.metadata)))
        arrays = histogram_arrays(observation_histograms(run))
        snapshot = deepcopy(
            _grouped_source_descriptors(run),
            {id(array): array for array in arrays if array is not None},
        )
        return cls(replace(dataset, run=snapshot, metadata=dict(dataset.metadata)))

    @staticmethod
    def source_key(run: Run | None, *, include_content: bool = False) -> tuple:
        if run is None:
            return ()
        arrays = histogram_arrays(observation_histograms(run))
        buffers = (
            histogram_array_fingerprints(arrays, None)
            if include_content
            else tuple(map(id, arrays))
        )
        return id(run), _grouped_recipe(run), buffers

    def freeze(self, worker: TaskWorker) -> MuonDataset:
        borrowed = self.dataset.run
        if borrowed is None:
            return self.dataset
        memo = {}
        for array in histogram_arrays(observation_histograms(borrowed)):
            if array is not None and id(array) not in memo:
                check_task_cancelled(worker)
                owned = np.array(array, copy=True, order="C")
                owned.setflags(write=False)
                memo[id(array)] = owned
        return replace(self.dataset, run=deepcopy(borrowed, memo))

    def content_key(self, worker: TaskWorker) -> tuple:
        run = self.dataset.run
        arrays = histogram_arrays(observation_histograms(run)) if run is not None else ()
        return histogram_array_fingerprints(arrays, worker)

    def fingerprint(self, worker: TaskWorker) -> tuple[MuonDataset, tuple]:
        source = self.freeze(worker)
        return source, GroupedSourceSnapshot(source).content_key(worker)


def lookup_grouped_display(
    cache: ReductionCache,
    run: Run,
    recipe: tuple,
    fingerprints: tuple,
    factor: int,
    corrected: bool,
) -> list[MuonDataset] | None:
    key = recipe, fingerprints, factor, corrected
    return cast(list[MuonDataset] | None, cache.lookup(run, _GROUPED_CACHE_KIND, key))


def _grouped_bytes(datasets: list[MuonDataset]) -> int:
    return sum(ds.time.nbytes + ds.asymmetry.nbytes + ds.error.nbytes for ds in datasets)


def _copy_drawable(
    datasets: list[MuonDataset], worker: TaskWorker | None = None
) -> list[MuonDataset]:
    """Keep the cache isolated from consumers that transform display arrays."""
    copies = []
    for ds in datasets:
        if worker is not None:
            check_task_cancelled(worker)
        copies.append(
            replace(
                ds,
                time=ds.time.copy(),
                asymmetry=ds.asymmetry.copy(),
                error=ds.error.copy(),
                metadata=dict(ds.metadata),
            )
        )
    return copies


def _display_dataset(source: MuonDataset, run: Run, factor: int) -> MuonDataset:
    if factor > 1:
        run = replace(
            run,
            grouping=run.grouping | {"bunching_factor": binning_spec(run.grouping).factor * factor},
        )
    return replace(source, run=run)


@dataclass(eq=False)
class _GroupedPlotRequest:
    source: Run
    grouping: dict
    context: tuple
    recipe: tuple
    array_ids: tuple[int, ...]
    factor: int
    lifetime_corrected: bool
    worker: TaskWorker = field(init=False)

    def cache_key(self, fingerprints: tuple) -> tuple:
        return self.recipe, fingerprints, self.factor, self.lifetime_corrected

    def prepare(
        self, dataset: MuonDataset, cached: list[MuonDataset] | None, worker: TaskWorker
    ) -> tuple[list[MuonDataset] | None, list[MuonDataset]]:
        check_task_cancelled(worker)
        if cached is not None:
            return None, _copy_drawable(cached, worker)
        datasets = build_grouped_time_domain_datasets(
            dataset,
            lifetime_corrected=self.lifetime_corrected,
            cancel_check=partial(check_task_cancelled, worker),
        )
        return datasets, _copy_drawable(datasets, worker)


class GroupedDisplay:
    """Own this window's current grouped plot request and its loading overlay."""

    def __init__(
        self,
        plot: PlotPanel,
        tasks: TaskRunner,
        cache: ReductionCache,
        context: Callable[[], tuple],
        draw: Callable[[list[MuonDataset]], None],
    ) -> None:
        self._plot = plot
        self._overlay = LoadingOverlay(plot)
        self._tasks = tasks
        self._cache = cache
        self._context = context
        self._draw = draw
        self._request: _GroupedPlotRequest | None = None

    def cancel(self) -> None:
        request = self._request
        if request is not None:
            self._request = None
            request.worker.cancel()
            self._overlay.hide()

    def invalidate_stale(self) -> None:
        request = self._request
        if request is not None and (
            request.context != self._context()
            or request.grouping is not request.source.grouping
            or request.recipe != _grouped_recipe(request.source)
            or request.array_ids
            != tuple(map(id, histogram_arrays(observation_histograms(request.source))))
        ):
            self.cancel()

    def start(self, dataset: MuonDataset, factor: int, *, lifetime_corrected: bool) -> bool:
        """Schedule larger histogram preparation and leave small inputs inline."""
        self.invalidate_stale()
        run = dataset.run
        if run is None or not histogram_scan_needs_worker(
            arrays := histogram_arrays(observation_histograms(run))
        ):
            return False

        pending = self._request
        if pending is not None and pending.source is run:
            # Context already includes the active view and display bunch factor.
            return True
        self.cancel()
        snapshot = GroupedSourceSnapshot.borrowed(dataset)
        request = _GroupedPlotRequest(
            run,
            run.grouping,
            self._context(),
            _grouped_recipe(run),
            tuple(map(id, arrays)),
            factor,
            lifetime_corrected,
        )
        request.worker = self._tasks.start(
            GroupedSourceSnapshot(
                _display_dataset(snapshot.dataset, snapshot.dataset.run, factor)
            ).fingerprint,
            on_finished=partial(self._on_fingerprinted, request),
            on_error=partial(self._on_error, request),
            on_cancelled=partial(self._on_cancelled, request),
        )
        self._request = request
        label = "individual groups" if lifetime_corrected else "raw counts"
        self._overlay.show_message(f"Preparing {label} for run {dataset.run_label}…")
        return True

    def _is_current(self, request: _GroupedPlotRequest) -> bool:
        if self._request is request:
            self.invalidate_stale()
        return self._request is request

    def _on_fingerprinted(self, request: _GroupedPlotRequest, captured: tuple) -> None:
        if not self._is_current(request):
            return
        dataset, fingerprints = captured
        key = request.cache_key(fingerprints)
        cached = lookup_grouped_display(
            self._cache,
            request.source,
            request.recipe,
            fingerprints,
            request.factor,
            request.lifetime_corrected,
        )
        request.worker = self._tasks.start(
            partial(request.prepare, dataset, cached),
            on_finished=partial(self._on_prepared, request, key),
            on_error=partial(self._on_error, request),
            on_cancelled=partial(self._on_cancelled, request),
        )

    def _on_prepared(self, request: _GroupedPlotRequest, key: tuple, result: tuple) -> None:
        if not self._is_current(request):
            return
        datasets, drawable = result
        if datasets is not None:
            self._cache.store(
                request.source, _GROUPED_CACHE_KIND, key, datasets, _grouped_bytes(datasets)
            )
        self._request = None
        self._overlay.hide()
        self._draw(drawable)

    def _on_error(self, request: _GroupedPlotRequest, message: str) -> None:
        if self._is_current(request):
            self._on_cancelled(request)
            self._plot.show_message(f"Could not prepare grouped counts: {message}")

    def _on_cancelled(self, request: _GroupedPlotRequest) -> None:
        if self._request is request:
            self._request = None
            self._overlay.hide()


def grouped_count_overlay_curves(overlays: dict, groups: list[MuonDataset]) -> dict:
    """Map a fitted detector group to its synthetic plot run number."""
    run_by_group: dict[int, int] = {}
    for group in groups:
        group_id = group.metadata.get("group_id")
        if group_id is not None:
            try:
                run_by_group[int(group_id)] = int(group.run_number)
            except (TypeError, ValueError):
                continue
    curves = {}
    for group_id, curve in overlays.items():
        try:
            run_number = run_by_group[int(group_id)]
        except (KeyError, TypeError, ValueError):
            continue
        t_fit, y_fit = curve
        curves[run_number] = (t_fit, y_fit, "Count Fit", [], None, None, None)
    return curves


def grouped_display_datasets(
    dataset: MuonDataset | None,
    factor: int,
    *,
    lifetime_corrected: bool,
    parent,
    cache: ReductionCache,
) -> list[MuonDataset]:
    """Return a cached grouped display to callers that require it synchronously."""
    run = dataset.run if dataset is not None else None
    if run is None or not run.histograms:
        return []
    content = histogram_content_key(observation_histograms(run), parent)
    if content is None:
        return []
    key = _grouped_recipe(run), content, factor, lifetime_corrected
    cached = cache.get_or_compute(
        run,
        _GROUPED_CACHE_KIND,
        key,
        lambda: build_grouped_time_domain_datasets(
            _display_dataset(dataset, run, factor), lifetime_corrected=lifetime_corrected
        ),
        _grouped_bytes,
    )
    return _copy_drawable(cached)
