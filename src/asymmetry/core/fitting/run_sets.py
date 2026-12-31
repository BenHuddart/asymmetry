"""Share a fitted parameter within sets of runs that have a coordinate in common."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.member_quality import assess_member_quality
from asymmetry.core.fitting.parameters import ParameterSet
from asymmetry.core.fitting.series import (
    AsymmetrySeriesResult,
    _chain_seed,
    _is_spurious,
    _reseed_from_trend,
    _summarize,
)
from asymmetry.core.fitting.series_seeding import (
    SeriesPoint,
    diagnose_series,
    recommend_series_seeding,
)
from asymmetry.core.io.period_entries import recorded_run_number

if TYPE_CHECKING:
    from asymmetry.core.fitting.engine import FitEngine
    from asymmetry.core.fitting.recipe_inputs import RecipeEngineInputs
    from asymmetry.core.fitting.results import FitResult

__all__ = ["SET_AXES", "SetAxis", "fit_run_sets", "group_runs", "recorded_coordinates"]


@dataclass(frozen=True)
class SetAxis:
    """A coordinate that can define sets, with the tolerance offered first.

    The unit is empty for a coordinate that must match exactly.
    """

    label: str
    unit: str = ""
    tolerance: float = 0.0


SET_AXES: dict[str, SetAxis] = {
    "run": SetAxis("run number"),
    "temperature": SetAxis("temperature", "K", 0.5),
    "field": SetAxis("field", "G", 1.0),
}


def recorded_coordinates(dataset: MuonDataset) -> dict[str, float | None]:
    """The coordinates that *dataset* itself records; ``recorded_run`` only for a period."""
    return {
        "temperature": dataset.temperature,
        "field": dataset.field,
        "recorded_run": recorded_run_number(dataset.run),
    }


def group_runs(
    by: str,
    tolerance: float,
    coordinates: Mapping[int, Mapping[str, float | None]],
    labels: Mapping[int, str] | None = None,
) -> dict[int, int]:
    """Map each run to the lowest-placed run of its set.

    The highest and lowest values in a set differ by at most *tolerance*: runs are
    taken in ascending order and a set closes when the next run would exceed it. A
    limit on neighbouring steps instead would let a slow drift chain a whole scan
    into one set. Raises ``ValueError`` naming the runs with no value to compare, by
    their *labels* where given.
    """
    if by not in SET_AXES:
        raise ValueError(f"Runs cannot be grouped by {by!r}")
    if not (math.isfinite(tolerance) and tolerance >= 0.0):
        raise ValueError(f"The tolerance must be zero or more, got {tolerance}")
    if by == "run":
        values = {
            run: run if row.get("recorded_run") is None else row["recorded_run"]
            for run, row in coordinates.items()
        }
    else:
        values = {run: row.get(by) for run, row in coordinates.items()}
    missing = [run for run, value in values.items() if value is None or not math.isfinite(value)]
    if missing:
        names = ", ".join((labels or {}).get(run, str(run)) for run in missing)
        subject = f"Run {names} has" if len(missing) == 1 else f"Runs {names} have"
        raise ValueError(f"{subject} no recorded {SET_AXES[by].label} to group by")

    sets: dict[int, int] = {}
    first: int | None = None
    for run in sorted(values, key=lambda number: (values[number], number)):
        if first is None or not _within(values[run] - values[first], tolerance, values[run]):
            first = run
        sets[run] = first
    return sets


def _within(spread: float, tolerance: float, scale: float) -> bool:
    """Compare in decimal terms: 0.4 - 0.1 is within 0.3 although its binary value is above."""
    return spread <= tolerance + 4 * np.finfo(float).eps * max(abs(scale), tolerance)


def _scan_order(
    inputs: RecipeEngineInputs, order_key: Mapping[int, float] | None
) -> dict[int, float]:
    """Each set's place along the scan, or nothing when the runs record no scan.

    Sets of equal temperature or field are steps in that quantity. The periods of a
    run say nothing about the scan, so those sets follow *order_key*.
    """
    if inputs.set_axis != "run":
        order_key = {run: row[inputs.set_axis] for run, row in inputs.coordinates.items()}
    if not order_key:
        return {}
    steps: dict[int, list[float]] = {}
    for run, key in inputs.run_sets.items():
        steps.setdefault(key, []).append(order_key[run])
    return {key: float(np.mean(values)) for key, values in steps.items()}


def _place_order(inputs: RecipeEngineInputs, run: int) -> tuple[float, int]:
    """Sort a set's runs so that the same place means the same condition in each set.

    Runs at one temperature differ in field and the reverse, whichever way the
    instrument swept it; periods fall in number order.
    """
    other = {"temperature": "field", "field": "temperature"}.get(inputs.set_axis)
    value = inputs.coordinates[run].get(other) if other else None
    return (math.inf if value is None else value, run)


def fit_run_sets(
    engine: FitEngine,
    datasets: Sequence[MuonDataset],
    model_fn: Callable[..., Any],
    inputs: RecipeEngineInputs,
    *,
    seeding: str = "as_provided",
    order_key: Mapping[int, float] | None = None,
    amplitude_param: str | None = None,
    frequency_param: str | None = None,
    cancel_callback: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    **fit_kwargs: Any,
) -> AsymmetrySeriesResult:
    """Fit *datasets* with the per-set parameters of *inputs* tied within each set.

    Without a Global parameter the sets share nothing, so the objective separates and
    each set is minimised alone. A failed set then leaves the others' results.

    *seeding* is ``"as_provided"``, ``"chain"`` or ``"auto"``, applied from set to set
    as ``fit_asymmetry_series`` applies it from run to run. A chained set starts from the last good set's shared values, and each of its
    runs from the run at the same place in the last good set of the same size. A set
    that leaves the trend is refitted once from the trend. A Global parameter couples
    all sets into one fit, which starts from the provided values.
    """
    members: dict[int | None, list[MuonDataset]] = {}
    for dataset in datasets:
        key = None if inputs.global_params else inputs.run_sets[int(dataset.run_number)]
        members.setdefault(key, []).append(dataset)

    scan: dict[int, float] = {}
    reason = ""
    if inputs.global_params:
        seeding = "as_provided"
    else:
        scan = _scan_order(inputs, order_key)
        if seeding == "auto":
            recommendation = recommend_series_seeding(list(members), scan)
            seeding, reason = recommendation.mode, recommendation.reason
        for group in members.values():
            group.sort(key=lambda dataset: _place_order(inputs, int(dataset.run_number)))
    chained = seeding == "chain"
    if chained:
        members = dict(sorted(members.items(), key=lambda item: scan.get(item[0], item[0])))

    own_params = [name for name in inputs.local_params if name not in inputs.set_params]
    results: dict[int, FitResult] = {}
    fitted_global = ParameterSet()
    reseeded: list[int] = []
    last_shared: FitResult | None = None
    # Keyed by (size of the set, place in it): only such runs are each other's neighbours.
    last_own: dict[tuple[int, int], FitResult] = {}
    trends: dict[tuple[int, int], list[SeriesPoint]] = {}
    points: dict[tuple[int, int], list[SeriesPoint]] = {}

    for key, group in members.items():
        runs = [int(dataset.run_number) for dataset in group]
        places = [(len(runs), index) for index in range(len(runs))]
        order = scan.get(key, float(runs[0]))

        def attempt(
            seeds: dict[int, ParameterSet],
        ) -> tuple[tuple, dict[int, FitResult], ParameterSet, list[SeriesPoint]]:
            """Fit the set; the leading rank sorts a clean fit before a spurious or failed one."""
            fitted, shared = engine.global_fit(
                group,
                model_fn,
                inputs.global_params,
                inputs.local_params,
                seeds,
                local_param_groups=inputs.local_param_groups,
                cancel_callback=cancel_callback,
                **fit_kwargs,
            )
            found = [
                _summarize(run, order, fitted[run], amplitude_param, frequency_param)
                for run in runs
            ]
            spurious = any(
                _is_spurious(point, trends.get(place, []), amplitude_param, frequency_param)
                for place, point in zip(places, found)
            )
            failed = not all(point.success for point in found)
            chi_squared = sum(fitted[run].chi_squared for run in runs)
            return (failed, spurious, chi_squared), fitted, shared, found

        seeds = {run: inputs.initial_params[run] for run in runs}
        if chained and last_shared is not None:
            for run, place in zip(runs, places):
                seeds[run] = _chain_seed(last_shared, seeds[run], inputs.set_params)
                if place in last_own:
                    seeds[run] = _chain_seed(last_own[place], seeds[run], own_params)
        best = attempt(seeds)
        failed, spurious, _ = best[0]
        if chained and spurious and not failed:
            retry_seeds = {
                run: _reseed_from_trend(
                    inputs.initial_params[run],
                    trends.get(place, []),
                    order,
                    inputs.local_params,
                    amplitude_param,
                    frequency_param,
                )
                or seeds[run]
                for run, place in zip(runs, places)
            }
            retry = attempt(retry_seeds)
            if retry[0] < best[0]:
                best = retry
                reseeded.extend(runs)

        (failed, spurious, _), fitted, fitted_global, found = best
        results.update(fitted)
        for place, point in zip(places, found):
            points.setdefault(place, []).append(point)
            if not failed and not spurious:
                trends.setdefault(place, []).append(point)
                last_own[place] = last_shared = fitted[point.run]
        if progress_callback is not None:
            progress_callback(len(results), len(datasets))

    off_trend = set(reseeded)
    if not inputs.global_params:
        for along_scan in points.values():
            diagnostics = diagnose_series(
                along_scan, amplitude_param=amplitude_param, frequency_param=frequency_param
            )
            off_trend.update(diagnostics.collapsed_runs, diagnostics.outlier_runs)
    return AsymmetrySeriesResult(
        results=results,
        fitted_global=fitted_global,
        seeding_used=seeding,
        seeding_reason=reason,
        reseeded_runs=tuple(reseeded),
        order=tuple(results),
        member_quality={
            run: assess_member_quality(
                result, extra_flags=("spurious_reseeded",) if run in off_trend else ()
            )
            for run, result in results.items()
        },
    )
