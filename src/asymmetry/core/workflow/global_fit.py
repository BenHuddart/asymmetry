"""True simultaneous fitting for a group of reduced runs, or for a batch of groups."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any

from asymmetry.core import computation
from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.data.reduction_recipe import recipe_source_declarations
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.engine import FitEngine
from asymmetry.core.fitting.input_attribution import source_context_key
from asymmetry.core.fitting.parameters import ParameterSet
from asymmetry.core.fitting.result_summary import fit_result_summary
from asymmetry.core.fitting.sc.trend_width import model_width_sources
from asymmetry.core.fitting.seeding import SeedContext, seed_parameters
from asymmetry.core.representation.base import RepresentationType
from asymmetry.core.representation.series import FitPublicationRef, FitSeries
from asymmetry.core.workflow.recipe import FitRecipe
from asymmetry.core.workflow.series import ScanAxis, TrendTable, build_trend_table


@dataclass(frozen=True)
class GlobalFitOutcome:
    expression: str
    shared_params: list[str]
    local_params: list[str]
    field_params: list[str]
    strategy: str
    shared: dict[str, float]
    shared_uncertainties: dict[str, float]
    #: The run-local parameters that were fitted — what the trend tabulates.
    free_params: list[str]
    #: One entry per run, ordered along the axis, each carrying its ``x``.
    results: list[dict[str, Any]]
    trend: TrendTable
    computation_revision: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "computation_revision": self.computation_revision,
            "expression": self.expression,
            "order_key": self.trend.order_key,
            "shared_params": list(self.shared_params),
            "local_params": list(self.local_params),
            "field_params": list(self.field_params),
            "strategy": self.strategy,
            "shared": dict(self.shared),
            "shared_uncertainties": dict(self.shared_uncertainties),
            "free_params": list(self.free_params),
            "results": [dict(result) for result in self.results],
            "trend": self.trend.to_dict(),
        }


def fit_global(
    datasets_by_run: Mapping[int, MuonDataset],
    recipe: FitRecipe,
    *,
    shared_params: Sequence[str],
    axis: ScanAxis[int],
    field_params: Sequence[str] = (),
    strategy: str = "joint",
) -> GlobalFitOutcome:
    """Fit one coupled objective with shared and per-run parameters.

    ``field_params`` are re-seeded from each run's recorded field and held for
    that run.  This is the key contract for LF decoupling triplets: the applied
    field differs, while amplitudes and dynamic parameters are fitted jointly.
    The runs are reported in *axis* order, and the free run-local parameters
    are tabulated against it as the fit's trend.
    """
    if len(datasets_by_run) < 2:
        raise ValueError("A simultaneous fit needs at least two reduced runs.")
    shared = list(dict.fromkeys(shared_params))
    field = list(dict.fromkeys(field_params))
    known = set(recipe.parameter_names)
    unknown = sorted((set(shared) | set(field)) - known)
    if unknown:
        raise ValueError(
            f"Unknown parameter(s) {', '.join(unknown)}; {recipe.expression!r} has "
            f"{', '.join(recipe.parameter_names)}."
        )
    overlap = sorted(set(shared) & set(field))
    if overlap:
        raise ValueError(f"Field parameter(s) {', '.join(overlap)} cannot also be shared.")
    if not shared:
        raise ValueError("Name at least one fitted shared parameter.")

    model = recipe.model()
    runs = sorted(datasets_by_run, key=lambda run: (axis.values[run], run))
    datasets = [
        datasets_by_run[run]
        if recipe.rebin <= 1
        else datasets_by_run[run].merge_curve_bins(recipe.rebin)
        for run in runs
    ]
    initial = {}
    for dataset in datasets:
        parameters = recipe.parameter_set()
        seeds = seed_parameters(
            model,
            SeedContext(dataset=dataset, field_gauss=dataset.field),
        )
        for name, seed in seeds.items():
            if seed.run_bound and name not in recipe.pinned:
                parameters[name].value = seed.value
        for name in field:
            if dataset.field is None:
                raise ValueError(
                    f"Run {dataset.run_number} records no field for --field-param {name}."
                )
            parameters[name].value = float(dataset.field)
            parameters[name].fixed = True
        initial[int(dataset.run_number)] = parameters

    local = [name for name in recipe.parameter_names if name not in shared]
    results_by_run, fitted_shared = FitEngine().global_fit(
        datasets,
        model.function,
        shared,
        local,
        initial,
        t_min=recipe.t_min,
        t_max=recipe.t_max,
        strategy=strategy,
    )
    results = [
        {
            "run": run,
            "x": axis.values[run],
            **fit_result_summary(results_by_run[run]),
            "parameter_sources": model_width_sources(model),
        }
        for run in runs
    ]
    free_params = [
        name for name in recipe.free_parameter_names() if name not in shared and name not in field
    ]
    shared_values = {parameter.name: float(parameter.value) for parameter in fitted_shared}
    shared_uncertainties: dict[str, float] = {}
    for name in shared_values:
        for result in results:
            value = result["uncertainties"].get(name)
            if value is not None:
                shared_uncertainties[name] = float(value)
                break
    return GlobalFitOutcome(
        expression=recipe.expression,
        shared_params=shared,
        local_params=local,
        field_params=field,
        strategy=strategy,
        shared=shared_values,
        shared_uncertainties=shared_uncertainties,
        free_params=free_params,
        results=results,
        trend=build_trend_table(
            {str(result["run"]): result for result in results}, free_params, axis.name
        ),
        computation_revision=computation.COMPUTATION_REVISION,
    )


@dataclass(frozen=True)
class BatchOutcome:
    """One simultaneous fit per group, and the groups' shared parameters as a trend."""

    expression: str
    #: The shared parameters that were fitted — what the batch trend tabulates.
    free_params: list[str]
    #: Each group's fit, keyed by its member name, in batch-axis order.
    groups: dict[str, GlobalFitOutcome]
    trend: TrendTable
    computation_revision: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the batch's own trend; each group serializes as its own fit."""
        return {
            "computation_revision": self.computation_revision,
            "expression": self.expression,
            "order_key": self.trend.order_key,
            "free_params": list(self.free_params),
            "trend": self.trend.to_dict(),
        }


def shared_parameter_trend_entry(
    *,
    x: float,
    shared: Mapping[str, float],
    shared_uncertainties: Mapping[str, float],
    parameter_sources: Mapping[str, Any],
    member_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble one trend entry from a simultaneous fit's shared estimates.

    The caller supplies the group's scan coordinate. Diagnostics combine every
    member of that fit, while the estimates and their errors enter only once.
    """
    return {
        "x": x,
        "parameters": shared,
        "parameter_sources": parameter_sources,
        "uncertainties": shared_uncertainties,
        "params_at_bound": sorted(
            {name for result in member_results for name in result["params_at_bound"]}
        ),
        "quality_flags": sorted(
            {flag for result in member_results for flag in result["quality_flags"]}
        ),
    }


def shared_batch_parameters(series: FitSeries) -> set[str]:
    """Names of fitted shared parameters from a time-domain Batch series."""
    if (
        series.member_kind != "runs"
        or series.is_computed
        or series.rep_type != RepresentationType.TIME_FB_ASYMMETRY
    ):
        return set()
    return set(series.shared_parameters())


def shared_batch_result_verified(
    fitted: ParameterSet,
    expected: set[str],
    results: Mapping[int, Mapping[str, Any]],
    launch_sources: Mapping[int, tuple],
) -> bool:
    """Verify the shared estimates and the acquisitions in a fit publication."""
    values = {parameter.name: parameter.value for parameter in fitted if not parameter.fixed}
    if not expected or expected != values.keys() or results.keys() != launch_sources.keys():
        return False
    for run, result in results.items():
        if (
            not result["success"]
            or not computation.is_current(result["computation_revision"])
            or not launch_sources[run]
            or source_context_key(result["input_attribution"]) != launch_sources[run]
        ):
            return False
        if any(
            not isfinite(value) or result["parameters"].get(name) != value
            for name, value in values.items()
        ):
            return False
    return True


def shared_parameter_series(
    batch_id: str,
    sources: Sequence[FitSeries],
    labels: Mapping[str, str],
    parameter: str,
) -> FitSeries | str:
    """Collect one estimate per source at its common file setpoint, or explain a refusal."""
    if len({source.batch_id for source in sources}) < 2:
        return "Select at least two fitted Batch series."
    entries = {}
    references = {}
    parameter_identities = []
    ownership = {}
    result_provenance = {}
    for source in sources:
        label = labels[source.batch_id]
        if parameter not in shared_batch_parameters(source):
            return f"{label} has no fitted shared parameter {parameter}."
        publication_id = source.fit_publication_id
        members = list(source.results_by_run.values())
        if publication_id is None:
            if any("temperature_setpoint_k" in member for member in members):
                return (
                    f"{label} has no verified simultaneous fit publication. "
                    "Run the Batch series again."
                )
            return (
                f"{label} is missing recorded file setpoints. "
                "Run the Batch series again to capture them."
            )
        if any(
            not computation.is_current(member.get("computation_revision")) for member in members
        ):
            return f"{label} has a historical computation revision. Run the Batch series again."
        result_provenance[source.batch_id] = {
            key: members[0][key]
            for key in ("computation_revision", "producing_version")
            if key in members[0]
        }
        for run, result in source.results_by_run.items():
            recipe = (result.get("input_attribution") or {}).get("effective_recipe")
            acquisitions = [
                ("content", term.expected, term.run_number)
                for term in (recipe_source_declarations(recipe) if recipe else ())
                if term.role != "calibration"
                and term.coefficient != 0
                and term.expected is not None
            ]
            for identity in (("run", run), *acquisitions):
                owner = ownership.setdefault(identity, source.batch_id)
                if owner != source.batch_id:
                    return f"{labels[owner]} and {label} share an acquisition used by run {run}."
        missing = [
            str(run)
            for run, result in source.results_by_run.items()
            if result["temperature_setpoint_k"] is None
        ]
        if missing:
            return (
                f"{label} is missing a file temperature setpoint for run(s) "
                f"{', '.join(missing)}. Check the acquisition files before collecting the trend."
            )
        setpoints = {result["temperature_setpoint_k"] for result in members}
        if len(setpoints) != 1:
            values = ", ".join(f"{value:g}" for value in sorted(setpoints))
            return (
                f"{label} has ambiguous file temperature setpoints ({values} K). "
                "Select a Batch series fitted at one common setpoint."
            )
        shared = source.shared_parameters()[parameter]
        value, error = shared["value"], shared.get("error")
        if not isfinite(value):
            return f"{label} has no finite fitted estimate for {parameter}."
        if (
            error is None
            or not isfinite(error)
            or error <= 0
            or any(member["uncertainties"].get(parameter) != error for member in members)
        ):
            return f"{label} has no common positive standard error for {parameter}."
        model_sources = model_width_sources(
            CompositeModel.from_dict(source.canonical_model, allow_missing=True)
        )
        parameter_identities.append(model_sources.get(parameter, source.canonical_model))
        entries[source.batch_id] = shared_parameter_trend_entry(
            x=setpoints.pop(),
            shared={parameter: value},
            shared_uncertainties={parameter: error},
            parameter_sources=model_sources,
            member_results=members,
        )
        references[source.batch_id] = FitPublicationRef(source.batch_id, publication_id)

    if any(identity != parameter_identities[0] for identity in parameter_identities[1:]):
        return f"Selected Batch series use different model identities for {parameter}."
    ordered = dict(sorted(entries.items(), key=lambda pair: (pair[1]["x"], pair[0])))
    trend = build_trend_table(ordered, [parameter], "temperature")
    keys = range(-1_100_000_000, -1_100_000_000 - len(trend.rows), -1)
    return FitSeries(
        batch_id,
        sources[0].rep_type,
        label=f"{parameter} vs file setpoint",
        member_kind="trend",
        member_run_numbers=list(keys),
        order_key=trend.order_key,
        results_by_run={
            key: {
                "success": True,
                **result_provenance[row["key"]],
                "run_label": labels[row["key"]],
                "temperature": row["x"],
                "field": None,
                "parameters": {parameter: row[parameter]},
                "uncertainties": {parameter: row[f"{parameter}_err"]},
                "parameter_sources": row["parameter_sources"],
                "params_at_bound": row["params_at_bound"],
                "quality_flags": row["flags"],
            }
            for key, row in zip(keys, trend.rows, strict=True)
        },
        shared_trend_sources={
            key: references[row["key"]] for key, row in zip(keys, trend.rows, strict=True)
        },
    )


def fit_global_batch(
    groups: Mapping[str, Mapping[int, MuonDataset]],
    recipe: FitRecipe,
    *,
    shared_params: Sequence[str],
    axis: ScanAxis[int],
    batch_axis: ScanAxis[str],
    field_params: Sequence[str] = (),
    strategy: str = "joint",
) -> BatchOutcome:
    """:func:`fit_global` on every group, then its shared parameters against *batch_axis*.

    *groups* maps each member name to its runs; *axis* orders the runs within a
    group and *batch_axis* the groups. A row of the batch trend is one group:
    its fitted shared parameters, their errors, and every flag its runs raised.
    Raises :class:`ValueError` naming a group of fewer than two runs, as well
    as whatever :func:`fit_global` refuses.
    """
    small = [name for name, runs in groups.items() if len(runs) < 2]
    if small:
        raise ValueError(
            f"A simultaneous fit needs at least two runs per group; too few in {', '.join(small)}."
        )
    names = sorted(groups, key=lambda name: (batch_axis.values[name], name))
    outcomes = {
        name: fit_global(
            groups[name],
            recipe,
            shared_params=shared_params,
            axis=axis,
            field_params=field_params,
            strategy=strategy,
        )
        for name in names
    }
    free_params = [name for name in recipe.free_parameter_names() if name in shared_params]
    entries = {
        name: shared_parameter_trend_entry(
            x=batch_axis.values[name],
            shared=outcome.shared,
            shared_uncertainties=outcome.shared_uncertainties,
            parameter_sources=model_width_sources(recipe.model()),
            member_results=outcome.results,
        )
        for name, outcome in outcomes.items()
    }
    return BatchOutcome(
        expression=recipe.expression,
        free_params=free_params,
        groups=outcomes,
        trend=build_trend_table(entries, free_params, batch_axis.name),
        computation_revision=computation.COMPUTATION_REVISION,
    )


__all__ = [
    "BatchOutcome",
    "GlobalFitOutcome",
    "fit_global",
    "fit_global_batch",
    "shared_batch_parameters",
    "shared_batch_result_verified",
    "shared_parameter_series",
    "shared_parameter_trend_entry",
]
