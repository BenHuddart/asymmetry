"""Resolve a persisted fit-series recipe into coupled fitting inputs."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.parameters import (
    Parameter,
    ParameterSet,
    split_parameter_name,
)
from asymmetry.core.fitting.run_sets import group_runs, recorded_coordinates
from asymmetry.core.representation.series import PER_SET_TYPE, normalise_recipe

__all__ = ["RecipeEngineInputs", "build_recipe_engine_inputs"]


@dataclass(frozen=True)
class RecipeEngineInputs:
    """What a coupled fit engine takes for one series.

    ``global_params``/``local_params`` are the engine's partition; a Per set row
    is a local parameter that :attr:`local_param_groups` ties within a set. Fixed and
    File rows appear in neither, because a pinned parameter has no column —
    it reaches the engine only as a ``fixed=True`` entry of every run's
    :class:`~asymmetry.core.fitting.parameters.ParameterSet`. The two pinned lists are carried anyway so a caller
    can tell *why* a name is absent (the Batch tab reports the free-Global
    count to decide between the chained and the tied path).
    """

    global_params: list[str]
    local_params: list[str]
    fixed_params: list[str]
    file_params: list[str]
    #: ``{run number: ParameterSet}`` — seeds, limits and pins, per run.
    initial_params: dict[int, ParameterSet]
    t_min: float | None
    t_max: float | None
    set_params: list[str] = field(default_factory=list)
    #: ``{run number: set key}``; empty when no parameter is shared within sets.
    run_sets: dict[int, int] = field(default_factory=dict)
    #: The coordinate that defines the sets, and every run's values of the coordinates.
    set_axis: str = "run"
    coordinates: Mapping[int, Mapping[str, float | None]] = field(default_factory=dict)

    @property
    def local_param_groups(self) -> dict[str, dict[int, Hashable]] | None:
        """The per-set ties in the form that the coupled engines take."""
        return {name: dict(self.run_sets) for name in self.set_params} or None


def _bound(text: str, unbounded: float) -> float:
    """One limit as a float; an unparseable or blank limit means "no bound".

    A half-typed or empty limit is a
    real "unbounded on this side" case, not a reason to refuse the fit.
    """
    try:
        return float(text)
    except ValueError:
        return unbounded


def build_recipe_engine_inputs(
    recipe: Mapping[str, Any],
    model: CompositeModel,
    datasets: Sequence[MuonDataset],
    *,
    values_by_run: Mapping[int, Mapping[str, float]] | None = None,
    coordinates: Mapping[int, Mapping[str, float | None]] | None = None,
) -> RecipeEngineInputs:
    """Resolve *recipe* against *model* and *datasets* into engine inputs.

    Every model parameter gets a row from the recipe (a recipe is recorded from
    the same table that built the model, so a missing row is a corrupt pairing
    and raises rather than silently fitting a default). A File row is pinned to
    each dataset's own metadata value, so the same recipe gives run 1001 its
    field and run 1002 its own.

    *values_by_run* overrides the recipe's seed for the runs and names it
    carries; anything it omits keeps the recipe value. A File row's pinned
    value still wins over both — a measured quantity is not a seed.

    *coordinates* gives the values that define the recipe's sets of runs, such as
    logged temperatures; without it each dataset's own recorded values are used.
    """
    recipe = normalise_recipe(dict(recipe))
    rows = {str(row["name"]): row for row in recipe["parameters"]}

    global_params: list[str] = []
    local_params: list[str] = []
    set_params: list[str] = []
    fixed_params: list[str] = []
    file_params: list[str] = []
    for row in recipe["parameters"]:
        name = str(row["name"])
        role = str(row["type"])
        if role == "Global":
            global_params.append(name)
        elif role == "Local":
            local_params.append(name)
        elif role == PER_SET_TYPE:
            local_params.append(name)
            set_params.append(name)
        elif role == "File":
            file_params.append(name)
        else:  # Fixed — and anything unrecognised, as the Batch tab reads it
            fixed_params.append(name)
    pinned = set(fixed_params) | set(file_params)
    file_set = set(file_params)

    overrides = values_by_run or {}
    initial_params: dict[int, ParameterSet] = {}
    for dataset in datasets:
        run_number = int(dataset.run_number)
        run_values = overrides.get(run_number, {})
        params = ParameterSet()
        for pname in model.param_names:
            row = rows[pname]
            minimum, maximum = split_bounds_text(row["bounds"])
            value = float(run_values.get(pname, row["value"]))
            if pname in file_set:
                base_name, _index = split_parameter_name(pname)
                file_value = file_parameter_value(dataset, base_name)
                if file_value is not None:
                    value = file_value
            params.add(
                Parameter(
                    name=pname,
                    value=value,
                    min=_bound(minimum, -float("inf")),
                    max=_bound(maximum, float("inf")),
                    fixed=pname in pinned,
                )
            )
        initial_params[run_number] = params

    run_sets: dict[int, int] = {}
    if set_params:
        if coordinates is None:
            coordinates = {int(ds.run_number): recorded_coordinates(ds) for ds in datasets}
        run_sets = group_runs(
            recipe["sets"]["by"],
            recipe["sets"]["tolerance"],
            {run: coordinates[run] for run in initial_params},
            {int(ds.run_number): ds.run_label for ds in datasets},
        )

    window = recipe["fit_range"]
    return RecipeEngineInputs(
        global_params=global_params,
        local_params=local_params,
        fixed_params=fixed_params,
        file_params=file_params,
        initial_params=initial_params,
        t_min=window["min"],
        t_max=window["max"],
        set_params=set_params,
        run_sets=run_sets,
        set_axis=recipe["sets"]["by"] if set_params else "run",
        coordinates=coordinates or {},
    )


def file_parameter_value(
    dataset: MuonDataset | None,
    param_base_name: str,
) -> float | None:
    """Get the file-specific value for a parameter from dataset metadata.

    Returns the value in Gauss for field-like parameters, or None if not available.
    """
    if dataset is None:
        return None
    if param_base_name in {"field", "B_L"}:
        if dataset.run is not None:
            return float(dataset.run.field)
        # Fall back to dataset-level metadata (e.g. datasets without a Run object).
        raw = dataset.metadata.get("field")
        if raw is not None:
            try:
                return float(raw)
            except (TypeError, ValueError):
                pass
    return None


def split_bounds_text(text: object) -> tuple[str, str]:
    """Split a stored ``"<min>, <max>"`` bounds string into its two cell texts.

    The saved project shape and the tables' carried row state both describe a
    parameter's limits as one string; the Batch tab's tables show them as a Min
    and a Max cell. A string with no comma is read as a lower bound alone, which
    is what a half-typed cell means.
    """
    minimum, _, maximum = str(text).partition(",")
    return minimum.strip() or "-inf", maximum.strip() or "inf"
