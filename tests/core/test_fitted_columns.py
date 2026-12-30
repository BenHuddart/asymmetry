"""A series fit is charged for the parameters it varied, not for the roles it named."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from asymmetry.core.fitting.global_search.parameter_count import (
    fewest_columns,
    fitted_columns,
    free_names_by_run,
    names_held_on_every_run,
)
from asymmetry.core.fitting.global_search.surrogate import (
    OrderedCollapse,
    RunEstimate,
    surrogate_ic,
)
from asymmetry.core.fitting.information_criteria import SelectionMetric
from asymmetry.core.fitting.parameters import AffineTie, Parameter, ParameterSet

NAMES = ("A", "rate", "field")
#: Runs 1 and 2 hold the field at the magnet's setting; run 3 records none and fits it.
MIXED = {1: {"A", "rate"}, 2: {"A", "rate"}, 3: {"A", "rate", "field"}}


@pytest.mark.parametrize(
    ("free_by_run", "shared", "exemptions", "columns"),
    [
        ({run: set(NAMES) for run in (1, 2, 3)}, NAMES, {}, 3),
        ({run: set(NAMES) for run in (1, 2, 3)}, (), {}, 9),
        ({run: {"A", "rate"} for run in (1, 2, 3)}, NAMES, {}, 2),
        ({run: {"A", "rate"} for run in (1, 2, 3)}, ("A", "rate"), {}, 2),
        ({run: {"A", "rate"} for run in (1, 2, 3)}, (), {}, 6),
        (MIXED, NAMES, {}, 3),
        (MIXED, ("A", "rate"), {}, 3),
        (MIXED, ("A", "field"), {}, 5),
        (MIXED, NAMES, {"A": (2,)}, 4),
        # Every run that fits the shared field is exempt, so nothing shares it.
        (MIXED, NAMES, {"field": (3,)}, 3),
    ],
)
def test_only_free_parameters_are_columns(free_by_run, shared, exemptions, columns) -> None:
    local = [name for name in NAMES if name not in shared]
    assert fitted_columns(free_by_run, shared, local, exemptions=exemptions).total == columns


def test_fixed_and_constrained_parameters_are_not_free() -> None:
    parameters = ParameterSet(
        [
            Parameter("free", 1.0),
            Parameter("fixed", 1.0, fixed=True),
            Parameter("expression", 1.0, expr="2 * free"),
            Parameter("tied", 1.0, tie=AffineTie("free", 2.0)),
            Parameter("leader", 1.0, link_group=1),
            Parameter("follower", 1.0, link_group=1),
        ]
    )
    assert free_names_by_run({4: parameters}) == {4: {"free", "leader"}}


def test_a_name_is_held_only_when_no_run_fits_it() -> None:
    def run(fixed: str) -> ParameterSet:
        return ParameterSet([Parameter(name, 1.0, fixed=name in fixed) for name in "abc"])

    assert names_held_on_every_run(("a", "b", "c"), {1: run("ab"), 2: run("bc")}) == ("b",)


def test_the_layer_bound_never_exceeds_an_assignment_it_covers() -> None:
    free_by_run = {**MIXED, 4: {"A"}}
    bounds = [fewest_columns(NAMES, free_by_run, local_count=size) for size in range(4)]
    assert bounds == sorted(bounds)
    for size, bound in enumerate(bounds):
        assert bound == min(
            fitted_columns(
                free_by_run, [name for name in NAMES if name not in local], local, exemptions={}
            ).total
            for local in itertools.combinations(NAMES, size)
        )


def _series() -> list[RunEstimate]:
    """Four runs whose shared values cost nothing, so scores differ by penalty alone."""
    return [
        RunEstimate(
            run_number=run,
            names=NAMES,
            values=np.ones(3),
            covariance=np.eye(3),
            uncertainties=np.ones(3),
            at_bound=frozenset(),
            chi_squared=100.0,
            n_points=points,
            held=frozenset({"field"} if run < 3 else ()),
        )
        for run, points in enumerate((90, 110, 130, 150), start=1)
    ]


def test_search_estimates_charge_a_run_only_for_what_it_fits() -> None:
    estimates = _series()
    collapse = OrderedCollapse(estimates, NAMES)
    free_by_run = {
        estimate.run_number: set(estimate.names) - estimate.held for estimate in estimates
    }
    for start, stop in itertools.combinations(range(5), 2):
        window = estimates[start:stop]
        points = sum(estimate.n_points for estimate in window)
        partition_scores = []
        for size in range(4):
            for shared in itertools.combinations(NAMES, size):
                columns = fitted_columns(
                    {estimate.run_number: free_by_run[estimate.run_number] for estimate in window},
                    shared,
                    [name for name in NAMES if name not in shared],
                    exemptions={},
                )
                chi_squared = 100.0 * len(window)
                expected = chi_squared + columns.total * math.log(points)
                assert surrogate_ic(window, shared, SelectionMetric.BIC) == pytest.approx(expected)
                assert collapse.surrogate_ic(
                    start, stop, shared, SelectionMetric.BIC
                ) == pytest.approx(expected)
                own = sum(
                    columns.own_by_run[estimate.run_number] * math.log(estimate.n_points)
                    for estimate in window
                )
                score = collapse.partition_ic(start, stop, shared)
                assert score == pytest.approx(chi_squared + columns.shared * math.log(points) + own)
                partition_scores.append(score)
        assert collapse.lower_bound_partition_ic(start, stop) <= min(partition_scores) + 1e-9
