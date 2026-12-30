"""How many parameters a series fit actually varied: the *k* of its information criteria.

A role (shared or local) names a parameter; it does not say that the parameter
was free. An applied field taken from a run's metadata is held at the magnet's
setting, so it costs no degree of freedom on that run whatever its role.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from asymmetry.core.fitting.parameters import ParameterSet


def free_names_by_run(parameters_by_run: Mapping[int, ParameterSet]) -> dict[int, frozenset[str]]:
    """The names each run varied: not fixed, not an expression, not a link follower."""
    return {
        run: frozenset(parameter.name for parameter in parameters.free_parameters)
        for run, parameters in parameters_by_run.items()
    }


def names_held_on_every_run(
    names: Sequence[str], parameters_by_run: Mapping[int, ParameterSet]
) -> tuple[str, ...]:
    """The ``names`` that are fixed on every run of the series, in order."""
    return tuple(
        name
        for name in names
        if all(parameters[name].fixed for parameters in parameters_by_run.values())
    )


@dataclass(frozen=True)
class FittedColumns:
    """The columns one role assignment fits: series-wide ones, and how many each run owns."""

    shared: int
    own_by_run: Mapping[int, int]

    @property
    def total(self) -> int:
        return self.shared + sum(self.own_by_run.values())


def fitted_columns(
    free_by_run: Mapping[int, Collection[str]],
    shared_names: Sequence[str],
    local_names: Sequence[str],
    *,
    exemptions: Mapping[str, Collection[int]],
) -> FittedColumns:
    """Count the free columns of an assignment.

    A shared parameter is one column if any run that shares it leaves it free.
    A local one, and a shared one on a run in ``exemptions``, is a column of each
    run that leaves it free.
    """
    return FittedColumns(
        shared=sum(
            any(
                name in free
                for run, free in free_by_run.items()
                if run not in exemptions.get(name, ())
            )
            for name in shared_names
        ),
        own_by_run={
            run: sum(name in free for name in local_names)
            + sum(name in free and run in runs for name, runs in exemptions.items())
            for run, free in free_by_run.items()
        },
    )


def fewest_columns(
    names: Sequence[str], free_by_run: Mapping[int, Collection[str]], *, local_count: int
) -> int:
    """The smallest column count of any assignment that makes ``local_count`` names local.

    Making a name local adds one column for every run beyond the first that
    leaves it free, so the count never falls as ``local_count`` grows. With a χ²
    floor it therefore bounds every assignment at or above that layer.
    """
    free_runs = [sum(name in free for free in free_by_run.values()) for name in names]
    added_by_localising = sorted(max(count - 1, 0) for count in free_runs)
    return sum(count > 0 for count in free_runs) + sum(added_by_localising[:local_count])
