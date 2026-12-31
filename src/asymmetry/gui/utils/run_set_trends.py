"""Trend a value shared within a set of runs as one observation, not one per run."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import replace

import numpy as np

from asymmetry.gui.utils.parameter_export_data import _coerce_abscissa, _FitRow, _x_param_name


def _sets(rows: Iterable[_FitRow]) -> list[list[_FitRow]]:
    sets: dict[int, list[_FitRow]] = {}
    for row in rows:
        if row.run_set is not None:
            sets.setdefault(row.run_set, []).append(row)
    return list(sets.values())


def share_derived(rows: Iterable[_FitRow], name: str, inputs: Collection[str]) -> None:
    """Mark derived *name* as shared in each set where its per-set inputs fix its value.

    A derived value that also depends on a per-run quantity differs within the set,
    and stays one observation per run.
    """
    for members in _sets(rows):
        first = members[0]
        shared = not first.set_parameters.isdisjoint(inputs) and all(
            np.isclose(
                column.get(name, np.nan),
                reference.get(name, np.nan),
                rtol=1e-9,
                atol=0.0,
                equal_nan=True,
            )
            for row in members
            for column, reference in ((row.values, first.values), (row.errors, first.errors))
        )
        for row in members:
            row.set_parameters = (
                row.set_parameters | {name} if shared else row.set_parameters - {name}
            )


def trend_rows(rows: Iterable[_FitRow], name: str | None) -> list[_FitRow]:
    """Reduce *rows* to one row per fitted value of *name*.

    Repeating a shared value for each run would count one measurement several times
    in a trend fit and understate its uncertainties by the root of the set's size.
    """
    single: list[_FitRow] = []
    shared: list[_FitRow] = []
    for row in rows:
        in_set = row.run_set is not None and name in row.set_parameters
        (shared if in_set else single).append(row)
    return single + [_merge(members) for members in _sets(shared)]


def _mean(values: Iterable[float]) -> float:
    """The mean of the finite *values*, or NaN when a set's runs have none."""
    finite = [value for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def _merge(members: Sequence[_FitRow]) -> _FitRow:
    """One row at the mean coordinates of a set's runs, leaving out excluded runs."""
    kept = [row for row in members if row.include_in_trend] or list(members)
    first = kept[0]
    if len(kept) == 1:
        return first
    values, errors = dict(first.values), dict(first.errors)
    for name in values.keys() - first.set_parameters:
        having = [row for row in kept if np.isfinite(row.values.get(name, np.nan))]
        values[name] = _mean(row.values[name] for row in having)
        errors[name] = (
            float(np.linalg.norm([row.errors.get(name, np.nan) for row in having]) / len(having))
            if having
            else float("nan")
        )
    return replace(
        first,
        run_label=" + ".join(row.run_label for row in kept),
        field=_mean(row.field for row in kept),
        temperature=_mean(row.temperature for row in kept),
        mean_run=float(np.mean([row.run_coordinate for row in kept])),
        custom_values={
            key: str(_mean(_coerce_abscissa(row.custom_values.get(key, "")) for row in kept))
            for key in first.custom_values
        },
        values=values,
        errors=errors,
        covariance=None,
        combined_from=None,
        quality_flags=sorted({flag for row in kept for flag in row.quality_flags}),
        warnings=list(dict.fromkeys(text for row in kept for text in row.warnings)),
        set_members=tuple(kept),
    )


def plot_file_rows(rows: Sequence[_FitRow], x_key: str) -> list[_FitRow]:
    """Rows for a plot's data file, whose columns all share one abscissa.

    A run's row leaves its set's shared values blank, and an added row holds them at
    the set's mean coordinates. A shared parameter that is itself the x-axis stays.
    """
    x_name = _x_param_name(x_key)
    out: list[_FitRow] = []
    for row in rows:
        hidden = row.set_parameters - {x_name} if row.run_set is not None else frozenset()
        out.append(
            replace(
                row,
                values={k: v for k, v in row.values.items() if k not in hidden},
                errors={k: v for k, v in row.errors.items() if k not in hidden},
            )
            if hidden
            else row
        )
    for members in _sets(rows):
        merged = _merge(members)
        shown = merged.set_parameters | {x_name}
        if merged.set_parameters:
            out.append(
                replace(
                    merged,
                    values={k: v for k, v in merged.values.items() if k in shown},
                    errors={k: v for k, v in merged.errors.items() if k in shown},
                    chi_squared=None,
                    reduced_chi_squared=None,
                    quality_flags=[],
                    warnings=[],
                )
            )
    return out


def set_comments(rows: Sequence[_FitRow]) -> Iterable[str]:
    """Say which rows of a per-run table repeat one shared value."""
    names = sorted({name for row in rows for name in row.set_parameters & row.values.keys()})
    if names:
        sets = "; ".join(" + ".join(row.identity for row in members) for members in _sets(rows))
        yield f"# One value per set of runs for {', '.join(names)}: {sets}\n"
