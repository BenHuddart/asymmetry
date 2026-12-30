"""Synthetic multi-period runs whose periods are distinguishable by their counts."""

from __future__ import annotations

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.models import MODELS
from asymmetry.core.io.periods import encode_period_run_number
from asymmetry.core.simulate import (
    PeriodSpec,
    build_builtin_template,
    reduce_run_to_dataset,
    simulate_run,
    simulate_two_period_run,
)

_RELAXATION = MODELS["ExponentialRelaxation"].function


def _period(rate: float) -> PeriodSpec:
    return PeriodSpec(_RELAXATION, {"A0": 20.0, "Lambda": rate, "baseline": 0.2})


def two_period_run(run_number: int, *, field: float = 100.0) -> MuonDataset:
    """A combined run with a fast-relaxing Red period and a slow-relaxing Green one."""
    template = build_builtin_template("ideal_pulsed_fb")
    template.metadata.update(temperature=290.0, field=field)
    run = simulate_two_period_run(
        template,
        [_period(0.9), _period(0.1)],
        total_events=2e5,
        seed=run_number,
        run_number=run_number,
        title=f"Two periods {run_number}",
    )
    # An acquired run's label is its number; only simulated ones are marked.
    run.metadata["run_label"] = str(run_number)
    return reduce_run_to_dataset(run)


def multi_period_runs(run_number: int, *, periods: int) -> list[MuonDataset]:
    """One dataset per acquired period, as a loader returns a file with 3+ periods."""
    template = build_builtin_template("ideal_pulsed_fb")
    datasets = []
    for period in range(1, periods + 1):
        spec = _period(0.2 * period)
        run = simulate_run(
            template,
            spec.model,
            spec.parameters,
            total_events=1e5,
            seed=run_number + period,
            run_number=encode_period_run_number(run_number, period),
        )
        run.metadata.update(
            source_run_number=run_number,
            period_number=period,
            period_count=periods,
            run_label=f"{run_number}/{period}",
        )
        datasets.append(reduce_run_to_dataset(run))
    return datasets
