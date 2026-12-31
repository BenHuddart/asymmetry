"""Synthetic field scans at drifting temperatures for the Per set documentation."""

import numpy as np

from asymmetry.core.fitting.composite import CompositeModel

from .archetypes import MuonDataset, _poisson_errors, _time_axis


def make_temperature_field_grid(seed: int = 90) -> list[MuonDataset]:
    """Twelve exponential runs: three fields at each of four drifting temperatures.

    The amplitude depends on temperature alone and the rate also on field, so
    runs of one temperature can share an amplitude. Round numbers, not a material.
    """
    rng = np.random.default_rng(seed)
    model = CompositeModel(["Exponential"])
    time = _time_axis()
    datasets = []
    for index in range(12):
        step, repeat = divmod(index, 3)
        field = (0.0, 100.0, 1000.0)[repeat]
        clean = model.function(
            time, A_1=22.0 - 2.0 * step, Lambda=(1.2 - 0.2 * step) / (1 + repeat)
        )
        error = _poisson_errors(clean, counts_per_bin=5.0e3)
        datasets.append(
            MuonDataset(
                time=time,
                asymmetry=clean + rng.normal(0.0, error),
                error=error,
                metadata={
                    "run_number": 7201 + index,
                    "title": f"Synthetic field scan {field:g} G",
                    "temperature": 10.0 * (step + 1) + 0.12 * repeat,
                    "field": field,
                },
            )
        )
    return datasets
