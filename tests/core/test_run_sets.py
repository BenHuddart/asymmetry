"""Sharing a fitted value within sets of runs that have a coordinate in common."""

import numpy as np
import pytest

from asymmetry.core.data.dataset import MuonDataset, Run
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.engine import FitEngine
from asymmetry.core.fitting.recipe_inputs import build_recipe_engine_inputs
from asymmetry.core.fitting.run_sets import fit_run_sets, group_runs
from asymmetry.core.representation.series import normalise_recipe

MODEL = CompositeModel.from_expression("Exponential")
AMPLITUDE, RATE = MODEL.param_names


def _sets(by, tolerance, values):
    keys = group_runs(by, tolerance, {run: {by: value} for run, value in values.items()})
    return [sorted(run for run in keys if keys[run] == key) for key in dict.fromkeys(keys.values())]


@pytest.mark.parametrize(
    ("values", "tolerance", "expected"),
    [
        # A logged 5 K and 10 K pair, each drifting by about 0.1 K.
        ({1: 5.02, 2: 4.91, 3: 10.04, 4: 9.88}, 0.5, [[1, 2], [3, 4]]),
        # The tolerance limits the whole spread, so a slow drift cannot chain into one set.
        ({1: 5.0, 2: 5.4, 3: 5.8, 4: 6.2}, 0.5, [[1, 2], [3, 4]]),
        # A spread equal to the tolerance is inside it, whatever the binary rounding.
        ({1: 0.1, 2: 0.4}, 0.3, [[1, 2]]),
        ({1: 5.0, 2: 5.0, 3: 5.01}, 0.0, [[1, 2], [3]]),
    ],
)
def test_runs_group_when_their_whole_spread_is_within_the_tolerance(values, tolerance, expected):
    assert sorted(_sets("temperature", tolerance, values)) == expected


def test_periods_group_under_the_run_they_were_cut_from():
    keys = group_runs("run", 0.0, {-11: {"recorded_run": 7}, -12: {"recorded_run": 7}, 8: {}})
    assert keys[-11] == keys[-12] != keys[8]


def test_a_run_without_the_coordinate_is_named():
    with pytest.raises(ValueError, match="Run 2/Red has no recorded temperature"):
        group_runs(
            "temperature", 0.5, {1: {"temperature": 5.0}, 2: {"temperature": None}}, {2: "2/Red"}
        )


def test_an_unknown_coordinate_or_negative_tolerance_is_refused():
    with pytest.raises(ValueError, match="pressure"):
        group_runs("pressure", 0.0, {})
    with pytest.raises(ValueError, match="tolerance"):
        group_runs("field", -1.0, {1: {"field": 1.0}})


def _dataset(run, temperature, rate, amplitude, seed):
    time = np.linspace(0.05, 8.0, 160)
    error = np.full(time.size, 0.2)
    noise = np.random.default_rng(seed).normal(0.0, 0.2, time.size)
    return MuonDataset(
        time=time,
        asymmetry=amplitude * np.exp(-rate * time) + noise,
        error=error,
        metadata={"run_number": run, "temperature": temperature, "field": 0.0},
        run=Run(run_number=run, histograms=[], metadata={"temperature": temperature}),
    )


DATASETS = [
    _dataset(1, 5.02, 0.3, 20.0, 1),
    _dataset(2, 4.95, 0.9, 20.0, 2),
    _dataset(3, 10.0, 0.4, 14.0, 3),
    _dataset(4, 9.9, 1.1, 14.0, 4),
]


def _recipe(amplitude="Per set", rate="Local"):
    return {
        "parameters": [
            {"name": AMPLITUDE, "value": 17.0, "type": amplitude, "bounds": "0, 100"},
            {"name": RATE, "value": 0.5, "type": rate, "bounds": "0, 10"},
        ],
        "sets": {"by": "temperature", "tolerance": 0.5},
    }


def _fit(recipe):
    inputs = build_recipe_engine_inputs(recipe, MODEL, DATASETS)
    fitted = fit_run_sets(FitEngine(), DATASETS, MODEL.function, inputs)
    return fitted.results, fitted.fitted_global


def test_each_set_matches_a_separate_fit_of_its_runs():
    results, _ = _fit(_recipe())
    for pair in (DATASETS[:2], DATASETS[2:]):
        inputs = build_recipe_engine_inputs(_recipe(amplitude="Global"), MODEL, pair)
        alone, _ = FitEngine().global_fit(
            pair, MODEL.function, [AMPLITUDE], [RATE], inputs.initial_params
        )
        for dataset in pair:
            run = dataset.run_number
            for name in (AMPLITUDE, RATE):
                assert results[run].parameters[name].value == pytest.approx(
                    alone[run].parameters[name].value, rel=1e-4
                )
                assert results[run].uncertainties[name] == pytest.approx(
                    alone[run].uncertainties[name], rel=1e-2
                )
    first, second, third, _ = (results[d.run_number].parameters[AMPLITUDE].value for d in DATASETS)
    assert first == second != third


def test_a_global_parameter_couples_the_sets():
    results, fitted_global = _fit(_recipe(rate="Global"))
    rates = {results[d.run_number].parameters[RATE].value for d in DATASETS}
    assert rates == {fitted_global[RATE].value}
    amplitudes = [results[d.run_number].parameters[AMPLITUDE].value for d in DATASETS]
    assert amplitudes[0] == amplitudes[1] != amplitudes[2] == amplitudes[3]


def test_progress_counts_runs_as_each_set_finishes():
    seen = []
    inputs = build_recipe_engine_inputs(_recipe(), MODEL, DATASETS)
    fit_run_sets(
        FitEngine(),
        DATASETS,
        MODEL.function,
        inputs,
        progress_callback=lambda done, total: seen.append((done, total)),
    )
    assert seen == [(2, 4), (4, 4)]


def test_given_coordinates_replace_the_recorded_ones():
    shown = {n: {"temperature": value} for n, value in zip((1, 2, 3, 4), (1.0, 2.0, 2.0, 1.0))}
    inputs = build_recipe_engine_inputs(_recipe(), MODEL, DATASETS, coordinates=shown)
    assert inputs.run_sets[1] == inputs.run_sets[4] != inputs.run_sets[2] == inputs.run_sets[3]


def test_only_a_recipe_that_shares_within_sets_records_how():
    assert normalise_recipe(_recipe())["sets"] == {"by": "temperature", "tolerance": 0.5}
    assert normalise_recipe(_recipe(amplitude="Local"))["sets"] is None
    assert normalise_recipe(None)["sets"] is None


PRECESSION = CompositeModel.from_expression("Oscillatory")


def _precession_runs():
    """Two fields at each of six temperatures, swept up then down, with a slowly falling frequency."""
    time = np.linspace(0.05, 8.0, 400)
    datasets = []
    for step in range(6):
        for slot in range(2):
            high_field = (slot + step) % 2
            run = 10 * step + slot
            frequency = (3.0 if high_field else 2.0) - 0.04 * step
            noise = np.random.default_rng(run).normal(0.0, 0.2, time.size)
            metadata = {
                "run_number": run,
                "temperature": 5.0 + 5.0 * step + 0.1 * slot,
                "field": 200.0 if high_field else 100.0,
            }
            datasets.append(
                MuonDataset(
                    time=time,
                    asymmetry=20.0 * np.cos(2 * np.pi * frequency * time) + noise,
                    error=np.full(time.size, 0.2),
                    metadata=metadata,
                    run=Run(run_number=run, histograms=[], metadata=metadata),
                )
            )
    return datasets


def _expected_frequency(dataset):
    return (3.0 if dataset.field > 150 else 2.0) - 0.04 * (dataset.run_number // 10)


def _fit_precession(datasets, seeding, engine=None):
    """Fit with per-run seeds that are near the frequencies of the first set only."""
    amplitude, frequency, phase = PRECESSION.param_names
    recipe = {
        "parameters": [
            {"name": amplitude, "value": 18.0, "type": "Per set", "bounds": "0, 100"},
            {"name": frequency, "value": 0.0, "type": "Local", "bounds": "0, 20"},
            {"name": phase, "value": 0.0, "type": "Fixed", "bounds": "-inf, inf"},
        ],
        "sets": {"by": "temperature", "tolerance": 0.5},
    }
    start = {ds.run_number: {frequency: 3.0 if ds.field > 150 else 2.0} for ds in datasets}
    fitted = fit_run_sets(
        engine or FitEngine(),
        datasets,
        PRECESSION.function,
        build_recipe_engine_inputs(recipe, PRECESSION, datasets, values_by_run=start),
        seeding=seeding,
        amplitude_param=amplitude,
        frequency_param=frequency,
    )
    followed = all(
        abs(fitted.results[ds.run_number].parameters[frequency].value - _expected_frequency(ds))
        < 0.02
        for ds in datasets
    )
    return fitted, followed


@pytest.mark.parametrize("seeding", ["chain", "auto", "as_provided"])
def test_seeding_applies_from_set_to_set(seeding):
    fitted, followed = _fit_precession(_precession_runs(), seeding)
    assert fitted.seeding_used == ("as_provided" if seeding == "as_provided" else "chain")
    assert followed == (seeding != "as_provided")


def test_a_set_that_leaves_the_trend_is_refitted_from_it():
    frequency = PRECESSION.param_names[1]

    class MisledEngine(FitEngine):
        """Start the first attempt at the fourth set far from its frequencies."""

        calls = 0

        def global_fit(self, datasets, model_fn, global_params, local_params, seeds, **kwargs):
            self.calls += 1
            if self.calls == 4:
                for params in seeds.values():
                    params[frequency].value = 12.0
            return super().global_fit(
                datasets, model_fn, global_params, local_params, seeds, **kwargs
            )

    fitted, followed = _fit_precession(_precession_runs(), "chain", MisledEngine())
    assert sorted(fitted.reseeded_runs) == [30, 31]
    assert followed
    assert "spurious_reseeded" in fitted.member_quality[30].quality_flags
