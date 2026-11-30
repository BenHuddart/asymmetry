"""Conditional pull refits of the loader's first asymmetry curve."""

import json
from dataclasses import replace

import numpy as np
import pytest

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.engine import FitEngine
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.io.periods import combine_mapped_periods, select_period
from asymmetry.core.io.quick_asymmetry import quick_asymmetry
from asymmetry.core.pull_diagnostic import run_pull_request
from asymmetry.core.pull_refit import PullFitInput
from asymmetry.core.pull_request import PullRequest
from asymmetry.core.transform.preparation import histogram_observation
from tests.core.test_binning_entry_points import _run
from tests.io.test_period_mapping import _four_periods


@pytest.mark.parametrize("t0, crop", [(0, None), (3, (9, 10)), (19, (20, 22))])
def test_pull_refit_accepts_quick_fb_asymmetry(t0, crop):
    forward = 1000 * np.tile([120, 124, 113, 121], 64)
    backward = 1000 * np.tile([81, 78, 85, 79], 64)
    forward[:t0] = backward[:t0] = 0
    first_good = t0 + 1
    run = _run(forward, backward)
    run.histograms = [
        replace(hist, t0_bin=t0, good_bin_start=first_good) for hist in run.histograms
    ]
    quick = quick_asymmetry(run.histograms, run.grouping)
    run.grouping.update(quick.acquired_grouping(run.histograms))
    window = quick.window.slice
    dataset = MuonDataset(
        time=quick.time[window],
        asymmetry=quick.asymmetry[window],
        error=quick.error[window],
        run=run,
        histogram_observation=histogram_observation(run),
        effective_recipe=quick.effective_recipe,
        ratio_validity=quick.ratio_validity.select(window),
    )
    first, last = crop or (first_good, len(forward) - 1)
    if crop is not None:
        dataset = dataset.time_range(
            dataset.time[first - first_good], dataset.time[last - first_good]
        )
    expected_bins = np.arange(first, last + 1) - t0
    assert dataset.n_points == expected_bins.size

    model = CompositeModel(["Constant"])
    parameters = ParameterSet([Parameter("A_bg", 15)])
    captured = PullFitInput.capture(model, parameters, dataset, {})
    result = FitEngine().fit(dataset, model.function, parameters)
    assert result.success, result.message
    assert captured.unavailable_reason() is None
    request, refit = captured.complete(result)
    config = request.to_dict()
    assert config["source_context"]["effective_recipe"]["operation"] == "quick_fb_asymmetry"
    attribution = config["refit"]["source_fit_input_attribution"]
    assert (attribution["min"], attribution["max"]) == (dataset.time[0], dataset.time[-1])
    assert result.observation_report.used == expected_bins.size

    transformed = replace(
        dataset, effective_recipe=dataset.effective_recipe.with_facts(operation="rotate_transverse")
    )
    refusal = PullFitInput.capture(model, parameters, transformed, {}).unavailable_reason()
    assert refusal == (
        "Pull Diagnostic requires an ordinary laboratory-frame F/B observation, "
        "not transformed data."
    )

    short_request = PullRequest.from_dict(config | {"n_seeds": 3, "seed_start": 71})

    def check_replica(replica, cancelled):
        assert replica.n_points == dataset.n_points
        recipe = replica.effective_recipe.to_dict()["periods"]["red"]
        edges = np.asarray(recipe["aligned_bin_edges"]) - recipe["alignment"]["common_t0_bin"]
        np.testing.assert_array_equal(edges[:-1], expected_bins)
        np.testing.assert_array_equal(edges[1:], expected_bins + 1)
        outcome = refit(replica, cancelled)
        report = json.loads(outcome.refit_provenance_json)["observation_report"]
        assert report == result.observation_report.to_dict()
        return outcome

    distribution = run_pull_request(short_request, model, check_replica)
    assert [attempt.seed for attempt in distribution.attempts] == [71, 72, 73]
    assert distribution.n_usable == 3, distribution.verdict()


def test_pull_refit_refuses_quick_fb_asymmetry_of_mapped_periods():
    mapped = combine_mapped_periods(_four_periods(), {1: "red", 3: "red", 2: "green", 4: "ignore"})
    dataset = select_period(mapped, 1)
    assert dataset.effective_recipe.to_dict()["operation"] == "quick_fb_asymmetry"
    model = CompositeModel(["Constant"])
    parameters = ParameterSet([Parameter("A_bg", 15)])
    captured = PullFitInput.capture(model, parameters, dataset, {})
    result = FitEngine().fit(dataset, model.function, parameters)
    assert result.success, result.message
    with pytest.raises(ValueError, match="one uncombined detector acquisition") as exc:
        captured.complete(result)
    assert captured.unavailable_reason() == str(exc.value)
