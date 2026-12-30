"""The Global Fit Wizard ranks a series fit by the parameters it actually varied."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace

import pytest

from asymmetry.core.fitting.global_fit_wizard import (
    GlobalCandidateAssessment,
    GlobalFitWizardRecommendation,
    build_global_fit_wizard_recommendation,
    deserialize_global_fit_wizard_recommendation,
    merge_global_fit_wizard_recommendations,
    rerank_global_fit_wizard_recommendation,
    serialize_global_fit_wizard_recommendation,
)
from asymmetry.core.fitting.global_search.form_roles import file_role_warnings, form_roles
from asymmetry.core.fitting.global_search.trend_objective import SelectionObjective
from asymmetry.core.fitting.information_criteria import SelectionMetric
from tests.core.test_wizard_fixed_parameters import lf_scan

pytestmark = pytest.mark.integration

FIELDS_G = (5.0, 10.0, 20.0, 30.0, 40.0, 60.0)
HOP_RATES_PER_US = (0.18, 0.188, 0.196, 0.204, 0.212, 0.22)


def _optimised(datasets, objective=SelectionObjective.STATISTICAL) -> GlobalFitWizardRecommendation:
    return build_global_fit_wizard_recommendation(
        datasets,
        selected_template_keys=("dynamic_gkt_constant",),
        objective=objective,
        metric=SelectionMetric.AICC,
    )


@pytest.fixture(scope="module")
def lf_recommendation() -> GlobalFitWizardRecommendation:
    """Hop rate rising slowly along a longitudinal-field scan at recorded fields."""
    return _optimised(lf_scan(FIELDS_G, hop_rates=HOP_RATES_PER_US, seed=1))


def _scores(assessment: GlobalCandidateAssessment, k: int) -> dict[SelectionMetric, float]:
    """The published formulas, from the fits' χ² and a given parameter count."""
    chi2 = math.fsum(result.chi_squared for result in assessment.fit_results_by_run.values())
    n = assessment.sample_count
    return {
        SelectionMetric.AIC: chi2 + 2 * k,
        SelectionMetric.AICC: chi2 + 2 * k + 2 * k * (k + 1) / (n - k - 1),
        SelectionMetric.BIC: chi2 + k * math.log(n),
    }


def test_a_recorded_field_costs_no_parameter(lf_recommendation) -> None:
    runs = len(FIELDS_G)
    for row in lf_recommendation.optimized_assessments():
        local = set(row.local_param_names) - {"B_L"}
        count = (4 - len(local)) + len(local) * runs
        assert row.parameter_count == count
        for metric, score in _scores(row, count).items():
            assert row.metric_value(metric) == pytest.approx(score, abs=1e-9)


def test_a_recorded_field_is_not_searched_as_a_role(lf_recommendation) -> None:
    """Sharing a held field, or not, is the same fit and must not be offered as a choice."""
    rows = lf_recommendation.optimized_assessments()
    assert rows
    for row in rows:
        assert "B_L" not in (*row.global_param_names, *row.local_param_names)


def test_a_field_held_at_each_runs_value_is_applied_from_the_file(lf_recommendation) -> None:
    row = lf_recommendation.recommended_assessment
    datasets = lf_scan(FIELDS_G)
    assert row.fixed_param_names == ("B_L",)
    assert file_role_warnings(row, datasets) == []
    assert form_roles(row, datasets) == {
        "A_1": "Global",
        "Delta": "Global",
        "nu": "Local",
        "B_L": "File",
        "A_bg": "Global",
    }


def test_a_scan_at_one_recorded_field_is_applied_from_the_file(lf_recommendation) -> None:
    """Fixed would hold a run added later at this scan's field instead of its own."""
    row = lf_recommendation.recommended_assessment
    one_run = replace(row, fit_results_by_run={3: row.fit_results_by_run[3]})
    held_g = FIELDS_G[2]
    for recorded_g, role in ((held_g, "File"), (-held_g, "File"), (held_g + 10.0, "Fixed")):
        dataset = lf_scan(FIELDS_G)[2]
        dataset.metadata["field"] = recorded_g
        assert form_roles(one_run, [dataset])["B_L"] == role


def test_applying_warns_when_a_runs_file_disagrees_with_the_fitted_field(
    lf_recommendation,
) -> None:
    datasets = lf_scan(FIELDS_G)
    datasets[0].metadata["field"] = 12.0
    assert file_role_warnings(lf_recommendation.recommended_assessment, datasets) == [
        "Run 1: this fit held B_L at 5 G, but File uses the recorded 12 G. "
        "A new fit in the global fit tab will differ."
    ]


def test_a_field_fitted_on_some_runs_costs_only_those_runs() -> None:
    datasets = lf_scan((0.0, 0.0, 20.0, 30.0))
    for dataset in datasets:
        # Without a direction only a zero field is known to be longitudinal.
        del dataset.metadata["field_direction"]
    rows = _optimised(datasets).optimized_assessments()
    assert {"shared", "local"} <= {
        "shared" if "B_L" in row.global_param_names else "local" for row in rows
    }
    for row in rows:
        shared = len(row.global_param_names)
        local = set(row.local_param_names)
        assert row.parameter_count == shared + 4 * len(local - {"B_L"}) + 2 * ("B_L" in local)


@pytest.fixture
def saved_by_role(lf_recommendation) -> dict:
    """What a release that charged for held fields wrote: B_L a role, and no count."""
    payload = deepcopy(serialize_global_fit_wizard_recommendation(lf_recommendation))
    payload["analysis_payload_version"] = 1
    payload["computation_revision"] = "27"
    for row in payload["assessments"]:
        del row["parameter_count"]
        if not row["prescreen_only"]:
            row["fixed_param_names"].remove("B_L")
            row["local_param_names"].append("B_L")
    return payload


@pytest.mark.parametrize("metric", list(SelectionMetric))
def test_a_saved_ranking_keeps_its_count_under_every_metric(saved_by_role, metric) -> None:
    before = deepcopy(saved_by_role)
    restored = deserialize_global_fit_wizard_recommendation(saved_by_role)
    assert saved_by_role == before
    # The count is taken from the old file once; saving again keeps it.
    for recommendation in (
        restored,
        deserialize_global_fit_wizard_recommendation(
            serialize_global_fit_wizard_recommendation(restored)
        ),
    ):
        ranked = rerank_global_fit_wizard_recommendation(recommendation, metric)
        assert ranked.computation_revision == "27"
        for row in ranked.optimized_assessments():
            local = len(row.local_param_names)
            count = 5 - local + local * len(FIELDS_G)
            assert row.parameter_count == count
            assert row.metric_value(metric) == pytest.approx(_scores(row, count)[metric], abs=1e-9)


def test_a_new_ranking_survives_saving(lf_recommendation) -> None:
    restored = deserialize_global_fit_wizard_recommendation(
        serialize_global_fit_wizard_recommendation(lf_recommendation)
    )
    assert [row.parameter_count for row in restored.assessments] == [
        row.parameter_count for row in lf_recommendation.assessments
    ]
    assert restored.recommended_key == lf_recommendation.recommended_key


def test_old_and_new_counts_are_never_ranked_together(lf_recommendation, saved_by_role) -> None:
    saved = deserialize_global_fit_wizard_recommendation(saved_by_role)
    merged = merge_global_fit_wizard_recommendations(saved, lf_recommendation)
    assert [row.parameter_count for row in merged.optimized_assessments()] == [
        row.parameter_count for row in lf_recommendation.optimized_assessments()
    ]
