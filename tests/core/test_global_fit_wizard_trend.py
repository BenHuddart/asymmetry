"""The Global Fit Wizard under the trend objective (plan D1, D7–D9, D13–D14, D17).

The series are the sharing ladder's own (``tests/core/sharing_series.py``), run
through the whole wizard: all-local fits, the template band, one ladder per
competing template, and the recommendation.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from asymmetry.core.fitting.fit_wizard import CandidateTemplate, SelectionMetric
from asymmetry.core.fitting.global_fit_wizard import (
    GlobalFitWizardRecommendation,
    build_global_fit_wizard_recommendation,
    deserialize_global_fit_wizard_recommendation,
    merge_global_fit_wizard_recommendations,
    rerank_global_fit_wizard_recommendation,
    serialize_global_fit_wizard_recommendation,
)
from asymmetry.core.fitting.global_search.trend_objective import (
    RESIDUAL_CLUSTER_WARNING,
    TEMPLATE_BAND,
    TREND_TIE,
    RungFinding,
    SelectionObjective,
    cost_text,
    summarise_rungs,
    templates_within_band,
    trend_contenders,
    trend_recommendation,
)
from asymmetry.core.fitting.global_search.trend_search import (
    _LadderTask,
    _lines_vanish,
    _prescreen_fits_for_ladder,
    _run_ladder_task,
)
from asymmetry.core.fitting.model_comparison import ParameterRole
from asymmetry.core.fitting.trend_quality import CandidateTrend, TraceQuality
from tests.core.sharing_series import (
    TRANSITION,
    SimulatedSeries,
    glassy_series,
    hopping_series,
    two_line_series,
)
from tests.core.wizard_recordings import OUTLIER_HOPPING, SHARED_TOTAL


def _recommend(series: SimulatedSeries, *keys: str, **options) -> GlobalFitWizardRecommendation:
    return build_global_fit_wizard_recommendation(
        series.datasets, selected_template_keys=keys, **options
    )


@pytest.fixture(scope="module")
def hopping() -> tuple[SimulatedSeries, GlobalFitWizardRecommendation]:
    """Copper's case: a shared static width under a rising hop rate, with a poor rival."""
    series = hopping_series(runs=5)
    return series, _recommend(series, "dynamic_gkt_constant", "exp_constant")


def test_trend_is_the_default_and_recommends_the_rung_that_trends_best(hopping) -> None:
    _series, recommendation = hopping
    recommended = recommendation.recommended_assessment

    assert recommendation.objective is SelectionObjective.TREND
    assert recommended.template.key == "dynamic_gkt_constant"
    assert recommended.global_param_names == ("A_bg", "A_1", "Delta")
    assert set(recommended.rung.trend.parameters) == {"nu"}
    assert recommended.rung.preselected
    assert recommended.rung.within_tolerance
    assert recommendation.summary == (
        "Recommended for its trends: Dynamic GKT + Constant, with A_bg, A_1, Δ shared across "
        "the series and ν varying from run to run."
    )
    assert recommendation.sorted_optimized_assessments()[0] is recommended


def test_every_rung_is_a_candidate_with_its_cost_and_its_curves(hopping) -> None:
    series, recommendation = hopping
    rungs = [
        assessment
        for assessment in recommendation.assessments_for_template_key("dynamic_gkt_constant")
        if assessment.rung is not None
    ]

    assert [rung.global_param_names for rung in rungs] == [
        (),
        ("A_bg",),
        ("A_bg", "A_1"),
        ("A_bg", "A_1", "Delta"),
        ("A_bg", "A_1", "Delta", "nu"),
    ]
    assert rungs[0].rung.series_cost == 0.0
    assert [rung.rung.preselected for rung in rungs] == [False, False, False, True, False]
    # A hop rate that rises by two decades cannot be shared, and the rung says so.
    assert rungs[-1].rung.series_cost > 100.0
    assert not rungs[-1].rung.within_tolerance
    assert not rungs[-1].rung.trend.is_trend
    assert len({rung.selection_key for rung in rungs}) == len(rungs)
    assert len({rung.rung.all_local_chi2r for rung in rungs}) == 1
    runs = {int(dataset.run_number) for dataset in series.datasets}
    for rung in rungs:
        assert set(rung.fitted_curves_by_run) == set(rung.component_curves_by_run) == runs
        assert all(result.residuals is not None for result in rung.fit_results_by_run.values())
        assert math.isfinite(rung.aicc)


def test_template_outside_the_band_is_listed_and_does_not_contend(hopping) -> None:
    _series, recommendation = hopping
    rungs = [assessment for assessment in recommendation.assessments if assessment.rung]
    chi2r = {assessment.template.key: assessment.rung.all_local_chi2r for assessment in rungs}

    # The user ticked the exponential, so it was climbed; it fits far worse.
    assert chi2r["exp_constant"] > (1.0 + TEMPLATE_BAND) * chi2r["dynamic_gkt_constant"]
    assert templates_within_band(chi2r) == {"dynamic_gkt_constant"}
    assert recommendation.comparable_keys == ()
    # However well its parameters trend, a template outside the band cannot win.
    flattered = [
        replace(
            assessment,
            rung=replace(
                assessment.rung,
                trend=recommendation.recommended_assessment.rung.trend,
                hard_to_justify=(),
            ),
        )
        if assessment.template.key == "exp_constant"
        else assessment
        for assessment in rungs
    ]
    contenders = trend_contenders(flattered, SelectionMetric.AICC)
    assert [assessment.template.key for assessment in contenders] == ["dynamic_gkt_constant"]


def test_templates_that_trend_equally_well_are_led_by_the_better_fit(hopping) -> None:
    _series, recommendation = hopping
    winner = recommendation.recommended_assessment
    name = next(iter(winner.rung.trend.parameters))

    def contender(key: str, chi2r: float, quality: float, hard: tuple[str, ...] = ()):
        return replace(
            winner,
            template=replace(winner.template, key=key),
            rung=replace(
                winner.rung,
                trend=CandidateTrend(
                    {name: TraceQuality(determined=1.0, signal=quality, zigzag=0.0)}
                ),
                all_local_chi2r=chi2r,
                hard_to_justify=hard,
            ),
        )

    def order(*contenders):
        ranked = trend_contenders(list(contenders), SelectionMetric.AICC)
        return [assessment.template.key for assessment in ranked]

    best_fit = contender("best_fit", 1.00, 0.60)
    # A slightly better trend on a slightly worse fit is a tie: the better fit leads.
    close = contender("close", 1.01, 0.60 + 0.5 * TREND_TIE)
    # Within the tie, a rung that is hard to justify yields however well it fits.
    flagged = contender("flagged", 0.99, 0.60 + 0.5 * TREND_TIE, hard=("nu",))
    assert order(best_fit, close, flagged) == ["best_fit", "close", "flagged"]
    # A clearly better trend inside the band wins outright.
    clear = contender("clear", 1.02, 0.60 + 3 * TREND_TIE)
    assert order(best_fit, clear) == ["clear", "best_fit"]


def test_failed_residual_gate_is_a_caveat_on_the_recommendation(hopping) -> None:
    _series, recommendation = hopping
    recommended = recommendation.recommended_assessment
    failing = replace(
        recommended,
        run_diagnostics=(
            replace(recommended.run_diagnostics[0], gate_passed=False, gate_reasons=("bad",)),
            *recommended.run_diagnostics[1:],
        ),
    )
    reranked = rerank_global_fit_wizard_recommendation(
        replace(
            recommendation,
            assessments=tuple(
                failing if assessment is recommended else assessment
                for assessment in recommendation.assessments
            ),
        ),
        SelectionMetric.BIC,
    )

    assert not failing.residual_gate_passed
    assert reranked.recommended_key == recommended.selection_key
    assert f"structured residuals on run {failing.run_diagnostics[0].run_label};" in (
        reranked.summary
    )


def test_summary_names_clustered_residual_failures_once(hopping) -> None:
    _series, recommendation = hopping
    recommended = recommendation.recommended_assessment
    failing = replace(
        recommended,
        run_diagnostics=tuple(
            replace(diagnostic, gate_passed=index > 2)
            for index, diagnostic in enumerate(recommended.run_diagnostics)
        ),
        series_warnings=(
            f"{RESIDUAL_CLUSTER_WARNING} 1-3.",
            "Fingerprint features change abruptly between 4 and 5.",
        ),
    )

    _key, _comparable, summary = trend_recommendation([failing], SelectionMetric.AICC)

    assert summary.endswith(
        "The model leaves structured residuals on runs 1–3; review them before applying. "
        "Fingerprint features change abruptly between 4 and 5."
    )
    assert RESIDUAL_CLUSTER_WARNING not in summary


def test_trend_recommendation_survives_a_project_round_trip(hopping) -> None:
    _series, recommendation = hopping
    restored = deserialize_global_fit_wizard_recommendation(
        json.loads(
            json.dumps(serialize_global_fit_wizard_recommendation(recommendation, compact=True))
        )
    )

    assert restored.objective is SelectionObjective.TREND
    assert [assessment.rung for assessment in restored.assessments] == [
        assessment.rung for assessment in recommendation.assessments
    ]
    reranked = rerank_global_fit_wizard_recommendation(restored, recommendation.metric)
    assert reranked.recommended_key == recommendation.recommended_key
    assert reranked.summary == recommendation.summary


@pytest.mark.time_limit(40)
@pytest.mark.skip_fast
def test_changing_the_objective_replaces_the_optimised_candidates(hopping) -> None:
    series, recommendation = hopping
    statistical = _recommend(
        series, "dynamic_gkt_constant", objective=SelectionObjective.STATISTICAL
    )

    merged = merge_global_fit_wizard_recommendations(recommendation, statistical)

    assert merged.objective is SelectionObjective.STATISTICAL
    assert merged.optimized_assessments()
    assert all(assessment.rung is None for assessment in merged.optimized_assessments())


def test_role_search_engine_is_refused_under_the_trend_objective() -> None:
    with pytest.raises(ValueError, match="statistical objective"):
        build_global_fit_wizard_recommendation(hopping_series().datasets, search_engine="separable")


def test_ladder_stops_at_the_amplitudes_once_the_budget_has_run_out(hopping) -> None:
    series, recommendation = hopping
    anchor = next(
        assessment
        for assessment in recommendation.assessments_for_template_key("dynamic_gkt_constant")
        if assessment.rung is not None and not assessment.global_param_names
    )
    task = _LadderTask(
        template_key=anchor.template.key,
        template=anchor.template,
        datasets=series.datasets,
        anchor=replace(anchor, rung=None),
        base_by_run={run: result.parameters for run, result in anchor.fit_results_by_run.items()},
        fixed_param_names=(),
        axis_key=recommendation.series_axis_key,
        metric=recommendation.metric,
        budget_ends=0.0,
    )

    spent = _run_ladder_task(task)
    unlimited = _run_ladder_task(replace(task, budget_ends=math.inf))

    assert spent.restricted
    assert [rung.global_param_names for rung in spent.assessments] == [
        (),
        ("A_bg",),
        ("A_bg", "A_1"),
    ]
    assert not unlimited.restricted
    assert len(unlimited.assessments) == 5


def test_fits_restored_from_a_project_are_not_what_a_ladder_starts_from(hopping) -> None:
    series, recommendation = hopping
    anchor = next(assessment for assessment in recommendation.assessments if assessment.rung)
    screening_row = replace(anchor, prescreen_only=True, rung=None)
    restored = replace(
        screening_row,
        fit_results_by_run={
            run: replace(result, dof=None, covariance=None)
            for run, result in anchor.fit_results_by_run.items()
        },
    )

    base_by_run = {run: result.parameters for run, result in anchor.fit_results_by_run.items()}
    search = {"base_by_run": base_by_run, "resolution_matches": True}
    assert _prescreen_fits_for_ladder(series.datasets, screening_row, **search)
    assert _prescreen_fits_for_ladder(series.datasets, restored, **search) is None


@pytest.mark.time_limit(120)
@pytest.mark.skip_fast
def test_isolated_anomalous_runs_are_exempt_and_counted() -> None:
    series = hopping_series(runs=12, amplitude_scale={3: 1.1, 8: 1.1})
    recommendation = _recommend(series, "dynamic_gkt_constant")
    recommended = recommendation.recommended_assessment

    assert recommended.global_param_names == ("A_bg", "A_1", "Delta")
    assert recommended.rung.exempt_runs == (3, 8)
    # ``A_1`` is Global, and the candidate says which runs it does not hold for.
    assert recommended.exemptions == {"A_1": (3, 8)}
    assert recommended.parameter_count == 3 + 2 + len(recommended.local_param_names) * 12
    assert recommendation.summary.endswith(
        "Runs 3, 8 keep their own amplitude: the asymmetry there stands apart from the series."
    )


def test_end_block_the_amplitude_cannot_be_shared_through_is_reported() -> None:
    series = glassy_series(runs_with_lost_asymmetry=3)
    recommendation = _recommend(series, "stretched_constant")
    recommended = recommendation.recommended_assessment

    assert recommended.global_param_names == ("A_bg",)
    # A finding of the climb, carried by every rung of the template's ladder.
    assert {
        assessment.rung.amplitude_unshareable_runs
        for assessment in recommendation.assessments
        if assessment.rung
    } == {(1, 2, 3)}
    # Never an assertion of missing asymmetry: a real step at one end reads the same.
    assert recommendation.summary.endswith(
        "Amplitude could not be shared through runs 1–3: possible missing asymmetry there, "
        "or an amplitude that really changes."
    )


@pytest.mark.time_limit(120)
@pytest.mark.skip_fast
def test_a_rung_is_summarised_with_its_cost_trend_and_findings() -> None:
    series = OUTLIER_HOPPING.series()
    recommendation = OUTLIER_HOPPING.search(series)
    OUTLIER_HOPPING.assert_matches(recommendation)
    rungs = recommendation.sorted_rungs()

    summaries = summarise_rungs(rungs, series.datasets, recommendation.metric)
    by_key = {summary.key: summary for summary in summaries}
    recommended = by_key[recommendation.recommended_key]
    all_local = next(
        summary
        for summary in summaries
        if summary.title == recommended.title and not summary.names(ParameterRole.GLOBAL)
    )
    rival = next(summary for summary in summaries if summary.title != recommended.title)

    assert [summary.key for summary in summaries] == [rung.selection_key for rung in rungs]
    assert recommended.adequate and recommended.in_band and recommended.rung.preselected
    assert [finding.label for finding in recommended.findings] == ["Runs 3, 8 exempt"]
    # Against the fit with everything local, whose own χ²ᵣ every rung of the ladder carries.
    assert all_local.chi2r == pytest.approx(all_local.rung.all_local_chi2r)
    assert all_local.rung.series_cost == 0.0
    assert recommended.chi2r == pytest.approx(
        recommended.rung.all_local_chi2r
        + recommended.rung.series_cost * math.sqrt(2.0 / _series_dof(rungs, recommended.key)),
    )
    assert not rival.in_band
    assert rival.findings[-1] == RungFinding(
        "Outside the 3 % band",
        "Fits worse than the best model by more than 3 %; listed for comparison.",
    )


def _series_dof(rungs, key: str) -> int:
    rung = next(assessment for assessment in rungs if assessment.selection_key == key)
    local = sum(result.dof for result in rung.fit_results_by_run.values())
    all_columns = (len(rung.global_param_names) + len(rung.local_param_names)) * len(
        rung.fit_results_by_run
    )
    return local + all_columns - rung.parameter_count


def test_a_saved_parameter_count_leaves_the_rungs_chi_squared_alone(hopping) -> None:
    """A count recorded under another rule ranks the rung; it does not change its ν."""
    series, recommendation = hopping
    rung = recommendation.recommended_assessment
    charged = replace(rung, saved_parameter_count=rung.parameter_count + len(series.datasets))
    assert charged.aic > rung.aic
    (before,) = summarise_rungs([rung], series.datasets, recommendation.metric)
    (after,) = summarise_rungs([charged], series.datasets, recommendation.metric)
    assert after.chi2r == before.chi2r


def test_cost_text_names_the_runs_over_the_tolerance(hopping) -> None:
    _series, recommendation = hopping
    rung = replace(
        recommendation.recommended_assessment.rung,
        series_cost=3.14,
        run_costs={1: 0.2, 2: 2.5, 3: 4.0, 5: 2.2},
        exempt_runs=(5,),
    )

    assert cost_text(rung, {1: "1", 2: "2", 3: "3", 5: "5"}) == (
        "Sharing raises the series χ²ᵣ by +3.1σ over the fit with every parameter local; "
        "the tolerance is 2σ. Runs 2–3 are over it on their own."
    )


@pytest.mark.time_limit(60)
def test_shared_total_rung_carries_the_model_it_was_fitted_in() -> None:
    series = SHARED_TOTAL.series()
    recommendation = SHARED_TOTAL.search(series)
    SHARED_TOTAL.assert_matches(recommendation)
    recommended = recommendation.recommended_assessment
    grouped = recommended.template.model

    # The same template key, written with both lines under one total.
    assert recommended.template.key == "current_model"
    assert grouped.fraction_groups
    assert grouped.param_names != series.model.param_names
    assert recommended.global_param_names[:2] == ("A_bg", "A_1")
    assert {"f_Oscillatory", "sigma_1", "sigma_2"} <= set(recommended.rung.trend.parameters)
    # The pinned phases are named as the fraction form names them.
    assert recommended.fixed_param_names == ("phase_1", "phase_2")
    assert set(recommended.applied_roles) == set(grouped.param_names)
    for run, (time, curve) in recommended.fitted_curves_by_run.items():
        values = {
            parameter.name: parameter.value
            for parameter in recommended.fit_results_by_run[run].parameters
        }
        assert curve == pytest.approx(grouped.function(time, **values))

    restored = deserialize_global_fit_wizard_recommendation(
        json.loads(json.dumps(serialize_global_fit_wizard_recommendation(recommendation)))
    )
    assert restored.recommended_assessment.template.model.param_names == grouped.param_names
    assert restored.recommended_assessment.rung == recommended.rung


def test_rung_whose_lines_have_vanished_on_a_run_is_recognised_in_either_form() -> None:
    """The oscillatory rule reads a fraction-form rung through its amplitudes."""
    template = CandidateTemplate(
        key="oscillatory2_gaussian_constant",
        title="Two lines",
        category="Oscillatory",
        rationale="test",
        model=two_line_series(TRANSITION).model,
    )
    present = two_line_series(TRANSITION).climb(further=0)
    shared_total = next(rung for rung in present.rungs if rung.model.fraction_groups)

    assert shared_total.adequate
    assert not _lines_vanish(template, present.rungs[0])
    assert not _lines_vanish(template, shared_total)

    # The same rungs with every line's amplitude left without an error on one
    # run: nothing there is a measured line.
    def unmeasured(rung, names):
        results = dict(rung.results_by_run)
        results[1] = replace(
            results[1],
            uncertainties={
                name: error for name, error in results[1].uncertainties.items() if name not in names
            },
        )
        return replace(rung, results_by_run=results)

    assert _lines_vanish(template, unmeasured(present.rungs[0], {"A_1", "A_3"}))
    assert _lines_vanish(template, unmeasured(shared_total, {"f_Oscillatory"}))
