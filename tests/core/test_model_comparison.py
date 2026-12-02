"""Tests for the Qt-free model-comparison judgements (core/fitting/model_comparison.py)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from asymmetry.core import computation
from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.data.ratio_validity import RatioReason, RatioValidity
from asymmetry.core.data.time_window import TIME_WINDOW_ATOL_US
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.engine import FitEngine, FitResult
from asymmetry.core.fitting.experiment_design import aic_weights
from asymmetry.core.fitting.fit_wizard import (
    CandidateAssessment,
    CandidateTemplate,
    FitWizardRecommendation,
    SelectionMetric,
    SpectrumFingerprint,
)
from asymmetry.core.fitting.global_fit_wizard import (
    GlobalCandidateAssessment,
    RunResidualDiagnostic,
)
from asymmetry.core.fitting.input_attribution import (
    fit_input_attribution,
    saved_fit_matches,
    saved_fit_observations,
)
from asymmetry.core.fitting.likelihood import Objective, dataset_observations
from asymmetry.core.fitting.model_comparison import (
    AT_BOUND_RELATIVE_TOLERANCE,
    SHORTLIST_MAX_DELTA,
    SHORTLIST_MAX_SIZE,
    Estimate,
    FitGrade,
    ParameterFlag,
    ParameterRole,
    bound_side,
    compare_parameters,
    grade_reduced_chi_squared,
    information_weights,
    normalised_residuals,
    parameter_flags,
    saved_fit_curves,
    saved_fit_model,
    saved_fit_time_window,
    score_deltas,
    shortlist,
    summarise_candidates,
    summarise_saved_fits,
    summarise_single_candidates,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.fitting.result_summary import fit_result_summary
from asymmetry.core.representation.base import FitSlot

# ---------------------------------------------------------------------------
# Synthetic series
# ---------------------------------------------------------------------------

_RUNS = (701, 702, 703)
_FIELDS = {701: 100.0, 702: 200.0, 703: 300.0}
_LAMBDAS = {701: 0.2, 702: 0.3, 703: 0.5}


def _dataset(run: int) -> MuonDataset:
    time = np.linspace(0.0, 8.0, 81)
    return MuonDataset(
        time=time,
        asymmetry=20.0 * np.exp(-_LAMBDAS[run] * time) + 1.0,
        error=np.full_like(time, 0.5),
        metadata={"run_number": run, "run_label": str(run), "field": _FIELDS[run]},
    )


def _datasets() -> list[MuonDataset]:
    return [_dataset(run) for run in _RUNS]


def _fit(run: int, *, a_1: float = 20.0, a_1_err: float = 0.2) -> FitResult:
    return FitResult(
        objective=Objective.GAUSSIAN,
        success=True,
        reduced_chi_squared=1.0 + 0.1 * (run - 700),
        parameters=ParameterSet(
            [
                Parameter("A_1", value=a_1, min=0.0, max=100.0),
                Parameter("Lambda", value=_LAMBDAS[run], min=0.0, max=10.0),
                Parameter("A_bg", value=1.0, fixed=True),
            ]
        ),
        uncertainties={"A_1": a_1_err, "Lambda": 0.01},
    )


def _assessment(
    key: str,
    *,
    statistic: float,
    runs: tuple[int, ...] = _RUNS,
    fits: dict[int, FitResult] | None = None,
    gate_reasons: dict[int, tuple[str, ...]] | None = None,
    global_names: tuple[str, ...] = ("A_1",),
    local_names: tuple[str, ...] = ("Lambda",),
    prescreen: bool = False,
) -> GlobalCandidateAssessment:
    fits = (
        {run: replace(_fit(run), chi_squared=statistic / len(runs)) for run in runs}
        if fits is None
        else fits
    )
    gate_reasons = gate_reasons or {}
    model = CompositeModel(["Exponential", "Constant"], operators=["+"])
    curves = {}
    for run in fits:
        # A coarser, narrower grid than the dataset's: the analysis grid differs.
        t = np.linspace(0.05, 7.5, 40)
        curves[run] = (t, 20.0 * np.exp(-_LAMBDAS[run] * t) + 1.0)
    return GlobalCandidateAssessment(
        template=CandidateTemplate(
            key=key.split("|")[0],
            title=f"Title {key}",
            category="General",
            rationale="synthetic",
            model=model,
        ),
        fit_results_by_run=fits,
        global_parameters=ParameterSet(),
        global_param_names=global_names,
        local_param_names=local_names,
        fixed_param_names=("A_bg",),
        parameter_recommendations=(),
        run_diagnostics=tuple(
            RunResidualDiagnostic(
                run_number=run,
                run_label=str(run),
                axis_value=_FIELDS[run],
                residual_rms=1.0,
                runs_z_score=0.0,
                max_abs_autocorrelation=0.0,
                residual_fft_peak_snr=0.0,
                gate_passed=not gate_reasons.get(run),
                gate_reasons=gate_reasons.get(run, ()),
            )
            for run in runs
        ),
        series_warnings=(),
        sample_count=1000,
        fitted_curves_by_run=curves,
        component_curves_by_run={},
        prescreen_only=prescreen,
        assessment_key=key,
    )


# ---------------------------------------------------------------------------
# Weights and deltas
# ---------------------------------------------------------------------------


def test_information_weights_follow_exp_minus_half_delta() -> None:
    weights = information_weights([10.0, 12.0])
    assert weights[0] == pytest.approx(1.0 / (1.0 + math.exp(-1.0)))
    assert weights[1] == pytest.approx(math.exp(-1.0) / (1.0 + math.exp(-1.0)))


def test_information_weights_zero_non_finite_scores_and_renormalise() -> None:
    weights = information_weights([1.0, float("nan"), float("inf"), 3.0])
    assert weights[1] == 0.0
    assert weights[2] == 0.0
    assert sum(weights) == pytest.approx(1.0)


def test_information_weights_all_non_finite_or_empty() -> None:
    assert information_weights([float("nan"), float("inf")]) == [0.0, 0.0]
    assert information_weights([]) == []


def test_score_deltas_measure_from_the_best_finite_score() -> None:
    assert score_deltas([5.0, float("nan"), 2.0]) == [3.0, math.inf, 0.0]


def test_aic_weights_are_information_weights_of_aic() -> None:
    chi2, p = [10.0, 11.0, float("nan")], [1, 2, 1]
    assert aic_weights(chi2, p) == information_weights([12.0, 15.0, float("nan")])


# ---------------------------------------------------------------------------
# Shortlist (D7)
# ---------------------------------------------------------------------------


def test_shortlist_includes_exactly_the_delta_threshold() -> None:
    scores = {"best": 0.0, "edge": SHORTLIST_MAX_DELTA, "out": SHORTLIST_MAX_DELTA + 1e-9}
    assert shortlist(scores) == ("best", "edge")


def test_shortlist_is_capped_best_first() -> None:
    scores = {"d": 3.0, "a": 0.0, "nan": float("nan"), "c": 2.0, "b": 1.0}
    assert SHORTLIST_MAX_SIZE == 3
    assert shortlist(scores) == ("a", "b", "c")


# ---------------------------------------------------------------------------
# Residuals
# ---------------------------------------------------------------------------


def test_normalised_residuals_use_the_dataset_grid_within_the_curve_span() -> None:
    time = np.linspace(0.0, 10.0, 101)
    dataset = MuonDataset(
        time=time,
        asymmetry=2.0 * time + 1.0,
        error=np.full_like(time, 0.5),
        metadata={"run_number": 1},
    )
    # A linear model on a coarser, narrower grid interpolates exactly.
    curve_t = np.linspace(1.05, 8.0, 7)
    t, r = normalised_residuals(dataset, (curve_t, 2.0 * curve_t))
    assert t[0] == pytest.approx(1.1)
    assert t[-1] == pytest.approx(8.0)
    np.testing.assert_allclose(t, time[(time >= 1.05) & (time <= 8.0)])
    np.testing.assert_allclose(r, np.full_like(t, 2.0))


@pytest.mark.parametrize(
    ("domain", "selected"), [("time", slice(1, 4)), ("frequency", slice(2, 3))]
)
def test_normalised_residuals_use_the_fit_window_endpoint_rule(domain, selected):
    time = np.arange(1.0, 6.0)
    values = time * 4
    error = time / 2
    dataset = MuonDataset(time, values, error, {"plot_domain": domain})
    bounds = np.nextafter(time[[1, 3]], [np.inf, -np.inf])

    coordinates, residuals = normalised_residuals(dataset, (bounds, np.array([1.0, 1.0])))

    np.testing.assert_array_equal(coordinates, time[selected])
    np.testing.assert_array_equal(residuals, ((values - 1) / error)[selected])


# ---------------------------------------------------------------------------
# Parameter flags (D8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("parameter", "error", "expected"),
    [
        (Parameter("x", value=1.0, min=0.0, max=10.0), 0.1, ()),
        (Parameter("x", value=0.0, min=0.0, max=10.0), 0.0, (ParameterFlag.AT_LOWER_BOUND,)),
        (Parameter("x", value=10.0, min=0.0, max=10.0), 0.1, (ParameterFlag.AT_UPPER_BOUND,)),
        (
            Parameter("x", value=10.0 * (1 - 0.5 * AT_BOUND_RELATIVE_TOLERANCE), max=10.0),
            0.1,
            (ParameterFlag.AT_UPPER_BOUND,),
        ),
        (Parameter("x", value=math.nan), 0.1, (ParameterFlag.NOT_FINITE,)),
        (Parameter("x", value=1.0), 2.0, (ParameterFlag.POORLY_DETERMINED,)),
        (Parameter("x", value=1.0), math.inf, ()),
        (Parameter("x", value=1.0), math.nan, ()),
        (
            Parameter("x", value=0.0, min=0.0),
            0.5,
            (ParameterFlag.AT_LOWER_BOUND, ParameterFlag.POORLY_DETERMINED),
        ),
        (Parameter("x", value=0.0, min=0.0, fixed=True), 0.5, ()),
    ],
)
def test_parameter_flags(parameter: Parameter, error: float, expected: tuple) -> None:
    assert parameter_flags(parameter, error) == expected


def test_bound_side_ignores_infinite_bounds_in_the_tolerance() -> None:
    assert bound_side(Parameter("x", value=5.0, min=0.0)) is None
    assert bound_side(Parameter("x", value=1e-7, min=0.0)) == "lower"
    assert bound_side(Parameter("x", value=3.0, max=3.0)) == "upper"
    assert ParameterFlag.AT_LOWER_BOUND.value == "at lower bound"
    assert ParameterFlag.POORLY_DETERMINED.value == "poorly determined"


# ---------------------------------------------------------------------------
# summarise_candidates
# ---------------------------------------------------------------------------


def test_summaries_carry_delta_and_weight_across_the_given_pool() -> None:
    pool = [_assessment("b|1", statistic=104.0), _assessment("a|1", statistic=100.0)]
    summaries = summarise_candidates(pool, _datasets(), SelectionMetric.AICC)
    assert [s.key for s in summaries] == ["b|1", "a|1"]
    assert [s.delta for s in summaries] == [4.0, 0.0]
    assert [s.weight for s in summaries] == pytest.approx(information_weights([104.0, 100.0]))
    assert summaries[0].title == "Title b|1"
    assert summaries[0].metric_value == pytest.approx(112.04020100502512)


def test_summaries_rank_on_the_requested_metric() -> None:
    pool = [
        _assessment("a|1", statistic=100.0),
        _assessment("b|1", statistic=105.0, global_names=("A_1", "Lambda"), local_names=()),
    ]
    summaries = summarise_candidates(pool, _datasets(), SelectionMetric.BIC)
    assert [s.delta for s in summaries] == pytest.approx([8.815510557964274, 0.0])


def test_summary_runs_follow_series_order_with_residuals_and_chi2() -> None:
    fits = {run: _fit(run) for run in (703, 701, 702)}
    summary = summarise_candidates(
        [_assessment("a|1", statistic=1.0, fits=fits)],
        list(reversed(_datasets())),
        SelectionMetric.AICC,
    )[0]
    assert [run.run_number for run in summary.runs] == [701, 702, 703]
    assert [run.axis_value for run in summary.runs] == [100.0, 200.0, 300.0]
    run = summary.runs[1]
    assert run.run_label == "702"
    assert run.reduced_chi_squared == pytest.approx(1.2)
    t, r = run.curves.residuals
    assert t[0] >= run.curves.fit[0][0]
    assert t[-1] <= run.curves.fit[0][-1]
    # The curve is the data's own model, so residuals are interpolation error only.
    assert np.max(np.abs(r)) < 0.1


def test_summary_parameter_rows_share_globals_only_after_a_coupled_fit() -> None:
    fits = {run: _fit(run, a_1=20.0, a_1_err=0.3) for run in _RUNS}
    summary = summarise_candidates(
        [_assessment("a|1", statistic=1.0, fits=fits)], _datasets(), SelectionMetric.AICC
    )[0]
    rows = {row.name: row for row in summary.parameters}
    assert [row.name for row in summary.parameters] == ["A_1", "Lambda", "A_bg"]
    assert rows["A_1"].role is ParameterRole.GLOBAL
    assert summary.names(ParameterRole.GLOBAL) == ("A_1",)
    assert summary.names(ParameterRole.LOCAL) == ("Lambda",)
    assert summary.names(ParameterRole.FIXED) == ("A_bg",)
    assert rows["A_1"].values == Estimate(20.0, 0.3)
    assert rows["A_1"].run_flags == ((), (), ())
    assert rows["Lambda"].role is ParameterRole.LOCAL
    assert rows["Lambda"].values == tuple(Estimate(_LAMBDAS[run], 0.01) for run in _RUNS)
    assert rows["A_bg"].role is ParameterRole.FIXED
    assert all(math.isnan(e.error) for e in rows["A_bg"].values)  # type: ignore[union-attr]
    assert all(not row.flags for row in summary.parameters)

    prescreen = summarise_candidates(
        [_assessment("a", statistic=1.0, fits=fits, prescreen=True)],
        _datasets(),
        SelectionMetric.AICC,
    )[0]
    assert prescreen.prescreen
    assert prescreen.parameters[0].values == (Estimate(20.0, 0.3),) * 3


def test_summary_row_flags_are_kept_per_run_with_their_union() -> None:
    fits = {run: _fit(run) for run in _RUNS}
    fits[702] = _fit(702, a_1=0.0)
    summary = summarise_candidates(
        [
            _assessment(
                "a|1", statistic=1.0, fits=fits, global_names=(), local_names=("A_1", "Lambda")
            )
        ],
        _datasets(),
        SelectionMetric.AICC,
    )[0]
    assert summary.parameters[0].flags == (
        ParameterFlag.AT_LOWER_BOUND,
        ParameterFlag.POORLY_DETERMINED,
    )
    assert summary.parameters[0].run_flags == (
        (),
        (ParameterFlag.AT_LOWER_BOUND, ParameterFlag.POORLY_DETERMINED),
        (),
    )


def test_summary_omits_runs_an_incomplete_prescreen_never_fitted() -> None:
    fits = {701: _fit(701), 703: _fit(703)}
    summary = summarise_candidates(
        [
            _assessment(
                "a",
                statistic=math.inf,
                fits=fits,
                prescreen=True,
                gate_reasons={702: ("missing successful single-fit assessment for Title a",)},
            )
        ],
        _datasets(),
        SelectionMetric.AICC,
    )[0]
    assert [run.run_number for run in summary.runs] == [701, 703]
    assert summary.delta == math.inf
    assert summary.weight == 0.0
    assert not summary.gate_passed


def test_summary_failed_run_has_unknown_values_without_flags() -> None:
    fits = {run: _fit(run) for run in _RUNS}
    fits[702] = FitResult(objective=Objective.GAUSSIAN, success=False, message="failed")
    summary = summarise_candidates(
        [_assessment("a|1", statistic=1.0, fits=fits)], _datasets(), SelectionMetric.AICC
    )[0]
    lam = summary.parameters[1].values
    assert isinstance(lam, tuple)
    assert math.isnan(lam[1].value) and math.isnan(lam[1].error)
    assert summary.parameters[1].flags == ()
    assert summary.parameters[1].run_flags == ((), (), ())


def test_gate_summary_dedupes_reasons_and_names_the_runs() -> None:
    reasons = {
        701: ("runs-test z score suggests structure",),
        702: ("Lambda at lower bound",),
        703: ("runs-test z score suggests structure",),
    }
    summary = summarise_candidates(
        [_assessment("a|1", statistic=1.0, gate_reasons=reasons)], _datasets(), SelectionMetric.AICC
    )[0]
    assert not summary.gate_passed
    assert summary.gate_summary == (
        "runs-test z score suggests structure (runs 701, 703); Lambda at lower bound (run 702)"
    )
    clean = summarise_candidates(
        [_assessment("a|1", statistic=1.0)], _datasets(), SelectionMetric.AICC
    )
    assert clean[0].gate_passed
    assert clean[0].gate_summary == ""


def test_gate_summary_leaves_a_flagged_bound_hit_to_the_parameter_flag() -> None:
    fits = {run: _fit(run) for run in _RUNS}
    fits[702] = _fit(702, a_1=0.0)
    reasons = {702: ("A_1 at lower bound", "runs-test z score suggests structure")}
    summary = summarise_candidates(
        [
            _assessment(
                "a|1",
                statistic=1.0,
                fits=fits,
                global_names=(),
                local_names=("A_1", "Lambda"),
                gate_reasons=reasons,
            )
        ],
        _datasets(),
        SelectionMetric.AICC,
    )[0]
    assert summary.gate_summary == "runs-test z score suggests structure (run 702)"
    assert ParameterFlag.AT_LOWER_BOUND in summary.parameters[0].flags


# ---------------------------------------------------------------------------
# A vs B
# ---------------------------------------------------------------------------


def test_compare_orders_globals_first_and_flags_shared_globals_by_sigma() -> None:
    fits_a = {run: _fit(run, a_1=20.0, a_1_err=0.3) for run in _RUNS}
    fits_b = {run: _fit(run, a_1=21.55, a_1_err=0.4) for run in _RUNS}
    a_rows = summarise_candidates(
        [_assessment("t|a", statistic=1.0, fits=fits_a)], _datasets(), SelectionMetric.AICC
    )[0]
    b_rows = summarise_candidates(
        [
            _assessment(
                "t|b", statistic=2.0, fits=fits_b, global_names=("A_1", "Lambda"), local_names=()
            )
        ],
        _datasets(),
        SelectionMetric.AICC,
    )[0]
    pairs = compare_parameters(a_rows, b_rows)
    assert [pair.name for pair in pairs] == ["A_1", "Lambda", "A_bg"]
    assert pairs[0].sigma_difference == pytest.approx(3.1)
    assert pairs[0].difference_text == "differs by 3.1σ"
    # Lambda is local in A and global in B: not a shared global.
    assert pairs[1].sigma_difference is None
    assert pairs[1].difference_text == ""


def test_compare_places_names_only_b_has_by_their_role_in_b() -> None:
    a = summarise_candidates(
        [_assessment("t|a", statistic=1.0, global_names=(), local_names=("Lambda",))],
        _datasets(),
        SelectionMetric.AICC,
    )[0]
    b = summarise_candidates(
        [_assessment("t|b", statistic=2.0)], _datasets(), SelectionMetric.AICC
    )[0]
    # A has no A_1 at all; B's global A_1 leads the table.
    a = replace(a, parameters=a.parameters[1:])
    pairs = compare_parameters(a, b)
    assert [pair.name for pair in pairs] == ["A_1", "Lambda", "A_bg"]
    assert pairs[0].a is None
    assert pairs[0].sigma_difference is None


def test_compare_does_not_flag_a_difference_under_two_sigma() -> None:
    a = summarise_candidates(
        [
            _assessment(
                "t|a", statistic=1.0, fits={r: _fit(r, a_1=20.0, a_1_err=0.3) for r in _RUNS}
            )
        ],
        _datasets(),
        SelectionMetric.AICC,
    )[0]
    b = summarise_candidates(
        [
            _assessment(
                "t|b", statistic=1.0, fits={r: _fit(r, a_1=20.9, a_1_err=0.4) for r in _RUNS}
            )
        ],
        _datasets(),
        SelectionMetric.AICC,
    )[0]
    pair = compare_parameters(a, b)[0]
    assert pair.sigma_difference == pytest.approx(1.8)
    assert pair.difference_text == ""


def test_compare_leaves_k_unmeasured_when_errors_vanish() -> None:
    a, b = (
        summarise_candidates(
            [
                _assessment(
                    key, statistic=1.0, fits={r: _fit(r, a_1=a_1, a_1_err=0.0) for r in _RUNS}
                )
            ],
            _datasets(),
            SelectionMetric.AICC,
        )[0]
        for key, a_1 in (("t|a", 20.0), ("t|b", 25.0))
    )
    pair = compare_parameters(a, b)[0]
    assert math.isnan(pair.sigma_difference)
    assert pair.difference_text == ""


@pytest.mark.parametrize(
    ("value", "grade"),
    [
        (0.9, FitGrade.GOOD),
        (1.5, FitGrade.GOOD),
        (1.51, FitGrade.FAIR),
        (5.0, FitGrade.FAIR),
        (5.01, FitGrade.POOR),
        (math.inf, FitGrade.POOR),
        (math.nan, FitGrade.POOR),
    ],
)
def test_grade_reduced_chi_squared_thresholds(value: float, grade: FitGrade) -> None:
    assert grade_reduced_chi_squared(value) is grade


# ---------------------------------------------------------------------------
# summarise_single_candidates (the single-run wizard, N = 1)
# ---------------------------------------------------------------------------


def _single(
    key: str,
    *,
    statistic: float,
    fit: FitResult | None = None,
    curves: bool = True,
    gate_reasons: tuple[str, ...] = (),
    null_baseline: bool = False,
    disqualified: tuple[str, ...] = (),
) -> CandidateAssessment:
    time = np.linspace(0.05, 7.5, 40)
    empty = np.array([], dtype=float)
    return CandidateAssessment(
        template=CandidateTemplate(
            key=key,
            title=f"Title {key}",
            category="General",
            rationale="synthetic",
            model=CompositeModel(["Exponential", "Constant"], operators=["+"]),
        ),
        fit_result=replace(_fit(701), chi_squared=statistic) if fit is None else fit,
        sample_count=1000,
        residual_rms=1.0,
        runs_z_score=0.0,
        max_abs_autocorrelation=0.0,
        residual_fft_peak_snr=0.0,
        residual_gate_passed=not gate_reasons,
        residual_gate_reasons=gate_reasons,
        bound_hits=(),
        fitted_time=time if curves else empty,
        fitted_curve=20.0 * np.exp(-_LAMBDAS[701] * time) + 1.0 if curves else empty,
        component_curves=(),
        disqualification_reasons=disqualified,
        is_null_baseline=null_baseline,
    )


def _single_recommendation(*assessments: CandidateAssessment) -> FitWizardRecommendation:
    return FitWizardRecommendation(
        fingerprint=SpectrumFingerprint(
            tail_estimate=1.0,
            initial_amplitude_estimate=20.0,
            zero_crossings=0,
            smoothed_zero_crossings=0,
            smoothed_turning_points=0,
            dominant_fft_frequency_mhz=0.0,
            dominant_fft_snr=0.0,
            dominant_fft_cycles_in_window=0.0,
            monotonic_decay_fraction=1.0,
            early_time_curvature=0.0,
            semilog_slope_ratio=1.0,
            late_time_dip_recovery_score=0.0,
            oscillatory_hint=False,
            kt_like_hint=False,
            multi_rate_hint=False,
        ),
        templates=tuple(assessment.template for assessment in assessments),
        assessments=assessments,
        metric=SelectionMetric.AICC,
        recommended_key=assessments[0].template.key,
        comparable_keys=(),
        summary="synthetic",
        computation_revision=computation.COMPUTATION_REVISION,
    )


def test_single_summaries_rank_every_row_with_delta_and_weight_across_all() -> None:
    recommendation = _single_recommendation(
        _single("exp", statistic=100.0),
        _single("flat", statistic=140.0, null_baseline=True),
        _single(
            "osc", statistic=98.0, disqualified=("oscillation amplitude consistent with zero",)
        ),
    )
    summaries = summarise_single_candidates(recommendation, _dataset(701), SelectionMetric.AICC)
    assert [s.key for s in summaries] == ["exp", "flat", "osc"]
    assert [s.delta for s in summaries] == pytest.approx([2.0, 42.0, 0.0])
    assert [s.weight for s in summaries] == pytest.approx(information_weights([100.0, 140.0, 98.0]))
    assert [s.title for s in summaries] == [
        "Title exp",
        "Title flat (baseline)",
        "Title osc (disqualified)",
    ]
    assert summaries[-1].disqualification_reasons == ("oscillation amplitude consistent with zero",)


def test_single_summaries_rank_on_the_requested_metric() -> None:
    recommendation = _single_recommendation(
        _single("a", statistic=100.0),
        _single(
            "b",
            statistic=103.0,
            fit=replace(
                _fit(701), chi_squared=103.0, parameters=ParameterSet([Parameter("A_1", 20.0)])
            ),
        ),
    )
    summaries = summarise_single_candidates(recommendation, _dataset(701), SelectionMetric.BIC)
    assert [s.key for s in summaries] == ["b", "a"]
    assert [s.delta for s in summaries] == pytest.approx([0.0, 3.907755278982137])


def test_single_summary_is_one_run_with_fitted_and_fixed_parameters() -> None:
    summary = summarise_single_candidates(
        _single_recommendation(_single("exp", statistic=1.0)), _dataset(701), SelectionMetric.AICC
    )[0]
    (run,) = summary.runs
    assert (run.run_number, run.run_label) == (701, "701")
    assert math.isnan(run.axis_value)
    assert run.reduced_chi_squared == pytest.approx(1.1)
    assert summary.names(ParameterRole.FITTED) == ("A_1", "Lambda")
    assert summary.names(ParameterRole.FIXED) == ("A_bg",)
    assert summary.names(ParameterRole.GLOBAL) == ()
    rows = {row.name: row for row in summary.parameters}
    assert rows["A_1"].values == (Estimate(20.0, 0.2),)
    assert rows["A_1"].role is ParameterRole.FITTED
    assert not summary.prescreen


def test_single_summary_leaves_a_bare_row_without_curves() -> None:
    summaries = summarise_single_candidates(
        _single_recommendation(
            _single("drawn", statistic=1.0), _single("bare", statistic=2.0, curves=False)
        ),
        _dataset(701),
        SelectionMetric.AICC,
    )
    drawn, bare = summaries
    assert drawn.curves_built
    t, r = drawn.runs[0].curves.residuals
    assert t[0] >= drawn.runs[0].curves.fit[0][0]
    assert np.max(np.abs(r)) < 0.1
    assert not bare.curves_built
    assert bare.runs[0].curves is None


def test_single_gate_summary_names_no_run_and_leaves_bound_hits_to_the_flags() -> None:
    summary = summarise_single_candidates(
        _single_recommendation(
            _single(
                "exp",
                statistic=1.0,
                fit=_fit(701, a_1=0.0),
                gate_reasons=("A_1 at lower bound", "runs-test z score suggests structure"),
            )
        ),
        _dataset(701),
        SelectionMetric.AICC,
    )[0]
    assert not summary.gate_passed
    assert summary.gate_summary == "runs-test z score suggests structure"
    assert ParameterFlag.AT_LOWER_BOUND in summary.parameters[0].flags


def test_compare_places_fitted_parameters_before_fixed_ones() -> None:
    a, b = summarise_single_candidates(
        _single_recommendation(_single("a", statistic=1.0), _single("b", statistic=2.0)),
        _dataset(701),
        SelectionMetric.AICC,
    )
    pairs = compare_parameters(a, b)
    assert [pair.name for pair in pairs] == ["A_1", "Lambda", "A_bg"]
    # A single run's values are per run, never a shared global: no kσ judgement.
    assert pairs[0].sigma_difference is None


# ---------------------------------------------------------------------------
# Saved single fits
# ---------------------------------------------------------------------------

_EXP_MODEL = CompositeModel(["Exponential", "Constant"], operators=["+"]).to_dict()


def _saved(
    fit_id: str,
    *,
    chi_squared: float,
    npar: int = 3,
    window: tuple[float, float] | None = (0.0, 8.0),
    fixed_bg: bool = False,
) -> FitSlot:
    """A saved single fit on run 701, as the recorder writes one: 81 points in the window."""
    errors = {"A_1": 0.2, "Lambda": 0.01, "A_bg": 0.1}
    if fixed_bg:
        del errors["A_bg"]
    return FitSlot(
        model=dict(_EXP_MODEL),
        parameters=[
            {"name": "A_1", "value": 20.0, "min": "0", "max": "100"},
            {"name": "Lambda", "value": 0.2, "min": "0.2", "max": "inf"},
            {"name": "A_bg", "value": 1.0, "min": "-inf", "max": "inf", "fixed": fixed_bg},
        ],
        result={
            "computation_revision": computation.COMPUTATION_REVISION,
            "objective": "gaussian",
            "chi_squared": chi_squared,
            "reduced_chi_squared": chi_squared / (81 - npar),
            "parameters": {"A_1": 20.0, "Lambda": 0.2, "A_bg": 1.0},
            "uncertainties": errors,
            "npar": npar,
            "ndof": 81 - npar,
            "input_attribution": fit_input_attribution(
                dataset_observations(_dataset(701), *(window or (None, None))),
                _dataset(701),
                window=window,
            ),
        },
        provenance="single",
        fit_id=fit_id,
        fit_range=None if window is None else {"min": window[0], "max": window[1]},
    )


def _summarise_saved(*slots: FitSlot, first: str = "a", metric=SelectionMetric.AICC):
    return summarise_saved_fits(
        [(slot, slot.fit_id.upper()) for slot in slots], _dataset(701), metric, {}, first=first
    )


@pytest.mark.parametrize("objective", ["gaussian", "poisson"])
def test_saved_fits_on_the_same_data_rank_by_the_criterion_best_first(objective) -> None:
    a, b = _saved("a", chi_squared=90.0), _saved("b", chi_squared=80.0)
    a.result["objective"] = b.result["objective"] = objective
    summaries = _summarise_saved(a, b)
    assert [summary.key for summary in summaries] == ["b", "a"]
    assert [summary.delta for summary in summaries] == pytest.approx([0.0, 10.0])
    assert summaries[0].weight == pytest.approx(1.0 / (1.0 + math.exp(-5.0)))
    assert summaries[0].title == "B"


def test_saved_fit_criterion_counts_only_free_parameters() -> None:
    # One fewer free parameter buys 2 AIC units: equal χ² ranks the simpler fit first.
    simple = _saved("s", chi_squared=80.0, npar=2, fixed_bg=True)
    full = _saved("f", chi_squared=80.0)
    # n is 81 for both (ndof + npar), so the two share one data key.
    ranked = _summarise_saved(full, simple, first="f", metric=SelectionMetric.AIC)
    assert [summary.key for summary in ranked] == ["s", "f"]
    assert ranked[1].delta == pytest.approx(2.0)


def test_saved_fits_rank_within_their_own_window_and_leave_lone_fits_unranked() -> None:
    a = _saved("a", chi_squared=90.0)
    b = _saved("b", chi_squared=80.0)
    other = _saved("w", chi_squared=10.0, window=(0.5, 8.0))
    legacy = _saved("l", chi_squared=5.0, window=None)
    legacy.result.pop("input_attribution")
    summaries = _summarise_saved(other, a, legacy, b, first="a")
    # a's data group leads; a fit alone in its window, or with no key, is not ranked.
    assert [summary.key for summary in summaries] == ["b", "a", "w", "l"]
    assert [summary.delta for summary in summaries[2:]] == [math.inf, math.inf]
    assert [summary.weight for summary in summaries[2:]] == [0.0, 0.0]
    assert math.isnan(summaries[3].metric_value)


def test_saved_fit_rows_split_fitted_from_fixed_with_bound_flags() -> None:
    (summary,) = _summarise_saved(_saved("a", chi_squared=80.0, fixed_bg=True))
    assert summary.names(ParameterRole.FITTED) == ("A_1", "Lambda")
    assert summary.names(ParameterRole.FIXED) == ("A_bg",)
    lam = summary.parameters[1]
    assert lam.values == (Estimate(0.2, 0.01),)
    assert lam.flags == (ParameterFlag.AT_LOWER_BOUND,)
    assert summary.gate_passed is None and not summary.runs[0].curves


def test_saved_fit_curves_span_the_window_and_carry_residuals() -> None:
    curves = saved_fit_curves(_saved("a", chi_squared=80.0, window=(1.0, 6.0)), _dataset(701))
    x, y = curves.fit
    assert (x[0], x[-1]) == (1.0, 6.0)
    assert y[0] == pytest.approx(20.0 * math.exp(-0.2) + 1.0)
    # The data was generated with Lambda = 0.2 on run 701: the residuals vanish,
    # up to linear interpolation of the dense curve.
    assert np.allclose(curves.residuals[1], 0.0, atol=1e-4)
    # A fit with no recorded window is drawn over the whole record.
    legacy = saved_fit_curves(_saved("l", chi_squared=80.0, window=None), _dataset(701))
    assert (legacy.fit[0][0], legacy.fit[0][-1]) == (0.0, 8.0)


@pytest.mark.parametrize("keep_first", [True, False])
@pytest.mark.parametrize("with_validity", [True, False])
def test_saved_fit_draws_one_retained_centre_at_an_open_window_edge(keep_first, with_validity):
    time = np.arange(1.0, 4.0)
    data = MuonDataset(
        time,
        np.array([3.0, 4.0, 5.0]),
        np.ones(3),
        ratio_validity=RatioValidity([RatioReason.USABLE] * 3) if with_validity else None,
    )
    endpoint = time[0] if keep_first else time[-1]
    lower = None if keep_first else np.nextafter(endpoint, np.inf)
    upper = np.nextafter(endpoint, -np.inf) if keep_first else None
    model = CompositeModel(["Constant"])
    parameters = ParameterSet([Parameter(model.param_names[0], 2.0, fixed=True)])
    result = FitEngine().fit(data, model.function, parameters, t_min=lower, t_max=upper)
    slot = FitSlot(
        model=model.to_dict(),
        result=fit_result_summary(result),
        fit_range={"min": lower, "max": upper},
    )

    assert saved_fit_matches(slot, data)
    curves = saved_fit_curves(slot, data)
    assert np.all(np.diff(curves.fit[0]) >= 0)
    np.testing.assert_array_equal(curves.residuals[0], [endpoint])
    np.testing.assert_array_equal(curves.residuals[1], [endpoint])


@pytest.mark.parametrize(
    ("time", "lower", "display_lower", "first"),
    [
        (np.array([1 - 1.5e-12, 1 - 0.75e-12, 2, 3]), 1.0, 1.0, 1),
        (np.array([0.167999994, 0.2, 0.3]), 0.167999994, 0.168, 0),
    ],
)
def test_saved_fit_residuals_use_only_verified_recorded_support(time, lower, display_lower, first):
    data = MuonDataset(time, np.full(time.size, 3.0), np.ones(time.size))
    model = CompositeModel(["Constant"])
    parameters = ParameterSet([Parameter(model.param_names[0], 2.0, fixed=True)])
    fit = FitEngine().fit(data, model.function, parameters, t_min=lower)
    slot = FitSlot(
        model=model.to_dict(),
        result=fit_result_summary(fit),
        fit_range={"min": display_lower, "max": None},
    )

    assert saved_fit_matches(slot, data)
    curves = saved_fit_curves(slot, data)
    np.testing.assert_array_equal(curves.residuals[0], time[first:])
    np.testing.assert_array_equal(curves.residuals[1], fit.residuals)


@pytest.mark.parametrize(
    ("time", "bounds", "display"),
    [
        (np.array([0.0996, 0.1004, 0.1008, 0.1014]), (0.0996, 0.1014), (0.100, 0.101)),
        (np.array([0.1000, 0.1004, 0.1008, 0.1010]), (0.1004, 0.1008), (0.100, 0.101)),
        (np.array([0.1002, 0.1202, 0.1402, 0.1602]), (0.1004, 0.170), (0.100, 0.170)),
        (np.array([-TIME_WINDOW_ATOL_US, 0.02, 0.04]), (0.0002, 0.05), (0.0, 0.05)),
        (np.array([-0.04, -0.02, TIME_WINDOW_ATOL_US]), (-0.05, -0.0002), (-0.05, 0.0)),
        (np.array([0, 1, 2]), (0.0002, 2.1), (0.0, 2.1)),
    ],
    ids=[
        "omitted-centres",
        "extra-centres",
        "sparse-extra-centre",
        "zero-lower",
        "zero-upper",
        "integer-grid",
    ],
)
def test_saved_time_window_recovers_verified_support_without_a_crop_recipe(time, bounds, display):
    data = MuonDataset(time, np.full(time.size, 3.0), np.ones(time.size))
    model = CompositeModel(["Constant"])
    parameters = ParameterSet([Parameter(model.param_names[0], 2.0, fixed=True)])
    fit = FitEngine().fit(data, model.function, parameters, t_min=bounds[0], t_max=bounds[1])
    slot = FitSlot(
        model=model.to_dict(),
        result=fit_result_summary(fit),
        fit_range={"min": display[0], "max": display[1]},
    )
    observations = saved_fit_observations(slot, data)
    assert observations is not None
    restored = saved_fit_time_window(slot, data, model, observations)
    np.testing.assert_array_equal(data.time[data.window_mask(*restored)], observations.support.time)
    assert tuple(round(value, 3) for value in restored) == display
    assert saved_fit_time_window(slot, data, model, None) == display


def test_legacy_saved_fits_without_structured_results_are_listed_unranked() -> None:
    """A v5-era slot (result HTML only) or a model-only slot lists and draws from its table."""
    table = [
        {"name": "A_1", "value": 20.0, "fixed": False},
        {"name": "Lambda", "value": 0.2, "fixed": False},
        {"name": "A_bg", "value": 1.0, "fixed": True},
    ]
    html_only = FitSlot(model=dict(_EXP_MODEL), parameters=table, result={"result_html": "<b/>"})
    html_only.fit_id = "h"
    model_only = FitSlot(model=dict(_EXP_MODEL), parameters=table)
    model_only.fit_id = "m"
    new = _saved("a", chi_squared=80.0)

    summaries = _summarise_saved(new, html_only, model_only)
    legacy = {summary.key: summary for summary in summaries if summary.key != "a"}
    assert all(summary.delta == math.inf for summary in legacy.values())
    assert math.isnan(legacy["h"].runs[0].reduced_chi_squared)
    # No uncertainties were recorded, so the table's Fix splits fitted from fixed.
    assert legacy["m"].names(ParameterRole.FIXED) == ("A_bg",)
    assert saved_fit_curves(html_only, _dataset(701)) is not None


def test_a_saved_fit_with_no_model_or_values_has_no_curve() -> None:
    no_model = FitSlot(result={"result_html": "<b/>"}, fit_id="x")
    short_table = FitSlot(model=dict(_EXP_MODEL), parameters=[{"name": "A_1", "value": 1.0}])
    assert saved_fit_model(no_model) is None
    assert saved_fit_model(short_table) is None
    assert saved_fit_curves(no_model, _dataset(701)) is None


@pytest.mark.parametrize(
    "first_objective,objective", [("gaussian", "poisson"), ("gaussian", None), (None, None)]
)
def test_saved_fits_with_different_or_unknown_objectives_do_not_rank_together(
    first_objective, objective
):
    a, b = _saved("a", chi_squared=80.0), _saved("b", chi_squared=82.0)
    a.result["objective"] = first_objective
    b.result["objective"] = objective
    summaries = _summarise_saved(a, b)
    assert all(math.isinf(row.delta) and row.weight == 0.0 for row in summaries)
