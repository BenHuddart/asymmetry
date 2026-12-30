"""Every line term of a current model starts on a detected line of its own."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting import global_fit_wizard as wizard
from asymmetry.core.fitting.component_tags import PhysicsClass
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.engine import FitEngine
from asymmetry.core.fitting.fit_wizard import (
    CandidateTemplate,
    _field_seed_context,
    _initial_parameters_for_template,
    build_fit_wizard_recommendation,
    fingerprint_spectrum,
)
from asymmetry.core.fitting.series_start_values import initial_parameter_sets_for_candidate
from asymmetry.core.fitting.wizard_scope import WizardScope

ONE_LINE = CompositeModel.from_expression("Oscillatory + Constant")
TWO_LINES = CompositeModel.from_expression("Oscillatory + Oscillatory + Constant")
#: The wizard always fits the current model; the other families only cost time here.
SCOPE = WizardScope(physics=frozenset({PhysicsClass.GENERIC_RELAXATION}))
ONE_LINE_MHZ = {1: 3.9, 2: 3.8, 3: 3.7}


def _run(model: CompositeModel, run: int, **truth: float) -> MuonDataset:
    time = np.linspace(0.01, 8.0, 800)
    error = np.full_like(time, 0.3)
    return MuonDataset(
        time=time,
        asymmetry=model.function(time, **truth) + np.random.default_rng(run).normal(0.0, error),
        error=error,
        metadata={
            "run_number": run,
            "run_label": str(run),
            "temperature": 5.0 * run,
            "field": 0.0,
            "field_direction": "Zero field",
        },
    )


def _one_line_series() -> list[MuonDataset]:
    return [
        _run(ONE_LINE, run, A_1=20.0, frequency=frequency, phase=0.0, A_bg=2.0)
        for run, frequency in ONE_LINE_MHZ.items()
    ]


def _two_line_run(run: int = 1, first: float = 3.9) -> MuonDataset:
    return _run(
        TWO_LINES, run,
        A_1=12.0, frequency_1=first, phase_1=0.0,
        A_2=8.0, frequency_2=2.4, phase_2=0.0, A_bg=2.0,
    )  # fmt: skip


def _optimised(datasets, model, values, **options):
    recommendation = wizard.build_global_fit_wizard_recommendation(
        datasets,
        current_model=model,
        current_values=values,
        selected_template_keys=("current_model",),
        **options,
    )
    return recommendation.recommended_assessment.fit_results_by_run


def _frequencies(fit) -> list[float]:
    return [p.value for p in fit.parameters if p.name.startswith("frequency")]


@pytest.mark.parametrize("entered", [{}, {"frequency": 1.0}, {"frequency": 3.85}])
def test_global_wizard_recovers_each_runs_frequency(entered) -> None:
    fits = _optimised(_one_line_series(), ONE_LINE, entered)
    fitted = [_frequencies(fits[run])[0] for run in ONE_LINE_MHZ]
    assert fitted == pytest.approx(list(ONE_LINE_MHZ.values()), abs=0.01)


@pytest.mark.parametrize(
    "expression",
    ["Oscillatory + Oscillatory", "Oscillatory + Bessel", "Bessel + Oscillatory"],
)
def test_fit_wizard_separates_two_lines(expression) -> None:
    model = CompositeModel.from_expression(f"{expression} + Constant")
    dataset = _run(
        model, 1,
        A_1=12.0, frequency_1=3.9, phase_1=0.0,
        A_2=8.0, frequency_2=2.4, phase_2=0.0, A_bg=2.0,
    )  # fmt: skip
    recommendation = build_fit_wizard_recommendation(
        dataset, current_model=model, scope=SCOPE, max_workers=1
    )
    (row,) = [row for row in recommendation.assessments if row.template.is_current_model_baseline]
    assert sorted(_frequencies(row.fit_result)) == pytest.approx([2.4, 3.9], abs=0.01)
    assert row.fit_result.reduced_chi_squared == pytest.approx(1.0, abs=0.2)


@pytest.mark.parametrize("entered", [{}, {"frequency_1": 1.0, "frequency_2": 1.0}])
def test_global_wizard_separates_two_lines(entered) -> None:
    fits = _optimised([_two_line_run(1), _two_line_run(2, 3.8)], TWO_LINES, entered)
    for run, first in ((1, 3.9), (2, 3.8)):
        assert sorted(_frequencies(fits[run])) == pytest.approx([2.4, first], abs=0.01)


def test_a_wizard_template_moves_only_to_a_line_the_user_picked() -> None:
    dataset = _one_line_series()[2]
    template = CandidateTemplate(
        key="oscillatory_constant", title="", category="", rationale="", model=ONE_LINE
    )

    def start(values, **options):
        parameters = initial_parameter_sets_for_candidate(
            [dataset],
            {3: fingerprint_spectrum(dataset)},
            template,
            current_values=values,
            parameter_bounds={},
            fixed_param_names=(),
            **options,
        )[3]
        return parameters["frequency"]

    own = _initial_parameters_for_template(
        dataset, fingerprint_spectrum(dataset), template, _field_seed_context(dataset)
    )["frequency"]
    unchosen = start({})
    assert (unchosen.value, unchosen.min, unchosen.max) == (own.value, own.min, own.max)
    assert start({"frequency": 3.85}).value == pytest.approx(3.7, abs=0.02)
    declared = start({"frequency": 6.2}, user_frequencies_mhz=(6.0,))
    assert declared.value == pytest.approx(6.0, abs=0.02)


def test_an_entered_frequency_is_kept_when_it_is_fixed() -> None:
    # 0.01 MHz completes less than one cycle here, which only a fitted line must.
    for held in (3.85, 0.01):
        fits = _optimised(
            _one_line_series()[:2],
            ONE_LINE,
            {"frequency": held},
            current_parameter_types={"frequency": "Fixed"},
        )
        assert [_frequencies(fit) for fit in fits.values()] == [[held], [held]]


def test_close_typed_frequencies_keep_their_spacing() -> None:
    # 0.06 MHz is half a resolution element of the 8 µs record: one spectral peak.
    datasets = [
        _run(TWO_LINES, run, A_1=12.0, frequency_1=first, phase_1=0.0,
             A_2=8.0, frequency_2=first + 0.06, phase_2=0.0, A_bg=2.0)
        for run, first in ((1, 3.9), (2, 3.7))
    ]  # fmt: skip
    fits = _optimised(datasets, TWO_LINES, {"frequency_1": 3.9, "frequency_2": 3.96})
    assert _frequencies(fits[1]) == pytest.approx([3.9, 3.96], abs=0.01)
    assert _frequencies(fits[2]) == pytest.approx([3.7, 3.76], abs=0.01)


def test_a_term_follows_one_line_when_the_strengths_change_order() -> None:
    datasets = [
        _run(TWO_LINES, run, A_1=12.0, frequency_1=first, phase_1=0.0,
             A_2=second, frequency_2=2.4, phase_2=0.0, A_bg=2.0)
        for run, first, second in ((1, 3.9, 8.0), (2, 3.8, 14.0))
    ]  # fmt: skip
    fits = _optimised(datasets, TWO_LINES, {})
    assert _frequencies(fits[1]) == pytest.approx([2.4, 3.9], abs=0.01)
    assert _frequencies(fits[2]) == pytest.approx([2.4, 3.8], abs=0.01)


def test_typed_frequencies_of_a_product_are_not_moved_to_its_lines() -> None:
    model = CompositeModel.from_expression("Oscillatory * Oscillatory + Constant")
    names = [name for name in model.param_names if name.startswith("frequency")]
    truth = dict.fromkeys(model.param_names, 0.0) | {
        model.param_names[0]: 12.0, names[0]: 3.0, names[1]: 0.8, "A_bg": 2.0
    }  # fmt: skip
    datasets = [_run(model, run, **truth) for run in (1, 2)]
    fits = _optimised(datasets, model, {names[0]: 3.0, names[1]: 0.8})
    for fit in fits.values():
        assert _frequencies(fit) == pytest.approx([3.0, 0.8], abs=0.01)


def test_the_late_oscillatory_rescue_uses_the_declared_frequencies(monkeypatch) -> None:
    datasets = _one_line_series()
    fingerprints = {d.run_number: fingerprint_spectrum(d) for d in datasets}
    template = CandidateTemplate(
        key="oscillatory_constant", title="", category="Oscillatory", rationale="", model=ONE_LINE
    )
    scout = SimpleNamespace(template=template)
    monkeypatch.setattr(wizard, "_oscillatory_rescue_scout", lambda *_a, **_k: (scout, (1, 2, 3)))
    monkeypatch.setattr(wizard, "_oscillatory_rescue_templates", lambda *_a, **_k: (template,))
    contexts: dict = {}
    wizard._maybe_expand_oscillatory_shortlist(
        datasets,
        templates=[],
        aggregate_fingerprint=fingerprints[1],
        current_model=ONE_LINE,
        fit_engine=FitEngine(),
        initial_assessments={},
        template_contexts=contexts,
        fingerprints_by_run=fingerprints,
        recommendations_by_run={},
        user_frequencies_mhz=(6.0,),
        current_parameter_types={},
        current_values={"frequency": 6.1},
        parameter_bounds={},
        axis_key="temperature",
        metric=wizard.SelectionMetric.AICC,
    )
    starts = [p["frequency"].value for p in contexts["oscillatory_constant"][0].values()]
    assert starts == pytest.approx([6.0] * 3, abs=0.02)


@pytest.mark.integration
@pytest.mark.time_limit(120)
def test_screening_then_optimising_recovers_each_runs_frequency() -> None:
    """The application's sequence: per-run tables first, then the coupled search on them."""
    datasets = _one_line_series()
    table = wizard.build_or_complete_single_fit_wizard_recommendations_for_global_portfolio(
        datasets, current_model=ONE_LINE
    )
    fits = _optimised(
        datasets,
        ONE_LINE,
        {"frequency": 1.0},
        portfolio=table.portfolio,
        single_fit_recommendations_by_run=table.recommendations_by_run,
    )
    fitted = [_frequencies(fits[run])[0] for run in ONE_LINE_MHZ]
    assert fitted == pytest.approx(list(ONE_LINE_MHZ.values()), abs=0.01)
