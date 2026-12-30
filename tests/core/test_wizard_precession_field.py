"""The fit wizards fit an ``OscillatoryField`` field; only the magnet's field is held."""

from __future__ import annotations

import numpy as np
import pytest

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting import global_fit_wizard as wizard
from asymmetry.core.fitting.applied_field import precession_field_names
from asymmetry.core.fitting.component_tags import FieldGeometry, PhysicsClass
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.fit_wizard import (
    CandidateTemplate,
    TemplateSeedContext,
    _apply_frequency_support_disqualifiers,
    _initial_parameters_for_template,
    build_fit_wizard_recommendation,
    fingerprint_spectrum,
)
from asymmetry.core.fitting.global_search.form_roles import form_roles
from asymmetry.core.fitting.series_start_values import initial_parameter_sets_for_candidate
from asymmetry.core.fitting.spectral import (
    field_gauss_to_frequency_mhz,
    frequency_mhz_to_field_gauss,
)
from asymmetry.core.fitting.wizard_scope import WizardScope

ONE_LINE = CompositeModel.from_expression("OscillatoryField + Constant")
TWO_LINES = CompositeModel.from_expression("OscillatoryField + OscillatoryField + Constant")
RECORDED = [(0.0, "Zero field"), (200.0, "Transverse")]


def _run(
    model: CompositeModel, recorded: tuple[float, str], run: int = 1, **truth: float
) -> MuonDataset:
    time = np.linspace(0.01, 8.0, 800)
    error = np.full_like(time, 0.3)
    noise = np.random.default_rng(run).normal(0.0, error)
    field, direction = recorded
    return MuonDataset(
        time=time,
        asymmetry=model.function(time, **truth) + noise,
        error=error,
        metadata={
            "run_number": run,
            "run_label": str(run),
            "temperature": 5.0 * run,
            "field": field,
            "field_direction": direction,
        },
    )


def _one_line_run(recorded: tuple[float, str], field: float, run: int = 1) -> MuonDataset:
    return _run(ONE_LINE, recorded, run, A_1=20.0, field=field, phase=0.0, A_bg=2.0)


def _seeded(expression: str, field_gauss: float | None, geometry: FieldGeometry | None):
    model = CompositeModel.from_expression(expression)
    dataset = _one_line_run((200.0, "Transverse"), 290.0)
    return _initial_parameters_for_template(
        dataset,
        fingerprint_spectrum(dataset),
        CandidateTemplate(key="current_model", title="", category="", rationale="", model=model),
        seed_context=TemplateSeedContext(field_gauss=field_gauss, geometry=geometry),
    )


#: The wizard always fits the current model; the other families only cost time here.
SCOPE = WizardScope(physics=frozenset({PhysicsClass.GENERIC_RELAXATION}))


def _fitted_baseline(dataset: MuonDataset, model: CompositeModel):
    recommendation = build_fit_wizard_recommendation(
        dataset, current_model=model, scope=SCOPE, max_workers=1
    )
    (baseline,) = [
        row for row in recommendation.assessments if row.template.is_current_model_baseline
    ]
    return baseline


@pytest.mark.parametrize("recorded", RECORDED)
def test_fit_wizard_recovers_the_precession_field(recorded) -> None:
    fit = _fitted_baseline(_one_line_run(recorded, 290.0), ONE_LINE).fit_result
    assert not fit.parameters["field"].fixed
    assert abs(fit.parameters["field"].value - 290.0) < 4.0 * fit.uncertainties["field"]
    assert fit.reduced_chi_squared == pytest.approx(1.0, abs=0.2)


def test_two_lines_settle_on_their_own_fields() -> None:
    dataset = _run(
        TWO_LINES,
        (200.0, "Transverse"),
        A_1=12.0, field_1=290.0, phase_1=0.0, A_2=8.0, field_2=180.0, phase_2=0.0, A_bg=2.0,
    )  # fmt: skip
    fit = _fitted_baseline(dataset, TWO_LINES).fit_result
    fitted = sorted(fit.parameters[name].value for name in ("field_1", "field_2"))
    assert fitted == pytest.approx([180.0, 290.0], abs=1.0)


def test_lines_without_a_measurement_start_apart() -> None:
    """Equal starting fields make the two lines interchangeable, so neither can move away."""
    parameters = _seeded("OscillatoryField + OscillatoryField + Constant", 200.0, FieldGeometry.TF)
    first, second = parameters["field_1"], parameters["field_2"]
    assert first.value == pytest.approx(200.0)
    assert second.value > first.value
    assert not first.fixed and not second.fixed


@pytest.mark.parametrize("carrier", ["MuoniumTF", "VortexLattice"])
def test_only_the_applied_field_is_held_beside_a_precession_field(carrier) -> None:
    parameters = _seeded(f"{carrier} + OscillatoryField + Constant", 200.0, FieldGeometry.TF)
    assert (parameters["field_1"].value, parameters["field_1"].fixed) == (200.0, True)
    assert not parameters["field_2"].fixed


def test_a_fitted_field_needs_a_supporting_line() -> None:
    dataset = _one_line_run(RECORDED[0], 290.0)
    row = _fitted_baseline(dataset, ONE_LINE)
    assert not row.disqualification_reasons
    (unsupported,) = _apply_frequency_support_disqualifiers(dataset, (row,), None)
    assert unsupported.disqualification_reasons == (
        "field = 3.931 MHz has no supporting detected spectral peak",
    )


@pytest.mark.integration
@pytest.mark.parametrize("recorded", RECORDED)
@pytest.mark.parametrize("entered", [{}, {"field": 285.0}, {"field": 100.0}])
def test_global_wizard_recovers_each_runs_field(recorded, entered) -> None:
    truth = {1: 290.0, 2: 280.0, 3: 270.0}
    recommendation = wizard.build_global_fit_wizard_recommendation(
        [_one_line_run(recorded, field, run) for run, field in truth.items()],
        current_model=ONE_LINE,
        current_values=entered,
        selected_template_keys=("current_model",),
    )
    row = recommendation.recommended_assessment
    assert "field" in row.local_param_names
    for run, field in truth.items():
        fit = row.fit_results_by_run[run]
        assert abs(fit.parameters["field"].value - field) < 4.0 * fit.uncertainties["field"]


@pytest.mark.integration
def test_global_wizard_keeps_two_lines_apart_in_every_run() -> None:
    truth = {1: (290.0, 180.0), 2: (280.0, 175.0), 3: (270.0, 170.0)}
    recommendation = wizard.build_global_fit_wizard_recommendation(
        [
            _run(
                TWO_LINES, RECORDED[1], run,
                A_1=12.0, field_1=first, phase_1=0.0, A_2=8.0, field_2=second, phase_2=0.0, A_bg=2.0,
            )
            for run, (first, second) in truth.items()
        ],
        current_model=TWO_LINES,
        current_values={"field_1": 300.0, "field_2": 200.0},
        selected_template_keys=("current_model",),
    )  # fmt: skip
    for run, fields in truth.items():
        parameters = recommendation.recommended_assessment.fit_results_by_run[run].parameters
        fitted = (parameters["field_1"].value, parameters["field_2"].value)
        assert fitted == pytest.approx(fields, abs=0.1)


MIXED = CompositeModel.from_expression("Oscillatory + OscillatoryField + Constant")


def _two_line_run(second_amplitude: float = 8.0, run: int = 1) -> MuonDataset:
    return _run(
        TWO_LINES, RECORDED[1], run,
        A_1=12.0, field_1=290.0, phase_1=0.0,
        A_2=second_amplitude, field_2=180.0, phase_2=0.0, A_bg=2.0,
    )  # fmt: skip


def _starts(
    dataset: MuonDataset,
    model: CompositeModel,
    values: dict[str, float],
    *,
    bounds: dict[str, tuple[float, float]] | None = None,
    fixed: tuple[str, ...] = (),
    **options,
) -> dict[str, float]:
    parameters = initial_parameter_sets_for_candidate(
        [dataset],
        {1: fingerprint_spectrum(dataset)},
        CandidateTemplate(key="current_model", title="", category="", rationale="", model=model),
        current_values=values,
        parameter_bounds=bounds or {},
        fixed_param_names=fixed,
        **options,
    )[1]
    return {name: parameters[name].value for name in precession_field_names(model)}


def test_a_frequency_and_a_field_term_fit_different_lines() -> None:
    fit = _fitted_baseline(_two_line_run(), MIXED).fit_result
    lines = [
        frequency_mhz_to_field_gauss(fit.parameters["frequency"].value),
        fit.parameters["field"].value,
    ]
    assert sorted(lines) == pytest.approx([180.0, 290.0], abs=1.0)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        # The strongest line, until a value picks another.
        ({}, 290.0),
        ({"field": 200.0}, 180.0),
        ({"field": 260.0}, 290.0),
    ],
)
def test_an_entered_field_picks_the_nearest_line(values, expected) -> None:
    starts = _starts(_two_line_run(), ONE_LINE, values)
    assert starts["field"] == pytest.approx(expected, abs=1.0)


def test_entered_fields_keep_their_order() -> None:
    starts = _starts(_two_line_run(), TWO_LINES, {"field_1": 200.0, "field_2": 260.0})
    assert starts == pytest.approx({"field_1": 180.0, "field_2": 290.0}, abs=1.0)


def test_a_line_picked_for_one_term_is_not_given_to_the_other() -> None:
    starts = _starts(_two_line_run(), TWO_LINES, {"field_1": 180.0})
    assert starts == pytest.approx({"field_1": 180.0, "field_2": 290.0}, abs=1.0)


def test_a_fixed_field_keeps_its_value_and_its_line() -> None:
    entered = {"field_1": 290.0}
    starts = _starts(_two_line_run(), TWO_LINES, entered, fixed=("field_1",))
    assert starts == pytest.approx({"field_1": 290.0, "field_2": 180.0}, abs=1.0)
    # Less than one cycle in the record, which only a fitted field must complete.
    starts = _starts(_two_line_run(), ONE_LINE, {"field": 2.0}, fixed=("field",))
    assert starts == {"field": 2.0}


@pytest.mark.parametrize("amplitude", [0.0, 20.0])
def test_terms_entered_at_one_field_start_apart(amplitude) -> None:
    dataset = _run(ONE_LINE, RECORDED[1], A_1=amplitude, field=290.0, phase=0.0, A_bg=2.0)
    starts = _starts(dataset, TWO_LINES, {"field_1": 290.0, "field_2": 290.0})
    # One resolution element of the 8 µs record is 9.2 G.
    assert abs(starts["field_1"] - starts["field_2"]) > 9.0


def test_a_start_stays_inside_the_entered_bounds() -> None:
    bounds = {"field": (200.0, 400.0)}
    starts = _starts(_two_line_run(), ONE_LINE, {"field": 220.0}, bounds=bounds)
    assert starts["field"] == pytest.approx(290.0, abs=1.0)
    starts = _starts(_two_line_run(), ONE_LINE, {"field": 220.0}, bounds={"field": (200.0, 250.0)})
    assert starts["field"] == 220.0


def test_a_declared_frequency_is_a_line_the_entered_field_can_pick() -> None:
    dataset = _one_line_run(RECORDED[1], 290.0)
    declared = (field_gauss_to_frequency_mhz(180.0),)
    starts = _starts(dataset, ONE_LINE, {"field": 185.0}, user_frequencies_mhz=declared)
    assert starts["field"] == pytest.approx(180.0, abs=1.0)


def test_a_precession_field_stays_below_the_nyquist_frequency() -> None:
    parameters = _seeded("OscillatoryField + Constant", 200.0, FieldGeometry.TF)
    # 800 points over 7.99 µs resolve up to 50 MHz.
    assert parameters["field"].max == pytest.approx(frequency_mhz_to_field_gauss(49.0), rel=0.01)


def test_global_wizard_holds_a_file_field_at_each_runs_record() -> None:
    datasets = [
        _one_line_run((recorded, "Transverse"), field, run)
        for run, recorded, field in ((1, 200.0, 290.0), (2, 210.0, 280.0))
    ]
    for dataset in datasets:
        dataset.metadata["temperature"] = 5.0
    recommendation = wizard.build_global_fit_wizard_recommendation(
        datasets,
        current_model=ONE_LINE,
        current_values={"field": 200.0},
        current_parameter_types={"field": "File"},
        selected_template_keys=("current_model",),
    )
    rows = recommendation.optimized_assessments()
    assert rows
    for row in rows:
        held = [row.fit_results_by_run[run].parameters["field"] for run in (1, 2)]
        assert [(field.value, field.fixed) for field in held] == [(200.0, True), (210.0, True)]
        assert form_roles(row, datasets)["field"] == "File"


def test_global_wizard_holds_a_field_declared_fixed() -> None:
    recommendation = wizard.build_global_fit_wizard_recommendation(
        [_one_line_run(RECORDED[1], field, run) for run, field in ((1, 290.0), (2, 280.0))],
        current_model=ONE_LINE,
        current_values={"field": 285.0},
        current_parameter_types={"field": "Fixed"},
        selected_template_keys=("current_model",),
    )
    for row in recommendation.optimized_assessments():
        for fit in row.fit_results_by_run.values():
            assert (fit.parameters["field"].value, fit.parameters["field"].fixed) == (285.0, True)
