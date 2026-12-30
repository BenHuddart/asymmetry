"""The fit wizards fit an ``OscillatoryField`` field; only the magnet's field is held."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting import global_fit_wizard as wizard
from asymmetry.core.fitting.applied_field import fields_at_measured_lines
from asymmetry.core.fitting.component_tags import FieldGeometry
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.fit_wizard import (
    CandidateTemplate,
    TemplateSeedContext,
    _initial_parameters_for_template,
    build_fit_wizard_recommendation,
    fingerprint_spectrum,
)
from asymmetry.core.fitting.spectral import field_gauss_to_frequency_mhz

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


def _fitted_baseline(dataset: MuonDataset, model: CompositeModel):
    recommendation = build_fit_wizard_recommendation(dataset, current_model=model, max_workers=1)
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


def test_a_smooth_decay_is_not_fitted_by_a_fraction_of_a_precession() -> None:
    time = np.linspace(0.01, 8.0, 800)
    dataset = _one_line_run((0.0, "Zero field"), 290.0)
    noise = np.random.default_rng(1).normal(0.0, dataset.error)
    dataset.asymmetry = 20.0 * np.exp(-0.2 * time) + 2.0 + noise
    assert _fitted_baseline(dataset, ONE_LINE).disqualification_reasons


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


def test_an_entered_field_picks_the_nearest_line() -> None:
    lines = SimpleNamespace(
        peaks=[
            SimpleNamespace(frequency_mhz=field_gauss_to_frequency_mhz(field))
            for field in (290.0, 180.0)
        ]
    )
    assert fields_at_measured_lines({"field": 200.0}, lines) == pytest.approx({"field": 180.0})
    assert fields_at_measured_lines(
        {"field_1": 200.0, "field_2": 260.0, "field_3": 500.0}, lines
    ) == pytest.approx({"field_1": 180.0, "field_2": 290.0, "field_3": 500.0})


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
