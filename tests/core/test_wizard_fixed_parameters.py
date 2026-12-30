"""No seeding step of the fit wizards may move a parameter that is held fixed."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting import global_fit_wizard as wizard
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.engine import FitEngine, FitResult
from asymmetry.core.fitting.fit_wizard import (
    CandidateTemplate,
    _parameter_variants,
    fingerprint_spectrum,
)
from asymmetry.core.fitting.global_search.surrogate import CollapseResult
from asymmetry.core.fitting.global_search.trend_objective import SelectionObjective
from asymmetry.core.fitting.likelihood import Objective
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.fitting.series_start_values import configured_single_fit_parameter_set

_TRUTH = {"A_1": 18.0, "Delta": 0.39, "nu": 0.2, "A_bg": 4.0}
_NAMES = ("A_1", "Delta", "nu", "B_L", "A_bg")


def _template(expression: str = "DynamicGaussianKT + Constant") -> CandidateTemplate:
    model = CompositeModel.from_expression(expression)
    return CandidateTemplate(
        key="dynamic_gkt_constant", title=expression, category="", rationale="", model=model
    )


def lf_scan(
    fields_gauss: tuple[float, ...], *, hop_rates: tuple[float, ...] = (), seed: int = 11
) -> list[MuonDataset]:
    model = _template().model
    rng = np.random.default_rng(seed)
    hop_rates = hop_rates or (_TRUTH["nu"],) * len(fields_gauss)
    time = np.linspace(0.02, 12.0, 300)
    # Counting errors grow as the muons decay (lifetime 2.197 µs).
    error = 0.15 * np.exp(time / (2.0 * 2.197))
    return [
        MuonDataset(
            time=time,
            asymmetry=model.function(time, **{**_TRUTH, "B_L": field, "nu": rate})
            + rng.normal(0.0, error),
            error=error,
            metadata={
                "run_number": run,
                "run_label": str(run),
                "temperature": 5.0,
                "field": field,
                "field_direction": "Longitudinal",
            },
        )
        for run, (field, rate) in enumerate(zip(fields_gauss, hop_rates, strict=True), start=1)
    ]


def _parameters(field_gauss: float, *, fixed: bool = True) -> ParameterSet:
    values = {**_TRUTH, "B_L": field_gauss}
    return ParameterSet(
        [Parameter(n, values[n], min=0.0, max=100.0, fixed=fixed and n == "B_L") for n in _NAMES]
    )


@pytest.mark.parametrize("expression", ["Exponential + Exponential", "Exponential + Gaussian"])
def test_mixture_start_variants_keep_fixed_values(expression) -> None:
    template = _template(f"{expression} + Constant")
    for pinned in template.model.param_names:
        base = ParameterSet(
            [
                Parameter(name, 1.0, min=0.0, max=10.0, fixed=name == pinned)
                for name in template.model.param_names
            ]
        )
        variants = _parameter_variants(base, template=template)
        assert len(variants) > 1
        assert [variant[pinned].value for variant in variants] == [1.0] * len(variants)


def test_neighbouring_run_does_not_lend_its_field() -> None:
    dataset = lf_scan((3.0,))[0]
    fitted_fields = []

    class _RecordingEngine:
        def fit(self, _dataset, _model, parameters, **_kwargs):
            fitted_fields.append(parameters["B_L"].value)
            return FitResult(
                success=True, objective=Objective.GAUSSIAN, chi_squared=1.0, parameters=parameters
            )

    seed = _parameters(3.0)
    neighbour = _parameters(2.5)
    neighbour["Delta"].value = 0.5
    wizard._best_single_run_fit_result(
        dataset,
        _template(),
        fit_engine=_RecordingEngine(),
        seed_params=seed,
        base_params=seed,
        global_names=_NAMES,
        fixed_param_names=(),
        previous_success=neighbour,
    )
    assert len(fitted_fields) > 1
    assert set(fitted_fields) == {3.0}


@pytest.mark.parametrize("target", ["shared", "local"])
def test_warm_start_keeps_each_runs_field(target) -> None:
    fields = (2.0, 3.0, 4.0)
    datasets = lf_scan(fields)
    base = {run: _parameters(field) for run, field in enumerate(fields, start=1)}
    source = wizard._WarmStartAssessment(
        fit_results_by_run={
            run: FitResult(success=True, objective=Objective.GAUSSIAN, parameters=parameters)
            for run, parameters in base.items()
        },
        global_parameters=_parameters(2.0),
        global_param_names=_NAMES,
        local_param_names=(),
    )
    local = () if target == "shared" else ("B_L",)
    warmed = wizard._warm_start_parameter_sets(
        datasets,
        assessment=source,
        base_by_run=base,
        target_global_names=tuple(name for name in _NAMES if name not in local),
        target_local_names=local,
        fit_engine=FitEngine(),
        template=_template(),
    )
    assert [warmed[run]["B_L"].value for run in base] == list(fields)
    assert all(warmed[run]["B_L"].fixed for run in base)


def test_collapse_warm_start_keeps_the_field_of_a_pinned_run() -> None:
    state = SimpleNamespace(
        prefit_base_by_run={1: _parameters(0.0), 2: _parameters(20.0, fixed=False)},
        template=_template(),
        fixed_param_names=(),
    )
    collapse = CollapseResult(
        subset=("B_L",),
        delta_chi2=1.0,
        shared_values={"B_L": 18.0},
        conditional_locals_by_run={1: {}, 2: {}},
        diagonal_fallback_runs=frozenset(),
    )
    seeded = wizard._collapse_warm_start_parameter_sets(
        lf_scan((0.0, 20.0)),
        state,
        collapse,
        global_param_names=("B_L",),
        local_param_names=tuple(name for name in _NAMES if name != "B_L"),
    )
    assert [seeded[run]["B_L"].value for run in (1, 2)] == [0.0, 18.0]


@pytest.mark.parametrize(
    ("declared", "expected"), [((), [5.0, 20.0, 40.0]), (("B_L",), [10.0] * 3)]
)
def test_only_a_declared_pin_overrides_the_recorded_field(declared, expected) -> None:
    datasets = lf_scan((5.0, 20.0, 40.0))
    configured = [
        configured_single_fit_parameter_set(
            dataset,
            fingerprint_spectrum(dataset),
            _template(),
            current_values={**_TRUTH, "B_L": 10.0},
            parameter_bounds={"B_L": (0.0, 15.0)},
            fixed_param_names=declared,
            seeded_values={"B_L": 2.0, "Delta": 0.4},
            seeded_values_override_current=override,
        )
        for dataset in datasets
        for override in (False, True)
    ]
    assert [parameters["B_L"].value for parameters in configured[::2]] == expected
    assert [parameters["B_L"].value for parameters in configured[1::2]] == expected
    assert all(parameters["B_L"].fixed for parameters in configured)


def test_entered_precession_fields_are_not_applied_fields() -> None:
    """``OscillatoryField.field`` is a fitted internal field, not the magnet's."""
    dataset = lf_scan((20.0,))[0]
    parameters = configured_single_fit_parameter_set(
        dataset,
        fingerprint_spectrum(dataset),
        _template("OscillatoryField + OscillatoryField + Constant"),
        current_values={"field_1": 200.0, "field_2": 260.0},
        parameter_bounds={},
        fixed_param_names=(),
    )
    assert (parameters["field_1"].value, parameters["field_2"].value) == (200.0, 260.0)


@pytest.mark.parametrize(
    ("screened", "reusable"),
    [
        (_parameters(3.0), True),
        (_parameters(2.0), False),
        (_parameters(3.0, fixed=False), False),
    ],
)
def test_screening_fits_are_reused_only_when_they_held_the_same_pins(screened, reusable) -> None:
    assessment = SimpleNamespace(
        prescreen_only=True,
        fit_results_by_run={
            1: FitResult(success=True, objective=Objective.GAUSSIAN, parameters=screened)
        },
    )
    results = wizard._separable_prescreen_results_for_template(
        lf_scan((3.0,)), assessment, base_by_run={1: _parameters(3.0)}, resolution_matches=True
    )
    assert (results is not None) == reusable


@pytest.mark.integration
@pytest.mark.parametrize("objective", list(SelectionObjective))
def test_every_candidate_of_an_lf_scan_reports_the_recorded_fields(objective) -> None:
    fields = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5)
    recommendation = wizard.build_global_fit_wizard_recommendation(
        lf_scan(fields), selected_template_keys=("dynamic_gkt_constant",), objective=objective
    )
    rows = recommendation.optimized_assessments()
    assert rows
    for row in rows:
        fitted = [row.fit_results_by_run[run].parameters["B_L"] for run in range(1, 7)]
        assert [parameter.value for parameter in fitted] == list(fields), row.selection_key
        assert all(parameter.fixed for parameter in fitted)
