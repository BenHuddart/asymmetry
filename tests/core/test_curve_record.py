"""The provenance block names every value's role, and says what was not recorded."""

from __future__ import annotations

import json

import numpy as np
import pytest

import asymmetry
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.curve_record import (
    CurveRecord,
    cross_group_record,
    fitted_range_text,
    summary_record,
    trend_record,
)
from asymmetry.core.fitting.fit_log import FitLog
from asymmetry.core.fitting.parameter_models import (
    CrossGroupFitResult,
    ModelFitRange,
    ParameterCompositeModel,
    ParameterGroupData,
    fit_parameter_model,
    global_fit_parameter_model,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.fitting.trend_result import (
    ColumnErrorSource,
    ErrorMode,
    ParameterModelFitResult,
)
from asymmetry.core.representation import FitSlot, RepresentationType
from asymmetry.core.representation.curve_records import (
    grouped_slot_record,
    series_record,
    slot_record,
)
from asymmetry.core.representation.series import FitSeries

_MODEL = CompositeModel(["Exponential", "Constant"], operators=["+"])
_SUMMARY = {
    "success": True,
    "objective": "gaussian",
    "producing_version": "0.30.0",
    "computation_revision": "33",
    "chi_squared": 508.59847,
    "reduced_chi_squared": 1.0662,
    "ndof": 477,
    "parameters": {"A_1": 24.117238, "Lambda": 0.38767627, "A_bg": 10.0},
    "uncertainties": {"A_1": 0.1963, "Lambda": 0.00279, "A_bg": 0.0},
    "fixed_parameters": ["A_bg"],
}


def _series(**fields) -> FitSeries:
    return FitSeries(
        batch_id="b",
        rep_type=RepresentationType.TIME_FB_ASYMMETRY,
        member_run_numbers=[7],
        canonical_model=_MODEL.to_dict(),
        results_by_run={7: dict(_SUMMARY)},
        **fields,
    )


def test_a_single_fit_states_its_producer_model_range_statistic_and_values():
    slot = FitSlot(model=_MODEL.to_dict(), result=_SUMMARY, fit_range={"min": 0.0, "max": 8.0})

    assert FitLog.curve_lines(slot_record(slot, "time")) == [
        "Fitted by: Asymmetry 0.30.0 (computation revision 33)",
        "Model: A_1*exp(-Lambda*t) + A_bg",
        "Fitted range: 0 to 8 µs",
        "chi^2 = 508.59847",
        "chi^2/nu = 1.0662 (nu = 477)",
        "Parameters:",
        "  A_1    = 24.117238 +/- 0.1963 %",
        "  Lambda = 0.38767627 +/- 0.00279 µs⁻¹",
        "  A_bg   = 10 %                         fixed",
    ]


def test_a_series_marks_global_per_set_local_and_fixed_parameters():
    series = _series(
        param_roles={"A_1": "global", "Lambda": "per set", "A_bg": "local"},
        recipe={"fit_range": {"min": 0.1, "max": None}},
    )
    record = series_record(series, 7)

    # A parameter held constant in this run's fit is fixed whatever its role.
    assert [p.role for p in record.parameters] == ["global", "per set", "fixed"]
    assert record.parameters[2].error is None
    assert record.fit_range == "from 0.1 µs"
    assert series_record(series, 8) is None


def test_a_joint_member_names_its_shared_parameters():
    series = _series(param_roles={"Lambda": "local"}, shared_params={"A_1": "A_common"})
    assert [p.role for p in series_record(series, 7).parameters] == [
        "shared as A_common",
        "local",
        "fixed",
    ]


@pytest.mark.parametrize("many_runs", [False, True])
def test_a_detector_group_keeps_its_roles_in_a_slot_and_in_a_series(many_runs):
    summary = {**_SUMMARY, "fit_range": "0–8 µs"}
    if many_runs:
        series = _series(
            member_kind="groups", param_roles={"Lambda": "global"}, nuisance_params=["A_1"]
        )
        series.results_by_run = {-7001: summary}
        record = series_record(series, -7001)
    else:
        roles = {"A_1": "local", "Lambda": "global"}
        slot = FitSlot(
            model=_MODEL.to_dict(), result={"groups": {"-7001": summary}, "param_roles": roles}
        )
        record = grouped_slot_record(slot, -7001)
        assert grouped_slot_record(slot, -7002) is None
    assert [p.role for p in record.parameters] == ["local", "global", "fixed"]
    assert record.fit_range == "0–8 µs"


def test_a_trend_range_names_its_statistic_and_units():
    model = ParameterCompositeModel(["Linear"])
    names = model.param_names
    result = ParameterModelFitResult(
        success=True,
        chi_squared=4.0,
        reduced_chi_squared=2.0,
        n_points=4,
        parameters=ParameterSet([Parameter(names[0], 1.5), Parameter(names[1], 2.0, fixed=True)]),
        uncertainties={names[0]: 0.25},
        error_mode=ErrorMode.SCATTER.value,
    )
    fit_range = ModelFitRange(
        x_min=1.0,
        x_max=9.0,
        model=model,
        parameters=result.parameters,
        result=result,
        windows=[(1.0, 3.0), (5.0, 9.0)],
    )
    record = trend_record(fit_range, result, "K")

    assert record.fit_range == "1 to 3 K, 5 to 9 K"
    assert record.statistics[0] == "Residual sum of squares = 4"
    assert record.statistics[1].startswith("Residual mean square = 2")
    assert [(p.role, p.error) for p in record.parameters] == [("", 0.25), ("fixed", None)]


def test_a_cross_group_curve_lists_only_its_own_local_values():
    model = ParameterCompositeModel(["Linear"])
    shared, own = model.param_names
    result = CrossGroupFitResult(
        success=True,
        chi_squared=4.2,
        reduced_chi_squared=1.05,
        global_parameters=ParameterSet([Parameter(shared, 0.137)]),
        global_uncertainties={shared: 0.004},
        local_parameters={
            group: ParameterSet([Parameter(own, value)]) for group, value in (("a", 1.0), ("b", 2))
        },
        local_uncertainties={"a": {own: 0.1}, "b": {own: 0.2}},
        n_points=8,
    )
    record = cross_group_record(result, model, "b", fit_range="all data")

    assert [(p.name, p.value, p.error, p.role) for p in record.parameters] == [
        (shared, 0.137, 0.004, "global"),
        (own, 2.0, 0.2, "local"),
    ]
    assert record.statistics[0].endswith("(all groups) = 4.2")


def test_what_an_older_fit_lacks_is_stated_as_not_recorded():
    record = summary_record({"parameters": {"Lambda": 0.5}}, model=None, fit_range=None)
    assert FitLog.curve_lines(record) == [
        "Fitted by: not recorded",
        "Model: not recorded",
        "Fitted range: not recorded",
        "Fit statistic: not recorded",
        "Parameters:",
        "  Lambda = 0.5 +/- not recorded µs⁻¹",
    ]
    assert FitLog.curve_lines(CurveRecord())[-1] == "Parameters: not recorded"
    assert FitLog.curve_lines(CurveRecord(model="A", fitted=False)) == [
        "Model: A",
        "Preview: not fitted",
    ]


def test_an_undefined_reduced_statistic_is_unavailable():
    record = summary_record(
        {**_SUMMARY, "reduced_chi_squared": None, "ndof": 0}, model="A", fit_range=None
    )
    assert record.statistics[1] == "chi^2/nu = unavailable (nu = 0)"


@pytest.mark.parametrize(
    ("windows", "exclude", "text"),
    [
        ([(None, None)], None, "all data"),
        ([(float("nan"), float("inf"))], None, "all data"),
        ([(None, 8.0)], None, "up to 8 µs"),
        ([(0.5, 8.0)], (2.0, 3.0), "0.5 to 8 µs, excluding 2 to 3 µs"),
    ],
)
def test_open_and_excluded_ranges(windows, exclude, text):
    assert fitted_range_text(windows, "µs", exclude=exclude) == text


def test_a_record_survives_the_project_file():
    record = summary_record(
        {**_SUMMARY, "parameters": {"Lambda": np.float64(0.5)}}, model="A", fit_range="all data"
    )
    assert CurveRecord.from_dict(json.loads(json.dumps(record.to_dict()))) == record


@pytest.mark.parametrize(
    ("sources", "effective_variance", "label"),
    [
        (("supplied", "supplied"), False, "Chi-squared"),
        (("assumed", "assumed"), False, "Residual sum of squares"),
        (("supplied", "assumed"), False, "Fit objective"),
        ((), False, "Fit objective"),
        (("supplied", "assumed"), True, "Effective-variance objective"),
    ],
)
def test_a_cross_group_statistic_is_named_from_its_actual_weights(
    sources, effective_variance, label
):
    kinds = {"supplied": ColumnErrorSource.SUPPLIED, "assumed": ColumnErrorSource.ASSUMED_UNIT}
    result = CrossGroupFitResult(
        success=True,
        chi_squared=4.0,
        reduced_chi_squared=1.0,
        uses_effective_variance=effective_variance,
        column_error_sources={str(i): kinds[name] for i, name in enumerate(sources)},
    )
    record = cross_group_record(
        result, ParameterCompositeModel(["Constant"]), "0", fit_range="all data"
    )
    assert record.statistics[0] == f"{label} (all groups) = 4"


@pytest.mark.parametrize(("dof", "stated"), [(None, "1.25"), (0, "unavailable (nu = 0)")])
def test_only_a_fit_without_a_point_count_gives_its_historical_statistic(dof, stated):
    historical = {"reduced_chi_squared": None, "historical_reduced_chi_squared": 1.25, "ndof": dof}
    record = summary_record({**_SUMMARY, **historical}, model="A", fit_range=None)
    assert record.statistics[1] == f"chi^2/nu = {stated}"


def test_trend_and_joint_results_record_the_version_that_made_them():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    model = ParameterCompositeModel(["Constant"])
    trend = fit_parameter_model(x, x, np.ones(4), model, ParameterSet([Parameter("c", 1.0)]))
    groups = [
        ParameterGroupData(
            group_id=name, group_name=name, group_variable_value=0.0, x=x, y=x, yerr=np.ones(4)
        )
        for name in ("a", "b")
    ]
    joint = global_fit_parameter_model(
        groups, model, global_params=["c"], local_params=[], fixed_params={}
    )
    refused = global_fit_parameter_model(
        groups[:1], model, global_params=["c"], local_params=[], fixed_params={}, error_mode="none"
    )
    assert refused.error_mode == "none"
    for result in (trend, joint, refused):
        assert result.producing_version == asymmetry.__version__
        payload = result.to_dict()
        assert type(result).from_dict(payload).producing_version == asymmetry.__version__
        del payload["producing_version"]
        assert type(result).from_dict(payload).producing_version is None
    record = cross_group_record(joint, model, "a", fit_range=None)
    assert record.producing_version == asymmetry.__version__
