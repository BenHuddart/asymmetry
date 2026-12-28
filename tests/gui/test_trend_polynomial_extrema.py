"""Extrema in the model-fit dialog after fitting, reopening and editing."""

from __future__ import annotations

from dataclasses import replace
from threading import current_thread, main_thread

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog

from asymmetry.core.fitting.axis_transforms import IDENTITY, SQUARE, AxisTransform
from asymmetry.core.fitting.parameter_models import (
    CrossGroupFitResult,
    ModelFitRange,
    ParameterCompositeModel,
    ParameterGroupData,
    ParameterModelFit,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.fitting.seeding import seed_trend_parameters
from asymmetry.core.fitting.trend_result import ParameterModelFitResult
from asymmetry.gui.panels.fit_parameters_panel import FitParametersPanel
from asymmetry.gui.panels.model_fit_dialog import ModelFitDialog
from asymmetry.gui.windows.global_parameter_fit_window import GlobalParameterFitWindow
from tests.gui.test_model_fit_dialog import _wait_for_fit
from tests.gui.test_trend_quality_gating_gui import _wait_for_refit

pytestmark = pytest.mark.gui


@pytest.fixture
def cubic_trend(qapp):
    x = np.linspace(-0.3, 0.3, 13)
    y = 1.0 + 2.0 * (x + 0.06) ** 2 + (x + 0.06) ** 3
    model = ParameterCompositeModel(["Cubic"])
    seeds = seed_trend_parameters(model, x, y)
    parameters = ParameterSet([Parameter(name, seed.value) for name, seed in seeds.items()])
    fit_range = ModelFitRange(None, None, model, parameters)

    return x, y, fit_range


@pytest.fixture
def missing_solver(monkeypatch):
    import sys
    from contextlib import contextmanager

    imports = []

    class BrokenSolver:
        def find_spec(self, fullname, path, target=None):
            if fullname == "scipy.optimize":
                imports.append(current_thread())
                raise ImportError("missing test solver")

    @contextmanager
    def block():
        with monkeypatch.context() as blocked:
            blocked.delitem(sys.modules, "scipy.optimize", raising=False)
            blocked.setattr(sys, "meta_path", [BrokenSolver(), *sys.meta_path])
            yield
        assert imports and all(thread is not main_thread() for thread in imports)

    return block


def test_polynomial_solver_import_failure_restores_controls(
    cubic_trend, monkeypatch, missing_solver
):
    from asymmetry.gui.panels import model_fit_dialog

    x, y, fit_range = cubic_trend
    dialog = ModelFitDialog(
        "A",
        "custom:current",
        x,
        y,
        np.full_like(x, 0.002),
        existing_fit=ParameterModelFit("A", "custom:current", ranges=[fit_range]),
    )
    errors = []

    def report(parent, title, text):
        errors.append((title, text))

    monkeypatch.setattr(model_fit_dialog, "_show_warning", report)
    with missing_solver():
        dialog._run_fit(0)
        _wait_for_fit(dialog)

    assert len(errors) == 1 and errors[0][0] == "Fit failed"
    assert "missing test solver" in errors[0][1]
    assert dialog._param_table.isEnabled()
    assert fit_range.result is None
    dialog._run_fit(0)
    _wait_for_fit(dialog)
    assert fit_range.result.success
    dialog.close()


def test_polynomial_extremum_in_the_fit_result_card(cubic_trend):
    x, y, fit_range = cubic_trend

    def open_dialog(x_values=x, existing_range=fit_range):
        return ModelFitDialog(
            "A",
            "custom:current",
            x_values,
            y,
            np.full_like(x, 0.002),
            x_label="Steering current (A)",
            existing_fit=ParameterModelFit("A", "custom:current", ranges=[existing_range]),
        )

    dialog = open_dialog()
    dialog._run_fit(0)
    _wait_for_fit(dialog)
    assert fit_range.result.success
    assert "Fitted minimum at Steering current" in dialog._quality_label.text()
    assert "-0.06 ±" in dialog._quality_label.text()
    assert " A" in dialog._quality_label.text()

    fit_range.result.covariance = None
    reopened = open_dialog()
    assert "-0.06 A" in reopened._quality_label.text()
    assert "±" not in reopened._quality_label.text()
    relinked = open_dialog(x_values=x + 0.01)
    assert "Fitted minimum" not in relinked._quality_label.text()

    archived_range = replace(
        fit_range, result=ParameterModelFitResult.from_dict(fit_range.result.to_dict())
    )
    archived = open_dialog(existing_range=archived_range)
    assert "Fit successful" in archived._chi2_label.text()
    assert "Fitted minimum" not in archived._quality_label.text()
    reopened._param_table.item(0, 1).setData(Qt.ItemDataRole.EditRole, "1.1")
    assert "Fitted minimum" not in reopened._quality_label.text()


def test_polynomial_extrema_follow_fitted_coordinates_and_included_windows(qapp):
    x = np.linspace(0.25, 4.0, 16)
    y = 0.1 + (x - 2.0) ** 2
    errors = np.full_like(x, 0.01)
    model = ParameterCompositeModel(["Quadratic"])
    seeds = seed_trend_parameters(model, x, y)
    parameters = ParameterSet([Parameter(name, seed.value) for name, seed in seeds.items()])
    fit_range = ModelFitRange(0.25, 4.0, model, parameters)
    fit = ParameterModelFit("A", "custom:current", ranges=[fit_range])
    dialog = ModelFitDialog(
        "A",
        "custom:current",
        x,
        y,
        errors,
        x_label="(Steering current)²",
        x_unit="A",
        existing_fit=fit,
        axis_transforms=(AxisTransform(SQUARE), AxisTransform(IDENTITY)),
        log_x=True,
    )
    dialog._run_fit(0)
    _wait_for_fit(dialog)
    status = dialog._quality_label.text()
    assert "Fitted minimum at (Steering current)² = 2 ±" in status
    assert " A²" in status

    fit_range.windows = [(0.25, 1.5), (2.5, 4.0)]
    dialog._run_fit(0)
    _wait_for_fit(dialog)
    assert fit_range.result.success
    assert "Fitted minimum" not in dialog._quality_label.text()


def test_folded_angle_extremum_uses_transformed_degrees_and_fitted_observations(qapp, monkeypatch):
    panel = FitParametersPanel()
    key = "angle"
    panel.set_angle_x_field(("Angle (°)", key))
    angles = np.arange(20.0, 161.0, 20.0)
    panel.load_representation_series(
        [
            (
                "angle-scan",
                "Angle scan",
                [
                    {
                        "run_number": run,
                        "run_label": str(run),
                        "field": 100.0,
                        "temperature": 295.0,
                        "values": {"A0": 1e-9 * (angle**2 - 9000.0) ** 2 + 0.1},
                        "errors": {"A0": 0.002},
                        "custom_values": {key: str(angle + 180.0)},
                    }
                    for run, angle in enumerate(angles, start=100)
                ],
            )
        ],
        select_id="angle-scan",
    )
    panel._x_combo.setCurrentIndex(panel._x_combo.findData(key))
    panel._angle_fold_combo.setCurrentIndex(panel._angle_fold_combo.findData(180.0))
    transform = AxisTransform(SQUARE)
    panel._set_x_transform(transform)
    model = ParameterCompositeModel(["Quadratic"])
    parameters = ParameterSet(
        [
            Parameter("c0", 0.181, fixed=True),
            Parameter("c1", -1.8e-5),
            Parameter("c2", 1e-9, fixed=True),
        ]
    )
    panel._model_fits["A0"] = ParameterModelFit(
        "A0",
        key,
        ranges=[ModelFitRange(None, None, model, parameters)],
        axis_transforms=(transform, AxisTransform()),
    )

    statuses = []

    def fit_and_inspect(dialog):
        if not statuses:
            dialog._run_fit(0)
            _wait_for_fit(dialog)
        statuses.append(dialog._quality_label.text())
        dialog.close()
        return QDialog.DialogCode.Accepted if len(statuses) == 1 else QDialog.DialogCode.Rejected

    monkeypatch.setattr(ModelFitDialog, "exec", fit_and_inspect)
    panel._open_model_fit_dialog("A0")
    panel._angle_fold_combo.setCurrentIndex(panel._angle_fold_combo.findData(360.0))
    panel._open_model_fit_dialog("A0")

    assert "Fitted minimum at Angle² = 9000 ±" in statuses[0]
    assert "°² (folded 180°)" in statuses[0]
    assert "Fitted minimum" not in statuses[1]


@pytest.mark.parametrize(
    ("label", "suffix"), [("Steering current (A)", " A"), ("Steering current", "")]
)
def test_study_group_extremum_uses_authored_axis_label(qapp, monkeypatch, label, suffix):
    x = np.linspace(-0.3, 0.3, 7)
    y = 1.0 + (x + 0.06) ** 2
    groups = [
        ParameterGroupData(str(i), str(i), x, y, np.ones_like(y), xi) for i, xi in enumerate(x)
    ]
    result = CrossGroupFitResult(
        success=True,
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        local_parameters={
            group.group_id: ParameterSet([Parameter("c", yi)])
            for group, yi in zip(groups, y, strict=True)
        },
        local_uncertainties={group.group_id: {"c": 0.01} for group in groups},
    )
    window = GlobalParameterFitWindow()
    window.set_results(
        parameter_name="A0",
        x_key="field",
        groups=groups,
        model=ParameterCompositeModel(["Constant"]),
        result=result,
        group_variable_label=label,
    )
    model = ParameterCompositeModel(["Quadratic"])
    seeds = seed_trend_parameters(model, x, y)
    parameters = ParameterSet([Parameter(name, seed.value) for name, seed in seeds.items()])
    window._local_model_fits["c"] = ParameterModelFit(
        "c", "temperature", ranges=[ModelFitRange(None, None, model, parameters)]
    )
    statuses = []

    def fit_and_inspect(dialog):
        dialog._run_fit(0)
        _wait_for_fit(dialog)
        statuses.append((dialog.windowTitle(), dialog._quality_label.text()))
        dialog.close()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ModelFitDialog, "exec", fit_and_inspect)
    window._open_local_model_fit_dialog("c")

    ((title, status),) = statuses
    assert label in title
    line = next(line for line in status.split("<br>") if "Fitted minimum" in line)
    assert "Fitted minimum at Steering current = -0.06 ±" in line
    assert (line.removesuffix("</span>").endswith(" A")) == bool(suffix)
    assert " K" not in line


@pytest.fixture
def run_trend(qapp):
    panel = FitParametersPanel()
    rows = [
        {
            "run_number": run,
            "run_label": str(run),
            "field": 100.0,
            "temperature": 295.0,
            "values": {"A0": 0.1 + (run - 103.5) ** 2},
            "errors": {"A0": 0.01},
        }
        for run in range(101, 108)
    ]
    panel.load_representation_series([("run-scan", "Run scan", rows)], select_id="run-scan")
    panel._x_combo.setCurrentIndex(panel._x_combo.findData("run"))
    model = ParameterCompositeModel(["Quadratic"])
    parameters = ParameterSet(
        [
            Parameter("c0", 0.1 + 103.5**2, fixed=True),
            Parameter("c1", -207),
            Parameter("c2", 1, fixed=True),
        ]
    )
    panel._model_fits["A0"] = ParameterModelFit(
        "A0", "run", ranges=[ModelFitRange(None, None, model, parameters)]
    )
    return panel


def test_refit_solver_failure_keeps_the_attached_model_reopenable(
    run_trend, missing_solver, monkeypatch
):
    panel = run_trend
    opened = []

    def inspect(dialog):
        opened.append(dialog._param_table.isEnabled())
        dialog.close()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ModelFitDialog, "exec", inspect)
    with missing_solver():
        panel.refit_active_model_fits()
        _wait_for_refit(panel)
        assert panel._model_fits["A0"].ranges[0].result is None
        panel._open_model_fit_dialog("A0")
    assert opened == [True]
    panel.refit_active_model_fits()
    _wait_for_refit(panel)
    assert panel._model_fits["A0"].ranges[0].result.success


def test_fit_parameters_run_axis_preserves_coefficient_and_extremum_units(run_trend, monkeypatch):
    panel = run_trend
    readouts = []

    def fit_and_inspect(dialog):
        dialog._run_fit(0)
        _wait_for_fit(dialog)
        readouts.append((dialog._param_table.item(1, 0).text(), dialog._quality_label.text()))
        dialog.close()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ModelFitDialog, "exec", fit_and_inspect)
    panel._open_model_fit_dialog("A0")

    ((coefficient, status),) = readouts
    assert coefficient == "c1 [% / run]"
    line = next(line for line in status.split("<br>") if "Fitted minimum" in line)
    assert "Fitted minimum at Run = 103.5 ±" in line
    assert line.removesuffix("</span>").endswith(" run")
