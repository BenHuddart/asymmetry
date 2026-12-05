"""Regression tests for units, default models, and log displays in trend fits."""

import numpy as np
import pytest

from asymmetry.core.fitting.parameter_models import (
    CrossGroupFitResult,
    ModelFitRange,
    ParameterCompositeModel,
    ParameterGroupData,
    ParameterModelFit,
    ParameterModelFitResult,
    fit_parameter_model,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QDialog

from asymmetry.gui.panels import fit_parameters_panel, model_fit_dialog
from asymmetry.gui.panels.fit_parameters_panel import FitParametersPanel, _FitRow
from asymmetry.gui.panels.model_fit_dialog import ModelFitDialog, _format_model_param_label
from asymmetry.gui.widgets.trend_preview import PreviewRange, PreviewSeries, TrendPreviewCanvas
from asymmetry.gui.windows import global_parameter_fit_window
from asymmetry.gui.windows.global_parameter_fit_window import GlobalParameterFitWindow
from tests._qt_helpers import wait_for

pytestmark = pytest.mark.gui


@pytest.fixture
def hop_rate_trend():
    x = np.array([-1.0, 0.0, 2.0, 3.0, 4.0, 8.0])
    y = np.array([1.0, 1.0, -2.0, 0.0, 4.0, 11.0])
    return x, y, np.full_like(x, 0.2)


def test_temperature_hop_rate_dialog_uses_linear_and_registry_units(qapp, hop_rate_trend):
    dialog = ModelFitDialog("nu", "temperature", *hop_rate_trend)
    assert dialog.get_model_fit().ranges[0].model.component_names == ["Linear"]
    assert [
        dialog._param_table.item(row, 0).text() for row in range(dialog._param_table.rowCount())
    ] == ["m [µs⁻¹ / K]", "b [µs⁻¹]"]
    dialog.close()


@pytest.mark.parametrize("power_component", ["PowerLaw", "PowerLawQuadBG", "CriticalDivergence"])
def test_temperature_hop_rate_coefficient_units_follow_the_component(
    qapp, hop_rate_trend, power_component
):
    model = ParameterCompositeModel(["Linear", power_component, "Arrhenius"])
    params = ParameterSet([Parameter(name, value) for name, value in model.param_defaults.items()])
    fit_range = ModelFitRange(1.0, 8.0, model, params)
    fit = ParameterModelFit("nu", "temperature", [fit_range])
    dialog = ModelFitDialog("nu", "temperature", *hop_rate_trend, existing_fit=fit)

    labels = {
        dialog._param_table.item(row, 0).text() for row in range(dialog._param_table.rowCount())
    }
    power_amplitude = model.component_param_name(1, "a")
    arrhenius_amplitude = model.component_param_name(2, "a")
    assert {power_amplitude, f"{arrhenius_amplitude} [µs⁻¹]", "m [µs⁻¹ / K]", "b [µs⁻¹]"} <= labels
    assert f"{power_amplitude} [µs⁻¹]" not in labels
    assert "Ea [meV]" in labels
    dialog.close()


@pytest.mark.parametrize("operator", ["*", "/"])
def test_product_or_ratio_does_not_assign_the_output_unit_to_each_factor(operator):
    model = ParameterCompositeModel(
        ["Linear", "Arrhenius", "ExponentialDecay"], operators=[operator, operator]
    )
    labels = [_format_model_param_label(model, name, "K", "MHz") for name in model.param_names]

    assert labels == ["m", "b", "a_2", "Ea [meV]", "a_3", "tau [K]", "c"]


@pytest.mark.parametrize(("log_x", "log_y"), [(True, False), (False, True), (True, True)])
def test_log_preview_preserves_the_fit_observations(
    qapp, monkeypatch, hop_rate_trend, log_x, log_y
):
    x, y, yerr = hop_rate_trend
    fit_inputs = []

    def record_fit(**kwargs):
        fit_inputs.append(tuple(kwargs[name] for name in ("x", "y", "yerr")))
        return fit_parameter_model(**kwargs)

    monkeypatch.setattr(model_fit_dialog, "fit_parameter_model", record_fit)
    for display_x, display_y in [(False, False), (log_x, log_y)]:
        dialog = ModelFitDialog("nu", "temperature", x, y, yerr, log_x=display_x, log_y=display_y)
        wait_for(lambda: dialog._preview._state == "ready", qapp)
        ax = dialog._preview._figure.axes[0]
        assert ax.get_xscale() == ("log" if display_x else "linear")
        assert ax.get_yscale() == ("log" if display_y else "linear")
        expected = np.column_stack((x, y))
        if display_x:
            expected = expected[expected[:, 0] > 0]
        if display_y:
            expected = expected[expected[:, 1] > 0]
        np.testing.assert_array_equal(ax.containers[0].lines[0].get_xydata(), expected)
        dialog._run_fit(0)
        wait_for(lambda: not dialog._fit_in_progress, qapp)
        result = dialog.get_model_fit().ranges[0].result
        assert result.success
        assert result.n_points == x.size
        dialog.close()

    assert len(fit_inputs) == 2
    for actual_inputs in fit_inputs:
        for actual, expected in zip(actual_inputs, (x, y, yerr), strict=True):
            np.testing.assert_array_equal(actual, expected)


def test_log_preview_breaks_candidate_curve_at_invalid_samples(qapp):
    canvas = TrendPreviewCanvas(log_x=True, log_y=True)
    curve_x = np.array([-1.0, 1.0, 2.0, 3.0])
    curve_y = np.array([4.0, 2.0, -1.0, 3.0])
    canvas.set_series([PreviewSeries("nu", curve_x, curve_y, None, None)])
    canvas.set_active_range(0)
    canvas.set_ranges(
        [PreviewRange(0, 1.0, 3.0, None, np.ones(4, dtype=bool), curve_x, curve_y, False)]
    )
    canvas.set_state("ready")

    line = next(line for line in canvas._figure.axes[0].lines if line.get_zorder() == 5)
    np.testing.assert_equal(line.get_ydata(), [np.nan, 2.0, np.nan, 3.0])
    np.testing.assert_array_equal(curve_y, [4.0, 2.0, -1.0, 3.0])
    canvas.close()


@pytest.mark.parametrize(
    ("source_component", "expected_unit"),
    [(None, "µs⁻¹"), ("Redfield", "MHz"), ("CriticalDivergence", "dimensionless")],
)
def test_parent_trend_and_reopened_fit_share_log_display(
    qapp, monkeypatch, hop_rate_trend, source_component, expected_unit
):
    x, y, yerr = hop_rate_trend
    params = ParameterSet([Parameter("c", 2.75)])
    saved_range = ModelFitRange(
        x.min(),
        x.max(),
        ParameterCompositeModel(["Constant"]),
        params,
        result=ParameterModelFitResult(success=True, parameters=params),
    )
    temperature_fit = source_component == "CriticalDivergence"
    saved_fit = ParameterModelFit(
        "nu", "field" if temperature_fit else "temperature", [saved_range]
    )

    if source_component is None:
        owner = FitParametersPanel()
        owner._rows = [
            _FitRow(i, str(i), 100.0, xi, {"nu": yi}, {"nu": error})
            for i, (xi, yi, error) in enumerate(zip(x, y, yerr, strict=True), start=1)
        ]
        owner._varying_params = ["nu"]
        owner._inferred_x_key = owner._x_key = "temperature"
        owner._rebuild_y_controls(preferred_selected=["nu"])
        owner._log_x_check.setChecked(True)
        owner._log_y_params.add("nu")
        owner._model_fits["nu"] = saved_fit
        owner._draw_plot()
        parent_ax = owner._card_stack.card("nu").figure.axes[0]
        parent_points = next(
            collection.get_offsets()
            for collection in parent_ax.collections
            if collection.get_zorder() == 6
        )
        module, open_dialog = fit_parameters_panel, owner._open_model_fit_dialog
    else:
        owner = GlobalParameterFitWindow()
        source_x = np.linspace(5.0, 20.0, x.size) if temperature_fit else x
        groups = [
            ParameterGroupData(str(i), str(i), source_x, y, yerr, group_variable_value=xi)
            for i, xi in enumerate(x)
        ]
        owner.set_results(
            parameter_name="Lambda",
            x_key="temperature" if temperature_fit else "field",
            groups=groups,
            model=ParameterCompositeModel([source_component]),
            result=CrossGroupFitResult(
                success=True,
                chi_squared=1.0,
                reduced_chi_squared=1.0,
                local_parameters={
                    group.group_id: ParameterSet([Parameter("nu", yi)])
                    for group, yi in zip(groups, y, strict=True)
                },
                local_uncertainties={
                    group.group_id: {"nu": error} for group, error in zip(groups, yerr, strict=True)
                },
            ),
        )
        owner._local_log_x_check.setChecked(True)
        owner._local_y_controls["nu"]["log"].setChecked(True)
        owner._local_model_fits["nu"] = saved_fit
        parent_ax = owner._local_figure.axes[0]
        parent_points = parent_ax.containers[0].lines[0].get_xydata()
        module, open_dialog = global_parameter_fit_window, owner._open_local_model_fit_dialog

    seen = []

    def inspect_dialog(dialog):
        seen.append(dialog.get_model_fit().ranges[0])
        assert dialog._param_table.item(0, 0).text() == f"c [{expected_unit}]"
        wait_for(lambda: dialog._preview._state == "ready", qapp)
        ax = dialog._preview._figure.axes[0]
        assert ax.get_xscale() == parent_ax.get_xscale() == "log"
        assert ax.get_yscale() == parent_ax.get_yscale() == "log"
        points = ax.containers[0].lines[0].get_xydata()
        np.testing.assert_array_equal(points, parent_points)
        np.testing.assert_array_equal(points, np.column_stack((x, y))[(x > 0) & (y > 0)])
        dialog.close()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(module.ModelFitDialog, "exec", inspect_dialog)
    open_dialog("nu")
    (reopened,) = seen
    assert (reopened.x_min, reopened.x_max) == (saved_range.x_min, saved_range.x_max)
    assert reopened.model.component_names == ["Constant"]
    assert reopened.parameters["c"].value == 2.75
    assert reopened.result.success
    owner.close()
