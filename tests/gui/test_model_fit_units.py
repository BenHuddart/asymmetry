"""GUI unit-label tests for parameter-model dialogs and fit-result rows."""

from __future__ import annotations

import numpy as np
import pytest

from asymmetry.core.fitting.axis_transforms import IDENTITY, RECIPROCAL, AxisTransform
from asymmetry.core.fitting.parameter_models import (
    ModelFitRange,
    ParameterCompositeModel,
    ParameterModelFit,
    ParameterModelFitResult,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from asymmetry.gui.panels.fit_parameters_panel import (
    FitParametersPanel,
    _FitRow,
    _format_gle_label,
    _format_gle_legend_label,
    _format_plot_label,
)
from asymmetry.gui.panels.model_fit_dialog import ModelFitDialog, _format_model_param_label
from asymmetry.gui.windows.fit_results_window import parameter_rows_for_range
from asymmetry.gui.windows.global_parameter_fit_window import GlobalParameterFitWindow

pytestmark = pytest.mark.gui


def test_range_parameter_name_displays_model_specific_units(qapp: QApplication) -> None:
    x = np.linspace(10.0, 100.0, 10)
    y = np.linspace(0.1, 0.2, 10)
    yerr = np.full_like(x, 0.01)

    model = ParameterCompositeModel(["Redfield", "DiffusionLF_2D"])
    params = ParameterSet([Parameter(name, value) for name, value in model.param_defaults.items()])
    fit = ParameterModelFit(
        parameter_name="Lambda",
        x_key="field",
        ranges=[ModelFitRange(x_min=10.0, x_max=100.0, model=model, parameters=params)],
    )

    dlg = ModelFitDialog(
        parameter_name="Lambda",
        x_key="field",
        x_values=x,
        y_values=y,
        y_errors=yerr,
        existing_fit=fit,
    )

    labels = [dlg._param_table.item(row, 0).text() for row in range(dlg._param_table.rowCount())]
    assert any("D [MHz]" in text for text in labels)
    assert any("nu [MHz]" in text for text in labels)
    assert any("A [rad µs⁻¹]" in text for text in labels)
    assert "m" in labels


def test_format_model_param_label_uses_component_units_for_ballistic_and_critical() -> None:
    ballistic = ParameterCompositeModel(["BallisticLF_1D"])
    assert _format_model_param_label(ballistic, "A", "G", "µs⁻¹") == "A [rad µs⁻¹]"
    assert _format_model_param_label(ballistic, "D_hop", "G", "µs⁻¹") == "D_hop [µs⁻¹]"

    critical = ParameterCompositeModel(["CriticalDivergence"])
    assert _format_model_param_label(critical, "nu", "K", "µs⁻¹") == "nu"


def test_parameter_rows_for_range_preserves_model_specific_units() -> None:
    model = ParameterCompositeModel(["Redfield", "DiffusionLF_2D"])
    params = ParameterSet([Parameter(name, value) for name, value in model.param_defaults.items()])
    result = ParameterModelFitResult(
        success=True,
        chi_squared=1.0,
        reduced_chi_squared=0.2,
        parameters=params,
        uncertainties={name: 0.01 for name in model.param_names},
    )
    fit_range = ModelFitRange(
        x_min=10.0,
        x_max=100.0,
        model=model,
        parameters=params,
        result=result,
    )
    by_name = {row.name: row for row in parameter_rows_for_range(fit_range)}
    assert by_name["nu"].unit == "MHz"
    assert by_name["A"].unit == "rad µs⁻¹"
    assert by_name["D_2D"].unit == "µs⁻¹"


def test_linear_nu_vs_temperature_results_window_and_tooltip_include_axis_units(
    qapp: QApplication,
) -> None:
    model = ParameterCompositeModel(["Linear"])
    params = ParameterSet([Parameter("m", value=0.05), Parameter("b", value=0.1)])
    result = ParameterModelFitResult(
        success=True,
        chi_squared=1.0,
        reduced_chi_squared=0.5,
        parameters=params,
        uncertainties={"m": 0.005, "b": 0.02},
    )
    fit_range = ModelFitRange(
        x_min=10.0, x_max=100.0, model=model, parameters=params, result=result
    )
    fit = ParameterModelFit(
        parameter_name="nu",
        x_key="temperature",
        ranges=[fit_range],
        axis_transforms=(AxisTransform.preset(IDENTITY), AxisTransform.preset(IDENTITY)),
    )

    panel = FitParametersPanel()
    panel._rows = [
        _FitRow(i, str(i), 0.0, float(t), {"nu": 0.1 + 0.05 * t}, {"nu": 0.01})
        for i, t in enumerate((10.0, 50.0, 100.0), start=1)
    ]
    panel._varying_params = ["nu"]
    panel._inferred_x_key = panel._x_key = "temperature"
    panel._rebuild_y_controls(preferred_selected=["nu"])
    panel._model_fits["nu"] = fit
    panel._refresh_model_fit_button_labels()

    snapshot = panel._fit_results("nu")
    by_name = {row.name: row for row in snapshot.ranges[0].parameters}
    assert by_name["m"].unit == "µs⁻¹ / K"
    assert by_name["b"].unit == "µs⁻¹"
    tooltip = panel._card_stack.card("nu").result_chip.toolTip()
    assert "µs⁻¹ / K" in tooltip
    assert "µs⁻¹" in tooltip

    # Transformed coordinates propagate through parameter_rows_for_range as well.
    fit.axis_transforms = (AxisTransform.preset(RECIPROCAL), AxisTransform.preset(RECIPROCAL))
    transformed = panel._fit_results("nu")
    by_name_tr = {row.name: row for row in transformed.ranges[0].parameters}
    assert by_name_tr["m"].unit == "µs / K⁻¹"
    assert by_name_tr["b"].unit == "µs"
    panel.close()


def test_background_labels_use_subscript_formatting() -> None:
    assert _format_plot_label("A_bg") == "$A_{bg}$ (%)"
    assert _format_gle_label("A_bg") == "{\\it A}_{bg} (%)"
    assert _format_gle_legend_label("A_bg") == "{\\it A}_{bg}"


def test_global_parameter_fit_window_parameter_labels(qapp: QApplication) -> None:
    window = GlobalParameterFitWindow()
    assert window._parameter_label("Lambda") == r"$\lambda$ (µs⁻¹)"
    assert window._parameter_label("nu") == r"$\nu$ (µs⁻¹)"
    assert window._parameter_label("A0") == r"$A_0$ (%)"
