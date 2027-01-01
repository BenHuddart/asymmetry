"""GUI unit-label tests for parameter-model dialogs and fit-result rows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from asymmetry.core.fitting.axis_transforms import IDENTITY, RECIPROCAL, AxisTransform
from asymmetry.core.fitting.parameter_models import (
    CrossGroupFitResult,
    ModelFitRange,
    ParameterCompositeModel,
    ParameterGroupData,
    ParameterModelFit,
    ParameterModelFitResult,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet, get_param_info

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from asymmetry.gui.panels.fit_parameters_panel import (
    FitParametersPanel,
    _FitRow,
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
    assert any("A [µs⁻¹]" in text for text in labels)
    assert "m" in labels


def test_format_model_param_label_uses_component_units_for_ballistic_and_critical() -> None:
    ballistic = ParameterCompositeModel(["BallisticLF_1D"])
    assert _format_model_param_label(ballistic, "A", "G", "%") == "A [µs⁻¹]"
    assert _format_model_param_label(ballistic, "D_hop", "G", "%") == "D_hop [µs⁻¹]"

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
    assert by_name["A"].unit == "µs⁻¹"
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
    assert get_param_info("A_bg").gle_label() == "{\\it A}_{bg} (%)"
    assert get_param_info("A_bg").gle == "{\\it A}_{bg}"


def test_global_parameter_fit_window_parameter_labels(qapp: QApplication) -> None:
    window = GlobalParameterFitWindow()
    assert window._parameter_label("Lambda") == r"$\lambda$ (µs⁻¹)"
    assert window._parameter_label("nu") == r"$\nu$ (µs⁻¹)"
    assert window._parameter_label("A0") == r"$A_0$ (%)"
    window.close()


def test_folded_angle_and_run_number_linear_fits_report_clean_units(qapp: QApplication) -> None:
    model = ParameterCompositeModel(["Linear"])
    params = ParameterSet([Parameter("m", value=0.02), Parameter("b", value=0.5)])
    result = ParameterModelFitResult(
        success=True,
        chi_squared=1.0,
        reduced_chi_squared=0.5,
        parameters=params,
        uncertainties={"m": 0.002, "b": 0.05},
    )
    fit_range = ModelFitRange(x_min=0.0, x_max=180.0, model=model, parameters=params, result=result)

    panel = FitParametersPanel()
    panel.set_angle_x_field(("Angle (°)", "custom:angle"))
    panel._angle_wrap_period = 180.0
    assert panel._x_axis_display_label("custom:angle") == "Angle (°) (folded 180°)"

    panel._rows = [
        _FitRow(i, str(i), 0.0, 10.0, {"nu": 0.5 + 0.02 * a}, {"nu": 0.01})
        for i, a in enumerate((0.0, 90.0, 180.0), start=1)
    ]
    panel._varying_params = ["nu"]
    panel._inferred_x_key = panel._x_key = "custom:angle"
    panel._rebuild_y_controls(preferred_selected=["nu"])
    panel._model_fits["nu"] = ParameterModelFit(
        parameter_name="nu",
        x_key="custom:angle",
        ranges=[fit_range],
        axis_transforms=(AxisTransform.preset(IDENTITY), AxisTransform.preset(IDENTITY)),
    )
    panel._refresh_model_fit_button_labels()

    angle_snapshot = panel._fit_results("nu")
    angle_by_name = {row.name: row for row in angle_snapshot.ranges[0].parameters}
    assert angle_snapshot.x_label == "Angle (°)"
    assert angle_by_name["m"].unit == "µs⁻¹ / °"
    assert angle_by_name["b"].unit == "µs⁻¹"
    tooltip = panel._card_stack.card("nu").result_chip.toolTip()
    assert "µs⁻¹ / °" in tooltip
    assert "folded 180°" not in tooltip

    panel._inferred_x_key = panel._x_key = "run"
    panel._model_fits["nu"] = ParameterModelFit(
        parameter_name="nu",
        x_key="run",
        ranges=[fit_range],
        axis_transforms=(AxisTransform.preset(IDENTITY), AxisTransform.preset(IDENTITY)),
    )
    run_snapshot = panel._fit_results("nu")
    run_by_name = {row.name: row for row in run_snapshot.ranges[0].parameters}
    assert run_snapshot.x_label == "Run"
    assert run_by_name["m"].unit == "µs⁻¹ / run"
    assert run_by_name["b"].unit == "µs⁻¹"
    tsv_comments = "".join(
        panel.exports.gle_snapshot().trend_fit_tsv_comments("run", ["nu"], "Run", "Series 1")
    )
    assert "#   X coordinate: Run\n" in tsv_comments
    assert "Run (run)" not in tsv_comments
    assert "#   m (µs⁻¹ / run) = " in tsv_comments
    assert "#   b (µs⁻¹) = " in tsv_comments
    panel.close()


def test_recorded_model_fit_series_preserves_component_units_in_trends_and_exports(
    qapp: QApplication,
) -> None:
    from asymmetry.core.fitting.sc.trend_width import model_width_sources
    from asymmetry.gui.utils.formatting import resolve_row_param_info

    source_model = ParameterCompositeModel(
        ["Redfield", "DiffusionLF_2D", "DiffusionLF_3D"], operators=["+", "+"]
    )
    sources = model_width_sources(source_model)

    rows = [
        _FitRow(
            i,
            str(i),
            0.0,
            float(temp),
            {"nu": 5.0 + 0.1 * temp, "A_2": 1.2 + 0.01 * temp},
            {"nu": 0.1, "A_2": 0.02},
            parameter_sources=sources,
        )
        for i, temp in enumerate((10.0, 50.0, 100.0), start=1)
    ]

    assert resolve_row_param_info("nu", rows).unit == "MHz"
    a2_info = resolve_row_param_info("A_2", rows)
    assert a2_info.unit == "µs⁻¹"
    assert a2_info.latex == r"$A_{2}$"
    assert "2π A_hf" in (a2_info.description or "")

    # Conflicting row sources omit a shared unit rather than stamping a false one.
    mixed_rows = [
        rows[0],
        _FitRow(
            9,
            "9",
            0.0,
            150.0,
            {"nu": 20.0},
            {"nu": 0.1},
            parameter_sources={"nu": {"component": "Abragam", "index": 0, "parameter": "nu"}},
        ),
    ]
    assert resolve_row_param_info("nu", mixed_rows).unit is None
    mixed_unsourced = [
        rows[0],
        _FitRow(10, "10", 0.0, 200.0, {"nu": 25.0}, {"nu": 0.1}),
    ]
    assert resolve_row_param_info("nu", mixed_unsourced).unit is None

    linear = ParameterCompositeModel(["Linear"])
    linear_params = ParameterSet([Parameter("m", value=0.1), Parameter("b", value=5.0)])
    linear_result = ParameterModelFitResult(
        success=True,
        chi_squared=1.0,
        reduced_chi_squared=0.5,
        parameters=linear_params,
        uncertainties={"m": 0.01, "b": 0.2},
    )
    linear_range = ModelFitRange(
        x_min=10.0, x_max=100.0, model=linear, parameters=linear_params, result=linear_result
    )

    panel = FitParametersPanel()
    panel._rows = rows
    panel._varying_params = ["nu", "A_2"]
    panel._inferred_x_key = panel._x_key = "temperature"
    panel._rebuild_y_controls(preferred_selected=["nu", "A_2"])
    for pname in ("nu", "A_2"):
        panel._model_fits[pname] = ParameterModelFit(
            parameter_name=pname,
            x_key="temperature",
            ranges=[linear_range],
            axis_transforms=(AxisTransform.preset(IDENTITY), AxisTransform.preset(IDENTITY)),
        )
    panel._refresh_model_fit_button_labels()

    assert panel._transformed_y_axis_label("nu") == r"$\nu$ (MHz)"
    assert panel._transformed_y_axis_label("A_2") == r"$A_{2}$ (µs⁻¹)"
    assert panel._y_chips["nu"].toolTip() == "ν (MHz)"
    assert panel._y_chips["A_2"].toolTip() == "A_2 (µs⁻¹)"

    nu_results = {row.name: row for row in panel._fit_results("nu").ranges[0].parameters}
    assert nu_results["m"].unit == "MHz / K"
    assert nu_results["b"].unit == "MHz"

    a2_results = {row.name: row for row in panel._fit_results("A_2").ranges[0].parameters}
    assert a2_results["m"].unit == "µs⁻¹ / K"
    assert a2_results["b"].unit == "µs⁻¹"

    dlg = ModelFitDialog(
        parameter_name="nu",
        x_key="temperature",
        x_values=np.array([10.0, 50.0, 100.0]),
        y_values=np.array([6.0, 10.0, 15.0]),
        y_errors=np.array([0.1, 0.1, 0.1]),
        existing_fit=panel._model_fits["nu"],
        x_label="T (K)",
        x_unit="K",
        observable_info=panel._param_info("nu", rows),
    )
    dlg_labels = [dlg._param_table.item(r, 0).text() for r in range(dlg._param_table.rowCount())]
    assert any("m [MHz / K]" in text for text in dlg_labels)
    assert any("b [MHz]" in text for text in dlg_labels)
    dlg.close()

    comments = "".join(
        panel.exports.gle_snapshot().trend_fit_tsv_comments(
            "temperature", ["nu", "A_2"], "T (K)", "M1"
        )
    )
    assert "#   Y coordinate: ν (MHz)\n" in comments
    assert "#   m (MHz / K) = " in comments
    assert "#   b (MHz) = " in comments
    assert "#   Y coordinate: A_2 (µs⁻¹)\n" in comments
    assert "#   m (µs⁻¹ / K) = " in comments
    assert "#   b (µs⁻¹) = " in comments
    assert "%" not in comments
    panel.close()


def test_resolve_model_param_info_and_range_rows_reject_unknown_model_parameter() -> None:
    from asymmetry.gui.utils.global_export_data import resolve_model_param_info

    assert resolve_model_param_info(None, "nu").unit == "µs⁻¹"
    model = ParameterCompositeModel(["Redfield"])
    with pytest.raises(KeyError, match=r"bogus.*Redfield"):
        resolve_model_param_info(model, "bogus")

    bad_params = ParameterSet([Parameter("bogus", value=1.0)])
    bad_result = ParameterModelFitResult(
        success=True,
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        parameters=bad_params,
        uncertainties={"bogus": 0.1},
    )
    bad_range = ModelFitRange(
        x_min=10.0, x_max=100.0, model=model, parameters=bad_params, result=bad_result
    )
    with pytest.raises(KeyError, match=r"bogus.*Redfield"):
        parameter_rows_for_range(bad_range)
    with pytest.raises(KeyError, match=r"bogus.*Redfield"):
        _format_model_param_label(model, "bogus", "G", "µs⁻¹")


def test_global_parameter_fit_window_redfield_preserves_mhz_in_table_and_exports(
    qapp: QApplication, tmp_path: Path
) -> None:
    model = ParameterCompositeModel(["Redfield"])
    groups = [
        ParameterGroupData(
            group_id="g1",
            group_name="100 K",
            x=np.array([10.0, 100.0, 500.0]),
            y=np.array([0.5, 0.3, 0.1]),
            yerr=np.array([0.02, 0.02, 0.02]),
            group_variable_value=100.0,
        ),
        ParameterGroupData(
            group_id="g2",
            group_name="200 K",
            x=np.array([10.0, 100.0, 500.0]),
            y=np.array([0.4, 0.25, 0.08]),
            yerr=np.array([0.02, 0.02, 0.02]),
            group_variable_value=200.0,
        ),
    ]
    result = CrossGroupFitResult(
        success=True,
        chi_squared=2.0,
        reduced_chi_squared=0.5,
        n_points=6,
        global_parameters=ParameterSet([Parameter("D", value=5.0), Parameter("nu", value=12.0)]),
        global_uncertainties={"D": 0.2, "nu": 0.8},
        fixed_parameters=ParameterSet([Parameter("m", value=2.0, fixed=True)]),
        local_parameters={
            "g1": ParameterSet([Parameter("nu", value=10.0)]),
            "g2": ParameterSet([Parameter("nu", value=15.0)]),
        },
        local_uncertainties={"g1": {"nu": 0.5}, "g2": {"nu": 0.6}},
    )

    window = GlobalParameterFitWindow()
    window._model = model
    window._groups = groups
    window._result = result
    window._parameter_name = "nu"
    window._x_key = "field"
    window._refresh_table()
    window._rebuild_local_y_controls(["nu"])

    # Results table reports MHz for Redfield's nu and D.
    table_units = {
        window._params_table.item(row, 0).text(): window._params_table.item(row, 3).text()
        for row in range(window._params_table.rowCount())
    }
    assert table_units["ν"] == "MHz"
    assert table_units["D"] == "MHz"

    # Local parameter selector and plot labels use Redfield's MHz unit, while
    # the measured Y-axis label keeps the time-domain µs⁻¹ unit.
    assert window._local_y_selector_table.item(0, 0).text() == "ν (MHz)"
    assert window._parameter_label("nu") == r"$\nu$ (MHz)"
    assert window._parameter_label("nu", model_param=False) == r"$\nu$ (µs⁻¹)"
    assert window.exports.gle_snapshot()._parameter_label_gle("nu") == r"\nu{} (MHz)"
    assert (
        window.exports.gle_snapshot()._parameter_label_gle("nu", model_param=False)
        == r"\nu{} ({\rm \mu}s^{-1})"
    )

    # Export headers and local-parameter tables also report MHz for Redfield's nu.
    export = window.exports.gle_snapshot()
    header_text = "\n".join(export._fit_metadata_header_lines())
    assert "nu (MHz)" in header_text
    assert "nu (µs⁻¹)" not in header_text

    data_path, _, _names = export._write_local_parameter_data_file(
        tmp_path / "redfield.gle", ["nu"]
    )
    data_text = data_path.read_text(encoding="utf-8")
    assert "nu (MHz)" in data_text
    assert "err_nu (MHz)" in data_text
    assert "nu (µs⁻¹)" not in data_text
    window.close()


def test_global_table_exports_preserve_redfield_and_diffusion_lf_units() -> None:
    import csv
    import io

    from asymmetry.gui.windows.global_fit_window_helpers import (
        build_global_table_rows,
        global_table_csv,
        global_table_latex,
        global_table_tsv,
    )

    model = ParameterCompositeModel(["Redfield", "DiffusionLF_2D"])
    result = CrossGroupFitResult(
        success=True,
        chi_squared=1.5,
        reduced_chi_squared=0.75,
        n_points=6,
        global_parameters=ParameterSet(
            [Parameter("D", value=5.0), Parameter("nu", value=12.0), Parameter("A", value=3.2)]
        ),
        global_uncertainties={"D": 0.2, "nu": 0.8, "A": 0.1},
        fixed_parameters=ParameterSet([Parameter("m", value=2.0, fixed=True)]),
    )

    rows = {r["name"]: r for r in build_global_table_rows(result, model=model)}
    assert rows["D"]["unit"] == "MHz"
    assert rows["nu"]["unit"] == "MHz"
    assert rows["A"]["unit"] == "µs⁻¹"
    assert rows["m"]["unit"] == ""

    tsv = global_table_tsv(result, model=model)
    tsv_units = {line.split("\t")[0]: line.split("\t")[5] for line in tsv.splitlines()[1:]}
    assert tsv_units["ν"] == "MHz"
    assert tsv_units["A"] == "µs⁻¹"
    assert tsv_units["m (fixed)"] == ""

    csv_rows = list(csv.reader(io.StringIO(global_table_csv(result, model=model))))
    csv_units = {r[0]: r[5] for r in csv_rows[1:]}
    assert csv_units["nu"] == "MHz"
    assert csv_units["A"] == "µs⁻¹"
    assert csv_units["m (fixed)"] == ""

    latex = global_table_latex(result, parameter_name="Lambda", model=model)
    assert r"$\nu$ & 12.0(8) & MHz \\" in latex
    assert r"$A$ & 3.20(10) & µs⁻¹ \\" in latex
    assert "%" not in latex.splitlines()[3]  # no percent asymmetry unit on A


def test_cross_group_ordinates_use_width_context_units(qapp: QApplication) -> None:
    from asymmetry.core.fitting.sc.trend_width import TrendWidthContext, WidthSource
    from asymmetry.gui.panels.cross_group_fit_dialog import CrossGroupFitDialog
    from asymmetry.gui.utils.formatting import resolve_width_context_param_info

    redfield_ctx = TrendWidthContext(
        "nu",
        (WidthSource("Redfield", 0, "nu"), WidthSource("Redfield", 0, "nu")),
    )
    abragam_ctx = TrendWidthContext(
        "nu",
        (WidthSource("Abragam", 0, "nu"), WidthSource("Abragam", 0, "nu")),
    )
    assert resolve_width_context_param_info("nu", [redfield_ctx, redfield_ctx]).unit == "MHz"
    assert resolve_width_context_param_info("nu", [redfield_ctx, abragam_ctx]).unit is None

    groups = [
        ParameterGroupData(
            group_id="g1",
            group_name="Series 1",
            x=np.array([10.0, 50.0]),
            y=np.array([6.0, 10.0]),
            yerr=np.array([0.2, 0.2]),
            group_variable_value=1.0,
            width_context=redfield_ctx,
        ),
        ParameterGroupData(
            group_id="g2",
            group_name="Series 2",
            x=np.array([10.0, 50.0]),
            y=np.array([7.0, 11.0]),
            yerr=np.array([0.2, 0.2]),
            group_variable_value=2.0,
            width_context=redfield_ctx,
        ),
    ]
    dlg = CrossGroupFitDialog(
        parameter_name="nu",
        x_key="temperature",
        groups=groups,
        x_label="T (K)",
    )
    labels = [dlg._param_table.item(r, 0).text() for r in range(dlg._param_table.rowCount())]
    assert any("m [MHz / K]" in text for text in labels)
    assert any("b [MHz]" in text for text in labels)
    dlg.close()

    window = GlobalParameterFitWindow()
    window._model = ParameterCompositeModel(["Linear"])
    window._groups = groups
    window._result = CrossGroupFitResult(
        success=True,
        chi_squared=1.0,
        reduced_chi_squared=0.5,
        n_points=4,
        global_parameters=ParameterSet([Parameter("m", value=0.1), Parameter("b", value=5.0)]),
    )
    window._parameter_name = "nu"
    window._x_key = "temperature"
    assert window._parameter_label("nu", model_param=False) == r"$\nu$ (MHz)"
    assert (
        window.exports.gle_snapshot()._parameter_label_gle("nu", model_param=False)
        == r"\nu{} (MHz)"
    )

    groups[1].width_context = abragam_ctx
    window._group_visibility = {"g2": False}
    shown = window.exports.gle_snapshot(window._shown_groups())
    assert window._parameter_label("nu", model_param=False) == r"$\nu$"
    assert shown._parameter_label_gle("nu", model_param=False) == r"\nu{}"
    window.close()


def test_global_fit_compare_dialog_preserves_model_units_and_guards_mismatch(
    qapp: QApplication,
) -> None:
    from PySide6.QtCore import Qt

    from asymmetry.core import computation
    from asymmetry.core.representation.global_fit_study import GlobalFitStudy
    from asymmetry.gui.windows.global_fit_compare_dialog import GlobalFitCompareDialog

    groups = [
        ParameterGroupData(
            group_id="g0",
            group_name="G0",
            x=np.array([10.0, 100.0, 500.0]),
            y=np.array([0.5, 0.3, 0.1]),
            yerr=np.array([0.02, 0.02, 0.02]),
            group_variable_value=10.0,
        )
    ]

    def _make_study(sid: str, name: str, model, nu_val: float) -> GlobalFitStudy:
        res = CrossGroupFitResult(
            success=True,
            chi_squared=2.0,
            reduced_chi_squared=1.0,
            n_points=3,
            global_parameters=ParameterSet([Parameter("nu", value=nu_val)]),
            global_uncertainties={"nu": 0.1},
            local_parameters={"g0": ParameterSet()},
            computation_revision=computation.COMPUTATION_REVISION,
        )
        return GlobalFitStudy(
            study_id=sid,
            name=name,
            parameter_name="Lambda",
            x_key="field",
            x_label="B (G)",
            group_variable_key="temperature",
            group_variable_label="T (K)",
            created="",
            updated="",
            source_group_ids=["g0"],
            groups=groups,
            model=model,
            config={},
            result=res,
            input_digest="same",
        )

    # Matching Redfield models: shared MHz unit and >2σ discrepancy highlighted.
    redfield = ParameterCompositeModel(["Redfield"])
    same_dlg = GlobalFitCompareDialog(
        _make_study("a", "Redfield A", redfield, 10.0),
        _make_study("b", "Redfield B", redfield, 20.0),
    )
    assert same_dlg._param_table.item(0, 0).text() == "ν (MHz)"
    assert same_dlg._param_table.item(0, 1).background().style() != Qt.BrushStyle.NoBrush
    assert "|Δ|" in same_dlg._param_table.item(0, 1).toolTip()
    same_dlg.close()

    # Incompatible units (Redfield MHz vs legacy model=None µs⁻¹): no shared row
    # unit and numeric discrepancy is suppressed.
    mismatch_dlg = GlobalFitCompareDialog(
        _make_study("a", "Redfield", redfield, 10.0),
        _make_study("b", "Legacy", None, 20.0),
    )
    assert mismatch_dlg._param_table.item(0, 0).text() == "ν"
    assert "MHz" in mismatch_dlg._param_table.item(0, 1).text()
    assert "µs⁻¹" in mismatch_dlg._param_table.item(0, 2).text()
    assert mismatch_dlg._param_table.item(0, 1).background().style() == Qt.BrushStyle.NoBrush
    assert "Δ = —" in mismatch_dlg._param_table.item(0, 1).toolTip()
    mismatch_dlg.close()


def test_solved_fit_range_preserves_input_width_context_units_when_rows_change(
    qapp: QApplication,
) -> None:
    from asymmetry.core.fitting.sc.trend_width import WidthSource
    from asymmetry.gui.windows.fit_results_window import FitResultsWindow

    redfield_src = {"nu": WidthSource("Redfield", 0, "nu").to_dict()}
    abragam_src = {"nu": WidthSource("Abragam", 0, "nu").to_dict()}
    rows = [
        _FitRow(1, "1", 0.0, 10.0, {"nu": 6.0}, {"nu": 0.1}, parameter_sources=redfield_src),
        _FitRow(2, "2", 0.0, 50.0, {"nu": 10.0}, {"nu": 0.1}, parameter_sources=redfield_src),
        _FitRow(3, "3", 0.0, 100.0, {"nu": 15.0}, {"nu": 0.1}, parameter_sources=redfield_src),
        _FitRow(
            4,
            "4",
            0.0,
            150.0,
            {"nu": 20.0},
            {"nu": 0.1},
            include_in_trend=False,
            parameter_sources=abragam_src,
        ),
    ]

    panel = FitParametersPanel()
    panel._rows = rows
    panel._varying_params = ["nu"]
    panel._inferred_x_key = panel._x_key = "temperature"
    panel._rebuild_y_controls(preferred_selected=["nu"])

    included = panel._included_trend_rows("temperature")
    width_ctx = panel._trend_width_context(included, "nu").to_dict()

    linear = ParameterCompositeModel(["Linear"])
    params = ParameterSet([Parameter("m", value=0.1), Parameter("b", value=5.0)])
    result = ParameterModelFitResult(
        success=True,
        chi_squared=1.0,
        reduced_chi_squared=0.5,
        parameters=params,
        uncertainties={"m": 0.01, "b": 0.2},
        input_width_context=width_ctx,
    )
    panel._model_fits["nu"] = ParameterModelFit(
        parameter_name="nu",
        x_key="temperature",
        ranges=[
            ModelFitRange(x_min=10.0, x_max=100.0, model=linear, parameters=params, result=result)
        ],
        axis_transforms=(AxisTransform.preset(IDENTITY), AxisTransform.preset(IDENTITY)),
    )

    # Re-including the Abragam row later creates a live row-unit conflict, but
    # the already-solved range keeps its recorded Redfield MHz ordinate unit.
    rows[3].include_in_trend = True
    panel._refresh_model_fit_button_labels()

    card = next(c for c in panel._card_stack.cards() if c.name == "nu")
    assert "m = 0.100(10) MHz / K" in card.result_chip.toolTip()
    assert "b = 5.00(20) MHz" in card.result_chip.toolTip()

    snapshot = panel._fit_results("nu")
    assert snapshot.title == "Fit results — ν (MHz)"
    win = FitResultsWindow(snapshot)
    by_name = {p.name: p for p in snapshot.ranges[0].parameters}
    assert by_name["m"].unit == "MHz / K"
    assert by_name["b"].unit == "MHz"
    win.close()

    comments = "".join(
        panel.exports.gle_snapshot().trend_fit_tsv_comments("temperature", ["nu"], "T (K)", "M1")
    )
    assert "#   Y coordinate: ν (MHz)\n" in comments
    assert "#   m (MHz / K) = " in comments
    assert "#   b (MHz) = " in comments
    assert "µs⁻¹" not in comments
    panel.close()
