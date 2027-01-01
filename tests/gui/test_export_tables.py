"""Exported tables hold the points, units, labels and files that the plot shows."""

from __future__ import annotations

import io
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QMessageBox

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.axis_transforms import (
    IDENTITY,
    LOG,
    RECIPROCAL,
    SQUARE,
    AxisTransform,
)
from asymmetry.core.fitting.composite_parameters import CompositeParameterDefinition
from asymmetry.core.fitting.curve_record import CurveRecord
from asymmetry.core.fitting.parameter_models import (
    CrossGroupFitResult,
    ModelFitRange,
    ParameterCompositeModel,
    ParameterGroupData,
    ParameterModelFit,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.fitting.trend_result import ColumnErrorSource, ParameterModelFitResult
from asymmetry.core.representation.global_fit_study import GlobalFitStudy
from asymmetry.gui.panels.fit_parameters_panel import FitParametersPanel, _FitRow
from asymmetry.gui.panels.plot_panel import PlotPanel
from asymmetry.gui.utils.plot_export import dedup_export_token
from asymmetry.gui.utils.recipe_export import write_comment
from asymmetry.gui.windows.global_parameter_fit_window import GlobalParameterFitWindow
from tests.gui.test_rotating_frame_projection import (  # noqa: F401
    _rotate,
    _show,
    _type,
    _vector,
    mainwindow,
)

pytestmark = pytest.mark.gui

HOSTILE = "first\n1 2 3\r\n4 5 6"


def _numbers(path: Path) -> np.ndarray:
    return np.loadtxt(path, comments="!", ndmin=2, encoding="utf-8")


def _window(groups: list[tuple[str, float]], x_key: str) -> GlobalParameterFitWindow:
    """A finished cross-group fit whose local ``c`` and error identify each group."""
    window = GlobalParameterFitWindow()
    window._x_key = x_key
    window._parameter_name = "Lambda"
    window._groups = [
        ParameterGroupData(
            f"g{i}", name, np.array([1.0, 2.0]) + i, np.array([0.1, 0.2]), np.full(2, 0.01), value
        )
        for i, (name, value) in enumerate(groups)
    ]
    window._result = CrossGroupFitResult(
        success=True,
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        global_parameters=ParameterSet([Parameter("D", value=7.0)]),
        global_uncertainties={"D": 0.7},
        local_parameters={
            f"g{i}": ParameterSet([Parameter("c", value=10.0 + i)]) for i in range(len(groups))
        },
        local_uncertainties={f"g{i}": {"c": 0.1 + i} for i in range(len(groups))},
    )
    return window


@pytest.mark.parametrize(
    ("x_key", "scan_axis", "group_axis"),
    [("field", "B (G)", "T (K)"), ("temperature", "T (K)", "B (G)")],
)
def test_global_fit_files_name_the_axis_they_tabulate(
    qapp, tmp_path, x_key, scan_axis, group_axis
) -> None:
    window = _window([("one", 5.0)], x_key)
    snapshot = window.exports.gle_snapshot()
    files = snapshot._write_fit_subplot_files(tmp_path / "out.gle")
    assert f"! x-axis: {scan_axis}\n" in files["g0"]["data_path"].read_text(encoding="utf-8")
    table, _, _names = snapshot._write_local_parameter_data_file(tmp_path / "out.gle", ["c"])
    assert f"!   c 1 = {group_axis}\n" in table.read_text(encoding="utf-8")
    window.close()


def test_a_custom_group_variable_keeps_its_displayed_label(qapp, tmp_path) -> None:
    window = _window([("one", 5.0)], "field")
    window._group_variable_label_override = "Pressure (kbar)"
    path, _, _names = window.exports.gle_snapshot()._write_local_parameter_data_file(
        tmp_path / "out.gle", ["c"]
    )
    assert window._local_group_axis_label() == "Pressure (kbar)"
    assert "!   c 1 = Pressure (kbar)\n" in path.read_text(encoding="utf-8")
    window.close()


def test_groups_at_one_temperature_keep_their_own_rows(qapp, tmp_path) -> None:
    window = _window([("late", 20.0), ("first", 5.0), ("second\n9 9 9", 5.0)], "field")
    path, columns, _names = window.exports.gle_snapshot()._write_local_parameter_data_file(
        tmp_path / "out.gle", ["c"]
    )
    rows = _numbers(path)
    value, error = (column - 1 for column in columns["c"])
    np.testing.assert_allclose(rows[:, 0], [5.0, 5.0, 20.0])
    np.testing.assert_allclose(rows[:, value], [11.0, 12.0, 10.0])
    np.testing.assert_allclose(rows[:, error], [1.1, 2.1, 0.1])
    np.testing.assert_allclose(rows[:, 3:5], [[7.0, 0.7]] * 3)
    header = path.read_text(encoding="utf-8")
    names = {1: "first", 2: "second 9 9 9", 3: "late"}
    np.testing.assert_array_equal(rows[:, -1], [1, 2, 3])
    assert all(f"!   group {number} = {name}\n" in header for number, name in names.items())
    window.close()


def test_similar_group_names_get_separate_files(qapp, tmp_path) -> None:
    window = _window([("A/B", 1.0), ("A B", 2.0), ("a b", 3.0)], "field")
    files = window.exports.gle_snapshot()._write_fit_subplot_files(tmp_path / "out.gle")
    assert len({str(info["data_path"]).casefold() for info in files.values()}) == 3
    for index in range(3):
        rows = _numbers(files[f"g{index}"]["data_path"])
        np.testing.assert_allclose(rows[:, 0], [1.0 + index, 2.0 + index])
    window.close()


def test_export_tokens_differ_without_regard_to_case() -> None:
    used: set[str] = set()
    assert [dedup_export_token(name, used) for name in ("Run", "run", "RUN")] == [
        "Run",
        "run_2",
        "RUN_3",
    ]


def test_a_comment_is_always_one_physical_line() -> None:
    stream = io.StringIO()
    write_comment(stream, f" Title: {HOSTILE}")
    write_comment(stream)
    assert stream.getvalue() == "! Title: first 1 2 3 4 5 6\n!\n"


def test_line_breaks_in_run_text_add_no_data_rows(qapp, tmp_path) -> None:
    panel = PlotPanel()
    time = np.linspace(0.0, 4.0, 5)
    panel.plot_dataset(
        MuonDataset(
            time=time,
            asymmetry=time + 10.0,
            error=np.ones(5),
            metadata={"run_number": 7, "title": HOSTILE, "comment": HOSTILE, "started": HOSTILE},
        )
    )
    panel.set_global_fits({7: (time, time + 20.0, HOSTILE)})
    payload = panel.exports.dataset_payloads()[0]
    payload["label"] = HOSTILE
    written = panel.exports.context().write_text_files(tmp_path / "out", payload, "data_fit", None)
    data, fit = (_numbers(path) for path in written)
    np.testing.assert_allclose(data, np.column_stack([time, time + 10.0, np.ones(5)]))
    np.testing.assert_allclose(fit, np.column_stack([time, time + 20.0]))
    panel.close()


def test_line_breaks_in_trend_text_add_no_data_rows(qapp, tmp_path) -> None:
    panel = FitParametersPanel()
    panel._rows = [_FitRow(1, HOSTILE, 100.0, 10.0, {"Lambda": 0.2}, {"Lambda": 0.01})]
    panel._rows[0].set_members = (1, 2)
    panel._rows[0].warnings = [HOSTILE]
    panel._rows[0].quality_flags = [HOSTILE]
    panel._varying_params = ["Lambda"]
    snapshot = panel.exports.gle_snapshot()
    snapshot._write_gle_data_file(tmp_path / "trend.dat")
    assert _numbers(tmp_path / "trend.dat")[:, 3] == pytest.approx([0.2])
    panel.close()


@pytest.mark.styled
@pytest.mark.parametrize("rotating", [False, True])
@pytest.mark.parametrize("selected", [["P_x", "P_y", "P_z"], ["P_y"]])
def test_projection_exports_keep_the_displayed_label_and_limits(
    mainwindow,  # noqa: F811
    tmp_path,
    rotating,
    selected,
) -> None:
    glp = pytest.importorskip("gleplot")
    panel = _show(mainwindow, _vector(903))
    if rotating:
        _rotate(panel)
        _type(panel, "frequency_mhz", "1.355")
    bar = panel._projection_bar
    bar.set_selected(selected)
    bar.selection_changed.emit(bar.selected_labels())

    snapshot = panel.exports.gle_snapshot(panel.exports.view_payloads())
    displayed = panel._displayed_y_axes()
    assert [key for key, _, _ in snapshot.axes] == list(displayed)
    for key, axes in displayed.items():
        assert snapshot.y_limits[key] == pytest.approx(axes.get_ylim())

    snapshot.build(glp, tmp_path / "vector.gle", tmp_path)
    script = (tmp_path / "vector.gle").read_text(encoding="utf-8")
    expected = {
        (False, "P_x"): "a_{0} P_{x}(t) (%)",
        (False, "P_y"): "a_{0} P_{y}(t) (%)",
        (True, "P_x"): r"a_{0} P'_{x}(t)\,\parallel B_{1} (%)",
        (True, "P_y"): r"a_{0} P'_{y}(t)\,\perp B_{1} (%)",
        (True, "P_z"): "a_{0} P_{z}(t) (%)",
        (False, "P_z"): "a_{0} P_{z}(t) (%)",
    }
    for label in selected:
        assert expected[rotating, label] in script
    assert "Asymmetry (%)" not in script

    for key, payloads in panel.exports.axis_groups():
        path = tmp_path / "text.dat"
        panel.exports.context()._write_data_file(path, payloads[0], axis_key=key)
        header = path.read_text(encoding="utf-8")
        assert f"!  Projection: {key}\n" in header
        relation = {"P′_x": " ∥ B₁", "P′_y": " ⊥ B₁"}.get(key, "")
        assert f"!  Ylabel: a_0 {key}(t){relation} (%)\n" in header
        time = np.arange(3.0)
        fit = {"id": "f", "label": "Fit", "t": time, "y": 0 * time, "metadata": {}}
        fit["record"] = CurveRecord()
        base = tmp_path / "fit_only"
        panel.exports.context().write_text_files(
            base, {**payloads[0], "fits": [fit]}, content="fit", x_range=None, axis_key=key
        )
        (fit_path,) = tmp_path.glob("fit_only*.fit")
        assert f"! Projection: {key}\n" in fit_path.read_text(encoding="utf-8")
        fit_path.unlink()


def test_a_named_projection_exports_its_own_limits(qapp) -> None:
    panel = PlotPanel()
    time = np.linspace(0.0, 4.0, 5)

    def show(scale: float) -> None:
        panel.plot_dataset(
            MuonDataset(
                time=time, asymmetry=scale * time, error=np.ones(5), metadata={"run_number": 7}
            )
        )

    show(1.0)
    panel.set_projections([{"label": "Left-Right"}, {"label": "Top-Bottom"}], ["Left-Right"])
    show(50.0)
    snapshot = panel.exports.gle_snapshot(panel.exports.view_payloads())
    ((key, _, _),) = snapshot.axes
    assert key == "Left-Right"
    assert snapshot.y_limits[key] == pytest.approx(panel._ax.get_ylim())
    panel.close()


@pytest.mark.parametrize("x_key", ["field", "temperature"])
def test_an_uncached_fit_curve_uses_the_displayed_samples(qapp, x_key) -> None:
    window = _window([("one", 5.0)], x_key)
    window._model = ParameterCompositeModel(["Linear"])
    window._result.global_parameters = ParameterSet([Parameter("m", 2.0), Parameter("b", 1.0)])
    group = window._groups[0]
    displayed = window._compute_group_fit_curve(
        group,
        False,
        result=window._result,
        model=window._model,
        fit_x_min=np.nan,
        fit_x_max=np.nan,
        x_key=x_key,
        windows=None,
    )
    exported_x, exported_y = window.exports.gle_snapshot()._sample_group_fit_curve(group)
    np.testing.assert_array_equal(exported_x, displayed["xx"])
    np.testing.assert_array_equal(exported_y, displayed["yy"])
    steps = np.diff(np.log(exported_x) if x_key == "field" else exported_x)
    np.testing.assert_allclose(steps, steps[0])
    window.close()


def test_similar_group_names_keep_their_own_component_curves(qapp, tmp_path) -> None:
    glp = pytest.importorskip("gleplot")
    window = _window([("A/B", 5.0), ("A B", 6.0)], "temperature")
    window._model = ParameterCompositeModel(["Linear", "Constant"], ["+"])
    window._result.global_parameters = ParameterSet(
        [Parameter(name, 1.0) for name in window._model.param_names if name != "c"]
    )
    window._show_components_check.setChecked(True)
    window._curve_cache = {
        True: {
            group.group_id: window._compute_group_fit_curve(
                group,
                True,
                result=window._result,
                model=window._model,
                fit_x_min=np.nan,
                fit_x_max=np.nan,
                x_key="temperature",
                windows=None,
            )
            for group in window._groups
        }
    }
    window.exports.gle_snapshot().build_fits(glp, tmp_path / "out.gle", tmp_path)
    tables = list(tmp_path.glob("component_*"))
    # Two groups, two components, a fill and an edge each.
    assert len({path.name.casefold() for path in tables}) == 8
    edges = [np.loadtxt(path, skiprows=2) for path in tmp_path.glob("component_*edge*")]
    assert sorted(edge[0, 0] for edge in edges) == [1.0, 1.0, 2.0, 2.0]
    window.close()


def test_fit_export_holds_only_the_shown_groups(qapp, tmp_path, monkeypatch) -> None:
    glp = pytest.importorskip("gleplot")
    window = _window([("one", 1.0), ("two", 2.0)], "field")
    window._group_visibility = {"g0": False}
    builders = []
    monkeypatch.setattr(
        "asymmetry.gui.exports.global_fit.run_gle_export",
        lambda *args, prepare, **kwargs: builders.append(prepare()),
    )
    window._export_btn.menu().actions()[1].trigger()
    window._export_local_btn.menu().actions()[1].trigger()
    for build in builders:
        build(glp, tmp_path / "out.gle", tmp_path)
    assert not (tmp_path / "out_one_data.dat").exists()
    assert (tmp_path / "out_two_data.dat").exists()
    assert len(_numbers(tmp_path / "out_local_parameters.dat")) == 2

    window._group_visibility = {"g0": False, "g1": False}
    messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: messages.append(args[1]))
    window._export_btn.menu().actions()[1].trigger()
    assert messages == ["No groups shown"]
    assert len(builders) == 2
    window.close()


def _line_fit(x_key: str) -> ParameterModelFit:
    model = ParameterCompositeModel(["Linear"])
    values = ParameterSet([Parameter("m", 0.5), Parameter("b", 2.0, fixed=True)])
    result = ParameterModelFitResult(success=True, parameters=values, uncertainties={"m": 0.1})
    return ParameterModelFit(
        parameter_name="c",
        x_key=x_key,
        active=True,
        ranges=[ModelFitRange(x_min=0.1, x_max=0.5, model=model, parameters=values, result=result)],
    )


def test_a_local_parameter_curve_states_its_model_and_coefficients(qapp, tmp_path) -> None:
    window = _window([("one", 5.0), ("two", 9.0)], "field")
    window._local_model_fits["c"] = _line_fit("temperature")
    snapshot = window.exports.gle_snapshot()
    text = snapshot._write_local_parameter_fit_files(tmp_path / "out.gle", ["c"])["c"].read_text(
        encoding="utf-8"
    )
    assert "! Model: m*x + b\n" in text
    assert "! Fitted range: 0.1 to 0.5 K\n" in text
    assert "!   m = 0.5 +/- 0.1" in text
    assert re.search(r"!   b = 2 +fixed\n", text)
    window.close()


@pytest.mark.parametrize(
    ("x_key", "kind", "unit"),
    [
        ("temperature", IDENTITY, " K"),
        ("temperature", RECIPROCAL, " K⁻¹"),
        ("temperature", LOG, ""),
        ("field", SQUARE, " G²"),
        ("run", IDENTITY, ""),
        ("angle", IDENTITY, " °"),
        ("angle", SQUARE, " °²"),
        ("param:Lambda", IDENTITY, " µs⁻¹"),
        ("param:Lambda", RECIPROCAL, " µs"),
        ("custom:current", IDENTITY, " A"),
    ],
)
@pytest.mark.parametrize("exporter", ["gle_snapshot", "trend_figure"])
def test_a_trend_range_is_stated_in_the_coordinate_it_was_fitted_in(
    qapp, tmp_path, x_key, kind, unit, exporter
) -> None:
    panel = FitParametersPanel()
    panel.set_angle_x_field(("Angle (°)", "angle"))
    panel.set_custom_x_fields([("Current (A)", "custom:current")])
    rows = [
        {
            "run_number": n,
            "field": 10.0 * n,
            "temperature": 10.0 / n,
            "values": {"c": 1.0 / n, "Lambda": 0.1 * n},
            "errors": {"c": 0.1, "Lambda": 0.01},
            "custom_values": {"angle": str(n), "custom:current": str(n)},
        }
        for n in (1, 2, 3)
    ]
    panel.load_representation_series([("one", "One", rows)])
    combo = panel._x_combo
    texts = {"temperature": "𝑇 (K)", "field": "𝐵 (G)", "run": "Run"}
    combo.setCurrentIndex(combo.findText(texts[x_key]) if x_key in texts else combo.findData(x_key))
    assert panel._effective_x_key() == x_key
    panel._x_transform = AxisTransform(kind)
    fit = _line_fit(x_key)
    fit.axis_transforms = (AxisTransform(kind), AxisTransform.identity())
    panel._model_fits = {"c": fit}
    snapshot = getattr(panel.exports, exporter)()
    (path,) = snapshot._write_fit_files(tmp_path / "trend.gle", x_key, ["c"]).values()
    assert f"! Fitted range: 0.1 to 0.5{unit}\n" in path.read_text(encoding="utf-8")
    panel.close()


@pytest.mark.parametrize(
    ("x_label", "group_label", "scan_unit", "group_unit"),
    [("T (K)", "B (G)", " K", " G"), ("Angle (°)", "Pressure (GPa)", " °", " GPa")],
)
def test_a_displayed_study_states_its_windows_units_and_weighting(
    qapp, tmp_path, x_label, group_label, scan_unit, group_unit
) -> None:
    source = _window([("one", 5.0), ("two", 9.0)], "temperature")
    source._result.global_parameters = ParameterSet()
    source._result.column_error_sources = dict.fromkeys(
        ("g0", "g1"), ColumnErrorSource.ASSUMED_UNIT
    )
    source._result.producing_version, source._result.computation_revision = "0.31.0", "33"
    source._result.per_group_chi_squared = {"g0": 0.4, "g1": 0.6}
    study = GlobalFitStudy(
        study_id="s",
        name="Study",
        parameter_name="Lambda",
        x_key="temperature",
        x_label=x_label,
        group_variable_key="field",
        group_variable_label=group_label,
        created="",
        updated="",
        axis_transforms=(AxisTransform(), AxisTransform()),
        groups=source._groups,
        model=ParameterCompositeModel(["Constant"]),
        config={"windows": [[1.0, 3.0], [5.0, 9.0]]},
        result=source._result,
    )
    window = GlobalParameterFitWindow()
    window.set_study(study, stale=False)
    window._local_model_fits["c"] = _line_fit("field")
    snapshot = window.exports.gle_snapshot()
    files = snapshot._write_fit_subplot_files(tmp_path / "out.gle")["g0"]
    curve, data = (files[key].read_text(encoding="utf-8") for key in ("fit_path", "data_path"))
    assert f"! Fitted range: 1 to 3{scan_unit}, 5 to 9{scan_unit}\n" in curve
    for text in (curve, data):
        assert "! Residual sum of squares (all groups) = 1\n" in text
        assert "! Fitted by: Asymmetry 0.31.0 (computation revision 33)\n" in text
        assert "chi-squared" not in text.lower() and "chi_squared" not in text
    local = snapshot._write_local_parameter_fit_files(tmp_path / "out.gle", ["c"])["c"]
    assert f"! Fitted range: 0.1 to 0.5{group_unit}\n" in local.read_text(encoding="utf-8")
    table, _, _names = snapshot._write_local_parameter_data_file(tmp_path / "out.gle", ["c"])
    assert "! Fitted by: Asymmetry 0.31.0 " in table.read_text(encoding="utf-8")
    source.close()
    window.close()


def test_loaded_trend_rows_keep_the_fitting_version_and_derived_roles(qapp, tmp_path) -> None:
    rows = [
        {"run_number": n, "values": {"A": n, "B": 1.0}, "errors": {}, "producing_version": "0.30.0"}
        for n in (1, 2)
    ]
    panel = FitParametersPanel()
    panel.load_representation_series([("s", "S", rows)])
    panel._composite_parameters = [CompositeParameterDefinition("total", "A + B")]
    panel._apply_composite_parameters_to_rows(panel._rows, panel._composite_parameters)
    reopened = FitParametersPanel()
    reopened.restore_state(panel.get_state())
    for index, source in enumerate((panel, reopened)):
        snapshot = replace(source.exports.gle_snapshot(), display_params=("A", "total"))
        path = tmp_path / f"trend{index}.dat"
        snapshot._write_gle_data_file(path)
        text = path.read_text(encoding="utf-8")
        assert text.count("fitted by Asymmetry 0.30.0") == 2
        assert "!   A: local\n!   total: derived\n" in text
        source.close()


@pytest.mark.parametrize(
    ("row", "shared", "role"),
    [
        ({}, False, "local"),
        ({}, True, "global"),
        ({"set_parameters": frozenset({"c"})}, False, "per set"),
        ({"fixed_parameters": frozenset({"c"})}, True, "fixed"),
    ],
)
def test_a_trend_table_states_how_each_parameter_was_fitted(
    qapp, tmp_path, row, shared, role
) -> None:
    panel = FitParametersPanel()
    panel._rows = [
        _FitRow(n, str(n), 0.0, n, {"c": 1.0}, {"c": 0.1}, producing_version="0.30.0", **row)
        for n in (1, 2)
    ]
    if shared:
        panel._global_params = ParameterSet([Parameter("c", 1.0)])
    snapshot = replace(panel.exports.gle_snapshot(), display_params=("c",))
    snapshot._write_gle_data_file(tmp_path / "trend.dat")
    text = (tmp_path / "trend.dat").read_text(encoding="utf-8")
    assert f"!   c: {role}\n" in text
    assert "fitted by Asymmetry 0.30.0" in text
    panel.close()


def test_text_export_asks_what_to_write(qapp, monkeypatch):
    def accept(dialog):
        dialog.findChild(QComboBox).setCurrentIndex(2)
        dialog.findChild(QCheckBox).setChecked(True)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", accept)
    panel = PlotPanel()
    assert panel.exports._prompt_text_options() == ("fit", True)
    monkeypatch.setattr(QDialog, "exec", lambda _dialog: QDialog.DialogCode.Rejected)
    assert panel.exports._prompt_text_options() is None
