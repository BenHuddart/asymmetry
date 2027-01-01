"""The parameter trend's figure folder: its table, curves and drawn artists match the panel."""

import re

import numpy as np
import pytest
from matplotlib.colors import to_hex
from PySide6.QtWidgets import QFileDialog

from asymmetry.core.fitting.axis_transforms import AxisTransform
from asymmetry.core.fitting.parameter_models import (
    ModelFitRange,
    ParameterCompositeModel,
    ParameterModelFit,
    ParameterModelFitResult,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.figure_export import script_text
from asymmetry.gui.exports import trend
from asymmetry.gui.panels.fit_parameters_panel import FitParametersPanel, PhaseDecoration
from asymmetry.gui.windows.export_preview import ExportPreview
from tests._qt_helpers import wait_for
from tests.figure_scripts import run_figure_script
from tests.gui._trend_panel import axes_for, select_params

pytestmark = [pytest.mark.gui]

TEMPERATURE = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
VALUES = {"A_1": 20 - TEMPERATURE, "Lambda": 0.1 * TEMPERATURE + 0.2, "sigma": TEMPERATURE / 20}
LINE = ("Linear + Constant", {"m": 0.1, "b": 0.05, "c": 0.15})


def trend_panel(names=("Lambda",), *, excluded=(), phase=None):
    """A panel with one series whose parameters vary with temperature."""
    rows = [
        {
            "run_number": index + 1,
            "field": 100.0,
            "temperature": temperature,
            "values": {name: VALUES[name][index] for name in VALUES},
            "errors": {name: 0.01 * (index + 1) for name in VALUES},
            "include_in_trend": index not in excluded,
        }
        for index, temperature in enumerate(TEMPERATURE)
    ]
    panel = FitParametersPanel()
    panel.load_representation_series(
        [("one", "One", rows)], phase_by_id={"one": phase} if phase else {}
    )
    select_params(panel, list(names))
    return panel


def add_fit(panel, name, *ranges, model=LINE):
    expression, coefficients = model
    parameters = ParameterSet([Parameter(key, value=value) for key, value in coefficients.items()])
    fits = [
        ModelFitRange(
            low,
            high,
            ParameterCompositeModel.from_expression(expression),
            parameters,
            result=ParameterModelFitResult(success=True, parameters=parameters),
        )
        for low, high in ranges
    ]
    panel._model_fits[name] = ParameterModelFit(
        name,
        panel._effective_x_key(),
        ranges=fits,
        axis_transforms=panel._transform_signature(name),
    )


def export(panel, tmp_path):
    folder = tmp_path / "trend.mplplot"
    folder.mkdir()
    figure = panel.exports.trend_figure()
    script = script_text(figure.build(folder, cancelled=lambda: False), ".pdf")
    return script, folder, run_figure_script(script, folder)


def redraw(panel, qapp):
    panel._refresh_plot()
    wait_for(lambda: not panel._trend_curve_compute_active, qapp)


def points(ax):
    """Return the finite points of every set of observations, by colour."""
    found = {}
    for container in ax.containers:
        drawn = container[0].get_xydata()
        found[to_hex(container[0].get_color())] = drawn[np.isfinite(drawn).all(axis=1)]
    return found


def curves(ax):
    return [line for line in ax.lines if line.get_linestyle() == "-" and len(line.get_xdata()) > 9]


def assert_labels_match(panel, names, axes):
    for name, ax in zip(names, axes, strict=True):
        screen = axes_for(panel, name)
        assert ax.get_ylabel().replace("$^{-1}$", "⁻¹") == screen.get_ylabel()
        assert (ax.get_xscale(), ax.get_yscale()) == (screen.get_xscale(), screen.get_yscale())
    assert axes[-1].get_xlabel() == axes_for(panel, names[-1]).get_xlabel() != ""


def test_subplots_draw_each_parameter_from_one_table(qapp, tmp_path):
    names = list(VALUES)
    panel = trend_panel(names)
    script, folder, figure = export(panel, tmp_path)
    assert_labels_match(panel, names, figure.axes)
    for name, ax in zip(names, figure.axes, strict=True):
        (drawn,) = points(ax).values()
        np.testing.assert_allclose(drawn, np.c_[TEMPERATURE, VALUES[name]])
    assert [path.name for path in folder.iterdir()] == ["trend.dat"]
    drawing = script.partition("plt.subplots")[2]
    assert drawing.count("points(") == 1  # a loop, not a line for each parameter


def test_collapsed_plots_are_left_out(qapp, tmp_path):
    panel = trend_panel(["Lambda", "sigma"])
    panel._card_stack.card("Lambda").set_expanded(False)
    _, _, figure = export(panel, tmp_path)
    (ax,) = figure.axes
    assert_labels_match(panel, ["sigma"], [ax])


@pytest.mark.parametrize("names", [["A_1", "Lambda"], list(VALUES)])
def test_overlaid_parameters_are_named_and_keep_their_axis(qapp, tmp_path, names):
    panel = trend_panel(names)
    panel._overlay_button.setChecked(True)
    tag = names[1] if len(names) == 2 else "main"
    panel._plot_annotations.append({"x": 5.0, "y": 12.0, "text": "note", "axis_tag": tag})
    _, _, figure = export(panel, tmp_path)
    axes = figure.axes
    assert len(axes) == (2 if len(names) == 2 else 1)
    drawn = [points(axes[min(i, len(axes) - 1)]) for i in range(len(names))]
    for index, name in enumerate(names):
        expected = np.c_[TEMPERATURE, VALUES[name]]
        assert any(np.allclose(values, expected) for values in drawn[index].values())
    assert [text.get_text() for text in axes[-1].texts] == ["note"]
    legend = [text.get_text() for text in axes[-1].get_legend().get_texts()]
    assert legend == [panel._param_info(name).latex for name in names]
    if len(names) == 2:  # matplotlib looks for free space on one of the two axes only
        figure.canvas.draw()
        assert axes[1].get_legend().get_window_extent().y0 >= axes[1].bbox.y1


def test_transformed_axes_draw_transformed_values_and_both_errors(qapp, tmp_path):
    panel = trend_panel(["Lambda"])
    index = panel._x_combo.findData("param:sigma")
    panel._x_combo.setCurrentIndex(index)
    panel._set_x_transform(AxisTransform.preset("reciprocal"))
    panel._y_transforms["Lambda"] = AxisTransform.preset("square")
    panel._refresh_plot()
    _, folder, figure = export(panel, tmp_path)
    (container,) = figure.axes[0].containers
    drawn = container[0].get_xydata()
    sigma, rate = VALUES["sigma"], VALUES["Lambda"]
    np.testing.assert_allclose(drawn, np.c_[1 / sigma, rate**2], rtol=1e-6)
    horizontal, vertical = (bars.get_segments() for bars in container[2])
    error = 0.01 * np.arange(1, 6)
    widths = [np.ptp(segment[:, 0]) / 2 for segment in horizontal]
    np.testing.assert_allclose(widths, error / sigma**2, rtol=1e-6)
    heights = [np.ptp(segment[:, 1]) / 2 for segment in vertical]
    np.testing.assert_allclose(heights, 2 * rate * error, rtol=1e-6)
    assert figure.axes[0].get_xlabel() == axes_for(panel, "Lambda").get_xlabel()
    assert "! Exported by Asymmetry" in (folder / "trend.dat").read_text()


def test_several_ranges_are_drawn_from_annotated_curve_files(qapp, tmp_path):
    panel = trend_panel(["Lambda"])
    add_fit(panel, "Lambda", (2.0, 5.0), (6.0, 10.0))
    redraw(panel, qapp)
    _, folder, figure = export(panel, tmp_path)
    (ax,) = figure.axes
    screen = [line for line in axes_for(panel, "Lambda").lines if len(line.get_xdata()) > 9]
    for drawn, shown in zip(curves(ax), screen, strict=True):
        np.testing.assert_allclose(drawn.get_xydata(), shown.get_xydata(), rtol=1e-9)
    assert len(ax.get_legend().get_texts()) == 2
    header = (folder / "trend.fit").read_text()
    assert re.search(r"! Model: .*\n", header)
    assert "! Fitted range: 2 to 5" in header
    assert len(list(folder.glob("*.fit"))) == 2


def test_components_are_stacked_as_on_screen(qapp, tmp_path):
    panel = trend_panel(["Lambda"])
    add_fit(panel, "Lambda", (2.0, 10.0))
    panel._show_components_action.setChecked(True)
    redraw(panel, qapp)
    _, folder, figure = export(panel, tmp_path)
    (ax,) = figure.axes
    shown = axes_for(panel, "Lambda").collections
    shown = [
        fill
        for fill in shown
        if type(fill).__name__ in ("PolyCollection", "FillBetweenPolyCollection")
    ]
    drawn = ax.collections[: len(shown)]
    assert len(shown) == 2
    for ours, theirs in zip(drawn, shown, strict=True):
        np.testing.assert_allclose(
            ours.get_paths()[0].vertices, theirs.get_paths()[0].vertices, atol=1e-8
        )
        np.testing.assert_allclose(ours.get_facecolor(), theirs.get_facecolor())
    assert ax.get_ylim()[0] == 0
    columns = re.search(r"! columns: (.*)", (folder / "trend.fit").read_text())[1].split()
    assert columns[:2] == ["x", "fit"] and len(columns) == 4


def test_two_axes_share_one_phase_shading(qapp, tmp_path):
    phase = PhaseDecoration("blue", "blue", 1, "Phase I", "temperature", (3.0, 7.0), None, None)
    panel = trend_panel(["A_1", "Lambda"], phase=phase)
    panel._overlay_button.setChecked(True)
    _, _, figure = export(panel, tmp_path)
    assert [len(ax.patches) for ax in figure.axes] == [1, 0]


@pytest.mark.parametrize("log_x", [False, True])
def test_phase_shading_follows_the_screen(qapp, tmp_path, log_x):
    phase = PhaseDecoration(
        "blue", "blue", 1, "Phase I", "temperature", (3.0, 7.0), None, (7.0, 0.5)
    )
    panel = trend_panel(["Lambda"], phase=phase)
    panel._log_x_check.setChecked(log_x)
    _, _, figure = export(panel, tmp_path)
    (ax,) = figure.axes
    assert ax.get_xscale() == ("log" if log_x else "linear")
    spans = [patch.get_extents().transformed(ax.transData.inverted()) for patch in ax.patches]
    edges = [(round(span.x0, 6), round(span.x1, 6)) for span in spans]
    assert edges == ([] if log_x else [(3.0, 7.0), (6.5, 7.5)])
    assert list(points(ax)) == [to_hex("blue")]


@pytest.mark.parametrize("log_x", [False, True])
def test_logarithmic_axes_leave_out_values_they_cannot_show(qapp, tmp_path, log_x):
    panel = trend_panel(["A_1", "Lambda"])
    panel._rows[0].values["Lambda"], panel._rows[0].errors["Lambda"] = -0.1, 0.5
    panel._rows[1].temperature = 0.0
    panel._log_y_params.add("Lambda")
    panel._log_x_check.setChecked(log_x)
    panel._refresh_plot()
    _, folder, figure = export(panel, tmp_path)
    kept = slice(2, None) if log_x else slice(None)
    linear, log = (points(ax)[to_hex("black")] for ax in figure.axes)
    np.testing.assert_allclose(
        np.sort(linear[:, 1])[::-1], VALUES["A_1"][[0, 2, 3, 4] if log_x else kept]
    )
    assert len(log) == (3 if log_x else 4) and (log[:, 1] > 0).all()
    bars = figure.axes[1].containers[0][2][0].get_segments()
    assert len(bars) == len(log)
    assert " -0.1 " in (folder / "trend.dat").read_text()  # the table keeps the value


@pytest.mark.parametrize("name", ["Cost ($)", "Cost ($) at 3 m²", "100% \\alpha_"])
def test_column_names_are_drawn_as_on_screen(qapp, tmp_path, name):
    panel = trend_panel(["Lambda"])
    for row in panel._rows:
        row.custom_values["cost"] = str(row.temperature)
    panel.set_custom_x_fields([(name, "custom:cost")])
    panel._x_combo.setCurrentIndex(panel._x_combo.findData("custom:cost"))
    _, _, figure = export(panel, tmp_path)
    figure.canvas.draw()
    assert figure.axes[0].get_xlabel() == axes_for(panel, "Lambda").get_xlabel() == name


def test_nearly_equal_values_stay_apart(qapp, tmp_path):
    panel = trend_panel(["Lambda"])
    values = 1000 + 1e-7 * np.arange(1, 6)
    for row, value in zip(panel._rows, values, strict=True):
        row.values["Lambda"] = value
    _, _, figure = export(panel, tmp_path)
    (drawn,) = points(figure.axes[0]).values()
    np.testing.assert_allclose(drawn[:, 1] - 1000, values - 1000, rtol=1e-4)


def test_several_series_share_one_axis(qapp, tmp_path):
    rows = {
        name: [
            {
                "run_number": start + index,
                "field": 100.0,
                "temperature": temperature,
                "values": {key: VALUES[key][index] for key in ("A_1", "Lambda")},
                "errors": {"A_1": 0.1, "Lambda": 0.01},
            }
            for index, temperature in enumerate(TEMPERATURE)
        ]
        for name, start in (("one", 1), ("two", 11))
    }
    panel = FitParametersPanel()
    panel.load_representation_series([(key, key.title(), value) for key, value in rows.items()])
    panel.select_series(["one", "two"])
    select_params(panel, ["A_1", "Lambda"])
    panel._overlay_button.setChecked(True)
    panel._log_y_params.add("Lambda")
    panel._refresh_plot()
    assert len(panel._figure.axes) == 1
    _, _, figure = export(panel, tmp_path)
    (ax,) = figure.axes
    assert ax.get_ylabel() == panel._figure.axes[0].get_ylabel()
    assert ax.get_yscale() == panel._figure.axes[0].get_yscale() == "log"


def test_logarithmic_parameters_keep_their_scale(qapp, tmp_path):
    panel = trend_panel(["Lambda", "sigma"])
    panel._log_y_params.add("sigma")
    panel._refresh_plot()
    _, _, figure = export(panel, tmp_path)
    assert_labels_match(panel, ["Lambda", "sigma"], figure.axes)
    assert [ax.get_yscale() for ax in figure.axes] == ["linear", "log"]


def test_excluded_points_are_grey_and_points_without_errors_are_kept(qapp, tmp_path):
    panel = trend_panel(["Lambda"], excluded=(1,))
    panel._rows[3].errors["Lambda"] = float("nan")
    _, _, figure = export(panel, tmp_path)
    drawn = points(figure.axes[0])
    np.testing.assert_allclose(drawn[to_hex("gray")][:, 0], [4.0])
    np.testing.assert_allclose(drawn[to_hex("black")][:, 0], [2.0, 6.0, 8.0, 10.0])


def test_more_menu_actions_call_the_export_paths(qapp, monkeypatch):
    calls = []
    # The actions bind their slots at construction, so patch the class first.
    for name in ("export_figure", "export_tsv", "export_gle"):
        monkeypatch.setattr(
            trend.TrendExports, name, lambda _self, *args, n=name: calls.append((n, *args))
        )
    panel = trend_panel()
    texts = [action.text() for action in panel._more_menu.actions() if not action.isSeparator()]
    assert texts == [
        "Export figure…",
        "Export TSV…",
        "Export GLE (PDF)…",
        "Export GLE (EPS)…",
        "Show components",
        "Knight shift window…",
    ]
    for action in panel._export_actions:
        action.trigger()
    gle = "export_gle"
    assert calls == [("export_figure",), ("export_tsv",), (gle, "pdf"), (gle, "eps")]


def test_menu_exports_the_active_series(qapp, tmp_path, monkeypatch):
    panel = trend_panel(["Lambda"])
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *_args: (str(tmp_path / "rates.mplplot"), "")
    )
    action = next(a for a in panel._more_menu.actions() if a.text() == "Export figure…")
    action.trigger()
    preview = panel.findChild(ExportPreview)
    wait_for(lambda: not preview.tasks.active_count, qapp, timeout_s=60)
    qapp.processEvents()
    folder = tmp_path / "rates.mplplot"
    assert preview.status.text() == f"Figure exported to {folder}"
    assert sorted(p.name for p in folder.iterdir()) == ["rates.dat", "rates.pdf", "rates.py"]


def test_nothing_shown_is_explained(qapp, monkeypatch):
    panel = trend_panel(["Lambda"])
    panel._card_stack.card("Lambda").set_expanded(False)
    warnings = []
    monkeypatch.setattr(trend, "show_warning", lambda *args: warnings.append(args[1]))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: pytest.fail("asked for a file"))
    panel.exports.export_figure()
    assert warnings == ["Export unavailable"]
