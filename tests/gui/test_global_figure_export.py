"""The Global Parameter Fit window's figure folders match its two plots."""

import re
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.colors import to_hex
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from asymmetry.core.fitting.parameter_models import (
    CrossGroupFitResult,
    ModelFitRange,
    ParameterCompositeModel,
    ParameterGroupData,
    ParameterModelFit,
    ParameterModelFitResult,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.figure_export import script_text
from asymmetry.gui.windows.export_preview import ExportPreview
from asymmetry.gui.windows.global_parameter_fit_window import GlobalParameterFitWindow
from tests._qt_helpers import wait_for
from tests.figure_scripts import run_figure_script

pytestmark = [pytest.mark.gui]

X = np.array([10.0, 20.0, 30.0, 40.0])
SLOPE = 0.02


def global_window(qapp, groups=(("5 K", 5.0), ("10 K", 10.0), ("20 K", 20.0)), *, x_key="field"):
    """A fitted window: one shared slope and, in each group, its own ``b`` and ``c``."""
    data, local, errors = [], {}, {}
    for index, (name, variable) in enumerate(groups):
        b, c = 0.1 * (index + 1), 0.3 - 0.05 * index
        group = f"g{index}"
        data.append(
            ParameterGroupData(
                group, name, X, SLOPE * X + b + c + 0.01 * index, np.full(4, 0.02), variable
            )
        )
        local[group] = ParameterSet([Parameter("b", value=b), Parameter("c", value=c)])
        errors[group] = {"b": 0.01 * (index + 1), "c": 0.02}
    window = GlobalParameterFitWindow()
    window.set_results(
        parameter_name="Lambda",
        x_key=x_key,
        groups=data,
        model=ParameterCompositeModel.from_expression("Linear + Constant"),
        result=CrossGroupFitResult(
            success=True,
            chi_squared=4.0,
            reduced_chi_squared=1.0,
            global_parameters=ParameterSet([Parameter("m", value=SLOPE)]),
            global_uncertainties={"m": 0.001},
            local_parameters=local,
            local_uncertainties=errors,
        ),
    )
    window._fit_columns_combo.setCurrentText("1")
    settle(window, qapp)
    return window


def settle(window, qapp):
    wait_for(lambda: not window._fit_curve_compute_active, qapp)


def select_local(window, *names):
    # Selecting first: the window selects a parameter itself when none is left.
    for chosen in (True, False):
        for row, name in enumerate(list(window._local_y_controls)):
            if (name in names) is chosen:
                window._local_y_selector_table.item(row, 0).setSelected(chosen)


def export(build, tmp_path):
    folder = tmp_path / "global.mplplot"
    folder.mkdir()
    script = script_text(build(folder, cancelled=lambda: False), ".pdf")
    return script, folder, run_figure_script(script, folder)


def points(ax):
    (container,) = ax.containers
    return container[0].get_xydata()


def curves(ax):
    return [line for line in ax.lines if line.get_linestyle() == "-" and len(line.get_xdata()) > 9]


def assert_labels_match(drawn, screen):
    for ax, shown in zip(drawn, screen, strict=True):
        assert ax.get_ylabel().replace("$^{-1}$", "⁻¹") == shown.get_ylabel()
        assert (ax.get_xscale(), ax.get_yscale()) == (shown.get_xscale(), shown.get_yscale())


@pytest.mark.parametrize("x_key", ["field", "temperature"])
@pytest.mark.parametrize("share_x", [False, True])
def test_every_shown_group_is_drawn_once(qapp, tmp_path, x_key, share_x):
    # Two groups with one name and one variable, and a third whose file name would clash.
    names = [("5 K", 5.0), ("5 K", 5.0), ("5_K", 7.0), ("hidden", 9.0)]
    window = global_window(qapp, names, x_key=x_key)
    window._group_visibility["g3"] = False
    window._fit_share_x_check.setChecked(share_x)
    window._refresh_plot()
    _, folder, figure = export(window.exports.figure(window._shown_groups()).build_fits, tmp_path)
    screen = window._left_figure.axes
    assert_labels_match(figure.axes, screen)
    assert figure.axes[-1].get_xlabel() == screen[-1].get_xlabel()
    for index, (ax, shown) in enumerate(zip(figure.axes, screen, strict=True)):
        group = window._groups[index]
        np.testing.assert_allclose(points(ax), np.c_[group.x, group.y])
        (curve,) = curves(ax)
        np.testing.assert_allclose(
            curve.get_ydata(), np.interp(curve.get_xdata(), *curves(shown)[0].get_data()), rtol=1e-6
        )
        labels = [text.get_text() for text in ax.texts] + [ax.get_title()]
        assert [label for label in labels if label] == [names[index][0]]
    headers = [path.read_text() for path in sorted(folder.glob("*.fit"))]
    assert len(headers) == 3
    for header in headers:
        assert re.search(r"! +m .*global", header) and re.search(r"! +b .*local", header)
        assert "! Exported by Asymmetry" in header


def test_group_labels_stay_where_they_were_put(qapp, tmp_path):
    window = global_window(qapp)
    window._fit_share_x_check.setChecked(True)
    window._refresh_plot()
    moved, gone, kept = (n for n in window._plot_annotations if n["is_group_label"])
    moved.update(x=30.0, y=0.8)
    gone.update(y=99.0)
    window._plot_annotations.append(
        {"x": 20.0, "y": 0.8, "text": "note", "axis_tag": "g1", "is_group_label": False}
    )
    window._suppressed_group_label_tags.add("g2")
    window._plot_annotations.remove(kept)
    window._refresh_plot()
    _, _, figure = export(window.exports.figure().build_fits, tmp_path)
    figure.canvas.draw()
    screen = window._left_figure.axes[0]
    (label,) = figure.axes[0].texts
    expected = (screen.transData - screen.transAxes).transform((30.0, 0.8))
    np.testing.assert_allclose(label.xy, expected, atol=1e-4)
    assert [text.get_text() for text in figure.axes[1].texts] == ["10 K", "note"]
    assert figure.axes[1].texts[0].xy == (0.02, 0.95)
    assert not figure.axes[2].texts


def test_a_label_added_by_the_user_is_exported(qapp, tmp_path, monkeypatch):
    window = global_window(qapp)
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args, **_kwargs: ("typed", True))
    ax = window._left_figure.axes[1]
    window._set_add_label_mode(True)
    event = SimpleNamespace(button=1, inaxes=ax, xdata=20.0, ydata=0.7, x=0, y=0, dblclick=False)
    window._on_canvas_button_press(event)
    _, _, figure = export(window.exports.figure().build_fits, tmp_path)
    assert [[text.get_text() for text in ax.texts] for ax in figure.axes] == [[], ["typed"], []]


def test_labels_ignore_the_scale_of_residuals(qapp, tmp_path):
    window = global_window(qapp)
    window._fit_share_x_check.setChecked(True)
    window._refresh_plot()
    window._plot_annotations[0].update(x=30.0, y=0.5, text="base")
    window._fit_residuals_check.setChecked(True)
    window._left_figure.axes[0].set(xlim=(0, 50), ylim=(-1, 1))
    _, _, figure = export(window.exports.figure().build_fits, tmp_path)
    (label,) = figure.axes[0].texts
    assert (label.get_text(), label.xy) == ("base", (0.02, 0.95))


def test_a_group_without_values_leaves_the_others_complete(qapp, tmp_path):
    window = global_window(qapp)
    window._show_components_check.setChecked(True)
    settle(window, qapp)
    window._groups[0].y[:] = np.nan
    _, _, figure = export(window.exports.figure().build_fits, tmp_path)
    assert [ax.get_title() for ax in figure.axes] == ["5 K", "10 K", "20 K"]
    assert not figure.axes[0].has_data()
    assert [ax.get_legend() is not None for ax in figure.axes] == [False, True, False]
    for ax, group in list(zip(figure.axes, window._groups, strict=True))[1:]:
        np.testing.assert_allclose(points(ax)[:, 1], group.y)


def test_groups_are_named_before_their_curves_are_drawn(qapp, tmp_path):
    window = global_window(qapp)
    window._fit_share_x_check.setChecked(True)
    window._plot_annotations.clear()
    window._left_figure.clear()
    window._suppressed_group_label_tags.add("g1")
    _, _, figure = export(window.exports.figure().build_fits, tmp_path)
    labels = [[text.get_text() for text in ax.texts] for ax in figure.axes]
    assert labels == [["5 K"], [], ["20 K"]]


@pytest.mark.parametrize("names", [("b",), ("b", "c")])
@pytest.mark.parametrize("mode", ["Single Axes", "Subplots"])
def test_local_labels_show_on_the_axes_they_were_put_on(qapp, tmp_path, names, mode):
    window = global_window(qapp)
    window._local_plot_mode_combo.setCurrentText(mode)
    select_local(window, *names)
    for tag in ("main", "b", "c"):
        note = {"x": 10.0, "y": 0.2, "text": tag, "axis_tag": tag}
        window._local_plot_annotations.append(note)
    window._refresh_local_parameter_plots()
    _, _, figure = export(window.exports.figure().build_local, tmp_path)
    shown, drawn = (
        [[text.get_text() for text in ax.texts] for ax in each.axes]
        for each in (window._local_figure, figure)
    )
    assert drawn == shown


def test_components_and_logarithmic_x_redraw_as_shown(qapp, tmp_path):
    window = global_window(qapp)
    window._fit_log_y_check.setChecked(True)
    window._show_components_check.setChecked(True)
    window._fit_log_x_check.setChecked(True)
    settle(window, qapp)
    _, folder, figure = export(window.exports.figure().build_fits, tmp_path)
    screen = window._left_figure.axes
    assert_labels_match(figure.axes, screen)
    for ax, shown in zip(figure.axes, screen, strict=True):
        fills = [fill for fill in shown.collections if "Poly" in type(fill).__name__]
        drawn = [fill for fill in ax.collections if "Poly" in type(fill).__name__]
        assert len(fills) == 2
        for ours, theirs in zip(drawn, fills, strict=True):
            np.testing.assert_allclose(
                ours.get_paths()[0].vertices, theirs.get_paths()[0].vertices, atol=1e-6
            )
            np.testing.assert_allclose(ours.get_facecolor(), theirs.get_facecolor())
    shown_legend = [text.get_text() for text in window._left_figure.legends[0].get_texts()]
    assert [text.get_text() for text in figure.axes[0].get_legend().get_texts()] == shown_legend
    assert figure.axes[1].get_legend() is None
    columns = re.search(r"! columns: (.*)", next(folder.glob("*.fit")).read_text())[1].split()
    assert columns[:2] == ["x", "y"] and len(columns) == 4


@pytest.mark.parametrize("aspect", [1.0, 2.6, 5.0])
@pytest.mark.parametrize("share_x", [False, True])
def test_plots_have_the_chosen_aspect_ratio(qapp, tmp_path, aspect, share_x):
    window = global_window(qapp)
    window._fit_subplot_aspect_spin.setValue(aspect)
    window._fit_share_x_check.setChecked(share_x)
    _, _, figure = export(window.exports.figure().build_fits, tmp_path)
    figure.canvas.draw()
    for ax in figure.axes:
        box = ax.get_window_extent()
        assert box.width / box.height == pytest.approx(aspect, rel=0.08)


def add_local_fit(window, name):
    line = ParameterSet([Parameter("m", value=0.01), Parameter("b", value=0.1)])
    fitted = ModelFitRange(
        5.0,
        20.0,
        ParameterCompositeModel(["Linear"]),
        line,
        result=ParameterModelFitResult(success=True, parameters=line),
    )
    key = window._local_group_x_key()
    window._local_model_fits[name] = ParameterModelFit(name, key, ranges=[fitted])


@pytest.mark.parametrize("x_key", ["field", "temperature"])
@pytest.mark.parametrize("mode", ["Subplots", "Single Axes"])
def test_local_parameters_are_drawn_with_errors_and_fits(qapp, tmp_path, x_key, mode):
    window = global_window(qapp, x_key=x_key)
    add_local_fit(window, "b")
    window._local_plot_mode_combo.setCurrentText(mode)
    select_local(window, "b", "c")
    window._local_param_log_y["c"] = True
    window._local_plot_annotations.append(
        {"x": 6.0, "y": 0.2, "text": "note", "axis_tag": "c", "is_group_label": False}
    )
    window._refresh_local_parameter_plots()
    _, folder, figure = export(window.exports.figure().build_local, tmp_path)
    screen = window._local_figure.axes
    assert len(screen) == 2
    assert_labels_match(figure.axes, screen)
    labels = {ax.get_xlabel() for ax in figure.axes} - {""}
    assert (
        labels
        == {ax.get_xlabel() for ax in screen} - {""}
        == {"$T$ (K)" if x_key == "field" else "$B$ (G)"}
    )
    for ax, name in zip(figure.axes, ("b", "c"), strict=True):
        local = window._result.local_parameters.values()
        np.testing.assert_allclose(
            points(ax), [(x, p[name].value) for x, p in zip((5, 10, 20), local)]
        )
    bars = figure.axes[0].containers[0][2][0].get_segments()
    np.testing.assert_allclose([np.ptp(bar[:, 1]) / 2 for bar in bars], [0.01, 0.02, 0.03])
    assert [text.get_text() for text in figure.axes[1].texts] == ["note"]
    (curve,) = curves(figure.axes[0])
    np.testing.assert_allclose(curve.get_ydata(), 0.01 * curve.get_xdata() + 0.1)
    assert sorted(path.suffix for path in folder.iterdir()) == [".dat", ".fit"]


def test_only_selected_parameters_are_drawn(qapp, tmp_path):
    window = global_window(qapp)
    add_local_fit(window, "b")
    add_local_fit(window, "c")
    select_local(window, "c")
    _, folder, figure = export(window.exports.figure().build_local, tmp_path)
    (ax,) = figure.axes
    assert ax.get_ylabel() == window._local_figure.axes[0].get_ylabel() == "$c$"
    assert to_hex(curves(ax)[0].get_color()) == to_hex("red")
    assert [path.name for path in folder.glob("*.fit")] == ["global_local_c.fit"]
    columns = re.search(r"! columns: (.*)", next(folder.glob("*.dat")).read_text())[1]
    assert columns.split() == ["T", "b", "err_b", "c", "err_c", "m", "err_m", "group"]


def test_a_logarithmic_group_axis_leaves_out_zero(qapp, tmp_path):
    window = global_window(
        qapp, [("ZF", 0.0), ("10 G", 10.0), ("100 G", 100.0)], x_key="temperature"
    )
    select_local(window, "b")
    window._local_log_x_check.setChecked(True)
    _, folder, figure = export(window.exports.figure().build_local, tmp_path)
    np.testing.assert_allclose(points(figure.axes[0])[:, 0], [10, 100])
    assert "\n0 " in next(folder.glob("*.dat")).read_text()  # the table keeps the group


def test_a_logarithmic_parameter_leaves_out_negative_values(qapp, tmp_path):
    window = global_window(qapp)
    window._result.local_parameters["g1"]["b"].value = -0.2
    select_local(window, "b")
    window._on_local_param_log_toggled("b", True)
    _, folder, figure = export(window.exports.figure().build_local, tmp_path)
    np.testing.assert_allclose(points(figure.axes[0]), [(5, 0.1), (20, 0.3)])
    table = next(folder.glob("*.dat")).read_text()
    assert " -0.2 " in table and re.search(r"! columns: .* group drawn_b\n", table)


def test_three_parameters_share_a_linear_axis(qapp, tmp_path):
    window = global_window(qapp)
    for index, local in enumerate(window._result.local_parameters.values()):
        local.add(Parameter("m", value=0.5 - 0.3 * index))
    window._local_param_log_y["m"] = True
    window._refresh_local_parameter_plots()
    select_local(window, "b", "c", "m")
    _, _, figure = export(window.exports.figure().build_local, tmp_path)
    (ax,), (screen,) = figure.axes, window._local_figure.axes
    assert_labels_match([ax], [screen])
    assert ax.get_yscale() == "linear"
    drawn = [container[0].get_ydata() for container in ax.containers]
    np.testing.assert_allclose(drawn, [[0.1, 0.2, 0.3], [0.3, 0.25, 0.2], [0.5, 0.2, -0.1]])
    assert len(ax.get_legend().get_texts()) == 3


def test_unticking_a_logarithmic_scale_also_changes_exports(qapp):
    window = global_window(qapp)
    for checked in (True, False):
        window._on_local_param_log_toggled("b", checked)
        assert ("b" in window.exports.gle_snapshot()._local_param_log_y) is checked


def test_export_button_labels_match_intent(qapp):
    window = GlobalParameterFitWindow()
    for button, text in (
        (window._export_btn, "Export fits"),
        (window._export_local_btn, "Export plot(s)"),
    ):
        assert button.text() == text
        actions = [action.text() for action in button.menu().actions()]
        assert actions == ["Export figure…", "Export to GLE…"]
    assert not window._fit_share_x_check.isChecked()


def test_menus_export_both_plots(qapp, tmp_path, monkeypatch):
    window = global_window(qapp)
    for name, button in (("fits", window._export_btn), ("local", window._export_local_btn)):
        folder = tmp_path / f"{name}.mplplot"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, f=folder: (str(f), ""))
        button.menu().actions()[0].trigger()
        previews = window.findChildren(ExportPreview)
        wait_for(lambda p=previews: not any(q.tasks.active_count for q in p), qapp, timeout_s=60)
        qapp.processEvents()
        assert {f"{name}.py", f"{name}.pdf"} <= {path.name for path in folder.iterdir()}


def test_exports_without_a_plot_are_explained(qapp, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda _w, title, _t: shown.append(title))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: pytest.fail("asked for a file"))
    window = GlobalParameterFitWindow()
    window.exports.export_fits_figure()
    window.exports.export_local_figure()
    window = global_window(qapp)
    window._group_visibility = dict.fromkeys(("g0", "g1", "g2"), False)
    window.exports.export_fits_figure()
    window._result.local_parameters.clear()
    window.exports.export_local_figure()
    assert shown == ["No result", "No result", "No groups shown", "No local parameters"]
