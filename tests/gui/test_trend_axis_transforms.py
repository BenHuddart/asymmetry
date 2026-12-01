"""Trend axis transforms (shared x, per-parameter y) + multi-series overlay."""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QDialog

import asymmetry.gui.panels.fit_parameters_panel as fpp
from asymmetry.core.fitting.axis_transforms import AxisTransform
from asymmetry.core.fitting.parameter_models import (
    ModelFitRange,
    ParameterCompositeModel,
    ParameterModelFit,
    ParameterModelFitResult,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.gui.panels.fit_parameters_panel import (
    FitParametersPanel,
    _FitRow,
    _GroupFitData,
)
from asymmetry.gui.panels.model_fit_dialog import ModelFitDialog, _store_last_model_expression
from tests._qt_helpers import wait_for
from tests.gui._trend_panel import card, forbid_trend_optimization


def _row(run_number: int, field: float, lam: float, lam_err: float = 0.02) -> _FitRow:
    return _FitRow(
        run_number=run_number,
        run_label=str(run_number),
        field=field,
        temperature=10.0,
        values={"Lambda": lam},
        errors={"Lambda": lam_err},
    )


def _linear_fit(name: str) -> ParameterModelFit:
    """A converged single-range ``Linear`` trend fit of *name* against field."""
    params = ParameterSet([Parameter("m", value=0.5)])
    return ParameterModelFit(
        parameter_name=name,
        x_key="field",
        ranges=[
            ModelFitRange(
                x_min=None,
                x_max=None,
                model=ParameterCompositeModel(["Linear"]),
                parameters=params,
                result=ParameterModelFitResult(
                    success=True,
                    parameters=params,
                    chi_squared=2.4,
                    reduced_chi_squared=1.2,
                    n_points=3,
                    uncertainties={"m": 0.05},
                ),
            )
        ],
    )


def _lambda_series(fields: list[float], lambdas: list[float]) -> list[_FitRow]:
    return [_row(i + 1, f, lam) for i, (f, lam) in enumerate(zip(fields, lambdas, strict=True))]


def _panel_with_rows(rows: list[_FitRow]) -> FitParametersPanel:
    panel = FitParametersPanel()
    panel._rows = rows
    panel._varying_params = ["Lambda"]
    panel._inferred_x_key = "field"
    panel._selected_y_param_names = ["Lambda"]
    panel._rebuild_y_controls(preferred_selected=["Lambda"])
    return panel


def _two_param_rows() -> list[_FitRow]:
    """Rows carrying both λ and β, all values positive (every preset defined)."""
    rows = _lambda_series([1.0, 2.0, 3.0], [4.0, 2.0, 1.0])
    for i, row in enumerate(rows):
        row.values["Beta"] = 1.0 + i
        row.errors["Beta"] = 0.05
    return rows


def _two_param_panel(rows: list[_FitRow] | None = None) -> FitParametersPanel:
    rows = _two_param_rows() if rows is None else rows
    panel = FitParametersPanel()
    panel._rows = rows
    panel._varying_params = ["Lambda", "Beta"]
    panel._inferred_x_key = "field"
    panel._selected_y_param_names = ["Lambda", "Beta"]
    panel._rebuild_y_controls(preferred_selected=["Lambda", "Beta"])
    return panel


# ---------------------------------------------------------------------------
# Data-assembly boundary
# ---------------------------------------------------------------------------


def test_x_transform_applied_to_arrays(qapp):
    panel = _panel_with_rows(_lambda_series([1.0, 2.0], [4.0, 2.0]))
    panel._x_transform = AxisTransform.preset("square")
    x_vals, _ = panel._apply_x_transform(np.array([1.0, 2.0]), None)
    np.testing.assert_allclose(x_vals, [1.0, 4.0])


def test_y_transform_reciprocal_with_error_propagation(qapp):
    rows = _lambda_series([1.0, 2.0], [4.0, 2.0])
    panel = _panel_with_rows(rows)
    panel._set_y_transform("Lambda", AxisTransform.preset("reciprocal"))
    y_vals, y_err = panel._series_y_arrays(rows, "Lambda")
    np.testing.assert_allclose(y_vals, [0.25, 0.5])
    # sigma_(1/λ) = sigma_λ / λ^2
    np.testing.assert_allclose(y_err, [0.02 / 16.0, 0.02 / 4.0])


def test_identity_transform_is_passthrough(qapp):
    rows = _lambda_series([1.0, 2.0], [4.0, 2.0])
    panel = _panel_with_rows(rows)
    y_vals, y_err = panel._series_y_arrays(rows, "Lambda")
    np.testing.assert_allclose(y_vals, [4.0, 2.0])
    np.testing.assert_allclose(y_err, [0.02, 0.02])


def test_identity_lens_is_absence_not_an_entry(qapp):
    panel = _panel_with_rows(_lambda_series([1.0, 2.0], [4.0, 2.0]))
    panel._set_y_transform("Lambda", AxisTransform.preset("log"))
    assert panel._y_transforms == {"Lambda": AxisTransform.preset("log")}
    panel._set_y_transform("Lambda", AxisTransform.identity())
    assert panel._y_transforms == {}
    assert panel._y_transform_for("Lambda").is_identity


# ---------------------------------------------------------------------------
# Per-parameter independence
# ---------------------------------------------------------------------------


def test_each_parameter_carries_its_own_lens(qapp):
    rows = _two_param_rows()
    panel = _two_param_panel(rows)
    panel._set_y_transform("Lambda", AxisTransform.preset("reciprocal"))
    panel._set_y_transform("Beta", AxisTransform.preset("log"))

    lam_vals, _ = panel._series_y_arrays(rows, "Lambda")
    beta_vals, _ = panel._series_y_arrays(rows, "Beta")
    np.testing.assert_allclose(lam_vals, [0.25, 0.5, 1.0])
    np.testing.assert_allclose(beta_vals, np.log([1.0, 2.0, 3.0]))
    assert panel._transformed_y_axis_label("Lambda").startswith("1/")
    assert panel._transformed_y_axis_label("Beta").startswith("ln")


def test_twin_axes_show_each_parameter_through_its_own_lens(qapp):
    panel = _two_param_panel()
    panel._overlay_button.setChecked(True)
    panel._set_y_transform("Lambda", AxisTransform.preset("reciprocal"))
    panel._set_y_transform("Beta", AxisTransform.preset("log"))
    panel._draw_plot()
    left, right = panel._figure.axes[0], panel._figure.axes[1]
    assert left.get_ylabel().startswith("1/")
    assert right.get_ylabel().startswith("ln")


def test_each_card_shows_its_own_lens(qapp):
    panel = _two_param_panel()
    panel._set_y_transform("Lambda", AxisTransform.preset("reciprocal"))
    panel._set_y_transform("Beta", AxisTransform.preset("log"))
    assert card(panel, "Lambda").transform_button.text() == "1/y"
    assert card(panel, "Beta").transform_button.text() == "ln y"


def test_y_transform_menu_applies_to_one_parameter(qapp, monkeypatch):
    panel = _two_param_panel()
    monkeypatch.setattr(
        FitParametersPanel,
        "_exec_menu",
        lambda _self, menu, _pos: next(a for a in menu.actions() if a.data() == "reciprocal"),
    )
    panel._show_y_transform_menu("Lambda", QPoint(0, 0))
    assert panel._y_transform_for("Lambda") == AxisTransform.preset("reciprocal")
    assert panel._y_transform_for("Beta").is_identity


def test_custom_memory_key_is_per_parameter(qapp, monkeypatch):
    panel = _two_param_panel()
    import asymmetry.gui.panels.axis_transform_dialog as atd

    class _AcceptingDialog:
        def __init__(self, **_kwargs) -> None:
            pass

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

        def expression(self) -> str:
            return "1/x"

    monkeypatch.setattr(atd, "AxisTransformDialog", _AcceptingDialog)
    panel._prompt_custom_axis_transform("y", name="Beta")
    assert panel._axis_transform_custom_memory == {"y:Beta": "1/x"}
    assert panel._y_transform_for("Beta") == AxisTransform.custom("1/x")
    assert panel._y_transform_for("Lambda").is_identity


# ---------------------------------------------------------------------------
# Labels & header chip
# ---------------------------------------------------------------------------


def test_transformed_axis_labels(qapp):
    panel = _panel_with_rows(_lambda_series([1.0], [4.0]))
    panel._x_transform = AxisTransform.preset("square")
    panel._set_y_transform("Lambda", AxisTransform.preset("reciprocal"))
    # Unit-aware: the field unit (G) is squared, and the reciprocal Y keeps its
    # transformed unit.
    assert panel._transformed_x_axis_label("field") == "B² (G²)"
    assert panel._transformed_y_axis_label("Lambda").startswith("1/")


def test_lens_buttons_name_the_active_transform(qapp):
    panel = _two_param_panel()
    panel._set_x_transform(AxisTransform.preset("reciprocal"))
    panel._set_y_transform("Lambda", AxisTransform.preset("log"))
    assert panel._x_transform_button.text() == "1/x"
    assert card(panel, "Lambda").transform_button.text() == "ln y"
    # An untransformed parameter keeps the resting ƒ glyph.
    assert card(panel, "Beta").transform_button.text() == "ƒ"


# ---------------------------------------------------------------------------
# Log-scale guard
# ---------------------------------------------------------------------------


def test_log_transform_disables_log_axis_checkbox(qapp):
    panel = _panel_with_rows(_lambda_series([1.0, 2.0], [4.0, 2.0]))
    panel._log_x_check.setChecked(True)
    panel._set_x_transform(AxisTransform.preset("log"))
    assert not panel._log_x_check.isEnabled()
    assert not panel._log_x_check.isChecked()
    # Clearing the transform restores the checkbox.
    panel._set_x_transform(AxisTransform.identity())
    assert panel._log_x_check.isEnabled()


def test_log_y_transform_disables_only_that_parameters_log(qapp):
    panel = _two_param_panel()
    lam, beta = panel._y_controls["Lambda"], panel._y_controls["Beta"]
    lam.log.setChecked(True)
    beta.log.setChecked(True)
    panel._set_y_transform("Lambda", AxisTransform.preset("log"))
    assert not lam.log.isEnabled()
    assert not lam.log.isChecked()
    assert beta.log.isEnabled()
    assert beta.log.isChecked()


# ---------------------------------------------------------------------------
# Overlay staleness guard
# ---------------------------------------------------------------------------


def test_overlay_suppressed_when_transform_changes(qapp):
    panel = _panel_with_rows(_lambda_series([1.0, 2.0], [4.0, 2.0]))
    panel._model_fits["Lambda"] = _linear_fit("Lambda")
    # A fit recorded under identity is not suppressed under identity...
    panel._model_fits["Lambda"].axis_transforms = panel._transform_signature("Lambda")
    assert not panel._overlay_suppressed_for_transform("Lambda")
    # ...but is once a transform is active it was not fit under.
    panel._x_transform = AxisTransform.preset("square")
    assert panel._overlay_suppressed_for_transform("Lambda")


def test_one_parameters_lens_does_not_strand_anothers_fit(qapp):
    panel = _two_param_panel()
    for name in ("Lambda", "Beta"):
        panel._model_fits[name] = _linear_fit(name)
        panel._model_fits[name].axis_transforms = panel._transform_signature(name)
    panel._set_y_transform("Lambda", AxisTransform.preset("reciprocal"))
    assert panel._overlay_suppressed_for_transform("Lambda")
    assert not panel._overlay_suppressed_for_transform("Beta")
    assert panel._y_controls["Lambda"].fit_button.text() == "Fit ⚠"
    assert panel._y_controls["Beta"].fit_button.text() == "Fit ✓"


# ---------------------------------------------------------------------------
# State round-trip
# ---------------------------------------------------------------------------


def test_transform_state_round_trip(qapp):
    panel = _two_param_panel()
    panel._set_x_transform(AxisTransform.preset("square"))
    panel._set_y_transform("Lambda", AxisTransform.custom("1/x"))
    panel._set_y_transform("Beta", AxisTransform.preset("log"))
    panel._axis_transform_custom_memory["y:Lambda"] = "1/x"
    state = panel.get_state()

    restored = FitParametersPanel()
    restored.restore_state(state)
    assert restored._x_transform == AxisTransform.preset("square")
    assert restored._y_transform_for("Lambda") == AxisTransform.custom("1/x")
    assert restored._y_transform_for("Beta") == AxisTransform.preset("log")
    assert restored._axis_transform_custom_memory.get("y:Lambda") == "1/x"


def test_identity_transform_not_persisted(qapp):
    panel = _panel_with_rows(_lambda_series([1.0], [4.0]))
    state = panel.get_state()
    assert state["x_transform"] == {}
    assert state["y_transforms"] == {}
    assert "y_transform" not in state


def test_legacy_y_transform_migrates_onto_selected_parameters_only(qapp):
    panel = _two_param_panel()
    state = panel.get_state()
    # A project written before the lens was per parameter: one y_transform, which
    # was only ever visible on the parameters that state had selected.
    del state["y_transforms"]
    state["y_transform"] = AxisTransform.preset("reciprocal").to_dict()
    state["selected_y_params"] = ["Lambda"]

    restored = FitParametersPanel()
    restored.restore_state(state)
    assert restored._y_transform_for("Lambda") == AxisTransform.preset("reciprocal")
    assert restored._y_transform_for("Beta").is_identity


# ---------------------------------------------------------------------------
# Multi-series overlay
# ---------------------------------------------------------------------------


def _group(gid: str, name: str, rows: list[_FitRow]) -> _GroupFitData:
    return _GroupFitData(
        group_id=gid,
        group_name=name,
        rows=rows,
        global_params=None,
        varying_params=["Lambda"],
        inferred_x_key="field",
        model_fits={},
        plot_annotations=[],
    )


def _panel_with_two_series(qapp) -> FitParametersPanel:
    rows_a = _lambda_series([1.0, 2.0, 3.0], [4.0, 2.0, 1.5])
    rows_b = _lambda_series([1.0, 2.0, 3.0], [3.0, 1.6, 1.2])
    g_a = _group("A", "400 G", rows_a)
    g_b = _group("B", "200 G", rows_b)
    panel = FitParametersPanel()
    panel._group_fit_results = {"A": g_a, "B": g_b}
    panel._rebuild_group_buttons()
    panel._active_group_id = "A"
    panel._rows = list(rows_a)
    panel._varying_params = ["Lambda"]
    panel._inferred_x_key = "field"
    panel._selected_y_param_names = ["Lambda"]
    panel._rebuild_y_controls(preferred_selected=["Lambda"])
    return panel


def test_series_to_plot_single_when_one_selected(qapp):
    panel = _panel_with_two_series(qapp)
    panel._set_selected_group_ids(["A"], emit=False)
    series = panel._series_to_plot()
    assert len(series) == 1
    assert series[0].is_active


def test_accepted_transformed_fit_survives_series_publication_and_restore(
    qapp, monkeypatch, tmp_path
):
    from asymmetry.core.project import load_project, save_project
    from asymmetry.core.project.schema import CURRENT_SCHEMA_VERSION

    panel = FitParametersPanel()
    entries = [
        (
            key,
            key,
            [
                {
                    "run_number": i,
                    "field": field,
                    "values": {"Lambda": rate},
                    "errors": {"Lambda": 0.1},
                }
                for i, (field, rate) in enumerate(zip((1, 2, 3), rates, strict=True), 1)
            ],
        )
        for key, rates in (("A", (2, 4, 6)), ("B", (1, 3, 5)))
    ]
    panel.load_representation_series(entries, select_id="A")
    transform = AxisTransform.preset("square")
    panel._set_x_transform(transform)
    _store_last_model_expression("Lambda", "field", "Linear", panel._trend_model_memory)

    def accept_fit(dialog):
        dialog._run_fit(0)
        wait_for(lambda: not dialog._fit_in_progress, qapp)
        result = dialog.get_model_fit().ranges[0].result
        assert result.success, result.message
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ModelFitDialog, "exec", accept_fit)
    panel.model_fit_completed.connect(lambda *_: panel.load_representation_series(entries))
    card(panel, "Lambda").fit_button.click()
    assert panel._active_overlay_params() == ["Lambda"]
    wait_for(
        lambda: any(
            line.get_visible() and len(line.get_xdata()) > 2
            for ax in card(panel, "Lambda").figure.axes
            for line in ax.get_lines()
        ),
        qapp,
    )

    panel.select_series(["B"])
    assert panel._active_overlay_params() == []
    panel.select_series(["A"])
    assert panel._active_overlay_params() == ["Lambda"]
    panel._set_x_transform(AxisTransform.identity())
    assert panel._active_overlay_params() == []
    assert list(panel._gle_snapshot()._iter_active_fit_ranges("field")) == []

    def accept_existing_fit(dialog):
        assert dialog.get_model_fit().ranges[0].result.success
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ModelFitDialog, "exec", accept_existing_fit)
    card(panel, "Lambda").fit_button.click()
    assert panel._active_overlay_params() == []

    path = tmp_path / "trend.asymp"
    state = panel.get_state()
    save_project(
        {"schema_version": CURRENT_SCHEMA_VERSION, "datasets": [], "fit_parameters_state": state},
        path,
    )
    restored = FitParametersPanel()
    restored.restore_state(load_project(path)["fit_parameters_state"])
    assert restored._active_overlay_params() == []
    restored._set_x_transform(transform)
    assert restored._active_overlay_params() == ["Lambda"]
    assert [name for name, _, _ in restored._gle_snapshot()._iter_active_fit_ranges("field")] == [
        "Lambda"
    ]

    # Legacy group fits without recorded transforms still load on raw axes.
    del state["group_fit_results"]["A"]["model_fits"]["Lambda"]["axis_transforms"]
    restored.restore_state(state)
    assert restored._active_overlay_params() == ["Lambda"]
    restored._set_x_transform(transform)
    assert restored._active_overlay_params() == []

    def remove_fit(dialog):
        dialog._remove_fit_btn.click()
        return dialog.result()

    monkeypatch.setattr(ModelFitDialog, "exec", remove_fit)
    card(panel, "Lambda").fit_button.click()
    assert "Lambda" not in panel._model_fits
    panel._set_x_transform(transform)
    assert panel._active_overlay_params() == []


def test_series_to_plot_overlay_when_multiple_selected(qapp):
    panel = _panel_with_two_series(qapp)
    panel._set_selected_group_ids(["A", "B"], emit=False)
    series = panel._series_to_plot()
    assert len(series) == 2
    names = {s.name for s in series}
    assert names == {"400 G", "200 G"}
    # Distinct, stable colours per series.
    assert len({s.color for s in series}) == 2
    assert sum(s.is_active for s in series) == 1


def _read_tsv(path):
    lines = path.read_text().splitlines()
    comments = [ln for ln in lines if ln.startswith("#")]
    data = [ln for ln in lines if not ln.startswith("#")]
    header = data[0].split("\t")
    body = [ln.split("\t") for ln in data[1:]]
    return comments, header, body


def _export_tsv(panel, out, monkeypatch):
    monkeypatch.setattr(
        fpp.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), ""))
    )
    panel._export_tsv()
    return _read_tsv(out)


def test_tsv_export_transformed_columns_and_provenance(qapp, tmp_path, monkeypatch):
    panel = _panel_with_rows(_lambda_series([1.0, 2.0, 3.0], [4.0, 2.0, 1.5]))
    panel._set_x_transform(AxisTransform.preset("square"))
    panel._set_y_transform("Lambda", AxisTransform.preset("reciprocal"))
    comments, header, body = _export_tsv(panel, tmp_path / "t.tsv", monkeypatch)

    assert "# X transform: x**2" in comments
    assert "# Y transform [Lambda]: 1/x" in comments
    # Raw columns stay; transformed columns are appended (unit-aware headers).
    assert "B (G)" in header and "reduced_chi2" in header
    assert "B² (G²)" in header
    assert any(h.startswith("1/") for h in header)
    assert "Series" not in header  # single series: no Series column
    # The transformed B² column equals field² for the first data row.
    b2_col = header.index("B² (G²)")
    assert float(body[0][b2_col]) == pytest.approx(1.0)


def test_tsv_export_carries_one_column_pair_and_comment_per_lens(qapp, tmp_path, monkeypatch):
    panel = _two_param_panel()
    panel._set_y_transform("Lambda", AxisTransform.preset("reciprocal"))
    panel._set_y_transform("Beta", AxisTransform.preset("log"))
    comments, header, body = _export_tsv(panel, tmp_path / "t.tsv", monkeypatch)

    assert [c for c in comments if c.startswith("# Y transform")] == [
        "# Y transform [Lambda]: 1/x",
        "# Y transform [Beta]: log(x)",
    ]
    # Four appended columns (value + error for each lens), after χ².
    appended = header[header.index("chi2") + 1 :]
    assert len(appended) == 4
    assert appended[0].startswith("1/") and appended[1] == f"err_{appended[0]}"
    assert appended[2].startswith("ln") and appended[3] == f"err_{appended[2]}"
    # Each column holds its own parameter's transform of the raw value.
    assert float(body[0][header.index(appended[0])]) == pytest.approx(0.25)
    assert float(body[0][header.index(appended[2])]) == pytest.approx(0.0)


def test_tsv_export_skips_untransformed_parameters(qapp, tmp_path, monkeypatch):
    panel = _two_param_panel()
    panel._set_y_transform("Beta", AxisTransform.preset("log"))
    comments, header, _body = _export_tsv(panel, tmp_path / "t.tsv", monkeypatch)

    assert [c for c in comments if c.startswith("# Y transform")] == [
        "# Y transform [Beta]: log(x)"
    ]
    appended = header[header.index("chi2") + 1 :]
    assert len(appended) == 2
    assert appended[0].startswith("ln")


def test_tsv_export_overlay_has_series_column(qapp, tmp_path, monkeypatch):
    panel = _panel_with_two_series(qapp)
    panel._set_selected_group_ids(["A", "B"], emit=False)
    _comments, header, body = _export_tsv(panel, tmp_path / "t.tsv", monkeypatch)
    assert header[0] == "Series"
    series_names = {r[0] for r in body}
    assert series_names == {"400 G", "200 G"}


def test_tsv_export_plain_single_series_no_extra_columns(qapp, tmp_path, monkeypatch):
    panel = _panel_with_rows(_lambda_series([1.0, 2.0], [4.0, 2.0]))
    _comments, header, _body = _export_tsv(panel, tmp_path / "t.tsv", monkeypatch)
    assert "Series" not in header
    assert header[:3] == ["Run", "B (G)", "T (K)"]


def test_gle_data_file_appends_transformed_columns(qapp, tmp_path):
    panel = _panel_with_rows(_lambda_series([1.0, 2.0, 3.0], [4.0, 2.0, 1.5]))
    panel._set_x_transform(AxisTransform.preset("square"))
    panel._set_y_transform("Lambda", AxisTransform.preset("reciprocal"))
    data_path = tmp_path / "fit.dat"
    panel._write_gle_data_file(data_path)
    text = data_path.read_text()

    assert "! X transform: x**2" in text
    assert "! Y transform [Lambda]: 1/x" in text
    # Transformed columns are appended after the χ² pair, so raw column indices
    # (B_field at c2) are unchanged and the transformed x lands past them.
    x_col = panel._gle_transformed_x_column()
    assert x_col is not None and x_col > panel._gle_base_column_count()
    # First data row: raw B = 1.0 at c2, transformed B² = 1.0 at the new column.
    data_rows = [ln for ln in text.splitlines() if not ln.startswith("!") and ln.strip()]
    first = data_rows[0].split()
    assert float(first[1]) == pytest.approx(1.0)  # raw B (G)
    assert float(first[x_col - 1]) == pytest.approx(1.0)  # transformed B²


def test_gle_columns_follow_the_transformed_parameters(qapp, tmp_path):
    panel = _two_param_panel()
    panel._set_y_transform("Beta", AxisTransform.preset("log"))
    # Only the transformed parameter owns a transformed column pair.
    assert panel._gle_transformed_columns_for_param("Lambda") is None
    beta_cols = panel._gle_transformed_columns_for_param("Beta")
    assert beta_cols == (panel._gle_base_column_count() + 1, panel._gle_base_column_count() + 2)
    assert panel._gle_effective_columns_for_param("Lambda") == panel._gle_columns_for_param(
        "Lambda"
    )
    assert panel._gle_effective_y_label("Lambda") == fpp._format_gle_label("Lambda")
    assert panel._gle_effective_y_label("Beta").startswith("ln")

    data_path = tmp_path / "fit.dat"
    panel._write_gle_data_file(data_path)
    data_rows = [
        ln for ln in data_path.read_text().splitlines() if not ln.startswith("!") and ln.strip()
    ]
    # ln β = ln 1 = 0 for the first row, read straight from its mapped column.
    assert float(data_rows[0].split()[beta_cols[0] - 1]) == pytest.approx(0.0)


def test_gle_effective_columns_point_at_transformed(qapp):
    panel = _panel_with_rows(_lambda_series([1.0, 2.0], [4.0, 2.0]))
    # Untransformed: effective == raw.
    assert panel._gle_effective_x_column("field") == panel._gle_x_column("field")
    panel._set_x_transform(AxisTransform.preset("square"))
    panel._set_y_transform("Lambda", AxisTransform.preset("reciprocal"))
    assert panel._gle_effective_x_column("field") == panel._gle_transformed_x_column()
    assert panel._gle_effective_columns_for_param("Lambda") == (
        panel._gle_transformed_columns_for_param("Lambda")
    )


def test_gle_iter_skips_stale_transform_fits(qapp):
    panel = _panel_with_rows(_lambda_series([1.0, 2.0], [4.0, 2.0]))
    panel._model_fits["Lambda"] = _linear_fit("Lambda")
    # Recorded under identity → visible under identity.
    panel._model_fits["Lambda"].axis_transforms = panel._transform_signature("Lambda")
    assert [p for p, _i, _r in panel._iter_active_fit_ranges("field")] == ["Lambda"]
    # A transform the fit was NOT computed under → the .fit sidecar is skipped.
    panel._set_x_transform(AxisTransform.preset("square"))
    assert list(panel._iter_active_fit_ranges("field")) == []


def test_select_series_public_api_arms_overlay(qapp):
    panel = _panel_with_two_series(qapp)
    panel.select_series(["A", "B"])
    series = panel._series_to_plot()
    assert {s.name for s in series} == {"400 G", "200 G"}
    # Unknown ids are ignored; all-unknown is a no-op (selection unchanged).
    panel.select_series(["nope"])
    assert len(panel._series_to_plot()) == 2


def test_active_series_flagged_in_legend(qapp):
    panel = _panel_with_two_series(qapp)
    panel._overlay_button.setChecked(True)
    panel.select_series(["A", "B"])
    panel._draw_plot()
    ax = panel._figure.axes[0]
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any(lbl.endswith("(active)") for lbl in labels)
    assert sum(lbl.endswith("(active)") for lbl in labels) == 1


def test_stale_fit_button_shows_warning_state(qapp):
    panel = _panel_with_rows(_lambda_series([1.0, 2.0], [4.0, 2.0]))
    panel._model_fits["Lambda"] = _linear_fit("Lambda")
    panel._model_fits["Lambda"].axis_transforms = panel._transform_signature("Lambda")
    panel._refresh_model_fit_button_labels()
    assert panel._y_controls["Lambda"].fit_button.text() == "Fit ✓"
    # A transform the fit was not computed under → stale ⚠ state, not a bare star.
    panel._set_x_transform(AxisTransform.preset("square"))
    assert panel._y_controls["Lambda"].fit_button.text() == "Fit ⚠"
    # Returning to the fit's transform clears the warning.
    panel._set_x_transform(AxisTransform.identity())
    assert panel._y_controls["Lambda"].fit_button.text() == "Fit ✓"


def test_transform_dropped_count(qapp):
    rows = _lambda_series([0.0, 1.0, 2.0], [4.0, -1.0, 2.0])
    panel = _panel_with_rows(rows)
    # No transform → nothing dropped.
    assert panel._transform_dropped_count(rows, "field", ["Lambda"]) == 0
    # 1/x drops the zero-field point.
    panel._x_transform = AxisTransform.preset("reciprocal")
    assert panel._transform_dropped_count(rows, "field", ["Lambda"]) == 1
    # ln y additionally drops the negative-λ point (distinct row) → 2 total.
    panel._set_y_transform("Lambda", AxisTransform.preset("log"))
    assert panel._transform_dropped_count(rows, "field", ["Lambda"]) == 2


def test_transform_dropped_count_only_counts_the_parameters_own_lens(qapp):
    rows = _two_param_rows()
    rows[0].values["Beta"] = -1.0
    panel = _two_param_panel(rows)
    panel._set_y_transform("Lambda", AxisTransform.preset("log"))
    # λ is positive throughout; the negative β is only dropped once β itself
    # carries a log lens.
    assert panel._transform_dropped_count(rows, "field", ["Lambda", "Beta"]) == 0
    panel._set_y_transform("Beta", AxisTransform.preset("log"))
    assert panel._transform_dropped_count(rows, "field", ["Lambda", "Beta"]) == 1


def test_provenance_reports_transform_drops(qapp):
    rows = _lambda_series([0.0, 1.0], [4.0, 2.0])
    panel = _panel_with_rows(rows)
    panel._update_trend_provenance(rows, transform_dropped=1)
    label = panel._trend_provenance_label
    # The panel isn't shown in a headless test, so check the explicit-hidden flag
    # (cleared by label.show()) rather than isVisible(), which needs a shown parent.
    assert not label.isHidden()
    assert "dropped by transform" in label.text()


def test_component_sort_places_polynomials_by_degree():
    from asymmetry.gui.panels.model_fit_dialog import _component_sort_key

    ordered = sorted(["Cubic", "Arrhenius", "Linear", "Quadratic"], key=_component_sort_key)
    assert ordered == ["Arrhenius", "Linear", "Quadratic", "Cubic"]


def test_multi_series_draw_smoke(qapp):
    panel = _panel_with_two_series(qapp)
    panel._overlay_button.setChecked(True)
    panel.select_series(["A", "B"])
    panel._x_transform = AxisTransform.preset("square")
    panel._set_y_transform("Lambda", AxisTransform.preset("reciprocal"))
    # Should render two overlaid, transformed series without raising.
    panel._draw_plot()
    ax = panel._figure.axes[0]
    assert ax.get_xlabel() == "B² (G²)"
    # One scatter collection per series.
    assert len(ax.collections) >= 2


def test_refit_after_an_exclusion_solves_in_the_lens_coordinates(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asymmetry.core.fitting.parameter_models import (
        ModelFitRange,
        ParameterModelFit,
        ParameterModelFitResult,
    )

    # λ falls with B, so 1/λ rises: the refit's slope sign tells which
    # coordinates it solved in.
    panel = _panel_with_rows(_lambda_series([1.0, 2.0, 3.0, 4.0, 5.0], [4.0, 2.0, 1.0, 0.5, 0.4]))
    panel._set_y_transform("Lambda", AxisTransform.custom("1/x"))
    params = ParameterSet([Parameter("m", value=0.1), Parameter("b", value=0.1)])
    panel._model_fits["Lambda"] = ParameterModelFit(
        parameter_name="Lambda",
        x_key="field",
        ranges=[
            ModelFitRange(
                x_min=None,
                x_max=None,
                model=ParameterCompositeModel(["Linear"]),
                parameters=params,
                result=ParameterModelFitResult(success=True, parameters=params),
            )
        ],
    )
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        panel._tasks,
        "start",
        lambda fn, on_finished, on_error: captured.update(fn=fn, done=on_finished),
    )
    panel._rows[-1].include_in_trend = False

    panel.refit_active_model_fits()
    captured["done"](captured["fn"](None))

    refit = panel._model_fits["Lambda"].ranges[0]
    assert refit.result.success
    assert refit.result.parameters["m"].value > 0
    assert panel._model_fits["Lambda"].axis_transforms == panel._transform_signature("Lambda")


def test_overlay_legend_carries_each_parameters_lens(qapp) -> None:
    rows = _two_param_rows()
    for i, row in enumerate(rows):
        row.values["A"] = 0.2 + 0.01 * i
        row.errors["A"] = 0.01
    panel = FitParametersPanel()
    panel._rows = rows
    panel._varying_params = ["Lambda", "Beta", "A"]
    panel._inferred_x_key = "field"
    panel._rebuild_y_controls(preferred_selected=["Lambda", "Beta", "A"])
    panel._set_y_transform("Lambda", AxisTransform.custom("1/x"))
    panel._overlay_button.setChecked(True)

    panel._draw_plot()

    ax = panel._figure.axes[0]
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert panel._transformed_y_axis_label("Lambda") in labels
    assert fpp._format_plot_legend_label("Beta") in labels
    assert ax.get_ylabel() == "Parameter value"
    # The export legend says the same thing about the same parameter.
    assert panel._legend_param_label("Lambda", gle=True) == panel._transformed_y_export_header(
        "Lambda"
    )
    assert panel._legend_param_label("Beta", gle=True) == fpp._format_gle_legend_label("Beta")


@pytest.mark.parametrize("converted", [False, True])
def test_captured_gaussian_series_reaches_real_model_fit_worker(qapp, monkeypatch, converted):
    from PySide6.QtCore import QEventLoop, QTimer

    from asymmetry.core.fitting.composite import CompositeModel
    from asymmetry.core.fitting.sc import GaussianWidth
    from asymmetry.core.fitting.sc.models import brandt_field_width_sigma
    from asymmetry.core.representation import FitSeries, RepresentationType
    from asymmetry.gui.mainwindow import MainWindow
    from asymmetry.gui.panels.model_fit_dialog import ModelFitDialog

    fields = np.array([20.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1200.0, 2000.0])
    widths = brandt_field_width_sigma(fields, 220, 2) / GaussianWidth.GAUSSIAN_COMPONENT.value
    source = CompositeModel.from_expression("Gaussian")
    series = FitSeries(
        "gaussian",
        RepresentationType.TIME_FB_ASYMMETRY,
        member_run_numbers=list(range(len(fields))),
        canonical_model=source.to_dict(),
        results_by_run={
            i: {
                "success": True,
                "parameters": {"sigma": width},
                "uncertainties": {"sigma": 0.01},
                "field": field,
                "temperature": 1.0,
                "model_name": "a misleading display label",
            }
            for i, (field, width) in enumerate(zip(fields, widths, strict=True))
        },
    )
    window = MainWindow()
    rows = window._build_series_rows(series)
    panel = window._fit_parameters_panel
    panel.load_representation_series([("gaussian", "Gaussian", rows)])
    panel._x_key = "field"
    panel._inferred_x_key = "field"
    if converted:
        panel._set_y_transform("sigma", AxisTransform.custom("sqrt(2)*x"))
    seen = {}

    class DrivenDialog(ModelFitDialog):
        def exec(self):
            model = ParameterCompositeModel.from_expression("SC_Brandt_VortexLattice")
            parameters = ParameterSet(
                [
                    Parameter("lambda_ab", 220, min=1),
                    Parameter("Bc2", 2, fixed=True),
                    Parameter("sigma_bg", 0, fixed=True),
                ]
            )
            self._fit.ranges = [ModelFitRange(None, None, model, parameters)]
            self._select_range(0)
            seen.update(y=self._y.copy(), errors=self._yerr.copy(), context=self._width_context)
            self._run_fit(0)
            loop = QEventLoop()
            timer = QTimer()
            timer.timeout.connect(lambda: loop.quit() if not self._fit_in_progress else None)
            timer.start(10)
            QTimer.singleShot(10000, loop.quit)
            loop.exec()
            timer.stop()
            assert not self._fit_in_progress
            seen["result"] = self._fit.ranges[0].result

            self.reject()
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(
        "asymmetry.gui.panels.model_fit_dialog._show_warning",
        lambda parent, title, message: seen.update(message=message),
    )
    monkeypatch.setattr(fpp, "ModelFitDialog", DrivenDialog)
    panel._open_model_fit_dialog("sigma")
    assert seen["context"].sources[0].component == "Gaussian"
    factor = GaussianWidth.GAUSSIAN_COMPONENT.value if converted else 1.0
    np.testing.assert_allclose(seen["y"], widths * factor)
    np.testing.assert_allclose(seen["errors"], np.full_like(widths, 0.01 * factor))
    if converted:
        assert seen["result"].success
        assert seen["result"].parameters["lambda_ab"].value == pytest.approx(220, rel=1e-5)
    else:
        assert seen["result"] is None
        assert "second-moment" in seen["message"]
        assert "Traceback" not in seen["message"]
    window.close()


def test_width_history_survives_changed_lens_and_restore_without_fitting(
    qapp, monkeypatch, tmp_path
):
    from asymmetry.core.fitting.sc import GaussianWidth
    from asymmetry.core.fitting.sc.trend_width import TrendWidthContext, WidthSource

    panel = _panel_with_rows(_lambda_series([1, 2, 3], [4, 2, 1]))
    source = WidthSource("Gaussian", 0, "sigma", (GaussianWidth.GAUSSIAN_COMPONENT,))
    for row in panel._rows:
        row.parameter_sources["Lambda"] = source.to_dict()
    fit = _linear_fit("Lambda")
    fit.ranges[0].result.input_width_context = TrendWidthContext(
        "Lambda", (source,) * 3, AxisTransform.custom("sqrt(2)*x")
    ).to_dict()
    panel._model_fits["Lambda"] = fit
    panel._set_y_transform("Lambda", AxisTransform.custom("sqrt(2)*x"))
    panel._model_fits["Lambda"].axis_transforms = panel._transform_signature("Lambda")
    assert not panel._overlay_suppressed_for_transform("Lambda")
    panel._set_y_transform("Lambda", AxisTransform.identity())
    state = panel.get_state()
    forbid_trend_optimization(monkeypatch)
    from asymmetry.core.project.schema import CURRENT_SCHEMA_VERSION, load_project, save_project

    path = tmp_path / "width-history.asymp"
    save_project(
        {"schema_version": CURRENT_SCHEMA_VERSION, "datasets": [], "fit_parameters_state": state},
        path,
    )
    restored = FitParametersPanel()
    restored.restore_state(load_project(path)["fit_parameters_state"])
    result = restored._model_fits["Lambda"].ranges[0].result
    assert result.input_width_context == fit.ranges[0].result.input_width_context
    assert result.parameters["m"].value == fit.ranges[0].result.parameters["m"].value
    assert restored._rows[0].values == panel._rows[0].values
    assert restored._rows[0].parameter_sources == panel._rows[0].parameter_sources
    assert restored._overlay_suppressed_for_transform("Lambda")
    assert list(restored._iter_active_fit_ranges("field", ["Lambda"])) == []


def test_literal_derived_alias_cannot_erase_known_gaussian_width(qapp):
    from asymmetry.core.fitting.composite_parameters import CompositeParameterDefinition
    from asymmetry.core.fitting.parameter_models import fit_parameter_model
    from asymmetry.core.fitting.sc import GaussianWidth
    from asymmetry.core.fitting.sc.models import brandt_field_width_sigma
    from asymmetry.core.fitting.sc.trend_width import WidthSource

    fields = np.linspace(100.0, 10000.0, 8)
    widths = brandt_field_width_sigma(fields, 220.0, 2.0) / GaussianWidth.GAUSSIAN_COMPONENT.value
    rows = _lambda_series(fields.tolist(), widths.tolist())
    source = WidthSource("Gaussian", 0, "sigma", (GaussianWidth.GAUSSIAN_COMPONENT,))
    for row in rows:
        row.parameter_sources["Lambda"] = source.to_dict()
    panel = _panel_with_rows(rows)
    panel._apply_composite_parameters_to_rows(
        rows, [CompositeParameterDefinition("copy", "Lambda")]
    )
    model = ParameterCompositeModel.from_expression("SC_Brandt_VortexLattice")
    parameters = ParameterSet(
        [
            Parameter("lambda_ab", 220),
            Parameter("Bc2", 2, fixed=True),
            Parameter("sigma_bg", 0, fixed=True),
        ]
    )
    y, errors = panel._series_y_arrays(rows, "copy")
    with pytest.raises(ValueError, match="Gaussian.*second-moment"):
        fit_parameter_model(
            fields,
            y,
            errors,
            model,
            parameters,
            width_context=panel._trend_width_context(rows, "copy"),
        )
    panel._apply_composite_parameters_to_rows(
        rows, [CompositeParameterDefinition("copy", "sqrt(2)*Lambda")]
    )
    values, errors = panel._series_y_arrays(rows, "copy")
    np.testing.assert_allclose(errors, [0.02 * GaussianWidth.GAUSSIAN_COMPONENT.value] * len(rows))
    result = fit_parameter_model(
        fields,
        values,
        errors,
        model,
        parameters,
        width_context=panel._trend_width_context(rows, "copy"),
    )
    assert result.success
    assert result.parameters["lambda_ab"].value == pytest.approx(220, rel=1e-5)
    assert result.input_width_context["sources"][0]["conversion_expression"] == "sqrt(2)*Lambda"
    panel._set_y_transform("copy", AxisTransform.custom("sqrt(2)*x"))
    with pytest.raises(ValueError, match="already has second-moment"):
        fit_parameter_model(
            fields,
            values,
            errors,
            model,
            parameters,
            width_context=panel._trend_width_context(rows, "copy"),
        )
    panel._apply_composite_parameters_to_rows(
        rows, [CompositeParameterDefinition("copy", "Lambda**2")]
    )
    assert "copy" not in rows[0].parameter_sources
    assert result.input_width_context["sources"][0]["conversion_expression"] == "sqrt(2)*Lambda"
