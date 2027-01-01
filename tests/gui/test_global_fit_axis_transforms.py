"""A joint fit made on transformed trend axes keeps, and names, its fitted coordinates."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

pytest.importorskip("PySide6")
from PySide6.QtWidgets import (  # type: ignore  # noqa: E402
    QApplication,
    QDialog,
    QLabel,
    QMessageBox,
)

from asymmetry.core import computation  # noqa: E402
from asymmetry.core.fitting.axis_transforms import (  # noqa: E402
    CUSTOM,
    IDENTITY,
    LOG,
    RECIPROCAL,
    AxisTransform,
)
from asymmetry.core.fitting.cross_group import run_cross_group_fit_from_config  # noqa: E402
from asymmetry.core.fitting.parameter_models import ParameterCompositeModel  # noqa: E402
from asymmetry.core.utils.angles import AngleFold  # noqa: E402
from asymmetry.gui.mainwindow import MainWindow  # noqa: E402
from asymmetry.gui.panels.cross_group_fit_dialog import CrossGroupFitDialog  # noqa: E402
from tests._qt_helpers import wait_for  # noqa: E402

_CONFIG = {
    "model": ParameterCompositeModel(["Linear"]).to_dict(),
    "parameter_rows": [
        {"name": "m", "initial": 1.0, "min": -1e6, "max": 1e6, "type": "Global"},
        {"name": "b", "initial": 0.0, "min": -1e6, "max": 1e6, "type": "Local"},
    ],
    "error_mode": "column",
}


def _rows(first_run: int, field: float) -> list[dict]:
    return [
        {
            "run_number": first_run + n,
            "field": field,
            "temperature": 10.0 * n,
            "values": {"Lambda": 0.1 * n + first_run * 0.01},
            "errors": {"Lambda": 0.01},
            "custom_values": {"angle": str(90 * n), "custom:tilt": str(90 * n)},
            "computation_revision": computation.COMPUTATION_REVISION,
        }
        for n in range(1, 6)
    ]


@pytest.fixture
def mainwindow(qapp: QApplication) -> MainWindow:
    return MainWindow()


def _load_trend(window: MainWindow) -> None:
    """Load the two fitted series, which recording a fit's outputs replaces in the panel."""
    window._fit_parameters_panel.set_angle_x_field(("Angle (°)", "angle"))
    window._fit_parameters_panel.load_representation_series(
        [("a", "100 G", _rows(0, 100.0)), ("b", "200 G", _rows(10, 200.0))]
    )


def _idle(window: MainWindow) -> None:
    fit_window = window._global_parameter_fit_window
    wait_for(
        lambda: not fit_window._fit_curve_compute_active, QApplication.instance(), timeout_s=10.0
    )


def _fit(window: MainWindow, monkeypatch, *, x_key: str = "temperature", x: str, y: str = IDENTITY):
    """Accept the real cross-group dialog with a completed fit; return the study and dialog."""
    dialogs = []

    def _accept(dialog):
        x = np.concatenate([group.x for group in dialog._groups])
        bounds = {"fit_x_min": float(np.nanmin(x)), "fit_x_max": float(np.nanmax(x))}
        run = run_cross_group_fit_from_config(dialog._groups, _CONFIG | bounds)
        dialog._result, dialog._last_config = run.result, dict(run.config)
        dialogs.append(dialog)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(CrossGroupFitDialog, "exec", _accept)
    _load_trend(window)
    panel = window._fit_parameters_panel
    panel._set_x_transform(AxisTransform(x, "1000/x" if x == CUSTOM else ""))
    panel._y_transforms["Lambda"] = AxisTransform(y)
    groups = [panel._group_fit_results[gid] for gid in ("a", "b")]
    assert panel._run_cross_group_model_fit("Lambda", groups, x_key_override=x_key) is not None
    _idle(window)
    return list(window._global_fit_studies.values())[-1], dialogs[-1]


def _curve_header(window: MainWindow, folder) -> list[str]:
    files = window._global_parameter_fit_window.exports.gle_snapshot()._write_fit_subplot_files(
        folder / "fit.gle"
    )
    lines = files["a"]["fit_path"].read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.startswith("!")]


@pytest.mark.parametrize(
    ("x_key", "x", "label", "unit"),
    [
        ("temperature", IDENTITY, "T (K)", " K"),
        ("temperature", RECIPROCAL, "1/T (K⁻¹)", " K⁻¹"),
        ("temperature", LOG, "ln[T (K)]", ""),
        ("temperature", CUSTOM, "1000/[T (K)]", ""),
        ("angle", IDENTITY, "Angle (°)", " °"),
        ("angle", RECIPROCAL, "1/Angle (°⁻¹)", " °⁻¹"),
    ],
)
def test_x_axis_is_named_in_the_coordinate_that_was_fitted(
    mainwindow, monkeypatch, tmp_path, x_key, x, label, unit
) -> None:
    study, _dialog = _fit(mainwindow, monkeypatch, x_key=x_key, x=x)
    window = mainwindow._global_parameter_fit_window

    assert study.name == f"Lambda vs {label}"
    assert window._left_figure.axes[-1].get_xlabel() == label
    assert window.exports.figure().fit_x_label == label
    header = _curve_header(mainwindow, tmp_path)
    assert f"! x-axis: {label}" in header
    (fitted_range,) = [line for line in header if "Fitted range:" in line]
    low, high = f"{study.fit_x_min:g}", f"{study.fit_x_max:g}"
    assert fitted_range.endswith(f"{low} to {high}{unit}")
    assert not any("not recorded" in line for line in header)


@pytest.mark.parametrize(
    ("x", "label", "unit"),
    [
        (IDENTITY, "Angle (°) (folded 360°)", " °"),
        (RECIPROCAL, "1/Angle (°⁻¹) (folded 360°)", " °⁻¹"),
        (LOG, "ln[Angle (°)] (folded 360°)", ""),
    ],
)
def test_folded_angle_keeps_its_unit_and_its_note(
    mainwindow, monkeypatch, tmp_path, x, label, unit
) -> None:
    combo = mainwindow._fit_parameters_panel._angle_fold_combo
    combo.setCurrentIndex(combo.findData(360.0))
    study, _dialog = _fit(mainwindow, monkeypatch, x_key="angle", x=x)
    header = _curve_header(mainwindow, tmp_path)
    assert f"! x-axis: {label}" in header
    (fitted_range,) = [line for line in header if "Fitted range:" in line]
    assert fitted_range.endswith(f"{study.fit_x_max:g}{unit}")


def test_y_axis_is_named_in_the_coordinate_that_was_fitted(mainwindow, monkeypatch) -> None:
    _fit(mainwindow, monkeypatch, x=RECIPROCAL, y=RECIPROCAL)
    window = mainwindow._global_parameter_fit_window
    assert window._left_figure.axes[0].get_ylabel() == "1/λ (µs)"
    assert window.exports.figure().fit_y_label == "1/λ (µs)"
    gle = window.exports.gle_snapshot()
    assert gle._parameter_label_gle("Lambda", model_param=False) == "1/λ (µs)"


def test_fit_dialog_names_the_fitted_coordinates(mainwindow, monkeypatch) -> None:
    _study, dialog = _fit(mainwindow, monkeypatch, x=RECIPROCAL, y=RECIPROCAL)
    (banner,) = [
        label.text()
        for label in dialog.findChildren(QLabel)
        if "Cross-group mode |" in label.text()
    ]
    assert "<b>1/λ (µs)</b>" in banner
    assert "<b>1/T (K⁻¹)</b>" in banner
    assert (dialog._x_unit, dialog._y_unit) == ("K⁻¹", "µs")


def test_group_variable_stays_a_field_when_x_is_transformed(mainwindow, monkeypatch) -> None:
    study, _dialog = _fit(mainwindow, monkeypatch, x=RECIPROCAL)
    assert study.group_variable_label == "B (G)"
    assert [group.group_variable_value for group in study.groups] == [100.0, 200.0]


def test_refit_keeps_the_fitted_coordinates_after_the_lens_changes(mainwindow, monkeypatch) -> None:
    study, _dialog = _fit(mainwindow, monkeypatch, x=RECIPROCAL)
    fitted = study.groups[0].x.copy()
    _load_trend(mainwindow)
    mainwindow._fit_parameters_panel._set_x_transform(AxisTransform())

    assert mainwindow._study_staleness(study) == (False, "")
    before = study.updated
    mainwindow._on_global_fit_refit_requested(study.study_id)
    wait_for(lambda: study.updated != before, QApplication.instance(), timeout_s=10.0)
    _idle(mainwindow)
    np.testing.assert_array_equal(study.groups[0].x, fitted)
    assert mainwindow._global_parameter_fit_window._x_label() == "1/T (K⁻¹)"


def test_new_fit_on_another_axis_renames_only_a_default_name(mainwindow, monkeypatch) -> None:
    study, _dialog = _fit(mainwindow, monkeypatch, x=IDENTITY)
    assert _fit(mainwindow, monkeypatch, x=RECIPROCAL)[0] is study
    assert study.name == "Lambda vs 1/T (K⁻¹)"
    study.name = "My fit"
    _fit(mainwindow, monkeypatch, x=IDENTITY)
    assert study.name == "My fit"


@pytest.mark.parametrize("recorded", [True, False])
def test_reopened_project_names_the_axes_or_says_they_are_unknown(
    mainwindow, monkeypatch, tmp_path, recorded
) -> None:
    _fit(mainwindow, monkeypatch, x=RECIPROCAL, y=RECIPROCAL)
    state = json.loads(json.dumps(mainwindow.collect_project_state()))
    if not recorded:
        del state["global_fit_studies"][0]["axis_transforms"]

    reopened = MainWindow()
    reopened.restore_project_state(state, "")
    (study,) = reopened._global_fit_studies.values()
    reopened._display_global_fit_study(study.study_id)
    _idle(reopened)
    window = reopened._global_parameter_fit_window
    header = _curve_header(reopened, tmp_path)
    assert window._x_label() == ("1/T (K⁻¹)" if recorded else "T (K)")
    assert ("axis transforms not recorded" in window._quality_label.text()) is not recorded
    assert ("! axis transforms: not recorded" in header) is not recorded
    assert reopened.collect_project_state()["global_fit_studies"][0]["axis_transforms"] == (
        [{"kind": RECIPROCAL}, {"kind": RECIPROCAL}] if recorded else None
    )


def test_duplicate_keeps_the_fitted_coordinates(mainwindow, monkeypatch) -> None:
    study, _dialog = _fit(mainwindow, monkeypatch, x=RECIPROCAL)
    mainwindow._on_global_fit_study_duplicate_requested(study.study_id)
    copy = list(mainwindow._global_fit_studies.values())[-1]
    assert copy is not study
    assert copy.axis_transforms == study.axis_transforms
    assert mainwindow._global_parameter_fit_window._x_label() == "1/T (K⁻¹)"


@pytest.mark.parametrize(("x", "unit"), [(IDENTITY, "run"), (RECIPROCAL, "run⁻¹")])
def test_fit_dialog_counts_a_run_axis_in_runs(mainwindow, monkeypatch, x, unit) -> None:
    _study, dialog = _fit(mainwindow, monkeypatch, x_key="run", x=x)
    assert dialog._x_unit == unit


def test_unrecorded_transforms_follow_the_trend_when_checking_a_study(
    mainwindow, monkeypatch
) -> None:
    study, _dialog = _fit(mainwindow, monkeypatch, x=RECIPROCAL)
    study.axis_transforms = None
    _load_trend(mainwindow)
    panel = mainwindow._fit_parameters_panel
    assert mainwindow._study_staleness(study) == (False, "")
    panel._set_x_transform(AxisTransform())
    assert mainwindow._study_staleness(study)[0]
    panel._set_x_transform(AxisTransform(RECIPROCAL))
    assert mainwindow._study_staleness(study) == (False, "")


def test_editing_stored_data_claims_no_units_for_unrecorded_transforms(
    mainwindow, monkeypatch
) -> None:
    study, _dialog = _fit(mainwindow, monkeypatch, x=RECIPROCAL, y=RECIPROCAL)
    dialog = CrossGroupFitDialog(
        parameter_name="Lambda",
        x_key=study.x_key,
        groups=study.groups,
        x_label=study.x_label,
        axis_transforms=None,
    )
    assert (dialog._x_unit, dialog._y_unit) == (None, None)
    assert any("not recorded" in label.text() for label in dialog.findChildren(QLabel))


def _set_fold(window: MainWindow, period: float | None) -> None:
    combo = window._fit_parameters_panel._angle_fold_combo
    combo.setCurrentIndex(combo.findData(period))


def _folded_study(window: MainWindow, monkeypatch, x: str = IDENTITY):
    """Fit against Angle folded at 360°, then leave the trend folded at 180°."""
    _set_fold(window, 360.0)
    study, _dialog = _fit(window, monkeypatch, x_key="angle", x=x)
    _load_trend(window)
    _set_fold(window, 180.0)
    return study


def test_refit_keeps_the_fold_after_the_trend_fold_changes(mainwindow, monkeypatch) -> None:
    study = _folded_study(mainwindow, monkeypatch)
    fitted = study.groups[0].x.copy()
    assert fitted.max() > 180.0

    assert mainwindow._study_staleness(study) == (False, "")
    before = study.updated
    mainwindow._on_global_fit_refit_requested(study.study_id)
    wait_for(lambda: study.updated != before, QApplication.instance(), timeout_s=10.0)
    _idle(mainwindow)
    np.testing.assert_array_equal(study.groups[0].x, fitted)
    assert mainwindow._global_parameter_fit_window._x_label() == "Angle (°) (folded 360°)"
    assert study.name == "Lambda vs Angle (°) (folded 360°)"


@pytest.mark.parametrize("sources_loaded", [True, False])
def test_editing_keeps_the_fold_and_names_it(mainwindow, monkeypatch, sources_loaded) -> None:
    study = _folded_study(mainwindow, monkeypatch)
    fitted = study.groups[0].x.copy()
    if not sources_loaded:
        monkeypatch.setattr(QMessageBox, "warning", lambda *_args: None)
        mainwindow._fit_parameters_panel.load_representation_series([("c", "300 G", _rows(20, 1))])

    shown = []
    accept = CrossGroupFitDialog.exec

    def _exec(dialog):
        shown.append(dialog._x_display)
        return accept(dialog)

    monkeypatch.setattr(CrossGroupFitDialog, "exec", _exec)
    mainwindow._on_global_fit_edit_requested(study.study_id)
    _idle(mainwindow)
    assert shown == ["Angle (°) (folded 360°)"]
    np.testing.assert_array_equal(study.groups[0].x, fitted)
    assert mainwindow._global_parameter_fit_window._x_label() == "Angle (°) (folded 360°)"


@pytest.mark.parametrize("earlier_release", [True, False])
def test_reopened_project_keeps_the_fold(mainwindow, monkeypatch, earlier_release) -> None:
    fitted = _folded_study(mainwindow, monkeypatch).groups[0].x.copy()
    state = json.loads(json.dumps(mainwindow.collect_project_state()))
    saved = state["global_fit_studies"][0]
    assert (saved["x_label"], saved["x_fold_deg"]) == ("Angle (°)", 360.0)
    if earlier_release:
        del saved["x_fold_deg"]
        saved["x_label"] = "Angle (°) (folded 360°)"
        state["schema_version"] = 52

    reopened = MainWindow()
    reopened.restore_project_state(state, "")
    (study,) = reopened._global_fit_studies.values()
    _load_trend(reopened)
    _set_fold(reopened, None)
    groups, _transforms = reopened._reassemble_study_groups(study)
    np.testing.assert_array_equal(groups[0].x, fitted)
    reopened._display_global_fit_study(study.study_id)
    _idle(reopened)
    assert reopened._global_parameter_fit_window._x_label() == "Angle (°) (folded 360°)"


def test_an_unfolded_fit_stays_unfolded(mainwindow, monkeypatch) -> None:
    study, _dialog = _fit(mainwindow, monkeypatch, x_key="angle", x=IDENTITY)
    fitted = study.groups[0].x.copy()
    _load_trend(mainwindow)
    _set_fold(mainwindow, 180.0)
    groups, _transforms = mainwindow._reassemble_study_groups(study)
    np.testing.assert_array_equal(groups[0].x, fitted)
    assert study.x_fold_deg is None


def test_a_removed_angle_column_leaves_only_the_stored_data(mainwindow, monkeypatch) -> None:
    study = _folded_study(mainwindow, monkeypatch)
    fitted, updated = study.groups[0].x.copy(), study.updated
    mainwindow._fit_parameters_panel.set_angle_x_field(None)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[1]))

    mainwindow._on_global_fit_refit_requested(study.study_id)
    _idle(mainwindow)
    assert (warnings, study.updated) == (["Refit not possible"], updated)

    mainwindow._on_global_fit_edit_requested(study.study_id)
    _idle(mainwindow)
    assert warnings[1:] == ["Editing from stored data"]
    np.testing.assert_array_equal(study.groups[0].x, fitted)
    assert mainwindow._global_parameter_fit_window._x_label() == "Angle (°) (folded 360°)"


def test_a_custom_column_name_is_not_read_as_a_fold(mainwindow, monkeypatch) -> None:
    panel = mainwindow._fit_parameters_panel
    panel.set_custom_x_fields([("Tilt (folded 180°)", "custom:tilt")])
    study, _dialog = _fit(mainwindow, monkeypatch, x_key="custom:tilt", x=IDENTITY)
    assert (study.axis_label, study.x_fold_deg) == ("Tilt (folded 180°)", None)


@pytest.mark.parametrize("x_key", ["angle", "custom:tilt"])
def test_staleness_follows_the_x_column(mainwindow, monkeypatch, x_key) -> None:
    panel = mainwindow._fit_parameters_panel
    panel.set_custom_x_fields([("Tilt (°)", "custom:tilt")])
    study, _dialog = _fit(mainwindow, monkeypatch, x_key=x_key, x=IDENTITY)
    _load_trend(mainwindow)

    def _offer(angle, custom):
        panel.set_angle_x_field(angle)
        panel.set_custom_x_fields(custom)
        return mainwindow._study_staleness(study)[0]

    columns = (("Angle (°)", "angle"), [("Tilt (°)", "custom:tilt")])
    assert [_offer(*columns), _offer(None, []), _offer(*columns)] == [False, True, False]


def test_each_series_of_a_joint_fit_keeps_the_fold(mainwindow, monkeypatch) -> None:
    panel, recorded = mainwindow._fit_parameters_panel, []
    _set_fold(mainwindow, 360.0)
    apply = panel._apply_cross_group_fit_to_groups

    def _apply(**kwargs):
        apply(**kwargs)
        groups = [panel._group_fit_results[gid] for gid in ("a", "b")]
        recorded.extend(group.model_fits["Lambda"].x_fold for group in groups)

    monkeypatch.setattr(panel, "_apply_cross_group_fit_to_groups", _apply)
    _fit(mainwindow, monkeypatch, x_key="angle", x=IDENTITY)
    assert recorded == [AngleFold(360.0)] * 2
