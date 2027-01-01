"""Fit Parameters editing, publishing and restore in the fitted coordinates."""

import os

import pytest

pytestmark = pytest.mark.gui

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QMessageBox

from asymmetry.core.fitting.axis_transforms import AxisTransform
from asymmetry.gui.panels.fit_parameters_panel import FitParametersPanel
from asymmetry.gui.panels.model_fit_dialog import ModelFitDialog, _store_last_model_expression
from tests._qt_helpers import wait_for
from tests.gui._trend_panel import card


def _drive_linear_fit(monkeypatch, qapp, button):
    def drive(dialog):
        dialog._run_fit(0)
        wait_for(lambda: not dialog._fit_in_progress, qapp)
        result = dialog.get_model_fit().ranges[0].result
        assert result.success, result.message
        dialog._buttons.button(button).click()
        return dialog.result()

    monkeypatch.setattr(ModelFitDialog, "exec", drive)


@pytest.fixture
def fitted_panel(qapp, monkeypatch):
    panel = FitParametersPanel()
    rows = [
        {
            "run_number": field,
            "field": field,
            "temperature": 4 - field,
            "values": {"Lambda": 2 * field},
            "errors": {"Lambda": 0.1},
        }
        for field in (1, 2, 3)
    ]
    panel.load_representation_series([("series", "Series", rows)])
    panel._x_combo.setCurrentText("𝐵 (G)")
    panel._set_x_transform(AxisTransform.preset("square"))
    _store_last_model_expression("Lambda", "field", "Linear", panel._trend_model_memory)
    _drive_linear_fit(monkeypatch, qapp, QDialogButtonBox.StandardButton.Ok)
    card(panel, "Lambda").fit_button.click()
    assert panel._active_overlay_params() == ["Lambda"]
    return panel


def test_cancel_after_solving_on_changed_axes_preserves_published_fit(
    fitted_panel, qapp, monkeypatch
):
    panel = fitted_panel
    published = panel.get_state()["model_fits"]
    panel._set_x_transform(AxisTransform.identity())
    _drive_linear_fit(monkeypatch, qapp, QDialogButtonBox.StandardButton.Cancel)
    card(panel, "Lambda").fit_button.click()
    assert panel.get_state()["model_fits"] == published
    panel._set_x_transform(AxisTransform.preset("square"))
    assert panel._active_overlay_params() == ["Lambda"]


def test_accepted_fit_records_the_selected_x_quantity(fitted_panel, qapp, monkeypatch):
    panel = fitted_panel
    assert panel._model_fits["Lambda"].x_key == "field"
    panel._x_combo.setCurrentText("𝑇 (K)")
    assert panel._active_overlay_params() == []
    assert "different x-axis quantity" in card(panel, "Lambda").fit_button.toolTip()

    def drive(dialog):
        assert not dialog._current_preview_ranges()[0].fitted
        assert dialog._range_card_view(0, show_run=True).status == "not_run"
        dialog._run_fit(0)
        wait_for(lambda: not dialog._fit_in_progress, qapp)
        assert dialog._current_preview_ranges()[0].fitted
        assert dialog._range_card_view(0, show_run=True).status == "success"
        dialog._buttons.button(QDialogButtonBox.StandardButton.Ok).click()
        return dialog.result()

    monkeypatch.setattr(ModelFitDialog, "exec", drive)
    card(panel, "Lambda").fit_button.click()
    fit = panel._model_fits["Lambda"]
    assert fit.x_key == "temperature"
    assert fit.ranges[0].result.parameters["m"].value < 0
    assert panel._active_overlay_params() == ["Lambda"]


def test_refit_resets_windows_to_the_reciprocal_temperature_domain(qapp, monkeypatch):
    panel = FitParametersPanel()
    temperatures = (264.0, 304.0, 344.0, 404.0)
    rows = [
        {
            "run_number": run,
            "temperature": temperature,
            "values": {"Lambda": 0.2 + 100 / temperature},
            "errors": {"Lambda": 0.01},
        }
        for run, temperature in enumerate(temperatures, start=1)
    ]
    panel.load_representation_series([("series", "Temperature series", rows)])
    panel._x_combo.setCurrentText("𝑇 (K)")
    _store_last_model_expression("Lambda", "temperature", "Linear", panel._trend_model_memory)

    def fit_raw(dialog):
        dialog._on_preview_exclude_region(0, 300.0, 320.0)
        dialog._run_fit(0)
        wait_for(lambda: not dialog._fit_in_progress, qapp)
        assert dialog.get_model_fit().ranges[0].result.success
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ModelFitDialog, "exec", fit_raw)
    card(panel, "Lambda").fit_button.click()
    published = panel.get_state()["model_fits"]
    old_windows = published["Lambda"]["ranges"][0]["windows"]
    assert old_windows == [[264.0, 300.0], [320.0, 404.0]]
    panel._set_y_transform("Lambda", AxisTransform.preset("log"))

    def inspect_y_only(dialog):
        fit_range = dialog.get_model_fit().ranges[0]
        assert [list(window) for window in fit_range.windows] == old_windows
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ModelFitDialog, "exec", inspect_y_only)
    card(panel, "Lambda").fit_button.click()
    assert panel.get_state()["model_fits"] == published
    panel._set_y_transform("Lambda", AxisTransform.identity())
    panel._set_x_transform(AxisTransform.preset("reciprocal"))
    _drive_linear_fit(monkeypatch, qapp, QDialogButtonBox.StandardButton.Ok)
    card(panel, "Lambda").fit_button.click()
    refit = panel._model_fits["Lambda"].ranges[0]
    assert refit.windows is None
    assert (refit.x_min, refit.x_max) == pytest.approx((1 / 404.0, 1 / 264.0))
    assert refit.result.n_points == len(temperatures)
    assert refit.result.parameters["m"].value == pytest.approx(100.0, rel=1e-4)
    panel._set_x_transform(AxisTransform.identity())
    card(panel, "Lambda").result_chip.click()
    readout = panel._fit_results_windows["Lambda"]
    assert any(
        label.text().startswith("x: 1/T (K⁻¹) · fit range")
        for label in readout.findChildren(QLabel)
    )


@pytest.mark.parametrize("known", [True, False], ids=["retained", "unknown"])
def test_fit_results_readout_uses_saved_coordinate(fitted_panel, known):
    panel = fitted_panel
    if not known:
        state = panel.get_state()
        del state["group_fit_results"]["series"]["model_fits"]["Lambda"]["axis_transforms"]
        panel.restore_state(state)
    panel._set_x_transform(AxisTransform.preset("reciprocal"))
    card(panel, "Lambda").result_chip.click()
    readout = panel._fit_results_windows["Lambda"]
    footer = next(
        label.text() for label in readout.findChildren(QLabel) if label.text().startswith("x: ")
    )
    assert footer.startswith(
        "x: B² (G²) · fit range" if known else "x: Unknown fitted coordinate · fit range"
    )


@pytest.mark.parametrize("remove", [False, True], ids=["accept", "remove"])
def test_edit_does_not_apply_to_series_published_while_dialog_is_open(
    fitted_panel, qapp, monkeypatch, remove
):
    panel = fitted_panel
    rows = [
        {
            "run_number": row.run_number,
            "field": row.field,
            "values": {"Lambda": row.values["Lambda"] + 5},
            "errors": row.errors,
        }
        for row in panel._rows
    ]
    entries = [("series", "Source", rows), ("other", "New series", rows)]
    panel.load_representation_series(entries, select_id="other")
    _drive_linear_fit(monkeypatch, qapp, QDialogButtonBox.StandardButton.Ok)
    card(panel, "Lambda").fit_button.click()
    other = panel.get_state()["model_fits"]
    panel.select_series(["series"])
    source = panel.get_state()["model_fits"]
    assert source != other
    notices = []
    publications = []
    monkeypatch.setattr(QMessageBox, "information", lambda _, __, text: notices.append(text))
    panel.model_fit_completed.connect(lambda *args: publications.append(args))

    def drive(dialog):
        if not remove:
            dialog._run_fit(0)
            wait_for(lambda: not dialog._fit_in_progress, qapp)

        def switch_and_close():
            panel.load_representation_series(entries, select_id="other")
            button = (
                dialog._remove_fit_btn
                if remove
                else dialog._buttons.button(QDialogButtonBox.StandardButton.Ok)
            )
            button.click()

        QTimer.singleShot(0, switch_and_close)
        return QDialog.exec(dialog)

    monkeypatch.setattr(ModelFitDialog, "exec", drive)
    card(panel, "Lambda").fit_button.click()
    assert panel.get_state()["model_fits"] == other
    assert not publications
    panel.select_series(["series"])
    assert panel.get_state()["model_fits"] == source
    assert len(notices) == 1


def test_legacy_standalone_fit_can_be_inspected_without_drawing_ambiguous_curve(fitted_panel):
    state = fitted_panel.get_state()
    state["group_fit_results"] = {}
    state["active_group_id"] = None
    state["selected_group_ids"] = []
    del state["model_fits"]["Lambda"]["axis_transforms"]
    restored = FitParametersPanel()
    restored.restore_state(state)
    assert restored._active_overlay_params() == []
    restored._set_x_transform(AxisTransform.identity())
    assert restored._active_overlay_params() == []
    assert restored._model_fits["Lambda"].ranges[0].result.success
    assert card(restored, "Lambda").result_chip.text()


def test_background_refit_cannot_restore_a_removed_fit(fitted_panel, monkeypatch):
    panel = fitted_panel
    pending = []

    def store_refit(work, *, on_finished, on_error):
        pending.append((work, on_finished))

    def remove_fit(dialog):
        dialog._remove_fit_btn.click()
        return dialog.result()

    monkeypatch.setattr(panel._tasks, "start", store_refit)
    panel.refit_active_model_fits()
    ((work, on_finished),) = pending
    updated = work(None)
    monkeypatch.setattr(ModelFitDialog, "exec", remove_fit)
    card(panel, "Lambda").fit_button.click()
    assert "Lambda" not in panel._model_fits
    on_finished(updated)
    assert "Lambda" not in panel._model_fits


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
    assert list(panel.exports.gle_snapshot()._iter_active_fit_ranges("field")) == []

    def accept_existing_fit(dialog):
        assert dialog.get_model_fit().ranges[0].result is None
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
    assert [
        name for name, _, _ in restored.exports.gle_snapshot()._iter_active_fit_ranges("field")
    ] == ["Lambda"]

    # A saved result without coordinates remains available for inspection.
    del state["group_fit_results"]["A"]["model_fits"]["Lambda"]["axis_transforms"]
    restored.restore_state(state)
    assert restored._active_overlay_params() == []
    restored._set_x_transform(transform)
    assert restored._active_overlay_params() == []
    assert restored._model_fits["Lambda"].ranges[0].result.success

    def remove_fit(dialog):
        dialog._remove_fit_btn.click()
        return dialog.result()

    monkeypatch.setattr(ModelFitDialog, "exec", remove_fit)
    card(panel, "Lambda").fit_button.click()
    assert "Lambda" not in panel._model_fits
    panel._set_x_transform(transform)
    assert panel._active_overlay_params() == []
