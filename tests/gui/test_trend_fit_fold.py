"""A trend fit against Angle keeps, and is only drawn under, the fold it was made with."""

from __future__ import annotations

import json

import pytest

from asymmetry.core import computation

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QDialog

from asymmetry.core.utils.angles import AngleFold
from asymmetry.gui.panels import fit_parameters_panel as panel_module
from asymmetry.gui.panels.fit_parameters_panel import FitParametersPanel
from asymmetry.gui.panels.model_fit_dialog import ModelFitDialog
from tests._qt_helpers import wait_for

pytestmark = pytest.mark.gui


def _panel() -> FitParametersPanel:
    """An Angle trend measured over more than one turn."""
    panel = FitParametersPanel()
    panel.set_angle_x_field(("Angle (°)", "angle"))
    rows = [
        {
            "run_number": run,
            "run_label": str(run),
            "field": 100.0,
            "temperature": 10.0,
            "values": {"Lambda": 0.1 + 0.01 * run},
            "errors": {"Lambda": 0.01},
            "custom_values": {"angle": str(80 * run)},
            "computation_revision": computation.COMPUTATION_REVISION,
        }
        for run in range(1, 7)
    ]
    panel.load_representation_series([("scan", "Scan", rows)], select_id="scan")
    panel._x_combo.setCurrentIndex(panel._x_combo.findData("angle"))
    return panel


def _set_fold(panel: FitParametersPanel, period: float | None) -> None:
    panel._angle_fold_combo.setCurrentIndex(panel._angle_fold_combo.findData(period))


def _solve(dialog: ModelFitDialog) -> QDialog.DialogCode:
    earlier = dialog.get_model_fit().ranges[0].result
    dialog._run_fit(0)
    wait_for(
        lambda: (
            (result := dialog.get_model_fit().ranges[0].result) is not None
            and result is not earlier
        ),
        QApplication.instance(),
        timeout_s=10.0,
    )
    return QDialog.DialogCode.Accepted


@pytest.fixture
def fitted(qapp: QApplication, monkeypatch) -> FitParametersPanel:
    """A trend fitted through the real dialog while folded at 360°."""
    panel = _panel()
    _set_fold(panel, 360.0)
    monkeypatch.setattr(ModelFitDialog, "exec", _solve)
    panel._open_model_fit_dialog("Lambda")
    assert _curves(panel) == 1
    return panel


def _curves(panel: FitParametersPanel) -> int:
    return len(panel._sampled_fit_curves("Lambda", "angle"))


def _button(panel: FitParametersPanel) -> tuple[str, str]:
    (card,) = (card for card in panel._card_stack.cards() if card.name == "Lambda")
    return card.fit_button.text(), card.fit_button.toolTip()


def test_the_curve_is_shown_only_under_its_own_fold(fitted) -> None:
    for other in (180.0, None):
        _set_fold(fitted, other)
        assert _curves(fitted) == 0
        text, tip = _button(fitted)
        assert (text, "different Angle fold" in tip) == ("Fit ⚠", True)
    _set_fold(fitted, 360.0)
    assert _curves(fitted) == 1
    assert _button(fitted)[0] == "Fit ✓"


def test_an_unfolded_fit_is_hidden_under_a_fold(qapp, monkeypatch) -> None:
    panel = _panel()
    monkeypatch.setattr(ModelFitDialog, "exec", _solve)
    panel._open_model_fit_dialog("Lambda")
    assert _curves(panel) == 1
    comments = panel.exports.gle_snapshot().trend_fit_tsv_comments(
        "angle", ["Lambda"], "Angle (°)", ""
    )
    assert "#   X angle fold: none\n" in list(comments)
    _set_fold(panel, 360.0)
    assert _curves(panel) == 0


def test_reopening_the_fit_under_another_fold_starts_from_its_points(fitted, monkeypatch) -> None:
    _set_fold(fitted, 180.0)
    seen = []

    def _inspect(dialog):
        fit_range = dialog.get_model_fit().ranges[0]
        seen.append((fit_range.result, fit_range.x_max))
        return _solve(dialog)

    monkeypatch.setattr(ModelFitDialog, "exec", _inspect)
    fitted._open_model_fit_dialog("Lambda")
    assert seen == [(None, 160.0)]
    assert _curves(fitted) == 1
    _set_fold(fitted, 360.0)
    assert _curves(fitted) == 0


def _finish_refit(panel: FitParametersPanel) -> None:
    wait_for(lambda: not panel._refit_in_progress, QApplication.instance(), timeout_s=10.0)


def _fail(**_kwargs):
    raise ValueError("no solution")


def _refitted_values(panel: FitParametersPanel) -> list[float]:
    panel.refit_active_model_fits()
    _finish_refit(panel)
    return [p.value for p in panel._model_fits["Lambda"].ranges[0].parameters]


def test_an_automatic_refit_waits_for_the_recorded_fold(fitted) -> None:
    before = _refitted_values(fitted)
    _set_fold(fitted, 180.0)
    assert _refitted_values(fitted) == before


def test_an_automatic_refit_never_takes_run_numbers_for_angles(qapp, monkeypatch) -> None:
    panel = _panel()
    monkeypatch.setattr(ModelFitDialog, "exec", _solve)
    panel._open_model_fit_dialog("Lambda")
    before = _refitted_values(panel)
    panel.set_angle_x_field(None)
    assert _refitted_values(panel) == before


@pytest.mark.parametrize(
    ("recorded", "fold_text", "curves_at_180"), [(True, "360°", 0), (False, "unknown", 1)]
)
def test_saved_fits_and_exports_state_the_fold(
    fitted, tmp_path, monkeypatch, recorded, fold_text, curves_at_180
) -> None:
    state = json.loads(json.dumps(fitted.get_state()))
    for fits in [
        state["model_fits"],
        *(g["model_fits"] for g in state["group_fit_results"].values()),
    ]:
        assert fits["Lambda"]["x_fold_deg"] == 360.0
        if not recorded:
            del fits["Lambda"]["x_fold_deg"]
    restored = _panel()
    restored.restore_state(state)
    assert (_curves(restored), _button(restored)[0]) == (1, "Fit ✓")

    comments = "".join(
        restored.exports.gle_snapshot().trend_fit_tsv_comments(
            "angle", ["Lambda"], "Angle (°) (folded 360°)", ""
        )
    )
    assert f"#   X angle fold: {fold_text}\n" in comments
    files = restored.exports.gle_snapshot()._write_fit_files(
        tmp_path / "t.gle", "angle", ["Lambda"]
    )
    (path,) = files.values()
    assert f"! x_angle_fold: {fold_text}" in path.read_text(encoding="utf-8").splitlines()

    _set_fold(restored, 180.0)
    assert _curves(restored) == curves_at_180
    other = restored.exports.gle_snapshot()
    assert len(other._write_fit_files(tmp_path / "o.gle", "angle", ["Lambda"])) == curves_at_180


def _without_recorded_fold(panel: FitParametersPanel) -> None:
    """Make the stored fit one from a project that did not record its fold."""
    panel._model_fits["Lambda"].x_fold = None


def test_accepting_an_unchanged_fit_does_not_invent_its_fold(fitted, monkeypatch) -> None:
    _without_recorded_fold(fitted)
    _set_fold(fitted, 180.0)
    monkeypatch.setattr(ModelFitDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)
    fitted._open_model_fit_dialog("Lambda")
    assert fitted._model_fits["Lambda"].x_fold is None

    monkeypatch.setattr(ModelFitDialog, "exec", _solve)
    fitted._open_model_fit_dialog("Lambda")
    assert fitted._model_fits["Lambda"].x_fold == AngleFold(180.0)


@pytest.mark.parametrize("fails", [False, True])
def test_an_automatic_refit_records_the_fold_it_used(fitted, monkeypatch, fails) -> None:
    _without_recorded_fold(fitted)
    _set_fold(fitted, 180.0)
    if fails:
        monkeypatch.setattr(panel_module, "fit_parameter_model", _fail)
    fitted.refit_active_model_fits()
    _set_fold(fitted, 360.0)
    _finish_refit(fitted)
    assert fitted._model_fits["Lambda"].x_fold == (None if fails else AngleFold(180.0))
