"""Layout, viewport visibility, and planning-helper tests for ModelFitDialog."""

from __future__ import annotations

import numpy as np
import pytest

from asymmetry.core.fitting.experiment_design import NextPointSuggestion, SuggestionCalibration
from asymmetry.core.fitting.parameter_models import (
    ModelFitRange,
    ParameterCompositeModel,
    ParameterGroupData,
    ParameterModelFit,
    fit_parameter_model,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.fitting.seeding import seed_trend_parameters

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QCheckBox, QWidget

from asymmetry.gui.panels.cross_group_fit_dialog import CrossGroupFitDialog
from asymmetry.gui.panels.model_fit_dialog import ModelFitDialog
from asymmetry.gui.panels.model_fit_planning import (
    format_compare_candidates,
    format_discrimination_result,
    format_suggest_conversion_line,
    format_suggest_result,
    parse_cost_model,
    weighted_display_curve,
)
from tests._qt_helpers import wait_for

pytestmark = [pytest.mark.gui, pytest.mark.styled]


def _order_parameter_series() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic magnetic order-parameter curve vs temperature (Tc = 100 K, alpha = 1)."""
    temperature = np.array([10.0, 25.0, 40.0, 55.0, 68.0, 78.0, 86.0, 92.0, 97.0])
    frequency = 20.0 * np.clip(1.0 - temperature / 100.0, 0.0, None) ** 0.35
    rng = np.random.default_rng(964)
    frequency = frequency + rng.normal(0.0, 0.12, temperature.shape)
    errors = np.full_like(temperature, 0.2)
    return temperature, frequency, errors


def _make_fitted_order_parameter_fit(
    x: np.ndarray, y: np.ndarray, yerr: np.ndarray
) -> ParameterModelFit:
    model = ParameterCompositeModel(["OrderParameter"])
    seeds = seed_trend_parameters(model, x, y)
    params = ParameterSet([Parameter(n, s.value, fixed=s.fixed) for n, s in seeds.items()])
    result = fit_parameter_model(x, y, yerr, model, params)
    assert result.success
    return ParameterModelFit(
        parameter_name="frequency",
        x_key="temperature",
        ranges=[
            ModelFitRange(
                x_min=float(x.min()),
                x_max=float(x.max()),
                model=model,
                parameters=result.parameters,
                result=result,
            )
        ],
    )


def _viewport_y_span(widget: QWidget, viewport: QWidget) -> tuple[int, int]:
    top = widget.mapTo(viewport, widget.rect().topLeft()).y()
    bottom = widget.mapTo(viewport, widget.rect().bottomRight()).y()
    return top, bottom


def _row_by_param_name(dlg: ModelFitDialog) -> dict[str, int]:
    return {
        dlg._param_table.item(row, 0).data(Qt.ItemDataRole.UserRole): row
        for row in range(dlg._param_table.rowCount())
    }


def _fixed_checkbox(dlg: ModelFitDialog, row: int) -> QCheckBox:
    container = dlg._param_table.cellWidget(row, 4)
    checkbox = container.layout().itemAt(0).widget()
    assert isinstance(checkbox, QCheckBox)
    return checkbox


@pytest.mark.parametrize("size", [(1280, 720), (1178, 648), (1280, 800), (1000, 800)])
@pytest.mark.parametrize("reopened", [False, True])
def test_order_parameter_coefficients_and_run_fit_visible_without_scrolling(
    qapp: QApplication,
    size: tuple[int, int],
    reopened: bool,
) -> None:
    """Fresh and reopened OrderParameter fits show Run Fit and all coefficient rows
    (including alpha and its Fixed checkbox) on open at laptop viewports, with
    Suggest next point placed below the fit result."""
    x, y, yerr = _order_parameter_series()
    existing = _make_fitted_order_parameter_fit(x, y, yerr) if reopened else None
    dlg = ModelFitDialog("frequency", "temperature", x, y, yerr, existing_fit=existing)
    try:
        dlg.resize(*size)
        dlg.show()
        qapp.processEvents()

        viewport = dlg._left_scroll.viewport()
        vp_h = viewport.height()
        assert dlg._left_scroll.verticalScrollBar().value() == 0

        run_top, run_bot = _viewport_y_span(dlg._range_cards[0]._run_button, viewport)
        region_top, region_bot = _viewport_y_span(dlg._region_rows_block, viewport)
        formula_top, formula_bot = _viewport_y_span(dlg._formula_box, viewport)
        guess_top, guess_bot = _viewport_y_span(dlg._guess_seeds_btn, viewport)
        table_top, table_bot = _viewport_y_span(dlg._param_table, viewport)
        result_top, result_bot = _viewport_y_span(dlg._result_box, viewport)
        suggest_top, _suggest_bot = _viewport_y_span(dlg._suggest_section, viewport)

        # Strict vertical ordering: range card / Run Fit -> fit region ->
        # formula & Guess seeds -> editable coefficient table -> fit result ->
        # optional planning controls.
        assert run_bot < region_top
        assert region_bot < formula_top
        assert formula_bot < guess_top
        assert guess_bot < table_top
        assert table_bot < result_top
        assert result_bot < suggest_top

        # Both Run Fit and the entire coefficient table fit in the viewport on open.
        assert 0 <= run_top and run_bot <= vp_h
        assert 0 <= table_top and table_bot <= vp_h

        # Specifically check the alpha row and its Fixed checkbox are visible on open.
        rows = _row_by_param_name(dlg)
        assert {"y0", "Tc", "beta", "alpha"} <= set(rows)
        alpha_fixed = _fixed_checkbox(dlg, rows["alpha"])
        alpha_top, alpha_bot = _viewport_y_span(alpha_fixed, viewport)
        assert 0 <= alpha_top and alpha_bot <= vp_h
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_order_parameter_fix_alpha_then_suggest_and_compare(qapp: QApplication) -> None:
    """User can fix alpha = 1 in an OrderParameter fit before reaching planning
    controls, run the fit, and still use Suggest next point and Compare against."""
    x, y, yerr = _order_parameter_series()
    dlg = ModelFitDialog("frequency", "temperature", x, y, yerr)
    try:
        dlg.resize(1280, 720)
        dlg.show()
        qapp.processEvents()

        viewport = dlg._left_scroll.viewport()
        rows = _row_by_param_name(dlg)
        alpha_row = rows["alpha"]
        alpha_fixed = _fixed_checkbox(dlg, alpha_row)

        # Alpha row sits strictly above the planning section and inside the viewport.
        alpha_top, alpha_bot = _viewport_y_span(alpha_fixed, viewport)
        suggest_top, _ = _viewport_y_span(dlg._suggest_section, viewport)
        assert 0 <= alpha_top and alpha_bot <= viewport.height()
        assert alpha_bot < suggest_top

        # Fix alpha at 1.0 and run the fit via Run Fit.
        dlg._param_table.item(alpha_row, 1).setText("1")
        alpha_fixed.setChecked(True)
        qapp.processEvents()

        dlg._range_cards[0]._run_button.click()
        wait_for(
            lambda: not dlg._fit_in_progress and dlg._fit.ranges[0].result is not None,
            qapp,
            timeout_s=15.0,
        )

        result = dlg._fit.ranges[0].result
        assert result is not None and result.success
        assert result.parameters["alpha"].fixed is True
        assert result.parameters["alpha"].value == pytest.approx(1.0)
        assert "Fit successful" in dlg._chi2_label.text()

        # Optional planning controls below the fit result remain reachable and functional.
        assert dlg._suggest_btn.isEnabled()
        assert dlg._compare_fit_btn.isEnabled()

        dlg._suggest_btn.click()
        wait_for(lambda: dlg._last_suggestion is not None, qapp, timeout_s=15.0)
        wait_for(lambda: not dlg._calibration_in_progress, qapp, timeout_s=15.0)
        assert np.isfinite(dlg._last_suggestion.best_x)
        assert "Measure at x =" in dlg._suggest_result_label.text()

        compare_idx = dlg._compare_model_combo.findData("PowerLaw")
        assert compare_idx >= 0
        dlg._compare_model_combo.setCurrentIndex(compare_idx)
        dlg._compare_fit_btn.click()
        wait_for(
            lambda: not dlg._compare_fit_in_progress and dlg._last_discrimination is not None,
            qapp,
            timeout_s=15.0,
        )
        assert "PowerLaw" in dlg._compare_candidates_label.text()
        assert "Best discriminating point" in dlg._discrimination_result_label.text()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_exclude_region_stays_visible_when_left_pane_narrows(qapp: QApplication) -> None:
    """Exclude region… is left-aligned beside Fit region so narrowing the
    splitter never pushes it off the right edge of the scroll viewport."""
    x, y, yerr = _order_parameter_series()
    dlg = ModelFitDialog("frequency", "temperature", x, y, yerr)
    try:
        dlg.resize(1280, 720)
        dlg.show()
        qapp.processEvents()

        dlg._splitter.setSizes([352, 928])
        qapp.processEvents()

        viewport = dlg._left_scroll.viewport()
        btn = dlg._exclude_region_btn
        assert btn is not None
        left = btn.mapTo(viewport, btn.rect().topLeft()).x()
        right = btn.mapTo(viewport, btn.rect().bottomRight()).x()
        assert 0 <= left and right <= viewport.width()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_cross_group_dialog_preserves_slots_and_coefficient_order(qapp: QApplication) -> None:
    """CrossGroupFitDialog retains its header/footer slots while placing the
    coefficient table above the result box and planning controls."""
    x, y, yerr = _order_parameter_series()
    groups = [
        ParameterGroupData(
            group_id="g1",
            group_name="Sample A",
            x=x,
            y=y,
            yerr=yerr,
            group_variable_value=0.0,
        ),
        ParameterGroupData(
            group_id="g2",
            group_name="Sample B",
            x=x,
            y=y * 0.9,
            yerr=yerr,
            group_variable_value=1.0,
        ),
    ]
    dlg = CrossGroupFitDialog(parameter_name="frequency", x_key="temperature", groups=groups)
    try:
        dlg.resize(1280, 720)
        dlg.show()
        qapp.processEvents()

        viewport = dlg._left_scroll.viewport()
        assert dlg._header_slot.count() >= 1
        assert dlg._footer_slot.count() >= 1
        assert dlg._exclude_region_btn is not None
        assert dlg._add_range_btn.isVisible() is False

        table_top, table_bot = _viewport_y_span(dlg._param_table, viewport)
        result_top, result_bot = _viewport_y_span(dlg._result_box, viewport)
        suggest_top, _ = _viewport_y_span(dlg._suggest_section, viewport)
        assert table_bot < result_top
        assert result_bot < suggest_top
        assert 0 <= table_top and table_bot <= viewport.height()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_planning_helpers_cost_and_formatting() -> None:
    """Pure planning helpers parse cost inputs and format suggestion/comparison text."""
    assert (
        parse_cost_model(
            enabled=False,
            count_time_text="2",
            up_rate_text="0.1",
            down_rate_text="0.1",
            current_x_text="50",
        )
        is None
    )
    assert (
        parse_cost_model(
            enabled=True,
            count_time_text="0",
            up_rate_text="0.1",
            down_rate_text="0.1",
            current_x_text="50",
        )
        is None
    )
    cost = parse_cost_model(
        enabled=True,
        count_time_text="2",
        up_rate_text="0.1",
        down_rate_text="0.2",
        current_x_text="50",
    )
    assert cost == (2.0, 0.1, 0.2, 50.0)

    suggestion = NextPointSuggestion(
        x_candidates=np.array([10.0, 50.0, 90.0]),
        utility=np.array([0.2, 0.9, 1.0]),
        extrapolated=np.array([False, False, False]),
        best_x=90.0,
        target="Tc",
        sigma_new=np.array([0.2, 0.2, 0.2]),
        events_factor_to_target=2.0,
        predicted_post_sigma=0.8,
        warnings=("boundary warning",),
    )
    weighted, best_x, is_weighted = weighted_display_curve(suggestion, cost)
    assert is_weighted is True
    assert weighted.shape == suggestion.utility.shape
    assert best_x == 50.0

    conv = format_suggest_conversion_line(2.0, "10", "5")
    assert conv == "≈ 20 Mevents ≈ 4 h"

    text, warnings = format_suggest_result(
        suggestion,
        display_x=90.0,
        weighted=False,
        calibration=SuggestionCalibration(
            x_new=90.0,
            events_factor=2.0,
            target="Tc",
            n_trials=30,
            n_failed=0,
            realized_post_sigma=0.75,
            realized_post_sigma_p16=0.65,
            realized_post_sigma_p84=0.85,
            predicted_post_sigma=0.8,
            warnings=("mc note",),
        ),
        calibrating=False,
        conversion=conv,
    )
    assert "Measure at x = 90" in text
    assert "(MC-calibrated)" in text
    assert conv in text
    assert warnings == ["boundary warning", "mc note"]

    alt_model = ParameterCompositeModel(["PowerLaw"])
    alt_params = ParameterSet([Parameter("a", 1.0), Parameter("n", 1.0), Parameter("c", 0.0)])
    compare_html = format_compare_candidates(
        "OrderParameter", 2.0, 4, [(alt_model, alt_params, 25.0, 3)]
    )
    assert "Leader (OrderParameter):" in compare_html
    assert "PowerLaw:" in compare_html

    disc_html = format_discrimination_result(suggestion, display_x=50.0, weighted=True)
    assert "Best discriminating point: x = 50 (cost-weighted)" in disc_html
    assert "boundary warning" in disc_html
