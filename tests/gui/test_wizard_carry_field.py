"""Wizard Apply keeps the field and run that produced the analysed fit."""

import json
from dataclasses import replace

import pytest

from asymmetry.core.fitting.global_search.trend_objective import SelectionObjective
from asymmetry.core.representation import RepresentationType
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.windows import fit_wizard_window, global_fit_wizard_window
from tests._qt_helpers import wait_for
from tests.gui.test_fit_wizard_window import _fake_recommendation as single_recommendation
from tests.gui.test_global_fit_wizard_window import _fake_recommendation as batch_recommendation
from tests.gui.test_global_fit_wizard_window import _fake_screening_recommendation
from tests.gui.test_single_fit_carry_forward_badge_gui import _dataset, _edit_browser_field

pytestmark = pytest.mark.gui


@pytest.mark.parametrize("apply_context", ["edited-field", "other-run", "legacy-cache"])
def test_single_wizard_apply_uses_analyzed_run_and_field(qapp, monkeypatch, apply_context):
    monkeypatch.setattr(
        fit_wizard_window,
        "build_fit_wizard_recommendation",
        lambda dataset, **_kwargs: single_recommendation(dataset),
    )
    window = MainWindow()
    browser = window._data_browser
    original, other = _dataset(5401), _dataset(5402)
    original.metadata["field"] = 20.0
    other.metadata["field"] = 30.0
    for dataset in (original, other):
        browser.add_dataset(dataset)
    window._on_dataset_selected(original.run_number)
    panel = window._fit_panel
    tab = panel._single_tab
    tab._open_fit_wizard()
    wizard = tab._fit_wizard_window
    wizard._start_analysis()
    wait_for(
        lambda: wizard.current_recommendation() is not None and wizard._tasks.active_count == 0,
        qapp,
    )
    signature = json.loads(json.dumps(wizard._cached_signature))
    if apply_context == "legacy-cache":
        signature.pop("field_gauss", None)
    wizard.set_cached_recommendation(wizard.current_recommendation(), signature=signature)
    if apply_context == "other-run":
        window._on_dataset_selected(other.run_number)
    else:
        _edit_browser_field(browser, original.run_number, "99")
    form = panel.get_single_form_state()

    wizard._answer_card._apply_btn.click()

    assigned = other if apply_context == "other-run" else original
    rep = window._project_model.representation(
        assigned.run_number, RepresentationType.TIME_FB_ASYMMETRY
    )
    if apply_context == "other-run":
        assert rep is None or rep.fit is None
        assert (
            wizard.statusBar().currentMessage()
            == "Select the analyzed run before applying this fit."
        )
        after = panel.get_single_form_state()
        for key in ("composite_model", "parameters"):
            assert after[key] == form[key]
    else:
        assert rep.fit.result["producing_field_gauss"] == (
            None if apply_context == "legacy-cache" else 20.0
        )


@pytest.mark.parametrize("cache_mode", ["current", "legacy", "earlier-assessment"])
def test_batch_wizard_apply_uses_analyzed_member_fields(qapp, monkeypatch, cache_mode):
    family = "exp_constant"
    monkeypatch.setattr(
        global_fit_wizard_window,
        "build_global_fit_wizard_screening_recommendation",
        lambda datasets, **_kwargs: _fake_screening_recommendation(datasets),
    )

    def optimize(datasets, **_kwargs):
        recommendation = batch_recommendation(datasets)
        (assessment,) = recommendation.assessments
        assessment = replace(
            assessment,
            template=replace(assessment.template, key=family),
            assessment_key=f"{family}_local",
        )
        return replace(
            recommendation, assessments=(assessment,), recommended_key=assessment.selection_key
        )

    monkeypatch.setattr(
        global_fit_wizard_window, "build_global_fit_wizard_recommendation", optimize
    )
    window = MainWindow()
    browser = window._data_browser
    datasets = [_dataset(5401), _dataset(5402)]
    for dataset, field in zip(datasets, (20.0, 0.0), strict=True):
        dataset.metadata["field"] = field
        browser.add_dataset(dataset)
    window._on_dataset_selected(5401)
    panel = window._fit_panel
    panel.set_datasets(datasets)
    tab = panel._global_tab
    tab.global_fit_started.emit(None)
    assert window._global_fit_launch.member_fields_gauss == {5401: 20.0, 5402: 0.0}
    tab._open_fit_wizard()
    wizard = tab._fit_wizard_window
    wizard._show_objective(SelectionObjective.STATISTICAL)
    wizard._start_analysis()
    wait_for(
        lambda: wizard.current_recommendation() is not None and wizard._tasks.active_count == 0,
        qapp,
    )
    wizard._optimise_btn.click()
    wait_for(
        lambda: wizard._optimised_table.rowCount() == 1 and wizard._tasks.active_count == 0, qapp
    )
    _edit_browser_field(browser, 5401, "99")
    _edit_browser_field(browser, 5402, "77")
    if cache_mode == "earlier-assessment":
        family = "second_family"
        wizard._optimise_btn.click()
        wait_for(
            lambda: wizard._optimised_table.rowCount() == 2 and wizard._tasks.active_count == 0,
            qapp,
        )
    signature = json.loads(json.dumps(wizard._cached_signature))
    if cache_mode == "legacy":
        signature.pop("member_fields_gauss", None)
        signature.pop("assessment_fields_gauss", None)
    wizard.set_cached_recommendation(wizard.current_recommendation(), signature=signature)
    wizard._choose_apply_target(global_fit_wizard_window._ModelTarget("exp_constant_local"))
    assert wizard._apply_btn.isEnabled()
    wizard._apply_btn.click()

    (series,) = window._project_model.batches.values()
    assert {
        run_number: result["producing_field_gauss"]
        for run_number, result in series.results_by_run.items()
    } == ({5401: None, 5402: None} if cache_mode == "legacy" else {5401: 20.0, 5402: 0.0})
