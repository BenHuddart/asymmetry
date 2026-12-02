"""Saved single fits: the Single tab's Saved fits row, the recorder and the plot overlays.

Recording and naming retain each saved fit's own overlay id. Fits use the real Single tab
against a stub engine, so the recorder sees the form exactly as a user leaves it.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings, QThread  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from asymmetry.core import computation  # noqa: E402
from asymmetry.core.data.dataset import Histogram, MuonDataset, Run  # noqa: E402
from asymmetry.core.fitting.composite import CompositeModel  # noqa: E402
from asymmetry.core.fitting.engine import FitResult  # noqa: E402
from asymmetry.core.fitting.input_attribution import fit_input_attribution  # noqa: E402
from asymmetry.core.fitting.likelihood import Objective, dataset_observations  # noqa: E402
from asymmetry.core.fitting.parameters import AffineTie, ParameterSet  # noqa: E402
from asymmetry.core.fitting.result_payload import _serialize_fit_result  # noqa: E402
from asymmetry.core.fitting.time_response import TimeResponse  # noqa: E402
from asymmetry.core.project import GroupingProfile, save_project  # noqa: E402
from asymmetry.core.project.profiles import profile_fingerprint_for_run  # noqa: E402
from asymmetry.core.representation import FitSlot, RepresentationType  # noqa: E402
from asymmetry.gui.fit_settings import set_fit_quality_confidence  # noqa: E402
from asymmetry.gui.mainwindow import MainWindow  # noqa: E402
from asymmetry.gui.panels.plot_panel import SAVED_FIT_ID_PREFIX, SINGLE_FIT_ID  # noqa: E402
from asymmetry.gui.ui_manager import UI_SCALE_SETTINGS_KEY  # noqa: E402
from tests._qt_helpers import wait_for  # noqa: E402
from tests.gui.bunch_helpers import histogram_run_dataset  # noqa: E402
from tests.gui.test_mainwindow_additional import _make_two_period_vector_dataset  # noqa: E402
from tests.io.test_nexus_grouping_declarations import grouping_file  # noqa: E402

_RUN = 500
_EXP = CompositeModel(["Exponential", "Constant"], operators=["+"])
_GAUSS = CompositeModel(["Gaussian", "Constant"], operators=["+"])


@pytest.fixture
def mw(qapp):
    QSettings().setValue(UI_SCALE_SETTINGS_KEY, 1.0)
    window = MainWindow()
    run = Run(
        run_number=_RUN,
        histograms=[
            Histogram(np.array([10.0, 20.0, 30.0, 40.0]), 0.1, 0),
            Histogram(np.array([8.0, 16.0, 24.0, 32.0]), 0.1, 0),
        ],
        metadata={"field": 100.0},
        grouping={
            "groups": {1: [1], 2: [2]},
            "forward_group": 1,
            "backward_group": 2,
            "alpha": 1.0,
            "first_good_bin": 0,
            "last_good_bin": 3,
        },
    )
    window._data_browser.add_dataset(
        MuonDataset(
            np.array([0.0, 0.1, 0.2, 0.3]),
            np.array([0.1, 0.1, 0.1, 0.1]),
            np.array([0.01, 0.01, 0.01, 0.01]),
            {"run_number": _RUN},
            run,
        )
    )
    window._on_dataset_selected(_RUN)
    window._plot_workspace.set_active_view("fb_asymmetry")
    return window


def _tab(mw):
    return mw._fit_panel._single_tab


def _fit(
    mw, model: CompositeModel | None = None, chi_squared: float = 60.0, *, dof: int = 60
) -> None:
    """Fit the bound run with *model* (or the form as it stands) against a stub engine."""
    tab = _tab(mw)
    if model is not None:
        tab._set_composite_model(model)
    names = list(tab._composite_model.param_names)

    def _engine_fit(ds, model_fn, parameters, *, minos=False, cancel_callback=None):
        return FitResult(
            objective=Objective.GAUSSIAN,
            success=True,
            input_attribution=fit_input_attribution(dataset_observations(ds), ds),
            chi_squared=chi_squared,
            reduced_chi_squared=chi_squared / dof if dof > 0 else math.nan,
            dof=dof,
            parameters=ParameterSet(
                [
                    replace(param, value=param.value if param.fixed else float(i + 1))
                    for i, param in enumerate(parameters[name] for name in names)
                ]
            ),
            uncertainties=dict.fromkeys(names, 0.01),
            computation_revision=computation.COMPUTATION_REVISION,
        )

    tab._fit_engine = SimpleNamespace(fit=_engine_fit)
    tab._run_fit()
    assert tab.wait_for_fit()


def _fit_set(mw):
    rep = mw._project_model.representation(_RUN, RepresentationType.TIME_FB_ASYMMETRY)
    return rep, rep.fit_set(None)


def _count(mw) -> str:
    return _tab(mw)._saved_fits_section._suffix_label.text()


def _hint(mw) -> str:
    """The line under the selector; empty while it is hidden (the form is the open fit)."""
    hint = _tab(mw)._saved_fit_hint
    return hint.text() if not hint.isHidden() else ""


def test_a_second_model_saves_beside_the_first_and_both_draw(mw) -> None:
    _fit(mw, _EXP)
    _fit(mw, _GAUSS)

    rep, fit_set = _fit_set(mw)
    exp, gauss = fit_set.fits
    assert fit_set.open_id == gauss.fit_id
    assert rep.fit_name(exp).startswith("Exponential + Constant · ")
    names = [entry.name for entry in mw._saved_fit_catalogue().entries]
    assert names == [rep.fit_name(exp), rep.fit_name(gauss)]
    # The open fit draws as the run's single fit; the other under its own id.
    stored = mw._plot_panel.stored_fit_ids(_RUN)
    assert {SINGLE_FIT_ID, SAVED_FIT_ID_PREFIX + exp.fit_id} <= stored
    assert mw._plot_panel.fit_label(SAVED_FIT_ID_PREFIX + exp.fit_id) == (
        f"Single fit · {rep.fit_name(exp)}"
    )
    assert (_count(mw), _hint(mw)) == ("2 on this run", "")
    assert _tab(mw)._compare_fits_btn.isEnabled()


def test_refitting_an_unchanged_setup_replaces_the_open_fit(mw) -> None:
    _fit(mw, _EXP, chi_squared=80.0)
    _fit(mw, chi_squared=60.0)

    rep, fit_set = _fit_set(mw)
    assert len(fit_set.fits) == 1
    assert rep.fit.result["chi_squared"] == pytest.approx(60.0)
    assert (_count(mw), _hint(mw)) == ("1 on this run", "")
    assert not _tab(mw)._compare_fits_btn.isEnabled()


def test_reselecting_runs_restores_only_their_recorded_verdict(mw):
    other = _RUN + 1
    browser = mw._data_browser
    browser.add_dataset(
        histogram_run_dataset(np.full(24, 200.0), np.full(24, 150.0), run_number=other)
    )
    browser.select_runs({_RUN})
    tab = _tab(mw)
    tab._set_composite_model(_EXP)
    rows = {row["name"]: row for row in tab._param_table.parameters_state()}
    main, *_, follower = rows
    rows[follower]["tie"] = AffineTie(main, scale=len(rows)).to_dict()
    tab._param_table.restore_parameters(rows)
    _fit(mw, chi_squared=60.0)
    first = tab._last_fit_snapshot.ranges[0]
    assert [row.name for row in first.parameters if row.fixed] == [follower]
    browser.select_runs({other})
    _fit(mw, _GAUSS, chi_squared=120.0)
    second = tab._last_fit_snapshot.ranges[0]
    other_slot = mw._project_model.representation(other, RepresentationType.TIME_FB_ASYMMETRY).fit
    summary = other_slot.result.copy()
    other_slot.result = summary | _serialize_fit_result(
        tab._last_fit_result, include_residuals=False
    )
    set_fit_quality_confidence(0.95)
    for run_number, statistic, expected in ((_RUN, 1.0, first), (other, 2.0, second)):
        browser.select_runs({run_number})
        slot = mw._project_model.representation(
            run_number, RepresentationType.TIME_FB_ASYMMETRY
        ).fit
        assert tab._chi2_chip.text() == expected.chi_squared
        assert not tab._chi2_chip.isHidden()
        assert slot.result["reduced_chi_squared"] == statistic
        snapshot = tab._last_fit_snapshot.ranges[0]
        assert snapshot.parameters == expected.parameters
        assert snapshot.verdict == expected.verdict
        assert snapshot.colours == expected.colours
        _assert_no_restored_execution(tab)

    for key in ("chi_squared", "reduced_chi_squared", "ndof", "quality", "result_html"):
        summary.pop(key)
    other_slot.result = summary
    other_slot.ui_state.clear()
    browser.select_runs({_RUN})
    browser.select_runs({other})
    assert not mw._saved_fit_catalogue().open_entry().stale_reason
    assert tab._chi2_chip.isHidden()
    _assert_no_restored_execution(tab)


def _assert_no_restored_execution(tab):
    assert tab._last_fit_result is None
    assert tab._pull_fit_input is None
    assert not tab._results_card._actions["Diagnostic…"].isEnabled()


def test_new_fit_saves_an_unchanged_setup_beside_the_open_fit(mw) -> None:
    _fit(mw, _EXP)
    _tab(mw)._new_fit_btn.click()
    assert _hint(mw) == "New fit: the next Fit is saved beside this run's other fits."
    _fit(mw)

    rep, fit_set = _fit_set(mw)
    first, second = fit_set.fits
    assert rep.fit_name(second) == f"{rep.fit_name(first)} (2)"
    # New fit is spent by the fit it applied to.
    assert not _tab(mw).records_new_fit()


def test_the_row_says_what_the_next_fit_will_do(mw) -> None:
    _fit(mw, _EXP)
    _tab(mw)._set_composite_model(_GAUSS)
    assert _hint(mw) == "Edited: the next Fit is saved as a new fit."

    _fit(mw)
    rep, fit_set = _fit_set(mw)
    _tab(mw)._set_composite_model(_EXP)
    assert _hint(mw) == f"Edited: the next Fit replaces “{rep.fit_name(fit_set.fits[0])}”."


def test_opening_a_saved_fit_restores_its_form_and_swaps_the_curves(mw) -> None:
    _fit(mw, _EXP)
    _fit(mw, _GAUSS)
    _rep, fit_set = _fit_set(mw)
    exp, gauss = fit_set.fits

    mw._on_saved_fit_open_requested(exp.fit_id)

    assert fit_set.open_id == exp.fit_id
    assert _tab(mw)._composite_model.component_names == ["Exponential", "Constant"]
    stored = mw._plot_panel.stored_fit_ids(_RUN)
    assert SAVED_FIT_ID_PREFIX + gauss.fit_id in stored
    assert SAVED_FIT_ID_PREFIX + exp.fit_id not in stored
    assert mw._plot_panel.shown_fit_ids(_RUN) == [SINGLE_FIT_ID]
    assert _hint(mw) == ""


@pytest.mark.parametrize(
    ("response", "history_matches"),
    [(TimeResponse(), True), (TimeResponse("double_delta", 0.4), True), (TimeResponse(), False)],
)
def test_saved_single_overlay_includes_only_verified_centres_beyond_rounded_bound(
    mw, response, history_matches
):
    panel = mw._plot_panel
    lower, upper = 0.2, 0.3
    centre = np.nextafter(lower, -np.inf)
    dataset = mw._data_browser.get_dataset(_RUN)
    dataset.time[2] = centre
    mw._on_dataset_selected(_RUN)
    panel.set_fit_range(lower, upper)
    _fit(mw, _EXP.with_time_response(response))
    if not history_matches:
        dataset.asymmetry = dataset.asymmetry.copy()
        dataset.asymmetry[2] += 0.5
        mw._on_dataset_selected(_RUN)
    panel.set_fit_range(0.1, upper)
    _fit(mw, _GAUSS)
    _, fit_set = _fit_set(mw)
    saved = fit_set.fits[0]

    assert CompositeModel.from_dict(saved.model).time_response == response
    assert saved.fit_range == {"min": lower, "max": upper}
    assert saved.result["input_attribution"]["min"] == centre
    overlay = panel._fit_curves_by_key[(_RUN, None, SAVED_FIT_ID_PREFIX + saved.fit_id)]
    assert overlay[0][0] == (centre if history_matches else lower)

    _tab(mw).saved_fit_open_requested.emit(saved.fit_id)
    reopened = panel._fit_curves_by_key[(_RUN, None, SINGLE_FIT_ID)]
    np.testing.assert_array_equal(reopened[0], overlay[0])
    np.testing.assert_array_equal(reopened[1], overlay[1])
    assert panel.get_fit_range() == (lower, upper)


def test_saved_alternate_overlay_refreshes_when_its_projection_is_bound(mw, _isolated_gui_state):
    dataset = _make_two_period_vector_dataset(7454)
    browser, panel = mw._data_browser, mw._plot_panel
    browser.add_dataset(dataset)
    browser.select_runs({dataset.run_number})
    panel._on_projection_selection_changed(["P_x"])
    _fit(mw, _EXP)
    _fit(mw, _GAUSS)
    rep = mw._project_model.representation(dataset.run_number, RepresentationType.TIME_FB_ASYMMETRY)
    px_saved = rep.fit_set("P_x").fits[0]
    px_key = (dataset.run_number, "P_x", SAVED_FIT_ID_PREFIX + px_saved.fit_id)
    px_curve = panel._fit_curves_by_key[px_key]

    panel._on_projection_selection_changed(["P_y"])
    centre = dataset.time[1]
    lower, upper = np.nextafter(centre, np.inf), dataset.time[-1]
    panel.set_fit_range(lower, upper)
    _fit(mw, _EXP)
    _fit(mw, _GAUSS)
    py_saved, py_open = rep.fit_set("P_y").fits
    py_overlay = SAVED_FIT_ID_PREFIX + py_saved.fit_id
    py_key = (dataset.run_number, "P_y", py_overlay)
    # The project can carry more digits than the Single tab's range control.
    py_saved.fit_range["min"] = lower
    assert py_saved.fit_range == {"min": lower, "max": upper}
    assert py_saved.result["input_attribution"]["min"] == centre

    panel._on_projection_selection_changed(["P_x"])
    panel.clear_run_fit(dataset.run_number, py_overlay)
    mw._sync_saved_fit_overlays()
    assert panel._fit_curves_by_key[py_key][0][0] == lower

    panel._on_projection_selection_changed(["P_y"])
    assert all(not entry.stale_reason for entry in mw._saved_fit_catalogue().entries)
    assert panel._fit_curves_by_key[py_key][0][0] == centre
    assert panel._fit_curves_by_key[px_key] is px_curve
    assert rep.fit_set("P_y").open_id == py_open.fit_id

    _tab(mw).saved_fit_compare_requested.emit()
    compare = mw._saved_fit_compare_window
    compare.panel.set_b(py_saved.fit_id)
    _wait_for_curves(compare, py_saved.fit_id)
    current = compare._curves[py_saved.fit_id][1]
    assert current.fit[0][0] == current.residuals[0][0] == centre
    assert not compare._status.text()

    record = mw._bound_record()
    record.asymmetry = record.asymmetry + 0.5
    mw._rebind_single_fit_to_active_projection()
    assert panel._fit_curves_by_key[py_key][0][0] == lower
    assert panel._fit_curves_by_key[px_key] is px_curve
    assert rep.fit_set("P_y").open_id == py_open.fit_id
    assert py_saved.fit_range == {"min": lower, "max": upper}
    assert all(
        entry.stale_reason.startswith("Historical fit:")
        for entry in mw._saved_fit_catalogue().entries
    )

    compare.panel.set_b(None)
    compare.panel.set_b(py_saved.fit_id)
    _wait_for_curves(compare, py_saved.fit_id)
    historical = compare._curves[py_saved.fit_id][1]
    assert historical.fit[0][0] == lower
    assert historical.residuals[0].size == 0
    assert not compare._status.text()
    compare.close()


def test_opening_historical_fit_with_prearrival_window_restores_form_without_overlay(
    mw, qapp, monkeypatch
):
    panel = mw._plot_panel
    dataset = mw._data_browser.get_dataset(_RUN)
    birth = -0.1626
    dataset.time = np.array([birth, -0.1625756, -0.1625512, 0.3])
    mw._on_dataset_selected(_RUN)
    panel.set_fit_range(birth, dataset.time[2])
    response = TimeResponse("double_delta", -2 * birth)
    _fit(mw, _EXP.with_time_response(response))
    panel.set_fit_range(birth, dataset.time[-1])
    _fit(mw, _GAUSS)

    _, fit_set = _fit_set(mw)
    historical, current = fit_set.fits
    historical.fit_range = {"min": -0.163, "max": -0.163}
    historical.result["computation_revision"] = "21"
    overlay_id = SAVED_FIT_ID_PREFIX + historical.fit_id
    panel.clear_run_fit(_RUN, overlay_id)

    mw._sync_saved_fit_overlays()
    assert overlay_id not in panel.stored_fit_ids(_RUN)
    mw._on_saved_fit_open_requested(historical.fit_id)
    assert fit_set.open_id == historical.fit_id
    assert SINGLE_FIT_ID not in panel.stored_fit_ids(_RUN)
    assert panel.get_fit_range() == (-0.163, -0.163)
    assert _tab(mw)._composite_model.time_response == response
    assert _tab(mw)._composite_model.component_names == _EXP.component_names

    _tab(mw).saved_fit_compare_requested.emit()
    compare = mw._saved_fit_compare_window
    wait_for(lambda: bool(compare._status.text()), qapp)
    assert compare._status.text() == "The saved fit window is outside the model's supported range."
    assert compare.panel.a_key() == historical.fit_id

    compare.panel.set_a(current.fit_id)
    current_status = compare._status.text()
    compare.panel.set_b(historical.fit_id)
    assert compare._status.text() == "The saved fit window is outside the model's supported range."
    compare.panel.set_b(None)
    unpinned_status = compare._status.text()
    compare.panel.set_b(historical.fit_id)

    exceptions = []
    monkeypatch.setattr(
        sys, "excepthook", lambda _type, value, _traceback: exceptions.append(value)
    )
    _tab(mw).saved_fit_delete_requested.emit(historical.fit_id)
    assert not exceptions
    assert compare.panel.a_key() == current.fit_id
    assert compare.panel.b_key() is None
    assert (current_status, unpinned_status, compare._status.text()) == ("", "", "")


def test_rename_then_delete_down_to_no_fit(mw) -> None:
    _fit(mw, _EXP)
    _fit(mw, _GAUSS)
    rep, fit_set = _fit_set(mw)
    exp, gauss = fit_set.fits

    mw._on_saved_fit_rename_requested(exp.fit_id, "Plain relaxation")
    assert [entry.name for entry in mw._saved_fit_catalogue().entries][0] == "Plain relaxation"

    mw._on_saved_fit_delete_requested(gauss.fit_id)
    assert fit_set.open_id == exp.fit_id
    assert _tab(mw)._composite_model.component_names == ["Exponential", "Constant"]

    mw._on_saved_fit_delete_requested(exp.fit_id)
    assert rep.fit.is_empty()
    assert SINGLE_FIT_ID not in mw._plot_panel.stored_fit_ids(_RUN)
    assert _count(mw) == ""
    assert not _tab(mw)._delete_fit_btn.isEnabled()


# ── the Compare window (D2, D7–D9) ──────────────────────────────────────────


def _wait_for_curves(window, fit_id: str) -> None:
    """Let the window's curve worker for *fit_id* finish and its result land."""
    app = QApplication.instance()
    for _ in range(500):
        app.processEvents()
        if fit_id in window._curves:
            return
        QThread.msleep(10)
    raise AssertionError(f"no curves were built for {fit_id}")


def test_compare_ranks_the_runs_fits_and_opens_a(mw) -> None:
    _fit(mw, _EXP, chi_squared=80.0)
    _fit(mw, _GAUSS, chi_squared=60.0)
    _rep, fit_set = _fit_set(mw)
    exp, gauss = fit_set.fits

    _tab(mw)._compare_fits_btn.click()
    window = mw._saved_fit_compare_window
    assert window is not None and window.isVisible()
    panel = window.panel
    # Same window and points: ranked on AICc, the lower χ² first; the open fit is A.
    assert list(panel._summaries) == [gauss.fit_id, exp.fit_id]
    assert panel._summaries[exp.fit_id].delta == pytest.approx(20.0)
    assert panel.a_key() == gauss.fit_id
    _wait_for_curves(window, gauss.fit_id)
    assert window._curves[gauss.fit_id][1].fit[0].size > 0

    panel.set_a(exp.fit_id)
    panel.continue_requested.emit(panel.a_key())
    assert fit_set.open_id == exp.fit_id
    assert _tab(mw)._composite_model.component_names == ["Exponential", "Constant"]
    window.close()


def test_failed_projection_clears_single_catalogue_and_compare_without_deleting_fits(
    mw, monkeypatch
):
    good = _make_two_period_vector_dataset(7454)
    invalid = _make_two_period_vector_dataset(7455)
    invalid.run.grouping["groups"][5] = [7]
    invalid.time, invalid.asymmetry, invalid.error = (np.empty(0) for _ in range(3))

    browser, panel = mw._data_browser, mw._plot_panel
    browser.add_dataset(good)
    browser.add_dataset(invalid)
    browser.select_runs({7454})
    panel._on_projection_selection_changed(["P_x"])
    _fit(mw, _EXP)
    _fit(mw, _GAUSS)
    good_rep = mw._project_model.representation(7454, RepresentationType.TIME_FB_ASYMMETRY)
    invalid_rep = mw._project_model.ensure_dataset(7455).ensure(
        RepresentationType.TIME_FB_ASYMMETRY
    )
    good_slots = good_rep.fit_set("P_x").fits
    retained = [
        invalid_rep.record_single_fit(
            "P_x", replace(slot, fit_id="", fit_range=None), detached=True
        )
        for slot in good_slots
    ]
    _tab(mw)._compare_fits_btn.click()
    assert mw._saved_fit_compare_window.isVisible()

    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda _kind, error, _trace: errors.append(error))
    browser.select_runs({7455})

    assert not errors
    assert mw._fit_panel.single_dataset() is None
    assert not mw._saved_fit_catalogue().entries
    assert not _tab(mw)._compare_fits_btn.isEnabled()
    compare = mw._saved_fit_compare_window
    assert compare is None or not compare.isVisible()
    assert not panel.stored_fit_ids(7455)
    assert invalid_rep.fit_set("P_x").fits == retained

    browser.select_runs({7454})
    assert mw._fit_panel.single_dataset().run_number == 7454
    assert [entry.fit_id for entry in mw._saved_fit_catalogue().entries] == [
        slot.fit_id for slot in good_slots
    ]
    assert _tab(mw)._compare_fits_btn.isEnabled()
    assert not errors


def test_compare_follows_a_new_fit_on_the_run(mw) -> None:
    _fit(mw, _EXP)
    _fit(mw, _GAUSS)
    _tab(mw)._compare_fits_btn.click()
    window = mw._saved_fit_compare_window

    _fit(mw, CompositeModel(["Exponential", "Gaussian", "Constant"], operators=["+", "+"]))

    assert len(window.panel._summaries) == 3
    window.close()
    QApplication.instance().processEvents()


def test_opening_renaming_or_deleting_a_saved_fit_is_unsaved_work(mw) -> None:
    _fit(mw, _EXP)
    _fit(mw, _GAUSS)
    _rep, fit_set = _fit_set(mw)
    exp, gauss = fit_set.fits
    for emit in (
        lambda: _tab(mw).saved_fit_open_requested.emit(exp.fit_id),
        lambda: _tab(mw).saved_fit_rename_requested.emit(exp.fit_id, "Plain"),
        lambda: _tab(mw).saved_fit_delete_requested.emit(gauss.fit_id),
    ):
        mw._clear_dirty()
        emit()
        assert mw._dirty


def test_a_legacy_fit_beside_a_new_one_opens_compares_and_draws_nothing_it_cannot(mw) -> None:
    """A migrated v5-era fit (model and table, no structured result) never breaks the row."""
    rep = mw._project_model.ensure_dataset(_RUN).ensure(RepresentationType.TIME_FB_ASYMMETRY)
    names = list(_GAUSS.param_names)
    rep.set_fit_for(
        None,
        FitSlot(
            model=_GAUSS.to_dict(),
            parameters=[{"name": name, "value": 1.0} for name in names],
            result={"result_html": "<b>legacy</b>"},
            provenance="single",
        ),
    )
    legacy = rep.fit
    _fit(mw, _EXP)
    assert len(rep.fit_set(None).fits) == 2

    _tab(mw)._compare_fits_btn.click()
    window = mw._saved_fit_compare_window
    assert window.panel._summaries[legacy.fit_id].delta == math.inf

    mw._on_saved_fit_open_requested(legacy.fit_id)
    assert _tab(mw)._composite_model.component_names == ["Gaussian", "Constant"]
    window.close()


def test_losing_the_binding_closes_the_compare_window(mw) -> None:
    _fit(mw, _EXP)
    _fit(mw, _GAUSS)
    _tab(mw)._compare_fits_btn.click()
    assert mw._saved_fit_compare_window is not None
    # The run is gone from the Single tab (no record bound): nothing to compare.
    mw._current_dataset = None
    mw._sync_saved_fit_overlays()
    QApplication.instance().processEvents()
    assert mw._saved_fit_compare_window is None or not mw._saved_fit_compare_window.isVisible()


def test_changed_observations_retain_history_through_project_codec_and_compare(mw):
    """Real recorder and compare consumer must not identify data by shape or recipe."""
    from asymmetry.core.fitting.fit_wizard import SelectionMetric
    from asymmetry.core.fitting.input_attribution import saved_fit_matches
    from asymmetry.core.fitting.model_comparison import saved_fit_curves, summarise_saved_fits
    from asymmetry.core.representation.project_model import ProjectModel

    _fit(mw, _EXP)
    rep, fits = _fit_set(mw)
    original = fits.fits[0]
    current = mw._data_browser.get_dataset(_RUN)
    current.asymmetry = current.asymmetry + 0.5
    mw._on_dataset_selected(_RUN)
    _fit(mw, _EXP)
    assert len(fits.fits) == 2
    state = mw.collect_project_state()
    restored = ProjectModel.from_project_state(state)
    stored = restored.representation(_RUN, RepresentationType.TIME_FB_ASYMMETRY).fit_set(None)
    assert len(stored.fits) == 2
    assert stored.fits[0].result["input_attribution"] == original.result["input_attribution"]
    record = mw._bound_record()
    assert not saved_fit_matches(stored.fits[0], record)
    assert saved_fit_matches(stored.fits[1], record)
    assert saved_fit_curves(stored.fits[0], record).residuals[0].size == 0
    rows = summarise_saved_fits(
        [(s, str(i)) for i, s in enumerate(stored.fits)],
        record,
        SelectionMetric.AIC,
        {},
        first=stored.open_id,
    )
    assert all(math.isinf(row.delta) for row in rows)
    _fit(mw, _EXP)
    assert len(fits.fits) == 2


def test_open_compare_drops_cached_residuals_when_same_dataset_changes(mw, qapp):
    _fit(mw, _EXP)
    _fit(mw, _GAUSS)
    mw._on_saved_fit_compare_requested()
    compare = mw._saved_fit_compare_window
    rep, fit_set = _fit_set(mw)
    from asymmetry.core.fitting.model_comparison import saved_fit_curves

    old_snapshot = compare._dataset
    compare._curves = {s.fit_id: (s, saved_fit_curves(s, old_snapshot)) for s in fit_set.fits}
    assert all(curves.residuals[0].size for _, curves in compare._curves.values())
    dataset = mw._data_browser.get_dataset(_RUN)
    dataset.asymmetry[:] += 0.5
    mw._refresh_saved_fit_compare()
    assert compare._dataset is not old_snapshot
    assert not compare._curves
    np.testing.assert_array_equal(old_snapshot.asymmetry, np.full(4, 0.1))
    for slot in fit_set.fits:
        assert saved_fit_curves(slot, compare._dataset).residuals[0].size == 0


@pytest.fixture
def unprofiled_run(qapp, tmp_path):
    return _load_unprofiled_run(tmp_path)


def _load_unprofiled_run(tmp_path):
    QSettings().setValue(UI_SCALE_SETTINGS_KEY, 1.0)
    path = tmp_path / "run.nxs"
    grouping_file(path, "v1", instrument="Unknown", count=4, table=[1, 1, 2, 2])
    with h5py.File(path, "r+") as handle:
        bins = np.arange(24)
        handle["run/histogram_data_1/counts"][...] = [
            3000 + np.rint(420 * np.exp(-bins / 7)),
            4000 + 8 * bins,
            3000 + bins,
            4000 - bins,
        ]
    window = MainWindow()
    window._load_files([str(path)])
    window._on_dataset_selected(42)
    window._plot_workspace.set_active_view("fb_asymmetry")
    return path, window, window._data_browser.get_dataset(42)


@pytest.mark.parametrize(
    ("factor", "full_patch"),
    [(1, None), (4, None), (1, {}), (1, {"chi_squared": None}), (1, {"dof": "unknown"})],
    ids=["matching", "historical", "complete", "unknown-raw", "unknown-dof"],
)
def test_saved_verdict_tracks_bunch_and_project_reopen(
    unprofiled_run, tmp_path, factor, full_patch
):
    _, window, dataset = unprofiled_run
    window._data_browser.select_runs({dataset.run_number})
    bunch = window._view_bunch_spin
    bunch.setValue(1)
    tab = _tab(window)
    tab._set_composite_model(CompositeModel(["Constant"]))
    tab._fit_btn.click()
    assert tab.wait_for_fit()
    assert not tab._chi2_chip.isHidden()
    expected = tab._chi2_chip.text()
    fresh = tab._last_fit_snapshot.ranges[0]
    full_payload = _serialize_fit_result(tab._last_fit_result, include_residuals=False)
    original = window._project_model.representation(42, RepresentationType.TIME_FB_ASYMMETRY).fit

    bunch.setValue(4)
    assert _hint(window).startswith("Historical fit:")
    assert tab._chi2_chip.isHidden()
    _assert_no_restored_execution(tab)
    if factor == 1:
        bunch.setValue(1)
        assert not _hint(window)
        assert not tab._chi2_chip.isHidden()
        assert tab._chi2_chip.text() == expected
        _assert_no_restored_execution(tab)

    if full_patch is not None:
        original.result.update(full_payload | full_patch)
        original.ui_state.clear()
    project = tmp_path / "verdict.asymp"
    save_project(window.collect_project_state(), project)
    reopened = MainWindow()
    assert reopened._open_project_file(str(project))
    restored = _tab(reopened)
    assert reopened._view_bunch_spin.value() == factor
    assert reopened._saved_fit_catalogue().open_id == original.fit_id
    assert _hint(reopened).startswith("Historical fit:") == (factor == 4)
    assert restored._chi2_chip.isHidden() == (factor == 4)
    if factor == 1:
        assert restored._chi2_chip.text() == expected
        assert restored._last_fit_snapshot.ranges[0].parameters == fresh.parameters
    _assert_no_restored_execution(restored)


def test_saved_zero_dof_fit_keeps_its_unavailable_verdict(unprofiled_run, tmp_path):
    _, window, dataset = unprofiled_run
    window._data_browser.select_runs({dataset.run_number})
    _fit(window, CompositeModel(["Constant"]), chi_squared=1.5, dof=0)
    tab = _tab(window)
    original = window._project_model.representation(42, RepresentationType.TIME_FB_ASYMMETRY).fit
    assert original.result["ndof"] == 0 and original.result["reduced_chi_squared"] is None
    tooltip = tab._chi2_chip.toolTip()
    assert original.result["quality_reason"] in tooltip
    assert f"χ² = {original.result['chi_squared']:.6g}" in tooltip
    project = tmp_path / "zero-dof.asymp"
    save_project(window.collect_project_state(), project)
    reopened = MainWindow()
    assert reopened._open_project_file(str(project))
    restored = _tab(reopened)
    assert not reopened._saved_fit_catalogue().open_entry().stale_reason
    assert not restored._chi2_chip.isHidden()
    assert restored._chi2_chip.text() == "χ²ᵣ unavailable"
    assert restored._chi2_chip.toolTip() == tooltip
    _assert_no_restored_execution(restored)


def test_unprofiled_quick_fit_reopens_current(unprofiled_run, tmp_path, monkeypatch):
    from asymmetry.gui.utils import project_sources

    path, window, dataset = unprofiled_run
    window._data_browser.select_runs({42})
    tab = _tab(window)
    tab._set_composite_model(_EXP)
    window._plot_panel.set_fit_range(np.nextafter(dataset.time[0], np.inf), dataset.time[-1])
    tab._run_fit()
    assert tab.wait_for_fit()
    kind = RepresentationType.TIME_FB_ASYMMETRY
    original = window._project_model.representation(42, kind).fit
    assert original.result["success"]
    assert not window._saved_fit_catalogue().entries[0].stale_reason

    state = window.collect_project_state()
    assert "grouping_overrides" in state["datasets"][0]
    assert "profile" not in state["datasets"][0]
    project = tmp_path / "fit.asymp"
    save_project(state, project)

    reopened = MainWindow()
    assert reopened._open_project_file(str(project))
    assert [item.run_number for item in reopened._data_browser.get_all_datasets()] == [42]
    assert [item.run_number for item in reopened._data_browser.get_selected_datasets()] == [42]
    reopened._on_dataset_selected(42)
    reopened._plot_workspace.set_active_view("fb_asymmetry")
    restored = reopened._data_browser.get_dataset(42)
    assert restored.effective_recipe == dataset.effective_recipe
    assert restored.histogram_observation.identity == dataset.histogram_observation.identity
    for expected, actual in (
        (dataset.time, restored.time),
        (dataset.asymmetry, restored.asymmetry),
        (dataset.error, restored.error),
        (dataset.ratio_validity.reasons, restored.ratio_validity.reasons),
    ):
        np.testing.assert_array_equal(actual, expected)
    assert not restored.metadata.get("grouping_overrides")
    assert "Custom grouping" not in reopened._data_browser._table.item(0, 0).toolTip()
    assert (
        reopened.collect_project_state()["datasets"][0]["grouping_overrides"]
        == (state["datasets"][0]["grouping_overrides"])
    )
    assert not reopened._saved_fit_catalogue().entries[0].stale_reason
    assert SINGLE_FIT_ID in reopened._plot_panel.shown_fit_ids(42)
    saved = reopened._project_model.representation(42, kind).fit
    assert saved.result["input_attribution"] == original.result["input_attribution"]

    _tab(reopened)._run_fit()
    assert _tab(reopened).wait_for_fit()
    repeated = reopened._project_model.representation(42, kind).fit
    assert repeated.fit_id == original.fit_id
    assert repeated.result["ndof"] == original.result["ndof"]

    # An unrelated NeXus field changes file identity without changing any sampled bin.
    with h5py.File(path, "r+") as handle:
        handle.create_dataset("unused", data=1)
    monkeypatch.setattr(
        project_sources,
        "select_replacements",
        lambda parent, facts: tuple(
            i
            for i, fact in enumerate(facts)
            if fact.source.owner.active and fact.status == "changed"
        ),
    )
    replaced = MainWindow()
    replaced._open_project_file(str(project))
    replaced._on_dataset_selected(42)
    replaced._plot_workspace.set_active_view("fb_asymmetry")
    replacement = replaced._data_browser.get_dataset(42)
    assert replacement.run.source_binding.observed != dataset.run.source_binding.observed
    assert replacement.effective_recipe.identity == dataset.effective_recipe.identity
    np.testing.assert_array_equal(replacement.time, dataset.time)
    np.testing.assert_array_equal(replacement.asymmetry, dataset.asymmetry)
    (entry,) = replaced._saved_fit_catalogue().entries
    assert entry.fit_id == original.fit_id
    assert entry.stale_reason.startswith("Historical fit:")


def test_reapplying_acquired_grouping_keeps_the_quick_reduction(unprofiled_run):
    _, window, dataset = unprofiled_run
    payload = window.collect_project_state()["datasets"][0]["grouping_overrides"]
    recipe = dataset.effective_recipe
    assert recipe.to_dict()["operation"] == "quick_fb_asymmetry"
    time = dataset.time.copy()
    assert window._apply_grouping_settings_to_dataset(dataset, payload)[0]
    assert dataset.effective_recipe == recipe
    np.testing.assert_array_equal(dataset.time, time)

    # A request copied from mutable grouping can differ from the acquired observation.
    request = dict(
        payload,
        groups={1: [1, 3], 2: [2, 4]},
        first_good_bin=payload["first_good_bin"] + 1,
        t_good_offset=payload["t_good_offset"] + 1,
        alpha=1.1,
    )
    dataset.run.grouping.update(request)
    assert window._apply_grouping_settings_to_dataset(dataset, payload)[0]
    assert dataset.run.grouping["groups"] == payload["groups"]
    assert dataset.effective_recipe == recipe
    dataset.run.grouping.update(request)
    assert window._apply_grouping_settings_to_dataset(dataset, request)[0]
    assert dataset.effective_recipe.to_dict()["operation"] == "red"
    assert dataset.time.size == time.size - 1


def test_reopened_released_run_can_reattach_to_its_profile(unprofiled_run, tmp_path):
    _, window, dataset = unprofiled_run
    profile = GroupingProfile(
        "Base", profile_fingerprint_for_run(dataset.run), groups=dataset.run.grouping["groups"]
    )
    window._store_grouping_profile(profile)
    window._on_assign_profile_requested([42], profile.name)
    window._reconcile_grouping_overrides([dataset], {"profile": profile, "newly_released": {42}})
    state = window.collect_project_state()
    assert state["datasets"][0]["profile"] == profile.name
    assert "grouping_overrides" in state["datasets"][0]
    project = tmp_path / "released.asymp"
    save_project(state, project)

    reopened = MainWindow()
    reopened._open_project_file(str(project))
    restored = reopened._data_browser.get_dataset(42)
    assert restored.metadata["grouping_overrides"]
    assert "Custom grouping" in reopened._data_browser._table.item(0, 0).toolTip()
    assert reopened._apply_profile_assignments(
        [restored], {"profile": profile, "newly_reattached": {42}}
    ) == ([42], [])
    assert not restored.metadata.get("grouping_overrides")
    entry = reopened.collect_project_state()["datasets"][0]
    assert "grouping_overrides" not in entry
    assert entry["profile"] == profile.name


def test_failed_unprofiled_grouping_restore_keeps_the_request_without_a_release(unprofiled_run):
    from asymmetry.core.project.preparation import prepare_project
    from asymmetry.core.project.restore import restore_grouping_request

    _, window, dataset = unprofiled_run
    state = window.collect_project_state()
    entry = state["datasets"][0]
    request = entry["grouping_overrides"]
    request["groups"] = {1: [1, 2], 2: [1, 3]}
    dataset.metadata["grouping_overrides"] = True
    restore_grouping_request(
        dataset, entry, prepare_project(state), reference_resolver=None, checkpoint=lambda: None
    )
    assert dataset.metadata["correction_error"]
    assert not dataset.metadata.get("grouping_overrides")
    assert dataset.run.grouping["groups"] == request["groups"]


def test_unprofiled_hal_quick_reduction_reopens(qapp, tmp_path):
    from tests.io.test_psi_hal_grouping import _HAL_FORWARD_LABELS
    from tests.io.test_psi_loader import _write_psi_mdu

    QSettings().setValue(UI_SCALE_SETTINGS_KEY, 1.0)
    path = tmp_path / "tdc_hifi_00686.mdu"
    _write_psi_mdu(path, run_number=686, labels=_HAL_FORWARD_LABELS)
    window = MainWindow()
    window._load_files([str(path)])
    dataset = window._data_browser.get_dataset(686)
    assert dataset.effective_recipe.to_dict()["operation"] == "quick_fb_asymmetry"

    project = tmp_path / "hal.asymp"
    save_project(window.collect_project_state(), project)
    reopened = MainWindow()
    reopened._open_project_file(str(project))
    restored = reopened._data_browser.get_dataset(686)
    assert restored.effective_recipe == dataset.effective_recipe
    np.testing.assert_array_equal(restored.time, dataset.time)
    np.testing.assert_array_equal(restored.asymmetry, dataset.asymmetry)


def test_unprofiled_two_period_quick_reduction_reopens(qapp, tmp_path):
    from tests.io.test_nexus_loader import _write_v2_file

    QSettings().setValue(UI_SCALE_SETTINGS_KEY, 1.0)
    path = tmp_path / "periods.nxs"
    _write_v2_file(path, multiperiod=True, time_zero_us=0.04)
    window = MainWindow()
    window._load_files([str(path)])
    original = window._data_browser.get_dataset(12345)
    assert original.effective_recipe.to_dict()["operation"] == "quick_fb_asymmetry"
    state = window.collect_project_state()
    project = tmp_path / "periods.asymp"
    save_project(state, project)

    reopened = MainWindow()
    reopened._open_project_file(str(project))
    restored = reopened._data_browser.get_dataset(12345)
    assert restored.effective_recipe == original.effective_recipe
    np.testing.assert_array_equal(restored.time, original.time)
    np.testing.assert_array_equal(restored.asymmetry, original.asymmetry)
    np.testing.assert_array_equal(restored.error, original.error)
    assert len(restored.run.grouping["period_reduced"]) == 2
    request = state["datasets"][0]["grouping_overrides"]
    assert reopened.collect_project_state()["datasets"][0]["grouping_overrides"] == request
    request = dict(request, good_window_policy={"mode": "from_file"})
    assert reopened._apply_grouping_settings_to_dataset(restored, request)[0]
    assert restored.effective_recipe == original.effective_recipe
    assert reopened._apply_grouping_settings_to_dataset(restored, dict(request, beta=1.1))[0]
    assert restored.effective_recipe.to_dict()["operation"] == "red"


def test_fit_reopens_historical_without_verified_file_capture(qapp, tmp_path, monkeypatch):
    from asymmetry.core.io import acquisition

    def unavailable(_path):
        raise OSError("stable acquisition stamp unavailable")

    monkeypatch.setattr(acquisition, "_acquisition_stamp", unavailable)
    path, window, dataset = _load_unprofiled_run(tmp_path)
    assert dataset.run.source_binding.observed is None
    _tab(window)._set_composite_model(_EXP)
    _tab(window)._run_fit()
    assert _tab(window).wait_for_fit()
    original = window._project_model.representation(42, RepresentationType.TIME_FB_ASYMMETRY).fit
    assert original.result["success"]
    assert not window._saved_fit_catalogue().entries[0].stale_reason
    project = tmp_path / "unverified.asymp"
    save_project(window.collect_project_state(), project)
    previous = path.read_bytes()
    with h5py.File(path, "r+") as handle:
        handle.create_dataset("unused", data=1)
    assert path.read_bytes() != previous

    reopened = MainWindow()
    reopened._open_project_file(str(project))
    reopened._on_dataset_selected(42)
    reopened._plot_workspace.set_active_view("fb_asymmetry")
    assert any(
        "Project sources: " in line and " unverified" in line
        for line in reopened._log_panel.to_plain_text().splitlines()
    )
    restored = reopened._data_browser.get_dataset(42)
    assert restored.run.source_binding.observed is None
    assert restored.effective_recipe.to_dict()["operation"] == "red"
    np.testing.assert_array_equal(restored.asymmetry, dataset.asymmetry)
    (entry,) = reopened._saved_fit_catalogue().entries
    assert entry.fit_id == original.fit_id
    assert entry.stale_reason.startswith("Historical fit:")
