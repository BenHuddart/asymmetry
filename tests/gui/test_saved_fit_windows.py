"""Saved single-fit activation preserves exact time selection across display rounding."""

import h5py
import numpy as np
import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from asymmetry.core.fitting.composite import CompositeModel  # noqa: E402
from asymmetry.core.project import save_project  # noqa: E402
from asymmetry.gui.mainwindow import MainWindow  # noqa: E402
from asymmetry.gui.panels.plot_panel import SINGLE_FIT_ID  # noqa: E402
from asymmetry.gui.ui_manager import UI_SCALE_SETTINGS_KEY  # noqa: E402
from tests.io.test_nexus_grouping_declarations import grouping_file  # noqa: E402

_RUN = 42


@pytest.fixture
def saved_window_project(qapp, tmp_path):
    return _save_window_project(tmp_path, verified=True)


def _save_window_project(tmp_path, *, verified):
    QSettings().setValue(UI_SCALE_SETTINGS_KEY, 1.0)
    path = tmp_path / "rounded-window.nxs"
    grouping_file(path, "v1", instrument="Unknown", count=4, table=[1, 1, 2, 2])
    with h5py.File(path, "r+") as handle:
        hist = handle["run/histogram_data_1"]
        hist["raw_time"][...] = np.arange(25) * 0.01999
        del hist["resolution"]
        hist.create_dataset("resolution", data=19.99).attrs["units"] = "ns"

    window = MainWindow()
    window._load_files([str(path)])
    window._data_browser.select_runs({_RUN})
    window._on_dataset_selected(_RUN)
    window._plot_workspace.set_active_view("fb_asymmetry")
    dataset = window._data_browser.get_dataset(_RUN)
    assert (dataset.run.source_binding.observed is not None) == verified
    tab = window._fit_panel._single_tab
    tab._set_composite_model(CompositeModel(["Constant"]))
    first, last = dataset.time[2], dataset.time[-2]
    window._plot_panel.set_fit_range(dataset.time[3], dataset.time[-1])
    tab._run_fit()
    assert tab.wait_for_fit()
    window._plot_panel.set_fit_range(first, last)
    tab._run_fit()
    assert tab.wait_for_fit()

    catalogue = window._saved_fit_catalogue()
    assert len(catalogue.entries) == 2 and all(
        not entry.stale_reason for entry in catalogue.entries
    )
    original = catalogue.open_entry().slot
    assert original.result["success"]
    assert 1e-6 < original.fit_range["min"] - first < 0.0005
    project = tmp_path / "rounded-window.asymp"
    save_project(window.collect_project_state(), project)
    return project, path, original, dataset.time.copy()


def _reopen_saved_window(project):
    window = MainWindow()
    assert window._open_project_file(str(project))
    window._on_dataset_selected(_RUN)
    window._plot_workspace.set_active_view("fb_asymmetry")
    return window


def _choose_fit(tab, monkeypatch, *, checked):
    def choose(menu, _pos):
        (action,) = [item for item in menu.actions() if item.isChecked() == checked]
        return action

    monkeypatch.setattr(tab, "_exec_menu", choose)
    tab._saved_fit_selector_btn.click()


def test_saved_fits_menu_restores_exact_window_for_refit(saved_window_project, monkeypatch):
    project, _, original, time = saved_window_project
    window = _reopen_saved_window(project)
    tab = window._fit_panel._single_tab
    panel = window._plot_panel
    expected = time[2:-1]

    def assert_refit():
        assert panel.get_fit_range() == (expected[0], expected[-1])
        assert tab.fit_window() == original.fit_range
        np.testing.assert_array_equal(tab._current_dataset.time, expected)
        tab._run_fit()
        assert tab.wait_for_fit()
        catalogue = window._saved_fit_catalogue()
        assert len(catalogue.entries) == 2
        assert catalogue.open_id == original.fit_id
        repeated = catalogue.open_entry().slot
        assert repeated.result["input_attribution"] == original.result["input_attribution"]
        assert repeated.result["ndof"] == original.result["ndof"] == expected.size - 1

    assert_refit()
    _choose_fit(tab, monkeypatch, checked=True)
    assert_refit()
    tab._compare_fits_btn.click()
    compare = window._saved_fit_compare_window
    assert compare.panel.a_key() == original.fit_id
    compare.panel._continue.click()
    compare.close()
    assert_refit()
    _choose_fit(tab, monkeypatch, checked=False)
    assert window._saved_fit_catalogue().open_id != original.fit_id
    _choose_fit(tab, monkeypatch, checked=False)
    assert panel.shown_fit_ids(_RUN) == [SINGLE_FIT_ID]
    x, _y, *_ = panel._fit_curves_by_key[_RUN, None, SINGLE_FIT_ID]
    assert x[0] == expected[0]
    assert_refit()

    # Committing an unchanged display leaves both precise bounds in place.
    QTest.keyClick(tab._fit_range_min_spin, Qt.Key.Key_Return)
    np.testing.assert_array_equal(tab._current_dataset.time, expected)
    # A genuine edit of either bound applies that request, preserving the other bound.
    for field, text, retained in (
        (tab._fit_range_min_spin, "0.090", expected[1:]),
        (tab._fit_range_max_spin, "0.300", expected[expected <= 0.300]),
    ):
        field.selectAll()
        QTest.keyClicks(field, text)
        QTest.keyClick(field, Qt.Key.Key_Return)
        np.testing.assert_array_equal(tab._current_dataset.time, retained)
        window._on_saved_fit_open_requested(original.fit_id)
        np.testing.assert_array_equal(tab._current_dataset.time, expected)


@pytest.mark.parametrize("source", ["changed", "unverified"])
def test_historical_fit_open_uses_literal_window(qapp, tmp_path, monkeypatch, source):
    from asymmetry.core.io import acquisition
    from asymmetry.gui.utils import project_sources

    def select_active_replacements(_parent, facts):
        return tuple(
            i
            for i, fact in enumerate(facts)
            if fact.source.owner.active and fact.status == "changed"
        )

    def unavailable(_path):
        raise OSError("stable acquisition stamp unavailable")

    verified = source == "changed"
    if verified:
        monkeypatch.setattr(project_sources, "select_replacements", select_active_replacements)
    else:
        monkeypatch.setattr(acquisition, "_acquisition_stamp", unavailable)
    project, path, original, time = _save_window_project(tmp_path, verified=verified)
    with h5py.File(path, "r+") as handle:
        handle["run/histogram_data_1/counts"][0, :] += 100

    window = _reopen_saved_window(project)
    tab = window._fit_panel._single_tab
    _choose_fit(tab, monkeypatch, checked=False)
    _choose_fit(tab, monkeypatch, checked=False)
    entry = window._saved_fit_catalogue().open_entry()
    assert entry.fit_id == original.fit_id
    assert entry.stale_reason.startswith("Historical fit:")
    nominal = tuple(original.fit_range[key] for key in ("min", "max"))
    assert window._plot_panel.get_fit_range() == nominal
    assert time[2] not in tab._current_dataset.time


@pytest.mark.parametrize(
    ("first", "last"), [(None, None), (2, None), (None, -2)], ids=["full", "from", "until"]
)
def test_verified_open_ended_saved_fit_restores_observations(
    saved_window_project, monkeypatch, first, last
):
    from asymmetry.core.fitting.engine import FitEngine
    from asymmetry.core.fitting.parameters import Parameter, ParameterSet
    from asymmetry.core.fitting.result_summary import fit_result_summary

    project, _, original, time = saved_window_project
    window = _reopen_saved_window(project)
    tab, panel = window._fit_panel._single_tab, window._plot_panel
    record = window._bound_record()
    lower = None if first is None else time[first]
    upper = None if last is None else time[last]
    model = CompositeModel(["Constant"])
    parameters = ParameterSet([Parameter(model.param_names[0], 0.0)])
    result = FitEngine().fit(record, model.function, parameters, t_min=lower, t_max=upper)
    slot = window._saved_fit_catalogue().open_entry().slot
    slot.fit_range = None if first is None and last is None else {"min": lower, "max": upper}
    slot.result = fit_result_summary(result)

    _choose_fit(tab, monkeypatch, checked=False)
    assert window._saved_fit_catalogue().open_id != original.fit_id
    previous = panel.get_fit_range()
    _choose_fit(tab, monkeypatch, checked=False)
    assert window._saved_fit_catalogue().open_id == original.fit_id
    assert not window._saved_fit_catalogue().open_entry().stale_reason
    np.testing.assert_array_equal(tab._current_dataset.time, result.residual_time)
    x, _y, *_ = panel._fit_curves_by_key[_RUN, None, SINGLE_FIT_ID]
    assert (x[0], x[-1]) == (result.residual_time[0], result.residual_time[-1])

    slot.result["computation_revision"] = None
    _choose_fit(tab, monkeypatch, checked=False)
    _choose_fit(tab, monkeypatch, checked=False)
    assert window._saved_fit_catalogue().open_entry().stale_reason.startswith("Historical fit:")
    assert panel.get_fit_range() == previous


def test_restored_legacy_window_keeps_fit_identity(saved_window_project, monkeypatch):
    from asymmetry.core.fitting.engine import FitEngine
    from asymmetry.core.fitting.parameters import Parameter, ParameterSet

    project, _, original, time = saved_window_project
    window = _reopen_saved_window(project)
    record = window._bound_record()
    model = CompositeModel(["Constant"])
    parameters = ParameterSet([Parameter(model.param_names[0], 0.0)])
    lower, upper = time[2], time[-1] - 0.00002
    result = FitEngine().fit(record, model.function, parameters, t_min=lower, t_max=upper)
    slot = window._saved_fit_catalogue().open_entry().slot
    slot.fit_range = {"min": round(lower, 3), "max": round(upper, 3)}
    slot.result = window._fit_result_summary(result)
    nominal = slot.fit_range.copy()
    identity = slot.identity()
    tab = window._fit_panel._single_tab
    _choose_fit(tab, monkeypatch, checked=False)
    _choose_fit(tab, monkeypatch, checked=False)
    assert tab.fit_window() == nominal
    np.testing.assert_array_equal(tab._current_dataset.time, result.residual_time)

    tab._run_fit()
    assert tab.wait_for_fit()
    catalogue = window._saved_fit_catalogue()
    repeated = catalogue.open_entry().slot
    assert repeated.identity() == identity
    assert repeated.result["ndof"] == result.dof
    assert repeated.result["input_attribution"]["identity"] == result.input_attribution["identity"]
    assert len(catalogue.entries) == 2
    assert repeated.fit_id == original.fit_id
