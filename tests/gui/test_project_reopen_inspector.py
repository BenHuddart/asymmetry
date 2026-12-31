"""Which inspector tab is in front after a project opens."""

from __future__ import annotations

import copy

import pytest
from PySide6.QtWidgets import QApplication

from asymmetry.core.computation import COMPUTATION_REVISION
from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.representation.base import FitSlot, RepresentationType
from asymmetry.core.representation.series import FitSeries
from asymmetry.gui.mainwindow import MainWindow
from tests.gui.source_replay import sample_method
from tests.gui.test_run_switch_responsiveness import _grouped_dataset

pytestmark = [pytest.mark.gui, pytest.mark.styled]

_MODEL = {"component_names": ["Exponential"], "operators": []}


@pytest.fixture
def make_window(qapp):
    """Build shown windows and close them afterwards."""
    windows = []

    def make() -> MainWindow:
        window = MainWindow()
        window.resize(1600, 850)
        window.show()
        qapp.processEvents()
        windows.append(window)
        return window

    yield make
    for window in windows:
        window._clear_dirty()
        window.close()
        window.deleteLater()


def _settle(qapp) -> None:
    for _ in range(10):
        qapp.processEvents()


def _front_tabs(window: MainWindow) -> list[str]:
    """Return the docked panes on screen; Qt parks the ones behind outside the window."""
    return [
        key
        for key, dock in window._inspector_dock_map().items()
        if dock.isVisible() and dock.geometry().intersects(window.rect())
    ]


def _saved_run(window: MainWindow, tmp_path, monkeypatch) -> int:
    """Load one grouped run that a reopened project can read back."""
    source = tmp_path / "run9101.nxs"
    source.write_bytes(b"\x00")

    def decode(_path) -> MuonDataset:
        dataset = _grouped_dataset(9101)
        dataset.run.source_file = str(source)
        return dataset

    monkeypatch.setattr(MainWindow, "_load_file", sample_method(decode))
    window._data_browser.add_dataset(decode(source))
    window._data_browser.select_runs({9101})
    QApplication.processEvents()
    return 9101


def _record_fit(window: MainWindow, run: int, rep_type: RepresentationType) -> None:
    representation = window._project_model.ensure_dataset(run).ensure(rep_type)
    representation.fit = FitSlot(
        model=_MODEL, result={"success": True}, provenance="single", fit_id="fit-1"
    )


def _record_series(window: MainWindow, run: int, rep_type: RepresentationType) -> None:
    window._project_model.add_batch(
        FitSeries(
            f"batch-{rep_type.value}",
            rep_type,
            member_run_numbers=[run],
            canonical_model=_MODEL,
            results_by_run={
                run: {
                    "computation_revision": COMPUTATION_REVISION,
                    "success": True,
                    "parameters": {"A": 0.2},
                    "uncertainties": {"A": 0.01},
                }
            },
        )
    )
    window._refresh_trend_panel(surface=False)


def _reopen(qapp, make_window, saved: MainWindow, tmp_path) -> MainWindow:
    state = saved.collect_project_state()
    reopened = make_window()
    reopened.restore_project_state(state, str(tmp_path / "saved.asymp"))
    _settle(qapp)
    return reopened


def test_empty_frequency_project_keeps_the_spectrum_tab_in_front(
    qapp, make_window, tmp_path
) -> None:
    saved = make_window()
    saved._plot_workspace.set_active_view("frequency")
    _settle(qapp)
    assert _front_tabs(saved) == ["fourier"]

    reopened = _reopen(qapp, make_window, saved, tmp_path)

    assert reopened._plot_workspace.active_view() == "frequency"
    assert _front_tabs(reopened) == ["fourier"]


@pytest.mark.parametrize("view", ["frequency", "maxent"])
def test_frequency_project_with_saved_results_keeps_the_spectrum_tab_in_front(
    qapp, make_window, monkeypatch, tmp_path, view
) -> None:
    saved = make_window()
    run = _saved_run(saved, tmp_path, monkeypatch)
    _record_fit(saved, run, RepresentationType.TIME_FB_ASYMMETRY)
    for rep_type in (
        RepresentationType.TIME_FB_ASYMMETRY,
        RepresentationType.FREQ_FFT,
        RepresentationType.FREQ_MAXENT,
    ):
        _record_series(saved, run, rep_type)
    saved._plot_workspace.set_active_view(view)
    _settle(qapp)
    assert saved.collect_project_state()["fit_parameters_state"]["rows"]

    reopened = _reopen(qapp, make_window, saved, tmp_path)

    assert reopened._plot_workspace.active_view() == view
    assert _front_tabs(reopened) == ["fourier"]


@pytest.mark.parametrize(("with_trend", "front"), [(False, "fit"), (True, "fit_parameters")])
def test_time_project_opens_on_its_saved_results(
    qapp, make_window, monkeypatch, tmp_path, with_trend, front
) -> None:
    saved = make_window()
    run = _saved_run(saved, tmp_path, monkeypatch)
    _record_fit(saved, run, RepresentationType.TIME_FB_ASYMMETRY)
    if with_trend:
        _record_series(saved, run, RepresentationType.TIME_FB_ASYMMETRY)

    reopened = _reopen(qapp, make_window, saved, tmp_path)

    assert reopened._plot_workspace.active_view() == "fb_asymmetry"
    assert _front_tabs(reopened) == [front]


@pytest.mark.parametrize("record", [None, _record_fit, _record_series])
def test_only_recorded_results_bring_back_closed_tabs(
    qapp, make_window, monkeypatch, tmp_path, record
) -> None:
    saved = make_window()
    run = _saved_run(saved, tmp_path, monkeypatch)
    if record is not None:
        record(saved, run, RepresentationType.TIME_FB_ASYMMETRY)
    state = saved.collect_project_state()

    reopened = make_window()
    reopened._dock_fit.close()
    reopened._dock_fit_parameters.close()
    reopened.restore_project_state(state, str(tmp_path / "saved.asymp"))
    _settle(qapp)

    assert reopened._dock_fit.isHidden() is (record is None)
    assert reopened._dock_fit_parameters.isHidden() is (record is not _record_series)


def test_series_without_results_is_not_a_recorded_fit(
    qapp, make_window, monkeypatch, tmp_path
) -> None:
    saved = make_window()
    run = _saved_run(saved, tmp_path, monkeypatch)
    _record_series(saved, run, RepresentationType.TIME_FB_ASYMMETRY)
    (series,) = saved._project_model.batches.values()
    series.remove_member(run)
    state = saved.collect_project_state()

    reopened = make_window()
    reopened._dock_fit.close()
    reopened.restore_project_state(state, str(tmp_path / "saved.asymp"))
    _settle(qapp)

    assert reopened._dock_fit.isHidden()


@pytest.mark.parametrize(("has_trend", "front"), [(True, "fit_parameters"), (False, "fit")])
def test_front_tab_follows_the_restored_trends_not_the_saved_table(
    qapp, make_window, monkeypatch, tmp_path, has_trend, front
) -> None:
    saved = make_window()
    run = _saved_run(saved, tmp_path, monkeypatch)
    _record_series(saved, run, RepresentationType.TIME_FB_ASYMMETRY)
    state = saved.collect_project_state()
    if has_trend:
        state["fit_parameters_state"] = None
    else:
        state["batches"], state["active_series"] = [], {}

    reopened = make_window()
    reopened.restore_project_state(state, str(tmp_path / "saved.asymp"))
    _settle(qapp)

    assert _front_tabs(reopened) == [front]


@pytest.mark.parametrize(
    ("view", "left_in_front", "front"),
    [("fb_asymmetry", "fit_parameters", "fit"), ("frequency", "fit", "fourier")],
)
def test_project_without_results_replaces_the_tab_left_in_front(
    qapp, make_window, tmp_path, view, left_in_front, front
) -> None:
    window = make_window()
    window._plot_workspace.set_active_view(view)
    state = window.collect_project_state()
    window._inspector_dock_map()[left_in_front].raise_()
    _settle(qapp)
    assert _front_tabs(window) == [left_in_front]

    window.restore_project_state(state, str(tmp_path / "empty.asymp"))
    _settle(qapp)

    assert _front_tabs(window) == [front]


def test_switching_view_after_opening_still_shows_its_trends(
    qapp, make_window, monkeypatch, tmp_path
) -> None:
    saved = make_window()
    run = _saved_run(saved, tmp_path, monkeypatch)
    _record_series(saved, run, RepresentationType.FREQ_FFT)
    reopened = _reopen(qapp, make_window, saved, tmp_path)
    assert _front_tabs(reopened) == ["fit"]

    reopened._plot_workspace.set_active_view("frequency")
    _settle(qapp)

    assert _front_tabs(reopened) == ["fit_parameters"]


def test_opening_keeps_grouped_form_edits_made_after_the_fit(
    qapp, make_window, monkeypatch, tmp_path
) -> None:
    saved = make_window()
    run = _saved_run(saved, tmp_path, monkeypatch)
    saved._plot_workspace.set_active_view("groups")
    _settle(qapp)
    form = saved._multi_group_fit_window.get_state()
    fitted = copy.deepcopy(form["single"])
    saved._project_model.ensure_dataset(run).ensure(RepresentationType.TIME_GROUPS).fit = FitSlot(
        model=fitted["composite_model"],
        parameters=fitted["parameters"],
        result={"success": True},
        provenance="single",
        fit_id="fit-1",
        ui_state=fitted,
    )
    form["single"]["parameters"][0]["value"] = 0.777
    saved._multi_group_fit_window.restore_state(form)

    reopened = _reopen(qapp, make_window, saved, tmp_path)

    assert reopened._plot_workspace.active_view() == "groups"
    parameters = reopened._multi_group_fit_window.get_state()["single"]["parameters"]
    assert parameters[0]["value"] == pytest.approx(0.777)


def test_fits_do_not_choose_the_tab_of_an_integral_scan_view(
    qapp, make_window, monkeypatch, tmp_path
) -> None:
    saved = make_window()
    run = _saved_run(saved, tmp_path, monkeypatch)
    _record_fit(saved, run, RepresentationType.TIME_FB_ASYMMETRY)
    _record_series(saved, run, RepresentationType.TIME_FB_ASYMMETRY)
    saved._plot_workspace.set_active_view("integral_scan")
    _settle(qapp)

    reopened = _reopen(qapp, make_window, saved, tmp_path)

    assert reopened._plot_workspace.active_view() == "integral_scan"
    assert _front_tabs(reopened) == ["fit"]
