"""Several integral scans in one project: building, switching, naming and deleting."""

import json

import pytest

from asymmetry.core.project.schema import CURRENT_SCHEMA_VERSION, load_project, save_project
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.scan import session as session_module
from asymmetry.gui.scan.peak_table import NAME_COLUMN
from tests.gui.retained_scan_helpers import (
    COLD,
    WARM,
    build_scan,
    field_scan,
    fit_scan,
    reopen,
    scan_chips,
    scan_window,
    shown_state,
    two_fitted_scans,
)
from tests.gui.scan_fit_helpers import load_scan_selection, wait_for_fit
from tests.gui.test_rf_scan_panel_gui import _rf_datasets

pytestmark = [pytest.mark.gui, pytest.mark.styled]


@pytest.fixture
def window(qapp, monkeypatch) -> MainWindow:
    return scan_window(monkeypatch)


@pytest.fixture
def two_scans(window):
    return two_fitted_scans(window)


def test_new_scan_keeps_the_others_and_copies_only_definitions(window):
    build_scan(window, COLD)
    fit_scan(window, 210.0)
    window._scan.toggle_point(COLD[0])
    definitions = window._alc_scan_view.analysis_state()

    build_scan(window, WARM, new=True)

    assert list(window._project_model.batches) == ["scan-1", "scan-2"]
    assert window._scan.series_id == "scan-2"
    assert window._alc_scan_view.analysis_state() == definitions
    assert not window._alc_scan_view.fit_history.records
    assert window._scan.excluded_runs == set()
    first = window._project_model.batch("scan-1")
    assert first.extra["excluded_runs"] == [COLD[0]]
    assert len(first.extra["fit_history"]["records"]) == 2


def test_switching_restores_each_scan_and_its_inputs(two_scans):
    window, cold, warm = two_scans
    window._clear_dirty()
    chips = scan_chips(window)
    assert list(chips.buttons()) == ["scan-1", "scan-2"]

    chips.buttons()["scan-1"].click()
    assert shown_state(window) == cold
    assert window._dirty
    chips.buttons()["scan-2"].click()
    assert shown_state(window) == warm
    chips.buttons()["scan-2"].click()  # the active chip stays filled
    assert shown_state(window) == warm
    assert chips._active_id == "scan-2"


@pytest.mark.parametrize("rf_first", [True, False])
def test_each_scan_keeps_its_own_rf_mode(qapp, tmp_path, rf_first):
    window = MainWindow()
    window._plot_workspace.set_active_view("integral_scan")
    load_scan_selection(window, *_rf_datasets())
    check = window._alc_fit_panel._rf_difference_check
    check.setChecked(rf_first)
    window._alc_fit_panel._build_btn.click()
    check.setChecked(not rf_first)
    window._alc_fit_panel._new_btn.click()
    assert window._scan.rf_mode is not rf_first

    window._scan.activate("scan-1")
    assert (window._scan.rf_mode, check.isChecked()) == (rf_first, rf_first)
    project = tmp_path / "rf.asymp"
    save_project(window.collect_project_state(), project)
    reopened = reopen(project)
    for scan_id, rf in (("scan-1", rf_first), ("scan-2", not rf_first)):
        reopened._scan.activate(scan_id)
        assert reopened._scan.rf_mode is rf
        assert reopened._alc_fit_panel.rf_difference_enabled() is rf


def test_new_scan_drops_the_missing_result_notice(window):
    build_scan(window, COLD)
    view = window._alc_scan_view
    view.fit_history.missing = ["baseline"]
    view.set_fit_history_status("no captured numerical result")
    build_scan(window, WARM, new=True)
    assert view._fit_history_status.text() == ""


def test_activation_reports_runs_it_cannot_select(two_scans):
    window, _cold, _warm = two_scans
    browser = window._data_browser
    group = browser.create_data_group(list(COLD), name="Cold")
    browser._toggle_group_collapsed(group)
    window._scan.activate("scan-1")
    assert "0 of its 15 runs" in window._log_panel.to_plain_text()


def test_deleting_from_another_view_keeps_its_selection_and_window(two_scans):
    window, _cold, _warm = two_scans
    window._plot_workspace.set_active_view("fb_asymmetry")
    window._data_browser.select_runs(WARM[:2])
    window._plot_panel.set_fit_range(0.005, 0.02)
    window._on_series_delete_requested("scan-2")
    assert window._scan.series_id == "scan-1"
    assert {d.run_number for d in window._data_browser.get_selected_datasets()} == set(WARM[:2])
    assert window._plot_panel.get_fit_range() == (0.005, 0.02)


def test_build_replaces_only_the_active_scan(two_scans):
    window, cold, _warm = two_scans
    window._on_series_rename_requested("scan-2", "Warm")
    other = window._project_model.batch("scan-1")

    build_scan(window, WARM[:10])

    assert list(window._project_model.batches) == ["scan-1", "scan-2"]
    assert window._scan.series.label == "Warm"
    assert window._scan.series.member_run_numbers == list(WARM[:10])
    assert window._project_model.batch("scan-1") is other
    window._scan.activate("scan-1")
    assert shown_state(window) == cold


def test_editing_a_second_scan_survives_reopening(two_scans, tmp_path):
    window, cold, _warm = two_scans
    window._scan.toggle_point(WARM[2])
    fit_scan(window, 240.0)
    window._on_series_rename_requested("scan-1", "Cold")
    warm = shown_state(window)
    project = tmp_path / "scans.asymp"
    save_project(window.collect_project_state(), project)

    reopened = reopen(project)
    assert reopened._scan.series_id == "scan-2"
    assert shown_state(reopened) == warm | {"runs": set()}
    assert list(scan_chips(reopened).chip_captions().values())[0] == "Cold"
    reopened._scan.activate("scan-1")
    assert shown_state(reopened) == cold | {"runs": set()}

    # A new scan takes an unused id rather than overwriting a reopened one.
    load_scan_selection(reopened, *field_scan(WARM, 250.0))
    build_scan(reopened, WARM, new=True)
    assert list(reopened._project_model.batches) == ["scan-1", "scan-2", "scan-3"]


def test_failed_new_scan_leaves_the_active_one(two_scans):
    window, _cold, warm = two_scans
    build_scan(window, WARM[:1], new=True)
    assert window._scan.series_id == "scan-2"
    window._data_browser.select_runs(WARM)
    window._plot_panel.set_fit_range(0.01, 0.03)
    assert shown_state(window) == warm


def test_deleting_activates_a_remaining_scan(two_scans):
    window, cold, _warm = two_scans
    window._clear_dirty()
    window._on_series_delete_requested("scan-2")
    assert shown_state(window) == cold
    assert window._dirty
    assert list(scan_chips(window).buttons()) == ["scan-1"]

    window._on_series_delete_requested("scan-1")
    assert window._scan.series_id is None
    assert window._scan.points == []
    assert window._alc_scan_view.point_count() == 0
    assert window._alc_scan_view.peak_specs() == []
    assert not window._alc_scan_view.fit_history.records
    assert not scan_chips(window).isVisibleTo(window._integral_scan_panel)


def test_deleting_an_inactive_scan_leaves_the_active_one(two_scans):
    window, _cold, warm = two_scans
    window._on_series_delete_requested("scan-1")
    assert shown_state(window) == warm
    assert list(scan_chips(window).buttons()) == ["scan-2"]


@pytest.mark.parametrize("choice", ["Rename…", "Delete scan…"])
def test_chip_menu_renames_or_deletes(two_scans, monkeypatch, choice):
    window, _cold, _warm = two_scans
    window._clear_dirty()

    class Menu(session_module.QMenu):
        def exec(self, _position):
            return next(action for action in self.actions() if action.text() == choice)

    monkeypatch.setattr(session_module, "QMenu", Menu)
    monkeypatch.setattr(session_module, "prompt_rename", lambda *_args: "50 K")
    monkeypatch.setattr(session_module, "confirm_delete", lambda *_args: True)
    button = scan_chips(window).buttons()["scan-1"]
    button.customContextMenuRequested.emit(button.rect().center())

    captions = scan_chips(window).chip_captions()
    if choice == "Rename…":
        assert captions["scan-1"] == "50 K"
    else:
        assert "scan-1" not in captions
    assert window._dirty


def test_switching_stops_the_running_fit(two_scans):
    window, cold, _warm = two_scans
    records = len(window._alc_scan_view.fit_history.records)
    window._on_fit_baseline()
    window._scan.activate("scan-1")
    wait_for_fit(window)
    assert shown_state(window) == cold
    history = window._project_model.batch("scan-2").extra["fit_history"]
    assert len(history["records"]) == records


def test_renaming_a_peak_keeps_its_fit(two_scans, tmp_path):
    window, _cold, warm = two_scans
    window._clear_dirty()
    table = window._alc_scan_view._peaks_table
    table.item(0, NAME_COLUMN).setText(" ALC <1> ")

    shown = shown_state(window)
    assert "ALC &lt;1&gt; (Gaussian): B₀" in shown["readout"]
    assert shown["overlay"] == warm["overlay"]
    assert "peaks" in window._alc_scan_view.fit_history.active
    assert window._dirty

    project = tmp_path / "named.asymp"
    save_project(window.collect_project_state(), project)
    reopened = reopen(project)
    assert shown_state(reopened) == shown | {"runs": set()}


def test_peak_names_are_stable_unique_and_never_blank(window):
    view = window._alc_scan_view
    table = view._peaks_table
    for _ in range(3):
        view._add_peak("Gaussian")

    def names():
        return [table.peak_name(row) for row in range(table.rowCount())]

    assert names() == ["Peak 1", "Peak 2", "Peak 3"]
    table.setCurrentCell(0, 0)
    view._remove_peak()
    assert names() == ["Peak 2", "Peak 3"]
    for refused in ("", "  ", "Peak 3"):
        table.item(0, NAME_COLUMN).setText(refused)
        assert table.item(0, NAME_COLUMN).text() == "Peak 2"
    view._add_peak("Lorentzian")
    assert names() == ["Peak 2", "Peak 3", "Peak 1"]


@pytest.mark.parametrize("version", [40, 47, 48])
def test_single_scan_projects_open_with_their_fit(window, tmp_path, version):
    """Projects from before retained scans keep their scan active and its peak fit applied."""
    build_scan(window, COLD)
    fit_scan(window, 210.0)
    expected = shown_state(window) | {"runs": set()}
    project = tmp_path / "older.asymp"
    save_project(window.collect_project_state(), project)
    state = json.loads(project.read_text())
    del state["active_scan"], state["view_modes_state"]
    state["schema_version"] = version
    extra = state["batches"][0]["extra"]
    extra["peaks"] = [peak[:4] for peak in extra["peaks"]]
    del extra["build_excluded"]
    project.write_text(json.dumps(state))

    assert load_project(project)["schema_version"] == CURRENT_SCHEMA_VERSION
    reopened = reopen(project)
    assert reopened._scan.series_id == "scan-1"
    shown = shown_state(reopened)
    # Other migrations annotate the archived results; what the user sees is unchanged.
    assert shown.pop("history") and expected.pop("history")
    assert shown == expected
