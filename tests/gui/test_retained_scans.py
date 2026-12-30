"""Several integral scans in one project: building, switching, naming and deleting."""

import json

import pytest

from asymmetry.core.project.schema import CURRENT_SCHEMA_VERSION, load_project, save_project
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.scan import session as session_module
from asymmetry.gui.scan.peak_table import NAME_COLUMN
from tests.gui.scan_fit_helpers import load_scan_selection, wait_for_fit
from tests.gui.test_integral_scan_gui import _ds, _enter_alc, _set_regions
from tests.gui.test_rf_scan_panel_gui import _rf_datasets

pytestmark = [pytest.mark.gui, pytest.mark.styled]

COLD, WARM = range(11, 26), range(31, 46)


def _runs(numbers, centre):
    """A field scan with a Gaussian dip at *centre* on a flat 10 % baseline."""
    for i, run in enumerate(numbers):
        field = 50.0 + 25.0 * i
        dip = 5.0 * 2.718281828 ** (-((field - centre) ** 2) / (2 * 30.0**2))
        yield _ds(run, 110.0 - dip, 90.0 + dip, field, temperature=float(numbers[0]))


@pytest.fixture
def window(qapp, monkeypatch) -> MainWindow:
    window = MainWindow()
    _enter_alc(window, monkeypatch)
    load_scan_selection(window, *_runs(COLD, 200.0), *_runs(WARM, 250.0))
    return window


def _build(window, runs, *, new=False, bounds=(0.0, 0.04)):
    window._data_browser.select_runs(runs)
    window._plot_panel.set_fit_range(*bounds)
    panel = window._alc_fit_panel
    (panel._new_btn if new else panel._build_btn).click()


def _fit(window, centre):
    view = window._alc_scan_view
    view._baseline_model_combo.setCurrentText("Constant")
    _set_regions(view, [(40.0, 105.0), (345.0, 410.0)])
    window._on_fit_baseline()
    wait_for_fit(window)
    if not view._peaks_table.rowCount():
        view._add_peak("Gaussian")
    for column, text in ((1, str(centre)), (2, "30"), (3, "-5")):
        view._peaks_table.item(0, column).setText(text)
    window._on_fit_peaks()
    wait_for_fit(window)
    assert set(view.fit_history.active) == {"baseline", "peaks"}


def _shown(window):
    """Everything on show that belongs to the active scan."""
    view, scan = window._alc_scan_view, window._scan
    return {
        "state": view.analysis_state(),
        "history": json.dumps(view.fit_history.to_dict()),
        "readout": view._peaks_results.text(),
        "overlay": view._fit_curve[1].tolist(),
        "points": scan.points,
        "excluded": set(scan.excluded_runs),
        "provenance": view._provenance_label.text(),
        "status": view._fit_history_status.text(),
        "rf": (scan.rf_mode, window._alc_fit_panel.rf_difference_enabled()),
        "window": window._plot_panel.get_fit_range(),
        "runs": {d.run_number for d in window._data_browser.get_selected_datasets()},
    }


def _reopen(project):
    """Open *project*, whose synthetic runs have no source files to select."""
    window = MainWindow()
    window._open_project_file(str(project))
    assert not window._dirty
    return window


def _chips(window):
    return window._integral_scan_panel.scan_chips


@pytest.fixture
def two_scans(window):
    """A fitted cold scan and a fitted warm one, built over different windows."""
    _build(window, COLD)
    _fit(window, 210.0)
    window._scan.toggle_point(COLD[0])
    _fit(window, 210.0)
    cold = _shown(window)
    _build(window, WARM, new=True, bounds=(0.01, 0.03))
    _fit(window, 240.0)
    return window, cold, _shown(window)


def test_new_scan_keeps_the_others_and_copies_only_definitions(window):
    _build(window, COLD)
    _fit(window, 210.0)
    window._scan.toggle_point(COLD[0])
    definitions = window._alc_scan_view.analysis_state()

    _build(window, WARM, new=True)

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
    chips = _chips(window)
    assert list(chips.buttons()) == ["scan-1", "scan-2"]

    chips.buttons()["scan-1"].click()
    assert _shown(window) == cold
    assert window._dirty
    chips.buttons()["scan-2"].click()
    assert _shown(window) == warm
    chips.buttons()["scan-2"].click()  # the active chip stays filled
    assert _shown(window) == warm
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
    reopened = _reopen(project)
    for scan_id, rf in (("scan-1", rf_first), ("scan-2", not rf_first)):
        reopened._scan.activate(scan_id)
        assert reopened._scan.rf_mode is rf
        assert reopened._alc_fit_panel.rf_difference_enabled() is rf


def test_new_scan_drops_the_missing_result_notice(window):
    _build(window, COLD)
    view = window._alc_scan_view
    view.fit_history.missing = ["baseline"]
    view.set_fit_history_status("no captured numerical result")
    _build(window, WARM, new=True)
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

    _build(window, WARM[:10])

    assert list(window._project_model.batches) == ["scan-1", "scan-2"]
    assert window._scan.series.label == "Warm"
    assert window._scan.series.member_run_numbers == list(WARM[:10])
    assert window._project_model.batch("scan-1") is other
    window._scan.activate("scan-1")
    assert _shown(window) == cold


def test_editing_a_second_scan_survives_reopening(two_scans, tmp_path):
    window, cold, _warm = two_scans
    window._scan.toggle_point(WARM[2])
    _fit(window, 240.0)
    window._on_series_rename_requested("scan-1", "Cold")
    warm = _shown(window)
    project = tmp_path / "scans.asymp"
    save_project(window.collect_project_state(), project)

    reopened = _reopen(project)
    assert reopened._scan.series_id == "scan-2"
    assert _shown(reopened) == warm | {"runs": set()}
    assert list(_chips(reopened).chip_captions().values())[0] == "Cold"
    reopened._scan.activate("scan-1")
    assert _shown(reopened) == cold | {"runs": set()}

    # A new scan takes an unused id rather than overwriting a reopened one.
    load_scan_selection(reopened, *_runs(WARM, 250.0))
    _build(reopened, WARM, new=True)
    assert list(reopened._project_model.batches) == ["scan-1", "scan-2", "scan-3"]


def test_failed_new_scan_leaves_the_active_one(two_scans):
    window, _cold, warm = two_scans
    _build(window, WARM[:1], new=True)
    assert window._scan.series_id == "scan-2"
    window._data_browser.select_runs(WARM)
    window._plot_panel.set_fit_range(0.01, 0.03)
    assert _shown(window) == warm


def test_deleting_activates_a_remaining_scan(two_scans):
    window, cold, _warm = two_scans
    window._clear_dirty()
    window._on_series_delete_requested("scan-2")
    assert _shown(window) == cold
    assert window._dirty
    assert list(_chips(window).buttons()) == ["scan-1"]

    window._on_series_delete_requested("scan-1")
    assert window._scan.series_id is None
    assert window._scan.points == []
    assert window._alc_scan_view.point_count() == 0
    assert window._alc_scan_view.peak_specs() == []
    assert not window._alc_scan_view.fit_history.records
    assert not _chips(window).isVisibleTo(window._integral_scan_panel)


def test_deleting_an_inactive_scan_leaves_the_active_one(two_scans):
    window, _cold, warm = two_scans
    window._on_series_delete_requested("scan-1")
    assert _shown(window) == warm
    assert list(_chips(window).buttons()) == ["scan-2"]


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
    button = _chips(window).buttons()["scan-1"]
    button.customContextMenuRequested.emit(button.rect().center())

    captions = _chips(window).chip_captions()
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
    assert _shown(window) == cold
    history = window._project_model.batch("scan-2").extra["fit_history"]
    assert len(history["records"]) == records


def test_renaming_a_peak_keeps_its_fit(two_scans, tmp_path):
    window, _cold, warm = two_scans
    window._clear_dirty()
    table = window._alc_scan_view._peaks_table
    table.item(0, NAME_COLUMN).setText(" ALC <1> ")

    shown = _shown(window)
    assert "ALC &lt;1&gt; (Gaussian): B₀" in shown["readout"]
    assert shown["overlay"] == warm["overlay"]
    assert "peaks" in window._alc_scan_view.fit_history.active
    assert window._dirty

    project = tmp_path / "named.asymp"
    save_project(window.collect_project_state(), project)
    reopened = _reopen(project)
    assert _shown(reopened) == shown | {"runs": set()}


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
    _build(window, COLD)
    _fit(window, 210.0)
    expected = _shown(window) | {"runs": set()}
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
    reopened = _reopen(project)
    assert reopened._scan.series_id == "scan-1"
    shown = _shown(reopened)
    # Other migrations annotate the archived results; what the user sees is unchanged.
    assert shown.pop("history") and expected.pop("history")
    assert shown == expected
