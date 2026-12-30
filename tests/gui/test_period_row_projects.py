"""Period rows reduced by the main window, and restored from a saved project."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

import asymmetry.gui.mainwindow as mw_module
from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.io.period_entries import PeriodSelection, bound_period_mode
from asymmetry.core.io.periods import combine_mapped_periods
from asymmetry.core.io.reference_selection import resolve_loaded_reference
from asymmetry.core.project import load_project, save_project
from asymmetry.core.project.grouping_request import persistent_grouping_for_run
from asymmetry.core.project.profiles import profile_fingerprint_for_run, profile_from_payload
from asymmetry.core.representation import RepresentationType
from asymmetry.core.representation.series import FitSeries
from asymmetry.core.simulate import degrade_run, reduce_run_to_dataset
from asymmetry.gui.utils.overlay_styles import overlay_styles
from asymmetry.gui.windows.grouping_dialog import GroupingDialog
from tests.gui.source_replay import sample_method
from tests.two_period_runs import multi_period_runs, two_period_run

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]


@pytest.fixture
def open_window(monkeypatch, tmp_path):
    """Main windows over a folder of synthetic multi-period files."""
    windows, decoders = [], {}
    monkeypatch.setattr(
        mw_module.MainWindow, "_load_file", sample_method(lambda path: decoders[path]())
    )

    def open_(files: dict[str, object] | None = None):
        for name, decode in (files or {}).items():
            path = tmp_path / name
            path.write_bytes(b"\x00")

            def load(decode=decode, path=path):
                datasets = decode()
                for dataset in datasets:
                    dataset.run.source_file = str(path)
                return datasets

            decoders[str(path)] = load
        window = mw_module.MainWindow()
        windows.append(window)
        if files:
            window._load_files([str(tmp_path / name) for name in files])
        return window

    yield open_
    for window in windows:
        window._clear_dirty()
        window.close()


def _reopen(open_window, window, tmp_path):
    path = tmp_path / "periods.asymp"
    save_project(window.collect_project_state(), path)
    window._clear_dirty()
    reopened = open_window()
    assert reopened._open_project_file(str(path))
    return reopened


def _entries(window) -> dict[str, MuonDataset]:
    return {ds.run_label: ds for ds in window._data_browser.get_all_datasets()}


def _assert_same(before: dict[str, MuonDataset], after: dict[str, MuonDataset]) -> None:
    assert after.keys() == before.keys()
    for label, dataset in before.items():
        other = after[label]
        assert other.run_number == dataset.run_number
        assert PeriodSelection.of(other.run) == PeriodSelection.of(dataset.run)
        for left, right in zip(dataset.run.histograms, other.run.histograms, strict=True):
            np.testing.assert_array_equal(left.counts, right.counts)
        np.testing.assert_allclose(other.asymmetry, dataset.asymmetry)
        np.testing.assert_allclose(other.error, dataset.error)


@pytest.mark.parametrize("rg_mode", ["green", "green_minus_red"])
def test_both_periods_survive_saving_and_reopening(open_window, tmp_path, rg_mode):
    window = open_window({"run.nxs": lambda: [two_period_run(103287)]})
    parent = _entries(window)["103287"]
    request = persistent_grouping_for_run(parent.run) | {"alpha": 1.3, "period_mode": rg_mode}
    assert window._apply_grouping_settings_to_dataset(parent, request)[0]
    parent.metadata["grouping_overrides"] = True
    window._data_browser.select_periods([103287], (1, 2))
    before = _entries(window)
    held = parent.run.grouping["period_histograms"]
    for label, period in (("103287/1", 0), ("103287/2", 1)):
        assert before[label].run.grouping["alpha"] == 1.3
        np.testing.assert_array_equal(
            before[label].run.histograms[0].counts, held[period][0].counts
        )

    reopened = _reopen(open_window, window, tmp_path)
    _assert_same(before, _entries(reopened))
    assert _entries(reopened)["103287"].run.grouping["period_mode"] == rg_mode
    selected = reopened._data_browser.get_selected_datasets()
    assert [dataset.run_label for dataset in selected] == ["103287/1", "103287/2"]


def test_a_shared_profile_reduces_each_row_on_its_own_period(open_window, tmp_path):
    window = open_window()
    run = two_period_run(42).run
    request = persistent_grouping_for_run(run) | {"alpha": 0.8, "period_mode": "green"}
    fingerprint = profile_fingerprint_for_run(run)
    window._grouping_profiles = [profile_from_payload(request, "Shared", fingerprint)]
    path = tmp_path / "run.nxs"
    path.write_bytes(b"\x00")
    parent = two_period_run(42)
    parent.run.source_file = str(path)
    parent.metadata["grouping_profile"] = "Shared"
    window._data_browser.add_dataset(parent)
    window._data_browser.select_periods([42], (1, 2))

    entries = _entries(window)
    assert [entries[label].run.grouping["alpha"] for label in ("42/1", "42/2")] == [0.8, 0.8]
    assert [bound_period_mode(entries[label].run) for label in ("42/1", "42/2")] == ["red", "green"]
    assert [entries[label].run.grouping["period_mode"] for label in ("42/1", "42/2")] == [
        "red",
        "green",
    ]
    assert not np.allclose(entries["42/1"].asymmetry, entries["42/2"].asymmetry)


def test_a_simulated_run_keeps_a_number_that_a_period_would_take(open_window, tmp_path):
    window = open_window({"run.nxs": lambda: [two_period_run(90)]})
    degraded = degrade_run(two_period_run(17).run, 0.5, run_number=90001)
    window._data_browser.add_dataset(reduce_run_to_dataset(degraded))
    window._data_browser.select_periods([90], (1, 2))

    held = window._data_browser.get_dataset(90001)
    assert held.metadata["degraded"]
    assert {"90/1", "90/2"} < _entries(window).keys()
    assert len(window._data_browser.get_all_datasets()) == 4

    window._data_browser._remove_run_number(90001)
    reopened = _reopen(open_window, window, tmp_path)
    _assert_same(_entries(window), _entries(reopened))


def test_mapped_sets_and_their_acquired_periods_reopen_together(open_window, tmp_path):
    window = open_window({"run.nxs": lambda: multi_period_runs(77, periods=4)})
    acquired = window._data_browser.get_all_datasets()
    window._create_period_mapped_dataset(
        {
            "mapping": {1: "red", 2: "red", 3: "green", 4: "ignore"},
            "source_run_number": 77,
            "period_run_numbers": [dataset.run_number for dataset in acquired],
        },
        persistent_grouping_for_run(acquired[0].run),
    )
    window._data_browser.select_periods([77], (1, 2))
    before = _entries(window)
    assert {"77/1", "77/2", "77/3", "77/4", "77", "77/Red", "77/Green"} == before.keys()
    pooled = sum(acquired[index].run.histograms[0].counts for index in (0, 1))
    np.testing.assert_array_equal(before["77/Red"].run.histograms[0].counts, pooled)

    _assert_same(before, _entries(_reopen(open_window, window, tmp_path)))


def test_a_project_from_before_period_rows_opens_unchanged(open_window, tmp_path):
    window = open_window({"run.nxs": lambda: [two_period_run(42)]})
    parent = _entries(window)["42"]
    request = persistent_grouping_for_run(parent.run) | {"period_mode": "green"}
    window._apply_grouping_settings_to_dataset(parent, request)
    parent.metadata["grouping_overrides"] = True
    state = window.collect_project_state()
    state["schema_version"] = 48
    del state["browser_state"]["expanded_period_runs"]
    path = tmp_path / "older.asymp"
    save_project(state, path)
    assert load_project(path)["schema_version"] == mw_module.CURRENT_SCHEMA_VERSION

    reopened = open_window()
    assert reopened._open_project_file(str(path))
    _assert_same({"42": parent}, _entries(reopened))
    assert _entries(reopened)["42"].run.grouping["period_mode"] == "green"


def test_grouping_window_offers_rg_mode_for_the_run_but_not_its_periods(open_window):
    window = open_window({"run.nxs": lambda: [two_period_run(42)]})
    window._data_browser.select_periods([42], (1, 2))
    datasets = window._data_browser.get_all_datasets()
    offered = {}
    for dataset in datasets:
        dialog = GroupingDialog(datasets, selected_run_number=dataset.run_number)
        offered[dataset.run_label] = dialog._reference_has_two_period_data()
        dialog.close()
    assert offered == {"42": True, "42/1": False, "42/2": False}


def test_period_numbers_do_not_make_an_older_run_the_grouping_template(open_window):
    window = open_window({"a.nxs": lambda: [two_period_run(42)]})
    window._data_browser.select_periods([42], (1, 2))
    window._load_files([])
    newer = two_period_run(43)
    window._data_browser.add_dataset(newer)
    newer.run.grouping["alpha"] = 1.7
    payload, _ = window._get_project_grouping_template()
    assert payload["alpha"] == 1.7


def test_mapped_rows_leave_the_acquired_periods_mappable(open_window):
    acquired = multi_period_runs(77, periods=3)
    mapped = combine_mapped_periods(acquired, {1: "red", 2: "green"}, source_run_number=77)
    window = open_window()
    for dataset in (*acquired, mapped):
        window._data_browser.add_dataset(dataset)
    window._data_browser.select_periods([77], (1, 2))
    window._data_browser._remove_run_number(77)
    datasets = window._data_browser.get_all_datasets()
    dialog = GroupingDialog(datasets, selected_run_number=acquired[0].run_number)
    assert dialog._sibling_period_datasets() == acquired
    dialog.close()


@pytest.mark.parametrize("shared", [None, "green", "green_minus_red"])
def test_grouping_a_period_row_leaves_the_shared_rg_mode_alone(open_window, shared):
    window = open_window({"run.nxs": lambda: [two_period_run(42)]})
    window._data_browser.select_periods([42], (1, 2))
    datasets = window._data_browser.get_all_datasets()
    request = persistent_grouping_for_run(datasets[0].run) | {"period_mode": shared}
    profile = profile_from_payload(request, "Shared", profile_fingerprint_for_run(datasets[0].run))
    dialog = GroupingDialog(datasets, profiles=[profile], selected_run_number=42001)
    dialog._bunch_spin.setValue(3)
    dialog._sync_draft_from_form()
    assert (dialog._draft.binning.factor, dialog._draft.period_mode) == (3, shared)
    dialog.deleteLater()


def test_a_profile_started_on_a_period_row_has_no_rg_mode(open_window):
    window = open_window({"run.nxs": lambda: [two_period_run(42)]})
    window._data_browser.select_periods([42], (1, 2))
    datasets = window._data_browser.get_all_datasets()
    dialog = GroupingDialog(datasets, selected_run_number=42001)
    dialog._sync_draft_from_form()
    assert dialog._draft.period_mode is None
    dialog.deleteLater()


def test_a_failed_period_reduction_reports_and_reserves_nothing(open_window, monkeypatch):
    window = open_window({"run.nxs": lambda: [two_period_run(42)]})

    def fail(*_args, **_kwargs):
        raise ValueError("no timing reference")

    monkeypatch.setattr(mw_module, "reduce_period_entries", fail)
    window._data_browser.select_periods([42], (1, 2))
    assert window.statusBar().currentMessage() == "Showing periods failed: no timing reference"
    assert window._data_browser._reserved_run_numbers == set()
    assert _entries(window).keys() == {"42"}


def test_updating_a_file_keeps_its_period_rows(open_window, monkeypatch, tmp_path):
    scale = [1.0]

    def decode():
        dataset = two_period_run(42)
        for period in dataset.run.grouping["period_histograms"]:
            for histogram in period:
                histogram.counts = histogram.counts * scale[0]
        return [dataset]

    window = open_window({"run.nxs": decode})
    browser = window._data_browser
    browser.select_periods([42], (1, 2))
    counts = browser.get_dataset(42002).run.histograms[0].counts.copy()
    scale[0] = 2.0
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    for shown in (True, False):
        browser.select_runs([42])
        window._load_files([str(tmp_path / "run.nxs")])
        assert {ds.run_label: ds.run_number for ds in browser.get_all_datasets()} == {
            "42": 42,
            "42/1": 42001,
            "42/2": 42002,
        }
        np.testing.assert_array_equal(
            browser.get_dataset(42002).run.histograms[0].counts, 2 * counts
        )
        assert (42 in browser._period_rows.expanded) is shown
        browser._period_rows.expanded.clear()


def test_updating_a_file_keeps_its_rows_in_their_groups(open_window, monkeypatch, tmp_path):
    window = open_window({f"{run}.nxs": lambda run=run: [two_period_run(run)] for run in (42, 43)})
    browser = window._data_browser
    browser.select_periods([42, 43], (1, 2))
    shared = browser.create_data_group([42001, 43001, 42], name="Shared")
    own = browser.create_data_group([42001, 42002], name="Own")
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    window._load_files([str(tmp_path / "42.nxs")])
    assert browser.get_group_member_run_numbers(shared) == [42001, 43001, 42]
    assert browser.get_group_member_run_numbers(own) == [42001, 42002]


def test_a_cancelled_update_leaves_no_missing_run_in_a_group(open_window, monkeypatch, tmp_path):
    window = open_window({"run.nxs": lambda: [two_period_run(42)]})
    browser = window._data_browser
    browser.add_dataset(two_period_run(50))
    browser.select_periods([42], (1, 2))
    group = browser.create_data_group([42001, 50], name="Group")
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(window, "_maybe_apply_comment_field", lambda *_: "cancel")
    window._load_files([str(tmp_path / "run.nxs")])
    assert browser.get_group_member_run_numbers(group) == [50]


def test_loading_a_run_whose_number_a_period_row_holds(open_window, tmp_path):
    window = open_window({"run.nxs": lambda: [two_period_run(42)]})
    window._data_browser.select_periods([42], (1, 2))
    window._maxent_panel_state_by_run[42001] = {"owner": "row"}
    (tmp_path / "real").mkdir()
    open_window({"real/run.nxs": lambda: [two_period_run(42001)]})
    window._load_files([str(tmp_path / "real/run.nxs")])

    browser = window._data_browser
    assert browser.get_dataset(42001).run_label == "42001"
    assert browser.get_dataset(90001).run_label == "42/1"
    assert 42001 not in window._maxent_panel_state_by_run
    assert 90001 in window._project_model.datasets
    _assert_same(_entries(window), _entries(_reopen(open_window, window, tmp_path)))


def test_a_reference_run_held_in_memory_stays_unique_beside_its_period_rows(open_window):
    window = open_window()
    window._data_browser.add_dataset(two_period_run(43))
    window._data_browser.select_periods([43], (1, 2))
    runs = [dataset.run for dataset in window._data_browser.get_all_datasets()]
    for period in (1, 2):
        reference = resolve_loaded_reference(
            reversed(runs), {"run_number": 43, "period_number": period}
        )
        np.testing.assert_array_equal(
            reference.histograms[0].counts, runs[period].histograms[0].counts
        )


def test_an_unknown_rg_mode_opens_for_repair(open_window, tmp_path):
    window = open_window({"run.nxs": lambda: [two_period_run(42)]})
    parent = _entries(window)["42"]
    parent.run.grouping["period_mode"] = "blue"
    parent.metadata["grouping_overrides"] = True
    reopened = _reopen(open_window, window, tmp_path)
    assert _entries(reopened)["42"].run.grouping["period_mode"] == "blue"
    assert overlay_styles([_entries(reopened)["42"], two_period_run(43)])


def test_a_run_axis_places_both_periods_at_their_run(open_window, tmp_path):
    window = open_window({f"{run}.nxs": lambda run=run: [two_period_run(run)] for run in (42, 43)})
    window._data_browser.select_periods([42, 43], (1, 2))
    numbers = [42001, 42002, 43001, 43002]
    summaries = {
        run: {"success": True, "parameters": {"rate": run / 1000.0}, "uncertainties": {"rate": 0.1}}
        | window._dataset_trend_coords(run)
        for run in numbers
    }
    series = FitSeries(
        "batch-1",
        RepresentationType.TIME_FB_ASYMMETRY,
        member_run_numbers=numbers,
        results_by_run=summaries,
    )
    panel = window._fit_parameters_panel
    panel.load_representation_series([("batch-1", "Series", window._build_series_rows(series))])
    assert [panel._x_value(row, "run") for row in panel._rows] == [42.0, 42.0, 43.0, 43.0]
    assert [row.identity for row in panel._rows] == ["42/1", "42/2", "43/1", "43/2"]

    state = panel.get_state()
    panel.clear()
    panel.restore_state(state)
    assert [row.run_coordinate for row in panel._rows] == [42, 42, 43, 43]


def test_an_integral_scan_places_both_periods_at_their_run(open_window):
    window = open_window({"42.nxs": lambda: [two_period_run(42)]})
    window._data_browser.select_periods([42], (1, 2))
    window._plot_workspace.set_active_view("integral_scan")
    window._on_scan_requested()
    saved = FitSeries.from_dict(json.loads(json.dumps(window._scan.series.to_dict())))
    reopened = open_window()
    reopened._project_model.add_batch(saved)
    reopened._scan.restore()
    for session in (window._scan, reopened._scan):
        scan = session.display_scan("run")
        assert (list(scan.x), scan.run_numbers) == ([42.0, 42.0], [42001, 42002])
