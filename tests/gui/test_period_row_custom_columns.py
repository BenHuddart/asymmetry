"""Custom-column values that Red and Green rows take from their run or hold themselves."""

from __future__ import annotations

import numpy as np
import pytest

import asymmetry.gui.mainwindow as mw_module
from asymmetry.core.io.period_entries import CUSTOM_FIELDS_METADATA_KEY
from asymmetry.core.project import save_project
from asymmetry.core.representation import RepresentationType
from asymmetry.core.representation.series import FitSeries
from asymmetry.gui.panels.data_browser import DataBrowserPanel
from tests.gui.source_replay import sample_method
from tests.two_period_runs import two_period_run

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]


def _panel(*runs: int) -> tuple[DataBrowserPanel, str]:
    panel = DataBrowserPanel()
    for run in runs:
        panel.add_dataset(two_period_run(run))
    return panel, panel.add_custom_column("Laser delay").id


def _cells(panel) -> dict[str, object]:
    """The custom-column cell of each visible row, by run label."""
    column = len(panel._COLUMNS)
    return {
        panel._table.item(row, 0).text().strip(): panel._table.item(row, column)
        for row in range(panel._table.rowCount())
    }


def _texts(panel) -> dict[str, str]:
    return {label: item.text() for label, item in _cells(panel).items()}


@pytest.mark.parametrize("entered_first", [True, False])
def test_period_rows_show_a_value_entered_on_their_run(entered_first):
    panel, column = _panel(101)
    if entered_first:
        _cells(panel)["101"].setText("3.0")
    panel.select_periods([101], (1, 2))
    if not entered_first:
        _cells(panel)["101"].setText("3.0")
    assert _texts(panel) == {"101": "3.0", "101/1": "3.0", "101/2": "3.0"}

    _cells(panel)["101"].setText("5.0")
    assert _texts(panel) == {"101": "5.0", "101/1": "5.0", "101/2": "5.0"}
    assert {run: values[column] for run, values in panel.custom_values_by_run().items()} == {
        101: "5.0",
        101001: "5.0",
        101002: "5.0",
    }


def test_a_period_row_can_override_its_run_until_cleared():
    panel, _ = _panel(101)
    panel.select_periods([101], (1, 2))
    _cells(panel)["101"].setText("3.0")
    _cells(panel)["101/1"].setText("4.0")
    assert _texts(panel) == {"101": "3.0", "101/1": "4.0", "101/2": "3.0"}

    _cells(panel)["101"].setText("5.0")
    assert _texts(panel) == {"101": "5.0", "101/1": "4.0", "101/2": "5.0"}

    _cells(panel)["101/1"].setText("")
    assert _texts(panel) == {"101": "5.0", "101/1": "5.0", "101/2": "5.0"}


def test_a_rejected_angle_on_a_period_row_returns_to_the_run_value():
    panel = DataBrowserPanel()
    panel.add_dataset(two_period_run(101))
    panel.add_angle_column()
    panel.select_periods([101], (1,))
    _cells(panel)["101"].setText("30")
    _cells(panel)["101/1"].setText("steep")
    assert _texts(panel)["101/1"] == "30"


def test_rows_set_aside_by_a_combination_keep_their_run_values():
    panel, column = _panel(101, 102)
    panel.select_periods([101], (1, 2))
    _cells(panel)["101"].setText("3.0")
    combined = panel.add_combined_dataset([101, 102], combined_run_number=-1)
    assert panel.custom_values_by_run()[101001] == {column: "3.0"}

    panel.select_runs([combined])
    panel._separate_combined()
    _cells(panel)["101"].setText("5.0")
    assert panel.custom_values_by_run()[101001] == {column: "5.0"}


def test_a_degraded_period_row_carries_the_value_it_showed():
    panel, column = _panel(101)
    panel.select_periods([101], (1,))
    _cells(panel)["101"].setText("3.0")
    derived = panel.apply_degrade_statistics(101001, 0.5, seed=1)
    assert derived.metadata[CUSTOM_FIELDS_METADATA_KEY] == {column: "3.0"}


def test_trends_and_projects_follow_the_run_value(monkeypatch, tmp_path):
    source = tmp_path / "run.nxs"
    source.write_bytes(b"\x00")

    def load(path):
        datasets = [two_period_run(run) for run in (42, 43)]
        for dataset in datasets:
            dataset.run.source_file = str(source)
        return datasets

    monkeypatch.setattr(mw_module.MainWindow, "_load_file", sample_method(load))
    window, reopened = mw_module.MainWindow(), mw_module.MainWindow()
    try:
        window._load_files([str(source)])
        browser, panel = window._data_browser, window._fit_parameters_panel
        column = browser.add_custom_column("Laser delay").id
        browser.select_periods([42, 43], (1, 2))
        red = [42001, 43001]
        series = FitSeries(
            "batch-1",
            RepresentationType.TIME_FB_ASYMMETRY,
            member_run_numbers=red,
            results_by_run={
                run: {"success": True, "parameters": {"rate": 1.0}, "uncertainties": {"rate": 0.1}}
                for run in red
            },
        )
        panel.load_representation_series([("batch-1", "Red", window._build_series_rows(series))])
        assert np.isnan([panel._x_value(row, column) for row in panel._rows]).all()

        # Entered on the runs after the fit: the open trend follows without a new fit.
        _cells(browser)["42"].setText("3.0")
        _cells(browser)["43"].setText("5.0")
        _cells(browser)["43/2"].setText("7.0")
        assert [panel._x_value(row, column) for row in panel._rows] == [3.0, 5.0]
        rows = window._build_series_rows(series)
        assert [row["custom_values"] for row in rows] == [{column: "3.0"}, {column: "5.0"}]

        path = tmp_path / "periods.asymp"
        save_project(window.collect_project_state(), path)
        window._clear_dirty()
        assert reopened._open_project_file(str(path))
        browser = reopened._data_browser
        assert _texts(browser)["42/1"] == "3.0"
        assert _texts(browser)["43/2"] == "7.0"
        _cells(browser)["42"].setText("4.0")
        _cells(browser)["43"].setText("6.0")
        assert _texts(browser) == {
            "42": "4.0",
            "42/1": "4.0",
            "42/2": "4.0",
            "43": "6.0",
            "43/1": "6.0",
            "43/2": "7.0",
        }
    finally:
        for opened in (window, reopened):
            opened._clear_dirty()
            opened.close()


def test_plot_labels_use_the_run_value_for_a_newly_shown_period():
    window = mw_module.MainWindow()
    try:
        browser, plot = window._data_browser, window._plot_panel
        browser.add_dataset(two_period_run(42))
        column = browser.add_custom_column("Laser delay").id
        _cells(browser)["42"].setText("3.0")
        browser.select_periods([42], (1,))
        assert plot._custom_field_value(browser.get_dataset(42001), column) == "3.0"
    finally:
        window._clear_dirty()
        window.close()
