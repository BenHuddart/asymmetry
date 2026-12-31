"""Custom-column values kept when a file that is already open is read again."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QMessageBox

import asymmetry.gui.mainwindow as mw_module
from asymmetry.core.representation import RepresentationType
from asymmetry.core.representation.series import FitSeries
from asymmetry.gui.panels.data_browser import DataBrowserPanel
from tests.gui.source_replay import sample_method
from tests.two_period_runs import multi_period_runs, two_period_run

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]


def _type(panel, run_number: int, text: str, column: int = 0) -> None:
    """Enter *text* in a run's cell of one extra column, as a user does."""
    row = next(r for r in range(panel._table.rowCount()) if panel._row_run_number(r) == run_number)
    panel._table.item(row, len(panel._COLUMNS) + column).setText(text)


def _shown(panel, column: int = 0) -> dict[int, str]:
    """The text each visible row shows in one extra column, by run number."""
    return {
        panel._row_run_number(row): panel._table.item(row, len(panel._COLUMNS) + column).text()
        for row in range(panel._table.rowCount())
    }


def _update(panel, run_numbers: list[int], datasets) -> None:
    update = panel.begin_file_update(run_numbers)
    for dataset in datasets:
        panel.add_dataset(dataset)
    panel.finish_file_update(update)


def test_ordinary_runs_keep_their_values_and_angle():
    panel = DataBrowserPanel()
    # A file of three or more periods loads as ordinary runs, one for each period.
    first, second, third = (dataset.run_number for dataset in multi_period_runs(42, periods=3))
    for dataset in multi_period_runs(42, periods=3):
        panel.add_dataset(dataset)
    panel.add_custom_column("Laser delay")
    panel.add_angle_column()
    _type(panel, first, "3")
    _type(panel, second, "30", column=1)

    _update(panel, [first, second, third], multi_period_runs(42, periods=3))
    assert _shown(panel) == {first: "3", second: "", third: ""}
    assert _shown(panel, 1) == {first: "", second: "30", third: ""}


def test_a_period_row_keeps_its_own_value_and_still_follows_its_run():
    panel = DataBrowserPanel()
    panel.add_dataset(two_period_run(42))
    column = panel.add_custom_column("Laser delay").id
    panel.select_periods([42], (1, 2))
    _type(panel, 42, "3")
    _type(panel, 42001, "4")

    _update(panel, [42, 42001, 42002], [two_period_run(42)])
    assert _shown(panel) == {42: "3", 42001: "4", 42002: "3"}
    assert panel.custom_values_by_run() == {
        42: {column: "3"},
        42001: {column: "4"},
        42002: {column: "3"},
    }

    _type(panel, 42, "5")
    assert _shown(panel) == {42: "5", 42001: "4", 42002: "5"}
    _type(panel, 42001, "")
    assert _shown(panel) == {42: "5", 42001: "5", 42002: "5"}


def test_a_run_missing_from_the_updated_file_leaves_no_values():
    panel = DataBrowserPanel()
    for run in (42, 43):
        panel.add_dataset(two_period_run(run))
    column = panel.add_custom_column("Laser delay").id
    panel.select_periods([43], (1, 2))
    _type(panel, 42, "3")
    _type(panel, 43, "5")
    _type(panel, 43001, "6")

    _update(panel, [42, 43, 43001, 43002], [two_period_run(42)])
    assert panel.custom_values_by_run() == {42: {column: "3"}}

    panel.add_dataset(two_period_run(43))
    panel.select_periods([43], (1, 2))
    assert _shown(panel) == {42: "3", 43: "", 43001: "", 43002: ""}


def test_a_run_held_by_a_combination_returns_with_its_values():
    panel = DataBrowserPanel()
    for run in (42, 43):
        panel.add_dataset(two_period_run(run))
    column = panel.add_custom_column("Laser delay").id
    panel.select_periods([42], (1, 2))
    _type(panel, 42, "3")
    _type(panel, 43, "5")
    panel.add_combined_dataset([42, 43], combined_run_number=-1)
    # Run 43 was loaded again after it was combined, and holds a newer value.
    panel.add_dataset(two_period_run(43))
    _type(panel, 43, "7")

    _update(panel, [42001, 42002], [two_period_run(42)])
    values = {run: held.get(column) for run, held in panel.custom_values_by_run().items()}
    assert values == {-1: None, 42: "3", 42001: "3", 42002: "3", 43: "7"}


def test_a_file_that_gains_a_combined_run_number_takes_no_values_from_it():
    panel = DataBrowserPanel()

    def load(run, source):
        dataset = two_period_run(run)
        dataset.run.source_file = source
        panel.add_dataset(dataset)

    for run, source in ((42, "a.nxs"), (43, "b.nxs"), (50, "c.nxs")):
        load(run, source)
    column = panel.add_custom_column("Laser delay").id
    _type(panel, 42, "3")
    _type(panel, 50, "8")
    panel.add_combined_dataset([42, 43], combined_run_number=-1)

    update = panel.begin_file_update([50])
    for run in (42, 50):
        load(run, "c.nxs")
    panel.finish_file_update(update)
    assert panel.custom_values_by_run() == {-1: {}, 42: {}, 50: {column: "8"}}


def test_a_run_that_takes_a_period_row_number_does_not_take_its_value():
    panel = DataBrowserPanel()
    panel.add_dataset(two_period_run(42))
    panel.add_custom_column("Laser delay")
    panel.select_periods([42], (1, 2))
    _type(panel, 42001, "4")
    _update(panel, [42, 42001, 42002], multi_period_runs(42, periods=3))
    assert _shown(panel) == {42001: "", 42002: "", 42003: ""}


def test_labels_and_trends_agree_with_the_table_after_an_update(monkeypatch, tmp_path):
    source = tmp_path / "run.nxs"
    source.write_bytes(b"\x00")

    def load(_path):
        datasets = [two_period_run(run) for run in (42, 43)]
        for dataset in datasets:
            dataset.run.source_file = str(source)
        return datasets

    monkeypatch.setattr(mw_module.MainWindow, "_load_file", sample_method(load))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    window = mw_module.MainWindow()
    try:
        window._load_files([str(source)])
        browser, trend = window._data_browser, window._fit_parameters_panel
        column = browser.add_custom_column("Laser delay").id
        browser.select_periods([42, 43], (1, 2))
        for run, text in ((42, "3"), (43, "5"), (43001, "6")):
            _type(browser, run, text)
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
        trend.load_representation_series([("batch-1", "Red", window._build_series_rows(series))])
        before = {run: browser.get_dataset(run) for run in (42, 42001)}

        window._load_files([str(source)])
        assert all(browser.get_dataset(run) is not dataset for run, dataset in before.items())
        shown = {42: "3", 42001: "3", 42002: "3", 43: "5", 43001: "6", 43002: "5"}
        assert _shown(browser) == shown
        labels = {
            run: window._plot_panel._custom_field_value(browser.get_dataset(run), column)
            for run in shown
        }
        assert labels == shown
        assert [trend._x_value(row, column) for row in trend._rows] == [3.0, 6.0]
    finally:
        window._clear_dirty()
        window.close()
