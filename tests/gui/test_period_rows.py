"""Red and Green rows of two-period runs in the Data Browser."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtTest import QTest

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.io.periods import combine_mapped_periods
from asymmetry.core.representation import RepresentationType
from asymmetry.core.representation.base import FitSlot
from asymmetry.core.representation.group import PhaseSpec
from asymmetry.gui.panels.data_browser import DataBrowserPanel
from asymmetry.gui.widgets.run_table_delegate import (
    PERIOD_CHIP_ROLE,
    PERIOD_ROLE,
    PERIODS_SHOWN_ROLE,
)
from tests.two_period_runs import multi_period_runs, two_period_run

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]


def _panel(*runs: int) -> DataBrowserPanel:
    panel = DataBrowserPanel()
    for run in runs:
        panel.add_dataset(two_period_run(run))
    return panel


def _labels(panel) -> list[str]:
    return [panel._table.item(row, 0).text() for row in range(panel._table.rowCount())]


def _menu(panel, *runs: int) -> dict:
    panel.select_runs(runs)
    return {action.text(): action for action in panel._create_table_context_menu().actions()}


def _selected_labels(panel) -> list[str]:
    return [dataset.run_label for dataset in panel.get_selected_datasets()]


def _click_chevron(panel, row: int) -> None:
    fm = QFontMetrics(panel._table.font())
    item = panel._table.item(row, 0)
    x = panel._table.columnViewportPosition(0) + panel._row_delegate.chevron_left(item.text(), fm)
    y = panel._table.rowViewportPosition(row) + panel._table.rowHeight(row) // 2
    QTest.mouseClick(
        panel._table.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(x + fm.height() // 2, y)
    )


@pytest.mark.styled
def test_chevron_shows_and_hides_the_periods_without_selecting():
    panel = _panel(101, 102)
    assert _labels(panel) == ["101", "102"]
    assert panel._table.item(0, 0).data(PERIODS_SHOWN_ROLE) is False

    _click_chevron(panel, 0)
    assert [label.strip() for label in _labels(panel)] == ["101", "101/1", "101/2", "102"]
    assert [panel._table.item(row, 0).data(PERIOD_CHIP_ROLE) for row in range(4)] == [
        None,
        "red",
        "green",
        None,
    ]
    assert panel._table.item(0, 1).data(PERIOD_ROLE) == "2 periods · Red active"
    assert panel._table.item(2, 1).data(PERIOD_ROLE) == "Green period"
    assert panel.get_selected_datasets() == []

    _click_chevron(panel, 0)
    assert _labels(panel) == ["101", "102"]


def test_only_two_period_runs_offer_period_rows():
    panel = _panel(101)
    for dataset in multi_period_runs(77, periods=3):
        panel.add_dataset(dataset)
    curve = MuonDataset(np.arange(3.0), np.zeros(3), np.ones(3), metadata={"run_number": 5})
    panel.add_dataset(curve)

    shown = {
        panel._table.item(row, 0).text(): panel._table.item(row, 0).data(PERIODS_SHOWN_ROLE)
        for row in range(panel._table.rowCount())
    }
    assert shown == {"101": False, "77/1": None, "77/2": None, "77/3": None, "5": None}
    assert "Select Both Periods" not in _menu(panel, 5)


def test_menu_selects_periods_across_visible_runs():
    panel = _panel(101, 102, 103)
    _menu(panel, 102)["Select Both Periods"].trigger()
    assert _selected_labels(panel) == ["102/1", "102/2"]

    panel._column_filters[0] = {"101", "102", "101/2", "102/2"}
    panel._apply_row_visibility()
    _menu(panel, 102002)["Select Green in All Runs"].trigger()
    assert _selected_labels(panel) == ["101/2", "102/2"]


def test_period_rows_never_take_a_number_in_use():
    panel = _panel(90)
    held = two_period_run(90001)
    panel.add_dataset(held)
    panel.select_periods([90, 90001], (1, 2))

    datasets = panel.get_selected_datasets()
    assert [dataset.run_label for dataset in datasets] == ["90/1", "90/2", "90001/1", "90001/2"]
    assert len({dataset.run_number for dataset in panel.get_all_datasets()}) == 6
    assert panel.get_dataset(90001) is held


def test_mapped_sets_keep_the_acquired_periods():
    panel = DataBrowserPanel()
    acquired = multi_period_runs(77, periods=4)
    mapped = combine_mapped_periods(
        acquired, {1: "red", 2: "red", 3: "green", 4: "ignore"}, source_run_number=77
    )
    for dataset in (*acquired, mapped):
        panel.add_dataset(dataset)
    panel.select_periods([77], (1, 2))

    assert _selected_labels(panel) == ["77/Red", "77/Green"]
    assert [panel.get_dataset(ds.run_number) for ds in acquired] == acquired


def test_cutting_a_period_again_restores_its_number():
    panel = _panel(101)
    panel.select_periods([101], (2,))
    panel._remove_selected_entries()
    assert sorted(panel._datasets) == [101, 101001]

    panel.select_periods([101], (2,))
    assert [dataset.run_number for dataset in panel.get_selected_datasets()] == [101002]


def test_removing_a_run_removes_its_periods():
    panel = _panel(101, 102)
    panel.select_periods([101, 102], (1, 2))
    panel.select_runs([101])
    panel._remove_selected_entries()
    assert sorted(panel._datasets) == [102, 102001, 102002]


def test_a_grouped_period_also_stays_under_its_run():
    panel = _panel(101, 102)
    panel.select_periods([101, 102], (1,))
    group = panel.create_data_group([101001, 102001], name="Red")
    labels = [label.strip() for label in _labels(panel)]
    assert labels[1:] == ["101/1", "102/1", "101", "101/1", "101/2", "102", "102/1", "102/2"]
    assert panel.get_group_member_run_numbers(group) == [101001, 102001]

    panel._table.selectAll()
    assert len(panel.get_selected_datasets()) == 6


def test_periods_of_a_grouped_run_follow_it():
    panel = _panel(101, 102, 103)
    group = panel.create_data_group([101, 102], name="Group")
    panel.select_periods([101], (1, 2))
    labels = [label.strip() for label in _labels(panel)][1:]
    assert labels == ["101", "101/1", "101/2", "102", "103"]
    assert panel.get_group_member_run_numbers(group) == [101, 102]

    panel._toggle_group_collapsed(group)
    assert _labels(panel)[1:] == ["103"]


def test_separating_a_combination_brings_the_period_rows_back():
    panel = _panel(101, 102)
    panel.select_periods([101, 102], (2,))
    combined = panel.add_combined_dataset([101002, 102002], combined_run_number=-1)
    assert panel._table.item(panel._table.rowCount() - 1, 0).data(PERIOD_CHIP_ROLE) is None
    panel.select_runs([combined])
    panel._separate_combined()
    assert _selected_labels(panel) == ["101/2", "102/2"]
    assert [label.strip() for label in _labels(panel)][:3] == ["101", "101/1", "101/2"]


def test_a_cancelled_reduction_adds_nothing():
    panel = _panel(101)
    panel.set_period_entry_builder(lambda requests: None)
    panel.select_periods([101], (1, 2))
    assert _labels(panel) == ["101"]
    assert panel._reserved_run_numbers == set()


def test_logbook_lists_shown_periods_after_their_run():
    panel = _panel(101, 102)
    panel.select_periods([102], (1, 2))
    text, count = panel.render_logbook_tsv()
    assert count == 4
    assert [line.split("\t")[0] for line in text.splitlines()][-4:] == [
        "101",
        "102",
        "102/1",
        "102/2",
    ]


def test_loading_order_ignores_period_numbers():
    panel = _panel(101)
    panel.select_periods([101], (1, 2))
    panel.add_dataset(two_period_run(102))
    assert panel.sort_by_run_number_if_unordered() is False


@pytest.mark.styled
def test_period_rows_show_their_whole_run_label():
    panel = _panel(103287)
    panel.select_periods([103287], (1,))
    table = panel._table
    fm = table.fontMetrics()
    label = table.item(2, 0).text()
    # Pointer, chevron and chip precede the label; the style sheet pads it on both sides.
    assert table.columnWidth(0) >= fm.horizontalAdvance(label) + 3 * fm.height() + 8


def _fit(panel, run_number):
    slot = FitSlot(result={"success": True, "chi_squared": 1.0})
    time = panel._project_model.ensure_dataset(run_number).ensure(
        RepresentationType.TIME_FB_ASYMMETRY
    )
    time.set_fit_for(None, slot)


def test_combining_runs_sets_their_period_rows_aside_until_separated():
    panel = _panel(101, 102, 103)
    panel.select_periods([101, 102, 103], (1, 2))
    combined = panel.add_combined_dataset([101, 102], combined_run_number=-1)
    assert [label.strip() for label in _labels(panel)][1:] == ["103", "103/1", "103/2"]
    assert panel.render_logbook_tsv()[1] == 4

    panel.select_runs([combined])
    panel._separate_combined()
    panel.select_periods([101, 102], (1, 2))
    assert _selected_labels(panel) == ["101/1", "101/2", "102/1", "102/2"]


def test_removing_a_combination_removes_the_period_rows_it_set_aside():
    panel = _panel(101, 102, 103)
    panel.select_periods([101, 102, 103], (1, 2))
    panel.select_runs([panel.add_combined_dataset([101, 102], combined_run_number=-1)])
    panel._remove_selected_entries()
    assert sorted(panel._datasets) == [103, 103001, 103002]


def test_a_loaded_run_takes_its_number_from_an_unused_period_row():
    panel = _panel(42)
    panel.select_periods([42], (1, 2))
    real = two_period_run(42001)
    real.run.source_file = "real.nxs"
    row = panel.get_dataset(42001)

    assert panel.release_period_numbers([real]) == {42001: row}
    panel.add_dataset(real)
    assert panel.get_dataset(42001) is real
    assert row.run_number == row.run.run_number == 90001
    assert panel.get_dataset(90001) is row
    assert [label.strip() for label in _labels(panel)] == ["42", "42/1", "42/2", "42001"]


@pytest.mark.parametrize("use", [_fit, lambda panel, run: panel.create_data_group([run, 42002])])
def test_a_period_row_in_use_keeps_its_number(use):
    panel = _panel(42)
    panel.select_periods([42], (1, 2))
    use(panel, 42001)
    real = two_period_run(42001)
    real.run.source_file = "real.nxs"

    assert panel.release_period_numbers([real]) == {}
    assert "as period row 42/1" in panel.source_collision([real])


def test_collapsing_a_phase_keeps_a_selected_period_of_its_run():
    panel = _panel(101, 102)
    series = panel.create_data_group([101, 102], name="Scan")
    spec = PhaseSpec(1, "Phase I", (101,), None, {"lower": None, "upper": None}, None)
    (phase,) = panel._project_model.create_phase_groups(series, [spec])
    panel.sync_groups_from_project_model()
    panel.select_periods([101], (2,))
    assert _selected_labels(panel) == ["101/2"]
    for header in (phase, series):
        panel._toggle_group_collapsed(header)
        assert _selected_labels(panel) == []
        panel._toggle_group_collapsed(header)
        assert _selected_labels(panel) == ["101/2"]
