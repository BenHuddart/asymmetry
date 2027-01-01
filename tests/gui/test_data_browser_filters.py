"""The text filter and the column filters, over shown and collapsed groups."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.representation.group import PhaseSpec
from asymmetry.gui.panels import data_browser
from asymmetry.gui.panels.data_browser import DataBrowserPanel
from asymmetry.gui.widgets.group_header import GROUP_HEADER_ROLE
from tests.two_period_runs import two_period_run

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]

_TEMPERATURE = 2


def _panel() -> tuple[DataBrowserPanel, str]:
    """Runs 1 (5 K) and 2 (10 K) in a group, with run 3 (50 K) ungrouped."""
    panel = DataBrowserPanel()
    for run_number, temperature in ((1, 5.0), (2, 10.0), (3, 50.0)):
        panel.add_dataset(
            MuonDataset(
                time=np.arange(4.0),
                asymmetry=np.zeros(4),
                error=np.ones(4),
                metadata={
                    "run_number": run_number,
                    "title": f"EuO scan at {temperature:.0f} K",
                    "temperature": temperature,
                    "field": 0.0,
                },
            )
        )
    return panel, panel.create_data_group([1, 2], name="Cold")


def _shown(panel: DataBrowserPanel) -> list[str]:
    table = panel._table
    return [
        table.item(row, 0).text().strip()
        for row in range(table.rowCount())
        if not table.isRowHidden(row)
    ]


def _filter(panel: DataBrowserPanel, column: int, *values: str) -> None:
    panel._column_filters = {column: set(values)}
    panel._apply_row_visibility()


@pytest.mark.parametrize(
    ("value", "collapsed", "expanded"),
    [
        ("5.00", ["▸ Cold"], ["▾ Cold", "1"]),
        ("50.00", ["3"], ["3"]),
    ],
)
def test_collapsing_a_group_does_not_change_whether_it_matches(value, collapsed, expanded) -> None:
    panel, group_id = _panel()
    panel._toggle_group_collapsed(group_id)
    _filter(panel, _TEMPERATURE, value)
    assert _shown(panel) == collapsed

    panel._toggle_group_collapsed(group_id)
    assert _shown(panel) == expanded


def test_a_collapsed_group_matches_on_its_own_copy_of_a_shared_run() -> None:
    """A run's row in a second group carries a marker, which its filter value includes."""
    panel, _first = _panel()
    second = panel.create_data_group([1, 3], name="Mixed")
    copy_text = next(text for text in _shown(panel) if text.startswith("1 "))
    _filter(panel, 0, copy_text)
    assert _shown(panel) == ["▾ Mixed", copy_text]

    panel._toggle_group_collapsed(second)
    assert _shown(panel) == ["▸ Mixed"]


def test_the_filter_dialog_offers_the_values_of_collapsed_runs(monkeypatch) -> None:
    offered = []

    class _Dialog(data_browser.FilterDialog):
        def __init__(self, column_name, values, *args) -> None:
            super().__init__(column_name, values, *args)
            offered.append(values)

        def exec(self) -> int:
            return self.DialogCode.Rejected

    monkeypatch.setattr(data_browser, "FilterDialog", _Dialog)
    panel, group_id = _panel()
    panel._open_filter_dialog(_TEMPERATURE)
    panel._toggle_group_collapsed(group_id)
    panel._open_filter_dialog(_TEMPERATURE)
    assert offered[0] == offered[1] == ["10.00", "5.00", "50.00"]


def _type(panel: DataBrowserPanel, text: str) -> None:
    """Type *text* into an empty filter field and press Return."""
    field = panel._bar.filter_field
    field.clear()
    QTest.keyClicks(field, text)
    QTest.keyClick(field, Qt.Key.Key_Return)


def _count(panel: DataBrowserPanel) -> str:
    return panel._table.item(0, 0).data(GROUP_HEADER_ROLE).count


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("3", ["3"]),
        ("10 k", ["▾ Cold", "2"]),
        ("K EUO 50", ["3"]),
        ("euo", ["▾ Cold", "1", "2", "3"]),
        ("euo 7", []),
    ],
)
def test_the_text_filter_finds_every_word_in_the_run_number_or_title(text, shown) -> None:
    panel, _ = _panel()
    _type(panel, text)
    assert _shown(panel) == shown


def test_text_and_column_filters_must_both_match() -> None:
    panel, _ = _panel()
    _filter(panel, _TEMPERATURE, "5.00", "50.00")
    _type(panel, "euo 5")
    assert _shown(panel) == ["▾ Cold", "1", "3"]
    _type(panel, "euo 50")
    assert _shown(panel) == ["3"]


@pytest.mark.parametrize("collapse", [False, True])
def test_a_group_counts_its_matches_beside_its_size(collapse) -> None:
    panel, group_id = _panel()
    if collapse:
        panel._toggle_group_collapsed(group_id)
    assert _count(panel) == "2 runs"
    _type(panel, "10")
    assert _count(panel) == "1 of 2 runs"
    panel._toggle_group_collapsed(group_id)
    assert _count(panel) == "1 of 2 runs"
    panel._bar.clear_button.click()
    assert _count(panel) == "2 runs"


def test_the_footer_says_what_filters_the_table_and_clear_removes_it_all() -> None:
    panel, _ = _panel()
    hint = panel._footer.hint.text()
    assert panel._bar.clear_button.isHidden()

    _filter(panel, _TEMPERATURE, "5.00", "50.00")
    assert panel._footer.hint.text() == "Showing 2 of 3 runs, filtered by T (K)"
    _type(panel, "50")
    assert panel._footer.hint.text() == "Showing 1 of 3 runs, filtered by text, T (K)"
    assert not panel._bar.clear_button.isHidden()

    panel._bar.clear_button.click()
    assert panel._bar.filter_field.text() == ""
    assert panel._column_filters == {}
    assert _shown(panel) == ["▾ Cold", "1", "2", "3"]
    assert panel._footer.hint.text() == hint
    assert panel._bar.clear_button.isHidden()


def test_typing_filters_once_after_a_pause() -> None:
    panel, _ = _panel()
    filtered = []
    panel._bar.text_filter_changed.connect(lambda: filtered.append(_shown(panel)))
    QTest.keyClicks(panel._bar.filter_field, "euo 50")
    assert filtered == []
    QTest.qWait(2 * panel._bar._typing_pause.interval())
    assert filtered == [["3"]]


def test_a_filter_is_announced_only_if_it_changes_the_selection_in_view() -> None:
    panel, _ = _panel()
    panel.select_runs([3])
    announced = []
    panel.selection_changed.connect(lambda: announced.append(panel._get_selected_run_numbers()))

    _type(panel, "50")
    assert announced == []
    _type(panel, "10")
    assert announced == [[]]
    panel._bar.clear_button.click()
    assert announced == [[], [3]]


def test_the_text_filter_keeps_the_hidden_selection_but_is_not_saved() -> None:
    panel, _ = _panel()
    panel.select_runs([1, 3])
    _filter(panel, _TEMPERATURE, "5.00")
    _type(panel, "euo")
    state = panel.get_state()
    assert sorted(state["selected_run_numbers"]) == [1, 3]
    assert state["filters"] == {"2": ["5.00"]}

    _type(panel, "no such run")
    panel.restore_state(state)
    assert panel._bar.filter_field.text() == ""
    assert _shown(panel) == ["▾ Cold", "1"]


def test_filtering_leaves_group_membership_alone() -> None:
    panel, group_id = _panel()
    _type(panel, "50")
    assert panel._project_model.data_group(group_id).member_run_numbers == [1, 2]


def test_clearing_the_browser_drops_the_text_filter() -> None:
    panel, _ = _panel()
    _type(panel, "50")
    panel.clear()
    assert panel._bar.filter_field.text() == ""
    assert panel._bar.clear_button.isHidden()


def _add_phase(panel: DataBrowserPanel, group_id: str, *runs: int) -> str:
    spec = PhaseSpec(1, "Phase I", runs, None, {"lower": None, "upper": None}, None)
    (phase,) = panel._project_model.create_phase_groups(group_id, [spec])
    panel.sync_groups_from_project_model()
    return phase


def _header_counts(panel: DataBrowserPanel) -> dict[str, str]:
    table = panel._table
    headers = [
        table.item(row, 0).data(GROUP_HEADER_ROLE)
        for row in range(table.rowCount())
        if not table.isRowHidden(row)
    ]
    return {header.name: header.count for header in headers if header is not None}


@pytest.mark.parametrize("route", ["menu", "Delete"])
def test_removing_the_selection_keeps_its_hidden_runs(route) -> None:
    panel, _ = _panel()
    panel.select_runs([1, 3])
    _type(panel, "50")
    if route == "menu":
        menu = panel._create_table_context_menu()
        next(a for a in menu.actions() if a.text() == "Remove Entry").trigger()
    else:
        QTest.keyClick(panel._table, Qt.Key.Key_Delete)
    assert sorted(panel._datasets) == [1, 2]
    panel._clear_filters()
    assert panel._get_selected_run_numbers() == [1]


def test_actions_on_a_filtered_group_header_take_its_matching_runs() -> None:
    panel, group_id = _panel()
    panel._table.selectRow(0)
    announced = []
    panel.selection_changed.connect(lambda: announced.append(panel._get_selected_run_numbers()))
    _type(panel, "5")
    _type(panel, "10")
    assert announced == [[1], [2]]
    assert "Co-add Selected" not in [
        action.text() for action in panel._create_table_context_menu().actions()
    ]
    assert panel.get_group_member_run_numbers(group_id) == [1, 2]

    panel._remove_selected_entries()
    assert sorted(panel._datasets) == [1, 3]
    assert panel.get_group_member_run_numbers(group_id) == [1]


@pytest.mark.parametrize("header", [False, True])
def test_filtering_down_to_one_selected_run_switches_to_it(header) -> None:
    panel, _ = _panel()
    if header:
        panel._table.selectRow(0)
    else:
        panel.select_runs([1, 2])
    opened = []
    panel.dataset_selected.connect(opened.append)
    _type(panel, "10")
    assert opened == [2]


def test_a_hidden_group_header_is_not_the_selected_group() -> None:
    panel, group_id = _panel()
    panel._table.selectRow(0)
    _type(panel, "50")
    assert panel.get_selected_group_ids() == []
    assert not panel.is_single_group_selected()
    assert panel.get_state()["selected_group_ids"] == [group_id]


@pytest.mark.parametrize("collapse", [False, True])
@pytest.mark.parametrize("phases", [False, True])
def test_a_project_restores_a_selection_inside_a_group(phases, collapse) -> None:
    panel, group_id = _panel()
    header = _add_phase(panel, group_id, 1, 2) if phases else group_id
    panel.select_runs([2])
    assert panel._get_selected_run_numbers() == [2]
    if collapse:
        panel._toggle_group_collapsed(header)
    _type(panel, "50")
    state = panel.get_state()
    panel._clear_filters()
    panel._table.selectRow(0)
    panel.restore_state(state)
    if collapse:
        panel._toggle_group_collapsed(header)
    assert panel._get_selected_run_numbers() == [2]


def test_a_project_restores_a_selected_header_alone() -> None:
    panel, group_id = _panel()
    panel._table.selectRow(0)
    state = panel.get_state()
    panel.restore_state(state)
    assert panel.is_single_group_selected()
    assert panel.get_selected_group_ids() == [group_id]


def test_renaming_a_filtered_column_renames_it_below_the_table() -> None:
    panel, _ = _panel()
    column = panel.add_custom_column("Dose")
    _filter(panel, panel._table.columnCount() - 1, "")
    assert panel._footer.hint.text().endswith("filtered by Dose")
    panel.rename_extra_column(column.id, "Pressure")
    assert panel._footer.hint.text().endswith("filtered by Pressure")


@pytest.mark.parametrize("collapse", [False, True])
def test_grouped_periods_count_as_the_members_they_are(collapse) -> None:
    panel = DataBrowserPanel()
    panel.add_dataset(two_period_run(101))
    panel.select_periods([101], (1, 2))
    group_id = panel.create_data_group(panel._get_selected_run_numbers(), name="Both")
    if collapse:
        panel._toggle_group_collapsed(group_id)
    _type(panel, "101/")
    assert _header_counts(panel) == {"Both": "2 of 2 runs"}
    _type(panel, "101/1")
    assert _header_counts(panel) == {"Both": "1 of 2 runs"}


@pytest.mark.parametrize("collapse", [False, True])
def test_a_matching_period_row_keeps_the_phase_it_is_drawn_in(collapse) -> None:
    panel = DataBrowserPanel()
    for run_number in (101, 102):
        panel.add_dataset(two_period_run(run_number))
    series = panel.create_data_group([101, 102], name="Scan")
    phase = _add_phase(panel, series, 101)
    panel.select_periods([101], (1, 2))
    if collapse:
        panel._toggle_group_collapsed(phase)
    _type(panel, "101/1")
    assert _header_counts(panel) == {"Scan": "1 of 2 runs", "Phase I": "1 of 1 run"}


def test_a_matching_period_row_keeps_the_group_of_its_run() -> None:
    panel = DataBrowserPanel()
    for run_number in (101, 102):
        panel.add_dataset(two_period_run(run_number))
    panel.create_data_group([101, 102], name="Scan")
    panel.select_periods([101], (1, 2))
    panel.create_data_group(panel._get_selected_run_numbers(), name="Periods")
    _type(panel, "101/1")
    assert _header_counts(panel) == {"Scan": "1 of 2 runs", "Periods": "1 of 2 runs"}


@pytest.mark.parametrize("collapse", [False, True])
def test_a_header_does_not_stand_for_a_run_that_only_a_period_row_matches(collapse) -> None:
    panel = DataBrowserPanel()
    for run_number in (101, 102):
        panel.add_dataset(two_period_run(run_number))
    group_id = panel.create_data_group([101, 102], name="Scan")
    panel.select_periods([101], (1, 2))
    loaded = sorted(panel._datasets)
    if collapse:
        panel._toggle_group_collapsed(group_id)
    panel._table.selectRow(0)
    _type(panel, "101/1")
    assert _header_counts(panel) == {"Scan": "1 of 2 runs"}
    assert panel._get_selected_run_numbers() == []
    panel._remove_selected_entries()
    assert sorted(panel._datasets) == loaded

    _type(panel, "101")
    assert panel._get_selected_run_numbers() == [101]


def test_a_project_restores_the_selected_header_of_a_group_with_one_run_left() -> None:
    panel, group_id = _panel()
    panel.select_runs([2])
    panel._remove_selected_entries()
    panel._table.selectRow(0)

    reopened = DataBrowserPanel()
    for dataset in panel._datasets.values():
        reopened.add_dataset(dataset)
    reopened.restore_state(panel.get_state())
    reopened.set_project_model(panel._project_model)  # bound after the state, as on project load
    assert reopened.get_selected_group_ids() == [group_id]
