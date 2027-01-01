"""The text filter and the column filters, over shown and collapsed groups."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.gui.panels import data_browser
from asymmetry.gui.panels.data_browser import DataBrowserPanel
from asymmetry.gui.widgets.group_header import GROUP_HEADER_ROLE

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
