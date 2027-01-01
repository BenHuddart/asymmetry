"""Column filters over collapsed groups, whose runs have no rows in the table."""

from __future__ import annotations

import numpy as np
import pytest

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.gui.panels import data_browser
from asymmetry.gui.panels.data_browser import DataBrowserPanel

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
                metadata={"run_number": run_number, "temperature": temperature, "field": 0.0},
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
