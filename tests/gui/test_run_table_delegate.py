"""The Data Browser's row painter."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.gui.panels.data_browser import DataBrowserPanel
from asymmetry.gui.widgets.run_table_delegate import TITLE_COLUMN, RowHighlightDelegate

pytestmark = [pytest.mark.gui, pytest.mark.styled, pytest.mark.usefixtures("qapp")]


def test_delegate_paints_the_whole_table():
    assert isinstance(DataBrowserPanel()._table.itemDelegate(), RowHighlightDelegate)


def _title_cell(comment: str, title: str, *, selected: bool = False):
    """Paint the Title cell of a run in a column too narrow for *title*."""
    panel = DataBrowserPanel()
    time = np.linspace(0.0, 1.0, 8)
    metadata = {"run_number": 101, "title": title, "comment": comment}
    panel.add_dataset(MuonDataset(time, np.zeros(8), np.full(8, 0.1), metadata))
    table = panel._table
    table.setColumnWidth(TITLE_COLUMN, 140)
    panel.resize(600, 300)
    index = next(
        table.model().index(row, TITLE_COLUMN)
        for row in range(table.rowCount())
        if table.item(row, TITLE_COLUMN).text() == title
    )
    if selected:
        table.selectRow(index.row())
    return table.viewport().grab(table.visualRect(index)).toImage()


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("comment", ["", "a note"])
def test_a_long_title_keeps_the_end_that_tells_runs_apart(comment, selected):
    shared = "Powder sample in a silver holder, zero-field cooled, "
    cold = _title_cell(comment, shared + "T = 5 K", selected=selected)
    assert cold != _title_cell(comment, shared + "T = 80 K", selected=selected)


def test_a_long_second_line_keeps_its_start():
    shared = "after the cryostat refill and the change of collimator, "
    assert _title_cell(shared + "one", "ZF") == _title_cell(shared + "two", "ZF")


def test_a_degraded_run_shows_its_whole_title_and_its_origin_on_hover():
    panel = DataBrowserPanel()
    title = "Powder sample in a silver holder, zero-field cooled, T = 5 K"
    metadata = {
        "run_number": 101,
        "title": title,
        "degraded": {"factor": 4, "source_run_label": "100", "seed": 7},
    }
    time = np.linspace(0.0, 1.0, 8)
    panel.add_dataset(MuonDataset(time, np.zeros(8), np.full(8, 0.1), metadata))
    (item,) = panel._table.findItems(title, Qt.MatchFlag.MatchExactly)
    assert title in item.toolTip()
    assert "Degraded ×4 from run 100" in item.toolTip()
