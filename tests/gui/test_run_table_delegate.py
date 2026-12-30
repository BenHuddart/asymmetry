"""The Data Browser's row painter."""

from __future__ import annotations

import pytest

from asymmetry.gui.panels.data_browser import DataBrowserPanel
from asymmetry.gui.widgets.run_table_delegate import RowHighlightDelegate

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]


def test_delegate_paints_the_whole_table():
    assert isinstance(DataBrowserPanel()._table.itemDelegate(), RowHighlightDelegate)
