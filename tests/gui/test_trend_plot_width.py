"""The width that the Parameters panel reserves for its trend plots."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication

from asymmetry.gui.panels.fit_parameters_panel import FitParametersPanel

pytestmark = [pytest.mark.gui, pytest.mark.styled]


def test_plot_area_reserves_room_when_empty_and_grows_with_a_wider_card(qapp: QApplication) -> None:
    panel = FitParametersPanel()
    panel.show()
    empty = panel.minimumSizeHint().width()
    rows = [
        {
            "run_number": 2001 + i,
            "run_label": str(2001 + i),
            "field": 10.0 * i,
            "temperature": 5.0,
            "values": {"Lambda": 0.2 + 0.1 * i},
            "errors": {"Lambda": 0.01},
        }
        for i in range(3)
    ]
    panel.load_representation_series([("scan", "Scan", rows)], select_id="scan")
    qapp.processEvents()
    assert panel.minimumSizeHint().width() == empty

    panel._card_stack.cards()[0].setMinimumWidth(empty + 100)
    qapp.processEvents()
    assert panel.minimumSizeHint().width() > empty + 100
