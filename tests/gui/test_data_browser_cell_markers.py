"""Markers the data browser adds to the Run and T (K) cells."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtGui import QColor

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.gui.panels.data_browser import (
    _SUSPECT_TEMPERATURE_FOREGROUND,
    _SUSPECT_TEMPERATURE_MARKER,
    DataBrowserPanel,
)

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]


def _dataset(run_number: int) -> MuonDataset:
    return MuonDataset(
        time=np.arange(4.0),
        asymmetry=np.zeros(4),
        error=np.ones(4),
        metadata={"run_number": run_number, "temperature": 10.0, "field": 100.0},
    )


def _suspect_furnace_dataset(run_number: int, celsius_value: float) -> MuonDataset:
    """A furnace run the loader flagged as a suspected °C-stored-as-Kelvin point."""
    ds = _dataset(run_number)
    ds.metadata["temperature"] = celsius_value
    ds.metadata["temperature_unit_suspect"] = True
    ds.metadata["temperature_unit_suspect_reason"] = (
        f"EMU temperature {celsius_value:.1f} exceeds the 320 K cryostat ceiling "
        "with no logged sample thermometer; may be a Celsius value."
    )
    return ds


def test_furnace_temperature_suspect_is_flagged_in_browser() -> None:
    """A suspected °C/K furnace run gets the amber ⚠ marker, tint, and a tooltip
    that spells out the conversion and points away from the from-log toggle."""
    panel = DataBrowserPanel()
    panel.add_dataset(_suspect_furnace_dataset(1, 350.0))
    panel.add_dataset(_dataset(2))  # ordinary run: no flag

    suspect_item = panel._table.item(0, 2)
    assert suspect_item is not None
    # Marker is present and the displayed value still reads the unconverted number.
    assert suspect_item.text() == f"350.00{_SUSPECT_TEMPERATURE_MARKER}"
    assert QColor(suspect_item.foreground().color()) == _SUSPECT_TEMPERATURE_FOREGROUND
    tip = suspect_item.toolTip()
    assert "mislabelled" in tip
    # Conversion is spelled out (350 °C → 623.15 K) and the toggle is addressed.
    assert "623.15 K" in tip
    assert "Use temperature from log" in tip

    # Ordinary run is untouched: no marker, no warning tooltip.
    plain_item = panel._table.item(1, 2)
    assert plain_item is not None
    assert _SUSPECT_TEMPERATURE_MARKER not in plain_item.text()
    assert plain_item.toolTip() == ""
    panel.close()


def test_cell_markers_keep_numeric_sort() -> None:
    """The ⊗ and ⚠ text suffixes must not break numeric ordering of Run and T."""
    panel = DataBrowserPanel()
    # 1000 sorts before 200 alphabetically, and so would a marked value read as 0.
    suspect = _suspect_furnace_dataset(2, 1000.0)
    suspect.metadata["grouping_overrides"] = {"alpha": 1.0}
    plain = _dataset(1)
    plain.metadata["temperature"] = 200.0
    panel.add_dataset(plain)
    panel.add_dataset(suspect)

    assert panel._table.item(1, 0).text() == "2 ⊗"
    for column in (0, 2):
        assert panel._table.item(0, column) < panel._table.item(1, column)
    panel.close()
