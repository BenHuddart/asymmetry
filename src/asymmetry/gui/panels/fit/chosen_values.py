"""Which of the fit form's values the Global Fit Wizard may read as the user's choice."""

from __future__ import annotations

from PySide6.QtWidgets import QTableWidget

from asymmetry.core.fitting.applied_field import precession_field_names
from asymmetry.core.fitting.composite import CompositeModel

from .tab_base import SEEDED, _iter_named_parameter_rows, _value_provenance


def chosen_values(
    table: QTableWidget, model: CompositeModel, parsed: dict[str, object]
) -> dict[str, float]:
    """The parsed values, less precession fields that the form filled in itself.

    An entered precession field picks which of the run's lines to fit. The form's
    own number is the recorded field or a default, which picks nothing.
    """
    fields = precession_field_names(model)
    unchosen = {
        name
        for row, name in _iter_named_parameter_rows(table)
        if name in fields
        and parsed["types"][name] != "Fixed"
        and _value_provenance(table.item(row, 1)) == SEEDED
    }
    return {name: value for name, value in parsed["values"].items() if name not in unchosen}
