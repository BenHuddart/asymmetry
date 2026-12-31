"""Read and write the Min and Max cells of the Batch tab's parameter tables."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QTableWidget

#: Bound columns in the classification and grouped-physics tables.
_COL_MIN = 3
_COL_MAX = 4

#: Characters a bound column shows; 7 is the least that shows "-inf".
_BOUNDS_COL_CHARS = 7


def _read_bounds_cells(
    table: QTableWidget, row: int, *, min_column: int = _COL_MIN
) -> tuple[float, float]:
    """Read one row's Min/Max cells as floats, unbounded where they do not parse.

    A half-typed or blank limit is a real "no bound" case mid-edit, so it reads
    as ±inf rather than refusing the fit.
    """
    bounds: list[float] = []
    for column, unbounded in ((min_column, -float("inf")), (min_column + 1, float("inf"))):
        item = table.item(row, column)
        try:
            bounds.append(float(item.text()))
        except (AttributeError, ValueError):
            bounds.append(unbounded)
    return bounds[0], bounds[1]


def _write_bounds_cells(
    table: QTableWidget, row: int, minimum: float, maximum: float, *, min_column: int = _COL_MIN
) -> None:
    """Write a fitted parameter's limits into one row's Min/Max cells."""
    for column, value, open_text in (
        (min_column, minimum, "-inf"),
        (min_column + 1, maximum, "inf"),
    ):
        text = open_text if not np.isfinite(value) else f"{float(value):g}"
        table.item(row, column).setText(text)


def _joined_bounds_text(table: QTableWidget, row: int, *, min_column: int = _COL_MIN) -> str:
    """One row's Min/Max cells as the ``"<min>, <max>"`` string state is kept in.

    The saved project shape and the carried row state describe limits as one
    string — shared with :class:`FitParameterTable`'s own state — so the split
    into two cells stops at the table.
    """
    cells = [table.item(row, column) for column in (min_column, min_column + 1)]
    minimum = cells[0].text() if cells[0] is not None else "-inf"
    maximum = cells[1].text() if cells[1] is not None else "inf"
    return f"{minimum}, {maximum}"
