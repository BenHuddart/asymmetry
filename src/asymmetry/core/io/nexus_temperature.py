"""Decode NeXus temperature readings with their acquisition authority."""

from math import isfinite

import numpy as np

from asymmetry.core.io.physical_units import nexus_physical_unit, nexus_quantity


def read_sample_temperature(sample, read_float, read_text) -> tuple[float, str, float | None]:
    """Return the legacy display value, declared units and a verified header setpoint."""
    node = sample.get("temperature") if hasattr(sample, "get") else None
    if node is None:
        return 0.0, "", None
    raw = node[()] if hasattr(node, "dtype") else node
    raw_units = node.attrs.get("units", "") if hasattr(node, "attrs") else ""
    units = read_text(raw_units)
    parsed = read_float(raw, default=None)
    displayed = float(nexus_quantity(0.0 if parsed is None else parsed, raw_units, "temperature"))
    scalar = not isinstance(raw, np.ndarray) or raw.size == 1
    setpoint = (
        displayed
        if parsed is not None
        and scalar
        and nexus_physical_unit(raw_units, "temperature") is not None
        and isfinite(displayed)
        and displayed > 0
        else None
    )
    return displayed, units, setpoint
