"""Recorded fields and comparison tolerances for desktop run metadata."""

import math

import numpy as np

from asymmetry.core.data.dataset import UNRECORDED_FIELD_SOURCE, MuonDataset
from asymmetry.core.fourier.spectrum import reference_field_gauss

_TEMPERATURE_ABS_TOL_K = 5e-3
_TEMPERATURE_REL_TOL = 2e-3
_FIELD_ABS_TOL_G = 1e-3
_FIELD_REL_TOL = 1e-4


def is_effectively_constant(values: list[float], *, abs_tol: float, rel_tol: float) -> bool:
    """Compare the span of finite readbacks against the tolerance at their median."""
    if not values:
        return False
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)):
        return False

    center = float(np.median(arr))
    span = float(np.max(arr) - np.min(arr))
    tolerance = max(abs_tol, rel_tol * max(abs(center), 1.0))
    return span <= tolerance


def temperatures_are_effectively_constant(temperatures_k: list[float]) -> bool:
    """Allow for the scatter of a sample thermometer at one setpoint."""
    return is_effectively_constant(
        temperatures_k, abs_tol=_TEMPERATURE_ABS_TOL_K, rel_tol=_TEMPERATURE_REL_TOL
    )


def fields_are_effectively_constant(fields_gauss: list[float]) -> bool:
    """Use the same field tolerance for grouping and carried fit seeds."""
    return is_effectively_constant(fields_gauss, abs_tol=_FIELD_ABS_TOL_G, rel_tol=_FIELD_REL_TOL)


def recorded_field_gauss(dataset: MuonDataset | None) -> float | None:
    """Return a finite recorded field, including measured zero."""
    if dataset is None:
        return None
    run = dataset.run
    run_source = run.metadata.get("field_source") if run is not None else None
    if dataset.metadata.get("field_source", run_source) == UNRECORDED_FIELD_SOURCE:
        return None
    value = reference_field_gauss(run, dataset)
    return value if value is not None and math.isfinite(value) else None
