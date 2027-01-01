"""Stacking of fitted components for plots and exports."""

from __future__ import annotations

import numpy as np

from asymmetry.core.fitting.component_stack import stack_components

X = np.linspace(0.0, 1.0, 5)


def test_backgrounds_lie_below_flat_then_small_curves() -> None:
    steep, shallow, small, constant = 10 * X, 1 + 0.1 * X, np.full(5, 0.5), np.full(5, 9.0)
    large = np.full(5, 2.0)
    bands = stack_components(
        [
            ("Linear", steep),
            ("Flat", shallow),
            ("Large", large),
            ("Small", small),
            ("Constant", constant),
        ]
    )
    assert [band.name for band in bands] == ["Constant", "Small", "Large", "Flat", "Linear"]
    np.testing.assert_array_equal(bands[0].lower, 0.0)
    for below, above in zip(bands, bands[1:], strict=False):
        np.testing.assert_array_equal(above.lower, below.upper)
    np.testing.assert_allclose(bands[-1].upper, steep + shallow + small + constant + large)


def test_equal_components_keep_their_order_and_negative_values_add_nothing() -> None:
    bands = stack_components([("b", -X), ("a", -X)])
    assert [band.name for band in bands] == ["b", "a"]
    np.testing.assert_array_equal([band.upper for band in bands], 0.0)


def test_undefined_points_do_not_decide_the_order() -> None:
    gap = np.where(X > 0.5, np.nan, 1.0)
    bands = stack_components([("Linear", X), ("Gap", gap), ("Empty", np.full(5, np.nan))])
    assert [band.name for band in bands] == ["Empty", "Gap", "Linear"]
    assert stack_components([]) == []
