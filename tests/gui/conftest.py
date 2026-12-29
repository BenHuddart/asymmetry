from __future__ import annotations

import pytest

from tools.harness_test_markers import STYLED_OVERSIZED_MODULES


def pytest_itemcollected(item: pytest.Item) -> None:
    if item.path.name in STYLED_OVERSIZED_MODULES:
        item.add_marker(pytest.mark.styled)
