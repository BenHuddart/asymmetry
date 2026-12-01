"""Translate between internal histogram indices and displayed file bin numbers."""

from __future__ import annotations

from typing import Any, Literal


def bin_index_base(grouping: dict[str, Any]) -> Literal[0, 1]:
    """Read the display base, defaulting to zero for legacy grouping metadata."""
    try:
        return 1 if int(grouping.get("bin_index_base", 0)) == 1 else 0
    except (TypeError, ValueError, OverflowError):
        return 0


def display_bin_number(bin_index: int, base: int) -> int:
    """Label a zero-based histogram index using the file's display base."""
    return bin_index + base


def internal_bin_index(bin_number: int, base: int) -> int:
    """Convert a displayed file bin number to a zero-based index."""
    return bin_number - base
