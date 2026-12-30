"""Structural check for delayed GUI slots whose errors PySide does not report."""

import ast
from collections.abc import Iterable
from pathlib import Path

from harness_checks import HarnessFailure


def find_context_single_shots(paths: Iterable[Path]) -> list[HarnessFailure]:
    """Return ``QTimer.singleShot(ms, context, slot)`` calls."""
    return [
        HarnessFailure(
            path,
            node.lineno,
            "`QTimer.singleShot(ms, context, slot)` hides slot errors from the crash log before "
            "PySide6 6.12. Use `asymmetry.gui.utils.call_soon.call_soon`.",
        )
        for path in paths
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "singleShot"
        and len(node.args) > 2
    ]
