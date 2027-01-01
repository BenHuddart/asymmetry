"""The rule that every test file belongs to the subpackage of the layer it exercises."""

from __future__ import annotations

from pathlib import Path

try:
    from harness_checks import HarnessFailure
except ImportError:
    from tools.harness_checks import HarnessFailure

TESTS_ROOT = Path(__file__).resolve().parents[1] / "tests"

SUBPACKAGES = frozenset(
    {
        "core",
        "docs",
        "figure_export",
        "gui",
        "integration",
        "io",
        "negmu",
        "project",
        "tools",
    }
)


def find_test_placement_violations(tests_root: Path = TESTS_ROOT) -> list[HarnessFailure]:
    """Return `test_*.py` files that live outside a sanctioned tests/ subpackage."""
    message = (
        "Test file is not under a sanctioned tests/ subpackage. "
        "Place test files under a sanctioned tests/ subpackage (see tests/README.md)."
    )
    return [
        HarnessFailure(path, 0, message)
        for path in sorted(tests_root.rglob("test_*.py"))
        if path.parent == tests_root or path.relative_to(tests_root).parts[0] not in SUBPACKAGES
    ]
