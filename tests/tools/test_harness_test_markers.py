"""The structural rule that keeps the application stylesheet on layout and style tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.harness_test_markers import (
    STYLED_OVERSIZED_MODULES,
    find_unstyled_geometry_violations,
    unstyled_geometry_tests,
)


def _flagged(source: str) -> list[str]:
    return [test.name for test in unstyled_geometry_tests(source)]


def test_layout_reads_are_found_directly_and_through_helpers() -> None:
    source = """
def _gap(panel):
    return _edge(panel)

def _edge(panel):
    return panel.geometry()

def test_direct(panel):
    assert panel.sizeHint().isValid()

def test_through_two_helpers(panel):
    assert _gap(panel)

def test_state_only(panel):
    assert panel.isChecked()

class TestPanel:
    def _measure(self, panel):
        return panel.height()

    def test_method(self, panel):
        assert self._measure(panel)
"""
    assert sorted(_flagged(source)) == ["test_direct", "test_method", "test_through_two_helpers"]


@pytest.mark.parametrize(
    "marked",
    [
        "pytestmark = [pytest.mark.gui, pytest.mark.styled]\ndef test_a(w): w.width()",
        "@pytest.mark.styled\ndef test_a(w): w.width()",
        "@pytest.mark.styled\nclass TestA:\n    def test_a(self, w): w.width()",
    ],
)
def test_the_marker_is_accepted_at_every_scope(marked: str) -> None:
    assert _flagged(marked) == []


def test_only_gui_tests_need_the_stylesheet(tmp_path: Path) -> None:
    for layer in ("gui", "core"):
        (tmp_path / layer).mkdir()
        (tmp_path / layer / "test_a.py").write_text("def test_a(w):\n    w.width()\n")

    failures = find_unstyled_geometry_violations(tmp_path)

    assert [(f.path.parent.name, f.line) for f in failures] == [("gui", 1)]


def test_current_gui_tests_are_marked() -> None:
    assert find_unstyled_geometry_violations() == []


@pytest.mark.parametrize("name", sorted(STYLED_OVERSIZED_MODULES))
def test_only_oversized_modules_are_styled_by_name(name: str) -> None:
    source = (Path(__file__).parents[1] / "gui" / name).read_text(encoding="utf-8")
    assert len(source.splitlines()) >= 1000
