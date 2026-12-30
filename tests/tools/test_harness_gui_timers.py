"""Delayed GUI slots avoid the form whose errors PySide does not report."""

import pytest

from tests._harness import _load_harness


@pytest.mark.parametrize(
    "source,violates",
    [
        ("QTimer.singleShot(0, self, self.refresh)", True),
        ("QTimer.singleShot(\n    0,\n    window,\n    partial(window.open, path),\n)", True),
        ("QTimer.singleShot(timeout_ms, loop.quit)", False),
        ("call_soon(self, refresh)", False),
    ],
)
def test_context_single_shots_are_reported(tmp_path, source, violates):
    path = tmp_path / "window.py"
    path.write_text(source + "\n", encoding="utf-8")
    check = _load_harness()._load_rule_module("harness_gui_timers").find_context_single_shots
    assert bool(check([path])) is violates
