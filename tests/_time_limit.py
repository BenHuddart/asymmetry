"""``--time-limit SECONDS``: fail a passing test whose body ran longer than its limit.

The limit covers the test body, not its fixtures: a shared fixture is charged to whichever
test runs first. ``@pytest.mark.time_limit(seconds)`` replaces the general limit for one test.
Without the option nothing is enforced, because a duration means little on a busy machine.
"""

from __future__ import annotations

from collections.abc import Generator

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--time-limit",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Fail tests that pass but run for longer than this, unless marked time_limit.",
    )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    limit = item.config.getoption("--time-limit")
    if limit is None or report.when != "call" or not report.passed:
        return report
    marker = item.get_closest_marker("time_limit")
    if marker is not None:
        (limit,) = marker.args
    if call.duration > limit:
        report.outcome = "failed"
        report.longrepr = (
            f"The test passed but took {call.duration:.1f} s; its limit is {limit:g} s. "
            'Make it cheaper, or see "Time budget" in tests/README.md.'
        )
    return report
