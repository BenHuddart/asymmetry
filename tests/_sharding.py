"""``--shard K/N``: split a selection across CI runners by whole test file.

Every runner computes the same assignment from the checkout, so shards are disjoint
and cover the selection. Files outside the shard are skipped before import, and each
module's expensive fixtures are built on one runner.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import mean

import pytest

WEIGHTS_PATH = Path(__file__).with_name("shard_weights.json")


def assign_files(files: Iterable[str], seconds: Mapping[str, float], count: int) -> dict[str, int]:
    """Map each file to a shard ``1..count``, longest first onto the lightest shard.

    A file without a recorded duration gets the mean, so new files spread out.
    """
    unmeasured = mean(seconds.values()) if seconds else 1.0
    weights = {file: seconds.get(file, unmeasured) for file in files}
    loads = [0.0] * count
    assignment = {}
    for file in sorted(weights, key=lambda file: (-weights[file], file)):
        lightest = loads.index(min(loads))
        loads[lightest] += weights[file]
        assignment[file] = lightest + 1
    return assignment


def parse_shard(value: str) -> tuple[int, int]:
    try:
        index, count = (int(part) for part in value.split("/"))
    except ValueError as exc:
        raise pytest.UsageError(f"--shard must be K/N (e.g. 1/3), got {value!r}") from exc
    if not 1 <= index <= count:
        raise pytest.UsageError(f"--shard K/N requires 1 <= K <= N, got {value!r}")
    return index, count


class FileShard:
    """Keep the test files assigned to one shard."""

    def __init__(self, root: Path, index: int, assignment: Mapping[str, int]) -> None:
        self.root = root
        self.index = index
        self.assignment = assignment

    def _is_elsewhere(self, path: Path) -> bool:
        file = path.relative_to(self.root).as_posix()
        return self.assignment.get(file, self.index) != self.index

    def pytest_ignore_collect(self, collection_path: Path) -> bool | None:
        return True if self._is_elsewhere(collection_path) else None

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: pytest.Config, items: list[pytest.Item]):
        """Drop explicitly named files too; pytest never offers those to the ignore hook."""
        elsewhere = [item for item in items if self._is_elsewhere(item.path)]
        if elsewhere:
            config.hook.pytest_deselected(items=elsewhere)
            items[:] = [item for item in items if not self._is_elsewhere(item.path)]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--shard",
        default=None,
        metavar="K/N",
        help="Run only the test files assigned to shard K of N (e.g. 1/3), balanced by "
        "the durations in tests/shard_weights.json.",
    )


def pytest_configure(config: pytest.Config) -> None:
    value = config.getoption("--shard")
    if not value:
        return
    index, count = parse_shard(value)
    root = WEIGHTS_PATH.parents[1]
    # Slow cases sit in a few files, so runs that include them balance differently.
    profile = "standard" if "not slow" in config.getoption("markexpr") else "full"
    seconds = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))[profile]
    files = (path.relative_to(root).as_posix() for path in (root / "tests").rglob("test_*.py"))
    config.pluginmanager.register(FileShard(root, index, assign_files(files, seconds, count)))
