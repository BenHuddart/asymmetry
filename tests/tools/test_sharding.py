"""``--shard K/N`` splits a selection by file and skips other shards before import."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests._sharding import WEIGHTS_PATH, assign_files, parse_shard
from tools.shard_weights import file_seconds

ROOT = Path(__file__).resolve().parents[2]


def test_files_are_balanced_by_recorded_duration() -> None:
    seconds = {"a": 9.0, "b": 5.0, "c": 4.0, "d": 1.0, "e": 1.0}

    assignment = assign_files(reversed(seconds), seconds, 2)

    assert assignment == assign_files(seconds, seconds, 2)
    loads = [sum(seconds[f] for f, k in assignment.items() if k == shard) for shard in (1, 2)]
    assert loads == [10.0, 10.0]


def test_unmeasured_files_spread_across_shards() -> None:
    assignment = assign_files(["new1", "new2", "new3"], {"gone": 2.0}, 3)

    assert sorted(assignment.values()) == [1, 2, 3]


@pytest.mark.parametrize("value", ["0/3", "4/3", "3", "a/b", "1/0"])
def test_malformed_shards_are_rejected(value: str) -> None:
    with pytest.raises(pytest.UsageError):
        parse_shard(value)


@pytest.mark.parametrize("profile", ["standard", "full"])
def test_recorded_durations_balance_six_shards(profile: str) -> None:
    seconds = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))[profile]
    assignment = assign_files(seconds, seconds, 6)

    loads = [sum(s for f, s in seconds.items() if assignment[f] == k) for k in range(1, 7)]

    assert max(loads) <= 1.05 * sum(loads) / 6


def test_shards_partition_files_and_import_only_their_own(tmp_path: Path) -> None:
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "__init__.py").touch()
    source = (ROOT / "tests" / "_sharding.py").read_text(encoding="utf-8")
    (tests / "_sharding.py").write_text(source, encoding="utf-8")
    (tests / "conftest.py").write_text("pytest_plugins = ['tests._sharding']\n")
    weights = {"tests/test_a.py": 2.0, "tests/test_b.py": 1.0}
    (tests / "shard_weights.json").write_text(json.dumps({"standard": weights, "full": weights}))
    (tests / "test_a.py").write_text("def test_a(): pass\n")
    (tests / "test_b.py").write_text("raise RuntimeError('b imported')\n")

    def run(shard: str, *targets: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--shard", shard]
            + list(targets),
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    healthy, broken = run("1/2"), run("2/2")
    assert healthy.returncode == 0 and "1 passed" in healthy.stdout, healthy.stdout
    assert "b imported" not in healthy.stdout
    assert broken.returncode != 0 and "b imported" in broken.stdout, broken.stdout

    # An explicitly named file still runs on its own shard only.
    named = run("2/2", "tests/test_a.py")
    assert "1 deselected" in named.stdout, named.stdout


def test_durations_come_from_junit_reports(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").touch()
    reports = [tmp_path / "1.xml", tmp_path / "2.xml"]
    case = '<testcase classname="{}" name="test" time="{}"/>'
    for report, classname in zip(reports, ("tests.test_a", "tests.test_a.TestX"), strict=True):
        cases = (
            case.format(classname, 1.25) + case.format("tests.test_deleted", 5) + case.format("", 0)
        )
        report.write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>")

    assert file_seconds(reports, tmp_path) == {"tests/test_a.py": 2.5}
