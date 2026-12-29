"""``--time-limit`` fails slow passing tests and nothing else."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

CASES = """
import time
import pytest

@pytest.fixture
def slow_setup():
    time.sleep(0.3)

def test_quick(slow_setup): pass
def test_slow(): time.sleep(0.3)
def test_broken(): time.sleep(0.3); assert False, "own failure"
@pytest.mark.time_limit(60)
def test_allowed(): time.sleep(0.3)
@pytest.mark.time_limit(0.01)
def test_stricter(): time.sleep(0.05)
"""


@pytest.mark.io
@pytest.mark.parametrize(
    ("options", "failed"),
    [((), {"broken"}), (("--time-limit=0.2",), {"broken", "slow", "stricter"})],
)
def test_only_slow_bodies_fail(tmp_path, options, failed):
    (tmp_path / "conftest.py").write_text('pytest_plugins = ["tests._time_limit"]\n')
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    time_limit(seconds): limit\n")
    (tmp_path / "test_cases.py").write_text(CASES)
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-rf", "-p", "no:cacheprovider", *options, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    summary = [line for line in run.stdout.splitlines() if line.startswith("FAILED")]
    assert {line.split("::test_")[1].split()[0] for line in summary} == failed, run.stdout
    assert "own failure" in run.stdout
    assert ("its limit is 0.2 s" in run.stdout) == ("slow" in failed)
