"""Tests of the startup benchmark's checks, summaries and launcher contract."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from importlib import metadata
from pathlib import Path

import pytest

from tools import benchmark_startup as benchmark

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = str(ROOT / "tools/benchmark_startup.py")


def _records(**series: list[int]) -> list[dict]:
    return [
        {"pair": pair, "tree": tree, "ready": value, "stages": {"imports": [value, value // 2]}}
        for tree, values in series.items()
        for pair, value in enumerate(values, 1)
    ]


def test_six_rounds_balance_position_and_predecessor() -> None:
    assert len(benchmark.ORDERS) == 6
    for position in zip(*benchmark.ORDERS, strict=True):
        assert all(position.count(tree) == 2 for tree in benchmark.TREES)
    follows = Counter(pair for order in benchmark.ORDERS for pair in zip(order, order[1:]))
    assert set(follows.values()) == {2}


def test_children_share_compiled_bytecode_outside_the_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    env = benchmark.child_environment(tmp_path / "tree", tmp_path / "bytecode")
    assert "PYTHONDONTWRITEBYTECODE" not in env
    assert env["PYTHONPYCACHEPREFIX"] == str(tmp_path / "bytecode")
    assert env["PYTHONPATH"] == str(tmp_path / "tree" / "src")


def test_comparison_pairs_launches_and_reports_identical_code() -> None:
    records = _records(base=[100, 200, 900], candidate=[90, 150, 910], base_again=[104, 180, 901])
    row = benchmark.compare(records, "ready")
    assert row == {
        "base": 200,
        "candidate": 150,
        "saving": 10,
        "improved": "2/3",
        "identical_saving": -1,
        "identical_improved": "1/3",
        "identical_largest": 20,
    }


def test_summary_lists_stage_wall_and_cpu_time() -> None:
    records = _records(base=[100, 200], candidate=[90, 150], base_again=[104, 180])
    text = benchmark.summarise(records)
    assert "imports wall" in text
    assert "imports cpu" in text
    assert "largest" in text


def test_environment_that_holds_asymmetry_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(metadata, "distribution", lambda name: object())
    with pytest.raises(ValueError, match="without Asymmetry installed"):
        benchmark.check_environment([tmp_path])


def test_environment_inside_a_checkout_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(name: str):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "distribution", missing)
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "base" / ".venv"))
    with pytest.raises(ValueError, match="outside both checkouts"):
        benchmark.check_environment([tmp_path / "other", tmp_path / "base"])


def test_frozen_mode_is_rejected_where_settings_cannot_be_isolated(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(SystemExit):
        benchmark.parse_args(["--mode", "frozen", "--baseline", "a", "--candidate", "b"])
    assert "Windows" in capsys.readouterr().err


def test_unreached_launcher_stage_is_named() -> None:
    marks = dict.fromkeys(benchmark.STAGES, (1.0, 1.0))
    del marks["plot_fonts"]
    with pytest.raises(RuntimeError, match="plot_fonts"):
        benchmark.summarise_marks(marks, 0.0, [])


def test_gaps_cover_the_first_action_and_the_opened_file_separately() -> None:
    marks = {name: (float(i), 0.0) for i, name in enumerate(benchmark.STAGES, 1)}
    marks |= {"splash": (3.5, 0.0), "open": (11.0, 0.0), "file": (11.5, 0.0), "fit": (12.0, 0.0)}
    record = benchmark.summarise_marks(marks, 0.0, [2.0, 9.0, 10.5, 11.3])
    assert record["max_gap"] == 7000
    assert record["open_gap"] == 700


def _launch(tmp_path: Path, run: Path) -> subprocess.CompletedProcess[str]:
    matplotlib = pytest.importorskip("matplotlib")
    (tmp_path / "state").mkdir()
    env = benchmark.child_environment(ROOT, tmp_path / "bytecode")
    return subprocess.run(
        [sys.executable, SCRIPT, "--child", str(tmp_path / "state"), matplotlib.get_cachedir()]
        + [str(time.perf_counter()), str(run)],
        cwd=ROOT,
        env=env | {"QT_QPA_PLATFORM": "offscreen"},
        capture_output=True,
        text=True,
        timeout=80,
    )


@pytest.mark.gui
def test_child_follows_the_current_launcher(tmp_path: Path) -> None:
    """Every observed launcher function still exists and runs in stage order."""
    run = tmp_path / "run.nxs"
    env = benchmark.child_environment(ROOT, tmp_path / "bytecode")
    subprocess.run([sys.executable, SCRIPT, "--synthesise", str(run)], env=env, check=True)
    child = _launch(tmp_path, run)
    assert child.returncode == 0, child.stderr
    record = json.loads(child.stdout.splitlines()[-1])
    assert list(record["stages"]) == list(benchmark.STAGES)
    assert all(wall >= 0 and cpu >= 0 for wall, cpu in record["stages"].values())
    assert 0 < record["splash"] < record["project"] < record["ready"] < record["fit_shown"]
    assert record["file_open"] > 0
    assert record["open_gap"] <= record["fit_shown"]
    compiled = {path.name.split(".")[0] for path in (tmp_path / "bytecode").rglob("*.pyc")}
    assert "mainwindow" in compiled


@pytest.mark.gui
def test_child_stops_when_the_run_does_not_load(tmp_path: Path) -> None:
    child = _launch(tmp_path, tmp_path / "missing.nxs")
    assert child.returncode == 1
    assert "The synthetic run did not load" in child.stderr
