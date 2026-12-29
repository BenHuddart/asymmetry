"""Record per-file test durations for ``--shard`` from pytest JUnit reports.

Usage: python tools/shard_weights.py {standard,full} REPORT.xml [REPORT.xml ...]

Pass every shard's report from one run, so each file keeps its whole duration.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = ROOT / "tests" / "shard_weights.json"


def file_seconds(reports: Iterable[Path], root: Path = ROOT) -> dict[str, float]:
    """Sum setup, call and teardown time per test file, in seconds."""
    seconds: defaultdict[str, float] = defaultdict(float)
    for report in reports:
        for case in ElementTree.parse(report).iter("testcase"):
            # `tests.gui.test_x.TestClass`: the file is the longest prefix that exists.
            # A module skipped at import has no class name and no duration.
            parts = [part for part in case.get("classname", "").split(".") if part]
            while parts and not (root / Path(*parts).with_suffix(".py")).is_file():
                parts.pop()
            if parts:
                file = Path(*parts).with_suffix(".py").as_posix()
                seconds[file] += float(case.get("time", 0.0))
    return {file: round(total, 1) for file, total in sorted(seconds.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("standard", "full"))
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    weights = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
    weights[args.profile] = file_seconds(args.reports)
    WEIGHTS_PATH.write_text(json.dumps(weights, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
