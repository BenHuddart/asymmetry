"""The nightly workflow tests main until it passes and keeps one failure issue."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
JOBS = yaml.safe_load((ROOT / ".github/workflows/nightly.yml").read_text(encoding="utf-8"))["jobs"]

# Records each call and answers from a table of argument substrings.
FAKE_GH = f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
here = Path(__file__).parent
call = " ".join(sys.argv[1:])
if "--body-file" in sys.argv:
    call += " BODY " + Path(sys.argv[sys.argv.index("--body-file") + 1]).read_text()
with (here / "calls.jsonl").open("a") as log:
    log.write(json.dumps(call) + "\\n")
for part, reply in json.loads((here / "replies.json").read_text()).items():
    if part in call:
        sys.exit(1) if reply is None else print(reply)
        break
"""

pytestmark = [
    pytest.mark.io,
    pytest.mark.skipif(sys.platform == "win32", reason="The workflow scripts run in bash"),
]


def _run(directory: Path, job: str, replies: dict[str, str | None], **env: str) -> list[str]:
    """Run a job's only script against a stand-in ``gh`` and return the calls it made."""
    (step,) = JOBS[job]["steps"]
    gh = directory / "gh"
    gh.write_text(FAKE_GH)
    gh.chmod(0o755)
    (directory / "replies.json").write_text(json.dumps(replies))
    calls = directory / "calls.jsonl"
    calls.write_text("")
    subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        check=True,
        env=os.environ
        | {
            "PATH": f"{directory}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_REPOSITORY": "owner/repo",
            "GH_REPO": "owner/repo",
            "GITHUB_SHA": "abc123",
            "GITHUB_RUN_ID": "7",
            "GITHUB_OUTPUT": str(directory / "output"),
            "RUNNER_TEMP": str(directory),
            "RUN_URL": "https://example.org/run/7",
        }
        | env,
    )
    return [json.loads(line) for line in calls.read_text().splitlines()]


@pytest.mark.parametrize(
    ("event", "reply", "pending"),
    [
        ("schedule", "", "true"),
        ("schedule", "failure", "true"),
        ("schedule", "success", "false"),
        ("schedule", None, "true"),
        ("workflow_dispatch", "success", "true"),
    ],
)
def test_scheduled_run_skips_only_a_commit_that_passed_on_main(tmp_path, event, reply, pending):
    query = "branch=main&head_sha=abc123&status=completed"
    _run(tmp_path, "changes", {query: reply}, GITHUB_EVENT_NAME=event)
    assert (tmp_path / "output").read_text() == f"pending={pending}\n"


@pytest.mark.parametrize(
    ("result", "issue", "action"),
    [
        ("failure", "", "issue create"),
        ("failure", "12", "issue comment 12"),
        ("success", "12", "issue comment 12 --body The full suite passes on abc123"),
        ("success", "", None),
    ],
)
def test_result_opens_or_updates_one_issue(tmp_path, result, issue, action):
    log = (
        "[gw0] [ 5%] FAILED tests/core/test_a.py::test_x[drift of 20 %] \n"
        "FAILED tests/core/test_a.py::test_x[drift of 20 %] - AssertionError: no\n"
        "ERROR tests/gui/test_b.py - ImportError: gone\n"
    )
    replies = {
        "issue list": issue,
        "commits/main": "abc123",
        "/runs/7/jobs": "31\n32",
        "/jobs/31/": log,
        "/jobs/32/": None,
    }
    calls = _run(tmp_path, "report", replies, RESULT=result)
    writes = [call for call in calls if call.startswith("issue ") and "issue list" not in call]
    assert [call.startswith(action) for call in writes] == ([True] if action else [])
    if result == "failure":
        report = writes[0].partition(" BODY ")[2]
        assert "https://example.org/run/7" in report
        assert report.count("tests/core/test_a.py::test_x[drift of 20 %]") == 1
        assert "ERROR tests/gui/test_b.py\n" in report


@pytest.mark.parametrize("result", ["success", "failure"])
def test_superseded_commit_leaves_the_issue_alone(tmp_path, result):
    replies = {"issue list": "12", "commits/main": "def456"}
    calls = _run(tmp_path, "report", replies, RESULT=result)
    assert not [call for call in calls if call.startswith("issue ")]


def test_unreadable_head_fails_the_run_so_it_is_repeated(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        _run(tmp_path, "report", {"commits/main": None}, RESULT="success")


@pytest.mark.parametrize("jobs", ["31", None])
def test_failure_without_a_named_test_is_still_reported(tmp_path, jobs):
    replies = {
        "issue list": "",
        "commits/main": "abc123",
        "/runs/7/jobs": jobs,
        "/jobs/31/": "runner lost\n",
    }
    calls = _run(tmp_path, "report", replies, RESULT="failure")
    assert calls[-1].startswith("issue create")
    assert "No failing test was named" in calls[-1]


def test_nightly_runs_the_whole_full_tier():
    assert JOBS["full-suite"]["uses"] == "./.github/workflows/full-suite.yml"
    assert "with" not in JOBS["full-suite"]
