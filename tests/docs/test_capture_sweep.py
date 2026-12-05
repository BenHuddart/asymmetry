"""Ordinary captures leave independent PNGs and logs inspectable."""

import os
import signal
import sys

from docs.screenshots import capture_sweep


def test_sweep_reports_crash_timeout_and_missing_png_and_continues(tmp_path, monkeypatch, capsys):
    (tmp_path / "fake_capture.py").write_text(
        """
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

out = Path(sys.argv[sys.argv.index("--out") + 1])
name = sys.argv[sys.argv.index("--only") + 1]
print(f"diagnostic from {name}", flush=True)
if name == "hang":
    if os.name == "posix":
        subprocess.Popen([
            sys.executable, "-c",
            "import fcntl, sys, time; from pathlib import Path; "
            "lock = open(sys.argv[1], 'w'); fcntl.flock(lock, fcntl.LOCK_EX); "
            "Path(sys.argv[2]).touch(); time.sleep(60)",
            str(out / "worker.lock"), str(out / "worker.ready"),
        ])
        while not (out / "worker.ready").is_file():
            time.sleep(0.01)
    time.sleep(60)
elif name != "missing":
    (out / f"{name}.png").write_bytes(b"test capture")
    if name != "missing_webp":
        (out / f"{name}.webp").write_bytes(b"test webp")
    if name == "crash":
        os.kill(os.getpid(), signal.SIGTERM)
    elif name == "realtime_crash":
        os.kill(os.getpid(), signal.SIGRTMIN + 1)
    elif name == "success" and os.name == "posix":
        import fcntl

        assert (out / "worker.ready").is_file(), "the timed-out worker never started"
        with (out / "worker.lock").open("r") as lock:
            deadline = time.monotonic() + 0.5
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    assert time.monotonic() < deadline, "the timed-out worker is still alive"
                    time.sleep(0.01)
                else:
                    break
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(capture_sweep, "_CAPTURE_MODULE", "fake_capture")
    out = tmp_path / "images"
    out.mkdir()
    (out / "missing.png").write_bytes(b"stale capture")
    (out / "missing.webp").write_bytes(b"stale webp")
    logs = tmp_path / "logs"

    crashes = ("crash", "realtime_crash") if sys.platform == "linux" else ("crash",)
    names = (*crashes, "hang", "missing", "missing_webp", "success")
    assert (
        capture_sweep.run_capture_sweep(names, out, logs, case_timeout_s=1, sweep_timeout_s=10) == 1
    )

    assert [path.name for path in out.glob("*.png")] == ["success.png"]
    assert [path.name for path in out.glob("*.webp")] == ["success.webp"]
    assert (out / "success.png").read_bytes() == b"test capture"
    assert (out / "success.webp").read_bytes() == b"test webp"
    for name in names:
        assert f"diagnostic from {name}" in (logs / f"{name}.log").read_text()
    report = capsys.readouterr().out
    if os.name == "posix":
        assert "crash: terminated by SIGTERM" in report
    if sys.platform == "linux":
        assert f"realtime_crash: terminated by signal {signal.SIGRTMIN + 1}" in report
    assert "hang: timed out" in report
    assert "missing: expected PNG was not written" in report
    assert "missing_webp: expected WebP was not written" in report
    assert "success: captured" in report


def test_pr_cases_exercise_fit_wizard_and_fourier() -> None:
    cases = capture_sweep.PR_SCENARIOS
    assert {"fit_wizard_result", "fourier_auto_phase"} <= set(cases)
    assert len(cases) <= 3
    assert set(cases) <= capture_sweep.scenario_names_from_source()
