"""Capture ordinary documentation screenshots in separate processes."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path

from .capture import CAPTURE_WATCHDOG_ENV, scenario_names_from_source

PR_SCENARIOS = ("fit_wizard_result", "fourier_auto_phase", "fourier_tf")
_CAPTURE_MODULE = "docs.screenshots.capture"
_CASE_TIMEOUT_S = 120
_SWEEP_TIMEOUT_S = 25 * 60
_WATCHDOG_HEADROOM_S = 10


def _wait_for_capture(process: subprocess.Popen, timeout_s: float) -> str:
    """Return a child failure and stop any workers in its process group."""
    try:
        returncode = process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout_s:g}s"
    else:
        if returncode < 0:
            signum = -returncode
            name = next(
                (member.name for member in signal.Signals if member == signum), f"signal {signum}"
            )
            return f"terminated by {name}"
        if returncode:
            return f"exited with code {returncode}"
        return ""
    finally:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif process.returncode is None:
            process.kill()


def run_capture_sweep(
    names: Sequence[str],
    out: Path,
    logs: Path,
    *,
    case_timeout_s: int = _CASE_TIMEOUT_S,
    sweep_timeout_s: int = _SWEEP_TIMEOUT_S,
) -> int:
    """Run each case serially, retaining only images from successful children."""
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    for name in names:
        (out / f"{name}.png").unlink(missing_ok=True)
        (out / f"{name}.webp").unlink(missing_ok=True)
        (logs / f"{name}.log").unlink(missing_ok=True)

    failed: list[str] = []
    deadline = time.monotonic() + sweep_timeout_s
    for index, name in enumerate(names):
        timeout_s = min(case_timeout_s, deadline - time.monotonic())
        if timeout_s <= 0:
            failed.extend(names[index:])
            print(
                "[screenshots] sweep budget exhausted before: " + ", ".join(names[index:]),
                flush=True,
            )
            break

        png = out / f"{name}.png"
        webp = out / f"{name}.webp"
        log = logs / f"{name}.log"
        print(f"[screenshots] running {name} (log: {log})", flush=True)
        start = time.monotonic()
        with (
            log.open("w", encoding="utf-8") as stream,
            subprocess.Popen(
                [sys.executable, "-u", "-m", _CAPTURE_MODULE, "--out", str(out), "--only", name],
                stdout=stream,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    CAPTURE_WATCHDOG_ENV: str(max(1, int(timeout_s) - _WATCHDOG_HEADROOM_S)),
                },
                start_new_session=os.name == "posix",
            ) as process,
        ):
            status = _wait_for_capture(process, timeout_s)
            if not status and not png.is_file():
                status = "expected PNG was not written"
            elif not status and not webp.is_file():
                status = "expected WebP was not written"
            outcome = status or f"captured in {time.monotonic() - start:.1f}s"
            print(f"[screenshots] {name}: {outcome}", file=stream)

        print(f"[screenshots] {name}: {outcome}", flush=True)
        if status:
            png.unlink(missing_ok=True)
            webp.unlink(missing_ok=True)
            failed.append(name)
            with log.open(encoding="utf-8", errors="replace") as stream:
                print("".join(deque(stream, maxlen=40)), end="", flush=True)

    if failed:
        print(f"[screenshots] failed: {', '.join(failed)}", flush=True)
    return int(bool(failed))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr", action="store_true", help="Run the bounded PR cases.")
    parser.add_argument("--out", required=True, type=Path, help="Directory for PNGs.")
    parser.add_argument("--logs", required=True, type=Path, help="Directory for per-scenario logs.")
    args = parser.parse_args(argv)
    names = PR_SCENARIOS if args.pr else sorted(scenario_names_from_source())
    return run_capture_sweep(names, args.out, args.logs)


if __name__ == "__main__":
    raise SystemExit(main())
