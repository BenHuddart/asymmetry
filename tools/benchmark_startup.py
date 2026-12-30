"""Compare native launches of two Asymmetry versions, each in a fresh process.

Each round launches the baseline, the candidate and the baseline again. The
repeat shows how far identical code differs from launch to launch. Accept a
saving only when it exceeds the largest identical-code difference and most
pairs are faster. The first round compiles bytecode and fills the caches, and
is discarded.

Use an environment without Asymmetry or its development extras, outside both
checkouts, and leave the desktop idle:

    UV_PROJECT_ENVIRONMENT=../bench uv sync --frozen --no-install-project --extra all
    ../bench/bin/python tools/benchmark_startup.py --baseline ../baseline

Modes:
  warm         empty project with a filled Matplotlib font cache
  empty-cache  empty project while Matplotlib rebuilds its font cache
  first-file   open and fit a synthetic run as soon as the project paints
  frozen       two packaged executables, timed from launch to exit

One JSON record per launch goes to standard output and the summary to standard
error. max_gap is the longest wait between Qt timer events from splash creation
to the first action, and open_gap covers opening and fitting the run. Times are
wall-clock milliseconds unless labelled CPU, which counts all threads of the
process. Set PYTHONPROFILEIMPORTTIME=1 only for tracing.
The parent and child processes compare time.perf_counter() values, so the
platform needs a system-wide monotonic clock, as on Linux, macOS and Windows.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Sequence
from importlib import metadata, util
from itertools import permutations
from pathlib import Path
from statistics import median

TREES = ("base", "candidate", "base_again")
ORDERS = tuple(permutations(TREES))
FIT_LIMIT_MS = 30_000

# Each stage ends at the mark of the same name and starts at the one before it.
STAGES = {
    "launcher": "Python, launcher and Qt imports, with benchmark setup",
    "application": "Qt application, crash log and instance check",
    "splash_screen": "splash drawing",
    "interface_style": "icons, interface fonts and event loop start",
    "plot_fonts": "Matplotlib and plot fonts",
    "imports": "application imports",
    "shell": "plugins, shell and first project",
    "stylesheet": "application stylesheet",
    "paint": "show and first paint",
    "action": "first handled menu action",
}


def summarise_marks(
    marks: dict[str, tuple[float, float]], start: float, ticks: Sequence[float]
) -> dict:
    """Return one launch record from (wall, process CPU) marks in seconds."""
    missing = [name for name in (*STAGES, "splash") if name not in marks]
    if missing:
        raise RuntimeError(f"The launcher did not reach these marks: {', '.join(missing)}")

    def elapsed(name: str) -> int:
        return round((marks[name][0] - start) * 1000)

    def longest_gap(begin: float, finish: str) -> int:
        end = marks[finish][0]
        times = [begin, *(t for t in ticks if begin < t < end), end]
        return round(max(b - a for a, b in zip(times, times[1:])) * 1000)

    record = {"splash": elapsed("splash"), "project": elapsed("paint"), "ready": elapsed("action")}
    record["splash_duration"] = record["project"] - record["splash"]
    record["max_gap"] = longest_gap(ticks[0], "action")
    if "fit" in marks:
        record["file_open"] = elapsed("file") - elapsed("open")
        record["fit_shown"] = elapsed("fit")
        record["open_gap"] = longest_gap(marks["open"][0], "fit")
    stages, before = {}, (start, 0.0)
    for name in STAGES:
        stages[name] = [round((now - then) * 1000) for now, then in zip(marks[name], before)]
        before = marks[name]
    return record | {"stages": stages}


def observed_window(shell: type, mark: Callable[[str], None], run_file: Path | None) -> type:
    """Return a project window that marks its stages, acts once and closes."""
    from PySide6.QtCore import QTimer

    # PySide can defer or drop an exception from singleShot(ms, context, slot), so
    # stop_on_error may miss it. The bound method alone reports it, but a zero-delay
    # call outlives its receiver: the window must stay alive while a step is queued.
    class Window(shell):
        painted = False

        def add_project(self):
            page = super().add_project()
            mark("shell")
            return page

        def show(self):
            mark("stylesheet")
            super().show()

        def paintEvent(self, event):  # noqa: N802
            super().paintEvent(event)
            if not self.painted:
                self.painted = True
                mark("paint")
                QTimer.singleShot(0, self.interact)

        def interact(self):
            page = self.current_page()
            before = page._plot_decimation_is_enabled()
            page._plot_decimation_action.trigger()
            if page._plot_decimation_is_enabled() != before:
                mark("action")
            QTimer.singleShot(0, self.open_file if run_file else self.close)

        def open_file(self):
            page = self.current_page()
            mark("open")
            page._load_files([str(run_file)])
            if not page._data_browser.all_datasets():
                raise RuntimeError("The synthetic run did not load")
            QTimer.singleShot(0, self.fit)

        def fit(self):
            mark("file")
            panel = self.current_page()._fit_panel
            panel.fit_completed.connect(self.wait_for_fit_display)
            QTimer.singleShot(FIT_LIMIT_MS, self.report_unfinished_fit)
            panel._single_tab._run_fit()

        def report_unfinished_fit(self):
            raise RuntimeError("The first fit did not finish")

        def wait_for_fit_display(self):
            QTimer.singleShot(0, self.finish)

        def finish(self):
            mark("fit")
            # The benchmark discards its project, so skip the save prompt.
            self.current_page()._dirty = False
            self.close()

    return Window


def measure(root: Path, cache: Path, start: float, run_file: Path | None) -> None:
    """Launch the checkout in the working directory and print its record."""
    from asymmetry.core import plugins
    from asymmetry.gui import app
    from asymmetry.gui.scientific_acceptance import establish_state
    from asymmetry.gui.styles import fonts
    from asymmetry.gui.utils import app_data

    if Path(app.__file__).resolve() != Path.cwd() / "src/asymmetry/gui/app.py":
        raise RuntimeError("The launcher came from the wrong checkout")
    establish_state(root)
    # Acceptance state disables bytecode, which installed copies normally have.
    sys.dont_write_bytecode = False
    app_data.app_data_dir = lambda *, local=False: root / "app-data"
    if plugins.importlib.metadata.entry_points(group=plugins.ENTRY_POINT_GROUP):
        raise RuntimeError("Use an environment without installed Asymmetry plugins")
    for file in cache.glob("fontlist-*.json"):
        shutil.copy(file, root / "matplotlib")

    from PySide6.QtCore import QEvent, QObject, Qt, QTimer
    from PySide6.QtWidgets import QApplication, QWidget

    marks: dict[str, tuple[float, float]] = {}
    ticks: list[float] = []
    show = app._create_splash_screen
    prepare = app._prepare_startup
    configure = fonts.configure_plot_fonts

    def mark(name: str) -> None:
        marks[name] = (time.perf_counter(), time.process_time())

    class SplashObserver(QObject):
        def eventFilter(self, widget, event):  # noqa: N802
            if (
                event.type() == QEvent.Type.Paint
                and isinstance(widget, QWidget)
                and widget.windowType() == Qt.WindowType.SplashScreen
            ):
                mark("splash")
                QApplication.instance().removeEventFilter(self)
            return False

    def stop_on_error(kind, error, trace):
        # An exception in a Qt slot does not leave the event loop by itself.
        traceback.print_exception(kind, error, trace)
        QApplication.exit(1)

    def observe(qapp, logo):
        sys.excepthook = stop_on_error
        mark("application")
        qapp.installEventFilter(SplashObserver(qapp))
        timer = QTimer(qapp)
        timer.timeout.connect(lambda: ticks.append(time.perf_counter()))
        ticks.append(time.perf_counter())
        timer.start(10)
        splash = show(qapp, logo)
        mark("splash_screen")
        return splash

    def configure_fonts():
        configure()
        mark("plot_fonts")

    def prepare_window(worker):
        mark("interface_style")
        shell, style = prepare(worker)
        mark("imports")

        return observed_window(shell, mark, run_file), style

    app._create_splash_screen = observe
    app._prepare_startup = prepare_window
    fonts.configure_plot_fonts = configure_fonts
    sys.argv = ["asymmetry-gui"]
    mark("launcher")
    try:
        app.main()
    except SystemExit as exit_status:
        if exit_status.code:
            raise
    print(json.dumps(summarise_marks(marks, start, ticks)), flush=True)


def synthesise(path: Path) -> None:
    """Write the seeded run that first-file launches open."""
    import numpy as np

    from asymmetry.core.io.nexus_writer import write_nexus_v1
    from asymmetry.core.simulate import build_builtin_template, simulate_signal_run

    def forward(t):
        return 0.2 * np.exp(-0.3 * t)

    signals = {1: forward, 2: lambda t: -forward(t)}
    template = build_builtin_template("ideal_pulsed_fb")
    write_nexus_v1(simulate_signal_run(template, signals, total_events=2e7, seed=1), path)


def compare(records: Sequence[dict], metric: str) -> dict:
    """Compare paired launches of the candidate and of identical code with the base."""
    values = {tree: {r["pair"]: r[metric] for r in records if r["tree"] == tree} for tree in TREES}

    def savings(tree: str) -> list[int]:
        return [value - values[tree][pair] for pair, value in values["base"].items()]

    changed, identical = savings("candidate"), savings("base_again")
    return {
        "base": round(median(values["base"].values())),
        "candidate": round(median(values["candidate"].values())),
        "saving": round(median(changed)),
        "improved": f"{sum(s > 0 for s in changed)}/{len(changed)}",
        "identical_saving": round(median(identical)),
        "identical_improved": f"{sum(s > 0 for s in identical)}/{len(identical)}",
        "identical_largest": max(abs(s) for s in identical),
    }


def summarise(records: Sequence[dict]) -> str:
    """Return the table of medians beside the noise measured on identical code."""
    rows = []
    for record in records:
        row = {k: v for k, v in record.items() if k != "stages"}
        for stage, (wall, cpu) in record.get("stages", {}).items():
            row |= {f"{stage} wall": wall, f"{stage} cpu": cpu}
        rows.append(row)
    lines = [
        "Milliseconds. Savings are paired against base; positive is faster.",
        f"{'':22}{'':>8}{'':>11}{'candidate saving':>20}{'identical code saving':>32}",
        f"{'metric':22}{'base':>8}{'candidate':>11}{'median':>11}{'faster':>9}"
        f"{'median':>13}{'faster':>9}{'largest':>10}",
    ]
    for metric in rows[0]:
        if metric in ("pair", "tree"):
            continue
        c = compare(rows, metric)
        lines.append(
            f"{metric:22}{c['base']:>8}{c['candidate']:>11}{c['saving']:>11}{c['improved']:>9}"
            f"{c['identical_saving']:>13}{c['identical_improved']:>9}{c['identical_largest']:>10}"
        )
    return "\n".join(lines)


def check_environment(checkouts: Sequence[Path]) -> None:
    """Reject an interpreter that favours one checkout, and warn about extra imports."""
    prefix = Path(sys.prefix).resolve()
    if any(prefix.is_relative_to(tree) for tree in checkouts):
        raise ValueError("Use an environment outside both checkouts")
    try:
        metadata.distribution("asymmetry")
    except metadata.PackageNotFoundError:
        pass
    else:
        raise ValueError("Use an environment without Asymmetry installed")
    if util.find_spec("pytest"):
        print("Warning: development extras add imports that users do not have", file=sys.stderr)


def child_environment(tree: Path, bytecode: Path) -> dict[str, str]:
    """Import from one checkout, with bytecode kept outside it for later launches."""
    env = dict(os.environ, PYTHONPATH=str(tree / "src"), PYTHONPYCACHEPREFIX=str(bytecode))
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    return env


def launch_source(tree: Path, cache: Path, run_file: Path | None, keep_cache: bool) -> dict:
    """Launch one checkout with isolated settings and return its record."""
    with tempfile.TemporaryDirectory() as state:
        command = [sys.executable, str(Path(__file__).resolve()), "--child", state, str(cache)]
        command.append(str(time.perf_counter()))
        if run_file:
            command.append(str(run_file))
        run = subprocess.run(
            command,
            cwd=tree,
            env=child_environment(tree, cache / "bytecode"),
            timeout=120,
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        if keep_cache:
            for file in (Path(state) / "matplotlib").glob("fontlist-*.json"):
                shutil.copy(file, cache)
    return json.loads(run.stdout.splitlines()[-1])


def launch_frozen(executable: Path, home: Path) -> dict:
    """Time one offscreen launch to exit, keeping its application data in home."""
    home.mkdir(exist_ok=True)
    kept = {k: v for k, v in os.environ.items() if not k.startswith(("XDG_", "MPL", "PYTHON"))}
    before, start = os.times(), time.perf_counter()
    subprocess.run(
        [str(executable), "--smoke-test"],
        env=dict(kept, HOME=str(home), CFFIXED_USER_HOME=str(home)),
        timeout=120,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    wall, after = time.perf_counter() - start, os.times()
    cpu = after.children_user + after.children_system
    cpu -= before.children_user + before.children_system
    return {"exit": round(wall * 1000), "exit cpu": round(cpu * 1000)}


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--mode", choices=("warm", "empty-cache", "first-file", "frozen"), default="warm"
    )
    parser.add_argument("--baseline", required=True, type=Path, help="checkout or executable")
    parser.add_argument("--candidate", type=Path, help="defaults to this checkout")
    parser.add_argument(
        "--pairs",
        type=int,
        default=6,
        help="rounds to keep; multiples of six balance the launch order",
    )
    args = parser.parse_args(argv)
    if args.pairs < 1:
        parser.error("Expected at least one pair")
    if args.mode == "frozen":
        if sys.platform == "win32":
            parser.error("Frozen launches cannot isolate application data on Windows")
        if args.candidate is None:
            parser.error("Frozen launches need --candidate")
    args.baseline = args.baseline.resolve()
    args.candidate = (args.candidate or Path(__file__).parents[1]).resolve()
    for path in (args.baseline, args.candidate):
        if not (path if args.mode == "frozen" else path / "src/asymmetry/gui/app.py").is_file():
            parser.error(f"No launcher in {path}")
    if args.mode != "frozen":
        try:
            check_environment([args.baseline, args.candidate])
        except ValueError as error:
            parser.error(str(error))
    return args


def run_benchmark(args: argparse.Namespace) -> None:
    paths = {"base": args.baseline, "candidate": args.candidate, "base_again": args.baseline}
    records = []
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        cache = work / "cache"
        cache.mkdir()
        run_file = work / "run.nxs" if args.mode == "first-file" else None
        if run_file:
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--synthesise", str(run_file)],
                env=child_environment(args.candidate, cache / "bytecode"),
                check=True,
            )
        for pair in range(args.pairs + 1):
            for tree in ORDERS[pair % len(ORDERS)]:
                if args.mode == "frozen":
                    record = launch_frozen(paths[tree], work / tree)
                else:
                    keep_cache = pair == 0 and args.mode != "empty-cache"
                    record = launch_source(paths[tree], cache, run_file, keep_cache)
                if pair:
                    records.append({"pair": pair, "tree": tree} | record)
                    print(json.dumps(records[-1]), flush=True)
    print(summarise(records), file=sys.stderr)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        measure(
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            float(sys.argv[4]),
            Path(sys.argv[5]) if len(sys.argv) > 5 else None,
        )
    elif sys.argv[1:2] == ["--synthesise"]:
        synthesise(Path(sys.argv[2]))
    else:
        run_benchmark(parse_args(sys.argv[1:]))
