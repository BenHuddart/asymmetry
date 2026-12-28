"""Compare native empty-project launches, one JSON record per fresh process.

Run with the candidate's interpreter and a clean baseline checkout using the
same dependencies. For example, python tools/benchmark_startup.py --baseline
../baseline --pairs 5. Leave the desktop idle. The first launch per tree warms
the caches and is discarded. Set PYTHONPROFILEIMPORTTIME=1 only for tracing.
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
from pathlib import Path


def measure(root: Path, cache: Path, start: float) -> None:
    from asymmetry.core import plugins
    from asymmetry.gui import app
    from asymmetry.gui.scientific_acceptance import establish_state
    from asymmetry.gui.utils import app_data

    if Path(app.__file__).resolve() != Path.cwd() / "src/asymmetry/gui/app.py":
        raise RuntimeError("The launcher came from the wrong checkout")
    establish_state(root)
    app_data.app_data_dir = lambda *, local=False: root / "app-data"
    if plugins.importlib.metadata.entry_points(group=plugins.ENTRY_POINT_GROUP):
        raise RuntimeError("Use an environment without installed Asymmetry plugins")
    for file in cache.glob("fontlist-*.json"):
        shutil.copy(file, root / "matplotlib")

    from PySide6.QtCore import QEvent, QObject, Qt, QTimer
    from PySide6.QtWidgets import QApplication, QWidget

    marks = {}
    ticks = []
    show = app._create_splash_screen
    prepare = app._prepare_startup

    class SplashObserver(QObject):
        def eventFilter(self, widget, event):  # noqa: N802
            if (
                event.type() == QEvent.Type.Paint
                and isinstance(widget, QWidget)
                and widget.windowType() == Qt.WindowType.SplashScreen
            ):
                marks["splash"] = time.perf_counter()
                QApplication.instance().removeEventFilter(self)
            return False

    def observe(qapp, logo):
        observer = SplashObserver(qapp)
        qapp.installEventFilter(observer)
        timer = QTimer(qapp)
        timer.timeout.connect(lambda: ticks.append(time.perf_counter()))
        ticks.append(time.perf_counter())
        timer.start(10)
        return show(qapp, logo)

    def prepare_window(worker):
        shell, style = prepare(worker)

        class Window(shell):
            def paintEvent(self, event):  # noqa: N802
                super().paintEvent(event)
                if "project" not in marks:
                    marks["project"] = time.perf_counter()
                    QTimer.singleShot(0, self, self.interact)

            def interact(self):
                page = self.current_page()
                before = page._plot_decimation_is_enabled()
                page._plot_decimation_action.trigger()
                if page._plot_decimation_is_enabled() != before:
                    marks["ready"] = time.perf_counter()
                self.close()

        return Window, style

    app._create_splash_screen = observe
    app._prepare_startup = prepare_window
    sys.argv = ["asymmetry-gui"]
    try:
        app.main()
    except SystemExit as exit_status:
        if exit_status.code:
            raise
    if not start < marks["splash"] < marks["project"] < marks["ready"]:
        raise RuntimeError("Expected a splash, a painted project and a handled menu action")
    action_ticks = [t for t in ticks if t < marks["ready"]] + [marks["ready"]]
    result = {name: round((t - start) * 1000) for name, t in marks.items()}
    result["max_gap"] = round(max(b - a for a, b in zip(action_ticks, action_ticks[1:])) * 1000)
    result["splash_duration"] = result["project"] - result["splash"]
    print(json.dumps(result), flush=True)


def compare() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("Expected at least one pair")
    trees = {"base": args.baseline.resolve(), "candidate": Path(__file__).resolve().parents[1]}
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory)
        for pair in range(args.pairs + 1):
            for name in reversed(trees) if pair % 2 else trees:
                tree = trees[name]
                if not (tree / "src/asymmetry/gui/app.py").is_file():
                    parser.error(f"No GUI launcher in {tree}")
                with tempfile.TemporaryDirectory() as state:
                    run = subprocess.run(
                        [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--child",
                            state,
                            directory,
                            str(time.perf_counter()),
                        ],
                        cwd=tree,
                        env=dict(os.environ, PYTHONPATH=str(tree / "src")),
                        timeout=120,
                        check=True,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                    if pair == 0:
                        for file in (Path(state) / "matplotlib").glob("fontlist-*.json"):
                            shutil.copy(file, cache)
                    else:
                        print(
                            json.dumps(dict(pair=pair, tree=name, **json.loads(run.stdout))),
                            flush=True,
                        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        measure(Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]))
    else:
        compare()
