"""Tests for app initialization."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.gui]

pyside6 = pytest.importorskip("PySide6")


class TestAppImports:
    def test_gui_app_import(self) -> None:
        """Test that gui.app can be imported."""
        from asymmetry.gui import app

        assert app is not None

    def test_app_has_run_function(self) -> None:
        """Test that app module has main function."""
        from asymmetry.gui import app

        assert hasattr(app, "main")

    def test_mainwindow_import(self) -> None:
        """Test that mainwindow can be imported."""
        from asymmetry.gui import mainwindow

        assert mainwindow is not None
        assert hasattr(mainwindow, "MainWindow")


class TestBenchStylesheetLoading:
    def test_loads_from_source_tree(self) -> None:
        """The bench stylesheet loads via the on-disk path in a source install."""
        from asymmetry.gui import app

        css = app._load_bench_stylesheet()
        assert css
        # Sentinel rule: scrollbar end-arrow buttons are zeroed out. If this is
        # missing the app falls back to bare Fusion chrome (arrows reappear).
        assert "QScrollBar::add-line" in css

    def test_frozen_entry_point_file_falls_back_to_resources(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """bench.qss still loads when __file__ is relocated outside the package.

        Reproduces the PyInstaller frozen build, where the entry script's
        ``__file__`` points at the archive root rather than asymmetry/gui/,
        so the ``Path(__file__).parent`` lookup misses and the
        ``importlib.resources`` fallback must take over.
        """
        from asymmetry.gui import app

        monkeypatch.setattr(app, "__file__", "/nonexistent/frozen/app.py")
        css = app._load_bench_stylesheet()
        assert css
        assert "QScrollBar::add-line" in css


@pytest.mark.parametrize(
    ("frozen", "blocked", "expected"),
    [(True, False, "local-data/matplotlib"), (True, True, None), (False, False, "inherited")],
)
def test_frozen_startup_keeps_the_matplotlib_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frozen: bool, blocked: bool, expected
) -> None:
    """PyInstaller's hook hands each frozen launch an empty Matplotlib directory."""
    local_data = tmp_path / "local-data"
    local_data.mkdir()
    if blocked:
        (local_data / "matplotlib").write_text("not a directory")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "inherited"))
    script = """
import sys
from pathlib import Path
from asymmetry.gui import app
from asymmetry.gui.utils import app_data

data_dir = Path(sys.argv[1])
app_data.app_data_dir = lambda *, local=False: data_dir / ("local-data" if local else "data")
sys.frozen = sys.argv[2] == "True"

def report_cache(*args, **kwargs):
    assert "matplotlib" not in sys.modules
    import matplotlib
    print("cache", matplotlib.get_cachedir())
    return 0

app._start_project_window = report_cache
sys.argv = ["asymmetry-gui", "--smoke-test"]
app.main()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(frozen)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    cache = Path(result.stdout.split("cache ", 1)[1].strip())
    if expected is None:
        assert not cache.is_relative_to(tmp_path.resolve())
    else:
        assert cache == (tmp_path / expected).resolve()


class TestModuleStructure:
    def test_core_modules_exist(self) -> None:
        """Test that core modules can be imported."""
        from asymmetry import core

        assert core is not None

        from asymmetry.core import data

        assert data is not None

        from asymmetry.core import fitting

        assert fitting is not None

        from asymmetry.core import fourier

        assert fourier is not None

        from asymmetry.core import transform

        assert transform is not None

    def test_gui_modules_exist(self) -> None:
        """Test that gui modules can be imported."""
        from asymmetry import gui

        assert gui is not None

        from asymmetry.gui import panels

        assert panels is not None
