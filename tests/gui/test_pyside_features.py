"""Tests of PySide feature switching between plugins and the application."""

from __future__ import annotations

import subprocess
import sys
from importlib import util
from pathlib import Path

import pytest

pytestmark = [pytest.mark.gui]

pytest.importorskip("PySide6")

PLUGIN = """
from PySide6.QtWidgets import QLabel
from __feature__ import snake_case

def label():
    widget = QLabel()
    widget.set_text("plugin")
    return widget.text()

def redraw(canvas):
    # Called here, since a call from the script would restore the default names.
    label()
    canvas.repaint()
    label()
    canvas.resize(300, 200)

if {on_import}:
    print("import", label())
"""

PRELUDE = """
import sys
from pathlib import Path
root = Path(sys.argv[1])
from asymmetry.core import plugins
from asymmetry.gui import app
from asymmetry.gui.utils import app_data
app_data.app_data_dir = lambda *, local=False: root
plugins.USER_FUNCTIONS_DIR = root / "plugins"
"""


def _run(tmp_path: Path, script: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", PRELUDE + script, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert result.returncode == 0, result.stderr
    assert "Error" not in result.stderr, result.stderr
    return result.stdout


@pytest.mark.parametrize("on_import", [True, False], ids=["plugin-first", "application-first"])
@pytest.mark.parametrize("sources", [True, False], ids=["source", "packaged"])
def test_plugin_snake_case_leaves_the_application_unchanged(
    tmp_path: Path, on_import: bool, sources: bool
) -> None:
    """The project window builds around a plugin that renames Qt methods for itself."""
    folder = tmp_path / "plugins"
    folder.mkdir()
    (folder / "renamed.py").write_text(PLUGIN.format(on_import=on_import))
    output = _run(
        tmp_path,
        f"""
import inspect
read_source = inspect.getsource

def packaged_source(module):
    # Packaged modules have no source files, but user plugins do.
    if getattr(module, "__name__", "").startswith("_asymmetry_user"):
        return read_source(module)
    raise OSError("could not get source code")

if not {sources}:
    inspect.getsource = packaged_source
sys.argv = ["asymmetry-gui", "--smoke-test"]
try:
    app.main()
except SystemExit as status:
    assert not status.code
report = plugins.last_load_report()
assert not report.failures, report
plugin = next(m for n, m in sys.modules.items() if n.startswith("_asymmetry_user"))
print("after", plugin.label())
from asymmetry.gui.panels.log_panel import LogPanel
LogPanel()
from asymmetry.gui.widgets.mpl_canvas import create_canvas
_, canvas = create_canvas()
canvas.show()
plugin.redraw(canvas)
print("after", plugin.label())
""",
    )
    assert output.count("after plugin") == 2
    assert output.count("import plugin") == int(on_import)


def test_only_unknown_modules_reach_the_pyside_check(tmp_path: Path) -> None:
    (tmp_path / "unknown_library.py").write_text("")
    output = _run(
        tmp_path,
        """
import PySide6.QtCore
from shibokensupport import feature
from asymmetry.gui.utils.pyside_features import skip_known_source_scans
import inspect
scanned = []
read_source = inspect.getsource
def record(module):
    scanned.append(str(getattr(module, "__name__", "")))
    return read_source(module)
inspect.getsource = record
skip_known_source_scans()
sys.modules["blocked"] = None
sys.modules["nameless"] = object()
feature.set_selection(0, "initialise")
assert feature.pyside_feature_dict["__main__"] == 0
assert feature.pyside_feature_dict["blocked"] == feature.pyside_feature_dict["nameless"] == -1
sys.path.insert(0, str(root))
import colorsys, unknown_library
from asymmetry.gui.panels.log_panel import LogPanel
from matplotlib.cbook import flatten
from numpy.ma import masked
known = {"asymmetry", "numpy", "colorsys"}
assert not known & {name.partition(".")[0] for name in scanned}, scanned
assert {"unknown_library", "matplotlib.cbook"} <= set(scanned)
print(feature.pyside_feature_dict["asymmetry.gui.panels.log_panel"],
      feature.pyside_feature_dict["numpy.ma"], feature.pyside_feature_dict["matplotlib.cbook"],
      feature.pyside_feature_dict["unknown_library"])
""",
    )
    assert output.split() == ["0", "-1", "0", "-1"]


def test_qt_modules_are_recorded_when_pyside_does_not_see_the_import(tmp_path: Path) -> None:
    """PySide 6.8.3 to 6.10.1 restore the ordinary import during an import."""
    output = _run(
        tmp_path,
        """
import builtins
import PySide6.QtCore
from shibokensupport import feature
from asymmetry.gui.utils.pyside_features import skip_known_source_scans
skip_known_source_scans()
builtins.__import__ = builtins.__orig_import__
import asymmetry.gui.panels.log_panel
import matplotlib.backends.backend_qtagg
print(*(feature.pyside_feature_dict.get(name) for name in (
    "__main__", "asymmetry.gui.app", "asymmetry.gui.panels.log_panel",
    "matplotlib.backends.backend_qt", "numpy")))
""",
    )
    assert output.split() == ["0", "0", "0", "0", "None"]


@pytest.mark.parametrize(
    "change",
    [
        "del feature._mod_uses_pyside",
        "feature._mod_uses_pyside = f",
        "feature.pyside_feature_dict = UserDict(feature.pyside_feature_dict)",
    ],
)
def test_unfamiliar_pyside_keeps_its_own_check(tmp_path: Path, change: str) -> None:
    _run(
        tmp_path,
        f"""
from collections import UserDict
import PySide6.QtCore
from shibokensupport import feature
from asymmetry.gui.utils.pyside_features import skip_known_source_scans
def f(module, strict): return True
{change}
before = dict(vars(feature)), list(sys.meta_path)
skip_known_source_scans()
assert (vars(feature), sys.meta_path) == before
""",
    )


def test_libraries_that_skip_the_check_never_mention_pyside() -> None:
    from asymmetry.gui.utils.pyside_features import LIBRARIES_WITHOUT_PYSIDE

    for name in sorted(LIBRARIES_WITHOUT_PYSIDE):
        spec = util.find_spec(name)
        if spec is None:
            continue
        for folder in spec.submodule_search_locations:
            for path in Path(folder).rglob("*.py"):
                assert b"PySide6" not in path.read_bytes(), path
