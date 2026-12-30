"""The first launch lists plot fonts without the slow macOS system report."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("matplotlib")


def _list_fonts(tmp_path: Path, script: str) -> None:
    """Run *script* in a fresh process with an empty Matplotlib font cache."""
    observe = """
import subprocess
import sys

commands = []
sys.addaudithook(lambda event, args: event == "subprocess.Popen" and commands.append(args[1][0]))
"""
    result = subprocess.run(
        [sys.executable, "-c", observe + script],
        env=dict(os.environ, MPLCONFIGDIR=str(tmp_path / "config")),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="Windows rejects this file name")
def test_matplotlib_receives_the_fonts_macos_reports(tmp_path):
    """Fonts outside the standard folders stay available, whatever their names."""
    pytest.importorskip("matplotlib", minversion="3.9")  # Older releases never ask macOS.
    from asymmetry.gui.styles import fonts

    extra = tmp_path / "Activated \x01 é.ttf"
    extra.write_bytes(next(fonts._FONTS_DIR.glob("*.ttf")).read_bytes())
    _list_fonts(
        tmp_path,
        f"""
import matplotlib
from asymmetry.gui.styles import fonts
from asymmetry.gui.utils import macos_fonts

run = subprocess.check_output
macos_fonts.available_font_files = lambda: [{str(extra)!r}]
sys.platform = "darwin"
fonts.register_matplotlib_fonts()
from matplotlib import font_manager

assert {str(extra)!r} in [entry.fname for entry in font_manager.fontManager.ttflist]
assert "system_profiler" not in commands, commands
assert subprocess.check_output is run
assert list(__import__("pathlib").Path(matplotlib.get_cachedir()).glob("fontlist-*.json"))
""",
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="CoreText is part of macOS")
def test_core_text_fonts_reach_the_plot_font_list(tmp_path):
    _list_fonts(
        tmp_path,
        """
from asymmetry.gui.styles import fonts
from asymmetry.gui.utils.macos_fonts import available_font_files

fonts.register_matplotlib_fonts()
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font

def readable(path):
    try:
        font_manager.ttfFontProperty(FT2Font(path))
    except Exception:
        return False
    return path.lower().endswith((".ttf", ".otf", ".ttc"))

reported = {path for path in available_font_files() if readable(path)}
listed = {entry.fname for entry in font_manager.fontManager.ttflist}
assert reported and reported <= listed, reported - listed
assert "system_profiler" not in commands, commands
""",
    )


def test_plot_labels_use_only_the_bundled_font(tmp_path):
    """Labels cover scientific text; scripts the bundled font lacks show as boxes."""
    _list_fonts(
        tmp_path,
        """
import warnings
from asymmetry.gui.styles import fonts

fonts.configure_plot_fonts()
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

assert font_manager.findfont(font_manager.FontProperties()).endswith("DejaVuSans.ttf")

def missing(label):
    figure = Figure()
    figure.suptitle(label)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        FigureCanvasAgg(figure).draw()
    return any("missing from" in str(entry.message) for entry in caught)

assert not missing("Asymmetry (%) λσΔχνγωΩµμ⁻¹²³⁰₀₁₂ÅÅ°±×·≤≥→∞√")
assert not missing("Température Größe Время Việt שלום سلام $\\\\chi^2$")
assert missing("日本")
""",
    )


def test_legend_and_tick_fonts_need_no_installed_family(tmp_path):
    """Matplotlib logs a warning on every draw for a family it cannot find."""
    _list_fonts(
        tmp_path,
        """
from pathlib import Path

from asymmetry.gui.styles import fonts

fonts.register_matplotlib_fonts()
import matplotlib
from matplotlib import font_manager

bundled = (Path(matplotlib.get_data_path()), fonts._FONTS_DIR)
available = {
    entry.name
    for entry in font_manager.fontManager.ttflist
    if any(Path(entry.fname).is_relative_to(folder) for folder in bundled)
}
assert set(fonts.MONO_FONT_FAMILIES) <= available, fonts.MONO_FONT_FAMILIES
""",
    )
