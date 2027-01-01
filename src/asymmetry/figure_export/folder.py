"""Write, draw and publish an exported figure folder."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from itertools import count
from pathlib import Path

from asymmetry.figure_export.figure import Figure
from asymmetry.figure_export.render import render
from asymmetry.figure_export.script import script_text

#: Formats the script can save. EPS is absent because it has no transparency.
FORMATS = ("pdf", "svg", "png")

#: Python puts a script's folder first on its import path, so a script must not share the name of
#: a module that matplotlib or numpy imports.
_MODULE_NAMES = {name.casefold() for name in sys.stdlib_module_names} | {
    "contourpy",
    "cycler",
    "dateutil",
    "fonttools",
    "gi",
    "kiwisolver",
    "matplotlib",
    "mpl_toolkits",
    "numpy",
    "packaging",
    "pil",
    "pylab",
    "pyparsing",
    "pyqt5",
    "pyqt6",
    "pyside2",
    "pyside6",
    "six",
    "wx",
}


@dataclass(frozen=True)
class ExportedFolder:
    """A finished export and its figure as PDF bytes."""

    path: Path
    files: tuple[Path, ...]
    preview: bytes


def _publish(staged: Path, destination: Path, discard: Callable[[Path], None] | None) -> None:
    """Move *staged* to *destination*, putting back whatever was there if any step fails."""
    if not os.path.lexists(destination):
        os.rename(staged, destination)
        return
    if destination.is_dir() and not destination.is_symlink() and not any(destination.iterdir()):
        discard = Path.rmdir
    if discard is None:
        raise FileExistsError(f"{destination} already exists")
    names = (f"{destination.stem} (replaced {n}){destination.suffix}" for n in count(1))
    earlier = next(path for path in map(destination.with_name, names) if not os.path.lexists(path))
    os.rename(destination, earlier)
    try:
        os.rename(staged, destination)
        discard(earlier)
    except BaseException:
        if os.path.lexists(destination):
            os.rename(destination, staged)
        os.rename(earlier, destination)
        raise


def export_folder(
    destination: Path,
    figure: Figure,
    write_data: Callable[[Path], None],
    *,
    output_format: str,
    poll: Callable[[], None] = lambda: None,
    discard: Callable[[Path], None] | None = None,
) -> ExportedFolder:
    """Write *figure* and its data to a new folder at *destination*, and draw it.

    ``write_data`` fills the folder it is given with the data files the figure names. ``poll``
    raises to cancel. The work happens in a private folder that is moved into place once the
    figure has been drawn, so a failed or cancelled export changes nothing at *destination*.
    ``discard`` removes what was there before, which has by then been renamed beside the new
    folder; if it fails, the earlier one returns. Without it, a destination with any contents
    raises :class:`FileExistsError`.
    """
    if output_format not in FORMATS:
        raise ValueError(f"unknown figure format {output_format!r}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    name = destination.stem
    if name.partition(".")[0].casefold() in _MODULE_NAMES:
        name = f"{name}_figure"
    with tempfile.TemporaryDirectory(prefix=".asymmetry-export-", dir=destination.parent) as work:
        staged = Path(work) / destination.name
        staged.mkdir()
        write_data(staged)
        script = staged / f"{name}.py"
        if script.exists() or (staged / f"{name}.{output_format}").exists():
            raise FileExistsError(f"a data file has the name of the script or figure: {name}")
        script.write_text(script_text(figure, f".{output_format}"), encoding="utf-8")
        poll()
        preview = Path(work) / "preview.pdf"
        render(script, preview, poll=poll)
        shutil.rmtree(staged / "__pycache__", ignore_errors=True)
        pdf = preview.read_bytes()
        files = tuple(destination / path.name for path in sorted(staged.iterdir()))
        poll()
        _publish(staged, destination, discard)
    return ExportedFolder(destination, files, pdf)
