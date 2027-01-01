"""Write, draw and publish an exported figure folder."""

from __future__ import annotations

import contextlib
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
    """A finished export, its figure as PDF bytes, and where the folder it replaced now is."""

    path: Path
    files: tuple[Path, ...]
    preview: bytes
    replaced: Path | None


def is_occupied(destination: Path) -> bool:
    """Return whether an export to *destination* would replace anything but an empty folder."""
    if destination.is_symlink() or not destination.is_dir():
        return os.path.lexists(destination)
    return any(destination.iterdir())


def _publish(staged: Path, destination: Path, replace: bool) -> Path | None:
    """Move *staged* to *destination* and return the new path of whatever was there."""
    if not os.path.lexists(destination):
        os.rename(staged, destination)
        return None
    occupied = is_occupied(destination)
    if occupied and not replace:
        raise FileExistsError(f"{destination} already exists")
    names = (f"{destination.stem} (replaced {n}){destination.suffix}" for n in count(1))
    earlier = next(path for path in map(destination.with_name, names) if not os.path.lexists(path))
    os.rename(destination, earlier)
    try:
        os.rename(staged, destination)
    except BaseException:
        os.rename(earlier, destination)
        raise
    if not occupied:
        with contextlib.suppress(OSError):  # the export is in place, so it has succeeded
            earlier.rmdir()
            return None
    return earlier


def export_folder(
    destination: Path,
    build: Callable[[Path], Figure],
    *,
    output_format: str,
    poll: Callable[[], None] = lambda: None,
    replace: bool = False,
) -> ExportedFolder:
    """Write a figure and its data to a new folder at *destination*, and draw it.

    ``build`` writes the data files to the folder it is given and returns the figure. ``poll``
    raises to cancel. The work happens in a private folder that is moved into place once the
    figure has been drawn, so a failed or cancelled export changes nothing at *destination*.
    With ``replace``, what was there is renamed beside the new folder and never deleted; without
    it, a destination with any contents raises :class:`FileExistsError`.
    """
    if output_format not in FORMATS:
        raise ValueError(f"unknown figure format {output_format!r}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    name = destination.stem
    if name.partition(".")[0].casefold() in _MODULE_NAMES:
        name = f"{name}_figure"
    with tempfile.TemporaryDirectory(
        prefix=".asymmetry-export-", dir=destination.parent, ignore_cleanup_errors=True
    ) as work:
        staged = Path(work) / destination.name
        staged.mkdir()
        figure = build(staged)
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
        replaced = _publish(staged, destination, replace)
    return ExportedFolder(destination, files, pdf, replaced)
