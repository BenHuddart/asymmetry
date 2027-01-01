"""Figures exported as a folder: a matplotlib script, its data files and the rendered figure.

Nothing here imports Qt or matplotlib. A render runs the script in a process of its own.
"""

from asymmetry.figure_export.figure import (
    Axes,
    Band,
    Curve,
    Figure,
    Guide,
    MathText,
    Note,
    Points,
    Span,
    Stack,
)
from asymmetry.figure_export.folder import FORMATS, ExportedFolder, export_folder, is_occupied
from asymmetry.figure_export.render import RenderError
from asymmetry.figure_export.script import script_text

__all__ = [
    "FORMATS",
    "Axes",
    "Band",
    "Curve",
    "ExportedFolder",
    "Figure",
    "Guide",
    "MathText",
    "Note",
    "Points",
    "RenderError",
    "Span",
    "Stack",
    "export_folder",
    "is_occupied",
    "script_text",
]
