"""Independent gleplot figures without its module-level current-figure state."""

from copy import deepcopy

from asymmetry.gui.utils.gle_export import extract_gle_data_dependencies
from asymmetry.gui.utils.recipe_export import write_export_version


def gle_figure(glp, **kwargs):
    """Capture independent configurations for each worker's figure."""
    for key in ("style", "graph", "marker"):
        if kwargs.get(key) is None:
            kwargs[key] = deepcopy(getattr(glp.GlobalConfig, f"get_{key}")())
    # Joining samples with straight segments introduces no spline extrema.
    kwargs["graph"].smooth_curves = False
    return glp.Figure(**kwargs)


def save_gle_figure(figure, path, *, output_format="pdf", preserve_alpha=False):
    """Use a white native backdrop when independent fills cannot overlap."""
    figure.style.opaque_backdrop = None if output_format == "svg" or preserve_alpha else "white"
    cairo = output_format == "svg" or figure.requires_cairo()
    if cairo:
        # Cairo rejects GLE's PostScript default; this face preserves ASCII glyphs.
        figure.style.font = "texcmtt"
    figure.savefig(str(path))
    for name in extract_gle_data_dependencies(path):
        _stamp_generated_table(path.with_name(name))
    return cairo


def _stamp_generated_table(path):
    """State the exporting version in a table gleplot wrote; our own already do."""
    table = path.read_text(encoding="utf-8")
    if not table.startswith("!"):
        with open(path, "w", encoding="utf-8") as stream:
            write_export_version(stream)
            stream.write(table)


def gle_subplots(glp, *, nrows, ncols, figsize, sharex=False):
    """Build a rectangular set of axes on one independent figure."""
    figure = gle_figure(glp, figsize=figsize, sharex=sharex)
    axes = []
    for index in range(nrows * ncols):
        axes.append(figure.add_subplot(nrows, ncols, index + 1))
    return figure, axes
