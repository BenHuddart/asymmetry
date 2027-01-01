"""Run an exported figure script in this process, to inspect what it draws."""

from pathlib import Path


def run_figure_script(source: str, folder: Path):
    """Return the matplotlib figure made by *source* as if it were a script in *folder*."""
    import matplotlib
    import matplotlib.pyplot as plt

    drawing = source.rpartition("fig.savefig")[0]
    scope = {"__file__": str(folder / "script.py")}
    with matplotlib.rc_context():
        exec(compile(drawing, "script.py", "exec"), scope)
        scope["fig"].canvas.draw()
    plt.close(scope["fig"])
    return scope["fig"]
