"""Preview of a waterfall exported as a matplotlib figure folder."""

import tempfile
from pathlib import Path

import numpy as np

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.figure_export import export_folder
from asymmetry.gui.panels.plot_panel import PlotPanel
from asymmetry.gui.windows.export_preview import ExportPreview

from ._base import Scenario, register


def preview_of(build, name):
    """Export the figure that *build* describes as the app does and show what its script draws."""
    with tempfile.TemporaryDirectory() as folder:
        drawn = export_folder(
            Path(folder) / f"{name}.mplplot",
            lambda staged: build(staged, cancelled=lambda: False),
            output_format="pdf",
        ).preview
    preview = ExportPreview(None, title="Figure Preview")
    preview.status.setText(f"Figure exported to {name}.mplplot")
    preview.set_pdf(drawn)
    return preview


class FigurePreviewScenario(Scenario):
    name = "figure_preview"
    description = "Waterfall of synthetic runs and fits, exported and drawn by its own script"
    size = (1000, 820)

    def build(self):
        panel = PlotPanel()
        panel.set_overlay_enabled(True)
        panel.set_waterfall_enabled(True)
        rng = np.random.default_rng(7)
        time = np.linspace(0.05, 10, 100)
        runs = []
        for index in range(4):
            curve = 22 * np.exp(-0.12 * (index + 1) * time) * np.cos((0.8 + 0.4 * index) * time)
            error = 0.3 + 0.08 * time
            run = 5201 + index
            runs.append(MuonDataset(time, rng.normal(curve, error), error, {"run_number": run}))
            panel._fit_curves[run] = (time, curve, "Oscillation")
        panel.plot_datasets(runs)
        preview = preview_of(
            panel.exports.plot_figure(panel.exports.view_payloads()).build, "waterfall"
        )
        panel.deleteLater()
        return preview


register(FigurePreviewScenario())
