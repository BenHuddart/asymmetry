"""Plot-panel grouping advisory banner for a TF-tagged run on longitudinal grouping."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt

from asymmetry.core.data.dataset import MuonDataset, Run
from asymmetry.core.fitting.models import MODELS
from asymmetry.core.simulate import BUILTIN_TEMPLATES, simulate_run
from asymmetry.core.workflow.reduction import ReductionSettings, reduce_run

from ._base import CaptureContext, Scenario, _process_events_for, register


def _tf_tagged_hifi_run() -> MuonDataset:
    """Build a reduced 64-channel HiFi ZF run carrying a ``TF`` file tag."""
    template = replace(
        BUILTIN_TEMPLATES["ideal_pulsed_fb"],
        n_bins=560,
        bin_width_us=0.016,
        t0_bin=10,
    ).build()
    simulated = simulate_run(
        template,
        MODELS["StaticGKT_ZF"].function,
        {"A0": 22.0, "Delta": 0.28, "baseline": 0.0},
        total_events=1.2e7,
        seed=966,
        run_number=4201,
    )
    run = Run(
        run_number=4201,
        histograms=simulated.histograms,
        metadata={
            "run_number": 4201,
            "title": "Synthetic HiFi ZF run (TF tag)",
            "instrument": "HIFI",
            "temperature": 10.0,
            "field": 0.0,
            "field_state": "TF",
            "field_direction": "Transverse",
        },
        grouping={**simulated.grouping, "grouping_preset": "Longitudinal"},
        source_file="HIFI00004201.nxs",
    )
    return reduce_run(run, ReductionSettings(rebin=4))


class GroupingHintBannerScenario(Scenario):
    name = "grouping_hint_banner"
    description = (
        "Plot panel showing the recorded-geometry grouping advisory banner on a "
        "TF-tagged HiFi run reduced with the Longitudinal preset."
    )
    size = (920, 680)

    def capture(self, ctx: CaptureContext) -> Path:  # noqa: D401
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        try:
            window._dock_data_browser.hide()
            window._dock_fit.hide()
            window._dock_fit_parameters.hide()
            window._dock_log.hide()
            window.resize(*self.size)
            window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
            window.show()

            dataset = _tf_tagged_hifi_run()
            window._data_browser.add_dataset(dataset)
            window._data_browser.select_runs([4201])
            _process_events_for(milliseconds=120)

            panel = window._plot_panel
            bar = panel._grouping_hint_bar
            assert bar.isVisibleTo(panel), "grouping hint bar must be visible"
            assert panel._grouping_hint_label.text() == (
                "File tag: TF · If transverse, consider Transverse (Vector). "
                '<a href="#grouping">Open Grouping…</a>'
            )

            pix = panel.grab()
            out_path = ctx.output_dir / f"{self.name}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if not pix.save(str(out_path), "PNG"):
                raise RuntimeError(f"Failed to save screenshot to {out_path}")
            return out_path
        finally:
            window._clear_dirty()
            window.close()
            window.deleteLater()
            _process_events_for(milliseconds=40)


register(GroupingHintBannerScenario())
