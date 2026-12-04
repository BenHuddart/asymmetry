"""Plot-panel grouping advisory banner for a TF-tagged run on longitudinal grouping."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.fitting.models import static_gkt_zf
from asymmetry.core.utils.constants import MUON_LIFETIME_US

from ._base import Scenario, register


def _tf_tagged_hifi_run() -> MuonDataset:
    """Build a 64-channel HiFi run on longitudinal grouping with a ``TF`` file tag."""
    rng = np.random.default_rng(966)
    bin_width = 0.016
    n_bins = 500
    t = np.arange(n_bins, dtype=float) * bin_width
    asym = static_gkt_zf(t, 0.22, 0.28)
    decay = 4000.0 * np.exp(-t / MUON_LIFETIME_US)
    fwd_mean = decay * (1.0 + asym)
    bwd_mean = decay * (1.0 - asym)
    histograms = [
        Histogram(counts=rng.poisson(fwd_mean).astype(float), bin_width=bin_width)
        for _ in range(32)
    ] + [
        Histogram(counts=rng.poisson(bwd_mean).astype(float), bin_width=bin_width)
        for _ in range(32)
    ]
    metadata = {
        "run_number": 4201,
        "title": "Synthetic HiFi ZF run (TF tag)",
        "instrument": "HIFI",
        "temperature": 10.0,
        "field": 0.0,
        "field_state": "TF",
        "field_direction": "Transverse",
    }
    grouping = {
        "groups": {1: list(range(1, 33)), 2: list(range(33, 65))},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "first_good_bin": 0,
        "last_good_bin": n_bins - 1,
        "bunching_factor": 4,
        "deadtime_correction": False,
        "grouping_preset": "Longitudinal",
    }
    run = Run(
        run_number=4201,
        histograms=histograms,
        metadata=dict(metadata),
        grouping=grouping,
    )
    return MuonDataset(
        time=t,
        asymmetry=asym * 100.0,
        error=np.full_like(t, 0.5),
        metadata=dict(metadata),
        run=run,
    )


class GroupingHintBannerScenario(Scenario):
    name = "grouping_hint_banner"
    description = (
        "Main window showing the recorded-geometry grouping advisory banner on a "
        "TF-tagged HiFi run using the Longitudinal preset."
    )
    size = (1440, 820)

    def build(self) -> QWidget:
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        window.resizeDocks([window._dock_data_browser], [320], Qt.Orientation.Horizontal)
        dataset = _tf_tagged_hifi_run()
        window._data_browser.add_dataset(dataset)
        window._data_browser.select_runs([4201])
        bar = window._plot_panel._grouping_hint_bar
        assert bar.isVisibleTo(window._plot_panel), "grouping hint bar must be visible"
        assert window._plot_panel._grouping_hint_label.text() == (
            "File tag: TF · If transverse, consider Transverse (Vector). "
            '<a href="#grouping">Open Grouping…</a>'
        )
        return window


register(GroupingHintBannerScenario())
