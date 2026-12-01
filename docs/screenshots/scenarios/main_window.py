"""Main window hero shot: EuO ZF temperature scan loaded with one run selected.

Shows the WiMDA-style layout (data browser left, plot centre, fit panel
right docked) populated with the six-temperature EuO ferromagnet scan
crossing Tc=69 K (Blundell PRB 81, 092407, 2010 — textbook Fig 6.6). The
selected run sits at T=65 K, just inside the ordered state, where the
spontaneous-field precession is at its slowest and the critical damping
is largest — making the time-domain signature of the order parameter
clearly visible.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget
from shiboken6 import isValid

from ..data import make_euo_tf_tscan
from ._base import Scenario, register


class MainWindowScenario(Scenario):
    name = "main_window"
    description = "EuO temperature scan with held limits and the default six-line Log dock."
    size = (1500, 920)

    def build(self) -> QWidget:
        from asymmetry.gui.shell import ProjectShell

        # Through the shell so the hero shot shows the project tab strip.
        shell = ProjectShell()
        shell.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        window = shell.add_project()
        # Surface the fit dock so the full WiMDA-style layout is visible.
        window._on_fit()
        # Wider data-browser dock so Run/Title/T(K)/B(G) all fit.
        window.resizeDocks([window._dock_data_browser], [380], Qt.Orientation.Horizontal)
        for dataset in make_euo_tf_tscan():
            window._data_browser.add_dataset(dataset)
        window._on_dataset_selected(3003)  # T=65 K, just below Tc
        limits = window._plot_panel.get_view_limits()
        window._plot_panel.set_view_limits(*limits)
        window._on_dataset_selected(3004)
        window._on_dataset_selected(3003)
        return shell

    def teardown(self, widget: QWidget) -> None:
        # The base teardown clears `_dirty` on the widget itself; here the
        # pages carry it, and a dirty page's save prompt would block offscreen.
        for page in widget.pages():
            page._dirty = False
        super().teardown(widget)
        assert not isValid(widget), "Accepted close must destroy the shell during Qt teardown."


register(MainWindowScenario())
