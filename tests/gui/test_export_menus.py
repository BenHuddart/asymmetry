"""Every export menu leads with the matplotlib figure and still reaches GLE."""

import pytest
from PySide6.QtWidgets import QMessageBox

from asymmetry.gui.exports import global_fit, main_plot, trend
from asymmetry.gui.panels.plot_panel import PlotPanel
from tests.gui.test_figure_export import dataset
from tests.gui.test_global_figure_export import global_window, select_local
from tests.gui.test_trend_figure_export import trend_panel

pytestmark = pytest.mark.gui


def _main_plot(domain):
    panel = PlotPanel(domain=domain)
    panel.plot_dataset(dataset(1, plot_domain=domain))
    return panel, panel._export_gle_btn.menu()


def _trend():
    panel = trend_panel()
    return panel, panel._more_button.menu()


def _global_fit(qapp, button):
    window = global_window(qapp)
    select_local(window, "b")
    return window, getattr(window, button).menu()


SURFACES = {
    "time": lambda qapp: _main_plot("time"),
    "frequency": lambda qapp: _main_plot("frequency"),
    "trend": lambda qapp: _trend(),
    "group fits": lambda qapp: _global_fit(qapp, "_export_btn"),
    "local parameters": lambda qapp: _global_fit(qapp, "_export_local_btn"),
}


@pytest.mark.parametrize("surface", SURFACES)
def test_export_figure_comes_first_and_gle_stays(qapp, monkeypatch, surface):
    reached = []
    for module in (main_plot, trend, global_fit):
        for exporter in ("run_figure_export", "run_gle_export"):
            monkeypatch.setattr(
                module, exporter, lambda *_args, _name=exporter, **_kwargs: reached.append(_name)
            )
    owner, menu = SURFACES[surface](qapp)
    first, *others = menu.actions()
    assert first.text() == "Export figure…"
    first.trigger()
    assert reached == ["run_figure_export"]
    gle = [action for action in others if "GLE" in action.text()]
    assert gle
    for action in gle:
        action.trigger()
    assert reached == ["run_figure_export"] + ["run_gle_export"] * len(gle)
    owner.close()


@pytest.mark.parametrize("name", ["export_figure", "export_gle"])
def test_an_empty_plot_is_explained(qapp, monkeypatch, name):
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: messages.append(args[2]))
    getattr(PlotPanel().exports, name)()
    assert len(messages) == 1 and "No plotted data" in messages[0]
