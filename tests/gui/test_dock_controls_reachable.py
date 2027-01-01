"""Regression for branch ``fix/dock-responsive``: the right inspector dock.

Round-2 GUI finding (``_findings/windows-gui/`` + ``GUI_LORE.md``): the
right-hand inspector dock clipped at the maximised screen edge and would not
widen. The dock opened squeezed to ~236 px — *below* the inspector panels'
minimum width (the Parameters panel needs ~332) — so controls fell off the
right edge: the per-Y-parameter **Model Fit** buttons (``FitParametersPanel``)
and the MaxEnt Min/Max-frequency + Time Start/End fields (``MaxEntPanel``). The
plot|dock splitter was a no-op, so there was no way to recover the width.

Root cause was the dock container, not the panels (they already contain their
own ``QScrollArea``\\s). Two coupled defects: dock widths set in ``__init__`` did
not stick (the layout was not settled yet) so the deck opened at its squeezed
minimum, and the deck could not be widened afterwards. The fix (see
``MainWindow.showEvent`` / ``_apply_default_dock_sizes`` and
``INSPECTOR_DOCK_DEFAULT_WIDTH``) re-applies a controls-fitting default width
once the window is shown, and resizes the three tabified right docks as a group
so the splitter widens them. The default width is now adaptive (font-metric
minimum, a fraction of the window width in between, capped so the plot stays
dominant); tests read it from ``MainWindow._inspector_default_width`` rather than
a fixed pixel constant.

These tests drive the *real* ``MainWindow`` dock layout (a standalone panel
already scrolls and so cannot reproduce the integration bug — that is why the
previous proxy test was skipped).
"""

from __future__ import annotations

import os

import pytest

pytestmark = [pytest.mark.gui, pytest.mark.styled]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QScrollArea, QStyle, QTextEdit

from asymmetry.gui.mainwindow import MainWindow
from tests.gui.test_run_switch_responsiveness import _grouped_dataset

#: The squeezed width the dock opened at while the bug was live. The fix must
#: clear this comfortably so the panels' controls are not clipped.
_CLIPPED_DOCK_WIDTH = 236


def _settle(app: QApplication, times: int = 6) -> None:
    """Pump the event loop so the deferred first-show dock resize fires."""
    for _ in range(times):
        app.processEvents()


@pytest.fixture
def app(qapp) -> QApplication:
    return qapp


@pytest.fixture
def shown_window(app: QApplication):
    """A MainWindow shown at a maximised-like width with its layout settled."""
    window = MainWindow()
    window.resize(1600, 850)  # room for the full default deck width
    window.show()
    _settle(app)
    try:
        yield window, app
    finally:
        window.close()
        window.deleteLater()


def _deck_region_width(window: MainWindow) -> int:
    """Measure the inspector pane presented within the main window."""
    widths = [
        dock.width()
        for dock in (window._dock_fit, window._dock_fourier, window._dock_fit_parameters)
        if dock.isVisible() and not dock.isFloating() and window.rect().contains(dock.pos())
    ]
    return max(widths, default=0)


def _reset_layout_from_menu(window: MainWindow) -> None:
    view_action = next(action for action in window.menuBar().actions() if action.text() == "&View")
    reset_action = next(
        action for action in view_action.menu().actions() if action.text() == "Reset layout"
    )
    reset_action.trigger()


def test_inspector_deck_opens_at_controls_fitting_width(shown_window) -> None:
    """The deck must open wide enough to show its controls, not the squeezed min."""
    window, _app = shown_window
    # Comfortably past the clipped width, and up to the adaptive default.
    assert _deck_region_width(window) > _CLIPPED_DOCK_WIDTH
    assert _deck_region_width(window) >= window._inspector_default_width() - 1


def test_inspector_deck_is_widenable(shown_window) -> None:
    """The plot|dock splitter must widen the deck (it was a no-op when maximised).

    Exercised through ``resizeDocks`` on the tabified right-dock group, which
    walks the same relayout path as a manual separator drag. The window is given
    extra room first so the widen is not capped by the central plot's minimum.
    """
    window, app = shown_window
    window.resize(2000, 850)
    _settle(app, 3)
    group = [window._dock_fit, window._dock_fourier, window._dock_fit_parameters]
    before = _deck_region_width(window)
    window.resizeDocks(group, [620, 620, 620], Qt.Orientation.Horizontal)
    _settle(app, 3)
    after = _deck_region_width(window)
    assert after > before
    assert after >= 560  # reached most of the requested 620


def test_inspector_deck_keeps_its_width_across_views(shown_window) -> None:
    window, app = shown_window
    assert not window._plot_workspace.is_view_enabled("maxent")
    dataset = _grouped_dataset(7)
    window._data_browser.add_dataset(dataset)
    window._data_browser.select_runs({dataset.run_number})
    group = [window._dock_fit, window._dock_fourier, window._dock_fit_parameters]
    window.resizeDocks(group, [500] * len(group), Qt.Orientation.Horizontal)
    _settle(app)
    assert _deck_region_width(window) == pytest.approx(500, abs=2)

    widths = []
    for view in ("frequency", "fb_asymmetry", "maxent", "fb_asymmetry"):
        window._plot_workspace.set_active_view(view)
        _settle(app)
        assert window._plot_workspace.active_view() == view
        widths.append(_deck_region_width(window))

    assert widths == pytest.approx([500] * 4, abs=2)


def test_inspector_view_switch_keeps_width_after_narrowing_a_different_tab(shown_window) -> None:
    window, app = shown_window
    group = [window._dock_fit, window._dock_fourier, window._dock_fit_parameters]
    window._dock_fit.raise_()
    window.resizeDocks(group, [500] * len(group), Qt.Orientation.Horizontal)
    _settle(app)
    assert _deck_region_width(window) == pytest.approx(500, abs=2)

    window._dock_fit_parameters.raise_()
    _settle(app)
    window.resizeDocks(group, [_CLIPPED_DOCK_WIDTH] * len(group), Qt.Orientation.Horizontal)
    _settle(app)
    assert _deck_region_width(window) == pytest.approx(_CLIPPED_DOCK_WIDTH, abs=2)

    window._plot_workspace.set_active_view("frequency")
    _settle(app)
    assert _deck_region_width(window) == pytest.approx(_CLIPPED_DOCK_WIDTH, abs=2)
    window._plot_workspace.set_active_view("fb_asymmetry")
    _settle(app)
    assert _deck_region_width(window) == pytest.approx(_CLIPPED_DOCK_WIDTH, abs=2)


def test_view_switch_preserves_independently_docked_inspector_widths(shown_window) -> None:
    window, app = shown_window
    fit, spectrum = window._dock_fit, window._dock_fourier
    parameters = window._dock_fit_parameters
    window._plot_workspace.set_active_view("frequency")
    _settle(app)
    window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, parameters)
    window.resizeDocks([parameters, fit, spectrum], [600, 290, 290], Qt.Orientation.Horizontal)
    _settle(app)
    assert spectrum in window.tabifiedDockWidgets(fit)
    assert not window.tabifiedDockWidgets(parameters)
    assert (parameters.width(), spectrum.width()) == pytest.approx((600, 290), abs=2)
    browser_width = window._dock_data_browser.width()

    for view, presented in (("fb_asymmetry", fit), ("frequency", spectrum)):
        window._plot_workspace.set_active_view(view)
        _settle(app)
        assert window._plot_workspace.active_view() == view
        assert (parameters.width(), presented.width()) == pytest.approx((600, 290), abs=2)
        assert window._dock_data_browser.width() == browser_width


def test_reset_layout_menu_restores_inspector_width_in_fft_view(shown_window) -> None:
    window, app = shown_window
    group = [window._dock_fit, window._dock_fourier, window._dock_fit_parameters]
    window.resizeDocks(group, [_CLIPPED_DOCK_WIDTH] * len(group), Qt.Orientation.Horizontal)
    _settle(app)
    assert _deck_region_width(window) < window._inspector_default_width() - 1
    window._plot_workspace.set_active_view("frequency")
    _settle(app)
    assert window._plot_workspace.active_view() == "frequency"
    assert _deck_region_width(window) < window._inspector_default_width() - 1

    _reset_layout_from_menu(window)
    _settle(app)

    assert _deck_region_width(window) >= window._inspector_default_width() - 1


def test_reset_layout_menu_redocks_every_panel_in_its_default_area(shown_window) -> None:
    window, app = shown_window
    window._plot_workspace.set_active_view("frequency")
    _settle(app)
    browser, log = window._dock_data_browser, window._dock_log
    areas = Qt.DockWidgetArea
    defaults = {
        browser: areas.LeftDockWidgetArea,
        log: areas.BottomDockWidgetArea,
        window._dock_fourier: areas.RightDockWidgetArea,
        window._dock_fit: areas.RightDockWidgetArea,
        window._dock_fit_parameters: areas.RightDockWidgetArea,
    }
    for dock in defaults:
        window.addDockWidget(areas.TopDockWidgetArea, dock)
        dock.setFloating(True)
    browser.resize(550, browser.height())
    log.resize(log.width(), 240)
    _settle(app)
    assert all(dock.isFloating() for dock in defaults)

    _reset_layout_from_menu(window)
    _settle(app)

    for dock, area in defaults.items():
        assert not dock.isFloating()
        assert window.dockWidgetArea(dock) == area
        assert dock.isVisible() is (dock is not log)
    assert browser.width() == pytest.approx(330, abs=2)
    window._on_show_log()
    _settle(app)
    text = log.findChild(QTextEdit)
    assert text.viewport().height() >= (
        6 * text.fontMetrics().lineSpacing() + 2 * text.document().documentMargin()
    )
    assert _deck_region_width(window) == pytest.approx(window._inspector_default_width(), abs=2)


def test_log_dock_default_height_and_deliberate_float_control(shown_window) -> None:
    window, app = shown_window
    window._on_show_log()
    _settle(app)
    dock = window._dock_log
    text = dock.findChild(QTextEdit)
    assert text.viewport().height() >= (
        6 * text.fontMetrics().lineSpacing() + 2 * text.document().documentMargin()
    )

    header = dock.titleBarWidget()
    start = header.rect().center()
    end = start - QPoint(0, 120)
    QTest.mousePress(header, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(header, end)
    QTest.mouseRelease(header, Qt.MouseButton.LeftButton, pos=end)
    _settle(app)
    assert not dock.isFloating()
    assert window.dockWidgetArea(dock) == Qt.DockWidgetArea.BottomDockWidgetArea

    toggle = next(button for button in header.findChildren(QPushButton) if button.text() == "↗")
    QTest.mouseClick(toggle, Qt.MouseButton.LeftButton)
    _settle(app)
    assert dock.isFloating()
    QTest.mouseClick(toggle, Qt.MouseButton.LeftButton)
    _settle(app)
    assert not dock.isFloating()
    assert window.dockWidgetArea(dock) == Qt.DockWidgetArea.BottomDockWidgetArea


def test_view_switch_preserves_floating_spectrum_and_docked_deck_width(shown_window) -> None:
    window, app = shown_window
    window._plot_workspace.set_active_view("frequency")
    _settle(app)
    spectrum = window._dock_fourier
    spectrum.setFloating(True)
    spectrum.resize(590, spectrum.height())
    group = [window._dock_fit, window._dock_fit_parameters]
    window.resizeDocks(group, [410] * len(group), Qt.Orientation.Horizontal)
    _settle(app)
    assert _deck_region_width(window) == pytest.approx(410, abs=2)

    for view, spectrum_visible in (("fb_asymmetry", False), ("frequency", True)):
        window._plot_workspace.set_active_view(view)
        _settle(app)
        assert spectrum.isFloating()
        assert spectrum.isVisible() == spectrum_visible
        assert spectrum.width() == pytest.approx(590, abs=2)
        assert _deck_region_width(window) == pytest.approx(410, abs=2)


@pytest.mark.parametrize(
    ("panel_attr", "owns_scroll_area"),
    [
        # The dock's shared inspector scroll area owns scrolling for this panel.
        ("_fit_parameters_panel", False),
        ("_maxent_panel", True),
    ],
)
def test_clipped_panels_keep_a_scroll_fallback_in_the_dock(
    shown_window, panel_attr, owns_scroll_area
) -> None:
    """Each panel that clipped is reachable through a QScrollArea, so a narrow
    dock scrolls rather than clipping.

    Together with the controls-fitting default width and the widenable splitter,
    this is the design intent: at a usable width the controls show outright, and
    below it the panel scrolls rather than clipping silently.
    """
    window, _app = shown_window
    panel = getattr(window, panel_attr)
    if owns_scroll_area:
        # MaxEntPanel embeds its own QScrollArea, so when the dock is dragged
        # below the panel's natural width its controls scroll into reach
        # rather than clipping silently.
        assert panel.findChild(QScrollArea) is not None
        return
    # FitParametersPanel only owns bounded internal scroll areas (SeriesChipStrip, TrendLegendStrip);
    # the dock's ancestor QScrollArea still owns fallback scrolling for the panel.
    assert [
        area
        for area in panel.findChildren(QScrollArea)
        if area.objectName() not in {"seriesChipStrip", "trendLegendStrip"}
    ] == []
    ancestor = panel.parentWidget()
    while ancestor is not None and not isinstance(ancestor, QScrollArea):
        ancestor = ancestor.parentWidget()
    assert isinstance(ancestor, QScrollArea)


def test_default_width_clears_the_parameters_panel_minimum(shown_window) -> None:
    """The deck's default must fit the widest pane in it, not just the fraction.

    On a 13-inch window ``0.20 × width`` lands under what the Parameters panel's
    rails need, so the deck opened with a horizontal scrollbar over the x rail.
    The default now floors at that panel's own minimum plus the dock scroll
    area's vertical scrollbar.
    """
    window, app = shown_window
    window.resize(1470, 850)
    _settle(app, 3)
    panel = window._fit_parameters_panel
    scrollbar = window.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)

    assert window._inspector_default_width() >= panel.minimumSizeHint().width() + scrollbar
