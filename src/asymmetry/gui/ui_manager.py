"""Standard project dock visibility and layout."""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QDockWidget, QMainWindow


class UIManager(QObject):
    """Own standard dock visibility and layout for one project."""

    def __init__(self, main_window: QMainWindow):
        super().__init__(main_window)
        self._window = main_window

    def show_panel(self, panel_key: str) -> None:
        """Show a panel in the standard dock layout."""
        dock = self._panel_dock(panel_key)
        dock.show()
        dock.raise_()

    def reset_layout(self) -> None:
        """Reset dock layout to the compact-friendly default shell.

        The inspector deck keeps its canonical tab order (Spectrum → Fit →
        Parameters); the main window re-applies per-representation visibility
        on top of this via _apply_inspector_for_domain.
        """
        window = self._window
        default_areas = (
            (window._dock_data_browser, Qt.DockWidgetArea.LeftDockWidgetArea),
            (window._dock_fourier, Qt.DockWidgetArea.RightDockWidgetArea),
            (window._dock_fit, Qt.DockWidgetArea.RightDockWidgetArea),
            (window._dock_fit_parameters, Qt.DockWidgetArea.RightDockWidgetArea),
            (window._dock_log, Qt.DockWidgetArea.BottomDockWidgetArea),
        )
        for dock, area in default_areas:
            window.addDockWidget(area, dock)
            dock.setFloating(False)
        window.tabifyDockWidget(window._dock_fourier, window._dock_fit)
        window.tabifyDockWidget(window._dock_fit, window._dock_fit_parameters)

        defaults = self._default_full_visibility()
        window._dock_data_browser.setVisible(defaults["data"])
        window._dock_fit.setVisible(defaults["fit"])
        window._dock_fourier.setVisible(defaults["fourier"])
        window._dock_fit_parameters.setVisible(defaults["fit_parameters"])
        window._dock_log.setVisible(defaults["log"])
        window.resizeDocks([window._dock_data_browser], [330], Qt.Orientation.Horizontal)

    def _panel_dock(self, panel_key: str) -> QDockWidget:
        return {
            "data": self._window._dock_data_browser,
            "fit": self._window._dock_fit,
            "fourier": self._window._dock_fourier,
            "fit_parameters": self._window._dock_fit_parameters,
            "log": self._window._dock_log,
        }[panel_key]

    def _default_full_visibility(self) -> dict[str, bool]:
        # The inspector deck (fit/parameters) is visible by default; the
        # Spectrum dock joins it only for frequency views, applied by the main
        # window's _apply_inspector_for_domain on top of these defaults.
        return {
            "data": True,
            "fit": True,
            "fourier": False,
            "fit_parameters": True,
            "log": False,
        }
