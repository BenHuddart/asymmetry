"""Design-handoff visual grammar: dock headers, joined segments, tabs, status."""

from __future__ import annotations

import os

import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QTabWidget

from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.styles import tokens
from asymmetry.gui.styles.typography import status_font
from asymmetry.gui.styles.widgets import (
    build_primary_button_qss,
    build_segmented_cell_qss,
    build_segmented_container_qss,
)
from asymmetry.gui.widgets.dock_header import DockHeader


@pytest.fixture
def win(qapp: QApplication) -> MainWindow:
    w = MainWindow()
    w.show()
    qapp.processEvents()
    return w


# ── dock headers replace (never duplicate) the Qt title bar ──────────────────


def test_log_and_browser_docks_use_custom_title_bars(win: MainWindow) -> None:
    """setTitleBarWidget REPLACES the native title — one header, never two."""
    assert isinstance(win._dock_log.titleBarWidget(), DockHeader)
    assert isinstance(win._dock_data_browser.titleBarWidget(), DockHeader)
    # windowTitle stays set for menus/tabs/floating chrome.
    assert win._dock_log.windowTitle()
    assert win._dock_data_browser.windowTitle()


def test_log_header_counts_entries(win: MainWindow) -> None:
    before = win._log_panel.entry_count()
    win._log_panel.log("hello", tag="load")
    assert win._log_panel.entry_count() == before + 1
    assert f"{before + 1} entries" in win._dock_log.titleBarWidget()._meta_label.text()


def test_browser_header_shows_selection_count(win: MainWindow) -> None:
    win._update_status_selection()
    # No data loaded → meta stays empty rather than reading "0 of 0".
    assert win._browser_dock_header._meta_label.text() == ""


def test_dock_header_close_feeds_closed_tab_memory(win: MainWindow, qapp: QApplication) -> None:
    """The custom close button raises a real Close event (dock.close())."""
    win._on_show_log()
    win._dock_log.close()
    qapp.processEvents()
    assert not win._dock_log.isVisible()
    win._on_show_log()
    assert win._dock_log.isVisible()


# ── inspector tabs: top position ─────────────────────────────────────────────


def test_right_dock_area_tabs_are_north(win: MainWindow) -> None:
    assert win.tabPosition(Qt.DockWidgetArea.RightDockWidgetArea) == QTabWidget.TabPosition.North


# ── joined segmented control QSS ─────────────────────────────────────────────


def test_segmented_cells_only_round_outer_corners() -> None:
    first = build_segmented_cell_qss(first=True, last=False)
    middle = build_segmented_cell_qss(first=False, last=False)
    last = build_segmented_cell_qss(first=False, last=True)
    assert "border-top-left-radius: 3px" in first
    assert "border-top-right-radius: 0px" in first
    assert "border-top-left-radius: 0px" in middle
    assert "border-top-right-radius: 0px" in middle
    assert "border-top-right-radius: 3px" in last
    # Internal dividers on all but the last cell.
    assert "border-right: 1px solid" in first
    assert "border-right: 1px solid" in middle
    assert "border-right" not in last.split("QPushButton:checked")[0].replace(
        "border-top-right-radius", ""
    ).replace("border-bottom-right-radius", "")


def test_segmented_container_owns_the_outer_border() -> None:
    qss = build_segmented_container_qss()
    assert f"border: 1px solid {tokens.BORDER}" in qss
    assert "border-radius: 4px" in qss


@pytest.mark.styled
def test_domain_buttons_live_in_joined_cells(win: MainWindow) -> None:
    for btn in win._domain_buttons:
        ss = btn.styleSheet()
        assert "font-weight: 600" in ss
        assert "border: none" in ss  # cells are borderless; the frame owns it


# ── primary action treatment ─────────────────────────────────────────────────


def test_primary_button_qss_is_accent_tinted() -> None:
    qss = build_primary_button_qss()
    assert tokens.ACCENT_SOFT in qss
    assert tokens.ACCENT in qss
    assert "QPushButton:disabled" in qss


@pytest.mark.styled
def test_panel_primary_actions_carry_the_treatment(win: MainWindow) -> None:
    assert tokens.ACCENT in win._fourier_panel._fft_btn.styleSheet()
    assert tokens.ACCENT in win._alc_fit_panel._build_btn.styleSheet()


# ── status bar additions ─────────────────────────────────────────────────────


def test_status_bar_has_state_dot_and_chi2_slot(win: MainWindow) -> None:
    assert win._status_state_label.text() == "● Idle"
    assert win._status_chi2_label.text() == ""
    font = status_font()
    for label in (
        win._status_state_label,
        win._status_sel_label,
        win._status_batch_message_label,
        win._status_coords_label,
        win._status_chi2_label,
    ):
        assert label.parentWidget() is win.statusBar()
        assert label.font().pointSizeF() == pytest.approx(font.pointSizeF())
        assert label.font().families() == font.families()
    win._set_status_state("Computing MaxEnt…")
    assert win._status_state_label.text() == "● Computing MaxEnt…"
    win._set_status_state("Idle")
    assert win._status_state_label.text() == "● Idle"


def test_cursor_coords_do_not_duplicate_chi2(win: MainWindow) -> None:
    """χ²/ν lives in its own label; the coords read-out must not repeat it."""
    win._status_chi2_label.setText("χ²/ν = 1.23")
    win._on_cursor_coords_changed({"x": 3.4, "y": 12.8})
    assert "χ²" not in win._status_coords_label.text()


def test_cursor_readout_renders_snr_peak_and_window(win: MainWindow) -> None:
    """The cursor payload's S/N, parabolic peak and windowed average render."""
    win._on_cursor_coords_changed(
        {
            "x": 2.5,
            "y": 1.8,
            "snr": 12.3,
            "peak": (2.47, 1.83),
            "window": (0.42, 0.03, 128),
        }
    )
    text = win._status_coords_label.text()
    assert "S/N = 12.3" in text
    assert "peak 2.470" in text
    assert "128 pts" in text


def test_cursor_readout_clears_on_none(win: MainWindow) -> None:
    win._on_cursor_coords_changed({"x": 1.0, "y": 2.0})
    assert win._status_coords_label.text()
    win._on_cursor_coords_changed(None)
    assert win._status_coords_label.text() == ""


def test_sync_available_views_preserves_reconstruction(win: MainWindow, qapp: QApplication) -> None:
    """Regression: the availability rewrite dropped the result-backed
    reconstruction token on every domain click, killing the MaxEnt panel's
    reconstruction toggle."""
    import numpy as np

    from asymmetry.core.data.dataset import MuonDataset

    t = np.linspace(0, 8, 50)
    ds = MuonDataset(
        time=t,
        asymmetry=np.zeros(50),
        error=np.ones(50) * 0.01,
        metadata={"run_number": 4242},
    )
    win._current_dataset = ds
    win._maxent_reconstruction_datasets = lambda run_number: [ds] if int(run_number) == 4242 else []
    win._sync_available_views()
    assert win._plot_workspace.is_view_enabled("reconstruction")


def test_deck_docks_use_slim_title_bars(win: MainWindow, qapp: QApplication) -> None:
    """Tabified deck docks show buttons-only headers while docked — the tab
    strip above already names the pane, so no repeated 'Fit' title."""
    for dock in (win._dock_fit, win._dock_fourier, win._dock_fit_parameters):
        header = dock.titleBarWidget()
        assert isinstance(header, DockHeader)
        assert not header._title_label.isVisible()
    # Floating restores the title (tracking windowTitle), since the tab bar
    # is no longer there to identify the pane.
    win._dock_fit.setFloating(True)
    qapp.processEvents()
    try:
        assert win._dock_fit.titleBarWidget()._title_label.isVisible()
        assert win._dock_fit.titleBarWidget()._title_label.text() == "FIT"
    finally:
        win._dock_fit.setFloating(False)


def test_toolbar_cluster_captions_are_uppercase(win: MainWindow) -> None:
    """Deliberate handoff deviation: stacked uppercase domain captions."""
    from PySide6.QtWidgets import QLabel

    texts = {label.text() for label in win._main_toolbar.findChildren(QLabel)}
    assert "TIME DOMAIN" in texts
    assert "FREQUENCY DOMAIN" in texts


@pytest.mark.styled
def test_toolbar_captions_stay_with_controls_on_overflow(
    win: MainWindow, qapp: QApplication
) -> None:
    from PySide6.QtWidgets import QLabel

    toolbar = win._main_toolbar
    labels = {label.text(): label for label in toolbar.findChildren(QLabel)}
    for width in (1400, 1000):
        win.resize(width, 900)
        qapp.processEvents()
        for title, controls in (
            ("SAVED VIEWS", win._view_mode_buttons),
            ("BUNCH", [win._view_bunch_spin]),
        ):
            heading = labels[title]
            for control in controls:
                assert heading.isVisible() == control.isVisible()
                if control.isVisible():
                    assert (
                        heading.mapTo(toolbar, heading.rect().bottomLeft()).y()
                        < control.mapTo(toolbar, control.rect().topLeft()).y()
                    )


@pytest.mark.styled
def test_browser_headers_match_handoff(win: MainWindow) -> None:
    """Plain upright units, no resting sort arrow, slimmer numeric columns."""
    browser = win._data_browser
    assert browser._COLUMNS == ["Run", "Title", "T (K)", "B (G)"]
    header = browser._table.horizontalHeader()
    assert not header.isSortIndicatorShown()
    assert header.sectionSize(0) <= 100
    assert header.sectionSize(2) <= 60
    assert header.sectionSize(3) <= 60


@pytest.mark.styled
@pytest.mark.parametrize("font_pixels", [None, 14])
def test_bunch_fits_default_toolbar(
    win: MainWindow, qapp: QApplication, font_pixels: int | None
) -> None:
    toolbar = win._main_toolbar
    if font_pixels:
        toolbar.setStyleSheet(f"QToolButton, QPushButton {{ font-size: {font_pixels}px; }}")
    win.resize(1400, 900)
    qapp.processEvents()
    spin = win._view_bunch_spin
    assert spin.isVisible(), toolbar.sizeHint()
    assert spin.visibleRegion().boundingRect() == spin.rect()
