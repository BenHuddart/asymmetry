"""The integral-scan page's time strip: window dragging and its fit-range echo."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.panels.integral_scan_panel import IntegralTimeStrip
from tests.gui.test_integral_scan_gui import _ds, _enter_alc

pytestmark = [pytest.mark.gui, pytest.mark.styled]


@pytest.fixture
def mainwindow(qapp) -> MainWindow:
    return MainWindow()


def test_integral_strip_release_ignores_nonleft_button(qapp: QApplication):
    # A right/middle release mid-drag must not commit a window; the left drag
    # stays live until the left button releases.
    strip = IntegralTimeStrip()
    strip.resize(600, 200)
    t = np.linspace(0.0, 10.0, 100)
    strip.show_dataset(t, np.zeros_like(t))
    strip.set_window(2.0, 8.0)
    strip._canvas.draw()
    committed: list[tuple[float, float]] = []
    strip.window_edited.connect(lambda a, b: committed.append((a, b)))

    px, _ = strip._ax.transData.transform((8.0, 0.0))
    strip._on_press(SimpleNamespace(inaxes=strip._ax, button=1, x=px, xdata=8.0))
    mvx, _ = strip._ax.transData.transform((5.0, 0.0))
    strip._on_motion(SimpleNamespace(inaxes=strip._ax, button=1, x=mvx, xdata=5.0))
    strip._on_release(SimpleNamespace(inaxes=strip._ax, button=3, x=mvx, xdata=5.0))
    assert committed == []  # non-left release does not commit
    assert strip._drag_edge is not None  # drag still live
    strip._on_release(SimpleNamespace(inaxes=strip._ax, button=1, x=mvx, xdata=5.0))
    assert committed == [(2.0, 5.0)]  # left release commits


def test_integral_strip_syncs_with_fit_range(mainwindow: MainWindow, monkeypatch):
    # The strip mirrors the canonical fit-range (the time plot panel) in both
    # directions: panel -> strip echo, and strip drag -> panel + spinboxes.
    mw = mainwindow
    _enter_alc(mw, monkeypatch)
    mw._plot_panel.set_fit_range(0.5, 7.0)
    strip = mw._integral_time_strip
    assert strip.window() == (0.5, 7.0)

    strip.window_edited.emit(1.0, 5.0)
    assert mw._plot_panel.get_fit_range() == (1.0, 5.0)
    assert mw._alc_fit_panel._min_spin.value() == pytest.approx(1.0)
    assert mw._alc_fit_panel._max_spin.value() == pytest.approx(5.0)
    assert strip.window() == (1.0, 5.0)


def test_integral_strip_tracks_selection_dataset(mainwindow: MainWindow, monkeypatch):
    # Entering the scan view (and selection changes while in it) feed the strip
    # the current run's spectrum for the window preview.
    mw = mainwindow
    ds = _ds(11, 110.0, 90.0, 100.0)
    mw._data_browser.add_dataset(ds)
    mw._current_dataset = ds
    _enter_alc(mw, monkeypatch)
    strip = mw._integral_time_strip
    assert strip._time is not None
    assert strip._time.size == ds.time.size
    assert "11" in strip._window_label.text() or strip._run_label != ""


def test_integral_strip_drag_normalises_and_emits(qapp: QApplication):
    strip = IntegralTimeStrip()
    strip.resize(600, 200)
    t = np.linspace(0.0, 10.0, 200)
    strip.show_dataset(t, np.zeros_like(t))
    strip.set_window(2.0, 8.0)
    strip._canvas.draw()
    committed: list[tuple[float, float]] = []
    strip.window_edited.connect(lambda a, b: committed.append((a, b)))

    # Grab the max edge and drag it past the min edge: the committed window is
    # normalised (min <= max).
    px, _py = strip._ax.transData.transform((8.0, 0.0))
    press = SimpleNamespace(inaxes=strip._ax, button=1, x=px, xdata=8.0)
    strip._on_press(press)
    assert strip._drag_edge == 1
    move_px, _ = strip._ax.transData.transform((1.0, 0.0))
    move = SimpleNamespace(inaxes=strip._ax, button=1, x=move_px, xdata=1.0)
    strip._on_motion(move)
    strip._on_release(move)
    assert committed == [(1.0, 2.0)]
    assert strip.window() == (1.0, 2.0)
