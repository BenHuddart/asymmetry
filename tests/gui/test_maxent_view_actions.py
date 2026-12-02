"""Exercise the MaxEnt toolbar and its inspector after opening Fit."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from asymmetry.core.io.nexus_writer import write_nexus_v1
from asymmetry.core.simulate import build_builtin_template, simulate_run

pytestmark = pytest.mark.gui


@pytest.mark.parametrize("in_shell", [False, True], ids=["standalone", "project-shell"])
def test_switch_maxent_after_opening_fit(qapp, tmp_path: Path, monkeypatch, in_shell: bool):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QFileDialog

    from asymmetry.gui.mainwindow import MainWindow
    from asymmetry.gui.shell import ProjectShell
    from docs.screenshots.scenarios.corpus.quickstart import trigger_menu, wait_for_quickstart

    pytest.importorskip("h5py")
    source = tmp_path / "synthetic_tf.nxs"
    template = build_builtin_template("ideal_pulsed_fb", n_bins=256, bin_width_us=0.04)
    run = simulate_run(
        template,
        lambda time: 20 * np.cos(2 * np.pi * 1.5 * time),
        total_events=1_000_000,
        seed=23,
        run_number=1277,
    )
    write_nexus_v1(run, source)

    if in_shell:
        window = ProjectShell()
        page = window.add_project()
        menu_host = window
    else:
        window = page = MainWindow()
        menu_host = SimpleNamespace(_menu_bar=page.menuBar())
    window.show()
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_args: ([str(source)], ""))
    trigger_menu(menu_host, "File", "Open Data File(s)…")
    wait_for_quickstart(lambda: not page._bulk_load_active, "source loading")
    page._data_browser.select_runs([run.run_number])

    exceptions = []
    with monkeypatch.context() as patches:
        patches.setattr(sys, "excepthook", lambda _kind, error, _trace: exceptions.append(error))
        trigger_menu(menu_host, "Analysis", "Fit")
        assert page._dock_fit.isVisible()

        for view, spectrum_page, title in (
            ("maxent", page._maxent_panel, "MaxEnt"),
            ("fb_asymmetry", page._fourier_panel, "Fourier"),
            ("frequency", page._fourier_panel, "Fourier"),
            ("maxent", page._maxent_panel, "MaxEnt"),
            ("fb_asymmetry", page._fourier_panel, "Fourier"),
        ):
            button = page._domain_buttons_by_token[view]
            assert button.isVisible() and button.isEnabled()
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            qapp.processEvents()
            assert not exceptions
            assert page._plot_workspace.active_view() == view
            assert button.isChecked()
            assert page._spectrum_stack.currentWidget() is spectrum_page
            assert page._dock_fourier.windowTitle() == title
            has_spectrum = view != "fb_asymmetry"
            assert page._dock_fourier.isVisible() == has_spectrum
            assert page._fourier_analysis_action.isEnabled() == has_spectrum
            assert page._show_fourier_action.isEnabled() == has_spectrum
            if view == "maxent":
                trigger_menu(menu_host, "View", "Show Fourier")
                assert page._plot_workspace.active_view() == view
        assert not exceptions
