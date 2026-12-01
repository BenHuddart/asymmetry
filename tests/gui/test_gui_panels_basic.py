"""Focused tests for lightweight GUI panels."""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QHeaderView, QLabel, QPushButton, QScrollArea, QWidget

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.gui.panels.fourier_panel import FourierPanel
from asymmetry.gui.panels.log_panel import LogPanel
from asymmetry.gui.panels.maxent_panel import MaxEntPanel
from asymmetry.gui.panels.plot_panel import PlotPanel


def test_log_panel_appends_message(qapp: QApplication) -> None:
    panel = LogPanel()
    panel.log("hello world")
    text = panel._text.toPlainText()
    assert "hello world" in text


def test_log_panel_follows_only_at_latest(qapp: QApplication) -> None:
    panel = LogPanel()
    panel.resize(600, 140)
    panel.show()
    qapp.processEvents()
    scroll = panel._text.verticalScrollBar()

    for index in range(200):
        panel.log(f"entry {index}")
    assert scroll.value() == scroll.maximum() > 0

    scroll.setValue(scroll.minimum())
    panel.log("new entry while reading")
    assert scroll.value() == scroll.minimum()
    latest = next(
        button for button in panel.findChildren(QPushButton) if button.text() == "↓ Latest"
    )
    assert latest.isVisible()

    latest.click()
    assert scroll.value() == scroll.maximum()
    assert not latest.isVisible()
    panel.log("new entry while following")
    assert scroll.value() == scroll.maximum()

    scroll.setValue(scroll.minimum())
    panel.clear()
    assert not latest.isVisible()


def test_log_panel_keyboard_navigation_and_selection(qapp: QApplication) -> None:
    panel = LogPanel()
    panel.resize(600, 140)
    panel.show()
    panel._text.setFocus()
    qapp.processEvents()
    for index in range(200):
        panel.log(f"entry {index}")

    text = panel._text
    scroll = text.verticalScrollBar()
    control = Qt.KeyboardModifier.ControlModifier
    QTest.keyClick(text, Qt.Key.Key_End, control)
    assert text.textCursor().atEnd()
    assert scroll.value() == scroll.maximum()
    QTest.keyClick(text, Qt.Key.Key_Home, control)
    assert text.textCursor().atStart()
    assert scroll.value() == scroll.minimum()

    QTest.keyClick(text, Qt.Key.Key_End, control | Qt.KeyboardModifier.ShiftModifier)
    assert text.textCursor().selectedText().endswith("entry 199")
    QTest.keyClick(text, Qt.Key.Key_Home, control)
    QTest.keyClick(text, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
    selected = text.textCursor().selectedText()
    assert "entry 0" in selected
    panel.log("new entry while selecting")
    assert text.textCursor().selectedText() == selected
    assert scroll.value() == scroll.minimum()


def test_log_panel_caps_block_count_on_unbounded_growth(qapp: QApplication) -> None:
    """A long-running session logging thousands of lines must not grow the
    document without bound — QTextDocument's maximumBlockCount ring-buffers
    it (see log_panel._MAX_LOG_BLOCKS)."""
    from asymmetry.gui.panels.log_panel import _MAX_LOG_BLOCKS

    panel = LogPanel()
    for i in range(6000):
        panel.log(f"line {i}")
    assert panel._text.document().blockCount() <= _MAX_LOG_BLOCKS
    # The most recent entry survives the trim; early entries are dropped.
    assert "line 5999" in panel._text.toPlainText()
    assert "line 0" not in panel._text.toPlainText()


def test_fourier_panel_defaults(qapp: QApplication) -> None:
    panel = FourierPanel()
    assert not hasattr(panel, "_source_combo")
    assert not hasattr(panel, "_group_output_combo")
    assert not hasattr(panel, "_center_range_check")
    assert panel._filter_none_radio.isChecked() is True
    assert panel._filter_start_edit.text() == "0.0"
    assert panel._filter_time_constant_edit.text() == "1.5"
    # P3-2: apodisation value fields stay editable (with a clarifying tooltip)
    # even when the mode is "None"; a greyed field reads as broken.
    assert panel._filter_start_edit.isEnabled() is True
    assert panel._filter_time_constant_edit.isEnabled() is True
    assert "Lorentzian" in panel._filter_start_edit.toolTip()
    assert "Lorentzian" in panel._filter_time_constant_edit.toolTip()
    # x4 by default (deliberate WiMDA divergence): the auto-shown spectrum
    # needs interpolated line shapes on first paint.
    assert panel._padding_spin.value() == 4
    assert float(panel._phase_spin.text()) == pytest.approx(0.0)
    assert float(panel._t0_offset_spin.text()) == pytest.approx(0.0)
    assert panel._current_display_mode() == "(Power)^1/2"
    assert panel._phase_mode_info_btn.text() == "Info"
    assert panel._phase_spin.isEnabled() is False
    assert panel._t0_offset_spin.isEnabled() is False
    assert panel._auto_phase_btn.isEnabled() is False
    assert panel._subtract_average_signal_check.isChecked() is True
    assert panel._subtract_average_signal_check.text() == "Subtract average signal"
    assert panel._auto_method_combo.currentText() == "Peak"
    assert panel._auto_phase_btn.text() == "Fill phases"
    assert panel._estimate_average_error_check.text() == "Average errors"
    assert panel._estimate_average_error_check.toolTip() == "Estimate errors for averaged spectra."
    assert "#1f4d8a" in panel._phase_opt_real_radio.styleSheet()
    assert (
        panel._phase_opt_real_radio.minimumHeight()
        >= panel._phase_opt_real_radio.sizeHint().height()
    )
    assert panel._phase_table.horizontalHeaderItem(0).text() == "✓"
    assert (
        panel._phase_table.horizontalHeader().sectionResizeMode(1) == QHeaderView.ResizeMode.Stretch
    )
    assert panel._fft_btn.text() == "Compute FFT"
    assert panel._fft_btn.toolTip() == (
        "Compute FFTs for every run selected in the Data Browser using the "
        "current settings. The Groups table's enabled groups apply to every "
        "run; phases stay per-run."
    )
    # The one-button consolidation removed the separate selection actions.
    assert not hasattr(panel, "_compute_for_selection_btn")
    assert not hasattr(panel, "_apply_to_selection_btn")
    assert panel.is_overlay_mismatched() is False


def test_fourier_compute_scope_label(qapp: QApplication) -> None:
    """set_compute_scope reflects the compute target count in the button label."""
    panel = FourierPanel()
    assert panel._fft_btn.text() == "Compute FFT"

    panel.set_compute_scope(3)
    assert panel._fft_btn.text() == "Compute FFT (3 runs)"

    panel.set_compute_scope(1)
    assert panel._fft_btn.text() == "Compute FFT"

    panel.set_compute_scope(0)
    assert panel._fft_btn.text() == "Compute FFT"


def test_fourier_compute_button_pinned_outside_scroll(qapp: QApplication) -> None:
    """Compute FFT must live in the pinned footer, not the scrolling content.

    Regression guard for the "bury-the-button" fix: the primary action sat at
    the bottom of the ~9-section scroll content and was unreachable at the
    default window size. It now lives in a footer added to the panel's top-level
    layout, so it stays visible at any scroll position.
    """
    panel = FourierPanel()
    scroll = panel.findChild(QScrollArea)
    footer = panel._action_footer
    assert scroll is not None
    assert footer is not None
    assert panel._fft_btn in footer.findChildren(QPushButton)
    assert panel._fft_btn not in scroll.widget().findChildren(QPushButton)


def test_maxent_panel_defaults_and_group_state(qapp: QApplication) -> None:
    panel = MaxEntPanel()
    panel.set_group_definitions({2: "Right", 1: "Left"}, {1: 12.0}, {2: False})

    state = panel.get_state()

    assert panel._points_spin.value() == 1024
    assert state["default_level"] == pytest.approx(0.01)
    assert state["auto_window"] is True
    assert state["window_half_width_gauss"] == pytest.approx(300.0)
    assert state["t_min_us"] is None
    assert state["t_max_us"] is None
    assert state["time_binning_factor"] == 1
    assert panel.selected_group_ids() == [1]
    assert panel.group_phase_table()[1] == pytest.approx(12.0)
    assert panel.group_enabled_table() == {1: True, 2: False}
    assert panel._cycle_one_btn.text() == "+1"
    assert panel._converge_btn.text() == "Converge"

    config = panel.maxent_config(cycles=5)

    assert config.outer_cycles == 5
    assert config.selected_group_ids == [1]
    assert config.time_binning_factor == 1


def test_maxent_cycle_controls_pinned_outside_scroll(qapp: QApplication) -> None:
    """The cycle/Converge grid must live in the pinned footer, not mid-scroll.

    Regression guard for the "bury-the-button" fix: the cycle controls sat
    mid-scroll with six more sections below them, buried whichever way the user
    scrolled. They now live in a footer added to the panel's top-level layout.
    """
    panel = MaxEntPanel()
    scroll = panel.findChild(QScrollArea)
    footer = panel.findChild(QWidget, "maxentActionFooter")
    assert scroll is not None
    assert footer is not None
    assert panel._converge_btn in footer.findChildren(QPushButton)
    assert panel._converge_btn not in scroll.widget().findChildren(QPushButton)


def test_maxent_footer_buttons_present_and_enable_state_tracks_busy(qapp: QApplication) -> None:
    """All run-control buttons live in the pinned footer and flip with set_busy.

    Idle: the cycle steppers, Converge, Restart, and Apply-to-selection are
    enabled and Cancel is disabled. Running: the reverse, so a user cannot
    stack a second run and Cancel is the only reachable action.
    """
    panel = MaxEntPanel()
    footer = panel.findChild(QWidget, "maxentActionFooter")
    assert footer is not None
    for button in (
        panel._cycle_one_btn,
        panel._cycle_five_btn,
        panel._cycle_twentyfive_btn,
        panel._converge_btn,
        panel._restart_btn,
        panel._cancel_btn,
        panel._apply_to_selection_btn,
    ):
        assert button in footer.findChildren(QPushButton)

    # Idle (constructor default): run buttons enabled, Cancel disabled.
    assert panel._cycle_one_btn.isEnabled() is True
    assert panel._converge_btn.isEnabled() is True
    assert panel._restart_btn.isEnabled() is True
    assert panel._apply_to_selection_btn.isEnabled() is True
    assert panel._cancel_btn.isEnabled() is False

    panel.set_busy(True)
    assert panel._cycle_one_btn.isEnabled() is False
    assert panel._cycle_five_btn.isEnabled() is False
    assert panel._cycle_twentyfive_btn.isEnabled() is False
    assert panel._converge_btn.isEnabled() is False
    assert panel._restart_btn.isEnabled() is False
    assert panel._apply_to_selection_btn.isEnabled() is False
    assert panel._cancel_btn.isEnabled() is True

    panel.set_busy(False)
    assert panel._cycle_one_btn.isEnabled() is True
    assert panel._converge_btn.isEnabled() is True
    assert panel._cancel_btn.isEnabled() is False


def test_maxent_progress_uses_determinate_footer_bar(qapp: QApplication) -> None:
    """set_progress drives the footer's determinate 0..total bar (per-cycle count)."""
    panel = MaxEntPanel()
    panel.set_busy(True)
    panel.set_progress(3, 10, "Cycle 3 of 10")
    footer = panel._action_footer
    assert footer._progress_bar.minimum() == 0
    assert footer._progress_bar.maximum() == 10
    assert footer._progress_bar.value() == 3
    assert "Cycle 3 of 10" in footer._progress_label.text()
    panel.set_busy(False)
    # Idle resets the bar back to indeterminate for the next run.
    assert footer._progress_bar.maximum() == 0


def test_maxent_panel_sections_collapse_persist_via_isolated_settings(
    tmp_path, qapp: QApplication
) -> None:
    """Collapsed/expanded state for the collapsible sections persists across
    panel instances via QSettings, isolated from the app's real settings scope
    (mirrors the PanelSection persistence pattern)."""
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.clear()
    try:
        panel = MaxEntPanel()
        # Patch the already-constructed sections' settings scope for this test
        # (MaxEntPanel does not take a settings override, so drive the
        # PanelSection objects directly — same isolation guarantee).
        pulse_section = panel._pulse_section
        pulse_section._settings = settings
        pulse_section._settings_key = "maxent/sections/pulse_shape"

        assert not pulse_section.isExpanded()
        pulse_section.setExpanded(True)
        assert settings.value("maxent/sections/pulse_shape", type=bool) is True

        # A fresh PanelSection reading the same key comes up expanded.
        from asymmetry.gui.widgets.panel_section import PanelSection

        reloaded = PanelSection(
            "Pulse shape",
            collapsible=True,
            settings_key="maxent/sections/pulse_shape",
            settings=settings,
        )
        assert reloaded.isExpanded()
    finally:
        settings.clear()


def test_maxent_panel_specbg_section_title_suffix_reflects_enabled(qapp: QApplication) -> None:
    """The Zero-frequency background section shows an 'on' summary chip when
    its enable checkbox is checked, and clears it when unchecked — the
    "meaningful collapsed state gets a summary" requirement."""
    panel = MaxEntPanel()
    assert panel._specbg_group._suffix_label.isHidden()
    panel._specbg_enabled_check.setChecked(True)
    assert not panel._specbg_group._suffix_label.isHidden()
    assert "on" in panel._specbg_group._suffix_label.text().lower()
    panel._specbg_enabled_check.setChecked(False)
    assert panel._specbg_group._suffix_label.isHidden()


def test_maxent_panel_settings_round_trip_unchanged_after_restructure(qapp: QApplication) -> None:
    """A full get_state -> restore_state round trip is unaffected by the
    section-based restructure (serialization keys/shape are unchanged)."""
    panel = MaxEntPanel()
    panel.set_group_definitions({1: "F", 2: "B"})
    panel.restore_state(
        {
            "n_spectrum_points": 2048,
            "default_level": 0.02,
            "auto_window": False,
            "window_half_width_gauss": 150.0,
            "f_min_mhz": 0.1,
            "f_max_mhz": 5.0,
            "t_min_us": 0.05,
            "t_max_us": 8.0,
            "time_binning_factor": 2,
            "auto_steer": False,
            "pulse_mode": "single",
            "pulse_half_width_us": 0.09,
            "pulse_separation_us": 0.4,
            "mode": "zf_lf",
            "specbg_enabled": True,
            "specbg_gaussian_width_mhz": 0.3,
            "specbg_lorentzian_width_mhz": 0.4,
            "specbg_lorentzian_fraction": 0.6,
            "inner_iterations": 20,
            "chi2_target_over_n": 1.2,
            "fit_phases": False,
            "auto_phase_seed": False,
            "fit_amplitudes": False,
            "fit_backgrounds": False,
            "fit_constant_background": False,
            "use_deadtime_correction": False,
            "show_reconstruction": True,
            "reconstruction_combined": True,
            "group_enabled_table": {1: True, 2: False},
            "group_phase_degrees": {1: 10.0, 2: 190.0},
        }
    )
    state = panel.get_state()
    assert state["n_spectrum_points"] == 2048
    assert state["default_level"] == pytest.approx(0.02)
    assert state["auto_window"] is False
    assert state["window_half_width_gauss"] == pytest.approx(150.0)
    assert state["f_min_mhz"] == pytest.approx(0.1)
    assert state["f_max_mhz"] == pytest.approx(5.0)
    assert state["t_min_us"] == pytest.approx(0.05)
    assert state["t_max_us"] == pytest.approx(8.0)
    assert state["time_binning_factor"] == 2
    assert state["auto_steer"] is False
    assert state["pulse_mode"] == "single"
    assert state["pulse_half_width_us"] == pytest.approx(0.09)
    assert state["pulse_separation_us"] == pytest.approx(0.4)
    assert state["mode"] == "zf_lf"
    assert state["specbg_enabled"] is True
    assert state["specbg_gaussian_width_mhz"] == pytest.approx(0.3)
    assert state["specbg_lorentzian_width_mhz"] == pytest.approx(0.4)
    assert state["specbg_lorentzian_fraction"] == pytest.approx(0.6)
    assert state["inner_iterations"] == 20
    assert state["chi2_target_over_n"] == pytest.approx(1.2)
    assert state["fit_phases"] is False
    assert state["auto_phase_seed"] is False
    assert state["fit_amplitudes"] is False
    assert state["fit_backgrounds"] is False
    assert state["fit_constant_background"] is False
    assert state["use_deadtime_correction"] is False
    assert state["show_reconstruction"] is True
    assert state["reconstruction_combined"] is True
    assert state["group_enabled_table"] == {1: True, 2: False}
    assert state["group_phase_degrees"][1] == pytest.approx(10.0)
    assert state["group_phase_degrees"][2] == pytest.approx(190.0)

    config = panel.maxent_config(cycles=7)
    assert config.mode == "zf_lf"
    assert config.n_spectrum_points == 2048


def test_fourier_panel_group_order_matches_workflow(qapp: QApplication) -> None:
    """Mode-specific settings sit beside the selector before the shared workflow."""
    from asymmetry.gui.styles.widgets import SECTION_HEADER_OBJECT_NAME
    from asymmetry.gui.widgets.panel_section import PanelSection

    panel = FourierPanel()

    # Flat section headers (make_section) carry the shared header objectName; the
    # nested "Advanced / experimental" disclosure header is excluded so only the
    # top-level workflow sections remain, in layout order.
    advanced_labels = set(panel._advanced_modes_group.findChildren(QLabel))
    titles = [
        label.text()
        for label in panel.findChildren(QLabel)
        if label.objectName() == SECTION_HEADER_OBJECT_NAME and label not in advanced_labels
    ]
    assert titles[:6] == [
        "FFT PHASE MODE",
        "AUTO PHASE SETTINGS",
        "APODISATION",
        "GROUPS",
        "FFT SETTINGS",
        "PHASE",
    ]

    section_titles = [
        section.title()
        for section in panel.findChildren(PanelSection)
        if section is not panel._advanced_modes_group
    ]
    assert section_titles == [
        "Auto Phase settings",
        "Spectral moments",
        "Conditioning",
        "Diamagnetic correction",
        "Frequency exclusions",
    ]


def test_fourier_panel_advanced_modes_collapsed_by_default(qapp: QApplication) -> None:
    """P2-1: the three niche phase modes live behind a collapsed disclosure."""
    panel = FourierPanel()

    group = panel._advanced_modes_group
    assert group.title() == "Advanced"
    # Collapsed by default — only the routine modes show up front.
    assert group.isExpanded() is False
    # The three niche radios are parented into the disclosure, not the main column.
    for radio in (panel._phase_opt_real_radio, panel._burg_radio, panel._correlation_radio):
        assert radio in group.findChildren(type(radio))
    # Labels are short (qualifiers moved to tooltips) so nothing clips at 236px.
    assert panel._burg_radio.text() == "Resolution (Burg)"
    assert panel._correlation_radio.text() == "Correlation (radical)"
    assert "diagnostic" in panel._burg_radio.toolTip().lower()
    assert "specialist" in panel._correlation_radio.toolTip().lower()
    # Radio exclusivity still spans both the main column and the disclosure.
    panel._burg_radio.setChecked(True)
    assert panel._power_sqrt_radio.isChecked() is False
    assert panel._current_display_mode() == "Resolution (Burg)"


def test_fourier_panel_restoring_advanced_mode_expands_disclosure(qapp: QApplication) -> None:
    """Restoring a project saved in an advanced mode reveals the disclosure."""
    panel = FourierPanel()
    assert panel._advanced_modes_group.isExpanded() is False

    panel._set_display_mode("phaseOptReal")

    assert panel._phase_opt_real_radio.isChecked() is True
    assert panel._advanced_modes_group.isExpanded() is True


def test_fourier_panel_apodisation_fields_stay_enabled(qapp: QApplication) -> None:
    """P3-2: the apodisation value fields are editable regardless of mode."""
    panel = FourierPanel()

    assert panel._filter_start_edit.isEnabled() is True
    assert panel._filter_time_constant_edit.isEnabled() is True

    panel._filter_gaussian_radio.setChecked(True)

    assert panel._filter_start_edit.isEnabled() is True
    assert panel._filter_time_constant_edit.isEnabled() is True

    panel._filter_none_radio.setChecked(True)

    assert panel._filter_start_edit.isEnabled() is True
    assert panel._filter_time_constant_edit.isEnabled() is True


def test_fourier_panel_group_table_defaults_to_all_groups_enabled(qapp: QApplication) -> None:
    panel = FourierPanel()
    panel.set_group_definitions({1: "Left", 2: "Right"}, {1: 12.0, 2: -4.0})

    assert panel.selected_group_ids() == [1, 2]
    assert panel.group_enabled_table() == {1: True, 2: True}
    assert panel._phase_table.isEnabled() is True
    assert not (panel._phase_table.item(0, 2).flags() & Qt.ItemFlag.ItemIsEditable)

    panel._use_phase_table_check.setChecked(True)
    panel._phase_mode_radio.setChecked(True)
    assert panel._phase_table.item(0, 2).flags() & Qt.ItemFlag.ItemIsEditable

    panel._phase_table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)

    assert panel.selected_group_ids() == [1]


def test_fourier_panel_phase_mode_controls_follow_selected_mode(qapp: QApplication) -> None:
    panel = FourierPanel()
    panel.set_group_definitions({1: "Left", 2: "Right"}, {1: 12.0, 2: -4.0})

    panel._cos_radio.setChecked(True)
    assert float(panel._phase_spin.text()) == pytest.approx(0.0)
    assert panel._auto_method_combo.isEnabled() is False
    assert panel._auto_phase_btn.isEnabled() is False

    panel._sin_radio.setChecked(True)
    assert float(panel._phase_spin.text()) == pytest.approx(90.0)
    assert panel._t0_offset_spin.isEnabled() is False

    panel._phase_mode_radio.setChecked(True)
    assert panel._phase_spin.isEnabled() is True
    assert panel._t0_offset_spin.isEnabled() is True
    assert panel._auto_method_combo.isEnabled() is True
    assert panel._auto_phase_btn.isEnabled() is True
    assert "#1f4d8a" in panel._phase_spin.styleSheet()

    panel._use_phase_table_check.setChecked(True)
    assert "#67676b" in panel._phase_spin.styleSheet()
    assert panel._phase_table.item(0, 2).foreground().color().name() == "#1f4d8a"


def test_fourier_panel_auto_filled_group_phases_turn_green(qapp: QApplication) -> None:
    panel = FourierPanel()
    panel.set_group_definitions({1: "Left", 2: "Right"}, {1: 12.0, 2: -4.0})
    panel._phase_mode_radio.setChecked(True)
    panel._use_phase_table_check.setChecked(True)

    panel.set_group_phases({1: 5.0, 2: -3.0}, auto_filled=True)

    assert panel._phase_table.item(0, 2).foreground().color().name() == "#2a7a3f"
    assert panel._phase_table.item(1, 2).foreground().color().name() == "#2a7a3f"


def test_plot_panel_frequency_dataset_skips_rebin_and_uses_metadata_labels(
    qapp: QApplication,
) -> None:
    panel = PlotPanel()
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")

    dataset = MuonDataset(
        time=np.array([0.0, 0.5, 1.0]),
        asymmetry=np.array([1.0, 2.0, 1.5]),
        error=np.zeros(3, dtype=float),
        metadata={
            "run_number": 9,
            "plot_domain": "frequency",
            "x_label": "Frequency (MHz)",
            "y_label": "FFT Magnitude (a.u.)",
        },
    )

    panel.set_bunch_factor(4, emit_signal=False)
    assert panel.get_analysis_dataset(dataset) is dataset

    panel.plot_dataset(dataset)

    assert panel._ax.get_xlabel() == "Frequency (MHz)"
    assert panel._ax.get_ylabel() == "FFT Magnitude (a.u.)"


def test_frequency_plot_panel_switches_between_mhz_and_field_units(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = PlotPanel(domain="frequency")
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")

    dataset = MuonDataset(
        time=np.array([0.0, 1.0, 2.0]),
        asymmetry=np.array([1.0, 2.0, 1.5]),
        error=np.zeros(3, dtype=float),
        metadata={
            "run_number": 10,
            "plot_domain": "frequency",
            "y_label": "FFT Magnitude (a.u.)",
        },
    )

    panel.plot_dataset(dataset)
    panel.set_view_limits(0.0, 2.0, 0.0, 3.0)

    assert panel._ax.get_xlabel() == "Frequency (MHz)"
    assert panel._x_unit_label.text() == "MHz"

    draw_calls: list[int] = []
    monkeypatch.setattr(panel._canvas, "draw", lambda: draw_calls.append(1))

    panel._frequency_x_unit_combo.setCurrentText("Field (G)")

    assert panel._ax.get_xlabel() == "Field (G)"
    assert panel._x_unit_label.text() == "G"
    assert len(draw_calls) == 1
    x_min, x_max, _y_min, _y_max = panel.get_view_limits()
    assert x_min == pytest.approx(0.0)
    assert x_max == pytest.approx(2.0 / _gamma_mhz(1.0), abs=1e-3)


def test_fourier_panel_correlation_mode_reveals_controls(qapp: QApplication) -> None:
    panel = FourierPanel()
    # Controls are inert until the specialist mode is selected.
    assert panel._correlation_field_edit.isEnabled() is False
    assert panel._correlation_order_spin.isEnabled() is False

    panel._correlation_radio.setChecked(True)
    assert panel._current_display_mode() == "Correlation (radical)"
    assert panel._correlation_field_edit.isEnabled() is True
    assert panel._correlation_order_spin.isEnabled() is True

    state = panel.get_state()
    assert state["display"] == "Correlation (radical)"
    assert state["correlation_order"] == 2  # WiMDA default
    assert state["correlation_reference_field_gauss"] is None  # blank → auto


def test_fourier_panel_correlation_state_roundtrips(qapp: QApplication) -> None:
    panel = FourierPanel()
    panel._correlation_radio.setChecked(True)
    panel._correlation_field_edit.setText("2900")
    panel._correlation_order_spin.setValue(3)
    state = panel.get_state()
    assert state["correlation_reference_field_gauss"] == pytest.approx(2900.0)

    restored = FourierPanel()
    restored.restore_state(state)
    assert restored._current_display_mode() == "Correlation (radical)"
    assert restored._correlation_order_spin.value() == 3
    assert float(restored._correlation_field_edit.text()) == pytest.approx(2900.0)
    assert restored._correlation_field_edit.isEnabled() is True


def test_frequency_plot_panel_correlation_axis_locks_unit_selector(
    qapp: QApplication,
) -> None:
    panel = PlotPanel(domain="frequency")
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")

    correlation = MuonDataset(
        time=np.array([100.0, 200.0, 514.4, 700.0]),
        asymmetry=np.array([0.1, 0.2, 1.0, 0.1]),
        error=np.zeros(4, dtype=float),
        metadata={
            "run_number": 11,
            "plot_domain": "frequency",
            "x_label": "Muon hyperfine coupling Aμ (MHz)",
            "y_label": "Radical correlation (a.u.)",
            "correlation_axis": True,
        },
    )
    ordinary = MuonDataset(
        time=np.array([0.0, 1.0, 2.0]),
        asymmetry=np.array([1.0, 2.0, 1.5]),
        error=np.zeros(3, dtype=float),
        metadata={"run_number": 12, "plot_domain": "frequency", "y_label": "FFT Magnitude (a.u.)"},
    )

    # The user is viewing a normal FFT in Field (G) with the shift axis on.
    panel.plot_dataset(ordinary)
    panel._frequency_x_unit_combo.setCurrentText("Field (G)")
    panel._frequency_axis_mode_combo.setCurrentText("Shift (x − x₀)")
    assert panel._current_frequency_x_unit == "field_gauss"
    assert panel._frequency_axis_mode == "shift"

    # Switching to a correlation spectrum locks the axis to MHz absolute and
    # disables the field-unit selector, the axis-mode combo, the reference-mode
    # combo, and the reference spin.
    panel.plot_dataset(correlation)
    assert panel._ax.get_xlabel() == "Muon hyperfine coupling Aμ (MHz)"
    assert panel._frequency_axis_is_correlation is True
    assert panel._frequency_x_unit_combo.isEnabled() is False
    assert panel._frequency_axis_mode_combo.isEnabled() is False
    assert panel._frequency_reference_mode_combo.isEnabled() is False
    # The axis-mode combo must reflect the forced-absolute backing state.
    assert panel._frequency_axis_mode_combo.currentData() == "absolute"
    assert panel._frequency_reference_spin.isEnabled() is False

    # Switching back restores the user's Field (G) + shift selection exactly.
    panel.plot_dataset(ordinary)
    assert panel._frequency_axis_is_correlation is False
    assert panel._frequency_x_unit_combo.isEnabled() is True
    assert panel._current_frequency_x_unit == "field_gauss"
    assert panel._ax.get_xlabel() == "Field shift B − B₀ (G)"
    assert panel._frequency_axis_mode == "shift"
    assert panel._frequency_axis_mode_combo.currentData() == "shift"

    # A project saved in this (restored) state persists the user's unit, not MHz.
    assert panel.get_state()["frequency_x_unit"] == "field_gauss"
    assert panel.get_state()["frequency_axis_mode"] == "shift"


def test_frequency_plot_panel_shift_axis_transforms_the_line_data(qapp: QApplication) -> None:
    """Shift mode genuinely transforms the plotted x data, not just the boxes."""
    panel = PlotPanel(domain="frequency")
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")
    # Read the drawn samples verbatim (no min-max bucketing near the edges).
    if hasattr(panel, "set_decimation_enabled"):
        panel.set_decimation_enabled(False, redraw=False)

    center = _gamma_mhz(100.0)  # γ_μ·B(100 G) in MHz
    dataset = MuonDataset(
        time=np.array([center - 1.0, center, center + 1.0]),
        asymmetry=np.array([1.0, 2.0, 1.5]),
        error=np.zeros(3, dtype=float),
        metadata={
            "run_number": 11,
            "plot_domain": "frequency",
            "y_label": "FFT Magnitude (a.u.)",
            "field": 100.0,
        },
    )

    # Choose the shift axis first, so the fresh frame spans the shifted extent
    # symmetrically about 0 rather than inheriting the absolute field frame.
    panel.set_frequency_axis_mode("shift")
    panel.plot_dataset(dataset)

    # The plotted line itself is now the shifted spectrum: the peak at γ_μ·B
    # sits at 0, and the axis label names the shift quantity.
    assert panel._ax.get_xlabel() == "Frequency shift ν − ν₀ (MHz)"
    spectrum = next(line for line in panel._ax.get_lines() if len(line.get_xdata()) == 3)
    np.testing.assert_allclose(spectrum.get_xdata(), [-1.0, 0.0, 1.0], atol=1e-6)


def test_frequency_plot_panel_shift_limit_boxes_are_the_axis(qapp: QApplication) -> None:
    """In shift mode the limit boxes and the matplotlib axis share one scale."""
    panel = PlotPanel(domain="frequency")
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")

    dataset = MuonDataset(
        time=np.array([1.0, 1.5, 2.0]),
        asymmetry=np.array([1.0, 2.0, 1.5]),
        error=np.zeros(3, dtype=float),
        metadata={
            "run_number": 12,
            "plot_domain": "frequency",
            "y_label": "FFT Magnitude (a.u.)",
            "field": 100.0,
        },
    )

    panel.plot_dataset(dataset)
    panel.set_frequency_axis_mode("shift")
    panel.set_view_limits(-0.5, 0.25, 0.0, 3.0)

    x_min, x_max, _y_min, _y_max = panel.get_view_limits()
    # Identity mapping: the control values equal the plotted axis limits.
    assert x_min == pytest.approx(-0.5, abs=1e-6)
    assert x_max == pytest.approx(0.25, abs=1e-6)
    assert panel._ax.get_xlim()[0] == pytest.approx(-0.5, abs=1e-6)
    assert panel._ax.get_xlim()[1] == pytest.approx(0.25, abs=1e-6)


def _freq_spectrum(run_number: int, field: float, center_mhz: float) -> MuonDataset:
    """A synthetic spectrum peaked at *center_mhz* carrying *field* metadata."""
    freq = np.linspace(center_mhz - 3.0, center_mhz + 3.0, 61)
    amp = np.exp(-((freq - center_mhz) ** 2) / (2 * 0.3**2))
    return MuonDataset(
        time=freq,
        asymmetry=amp,
        error=np.zeros_like(freq),
        metadata={
            "run_number": run_number,
            "plot_domain": "frequency",
            "y_label": "FFT Magnitude (a.u.)",
            "field": field,
        },
    )


def _gamma_mhz(field_gauss: float) -> float:
    """CODATA 2018 γ_μ/(2π), independently typed in MHz/T, converted from gauss."""
    return field_gauss * 135.5388095 * 1.0e-4


def test_frequency_shift_run_field_overlay_aligns_different_fields(qapp: QApplication) -> None:
    """Two spectra at different fields overlay aligned at zero shift (Run field)."""
    panel = PlotPanel(domain="frequency")
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")
    if hasattr(panel, "set_decimation_enabled"):
        panel.set_decimation_enabled(False, redraw=False)

    ds_a = _freq_spectrum(101, field=100.0, center_mhz=_gamma_mhz(100.0))
    ds_b = _freq_spectrum(102, field=200.0, center_mhz=_gamma_mhz(200.0))

    def _peak_x(label: str) -> float:
        line = next(ln for ln in panel._ax.get_lines() if ln.get_label() == label)
        x = np.asarray(line.get_xdata())
        y = np.asarray(line.get_ydata())
        return float(x[int(np.argmax(y))])

    panel.set_frequency_axis_mode("shift")
    panel.set_view_limits(-4.0, 4.0, 0.0, 1.5)
    panel.plot_datasets([ds_a, ds_b])

    # Each trace shifts about its OWN field, so both peaks (max amp) land at ~0.
    assert _peak_x("101") == pytest.approx(0.0, abs=1e-6)
    assert _peak_x("102") == pytest.approx(0.0, abs=1e-6)

    # In Common mode (shared reference = the 100 G run) the 200 G peak sits at
    # its separation, not zero. Frame wide first so the redraw keeps every point.
    panel.set_view_limits(-4.0, 20.0, 0.0, 1.5)
    panel._frequency_reference_mode_combo.setCurrentText("Common")
    panel._frequency_reference_spin.setValue(100.0)
    panel._frequency_reference_spin.editingFinished.emit()
    panel.plot_datasets([ds_a, ds_b])
    assert _peak_x("101") == pytest.approx(0.0, abs=1e-6)
    assert _peak_x("102") == pytest.approx(_gamma_mhz(200.0) - _gamma_mhz(100.0), abs=1e-3)


def test_frequency_relative_ppm_mode_disables_unit_combo(qapp: QApplication) -> None:
    """Relative ppm mode produces ppm values and disables the (dimensionless) unit combo."""
    panel = PlotPanel(domain="frequency")
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")

    ref = _gamma_mhz(1000.0)
    ds = _freq_spectrum(103, field=1000.0, center_mhz=ref)
    panel.plot_dataset(ds)
    panel.set_frequency_axis_mode("relative_ppm")

    assert panel._frequency_x_unit_combo.isEnabled() is False
    assert panel._display_x_unit_suffix() == "ppm"
    # (x − ref)/ref × 1e6 for a point one linewidth above the reference.
    x = ds.time
    expected = (x - ref) / ref * 1.0e6
    np.testing.assert_allclose(
        panel._convert_frequency_axis_for_display(x, ds), expected, rtol=1e-6, atol=1e-3
    )


def test_frequency_shift_missing_field_falls_back_untransformed(qapp: QApplication, caplog) -> None:
    """A field-less dataset draws untransformed in a shift mode, with a note."""
    import logging

    panel = PlotPanel(domain="frequency")
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")

    ds = MuonDataset(
        time=np.array([10.0, 11.0, 12.0]),
        asymmetry=np.array([1.0, 2.0, 1.0]),
        error=np.zeros(3, dtype=float),
        metadata={"run_number": 104, "plot_domain": "frequency", "y_label": "FFT (a.u.)"},
    )
    panel.set_frequency_axis_mode("relative_ppm")
    with caplog.at_level(logging.INFO, logger="asymmetry.gui.panels.plot_panel"):
        out = panel._convert_frequency_axis_for_display(ds.time, ds)
    # No reference → absolute display values, not NaN, and a note was logged.
    np.testing.assert_allclose(out, ds.time)
    assert any("untransformed" in rec.message for rec in caplog.records)


def test_frequency_axis_mode_switch_converts_the_held_window(qapp: QApplication) -> None:
    """A held x window is converted between axis modes, never refitted or stashed."""
    panel = PlotPanel(domain="frequency")
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")

    ds = _freq_spectrum(105, field=100.0, center_mhz=_gamma_mhz(100.0))
    panel.plot_dataset(ds)

    panel.set_frequency_axis_mode("absolute")
    panel.set_view_limits(5.0, 25.0, 0.0, 1.5)
    panel.set_frequency_axis_mode("shift")
    x_min, x_max, _y_min, _y_max = panel.get_view_limits()
    reference = _gamma_mhz(100.0)
    # The fields show 3 decimals; the policy holds the exact converted pair.
    assert (x_min, x_max) == pytest.approx((5.0 - reference, 25.0 - reference), abs=5e-4)
    assert not panel._auto_x_btn.isChecked()

    # Back to absolute converts the same window back, at full precision.
    panel.set_frequency_axis_mode("absolute")
    x_min, x_max, _y_min, _y_max = panel.get_view_limits()
    assert (x_min, x_max) == pytest.approx((5.0, 25.0))


def test_frequency_larmor_marker_sits_at_zero_in_shift_mode(qapp: QApplication) -> None:
    """The γ_μ·B marker lands at 0 in a shift mode (the run's own field)."""
    panel = PlotPanel(domain="frequency")
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")

    ds = _freq_spectrum(106, field=150.0, center_mhz=_gamma_mhz(150.0))
    panel.set_frequency_axis_mode("shift")
    panel.plot_dataset(ds)

    # The marker is a vertical Line2D added at the expected-field x position.
    verticals = [
        line
        for line in panel._ax.get_lines()
        if len(line.get_xdata()) == 2 and line.get_xdata()[0] == line.get_xdata()[1]
    ]
    marker_xs = [float(line.get_xdata()[0]) for line in verticals]
    assert any(x == pytest.approx(0.0, abs=1e-6) for x in marker_xs)


def test_frequency_view_window_inverts_shift_mode_to_canonical_mhz(qapp: QApplication) -> None:
    """The phase-window inversion returns canonical MHz in each axis mode."""
    panel = PlotPanel(domain="frequency")
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")

    ref = _gamma_mhz(100.0)
    ds = _freq_spectrum(107, field=100.0, center_mhz=ref)
    panel.plot_dataset(ds)

    panel.set_frequency_axis_mode("shift")
    panel.set_view_limits(-1.0, 1.0, 0.0, 1.5)
    lo, hi = panel.get_frequency_view_window_mhz()
    assert lo == pytest.approx(ref - 1.0, abs=1e-6)
    assert hi == pytest.approx(ref + 1.0, abs=1e-6)

    panel.set_frequency_axis_mode("relative_ppm")
    panel.set_view_limits(-1.0e5, 1.0e5, 0.0, 1.5)  # ±10% in ppm
    lo, hi = panel.get_frequency_view_window_mhz()
    assert lo == pytest.approx(ref * 0.9, rel=1e-6)
    assert hi == pytest.approx(ref * 1.1, rel=1e-6)


def _spectrum_peak_x(panel: PlotPanel, label: str) -> float:
    """Return the x position of the max-amplitude sample of the labelled line."""
    line = next(ln for ln in panel._ax.get_lines() if ln.get_label() == label)
    x = np.asarray(line.get_xdata())
    y = np.asarray(line.get_ydata())
    return float(x[int(np.argmax(y))])


def test_frequency_reference_spin_steps_commit_via_debounce(qapp: QApplication) -> None:
    """Arrow/wheel steps redraw promptly; programmatic syncs never commit."""
    panel = PlotPanel(domain="frequency")
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")
    if hasattr(panel, "set_decimation_enabled"):
        panel.set_decimation_enabled(False, redraw=False)

    ds = _freq_spectrum(108, field=3000.0, center_mhz=_gamma_mhz(3000.0))
    panel.set_frequency_axis_mode("shift")
    panel.plot_dataset(ds)  # seeds the common reference from the 3000 G field
    panel._frequency_reference_mode_combo.setCurrentText("Common")
    panel.set_view_limits(-4.0, 4.0, 0.0, 1.5)
    assert _spectrum_peak_x(panel, "108") == pytest.approx(0.0, abs=1e-6)

    # A step fires valueChanged (not editingFinished) — the debounce arms…
    panel._frequency_reference_spin.setValue(2000.0)
    assert panel._frequency_reference_debounce.isActive()
    # …and its timeout commits: the data re-shifts by γ_μ·(3000 − 2000) G.
    panel._frequency_reference_debounce.stop()
    panel._frequency_reference_debounce.timeout.emit()
    assert _spectrum_peak_x(panel, "108") == pytest.approx(_gamma_mhz(1000.0), abs=1e-3)
    # Idempotent: a follow-up editingFinished for the same value is a no-op.
    before = panel.get_view_limits()
    panel._frequency_reference_spin.editingFinished.emit()
    assert panel.get_view_limits() == pytest.approx(before)

    # A programmatic dataset sync rewrites the spin without arming the debounce.
    panel._set_frequency_reference_from_dataset(ds)
    assert not panel._frequency_reference_debounce.isActive()


def test_frequency_reference_mode_switch_keeps_physical_window(qapp: QApplication) -> None:
    """Run→Common re-anchors the window to the same canonical MHz interval."""
    panel = PlotPanel(domain="frequency")
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")
    if hasattr(panel, "set_decimation_enabled"):
        panel.set_decimation_enabled(False, redraw=False)

    ds_a = _freq_spectrum(111, field=3000.0, center_mhz=_gamma_mhz(3000.0))
    ds_b = _freq_spectrum(112, field=5000.0, center_mhz=_gamma_mhz(5000.0))
    panel.set_frequency_axis_mode("shift")
    panel.plot_datasets([ds_a, ds_b])  # active reference = ds_a's 3000 G
    # Pre-set a Common value different from the active run's field (the spin
    # commit stores it without redrawing while Run-field mode is selected).
    panel._frequency_reference_spin.setValue(5000.0)
    panel._on_frequency_reference_spin_committed()

    panel.set_view_limits(-2.0, 2.0, 0.0, 1.5)
    canonical_before = panel.get_frequency_view_window_mhz()

    panel._frequency_reference_mode_combo.setCurrentText("Common")

    # Same physical frequencies: the canonical window is unchanged, so the
    # display window moved by the reference delta γ_μ·(3000 − 5000) G.
    canonical_after = panel.get_frequency_view_window_mhz()
    # The limit fields round to ~3 dp, so the round-trip is mm-precise, not exact.
    assert canonical_after == pytest.approx(canonical_before, abs=5e-3)
    x_min, x_max, _y_min, _y_max = panel.get_view_limits()
    delta = _gamma_mhz(3000.0) - _gamma_mhz(5000.0)
    assert x_min == pytest.approx(-2.0 + delta, abs=5e-3)
    assert x_max == pytest.approx(2.0 + delta, abs=5e-3)
    # The active trace stays inside the view at its unchanged physical position.
    peak = _spectrum_peak_x(panel, "111")
    assert peak == pytest.approx(delta, abs=1e-3)
    assert x_min <= peak <= x_max


def test_frequency_common_value_change_shifts_data_and_window_together(
    qapp: QApplication,
) -> None:
    """A new Common value moves the data and the window by the same delta."""
    panel = PlotPanel(domain="frequency")
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")
    if hasattr(panel, "set_decimation_enabled"):
        panel.set_decimation_enabled(False, redraw=False)

    ds = _freq_spectrum(113, field=3000.0, center_mhz=_gamma_mhz(3000.0))
    panel.set_frequency_axis_mode("shift")
    panel.plot_dataset(ds)
    panel._frequency_reference_mode_combo.setCurrentText("Common")
    panel.set_view_limits(-2.0, 2.0, 0.0, 1.5)
    assert _spectrum_peak_x(panel, "113") == pytest.approx(0.0, abs=1e-6)

    panel._frequency_reference_spin.setValue(2000.0)
    panel._on_frequency_reference_spin_committed()

    # Data and window both moved by γ_μ·(3000 − 2000) G: the peak keeps its
    # axis-relative position (window centre) instead of exiting the view.
    delta = _gamma_mhz(1000.0)
    x_min, x_max, _y_min, _y_max = panel.get_view_limits()
    assert x_min == pytest.approx(-2.0 + delta, abs=5e-3)
    assert x_max == pytest.approx(2.0 + delta, abs=5e-3)
    peak = _spectrum_peak_x(panel, "113")
    assert peak == pytest.approx(delta, abs=1e-3)
    assert peak - x_min == pytest.approx(2.0, abs=5e-3)

    # The stash for this unit:mode was invalidated: a mode round-trip restores
    # the re-anchored window, not the pre-change one.
    panel.set_frequency_axis_mode("absolute")
    panel.set_frequency_axis_mode("shift")
    x_min, x_max, _y_min, _y_max = panel.get_view_limits()
    assert x_min == pytest.approx(-2.0 + delta, abs=5e-3)
    assert x_max == pytest.approx(2.0 + delta, abs=5e-3)


def test_plot_panel_basic_plot_fit_clear_flow(qapp: QApplication) -> None:
    panel = PlotPanel()
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")

    t = np.linspace(0.0, 5.0, 50)
    ds = MuonDataset(
        time=t,
        asymmetry=0.2 * np.exp(-0.5 * t),
        error=np.full_like(t, 0.01),
        metadata={"run_number": 7},
    )

    panel.plot_dataset(ds)
    panel.plot_fit(t, 0.2 * np.exp(-0.4 * t), label="fit")
    panel.clear_fit()
    panel.set_global_fits({7: (t, 0.2 * np.exp(-0.3 * t), "global")})
    panel.clear()

    assert panel._current_dataset is None
    assert panel._fit_curve is None
    assert panel._fit_curves == {}


def test_plot_panel_set_global_fits_preserves_multi_dataset_view(qapp: QApplication) -> None:
    panel = PlotPanel()
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")

    t = np.linspace(0.0, 5.0, 50)
    ds1 = MuonDataset(
        time=t,
        asymmetry=0.2 * np.exp(-0.5 * t),
        error=np.full_like(t, 0.01),
        metadata={"run_number": 7},
    )
    ds2 = MuonDataset(
        time=t,
        asymmetry=0.15 * np.exp(-0.3 * t),
        error=np.full_like(t, 0.01),
        metadata={"run_number": 8},
    )

    panel.plot_datasets([ds1, ds2])
    panel.set_global_fits(
        {
            7: (t, 0.2 * np.exp(-0.4 * t), "global"),
            8: (t, 0.15 * np.exp(-0.2 * t), "global"),
        }
    )

    assert len(panel._current_datasets) == 2
    assert panel._current_datasets[0] is ds1
    assert panel._current_datasets[1] is ds2


def test_plot_panel_set_global_fits_preserves_other_group_fits(qapp: QApplication) -> None:
    """Running a global fit for one group must not remove fit curves from others."""
    panel = PlotPanel()
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")

    t = np.linspace(0.0, 5.0, 50)

    # First global fit (group A, runs 1 & 2)
    panel.set_global_fits(
        {
            1: (t, 0.2 * np.exp(-0.5 * t), "Global Fit", []),
            2: (t, 0.15 * np.exp(-0.3 * t), "Global Fit", []),
        }
    )
    assert 1 in panel._fit_curves
    assert 2 in panel._fit_curves

    # Second global fit (group B, runs 3 & 4)
    panel.set_global_fits(
        {
            3: (t, 0.25 * np.exp(-0.4 * t), "Global Fit", []),
            4: (t, 0.10 * np.exp(-0.6 * t), "Global Fit", []),
        }
    )

    # Both groups' fit curves should be present
    assert 1 in panel._fit_curves, "Group A fit for run 1 was incorrectly removed"
    assert 2 in panel._fit_curves, "Group A fit for run 2 was incorrectly removed"
    assert 3 in panel._fit_curves
    assert 4 in panel._fit_curves


def test_plot_panel_can_render_grouped_time_domain_subplots(qapp: QApplication) -> None:
    panel = PlotPanel()
    if not getattr(panel, "_has_mpl", False):
        pytest.skip("matplotlib backend not available in this environment")

    t = np.linspace(0.0, 5.0, 50)
    ds1 = MuonDataset(
        time=t,
        asymmetry=100.0 * np.exp(-0.2 * t),
        error=np.full_like(t, 2.0),
        metadata={
            "run_number": -42001,
            "run_label": "Forward",
            "y_label": "Lifetime-corrected counts",
        },
    )
    ds2 = MuonDataset(
        time=t,
        asymmetry=90.0 * np.exp(-0.2 * t),
        error=np.full_like(t, 2.0),
        metadata={
            "run_number": -42002,
            "run_label": "Backward",
            "y_label": "Lifetime-corrected counts",
        },
    )

    panel.plot_grouped_time_domain_subplots([ds1, ds2])

    assert len(panel._current_datasets) == 2
    assert len(panel._subplot_axes_by_polarization) == 2
    assert panel._current_dataset is ds2


def _assert_spin_fits_widest_value(spin) -> None:
    """Fail if *spin*'s line edit clips the text of its range's widest value.

    Same measurement ``test_fourier_spinboxes_fit_their_widest_value_under_app_
    styling`` uses: a spinbox capped with a bare pixel literal (rather than
    ``metrics.spin_width_for``) hands its step-button chrome the text area's
    budget and clips the digits under the real app stylesheet.
    """
    spin.setValue(spin.maximum())
    widest = str(spin.maximum())
    edit = spin.lineEdit()
    needed = edit.fontMetrics().horizontalAdvance(widest)
    assert edit.width() >= needed + 4, (
        f"{spin.objectName() or spin} clips: line edit {edit.width()}px for {needed}px of text"
    )


def test_fourier_spinboxes_fit_their_widest_value_under_app_styling(qapp: QApplication) -> None:
    """The zero-pad / Burg / correlation spins must never clip their digits.

    A spinbox capped at the bare field width hands its step buttons the text
    area's budget: under the real app stylesheet the zero-pad spin rendered
    "16" in a 5px line edit. The cap must include the spin-chrome allowance
    (metrics.spin_width_for), measured with the styled MainWindow because the
    stylesheet is (re)applied after panels are constructed.
    """
    from asymmetry.gui.mainwindow import MainWindow

    window = MainWindow()
    try:
        window.show()
        qapp.processEvents()
        panel = window._fourier_panel
        for spin in (
            panel._padding_spin,
            panel._burg_order_min_spin,
            panel._burg_order_max_spin,
            panel._correlation_order_spin,
        ):
            _assert_spin_fits_widest_value(spin)
            qapp.processEvents()
            # Still capped: the WrapLongRows form must not stretch it row-wide.
            assert spin.maximumWidth() < 200
    finally:
        window.close()


def test_mainwindow_bunch_spin_fits_its_widest_value_under_app_styling(
    qapp: QApplication,
) -> None:
    """The main toolbar's bunch-factor spin must not clip 4-digit factors.

    Regression for the same defect fixed on the Fourier panel's spins: a
    literal ``setMaximumWidth`` sized for the field text alone squeezes the
    line edit once the spin-button chrome is added back in by the real
    stylesheet.
    """
    from asymmetry.gui.mainwindow import MainWindow

    window = MainWindow()
    try:
        window.show()
        qapp.processEvents()
        _assert_spin_fits_widest_value(window._view_bunch_spin)
    finally:
        window.close()


def test_multi_group_fit_window_exclude_spins_fit_their_widest_value_under_app_styling(
    qapp: QApplication,
) -> None:
    """The grouped-fit count-mode exclude-window spins must not clip.

    ``_exclude_min``/``_exclude_max`` range up to 1000.000 (µs); a bare
    ``setMaximumWidth(76)`` clipped the widest value under the app stylesheet
    even with the spin buttons hidden. ``_dpsep_spin`` shares the same literal
    but never clipped (its range tops out at 5.000), so it is asserted here to
    guard against a future range widening silently reintroducing the clip.
    """
    from asymmetry.gui.mainwindow import MainWindow

    window = MainWindow()
    try:
        window.show()
        qapp.processEvents()
        panel = window._multi_group_fit_window
        window._fit_stack.setCurrentWidget(panel)
        qapp.processEvents()
        for spin in (panel._exclude_min, panel._exclude_max, panel._dpsep_spin):
            _assert_spin_fits_widest_value(spin)
            qapp.processEvents()
    finally:
        window.close()


def test_grouping_dialog_bunch_spin_fits_its_widest_value_under_app_styling(
    qapp: QApplication,
) -> None:
    """The grouping dialog's bunching-factor spin must not clip up to 10000."""
    import numpy as np

    from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
    from asymmetry.gui.mainwindow import MainWindow
    from asymmetry.gui.windows.grouping_dialog import GroupingDialog

    window = MainWindow()
    window.show()
    qapp.processEvents()
    try:
        histograms = [
            Histogram(counts=np.array([100.0, 100.0, 100.0, 100.0]), bin_width=0.01),
            Histogram(counts=np.array([50.0, 50.0, 50.0, 50.0]), bin_width=0.01),
        ]
        run = Run(
            run_number=4001,
            histograms=histograms,
            metadata={"run_number": 4001, "title": "Grouping Test"},
            grouping={
                "groups": {1: [1], 2: [2]},
                "forward_group": 1,
                "backward_group": 2,
                "alpha": 1.0,
                "first_good_bin": 0,
                "last_good_bin": 3,
            },
        )
        t = np.array([0.0, 0.01, 0.02, 0.03])
        dataset = MuonDataset(
            time=t,
            asymmetry=np.zeros_like(t),
            error=np.full_like(t, 0.01),
            metadata={"run_number": 4001},
            run=run,
        )
        # Do not close the dialog here: dirtying `_bunch_spin` below arms its
        # unsaved-changes guard, whose modal blocks forever headless. The
        # autouse `_cleanup_qt_widgets` fixture calls `_clear_dirty()` before
        # closing every live top-level widget at teardown.
        dialog = GroupingDialog([dataset])
        dialog.show()
        qapp.processEvents()
        _assert_spin_fits_widest_value(dialog._bunch_spin)
    finally:
        window.close()


def test_maxent_panel_phase_edit_switches_off_auto_seed(qapp: QApplication) -> None:
    """Hand-editing a Phase cell must untick "Seed phases from data" — the
    data-derived seeding would otherwise silently override the edited value."""
    panel = MaxEntPanel()
    panel.set_group_definitions({1: "F", 2: "B"})
    assert panel._auto_phase_seed_check.isChecked() is True

    panel._group_table.item(0, 2).setText("45.0")

    assert panel._auto_phase_seed_check.isChecked() is False
    assert panel.get_state()["auto_phase_seed"] is False

    # Programmatic (re)population must NOT count as a user edit.
    panel.set_auto_phase_seed(True)
    panel.set_group_definitions({1: "F", 2: "B"}, {1: 30.0})
    assert panel._auto_phase_seed_check.isChecked() is True
    panel.apply_phase_table({1: 60.0})
    assert panel._auto_phase_seed_check.isChecked() is True
