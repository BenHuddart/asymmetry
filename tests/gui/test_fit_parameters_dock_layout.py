"""Default-width layout, single-row series strip, and rich tooltips in Parameters dock."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from asymmetry.core.fitting.parameter_models import (
    ModelFitRange,
    ParameterCompositeModel,
    ParameterModelFit,
    fit_parameter_model,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.styles import tokens
from asymmetry.gui.styles.widgets import SECTION_HEADER_OBJECT_NAME

pytestmark = [pytest.mark.gui]

_STEERING_POINTS = [
    (44989, 1.00, 7.96, 0.15),
    (44990, 0.75, 6.95, 0.15),
    (44991, 0.50, 6.03, 0.15),
    (44992, 0.25, 5.45, 0.15),
    (44993, 0.00, 5.18, 0.15),
    (44994, -0.25, 5.29, 0.15),
    (44995, -0.50, 5.63, 0.15),
    (44996, -0.75, 6.10, 0.15),
    (44997, -1.00, 6.98, 0.15),
]
_STEERING_KEY = "custom:steering"


def _settle(app: QApplication, steps: int = 6) -> None:
    for _ in range(steps):
        app.processEvents()


def _open_parameters_dock(
    qapp: QApplication, width: int, height: int
) -> tuple[MainWindow, QWidget]:
    window = MainWindow()
    window.resize(width, height)
    window.show()
    _settle(qapp)
    dock = window._dock_fit_parameters
    dock.show()
    dock.raise_()
    _settle(qapp)
    return window, dock


def _assert_fully_in_viewport(viewport: QWidget, widget: QWidget, name: str) -> None:
    assert widget.isVisibleTo(viewport), f"{name} is not visible"
    rect = widget.rect()
    for corner_name, pt in (("topLeft", rect.topLeft()), ("bottomRight", rect.bottomRight())):
        mapped = widget.mapTo(viewport, pt)
        assert viewport.rect().contains(mapped), (
            f"{name}.{corner_name} ({mapped.x()}, {mapped.y()}) clipped outside "
            f"viewport {viewport.width()}x{viewport.height()}"
        )


def _assert_actions_and_plot_visible(dock) -> None:
    area = dock.widget()
    viewport = area.viewport()
    panel = dock.parentWidget()._fit_parameters_panel
    assert area.horizontalScrollBar().maximum() == 0
    assert area.horizontalScrollBar().value() == 0
    for name, widget in (
        ("Table", panel._table_button),
        ("Export (⋯)", panel._more_button),
        ("Add (+)", panel._add_button),
        ("Subplots", panel._subplots_button),
        ("Overlay", panel._overlay_button),
        ("Plot pages", panel._plot_pages),
    ):
        _assert_fully_in_viewport(viewport, widget, name)
    if panel._plot_mode() == "Subplots":
        for card in panel._card_stack.cards():
            _assert_fully_in_viewport(viewport, card, f"Card({card.name})")
            _assert_fully_in_viewport(viewport, card.canvas, f"CardCanvas({card.name})")
    else:
        _assert_fully_in_viewport(viewport, panel._canvas, "OverlayCanvas")


def _steering_fit() -> ParameterModelFit:
    import numpy as np

    xs = np.array([row[1] for row in _STEERING_POINTS], dtype=float)
    ys = np.array([row[2] for row in _STEERING_POINTS], dtype=float)
    yerr = np.array([row[3] for row in _STEERING_POINTS], dtype=float)
    model = ParameterCompositeModel(["Cubic"])
    seed = ParameterSet(
        [
            Parameter("c0", value=5.2),
            Parameter("c1", value=0.2),
            Parameter("c2", value=2.3),
            Parameter("c3", value=0.3),
        ]
    )
    result = fit_parameter_model(xs, ys, yerr, model, seed, x_min=-1.0, x_max=1.0)
    assert result.success
    return ParameterModelFit(
        parameter_name="a0",
        x_key=_STEERING_KEY,
        ranges=[
            ModelFitRange(
                x_min=-1.0,
                x_max=1.0,
                model=model,
                parameters=result.parameters,
                result=result,
            )
        ],
        active=True,
    )


@pytest.mark.parametrize(("win_w", "win_h"), [(1280, 720), (1280, 800)])
def test_emu_steering_plot_and_actions_fit_default_dock_width(
    qapp: QApplication, win_w: int, win_h: int
) -> None:
    """Whole EMU steering plot and +, Table, ⋯, Subplots, Overlay fit without horizontal scroll."""
    window, dock = _open_parameters_dock(qapp, win_w, win_h)
    panel = window._fit_parameters_panel
    rows = [
        {
            "run_number": run,
            "run_label": str(run),
            "field": 100.0,
            "temperature": 295.0,
            "values": {"a0": a0},
            "errors": {"a0": a0_err},
            "model_name": "Oscillatory (Ag mask)",
            "custom_values": {_STEERING_KEY: f"{current:.2f}"},
        }
        for run, current, a0, a0_err in _STEERING_POINTS
    ]
    panel.set_custom_x_fields([("Steering current (A)", _STEERING_KEY)])
    panel.load_representation_series(
        [("emu-steering", "Oscillatory (Ag mask) · 0–15 µs · 44989–44997", rows)],
        short_names_by_id={"emu-steering": "44989–44997"},
        model_names_by_id={"emu-steering": "Oscillatory (Ag mask)"},
        fit_ranges_by_id={"emu-steering": "0–15 µs"},
        select_id="emu-steering",
    )
    idx = panel._x_combo.findData(_STEERING_KEY)
    panel._x_combo.setCurrentIndex(idx)
    panel._model_fits["a0"] = _steering_fit()
    panel._sync_active_group_state()
    panel._refresh_model_fit_button_labels()
    _settle(qapp)

    _assert_actions_and_plot_visible(dock)

    # Overlay mode keeps the entire canvas and actions in view too.
    panel._overlay_button.setChecked(True)
    _settle(qapp)
    _assert_actions_and_plot_visible(dock)

    # Even with a long custom-column skip warning or Angle Fold, nothing clips horizontally.
    panel._subplots_button.setChecked(True)
    panel._x_auto_hint.setText("⚠ 1/9 skipped (empty/non-numeric)")
    _settle(qapp)
    _assert_actions_and_plot_visible(dock)

    panel.set_angle_x_field(("Angle (°)", "angle"))
    panel._x_combo.setCurrentText("Angle (°)")
    _settle(qapp)
    _assert_actions_and_plot_visible(dock)


def _load_thirteen_llz_series(panel, *, with_group_sections: bool) -> list[str]:
    entries = []
    shorts = {}
    models = {}
    ranges = {}
    globals_by_id = {}
    sections = []
    ids: list[str] = []
    for index in range(13):
        temp = 160 + index * 20
        first_run = 51341 + index * 3
        bid = f"llz-{index}"
        ids.append(bid)
        rows = [
            {
                "run_number": first_run + offset,
                "run_label": str(first_run + offset),
                "field": float(offset * 5),
                "temperature": float(temp),
                "values": {
                    "A_1": 15.0,
                    "Delta": 0.3,
                    "nu": 0.2 + 0.05 * index,
                    "A_bg": 5.0,
                    "B_L": float(offset * 5),
                },
                "errors": {"A_1": 0.1, "Delta": 0.01, "nu": 0.02, "A_bg": 0.05, "B_L": 0.0},
            }
            for offset in range(3)
        ]
        entries.append((bid, f"Keren + Constant · 0–12 µs · Al-LLZ {temp} K", rows))
        shorts[bid] = f"{first_run}–{first_run + 2}"
        models[bid] = "Keren + Constant"
        ranges[bid] = "0–12 µs"
        globals_by_id[bid] = {
            "A_1": {"value": 15.0},
            "Delta": {"value": 0.3},
            "nu": {"value": 0.2 + 0.05 * index},
            "A_bg": {"value": 5.0},
        }
        sections.append((f"Al-LLZ {temp} K", tokens.GROUP_HEADER_BG, [bid], None))
    panel.load_representation_series(
        entries,
        short_names_by_id=shorts,
        model_names_by_id=models,
        fit_ranges_by_id=ranges,
        global_params_by_id=globals_by_id,
        sections=sections if with_group_sections else None,
        select_id=ids[0],
    )
    return ids


@pytest.mark.parametrize(("win_w", "win_h"), [(1280, 720), (1280, 800)])
@pytest.mark.parametrize("with_group_sections", [True, False])
def test_thirteen_llz_series_stay_single_row_and_keep_actions_and_plot_visible(
    qapp: QApplication, win_w: int, win_h: int, with_group_sections: bool
) -> None:
    """13 Al-LLZ series occupy one horizontally scrollable row; actions and plot stay visible."""
    window, dock = _open_parameters_dock(qapp, win_w, win_h)
    panel = window._fit_parameters_panel
    ids = _load_thirteen_llz_series(panel, with_group_sections=with_group_sections)
    _settle(qapp)

    strip = panel._series_strip
    assert strip.horizontalScrollBar().maximum() > 0
    assert dock.widget().horizontalScrollBar().maximum() == 0
    assert dock.widget().verticalScrollBar().maximum() == 0

    # Every chip sits on the same single horizontal row (within 2 px for active 2px border).
    chip_ys = [panel._group_button_map[sid].pos().y() for sid in ids]
    assert max(chip_ys) - min(chip_ys) <= 2

    # Actions (+, Table, ⋯, Subplots, Overlay) and plot stay completely visible.
    _assert_actions_and_plot_visible(dock)

    # Mouse wheel scrolls the series strip horizontally to reach off-screen chips.
    before = strip.horizontalScrollBar().value()
    wheel = QWheelEvent(
        QPointF(10.0, 10.0),
        QPointF(10.0, 10.0),
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    strip.wheelEvent(wheel)
    assert strip.horizontalScrollBar().value() > before

    # Selecting the last off-screen series scrolls its chip into the strip's viewport.
    panel.select_series([ids[-1]])
    _settle(qapp)
    last_chip = panel._group_button_map[ids[-1]]
    last_right = last_chip.mapTo(strip.viewport(), last_chip.rect().bottomRight())
    assert strip.viewport().rect().contains(last_right)


def test_chip_labels_and_tooltips_show_full_metadata_for_auto_and_custom_names(
    qapp: QApplication,
) -> None:
    """Short/long custom and auto labels carry full name, model, fit range, and run count."""
    window, _dock = _open_parameters_dock(qapp, 1280, 800)
    panel = window._fit_parameters_panel
    rows = [
        {
            "run_number": 51341 + i,
            "run_label": str(51341 + i),
            "field": float(i * 5),
            "temperature": 160.0,
            "values": {"nu": 0.2 + 0.05 * i},
            "errors": {"nu": 0.01},
        }
        for i in range(3)
    ]
    long_custom = "Al-LLZ high-temperature calibration sweep 404 K"
    panel.load_representation_series(
        [
            ("auto-1", "Keren + Constant · 0–12 µs · Al-LLZ 160 K", rows),
            ("short-custom", "Cooldown", rows[:1]),
            ("long-custom", long_custom, rows),
        ],
        short_names_by_id={
            "auto-1": "51341–51343",
            "short-custom": "Cooldown",
            "long-custom": long_custom,
        },
        model_names_by_id={
            "auto-1": "Keren + Constant",
            "short-custom": "Exponential",
            "long-custom": "Keren + Constant",
        },
        fit_ranges_by_id={
            "auto-1": "0–12 µs",
            "short-custom": "full",
            "long-custom": "0.1–10 µs",
        },
        stale_reasons={"long-custom": "Membership changed since last fit."},
        select_id="auto-1",
    )
    _settle(qapp)

    auto_btn = panel._group_button_map["auto-1"]
    assert auto_btn.text() == "51341–51343"
    assert auto_btn.toolTip().splitlines() == [
        "Keren + Constant · 0–12 µs · Al-LLZ 160 K",
        "Model: Keren + Constant",
        "Fit range: 0–12 µs",
        "Runs: 3",
        "Click to view this series · Shift+click to overlay it with the selected series.",
    ]

    short_btn = panel._group_button_map["short-custom"]
    assert short_btn.text() == "Cooldown"
    assert "Model: Exponential" in short_btn.toolTip()
    assert "Fit range: full" in short_btn.toolTip()
    assert "Runs: 1" in short_btn.toolTip()

    long_btn = panel._group_button_map["long-custom"]
    assert "…" in long_btn.text()
    assert long_btn.text().endswith(" ⚠")
    assert long_btn.toolTip().splitlines() == [
        "Membership changed since last fit.",
        long_custom,
        "Model: Keren + Constant",
        "Fit range: 0.1–10 µs",
        "Runs: 3",
        "Click to view this series · Shift+click to overlay it with the selected series.",
    ]


def test_inline_section_headers_and_active_vs_overlaid_selection(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-section headers stay inline on one row and active vs overlaid styling stays distinct."""
    window, _dock = _open_parameters_dock(qapp, 1280, 800)
    panel = window._fit_parameters_panel

    def row(run: int) -> list[dict]:
        return [
            {
                "run_number": run,
                "run_label": str(run),
                "field": 100.0,
                "temperature": 10.0,
                "values": {"Lambda": 0.1},
                "errors": {"Lambda": 0.01},
            }
        ]

    # Single group-less Standalone section shows no header.
    panel.load_representation_series(
        [("s1", "S1", row(1))],
        sections=[("Standalone", None, ["s1"], None)],
    )
    assert panel._series_strip.section_headers() == []

    # Multiple sections show inline headers with swatch + joint tooltip on the same row.
    panel.load_representation_series(
        [("j1", "Joint A", row(1)), ("j2", "Joint B", row(2)), ("g1", "Group C", row(3))],
        sections=[
            ("Joint: A + B", None, ["j1", "j2"], "Joint A\nJoint B"),
            ("T scan — EuO", tokens.GROUP_HEADER_BG, ["g1"], None),
        ],
        select_id="j1",
    )
    _settle(qapp)
    headers = panel._series_strip.section_headers()
    assert len(headers) == 2
    assert headers[0].findChild(QLabel, SECTION_HEADER_OBJECT_NAME).text() == "JOINT: A + B"
    assert headers[0].toolTip() == "Joint A\nJoint B"
    assert headers[1].findChild(QLabel, SECTION_HEADER_OBJECT_NAME).text() == "T SCAN — EUO"
    assert headers[1].layout().count() == 2  # swatch + section label

    # Shift+click overlays j2 while keeping j1 active and visually distinct.
    monkeypatch.setattr(
        "asymmetry.gui.panels.fit_parameters_panel.QApplication.keyboardModifiers",
        lambda: Qt.KeyboardModifier.ShiftModifier,
    )
    panel._group_button_map["j2"].click()
    assert panel._active_group_id == "j1"
    assert panel._group_button_map["j1"].isChecked()
    assert panel._group_button_map["j2"].isChecked()
    assert f"2px solid {tokens.ACCENT_RED}" in panel._group_button_map["j1"].styleSheet()
    assert f"1px solid {tokens.ACCENT_RED}" in panel._group_button_map["j2"].styleSheet()
    assert f"2px solid {tokens.ACCENT_RED}" not in panel._group_button_map["j2"].styleSheet()
