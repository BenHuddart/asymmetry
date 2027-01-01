"""Default-width layout, single-row series strip, and rich tooltips in Parameters dock."""

from __future__ import annotations

import warnings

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

pytestmark = [pytest.mark.gui, pytest.mark.styled]

_STEERING_POINTS = [
    (1001 + idx, current, 6.0 + 3.0 * (current + 0.1) ** 2, 0.15)
    for idx, current in enumerate((-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0))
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
            "model_name": "Oscillatory",
            "custom_values": {_STEERING_KEY: f"{current:.2f}"},
        }
        for run, current, a0, a0_err in _STEERING_POINTS
    ]
    panel.set_custom_x_fields([("Steering current (A)", _STEERING_KEY)])
    panel.load_representation_series(
        [("steering-scan", "Oscillatory · 0–15 µs · 1001–1009", rows)],
        short_names_by_id={"steering-scan": "1001–1009"},
        model_names_by_id={"steering-scan": "Oscillatory"},
        fit_ranges_by_id={"steering-scan": "0–15 µs"},
        select_id="steering-scan",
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


def _load_thirteen_synthetic_series(panel, *, with_group_sections: bool) -> list[str]:
    entries = []
    shorts = {}
    models = {}
    ranges = {}
    run_ranges = {}
    globals_by_id = {}
    sections = []
    ids: list[str] = []
    for index in range(13):
        temp = 100 + index * 20
        first_run = 2001 + index * 3
        bid = f"scan-{index}"
        ids.append(bid)
        rows = [
            {
                "run_number": first_run + offset,
                "run_label": str(first_run + offset),
                "field": float(offset * 10),
                "temperature": float(temp),
                "values": {
                    "A_1": 15.0,
                    "Delta": 0.3,
                    "nu": 0.2 + 0.05 * index,
                    "A_bg": 5.0,
                    "B_L": float(offset * 10),
                },
                "errors": {"A_1": 0.1, "Delta": 0.01, "nu": 0.02, "A_bg": 0.05, "B_L": 0.0},
            }
            for offset in range(3)
        ]
        scan_name = f"Scan {temp} K"
        run_span = f"{first_run}–{first_run + 2}"
        entries.append((bid, f"Exponential + Constant · 0–10 µs · {scan_name}", rows))
        shorts[bid] = scan_name if with_group_sections else run_span
        models[bid] = "Exponential + Constant"
        ranges[bid] = "0–10 µs"
        run_ranges[bid] = run_span
        globals_by_id[bid] = {
            "A_1": {"value": 15.0},
            "Delta": {"value": 0.3},
            "nu": {"value": 0.2 + 0.05 * index},
            "A_bg": {"value": 5.0},
        }
        sections.append((scan_name, tokens.GROUP_HEADER_BG, [bid], None))
    panel.load_representation_series(
        entries,
        short_names_by_id=shorts,
        model_names_by_id=models,
        fit_ranges_by_id=ranges,
        run_ranges_by_id=run_ranges,
        global_params_by_id=globals_by_id,
        sections=sections if with_group_sections else None,
        select_id=ids[0],
    )
    return ids


@pytest.mark.parametrize(("win_w", "win_h"), [(1280, 720), (1280, 800)])
@pytest.mark.parametrize("with_group_sections", [True, False])
def test_thirteen_series_stay_single_row_and_keep_actions_and_plot_visible(
    qapp: QApplication, win_w: int, win_h: int, with_group_sections: bool
) -> None:
    """13 series occupy one horizontally scrollable row; actions and plot stay visible."""
    window, dock = _open_parameters_dock(qapp, win_w, win_h)
    panel = window._fit_parameters_panel
    ids = _load_thirteen_synthetic_series(panel, with_group_sections=with_group_sections)
    _settle(qapp)

    strip = panel._series_strip
    assert strip.horizontalScrollBar().maximum() > 0
    assert dock.widget().horizontalScrollBar().maximum() == 0
    assert dock.widget().verticalScrollBar().maximum() == 0
    assert strip.section_headers() == []

    first_chip = panel._group_button_map[ids[0]]
    if with_group_sections:
        assert first_chip.text() == "Scan 100 K"
        assert not first_chip.icon().isNull()
        assert "Runs: 2001–2003 (3)" in first_chip.toolTip()
        assert "Group:" not in first_chip.toolTip()
    else:
        assert first_chip.text() == "2001–2003"
        assert first_chip.icon().isNull()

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
            "run_number": 3001 + i,
            "run_label": str(3001 + i),
            "field": float(i * 10),
            "temperature": 120.0,
            "values": {"nu": 0.2 + 0.05 * i},
            "errors": {"nu": 0.01},
        }
        for i in range(3)
    ]
    long_custom = "Synthetic high-temperature calibration sweep 360 K"
    panel.load_representation_series(
        [
            ("auto-1", "Exponential + Constant · 0–10 µs · Scan 120 K", rows),
            ("short-custom", "Cooldown", rows[:1]),
            ("long-custom", long_custom, rows),
        ],
        short_names_by_id={
            "auto-1": "3001–3003",
            "short-custom": "Cooldown",
            "long-custom": long_custom,
        },
        model_names_by_id={
            "auto-1": "Exponential + Constant",
            "short-custom": "Exponential",
            "long-custom": "Exponential + Constant",
        },
        fit_ranges_by_id={
            "auto-1": "0–10 µs",
            "short-custom": "",
            "long-custom": "0.1–10 µs",
        },
        stale_reasons={"long-custom": "Membership changed since last fit."},
        select_id="auto-1",
    )
    _settle(qapp)

    auto_btn = panel._group_button_map["auto-1"]
    assert auto_btn.text() == "3001–3003"
    assert auto_btn.toolTip().splitlines() == [
        "Exponential + Constant · 0–10 µs · Scan 120 K",
        "Model: Exponential + Constant",
        "Fit range: 0–10 µs",
        "Runs: 3001–3003 (3)",
        "Click to view this series · Shift+click to overlay it with the selected series.",
    ]

    short_btn = panel._group_button_map["short-custom"]
    assert short_btn.text() == "Cooldown"
    assert "Model: Exponential" in short_btn.toolTip()
    assert "Fit range:" not in short_btn.toolTip()
    assert "Runs: 3001 (1)" in short_btn.toolTip()

    long_btn = panel._group_button_map["long-custom"]
    assert "…" in long_btn.text()
    assert long_btn.text().endswith(" ⚠")
    assert long_btn.toolTip().splitlines() == [
        "Membership changed since last fit.",
        long_custom,
        "Model: Exponential + Constant",
        "Fit range: 0.1–10 µs",
        "Runs: 3001–3003 (3)",
        "Click to view this series · Shift+click to overlay it with the selected series.",
    ]


def test_inline_section_headers_and_active_vs_overlaid_selection(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-chip sections show inline headers; 1-chip sections collapse onto their chips."""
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

    # Multi-chip sections show inline headers with swatch/tooltip; 1-chip group collapses cleanly.
    panel.load_representation_series(
        [
            ("j1", "Joint A", row(1)),
            ("j2", "Joint B", row(2)),
            ("m1", "B = 60 G · 0–8 µs", row(3)),
            ("m2", "B = 60 G · 0–6 µs", row(4)),
            ("g1", "Cooldown", row(5)),
            ("j-solo", "Solo joint member", row(6)),
        ],
        short_names_by_id={
            "j1": "1",
            "j2": "2",
            "m1": "3 · 0–8 µs",
            "m2": "4 · 0–6 µs",
            "g1": "Cooldown",
            "j-solo": "6",
        },
        sections=[
            ("Joint: A + B", None, ["j1", "j2"], "Joint A\nJoint B"),
            ("B = 60 G", tokens.GROUP_HEADER_BG, ["m1", "m2"], None),
            ("T scan — EuO", tokens.GROUP_HEADER_BG, ["g1"], None),
            ("Joint: Solo", None, ["j-solo"], "Solo joint member\nOther member"),
        ],
        select_id="j1",
    )
    _settle(qapp)
    headers = panel._series_strip.section_headers()
    assert len(headers) == 2
    assert headers[0].findChild(QLabel, SECTION_HEADER_OBJECT_NAME).text() == "JOINT: A + B"
    assert headers[0].toolTip() == "Joint A\nJoint B"
    assert headers[1].findChild(QLabel, SECTION_HEADER_OBJECT_NAME).text() == "B = 60 G"
    assert headers[1].layout().count() == 2  # swatch + section label

    # Collapsed 1-chip custom-renamed group chip carries group swatch + Group line in tooltip.
    g1_btn = panel._group_button_map["g1"]
    assert g1_btn.text() == "Cooldown"
    assert not g1_btn.icon().isNull()
    assert "Group: T scan — EuO" in g1_btn.toolTip()
    assert "Runs: 5 (1)" in g1_btn.toolTip()

    # Collapsed 1-chip section with tooltip retains its tooltip text on the chip.
    j_solo_tip = panel._group_button_map["j-solo"].toolTip()
    assert "Solo joint member\nOther member" in j_solo_tip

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

    # _group_button_map is a live read-only view backed by SeriesChipStrip.
    with pytest.raises(TypeError):
        panel._group_button_map["extra"] = panel._group_button_map["j1"]  # type: ignore[index]


def test_tooltip_uses_physical_run_count_and_labels_shared_batch_sources(
    qapp: QApplication,
) -> None:
    """Acquisition chips report physical run range + count; trend chips report Sources."""
    window, _dock = _open_parameters_dock(qapp, 1280, 800)
    panel = window._fit_parameters_panel
    acq_rows = [
        {
            "run_number": 3001,
            "run_label": "3001",
            "field": 0.0,
            "temperature": 100.0,
            "values": {"nu": 0.2},
            "errors": {"nu": 0.01},
        },
        {
            "run_number": 3003,
            "run_label": "3003",
            "field": 20.0,
            "temperature": 100.0,
            "values": {"nu": 0.3},
            "errors": {"nu": 0.01},
        },
    ]
    gapped_rows = [
        {
            "run_number": run,
            "run_label": str(run),
            "field": float(idx * 10),
            "temperature": 100.0,
            "values": {"nu": 0.2},
            "errors": {"nu": 0.01},
        }
        for idx, run in enumerate((2923, 2941, 2960))
    ]
    shared_rows = [
        {
            "run_number": i + 1,
            "is_acquisition": False,
            "field": 0.0,
            "temperature": 100.0 + 20.0 * i,
            "values": {"nu": 0.2 + 0.05 * i},
            "errors": {"nu": 0.01},
        }
        for i in range(4)
    ]
    panel.load_representation_series(
        [
            ("acq", "Exponential + Constant · 0–10 µs", acq_rows),
            ("acq-no-range", "Exponential + Constant · 0–10 µs", acq_rows),
            ("gapped", "Exponential · 0–10 µs", gapped_rows),
            ("trend", "ν (shared)", shared_rows),
        ],
        short_names_by_id={
            "acq": "Scan 100 K",
            "acq-no-range": "3001–3003",
            "gapped": "Gapped",
            "trend": "ν (shared)",
        },
        model_names_by_id={
            "acq": "Exponential + Constant",
            "acq-no-range": "Exponential + Constant",
            "gapped": "Exponential",
            "trend": "",
        },
        fit_ranges_by_id={
            "acq": "0–10 µs",
            "acq-no-range": "0–10 µs",
            "gapped": "0–10 µs",
            "trend": "",
        },
        run_ranges_by_id={"acq": "3001–3003", "gapped": "2923…2960 (3)"},
        run_counts_by_id={"acq": 3, "acq-no-range": 3, "gapped": 3, "trend": 4},
        select_id="acq",
    )
    _settle(qapp)

    acq_tip = panel._group_button_map["acq"].toolTip()
    assert "Runs: 3001–3003 (3)" in acq_tip
    assert "Fit range: 0–10 µs" in acq_tip

    # When run_counts_by_id exceeds rows and run_ranges_by_id is omitted, show count only.
    no_range_tip = panel._group_button_map["acq-no-range"].toolTip()
    assert "\nRuns: 3\n" in no_range_tip

    # Gapped compact_run_range already carries "(3)"; never duplicate "(3) (3)".
    gapped_tip = panel._group_button_map["gapped"].toolTip()
    assert "\nRuns: 2923…2960 (3)\n" in gapped_tip

    trend_tip = panel._group_button_map["trend"].toolTip()
    assert "Sources: 4" in trend_tip
    assert "Runs:" not in trend_tip
    assert "Fit range:" not in trend_tip


def test_elided_colliding_chips_stay_visually_distinct(qapp: QApplication) -> None:
    """Colliding chips stay distinct across the whole section, including after elision."""
    window, _dock = _open_parameters_dock(qapp, 1280, 800)
    panel = window._fit_parameters_panel

    def row(run: int) -> list[dict]:
        return [
            {
                "run_number": run,
                "run_label": str(run),
                "field": 0.0,
                "temperature": 100.0,
                "values": {"nu": 0.2},
                "errors": {"nu": 0.01},
            }
        ]

    # Case 1: shared prefix + shared " + Constant" suffix.
    panel.load_representation_series(
        [
            ("exp", "Exponential + Constant · 3001–3003", row(3001)),
            ("gauss", "Gaussian + Constant · 3001–3003", row(3001)),
        ],
        short_names_by_id={
            "exp": "3001–3003 · Exponential + Constant",
            "gauss": "3001–3003 · Gaussian + Constant",
        },
        select_id="exp",
    )
    _settle(qapp)
    exp_text = panel._group_button_map["exp"].text()
    gauss_text = panel._group_button_map["gauss"].text()
    assert exp_text != gauss_text
    assert "Exp" in exp_text and "Gauss" in gauss_text

    # Case 2: shared prefix + shared "–10 µs" suffix.
    panel.load_representation_series(
        [
            ("w1", "Exponential · 0.015–10 µs", row(3001)),
            ("w2", "Exponential · 0.025–10 µs", row(3001)),
        ],
        short_names_by_id={
            "w1": "3001–3003 · 0.015–10 µs",
            "w2": "3001–3003 · 0.025–10 µs",
        },
        select_id="w1",
    )
    _settle(qapp)
    w1_text = panel._group_button_map["w1"].text()
    w2_text = panel._group_button_map["w2"].text()
    assert w1_text != w2_text
    assert "0.015" in w1_text and "0.025" in w2_text

    # Case 3: section-wide uniqueness when an ordinal name already exists ("Cool (1)").
    panel.load_representation_series(
        [
            ("c1", "Cool A", row(3001)),
            ("c2", "Cool B", row(3002)),
            ("c3", "Cool (1)", row(3003)),
        ],
        short_names_by_id={"c1": "Cool", "c2": "Cool", "c3": "Cool (1)"},
        select_id="c1",
    )
    _settle(qapp)
    texts = [panel._group_button_map[key].text() for key in ("c1", "c2", "c3")]
    assert len(set(texts)) == 3
    assert texts[2] == "Cool (1)"

    # Case 4: collapsed 1-chip group sections with colliding elided names stay distinct strip-wide.
    panel.load_representation_series(
        [
            ("g1", "Campaign alpha 100 K sweep", row(3001)),
            ("g2", "Campaign alpha 120 K sweep", row(3002)),
        ],
        short_names_by_id={
            "g1": "Campaign alpha 100 K sweep",
            "g2": "Campaign alpha 120 K sweep",
        },
        sections=[
            ("Campaign alpha 100 K sweep", tokens.GROUP_HEADER_BG, ["g1"], None),
            ("Campaign alpha 120 K sweep", tokens.GROUP_HEADER_BG, ["g2"], None),
        ],
        select_id="g1",
    )
    _settle(qapp)
    assert panel._series_strip.section_headers() == []
    g1_text = panel._group_button_map["g1"].text()
    g2_text = panel._group_button_map["g2"].text()
    assert g1_text != g2_text
    assert "100" in g1_text and "120" in g2_text

    # Case 5: identical names ending with '_' preserve the name (never collapse to "… (1)").
    panel.load_representation_series(
        [
            ("dup1", "Sample_run_", row(3001)),
            ("dup2", "Sample_run_", row(3002)),
        ],
        short_names_by_id={"dup1": "Sample_run_", "dup2": "Sample_run_"},
        select_id="dup1",
    )
    _settle(qapp)
    dup1_text = panel._group_button_map["dup1"].text()
    dup2_text = panel._group_button_map["dup2"].text()
    assert dup1_text != dup2_text
    assert dup1_text.startswith("Sample") and dup1_text.endswith("(1)")
    assert dup2_text.startswith("Sample") and dup2_text.endswith("(2)")
    assert not dup1_text.startswith("…")
    assert not dup2_text.startswith("…")

    # Case 6: prefix-of-sibling names never slice the shorter label to an empty string.
    panel.load_representation_series(
        [
            ("p1", "Scan ", row(3001)),
            ("p2", "Scan 2", row(3002)),
        ],
        short_names_by_id={"p1": "Scan ", "p2": "Scan 2"},
        select_id="p1",
    )
    _settle(qapp)
    assert panel._group_button_map["p1"].text() == "Scan "
    assert panel._group_button_map["p2"].text() == "Scan 2"


@pytest.mark.parametrize("load_before_show", [False, True])
def test_initial_offscreen_active_chip_is_revealed_after_layout(
    qapp: QApplication, load_before_show: bool
) -> None:
    """Loading 20 series with the last chip active scrolls it into view after layout settles."""
    entries = []
    shorts = {}
    for index in range(20):
        bid = f"s{index}"
        r0 = 4001 + index * 3
        entries.append(
            (
                bid,
                f"Exponential · 0–10 µs · {r0}–{r0 + 2}",
                [
                    {
                        "run_number": r0,
                        "run_label": str(r0),
                        "field": 0.0,
                        "temperature": 100.0 + index,
                        "values": {"nu": 0.2},
                        "errors": {"nu": 0.01},
                    }
                ],
            )
        )
        shorts[bid] = f"{r0}–{r0 + 2}"

    if load_before_show:
        window = MainWindow()
        panel = window._fit_parameters_panel
        panel.load_representation_series(entries, short_names_by_id=shorts, select_id="s19")
        window.resize(1280, 720)
        window.show()
        dock = window._dock_fit_parameters
        dock.show()
        dock.raise_()
        _settle(qapp, steps=10)
    else:
        window, dock = _open_parameters_dock(qapp, 1280, 720)
        panel = window._fit_parameters_panel
        panel.load_representation_series(entries, short_names_by_id=shorts, select_id="s19")
        _settle(qapp, steps=10)

    strip = panel._series_strip
    assert strip.horizontalScrollBar().maximum() > 0
    assert strip.horizontalScrollBar().value() > 0
    last_chip = panel._group_button_map["s19"]
    vp = strip.viewport()
    for pt in (last_chip.rect().topLeft(), last_chip.rect().bottomRight()):
        assert vp.rect().contains(last_chip.mapTo(vp, pt))


def test_shift_click_overlay_preserves_strip_scroll_position(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shift+clicking a far-right chip to overlay must not snap scroll back to the active chip."""
    window, _dock = _open_parameters_dock(qapp, 1280, 720)
    panel = window._fit_parameters_panel
    ids = _load_thirteen_synthetic_series(panel, with_group_sections=True)
    _settle(qapp)

    strip = panel._series_strip
    bar = strip.horizontalScrollBar()
    assert bar.maximum() > 0
    bar.setValue(bar.maximum())
    _settle(qapp)
    scrolled = bar.value()
    assert scrolled > 0

    monkeypatch.setattr(
        "asymmetry.gui.panels.fit_parameters_panel.QApplication.keyboardModifiers",
        lambda: Qt.KeyboardModifier.ShiftModifier,
    )
    panel._group_button_map[ids[-1]].click()
    _settle(qapp)

    assert panel._active_group_id == ids[0]
    assert panel._group_button_map[ids[-1]].isChecked()
    assert bar.value() == scrolled


def test_series_chip_strip_scrolls_on_touchpad_pixel_delta(qapp: QApplication) -> None:
    """Touchpad wheel events carrying pixelDelta (with zero angleDelta) scroll horizontally."""
    window, _dock = _open_parameters_dock(qapp, 1280, 720)
    panel = window._fit_parameters_panel
    _load_thirteen_synthetic_series(panel, with_group_sections=True)
    _settle(qapp)

    strip = panel._series_strip
    bar = strip.horizontalScrollBar()
    assert bar.maximum() > 0
    assert bar.value() == 0

    pixel_x_wheel = QWheelEvent(
        QPointF(10.0, 10.0),
        QPointF(10.0, 10.0),
        QPoint(-40, 0),
        QPoint(0, 0),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,
    )
    strip.wheelEvent(pixel_x_wheel)
    after_x = bar.value()
    assert after_x > 0

    pixel_y_wheel = QWheelEvent(
        QPointF(10.0, 10.0),
        QPointF(10.0, 10.0),
        QPoint(0, -30),
        QPoint(0, 0),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,
    )
    strip.wheelEvent(pixel_y_wheel)
    assert bar.value() > after_x


def _load_four_long_named_multi_param_series(panel) -> list[str]:
    entries = []
    shorts = {}
    models = {}
    ranges = {}
    run_ranges = {}
    sections = []
    ids: list[str] = []
    for index in range(4):
        temp = 100 + index * 60
        first_run = 2001 + index * 3
        bid = f"long-scan-{index}"
        ids.append(bid)
        rows = [
            {
                "run_number": first_run + offset,
                "run_label": str(first_run + offset),
                "field": float(offset * 15),
                "temperature": float(temp),
                "values": {
                    "Lambda": 0.25 + 0.08 * index + 0.04 * offset,
                    "Beta": 0.9 + 0.12 * index + 0.05 * offset,
                    "A_bg": 4.8 + 0.2 * index + 0.1 * offset,
                },
                "errors": {"Lambda": 0.01, "Beta": 0.02, "A_bg": 0.04},
            }
            for offset in range(3)
        ]
        scan_name = f"Scan {temp} K"
        run_span = f"{first_run}–{first_run + 2}"
        entries.append((bid, f"Exponential + Constant · 0–10 µs · {scan_name}", rows))
        shorts[bid] = scan_name
        models[bid] = "Exponential + Constant"
        ranges[bid] = "0–10 µs"
        run_ranges[bid] = run_span
        sections.append((scan_name, tokens.GROUP_HEADER_BG, [bid], None))
    panel.load_representation_series(
        entries,
        short_names_by_id=shorts,
        model_names_by_id=models,
        fit_ranges_by_id=ranges,
        run_ranges_by_id=run_ranges,
        sections=sections,
        select_id=ids[0],
    )
    return ids


def _set_checked_y_params(panel, wanted: list[str]) -> None:
    wanted_set = set(wanted)
    for name, chip in panel._y_chips.items():
        if chip.isChecked() != (name in wanted_set):
            chip.setChecked(name in wanted_set)


@pytest.mark.parametrize(("win_w", "win_h"), [(1280, 720), (1280, 800)])
def test_multi_series_legend_keeps_plot_usable_and_compact_at_default_width(
    qapp: QApplication, win_w: int, win_h: int
) -> None:
    """Multi-series Subplots and Overlay legends stay outside axes without collapsing plots."""
    window, dock = _open_parameters_dock(qapp, win_w, win_h)
    panel = window._fit_parameters_panel
    ids = _load_four_long_named_multi_param_series(panel)
    _settle(qapp)

    viewport = dock.widget().viewport()

    # Hidden in single-series Subplots, single-series 1-param Overlay, and 2-param twin Overlay.
    assert panel._legend_strip.isHidden()
    panel._overlay_button.setChecked(True)
    _set_checked_y_params(panel, ["Lambda"])
    panel._draw_plot()
    _settle(qapp)
    assert panel._legend_strip.isHidden()

    _set_checked_y_params(panel, ["Lambda", "Beta"])
    panel._draw_plot()
    _settle(qapp)
    assert panel._legend_strip.isHidden()

    cases = [
        ("Subplots", ids[:2], ["Lambda"], 2, 0),
        ("Subplots", ids[:4], ["Lambda"], 4, 0),
        ("Overlay", ids[:2], ["Lambda"], 2, 0),
        ("Overlay", ids[:2], ["Lambda", "Beta"], 2, 2),
        ("Overlay", ids[:4], ["Lambda", "Beta"], 4, 2),
        ("Overlay", ids[:1], ["Lambda", "Beta", "A_bg"], 0, 3),
    ]
    for mode, sel_ids, y_names, expected_series, expected_params in cases:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if mode == "Subplots":
                panel._subplots_button.setChecked(True)
            else:
                panel._overlay_button.setChecked(True)
            _set_checked_y_params(panel, y_names)
            panel.select_series(sel_ids)
            panel._draw_plot()
            _settle(qapp)

            if mode == "Subplots":
                card = panel._card_stack.cards()[0]
                card.canvas.draw()
                ax = card.figure.axes[0]
            else:
                panel._canvas.draw()
                ax = panel._figure.axes[0]

        cl_warnings = [str(w.message) for w in caught if "constrained_layout" in str(w.message)]
        assert cl_warnings == [], f"{mode} {len(sel_ids)}s/{len(y_names)}p: {cl_warnings}"
        assert ax.get_legend() is None
        assert ax.get_position().width >= 0.65, (
            f"{mode} {len(sel_ids)}s/{len(y_names)}p axes width collapsed to "
            f"{ax.get_position().width:.3f}"
        )

        area = dock.widget()
        assert area.horizontalScrollBar().maximum() == 0
        assert area.horizontalScrollBar().value() == 0
        for action_name, widget in (
            ("Table", panel._table_button),
            ("Export (⋯)", panel._more_button),
            ("Add (+)", panel._add_button),
            ("Subplots", panel._subplots_button),
            ("Overlay", panel._overlay_button),
        ):
            _assert_fully_in_viewport(viewport, widget, action_name)
        strip = panel._legend_strip
        _assert_fully_in_viewport(viewport, strip, "TrendLegendStrip")
        if win_h >= 800:
            _assert_actions_and_plot_visible(dock)
        else:
            # At 1280x720 with 3 stacked y-chips + multi-row legend, the dock may scroll
            # vertically over the plot area, while plot widgets stay 100% unclipped horizontally.
            plot_widgets = (
                [w for card in panel._card_stack.cards() for w in (card, card.canvas)]
                if mode == "Subplots"
                else [panel._plot_pages, panel._canvas]
            )
            for w in plot_widgets:
                tl = w.mapTo(viewport, w.rect().topLeft())
                br = w.mapTo(viewport, w.rect().bottomRight())
                assert 0 <= tl.x() and br.x() < viewport.width()

        series_items = strip.series_items()
        param_items = strip.param_items()
        assert len(series_items) == expected_series
        assert len(param_items) == expected_params
        assert strip.has_group_divider() is (expected_series > 0 and expected_params > 0)

        if expected_series:
            labels = [item.text() for item in series_items]
            assert len(set(labels)) == expected_series
            assert sum(label.endswith("(active)") for label in labels) == 1
            assert "Exponential + Constant" not in labels[0]
            assert "Exponential + Constant · 0–10 µs · Scan 100 K" in series_items[0].toolTip()
            assert "Model: Exponential + Constant" in series_items[0].toolTip()
            assert "Fit range: 0–10 µs" in series_items[0].toolTip()
            assert "Runs: 2001–2003 (3)" in series_items[0].toolTip()

        if expected_params:
            param_labels = [item.text() for item in param_items]
            assert len(set(param_labels)) == expected_params
            assert all("$" not in text for text in param_labels)

        strip_vp = strip.viewport()
        for idx, item in enumerate([*series_items, *param_items]):
            _assert_fully_in_viewport(strip_vp, item, f"LegendItem({idx})")


@pytest.mark.parametrize(("win_w", "win_h"), [(1280, 720), (1440, 815)])
def test_y_chips_have_the_dock_width_to_themselves(
    qapp: QApplication, win_w: int, win_h: int
) -> None:
    """Chips share lines and end with +; the plot actions sit together on the next row."""
    window, dock = _open_parameters_dock(qapp, win_w, win_h)
    panel = window._fit_parameters_panel
    ids = _load_four_long_named_multi_param_series(panel)
    _settle(qapp)

    def top(widget: QWidget) -> int:
        return widget.mapTo(panel, QPoint(0, 0)).y()

    chips = list(panel._y_chips.values())
    assert top(chips[0]) == top(chips[1])

    last = chips[-1].geometry()
    add = panel._add_button.geometry()
    assert panel._add_button.parentWidget() is panel._y_chip_strip
    assert add.top() > last.top() or add.left() > last.right()

    actions = (
        panel._subplots_button,
        panel._overlay_button,
        panel._table_button,
        panel._more_button,
    )
    chips_bottom = top(panel._y_chip_strip) + panel._y_chip_strip.height()
    lefts = [widget.mapTo(panel, QPoint(0, 0)).x() for widget in actions]
    assert lefts == sorted(lefts)
    assert all(top(widget) >= chips_bottom for widget in actions)
    _assert_actions_and_plot_visible(dock)

    # Rebuilding the chips for another series keeps the one + button, still last.
    panel.select_series(ids[1:2])
    _settle(qapp)
    assert panel._y_chip_layout.itemAt(panel._y_chip_layout.count() - 1).widget() is (
        panel._add_button
    )
    assert panel._add_button.isVisibleTo(panel)
