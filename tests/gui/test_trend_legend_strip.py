"""Focused unit and panel-sync tests for :class:`TrendLegendStrip`."""

from __future__ import annotations

import pytest
from matplotlib.colors import to_hex
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPixmap
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from asymmetry.core.fitting.axis_transforms import AxisTransform
from asymmetry.gui.panels.fit_parameters_panel import FitParametersPanel
from asymmetry.gui.styles import metrics, tokens
from asymmetry.gui.styles.typography import legend_font
from asymmetry.gui.widgets.series_chip_strip import SeriesChipSpec, distinct_compact_labels
from asymmetry.gui.widgets.trend_legend_strip import (
    LEGEND_SERIES_MAX_CHARS,
    OVERLAY_MARKERS,
    TrendLegendParamEntry,
    TrendLegendSeriesEntry,
    TrendLegendStrip,
    _MarkerSwatch,
    format_legend_series_labels,
    resolve_legend_color,
)

pytestmark = [pytest.mark.gui, pytest.mark.styled]


def _settle(app: QApplication, steps: int = 5) -> None:
    for _ in range(steps):
        app.processEvents()


def test_resolve_legend_color_handles_mpl_cycle_hex_and_neutral(qapp: QApplication) -> None:
    """Matplotlib cycle names (C0..C9) resolve via to_hex into valid QColors."""
    for slot in ("C0", "C1", "C2", "C9"):
        color = resolve_legend_color(slot)
        assert color.isValid()
        assert color.name().lower() == to_hex(slot).lower()

    phase = resolve_legend_color(tokens.PHASE_COLORS[0])
    assert phase.isValid()
    assert phase.name().lower() == tokens.PHASE_COLORS[0].lower()

    neutral = resolve_legend_color(None)
    assert neutral.isValid()
    assert neutral.name().lower() == QColor(tokens.TEXT).name().lower()


def test_all_eight_marker_swatches_paint_and_reject_unknown_marker(qapp: QApplication) -> None:
    """Every marker in OVERLAY_MARKERS renders non-empty pixels; unknown markers raise."""
    color = resolve_legend_color("C0")
    for marker in OVERLAY_MARKERS:
        swatch = _MarkerSwatch(color, marker)
        pixmap = QPixmap(swatch.size())
        pixmap.fill(QColor(tokens.WHITE))
        swatch.render(pixmap)
        image = pixmap.toImage()
        painted = sum(
            1
            for y in range(image.height())
            for x in range(image.width())
            if image.pixelColor(x, y) != QColor(tokens.WHITE)
        )
        assert painted > 0, f"Marker {marker!r} painted no pixels"
        assert swatch.marker == marker
        assert swatch.color == color

    with pytest.raises(ValueError, match="Unsupported legend marker"):
        _MarkerSwatch(color, "invalid")


def test_format_legend_series_labels_disambiguates_and_preserves_active_tag(
    qapp: QApplication,
) -> None:
    """Base names disambiguate cleanly and elide before appending ' (active)'."""
    font = legend_font()
    fm = QFontMetrics(font)
    max_px = metrics.char_width(LEGEND_SERIES_MAX_CHARS, font)

    # 1. Identical short names with differing full names disambiguate via full names.
    same_short = [
        TrendLegendSeriesEntry(
            "s1", "2001–2003", "Exponential · 0–10 µs · 2001–2003", "C0", is_active=True
        ),
        TrendLegendSeriesEntry(
            "s2", "2001–2003", "Gaussian · 0–10 µs · 2001–2003", "C1", is_active=False
        ),
    ]
    labels = format_legend_series_labels(same_short, fm, max_px)
    assert labels["s1"] != labels["s2"]
    assert labels["s1"].endswith(" (active)")
    assert "Exp" in labels["s1"] and "Gauss" in labels["s2"]

    # 2. Identical short AND full names get distinct ordinals.
    identical = [
        TrendLegendSeriesEntry("a", "Cooldown", "Cooldown", "C0", is_active=True),
        TrendLegendSeriesEntry("b", "Cooldown", "Cooldown", "C1", is_active=False),
    ]
    labels = format_legend_series_labels(identical, fm, max_px)
    assert labels["a"] == "Cooldown (1) (active)"
    assert labels["b"] == "Cooldown (2)"

    # 3. Very long custom active name elides base before ' (active)', never cutting off '(active)'.
    long_custom = [
        TrendLegendSeriesEntry(
            "long",
            "Synthetic ultra-high-temperature calibration sweep 420 K",
            "Synthetic ultra-high-temperature calibration sweep 420 K",
            "C0",
            is_active=True,
        ),
        TrendLegendSeriesEntry("short", "Scan 100 K", "Scan 100 K", "C1", is_active=False),
    ]
    labels = format_legend_series_labels(long_custom, fm, max_px)
    assert labels["long"].endswith(" (active)")
    assert "…" in labels["long"]
    base_part = labels["long"].removesuffix(" (active)")
    assert fm.horizontalAdvance(base_part) <= max_px + 2

    # 4. Pathological collision against a literal "(active)" sibling stays distinct
    #    and preserves an assigned chip ordinal on the active entry.
    pathological = [
        TrendLegendSeriesEntry("a", "Cooldown (2)", "Cooldown", "C0", is_active=True),
        TrendLegendSeriesEntry(
            "b", "Cooldown (2) (active)", "Cooldown (2) (active)", "C1", is_active=False
        ),
    ]
    labels = format_legend_series_labels(pathological, fm, max_px)
    assert labels["a"] != labels["b"]
    assert labels["a"].endswith(" (active)")
    assert "(2)" in labels["a"]


def test_subset_overlay_preserves_assigned_chip_ordinals_and_cross_section_identity(
    qapp: QApplication,
) -> None:
    """Selecting chips (2) and (3) of three 'Cooldown' series keeps '(2)' and '(3)' in legend."""
    panel = FitParametersPanel()

    def _rows(offset: int) -> list[dict]:
        return [
            {
                "run_number": 3001 + offset * 10 + i,
                "run_label": str(3001 + offset * 10 + i),
                "field": float(i * 10),
                "temperature": 100.0 + offset * 20.0,
                "values": {"Lambda": 0.2 + 0.1 * i + 0.05 * offset},
                "errors": {"Lambda": 0.01},
            }
            for i in range(3)
        ]

    panel.load_representation_series(
        [("c1", "Cooldown", _rows(0)), ("c2", "Cooldown", _rows(1)), ("c3", "Cooldown", _rows(2))],
        short_names_by_id={"c1": "Cooldown", "c2": "Cooldown", "c3": "Cooldown"},
        select_id="c1",
    )
    assert dict(panel._series_strip.chip_captions()) == {
        "c1": "Cooldown (1)",
        "c2": "Cooldown (2)",
        "c3": "Cooldown (3)",
    }

    # Select only chips (2) and (3) with (2) active: legend must NOT relabel them (1) and (2).
    panel.select_series(["c2", "c3"])
    panel._draw_plot()
    legend_texts = [item.text() for item in panel._legend_strip.series_items()]
    assert legend_texts == ["Cooldown (2) (active)", "Cooldown (3)"]

    # Cross-section collision: two headed sections each assign Cooldown (1) / Cooldown (2).
    # Selecting a1, a2, b2 preserves a1's assigned caption verbatim while disambiguating a2 vs b2.
    panel.load_representation_series(
        [
            ("a1", "Exp · Cooldown", _rows(0)),
            ("a2", "Exp · Cooldown", _rows(1)),
            ("b1", "Gauss · Cooldown", _rows(2)),
            ("b2", "Gauss · Cooldown", _rows(3)),
        ],
        short_names_by_id={
            "a1": "Cooldown",
            "a2": "Cooldown",
            "b1": "Cooldown",
            "b2": "Cooldown",
        },
        sections=[
            ("Group A", tokens.GROUP_HEADER_BG, ["a1", "a2"], None),
            ("Group B", tokens.GROUP_HEADER_BG, ["b1", "b2"], None),
        ],
        select_id="a1",
    )
    panel.select_series(["a1", "a2", "b2"])
    panel._draw_plot()
    by_key = {item.entry_key(): item.text() for item in panel._legend_strip.series_items()}
    assert by_key["a1"] == "Cooldown (1) (active)"
    assert by_key["a2"] != by_key["b2"]
    assert "Exp" in by_key["a2"] and "Gauss" in by_key["b2"]


def test_long_derived_parameter_captions_remain_distinct(qapp: QApplication) -> None:
    """Long derived parameter names sharing a prefix stay distinguishable in the legend."""
    strip = TrendLegendStrip()
    long_params = [
        TrendLegendParamEntry(
            "corrected_relaxation_rate_background_lowfield",
            "corrected_relaxation_rate_background_lowfield",
            color="C0",
        ),
        TrendLegendParamEntry(
            "corrected_relaxation_rate_background_highfield",
            "corrected_relaxation_rate_background_highfield",
            color="C1",
        ),
        TrendLegendParamEntry(
            "corrected_relaxation_lowfield_rate_background",
            "corrected_relaxation_lowfield_rate_background",
            color="C2",
        ),
        TrendLegendParamEntry(
            "corrected_relaxation_highfield_rate_background",
            "corrected_relaxation_highfield_rate_background",
            color="C3",
        ),
    ]
    strip.set_entries((), long_params)
    texts = [item.text() for item in strip.param_items()]
    assert len(set(texts)) == len(long_params)
    assert texts[0] != texts[1]
    assert texts[2] != texts[3]


def test_legend_items_render_plain_text_and_shared_typography(qapp: QApplication) -> None:
    """HTML-like series names render verbatim as PlainText using shared legend_font typography."""
    strip = TrendLegendStrip()
    strip.set_entries(
        [
            TrendLegendSeriesEntry("s1", "<b>LF</b>", "<b>LF</b>", "C0", is_active=True),
            TrendLegendSeriesEntry("s2", "<i>ZF</i>", "<i>ZF</i>", "C1", is_active=False),
        ],
        (),
    )
    active_item, inactive_item = strip.series_items()
    assert active_item.text() == "<b>LF</b> (active)"
    assert inactive_item.text() == "<i>ZF</i>"
    for item, expected_font in (
        (active_item, legend_font(QFont.Weight.DemiBold)),
        (inactive_item, legend_font()),
    ):
        assert item._label.textFormat() == Qt.TextFormat.PlainText
        assert item._label.font().pointSizeF() == pytest.approx(expected_font.pointSizeF())
        assert item._label.font().weight() == expected_font.weight()
        assert "font-size" not in item._label.styleSheet()
        assert "font-weight" not in item._label.styleSheet()


def test_set_plot_legend_visibility_and_factored_encoding_matrix(qapp: QApplication) -> None:
    """Verify exact show/hide and colour/shape encoding across all plot modes."""
    strip = TrendLegendStrip()
    s1 = TrendLegendSeriesEntry("s1", "Scan 100 K", "Exp · Scan 100 K", "C0", is_active=True)
    s2 = TrendLegendSeriesEntry("s2", "Scan 200 K", "Exp · Scan 200 K", "C1", is_active=False)
    p1 = TrendLegendParamEntry("Lambda", "λ", color="C4", tooltip="λ (µs⁻¹)")
    p2 = TrendLegendParamEntry("Beta", "β", color="C5", tooltip="β")
    p3 = TrendLegendParamEntry("A_bg", "A_bg", color="C6", tooltip="A_bg (%)")

    # Hidden states (including Subplots when every card is collapsed to a sparkline).
    for mode, series, params, has_expanded in (
        ("Subplots", [], [p1], True),
        ("Subplots", [s1], [], True),
        ("Subplots", [s1], [p1], True),
        ("Subplots", [s1, s2], [p1], False),
        ("Overlay", [s1], [p1], True),
        ("Overlay", [s1], [p1, p2], True),
    ):
        strip.set_plot_legend(mode, series, params, has_expanded_cards=has_expanded)
        assert strip.isHidden()
        assert strip.series_items() == []
        assert strip.param_items() == []

    # Subplots with 2 series: colour swatches only, no divider.
    strip.set_plot_legend("Subplots", [s1, s2], [p1])
    assert not strip.isHidden()
    assert not strip.has_group_divider()
    assert [it.text() for it in strip.series_items()] == ["Scan 100 K (active)", "Scan 200 K"]
    assert strip.param_items() == []

    # Overlay with 2 series + 1 param: series swatches only, no divider.
    strip.set_plot_legend("Overlay", [s1, s2], [p1])
    assert not strip.isHidden()
    assert not strip.has_group_divider()
    assert len(strip.series_items()) == 2
    assert strip.param_items() == []

    # Overlay with 2 series + 2 params: factored key (colour = series, neutral shape = param).
    strip.set_plot_legend("Overlay", [s1, s2], [p1, p2])
    assert not strip.isHidden()
    assert strip.has_group_divider()
    assert [it.swatch_color().name().lower() for it in strip.series_items()] == [
        to_hex("C0").lower(),
        to_hex("C1").lower(),
    ]
    assert [it.marker() for it in strip.param_items()] == [OVERLAY_MARKERS[0], OVERLAY_MARKERS[1]]
    assert all(
        it.swatch_color().name().lower() == QColor(tokens.TEXT).name().lower()
        for it in strip.param_items()
    )
    assert [it.text() for it in strip.param_items()] == ["λ", "β"]
    assert strip.param_items()[0].toolTip() == "λ (µs⁻¹)"

    # Overlay with 1 series + 3 params: uses caller-supplied colours, no divider.
    strip.set_plot_legend("Overlay", [s1], [p1, p2, p3])
    assert not strip.isHidden()
    assert not strip.has_group_divider()
    assert strip.series_items() == []
    assert [it.text() for it in strip.param_items()] == ["λ", "β", "A_bg"]
    assert [it.swatch_color().name().lower() for it in strip.param_items()] == [
        to_hex("C4").lower(),
        to_hex("C5").lower(),
        to_hex("C6").lower(),
    ]


def test_many_overlaid_series_cap_strip_height_and_zero_min_width(qapp: QApplication) -> None:
    """10 overlaid series stay bounded in height with vertical scrolling and min width 0."""
    host = QWidget()
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    strip = TrendLegendStrip(host)
    layout.addWidget(strip)
    layout.addStretch(1)
    host.resize(280, 320)
    host.show()
    _settle(qapp)

    entries = [
        TrendLegendSeriesEntry(
            f"s{i}", f"Scan {100 + 20 * i} K", f"Exp · Scan {100 + 20 * i} K", f"C{i % 10}", i == 0
        )
        for i in range(10)
    ]
    strip.set_entries(entries, ())
    _settle(qapp)

    assert strip.minimumSizeHint().width() == 0
    assert strip.verticalScrollBar().maximum() > 0
    max_allowed = strip._max_strip_height() + strip._border_height()
    assert strip.sizeHint().height() <= max_allowed
    assert strip.height() <= max_allowed


def test_three_row_factored_legend_fits_without_vertical_scrollbar(qapp: QApplication) -> None:
    """A 3-row factored legend (2 series rows + divider + 1 param row) shows no scrollbar."""
    host = QWidget()
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    strip = TrendLegendStrip(host)
    layout.addWidget(strip)
    layout.addStretch(1)

    series = [
        TrendLegendSeriesEntry(
            f"s{i}", f"Scan {100 * (i + 1)} K", f"Scan {100 * (i + 1)} K", f"C{i}", i == 0
        )
        for i in range(4)
    ]
    params = [
        TrendLegendParamEntry("Lambda", "λ", color=None, marker="o"),
        TrendLegendParamEntry("beta", "β", color=None, marker="s"),
    ]
    strip.set_entries(series, params)
    # Pick a width where 2 series items fit per row (4 series -> 2 rows) and params stay on 1 row.
    max_series_w = max(item.sizeHint().width() for item in strip.series_items())
    host.resize(2 * max_series_w + 32, 320)
    host.show()
    _settle(qapp, steps=10)

    assert strip.has_group_divider()
    assert len({item.y() for item in strip.series_items()}) == 2
    assert len({item.y() for item in strip.param_items()}) == 1
    assert strip.verticalScrollBar().maximum() == 0
    assert not strip.verticalScrollBar().isVisible()


def test_widening_legend_strip_rechecks_full_width_and_hides_scrollbar(
    qapp: QApplication,
) -> None:
    """Shrinking narrow (showing scrollbar) then widening back to 320 px hides the bar again."""
    entries = [
        TrendLegendSeriesEntry(f"s{i}", f"Run {i + 1}", f"Run {i + 1}", f"C{i % 10}", i == 0)
        for i in range(8)
    ]

    def _make_hosted(width: int) -> tuple[QWidget, TrendLegendStrip]:
        host = QWidget()
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        strip = TrendLegendStrip(host)
        layout.addWidget(strip)
        layout.addStretch(1)
        host.resize(width, 320)
        host.show()
        strip.set_entries(entries, ())
        _settle(qapp, steps=10)
        return host, strip

    direct_host, direct_strip = _make_hosted(320)
    assert direct_strip.verticalScrollBar().maximum() == 0
    assert not direct_strip.verticalScrollBar().isVisible()
    direct_height = direct_strip.height()

    resized_host, resized_strip = _make_hosted(320)
    # Shrink narrow enough to exceed _MAX_VISIBLE_ROWS and display the scrollbar.
    resized_host.resize(130, 320)
    _settle(qapp, steps=10)
    assert resized_strip.verticalScrollBar().maximum() > 0
    assert resized_strip.verticalScrollBar().isVisible()

    # Widen back to 320 px: wrapping must re-measure full width and hide the scrollbar.
    resized_host.resize(320, 320)
    _settle(qapp, steps=10)
    assert resized_strip.verticalScrollBar().maximum() == 0
    assert not resized_strip.verticalScrollBar().isVisible()
    assert resized_strip.height() == direct_height


def test_series_entry_from_stale_chip_spec_omits_warning_glyph_in_label(
    qapp: QApplication,
) -> None:
    """Stale series keep legend text clean while surfacing the stale reason in tooltip."""
    spec = SeriesChipSpec(
        series_id="s1",
        full_name="Exponential · 0–10 µs · Scan 100 K",
        chip_label="Scan 100 K",
        model_name="Exponential",
        fit_range="0–10 µs",
        run_range="2001–2003",
        run_count=3,
        stale_reason="Membership changed since last fit.",
    )
    entry = TrendLegendSeriesEntry.from_series(
        series_id="s1",
        fallback_name=spec.full_name,
        color="C0",
        is_active=True,
        chip_spec=spec,
    )
    assert "⚠" not in entry.label
    assert "Membership changed since last fit." in entry.tooltip
    assert "Shift+click" not in entry.tooltip


def test_panel_legend_strip_stays_synced_across_transforms_log_and_clear(
    qapp: QApplication,
) -> None:
    """Legend strip tracks y-transforms, plot colours, card log toggle, and panel clear."""
    panel = FitParametersPanel()
    rows_a = [
        {
            "run_number": 1001 + i,
            "run_label": str(1001 + i),
            "field": float(i * 10),
            "temperature": 100.0,
            "values": {
                "Lambda": 0.2 + 0.1 * i,
                "beta": 1.0 + 0.1 * i,
                "A_bg": 4.0 + 0.1 * i,
            },
            "errors": {"Lambda": 0.01, "beta": 0.02, "A_bg": 0.03},
        }
        for i in range(3)
    ]
    rows_b = [
        {
            "run_number": 1011 + i,
            "run_label": str(1011 + i),
            "field": float(i * 10),
            "temperature": 200.0,
            "values": {
                "Lambda": 0.4 + 0.1 * i,
                "beta": 1.3 + 0.1 * i,
                "A_bg": 4.5 + 0.1 * i,
            },
            "errors": {"Lambda": 0.01, "beta": 0.02, "A_bg": 0.03},
        }
        for i in range(3)
    ]
    panel.load_representation_series(
        [("a", "Exp · Scan 100 K", rows_a), ("b", "Exp · Scan 200 K", rows_b)],
        short_names_by_id={"a": "Scan 100 K", "b": "Scan 200 K"},
        stale_reasons={"a": "Stale fit"},
        select_id="a",
    )
    panel._overlay_button.setChecked(True)
    for name, chip in panel._y_chips.items():
        chip.setChecked(name in {"Lambda", "beta"})
    panel.select_series(["a", "b"])
    panel._set_y_transform("Lambda", AxisTransform.preset("reciprocal"))
    panel._draw_plot()

    strip = panel._legend_strip
    assert not strip.isHidden()
    assert strip.has_group_divider()
    series_texts = [it.text() for it in strip.series_items()]
    assert series_texts == ["Scan 100 K (active)", "Scan 200 K"]
    assert all("⚠" not in text for text in series_texts)
    assert "Stale fit" in strip.series_items()[0].toolTip()
    param_texts = [it.text() for it in strip.param_items()]
    assert set(param_texts) == {"1/λ (µs)", "β"}
    assert all("$" not in text for text in param_texts)

    # Single-series 3-parameter Overlay: legend swatch colours match plotted scatter facecolors.
    panel.select_series(["a"])
    for name in ("Lambda", "beta", "A_bg"):
        panel._y_chips[name].setChecked(True)
    panel._draw_plot()
    ax = panel._figure.axes[0]
    scatter_hexes = [
        to_hex(scatter.get_facecolor()[0]).lower()
        for scatter in panel._trend_point_rows
        if scatter.axes is ax
    ]
    legend_hexes = [it.swatch_color().name().lower() for it in strip.param_items()]
    assert legend_hexes == scatter_hexes

    # Toggling Subplots + card log keeps strip synced and zero in-axes matplotlib legend.
    panel.select_series(["a", "b"])
    panel._subplots_button.setChecked(True)
    panel._draw_plot()
    panel._on_card_log_toggled("Lambda", True)
    assert not strip.isHidden()
    assert strip.param_items() == []
    for card in panel._card_stack.cards():
        assert card.figure.axes[0].get_legend() is None

    # Clearing panel hides the legend strip.
    panel.clear()
    assert strip.isHidden()
    assert strip.series_items() == []
    assert strip.param_items() == []


def test_identical_trailing_separator_names_preserve_name_in_legend(qapp: QApplication) -> None:
    """Identical 'Sample_run_' labels keep their name instead of collapsing to '… (1)'."""
    strip = TrendLegendStrip()
    entries = [
        TrendLegendSeriesEntry("s1", "Sample_run_", "Sample_run_", "C0", is_active=True),
        TrendLegendSeriesEntry("s2", "Sample_run_", "Sample_run_", "C1", is_active=False),
    ]
    strip.set_entries(entries, ())
    texts = [item.text() for item in strip.series_items()]
    assert len(set(texts)) == 2
    assert not texts[0].startswith("…")
    assert not texts[1].startswith("…")
    assert texts[0].startswith("Sample_") and texts[0].endswith("(1) (active)")
    assert texts[1].startswith("Sample_") and texts[1].endswith("(2)")

    short_entries = [
        TrendLegendSeriesEntry("s1", "Run_", "Run_", "C0", is_active=True),
        TrendLegendSeriesEntry("s2", "Run_", "Run_", "C1", is_active=False),
    ]
    strip.set_entries(short_entries, ())
    assert [item.text() for item in strip.series_items()] == ["Run_ (1) (active)", "Run_ (2)"]

    fm = QFontMetrics(legend_font())
    wide_px = fm.horizontalAdvance("Run_ (2)") + 10
    assert format_legend_series_labels(short_entries, fm, wide_px) == {
        "s1": "Run_ (1) (active)",
        "s2": "Run_ (2)",
    }

    # Distinct-compact ordinal fallback preserves ElideRight for long identical labels.
    tight_px = metrics.char_width(12, legend_font())
    elided = distinct_compact_labels(
        [("a", "Calibration_sample_alpha"), ("b", "Calibration_sample_alpha")],
        fm,
        tight_px,
    )
    assert elided["a"].endswith("… (1)")
    assert elided["b"].endswith("… (2)")


def test_legend_strip_reuses_widgets_when_entries_are_unchanged(qapp: QApplication) -> None:
    """Identical set_entries calls and log-x redraws reuse the exact _LegendItem instances."""
    strip = TrendLegendStrip()
    series = [
        TrendLegendSeriesEntry("s1", "Scan 100 K", "Exp · Scan 100 K", "C0", is_active=True),
        TrendLegendSeriesEntry("s2", "Scan 200 K", "Exp · Scan 200 K", "C1", is_active=False),
    ]
    params = [
        TrendLegendParamEntry("Lambda", "λ", color=None, marker="o"),
        TrendLegendParamEntry("beta", "β", color=None, marker="s"),
    ]
    strip.set_entries(series, params)
    initial_series = strip.series_items()
    initial_params = strip.param_items()

    strip.set_entries(list(series), list(params))
    assert [a is b for a, b in zip(initial_series, strip.series_items(), strict=True)] == [
        True,
        True,
    ]
    assert [a is b for a, b in zip(initial_params, strip.param_items(), strict=True)] == [
        True,
        True,
    ]

    # clear() drops the cache so re-applying the same entries rebuilds visible items.
    strip.clear()
    assert strip.isHidden()
    strip.set_entries(series, params)
    assert not strip.isHidden()
    assert all(a is not b for a, b in zip(initial_series, strip.series_items(), strict=True))

    # Panel redraw on log-x toggle keeps the exact same legend item instances.
    panel = FitParametersPanel()
    rows = [
        {
            "run_number": 5001 + i,
            "run_label": str(5001 + i),
            "field": float(10 + i * 10),
            "temperature": 100.0,
            "values": {"Lambda": 0.2 + 0.1 * i},
            "errors": {"Lambda": 0.01},
        }
        for i in range(3)
    ]
    panel.load_representation_series(
        [("a", "Scan 100 K", rows), ("b", "Scan 200 K", rows)],
        short_names_by_id={"a": "Scan 100 K", "b": "Scan 200 K"},
        select_id="a",
    )
    panel.select_series(["a", "b"])
    panel._draw_plot()
    before_items = panel._legend_strip.series_items()
    assert len(before_items) == 2

    panel._log_x_check.setChecked(True)
    panel._draw_plot()
    after_items = panel._legend_strip.series_items()
    assert [a is b for a, b in zip(before_items, after_items, strict=True)] == [True, True]


def test_subplots_legend_hides_when_all_cards_collapse_and_restores_on_expand(
    qapp: QApplication,
) -> None:
    """In Subplots mode, collapsing every card to a sparkline hides the series legend."""
    panel = FitParametersPanel()
    rows = [
        {
            "run_number": 6001 + i,
            "run_label": str(6001 + i),
            "field": float(i * 10),
            "temperature": 100.0,
            "values": {"Lambda": 0.2 + 0.1 * i, "beta": 1.0 + 0.1 * i},
            "errors": {"Lambda": 0.01, "beta": 0.02},
        }
        for i in range(3)
    ]
    panel.load_representation_series(
        [("a", "Scan 100 K", rows), ("b", "Scan 200 K", rows)],
        short_names_by_id={"a": "Scan 100 K", "b": "Scan 200 K"},
        select_id="a",
    )
    for name in ("Lambda", "beta"):
        panel._y_chips[name].setChecked(True)
    panel.select_series(["a", "b"])
    panel._subplots_button.setChecked(True)
    panel._draw_plot()

    strip = panel._legend_strip
    cards = panel._card_stack.cards()
    assert len(cards) == 2
    assert not strip.isHidden()

    # Collapsing one of two cards keeps the legend visible.
    cards[0].set_expanded(False)
    panel._draw_card(cards[0].name)
    assert not strip.isHidden()

    # Collapsing the last expanded card hides the legend immediately in _draw_card and _draw_plot.
    cards[1].set_expanded(False)
    panel._draw_card(cards[1].name)
    assert strip.isHidden()
    panel._draw_plot()
    assert strip.isHidden()

    # Re-expanding one card restores the series legend immediately.
    cards[0].set_expanded(True)
    panel._draw_card(cards[0].name)
    assert not strip.isHidden()
    assert [item.text() for item in strip.series_items()] == [
        "Scan 100 K (active)",
        "Scan 200 K",
    ]


def test_narrow_legend_strip_elides_captions_in_place_to_fit_viewport(
    qapp: QApplication,
) -> None:
    """Resizing to 130 px elides long active captions in place without clipping '(active)'."""
    host = QWidget()
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    strip = TrendLegendStrip(host)
    layout.addWidget(strip)
    layout.addStretch(1)
    host.resize(320, 320)
    host.show()

    long_active = "Synthetic ultra-high-temperature calibration sweep 420 K"
    long_sibling = "Synthetic ultra-high-temperature calibration sweep 300 K"
    long_param = "corrected_relaxation_rate_background_lowfield"
    strip.set_entries(
        [
            TrendLegendSeriesEntry("s1", long_active, long_active, "C0", is_active=True),
            TrendLegendSeriesEntry("s2", long_sibling, long_sibling, "C1", is_active=False),
        ],
        [
            TrendLegendParamEntry("p1", long_param, color=None, marker="o"),
        ],
    )
    _settle(qapp, steps=10)
    initial_series = strip.series_items()
    initial_params = strip.param_items()
    wide_active_text = initial_series[0].text()

    host.resize(130, 320)
    _settle(qapp, steps=10)
    assert [a is b for a, b in zip(initial_series, strip.series_items(), strict=True)] == [
        True,
        True,
    ]
    assert [a is b for a, b in zip(initial_params, strip.param_items(), strict=True)] == [True]
    vp_w = strip.viewport().width()
    for item in [*strip.series_items(), *strip.param_items()]:
        assert item.width() <= vp_w, f"{item.text()!r} width {item.width()} > viewport {vp_w}"
    assert strip.series_items()[0].text().endswith(" (active)")
    assert len(strip.series_items()[0].text()) < len(wide_active_text)

    # Widening back restores the full default caption in place on the same widgets.
    host.resize(320, 320)
    _settle(qapp, steps=10)
    assert strip.series_items()[0] is initial_series[0]
    assert strip.series_items()[0].text() == wide_active_text

    # Narrow 130 px with enough long entries to show the vertical scrollbar still fits viewport.
    many_long = [
        TrendLegendSeriesEntry(
            f"m{i}",
            f"Synthetic ultra-high-temperature calibration sweep {100 + i * 20} K",
            f"Synthetic ultra-high-temperature calibration sweep {100 + i * 20} K",
            f"C{i % 10}",
            is_active=(i == 0),
        )
        for i in range(8)
    ]
    strip.set_entries(many_long, ())
    host.resize(130, 320)
    _settle(qapp, steps=10)
    assert strip.verticalScrollBar().isVisible()
    narrow_vp_w = strip.viewport().width()
    for item in strip.series_items():
        assert item.width() <= narrow_vp_w, (
            f"{item.text()!r} width {item.width()} > viewport {narrow_vp_w}"
        )
    assert strip.series_items()[0].text().endswith(" (active)")
