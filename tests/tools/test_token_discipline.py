"""BENCH stylesheet, font and plot palette invariants."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_GUI_ROOT = Path(__file__).parent.parent.parent / "src" / "asymmetry" / "gui"
_BENCH_QSS = _GUI_ROOT / "styles" / "bench.qss"

_HEX = re.compile(r"#[0-9a-fA-F]{6}\b")
_PLACEHOLDER = re.compile(r"@([A-Za-z_][A-Za-z0-9_]*)@")


# ── bench.qss templating (P2-6) ───────────────────────────────────────────────


def test_bench_template_has_no_raw_hex() -> None:
    """The bench.qss template must carry no raw hex — only @TOKEN@ placeholders."""
    text = _BENCH_QSS.read_text(encoding="utf-8")
    assert not _HEX.findall(text), "bench.qss must reference tokens, not raw hex"


def test_rendered_stylesheet_has_no_unresolved_placeholders() -> None:
    from asymmetry.gui.styles.stylesheet import render_bench_stylesheet

    rendered = render_bench_stylesheet()
    assert rendered, "rendered stylesheet should be non-empty"
    assert not _PLACEHOLDER.findall(rendered), "every @TOKEN@ must be substituted"


def test_rendered_stylesheet_substitutes_token_values() -> None:
    from asymmetry.gui.styles import tokens
    from asymmetry.gui.styles.stylesheet import render_bench_stylesheet

    rendered = render_bench_stylesheet()
    assert tokens.ACCENT in rendered  # @ACCENT@ → progress chunk / tab underline
    assert tokens.BORDER in rendered
    assert tokens.SURFACE_ALT in rendered


def test_substitute_tokens_raises_on_unknown_token() -> None:
    from asymmetry.gui.styles.stylesheet import substitute_tokens

    with pytest.raises(KeyError):
        substitute_tokens("QWidget { color: @NOT_A_TOKEN@; }")


def test_render_degrades_gracefully_when_template_missing(monkeypatch) -> None:
    """A load/substitution failure must degrade to '' (Fusion), never crash startup."""
    from asymmetry.gui.styles import stylesheet

    # Unknown-token template would raise inside substitute_tokens; the production
    # entry point swallows it so app startup is never taken down by chrome.
    monkeypatch.setattr(stylesheet, "load_template", lambda: "QWidget { color: @NOPE@; }")
    assert stylesheet.render_bench_stylesheet() == ""


@pytest.mark.gui
def test_white_token_is_used_by_palette(qapp) -> None:
    """The WHITE token must be wired (not dead) — bright-text/light bevel roles."""
    from PySide6.QtGui import QColor, QPalette

    from asymmetry.gui.styles import tokens
    from asymmetry.gui.styles.palette import build_bench_palette

    palette = build_bench_palette()
    assert palette.color(QPalette.ColorRole.BrightText) == QColor(tokens.WHITE)
    assert palette.color(QPalette.ColorRole.Light) == QColor(tokens.WHITE)


# ── Type scale single source (P3-6) ──────────────────────────────────────────


def test_chrome_qss_font_size_derives_from_typography() -> None:
    from asymmetry.gui.styles import tokens
    from asymmetry.gui.styles.stylesheet import render_bench_stylesheet

    qss = render_bench_stylesheet()
    for selector in (
        "QLabel#benchSectionHeader",
        "QDockWidget::title",
        "QLabel#dockHeaderTitle",
        "QHeaderView::section",
        "QGroupBox::title",
    ):
        match = re.search(rf"{re.escape(selector)} \{{\s*font-size: ([0-9.]+)pt", qss)
        assert match and float(match[1]) == tokens.SIZE_HEADER


@pytest.mark.gui
def test_apply_param_table_style_uses_header_font(qapp) -> None:
    from PySide6.QtWidgets import QTableWidget

    from asymmetry.gui.styles.typography import SIZE_HEADER, header_font
    from asymmetry.gui.styles.widgets import apply_param_table_style

    # Clear the sheet to inspect the explicit widget font before Qt merges its rules.
    saved = qapp.styleSheet()
    qapp.setStyleSheet("")
    try:
        table = QTableWidget(1, 1)
        apply_param_table_style(table)
        applied = table.horizontalHeader().font()
        expected = header_font()
        assert applied.pointSizeF() == pytest.approx(expected.pointSizeF())
        assert applied.weight() == expected.weight()  # DemiBold, from header_font()
        assert header_font().pointSizeF() == pytest.approx(SIZE_HEADER)
    finally:
        qapp.setStyleSheet(saved)


@pytest.mark.gui
def test_dock_min_widths_derive_from_font_metrics(qapp) -> None:
    """Inspector/browser dock minimum widths derive from font metrics, not px literals."""

    from asymmetry.gui.mainwindow import (
        _BROWSER_DOCK_MIN_CHARS,
        _INSPECTOR_DOCK_MIN_CHARS,
        MainWindow,
    )
    from asymmetry.gui.styles import metrics

    window = MainWindow()
    try:
        assert window._dock_data_browser.minimumWidth() == metrics.char_width(
            _BROWSER_DOCK_MIN_CHARS
        )
        for dock in (
            window._dock_fit,
            window._dock_fourier,
            window._dock_fit_parameters,
        ):
            assert dock.minimumWidth() == metrics.char_width(_INSPECTOR_DOCK_MIN_CHARS)
    finally:
        window.close()


# ── Plot-trace palette centralisation (P2-6) ─────────────────────────────────


def test_run_colours_stay_distinct_and_never_read_as_a_period() -> None:
    from asymmetry.gui.styles import tokens
    from asymmetry.gui.styles.plots import run_colors

    assert run_colors(8) == list(tokens.TRACE_RUNS)
    ramp = run_colors(30)
    assert (ramp[0], ramp[-1]) == (tokens.TRACE_RUN_RAMP[0], tokens.TRACE_RUN_RAMP[-1])
    for colors in (run_colors(8), run_colors(9), ramp):
        assert len(set(colors)) == len(colors)
        assert not {tokens.PERIOD_RED, tokens.PERIOD_GREEN} & set(colors)


@pytest.mark.gui
def test_data_browser_logged_and_accent_colours_are_token_derived(qapp) -> None:
    from PySide6.QtGui import QColor

    from asymmetry.gui.panels import data_browser
    from asymmetry.gui.styles import tokens
    from asymmetry.gui.widgets.run_table_delegate import RowHighlightDelegate

    assert data_browser._LOG_TEMPERATURE_FOREGROUND == QColor(tokens.LOGGED_VALUE_FG)
    assert RowHighlightDelegate._ACCENT == QColor(tokens.ACCENT)
    assert RowHighlightDelegate._MEMBER_SEL_BG == QColor(tokens.BROWSER_SELECTED_BG)
    assert RowHighlightDelegate._MEMBER_FOC_BG == QColor(tokens.BROWSER_CURRENT_BG)
