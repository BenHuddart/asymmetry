"""IBM Plex Mono font registration and convenience builders."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

from asymmetry.gui.styles.tokens import SIZE_NUMERIC

_FONTS_DIR = Path(__file__).parent.parent.parent / "resources" / "fonts"
_FAMILY = "IBM Plex Mono"

# Monospace faces that DO cover the scientific glyph ranges IBM Plex Mono's own
# cmap lacks — Greek (U+0370–03FF), MICRO SIGN (U+00B5), and the Unicode
# super/subscript block (U+207B–209F). They are listed as explicit QFont
# fallback families so that a glyph missing from IBM Plex Mono (χ, λ, σ, Δ, µ,
# ⁻¹, …) resolves to a known monospace face on *every* platform. On real
# Windows/macOS Qt already performs automatic system-font substitution, but a
# bare-Linux/CI host (and the offscreen QPA) does not — there DejaVu Sans Mono
# is the near-universal fallback (it ships with fontconfig defaults and with
# matplotlib), with Noto Sans Mono as a secondary.
_GLYPH_FALLBACKS = ["DejaVu Sans Mono", "Noto Sans Mono"]
# Monospace family chain for matplotlib legends and tick labels. Matplotlib logs a
# warning on every lookup of an absent family, so list only faces that ship with
# Asymmetry or matplotlib; DejaVu Sans Mono supplies the glyphs Plex lacks.
MONO_FONT_FAMILIES: tuple[str, ...] = (_FAMILY, "DejaVu Sans Mono")
# Platform monospace fallbacks (used when IBM Plex Mono itself is unavailable),
# followed by the scientific-glyph fallbacks above.
_FALLBACKS = ["Menlo", "Consolas", "Liberation Mono", *_GLYPH_FALLBACKS]


def register_bundled_fonts() -> None:
    """Register IBM Plex Mono TTFs from the bundled resources directory.

    Must be called after QApplication is created. Safe to call more than once;
    Qt deduplicates by font ID.

    Also wires the scientific-glyph fallback (see :func:`register_glyph_fallbacks`).
    """
    if not isinstance(QApplication.instance(), QApplication):
        return
    for ttf in sorted(_FONTS_DIR.glob("IBMPlexMono-*.ttf")):
        QFontDatabase.addApplicationFont(str(ttf))
    register_glyph_fallbacks()


def register_glyph_fallbacks() -> None:
    """Register a Greek-/µ-/superscript-covering substitute for IBM Plex Mono.

    Per-glyph fallback for value fonts is delivered by the multi-family
    ``QFont`` that :func:`mono_font` builds (Qt6 cascades through the families
    list for a missing glyph). This function additionally populates Qt's
    *family-substitution* table so that a bare ``QFont("IBM Plex Mono")`` —
    created by name rather than via :func:`mono_font` — still resolves to a
    covering monospace face if IBM Plex Mono is unavailable. Only the
    guaranteed-coverage faces (``_GLYPH_FALLBACKS``) are registered here, so the
    substitute is always one that supplies the scientific glyphs regardless of
    which platform monospace happens to be installed.

    Must be called after QApplication is created. Idempotent: calling more than
    once does not duplicate entries.
    """
    if not isinstance(QApplication.instance(), QApplication):
        return
    existing = {name.lower() for name in QFont.substitutes(_FAMILY)}
    to_add = [name for name in _GLYPH_FALLBACKS if name.lower() not in existing]
    if to_add:
        QFont.insertSubstitutions(_FAMILY, to_add)


def mono_font(
    point_size: float = SIZE_NUMERIC, weight: QFont.Weight = QFont.Weight.Normal
) -> QFont:
    """Return the IBM Plex Mono value font with system fallbacks."""
    font = QFont([_FAMILY, *_FALLBACKS])
    font.setPointSizeF(point_size)
    font.setWeight(weight)
    return font


_MPL_FONTS_REGISTERED = False


def register_matplotlib_fonts() -> None:
    """Register the bundled IBM Plex Mono TTFs with matplotlib's font manager.

    Truly idempotent (module-level once-guard — ``addfont`` itself appends
    duplicate entries) and Qt-free, so plot-styling helpers can call it on
    every use: tick/legend text resolves the face even when a figure is
    created without the full application startup (tests, scripts).
    """
    global _MPL_FONTS_REGISTERED
    if _MPL_FONTS_REGISTERED:
        return
    if sys.platform == "darwin":
        from asymmetry.gui.utils.macos_fonts import core_text_font_report as font_report
    else:
        from contextlib import nullcontext as font_report
    try:
        with font_report():
            from matplotlib import font_manager
    except ImportError:
        return
    for ttf in sorted(_FONTS_DIR.glob("IBMPlexMono-*.ttf")):
        font_manager.fontManager.addfont(str(ttf))
    _MPL_FONTS_REGISTERED = True


def configure_plot_fonts() -> None:
    """Configure matplotlib rcParams to match the BENCH UI font stack.

    - Registers the bundled IBM Plex Mono TTFs with matplotlib's font manager
      so they are available for annotations and tick overrides.
    - Sets sans-serif as the default family (closest to the platform UI font).
    - Uses 'dejavusans' mathtext so $...$ italic symbols use a consistent
      sans-serif face that matches the surrounding label text.
    - Sets default point sizes for plot text.

    Call once during application startup, after QApplication is created.
    Safe to call multiple times.
    """
    try:
        import matplotlib as mpl
    except ImportError:
        return

    register_matplotlib_fonts()

    from asymmetry.gui.styles import tokens

    mpl.rcParams.update(
        {
            # Font family — sans-serif to match the Qt UI stack; keep generic
            # font.monospace on Matplotlib's glyph-complete default while
            # styles/plots.py passes MONO_FONT_FAMILIES per artist for fallback.
            "font.family": "sans-serif",
            # Italic symbols inside $...$ use a sans-serif math set so they
            # blend with surrounding roman label text.
            "mathtext.fontset": "dejavusans",
            # Sizes/colours matching the design-handoff plot grammar (the
            # per-axes treatment in styles/plots.py sets the same values
            # explicitly; these cover text created outside style_axes).
            "font.size": 11,
            "axes.labelsize": 10,
            "axes.labelcolor": tokens.PLOT_TICK_LABEL,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.color": tokens.PLOT_TICK_MARK,
            "ytick.color": tokens.PLOT_TICK_MARK,
            "xtick.labelcolor": tokens.PLOT_TICK_LABEL,
            "ytick.labelcolor": tokens.PLOT_TICK_LABEL,
            "legend.fontsize": 9,
            "axes.titlesize": 10,
            "axes.titlecolor": tokens.TEXT,
        }
    )
