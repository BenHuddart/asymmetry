"""BENCH point-size constants and font builders.

The builders and the application stylesheet share the chrome point sizes.
"""

from __future__ import annotations

from PySide6.QtGui import QFont

from asymmetry.gui.styles.fonts import mono_font
from asymmetry.gui.styles.tokens import SIZE_BODY as SIZE_BODY
from asymmetry.gui.styles.tokens import SIZE_FOOTER as SIZE_FOOTER
from asymmetry.gui.styles.tokens import SIZE_HEADER as SIZE_HEADER
from asymmetry.gui.styles.tokens import SIZE_NUMERIC as SIZE_NUMERIC
from asymmetry.gui.styles.tokens import SIZE_STATUS as SIZE_STATUS

# ── Letter-spacing (absolute, pixels) ────────────────────────────────────────

LETTER_SPACING_HEADER = 0.3  # column headers, data-browser table
LETTER_SPACING_LABEL = 0.4  # uppercase section headers (QGroupBox titles)

# ── QFont builders ────────────────────────────────────────────────────────────


def header_font() -> QFont:
    """DemiBold sans with 0.3px letter-spacing — column and table headers."""
    f = QFont()
    f.setPointSizeF(SIZE_HEADER)
    f.setWeight(QFont.Weight.DemiBold)
    f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, LETTER_SPACING_HEADER)
    return f


def section_label_font() -> QFont:
    """Bold sans with 0.4px letter-spacing — inspector section titles.

    Caller is responsible for uppercasing the label text; Qt QSS text-transform
    is not guaranteed across all platforms.
    """
    f = QFont()
    f.setPointSizeF(SIZE_HEADER)
    f.setWeight(QFont.Weight.Bold)
    f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, LETTER_SPACING_LABEL)
    return f


def status_font() -> QFont:
    """Monospace — status bar coordinates label and log entries."""
    return mono_font(SIZE_STATUS)


def legend_font(weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Compact proportional sans at status size — plot legend strip captions."""
    f = QFont()
    f.setPointSizeF(SIZE_STATUS)
    f.setWeight(weight)
    return f


def footer_font() -> QFont:
    """Monospace — footer hints and badge counts."""
    return mono_font(SIZE_FOOTER)
