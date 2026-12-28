"""Captioned controls that enter Qt's toolbar overflow together."""

from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from asymmetry.gui.styles import tokens
from asymmetry.gui.styles.typography import header_font


def toolbar_cluster(title: str, *controls: QWidget) -> QWidget:
    """Keep the heading and its controls in one toolbar action."""
    container = QWidget()
    column = QVBoxLayout(container)
    column.setContentsMargins(3, 0, 3, 2)
    column.setSpacing(2)
    heading = QLabel(title.upper())
    heading.setFont(header_font())
    heading.setStyleSheet(f"color: {tokens.TEXT_MUTED};")
    column.addWidget(heading)
    row = QHBoxLayout()
    row.setSpacing(3)
    for control in controls:
        row.addWidget(control)
    column.addLayout(row)
    return container
