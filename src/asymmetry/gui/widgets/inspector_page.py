"""The scrolling page an inspector dock shows."""

from __future__ import annotations

from PySide6.QtWidgets import QFrame, QScrollArea, QWidget


def inspector_scroll_area(content: QWidget) -> QScrollArea:
    """Wrap an inspector dock's content so it scrolls instead of growing.

    The deck is visible by default; without this, the tallest panel's minimum
    height becomes the main window's minimum height, which cannot fit a
    13-inch laptop screen. On large screens the content fills the dock exactly
    as before; on small ones it scrolls.
    """
    area = QScrollArea()
    area.setObjectName("inspectorScroll")  # bench.qss keeps the panel-white bg
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidget(content)
    return area
