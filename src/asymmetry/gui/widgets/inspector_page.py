"""The scrolling page an inspector dock shows, with or without a pinned footer."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QScrollArea, QVBoxLayout, QWidget

from asymmetry.gui.widgets.action_footer import ActionFooter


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


class InspectorPage:
    """Lay out *owner* as scrolling content above a footer that stays in view."""

    def __init__(self, owner: QWidget) -> None:
        content = QWidget()
        #: Where the owner adds everything that scrolls.
        self.content = QVBoxLayout(content)
        self.scroll = inspector_scroll_area(content)
        # QScrollArea makes its content paint the window colour over the panel's.
        content.setAutoFillBackground(False)
        self._layout = QVBoxLayout(owner)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self._layout.addWidget(self.scroll, 1)

    def lead_with(self, widget: QWidget) -> None:
        """Move *widget* from wherever it is to the top of the scrolling content."""
        self.content.insertWidget(0, widget)
        # A reparented widget joins the end of the Tab order. A spin box's line
        # edit moves with the box, and a combo box's list is a window of its own.
        previous = self.scroll
        for control in widget.findChildren(QWidget):
            takes_tab = control.focusPolicy() & Qt.FocusPolicy.TabFocus
            own_stop = control.focusProxy() is None and control.window() is widget.window()
            if takes_tab and own_stop:
                QWidget.setTabOrder(previous, control)
                previous = control

    def pin(self, footer: ActionFooter) -> None:
        """Put *footer* under the scrolling content, in line with its margins."""
        margins = self.content.contentsMargins()
        margins.setTop(0)
        footer.layout().setContentsMargins(margins)
        self._layout.addWidget(footer)
