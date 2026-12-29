"""Check how current-page size hints reach the enclosing layout."""

import pytest
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QVBoxLayout, QWidget

from asymmetry.gui.panels.fit.panel import _CurrentPageTabWidget

pytestmark = [pytest.mark.gui, pytest.mark.styled]


def test_current_page_minimum_width_changes_reach_the_enclosing_layout(qapp) -> None:
    window = QWidget()
    enclosing_layout = QVBoxLayout(window)
    tabs = _CurrentPageTabWidget()
    enclosing_layout.addWidget(tabs)
    page = QWidget()
    content = QWidget()
    content.setMinimumWidth(300)
    QVBoxLayout(page).addWidget(content)
    tabs.addTab(page, "Single")
    window.resize(640, 400)
    window.show()
    qapp.processEvents()
    width_before = enclosing_layout.minimumSize().width()

    # Grow the minimum while the page still fits in its allocated width.
    width_increase = 160
    content.setMinimumWidth(content.minimumWidth() + width_increase)
    qapp.sendPostedEvents(page, QEvent.Type.LayoutRequest)

    assert enclosing_layout.minimumSize().width() == width_before + width_increase
