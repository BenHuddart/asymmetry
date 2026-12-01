"""Window geometry and pane placement for the Grouping dialog."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QSettings, QSize, Qt  # noqa: E402
from PySide6.QtGui import QResizeEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QScrollArea, QTabWidget  # noqa: E402

from asymmetry.gui.screen_guard import screen_for  # noqa: E402
from asymmetry.gui.styles.fonts import set_ui_font_scale  # noqa: E402
from asymmetry.gui.windows.grouping.dialog import _GROUPING_WINDOW_GEOMETRY  # noqa: E402
from asymmetry.gui.windows.grouping_dialog import GroupingDialog  # noqa: E402
from tests.gui.test_grouping_dialog import (  # noqa: E402
    _assert_alpha_calibration_visible,
    _dataset_with_histograms,
    _profile_for,
)


def test_grouping_window_can_maximise_and_minimise(qapp: QApplication) -> None:
    dialog = GroupingDialog([_dataset_with_histograms()])
    for hint in (Qt.WindowType.WindowMaximizeButtonHint, Qt.WindowType.WindowMinimizeButtonHint):
        assert dialog.windowFlags() & hint


@pytest.mark.parametrize("dismiss", ["close", "reject"])
def test_grouping_window_reopens_at_last_size(qapp: QApplication, dismiss: str) -> None:
    dataset = _dataset_with_histograms()
    dialog = GroupingDialog([dataset])
    dialog.show()
    qapp.processEvents()
    screen = screen_for(dialog)
    assert screen is not None
    available = screen.availableGeometry().marginsRemoved(dialog.windowHandle().frameMargins())
    saved_size = QSize(dialog.width(), dialog.height() - 80).expandedTo(dialog.minimumSize())
    assert saved_size != dialog.size()
    dialog.resize(saved_size)
    qapp.processEvents()
    assert dialog.size() == saved_size
    if dismiss == "close":
        assert dialog.close()
    else:
        dialog.reject()
    assert not dialog.isVisible()

    reopened = GroupingDialog([dataset])
    reopened.show()
    QTest.qWait(40)
    assert reopened.size() == saved_size.boundedTo(available.size())
    reopened.close()


def test_maximising_retains_the_settled_normal_geometry(qapp: QApplication) -> None:
    dataset = _dataset_with_histograms()
    dialog = GroupingDialog([dataset])
    dialog.show()
    QTest.qWait(40)
    normal = dialog.geometry()

    # A window manager can send move/resize before its maximise-state event.
    dialog.setGeometry(0, 0, normal.width() + 300, normal.height() + 250)
    dialog.setWindowState(Qt.WindowState.WindowMaximized)
    assert dialog.close()
    assert QSettings().value(_GROUPING_WINDOW_GEOMETRY) == {"normal": normal, "maximised": True}

    reopened = GroupingDialog([dataset])
    reopened.show()
    assert reopened.isMaximized()
    reopened.showNormal()
    QTest.qWait(40)
    reopened.resize(reopened.width(), reopened.height() - 50)
    resized = reopened.geometry()
    assert reopened.close()
    assert QSettings().value(_GROUPING_WINDOW_GEOMETRY) == {"normal": resized, "maximised": False}


def test_closing_during_unmaximise_keeps_last_normal_geometry(
    qapp: QApplication, monkeypatch
) -> None:
    dialog = GroupingDialog([_dataset_with_histograms()])
    dialog.show()
    QTest.qWait(40)
    normal = dialog.geometry()
    dialog.showMaximized()
    assert dialog.isMaximized()

    # Deliver the configure after the maximise state, then unmaximise before the event loop.
    before_configure = dialog.geometry()
    maximised = before_configure.adjusted(-4, -4, 4, 4)
    monkeypatch.setattr(dialog, "geometry", lambda: maximised)
    qapp.sendEvent(dialog, QResizeEvent(maximised.size(), before_configure.size()))
    dialog.showNormal()
    dialog.reject()

    assert QSettings().value(_GROUPING_WINDOW_GEOMETRY) == {"normal": normal, "maximised": False}


@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_grouping_window_clamps_restored_geometry_to_work_area(
    qapp: QApplication, scale: float
) -> None:
    set_ui_font_scale(scale)
    font = qapp.font()
    font.setPointSizeF(font.pointSizeF() * scale)
    qapp.setFont(font)

    dataset = _dataset_with_histograms()
    name = ("Long calibration profile " * 10).strip()
    profile = _profile_for(dataset, name)
    dialog = GroupingDialog([dataset], profiles=[profile])
    assert name in dialog._editing_strip.text()
    dialog.show()
    qapp.processEvents()
    screen = screen_for(dialog)
    assert screen is not None
    available = screen.availableGeometry()
    dialog.resize(available.width() + 500, available.height() + 500)
    dialog.move(available.bottomRight() + QPoint(500, 500))
    qapp.processEvents()
    assert not available.contains(dialog.frameGeometry().topLeft())
    assert dialog.close()

    reopened = GroupingDialog([dataset], profiles=[profile])
    reopened.show()
    QTest.qWait(40)
    assert available.contains(reopened.frameGeometry()), (available, reopened.frameGeometry())
    scroll = reopened._narrow_content_scroll
    assert scroll is not None and scroll.horizontalScrollBar().maximum() > 0
    scroll.ensureWidgetVisible(reopened._editing_strip, 0, 0)
    assert scroll.horizontalScrollBar().value() > 0
    reopened.close()


def test_narrow_restored_grouping_reveals_alpha_calibration(qapp: QApplication) -> None:
    set_ui_font_scale(1.5)
    font = qapp.font()
    font.setPointSizeF(font.pointSizeF() * 1.5)
    qapp.setFont(font)
    dataset = _dataset_with_histograms()
    assert dataset.run is not None
    dataset.run.grouping["alpha"] = 1.2
    dialog = GroupingDialog([dataset])
    dialog.show()
    QTest.qWait(40)
    assert dialog.close()

    reopened = GroupingDialog([dataset])
    reopened.show()
    reopened._alpha_card.set_expanded(False)
    QTest.qWait(40)
    scroll = reopened._narrow_content_scroll
    assert scroll is not None
    chip = reopened._pipeline_chips["alpha"]
    scroll.ensureWidgetVisible(chip, 0, 0)
    assert reopened.childAt(chip.mapTo(reopened, chip.rect().center())) is chip
    QTest.mouseClick(chip, Qt.MouseButton.LeftButton)
    assert reopened._alpha_card.is_expanded()
    QTest.qWait(50)
    _assert_alpha_calibration_visible(reopened)
    reopened.close()


def test_grouping_capture_size_does_not_replace_remembered_geometry(qapp: QApplication) -> None:
    dataset = _dataset_with_histograms()
    dialog = GroupingDialog([dataset])
    dialog.show()
    QTest.qWait(40)
    original_height = dialog.height()
    assert dialog.close()

    capture = GroupingDialog([dataset])
    capture.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    capture.resize(capture.width(), original_height + 100)
    capture.show()
    QTest.qWait(40)
    assert capture.height() == original_height + 100
    assert capture.close()

    reopened = GroupingDialog([dataset])
    reopened.show()
    QTest.qWait(40)
    assert reopened.height() == original_height
    reopened.close()


@pytest.mark.parametrize("before_show", [True, False])
def test_explicit_placement_survives_restoring_the_native_frame(
    qapp: QApplication, before_show: bool
) -> None:
    dataset = _dataset_with_histograms()
    dialog = GroupingDialog([dataset])
    dialog.show()
    QTest.qWait(40)
    assert dialog.close()

    compact = GroupingDialog([dataset])
    screen = screen_for(compact)
    assert screen is not None
    available = screen.availableGeometry()
    compact.setGeometry(
        available.left() + 20, available.top() + 50, available.width() - 140, compact.height() - 90
    )
    compact.show()
    QTest.qWait(40)
    assert compact.close()

    reopened = GroupingDialog([dataset])
    if not before_show:
        reopened.show()
    requested = reopened.geometry().translated(50, 25)
    if not before_show:
        requested.adjust(0, 0, 40, 20)
    reopened.setGeometry(requested)
    if before_show:
        reopened.show()
    QTest.qWait(40)
    assert reopened.geometry() == requested
    reopened.close()


def test_the_window_never_opens_wider_than_the_available_screen(
    qapp: QApplication,
) -> None:
    """The work area bounds the default size, subject to the layout minimum."""
    dialog = GroupingDialog([_dataset_with_histograms()])
    screen = screen_for(dialog)
    assert screen is not None
    available = screen.availableGeometry()

    assert dialog.size().width() <= max(available.width(), dialog.minimumSizeHint().width())
    assert dialog.size().height() <= available.height()
    dialog.close()


def test_right_pane_is_tabless_two_columns_with_preview_pinned(qapp: QApplication) -> None:
    """Two scrolling columns sit between a shared pipeline strip and preview."""
    dialog = GroupingDialog([_dataset_with_histograms()])
    assert not dialog.findChildren(QTabWidget)

    assert isinstance(dialog._grouping_scroll, QScrollArea)
    assert isinstance(dialog._corrections_scroll, QScrollArea)
    assert dialog._grouping_scroll.widgetResizable()
    assert dialog._corrections_scroll.widgetResizable()

    # The deadtime/background/α sections live in the Corrections column; t0 lives
    # in the Grouping column. Each is in exactly one scroll.
    assert dialog._corrections_scroll.isAncestorOf(dialog._deadtime_section)
    assert dialog._corrections_scroll.isAncestorOf(dialog._alpha_section)
    assert dialog._corrections_scroll.isAncestorOf(dialog._alpha_area)
    assert dialog._grouping_scroll.isAncestorOf(dialog._t0_row_widget)
    assert not dialog._grouping_scroll.isAncestorOf(dialog._alpha_section)

    # The pipeline strip spans above both columns — inside neither scroll.
    strip = dialog._pipeline_chips["deadtime"]
    assert not dialog._grouping_scroll.isAncestorOf(strip)
    assert not dialog._corrections_scroll.isAncestorOf(strip)

    # The preview is pinned below both columns — inside neither scroll.
    assert not dialog._grouping_scroll.isAncestorOf(dialog._preview_pane)
    assert not dialog._corrections_scroll.isAncestorOf(dialog._preview_pane)
