"""Tests for the pinned Run column in DataBrowserPanel (issue #963)."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractItemView, QLineEdit, QPushButton, QVBoxLayout, QWidget

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.representation.group import DataGroup
from asymmetry.core.representation.project_model import ProjectModel
from asymmetry.gui.panels.data_browser import DataBrowserPanel

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp"), pytest.mark.styled]


def _dataset(
    run_number: int,
    *,
    title: str | None = None,
    comment: str = "",
    temperature: float | None = None,
    field: float | None = None,
) -> MuonDataset:
    t = np.linspace(0.0, 5.0, 20)
    return MuonDataset(
        time=t,
        asymmetry=0.2 * np.exp(-0.2 * t),
        error=np.full_like(t, 0.01),
        metadata={
            "run_number": run_number,
            "title": title if title is not None else f"Synthetic sample scan {run_number}",
            "comment": comment,
            "temperature": float(
                temperature if temperature is not None else 10.0 + (run_number - 1000) * 5.0
            ),
            "field": float(field if field is not None else 50.0 + (run_number - 1000) * 10.0),
        },
    )


def _assert_visible_rows_aligned(panel: DataBrowserPanel) -> None:
    """Every visible row must share exact top/bottom geometry in main and pinned views."""
    table = panel._table
    pinned = table.pinned_view()
    assert pinned.isVisible()
    for row in range(table.rowCount()):
        assert pinned.isRowHidden(row) == table.isRowHidden(row)
        if table.isRowHidden(row):
            continue
        assert pinned.rowHeight(row) == table.rowHeight(row)
        pinned_rect = pinned.visualRect(pinned.model().index(row, 0))
        main_rect = table.visualRect(table.model().index(row, 1))
        assert pinned_rect.top() == main_rect.top()
        assert pinned_rect.bottom() == main_rect.bottom()


def _edit_cell_via_mouse(qapp, panel: DataBrowserPanel, row: int, col: int, text: str) -> None:
    """Click, double-click, type text, and commit with Return on a scrolled cell."""
    table = panel._table
    viewport = table.viewport()
    rect = table.visualRect(table.model().index(row, col))
    pinned_w = table.pinned_width()
    visible_left = max(rect.left(), pinned_w)
    visible_right = min(rect.right(), viewport.width() - 1)
    assert visible_right > visible_left, f"cell ({row}, {col}) not visible beside pinned column"
    pos = QPoint((visible_left + visible_right) // 2, rect.center().y())

    QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=pos)
    qapp.processEvents()
    QTest.qWait(qapp.doubleClickInterval() + 50)
    QTest.mouseDClick(viewport, Qt.MouseButton.LeftButton, pos=pos)
    qapp.processEvents()
    assert table.state() == QAbstractItemView.State.EditingState
    editor = viewport.findChild(QLineEdit)
    assert editor is not None
    assert editor.geometry().left() >= pinned_w
    editor.selectAll()
    QTest.keyClicks(editor, text)
    QTest.keyClick(editor, Qt.Key.Key_Return)
    qapp.processEvents()


@pytest.mark.parametrize(
    ("window_width", "window_height"),
    [(1280, 720), (1280, 800), (1000, 800)],
    ids=["1280x720", "1280x800", "1000x800"],
)
def test_pinned_run_stays_visible_and_editable_at_laptop_widths(
    qapp, window_width: int, window_height: int
):
    from asymmetry.gui.mainwindow import MainWindow

    window = MainWindow()
    try:
        window.resize(window_width, window_height)
        browser = window._data_browser
        for rn in range(1001, 1009):
            browser.add_dataset(_dataset(rn))
        steer_col = browser.add_custom_column("Steering current")
        angle_col = browser.add_angle_column()
        assert steer_col is not None and angle_col is not None

        window.show()
        qapp.processEvents()
        QTest.qWait(50)
        qapp.processEvents()

        table = browser._table
        pinned = table.pinned_view()
        bar = table.horizontalScrollBar()

        browser._scroll_to_last_column()
        qapp.processEvents()

        assert bar.maximum() > 0
        assert bar.value() == bar.maximum()
        assert pinned.isVisible()
        assert table.is_pinned_divider_active()
        assert pinned.width() == table.columnWidth(0)
        assert pinned.geometry().left() == table.viewport().geometry().left()
        assert pinned.geometry().bottom() <= table.viewport().geometry().bottom()
        _assert_visible_rows_aligned(browser)

        steer_idx = len(browser._COLUMNS)
        angle_idx = len(browser._COLUMNS) + 1
        angle_rect = table.visualRect(table.model().index(0, angle_idx))
        assert angle_rect.right() > pinned.width()

        # Edit two rows in Angle (°) while scrolled all the way right.
        _edit_cell_via_mouse(qapp, browser, 1, angle_idx, "30")
        _edit_cell_via_mouse(qapp, browser, 4, angle_idx, "75")
        run_row1 = int(table.item(1, 0).text().strip())
        run_row4 = int(table.item(4, 0).text().strip())
        assert browser.custom_column_value(browser.get_dataset(run_row1), angle_col.id) == "30"
        assert browser.custom_column_value(browser.get_dataset(run_row4), angle_col.id) == "75"

        # Scroll Steering current cleanly beside pinned Run and edit two rows.
        table.scrollTo(table.model().index(2, steer_idx))
        qapp.processEvents()
        assert table.visualRect(table.model().index(2, steer_idx)).left() >= pinned.width()
        _edit_cell_via_mouse(qapp, browser, 2, steer_idx, "0.25")
        _edit_cell_via_mouse(qapp, browser, 5, steer_idx, "0.85")
        run_row2 = int(table.item(2, 0).text().strip())
        run_row5 = int(table.item(5, 0).text().strip())
        assert browser.custom_column_value(browser.get_dataset(run_row2), steer_col.id) == "0.25"
        assert browser.custom_column_value(browser.get_dataset(run_row5), steer_col.id) == "0.85"
    finally:
        window.close()


def test_pinned_run_alignment_and_editing_across_sort_orders(qapp):
    panel = DataBrowserPanel()
    specs = [
        (1003, "Gamma scan", 30.0, 200.0, "0.9"),
        (1001, "Alpha scan", 10.0, 400.0, "0.2"),
        (1004, "Delta scan", 20.0, 100.0, "0.5"),
        (1002, "Beta scan", 40.0, 300.0, "0.1"),
    ]
    for rn, title, temp, field, _ in specs:
        panel.add_dataset(_dataset(rn, title=title, temperature=temp, field=field))
    steer_col = panel.add_custom_column("Steering current")
    angle_col = panel.add_angle_column()
    assert steer_col is not None and angle_col is not None
    for rn, _, _, _, steer_val in specs:
        panel._set_custom_column_value(panel.get_dataset(rn), steer_col.id, steer_val)
    panel._rebuild_table()

    panel.resize(320, 260)
    panel.show()
    qapp.processEvents()

    table = panel._table
    pinned_header = table.pinned_header()
    steer_idx = len(panel._COLUMNS)
    angle_idx = len(panel._COLUMNS) + 1

    # Click the pinned Run header directly: sorts ascending, then toggles descending.
    QTest.mouseClick(
        pinned_header.viewport(), Qt.MouseButton.LeftButton, pos=pinned_header.rect().center()
    )
    qapp.processEvents()
    assert [int(table.item(r, 0).text().strip()) for r in range(4)] == [1001, 1002, 1003, 1004]
    assert pinned_header.isSortIndicatorShown()
    assert pinned_header.sortIndicatorSection() == 0
    assert pinned_header.sortIndicatorOrder() == Qt.SortOrder.AscendingOrder

    QTest.mouseClick(
        pinned_header.viewport(), Qt.MouseButton.LeftButton, pos=pinned_header.rect().center()
    )
    qapp.processEvents()
    assert [int(table.item(r, 0).text().strip()) for r in range(4)] == [1004, 1003, 1002, 1001]
    assert pinned_header.sortIndicatorOrder() == Qt.SortOrder.DescendingOrder

    # Sort by Title, T (K), B (G), and Steering current; pinned header drops its indicator.
    for sort_col, expected_runs in (
        (1, [1001, 1002, 1004, 1003]),  # Alpha, Beta, Delta, Gamma
        (2, [1001, 1004, 1003, 1002]),  # 10, 20, 30, 40 K
        (3, [1004, 1003, 1002, 1001]),  # 100, 200, 300, 400 G
        (steer_idx, [1002, 1001, 1004, 1003]),  # 0.1, 0.2, 0.5, 0.9
    ):
        panel._on_header_clicked(sort_col)
        qapp.processEvents()
        assert [int(table.item(r, 0).text().strip()) for r in range(4)] == expected_runs
        assert not pinned_header.isSortIndicatorShown()
        assert table.horizontalHeader().isSortIndicatorShown()
        assert table.horizontalHeader().sortIndicatorSection() == sort_col
        _assert_visible_rows_aligned(panel)

    # Scroll to Angle (°) and edit row 0 (which is run 1002 under Steering sort).
    panel._scroll_to_last_column()
    qapp.processEvents()
    _edit_cell_via_mouse(qapp, panel, 0, angle_idx, "60")
    assert panel.custom_column_value(panel.get_dataset(1002), angle_col.id) == "60"
    assert panel.custom_column_value(panel.get_dataset(1001), angle_col.id) == ""
    panel.close()


def test_pinned_run_stays_aligned_with_filtered_rows_and_two_line_comments(qapp):
    panel = DataBrowserPanel()
    for i, rn in enumerate(range(1001, 1007)):
        panel.add_dataset(
            _dataset(
                rn,
                comment="Two-line comment check" if i % 2 == 1 else "",
                field=100.0 if i % 2 == 0 else 250.0,
            )
        )
    steer_col = panel.add_custom_column("Steering current")
    panel.add_angle_column()
    assert steer_col is not None

    panel.resize(320, 300)
    panel.show()
    qapp.processEvents()
    _assert_visible_rows_aligned(panel)

    # Filter to only B (G) == "250.0" (runs 1002, 1004, 1006 — all two-line rows).
    panel._column_filters[3] = {"250.0"}
    panel._apply_row_visibility()
    qapp.processEvents()
    _assert_visible_rows_aligned(panel)

    table = panel._table
    visible_rows = [r for r in range(table.rowCount()) if not table.isRowHidden(r)]
    assert [int(table.item(r, 0).text().strip()) for r in visible_rows] == [1002, 1004, 1006]

    steer_idx = len(panel._COLUMNS)
    table.scrollTo(table.model().index(visible_rows[1], steer_idx))
    qapp.processEvents()
    _edit_cell_via_mouse(qapp, panel, visible_rows[1], steer_idx, "0.65")
    assert panel.custom_column_value(panel.get_dataset(1004), steer_col.id) == "0.65"
    assert panel.custom_column_value(panel.get_dataset(1002), steer_col.id) == ""
    panel.close()


def test_pinned_run_group_and_phase_headers_align_and_chevron_toggles_while_scrolled(qapp):
    panel = DataBrowserPanel()
    model = ProjectModel()
    panel.set_project_model(model)
    for rn in range(1001, 1007):
        panel.add_dataset(_dataset(rn, temperature=5.0 + (rn - 1000) * 5.0))

    parent_id = panel.create_data_group([1001, 1002, 1003, 1004, 1005, 1006], name="Temp Scan")
    assert parent_id is not None
    phase1 = DataGroup(
        group_id="phase-1",
        name="Phase I",
        member_run_numbers=[1001, 1002, 1003],
        parent_group_id=parent_id,
        phase_ordinal=1,
        phase_range=(10.0, 20.0),
    )
    phase2 = DataGroup(
        group_id="phase-2",
        name="Phase II",
        member_run_numbers=[1004, 1005, 1006],
        parent_group_id=parent_id,
        phase_ordinal=2,
        phase_range=(25.0, 35.0),
    )
    model.add_data_group(phase1)
    model.add_data_group(phase2)
    panel.sync_groups_from_project_model()

    steer_col = panel.add_custom_column("Steering current")
    panel.add_angle_column()
    assert steer_col is not None

    table = panel._table
    col0_w = table.columnWidth(0)
    min_scroll = table._min_scrollable_width()
    total_w = sum(table.columnWidth(c) for c in range(table.columnCount()))
    chrome = 24
    # Wide enough to keep pinning active beside Run, yet narrower than all columns.
    panel_w = max(
        col0_w + min_scroll + chrome + 32,
        min(total_w - 20, col0_w + min_scroll + chrome + 96),
    )
    panel.resize(panel_w, 340)
    panel.show()
    qapp.processEvents()
    panel._scroll_to_last_column()
    qapp.processEvents()

    pinned = table.pinned_view()
    bar = table.horizontalScrollBar()
    scrolled_pos = bar.value()
    assert scrolled_pos > 0
    _assert_visible_rows_aligned(panel)

    def _row_for_key(key: str) -> int:
        for r in range(table.rowCount()):
            if table.item(r, 0).data(panel._GROUP_ROLE) == key:
                return r
        raise AssertionError(f"missing row for {key!r}")

    # Click phase-1 chevron directly on the pinned viewport while horizontally scrolled.
    phase1_row = _row_for_key("group:phase-1")
    phase1_rect = pinned.visualRect(pinned.model().index(phase1_row, 0))
    chevron_x = panel._header_layout(phase1_row).chevron.right() - 6
    QTest.mouseClick(
        table.pinned_viewport(),
        Qt.MouseButton.LeftButton,
        pos=QPoint(chevron_x, phase1_rect.center().y()),
    )
    qapp.processEvents()
    assert panel._is_collapsed("phase-1")
    assert bar.value() == scrolled_pos
    _assert_visible_rows_aligned(panel)

    # Click again to re-expand phase-1.
    phase1_row = _row_for_key("group:phase-1")
    phase1_rect = pinned.visualRect(pinned.model().index(phase1_row, 0))
    QTest.mouseClick(
        table.pinned_viewport(),
        Qt.MouseButton.LeftButton,
        pos=QPoint(chevron_x, phase1_rect.center().y()),
    )
    qapp.processEvents()
    assert not panel._is_collapsed("phase-1")

    # Click parent group chevron on pinned viewport to collapse the whole group.
    parent_row = _row_for_key(f"group:{parent_id}")
    parent_rect = pinned.visualRect(pinned.model().index(parent_row, 0))
    QTest.mouseClick(
        table.pinned_viewport(),
        Qt.MouseButton.LeftButton,
        pos=QPoint(8, parent_rect.center().y()),
    )
    qapp.processEvents()
    assert panel._is_collapsed(parent_id)
    assert table.rowCount() == 1
    _assert_visible_rows_aligned(panel)

    # Double-click outside the chevron on pinned viewport to re-expand.
    parent_rect = pinned.visualRect(pinned.model().index(0, 0))
    outside_x = min(pinned.width() - 4, panel._header_layout(0).chevron.right() + 12)
    QTest.mouseDClick(
        table.pinned_viewport(),
        Qt.MouseButton.LeftButton,
        pos=QPoint(outside_x, parent_rect.center().y()),
    )
    qapp.processEvents()
    assert not panel._is_collapsed(parent_id)
    assert table.rowCount() > 1
    _assert_visible_rows_aligned(panel)
    panel.close()


def test_pinned_run_keyboard_navigation_never_obscures_active_cell(qapp):
    panel = DataBrowserPanel()
    for rn in range(1001, 1006):
        panel.add_dataset(_dataset(rn))
    steer_col = panel.add_custom_column("Steering current")
    panel.add_angle_column()
    assert steer_col is not None

    panel.resize(320, 240)
    panel.show()
    qapp.processEvents()

    table = panel._table
    pinned = table.pinned_view()
    last_col = table.columnCount() - 1

    # Walk left with Left arrow from rightmost column to column 0.
    panel._scroll_to_last_column()
    qapp.processEvents()
    table.setFocus()
    table.setCurrentCell(0, last_col)
    qapp.processEvents()
    for expected_col in range(last_col, -1, -1):
        idx = table.currentIndex()
        assert idx.column() == expected_col
        if expected_col > 0:
            assert table.visualRect(idx).left() >= pinned.width()
        QTest.keyClick(table, Qt.Key.Key_Left)
        qapp.processEvents()

    # Walk left with Shift+Tab from rightmost column to column 0.
    panel._scroll_to_last_column()
    qapp.processEvents()
    table.setCurrentCell(1, last_col)
    qapp.processEvents()
    for expected_col in range(last_col, -1, -1):
        idx = table.currentIndex()
        assert idx.column() == expected_col
        if expected_col > 0:
            assert table.visualRect(idx).left() >= pinned.width()
        QTest.keyClick(table, Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
        qapp.processEvents()

    # Tab from column 0 while scrolled right reveals column 1 beside pinned Run.
    panel._scroll_to_last_column()
    qapp.processEvents()
    table.setCurrentCell(2, 0)
    qapp.processEvents()
    QTest.keyClick(table, Qt.Key.Key_Tab)
    qapp.processEvents()
    assert table.currentIndex().column() == 1
    assert table.visualRect(table.currentIndex()).left() >= pinned.width()

    # Opening an editor on a custom column partially behind pinned Run reveals it first.
    steer_idx = len(panel._COLUMNS)
    col_left = sum(table.columnWidth(c) for c in range(steer_idx))
    table.horizontalScrollBar().setValue(col_left - pinned.width() + 25)
    qapp.processEvents()
    assert table.visualRect(table.model().index(1, steer_idx)).left() < pinned.width()
    _edit_cell_via_mouse(qapp, panel, 1, steer_idx, "0.45")
    assert table.visualRect(table.model().index(1, steer_idx)).left() >= pinned.width()
    assert panel.custom_column_value(panel.get_dataset(1002), steer_col.id) == "0.45"
    panel.close()


def test_pinned_run_vertical_scroll_sync_resize_and_header_menu(qapp):
    panel = DataBrowserPanel()
    for rn in range(1001, 1026):
        panel.add_dataset(_dataset(rn, comment="note" if rn % 3 == 0 else ""))
    panel.add_custom_column("Steering current")
    panel.add_angle_column()
    panel.resize(320, 220)
    panel.show()
    qapp.processEvents()

    table = panel._table
    pinned = table.pinned_view()
    main_vbar = table.verticalScrollBar()
    pinned_vbar = pinned.verticalScrollBar()
    assert main_vbar.maximum() > 0

    # Main -> pinned vertical scroll sync.
    main_vbar.setValue(main_vbar.maximum() // 2)
    qapp.processEvents()
    assert pinned_vbar.value() == main_vbar.value()

    # Pinned -> main vertical scroll sync.
    pinned_vbar.setValue(pinned_vbar.maximum())
    qapp.processEvents()
    assert main_vbar.value() == pinned_vbar.value()

    # Divider toggles on horizontal scroll.
    table.horizontalScrollBar().setValue(0)
    qapp.processEvents()
    assert not table.is_pinned_divider_active()
    panel._scroll_to_last_column()
    qapp.processEvents()
    assert table.is_pinned_divider_active()

    # Dragging the right edge of the pinned Run header resizes column 0 without sorting.
    ph = table.pinned_header()
    old_width = table.columnWidth(0)
    edge = QPoint(ph.width() - 1, ph.height() // 2)
    QTest.mousePress(ph.viewport(), Qt.MouseButton.LeftButton, pos=edge)
    QTest.mouseMove(ph.viewport(), QPoint(ph.width() + 24, ph.height() // 2))
    QTest.mouseRelease(
        ph.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(ph.width() + 24, ph.height() // 2)
    )
    qapp.processEvents()
    assert table.columnWidth(0) > old_width
    assert pinned.width() == table.columnWidth(0)
    assert panel._user_sized_columns
    assert panel._current_sort_column == -1

    # Right-clicking the pinned Run header triggers header_context_menu_requested(0).
    requested: list[int] = []
    table.header_context_menu_requested.disconnect(panel._open_header_context_menu)
    table.header_context_menu_requested.connect(requested.append)
    QTest.mouseClick(ph.viewport(), Qt.MouseButton.RightButton, pos=ph.rect().center())
    qapp.processEvents()
    assert requested == [0]

    # Selection and decorative series highlights share one model/selectionModel.
    panel.set_highlighted_runs({1005, 1006})
    panel.select_runs([1005])
    qapp.processEvents()
    assert pinned.selectionModel() is table.selectionModel()
    assert pinned.model() is table.model()
    assert pinned.selectionModel().isRowSelected(4)
    panel.close()


def test_data_browser_remains_in_tab_focus_chain(qapp):
    host = QWidget()
    layout = QVBoxLayout(host)
    before_btn = QPushButton("Before", host)
    panel = DataBrowserPanel(host)
    panel.add_dataset(_dataset(1001))
    panel.add_dataset(_dataset(1002))
    layout.addWidget(before_btn)
    layout.addWidget(panel)

    host.resize(380, 320)
    host.show()
    qapp.processEvents()

    table = panel._table
    assert table.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert table.pinned_view().focusPolicy() == Qt.FocusPolicy.ClickFocus

    before_btn.setFocus()
    qapp.processEvents()
    assert qapp.focusWidget() is before_btn

    QTest.keyClick(before_btn, Qt.Key.Key_Tab)
    qapp.processEvents()
    assert qapp.focusWidget() is panel._bar.filter_field
    QTest.keyClick(panel._bar.filter_field, Qt.Key.Key_Tab)
    assert qapp.focusWidget() is panel._bar.column_button
    QTest.keyClick(panel._bar.column_button, Qt.Key.Key_Tab)
    qapp.processEvents()
    assert qapp.focusWidget() is table

    before_btn.setFocus()
    pinned = table.pinned_view()
    second_run = table.model().index(1, 0)
    QTest.mouseClick(
        pinned.viewport(), Qt.MouseButton.LeftButton, pos=pinned.visualRect(second_run).center()
    )
    qapp.processEvents()
    assert table.currentIndex() == second_run
    assert qapp.focusWidget() is table
    host.close()


def test_pinned_run_clamps_wide_drag_and_suspends_on_narrow_dock(qapp):
    panel = DataBrowserPanel()
    for rn in range(1001, 1006):
        panel.add_dataset(_dataset(rn))
    panel.add_custom_column("Steering current (A)")
    panel.add_angle_column()

    panel.resize(360, 260)
    panel.show()
    qapp.processEvents()
    panel._scroll_to_last_column()
    qapp.processEvents()

    table = panel._table
    pinned = table.pinned_view()
    ph = table.pinned_header()
    assert pinned.isVisible()

    # Dragging the pinned Run header wider than the viewport clamps to leave usable space.
    max_pinned = table._max_pinned_width()
    edge = QPoint(ph.width() - 1, ph.height() // 2)
    QTest.mousePress(ph.viewport(), Qt.MouseButton.LeftButton, pos=edge)
    QTest.mouseMove(ph.viewport(), QPoint(table.viewport().width() + 80, ph.height() // 2))
    QTest.mouseRelease(
        ph.viewport(),
        Qt.MouseButton.LeftButton,
        pos=QPoint(table.viewport().width() + 80, ph.height() // 2),
    )
    qapp.processEvents()
    assert table.columnWidth(0) <= max_pinned
    assert pinned.isVisible()
    assert table.viewport().width() - pinned.width() >= table._min_scrollable_width()

    # Narrowing the dock past the widened Run column suspends pinning cleanly.
    panel.setMinimumWidth(140)
    panel.resize(180, 260)
    qapp.processEvents()
    assert not pinned.isVisible()
    assert not table.is_pinned_divider_active()
    assert table.pinned_width() == 0

    # Widening the dock restores the pinned Run column and divider.
    panel.resize(400, 260)
    qapp.processEvents()
    assert pinned.isVisible()
    assert table.columnWidth(0) == pinned.width()
    assert table.is_pinned_divider_active()
    panel.close()


def test_wide_inline_editor_clamps_within_usable_viewport_beside_pinned_run(qapp):
    panel = DataBrowserPanel()
    for rn in range(1001, 1005):
        panel.add_dataset(_dataset(rn))
    panel.add_custom_column("Steering current (A)")
    angle_col = panel.add_angle_column()
    assert angle_col is not None

    panel.resize(300, 240)
    panel.show()
    qapp.processEvents()

    table = panel._table
    pinned = table.pinned_view()
    angle_idx = len(panel._COLUMNS) + 1
    # Make Angle (°) wider than the usable viewport to the right of pinned Run.
    usable_width = table.viewport().width() - pinned.width()
    assert usable_width > 0
    table.horizontalHeader().resizeSection(angle_idx, usable_width + 120)
    qapp.processEvents()

    panel._scroll_to_last_column()
    qapp.processEvents()
    assert pinned.isVisible()

    index = table.model().index(1, angle_idx)
    table.setCurrentIndex(index)
    table.edit(index)
    qapp.processEvents()

    assert table.state() == QAbstractItemView.State.EditingState
    editor = table.viewport().findChild(QLineEdit)
    assert editor is not None
    assert editor.geometry().left() >= pinned.width()
    assert editor.geometry().right() < table.viewport().width()

    QTest.keyClicks(editor, "42.5")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    qapp.processEvents()
    assert panel.custom_column_value(panel.get_dataset(1002), angle_col.id) == "42.5"
    panel.close()


def test_pinned_table_enforces_ltr_and_delegate_invariant(qapp):
    panel = DataBrowserPanel()
    table = panel._table
    assert table.layoutDirection() == Qt.LayoutDirection.LeftToRight
    assert table.pinned_view().layoutDirection() == Qt.LayoutDirection.LeftToRight

    table.setItemDelegate(None)
    with pytest.raises(RuntimeError, match="itemDelegate"):
        table._pinned_delegate._main_delegate()
    panel.close()


def test_passive_sync_in_narrow_dock_preserves_run_column_width(qapp):
    panel = DataBrowserPanel()
    panel.setMinimumWidth(140)
    panel.resize(190, 260)
    panel.show()
    qapp.processEvents()

    for rn in range(1001, 1005):
        panel.add_dataset(_dataset(rn))
    panel.add_custom_column("Steering current (A)")
    panel.add_angle_column()
    qapp.processEvents()

    # Indenting the runs of a group widens column 0 past the narrow dock's pinning
    # budget; passive sync must NOT clamp and permanently truncate Run.
    gid = panel.create_data_group([1001, 1002, 1003, 1004], name="Long Field Calibration Group")
    assert gid is not None
    qapp.processEvents()

    table = panel._table
    pinned = table.pinned_view()
    fitted_col0_w = table.columnWidth(0)
    assert fitted_col0_w > table._max_pinned_width()
    assert not pinned.isVisible()
    assert not panel._user_sized_columns

    # Widening the dock restores pinning at the preserved full column-0 width.
    wide_panel_w = fitted_col0_w + table._min_scrollable_width() + 120
    panel.resize(wide_panel_w, 260)
    qapp.processEvents()
    assert table.columnWidth(0) == fitted_col0_w
    assert pinned.isVisible()
    assert pinned.width() == fitted_col0_w
    panel.close()


def test_scrolling_horizontally_while_editing_keeps_editor_clear_of_pinned_run(qapp):
    panel = DataBrowserPanel()
    for rn in range(1001, 1005):
        panel.add_dataset(_dataset(rn))
    steer_col = panel.add_custom_column("Steering current (A)")
    panel.add_angle_column()
    assert steer_col is not None

    panel.resize(320, 240)
    panel.show()
    qapp.processEvents()

    table = panel._table
    pinned = table.pinned_view()
    bar = table.horizontalScrollBar()
    steer_idx = len(panel._COLUMNS)
    # Give Steering current enough width that scrolling right slides its left
    # edge under Run while keeping its right portion in the usable viewport.
    table.horizontalHeader().resizeSection(steer_idx, 180)
    qapp.processEvents()
    assert pinned.isVisible()

    index = table.model().index(1, steer_idx)
    table.scrollTo(index)
    table.setCurrentIndex(index)
    table.edit(index)
    qapp.processEvents()

    assert table.state() == QAbstractItemView.State.EditingState
    editor = table.viewport().findChild(QLineEdit)
    assert editor is not None
    assert editor.geometry().left() >= pinned.width()

    # Scroll right so the edited cell's left edge moves behind the pinned column.
    col_left = sum(table.columnWidth(c) for c in range(steer_idx))
    target_scroll = min(bar.maximum(), col_left - pinned.width() + 50)
    bar.setValue(target_scroll)
    qapp.processEvents()

    cell_rect = table.visualRect(index)
    assert cell_rect.left() < pinned.width() < cell_rect.right()
    assert editor.geometry().left() >= pinned.width()
    assert editor.geometry().right() < table.viewport().width()

    editor.selectAll()
    QTest.keyClicks(editor, "0.75")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    qapp.processEvents()
    assert panel.custom_column_value(panel.get_dataset(1002), steer_col.id) == "0.75"
    panel.close()
