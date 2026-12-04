"""QTableWidget with a frozen (pinned) first column overlay.

Keeps column 0 visible at the left edge while columns 1..N scroll horizontally
behind it. The overlay view shares the table's ``model()`` and
``selectionModel()`` so selection, delegates, sorting, item edits, and
decorative highlights stay in sync by construction.
"""

from __future__ import annotations

from functools import partial

from PySide6.QtCore import QEvent, QModelIndex, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QMouseEvent, QResizeEvent, QShowEvent, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFrame,
    QHeaderView,
    QStyledItemDelegate,
    QTableView,
    QTableWidget,
    QWidget,
)

from asymmetry.gui.styles import tokens


class _PinnedColumnDelegate(QStyledItemDelegate):
    """Delegate for the pinned view that mirrors the main table's paint/sizeHint.

    Sharing one QAbstractItemDelegate instance across two QAbstractItemViews
    wires ``commitData`` and ``closeEditor`` to both views, emitting Qt warnings
    when an editor closes in a scrollable column. Keeping a dedicated delegate
    instance scopes editor signals to their owning view while matching rendering.
    """

    def __init__(self, owner: PinnedFirstColumnTable) -> None:
        super().__init__(owner)
        self._owner = owner

    def paint(self, painter, option, index) -> None:
        delegate = self._owner.itemDelegate()
        if delegate is not None:
            delegate.paint(painter, option, index)
            return
        super().paint(painter, option, index)

    def sizeHint(self, option, index):  # noqa: N802
        delegate = self._owner.itemDelegate()
        if delegate is not None:
            return delegate.sizeHint(option, index)
        return super().sizeHint(option, index)


class _PinnedColumnView(QTableView):
    """Overlay view displaying only column 0 of its parent table."""

    def __init__(self, parent: PinnedFirstColumnTable) -> None:
        super().__init__(parent)
        self._owner = parent
        self.setObjectName("pinnedFirstColumnView")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.verticalHeader().hide()
        self.setFocusProxy(parent)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setSortingEnabled(False)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.viewport().setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.setStyleSheet(
            "QTableView#pinnedFirstColumnView {"
            " border: none;"
            f" background-color: {tokens.SURFACE};"
            f" gridline-color: {tokens.BORDER};"
            f" selection-background-color: {tokens.ACCENT_SOFT};"
            f" selection-color: {tokens.TEXT};"
            "}"
            "QTableView#pinnedFirstColumnView::item {"
            " padding: 2px 4px;"
            "}"
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position().toPoint()
        if event.button() != Qt.MouseButton.LeftButton or not self.indexAt(pos).isValid():
            super().mousePressEvent(event)
            return
        auto_scroll = self.hasAutoScroll()
        self.setAutoScroll(False)
        try:
            super().mousePressEvent(event)
        finally:
            self.setAutoScroll(auto_scroll)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        pixel_delta = event.pixelDelta()
        angle_delta = event.angleDelta()
        horiz = pixel_delta.x() if not pixel_delta.isNull() else angle_delta.x()
        vert = pixel_delta.y() if not pixel_delta.isNull() else angle_delta.y()
        if horiz != 0 and abs(horiz) > abs(vert):
            bar = self._owner.horizontalScrollBar()
            if bar is not None:
                QApplication.sendEvent(bar, event)
                return
        super().wheelEvent(event)


class PinnedFirstColumnTable(QTableWidget):
    """QTableWidget whose column 0 stays pinned on the left during horizontal scroll."""

    #: Emitted on left-button click (not resize drag) of any column header.
    header_clicked = Signal(int)
    #: Emitted on right-button click of any column header.
    header_context_menu_requested = Signal(int)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._header_press: tuple[QHeaderView, int, int, int, int] | None = None
        self._divider_scrolled: bool | None = None

        self._pinned_view = _PinnedColumnView(self)
        self._pinned_divider = QWidget(self._pinned_view)
        self._pinned_divider.setObjectName("pinnedColumnDivider")
        self._pinned_divider.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._pinned_divider.setFixedWidth(1)

        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)

        self._pinned_view.setModel(self.model())
        self._pinned_view.setSelectionModel(self.selectionModel())
        self._pinned_delegate = _PinnedColumnDelegate(self)
        self._pinned_view.setItemDelegate(self._pinned_delegate)
        self._pinned_view.setVerticalScrollMode(self.verticalScrollMode())
        self._pinned_view.setSelectionBehavior(self.selectionBehavior())
        self._pinned_view.setSelectionMode(self.selectionMode())
        self._pinned_view.setEditTriggers(self.editTriggers())
        self._pinned_view.setWordWrap(self.wordWrap())
        self._pinned_view.setShowGrid(self.showGrid())

        pinned_header = self._pinned_view.horizontalHeader()
        pinned_header.setStretchLastSection(False)
        pinned_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        pinned_header.setSectionsClickable(False)
        pinned_header.setSortIndicatorShown(False)

        self.viewport().stackUnder(self._pinned_view)
        self._pinned_view.raise_()
        self._pinned_divider.raise_()

        main_header = self.horizontalHeader()
        main_header.sectionResized.connect(self._on_main_section_resized)
        main_header.geometriesChanged.connect(self._update_pinned_geometry)
        pinned_header.sectionResized.connect(self._on_pinned_section_resized)

        self.verticalHeader().sectionResized.connect(self._on_main_row_resized)
        self.verticalScrollBar().valueChanged.connect(
            self._pinned_view.verticalScrollBar().setValue
        )
        self._pinned_view.verticalScrollBar().valueChanged.connect(
            self.verticalScrollBar().setValue
        )
        self.horizontalScrollBar().valueChanged.connect(self._update_pinned_divider)
        self.horizontalScrollBar().rangeChanged.connect(self._on_horizontal_scroll_range_changed)

        model = self.model()
        model.columnsInserted.connect(self._sync_pinned_columns)
        model.columnsRemoved.connect(self._sync_pinned_columns)
        model.rowsInserted.connect(self._on_rows_inserted)
        model.modelReset.connect(self._sync_pinned_all)
        model.layoutChanged.connect(self._sync_pinned_all)

        # currentItemChanged does not always repaint both old and new rows in Qt;
        # keep both viewports updated so row-0 focus markers stay sharp.
        self.currentItemChanged.connect(self._repaint_both_viewports)

        main_header.installEventFilter(self)
        main_header.viewport().installEventFilter(self)
        pinned_header.viewport().installEventFilter(self)

        self._sync_pinned_all()
        self._update_pinned_divider()

    # ------------------------------------------------------------------
    # Public accessors & helpers
    # ------------------------------------------------------------------

    def pinned_view(self) -> QTableView:
        """Return the frozen column-0 overlay view."""
        return self._pinned_view

    def pinned_viewport(self) -> QWidget:
        """Return the viewport of the frozen column-0 overlay."""
        return self._pinned_view.viewport()

    def pinned_header(self) -> QHeaderView:
        """Return the horizontal header of the frozen column-0 overlay."""
        return self._pinned_view.horizontalHeader()

    def pinned_width(self) -> int:
        """Return the current pixel width of the visible pinned column (0 if hidden)."""
        return self._pinned_view.width() if self._pinned_view.isVisible() else 0

    def is_pinned_divider_active(self) -> bool:
        """Return whether horizontal scrolling has engaged the stronger divider."""
        return bool(self._divider_scrolled)

    def set_sort_indicator(self, column: int, order: Qt.SortOrder) -> None:
        """Apply (or clear when ``column < 0``) the sort indicator on both headers."""
        shown = column >= 0
        main_header = self.horizontalHeader()
        main_header.setSortIndicatorShown(shown)
        if shown:
            main_header.setSortIndicator(column, order)

        pinned_header = self._pinned_view.horizontalHeader()
        pinned_header.setSortIndicatorShown(column == 0)
        if column == 0:
            pinned_header.setSortIndicator(0, order)

    def set_viewport_cursor(self, cursor: Qt.CursorShape | None) -> None:
        """Apply or clear a cursor across both scrollable and pinned viewports."""
        for viewport in (self.viewport(), self._pinned_view.viewport()):
            if cursor is None:
                viewport.unsetCursor()
            else:
                viewport.setCursor(cursor)

    def sync_pinned_rows(self) -> None:
        """Reconcile all per-row heights and hidden states onto the pinned view."""
        default_height = self.verticalHeader().defaultSectionSize()
        pinned_vh = self._pinned_view.verticalHeader()
        if pinned_vh.defaultSectionSize() != default_height:
            pinned_vh.setDefaultSectionSize(default_height)
        for row in range(self.rowCount()):
            height = self.rowHeight(row)
            if self._pinned_view.rowHeight(row) != height:
                self._pinned_view.setRowHeight(row, height)
            hidden = self.isRowHidden(row)
            if self._pinned_view.isRowHidden(row) != hidden:
                self._pinned_view.setRowHidden(row, hidden)

    # ------------------------------------------------------------------
    # Property propagation overrides
    # ------------------------------------------------------------------

    def setSelectionBehavior(self, behavior: QAbstractItemView.SelectionBehavior) -> None:  # noqa: N802
        super().setSelectionBehavior(behavior)
        self._pinned_view.setSelectionBehavior(behavior)

    def setSelectionMode(self, mode: QAbstractItemView.SelectionMode) -> None:  # noqa: N802
        super().setSelectionMode(mode)
        self._pinned_view.setSelectionMode(mode)

    def setEditTriggers(self, triggers: QAbstractItemView.EditTrigger) -> None:  # noqa: N802
        super().setEditTriggers(triggers)
        self._pinned_view.setEditTriggers(triggers)

    def setFont(self, font: QFont) -> None:  # noqa: N802
        super().setFont(font)
        self._pinned_view.setFont(font)
        self._update_pinned_geometry()

    def setItemDelegate(self, delegate) -> None:  # noqa: N802
        super().setItemDelegate(delegate)
        self._pinned_view.viewport().update()

    def setVerticalScrollMode(self, mode: QAbstractItemView.ScrollMode) -> None:  # noqa: N802
        super().setVerticalScrollMode(mode)
        self._pinned_view.setVerticalScrollMode(mode)

    def setRowHidden(self, row: int, hide: bool) -> None:  # noqa: N802
        super().setRowHidden(row, hide)
        self._pinned_view.setRowHidden(row, hide)

    def setRowHeight(self, row: int, height: int) -> None:  # noqa: N802
        super().setRowHeight(row, height)
        self._pinned_view.setRowHeight(row, height)

    def setUpdatesEnabled(self, enable: bool) -> None:  # noqa: N802
        super().setUpdatesEnabled(enable)
        self._pinned_view.setUpdatesEnabled(enable)
        if enable:
            self.sync_pinned_rows()
            self._update_pinned_geometry()

    # ------------------------------------------------------------------
    # Interaction, scrolling, and keyboard navigation
    # ------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position().toPoint()
        if event.button() != Qt.MouseButton.LeftButton or not self.indexAt(pos).isValid():
            super().mousePressEvent(event)
            return
        # Suppress Qt's delayed reveal of a partly visible cell after a click.
        auto_scroll = self.hasAutoScroll()
        self.setAutoScroll(False)
        try:
            super().mousePressEvent(event)
        finally:
            self.setAutoScroll(auto_scroll)

    def _reveal_index_past_pinned(self, index: QModelIndex) -> None:
        """Scroll horizontally so a non-pinned cell clears the pinned Run column."""
        if not index.isValid() or index.column() <= 0 or not self._pinned_view.isVisible():
            return
        pinned_w = self._pinned_view.width()
        if pinned_w <= 0:
            return
        bar = self.horizontalScrollBar()
        if bar is None or bar.maximum() <= bar.minimum():
            return
        rect = self.visualRect(index)
        if not rect.isValid():
            return
        if self.horizontalScrollMode() == QAbstractItemView.ScrollMode.ScrollPerPixel:
            if rect.left() < pinned_w:
                bar.setValue(max(bar.minimum(), bar.value() + rect.left() - pinned_w))
            return
        while rect.left() < pinned_w and bar.value() > bar.minimum():
            bar.setValue(bar.value() - 1)
            rect = self.visualRect(index)

    def moveCursor(self, cursor_action, modifiers):  # noqa: N802
        current = super().moveCursor(cursor_action, modifiers)
        if current.isValid() and current.column() > 0:
            self._reveal_index_past_pinned(current)
        return current

    def scrollTo(self, index, hint=QAbstractItemView.ScrollHint.EnsureVisible):  # noqa: N802
        if not index.isValid():
            return
        if index.column() == 0 and self._pinned_view.isVisible():
            # Column 0 is always visible on the left; scroll vertically only so
            # horizontal scroll position stays undisturbed.
            self._pinned_view.scrollTo(index, hint)
            return
        super().scrollTo(index, hint)
        self._reveal_index_past_pinned(index)

    def edit(self, index, trigger=None, event=None):  # noqa: N802
        if (
            index.isValid()
            and index.column() > 0
            and bool(index.flags() & Qt.ItemFlag.ItemIsEditable)
            and self.horizontalScrollMode() == QAbstractItemView.ScrollMode.ScrollPerPixel
            and (
                trigger is None
                or trigger == QAbstractItemView.EditTrigger.AllEditTriggers
                or (
                    trigger != QAbstractItemView.EditTrigger.NoEditTriggers
                    and bool(self.editTriggers() & trigger)
                )
            )
        ):
            self._reveal_index_past_pinned(index)
        if trigger is None:
            return super().edit(index)
        return super().edit(index, trigger, event)

    # ------------------------------------------------------------------
    # Geometry and header event sync
    # ------------------------------------------------------------------

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        main_header = self.horizontalHeader()
        pinned_header = self._pinned_view.horizontalHeader()

        if watched is main_header:
            if event.type() in (
                QEvent.Type.FontChange,
                QEvent.Type.StyleChange,
                QEvent.Type.Resize,
            ):
                self._update_pinned_geometry()
            return False

        if watched is main_header.viewport() or watched is pinned_header.viewport():
            header = main_header if watched is main_header.viewport() else pinned_header
            if (
                event.type() == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton
            ):
                pos = event.position().toPoint()
                logical_index = header.logicalIndexAt(pos)
                prev_index = logical_index - 1 if logical_index > 0 else -1
                self._header_press = (
                    header,
                    logical_index,
                    pos.x(),
                    header.sectionSize(logical_index) if logical_index >= 0 else -1,
                    header.sectionSize(prev_index) if prev_index >= 0 else -1,
                )
                return False

            if event.type() == QEvent.Type.MouseButtonRelease:
                pos = event.position().toPoint()
                logical_index = header.logicalIndexAt(pos)
                press = self._header_press
                self._header_press = None
                if event.button() == Qt.MouseButton.LeftButton:
                    if press is not None and press[0] is header:
                        _, press_col, press_x, init_size, init_prev_size = press
                        prev_col = press_col - 1 if press_col > 0 else -1
                        resized = (
                            (press_col >= 0 and header.sectionSize(press_col) != init_size)
                            or (prev_col >= 0 and header.sectionSize(prev_col) != init_prev_size)
                            or abs(pos.x() - press_x) > 3
                        )
                        if resized:
                            return False
                    if logical_index < 0:
                        return False
                    self.header_clicked.emit(logical_index)
                    return True
                if event.button() == Qt.MouseButton.RightButton:
                    if logical_index < 0:
                        return False
                    QTimer.singleShot(
                        0,
                        self,
                        partial(self.header_context_menu_requested.emit, logical_index),
                    )
                    return True

        return super().eventFilter(watched, event)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_pinned_geometry()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        self._sync_pinned_all()
        self._update_pinned_geometry()
        QTimer.singleShot(0, self, self._update_pinned_geometry)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() in (
            QEvent.Type.FontChange,
            QEvent.Type.ApplicationFontChange,
            QEvent.Type.StyleChange,
        ):
            self._pinned_view.setFont(self.font())
            self._update_pinned_geometry()

    def updateGeometries(self) -> None:  # noqa: N802
        super().updateGeometries()
        self._update_pinned_geometry()

    # ------------------------------------------------------------------
    # Internal sync slots
    # ------------------------------------------------------------------

    def _repaint_both_viewports(self, *_args) -> None:
        self.viewport().update()
        self._pinned_view.viewport().update()

    def _on_main_section_resized(self, logical_index: int, _old_size: int, new_size: int) -> None:
        if logical_index != 0:
            return
        if self._pinned_view.columnWidth(0) != new_size:
            self._pinned_view.setColumnWidth(0, new_size)
        self._update_pinned_geometry()

    def _on_pinned_section_resized(self, logical_index: int, _old_size: int, new_size: int) -> None:
        if logical_index != 0:
            return
        if self.horizontalHeader().sectionSize(0) != new_size:
            self.horizontalHeader().resizeSection(0, new_size)
        self._update_pinned_geometry()

    def _on_main_row_resized(self, logical_index: int, _old_size: int, new_size: int) -> None:
        if self._pinned_view.rowHeight(logical_index) != new_size:
            self._pinned_view.setRowHeight(logical_index, new_size)

    def _on_rows_inserted(self, _parent: QModelIndex, first: int, last: int) -> None:
        for row in range(first, last + 1):
            height = self.rowHeight(row)
            if self._pinned_view.rowHeight(row) != height:
                self._pinned_view.setRowHeight(row, height)
            hidden = self.isRowHidden(row)
            if self._pinned_view.isRowHidden(row) != hidden:
                self._pinned_view.setRowHidden(row, hidden)

    def _sync_pinned_columns(self, *_args) -> None:
        count = self.columnCount()
        for col in range(count):
            self._pinned_view.setColumnHidden(col, col != 0)
        if count > 0:
            col0_w = self.columnWidth(0)
            if col0_w > 0 and self._pinned_view.columnWidth(0) != col0_w:
                self._pinned_view.setColumnWidth(0, col0_w)
        self._update_pinned_geometry()

    def _sync_pinned_all(self, *_args) -> None:
        self._sync_pinned_columns()
        self.sync_pinned_rows()

    def _on_horizontal_scroll_range_changed(self, _minimum: int, _maximum: int) -> None:
        self._update_pinned_divider()
        self._update_pinned_geometry()

    def _update_pinned_divider(self, *_args) -> None:
        bar = self.horizontalScrollBar()
        scrolled = bar is not None and bar.value() > bar.minimum()
        if scrolled == self._divider_scrolled:
            return
        self._divider_scrolled = scrolled
        color = tokens.BORDER_STRONG if scrolled else tokens.BORDER
        self._pinned_divider.setStyleSheet(
            f"QWidget#pinnedColumnDivider {{ background-color: {color}; }}"
        )

    def _update_pinned_geometry(self) -> None:
        if self.columnCount() <= 0:
            self._pinned_view.hide()
            return
        vp_geo = self.viewport().geometry()
        col0_w = self.columnWidth(0)
        if col0_w <= 0 or vp_geo.width() <= 0 or vp_geo.height() <= 0:
            self._pinned_view.hide()
            return

        main_header = self.horizontalHeader()
        pinned_header = self._pinned_view.horizontalHeader()
        if pinned_header.font() != main_header.font():
            pinned_header.setFont(main_header.font())

        header_visible = main_header.isVisible()
        pinned_header.setVisible(header_visible)
        header_geo = main_header.geometry()
        header_h = header_geo.height() if header_visible else 0
        if header_h > 0 and pinned_header.height() != header_h:
            pinned_header.setFixedHeight(header_h)

        default_row_h = self.verticalHeader().defaultSectionSize()
        if self._pinned_view.verticalHeader().defaultSectionSize() != default_row_h:
            self._pinned_view.verticalHeader().setDefaultSectionSize(default_row_h)

        if self._pinned_view.columnWidth(0) != col0_w:
            self._pinned_view.setColumnWidth(0, col0_w)

        pinned_w = min(col0_w, vp_geo.width())
        top = header_geo.top() if header_visible else vp_geo.top()
        total_h = max(0, vp_geo.bottom() - top + 1)
        self._pinned_view.setGeometry(vp_geo.left(), top, pinned_w, total_h)
        self._pinned_divider.setGeometry(max(0, pinned_w - 1), 0, 1, total_h)
        self._pinned_view.show()
        self._pinned_view.raise_()
        self._pinned_divider.raise_()
