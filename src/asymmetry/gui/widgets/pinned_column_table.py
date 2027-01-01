"""QTableWidget with a frozen (pinned) first column overlay.

Keeps column 0 visible at the left edge while columns 1..N scroll horizontally
behind it. The overlay view shares the table's ``model()`` and
``selectionModel()`` so selection, delegates, sorting, item edits, and
decorative highlights stay in sync by construction.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from PySide6.QtCore import QEvent, QModelIndex, QObject, QRect, QSignalBlocker, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFocusEvent,
    QFont,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPalette,
    QResizeEvent,
    QShowEvent,
    QWheelEvent,
)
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

from asymmetry.gui.styles import metrics, tokens
from asymmetry.gui.utils.call_soon import call_soon


def _mouse_press_without_auto_scroll(
    view: QAbstractItemView,
    event: QMouseEvent,
    super_press: Callable[[QMouseEvent], None],
) -> None:
    """Suppress Qt's delayed reveal of a partly visible cell after a left click."""
    pos = event.position().toPoint()
    if event.button() != Qt.MouseButton.LeftButton or not view.indexAt(pos).isValid():
        super_press(event)
        return
    auto_scroll = view.hasAutoScroll()
    view.setAutoScroll(False)
    try:
        super_press(event)
    finally:
        view.setAutoScroll(auto_scroll)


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

    def _main_delegate(self):
        delegate = self._owner.itemDelegate()
        if delegate is None:
            raise RuntimeError("PinnedFirstColumnTable must have an active itemDelegate")
        return delegate

    def paint(self, painter, option, index) -> None:
        self._main_delegate().paint(painter, option, index)

    def sizeHint(self, option, index):  # noqa: N802
        return self._main_delegate().sizeHint(option, index)


class _PinnedColumnView(QTableView):
    """Overlay view displaying only column 0 of its parent table."""

    def __init__(self, parent: PinnedFirstColumnTable) -> None:
        super().__init__(parent)
        self._owner = parent
        self.setObjectName("pinnedFirstColumnView")
        self.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.verticalHeader().hide()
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

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self.viewport())
        edge = QRect(self.viewport().width() - 1, 0, 1, self.viewport().height())
        painter.fillRect(edge, self._owner.pinned_divider_color())
        self._owner.paint_full_width_rows(painter, event.rect())
        painter.end()

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        # The table owns the overlay. PySide6 can assign reverse ownership for a focus proxy.
        self._owner.setFocus(event.reason())

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        _mouse_press_without_auto_scroll(self, event, super().mousePressEvent)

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
        #: Paints over a row in each of the two viewports, after its cells and
        #: grid, given the row and the rect from :meth:`full_width_rect`.
        self.row_painter: Callable[[QPainter, int, QRect], None] | None = None
        self._header_press: tuple[QHeaderView, int, int, int, int] | None = None
        # Left-to-right keeps column 0 anchored to the left edge so RTL locales
        # cannot place the main table's column 0 opposite the pinned overlay.
        self.setLayoutDirection(Qt.LayoutDirection.LeftToRight)

        self._pinned_view = _PinnedColumnView(self)
        self._pinned_divider = QWidget(self._pinned_view)
        self._pinned_divider.setObjectName("pinnedColumnDivider")
        self._pinned_divider.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._pinned_divider.setAutoFillBackground(True)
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
        self.horizontalScrollBar().valueChanged.connect(self._on_horizontal_scroll_changed)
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
        bar = self.horizontalScrollBar()
        return self._pinned_view.isVisible() and bar is not None and bar.value() > bar.minimum()

    def pinned_divider_color(self) -> QColor:
        """Return the divider's colour, stronger once columns have scrolled behind it."""
        return QColor(tokens.BORDER_STRONG if self.is_pinned_divider_active() else tokens.BORDER)

    def full_width_rect(self, row: int) -> QRect:
        """Return *row* across the visible columns, above its grid line.

        Both viewports share their origin, so the rect is the same in each and
        does not move as the columns scroll.
        """
        header = self.horizontalHeader()
        width = min(self.viewport().width(), header.length() - header.offset())
        return QRect(0, self.rowViewportPosition(row), width, self.rowHeight(row) - 1)

    def paint_full_width_rows(self, painter: QPainter, exposed: QRect) -> None:
        """Run :attr:`row_painter` over the rows that *exposed* touches."""
        first, last = self.rowAt(exposed.top()), self.rowAt(exposed.bottom())
        if self.row_painter is None or first < 0:
            return
        for row in range(first, self.rowCount() if last < 0 else last + 1):
            if not self.isRowHidden(row):
                self.row_painter(painter, row, self.full_width_rect(row))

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

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self.viewport())
        self.paint_full_width_rows(painter, event.rect())
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        _mouse_press_without_auto_scroll(self, event, super().mousePressEvent)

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

    def _clamp_active_editors(self) -> None:
        """Constrain inline editors to the usable viewport beside the pinned column."""
        if not self._pinned_view.isVisible():
            return
        pinned_w = self._pinned_view.width()
        vp_width = self.viewport().width()
        if vp_width <= pinned_w:
            return
        current = self.currentIndex()
        cell_rect = (
            self.visualRect(current) if current.isValid() and current.column() > 0 else QRect()
        )
        for child in self.viewport().children():
            if not isinstance(child, QWidget) or not child.isVisible():
                continue
            geo = child.geometry()
            base = cell_rect if cell_rect.isValid() else geo
            left = max(base.left(), pinned_w)
            right = min(base.right(), vp_width - 1)
            if right < left:
                continue
            clamped = QRect(left, base.top(), right - left + 1, base.height())
            if clamped != geo:
                child.setGeometry(clamped)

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
        result = super().edit(index) if trigger is None else super().edit(index, trigger, event)
        if self.state() == QAbstractItemView.State.EditingState:
            self._clamp_active_editors()
        return result

    def updateEditorGeometries(self) -> None:  # noqa: N802
        super().updateEditorGeometries()
        self._clamp_active_editors()

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802
        super().scrollContentsBy(dx, dy)
        if dx != 0:
            # Qt moves the painted pixels, but full-width rows stay where they are.
            self.viewport().update()
        if dx != 0 and self.state() == QAbstractItemView.State.EditingState:
            self._clamp_active_editors()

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
                    call_soon(self, partial(self.header_context_menu_requested.emit, logical_index))
                    return True

        return super().eventFilter(watched, event)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_pinned_geometry()
        self._clamp_active_editors()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        self._sync_pinned_all()
        self._update_pinned_geometry()
        call_soon(self, self._update_pinned_geometry)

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
        self._clamp_active_editors()

    # ------------------------------------------------------------------
    # Internal sync slots
    # ------------------------------------------------------------------

    def _min_scrollable_width(self) -> int:
        """Metric-derived minimum usable width reserved beside the pinned column."""
        return max(1, metrics.char_width(10, self.font()))

    def _max_pinned_width(self) -> int:
        """Largest pinned column-0 width that preserves usable scrollable space."""
        return self.viewport().width() - self._min_scrollable_width()

    def _repaint_both_viewports(self, *_args) -> None:
        self.viewport().update()
        self._pinned_view.viewport().update()

    def _mirror_pinned_column_width(self, width: int) -> None:
        """Mirror main column-0 width onto the overlay without triggering drag clamping."""
        pinned_header = self._pinned_view.horizontalHeader()
        if pinned_header.sectionSize(0) == width:
            return
        with QSignalBlocker(pinned_header):
            self._pinned_view.setColumnWidth(0, width)

    def _on_main_section_resized(self, logical_index: int, _old_size: int, new_size: int) -> None:
        if logical_index != 0:
            return
        self._mirror_pinned_column_width(new_size)
        self._update_pinned_geometry()

    def _on_pinned_section_resized(self, logical_index: int, _old_size: int, new_size: int) -> None:
        if logical_index != 0:
            return
        max_pinned = self._max_pinned_width()
        target_size = min(new_size, max_pinned) if max_pinned > 0 else new_size
        if target_size != new_size:
            pinned_header = self._pinned_view.horizontalHeader()
            with QSignalBlocker(pinned_header):
                pinned_header.resizeSection(0, target_size)
        if self.horizontalHeader().sectionSize(0) != target_size:
            self.horizontalHeader().resizeSection(0, target_size)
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
            if col0_w > 0:
                self._mirror_pinned_column_width(col0_w)
        self._update_pinned_geometry()

    def _sync_pinned_all(self, *_args) -> None:
        self._sync_pinned_columns()
        self.sync_pinned_rows()

    def _on_horizontal_scroll_changed(self, *_args) -> None:
        self._update_pinned_divider()
        if self.state() == QAbstractItemView.State.EditingState:
            self._clamp_active_editors()

    def _on_horizontal_scroll_range_changed(self, _minimum: int, _maximum: int) -> None:
        self._update_pinned_divider()
        self._update_pinned_geometry()

    def _update_pinned_divider(self, *_args) -> None:
        color = self.pinned_divider_color()
        palette = self._pinned_divider.palette()
        if palette.color(QPalette.ColorRole.Window) != color:
            palette.setColor(QPalette.ColorRole.Window, color)
            self._pinned_divider.setPalette(palette)
            self._pinned_view.viewport().update()

    def _update_pinned_geometry(self) -> None:
        if self.columnCount() <= 0:
            self._pinned_view.hide()
            return
        vp_geo = self.viewport().geometry()
        col0_w = self.columnWidth(0)
        max_pinned = self._max_pinned_width()
        # Suspend pinning whenever column 0 would leave less than the minimum
        # usable scrollable width beside it, restoring normal full-table scroll.
        if col0_w <= 0 or vp_geo.width() <= 0 or vp_geo.height() <= 0 or col0_w > max_pinned:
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

        self._mirror_pinned_column_width(col0_w)

        top = header_geo.top() if header_visible else vp_geo.top()
        total_h = max(0, vp_geo.bottom() - top + 1)
        self._pinned_view.setGeometry(vp_geo.left(), top, col0_w, total_h)
        # Below the column header the pinned view paints the divider itself, under full-width rows.
        self._pinned_divider.setGeometry(max(0, col0_w - 1), 0, 1, header_h)
        self._pinned_view.show()
        self._pinned_view.raise_()
        self._pinned_divider.raise_()
        self._update_pinned_divider()
