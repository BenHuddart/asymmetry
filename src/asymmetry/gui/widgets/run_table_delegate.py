"""Row painting for the Data Browser table, and the item roles it reads."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPalette, QPolygon
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem, QTableWidget

from asymmetry.gui.styles import tokens
from asymmetry.gui.widgets.group_header import GROUP_HEADER_ROLE, PHASE_STRIPE_WIDTH

#: Item-data role carrying the run comment shown as the Title cell's second line.
COMMENT_ROLE = Qt.ItemDataRole.UserRole + 1
#: Custom-column cell edits route by id rather than presentation position.
CUSTOM_COLUMN_ROLE = Qt.ItemDataRole.UserRole + 2
#: Item-data role carrying a multi-period cue (e.g. "2 periods · Red active")
#: shown as the Title cell's second line, so a buried 2nd period is visible.
PERIOD_ROLE = Qt.ItemDataRole.UserRole + 3
#: Item-data role on a col-0 item carrying the left-edge stripe colour that
#: marks the row's phase (transitions plan, D2), or ``None`` for no stripe. The
#: stripe is a decoration painted by the row delegate rather than a background
#: tint, so the user/auto member tints and the profile-identity colour on the
#: run number keep their existing meanings on a phase member's row.
PHASE_STRIPE_ROLE = Qt.ItemDataRole.UserRole + 5
#: Item-data role flagging that the stripe carried by :data:`PHASE_STRIPE_ROLE`
#: is drawn hatched instead of solid — the marker for a series member claimed by
#: no phase ("excluded"), which has no ordinal colour to wear.
PHASE_STRIPE_HATCHED_ROLE = Qt.ItemDataRole.UserRole + 6
#: Item-data role carrying a Title-cell badge (e.g. the excluded-run note),
#: rendered as the muted second line ahead of any comment or period cue.
BADGE_ROLE = Qt.ItemDataRole.UserRole + 7
#: Item-data role on the col-0 item of a run whose periods can be shown as child
#: rows: ``True`` while they are shown. Absent on every other row.
PERIODS_SHOWN_ROLE = Qt.ItemDataRole.UserRole + 9
#: Item-data role naming the one period ("red"/"green") a row is bound to, drawn
#: as a lettered chip so that the period never rests on colour alone.
PERIOD_CHIP_ROLE = Qt.ItemDataRole.UserRole + 10
#: Column index of the two-line Title cell.
TITLE_COLUMN = 1


class RowHighlightDelegate(QStyledItemDelegate):
    """Paint run rows: a selected row fills with its own tint and a left bar in Run.

    The current selected run has the darker tint, the wider bar and a right-pointing
    marker in a reserved gutter. Native selection/focus painting never overrides
    these fills. Title cells render comments on a second line. Header rows are
    painted across all columns by :mod:`asymmetry.gui.widgets.group_header`.
    """

    _MEMBER_FOC_BG = QColor(tokens.BROWSER_CURRENT_BG)
    _MEMBER_SEL_BG = QColor(tokens.BROWSER_SELECTED_BG)
    _ACCENT = QColor(tokens.ACCENT)
    _WHITE = QColor(tokens.WHITE)
    _CHIP_COLORS = {"red": QColor(tokens.PERIOD_RED), "green": QColor(tokens.PERIOD_GREEN)}
    _COMMENT_COLOR = QColor(tokens.TEXT_MUTED)
    _CLEAR_FLAGS = QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_HasFocus
    TWO_LINE_PAD = 3

    def __init__(self, table: QTableWidget):
        super().__init__(table)
        self._metrics_cache: dict[str, tuple[QFont, QFontMetrics, QFontMetrics]] = {}
        #: Reserve the chevron column on every run row, so that run numbers align.
        self.show_chevrons = False

    def chevron_left(self, label: str, fm: QFontMetrics) -> int:
        """Offset of a run row's chevron: past the marker gutter and the label's indent."""
        return fm.height() + fm.horizontalAdvance(label[: len(label) - len(label.lstrip())])

    def _decoration_width(self, index, fm: QFontMetrics) -> int:
        """Width that the chevron column and period chip take ahead of a run label."""
        chip = index.data(PERIOD_CHIP_ROLE) is not None
        return fm.height() * (int(self.show_chevrons) + int(chip))

    def _draw_period_decorations(self, painter, option, index, fm: QFontMetrics) -> None:
        """Draw the chevron of a run with period rows, or the chip of a period row."""
        shown, chip = index.data(PERIODS_SHOWN_ROLE), index.data(PERIOD_CHIP_ROLE)
        side = fm.height()
        left = option.rect.left() + self.chevron_left(index.data(), fm)
        top = option.rect.center().y() - side // 2
        painter.save()
        if shown is not None:
            painter.setFont(option.font)
            painter.setPen(option.palette.color(QPalette.ColorRole.Text))
            painter.drawText(
                QRect(left, top, side, side),
                Qt.AlignmentFlag.AlignCenter,
                "▾" if shown else "▸",
            )
        if chip is not None:
            box = QRect(left + side * int(self.show_chevrons), top, side, side).adjusted(
                1, 1, -1, -1
            )
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._CHIP_COLORS[chip])
            painter.drawRoundedRect(box, 3, 3)
            font = self.comment_font(option.font)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(self._WHITE)
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, chip[0].upper())
        painter.restore()

    @staticmethod
    def _cell_comment(index) -> str:
        """Return the comment carried by a Title cell ('' elsewhere)."""
        if index.column() != TITLE_COLUMN:
            return ""
        comment = index.data(COMMENT_ROLE)
        return str(comment).strip() if isinstance(comment, str) else ""

    @staticmethod
    def _cell_period_note(index) -> str:
        """Return the multi-period cue carried by a Title cell ('' elsewhere)."""
        if index.column() != TITLE_COLUMN:
            return ""
        note = index.data(PERIOD_ROLE)
        return str(note).strip() if isinstance(note, str) else ""

    @staticmethod
    def _cell_badge(index) -> str:
        """Return the state badge carried by a Title cell ('' elsewhere)."""
        if index.column() != TITLE_COLUMN:
            return ""
        badge = index.data(BADGE_ROLE)
        return str(badge).strip() if isinstance(badge, str) else ""

    @classmethod
    def _cell_second_line(cls, index) -> str:
        """Put the state badge before comments and period cues when eliding."""
        parts = [
            part
            for part in (
                cls._cell_badge(index),
                cls._cell_comment(index),
                cls._cell_period_note(index),
            )
            if part
        ]
        return " · ".join(parts)

    @staticmethod
    def comment_font(base: QFont) -> QFont:
        """Return the smaller font used for the comment line."""
        font = QFont(base)
        size = font.pointSizeF()
        if size > 0:
            font.setPointSizeF(max(7.0, size * 0.85))
        return font

    def _line_metrics(self, base: QFont) -> tuple[QFont, QFontMetrics, QFontMetrics]:
        """Cache comment and title metrics per font to keep scrolling responsive."""
        key = base.key()
        entry = self._metrics_cache.get(key)
        if entry is None:
            comment_font = self.comment_font(base)
            entry = (comment_font, QFontMetrics(base), QFontMetrics(comment_font))
            self._metrics_cache[key] = entry
        return entry

    def _draw_two_line_cell(self, painter, opt, index, *, selected: bool = False) -> None:
        """Draw title and comment; selected comments use the dark text foreground."""
        comment = self._cell_second_line(index)
        title = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        rect = opt.rect.adjusted(4, self.TWO_LINE_PAD, -4, -self.TWO_LINE_PAD)

        comment_font, title_fm, comment_fm = self._line_metrics(opt.font)

        title_color = opt.palette.color(QPalette.ColorRole.Text)
        foreground = index.data(Qt.ItemDataRole.ForegroundRole)
        if isinstance(foreground, QBrush):
            title_color = foreground.color()
        elif isinstance(foreground, QColor):
            title_color = foreground

        painter.save()
        painter.setFont(opt.font)
        painter.setPen(title_color)
        painter.drawText(
            QRect(rect.left(), rect.top(), rect.width(), title_fm.height()),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            title_fm.elidedText(title, opt.textElideMode, rect.width()),
        )
        painter.setFont(comment_font)
        painter.setPen(
            opt.palette.color(QPalette.ColorRole.Text) if selected else self._COMMENT_COLOR
        )
        painter.drawText(
            QRect(
                rect.left(),
                rect.top() + title_fm.height(),
                rect.width(),
                comment_fm.height(),
            ),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            comment_fm.elidedText(comment, Qt.TextElideMode.ElideRight, rect.width()),
        )
        painter.restore()

    def _draw_phase_stripe(self, painter, option, index) -> None:
        """Mark unselected phase members; selected rows use the selection bar."""
        color = index.data(PHASE_STRIPE_ROLE)
        if not isinstance(color, str):
            return
        rect = QRect(
            option.rect.left(), option.rect.top(), PHASE_STRIPE_WIDTH, option.rect.height()
        )
        if index.data(PHASE_STRIPE_HATCHED_ROLE):
            painter.fillRect(rect, QBrush(QColor(color), Qt.BrushStyle.BDiagPattern))
        else:
            painter.fillRect(rect, QColor(color))

    def initStyleOption(self, option, index):  # noqa: N802 — Qt override
        """Shorten run titles in the middle: runs of a scan differ at the end.

        Qt drops whole words from the end of text that may wrap, whatever the elide mode.
        """
        super().initStyleOption(option, index)
        if index.column() == TITLE_COLUMN:
            option.features &= ~QStyleOptionViewItem.ViewItemFeature.WrapText
            option.textElideMode = Qt.TextElideMode.ElideMiddle

    @staticmethod
    def _is_header(index) -> bool:
        return index.siblingAtColumn(0).data(GROUP_HEADER_ROLE) is not None

    def sizeHint(self, option, index):  # noqa: N802 — Qt override
        hint = super().sizeHint(option, index)
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        if self._is_header(index):
            hint.setWidth(0)  # a header spans the table, so it asks no column for room
        elif index.column() == 0:
            fm = opt.fontMetrics
            # Qt's hint omits the item padding that the style sheet adds when it paints.
            padding = 2 * fm.horizontalAdvance(" ")
            hint.setWidth(hint.width() + fm.height() + self._decoration_width(index, fm) + padding)
        if self._cell_second_line(index):
            _, title_fm, comment_fm = self._line_metrics(opt.font)
            hint.setHeight(title_fm.height() + comment_fm.height() + 2 * self.TWO_LINE_PAD)
        return hint

    def paint(self, painter, option, index):
        if self._is_header(index):
            return
        table = self.parent()
        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
        has_comment = bool(self._cell_second_line(index))
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        run_gutter = index.column() == 0
        if run_gutter:
            fm = opt.fontMetrics
            opt.rect.adjust(fm.height() + self._decoration_width(index, fm), 0, 0, 0)

        if is_selected:
            is_focused = index.row() == table.currentRow()
            bg = self._MEMBER_FOC_BG if is_focused else self._MEMBER_SEL_BG

            # Native painting must not replace the selection fill with the member tint.
            opt.state = opt.state & ~self._CLEAR_FLAGS
            opt.backgroundBrush = QBrush()

            painter.fillRect(option.rect, bg)

            if has_comment:
                self._draw_two_line_cell(painter, opt, index, selected=True)
            else:
                table.style().drawControl(
                    QStyle.ControlElement.CE_ItemViewItem, opt, painter, table
                )

            # Left-edge bar on column 0 for member / run rows only
            if run_gutter:
                bar_width = 3 if is_focused else 2
                painter.fillRect(
                    QRect(option.rect.left(), option.rect.top(), bar_width, option.rect.height()),
                    self._ACCENT,
                )
                if is_focused:
                    half_height = max(3, opt.fontMetrics.height() // 4)
                    left, centre = option.rect.left(), option.rect.center().y()
                    painter.save()
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(self._ACCENT)
                    painter.drawPolygon(
                        QPolygon(
                            [
                                QPoint(left + 5, centre - half_height),
                                QPoint(left + opt.fontMetrics.height() - 3, centre),
                                QPoint(left + 5, centre + half_height),
                            ]
                        )
                    )
                    painter.restore()
        elif has_comment:
            if opt.backgroundBrush.style() != Qt.BrushStyle.NoBrush:
                painter.fillRect(option.rect, opt.backgroundBrush)
            self._draw_two_line_cell(painter, opt, index)
        else:
            if run_gutter:
                brush = opt.backgroundBrush
                if brush.style() == Qt.BrushStyle.NoBrush:
                    brush = opt.palette.base()
                painter.fillRect(option.rect, brush)
            super().paint(painter, opt, index)

        if not is_selected and index.column() == 0:
            self._draw_phase_stripe(painter, option, index)
        if run_gutter:
            self._draw_period_decorations(painter, option, index, opt.fontMetrics)
