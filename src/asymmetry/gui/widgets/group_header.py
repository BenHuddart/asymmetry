"""Group and phase header rows, painted across the visible width of the run table.

A header belongs to no column: its name runs past the pinned Run column, and its
summary stays at the visible right edge however far the columns are scrolled. One
layout places the parts for painting and for hit-testing, so that a click lands
on what is drawn.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import QTableWidget

from asymmetry.gui.styles import tokens
from asymmetry.gui.styles.typography import footer_font

#: Item-data role on a header row's Run item carrying its :class:`GroupHeader`.
GROUP_HEADER_ROLE = Qt.ItemDataRole.UserRole + 4
#: Width of the stripe marking a phase, on its header and its member rows.
PHASE_STRIPE_WIDTH = 4
#: Width of the collapse arrow's hit area, beyond the header's indent.
_CHEVRON_WIDTH = 20
_INFO_WIDTH = 20
_PADDING = 4
_GAP = 12
_INFO_GLYPH = "ⓘ"


@dataclass(frozen=True)
class GroupHeader:
    """What a header row says."""

    name: str
    #: The indent and the collapse arrow ahead of the name.
    lead: str
    count: str
    span: str = ""
    has_info: bool = False
    is_auto: bool = False
    #: Identity colour of a phase; ``None`` for a group.
    phase_color: str | None = None

    @property
    def label(self) -> str:
        return f"{self.lead} {self.name}"

    @property
    def tooltip(self) -> str:
        """The whole header, for when the row is too narrow to show it."""
        return f"{self.name}\n{', '.join(filter(None, (self.count, self.span)))}"


@dataclass(frozen=True)
class HeaderLayout:
    """Where each part of a header sits; a part that is not shown has a null rect.

    ``label`` is all the room the name may use, up to the part on its right.
    """

    chevron: QRect
    label: QRect
    span: QRect
    count: QRect
    info: QRect


def header_layout(header: GroupHeader, row: QRect, font: QFont) -> HeaderLayout:
    """Place *header* in *row*: the range gives way first, then the end of the name."""
    label_metrics, summary_metrics = QFontMetrics(_bold(font)), QFontMetrics(footer_font())
    indent = header.label[: len(header.label) - len(header.label.lstrip())]

    def strip(left: int, right: int) -> QRect:
        return QRect(left, row.top(), max(0, right - left), row.height())

    left, right = row.left() + _PADDING, row.left() + row.width()
    info = strip(right - _INFO_WIDTH, right) if header.has_info else QRect()
    right -= _INFO_WIDTH if header.has_info else _PADDING
    count = strip(right - summary_metrics.horizontalAdvance(header.count), right)
    label_right = left + label_metrics.horizontalAdvance(header.label)
    span_right = count.left() - _GAP
    span_left = span_right - summary_metrics.horizontalAdvance(header.span)
    shows_span = bool(header.span) and label_right + _GAP <= span_left
    span = strip(span_left, span_right) if shows_span else QRect()
    return HeaderLayout(
        chevron=strip(
            row.left(),
            row.left() + label_metrics.horizontalAdvance(indent) + _CHEVRON_WIDTH,
        ),
        label=strip(left, span_left - _GAP if shows_span else span_right),
        span=span,
        count=count,
        info=info,
    )


def _bold(font: QFont) -> QFont:
    bold = QFont(font)
    bold.setBold(True)
    return bold


def _background(header: GroupHeader, *, selected: bool, current: bool) -> QColor:
    if selected and header.is_auto:
        name = tokens.AUTO_GROUP_HEADER_FOCUS_BG if current else tokens.AUTO_GROUP_HEADER_SEL_BG
    elif selected:
        name = tokens.GROUP_HEADER_FOCUS_BG if current else tokens.GROUP_HEADER_SEL_BG
    elif header.phase_color is not None:
        name = tokens.GROUP_MEMBER_BG
    else:
        name = tokens.AUTO_GROUP_HEADER_BG if header.is_auto else tokens.GROUP_HEADER_BG
    return QColor(name)


def paint_group_header(table: QTableWidget, painter: QPainter, row: int, rect: QRect) -> None:
    """Paint *row* over *rect* if it is a header; leave every other row alone."""
    item = table.item(row, 0)
    header = item.data(GROUP_HEADER_ROLE)
    if header is None:
        return
    selected, current = item.isSelected(), row == table.currentRow()
    layout = header_layout(header, rect, table.font())
    align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter

    painter.save()
    painter.fillRect(rect, _background(header, selected=selected, current=current))
    if header.phase_color is not None and not selected:
        stripe = QRect(rect.left(), rect.top(), PHASE_STRIPE_WIDTH, rect.height())
        painter.fillRect(stripe, QColor(header.phase_color))

    on_dark = selected and current
    painter.setFont(_bold(table.font()))
    painter.setPen(QColor(tokens.WHITE if on_dark else header.phase_color or tokens.TEXT))
    name = painter.fontMetrics().elidedText(
        header.label, Qt.TextElideMode.ElideRight, layout.label.width()
    )
    painter.drawText(layout.label, align, name)

    painter.setFont(footer_font())
    painter.setPen(QColor(tokens.WHITE if on_dark else tokens.TEXT_MUTED))
    painter.drawText(layout.count, align, header.count)
    if not layout.span.isNull():
        painter.drawText(layout.span, align, header.span)
    if not layout.info.isNull():
        painter.drawText(layout.info, Qt.AlignmentFlag.AlignCenter, _INFO_GLYPH)
    painter.restore()
