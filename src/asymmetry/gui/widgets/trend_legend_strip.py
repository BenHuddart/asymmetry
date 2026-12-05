"""Compact Qt legend strip for multi-series and multi-parameter trend plots.

Placed above the trend plot area in :class:`FitParametersPanel` so legends never
compete with plotted axes at default inspector width, never trigger matplotlib
``constrained_layout`` collapse warnings, and never widen the dock.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from matplotlib.colors import to_hex
from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QPainter,
    QPaintEvent,
    QPolygonF,
    QResizeEvent,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from asymmetry.gui.styles import metrics, tokens
from asymmetry.gui.styles.typography import legend_font
from asymmetry.gui.styles.widgets import clear_layout
from asymmetry.gui.widgets.flow_layout import FlowLayout
from asymmetry.gui.widgets.series_chip_strip import (
    SeriesChipSpec,
    distinct_compact_labels,
    format_series_chip_tooltip,
)

__all__ = [
    "LEGEND_PARAM_MAX_CHARS",
    "LEGEND_SERIES_MAX_CHARS",
    "OVERLAY_MARKERS",
    "TrendLegendParamEntry",
    "TrendLegendSeriesEntry",
    "TrendLegendStrip",
    "format_legend_series_labels",
    "resolve_legend_color",
]

#: Shared marker cycle for multi-parameter Overlay traces and legend swatches.
OVERLAY_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")

#: Maximum displayed character width of a series base label before `` (active)``.
LEGEND_SERIES_MAX_CHARS = 16

#: Maximum displayed character width of a parameter label/lens in the legend.
LEGEND_PARAM_MAX_CHARS = 20

#: Suffix marking the active series in multi-series legends.
_ACTIVE_SUFFIX = " (active)"

#: Fixed logical size (px) of each vector-painted marker swatch.
_SWATCH_SIZE = 10

#: Maximum wrapped rows shown before the strip scrolls vertically.
_MAX_VISIBLE_ROWS = 3

#: Strip padding and inter-item spacing (px).
_CONTENT_MARGIN_X = 6
_CONTENT_MARGIN_Y = 4
_GROUP_GAP = 4
_FLOW_H_SPACING = 10
_FLOW_V_SPACING = 2
_ITEM_SPACING = 4
#: Extra horizontal slack (px) for QLabel side bearings beyond horizontalAdvance.
_LABEL_SLACK_PX = 2


@dataclass(frozen=True)
class TrendLegendSeriesEntry:
    """One series swatch and label in :class:`TrendLegendStrip`."""

    series_id: str
    label: str
    full_name: str
    color: str
    is_active: bool = False
    tooltip: str = ""

    @classmethod
    def from_series(
        cls,
        *,
        series_id: str,
        fallback_name: str,
        color: str,
        is_active: bool,
        chip_spec: SeriesChipSpec | None = None,
        chip_caption: str | None = None,
        section_meta: tuple[str, str | None] = ("", None),
        chip_meta: tuple[SeriesChipSpec, str, tuple[str, str | None]] | None = None,
    ) -> TrendLegendSeriesEntry:
        """Build a legend entry from *chip_meta* or *chip_spec* when available."""
        if chip_meta is not None:
            chip_spec, chip_caption, section_meta = chip_meta
        if chip_spec is None:
            name = chip_caption or fallback_name or "Series"
            full = fallback_name or name
            return cls(
                series_id=series_id,
                label=name,
                full_name=full,
                color=color,
                is_active=is_active,
                tooltip=full,
            )
        section_title, section_tooltip = section_meta
        return cls(
            series_id=chip_spec.series_id,
            label=chip_caption or chip_spec.chip_label or chip_spec.full_name or "Series",
            full_name=chip_spec.full_name or chip_spec.chip_label or "Series",
            color=color,
            is_active=is_active,
            tooltip=format_series_chip_tooltip(
                chip_spec,
                section_title=section_title,
                section_tooltip=section_tooltip,
                include_gesture_hint=False,
            ),
        )


@dataclass(frozen=True)
class TrendLegendParamEntry:
    """One parameter swatch/shape and label in :class:`TrendLegendStrip`."""

    param_name: str
    label: str
    color: str | None = None
    marker: str = "o"
    tooltip: str = ""


def resolve_legend_color(color: str | None) -> QColor:
    """Resolve a matplotlib colour spec (including ``C0``..``C9``) to a ``QColor``.

    ``None`` resolves to the neutral dark token used for factored parameter shapes.
    """
    if color is None:
        return QColor(tokens.TEXT)
    return QColor(to_hex(color))


def format_legend_series_labels(
    entries: Sequence[TrendLegendSeriesEntry],
    font_metrics: QFontMetrics,
    max_base_px: int,
) -> dict[str, str]:
    """Return compact, guaranteed-distinct legend text for every overlaid series.

    Already-distinct assigned chip captions are preserved verbatim so subset
    overlays never reassign chip ordinals. Remaining cross-section collisions
    promote to ``full_name`` when those differ before falling back to ordinals,
    and base names elide before appending `` (active)`` so the tag is never
    clipped off.
    """
    if not entries:
        return {}

    by_label: dict[str, list[TrendLegendSeriesEntry]] = {}
    for entry in entries:
        by_label.setdefault(entry.label, []).append(entry)

    raw_items: list[tuple[str, str]] = []
    for entry in entries:
        group = by_label[entry.label]
        use_full = len(group) > 1 and len({e.full_name for e in group}) > 1
        raw_items.append((entry.series_id, entry.full_name if use_full else entry.label))

    base_captions = distinct_compact_labels(raw_items, font_metrics, max_base_px)
    final: dict[str, str] = {}
    used: set[str] = {base_captions[entry.series_id] for entry in entries if not entry.is_active}
    for entry in entries:
        base = base_captions[entry.series_id]
        if not entry.is_active:
            final[entry.series_id] = base
            continue
        candidate = f"{base}{_ACTIVE_SUFFIX}"
        ordinal = 1
        while candidate in used:
            tag = f" ({ordinal})"
            base_elided = font_metrics.elidedText(
                base,
                Qt.TextElideMode.ElideMiddle,
                max(0, max_base_px - font_metrics.horizontalAdvance(tag)),
            )
            candidate = f"{base_elided}{tag}{_ACTIVE_SUFFIX}"
            ordinal += 1
        final[entry.series_id] = candidate
        used.add(candidate)
    return final


def _marker_polygon(marker: str, cx: float, cy: float, radius: float) -> QPolygonF:
    """Return a centred polygon for any non-circular marker in :data:`OVERLAY_MARKERS`."""
    r = radius
    if marker == "s":
        s = 0.85 * r
        return QPolygonF(
            [
                QPointF(cx - s, cy - s),
                QPointF(cx + s, cy - s),
                QPointF(cx + s, cy + s),
                QPointF(cx - s, cy + s),
            ]
        )
    if marker == "^":
        return QPolygonF(
            [QPointF(cx, cy - r), QPointF(cx + r, cy + 0.85 * r), QPointF(cx - r, cy + 0.85 * r)]
        )
    if marker == "v":
        return QPolygonF(
            [QPointF(cx, cy + r), QPointF(cx + r, cy - 0.85 * r), QPointF(cx - r, cy - 0.85 * r)]
        )
    if marker == "D":
        return QPolygonF(
            [QPointF(cx, cy - r), QPointF(cx + r, cy), QPointF(cx, cy + r), QPointF(cx - r, cy)]
        )
    if marker in ("P", "X"):
        w = 0.34 * r
        pts = [
            (-w, -r),
            (w, -r),
            (w, -w),
            (r, -w),
            (r, w),
            (w, w),
            (w, r),
            (-w, r),
            (-w, w),
            (-r, w),
            (-r, -w),
            (-w, -w),
        ]
        if marker == "X":
            c = math.sqrt(0.5)
            pts = [(x * c - y * c, x * c + y * c) for x, y in pts]
        return QPolygonF([QPointF(cx + x, cy + y) for x, y in pts])
    if marker == "*":
        outer = 1.08 * r
        inner = 0.45 * r
        vertices: list[QPointF] = []
        for idx in range(10):
            angle = -math.pi / 2.0 + idx * math.pi / 5.0
            rad = outer if idx % 2 == 0 else inner
            vertices.append(QPointF(cx + rad * math.cos(angle), cy + rad * math.sin(angle)))
        return QPolygonF(vertices)
    raise ValueError(f"Unsupported legend marker {marker!r}")


class _MarkerSwatch(QWidget):
    """Crisp vector-painted swatch rendering one marker from :data:`OVERLAY_MARKERS`."""

    def __init__(self, color: QColor, marker: str = "o", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        if marker not in OVERLAY_MARKERS:
            raise ValueError(f"Unsupported legend marker {marker!r}")
        self._color = QColor(color)
        self._marker = marker
        self.setFixedSize(_SWATCH_SIZE, _SWATCH_SIZE)

    @property
    def color(self) -> QColor:
        return QColor(self._color)

    @property
    def marker(self) -> str:
        return self._marker

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802 — Qt override
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(self._color))
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        radius = min(self.width(), self.height()) * 0.42
        if self._marker == "o":
            painter.drawEllipse(QPointF(cx, cy), radius, radius)
        else:
            painter.drawPolygon(_marker_polygon(self._marker, cx, cy, radius))
        painter.end()


class _LegendItem(QWidget):
    """One compact swatch + plain-text pair inside :class:`TrendLegendStrip`."""

    def __init__(
        self,
        key: str,
        text: str,
        color: QColor,
        *,
        marker: str = "o",
        font: QFont,
        tooltip: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._key = key
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(_ITEM_SPACING)
        self._swatch = _MarkerSwatch(color, marker, self)
        self._label = QLabel(text, self)
        self._label.setTextFormat(Qt.TextFormat.PlainText)
        self._label.setFont(font)
        self._label.setStyleSheet(f"color: {tokens.TEXT}; background: transparent;")
        layout.addWidget(self._swatch, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self._label, 0, Qt.AlignmentFlag.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        if tooltip:
            self.setToolTip(tooltip)
            self._swatch.setToolTip(tooltip)
            self._label.setToolTip(tooltip)
        self._label.ensurePolished()
        self.ensurePolished()

    def entry_key(self) -> str:
        return self._key

    def text(self) -> str:
        return self._label.text()

    def set_text(self, text: str) -> None:
        if self._label.text() != text:
            self._label.setText(text)
            self._label.updateGeometry()
            if (layout := self.layout()) is not None:
                layout.invalidate()
            self.updateGeometry()

    def marker(self) -> str:
        return self._swatch.marker

    def swatch_color(self) -> QColor:
        return self._swatch.color


class TrendLegendStrip(QScrollArea):
    """Compact wrapping Qt legend strip above the Parameters trend plot area."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("trendLegendStrip")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            f"QScrollArea#trendLegendStrip {{"
            f" background-color: {tokens.SURFACE_ALT};"
            f" border: 1px solid {tokens.BORDER};"
            f" border-radius: 4px;"
            f"}}"
        )

        self._item_font = legend_font()
        self._active_font = legend_font(QFont.Weight.DemiBold)

        self._content = QWidget(self)
        self._content.setObjectName("trendLegendContent")
        self._content.setStyleSheet("QWidget#trendLegendContent { background: transparent; }")
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(
            _CONTENT_MARGIN_X, _CONTENT_MARGIN_Y, _CONTENT_MARGIN_X, _CONTENT_MARGIN_Y
        )
        self._content_layout.setSpacing(_GROUP_GAP)

        self._series_group = QWidget(self._content)
        self._series_flow = FlowLayout(
            self._series_group, h_spacing=_FLOW_H_SPACING, v_spacing=_FLOW_V_SPACING
        )
        self._series_flow.setContentsMargins(0, 0, 0, 0)
        self._content_layout.addWidget(self._series_group)

        self._divider = QFrame(self._content)
        self._divider.setFixedHeight(1)
        self._divider.setStyleSheet(
            f"QFrame {{ background-color: {tokens.BORDER}; border: none; }}"
        )
        self._content_layout.addWidget(self._divider)

        self._params_group = QWidget(self._content)
        self._params_flow = FlowLayout(
            self._params_group, h_spacing=_FLOW_H_SPACING, v_spacing=_FLOW_V_SPACING
        )
        self._params_flow.setContentsMargins(0, 0, 0, 0)
        self._content_layout.addWidget(self._params_group)
        self.setWidget(self._content)

        self._series_items: list[_LegendItem] = []
        self._param_items: list[_LegendItem] = []
        self._cached_entries: (
            tuple[tuple[TrendLegendSeriesEntry, ...], tuple[TrendLegendParamEntry, ...]] | None
        ) = None
        self._applied_budgets: tuple[int, int] | None = None
        self._target_height = 0
        self.setVisible(False)

    def series_items(self) -> list[_LegendItem]:
        """Return the rendered series legend item widgets in display order."""
        return list(self._series_items)

    def param_items(self) -> list[_LegendItem]:
        """Return the rendered parameter legend item widgets in display order."""
        return list(self._param_items)

    def has_group_divider(self) -> bool:
        """Return whether both series and parameter groups are shown with a divider."""
        return not self._divider.isHidden()

    def clear(self) -> None:
        """Remove all legend items and hide the strip."""
        self._cached_entries = None
        self.set_entries((), ())

    def set_plot_legend(
        self,
        mode: str,
        series: Sequence[TrendLegendSeriesEntry],
        params: Sequence[TrendLegendParamEntry],
        *,
        has_expanded_cards: bool = True,
    ) -> None:
        """Populate or hide the strip from plot *mode*, overlaid *series*, and *params*.

        *params* carries each parameter's resolved single-series Overlay colour
        so plot and legend share one colour assignment.
        """
        if not series or not params:
            self.clear()
            return
        if mode == "Subplots":
            self.set_entries(series if len(series) > 1 and has_expanded_cards else (), ())
            return
        if len(series) > 1:
            param_entries = (
                [
                    TrendLegendParamEntry(
                        param_name=entry.param_name,
                        label=entry.label,
                        color=None,
                        marker=OVERLAY_MARKERS[idx % len(OVERLAY_MARKERS)],
                        tooltip=entry.tooltip,
                    )
                    for idx, entry in enumerate(params)
                ]
                if len(params) > 1
                else ()
            )
            self.set_entries(series, param_entries)
            return
        if len(params) >= 3:
            self.set_entries(
                (),
                [
                    TrendLegendParamEntry(
                        param_name=entry.param_name,
                        label=entry.label,
                        color=entry.color,
                        marker="o",
                        tooltip=entry.tooltip,
                    )
                    for entry in params
                ],
            )
            return
        self.clear()

    def set_entries(
        self,
        series: Sequence[TrendLegendSeriesEntry],
        params: Sequence[TrendLegendParamEntry] = (),
    ) -> None:
        """Rebuild the legend strip when *series* or *params* change."""
        series_tuple = tuple(series)
        params_tuple = tuple(params)
        if not series_tuple and not params_tuple:
            clear_layout(self._series_flow)
            clear_layout(self._params_flow)
            self._series_items = []
            self._param_items = []
            self._cached_entries = None
            self._applied_budgets = None
            self._series_group.setVisible(False)
            self._divider.setVisible(False)
            self._params_group.setVisible(False)
            self._target_height = 0
            self.setVisible(False)
            self.updateGeometry()
            return

        entries_key = (series_tuple, params_tuple)
        if entries_key == self._cached_entries:
            return

        clear_layout(self._series_flow)
        clear_layout(self._params_flow)
        self._series_items = []
        self._param_items = []
        self._cached_entries = entries_key

        budgets = self._caption_budgets(self._effective_full_width(), series_tuple)
        series_labels, param_labels = self._compute_labels(series_tuple, params_tuple, budgets)
        self._applied_budgets = budgets

        for entry in series_tuple:
            item = _LegendItem(
                entry.series_id,
                series_labels[entry.series_id],
                resolve_legend_color(entry.color),
                marker="o",
                font=self._active_font if entry.is_active else self._item_font,
                tooltip=entry.tooltip or entry.full_name,
                parent=self._series_group,
            )
            item.show()
            self._series_flow.addWidget(item)
            self._series_items.append(item)

        for idx, entry in enumerate(params_tuple):
            item = _LegendItem(
                entry.param_name,
                param_labels[str(idx)],
                resolve_legend_color(entry.color),
                marker=entry.marker,
                font=self._item_font,
                tooltip=entry.tooltip or entry.label,
                parent=self._params_group,
            )
            item.show()
            self._params_flow.addWidget(item)
            self._param_items.append(item)

        has_series = bool(self._series_items)
        has_params = bool(self._param_items)
        self._series_group.setVisible(has_series)
        self._divider.setVisible(has_series and has_params)
        self._params_group.setVisible(has_params)
        self.setVisible(True)
        self._sync_height(force=True)

    # ── Geometry and adaptive caption budgets ───────────────────────────────

    def _effective_full_width(self) -> int:
        full_w = self.contentsRect().width()
        if not self.isVisible() or full_w <= 0:
            full_w = max(self.width() - 2, metrics.char_width(34, self._item_font))
        return full_w

    def _caption_budgets(
        self, viewport_width: int, series: Sequence[TrendLegendSeriesEntry]
    ) -> tuple[int, int]:
        inner_w = max(1, viewport_width - 2 * _CONTENT_MARGIN_X)
        item_overhead = _SWATCH_SIZE + _ITEM_SPACING + _LABEL_SLACK_PX
        has_active = any(entry.is_active for entry in series)
        active_reserve = (
            QFontMetrics(self._active_font).horizontalAdvance(_ACTIVE_SUFFIX) if has_active else 0
        )
        default_series_px = metrics.char_width(LEGEND_SERIES_MAX_CHARS, self._item_font)
        default_param_px = metrics.char_width(LEGEND_PARAM_MAX_CHARS, self._item_font)
        series_budget = min(default_series_px, max(0, inner_w - item_overhead - active_reserve))
        param_budget = min(default_param_px, max(0, inner_w - item_overhead))
        return (series_budget, param_budget)

    def _compute_labels(
        self,
        series: Sequence[TrendLegendSeriesEntry],
        params: Sequence[TrendLegendParamEntry],
        budgets: tuple[int, int],
    ) -> tuple[dict[str, str], dict[str, str]]:
        series_budget, param_budget = budgets
        item_metrics = QFontMetrics(self._item_font)
        series_metrics = (
            QFontMetrics(self._active_font)
            if any(entry.is_active for entry in series)
            else item_metrics
        )
        series_labels = format_legend_series_labels(series, series_metrics, series_budget)
        param_labels = distinct_compact_labels(
            [(str(idx), entry.label) for idx, entry in enumerate(params)],
            item_metrics,
            param_budget,
        )
        return series_labels, param_labels

    def _apply_caption_budgets(self, viewport_width: int) -> None:
        if self._cached_entries is None:
            return
        series, params = self._cached_entries
        budgets = self._caption_budgets(viewport_width, series)
        if budgets == self._applied_budgets:
            return
        series_labels, param_labels = self._compute_labels(series, params, budgets)
        for item, entry in zip(self._series_items, series, strict=True):
            item.set_text(series_labels[entry.series_id])
        for idx, item in enumerate(self._param_items):
            item.set_text(param_labels[str(idx)])
        self._applied_budgets = budgets

    def _max_strip_height(self) -> int:
        fallback_h = max(QFontMetrics(self._item_font).height(), _SWATCH_SIZE)
        row_h = max(
            (item.sizeHint().height() for item in (*self._series_items, *self._param_items)),
            default=fallback_h,
        )
        rows_h = _MAX_VISIBLE_ROWS * row_h + (_MAX_VISIBLE_ROWS - 1) * _FLOW_V_SPACING
        divider_h = 1 + 2 * _GROUP_GAP if self._series_items and self._param_items else 0
        return rows_h + divider_h + 2 * _CONTENT_MARGIN_Y

    def _needed_content_height(self, viewport_width: int) -> int:
        inner_w = max(1, viewport_width - 2 * _CONTENT_MARGIN_X)
        height = 2 * _CONTENT_MARGIN_Y
        has_series = bool(self._series_items)
        has_params = bool(self._param_items)
        if has_series:
            series_h = self._series_flow.heightForWidth(inner_w)
            self._series_group.setFixedHeight(series_h)
            height += series_h
        if has_series and has_params:
            height += 1 + 2 * _GROUP_GAP
        if has_params:
            params_h = self._params_flow.heightForWidth(inner_w)
            self._params_group.setFixedHeight(params_h)
            height += params_h
        return height

    def _border_height(self) -> int:
        margins = self.contentsMargins()
        return max(2, margins.top() + margins.bottom())

    def _relayout_groups(self) -> None:
        self._series_flow.invalidate()
        self._params_flow.invalidate()
        self._content_layout.invalidate()
        self._content_layout.activate()
        self._series_flow.activate()
        self._params_flow.activate()

    def _sync_height(self, *, force: bool = False) -> None:
        if not self._series_items and not self._param_items:
            return
        # Always test wrapping at the full inner width (excluding any active
        # vertical scrollbar) so widening the strip back up hides the bar when
        # all rows fit again.
        full_w = self._effective_full_width()
        max_h = self._max_strip_height()
        sb_w = self.verticalScrollBar().sizeHint().width()
        avail_w = max(1, full_w - sb_w)
        if (
            self._cached_entries is not None
            and self._applied_budgets == self._caption_budgets(avail_w, self._cached_entries[0])
            and self._needed_content_height(full_w) > max_h
        ):
            needed_h = self._needed_content_height(avail_w)
        else:
            self._apply_caption_budgets(full_w)
            needed_h = self._needed_content_height(full_w)
            if needed_h > max_h:
                self._apply_caption_budgets(avail_w)
                needed_h = self._needed_content_height(avail_w)
        self._content.setMinimumHeight(needed_h)
        border_h = self._border_height()
        self.setMaximumHeight(max_h + border_h)
        target_h = min(needed_h, max_h) + border_h
        if force or target_h != self._target_height:
            self._target_height = target_h
            self.updateGeometry()
        self._relayout_groups()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 — Qt override
        # Width 0 guarantees the legend strip never widens the Parameters dock.
        return QSize(0, self._target_height)

    def sizeHint(self) -> QSize:  # noqa: N802 — Qt override
        return QSize(metrics.char_width(30, self._item_font), self._target_height)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 — Qt override
        super().showEvent(event)
        self._sync_height(force=True)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 — Qt override
        super().resizeEvent(event)
        self._sync_height()
