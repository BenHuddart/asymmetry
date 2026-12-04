"""Single-row horizontally scrollable strip of compact fit-series chips.

Keeps any number of recorded series (and optional inline group/phase/joint
section markers) on one horizontal row inside the Parameters dock so long
series lists never push the axis rails or trend plots off-screen. Horizontal
scrolling is confined strictly to this strip; its minimum width is zero so it
never widens the parent inspector dock.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap, QResizeEvent, QWheelEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QWidget,
)

from asymmetry.gui.styles import metrics, tokens
from asymmetry.gui.styles.widgets import (
    clear_layout,
    make_section_header,
    style_group_state_button,
)

__all__ = [
    "SERIES_CHIP_MAX_CHARS",
    "SeriesChipSection",
    "SeriesChipSpec",
    "SeriesChipStrip",
    "format_series_chip_tooltip",
]

#: Maximum displayed character width of a series chip before middle-elision.
SERIES_CHIP_MAX_CHARS = 14

#: Compact pill geometry applied beneath the active/selected/unselected state QSS.
_CHIP_BASE_QSS = "QPushButton, QPushButton:checked { border-radius: 10px; padding: 3px 10px; }"

#: Property key storing the series id on acquisition chips for double-click open.
_SERIES_CHIP_ID_PROPERTY = "_series_chip_id"

#: Hover gesture hint appended to every series chip tooltip.
_CHIP_GESTURE_HINT = (
    "Click to view this series · Shift+click to overlay it with the selected series."
)


@dataclass(frozen=True)
class SeriesChipSpec:
    """Display metadata for one series chip in :class:`SeriesChipStrip`."""

    series_id: str
    full_name: str
    chip_label: str
    model_name: str = ""
    fit_range: str = ""
    run_count: int = 0
    stale_reason: str = ""
    phase_color: str | None = None
    is_acquisition: bool = True


@dataclass(frozen=True)
class SeriesChipSection:
    """One section of chips rendered inline on the single horizontal row."""

    title: str
    color: str | None
    chips: tuple[SeriesChipSpec, ...]
    tooltip: str | None = None


def format_series_chip_tooltip(spec: SeriesChipSpec) -> str:
    """Build the hover tooltip carrying full name, model, fit range, and run count."""
    lines: list[str] = []
    if spec.stale_reason:
        lines.append(spec.stale_reason)
    lines.append(spec.full_name)
    if spec.model_name:
        lines.append(f"Model: {spec.model_name}")
    if spec.fit_range:
        lines.append(f"Fit range: {spec.fit_range}")
    if spec.run_count > 0:
        lines.append(f"Runs: {spec.run_count}")
    lines.append(_CHIP_GESTURE_HINT)
    return "\n".join(lines)


def _swatch_icon(color: str) -> QIcon:
    """Return a 10×10 solid rounded colour swatch icon for phase-owned chips."""
    pixmap = QPixmap(10, 10)
    pixmap.fill(QColor(color))
    return QIcon(pixmap)


class SeriesChipStrip(QScrollArea):
    """Horizontally scrollable single-row rail of series chips and inline sections."""

    chip_clicked = Signal(str)
    chip_double_clicked = Signal(str)
    chip_context_menu_requested = Signal(str, object, QPoint)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("seriesChipStrip")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self._content = QWidget(self)
        self._content_layout = QHBoxLayout(self._content)
        self._content_layout.setContentsMargins(0, 1, 0, 1)
        self._content_layout.setSpacing(4)
        self.setWidget(self._content)

        self._buttons: dict[str, QPushButton] = {}
        self._section_headers: list[QWidget] = []
        self._has_overflow = False
        self.horizontalScrollBar().rangeChanged.connect(self._on_scroll_range_changed)

    def buttons(self) -> dict[str, QPushButton]:
        """Return the ``{series_id: QPushButton}`` map for the current strip."""
        return dict(self._buttons)

    def section_headers(self) -> list[QWidget]:
        """Return the inline section header widgets rendered in the current strip."""
        return list(self._section_headers)

    def set_sections(self, sections: Sequence[SeriesChipSection]) -> None:
        """Rebuild the single horizontal row for *sections*."""
        clear_layout(self._content_layout)
        self._buttons = {}
        self._section_headers = []

        populated = [section for section in sections if section.chips]
        single_section = len(populated) <= 1 and all(section.color is None for section in populated)
        strip_metrics = self.fontMetrics()

        for index, section in enumerate(populated):
            if not single_section:
                if index > 0:
                    self._content_layout.addWidget(self._build_section_divider())
                header = self._build_section_header(section)
                self._content_layout.addWidget(header)
                self._section_headers.append(header)
            for spec in section.chips:
                button = self._build_chip(spec, strip_metrics)
                self._content_layout.addWidget(button)
                self._buttons[spec.series_id] = button

        self._content_layout.addStretch(1)
        self._content_layout.activate()
        self.setVisible(bool(self._buttons))
        self._sync_overflow_height(force=True)

    def set_selection(self, active_id: str | None, selected_ids: set[str]) -> None:
        """Apply active / selected / unselected styling and scroll the active chip into view."""
        for series_id, button in self._buttons.items():
            if series_id == active_id:
                state = "active"
            elif series_id in selected_ids:
                state = "selected"
            else:
                state = "unselected"
            style_group_state_button(button, state, base=_CHIP_BASE_QSS, palette="red")
        if active_id is not None:
            self.ensure_chip_visible(active_id)

    def ensure_chip_visible(self, series_id: str) -> None:
        """Scroll horizontally so the chip for *series_id* is visible."""
        button = self._buttons.get(series_id)
        if button is not None:
            self.ensureWidgetVisible(button, 12, 0)

    # ── Geometry and scrolling ──────────────────────────────────────────────

    def _strip_height(self) -> int:
        row_height = max(
            self._content_layout.sizeHint().height(),
            metrics.row_height(self.font()),
        )
        if self._has_overflow:
            bar_height = self.horizontalScrollBar().sizeHint().height()
            return row_height + bar_height + 2
        return row_height

    def _sync_overflow_height(self, *, force: bool = False) -> None:
        viewport_width = self.viewport().width()
        overflow = self.horizontalScrollBar().maximum() > 0 or (
            viewport_width > 0 and self._content.sizeHint().width() > viewport_width
        )
        if force or overflow != self._has_overflow:
            self._has_overflow = overflow
            self.updateGeometry()

    def _on_scroll_range_changed(self, _minimum: int, _maximum: int) -> None:
        self._sync_overflow_height()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 — Qt override
        # Width 0 guarantees the chip strip never pushes the dock wider; the
        # strip scrolls horizontally inside whatever width the dock grants it.
        return QSize(0, self._strip_height())

    def sizeHint(self) -> QSize:  # noqa: N802 — Qt override
        return QSize(metrics.char_width(24, self.font()), self._strip_height())

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 — Qt override
        super().resizeEvent(event)
        self._sync_overflow_height()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 — Qt override
        bar = self.horizontalScrollBar()
        if bar.maximum() > 0:
            delta = event.angleDelta().x() or event.angleDelta().y()
            if delta != 0:
                step = -delta // 2
                bar.setValue(bar.value() + step)
                event.accept()
                return
        super().wheelEvent(event)

    def eventFilter(self, watched, event: QEvent) -> bool:  # noqa: N802 — Qt override
        if event.type() == QEvent.Type.MouseButtonDblClick:
            chip_id = watched.property(_SERIES_CHIP_ID_PROPERTY)
            if chip_id:
                self.chip_double_clicked.emit(str(chip_id))
                return True
        return super().eventFilter(watched, event)

    # ── Internals ───────────────────────────────────────────────────────────

    def _build_section_divider(self) -> QFrame:
        divider = QFrame(self._content)
        divider.setFixedWidth(1)
        divider.setStyleSheet(
            f"QFrame {{ background-color: {tokens.BORDER_STRONG}; border: none; margin: 4px 0; }}"
        )
        return divider

    def _build_section_header(self, section: SeriesChipSection) -> QWidget:
        header = QWidget(self._content)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(2, 0, 2, 0)
        header_layout.setSpacing(4)
        if section.color:
            swatch = QLabel(header)
            swatch.setFixedSize(10, 10)
            swatch.setStyleSheet(f"background-color: {section.color}; border-radius: 2px;")
            header_layout.addWidget(swatch)
        label = make_section_header(section.title)
        header_layout.addWidget(label)
        if section.tooltip:
            header.setToolTip(section.tooltip)
            label.setToolTip(section.tooltip)
        return header

    def _build_chip(self, spec: SeriesChipSpec, strip_metrics) -> QPushButton:
        max_px = metrics.char_width(SERIES_CHIP_MAX_CHARS, self.font())
        pill_text = strip_metrics.elidedText(spec.chip_label, Qt.TextElideMode.ElideMiddle, max_px)
        button = QPushButton(f"{pill_text} ⚠" if spec.stale_reason else pill_text, self._content)
        button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        if spec.phase_color is not None:
            button.setIcon(_swatch_icon(spec.phase_color))
            button.setIconSize(QSize(10, 10))
        button.setToolTip(format_series_chip_tooltip(spec))
        button.setCheckable(True)
        button.clicked.connect(
            lambda _checked=False, sid=spec.series_id: self.chip_clicked.emit(sid)
        )
        button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        button.customContextMenuRequested.connect(
            lambda pos, sid=spec.series_id, btn=button: self.chip_context_menu_requested.emit(
                sid, btn, pos
            )
        )
        if spec.is_acquisition:
            button.setProperty(_SERIES_CHIP_ID_PROPERTY, spec.series_id)
            button.installEventFilter(self)
        return button
