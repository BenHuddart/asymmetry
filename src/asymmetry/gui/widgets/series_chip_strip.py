"""Single-row horizontally scrollable strip of compact fit-series chips.

Keeps any number of recorded series (and optional inline group/phase/joint
section markers) on one horizontal row inside the Parameters dock so long
series lists never push the axis rails or trend plots off-screen. Horizontal
scrolling is confined strictly to this strip; its minimum width is zero so it
never widens the parent inspector dock.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap, QResizeEvent, QShowEvent, QWheelEvent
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
from asymmetry.gui.utils.call_soon import call_soon

__all__ = [
    "SERIES_CHIP_MAX_CHARS",
    "SeriesChipSection",
    "SeriesChipSpec",
    "SeriesChipStrip",
    "distinct_compact_labels",
    "format_series_chip_tooltip",
]

#: Maximum displayed character width of a series chip before elision.
SERIES_CHIP_MAX_CHARS = 14

#: Compact pill geometry applied beneath the active/selected/unselected state QSS.
_CHIP_BASE_QSS = "QPushButton, QPushButton:checked { border-radius: 10px; padding: 3px 10px; }"

#: Property key storing the series id on acquisition chips for double-click open.
_SERIES_CHIP_ID_PROPERTY = "_series_chip_id"

#: Default hover gesture hint appended to every chip tooltip of a strip.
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
    run_range: str = ""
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


def format_series_chip_tooltip(
    spec: SeriesChipSpec,
    *,
    section_title: str = "",
    section_tooltip: str | None = None,
    gesture_hint: str = "",
) -> str:
    """Build the hover tooltip carrying full name, group, model, fit range, and runs."""
    lines: list[str] = []
    if spec.stale_reason:
        lines.append(spec.stale_reason)
    lines.append(spec.full_name)
    if (
        section_title
        and section_title != "Standalone"
        and section_title != spec.chip_label
        and section_title != f"Runs {spec.run_range}"
    ):
        lines.append(f"Group: {section_title}")
    if spec.model_name:
        lines.append(f"Model: {spec.model_name}")
    if spec.fit_range:
        lines.append(f"Fit range: {spec.fit_range}")
    if spec.is_acquisition:
        if spec.run_range:
            if spec.run_count > 0 and not spec.run_range.endswith(f"({spec.run_count})"):
                lines.append(f"Runs: {spec.run_range} ({spec.run_count})")
            else:
                lines.append(f"Runs: {spec.run_range}")
        elif spec.run_count > 0:
            lines.append(f"Runs: {spec.run_count}")
    elif spec.run_count > 0:
        lines.append(f"Sources: {spec.run_count}")
    if section_tooltip:
        lines.append(section_tooltip)
    if gesture_hint:
        lines.append(gesture_hint)
    return "\n".join(lines)


def _swatch_icon(color: str) -> QIcon:
    """Return a 10×10 solid colour swatch icon for phase- or group-owned chips."""
    pixmap = QPixmap(10, 10)
    pixmap.fill(QColor(color))
    return QIcon(pixmap)


def _differing_slice_start(labels: Sequence[str]) -> int:
    """Return the index where colliding *labels* diverge, snapped to a token boundary."""
    if len(set(labels)) <= 1:
        return 0
    prefix = os.path.commonprefix(list(labels))
    if not prefix:
        return 0
    min_len = min(len(lbl) for lbl in labels)
    # Prefer the separator right before the disambiguating fragment ("run · detail").
    sep = prefix.rfind(" · ")
    if sep >= 0 and sep + 3 < min_len:
        candidate = sep + 3
        if all(lbl[candidate:].strip() for lbl in labels):
            return candidate
    # Otherwise step back to the start of the token where the labels diverge so
    # numbers and words stay readable (e.g. "0.015" rather than "15").
    index = len(prefix)
    while (
        index > 0 and not labels[0][index - 1].isspace() and labels[0][index - 1] not in ("·", "_")
    ):
        index -= 1
    if 0 < index < min_len and all(lbl[index:].strip() for lbl in labels):
        return index
    return 0


def distinct_compact_labels(
    items: Sequence[tuple[str, str]], font_metrics, max_px: int
) -> dict[str, str]:
    """Elide ``(key, raw_label)`` pairs while ensuring every visible label is distinct."""
    rendered = {
        key: font_metrics.elidedText(label, Qt.TextElideMode.ElideMiddle, max_px)
        for key, label in items
    }
    buckets: dict[str, list[tuple[str, str]]] = {}
    for pair in items:
        buckets.setdefault(rendered[pair[0]], []).append(pair)

    # Reserve already-unique captions across the whole scope so disambiguated
    # ordinals never collide with another item's existing text (e.g. "Cool (1)").
    used_captions: set[str] = {caption for caption, group in buckets.items() if len(group) == 1}

    for colliding in buckets.values():
        if len(colliding) < 2:
            continue
        raw_labels = [label for _, label in colliding]
        slice_start = _differing_slice_start(raw_labels)
        if slice_start > 0:
            for key, label in colliding:
                candidate = f"…{label[slice_start:]}"
                rendered[key] = font_metrics.elidedText(
                    candidate, Qt.TextElideMode.ElideRight, max_px
                )

        # Final guarantee checked against the entire scope, not only this bucket.
        still_buckets: dict[str, list[tuple[str, str]]] = {}
        for pair in colliding:
            still_buckets.setdefault(rendered[pair[0]], []).append(pair)
        for caption, dup_group in still_buckets.items():
            if len(dup_group) == 1 and caption not in used_captions:
                used_captions.add(caption)
                continue
            ordinal = 1
            for key, _ in dup_group:
                while True:
                    suffix = f" ({ordinal})"
                    suffix_px = font_metrics.horizontalAdvance(suffix)
                    base_px = max(0, max_px - suffix_px)
                    base = font_metrics.elidedText(
                        rendered[key], Qt.TextElideMode.ElideRight, base_px
                    )
                    candidate = f"{base}{suffix}"
                    ordinal += 1
                    if candidate not in used_captions:
                        rendered[key] = candidate
                        used_captions.add(candidate)
                        break
    return rendered


class SeriesChipStrip(QScrollArea):
    """Horizontally scrollable single-row rail of series chips and inline sections."""

    chip_clicked = Signal(str)
    chip_double_clicked = Signal(str)
    chip_context_menu_requested = Signal(str, object, QPoint)

    def __init__(
        self, parent: QWidget | None = None, *, gesture_hint: str = _CHIP_GESTURE_HINT
    ) -> None:
        super().__init__(parent)
        self._gesture_hint = gesture_hint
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
        self._buttons_view: Mapping[str, QPushButton] = MappingProxyType(self._buttons)
        self._chip_meta: dict[str, tuple[SeriesChipSpec, str, tuple[str, str | None]]] = {}
        self._section_headers: list[QWidget] = []
        self._has_overflow = False
        self._active_id: str | None = None
        self._pending_reveal_id: str | None = None
        self.horizontalScrollBar().rangeChanged.connect(self._on_scroll_range_changed)

    def buttons(self) -> Mapping[str, QPushButton]:
        """Return a live read-only ``{series_id: QPushButton}`` view of the strip."""
        return self._buttons_view

    def chip_captions(self) -> dict[str, str]:
        """Return clean assigned chip captions (without stale warning glyphs) by series id."""
        return {sid: caption for sid, (_spec, caption, _meta) in self._chip_meta.items()}

    def chip_meta(
        self, series_id: str
    ) -> tuple[SeriesChipSpec, str, tuple[str, str | None]] | None:
        """Return ``(spec, caption, (section_title, section_tooltip))`` for a rendered chip."""
        return self._chip_meta.get(series_id)

    def section_headers(self) -> list[QWidget]:
        """Return the inline section header widgets rendered in the current strip."""
        return list(self._section_headers)

    @staticmethod
    def _section_shows_header(
        section: SeriesChipSection, populated: Sequence[SeriesChipSection]
    ) -> bool:
        """Show an inline header only for multi-chip sections (except a lone bare Standalone)."""
        if len(section.chips) < 2:
            return False
        return not (
            len(populated) == 1
            and section.color is None
            and section.title == "Standalone"
            and not section.tooltip
        )

    def set_sections(self, sections: Sequence[SeriesChipSection]) -> None:
        """Rebuild the single horizontal row for *sections*."""
        clear_layout(self._content_layout)
        self._buttons.clear()
        self._chip_meta.clear()
        self._section_headers = []
        self._active_id = None
        self._pending_reveal_id = None

        populated = [section for section in sections if section.chips]
        headed_flags = [self._section_shows_header(section, populated) for section in populated]
        strip_metrics = self.fontMetrics()
        max_px = metrics.char_width(SERIES_CHIP_MAX_CHARS, self.font())

        # All unheaded chips (collapsed 1-chip sections and bare Standalone) share
        # the flat strip without section headers, so post-elision distinctness runs
        # across all of them together rather than per 1-chip section.
        unheaded_specs = [
            spec
            for section, headed in zip(populated, headed_flags, strict=True)
            if not headed
            for spec in section.chips
        ]
        unheaded_captions = (
            distinct_compact_labels(
                [(spec.series_id, spec.chip_label) for spec in unheaded_specs],
                strip_metrics,
                max_px,
            )
            if unheaded_specs
            else {}
        )

        prev_was_headed = False
        for index, (section, headed) in enumerate(zip(populated, headed_flags, strict=True)):
            if index > 0 and (headed or prev_was_headed):
                self._content_layout.addWidget(self._build_section_divider())
            if headed:
                header = self._build_section_header(section)
                self._content_layout.addWidget(header)
                self._section_headers.append(header)
                captions = distinct_compact_labels(
                    [(spec.series_id, spec.chip_label) for spec in section.chips],
                    strip_metrics,
                    max_px,
                )
                for spec in section.chips:
                    caption = captions[spec.series_id]
                    button = self._build_chip(spec, caption)
                    self._content_layout.addWidget(button)
                    self._buttons[spec.series_id] = button
                    self._chip_meta[spec.series_id] = (
                        spec,
                        caption,
                        (section.title, section.tooltip),
                    )
            else:
                for spec in section.chips:
                    swatch_color = (
                        spec.phase_color if spec.phase_color is not None else section.color
                    )
                    caption = unheaded_captions[spec.series_id]
                    button = self._build_chip(
                        spec,
                        caption,
                        swatch_color=swatch_color,
                        section_title=section.title,
                        section_tooltip=section.tooltip,
                    )
                    self._content_layout.addWidget(button)
                    self._buttons[spec.series_id] = button
                    self._chip_meta[spec.series_id] = (
                        spec,
                        caption,
                        (section.title, section.tooltip),
                    )
            prev_was_headed = headed

        self._content_layout.addStretch(1)
        self._content_layout.activate()
        self.setVisible(bool(self._buttons))
        self._sync_overflow_height(force=True)

    def set_selection(self, active_id: str | None, selected_ids: set[str]) -> None:
        """Apply active / selected / unselected styling; reveal only when active changes."""
        active_changed = active_id != self._active_id
        self._active_id = active_id
        for series_id, button in self._buttons.items():
            if series_id == active_id:
                state = "active"
            elif series_id in selected_ids:
                state = "selected"
            else:
                state = "unselected"
            style_group_state_button(button, state, base=_CHIP_BASE_QSS, palette="red")
        if active_id is not None and active_changed:
            self.ensure_chip_visible(active_id)

    def ensure_chip_visible(self, series_id: str) -> None:
        """Scroll horizontally so the chip for *series_id* is visible after layout settles."""
        if series_id not in self._buttons:
            return
        self._pending_reveal_id = series_id
        self._try_reveal_pending()
        if self._pending_reveal_id is not None:
            call_soon(self, self._flush_pending_reveal)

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

    def _try_reveal_pending(self) -> None:
        if self._pending_reveal_id is None:
            return
        button = self._buttons.get(self._pending_reveal_id)
        if button is None:
            self._pending_reveal_id = None
            return
        if not self.isVisible() or self.viewport().width() <= 0:
            return
        self._content_layout.activate()
        self._content.adjustSize()
        self._sync_overflow_height()
        if button.width() <= 0:
            return
        if self._has_overflow and self.horizontalScrollBar().maximum() <= 0:
            return
        self.ensureWidgetVisible(button, 12, 0)
        vp = self.viewport()
        tl = button.mapTo(vp, button.rect().topLeft())
        br = button.mapTo(vp, button.rect().bottomRight())
        fits = (tl.x() >= 0 and br.x() <= vp.rect().right()) or button.width() > vp.width()
        if fits and self._content.width() >= self._content_layout.sizeHint().width():
            self._pending_reveal_id = None

    def _flush_pending_reveal(self) -> None:
        self._try_reveal_pending()

    def _on_scroll_range_changed(self, _minimum: int, _maximum: int) -> None:
        self._sync_overflow_height()
        self._try_reveal_pending()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 — Qt override
        # Width 0 guarantees the chip strip never pushes the dock wider; the
        # strip scrolls horizontally inside whatever width the dock grants it.
        return QSize(0, self._strip_height())

    def sizeHint(self) -> QSize:  # noqa: N802 — Qt override
        return QSize(metrics.char_width(24, self.font()), self._strip_height())

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 — Qt override
        super().showEvent(event)
        self._sync_overflow_height()
        if self._pending_reveal_id is not None:
            self._try_reveal_pending()
            if self._pending_reveal_id is not None:
                call_soon(self, self._flush_pending_reveal)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 — Qt override
        super().resizeEvent(event)
        self._sync_overflow_height()
        self._try_reveal_pending()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 — Qt override
        bar = self.horizontalScrollBar()
        if bar.maximum() > 0:
            self._pending_reveal_id = None
            pixel = event.pixelDelta()
            pixel_step = pixel.x() or pixel.y()
            if pixel_step != 0:
                bar.setValue(bar.value() - pixel_step)
                event.accept()
                return
            angle = event.angleDelta()
            angle_step = angle.x() or angle.y()
            if angle_step != 0:
                bar.setValue(bar.value() - angle_step // 2)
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

    def _build_chip(
        self,
        spec: SeriesChipSpec,
        pill_text: str,
        *,
        swatch_color: str | None = None,
        section_title: str = "",
        section_tooltip: str | None = None,
    ) -> QPushButton:
        button = QPushButton(f"{pill_text} ⚠" if spec.stale_reason else pill_text, self._content)
        button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        color = swatch_color if swatch_color is not None else spec.phase_color
        if color is not None:
            button.setIcon(_swatch_icon(color))
            button.setIconSize(QSize(10, 10))
        button.setToolTip(
            format_series_chip_tooltip(
                spec,
                section_title=section_title,
                section_tooltip=section_tooltip,
                gesture_hint=self._gesture_hint,
            )
        )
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
