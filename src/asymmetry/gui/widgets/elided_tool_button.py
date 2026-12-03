"""A text tool button whose caption elides to fit its layout."""

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QPaintEvent
from PySide6.QtWidgets import (
    QSizePolicy,
    QStyle,
    QStyleOptionToolButton,
    QStylePainter,
    QToolButton,
    QWidget,
)

from asymmetry.gui.styles.metrics import char_width

_PREFERRED_CAPTION_CHARS = 12


class ElidedToolButton(QToolButton):
    """Keep the full button text and draw only what fits in the assigned width."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 — Qt override
        option = QStyleOptionToolButton()
        self.initStyleOption(option)
        option.text = "…"
        font = self.fontMetrics()
        content = font.size(Qt.TextFlag.TextShowMnemonic, option.text)
        content.setWidth(content.width() + 2 * font.horizontalAdvance(" "))
        option.rect.setSize(content)
        return self.style().sizeFromContents(
            QStyle.ContentsType.CT_ToolButton, option, content, self
        )

    def sizeHint(self) -> QSize:  # noqa: N802 — Qt override
        hint = super().sizeHint()
        # Leave space for the parameter name and other controls in a shared row.
        preferred = self.minimumSizeHint().width() + char_width(
            _PREFERRED_CAPTION_CHARS, self.font()
        )
        hint.setWidth(min(hint.width(), preferred))
        return hint

    def _elided_text(self) -> str:
        margin = self.style().pixelMetric(QStyle.PixelMetric.PM_ButtonMargin, None, self)
        return self.fontMetrics().elidedText(
            self.text(),
            Qt.TextElideMode.ElideRight,
            max(0, self.width() - margin),
            Qt.TextFlag.TextShowMnemonic,
        )

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 — Qt override
        option = QStyleOptionToolButton()
        self.initStyleOption(option)
        option.text = self._elided_text()
        painter = QStylePainter(self)
        painter.drawComplexControl(QStyle.ComplexControl.CC_ToolButton, option)
