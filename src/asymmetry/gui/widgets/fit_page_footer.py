"""The fit pages' footer: run actions, progress and how the last fit went."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from asymmetry.gui.styles.fonts import mono_font
from asymmetry.gui.styles.typography import SIZE_NUMERIC, status_font
from asymmetry.gui.styles.widgets import VERDICT_CHIP_OBJECT_NAME, verdict_chip_qss
from asymmetry.gui.widgets.action_footer import ActionFooter
from asymmetry.gui.widgets.fit_results_card import TONE_COLOURS, FitResultsCard
from asymmetry.gui.widgets.fit_run_controls import FitRunControls

#: Card tags with nothing to add: no fit has run, or the progress row says so.
_QUIET_TAGS = frozenset({"No fit yet", "Fitting"})
#: Card tags the verdict chip already covers while it is shown.
_VERDICT_TAGS = frozenset({"Fit ✓", "Fit ⚠", "Batch ✓", "Batch ⚠", "Recorded"})


class OutcomeChip(QLabel):
    """How many of a series' members converged, at a glance ("3 ✓ 1 ⚠")."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName(VERDICT_CHIP_OBJECT_NAME)
        self.setFont(mono_font(SIZE_NUMERIC))
        self.hide()

    def set_tally(self, noun: str, *, clean: int, converged: int, total: int) -> None:
        """Count the *clean* members (converged without flags) against the rest."""
        warned = total - clean
        sentence = f"{clean} converged without flags"
        if converged > clean:
            sentence += f", {converged - clean} flagged"
        if converged < total:
            sentence += f", {total - converged} failed"
        self.setText(f"{clean} ✓" + (f" {warned} ⚠" if warned else ""))
        self.setToolTip(f"{total} {noun}: {sentence}")
        self.setStyleSheet(
            verdict_chip_qss(TONE_COLOURS["warn" if warned else "ok"], widget="QLabel")
        )


class FitPageFooter(ActionFooter):
    """Keep a fit page's run controls and verdict in view while the page scrolls.

    ``verdict`` is the page's own statistics chip. ``card_status`` repeats the
    results card's tag when that chip does not already say it, so an error or a
    stale fit shows without scrolling to the card.
    """

    def __init__(
        self,
        controls: FitRunControls,
        buttons: Sequence[QPushButton],
        *,
        verdict: QWidget,
        card: FitResultsCard,
    ) -> None:
        super().__init__()
        self._verdict = verdict
        self._card = card
        self.card_status = QPushButton()
        self.card_status.setObjectName(VERDICT_CHIP_OBJECT_NAME)
        self.card_status.setFlat(True)
        self.card_status.setFont(status_font())
        self.card_status.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_compact_row(*buttons, verdict, self.card_status)

        progress = QWidget()
        progress_layout = QHBoxLayout(progress)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        controls.progress_label.setFont(status_font())
        controls.progress_label.setWordWrap(False)
        controls.progress_bar.setTextVisible(False)
        progress_layout.addWidget(controls.progress_label)
        progress_layout.addWidget(controls.progress_bar, 1)
        self.add_widget(progress)
        controls.finish_progress()

        card.outcome_changed.connect(self._show_card_status)
        self._show_card_status(card.tag_text(), "neutral", "")

    def set_verdict_visible(self, visible: bool) -> None:
        """Show or hide the page's statistics chip, and the tag it stands in for."""
        self._verdict.setVisible(visible)
        self._sync_card_status()

    def _show_card_status(self, tag: str, tone: str, reason: str) -> None:
        self.card_status.setText(tag)
        self.card_status.setToolTip(reason)
        self.card_status.setStyleSheet(verdict_chip_qss(TONE_COLOURS[tone]))
        self._sync_card_status()

    def _sync_card_status(self) -> None:
        tag = self._card.tag_text()
        covered = tag in _VERDICT_TAGS and not self._verdict.isHidden()
        self.card_status.setVisible(tag not in _QUIET_TAGS and not covered)
