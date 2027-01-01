"""The fit pages' footer: run actions, progress and how the last fit went."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QStackedLayout, QWidget

from asymmetry.gui.styles.fonts import mono_font
from asymmetry.gui.styles.typography import SIZE_NUMERIC, status_font
from asymmetry.gui.styles.widgets import VERDICT_CHIP_OBJECT_NAME, verdict_chip_qss
from asymmetry.gui.widgets.action_footer import ActionFooter
from asymmetry.gui.widgets.fit_results_card import TONE_COLOURS, FitResultsCard
from asymmetry.gui.widgets.fit_run_controls import FitRunControls

#: Card tags with nothing to add: no fit has run, or the progress row says so.
_QUIET_TAGS = frozenset({"No fit yet", "Fitting"})
#: Card tags that only report the recorded fit on show.
_RECORDED_TAGS = frozenset({"Fit ✓", "Batch ✓", "Batch ⚠", "Recorded"})


class OutcomeChip(QLabel):
    """How a series' members fared, at a glance ("3 ✓ 1 ⚠ 2 ✗")."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName(VERDICT_CHIP_OBJECT_NAME)
        self.setFont(mono_font(SIZE_NUMERIC))
        self.hide()

    def set_tally(self, noun: str, *, clean: int, converged: int, total: int) -> None:
        """Count the *clean* members (converged without flags), the flagged and the failed."""
        flagged, failed = converged - clean, total - converged
        sentence = f"{clean} converged without flags"
        text = f"{clean} ✓"
        if flagged:
            sentence += f", {flagged} flagged"
            text += f" {flagged} ⚠"
        if failed:
            sentence += f", {failed} failed"
            text += f" {failed} ✗"
        self.setText(text)
        self.setToolTip(f"{total} {noun}: {sentence}")
        self.setStyleSheet(
            verdict_chip_qss(TONE_COLOURS["ok" if clean == total else "warn"], widget="QLabel")
        )


class FitPageFooter(ActionFooter):
    """Keep a fit page's run controls and verdict in view while the page scrolls.

    ``verdict`` is the page's own statistics chip. ``card_status`` repeats the
    results card's tag when that chip does not already say it, so an error or a
    stale fit shows without scrolling to the card. ``setup_status`` stands in for
    the verdict when the page no longer describes the fit it came from.
    """

    #: A status chip was pressed: show the results card.
    results_requested = Signal()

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
        self._has_verdict = False
        self._card = card
        self.card_status = QPushButton()
        self.card_status.clicked.connect(self.results_requested)
        self._setup_moved_on = False
        self.setup_status = QPushButton("Edited")
        self.setup_status.setStyleSheet(verdict_chip_qss(TONE_COLOURS["warn"]))
        self.setup_status.clicked.connect(self._open_outdated_verdict)
        for chip in (self.card_status, self.setup_status):
            chip.setObjectName(VERDICT_CHIP_OBJECT_NAME)
            chip.setFont(status_font())
            chip.setFlat(True)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
        # One slot, as large as the larger chip: an edit that swaps them never
        # rewraps the row and moves the run button from under the pointer.
        self._verdict_slot = QWidget()
        self._verdict_stack = QStackedLayout(self._verdict_slot)
        self._verdict_stack.addWidget(verdict)
        self._verdict_stack.addWidget(self.setup_status)
        self.add_compact_row(*buttons, self._verdict_slot, self.card_status)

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
        self._has_verdict = visible
        self._sync_chips()

    def set_setup_status(self, tag: str, reason: str) -> None:
        """Mark the verdict as belonging to another setup, or clear that with ``""``."""
        self._setup_moved_on = bool(tag)
        self.setup_status.setText(tag or "Edited")
        self.setup_status.setToolTip(reason)
        self._sync_chips()

    def _show_card_status(self, tag: str, tone: str, reason: str) -> None:
        self.card_status.setText(tag)
        self.card_status.setToolTip(reason)
        self.card_status.setStyleSheet(verdict_chip_qss(TONE_COLOURS[tone]))
        self._sync_chips()

    def _open_outdated_verdict(self) -> None:
        """Do what the chip this one stands in for would have done."""
        if self._has_verdict and isinstance(self._verdict, QPushButton):
            self._verdict.click()
        else:
            self.results_requested.emit()

    def _sync_chips(self) -> None:
        tag = self._card.tag_text()
        recorded = tag in _RECORDED_TAGS
        reports_fit = self._has_verdict or recorded or tag == "Fit ⚠"
        outdated = self._setup_moved_on and reports_fit
        self._verdict_stack.setCurrentWidget(self.setup_status if outdated else self._verdict)
        self.setup_status.setVisible(outdated)
        self._verdict.setVisible(self._has_verdict and not outdated)
        self._verdict_slot.setVisible(outdated or self._has_verdict)
        # A tally counts its own warnings; any other chip may belong to another
        # fit than the card, so there only a recorded fit's tag is redundant.
        tally = isinstance(self._verdict, OutcomeChip)
        covered = outdated or self._has_verdict
        repeated = covered and (recorded or (tally and self._has_verdict))
        self.card_status.setVisible(tag not in _QUIET_TAGS and not repeated)
