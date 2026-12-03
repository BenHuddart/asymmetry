"""The saved Single fits available on the currently bound record."""

from __future__ import annotations

from dataclasses import dataclass

from asymmetry.core.representation.base import FitSlot

from .result_readout import fit_statistic_text, saved_fit_result_summary


@dataclass(frozen=True)
class SavedFitEntry:
    """One saved fit on the bound run, as the Saved fits row lists it."""

    fit_id: str
    name: str
    detail: str
    identity: str
    slot: FitSlot
    stale_reason: str = ""


@dataclass(frozen=True)
class SavedFitCatalogue:
    """The bound run's saved fits and the open one, as the host answers them."""

    entries: tuple[SavedFitEntry, ...] = ()
    open_id: str | None = None

    def open_entry(self) -> SavedFitEntry | None:
        return next((entry for entry in self.entries if entry.fit_id == self.open_id), None)

    def applicable_slot(self) -> FitSlot | None:
        """Return the open fit if its observations match the current record."""
        entry = self.open_entry()
        return entry.slot if entry is not None and not entry.stale_reason else None

    def statistic_text(self) -> str:
        """Render the open fit's applicable statistic for the status bar."""
        slot = self.applicable_slot()
        summary = saved_fit_result_summary(slot) if slot is not None else None
        return fit_statistic_text(summary, ".2f", separator=" = ") if summary is not None else ""
