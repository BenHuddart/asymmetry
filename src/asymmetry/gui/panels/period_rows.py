"""Which Data Browser runs show their two periods as rows of their own.

Red and Green rows draw ordinary datasets, each bound to one period of the run it
was cut from. A row nests under that run while the run is loaded, and stands as a
row of its own otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Container, Iterable, Iterator, Mapping
from typing import NamedTuple

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.io.period_entries import PeriodSelection, period_entry
from asymmetry.core.io.periods import (
    encode_period_run_number,
    held_period_count,
    reference_mapping_requires_replay,
)


class PeriodRequest(NamedTuple):
    """One period to cut from a loaded run, and the run number it will hold."""

    parent: MuonDataset
    period: int
    run_number: int

    @property
    def holds_encoded_number(self) -> bool:
        return self.run_number == encode_period_run_number(self.parent.run_number, self.period)


#: Reduces requested periods with their runs' settings; ``None`` when cancelled.
PeriodEntryBuilder = Callable[[list[PeriodRequest]], list[MuonDataset] | None]


def cut_periods(requests: list[PeriodRequest]) -> list[MuonDataset]:
    """Cut periods without applying grouping corrections, for a standalone browser."""
    return [period_entry(*request) for request in requests]


class PeriodRows:
    """Expansion state over the browser's live datasets, keyed by run number."""

    def __init__(self, datasets: Mapping[int, MuonDataset], combined: Container[int]) -> None:
        self._datasets = datasets
        self._combined = combined
        self.expanded: set[int] = set()

    def expandable(self, run_number: int) -> bool:
        """Whether a loaded run holds Red and Green; combinations keep one row."""
        dataset = self._datasets.get(run_number)
        return (
            dataset is not None
            and dataset.run is not None
            and run_number not in self._combined
            and held_period_count(dataset.run) == 2
        )

    def parent_of(self, run_number: int) -> int | None:
        """The loaded run that a period row nests under."""
        dataset = self._datasets.get(run_number)
        selection = PeriodSelection.of(dataset.run) if dataset is not None else None
        if selection is None or not self.expandable(selection.source_run_number):
            return None
        mapping = self._datasets[selection.source_run_number].run.grouping.get("period_mapping")
        current = mapping if reference_mapping_requires_replay(mapping) else None
        return selection.source_run_number if selection.mapping == current else None

    def entries(self) -> dict[int, dict[int, int]]:
        """Run numbers of the nested rows, by parent run and then by period."""
        nested: dict[int, dict[int, int]] = {}
        for run_number, dataset in self._datasets.items():
            if (parent := self.parent_of(run_number)) is not None:
                nested.setdefault(parent, {})[dataset.run.metadata["period_number"]] = run_number
        return nested

    def shown_under(self, run_number: int, entries: dict[int, dict[int, int]]) -> list[int]:
        """The period rows drawn beneath a run, Red before Green."""
        if run_number not in self.expanded:
            return []
        return [number for _, number in sorted(entries.get(run_number, {}).items())]

    def missing(
        self, run_numbers: Iterable[int], claim_number: Callable[[int], int]
    ) -> Iterator[PeriodRequest]:
        """Requests for the periods not yet cut; *claim_number* reserves a free run number."""
        entries = self.entries()
        for run_number in run_numbers:
            for period in {1, 2} - entries.get(run_number, {}).keys():
                number = claim_number(encode_period_run_number(run_number, period))
                yield PeriodRequest(self._datasets[run_number], period, number)
