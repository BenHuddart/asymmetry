"""Which Data Browser runs show their two periods as rows of their own.

Red and Green rows draw ordinary datasets, each bound to one period of the run it
was cut from. A row nests under that run while the run is loaded, is set aside while
a combination stands for the run, and stands as a row of its own otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import chain
from typing import NamedTuple

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.io.period_entries import (
    CUSTOM_FIELDS_METADATA_KEY,
    PeriodSelection,
    period_entry,
    recorded_run_number,
)
from asymmetry.core.io.periods import (
    encode_period_run_number,
    held_period_count,
    reference_mapping_requires_replay,
)
from asymmetry.gui.utils.run_sources import dataset_source_file, normalise_source_path


class PeriodRequest(NamedTuple):
    """One period to cut from a loaded run, and the run number it will hold."""

    parent: MuonDataset
    period: int
    run_number: int

    @property
    def holds_encoded_number(self) -> bool:
        return self.run_number == encode_period_run_number(self.parent.run_number, self.period)


class CutPeriod(NamedTuple):
    """A period row to cut again once its file has been read again."""

    source_run_number: int
    period: int
    run_number: int
    shown: bool
    custom_values: dict[str, str]


class FileUpdate(NamedTuple):
    """What the runs of one file hold that reading the file again cannot supply."""

    run_numbers: list[int]
    periods: list[CutPeriod]
    #: Custom-column values by run number; a period row's own stay in *periods*.
    custom_values: dict[int, dict[str, str]]


#: Reduces requested periods with their runs' settings; ``None`` when cancelled.
PeriodEntryBuilder = Callable[[list[PeriodRequest]], list[MuonDataset] | None]


def cut_periods(requests: list[PeriodRequest]) -> list[MuonDataset]:
    """Cut periods without applying grouping corrections, for a standalone browser."""
    return [period_entry(*request) for request in requests]


def _held_values(dataset: MuonDataset) -> dict[str, str]:
    """A copy of the custom-column values that *dataset* holds itself, by column id."""
    return dict(dataset.metadata.get(CUSTOM_FIELDS_METADATA_KEY, {}))


def _source_path(dataset: MuonDataset) -> str:
    return normalise_source_path(dataset_source_file(dataset))


class PeriodRows:
    """Expansion state over the browser's live datasets, keyed by run number."""

    def __init__(
        self,
        datasets: Mapping[int, MuonDataset],
        combined: Mapping[int, Sequence[int]],
        combined_sources: Mapping[int, Sequence[MuonDataset]],
    ) -> None:
        self._datasets = datasets
        self._combined = combined
        self._combined_sources = combined_sources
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

    def custom_values(self, dataset: MuonDataset) -> dict[str, str]:
        """Custom-column values by column id; a period row's own override its run's."""
        source = recorded_run_number(dataset.run)
        if source in self._datasets:
            runs = [self._datasets[source]]
        else:
            combined = chain.from_iterable(self._combined_sources.values())
            runs = [run for run in combined if run.run_number == source]
        values: dict[str, str] = {}
        for holder in (*runs, dataset):
            values |= _held_values(holder)
        return {str(key): str(value) for key, value in values.items()}

    def keep_values_of(self, run_number: int) -> None:
        """Before a run is removed, give the rows cut from it the values they show."""
        for dataset in self._datasets.values():
            if recorded_run_number(dataset.run) == run_number:
                dataset.metadata[CUSTOM_FIELDS_METADATA_KEY] = self.custom_values(dataset)

    def entries(self) -> dict[int, dict[int, int]]:
        """Run numbers of the nested rows, by parent run and then by period."""
        nested: dict[int, dict[int, int]] = {}
        for run_number, dataset in self._datasets.items():
            if (parent := self.parent_of(run_number)) is not None:
                nested.setdefault(parent, {})[dataset.run.metadata["period_number"]] = run_number
        return nested

    def set_aside(self, combinations: Iterable[int]) -> set[int]:
        """Period rows of the runs that *combinations* replaced."""
        replaced = {run for number in combinations for run in self._combined[number]}
        return {
            run_number
            for run_number, dataset in self._datasets.items()
            if (selection := PeriodSelection.of(dataset.run)) is not None
            and selection.source_run_number in replaced - self._datasets.keys()
        }

    def below_top_level(self, entries: dict[int, dict[int, int]]) -> set[int]:
        """Run numbers of the period rows that take no top-level row of their own."""
        nested = chain.from_iterable(periods.values() for periods in entries.values())
        return self.set_aside(self._combined) | set(nested)

    def shown_under(self, run_number: int, entries: dict[int, dict[int, int]]) -> list[int]:
        """The period rows drawn beneath a run, Red before Green."""
        if run_number not in self.expanded:
            return []
        return [number for _, number in sorted(entries.get(run_number, {}).items())]

    def before_file_update(self, run_numbers: list[int]) -> FileUpdate:
        """Record what one file's *run_numbers* hold; mapped sets are not in the file."""
        periods = [
            CutPeriod(source, selection.period_number, number, shown, _held_values(dataset))
            for number in run_numbers
            for dataset in (self._datasets[number],)
            if (selection := PeriodSelection.of(dataset.run)) is not None
            and selection.mapping is None
            for source in (selection.source_run_number,)
            for shown in (source in self.expanded or source not in self._datasets,)
        ]
        # A run can be loaded only as part of a combination, with its period rows set aside.
        sources = {_source_path(self._datasets[number]) for number in run_numbers}
        custom_values = {
            run.run_number: _held_values(run)
            for run in chain.from_iterable(self._combined_sources.values())
            if run.run_number not in self._datasets and _source_path(run) in sources
        } | {
            number: _held_values(self._datasets[number])
            for number in run_numbers
            if recorded_run_number(self._datasets[number].run) is None
        }
        return FileUpdate(run_numbers, periods, custom_values)

    def cut_again(self, update: FileUpdate) -> list[PeriodRequest]:
        """Requests for an updated file's period rows, under the numbers their fits use."""
        rows = [row for row in update.periods if self.expandable(row.source_run_number)]
        self.expanded.update(row.source_run_number for row in rows if row.shown)
        return [
            PeriodRequest(self._datasets[row.source_run_number], row.period, row.run_number)
            for row in rows
        ]

    def restore_custom_values(self, update: FileUpdate) -> None:
        """Give the runs and period rows read again the values they held themselves."""
        # A number can pass between a period row and an acquired run when the file changes.
        held = [(number, None, values) for number, values in update.custom_values.items()]
        held += [
            (row.run_number, row.source_run_number, row.custom_values) for row in update.periods
        ]
        for run_number, source, values in held:
            dataset = self._datasets.get(run_number)
            if dataset is not None and recorded_run_number(dataset.run) == source:
                dataset.metadata[CUSTOM_FIELDS_METADATA_KEY] = values

    def missing(
        self, run_numbers: Iterable[int], claim_number: Callable[[int], int]
    ) -> Iterator[PeriodRequest]:
        """Requests for the periods not yet cut; *claim_number* reserves a free run number."""
        entries = self.entries()
        for run_number in run_numbers:
            for period in {1, 2} - entries.get(run_number, {}).keys():
                number = claim_number(encode_period_run_number(run_number, period))
                yield PeriodRequest(self._datasets[run_number], period, number)
