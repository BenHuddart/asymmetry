"""Give each period of a two-period run its own dataset, bound to that period.

An entry records the run it was cut from, so a project can restore it and a
paired analysis can match the two periods of one run.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace

from asymmetry.core.data.dataset import MuonDataset, Run
from asymmetry.core.io.periods import (
    combine_mapped_periods,
    held_period_count,
    reference_mapping_requires_replay,
    select_period,
    source_run_of,
)

#: Dataset-metadata key of the values typed in custom columns, by column id.
CUSTOM_FIELDS_METADATA_KEY = "custom_fields"


def bound_period_mode(run: Run | None) -> str | None:
    """``"red"`` or ``"green"`` for a run cut from one period of a two-period run.

    A bound run holds only its own period's counts, so no RG selection applies to it.
    """
    if run is None or held_period_count(run) > 1:
        return None
    return run.metadata.get("period_label")


def recorded_run_number(run: Run | None) -> int | None:
    """The number of the run that a bound run was cut from, else ``None``."""
    return None if bound_period_mode(run) is None else source_run_of(run)


def hold_run_number(entry: MuonDataset, run_number: int) -> None:
    """Give a bound entry *run_number*; its label and recorded source stay as they are."""
    entry.run.run_number = run_number
    entry.run.metadata["run_number"] = entry.metadata["run_number"] = run_number


def period_entry(dataset: MuonDataset, period: int, run_number: int | None = None) -> MuonDataset:
    """Cut *period* (1 = red, 2 = green) from a two-period dataset.

    The entry keeps the parent's displayed conditions and authored settings and
    shares no mutable state with it. Custom-column values stay on the parent: an
    entry holds only values of its own. *run_number* replaces the encoded number
    where another dataset already holds that number.
    """
    run = dataset.run
    if held_period_count(run) != 2:
        raise ValueError(f"Run {dataset.run_label} does not hold two periods")
    metadata = run.metadata | dataset.metadata
    metadata.pop(CUSTOM_FIELDS_METADATA_KEY, None)
    displayed = replace(run, metadata=metadata)
    entry = select_period(replace(dataset, run=displayed), period)
    entry.run.metadata = deepcopy(entry.run.metadata)
    # Acquired originals can hold many detector arrays; they are read, never edited.
    acquired = {
        key: value for key, value in entry.run.grouping.items() if key.endswith("period_inputs")
    }
    settings = {key: value for key, value in entry.run.grouping.items() if key not in acquired}
    entry.run.grouping = deepcopy(settings) | acquired
    if reference_mapping_requires_replay(run.grouping.get("period_mapping")):
        # A mapped set pools acquired periods, so it is not acquired period N/1 or N/2.
        label = entry.run.metadata["period_label"].capitalize()
        entry.run.metadata["run_label"] = f"{source_run_of(run)}/{label}"
    entry.metadata = entry.run.metadata
    if run_number is not None:
        hold_run_number(entry, run_number)
    return entry


def standalone_metadata(run: Run, *dropped: str) -> dict:
    """*run*'s metadata without its link to the run it was cut from, or the *dropped* keys.

    New counts or a new file make a run its own acquisition, not a period of another.
    """
    link = ("source_run_number", "period_number", "period_label")
    count = () if held_period_count(run) > 1 else ("period_count",)
    return {
        key: value for key, value in run.metadata.items() if key not in (*link, *count, *dropped)
    }


@dataclass(frozen=True)
class PeriodSelection:
    """The original run and period that a saved entry was cut from."""

    source_run_number: int
    period_number: int
    mapping: dict[str, str] | None = None

    def __post_init__(self):
        if type(self.source_run_number) is not int:
            raise ValueError("source_run_number must be an integer")
        if type(self.period_number) is not int or self.period_number not in (1, 2):
            raise ValueError("period_number must be 1 or 2")
        if self.mapping is not None and not isinstance(self.mapping, dict):
            raise ValueError("mapping must be an object")

    @classmethod
    def of(cls, run: Run | None) -> PeriodSelection | None:
        """The selection behind a bound run; ``None`` for any other run."""
        if bound_period_mode(run) is None:
            return None
        mapping = run.metadata.get("period_mapping")
        return cls(
            source_run_of(run),
            run.metadata["period_number"],
            dict(mapping) if reference_mapping_requires_replay(mapping) else None,
        )

    @classmethod
    def from_dict(cls, data: dict) -> PeriodSelection:
        return cls(data["source_run_number"], data["period_number"], data.get("mapping"))

    def to_dict(self) -> dict:
        return {
            "source_run_number": self.source_run_number,
            "period_number": self.period_number,
            **({"mapping": self.mapping} if self.mapping is not None else {}),
        }

    def restore(
        self, loaded: list[MuonDataset], run_number: int, *, source_file: str, cancel_check=None
    ) -> MuonDataset:
        """Cut the recorded period again from the datasets loaded from its file."""
        if self.mapping is not None:
            parent = combine_mapped_periods(
                loaded,
                self.mapping,
                source_run_number=self.source_run_number,
                source_file=source_file,
                cancel_check=cancel_check,
            )
        else:
            parent = next(
                (item for item in loaded if item.run_number == self.source_run_number), None
            )
            if parent is None:
                raise ValueError(f"run {self.source_run_number} is not in {source_file}")
        return period_entry(parent, self.period_number, run_number)
