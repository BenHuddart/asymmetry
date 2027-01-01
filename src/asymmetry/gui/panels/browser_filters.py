"""Which runs of the Data Browser pass its text and column filters."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from asymmetry.gui.widgets.run_table_delegate import TITLE_COLUMN


@dataclass(frozen=True)
class FilterableRow:
    """A run row as the filters see it, in the table or left out by a collapsed header."""

    #: Table row; ``None`` while a header above it is collapsed.
    row: int | None
    #: Headers the row sits under: its group, or its phase and then the series.
    group_ids: tuple[str, ...]
    #: The group member it shows, which for a nested period row is the run above it.
    member: int
    #: The run it counts as, which for any period row is the run it was cut from.
    run_number: int
    #: Whether it is a period row drawn under its run, so not itself a member.
    nested: bool
    texts: list[str]


@dataclass
class FilterResult:
    """What the filters let through."""

    hidden_rows: set[int] = field(default_factory=set)
    #: Members under each header that match, or have a nested period row that does.
    group_matches: dict[str, set[int]] = field(default_factory=dict)
    #: Members whose own rows match, by header.
    matching_members: dict[str, set[int]] = field(default_factory=dict)
    shown_runs: set[int] = field(default_factory=set)
    all_runs: set[int] = field(default_factory=set)


def filter_rows(
    rows: Iterable[FilterableRow], words: list[str], column_filters: Mapping[int, set[str]]
) -> FilterResult:
    """Keep rows with every word in the run or title and an allowed value in each column."""
    result = FilterResult()
    for row in rows:
        result.all_runs.add(row.run_number)
        searched = f"{row.texts[0]} {row.texts[TITLE_COLUMN]}".casefold()
        if all(word in searched for word in words) and all(
            row.texts[col].strip() in allowed
            for col, allowed in column_filters.items()
            if col < len(row.texts)
        ):
            result.shown_runs.add(row.run_number)
            for group_id in row.group_ids:
                result.group_matches.setdefault(group_id, set()).add(row.member)
                if not row.nested:
                    result.matching_members.setdefault(group_id, set()).add(row.member)
        elif row.row is not None:
            result.hidden_rows.add(row.row)
    return result
