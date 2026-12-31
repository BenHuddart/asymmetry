"""Period entries: identity, independence from the parent, and the saved selection."""

from __future__ import annotations

import numpy as np
import pytest

from asymmetry.core.io.period_entries import (
    PeriodSelection,
    bound_period_mode,
    period_entry,
    standalone_metadata,
)
from asymmetry.core.io.periods import combine_mapped_periods
from asymmetry.core.project.grouping_application import apply_grouping_to_dataset
from asymmetry.core.project.grouping_request import persistent_grouping_for_run
from asymmetry.core.project.profiles import (
    profile_fingerprint_for_run,
    profile_from_payload,
    resolve_effective_grouping,
)
from asymmetry.core.simulate import degrade_run
from tests.two_period_runs import multi_period_runs, two_period_run


def _apply(dataset, request):
    applied, _ = apply_grouping_to_dataset(
        dataset,
        request,
        reference_resolver=None,
        timing_search=None,
        constituent_timing_search=None,
        authored_pair=True,
    )
    assert applied


def test_entries_hold_their_own_period_and_name_their_parent():
    parent = two_period_run(103287)
    parent.metadata["temperature"] = 291.5
    entries = [period_entry(parent, period) for period in (1, 2)]

    assert [entry.run_number for entry in entries] == [103287001, 103287002]
    assert [entry.run_label for entry in entries] == ["103287/1", "103287/2"]
    assert [bound_period_mode(entry.run) for entry in entries] == ["red", "green"]
    assert [PeriodSelection.of(entry.run) for entry in entries] == [
        PeriodSelection(103287, 1),
        PeriodSelection(103287, 2),
    ]
    assert [entry.metadata["temperature"] for entry in entries] == [291.5, 291.5]
    held = parent.run.grouping["period_histograms"]
    for entry, histograms in zip(entries, held, strict=True):
        for cut, source in zip(entry.run.histograms, histograms, strict=True):
            np.testing.assert_array_equal(cut.counts, source.counts)
    assert not np.array_equal(entries[0].run.histograms[0].counts, held[1][0].counts)
    assert bound_period_mode(parent.run) is None
    assert PeriodSelection.of(parent.run) is None


def test_custom_column_values_stay_on_the_parent():
    parent = two_period_run(42)
    parent.metadata["custom_fields"] = {"angle": "30"}
    entry = period_entry(parent, 1)
    assert "custom_fields" not in entry.metadata
    assert "custom_fields" not in entry.run.metadata
    assert parent.metadata["custom_fields"] == {"angle": "30"}


def test_editing_an_entry_leaves_the_parent_alone():
    parent = two_period_run(42)
    entry = period_entry(parent, 2, run_number=90001)
    entry.metadata["title"] = "edited"
    entry.run.grouping["groups"][1].append(99)
    entry.run.histograms[0].counts[:] = 0

    assert entry.run_number == entry.run.run_number == 90001
    assert parent.metadata["title"] != "edited"
    assert 99 not in parent.run.grouping["groups"][1]
    assert parent.run.grouping["period_histograms"][1][0].counts.any()


@pytest.mark.parametrize("period, mode", [(1, "red"), (2, "green")])
@pytest.mark.parametrize("requested", ["red", "green", "green_minus_red", "green_plus_red"])
def test_entry_keeps_its_period_under_any_rg_mode(period, mode, requested):
    parent = two_period_run(42)
    entry = period_entry(parent, period)
    before = entry.asymmetry.copy()
    request = persistent_grouping_for_run(parent.run) | {"period_mode": requested}

    profile = profile_from_payload(request, "shared", profile_fingerprint_for_run(parent.run))
    assert resolve_effective_grouping(profile, entry.run)["period_mode"] == mode
    _apply(entry, request)

    assert entry.run.grouping["period_mode"] == mode
    np.testing.assert_allclose(entry.asymmetry, before)


def test_entry_follows_the_parents_authored_settings():
    parent = two_period_run(42)
    _apply(parent, persistent_grouping_for_run(parent.run) | {"alpha": 1.4, "period_mode": "green"})
    entry = period_entry(parent, 2)
    _apply(entry, persistent_grouping_for_run(entry.run))

    assert entry.run.grouping["alpha"] == 1.4
    np.testing.assert_allclose(entry.asymmetry, parent.asymmetry)


def test_mapped_sets_are_labelled_apart_from_acquired_periods():
    acquired = multi_period_runs(77, periods=4)
    mapping = {1: "red", 2: "red", 3: "green", 4: "ignore"}
    mapped = combine_mapped_periods(acquired, mapping, source_run_number=77)
    entry = period_entry(mapped, 1, run_number=90001)
    selection = PeriodSelection.of(entry.run)

    assert entry.run_label == "77/Red"
    np.testing.assert_array_equal(
        entry.run.histograms[0].counts,
        acquired[0].run.histograms[0].counts + acquired[1].run.histograms[0].counts,
    )
    again = PeriodSelection.from_dict(selection.to_dict()).restore(acquired, 90001, source_file="x")
    assert (again.run_number, again.run_label) == (90001, "77/Red")
    np.testing.assert_array_equal(again.run.histograms[0].counts, entry.run.histograms[0].counts)


def test_restore_names_a_missing_parent():
    with pytest.raises(ValueError, match="run 43 is not in run.nxs"):
        PeriodSelection(43, 1).restore([two_period_run(42)], 43001, source_file="run.nxs")


def test_only_two_period_runs_can_be_cut():
    with pytest.raises(ValueError, match="does not hold two periods"):
        period_entry(period_entry(two_period_run(42), 1), 1)


@pytest.mark.parametrize(
    "data",
    [
        {"source_run_number": "42", "period_number": 1},
        {"source_run_number": 42, "period_number": 3},
        {"source_run_number": 42, "period_number": True},
        {"source_run_number": 42, "period_number": 1, "mapping": []},
    ],
)
def test_malformed_saved_selection_is_rejected(data):
    with pytest.raises(ValueError):
        PeriodSelection.from_dict(data)


def test_a_degraded_entry_is_a_run_of_its_own():
    parent = two_period_run(42)
    derived = degrade_run(period_entry(parent, 2).run, 0.5, run_number=90001)
    assert PeriodSelection.of(derived) is None
    assert "period_count" not in derived.metadata

    both = degrade_run(parent.run, 0.5, run_number=90002)
    assert both.metadata["period_count"] == 2
    assert "source_run_number" not in standalone_metadata(both)
