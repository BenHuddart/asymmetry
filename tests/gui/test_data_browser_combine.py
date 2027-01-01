"""GUI-level tests for Data Browser run arithmetic (co-add + reference subtract).

Covers the histogram-backed combined row, the reference-subtraction action,
"Separate Combined" restoration, and sign-aware rebuild. Numerical correctness
of the kernel itself lives in tests/test_combine.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.transform.reference_scale import ReferenceExposure
from asymmetry.gui.panels.data_browser import DataBrowserPanel

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]


def _dataset(
    rn: int, *, frames: float = 1000.0, expected: float = 300.0, seed: int = 0
) -> MuonDataset:
    rng = np.random.default_rng(seed)
    grouping = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "first_good_bin": 12,
        "last_good_bin": 90,
        "good_frames": frames,
        "reference_exposure": ReferenceExposure(frames, "user").to_dict(),
        "t0_bin": 10,
    }
    hs = [
        Histogram(
            counts=rng.poisson(np.full(100, expected * (1.0 if d == 0 else 0.97))).astype(float),
            bin_width=0.016,
            t0_bin=10,
            good_bin_start=10,
            good_bin_end=90,
        )
        for d in range(2)
    ]
    run = Run(
        run_number=rn,
        histograms=hs,
        metadata={"run_number": rn, "title": "S", "temperature": 5.0, "field": 100.0},
        grouping=grouping,
        source_file=f"/tmp/run_{rn}.nxs",
    )
    return MuonDataset(
        time=np.arange(100.0),
        asymmetry=np.zeros(100),
        error=np.ones(100),
        metadata=dict(run.metadata),
        run=run,
    )


def test_coadd_row_is_histogram_backed():
    panel = DataBrowserPanel()
    panel.add_dataset(_dataset(401, frames=1000, seed=1))
    panel.add_dataset(_dataset(402, frames=1000, seed=2))
    crn = panel.add_combined_dataset([401, 402], sign=1, combined_run_number=-1)
    assert crn is not None
    combined = panel.get_dataset(crn)
    # The correctness fix: a combined row now carries real summed histograms.
    assert combined.run is not None and combined.run.histograms
    assert combined.run.grouping["good_frames"] == pytest.approx(2000.0)
    assert panel._combined_run_display(crn) == "401 + 402"


def test_master_missingness_rebuild_and_explicit_target_field():
    panel = DataBrowserPanel()
    a, b = _dataset(401), _dataset(402)
    a.metadata.update(temperature=None, field=None)
    b.metadata.update(temperature=20, field=200)
    panel.add_dataset(a)
    panel.add_dataset(b)
    assert panel.add_combined_dataset([401, 402], combined_run_number=-1) == -1
    assert panel.displayed_coordinate(-1) == {"temperature": None, "field": None}
    assert panel._table.item(0, 2).text() == "—"
    panel._table.item(0, 3).setText("42")
    a.metadata.update(temperature=10, field=100)
    rebuilt = panel.rebuild_combined_dataset(-1)
    assert rebuilt.metadata["temperature"] == 10
    assert rebuilt.metadata["field"] == 42
    assert rebuilt.metadata["field_spread"] == (100, 200)


def test_restore_conflict_preserves_sources_and_diagnosis():
    panel = DataBrowserPanel()
    a, b = _dataset(401), _dataset(402)
    a.run.grouping["histogram_labels"] = ["Forward", "Backward"]
    b.run.grouping["histogram_labels"] = ["Backward", "Forward"]
    panel.add_dataset(a)
    panel.add_dataset(b)
    with pytest.raises(ValueError, match="correspondence"):
        panel.add_combined_dataset([401, 402], combined_run_number=-1)
    assert set(panel._datasets) == {401, 402}


def test_custom_values_by_run_survives_combined_dataset():
    # Regression: custom_values_by_run() used to iterate _combined_datasets as
    # if its values were dataset objects, but it maps combined_run -> [source
    # run numbers]. With any combined row present this raised
    # AttributeError: 'list' object has no attribute 'metadata', silently
    # swallowed by the Qt event loop (called from a slot), so custom-column
    # relinking just stopped working once a co-add/subtract existed.
    panel = DataBrowserPanel()
    panel.add_dataset(_dataset(401, frames=1000, seed=1))
    panel.add_dataset(_dataset(402, frames=1000, seed=2))
    column = panel.add_custom_column("Current (A)")
    assert column is not None

    # Co-add consumes the source rows: 401/402 leave _datasets, only the
    # combined row remains.
    crn = panel.add_combined_dataset([401, 402], sign=1, combined_run_number=-1)
    assert crn is not None
    assert 401 not in panel._datasets and 402 not in panel._datasets

    # Must not raise, and must include the combined dataset's own entry.
    values = panel.custom_values_by_run()
    assert crn in values
    assert values[crn] == {}

    # Custom fields set directly on the combined dataset's metadata round-trip
    # through the same accessor.
    combined = panel.get_dataset(crn)
    panel._set_custom_column_value(combined, column.id, "42.0")
    values = panel.custom_values_by_run()
    assert values[crn] == {column.id: "42.0"}


def test_subtract_reference_row():
    panel = DataBrowserPanel()
    panel.add_dataset(_dataset(301, frames=1000, seed=1))
    panel.add_dataset(_dataset(302, frames=2000, seed=2))
    crn = panel.add_combined_dataset([301, 302], sign=-1, combined_run_number=-1)
    assert crn is not None
    assert panel._combined_signs[crn] == -1
    combined = panel.get_dataset(crn)
    assert combined.run is not None and combined.run.histograms
    assert combined.metadata["combination"]["method"] == "subtract_reference"
    # Reference scaled by sample/reference good frames = 1000/2000.
    assert combined.metadata["combination"]["reference_scale"] == pytest.approx(0.5)
    assert panel._combined_run_display(crn) == "301 − 302"


def test_subtract_action_uses_picker(monkeypatch):
    panel = DataBrowserPanel()
    panel.add_dataset(_dataset(301, frames=1000, seed=1))
    panel.add_dataset(_dataset(302, frames=1000, seed=2))
    # Drive the picker to pick run 302 without showing a dialog.
    monkeypatch.setattr(panel, "_prompt_reference_run", lambda sample, cands: 302)
    panel._subtract_reference_run(301)
    combined = next(rn for rn in panel._combined_datasets if panel._combined_signs.get(rn) == -1)
    assert panel._combined_datasets[combined] == [301, 302]
    assert set(panel._get_selected_run_numbers()) == {combined}
    # Sources are hidden under the combined row.
    assert 301 not in panel._datasets
    assert 302 not in panel._datasets


def test_subtract_action_no_candidates_is_safe(monkeypatch):
    panel = DataBrowserPanel()
    panel.add_dataset(_dataset(301, frames=1000, seed=1))
    # No second run -> the action informs and does nothing.
    monkeypatch.setattr(
        "asymmetry.gui.panels.data_browser.QMessageBox.information", lambda *a, **k: None
    )
    panel._subtract_reference_run(301)
    assert not panel._combined_datasets


def test_separate_restores_subtraction_sources(monkeypatch):
    panel = DataBrowserPanel()
    panel.add_dataset(_dataset(301, frames=1000, seed=1))
    panel.add_dataset(_dataset(302, frames=1000, seed=2))
    monkeypatch.setattr(panel, "_prompt_reference_run", lambda sample, cands: 302)
    panel._subtract_reference_run(301)
    combined = next(iter(panel._combined_datasets))
    panel._separate_combined()
    assert 301 in panel._datasets
    assert 302 in panel._datasets
    assert set(panel._get_selected_run_numbers()) == {301, 302}
    assert combined not in panel._combined_datasets
    assert combined not in panel._combined_signs


def test_rebuild_combined_dataset_preserves_sign():
    panel = DataBrowserPanel()
    panel.add_dataset(_dataset(301, frames=1000, seed=1))
    panel.add_dataset(_dataset(302, frames=2000, seed=2))
    crn = panel.add_combined_dataset([301, 302], sign=-1, combined_run_number=-1)
    rebuilt = panel.rebuild_combined_dataset(crn)
    assert rebuilt is not None
    assert rebuilt.metadata["combination"]["method"] == "subtract_reference"
    assert rebuilt.metadata["combination"]["reference_scale"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Symmetric N-run signed co-subtract
# ---------------------------------------------------------------------------


def test_signed_subtract_action_combines_three_runs(monkeypatch):
    panel = DataBrowserPanel()
    for rn in (501, 502, 503):
        panel.add_dataset(_dataset(rn, frames=1000, seed=rn))
    panel.select_runs({501, 502, 503})
    # Drive the dialog to pick 501 as the sample (positive) run.
    monkeypatch.setattr(panel, "_prompt_signed_subtract", lambda runs: [501, 502, 503])
    panel._signed_subtract_selected()

    combined = next(iter(panel._combined_datasets))
    assert panel._combined_datasets[combined] == [501, 502, 503]
    assert panel._combined_signs[combined] == -1
    assert panel._combined_methods[combined] == "subtract_signed"
    ds = panel.get_dataset(combined)
    assert ds.metadata["combination"]["method"] == "subtract_signed"
    assert "reference_run_number" not in ds.metadata["combination"]
    assert panel._combined_run_display(combined) == "501 − 502 − 503"
    # Sources are hidden under the combined row.
    for rn in (501, 502, 503):
        assert rn not in panel._datasets


def test_signed_subtract_rebuild_preserves_method(monkeypatch):
    panel = DataBrowserPanel()
    for rn in (501, 502, 503):
        panel.add_dataset(_dataset(rn, frames=1000, seed=rn))
    panel.select_runs({501, 502, 503})
    monkeypatch.setattr(panel, "_prompt_signed_subtract", lambda runs: [501, 502, 503])
    panel._signed_subtract_selected()
    combined = next(iter(panel._combined_datasets))
    rebuilt = panel.rebuild_combined_dataset(combined)
    assert rebuilt is not None
    assert rebuilt.metadata["combination"]["method"] == "subtract_signed"


def test_signed_subtract_separate_restores_all_sources(monkeypatch):
    panel = DataBrowserPanel()
    for rn in (501, 502, 503):
        panel.add_dataset(_dataset(rn, frames=1000, seed=rn))
    panel.select_runs({501, 502, 503})
    monkeypatch.setattr(panel, "_prompt_signed_subtract", lambda runs: [501, 502, 503])
    panel._signed_subtract_selected()
    combined = next(iter(panel._combined_datasets))
    panel._separate_combined()
    for rn in (501, 502, 503):
        assert rn in panel._datasets
    assert combined not in panel._combined_methods
    assert combined not in panel._combined_signs


def test_refit_coadded_emits_selected_runs():
    panel = DataBrowserPanel()
    for rn in (601, 602, 603):
        panel.add_dataset(_dataset(rn, frames=1000, seed=rn))
    panel.select_runs({601, 602, 603})
    emitted: list[list[int]] = []
    panel.refit_coadded_requested.connect(emitted.append)
    panel._emit_refit_coadded()
    assert emitted == [[601, 602, 603]]


def test_refit_coadded_ignores_combined_rows(monkeypatch):
    panel = DataBrowserPanel()
    panel.add_dataset(_dataset(601, frames=1000, seed=1))
    panel.add_dataset(_dataset(602, frames=1000, seed=2))
    crn = panel.add_combined_dataset([601, 602], sign=1, combined_run_number=-1)
    panel.select_runs({crn})
    emitted: list[list[int]] = []
    panel.refit_coadded_requested.connect(emitted.append)
    panel._emit_refit_coadded()
    assert emitted == []  # a single combined row is not a ≥2 regular selection


def test_signed_subtract_restores_via_add_combined_dataset():
    """Mirrors the .asymp restore path (operation='subtract_signed')."""
    panel = DataBrowserPanel()
    for rn in (501, 502, 503):
        panel.add_dataset(_dataset(rn, frames=1000, seed=rn))
    crn = panel.add_combined_dataset(
        [501, 502, 503], sign=-1, operation="subtract_signed", combined_run_number=-1
    )
    assert crn is not None
    assert panel._combined_methods[crn] == "subtract_signed"
    assert panel.get_dataset(crn).metadata["combination"]["method"] == "subtract_signed"


def test_subtract_reference_unknown_exposure_uses_visible_unity():
    panel = DataBrowserPanel()
    for number, frames in ((401, 1000), (402, 2000)):
        dataset = _dataset(number, frames=frames, seed=number)
        dataset.run.grouping.pop("reference_exposure")
        panel.add_dataset(dataset)
    number = panel.add_combined_dataset([401, 402], sign=-1, combined_run_number=-1)
    result = panel.get_dataset(number)
    assert result.metadata["combination"]["reference_scale"] == 1
    assert result.metadata["reference_scaling"]["source"] == "exposure_unknown"
    assert result.metadata["reference_scale_summary"] == "Exposure unknown; scale 1 assumed"


def test_coadd_preflight_accepts_unequal_acquired_clocks_and_file_tables():
    from asymmetry.core.simulate import reduce_run_to_dataset
    from tests.core.test_acquired_run_preparation import acquired

    a = acquired(901, (80000, 20000), correct=True)
    b = acquired(902, (10000, 90000), anchor=3, correct=True, frames=200000, tau=0.1)
    datasets = [reduce_run_to_dataset(run) for run in (a, b)]
    panel = DataBrowserPanel()
    assert panel._coadd_compatibility_error(datasets) is None
    for dataset in datasets:
        panel.add_dataset(dataset)
    number = panel.add_combined_dataset([901, 902], combined_run_number=-1)
    combined = panel.get_dataset(number)
    np.testing.assert_allclose(combined.time, np.arange(9) * 0.1, atol=1e-14)
    np.testing.assert_allclose(combined.asymmetry, -12.737826507578193)
    panel.select_runs([number])
    panel._separate_combined()
    assert panel.get_dataset(901) is datasets[0]
    panel.close()


@pytest.mark.parametrize(
    ("enable_log", "readings", "field", "source"),
    [
        (False, [20.0, 20.0], 0.0, "unrecorded"),
        (True, [float("nan"), float("nan")], 0.0, "unrecorded"),
        (True, [20.0, 20.0], 20.0, "log"),
        (True, [0.0, 0.0], 0.0, "log"),
    ],
)
def test_combined_field_uses_source_of_displayed_value(enable_log, readings, field, source):
    panel = DataBrowserPanel()
    first, second = _dataset(401), _dataset(402)
    first.metadata.update(
        field=0.0,
        field_source="unrecorded",
        nexus_time_series={
            "entry/sample/magnetic_field": {"time": [0, 10], "values": readings, "units": "G"},
        },
    )
    panel.add_dataset(first)
    panel.add_dataset(second)
    panel.set_dataset_field_from_log(401, enable_log)
    combined_id = panel.add_combined_dataset([401, 402], combined_run_number=-1)
    combined = panel.get_dataset(combined_id)

    for metadata in combined.metadata, combined.run.metadata:
        assert metadata["field"] == field
        assert metadata["field_source"] == source


@pytest.mark.parametrize(
    ("field", "adjusted_source"), [(5.0, "saved_project"), (0.0, "unrecorded")]
)
def test_combined_restore_preserves_legacy_field_override(field, adjusted_source):
    panel = DataBrowserPanel()
    first, second = _dataset(401), _dataset(402)
    for metadata in first.metadata, first.run.metadata:
        metadata.update(field=0.0, field_source="unrecorded")
    panel.add_dataset(first)
    panel.add_dataset(second)
    combined_id = panel.add_combined_dataset(
        [401, 402],
        combined_run_number=-1,
        metadata_overrides={"field": field},
    )
    restored = panel.get_dataset(combined_id)
    rebuilt = panel.rebuild_combined_dataset(combined_id)

    for dataset in restored, rebuilt:
        for metadata in dataset.metadata, dataset.run.metadata:
            assert metadata["field"] == field
            assert metadata["field_source"] == adjusted_source
            if adjusted_source == "saved_project":
                assert metadata["condition_overrides"]["field_source"] == adjusted_source


@pytest.mark.styled
def test_the_run_column_makes_room_for_a_combined_run():
    panel = DataBrowserPanel()
    for run_number in (123401, 123402):
        panel.add_dataset(_dataset(run_number))
    panel.add_combined_dataset([123401, 123402], combined_run_number=-1)
    assert panel._table.columnWidth(0) >= panel._table.sizeHintForColumn(0)
