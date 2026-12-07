"""Acquired and mapped observations retain resolved recipe facts."""

from dataclasses import replace

import numpy as np
import pytest

from asymmetry.core.data.combine import combine_runs, reduce_combined_run
from asymmetry.core.io.periods import combine_mapped_periods, select_period
from asymmetry.core.transform.corrections import BackgroundReference
from asymmetry.core.transform.preparation import prepare_histogram_asymmetry
from asymmetry.core.transform.reference_scale import ReferenceScaleRequest
from tests.core.test_binning_entry_points import _run
from tests.core.test_constituent_preparation import acquired


def prepare(run, reference=None):
    return prepare_histogram_asymmetry(run, merge=1, facility=None, reference=reference)


@pytest.mark.parametrize("change", ["alpha", "beta", "groups", "t0", "support", "binning"])
def test_effective_request_facts_change_identity_without_changing_the_source(change):
    run = _run([90, 20, 80, 30, 70, 40], [10, 80, 20, 70, 30, 60])
    before = prepare(run)
    if change in {"alpha", "beta"}:
        run.grouping[change] = 1.2
    elif change == "groups":
        run.grouping.update(groups={1: [2], 2: [1]})
    elif change == "t0":
        run.grouping["effective_detector_t0_bins"] = [1, 1]
    elif change == "support":
        run.grouping["first_good_bin"] = 1
    else:
        run.grouping["bunching_factor"] = 2
    after = prepare(run)
    assert before.effective_recipe.identity != after.effective_recipe.identity
    assert before.effective_recipe.to_dict()["periods"]["red"]["alpha"] == 1


@pytest.mark.parametrize("missing", [False, True])
def test_actual_applied_or_skipped_corrections_are_recorded(missing):
    source = acquired(1, [600] * 8, [400] * 8).run
    if missing:
        source.grouping["deadtime_file_us"] = []
        source.grouping["dead_time_us"] = []
        with pytest.warns(UserWarning, match="not applied"):
            result = prepare(source)
    else:
        result = prepare(source)
    facts = result.effective_recipe.to_dict()["periods"]["red"]
    assert facts["corrections"]["deadtime"] == result.corrections["red"].deadtime.to_dict()
    assert facts["corrections"]["deadtime"]["status"] == ("skipped" if missing else "applied")
    assert facts["uncertainty"]["calibration"] == "conditional"


def test_reference_scale_source_and_clock_belong_to_the_actual_result():
    source = _run([90] * 8, [60] * 8, background_correction=True, background_mode="reference_run")
    reference = BackgroundReference(
        [replace(h, counts=np.full(8, 10.0)) for h in source.histograms],
        ReferenceScaleRequest("manual", 0.5).resolve(),
        run_number=99,
        period_number=2,
    )
    first = prepare(source, reference)
    second = prepare(
        source, replace(reference, scaling=ReferenceScaleRequest("manual", 0.25).resolve())
    )
    other = prepare(source, replace(reference, run_number=100))
    assert len({r.effective_recipe.identity for r in (first, second, other)}) == 3
    facts = first.effective_recipe.to_dict()["periods"]["red"]
    assert facts["reference"]["scale"] == 0.5
    assert facts["reference"]["period_number"] == 2
    assert "reference_alignment" in facts["corrections"]["background"]["effective"]
    np.testing.assert_allclose(first.asymmetry, 100 * (85 - 55) / 140)


def test_mapped_periods_keep_acquired_coefficients_and_cached_selection():
    sources = [acquired(i, [60] * 8, [40] * 8) for i in (1, 2, 3)]
    for source in sources:
        source.run.grouping["deadtime_correction"] = False
    mapped = combine_mapped_periods(sources, {1: "red", 2: "red", 3: "green"})
    first = prepare(mapped.run)
    mapped.run.grouping["period_mode"] = "green_minus_red"
    difference = prepare(mapped.run)
    record = difference.effective_recipe.to_dict()
    assert record["period_coefficients"] == {"red": -1, "green": 1}
    assert [m["input_number"] for m in record["periods"]["red"]["constituents"]] == [1, 2]
    assert [m["input_number"] for m in record["periods"]["green"]["constituents"]] == [3]
    assert first.effective_recipe.identity != difference.effective_recipe.identity
    assert select_period(mapped, "green").effective_recipe is not None


def test_signed_constituents_record_weights_before_ratio_and_supplied_noise():
    runs = [acquired(i, [90] * 8, [60] * 8).run for i in (1, 2)]
    for run in runs:
        run.grouping["deadtime_correction"] = False
    combined = combine_runs(runs, sign=-1, scales=(1, 0.5))
    result = reduce_combined_run(combined)
    facts = result.effective_recipe.to_dict()["periods"]["red"]
    assert [m["coefficient"] for m in facts["constituents"]] == [1, -0.5]
    assert all(m["acquired_arithmetic"] for m in facts["constituents"])
    np.testing.assert_allclose(result.asymmetry, 20)


def test_quick_recipe_reports_effective_manual_clock():
    from asymmetry.core.data.dataset import Histogram
    from asymmetry.core.io.quick_asymmetry import quick_asymmetry

    quick = quick_asymmetry(
        [Histogram(np.full(8, v), 0.1, t0_bin=2, t0_time_us=0.25) for v in (60, 40)],
        {"groups": {1: [1], 2: [2]}, "t0_policy": {"mode": "manual", "offset_bins": 2}},
    )
    assert quick.unavailable_reason is None
    assert quick.file_grouping["effective_detector_t0_bins"] == [4, 4]
    recipe = quick.effective_recipe.to_dict()
    assert [h["t0_bin"] for h in recipe["constituents"][0]["detectors"]] == [4, 4]


def test_range_estimator_noise_is_not_declared_fixed():
    run = _run(
        [8, 8, 100, 100, 100, 100],
        [8, 8, 80, 80, 80, 80],
        first_good_bin=2,
        last_good_bin=5,
        background_correction=True,
        background_mode="range",
        background_ranges=[0, 1],
    )
    result = prepare_histogram_asymmetry(run, merge=4, facility=None, reference=None)
    f, b = 368, 288
    vf, vb = 400 + 16 * 4, 320 + 16 * 4
    np.testing.assert_allclose(
        result.error, [200 * np.sqrt(b * b * vf + f * f * vb) / (f + b) ** 2]
    )
    recipe = result.effective_recipe.to_dict()["periods"]["red"]
    assert recipe["uncertainty"].get("correction_parameters") != "conditional"


def write_two_period_dae_nexus(path):
    """Write a synthetic two-period NeXus v2 file with data periods [1, 2] and DAE slots [2, 4]."""
    import h5py

    from tests.io.test_nexus_loader import _write_v2_file

    path.parent.mkdir(parents=True, exist_ok=True)
    _write_v2_file(path, multiperiod=True)
    with h5py.File(path, "a") as handle:
        beam = handle["raw_data_1/instrument"].create_group("beam")
        beam.create_dataset("period_type", data=[2, 1, 2, 1])
    return path


def _two_period_nexus_dataset(tmp_path):
    from asymmetry.core.io import load

    return load(str(write_two_period_dae_nexus(tmp_path / "two_period_dae.nxs")))


def test_period_recipes_record_original_data_and_dae_periods_across_modes_and_mappings(tmp_path):
    dataset = _two_period_nexus_dataset(tmp_path)
    run = dataset.run

    for mode, expected in (("red", (1, 2)), ("green", (2, 4))):
        run.grouping["period_mode"] = mode
        result = prepare(run)
        leaf = result.effective_recipe.to_dict()["periods"][mode]
        assert (
            leaf["source"]["data_period_number"],
            leaf["source"]["dae_period_number"],
        ) == expected
        assert "reduced_period_number" not in leaf["source"]
        assert {
            (term.period_number, term.dae_period_number)
            for term in result.effective_recipe.sources()
        } == {expected}

    run.grouping["period_mode"] = "green_minus_red"
    diff = prepare(run).effective_recipe.to_dict()["periods"]
    assert (
        diff["red"]["source"]["data_period_number"],
        diff["red"]["source"]["dae_period_number"],
    ) == (
        1,
        2,
    )
    assert (
        diff["green"]["source"]["data_period_number"],
        diff["green"]["source"]["dae_period_number"],
    ) == (2, 4)

    run.grouping["period_mode"] = "green_plus_red"
    summed = prepare(run).effective_recipe.to_dict()["periods"]["green_plus_red"]
    assert summed["source"]["data_period_number"] is None
    assert summed["source"]["dae_period_number"] is None
    assert "reduced_period_number" not in summed["source"]
    assert [
        (m["source"]["data_period_number"], m["source"]["dae_period_number"])
        for m in summed["constituents"]
    ] == [(1, 2), (2, 4)]

    # Mapped {1: "ignore", 2: "red"} puts original period 2 in reduced slot 1.
    ignored = combine_mapped_periods(dataset, {1: "ignore", 2: "red"})
    for source_dict in (
        ignored.effective_recipe.to_dict()["source"],
        prepare(ignored.run).effective_recipe.to_dict()["periods"]["red"]["source"],
    ):
        assert (source_dict["data_period_number"], source_dict["dae_period_number"]) == (2, 4)

    # Swapped {1: "green", 2: "red"} must not leak Red's (2, 4) onto Green.
    swapped = combine_mapped_periods(dataset, {1: "green", 2: "red"})
    swapped.run.grouping["period_mode"] = "red"
    swapped_red = prepare(swapped.run).effective_recipe.to_dict()["periods"]["red"]["source"]
    assert (swapped_red["data_period_number"], swapped_red["dae_period_number"]) == (2, 4)
    swapped.run.grouping["period_mode"] = "green"
    swapped_green = prepare(swapped.run).effective_recipe.to_dict()["periods"]["green"]["source"]
    assert (swapped_green["data_period_number"], swapped_green["dae_period_number"]) == (1, 2)

    # Pooled {1: "red", 2: "red"} must not conflate reduced slot 1 with data_period_number 1.
    pooled = combine_mapped_periods(dataset, {1: "red", 2: "red"})
    for leaf in (
        pooled.effective_recipe.to_dict(),
        prepare(pooled.run).effective_recipe.to_dict()["periods"]["red"],
    ):
        assert leaf["source"]["data_period_number"] is None
        assert leaf["source"]["dae_period_number"] is None
        assert [
            (m["source"]["data_period_number"], m["source"]["dae_period_number"])
            for m in leaf["constituents"]
        ] == [(1, 2), (2, 4)]

    # Multi-input run arithmetic leaves container period numbers unset.
    other = _two_period_nexus_dataset(tmp_path / "other")
    combined_run = combine_runs([dataset.run, other.run], sign=1)
    combined_run.grouping["period_mode"] = "green"
    combined_leaf = reduce_combined_run(combined_run).effective_recipe.to_dict()["periods"]["green"]
    assert combined_leaf["source"]["data_period_number"] is None
    assert combined_leaf["source"]["dae_period_number"] is None
    assert [
        (m["source"]["data_period_number"], m["source"]["dae_period_number"])
        for m in combined_leaf["constituents"]
    ] == [(2, 4), (2, 4)]


def test_held_period_only_run_records_reduced_period_without_leaking_red_identity():
    from asymmetry.core.data.reduction_recipe import numerical_recipe, source_reference
    from asymmetry.core.fitting.input_attribution import source_context_key
    from asymmetry.core.io.periods import period_run
    from tests.core.test_workflow_reduction import _two_period_run

    run = _two_period_run()
    run.grouping["period_mode"] = "red"
    red_result = prepare(run)
    red_leaf = red_result.effective_recipe.to_dict()["periods"]["red"]
    assert red_leaf["source"]["data_period_number"] is None
    assert red_leaf["source"]["dae_period_number"] is None
    assert red_leaf["source"]["reduced_period_number"] == 1
    bare_source = source_reference(
        {"run_number": 31, "reduced_period_number": 1, "period_number": 1}
    )
    assert numerical_recipe(bare_source) == {
        "run_number": 31,
        "data_period_number": None,
        "dae_period_number": None,
        "reduced_period_number": 1,
        "content_identity": None,
    }

    # Extracting held-only periods preserves reduced_period_number without conflating period_number.
    for index, expected_slot in ((0, 1), (1, 2)):
        extracted = period_run(run, index)
        extracted_leaf = prepare(extracted).effective_recipe.to_dict()["periods"][
            ("red", "green")[index]
        ]
        assert extracted_leaf["source"]["data_period_number"] is None
        assert extracted_leaf["source"]["dae_period_number"] is None
        assert extracted_leaf["source"]["reduced_period_number"] == expected_slot

    # Even if container metadata carries Red's original period metadata, Green and G+R must not inherit it.
    run.metadata.update(data_period_number=1, dae_period_number=2, period_number=1)
    run.grouping["period_mode"] = "green"
    green_result = prepare(run)
    green_leaf = green_result.effective_recipe.to_dict()["periods"]["green"]
    assert green_leaf["source"]["data_period_number"] is None
    assert green_leaf["source"]["dae_period_number"] is None
    assert green_leaf["source"]["reduced_period_number"] == 2
    assert red_result.effective_recipe.identity != green_result.effective_recipe.identity
    assert source_context_key(
        {"effective_recipe": red_result.effective_recipe.to_dict()}
    ) != source_context_key({"effective_recipe": green_result.effective_recipe.to_dict()})

    run.grouping["period_mode"] = "green_plus_red"
    summed = prepare(run).effective_recipe.to_dict()["periods"]["green_plus_red"]
    assert summed["source"]["data_period_number"] is None
    assert summed["source"]["dae_period_number"] is None
    assert "reduced_period_number" not in summed["source"]
    assert summed["constituents"][1]["source"]["data_period_number"] is None
    assert summed["constituents"][1]["source"]["dae_period_number"] is None
    assert summed["constituents"][1]["source"]["reduced_period_number"] == 2

    extracted_green = period_run(run, 1)
    assert "data_period_number" not in extracted_green.metadata
    assert "dae_period_number" not in extracted_green.metadata
    assert extracted_green.metadata["reduced_period_number"] == 2
    extracted_green_leaf = prepare(extracted_green).effective_recipe.to_dict()["periods"]["green"]
    assert extracted_green_leaf["source"]["data_period_number"] is None
    assert extracted_green_leaf["source"]["reduced_period_number"] == 2


def test_singleton_arithmetic_and_held_only_combine_and_headerless_mapping_preserve_period_roles(
    tmp_path,
):
    from copy import deepcopy

    from asymmetry.core.data.dataset import MuonDataset
    from asymmetry.core.data.reduction_recipe import (
        recipe_source_declarations,
        source_reference,
    )
    from tests.core.test_workflow_reduction import _two_period_run

    # 1. Singleton scaled arithmetic keeps run B's period selectors off synthetic container run 999.
    first = _two_period_nexus_dataset(tmp_path / "a")
    second = _two_period_nexus_dataset(tmp_path / "b")
    singleton = combine_runs([first.run, second.run], scales=[0.0, 2.0], run_number=999)
    singleton.grouping["period_mode"] = "green"
    singleton_leaf = reduce_combined_run(singleton).effective_recipe.to_dict()["periods"]["green"]
    assert singleton_leaf["source"]["run_number"] == 999
    assert singleton_leaf["source"]["data_period_number"] is None
    assert singleton_leaf["source"]["dae_period_number"] is None
    assert "reduced_period_number" not in singleton_leaf["source"]
    assert len(singleton_leaf["constituents"]) == 1
    assert singleton_leaf["constituents"][0]["coefficient"] == 2.0
    assert (
        singleton_leaf["constituents"][0]["source"]["data_period_number"],
        singleton_leaf["constituents"][0]["source"]["dae_period_number"],
    ) == (2, 4)

    # 2. Combining two held-only runs keeps Green as reduced_period_number=2 without leaking Red DAE.
    held_a = _two_period_run()
    held_b = deepcopy(held_a)
    held_a.run_number = 6101
    held_b.run_number = 6102
    held_a.metadata.update(run_number=6101, data_period_number=1, dae_period_number=3)
    held_b.metadata.update(run_number=6102)
    combined_held = combine_runs([held_a, held_b], sign=1, run_number=6199)
    combined_held.grouping["period_mode"] = "green"
    held_green = reduce_combined_run(combined_held).effective_recipe.to_dict()["periods"]["green"]
    assert held_green["source"]["data_period_number"] is None
    assert held_green["source"]["dae_period_number"] is None
    assert "reduced_period_number" not in held_green["source"]
    assert [
        (
            m["source"]["data_period_number"],
            m["source"]["dae_period_number"],
            m["source"].get("reduced_period_number"),
        )
        for m in held_green["constituents"]
    ] == [(None, None, 2), (None, None, 2)]

    # 3. Explicit data_period_number=None must not fall back to legacy period_number.
    explicit_none = {
        "run_number": 55,
        "source_file": "x.nxs",
        "data_period_number": None,
        "period_number": 2,
    }
    assert source_reference(explicit_none)["data_period_number"] is None
    (decl,) = recipe_source_declarations({"source": explicit_none})
    assert decl.period_number is None
    assert decl.reduced_period_number is None

    # 4. Headerless mapped inputs record reduced_period_number on single-constituent Red/Green,
    #    and omit it on pooled {1: "red", 2: "red"} and green_plus_red.
    raw_a = _run([90, 80, 70, 60], [60, 50, 40, 30])
    raw_b = _run([85, 75, 65, 55], [55, 45, 35, 25])
    for raw in (raw_a, raw_b):
        raw.run_number = 8100
        raw.metadata = {"run_number": 8100}
    headerless_ds = [
        MuonDataset(np.zeros(1), np.zeros(1), np.ones(1), run=r, metadata=r.metadata)
        for r in (raw_a, raw_b)
    ]
    mapped = combine_mapped_periods(headerless_ds, {1: "red", 2: "green"})
    quick_source = mapped.effective_recipe.to_dict()["source"]
    assert quick_source["data_period_number"] is None
    assert quick_source["reduced_period_number"] == 1
    for mode, slot in (("red", 1), ("green", 2)):
        mapped.run.grouping["period_mode"] = mode
        leaf = prepare(mapped.run).effective_recipe.to_dict()["periods"][mode]
        assert leaf["source"]["data_period_number"] is None
        assert leaf["source"]["reduced_period_number"] == slot
    mapped.run.grouping["period_mode"] = "green_plus_red"
    summed = prepare(mapped.run).effective_recipe.to_dict()["periods"]["green_plus_red"]
    assert summed["source"]["data_period_number"] is None
    assert "reduced_period_number" not in summed["source"]
    pooled = combine_mapped_periods(headerless_ds, {1: "red", 2: "red"})
    for leaf in (
        pooled.effective_recipe.to_dict(),
        prepare(pooled.run).effective_recipe.to_dict()["periods"]["red"],
    ):
        assert leaf["source"]["data_period_number"] is None
        assert "reduced_period_number" not in leaf["source"]
