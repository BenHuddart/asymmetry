"""Good-window policy, cohort timing, and scalar-window translation for count-fit inputs."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from asymmetry.core.data.combine import combine_runs, reduce_combined_run
from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.fitting.count_corrections import count_background_domain
from asymmetry.core.fitting.count_inputs import build_count_groups
from asymmetry.core.fitting.grouped_time_domain import build_grouped_time_domain_groups
from asymmetry.core.project.profiles import T0Policy
from asymmetry.core.transform.t0 import EFFECTIVE_DETECTOR_T0_KEY
from tests._fourier_fixtures import (
    synthetic_staggered_gps_observations,
    synthetic_staggered_gps_run,
)


def _dataset_for(run: Run) -> MuonDataset:
    return MuonDataset(
        time=np.zeros(1),
        asymmetry=np.zeros(1),
        error=np.ones(1),
        metadata={"run_number": run.run_number},
        run=run,
    )


def _staggered_gps_dataset(**kwargs) -> MuonDataset:
    return _dataset_for(synthetic_staggered_gps_run(**kwargs))


def _with_grouping(dataset: MuonDataset, grouping: dict) -> MuonDataset:
    assert dataset.run is not None
    return replace(dataset, run=replace(dataset.run, grouping=grouping))


def test_staggered_gps_count_groups_honour_from_file_good_window_policy() -> None:
    up_down_ds = _staggered_gps_dataset(forward_group=3, backward_group=4)
    forw_back_ds = _staggered_gps_dataset(forward_group=1, backward_group=2)
    assert up_down_ds.run is not None
    assert up_down_ds.run.grouping["t0_bin"] == 124
    assert up_down_ds.run.grouping["first_good_bin"] == 130
    assert up_down_ds.run.grouping["last_good_bin"] == 8191

    all_four = build_count_groups(up_down_ds, [1, 2, 3, 4], lifetime_corrected=False)
    via_grouped_api = build_grouped_time_domain_groups(up_down_ds, lifetime_corrected=False)
    forw_back_all = build_count_groups(forw_back_ds, [1, 2, 3, 4], lifetime_corrected=False)

    assert len(all_four) == 4
    assert len(via_grouped_api) == 4
    for group, fb_group, api_group in zip(all_four, forw_back_all, via_grouped_api, strict=True):
        align = group.metadata["grouped_alignment"]
        raw_windows = group.metadata["count_fit_raw_windows"]
        assert align["first_bin"] == 6
        assert align["common_t0_bin"] == 124
        assert align["length"] == 8186
        assert raw_windows[0][0] == 130
        assert raw_windows[0][0] - align["common_t0_bin"] == 6
        assert raw_windows[-1][1] == 8179
        assert group.time.size == 805
        assert group.time[0] == pytest.approx(0.013125, abs=1e-15)
        np.testing.assert_allclose(group.time, fb_group.time, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(group.counts, fb_group.counts, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(group.time, api_group.time, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(group.counts, api_group.counts, rtol=0.0, atol=1e-12)

    # Subset [3, 4] retains Up/Down's full [130, 8191] window (806 bunched bins from 0.013125 us).
    up_down_only = build_count_groups(up_down_ds, [3, 4], lifetime_corrected=False)
    assert len(up_down_only) == 2
    for group in up_down_only:
        align = group.metadata["grouped_alignment"]
        raw_windows = group.metadata["count_fit_raw_windows"]
        assert align["first_bin"] == 0
        assert align["common_t0_bin"] == 124
        assert align["length"] == 8192
        assert raw_windows[0][0] == 130
        assert raw_windows[0][0] - align["common_t0_bin"] == 6
        assert group.time.size == 806
        assert group.time[0] == pytest.approx(0.013125, abs=1e-15)


def test_staggered_gps_manual_t0_policy_resolves_across_all_cohort_detectors() -> None:
    manual_t0 = T0Policy(mode="manual", offset_bins=3)
    fb_ds = _staggered_gps_dataset(
        forward_group=1,
        backward_group=2,
        t0_policy=manual_t0,
        good_window_policy={"mode": "from_file"},
        bunching_factor=1,
        n_bins=512,
    )
    ud_ds = _staggered_gps_dataset(
        forward_group=3,
        backward_group=4,
        t0_policy=manual_t0,
        good_window_policy={"mode": "from_file"},
        bunching_factor=1,
        n_bins=512,
    )
    assert fb_ds.run is not None and ud_ds.run is not None
    # Profile resolution only shifted each active pair; cohort preparation resolves all 4 detectors.
    assert fb_ds.run.grouping[EFFECTIVE_DETECTOR_T0_KEY] == [133, 133, 124, 124]
    assert ud_ds.run.grouping[EFFECTIVE_DETECTOR_T0_KEY] == [130, 130, 127, 127]

    fb_groups = build_count_groups(fb_ds, [1, 2, 3, 4], lifetime_corrected=False)
    ud_groups = build_count_groups(ud_ds, [1, 2, 3, 4], lifetime_corrected=False)
    for fb_g, ud_g in zip(fb_groups, ud_groups, strict=True):
        align = ud_g.metadata["grouped_alignment"]
        rw = ud_g.metadata["count_fit_raw_windows"]
        assert align["first_bin"] == 6
        assert align["common_t0_bin"] == 127
        assert align["length"] == 506
        assert rw[0][0] - align["common_t0_bin"] == 3
        assert rw[-1][1] - align["common_t0_bin"] == 378
        assert ud_g.time.size == 376
        assert ud_g.time[0] == pytest.approx(3 * 0.00125, abs=1e-15)
        assert ud_g.time[-1] == pytest.approx(378 * 0.00125, abs=1e-15)
        np.testing.assert_array_equal(ud_g.time, fb_g.time)
        np.testing.assert_array_equal(ud_g.counts, fb_g.counts)
        np.testing.assert_array_equal(ud_g.error, fb_g.error)

    # tail_fit background preflight shares the same resolved cohort timing across both active pairs.
    fb_long = _staggered_gps_dataset(
        forward_group=1,
        backward_group=2,
        t0_policy=manual_t0,
        good_window_policy={"mode": "from_file"},
        bunching_factor=10,
        n_bins=8192,
    )
    ud_long = _staggered_gps_dataset(
        forward_group=3,
        backward_group=4,
        t0_policy=manual_t0,
        good_window_policy={"mode": "from_file"},
        bunching_factor=10,
        n_bins=8192,
    )
    assert fb_long.run is not None and ud_long.run is not None
    fb_tail = build_count_groups(
        _with_grouping(
            fb_long,
            dict(fb_long.run.grouping, background_correction=True, background_mode="tail_fit"),
        ),
        [1, 2, 3, 4],
        lifetime_corrected=False,
    )
    ud_tail = build_count_groups(
        _with_grouping(
            ud_long,
            dict(ud_long.run.grouping, background_correction=True, background_mode="tail_fit"),
        ),
        [1, 2, 3, 4],
        lifetime_corrected=False,
    )
    assert (
        ud_tail[0].metadata["count_background_preflight"]
        == fb_tail[0].metadata["count_background_preflight"]
    )

    # Without t0_policy, an explicit effective_detector_t0_bins override is still honoured as given.
    explicit = dict(ud_ds.run.grouping)
    explicit.pop("t0_policy", None)
    explicit.pop("effective_t0_sources", None)
    explicit[EFFECTIVE_DETECTOR_T0_KEY] = [132, 132, 126, 126]
    explicit_groups = build_count_groups(
        _with_grouping(ud_ds, explicit), [1, 2, 3, 4], lifetime_corrected=False
    )
    align = explicit_groups[0].metadata["grouped_alignment"]
    rw = explicit_groups[0].metadata["count_fit_raw_windows"]
    assert align["common_t0_bin"] == 126
    assert rw[0][0] - align["common_t0_bin"] == 4


def test_staggered_gps_manual_good_window_policy_and_invalid_bounds() -> None:
    manual_start_ds = _staggered_gps_dataset(
        forward_group=3,
        backward_group=4,
        good_window_policy={"mode": "manual", "first_offset_bins": 20, "last_offset_bins": None},
    )
    groups = build_count_groups(manual_start_ds, [1, 2, 3, 4], lifetime_corrected=False)
    for group in groups:
        align = group.metadata["grouped_alignment"]
        raw_windows = group.metadata["count_fit_raw_windows"]
        assert raw_windows[0][0] - align["common_t0_bin"] == 20
        assert group.time.size == (8185 - 144 + 1) // 10
        assert group.time[0] == pytest.approx((20 + 4.5) * 0.00125, abs=1e-15)

    assert manual_start_ds.run is not None
    manual_both_ds = _with_grouping(
        manual_start_ds,
        dict(
            manual_start_ds.run.grouping,
            good_window_policy={"mode": "manual", "first_offset_bins": 20, "last_offset_bins": 500},
        ),
    )
    bounded = build_count_groups(manual_both_ds, [1, 2, 3, 4], lifetime_corrected=False)
    for group in bounded:
        align = group.metadata["grouped_alignment"]
        raw_windows = group.metadata["count_fit_raw_windows"]
        assert raw_windows[0][0] - align["common_t0_bin"] == 20
        assert raw_windows[-1][1] - align["common_t0_bin"] == 499
        assert group.time.size == 48

    invalid_policy_ds = _with_grouping(
        manual_start_ds,
        dict(
            manual_start_ds.run.grouping,
            good_window_policy={
                "mode": "manual",
                "first_offset_bins": 20,
                "last_offset_bins": 8065,
            },
        ),
    )
    with pytest.raises(ValueError, match="outside observed support"):
        build_count_groups(invalid_policy_ds, [1, 2, 3, 4], lifetime_corrected=False)


def test_disjoint_file_good_windows_apply_one_sided_manual_override_before_overlap_check() -> None:
    bin_width, t0s, _, count_rows = synthetic_staggered_gps_observations(n_bins=512)
    # Forw/Back file window [170, 190] -> offsets [40, 60]; Up/Down [134, 154] -> offsets [10, 30].
    first_goods = [170, 170, 134, 134]
    last_goods = [190, 190, 154, 154]
    histograms = [
        Histogram(counts=c, bin_width=bin_width, t0_bin=t0, good_bin_start=fg, good_bin_end=lg)
        for t0, fg, lg, c in zip(t0s, first_goods, last_goods, count_rows, strict=True)
    ]
    base_grouping = {
        "groups": {1: [1], 2: [2], 3: [3], 4: [4]},
        "group_names": {1: "Forw", 2: "Back", 3: "Up", 4: "Down"},
        "forward_group": 3,
        "backward_group": 4,
        "t0_bin": 124,
        "first_good_bin": 134,
        "last_good_bin": 154,
        "detector_t0_bins": list(t0s),
        "detector_first_good_bins": list(first_goods),
        "detector_last_good_bins": list(last_goods),
        "bunching_factor": 1,
        "deadtime_correction": False,
        "background_correction": False,
    }
    ds = _dataset_for(
        Run(
            run_number=9103,
            histograms=histograms,
            grouping=base_grouping,
            metadata={"instrument": "GPS", "facility": "PSI"},
        )
    )

    first_override = _with_grouping(
        ds,
        dict(
            base_grouping,
            good_window_policy={"mode": "manual", "first_offset_bins": 5, "last_offset_bins": None},
        ),
    )
    groups_first = build_count_groups(first_override, [1, 2, 3, 4], lifetime_corrected=False)
    for group in groups_first:
        align = group.metadata["grouped_alignment"]
        raw_windows = group.metadata["count_fit_raw_windows"]
        assert raw_windows[0][0] - align["common_t0_bin"] == 5
        assert raw_windows[-1][1] - align["common_t0_bin"] == 30

    last_override = _with_grouping(
        ds,
        dict(
            base_grouping,
            good_window_policy={
                "mode": "manual",
                "first_offset_bins": None,
                "last_offset_bins": 70,
            },
        ),
    )
    groups_last = build_count_groups(last_override, [1, 2, 3, 4], lifetime_corrected=False)
    for group in groups_last:
        align = group.metadata["grouped_alignment"]
        raw_windows = group.metadata["count_fit_raw_windows"]
        assert raw_windows[0][0] - align["common_t0_bin"] == 40
        assert raw_windows[-1][1] - align["common_t0_bin"] == 70

    still_reversed = _with_grouping(
        ds,
        dict(
            base_grouping,
            good_window_policy={
                "mode": "manual",
                "first_offset_bins": 50,
                "last_offset_bins": None,
            },
        ),
    )
    with pytest.raises(ValueError, match="reversed or empty"):
        build_count_groups(still_reversed, [1, 2, 3, 4], lifetime_corrected=False)

    from_file_ds = _with_grouping(ds, dict(base_grouping, good_window_policy={"mode": "from_file"}))
    with pytest.raises(ValueError, match="empty good-bin support"):
        build_count_groups(from_file_ds, [1, 2, 3, 4], lifetime_corrected=False)


@pytest.mark.parametrize("bad_policy", [{"mode": "manul"}, {}, "manual", {"mode": 123}])
def test_malformed_good_window_policy_raises_for_count_groups(bad_policy) -> None:
    ds = _staggered_gps_dataset(forward_group=3, backward_group=4, n_bins=512, bunching_factor=1)
    assert ds.run is not None
    bad_ds = _with_grouping(ds, dict(ds.run.grouping, good_window_policy=bad_policy))
    with pytest.raises(ValueError, match="good_window_policy"):
        build_count_groups(bad_ds, [1, 2, 3, 4], lifetime_corrected=False)


@pytest.mark.parametrize(
    ("overrides", "pattern"),
    [
        ({"detector_last_good_bins": [511, 511]}, "detector_last_good_bins"),
        ({"detector_last_good_bins": "bad"}, "detector_last_good_bins"),
        ({"detector_first_good_bins": [136, 136]}, "detector_first_good_bins"),
        ({"detector_t0_bins": [130, 130]}, "detector_t0_bins"),
        ({"detector_last_good_bins": None}, "detector_last_good_bins"),
        ({"detector_first_good_bins": None}, "detector_first_good_bins"),
    ],
)
def test_malformed_or_partial_detector_good_window_tables_raise(overrides, pattern) -> None:
    ds = _staggered_gps_dataset(forward_group=3, backward_group=4, n_bins=512, bunching_factor=1)
    assert ds.run is not None
    grouping = dict(ds.run.grouping, **overrides)
    with pytest.raises(ValueError, match=pattern):
        build_count_groups(_with_grouping(ds, grouping), [1, 2, 3, 4], lifetime_corrected=False)


@pytest.mark.parametrize(
    ("policy", "last_good_bin", "expected_first_offset", "expected_last_offset"),
    [
        ({"mode": "from_file"}, 8000, 6, 7876),
        ({"mode": "from_file"}, 8191, 6, 8061),
        ({"mode": "manual", "first_offset_bins": 20, "last_offset_bins": None}, 8000, 20, 7876),
        ({"mode": "manual", "first_offset_bins": 20, "last_offset_bins": None}, 8191, 20, 8061),
    ],
)
def test_scalar_bounds_without_detector_tables_honour_policy(
    policy, last_good_bin, expected_first_offset, expected_last_offset
) -> None:
    base = _staggered_gps_dataset(forward_group=3, backward_group=4, bunching_factor=1)
    assert base.run is not None
    grouping = dict(base.run.grouping)
    for key in ("detector_t0_bins", "detector_first_good_bins", "detector_last_good_bins"):
        grouping.pop(key, None)
    grouping["t0_bin"] = 124
    grouping["first_good_bin"] = 130
    grouping["last_good_bin"] = last_good_bin
    grouping["good_window_policy"] = policy

    groups = build_count_groups(
        _with_grouping(base, grouping), [1, 2, 3, 4], lifetime_corrected=False
    )
    for group in groups:
        align = group.metadata["grouped_alignment"]
        raw_windows = group.metadata["count_fit_raw_windows"]
        assert raw_windows[0][0] - align["common_t0_bin"] == expected_first_offset
        assert raw_windows[-1][1] - align["common_t0_bin"] == expected_last_offset


def test_explicit_scalar_windows_without_policy_translate_and_validate() -> None:
    base = _staggered_gps_dataset(forward_group=3, backward_group=4, bunching_factor=1)
    assert base.run is not None
    legacy_grouping = dict(base.run.grouping)
    legacy_grouping.pop("good_window_policy", None)
    legacy_grouping["t0_bin"] = 124
    legacy_grouping["first_good_bin"] = 130
    legacy_grouping["last_good_bin"] = 8191

    # Out-of-support legacy scalar window raises instead of shifting first_good_bin by -6.
    with pytest.raises(ValueError, match="outside 8186 bins"):
        build_count_groups(
            _with_grouping(base, legacy_grouping), [1, 2, 3, 4], lifetime_corrected=False
        )

    # Explicit translated scalar start below alignment.first_bin (6) raises rather than clipping.
    too_early = dict(legacy_grouping, t0_bin=130, first_good_bin=2, last_good_bin=8000)
    with pytest.raises(ValueError, match="outside observed support"):
        build_count_groups(_with_grouping(base, too_early), [1, 2, 3, 4], lifetime_corrected=False)

    # Omitted first_good_bin defaults cleanly to observed support start (alignment.first_bin).
    omitted_start = dict(legacy_grouping, t0_bin=130, last_good_bin=8000)
    omitted_start.pop("first_good_bin")
    omitted_groups = build_count_groups(
        _with_grouping(base, omitted_start), [1, 2, 3, 4], lifetime_corrected=False
    )
    assert omitted_groups[0].metadata["count_fit_raw_windows"][0][0] == 0

    # In-range scalar window translates by +6 so elapsed-time offsets [6, 7876] are preserved.
    in_range = dict(legacy_grouping, last_good_bin=8000)
    groups = build_count_groups(
        _with_grouping(base, in_range), [1, 2, 3, 4], lifetime_corrected=False
    )
    for group in groups:
        align = group.metadata["grouped_alignment"]
        raw_windows = group.metadata["count_fit_raw_windows"]
        assert raw_windows[0][0] - align["common_t0_bin"] == 6
        assert raw_windows[-1][1] - align["common_t0_bin"] == 7876
        assert group.time[0] == pytest.approx(6 * 0.00125, abs=1e-15)

    # Absent or None t0_bin uses uncropped aligned coordinates directly (offset 0).
    for declared in ("absent", None):
        no_t0 = dict(legacy_grouping, first_good_bin=136, last_good_bin=8191)
        if declared == "absent":
            no_t0.pop("t0_bin", None)
        else:
            no_t0["t0_bin"] = None
        no_t0_groups = build_count_groups(
            _with_grouping(base, no_t0), [1, 2, 3, 4], lifetime_corrected=False
        )
        for group in no_t0_groups:
            align = group.metadata["grouped_alignment"]
            raw_windows = group.metadata["count_fit_raw_windows"]
            assert raw_windows[0][0] - align["common_t0_bin"] == 6
            assert raw_windows[-1][1] - align["common_t0_bin"] == 8061


@pytest.mark.parametrize("bad_t0", [True, False, 124.5, "124", -1])
def test_non_integer_declared_t0_without_policy_raises(bad_t0) -> None:
    base = _staggered_gps_dataset(forward_group=3, backward_group=4, n_bins=512, bunching_factor=1)
    assert base.run is not None
    grouping = dict(base.run.grouping)
    grouping.pop("good_window_policy", None)
    grouping["t0_bin"] = bad_t0
    grouping["first_good_bin"] = 130
    grouping["last_good_bin"] = 500
    with pytest.raises(ValueError, match="t0_bin"):
        build_count_groups(_with_grouping(base, grouping), [1, 2, 3, 4], lifetime_corrected=False)


def test_staggered_cohort_background_preflight_in_tail_fit_and_range_modes() -> None:
    base = _staggered_gps_dataset(forward_group=3, backward_group=4)
    assert base.run is not None

    # tail_fit with from_file policy uses resolved cohort window [130, 8185] -> tail [4158, 8185].
    tail_grouping = dict(base.run.grouping, background_correction=True, background_mode="tail_fit")
    tail_groups = build_count_groups(
        _with_grouping(base, tail_grouping), [1, 2, 3, 4], lifetime_corrected=False
    )
    preflight = tail_groups[0].metadata["count_background_preflight"]
    for gid in ("1", "2", "3", "4"):
        assert preflight[gid]["status"] == "applied"
        assert preflight[gid]["effective"]["ranges"] == [[4158, 8185], [4158, 8185]]
        assert preflight[gid]["effective"]["details"]["acquisition_ranges"] == [
            [4164, 8191],
            [4164, 8191],
        ]
    domains = count_background_domain(
        base.run.histograms,
        tail_grouping,
        [(1, [0]), (2, [1]), (3, [2]), (4, [3])],
        base.run.metadata,
    )
    assert all([(w.first, w.last) for w in wins] == [(4158, 8185)] for _, _, wins in domains)

    # tail_fit with manual policy follows manual bounds on the cohort.
    manual_tail = dict(
        tail_grouping,
        good_window_policy={"mode": "manual", "first_offset_bins": 20, "last_offset_bins": 4020},
    )
    manual_groups = build_count_groups(
        _with_grouping(base, manual_tail), [1, 2, 3, 4], lifetime_corrected=False
    )
    manual_preflight = manual_groups[0].metadata["count_background_preflight"]
    for gid in ("1", "2", "3", "4"):
        # Local window is [144, 4144]; midpoint is 144 + (4144 - 144 + 1) // 2 = 2144.
        assert manual_preflight[gid]["effective"]["ranges"] == [[2144, 4144], [2144, 4144]]

    # range mode succeeds when [first, last] pair crop differs from the full cohort alignment,
    # and when scalar bounds sit near a leading crop without good_window_policy.
    range_grouping = dict(base.run.grouping, background_correction=True, background_mode="range")
    reordered = build_count_groups(
        _with_grouping(base, range_grouping), [3, 1, 4], lifetime_corrected=False
    )
    assert reordered[0].metadata["count_background_preflight"]["pair"]["status"] == "applied"
    assert reordered[0].time[0] == pytest.approx(0.013125, abs=1e-15)

    small_histograms = [
        Histogram(counts=np.full(100, 50.0), bin_width=0.1, t0_bin=2),
        Histogram(counts=np.full(100, 60.0), bin_width=0.1, t0_bin=20),
    ]
    small_run = Run(
        run_number=9102,
        histograms=small_histograms,
        grouping={
            "groups": {1: [1], 2: [2]},
            "t0_bin": 2,
            "first_good_bin": 4,
            "last_good_bin": 5,
            "background_correction": True,
            "background_mode": "range",
            "background_range": [25, 35],
        },
        metadata={"facility": "PSI"},
    )
    small_groups = build_count_groups(_dataset_for(small_run), [1, 2], lifetime_corrected=False)
    assert small_groups[0].metadata["count_background_preflight"]["pair"]["status"] == "applied"
    assert small_groups[0].metadata["count_fit_raw_windows"] == ((4, 4), (5, 5))


def test_pooled_multi_period_count_groups_retain_good_window_policy() -> None:
    run1_raw = synthetic_staggered_gps_run(
        forward_group=3, backward_group=4, n_bins=512, bunching_factor=1
    )
    run2_raw = synthetic_staggered_gps_run(
        forward_group=3, backward_group=4, n_bins=512, bunching_factor=1
    )
    run1 = replace(
        run1_raw,
        histograms=[replace(h, counts=np.round(h.counts)) for h in run1_raw.histograms],
    )
    run2 = replace(
        run2_raw,
        run_number=9102,
        histograms=[replace(h, counts=np.round(h.counts)) for h in run2_raw.histograms],
    )
    combined = combine_runs([run1, run2])
    pooled_ds = reduce_combined_run(combined)

    groups = build_count_groups(pooled_ds, [1, 2, 3, 4], lifetime_corrected=False)
    for group in groups:
        align = group.metadata["grouped_alignment"]
        raw_windows = group.metadata["count_fit_raw_windows"]
        assert align["acquired_detectors"]
        assert raw_windows[0][0] - align["common_t0_bin"] == 6
        assert raw_windows[-1][1] - align["common_t0_bin"] == 511 - 130
        assert group.time[0] == pytest.approx(6 * 0.00125, abs=1e-15)

    assert pooled_ds.run is not None
    manual_pooled = _with_grouping(
        pooled_ds,
        dict(
            pooled_ds.run.grouping,
            good_window_policy={"mode": "manual", "first_offset_bins": 20, "last_offset_bins": 300},
        ),
    )
    manual_groups = build_count_groups(manual_pooled, [1, 2, 3, 4], lifetime_corrected=False)
    for group in manual_groups:
        align = group.metadata["grouped_alignment"]
        raw_windows = group.metadata["count_fit_raw_windows"]
        assert align["acquired_detectors"]
        assert raw_windows[0][0] - align["common_t0_bin"] == 20
        assert raw_windows[-1][1] - align["common_t0_bin"] == 300
