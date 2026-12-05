"""Default series labelling (D10).

``<model> · <fit-range>[ · <group>]``: the model expression, the recipe's fit
window in its domain's unit, and an optional owning-group suffix. Two series
that still collide are separated by :func:`disambiguate_series_label`.
"""

from __future__ import annotations

from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.representation import (
    ChipSeriesDescriptor,
    FitSeries,
    RepresentationType,
    compact_member_range,
    compact_run_range,
    compact_series_chip_labels,
    default_joint_fit_label,
    default_series_label,
    disambiguate_series_label,
    joint_member_name,
    member_range,
    series_chip_metadata,
)
from asymmetry.core.representation.group import DataGroup

_FB = RepresentationType.TIME_FB_ASYMMETRY


def _model(names=("Exponential", "Constant")) -> dict:
    return CompositeModel(list(names), operators=["+"] * (len(names) - 1)).to_dict()


def _series(
    batch_id: str = "b",
    *,
    rep_type=_FB,
    model=None,
    runs=(1, 2),
    member_kind="runs",
    member_source_run=None,
    fit_range=(0.0, 6.0),
    group_id: str | None = None,
) -> FitSeries:
    return FitSeries(
        batch_id,
        rep_type,
        member_kind=member_kind,
        member_run_numbers=list(runs),
        member_source_run=member_source_run,
        canonical_model=model if model is not None else _model(),
        param_roles={"A": "local"},
        recipe={"fit_range": {"min": fit_range[0], "max": fit_range[1]}},
        group_id=group_id,
    )


# ── member range (still the auto-group / browser-highlight formatter) ─────────


def test_member_range_run_series():
    assert member_range(_series(runs=(2923, 2960, 2941))) == "2923–2960"
    assert member_range(_series(runs=(2960,))) == "2960"


def test_member_range_group_series_prefix():
    series = _series(
        member_kind="groups",
        runs=(-2961001, -2967001),
        member_source_run={-2961001: 2961, -2967001: 2967},
    )
    assert member_range(series) == "groups 2961–2967"


# ── default label ────────────────────────────────────────────────────────────


def test_default_series_label_model_and_time_range():
    assert default_series_label(_series()) == "Exponential + Constant · 0–6 µs"


def test_default_series_label_uses_the_frequency_unit():
    series = _series(rep_type=RepresentationType.FREQ_FFT, fit_range=(0.0, 20.0))
    assert default_series_label(series) == "Exponential + Constant · 0–20 MHz"


def test_default_series_label_keeps_fractional_bounds():
    assert default_series_label(_series(fit_range=(0.15, 8.0))).endswith("0.15–8 µs")


def test_default_series_label_omits_an_unbounded_window():
    assert default_series_label(_series(fit_range=(None, None))) == "Exponential + Constant"


def test_default_series_label_distinguishes_two_windows_of_one_model():
    """The window is what tells two runs of the same analysis apart (D3/D10)."""
    assert default_series_label(_series(fit_range=(0.0, 6.0))) != default_series_label(
        _series(fit_range=(0.0, 8.0))
    )


def test_default_series_label_appends_group_suffix():
    label = default_series_label(_series(), group_name="B = 60 G")
    assert label == "Exponential + Constant · 0–6 µs · B = 60 G"


def test_default_series_label_computed_series():
    """A model-less series still yields a sane default from its window alone."""
    scan = FitSeries(
        "s",
        _FB,
        member_run_numbers=[1, 2],
        canonical_model=None,
        recipe={"fit_range": {"min": 0.0, "max": 10.0}},
    )
    assert default_series_label(scan) == "0–10 µs"
    # Nothing to say at all still reads as something.
    assert default_series_label(FitSeries("s", _FB)) == "Series"


# ── disambiguation ───────────────────────────────────────────────────────────


def test_disambiguate_leaves_an_unused_label_alone():
    assert disambiguate_series_label("Exp · 0–6 µs", ["Other"]) == "Exp · 0–6 µs"
    assert disambiguate_series_label("Exp · 0–6 µs", []) == "Exp · 0–6 µs"


def test_disambiguate_counts_up_past_every_taken_label():
    taken = ["Exp", "Exp (2)", "Exp (3)"]
    assert disambiguate_series_label("Exp", taken) == "Exp (4)"


def test_disambiguate_skips_only_the_taken_suffixes():
    assert disambiguate_series_label("Exp", ["Exp", "Exp (3)"]) == "Exp (2)"


# ── joint fit default label ─────────────────────────────────────────────────


def test_default_joint_fit_label():
    assert default_joint_fit_label(["Ordered", "Para"]) == "Joint: Ordered + Para"


# ── joint fit member short name (Decision B, 2026-09-18) ────────────────────


def test_joint_member_name_prefers_the_series_own_label():
    series = _series()
    series.label = "Ordered"
    group = DataGroup("g", "low field")
    assert joint_member_name(series, group) == "Ordered"
    assert joint_member_name(series, None) == "Ordered"


def test_joint_member_name_ignores_a_label_that_merely_spells_the_default():
    """Some recording paths pin the fallback text as the label; that is no rename."""
    series = _series()
    group = DataGroup("g", "mid")
    series.label = default_series_label(series, group_name="mid")
    assert joint_member_name(series, group) == "mid"
    series.label = default_series_label(series)
    assert joint_member_name(series, group) == "mid"
    # A disambiguated default ("… (2)") is meaningful and is kept.
    series.label = default_series_label(series, group_name="mid") + " (2)"
    assert joint_member_name(series, group) == series.label


def test_joint_member_name_falls_back_to_the_data_group_name():
    series = _series()
    group = DataGroup("g", "low field")
    assert joint_member_name(series, group) == "low field"


def test_joint_member_name_falls_back_to_the_model_label_without_a_group():
    series = _series()
    assert joint_member_name(series, None) == "Exponential + Constant"


def test_joint_member_name_falls_back_to_series_with_no_model_or_group():
    scan = FitSeries("s", _FB, canonical_model=None)
    assert joint_member_name(scan, None) == "Series"


# ── compact series chip labels and tooltip metadata ──────────────────────────


def test_compact_run_range_handles_single_contiguous_and_gapped_sets():
    assert compact_run_range([]) == ""
    assert compact_run_range([2960]) == "2960"
    assert compact_run_range([1234, 1235, 1236, 1237]) == "1234–1237"
    assert compact_run_range([1237, 1234, 1236, 1235, 1235]) == "1234–1237"
    assert compact_run_range([1234, 1240]) == "1234, 1240"
    assert compact_run_range([2923, 2941, 2960]) == "2923…2960 (3)"
    assert compact_run_range([100, 101, 102, 105, 106]) == "100…106 (5)"


def test_compact_member_range_prefixes_detector_group_series():
    series = _series(
        member_kind="groups",
        runs=(-2961001, -2962001, -2965001),
        member_source_run={-2961001: 2961, -2962001: 2962, -2965001: 2965},
    )
    assert compact_member_range(series) == "groups 2961…2965 (3)"


def test_series_chip_metadata_reports_recorded_fit_range_and_member_counts():
    from asymmetry.core.io.periods import encode_period_run_number
    from asymmetry.core.representation.series import FitPublicationRef

    # Explicit recipe fit range + physical run count + compact run range (includes failed members).
    with_failed = _series(runs=(10, 11, 12), fit_range=(0.0, 12.0))
    with_failed.results_by_run = {
        10: {"success": True},
        11: {"success": False},
        12: {"success": True},
    }
    assert series_chip_metadata(with_failed) == ("Exponential + Constant", "0–12 µs", 3, "10–12")

    # Configured string fit_range stamped on member summaries wins over sampled attribution.
    grouped_text = _series(
        member_kind="groups",
        runs=(-2961001, -2961002, -2962001),
        member_source_run={-2961001: 2961, -2961002: 2961, -2962001: 2962},
        fit_range=(None, None),
    )
    grouped_text.results_by_run = {
        -2961001: {
            "fit_range": "0.100–8.000 µs",
            "input_attribution": {"min": 0.116, "max": 7.984},
        },
        -2961002: {
            "fit_range": "0.100–8.000 µs",
            "input_attribution": {"min": 0.116, "max": 7.984},
        },
        -2962001: {
            "fit_range": "0.100–8.000 µs",
            "input_attribution": {"min": 0.116, "max": 7.984},
        },
    }
    assert series_chip_metadata(grouped_text) == (
        "Exponential + Constant",
        "0.100–8.000 µs",
        2,
        "groups 2961–2962",
    )

    # Grouped Batch fit with numeric input_attribution bounds only.
    grouped_bounds = _series(runs=(10, 11), fit_range=(None, None))
    grouped_bounds.results_by_run = {
        10: {"input_attribution": {"min": 0.1, "max": 12.0}},
        11: {"input_attribution": {"min": 0.1, "max": 12.0}},
    }
    assert series_chip_metadata(grouped_bounds) == (
        "Exponential + Constant",
        "0.1–12 µs",
        2,
        "10–11",
    )

    # Close-but-different numeric bounds are compared before 3-decimal display rounding.
    close_diff = _series(runs=(10, 11), fit_range=(None, None))
    close_diff.results_by_run = {
        10: {"input_attribution": {"min": 0.0, "max": 6.0002}},
        11: {"input_attribution": {"min": 0.0, "max": 6.0004}},
    }
    assert series_chip_metadata(close_diff) == ("Exponential + Constant", "varies", 2, "10–11")

    # Differing string fit_range values report "varies".
    varied_text = _series(runs=(10, 11), fit_range=(None, None))
    varied_text.results_by_run = {
        10: {"fit_range": "0–8 µs"},
        11: {"fit_range": "0–12 µs"},
    }
    assert series_chip_metadata(varied_text) == ("Exponential + Constant", "varies", 2, "10–11")

    # Unrecorded fit range stays empty (never falsely claims "full").
    assert series_chip_metadata(_series(runs=(10, 11), fit_range=(None, None))) == (
        "Exponential + Constant",
        "",
        2,
        "10–11",
    )

    # Period-selected members from one physical run collapse to that run (Runs: 1234 (1)).
    p1 = encode_period_run_number(1234, 1)
    p2 = encode_period_run_number(1234, 2)
    period_series = _series(runs=(p1, p2), fit_range=(0.0, 6.0))
    period_series.results_by_run = {
        p1: {
            "input_attribution": {
                "effective_recipe": {"source": {"run_number": 1234, "data_period_number": 1}}
            }
        },
        p2: {
            "input_attribution": {
                "effective_recipe": {"source": {"run_number": 1234, "data_period_number": 2}}
            }
        },
    }
    assert compact_member_range(period_series) == "1234"
    assert series_chip_metadata(period_series) == ("Exponential + Constant", "0–6 µs", 1, "1234")
    # Also works via live source_run_overrides when results_by_run lacks effective_recipe.
    period_live = _series(runs=(p1, p2), fit_range=(0.0, 6.0))
    overrides = {p1: 1234, p2: 1234}
    assert compact_member_range(period_live, source_run_overrides=overrides) == "1234"
    assert series_chip_metadata(period_live, source_run_overrides=overrides) == (
        "Exponential + Constant",
        "0–6 µs",
        1,
        "1234",
    )

    # Shared Batch parameter trend counts source Batch fits with empty run range.
    shared_trend = FitSeries(
        "t",
        _FB,
        member_kind="trend",
        member_run_numbers=[1, 2, 3],
        canonical_model=None,
        shared_trend_sources={
            1: FitPublicationRef("b1", "pub-1"),
            2: FitPublicationRef("b2", "pub-2"),
            3: FitPublicationRef("b3", "pub-3"),
        },
    )
    assert series_chip_metadata(shared_trend) == ("", "", 3, "")


def test_compact_series_chip_labels_uses_run_ranges_and_disambiguates_collisions():
    a = _series("a", runs=(10, 11, 12), fit_range=(0.0, 8.0))
    b = _series("b", runs=(10, 11, 12), fit_range=(0.0, 6.0))
    c = _series("c", runs=(20, 21, 22), fit_range=(0.0, 6.0))
    renamed = _series("d", runs=(30, 31))
    renamed.label = "Cooldown"
    labels = compact_series_chip_labels(
        [
            ChipSeriesDescriptor(a, section_key="sec-1"),
            ChipSeriesDescriptor(b, section_key="sec-1"),
            ChipSeriesDescriptor(c, section_key="sec-1"),
            ChipSeriesDescriptor(renamed, section_key="sec-1"),
        ]
    )
    assert labels == {
        "a": "10–12 · 0–8 µs",
        "b": "10–12 · 0–6 µs",
        "c": "20–22",
        "d": "Cooldown",
    }


def test_compact_series_chip_labels_disambiguates_periods_model_then_ordinal():
    from asymmetry.core.io.periods import encode_period_run_number

    p1 = encode_period_run_number(1234, 1)
    p2 = encode_period_run_number(1234, 2)
    s_p1 = _series("p1", runs=(p1,), fit_range=(0.0, 6.0))
    s_p2 = _series("p2", runs=(p2,), fit_range=(0.0, 6.0))
    overrides = {p1: 1234, p2: 1234}
    assert compact_series_chip_labels(
        [
            ChipSeriesDescriptor(s_p1, section_key="p", source_run_overrides=overrides),
            ChipSeriesDescriptor(s_p2, section_key="p", source_run_overrides=overrides),
        ]
    ) == {"p1": "1234 · P1", "p2": "1234 · P2"}

    exp = _series("exp", runs=(10, 11), model=_model(("Exponential",)), fit_range=(0.0, 6.0))
    gauss = _series("gauss", runs=(10, 11), model=_model(("Gaussian",)), fit_range=(0.0, 6.0))
    dup = _series("dup", runs=(10, 11), model=_model(("Gaussian",)), fit_range=(0.0, 6.0))
    dup.label = default_series_label(dup) + " (2)"
    labels = compact_series_chip_labels(
        [
            ChipSeriesDescriptor(exp, section_key="s"),
            ChipSeriesDescriptor(gauss, section_key="s"),
            ChipSeriesDescriptor(dup, section_key="s"),
        ]
    )
    assert labels == {
        "exp": "10–11 · Exponential",
        "gauss": "10–11 · Gaussian",
        "dup": "10–11 · Gaussian (2)",
    }


def test_compact_series_chip_labels_uses_scan_name_for_single_chip_group_sections():
    """1-chip named data groups put the scan/group name on the chip; multi-chip keep run ranges."""
    s100 = _series("s100", runs=(2001, 2002, 2003), fit_range=(0.0, 10.0), group_id="g-100")
    s120 = _series("s120", runs=(2004, 2005, 2006), fit_range=(0.0, 10.0), group_id="g-120")
    custom = _series("custom", runs=(2007, 2008), fit_range=(0.0, 10.0), group_id="g-140")
    custom.label = "Cooldown"
    standalone = _series("solo", runs=(1001, 1002, 1003), fit_range=(0.0, 15.0))
    subset_standalone = _series("sub", runs=(2001, 2002), fit_range=(0.0, 10.0))
    multi_a = _series("m1", runs=(3001, 3002), fit_range=(0.0, 8.0), group_id="g-b60")
    multi_b = _series("m2", runs=(3001, 3002), fit_range=(0.0, 6.0), group_id="g-b60")

    labels = compact_series_chip_labels(
        [
            ChipSeriesDescriptor(s100, section_key="sec-100", group_suffix="Scan 100 K"),
            ChipSeriesDescriptor(s120, section_key="sec-120", group_suffix="Scan 120 K"),
            ChipSeriesDescriptor(custom, section_key="sec-140", group_suffix="Scan 140 K"),
            ChipSeriesDescriptor(standalone, section_key="sec-solo", group_suffix=None),
            ChipSeriesDescriptor(
                subset_standalone, section_key="sec-sub", group_suffix="Scan 100 K"
            ),
            ChipSeriesDescriptor(multi_a, section_key="sec-b60", group_suffix="B = 60 G"),
            ChipSeriesDescriptor(multi_b, section_key="sec-b60", group_suffix="B = 60 G"),
        ]
    )
    assert labels == {
        "s100": "Scan 100 K",
        "s120": "Scan 120 K",
        "custom": "Cooldown",
        "solo": "1001–1003",
        "sub": "2001–2002",
        "m1": "3001–3002 · 0–8 µs",
        "m2": "3001–3002 · 0–6 µs",
    }

    # Two distinct 1-chip groups with the same group name disambiguate by run range.
    dup_a = _series("da", runs=(10, 11), fit_range=(0.0, 6.0), group_id="g-a")
    dup_b = _series("db", runs=(20, 21), fit_range=(0.0, 6.0), group_id="g-b")
    assert compact_series_chip_labels(
        [
            ChipSeriesDescriptor(dup_a, section_key="sec-a", group_suffix="Temp scan"),
            ChipSeriesDescriptor(dup_b, section_key="sec-b", group_suffix="Temp scan"),
        ]
    ) == {"da": "Temp scan · 10–11", "db": "Temp scan · 20–21"}

    # Phase prefix is not duplicated when a sole phase chip already carries its phase name.
    phase_only = _series("ph", runs=(10, 11), fit_range=(0.0, 6.0), group_id="phase-1")
    assert compact_series_chip_labels(
        [
            ChipSeriesDescriptor(
                phase_only, section_key="sec-p", group_suffix="Low T", phase_prefix="Low T"
            )
        ]
    ) == {"ph": "Low T"}
