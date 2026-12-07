"""FitLog formatter + provenance enrichment (fit-workflow-diagnostics)."""

from __future__ import annotations

from asymmetry.core.data.reduction_recipe import EffectiveReductionRecipe
from asymmetry.core.fitting.fit_log import FitLog, enrich_summary_provenance


def _record() -> dict:
    return {
        "success": True,
        "objective": "gaussian",
        "chi_squared": 118.0,
        "reduced_chi_squared": 1.0,
        "parameters": {"A0": 0.19811, "sig": 0.05134},
        "uncertainties": {"A0": 0.00428, "sig": 0.00363},
        "uncertainties_asymmetric": {"sig": [-0.00375, 0.00352]},
        "quality": {
            "verdict": "good",
            "chi2_reduced": 1.0,
            "band_low": 0.74,
            "band_high": 1.30,
            "confidence": 0.95,
            "dof": 118,
        },
    }


def test_enrich_provenance_only_sets_provided_keys():
    summary = {"success": True}
    enrich_summary_provenance(
        summary, model_name="KuboToyabe", fit_range="0–12 µs", timestamp="2026-06-12T10:00:00"
    )
    assert summary["model_name"] == "KuboToyabe"
    assert summary["fit_range"] == "0–12 µs"
    assert summary["timestamp"] == "2026-06-12T10:00:00"
    assert "provenance" not in summary  # None-valued keys are not written
    # A second call does not erase earlier values.
    enrich_summary_provenance(summary, provenance="single")
    assert summary["model_name"] == "KuboToyabe"
    assert summary["provenance"] == "single"


def test_format_record_contains_verdict_and_asymmetric_errors():
    block = FitLog().format_record(_record(), title="Run 1234")
    assert "=== Run 1234 ===" in block
    assert "chi^2/nu = 1.0000" in block
    assert "(nu=118)" in block
    assert "[good" in block and "95%" in block
    # symmetric error rendered; sig also carries the asymmetric overlay.
    assert "A0" in block and "+/-" in block
    assert "+0.00352 / -0.00375" in block


def test_format_record_preserves_fractional_confidence():
    record = _record()
    record["quality"]["confidence"] = 0.999
    assert "at 99.9%" in FitLog().format_record(record)


def test_format_record_tolerates_minimal_legacy_record():
    block = FitLog().format_record({"parameters": {"A0": 0.2}})
    assert "A0" in block
    assert "=== Fit ===" in block  # no timestamp -> bare title
    assert "Data: not recorded" in block


def test_format_record_reports_units_and_recorded_reduction(tmp_path):
    recipe = EffectiveReductionRecipe.from_dict(
        {
            "version": 1,
            "operation": "fb_asymmetry",
            "source": {"run_number": 1234, "source_file": str(tmp_path / "run1234.nxs")},
            "groups": {"forward": [0, 1], "backward": [2, 3]},
            "alignment": {"common_t0_bin": 0},
            "t0_time_us": 0.005,
            "good_window": {"first": 0, "last": 250},
            "alpha": 1.025,
            "corrections": {
                "deadtime": {"requested": "from_file", "status": "applied"},
                "background": {"requested": "none", "status": "off"},
            },
        }
    )
    record = {
        "parameters": {"Delta": 0.394, "beta": 0.75},
        "uncertainties": {"Delta": 0.003},
        "input_attribution": {"effective_recipe": recipe.to_dict()},
    }
    assert FitLog().format_record(record).splitlines()[2:] == [
        "Data:",
        "  Run: 1234",
        "  Source file: run1234.nxs",
        "  Pair: forward [0, 1], backward [2, 3]",
        "  t0: bin 0 (0.005 µs)",
        "  First good bin: 0",
        "  Last good bin: 250",
        "  α: 1.025",
        "  Deadtime: from_file (applied)",
        "  Background: none (off)",
        "",
        "  Delta = 0.394 +/- 0.003 µs⁻¹",
        "  beta  = 0.75",
    ]


def test_format_record_reports_partial_recipe_fields_individually():
    record = {
        "input_attribution": {
            "effective_recipe": {
                "version": 1,
                "operation": "quick_fb_asymmetry",
                "source": {"run_number": 1234},
                "groups": {"forward": [0]},
                "good_window": {"last": 20},
                "corrections": {"deadtime": "off"},
            }
        }
    }
    assert FitLog().format_record(record).splitlines()[2:] == [
        "Data:",
        "  Run: 1234",
        "  Source file: not recorded",
        "  Pair: forward [0], backward not recorded",
        "  t0: not recorded",
        "  First good bin: not recorded",
        "  Last good bin: 20",
        "  α: not recorded",
        "  Deadtime: off",
        "  Background: not recorded",
    ]


def test_format_record_identifies_transformed_constituent_sources():
    recipe = {
        "version": 1,
        "operation": "rotate_transverse",
        "inputs": [
            {
                "version": 1,
                "operation": "fb_asymmetry",
                "source": {"run_number": 1234, "source_file": r"Z:\captured\run1234.nxs"},
                "alpha": 1.2,
                "constituents": [
                    {
                        "source": {
                            "run_number": 4321,
                            "data_period_number": 2,
                            "source_file": "/captured/run4321.nxs",
                        },
                        "input_number": 2,
                        "coefficient": -1.0,
                    }
                ],
            },
            None,
        ],
    }
    text = FitLog().format_record({"input_attribution": {"effective_recipe": recipe}})
    assert "  Input 1:" in text
    assert "    Source file: run1234.nxs" in text
    assert "Data period:" not in text
    assert "    α: 1.2" in text
    assert (
        "    Source term: constituent, run 4321, run4321.nxs, period 2, input 2, coefficient -1.0"
        in text
    )
    assert "  Input 2: not recorded" in text
    assert "captured" not in text


def test_format_record_preserves_signed_periods_from_the_same_acquisition():
    recipe = {
        "version": 1,
        "operation": "green-red",
        "period_coefficients": {"green": 1, "red": -1},
        "periods": {
            period: {
                "version": 1,
                "operation": "fb_asymmetry",
                "source": {
                    "run_number": 1234,
                    "source_file": "/private/run1234.nxs",
                    "data_period_number": data_period,
                    "dae_period_number": dae_period,
                },
            }
            for period, data_period, dae_period in (("green", 1, 2), ("red", 2, 1))
        },
    }
    text = FitLog().format_record({"input_attribution": {"effective_recipe": recipe}})
    green, red = text.split("  Period red (coefficient -1):")
    assert "  Period green (coefficient 1):" in green
    assert "    Source file: run1234.nxs\n    Data period: 1\n    DAE period: 2" in green
    assert "    Source file: run1234.nxs\n    Data period: 2\n    DAE period: 1" in red
    assert "/private/" not in text


def test_format_record_preserves_partial_source_terms_without_default_coefficients():
    recipe = {
        "version": 1,
        "operation": "red",
        "period_coefficients": {"red": None},
        "periods": {
            "red": {
                "constituents": [
                    {"source": {"run_number": 1234}, "coefficient": -2},
                    {"source": {"source_file": "/private/other.nxs"}, "input_number": 2},
                ]
            }
        },
    }
    text = FitLog().format_record({"input_attribution": {"effective_recipe": recipe}})
    assert "Period red (coefficient not recorded):" in text
    assert "Source term: constituent, run 1234, not recorded, coefficient -2" in text
    assert (
        "Source term: constituent, run not recorded, other.nxs, input 2, coefficient not recorded"
        in text
    )
    assert "/private/" not in text


def test_format_record_flags_non_convergence():
    block = FitLog().format_record({"success": False, "parameters": {}})
    assert "did not converge" in block


def test_format_report_joins_multiple_records():
    records = [_record() | {"producing_version": "0.29.0"}, {"parameters": {"x": 1.0}}]
    report = FitLog().format_report(records, header="Latest fits", titles=["Run A", "Run B"])
    assert report.startswith("Latest fits")
    assert "=== Run A ===\nAsymmetry version: 0.29.0\n" in report
    assert "=== Run B ===\nAsymmetry version: unknown\n" in report
    assert report.endswith("\n")


def test_format_report_labels_historical_records_without_modifying_them():
    record = _record()
    report = FitLog().format_report(
        [record, record], titles=["Saved fit", "Current fit"], historical=[True, False]
    )
    saved, current = report.split("=== Current fit ===")
    assert (
        "Status: historical — observations, source context, or computation are different or unverified"
        in saved
    )
    assert "Status: historical" not in current
    assert record == _record()


def test_poisson_log_uses_recorded_objective_and_unknown_has_no_verdict():
    record = _record()
    record.update(objective="poisson", quality=None, quality_reason="Sparse Poisson counts.")
    text = FitLog().format_record(record)
    assert "Poisson deviance/nu = 1.0000" in text
    assert "Sparse Poisson counts." in text
    record["objective"] = None
    record["quality"] = {"verdict": "good"}
    text = FitLog().format_record(record)
    assert "Fit statistic/nu = 1.0000" in text
    assert "[good" not in text


def test_format_record_reports_original_data_and_dae_periods_for_all_modes_and_mappings(tmp_path):
    from asymmetry.core.io import load
    from asymmetry.core.io.periods import combine_mapped_periods
    from asymmetry.core.transform.preparation import prepare_histogram_asymmetry
    from tests.io.test_reduction_recipe import write_two_period_dae_nexus

    path = write_two_period_dae_nexus(tmp_path / "periods.nxs")
    dataset = load(str(path))
    run = dataset.run

    def report_for(target_run, mode):
        target_run.grouping["period_mode"] = mode
        reduced = prepare_histogram_asymmetry(target_run, merge=1, facility=None, reference=None)
        return FitLog().format_record(
            {"input_attribution": {"effective_recipe": reduced.effective_recipe.to_dict()}}
        )

    red_text = report_for(run, "red")
    assert "    Data period: 1\n    DAE period: 2\n" in red_text
    assert "Reduced period:" not in red_text
    assert "period 1, DAE period 2, input 1, coefficient 1.0" in red_text

    green_text = report_for(run, "green")
    assert "    Data period: 2\n    DAE period: 4\n" in green_text
    assert "Data period: 1" not in green_text
    assert "DAE period: 2" not in green_text
    assert "Reduced period:" not in green_text
    assert "period 2, DAE period 4, input 2, coefficient 1.0" in green_text

    diff_text = report_for(run, "green_minus_red")
    green_block, red_block = diff_text.split("  Period red (coefficient -1):")
    assert "  Period green (coefficient 1):" in green_block
    assert "    Data period: 2\n    DAE period: 4\n" in green_block
    assert "Data period: 1" not in green_block
    assert "    Data period: 1\n    DAE period: 2\n" in red_block
    assert "Data period: 2" not in red_block

    sum_text = report_for(run, "green_plus_red")
    assert "Data period:" not in sum_text
    assert "DAE period:" not in sum_text
    assert "Reduced period:" not in sum_text
    assert "period 1, DAE period 2, input 1, coefficient 1.0" in sum_text
    assert "period 2, DAE period 4, input 2, coefficient 1.0" in sum_text

    ignored = combine_mapped_periods(dataset, {1: "ignore", 2: "red"})
    ignored_text = report_for(ignored.run, "red")
    assert "    Data period: 2\n    DAE period: 4\n" in ignored_text
    assert "Data period: 1" not in ignored_text
    assert "Reduced period:" not in ignored_text

    swapped = combine_mapped_periods(dataset, {1: "green", 2: "red"})
    swapped_red = report_for(swapped.run, "red")
    swapped_green = report_for(swapped.run, "green")
    assert "    Data period: 2\n    DAE period: 4\n" in swapped_red
    assert "    Data period: 1\n    DAE period: 2\n" in swapped_green

    pooled = combine_mapped_periods(dataset, {1: "red", 2: "red"})
    pooled_text = report_for(pooled.run, "red")
    assert "Data period:" not in pooled_text
    assert "DAE period:" not in pooled_text
    assert "Reduced period:" not in pooled_text
    assert "period 1, DAE period 2, input 1, coefficient 1.0" in pooled_text
    assert "period 2, DAE period 4, input 2, coefficient 1.0" in pooled_text


def test_format_record_labels_reduced_only_period_and_repairs_historical_container_mismatch():
    from asymmetry.core.data.combine import combine_runs, reduce_combined_run
    from asymmetry.core.io.periods import period_run
    from asymmetry.core.transform.preparation import prepare_histogram_asymmetry
    from tests.core.test_binning_entry_points import _run
    from tests.core.test_workflow_reduction import _two_period_run

    run = _two_period_run()
    for index, mode, expected_slot in ((0, "red", 1), (1, "green", 2)):
        run.grouping["period_mode"] = mode
        reduced = prepare_histogram_asymmetry(run, merge=1, facility=None, reference=None)
        text = FitLog().format_record(
            {"input_attribution": {"effective_recipe": reduced.effective_recipe.to_dict()}}
        )
        assert f"    Reduced period: {expected_slot}\n" in text
        assert "Data period:" not in text
        assert "DAE period:" not in text
        assert f"reduced period {expected_slot}, coefficient 1.0" in text

        extracted = period_run(run, index)
        extracted_reduced = prepare_histogram_asymmetry(
            extracted, merge=1, facility=None, reference=None
        )
        extracted_text = FitLog().format_record(
            {
                "input_attribution": {
                    "effective_recipe": extracted_reduced.effective_recipe.to_dict()
                }
            }
        )
        assert f"    Reduced period: {expected_slot}\n" in extracted_text
        assert "Data period:" not in extracted_text
        assert "DAE period:" not in extracted_text
        assert f"reduced period {expected_slot}, coefficient 1.0" in extracted_text

    run.grouping["period_mode"] = "green_plus_red"
    summed = prepare_histogram_asymmetry(run, merge=1, facility=None, reference=None)
    sum_text = FitLog().format_record(
        {"input_attribution": {"effective_recipe": summed.effective_recipe.to_dict()}}
    )
    assert "Data period:" not in sum_text
    assert "Reduced period:" not in sum_text
    assert "reduced period 1, coefficient 1.0" in sum_text
    assert "reduced period 2, coefficient 1.0" in sum_text

    # Pre-existing historical recipe where container source disagrees with the single constituent.
    historical_recipe = {
        "version": 1,
        "operation": "green",
        "period_coefficients": {"green": 1},
        "periods": {
            "green": {
                "version": 1,
                "operation": "fb_asymmetry",
                "source": {
                    "run_number": 24680,
                    "source_file": "synthetic_two_period.nxs",
                    "data_period_number": 1,
                    "dae_period_number": 2,
                },
                "constituents": [
                    {
                        "source": {
                            "run_number": 24680,
                            "source_file": "synthetic_two_period.nxs",
                            "data_period_number": 2,
                            "dae_period_number": 4,
                        },
                        "input_number": 2,
                        "period_number": 2,
                        "coefficient": 1.0,
                    }
                ],
            }
        },
    }
    historical_text = FitLog().format_record(
        {"input_attribution": {"effective_recipe": historical_recipe}}
    )
    assert "    Data period: 2\n    DAE period: 4\n" in historical_text
    assert "Data period: 1" not in historical_text
    assert "DAE period: 2" not in historical_text
    assert "Reduced period:" not in historical_text

    # Run arithmetic with a single active constituent and no period metadata must not promote
    # constituent ordinal member["period_number"] to Data period: or period 1.
    run_a = _run([90, 80, 70, 60], [60, 50, 40, 30])
    run_b = _run([85, 75, 65, 55], [55, 45, 35, 25])
    run_a.run_number = 7001
    run_b.run_number = 7002
    combined_single = reduce_combined_run(combine_runs([run_a, run_b], scales=[1.0, 0.0]))
    combined_text = FitLog().format_record(
        {"input_attribution": {"effective_recipe": combined_single.effective_recipe.to_dict()}}
    )
    assert "Data period:" not in combined_text
    assert "Reduced period:" not in combined_text
    assert ", period 1" not in combined_text

    # When container metadata carries Red's original period on a held-period-only run,
    # Green and G+R must not inherit it, and Red keeps its evidenced Data/DAE period without Reduced period.
    run.metadata.update(data_period_number=1, dae_period_number=2, period_number=1)
    run.grouping["period_mode"] = "red"
    red_evidenced = FitLog().format_record(
        {
            "input_attribution": {
                "effective_recipe": prepare_histogram_asymmetry(
                    run, merge=1, facility=None, reference=None
                ).effective_recipe.to_dict()
            }
        }
    )
    assert "    Data period: 1\n    DAE period: 2\n" in red_evidenced
    assert "Reduced period:" not in red_evidenced

    run.grouping["period_mode"] = "green"
    green_no_leak = FitLog().format_record(
        {
            "input_attribution": {
                "effective_recipe": prepare_histogram_asymmetry(
                    run, merge=1, facility=None, reference=None
                ).effective_recipe.to_dict()
            }
        }
    )
    assert "    Reduced period: 2\n" in green_no_leak
    assert "Data period:" not in green_no_leak
    assert "DAE period:" not in green_no_leak

    # A recipe carrying both data_period_number and reduced_period_number omits Reduced period:.
    both_recipe = {
        "version": 1,
        "operation": "fb_asymmetry",
        "source": {
            "run_number": 24680,
            "source_file": "synthetic_two_period.nxs",
            "data_period_number": 2,
            "dae_period_number": 4,
            "reduced_period_number": 1,
        },
        "reference": {
            "run_number": 24681,
            "source_file": "synthetic_ref.nxs",
            "reduced_period_number": 2,
        },
    }
    both_text = FitLog().format_record({"input_attribution": {"effective_recipe": both_recipe}})
    assert "  Data period: 2\n  DAE period: 4\n" in both_text
    assert "Reduced period:" not in both_text
    assert "Source term: reference, run 24681, synthetic_ref.nxs, reduced period 2" in both_text


def test_format_record_guards_singleton_arithmetic_explicit_none_and_headerless_mapping(tmp_path):
    from copy import deepcopy

    import numpy as np

    from asymmetry.core.data.combine import combine_runs, reduce_combined_run
    from asymmetry.core.data.dataset import MuonDataset
    from asymmetry.core.io import load
    from asymmetry.core.io.periods import combine_mapped_periods
    from asymmetry.core.transform.preparation import prepare_histogram_asymmetry
    from tests.core.test_binning_entry_points import _run
    from tests.core.test_workflow_reduction import _two_period_run
    from tests.io.test_reduction_recipe import write_two_period_dae_nexus

    # 1. Singleton scaled arithmetic keeps run B's selectors strictly on its Source term:.
    first = load(str(write_two_period_dae_nexus(tmp_path / "a" / "a.nxs")))
    second = load(str(write_two_period_dae_nexus(tmp_path / "b" / "b.nxs")))
    singleton = combine_runs([first.run, second.run], scales=[0.0, 2.0], run_number=999)
    singleton.grouping["period_mode"] = "green"
    singleton_text = FitLog().format_record(
        {
            "input_attribution": {
                "effective_recipe": reduce_combined_run(singleton).effective_recipe.to_dict()
            }
        }
    )
    assert "    Run: 999\n" in singleton_text
    assert "Data period:" not in singleton_text
    assert "DAE period:" not in singleton_text
    assert "Reduced period:" not in singleton_text
    assert "b.nxs, period 2, DAE period 4, input 2, coefficient 2.0" in singleton_text

    # 2. Combined held-only Green terms say reduced period 2 with no leaked Red DAE slot.
    held_a = _two_period_run()
    held_b = deepcopy(held_a)
    held_a.run_number = 6201
    held_b.run_number = 6202
    held_a.metadata.update(run_number=6201, data_period_number=1, dae_period_number=3)
    held_b.metadata.update(run_number=6202)
    combined_held = combine_runs([held_a, held_b], sign=1, run_number=6299)
    combined_held.grouping["period_mode"] = "green"
    held_text = FitLog().format_record(
        {
            "input_attribution": {
                "effective_recipe": reduce_combined_run(combined_held).effective_recipe.to_dict()
            }
        }
    )
    assert "Data period:" not in held_text
    assert "DAE period" not in held_text
    assert "Reduced period:" not in held_text
    assert held_text.count("reduced period 2,") == 2

    # 3. Explicit data_period_number=None must not fall back to legacy period_number.
    explicit_none_recipe = {
        "version": 1,
        "operation": "fb_asymmetry",
        "source": {
            "run_number": 24680,
            "source_file": "synthetic.nxs",
            "data_period_number": None,
            "period_number": 2,
        },
        "constituents": [
            {
                "source": {
                    "run_number": 24681,
                    "source_file": "other.nxs",
                    "data_period_number": None,
                    "period_number": 2,
                },
                "coefficient": 2.0,
            }
        ],
    }
    explicit_none_text = FitLog().format_record(
        {"input_attribution": {"effective_recipe": explicit_none_recipe}}
    )
    assert "Data period:" not in explicit_none_text
    assert ", period 2" not in explicit_none_text

    # 4. Headerless mapped inputs print Reduced period: 1 / 2 and omit block period when pooled.
    raw_a = _run([90, 80, 70, 60], [60, 50, 40, 30])
    raw_b = _run([85, 75, 65, 55], [55, 45, 35, 25])
    for raw in (raw_a, raw_b):
        raw.run_number = 8200
        raw.metadata = {"run_number": 8200}
    headerless = [
        MuonDataset(np.zeros(1), np.zeros(1), np.ones(1), run=r, metadata=r.metadata)
        for r in (raw_a, raw_b)
    ]
    mapped = combine_mapped_periods(headerless, {1: "red", 2: "green"})
    for mode, slot in (("red", 1), ("green", 2)):
        mapped.run.grouping["period_mode"] = mode
        text = FitLog().format_record(
            {
                "input_attribution": {
                    "effective_recipe": prepare_histogram_asymmetry(
                        mapped.run, merge=1, facility=None, reference=None
                    ).effective_recipe.to_dict()
                }
            }
        )
        assert f"    Reduced period: {slot}\n" in text
        assert "Data period:" not in text
    mapped.run.grouping["period_mode"] = "green_plus_red"
    sum_text = FitLog().format_record(
        {
            "input_attribution": {
                "effective_recipe": prepare_histogram_asymmetry(
                    mapped.run, merge=1, facility=None, reference=None
                ).effective_recipe.to_dict()
            }
        }
    )
    assert "Data period:" not in sum_text
    assert "Reduced period:" not in sum_text
    pooled = combine_mapped_periods(headerless, {1: "red", 2: "red"})
    pooled_text = FitLog().format_record(
        {
            "input_attribution": {
                "effective_recipe": prepare_histogram_asymmetry(
                    pooled.run, merge=1, facility=None, reference=None
                ).effective_recipe.to_dict()
            }
        }
    )
    assert "Data period:" not in pooled_text
    assert "Reduced period:" not in pooled_text
