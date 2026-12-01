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
