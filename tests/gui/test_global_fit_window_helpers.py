"""Unit tests for pure table-formatting and export helpers in global_fit_window_helpers."""

from __future__ import annotations

import csv
import io
import math

import pytest

pytestmark = [pytest.mark.gui]

pytest.importorskip("PySide6")

from asymmetry.core.fitting.parameter_models import CrossGroupFitResult  # noqa: E402
from asymmetry.core.fitting.parameters import Parameter, ParameterSet  # noqa: E402
from asymmetry.gui.windows.global_fit_window_helpers import (  # noqa: E402
    build_global_table_rows,
    format_value_with_error,
    global_table_csv,
    global_table_latex,
    global_table_tsv,
    uncertainty_trust_flag,
)


def _degenerate_result() -> CrossGroupFitResult:
    return CrossGroupFitResult(
        success=True,
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        global_parameters=ParameterSet([Parameter("A", value=1.7e-5), Parameter("c", value=0.15)]),
        global_uncertainties={"A": 616.0, "c": 0.005},
        local_parameters={"g0": ParameterSet(), "g1": ParameterSet()},
    )


def test_format_value_with_error_edge_cases() -> None:
    assert format_value_with_error(63.4, 2.1) == "63(2)"
    assert format_value_with_error(0.0674, 0.0031) == "0.067(3)"
    assert format_value_with_error(5.0, 0.0) == "5"
    assert format_value_with_error(5.0, float("nan")) == "5"
    assert format_value_with_error(5.0, None) == "5"
    assert format_value_with_error(1.23, 0.012) == "1.230(12)"
    assert format_value_with_error(float("nan"), 0.1) == "nan"


def test_math_isfinite_guard() -> None:
    assert not math.isnan(float(format_value_with_error(1.0, 0.1).split("(")[0]))


def test_uncertainty_trust_flag_helper() -> None:
    assert uncertainty_trust_flag(1.7e-5, 616.0) == "degenerate"
    assert uncertainty_trust_flag(0.15, 0.005) == ""
    assert uncertainty_trust_flag(1.0, float("nan")) == "degenerate"
    assert uncertainty_trust_flag(1.0, None) == ""
    assert uncertainty_trust_flag(1.0, 3.0) == ""
    assert uncertainty_trust_flag(1.0, 3.0001) == "degenerate"


def test_latex_export_content() -> None:
    result = CrossGroupFitResult(
        success=True,
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        global_parameters=ParameterSet([Parameter("Lambda", value=63.4)]),
        global_uncertainties={"Lambda": 2.1},
        fixed_parameters=ParameterSet([Parameter("c", value=0.5)]),
    )
    latex = global_table_latex(result, parameter_name="Lambda")
    assert "\\toprule" in latex
    assert "\\midrule" in latex
    assert "\\bottomrule" in latex
    assert "63(2)" in latex
    assert "[fixed]" in latex


def test_tsv_and_rows_helpers() -> None:
    result = CrossGroupFitResult(
        success=True,
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        global_parameters=ParameterSet([Parameter("Lambda", value=0.12)]),
        global_uncertainties={"Lambda": 0.005},
        fixed_parameters=ParameterSet([Parameter("c", value=0.5)]),
    )
    rows = build_global_table_rows(result)
    assert len(rows) == 2
    assert rows[0]["name"] == "Lambda"
    assert rows[0]["fixed"] is False
    assert rows[1]["fixed"] is True
    tsv = global_table_tsv(result)
    assert tsv.count("\n") >= 3


def test_tsv_export_has_combined_and_flag_columns() -> None:
    result = _degenerate_result()
    tsv = global_table_tsv(result)
    header = tsv.splitlines()[0]
    assert header == "Parameter\tValue\tUncertainty\tValue(err)\tFlag\tUnits"
    a_line = next(line for line in tsv.splitlines() if line.split("\t")[0].startswith("A"))
    cells = a_line.split("\t")
    assert cells[4] == "degenerate"
    assert cells[3]


def test_csv_export_has_combined_and_flag_columns() -> None:
    result = _degenerate_result()
    csv_text = global_table_csv(result)
    reader = list(csv.reader(io.StringIO(csv_text)))
    assert reader[0] == ["Parameter", "Value", "Uncertainty", "Value(err)", "Flag", "Units"]
    a_row = next(r for r in reader[1:] if r[0] == "A")
    assert a_row[4] == "degenerate"
    assert a_row[3]
    c_row = next(r for r in reader[1:] if r[0] == "c")
    assert c_row[4] == ""
