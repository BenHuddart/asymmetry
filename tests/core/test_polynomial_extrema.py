"""Analytic and independent Monte Carlo checks of fitted trend extrema."""

from __future__ import annotations

import json

import numpy as np
import pytest

from asymmetry import cli
from asymmetry.core import computation
from asymmetry.core.fitting.parameter_models import ParameterCompositeModel
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.fitting.trend_result import ColumnErrorSource, ParameterModelFitResult
from asymmetry.core.workflow.series import TrendTable
from asymmetry.core.workflow.trend_fit import fit_trend
from asymmetry.core.workflow.workdir import WorkDir


def _extrema(expression, coefficients, *, support=((-0.4, 0.4),), **result_fields):
    from asymmetry.core.fitting.polynomial_extrema import polynomial_extrema

    model = ParameterCompositeModel.from_expression(expression)
    result = ParameterModelFitResult(
        parameters=ParameterSet(
            [
                Parameter(name, value, fixed=(name == "c0"))
                for name, value in zip(model.param_names, coefficients, strict=True)
            ]
        ),
        **({"success": True, "column_error_source": ColumnErrorSource.SUPPLIED} | result_fields),
    )
    return polynomial_extrema(model, result, support)


def test_cubic_location_error_matches_independent_seeded_sampling():
    # 2x² + x³ has its minimum at 0. Shift it left by 0.06 A.
    c0, c1, c2, c3 = 0.007416, 0.2508, 2.18, 1.0
    covariance = np.array([[1e-6, 5e-7, 3e-6], [5e-7, 1e-6, 2e-6], [3e-6, 2e-6, 1e-4]])
    names = ["c3", "c1", "c2"]  # Deliberately different from the model's order.
    (minimum,) = _extrema("Cubic", (c0, c1, c2, c3), covariance=(names, covariance.tolist()))
    rng = np.random.default_rng(862)
    q3, q1, q2 = rng.multivariate_normal([c3, c1, c2], covariance, size=30_000).T
    # Solve 3q3*x² + 2q2*x + q1 = 0 directly for each sampled fit.
    sampled = -q1 / (q2 + np.sqrt(q2**2 - 3.0 * q3 * q1))

    assert minimum.kind == "minimum"
    assert minimum.x == pytest.approx(-0.06, abs=1e-9)
    assert minimum.x_err == pytest.approx(sampled.std(ddof=1), rel=0.05)


@pytest.mark.parametrize(
    ("expression", "coefficients", "expected"),
    [
        ("Cubic", (0.0, -0.03, 0.0, 1.0), [("maximum", -0.1), ("minimum", 0.1)]),
        ("Cubic", (0.0, 0.03, 0.0, 1.0), []),
        ("Cubic", (0.0, 0.046875, -0.375, 1.0), []),  # (x - 1/8)³
        ("Cubic", (0.0, 3 * 0.11**2, -3 * 0.11, 1.0), []),
        ("Quartic", (0.0, -0.0078125, 0.09375, -0.5, 1.0), [("minimum", 0.125)]),
        ("Quadratic + Constant", (0.0, 0.0, 1.0, 2.0), []),
    ],
)
def test_only_polynomial_extrema_are_reported(expression, coefficients, expected):
    extrema = _extrema(expression, coefficients)
    assert [point.kind for point in extrema] == [kind for kind, _ in expected]
    assert [point.x for point in extrema] == pytest.approx([x for _, x in expected], abs=1e-9)
    assert all(point.x_err is None for point in extrema)


@pytest.mark.parametrize(
    "covariance",
    [
        None,
        (["c1"], [[1.0]]),  # No covariance for the free quadratic coefficient.
        (["c1", "c2"], [[1.0, 0.0], [0.0, float("nan")]]),
        (["c1", "c2"], [[1.0, 2.0], [2.0, 1.0]]),  # Indefinite covariance.
    ],
)
def test_missing_or_invalid_covariance_preserves_location(covariance):
    (point,) = _extrema("Quadratic", (1.0, 0.25, 1.0), covariance=covariance)
    assert point.x == pytest.approx(-0.125, abs=1e-9)
    assert point.x_err is None


def test_flat_extremum_has_no_delta_error_even_with_covariance():
    (minimum,) = _extrema(
        "Quartic",
        (0.0, -0.0078125, 0.09375, -0.5, 1.0),
        covariance=(["c1", "c2", "c3", "c4"], np.eye(4).tolist()),
    )
    assert minimum.x == pytest.approx(0.125, abs=1e-9)
    assert minimum.x_err is None


@pytest.mark.parametrize(
    "support",
    [((-0.4, 0.0), (0.3, 0.4)), ((0.125, 0.4),), ((float("nan"), 0.4),), ((0.3, -0.4),)],
)
def test_excluded_boundaries_and_invalid_support_have_no_extrema(support):
    assert not _extrema("Quadratic", (1.0, -0.25, 1.0), support=support)


def _synthetic_trend() -> TrendTable:
    return TrendTable(
        order_key="current",
        columns=["key", "x", "A", "A_err", "flags"],
        rows=[
            {
                "key": str(i),
                "x": x,
                "A": 1.0 + 2.0 * (x + 0.06) ** 2 + (x + 0.06) ** 3,
                "A_err": 0.002,
                "params_at_bound": [],
                "flags": [],
            }
            for i, x in enumerate(np.linspace(-0.3, 0.3, 13), start=100)
        ],
    )


def test_workflow_extrema_use_the_rows_effectively_fitted():
    trend = _synthetic_trend()
    fit = fit_trend(trend, "A", "Cubic")
    (minimum,) = fit.extrema
    assert minimum.x == pytest.approx(-0.06, abs=1e-9)
    assert minimum.x_err > 0.0

    excluded = [row["key"] for row in trend.rows if row["x"] < -0.06]
    assert not fit_trend(trend, "A", "Cubic", exclude=excluded).extrema
    for row in trend.rows:
        if row["x"] < -0.06:
            row["A_err"] = 0.0
    assert not fit_trend(trend, "A", "Cubic").extrema


def test_cli_reports_the_fitted_extremum_in_text_and_json(tmp_path, capsys):
    workdir = WorkDir(tmp_path / "work")
    workdir.write_series(
        "scan",
        {
            "name": "scan",
            "kind": "series",
            "computation_revision": computation.COMPUTATION_REVISION,
            "expression": "Constant",
            "free_params": ["A"],
            "trend": _synthetic_trend().to_dict(),
            "trend_fits": {},
        },
    )
    args = [
        "trend",
        str(tmp_path),
        "--workdir",
        str(workdir.root),
        "--series",
        "scan",
        "--model",
        "Cubic",
        "--param",
        "A",
    ]
    cli.main([*args, "--json"])
    (point,) = json.loads(capsys.readouterr().out)["fit"]["extrema"]
    assert point["kind"] == "minimum"
    assert point["x"] == pytest.approx(-0.06, abs=1e-9)
    assert point["x_err"] > 0.0

    cli.main(args)
    assert "Fitted minimum at current = -0.06 ±" in capsys.readouterr().out
    cli.main([*args, "--fix", "c1=0.2508", "--fix", "c2=2.18", "--fix", "c3=1"])
    assert "Fitted minimum at current = -0.06\n" in capsys.readouterr().out


@pytest.mark.parametrize(
    "fields",
    [
        {"error_mode": "none"},
        {"params_at_bound": ("c2",)},
        {"covariance": (["c1", "c2"], [[1.0, 0.1], [0.2, 1.0]])},
    ],
)
def test_unusable_uncertainty_keeps_the_extremum(fields):
    covariance = (["c1", "c2"], [[1.0, 0.0], [0.0, 1.0]])
    (point,) = _extrema("Quadratic", (0.0, -0.25, 1.0), **({"covariance": covariance} | fields))
    assert point.x == pytest.approx(0.125)
    assert point.x_err is None


def test_failed_result_and_nonfinite_coefficients_have_no_extrema():
    assert not _extrema("Quadratic", (0.0, -0.25, 1.0), success=False)
    assert not _extrema("Quadratic", (float("nan"), -0.25, 1.0))


@pytest.mark.parametrize("limit", [50.0, 100.0])
def test_local_curvature_uncertainty_does_not_depend_on_remote_polynomial_terms(limit):
    from asymmetry.core.fitting.polynomial_extrema import polynomial_extrema

    model = ParameterCompositeModel(["Sextic"])
    result = ParameterModelFitResult(
        success=True,
        parameters=ParameterSet(
            [
                Parameter(name, value, fixed=(name != "c1"))
                for name, value in zip(model.param_names, (0, 0, 1, 0, 0, 0, 1), strict=True)
            ]
        ),
        covariance=(["c1"], [[0.04]]),
        column_error_source=ColumnErrorSource.SUPPLIED,
    )
    (point,) = polynomial_extrema(model, result, [(-limit, limit)])
    assert point.kind == "minimum"
    assert point.x == 0.0
    assert point.x_err == pytest.approx(0.1)


def test_historical_column_with_unknown_weights_keeps_location_without_error():
    (point,) = _extrema(
        "Quadratic",
        (0.0, -0.25, 1.0),
        covariance=(["c1", "c2"], [[0.04, 0], [0, 0.04]]),
        column_error_source=None,
    )
    assert point.x == pytest.approx(0.125)
    assert point.x_err is None
