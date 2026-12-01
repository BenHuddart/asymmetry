"""Fitted trend metadata and unchanged observations in the Fit Parameters export."""

import pytest

from asymmetry.core.fitting.axis_transforms import AxisTransform
from asymmetry.core.fitting.parameter_models import (
    ModelFitRange,
    ParameterCompositeModel,
    ParameterModelFit,
    ParameterModelFitResult,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.fitting.trend_result import ColumnErrorSource

pytestmark = pytest.mark.gui


def _observation_lines(data):
    return [line for line in data.splitlines(keepends=True) if not line.startswith(b"#")]


def _linear_fit_range(**statistics):
    model = ParameterCompositeModel(["Linear"])
    parameters = ParameterSet([Parameter("m", value=3.0), Parameter("b", value=1.0)])
    return ModelFitRange(
        x_min=None,
        x_max=4.0,
        model=model,
        parameters=parameters,
        result=ParameterModelFitResult(success=True, parameters=parameters, **statistics),
    )


@pytest.fixture
def steering_export(qapp, tmp_path, monkeypatch):
    from asymmetry.gui.panels.fit_parameters_panel import FitParametersPanel, QFileDialog

    panel = FitParametersPanel()
    key = "custom:steering"
    panel.set_custom_x_fields([("Steering current (A)", key)])
    panel.load_representation_series(
        [
            (
                "steering",
                "Steering scan",
                [
                    {
                        "run_number": run,
                        "run_label": str(run),
                        "field": 100.0,
                        "temperature": 295.0,
                        "values": {"A0": asymmetry, "Lambda": rate},
                        "errors": {"A0": 0.01, "Lambda": 0.02},
                        "custom_values": {key: str(current)},
                    }
                    for run, current, asymmetry, rate in (
                        (11, -1.0, 7.0, 0.1),
                        (12, 0.0, 5.0, 0.2),
                        (13, 1.0, 7.1, 0.3),
                    )
                ],
            )
        ],
        select_id="steering",
    )
    panel._x_combo.setCurrentIndex(panel._x_combo.findData(key))
    out = tmp_path / "steering.tsv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_kw: (str(out), ""))
    return panel, key, out


def test_tsv_exports_cubic_metadata_and_preserves_observations(steering_export, tmp_path):
    panel, key, out = steering_export
    panel._export_tsv()
    baseline = out.read_bytes()

    model = ParameterCompositeModel(["Cubic"])
    parameters = ParameterSet(
        [
            Parameter("c0", value=4.987654321),
            Parameter("c1", value=0.18),
            Parameter("c2", value=1.5),
            Parameter("c3", value=0.2),
        ]
    )
    fitted = ModelFitRange(
        x_min=-1.0,
        x_max=1.0,
        model=model,
        parameters=parameters,
        windows=[(-1.0, 0.0), (0.1, 1.0)],
        result=ParameterModelFitResult(
            success=True,
            chi_squared=2.4321,
            reduced_chi_squared=0.48642,
            n_points=9,
            parameters=parameters,
            uncertainties={"c0": 0.0123456789, "c2": float("nan")},
            column_error_source=ColumnErrorSource.SUPPLIED,
            uses_effective_variance=False,
        ),
    )
    panel._model_fits = {
        "A0": ParameterModelFit(
            "A0", key, ranges=[fitted, ModelFitRange(-0.5, 0.5, model, parameters)]
        ),
        "Lambda": ParameterModelFit("Lambda", key, ranges=[fitted], active=False),
    }

    panel._export_tsv()
    export = out.read_bytes()
    assert _observation_lines(export) == _observation_lines(baseline)
    assert _observation_lines(export)[0].decode() == (
        "Run\tB (G)\tT (K)\tA0 (%)\terr_A0 (%)\tLambda (µs⁻¹)\terr_Lambda (µs⁻¹)\t"
        "Steering current (A)\treduced_chi2\tchi2\r\n"
    )
    lines = export.decode().splitlines()
    assert [line for line in lines if line.startswith("# Trend fit")] == [
        "# Trend fit [A0, range 1, series 'Steering scan']"
    ]
    for expected in (
        "#   X coordinate: Steering current (A)",
        "#   Y coordinate: A₀ (%)",
        "#   Fit range: [-1, 0] ∪ [0.1, 1]",
        "#   Model: Cubic",
        "#   Formula: c0 + c1*x + c2*x^2 + c3*x^3",
        "#   Chi-squared: 2.4321",
        "#   Reduced chi-squared: 0.48642",
        "#   c0 (%) = 4.9876543 +/- 0.01235",
        "#   c1 (% / A) = 0.18",
        "#   c2 (% / A²) = 1.5",
        "#   c3 (% / A³) = 0.2",
    ):
        assert expected in lines

    paths = panel._write_fit_files(tmp_path / "steering.gle", key, ["A0"])
    gle = paths["A0", 0].read_text(encoding="utf-8").splitlines()
    assert "!   c0 = 4.9876543 +/- 0.01235" in gle
    assert "!   c2 = 1.5" in gle


def test_tsv_compound_model_uses_the_recorded_expression(steering_export):
    panel, key, out = steering_export
    expression = "(Linear + Constant) * Constant"
    model = ParameterCompositeModel.from_expression(expression)
    parameters = ParameterSet(Parameter(name, value=2.0) for name in model.param_names)
    fit_range = ModelFitRange(
        -1.0,
        1.0,
        model,
        parameters,
        result=ParameterModelFitResult(success=True, parameters=parameters),
    )
    panel._model_fits = {"A0": ParameterModelFit("A0", key, ranges=[fit_range])}
    panel._export_tsv()

    lines = out.read_text(encoding="utf-8").splitlines()
    assert f"#   Model: {expression}" in lines
    assert not any(line.startswith("#   Formula:") for line in lines)
    for parameter in parameters:
        assert f"#   {parameter.name} = 2" in lines


@pytest.mark.parametrize("has_saved_transforms", [True, False])
def test_tsv_reports_saved_fit_coordinates_even_when_display_differs(
    steering_export, has_saved_transforms
):
    panel, key, out = steering_export
    fit_range = _linear_fit_range(
        chi_squared=1.0,
        reduced_chi_squared=float("nan"),
    )
    fit = ParameterModelFit(
        "Lambda",
        key,
        ranges=[fit_range],
        axis_transforms=(
            (AxisTransform.preset("square"), AxisTransform.preset("reciprocal"))
            if has_saved_transforms
            else None
        ),
    )
    panel._model_fits = panel._deserialize_model_fits(
        panel._serialize_model_fits_mapping({"Lambda": fit})
    )
    panel._export_tsv()

    lines = out.read_text(encoding="utf-8").splitlines()
    assert "#   Fit range: (-inf, 4]" in lines
    assert "#   Reduced fit objective: unavailable" in lines
    if has_saved_transforms:
        assert "#   X coordinate: (Steering current)² (A²)" in lines
        assert "#   Y coordinate: 1/λ (µs)" in lines
        assert "#   m (µs / A²) = 3" in lines
        assert "#   b (µs) = 1" in lines
    else:
        assert "#   X coordinate: unknown" in lines
        assert "#   Y coordinate: unknown" in lines
        assert "#   m = 3" in lines
        assert "#   b = 1" in lines


@pytest.mark.parametrize(
    ("source", "uses_x_errors", "joint", "raw", "reduced"),
    [
        (
            ColumnErrorSource.ASSUMED_UNIT,
            False,
            False,
            "Residual sum of squares: 2.5",
            "Residual mean square: 1.25",
        ),
        (
            ColumnErrorSource.ASSUMED_UNIT,
            True,
            False,
            "Effective-variance objective: 2.5",
            "Reduced effective-variance objective: 1.25",
        ),
        (
            ColumnErrorSource.ASSUMED_UNIT,
            None,
            False,
            "Fit objective: 2.5",
            "Reduced fit objective: 1.25",
        ),
        (None, None, False, "Fit objective: 2.5", "Reduced fit objective: 1.25"),
        (
            ColumnErrorSource.SUPPLIED,
            False,
            True,
            "Chi-squared (group contribution to joint fit): 2.5",
            "Reduced chi-squared: unavailable",
        ),
    ],
)
def test_tsv_statistic_labels_follow_effective_weighting(
    steering_export, source, uses_x_errors, joint, raw, reduced
):
    panel, key, out = steering_export
    fit_range = _linear_fit_range(
        chi_squared=2.5,
        reduced_chi_squared=1.25,
        n_points=4,
        column_error_source=source,
        uses_effective_variance=uses_x_errors,
        shares_joint_parameters=joint,
    )
    panel._model_fits = {"A0": ParameterModelFit("A0", key, ranges=[fit_range])}
    panel._export_tsv()

    lines = out.read_text(encoding="utf-8").splitlines()
    assert f"#   {raw}" in lines
    assert f"#   {reduced}" in lines


def test_tsv_fit_angle_units_do_not_use_the_display_fold(steering_export):
    panel, key, out = steering_export
    panel.set_angle_x_field(("Angle (°)", key))
    panel.set_custom_x_fields([])
    panel._angle_fold_combo.setCurrentIndex(panel._angle_fold_combo.findData(180.0))
    panel._export_tsv()
    baseline = _observation_lines(out.read_bytes())

    fit_range = _linear_fit_range(chi_squared=1.0, reduced_chi_squared=float("nan"))
    panel._model_fits = {"A0": ParameterModelFit("A0", key, ranges=[fit_range])}
    panel._export_tsv()

    export = out.read_bytes()
    assert _observation_lines(export) == baseline
    assert "Angle (°) (folded 180°)" in baseline[0].decode()
    lines = export.decode().splitlines()
    assert "#   X coordinate: Angle (°)" in lines
    assert "#   X angle fold: unknown" in lines
    assert "#   m (% / °) = 3" in lines


@pytest.mark.parametrize(
    ("component", "coefficients"), [("OrderParameter", ("y0",)), ("FermiStep", ("A1", "A2"))]
)
def test_tsv_ordinate_coefficients_inherit_units_from_the_observable(
    steering_export, component, coefficients
):
    panel, key, out = steering_export
    name = "Integral asymmetry (%)"
    panel._varying_params.append(name)
    for row in panel._rows:
        row.values[name] = row.values["A0"]

    model = ParameterCompositeModel([component])
    parameters = ParameterSet(Parameter(name, value=1.0) for name in model.param_names)
    fit_range = ModelFitRange(
        -1.0,
        1.0,
        model,
        parameters,
        result=ParameterModelFitResult(success=True, parameters=parameters),
    )
    panel._model_fits = {name: ParameterModelFit(name, key, ranges=[fit_range])}
    panel._export_tsv()

    lines = out.read_text(encoding="utf-8").splitlines()
    assert "#   Y coordinate: Integral asymmetry (%)" in lines
    for coefficient in coefficients:
        assert f"#   {coefficient} (%) = 1" in lines
