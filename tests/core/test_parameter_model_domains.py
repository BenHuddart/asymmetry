"""Lower bounds for the trend components with exponents, decay scales, widths and rates."""

import numpy as np
import pytest

from asymmetry.core.fitting.parameter_models import (
    PARAMETER_MODEL_COMPONENTS,
    ParameterCompositeModel,
)
from asymmetry.core.fitting.seeding import seed_trend_parameters


@pytest.mark.parametrize(
    ("component", "expected"),
    [
        ("Linear", {"m": None}),
        ("ExponentialDecay", {"tau": 1e-12}),
        ("Arrhenius", {"Ea": None}),
        ("CriticalDivergence", {"nu": 1e-12}),
        ("Redfield", {"D": 0.0, "nu": 1e-12, "m": 1e-12}),
        ("Lorentzian", {"B0": 1e-12}),
        ("GaussianLCR", {"f": None, "B0": None, "Bwid": 1e-12}),
        ("LorentzianLCR", {"f": None, "B0": None, "Bwid": 1e-12}),
        ("LorentzianLCRPair", {"f": None, "B0": None, "Bwid": 1e-12, "dB": None}),
        (
            "RFResonanceMuP",
            {"A_mu": None, "A_p": None, "nu_RF": 0.0, "wid1": 0.0, "wid2": 0.0, "BG": None},
        ),
        ("MuRepolarisation", {"A_hf": 0.0}),
        ("PowerLawQuadBG", {"BG": 0.0}),
        ("DiffusionLF_1D", {"D_2D": 0.0, "D_perp": 0.0}),
        ("DiffusionLF_2D", {"D_2D": 0.0, "D_perp": 0.0}),
        ("DiffusionLF_3D", {"D_2D": 0.0, "D_perp": 0.0}),
        ("Lambda_bg", {"lambda_BG": 0.0}),
    ],
)
def test_trend_parameter_lower_bounds(component, expected) -> None:
    info = PARAMETER_MODEL_COMPONENTS[component].param_info
    assert {name: info[name].default_min for name in expected} == expected
    x = np.linspace(1.0, 5.0, 12)
    seeds = seed_trend_parameters(ParameterCompositeModel([component]), x, 10.0 - 2.0 * x)
    assert {name: seeds[name].min for name in expected} == {
        name: -np.inf if minimum is None else minimum for name, minimum in expected.items()
    }


def test_critical_divergence_exponent_is_dimensionless() -> None:
    info = PARAMETER_MODEL_COMPONENTS["CriticalDivergence"].param_info
    assert info["nu"].unit == "dimensionless"
