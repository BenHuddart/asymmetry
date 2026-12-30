"""Interchangeable relaxation components carry the same labels in every run."""

from __future__ import annotations

import pytest

from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.fit_wizard import CandidateTemplate
from asymmetry.core.fitting.global_search.component_labels import canonicalize_parameter_sets
from asymmetry.core.fitting.parameters import Parameter, ParameterSet

_BIEXPONENTIAL = CandidateTemplate(
    key="biexp_constant",
    title="Exponential + Exponential + Constant",
    category="General",
    rationale="test",
    model=CompositeModel(["Exponential", "Exponential", "Constant"], operators=["+", "+"]),
)


def test_component_canonicalization_orders_biexponential_components_by_rate() -> None:
    params = ParameterSet(
        [
            Parameter("A_1", value=0.1, min=0.0, max=1.0),
            Parameter("Lambda_1", value=0.2, min=0.0, max=10.0),
            Parameter("A_2", value=0.3, min=0.0, max=1.0),
            Parameter("Lambda_2", value=1.4, min=0.0, max=10.0),
            Parameter("A_bg", value=0.01, min=-0.2, max=0.2),
        ]
    )

    canonical = canonicalize_parameter_sets(
        {1: params},
        template=_BIEXPONENTIAL,
        global_param_names=("A_1", "Lambda_1", "A_2", "Lambda_2", "A_bg"),
        local_param_names=(),
        fixed_param_names=(),
    )

    assert canonical[1]["Lambda_1"].value == 1.4
    assert canonical[1]["Lambda_2"].value == 0.2
    assert canonical[1]["A_1"].value == 0.3
    assert canonical[1]["A_2"].value == 0.1


@pytest.mark.parametrize("fixed_amplitudes", [(10.0, 5.0), (10.0, 10.0)])
def test_relabelling_components_keeps_fixed_values_on_their_names(fixed_amplitudes) -> None:
    """Only the free rates may be exchanged, and only between identical pins."""
    first, second = fixed_amplitudes
    parameters = ParameterSet(
        [
            Parameter("A_1", first, fixed=True),
            Parameter("Lambda_1", 0.2),
            Parameter("A_2", second, fixed=True),
            Parameter("Lambda_2", 2.0),
            Parameter("A_bg", 1.0),
        ]
    )
    relabelled = canonicalize_parameter_sets(
        {1: parameters},
        template=_BIEXPONENTIAL,
        global_param_names=("Lambda_1", "Lambda_2", "A_bg"),
        local_param_names=(),
        fixed_param_names=("A_1", "A_2"),
    )[1]
    assert (relabelled["A_1"].value, relabelled["A_2"].value) == fixed_amplitudes
    rates = (relabelled["Lambda_1"].value, relabelled["Lambda_2"].value)
    assert rates == ((2.0, 0.2) if first == second else (0.2, 2.0))
