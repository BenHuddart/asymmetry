"""Interchangeable relaxation components carry the same labels in every run."""

from __future__ import annotations

from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.fit_wizard import CandidateTemplate
from asymmetry.core.fitting.global_search.component_labels import canonicalize_parameter_sets
from asymmetry.core.fitting.parameters import Parameter, ParameterSet


def test_component_canonicalization_orders_biexponential_components_by_rate() -> None:
    template = CandidateTemplate(
        key="biexp_constant",
        title="Exponential + Exponential + Constant",
        category="General",
        rationale="test",
        model=CompositeModel(["Exponential", "Exponential", "Constant"], operators=["+", "+"]),
    )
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
        template=template,
        global_param_names=("A_1", "Lambda_1", "A_2", "Lambda_2", "A_bg"),
        local_param_names=(),
        fixed_param_names=(),
    )

    assert canonical[1]["Lambda_1"].value == 1.4
    assert canonical[1]["Lambda_2"].value == 0.2
    assert canonical[1]["A_1"].value == 0.3
    assert canonical[1]["A_2"].value == 0.1
