"""One labelling for interchangeable relaxation components.

A sum of like terms (two exponentials, say) is unchanged when the terms swap
names, so independent fits can return the same solution under different labels.
Ordering the terms by rate gives every run the same labels, which is what makes
a per-run comparison or a shared parameter meaningful.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from asymmetry.core.fitting.engine import FitResult
from asymmetry.core.fitting.fit_wizard import (
    CandidateTemplate,
    _clone_parameter_set,
    _is_additive_relaxation_mixture_template,
)
from asymmetry.core.fitting.parameters import ParameterSet


def canonicalize_parameter_sets(
    parameter_sets: dict[int, ParameterSet],
    *,
    template: CandidateTemplate,
    global_param_names: tuple[str, ...],
    local_param_names: tuple[str, ...],
    fixed_param_names: tuple[str, ...],
) -> dict[int, ParameterSet]:
    groups = _canonical_component_groups(
        template,
        global_param_names=global_param_names,
        local_param_names=local_param_names,
        fixed_param_names=fixed_param_names,
    )
    canonical = {int(run): _clone_parameter_set(params) for run, params in parameter_sets.items()}
    for params in canonical.values():
        _canonicalize_parameter_set_in_place(params, groups)
    return canonical


def canonicalize_fit_results_by_run(
    results_by_run: dict[int, FitResult],
    *,
    template: CandidateTemplate,
    global_param_names: tuple[str, ...],
    local_param_names: tuple[str, ...],
    fixed_param_names: tuple[str, ...],
) -> dict[int, FitResult]:
    groups = _canonical_component_groups(
        template,
        global_param_names=global_param_names,
        local_param_names=local_param_names,
        fixed_param_names=fixed_param_names,
    )
    if not groups:
        return results_by_run

    canonicalized: dict[int, FitResult] = {}
    for run_number, result in results_by_run.items():
        if not result.success:
            canonicalized[int(run_number)] = result
            continue
        params = _clone_parameter_set(result.parameters)
        swap_plan = _canonicalize_parameter_set_in_place(params, groups)
        if not swap_plan:
            canonicalized[int(run_number)] = result
            continue
        uncertainties = dict(result.uncertainties)
        for source_name, destination_name in swap_plan.items():
            uncertainties[destination_name] = result.uncertainties.get(source_name, 0.0)
        canonicalized[int(run_number)] = replace(
            result,
            parameters=params,
            uncertainties=uncertainties,
        )
    return canonicalized


def _canonical_component_groups(
    template: CandidateTemplate,
    *,
    global_param_names: tuple[str, ...],
    local_param_names: tuple[str, ...],
    fixed_param_names: tuple[str, ...],
) -> tuple[tuple[dict[str, str], ...], ...]:
    if not _is_additive_relaxation_mixture_template(template):
        return ()

    fixed_names = set(fixed_param_names)
    global_names = set(global_param_names)
    local_names = set(local_param_names)
    relaxing_components = template.model.component_names[:-1]
    groups: list[tuple[dict[str, str], ...]] = []

    start = 0
    while start < len(relaxing_components):
        end = start + 1
        while (
            end < len(relaxing_components)
            and relaxing_components[end] == relaxing_components[start]
        ):
            end += 1
        if end - start > 1:
            role_buckets: dict[tuple[str, ...], list[dict[str, str]]] = {}
            for component_index in range(start, end):
                mapping = template.model._param_mappings[component_index]  # noqa: SLF001
                role_signature = tuple(
                    _parameter_role_for_name(
                        mapping[parameter_name],
                        fixed_names=fixed_names,
                        global_names=global_names,
                        local_names=local_names,
                    )
                    for parameter_name in template.model.components[component_index].param_names
                )
                role_buckets.setdefault(role_signature, []).append(mapping)
            for mappings in role_buckets.values():
                if len(mappings) > 1:
                    groups.append(tuple(mappings))
        start = end

    return tuple(groups)


def _parameter_role_for_name(
    name: str,
    *,
    fixed_names: set[str],
    global_names: set[str],
    local_names: set[str],
) -> str:
    if name in fixed_names:
        return "fixed"
    if name in local_names:
        return "local"
    if name in global_names:
        return "global"
    return "other"


def _canonicalize_parameter_set_in_place(
    parameters: ParameterSet,
    groups: tuple[tuple[dict[str, str], ...], ...],
) -> dict[str, str]:
    swap_plan: dict[str, str] = {}
    for group in groups:
        ordered = sorted(
            group,
            key=lambda mapping: _component_sort_key(parameters, mapping),
        )
        pins = [
            {base: parameters[name].value for base, name in m.items() if parameters[name].fixed}
            for m in group
        ]
        # Components holding different fixed values are distinguishable, not relabelable.
        if ordered == list(group) or any(pin != pins[0] for pin in pins):
            continue

        snapshots = {
            index: {
                base_name: (
                    parameters[mapping[base_name]].value,
                    parameters[mapping[base_name]].fixed,
                    parameters[mapping[base_name]].expr,
                )
                for base_name in mapping
                if mapping[base_name] in parameters
            }
            for index, mapping in enumerate(group)
        }
        for destination_mapping, source_mapping in zip(group, ordered, strict=True):
            source_index = group.index(source_mapping)
            snapshot = snapshots[source_index]
            for base_name, destination_name in destination_mapping.items():
                if destination_name not in parameters or base_name not in snapshot:
                    continue
                value, fixed, expr = snapshot[base_name]
                parameter = parameters[destination_name]
                parameter.value = float(np.clip(value, parameter.min, parameter.max))
                parameter.fixed = fixed
                parameter.expr = expr
                swap_plan[source_mapping[base_name]] = destination_name
    return swap_plan


def _component_sort_key(
    parameters: ParameterSet,
    mapping: dict[str, str],
) -> tuple[float, float, str]:
    shape_name = mapping.get("Lambda", mapping.get("sigma", ""))
    shape_value = float(parameters[shape_name].value) if shape_name in parameters else -float("inf")
    amplitude_name = mapping.get("A", "")
    amplitude_value = (
        float(abs(parameters[amplitude_name].value))
        if amplitude_name in parameters
        else -float("inf")
    )
    return (-shape_value, -amplitude_value, shape_name)
