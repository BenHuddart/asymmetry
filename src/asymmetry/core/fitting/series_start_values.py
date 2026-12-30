"""The starting values of a candidate on each run of a series."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from types import MappingProxyType

import numpy as np

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.applied_field import (
    applied_field_names,
    assign_lines,
    beating_line_names,
    line_names,
    precession_field_names,
)
from asymmetry.core.fitting.component_tags import ParameterKind
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.fit_wizard import (
    CandidateAssessment,
    CandidateTemplate,
    FitWizardRecommendation,
    SpectrumFingerprint,
    _field_seed_context,
    _initial_parameters_for_template,
)
from asymmetry.core.fitting.parameters import ParameterSet, split_parameter_name
from asymmetry.core.fitting.peak_detection import analyze_dataset_peaks, merge_user_peaks
from asymmetry.core.fitting.recipe_inputs import file_parameter_value
from asymmetry.core.fitting.spectral import field_gauss_to_frequency_mhz


def declared_fixed_names(
    template: CandidateTemplate,
    current_parameter_types: dict[str, str],
) -> tuple[str, ...]:
    """The parameters the caller declared fixed, whatever the runs' metadata say.

    A precession field declared File is held too, at each run's recorded field.
    """
    from_file = file_field_names(template.model, current_parameter_types)
    return tuple(
        name
        for name in template.model.param_names
        if name in from_file
        or str(current_parameter_types.get(name, "")).strip().lower() == "fixed"
    )


def file_field_names(
    model: CompositeModel, current_parameter_types: dict[str, str]
) -> frozenset[str]:
    """The precession fields the caller asked to read from each run's file."""
    return frozenset(
        name
        for name in precession_field_names(model)
        if str(current_parameter_types.get(name, "")).strip().lower() == "file"
    )


def entered_values(
    model: CompositeModel | None,
    current_parameter_types: dict[str, str],
    current_values: dict[str, float],
) -> dict[str, float]:
    """The caller's values, less those each run's file supplies."""
    from_file = file_field_names(model, current_parameter_types) if model is not None else ()
    return {name: value for name, value in current_values.items() if name not in from_file}


def _placed_lines(template: CandidateTemplate, chosen: Collection[str]) -> frozenset[str]:
    """The line parameters to start on each run's own lines.

    The wizards' templates place theirs already, unless the user chose one.
    """
    lines = line_names(template.model)
    if template.is_current_model_baseline:
        return frozenset(lines)
    return frozenset(precession_field_names(template.model)) | (set(lines) & set(chosen))


def _lines_mhz(
    dataset: MuonDataset,
    recommendation: FitWizardRecommendation | None,
    user_frequencies_mhz: Sequence[float],
) -> list[float]:
    """The run's lines, strongest first after the ones the user declared."""
    analysis = recommendation.peak_analysis if recommendation is not None else None
    if analysis is None:
        analysis = merge_user_peaks(
            analyze_dataset_peaks(dataset),
            tuple(user_frequencies_mhz),
            record=(dataset.time, dataset.asymmetry, dataset.error),
        )
    return [peak.frequency_mhz for peak in analysis.peaks]


def initial_parameter_sets_for_candidate(
    datasets: list[MuonDataset],
    fingerprints_by_run: dict[int, SpectrumFingerprint],
    template: CandidateTemplate,
    *,
    current_values: dict[str, float],
    parameter_bounds: dict[str, tuple[float, float]],
    fixed_param_names: tuple[str, ...],
    seed_assessments_by_run: dict[int, CandidateAssessment] | None = None,
    recommendations_by_run: Mapping[int, FitWizardRecommendation] = MappingProxyType({}),
    user_frequencies_mhz: Sequence[float] = (),
) -> dict[int, ParameterSet]:
    base_by_run: dict[int, ParameterSet] = {}
    seeded_by_run = seed_assessments_by_run or {}
    fits_a_line = bool(_placed_lines(template, current_values))
    for dataset in datasets:
        run_number = int(dataset.run_number)
        seeded_assessment = seeded_by_run.get(run_number)
        seeded_values = None
        if seeded_assessment is not None and seeded_assessment.fit_result.success:
            seeded_values = {
                parameter.name: float(parameter.value)
                for parameter in seeded_assessment.fit_result.parameters
            }
        parameters = configured_single_fit_parameter_set(
            dataset,
            fingerprints_by_run[run_number],
            template,
            current_values=current_values,
            parameter_bounds=parameter_bounds,
            fixed_param_names=fixed_param_names,
            seeded_values=seeded_values,
            lines_mhz=(
                _lines_mhz(dataset, recommendations_by_run.get(run_number), user_frequencies_mhz)
                if fits_a_line
                else ()
            ),
        )
        base_by_run[run_number] = parameters
    # A weak trace's span does not bound its zero-time amplitude on this common data scale.
    for name, kind in template.model.parameter_kinds().items():
        if (
            kind is not ParameterKind.AMPLITUDE
            or split_parameter_name(name)[0] != "A"
            or name in parameter_bounds
        ):
            continue
        free = [
            parameters[name] for parameters in base_by_run.values() if not parameters[name].fixed
        ]
        if free:
            upper = max(parameter.max for parameter in free)
            for parameter in free:
                parameter.max = upper
    return base_by_run


def configured_single_fit_parameter_set(
    dataset: MuonDataset,
    fingerprint: SpectrumFingerprint,
    template: CandidateTemplate,
    *,
    current_values: dict[str, float],
    parameter_bounds: dict[str, tuple[float, float]],
    fixed_param_names: tuple[str, ...],
    seeded_values: dict[str, float] | None = None,
    seeded_values_override_current: bool = False,
    lines_mhz: Sequence[float] = (),
) -> ParameterSet:
    # The applied field is run metadata, so the series candidates get the same
    # field/B_L policy the per-run screening does — otherwise a zero-field
    # series would carry a free B_L per run that its own screening had pinned.
    # Only a caller-declared pin overrides a recorded field: a current value or
    # bound is one number for the whole series, not this run's magnet setting.
    seed_context = _field_seed_context(dataset)
    # A repair starts from the donor run's fit, not from the user's choice.
    chosen = () if seeded_values_override_current else current_values.keys()
    placed = _placed_lines(template, chosen)
    parameters = _initial_parameters_for_template(
        dataset, fingerprint, template, seed_context=seed_context, open_lines=placed
    )
    seeded_values = {
        name: value
        for name, value in (seeded_values or {}).items()
        if name in parameters and not parameters[name].fixed
    }
    recorded_bases = ("B_L",) if seed_context.field_gauss is None else ("B_L", "field")
    recorded_field_names = applied_field_names(template.model, *recorded_bases)
    line_fields = precession_field_names(template.model)
    held_lines = set(line_names(template.model)) & set(fixed_param_names)
    recorded_field = file_parameter_value(dataset, "field")
    for parameter in parameters:
        if (
            parameter.fixed
            and parameter.name not in fixed_param_names
            and parameter.name in recorded_field_names
        ):
            continue
        if parameter.name in held_lines:
            # Held where the caller put it, or else where the run's file does; the
            # resolvable band limits only a line that is fitted.
            parameter.min, parameter.max = -np.inf, np.inf
            parameter.fixed = True
            if parameter.name in current_values:
                parameter.value = float(current_values[parameter.name])
            elif recorded_field is not None and parameter.name in line_fields:
                parameter.value = recorded_field
            continue
        if not seeded_values_override_current and parameter.name in seeded_values:
            parameter.value = seeded_values[parameter.name]
        if parameter.name in current_values:
            parameter.value = float(current_values[parameter.name])
        if (
            seeded_values_override_current
            and parameter.name in seeded_values
            and parameter.name not in fixed_param_names
        ):
            parameter.value = seeded_values[parameter.name]
        if parameter.name in parameter_bounds:
            lower, upper = map(float, parameter_bounds[parameter.name])
            # An open bound leaves a placed line inside the resolvable band.
            if parameter.name not in placed or np.isfinite(lower):
                parameter.min = lower
            if parameter.name not in placed or np.isfinite(upper):
                parameter.max = upper
        parameter.value = float(np.clip(parameter.value, parameter.min, parameter.max))
        if parameter.name in fixed_param_names:
            parameter.fixed = True
    if placed:
        # The seeding fit of this model has placed its terms already.
        fitted_mhz = {
            name: field_gauss_to_frequency_mhz(seeded_values[name])
            if name in line_fields
            else seeded_values[name]
            for name in line_names(template.model)
            if name in placed and name in seeded_values
        }
        assign_lines(
            template.model,
            parameters,
            placed - (beating_line_names(template.model) & set(chosen)),
            [*fitted_mhz.values(), *lines_mhz],
            chosen=chosen,
            fitted_mhz=fitted_mhz,
            resolution_mhz=1.0 / float(np.ptp(dataset.time)),
        )
    return parameters
