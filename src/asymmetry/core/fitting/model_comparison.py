"""Qt-free judgements behind the fit wizards' model-comparison panel.

Evidence weights, the shortlist rule, normalised residuals, parameter flags and
the neutral :class:`CandidateSummary` a comparison panel renders. The summary is
written for N runs; the single-run wizard and a run's saved single fits adapt
to it with N = 1. Information-criterion comparisons require the same
observations and likelihood; a summary does not change the fitted objective.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Literal, TypeVar

import numpy as np
from numpy.typing import NDArray

from asymmetry.core.data.time_window import TIME_WINDOW_ATOL_US
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.fit_curves import dense_fit_curve
from asymmetry.core.fitting.information_criteria import (
    InformationCriteria,
    SelectionMetric,
    information_weights,
    score_deltas,
)
from asymmetry.core.fitting.input_attribution import (
    saved_fit_matches,
    saved_fit_observations,
    source_context_key,
    source_context_status,
)
from asymmetry.core.fitting.likelihood import Objective, dataset_observations
from asymmetry.core.fitting.parameters import Parameter
from asymmetry.core.fitting.spectral_weights import SpectralWeightPolicy, spectral_weight_policy

if TYPE_CHECKING:
    from asymmetry.core.data.dataset import MuonDataset
    from asymmetry.core.fitting.engine import FitResult
    from asymmetry.core.fitting.fit_wizard import (
        CandidateAssessment,
        FitWizardRecommendation,
    )
    from asymmetry.core.fitting.global_fit_wizard import GlobalCandidateAssessment
    from asymmetry.core.fitting.likelihood import GaussianObservations
    from asymmetry.core.representation.base import FitSlot

Curve = tuple[NDArray[np.float64], NDArray[np.float64]]
_Assessment = TypeVar("_Assessment", "GlobalCandidateAssessment", "CandidateAssessment")

#: Burnham & Anderson: a model more than 10 information units behind the best
#: has "essentially no support", so it is not pre-ticked for optimisation.
SHORTLIST_MAX_DELTA = 10.0
#: Each shortlisted family costs a coupled role search; three bounds that cost.
SHORTLIST_MAX_SIZE = 3
#: A value within this fraction of max(|value|, |finite bounds|, 1) of a finite
#: bound is at that bound. Shared with the residual gate's bound-hit reasons.
AT_BOUND_RELATIVE_TOLERANCE = 1e-6
#: Two estimates of one shared global differ when |a − b| / √(σa² + σb²) ≥ this.
DIFFERENCE_SIGMA_THRESHOLD = 2.0
#: A per-run χ²ᵣ at most this is a good fit, and at most ``FAIR_CHI2_MAX`` a fair one.
GOOD_CHI2_MAX = 1.5
FAIR_CHI2_MAX = 5.0


def shortlist(scores: Mapping[str, float]) -> tuple[str, ...]:
    """The keys within ``SHORTLIST_MAX_DELTA`` of the best score, best first, at most ``SHORTLIST_MAX_SIZE``."""
    keys = list(scores)
    deltas = score_deltas([scores[key] for key in keys])
    ranked = sorted(
        (delta, index) for index, delta in enumerate(deltas) if delta <= SHORTLIST_MAX_DELTA
    )
    return tuple(keys[index] for _delta, index in ranked[:SHORTLIST_MAX_SIZE])


def normalised_residuals(
    dataset: MuonDataset,
    curve: Curve,
    *,
    result=None,
    observation_report=None,
) -> Curve:
    """``(y − f(t)) / σ`` on the dataset's own time grid within the curve's span, f linearly interpolated."""
    if (
        result is not None
        and result.residuals is not None
        and result.residual_time is not None
        and result.residual_sigma is not None
    ):
        return result.residual_time, result.residuals / result.residual_sigma
    if result is not None and result.observation_report is not None:
        return np.array([], dtype=float), np.array([], dtype=float)
    curve_time, curve_value = curve
    bounds = (curve_time[0], curve_time[-1])
    if observation_report is not None or dataset.metadata.get("plot_domain") == "frequency":
        observations = dataset_observations(dataset, *bounds)
        sigma = observations.stated_sigma
        if sigma is None:
            return np.array([], dtype=float), np.array([], dtype=float)
        model = np.interp(observations.time, curve_time, curve_value)
        return observations.time, (observations.values - model) / sigma
    time = np.asarray(dataset.time, dtype=float)
    inside = dataset.window_mask(*bounds)
    t = time[inside]
    model = np.interp(t, curve_time, curve_value)
    residual = (np.asarray(dataset.asymmetry, dtype=float)[inside] - model) / np.asarray(
        dataset.error, dtype=float
    )[inside]
    return t, residual


class FitGrade(Enum):
    """How well one run's fit reads from its χ²ᵣ."""

    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"


def grade_reduced_chi_squared(value: float) -> FitGrade:
    """GOOD ≤ ``GOOD_CHI2_MAX`` < FAIR ≤ ``FAIR_CHI2_MAX`` < POOR; a non-finite χ²ᵣ is POOR."""
    if value <= GOOD_CHI2_MAX:
        return FitGrade.GOOD
    if value <= FAIR_CHI2_MAX:
        return FitGrade.FAIR
    return FitGrade.POOR


def bound_side(parameter: Parameter) -> Literal["lower", "upper"] | None:
    """Which finite bound the value sits at, within ``AT_BOUND_RELATIVE_TOLERANCE``."""
    # Infinite bounds are left out of the scale: an infinite |max| would make
    # the tolerance infinite and put every value "at" the lower bound.
    scale = max(
        abs(parameter.value),
        abs(parameter.min) if np.isfinite(parameter.min) else 0.0,
        abs(parameter.max) if np.isfinite(parameter.max) else 0.0,
        1.0,
    )
    tolerance = AT_BOUND_RELATIVE_TOLERANCE * scale
    if np.isfinite(parameter.min) and abs(parameter.value - parameter.min) <= tolerance:
        return "lower"
    if np.isfinite(parameter.max) and abs(parameter.value - parameter.max) <= tolerance:
        return "upper"
    return None


class ParameterFlag(Enum):
    """A warning about one fitted parameter; the value is its display text."""

    NOT_FINITE = "not finite"
    AT_LOWER_BOUND = "at lower bound"
    AT_UPPER_BOUND = "at upper bound"
    POORLY_DETERMINED = "poorly determined"


_BOUND_FLAGS = {"lower": ParameterFlag.AT_LOWER_BOUND, "upper": ParameterFlag.AT_UPPER_BOUND}


def parameter_flags(parameter: Parameter, error: float) -> tuple[ParameterFlag, ...]:
    """The flags a fitted value earns; a constrained parameter never moved, so earns none."""
    if parameter.is_constrained:
        return ()
    flags: list[ParameterFlag] = []
    side = bound_side(parameter)
    if not math.isfinite(parameter.value):
        flags.append(ParameterFlag.NOT_FINITE)
    elif side is not None:
        flags.append(_BOUND_FLAGS[side])
    if math.isfinite(error) and error > abs(parameter.value):
        flags.append(ParameterFlag.POORLY_DETERMINED)
    return tuple(flags)


class ParameterRole(Enum):
    """A parameter's part in a candidate; FITTED is a free parameter of a single-run fit."""

    GLOBAL = "Global"
    LOCAL = "Local"
    FITTED = "Fitted"
    FIXED = "Fixed"


@dataclass(frozen=True)
class Estimate:
    """A fitted value and its 1σ error (NaN when the fit reports none)."""

    value: float
    error: float


@dataclass(frozen=True)
class ParameterRow:
    """One parameter of a candidate.

    ``values`` is a single :class:`Estimate` for a global shared by a coupled
    fit, and otherwise one estimate per run in the candidate's run order.
    ``run_flags`` holds the flags each run's fit earned, in that run order,
    whether or not the value is shared.
    """

    name: str
    role: ParameterRole
    values: Estimate | tuple[Estimate, ...]
    run_flags: tuple[tuple[ParameterFlag, ...], ...]

    @property
    def flags(self) -> tuple[ParameterFlag, ...]:
        """The union of the flags earned in any run, in first-seen order."""
        return tuple(dict.fromkeys(flag for flags in self.run_flags for flag in flags))


@dataclass(frozen=True)
class RunCurves:
    """One run's dense fit curve and the normalised residuals taken against it."""

    fit: Curve
    residuals: Curve


@dataclass(frozen=True)
class RunFit:
    """One run's fit inside a candidate: its curves and χ²ᵣ.

    ``curves`` is ``None`` while the fit's dense curve has not been built: a
    single-run build draws only the rows it answers with (the dense-curve
    contract on :class:`~asymmetry.core.fitting.fit_wizard.CandidateAssessment`),
    and the owner builds any other row on demand. ``axis_value`` is NaN for a
    lone run, which has no series axis.
    """

    run_number: int
    run_label: str
    axis_value: float
    curves: RunCurves | None
    reduced_chi_squared: float


@dataclass(frozen=True)
class CandidateSummary:
    """Everything a comparison panel shows about one candidate, for N runs.

    ``delta`` and ``weight`` are relative to the pool the summary was built in
    (see :func:`summarise_candidates`). ``gate_passed`` is ``None`` when no
    residual gate was run (a saved fit); ``gate_summary`` is empty when every
    run passed it, or when it was not run.
    """

    key: str
    title: str
    metric_value: float
    delta: float
    weight: float
    gate_passed: bool | None
    gate_summary: str
    series_warnings: tuple[str, ...]
    runs: tuple[RunFit, ...]
    parameters: tuple[ParameterRow, ...]
    prescreen: bool
    disqualification_reasons: tuple[str, ...] = field(default=(), kw_only=True)

    def names(self, role: ParameterRole) -> tuple[str, ...]:
        """The parameters playing ``role``, in row order."""
        return tuple(row.name for row in self.parameters if row.role is role)

    @property
    def curves_built(self) -> bool:
        """Whether every run carries its dense curve (see :class:`RunFit`)."""
        return all(run.curves is not None for run in self.runs)


def _scored(
    assessments: Sequence[_Assessment], metric: SelectionMetric
) -> Iterator[tuple[_Assessment, float, float, float]]:
    """Each assessment with its score, Δ and evidence weight across exactly this pool."""
    scores = [assessment.metric_value(metric) for assessment in assessments]
    return zip(assessments, scores, score_deltas(scores), information_weights(scores), strict=True)


def summarise_candidates(
    assessments: Sequence[GlobalCandidateAssessment],
    datasets: Sequence[MuonDataset],
    metric: SelectionMetric,
) -> tuple[CandidateSummary, ...]:
    """Summaries in input order, with Δ and weight taken across exactly this pool.

    The caller picks the pool: optimised rows for Compare, pre-screen rows for
    Screen. Runs follow each assessment's ``run_diagnostics`` (series order);
    a run with no fit result (an incomplete pre-screen) is left out of ``runs``.
    """
    datasets_by_run = {int(dataset.run_number): dataset for dataset in datasets}
    return tuple(
        _candidate_summary(assessment, datasets_by_run, score, delta, weight)
        for assessment, score, delta, weight in _scored(assessments, metric)
    )


def single_candidate_comparison_order(
    recommendation: FitWizardRecommendation, metric: SelectionMetric
) -> list[CandidateAssessment]:
    """Place disqualified candidates after the rest, preserving score order within each group."""
    return sorted(
        recommendation.sorted_assessments(metric), key=lambda assessment: assessment.is_disqualified
    )


def single_candidate_title(assessment: CandidateAssessment) -> str:
    """Label reference baselines and disqualified fits in the Wizard comparison views."""
    title = assessment.template.title
    if assessment.is_disqualified:
        return f"{title} (disqualified)"
    if assessment.is_null_baseline:
        return f"{title} (baseline)"
    return title


def summarise_single_candidates(
    recommendation: FitWizardRecommendation,
    dataset: MuonDataset,
    metric: SelectionMetric,
) -> tuple[CandidateSummary, ...]:
    """One summary per single-run candidate, with Δ and weight across the raw scores.

    ``dataset`` is the record the recommendation was built from. A row the
    build left without dense curves gets a :class:`RunFit` whose ``curves`` is
    ``None``. Null baselines and disqualified rows are listed too, marked in
    the title as the wizard's compare table marks them.
    """
    return tuple(
        _single_candidate_summary(assessment, dataset, score, delta, weight)
        for assessment, score, delta, weight in _scored(
            single_candidate_comparison_order(recommendation, metric), metric
        )
    )


def _single_candidate_summary(
    assessment: CandidateAssessment,
    dataset: MuonDataset,
    score: float,
    delta: float,
    weight: float,
) -> CandidateSummary:
    fit = assessment.fit_result
    curve = (assessment.fitted_time, assessment.fitted_curve)
    run = RunFit(
        run_number=int(dataset.run_number),
        run_label=dataset.run_label,
        axis_value=math.nan,
        curves=(
            RunCurves(
                curve,
                normalised_residuals(dataset, curve, result=fit),
            )
            if assessment.fitted_time.size
            else None
        ),
        reduced_chi_squared=fit.reduced_chi_squared,
    )
    free = {parameter.name for parameter in fit.parameters.free_parameters}
    parameters = tuple(
        _parameter_row(name, role, [fit], shared=False)
        for role, names in (
            (ParameterRole.FITTED, [name for name in fit.parameters.names if name in free]),
            (ParameterRole.FIXED, [name for name in fit.parameters.names if name not in free]),
        )
        for name in names
    )
    return CandidateSummary(
        key=assessment.template.key,
        title=single_candidate_title(assessment),
        metric_value=score,
        delta=delta,
        weight=weight,
        gate_passed=assessment.residual_gate_passed,
        gate_summary=_gate_summary(
            [(run.run_number, run.run_label, assessment.residual_gate_reasons)], parameters, (run,)
        ),
        series_warnings=(),
        runs=(run,),
        parameters=parameters,
        prescreen=False,
        disqualification_reasons=assessment.disqualification_reasons,
    )


def saved_fit_model(slot: FitSlot) -> tuple[CompositeModel, dict[str, float]] | None:
    """The model and values a saved fit draws with; ``None`` when it cannot be drawn.

    A legacy slot may hold no model, or a table missing one of its model's
    parameters (:meth:`FitSlot.fitted_values`); such a fit is listed but has no
    curve.
    """
    if slot.model is None:
        return None
    model = CompositeModel.from_dict(slot.model, allow_missing=True)
    values = slot.fitted_values()
    if not set(model.param_names) <= values.keys():
        return None
    return model, {name: values[name] for name in model.param_names}


def saved_fit_time_window(
    slot: FitSlot,
    dataset: MuonDataset,
    model: CompositeModel,
    observations: GaussianObservations | None,
    *,
    close_open_bounds: bool = False,
) -> tuple[float | None, float | None]:
    """Recover a time request whose support is exactly the verified saved support."""
    nominal = slot.fit_range or {"min": None, "max": None}
    window = (nominal["min"], nominal["max"])
    if observations is None or dataset.metadata.get("plot_domain") == "frequency":
        return window

    attribution = slot.result["input_attribution"]
    if source_context_status(attribution, dataset) not in {"matched", "in_memory"}:
        return window
    support_start = model.time_response.first_arrival_us
    for lower, upper in _saved_time_window_candidates(dataset, attribution, window, support_start):
        if close_open_bounds:
            if lower is None:
                record_min = float(dataset.time.min())
                lower = record_min if upper is None else min(record_min, upper)
            if upper is None:
                upper = max(float(dataset.time.max()), lower)
        mask = dataset.window_mask(lower, upper, support_start=support_start)
        if np.array_equal(dataset.time[mask], observations.support.time):
            return lower, upper
    return window


def _saved_time_window_candidates(dataset, attribution, window, support_start):
    saved_recipe = attribution.get("effective_recipe") or {}
    steps = saved_recipe.get("curve_operations", [])
    recipe = dataset.effective_recipe
    live_steps = recipe.to_dict().get("curve_operations", []) if recipe is not None else []
    # The last crop is the authored request only when it follows the live record's preparation.
    if steps and steps[:-1] == live_steps and steps[-1].get("operation") == "select_time_centres":
        step = steps[-1]
        if {"t_min", "t_max"} <= step.keys():
            yield step["t_min"], step["t_max"]
    yield window

    first, last = attribution["min"], attribution["max"]
    time = np.asarray(dataset.time, dtype=float)
    previous = np.max(time[time < first], initial=-np.inf)
    following = np.min(time[time > last], initial=np.inf)
    # Round the margin out first so cancellation near 0 µs cannot retain the omitted centre.
    margin = np.nextafter(TIME_WINDOW_ATOL_US, np.inf)
    left_margin = margin if support_start is None or previous >= support_start else 0
    right_margin = margin if support_start is None or following >= support_start else 0
    lower, upper = window
    if lower is not None:
        lower = max(min(lower, first), np.nextafter(previous + left_margin, np.inf))
    if upper is not None:
        upper = min(max(upper, last), np.nextafter(following - right_margin, -np.inf))
    yield lower, upper
    yield first, last


def saved_fit_curve_bounds(
    model: CompositeModel,
    dataset: MuonDataset,
    observations: GaussianObservations | None,
    window: tuple[float | None, float | None],
) -> tuple[float, float] | None:
    """Include verified centres and omit windows before the model's first arrival."""
    lower, upper = window
    x_min = float(np.min(dataset.time)) if lower is None else lower
    x_max = float(np.max(dataset.time)) if upper is None else upper
    if observations is not None:
        x_min = min(x_min, float(observations.time.min()))
        x_max = max(x_max, float(observations.time.max()))
    first_arrival = model.time_response.first_arrival_us
    if first_arrival is not None and x_max < first_arrival:
        return None
    if x_min > x_max:
        if lower is None:
            x_max = x_min
        elif upper is None:
            x_min = x_max
    return x_min, x_max


def saved_fit_curves(slot: FitSlot, dataset: MuonDataset) -> RunCurves | None:
    """A saved single fit's dense curve over its window, and its normalised residuals.

    ``None`` for a missing drawable model or a window outside its support.
    An open window side, including an unrecorded historical window, reaches
    the record edge. The caller runs model evaluation off the GUI thread.
    """
    drawable = saved_fit_model(slot)
    if drawable is None:
        return None
    model, values = drawable
    observations = saved_fit_observations(slot, dataset)
    window = saved_fit_time_window(slot, dataset, model, observations)
    bounds = saved_fit_curve_bounds(model, dataset, observations, window)
    if bounds is None:
        return None
    curve = dense_fit_curve(model, values, *bounds)
    sigma = observations.stated_sigma if observations is not None else None
    if sigma is None:
        return RunCurves(curve, (np.array([]), np.array([])))
    predicted = model.function(observations.time, **values)
    return RunCurves(curve, (observations.time, (observations.values - predicted) / sigma))


def _saved_fit_comparison_key(
    slot: FitSlot,
) -> tuple[tuple[str, int], Objective, tuple] | None:
    """Matching observations, likelihoods, and source context share a ranking pool."""
    attribution = (slot.result or {}).get("input_attribution")
    if spectral_weight_policy(attribution) in (
        SpectralWeightPolicy.UNKNOWN,
        SpectralWeightPolicy.UNIT,
    ) or (attribution or {}).get("coupled_unit_weights"):
        return None
    data_key = slot.data_key()
    objective = None if slot.result is None else slot.result.get("objective")
    return (
        None
        if data_key is None or objective is None
        else (
            data_key,
            Objective(objective),
            source_context_key(slot.result.get("input_attribution")),
        )
    )


def saved_fit_score(slot: FitSlot, metric: SelectionMetric) -> float:
    """Criterion from recorded χ² and npar; NaN without known data and objective."""
    comparison_key = _saved_fit_comparison_key(slot)
    if comparison_key is None:
        return math.nan
    score = InformationCriteria(
        float(slot.result["chi_squared"]), int(slot.result["npar"]), comparison_key[0][1]
    ).value(metric)
    return math.nan if score is None else score


def summarise_saved_fits(
    fits: Sequence[tuple[FitSlot, str]],
    dataset: MuonDataset,
    metric: SelectionMetric,
    curves: Mapping[str, RunCurves],
    *,
    first: str,
) -> tuple[CandidateSummary, ...]:
    """One single-run summary per saved fit, ranked within matching data and recorded objectives.

    ``fits`` pairs each slot with the name it reads under; the summary's key is
    its ``fit_id``. Fits sharing :meth:`FitSlot.data_key` saw the same points,
    and must record the same objective and source context to share Δ and weights. A group of one
    or a fit with no key/objective is not ranked (Δ is infinite, its weight 0). The group
    holding *first* leads, then the others in the order given. ``curves``
    holds the dense curves built so far; a fit missing from it has none yet.
    """
    groups: dict[object, list[tuple[FitSlot, str]]] = {}
    for slot, name in fits:
        comparison_key = _saved_fit_comparison_key(slot)
        groups.setdefault(comparison_key if comparison_key is not None else slot.fit_id, []).append(
            (slot, name)
        )
    ordered = sorted(
        groups.values(), key=lambda group: all(slot.fit_id != first for slot, _ in group)
    )
    summaries: list[CandidateSummary] = []
    for group in ordered:
        scores = [saved_fit_score(slot, metric) for slot, _ in group]
        ranked = len(group) > 1
        deltas = score_deltas(scores) if ranked else [math.inf]
        weights = information_weights(scores) if ranked else [0.0]
        order = sorted(range(len(group)), key=lambda index: deltas[index])
        summaries.extend(
            _saved_fit_summary(
                *group[index], dataset, scores[index], deltas[index], weights[index], curves
            )
            for index in order
        )
    return tuple(summaries)


def _saved_fit_summary(
    slot: FitSlot,
    name: str,
    dataset: MuonDataset,
    score: float,
    delta: float,
    weight: float,
    curves: Mapping[str, RunCurves],
) -> CandidateSummary:
    run = RunFit(
        run_number=int(dataset.run_number),
        run_label=dataset.run_label,
        axis_value=math.nan,
        curves=curves.get(slot.fit_id),
        reduced_chi_squared=slot.reduced_chi_squared(),
    )
    values = slot.fitted_values()
    errors = (slot.result or {}).get("uncertainties") or {}
    bounds = {str(entry["name"]): entry for entry in slot.parameters}
    rows = []
    for parameter_name, value in values.items():
        entry = bounds.get(parameter_name, {})
        # A fit that recorded no uncertainties (a legacy slot) is split by its table's Fix.
        free = parameter_name in errors if errors else not entry.get("fixed", False)
        error = float(errors[parameter_name]) if parameter_name in errors else math.nan
        parameter = Parameter(
            parameter_name,
            float(value),
            min=_bound(entry.get("min"), -math.inf),
            max=_bound(entry.get("max"), math.inf),
            fixed=not free,
        )
        rows.append(
            ParameterRow(
                name=parameter_name,
                role=ParameterRole.FITTED if free else ParameterRole.FIXED,
                values=(Estimate(float(value), error),),
                run_flags=(parameter_flags(parameter, error),),
            )
        )
    role_order = (ParameterRole.FITTED, ParameterRole.FIXED)
    return CandidateSummary(
        key=slot.fit_id,
        title=name,
        metric_value=score,
        delta=delta,
        weight=weight,
        gate_passed=None,
        gate_summary=""
        if saved_fit_matches(slot, dataset)
        else "Historical fit: observations, source context, or computation are different or unverified.",
        series_warnings=(),
        runs=(run,),
        parameters=tuple(sorted(rows, key=lambda row: role_order.index(row.role))),
        prescreen=False,
    )


def _bound(text: object, default: float) -> float:
    """A parameter-table bound cell as a float; a blank cell is unbounded."""
    return float(str(text)) if text is not None and str(text).strip() else default


def _candidate_summary(
    assessment: GlobalCandidateAssessment,
    datasets_by_run: Mapping[int, MuonDataset],
    score: float,
    delta: float,
    weight: float,
) -> CandidateSummary:
    runs = tuple(
        RunFit(
            run_number=diagnostic.run_number,
            run_label=diagnostic.run_label,
            axis_value=diagnostic.axis_value,
            curves=RunCurves(
                assessment.fitted_curves_by_run[diagnostic.run_number],
                normalised_residuals(
                    datasets_by_run[diagnostic.run_number],
                    assessment.fitted_curves_by_run[diagnostic.run_number],
                    result=assessment.fit_results_by_run[diagnostic.run_number],
                ),
            ),
            reduced_chi_squared=assessment.fit_results_by_run[
                diagnostic.run_number
            ].reduced_chi_squared,
        )
        for diagnostic in assessment.run_diagnostics
        if diagnostic.run_number in assessment.fit_results_by_run
    )
    fits = [assessment.fit_results_by_run[run.run_number] for run in runs]
    roles = (
        *((name, ParameterRole.GLOBAL) for name in assessment.global_param_names),
        *((name, ParameterRole.LOCAL) for name in assessment.local_param_names),
        *((name, ParameterRole.FIXED) for name in assessment.fixed_param_names),
    )
    parameters = tuple(
        _parameter_row(
            name,
            role,
            fits,
            shared=role is ParameterRole.GLOBAL and not assessment.prescreen_only,
        )
        for name, role in roles
    )
    return CandidateSummary(
        key=assessment.selection_key,
        title=assessment.template.title,
        metric_value=score,
        delta=delta,
        weight=weight,
        gate_passed=assessment.residual_gate_passed,
        gate_summary=_gate_summary(
            [(d.run_number, d.run_label, d.gate_reasons) for d in assessment.run_diagnostics],
            parameters,
            runs,
        ),
        series_warnings=assessment.series_warnings,
        runs=runs,
        # Only a coupled fit shares a global; a pre-screen fits each run alone.
        parameters=parameters,
        prescreen=assessment.prescreen_only,
    )


def _parameter_row(
    name: str, role: ParameterRole, fits: Sequence[FitResult], *, shared: bool
) -> ParameterRow:
    estimates: list[Estimate] = []
    run_flags: list[tuple[ParameterFlag, ...]] = []
    for fit in fits:
        # A failed fit carries no parameters; its value is unknown, not a runaway.
        if name not in fit.parameters:
            estimates.append(Estimate(math.nan, math.nan))
            run_flags.append(())
            continue
        error = float(fit.uncertainties.get(name, math.nan))
        parameter = fit.parameters[name]
        estimates.append(Estimate(float(parameter.value), error))
        run_flags.append(parameter_flags(parameter, error))
    return ParameterRow(
        name=name,
        role=role,
        values=estimates[0] if shared else tuple(estimates),
        run_flags=tuple(run_flags),
    )


def _gate_summary(
    reasons_by_run: Sequence[tuple[int, str, Sequence[str]]],
    parameters: Sequence[ParameterRow],
    runs: Sequence[RunFit],
) -> str:
    """The gate reasons, minus the bound hits the parameter flags already carry.

    ``reasons_by_run`` holds (run number, run label, reasons); a reason names its
    runs only when there is more than one run to tell apart. The gate's "X at
    lower/upper bound" reason and the parameter flag share one definition
    (:func:`bound_side`), so a flagged bound hit is said once, by the flag.
    """
    flagged = {
        (run.run_number, f"{row.name} {flag.value}")
        for row in parameters
        for run, flags in zip(runs, row.run_flags, strict=True)
        for flag in flags
        if flag in _BOUND_FLAGS.values()
    }
    runs_by_reason: dict[str, list[str]] = {}
    for run_number, run_label, reasons in reasons_by_run:
        for reason in reasons:
            if (run_number, reason) not in flagged:
                runs_by_reason.setdefault(reason, []).append(run_label)
    if len(reasons_by_run) == 1:
        return "; ".join(runs_by_reason)
    return "; ".join(
        f"{reason} ({'run' if len(labels) == 1 else 'runs'} {', '.join(labels)})"
        for reason, labels in runs_by_reason.items()
    )


@dataclass(frozen=True)
class ParameterPair:
    """One parameter name across candidates A and B; a side lacking it is ``None``."""

    name: str
    a: ParameterRow | None
    b: ParameterRow | None

    @property
    def sigma_difference(self) -> float | None:
        """k = |a − b| / √(σa² + σb²) for a global both candidates share, else ``None``.

        k is NaN when the errors are zero or unknown: the difference is unmeasured.
        """
        if self.a is None or self.b is None:
            return None
        a, b = self.a.values, self.b.values
        if not (isinstance(a, Estimate) and isinstance(b, Estimate)):
            return None
        combined = math.hypot(a.error, b.error)
        return abs(a.value - b.value) / combined if combined > 0.0 else math.nan

    @property
    def difference_text(self) -> str:
        """``"differs by 3.1σ"`` when k ≥ ``DIFFERENCE_SIGMA_THRESHOLD``, else empty."""
        k = self.sigma_difference
        if k is None or not k >= DIFFERENCE_SIGMA_THRESHOLD:
            return ""
        return f"differs by {k:.1f}σ"


def compare_parameters(a: CandidateSummary, b: CandidateSummary) -> tuple[ParameterPair, ...]:
    """A's and B's parameters paired by name: globals, then locals, then fixed.

    A name's section is its role in A, or in B when A lacks it; within a section
    A's order comes first, then names only B has.
    """
    rows_a = {row.name: row for row in a.parameters}
    rows_b = {row.name: row for row in b.parameters}
    section = {name: row.role for name, row in {**rows_b, **rows_a}.items()}
    names = [*rows_a, *(name for name in rows_b if name not in rows_a)]
    role_order = tuple(ParameterRole)
    return tuple(
        ParameterPair(name, rows_a.get(name), rows_b.get(name))
        for name in sorted(names, key=lambda name: role_order.index(section[name]))
    )
