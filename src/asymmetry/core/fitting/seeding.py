"""One seeding function for fit-parameter start values, bounds and Fix state.

:func:`seed_parameters` answers "what should this model's parameters start at
for this data?" in one place, so every fit surface asks the same question and
gets the same answer. It composes five layers, each later one overriding the
values the earlier ones set:

1. **component static defaults** — ``param_defaults``, each parameter's
   ``default_min`` (``-inf`` when it has none), and the model's
   ``fixed_by_default_params``;
2. **record scale** (time domain, with a dataset) — use the same observations as a
   Gaussian fit. The magnitude of their early mean minus their tail seeds the
   amplitude, its sign seeds ``phase`` (0 or π), and the tail seeds the background;
3. **applied field** — ``field``/``B_L`` from a non-zero applied field, and
   ``frequency`` from its Larmor value when a bound dataset's Nyquist
   frequency can gate it (a start, not run-bound: the line being fitted may be
   an internal or critical field's, which a fitted value carries and the
   applied field does not);
4. **frequency-domain peaks** — the displayed spectrum's dominant peak for one
   dataset, or the per-parameter mean across a batch's datasets;
5. **individual-groups overrides** — background and ``phase`` held at zero,
   because that fit carries the absolute phase in its per-group nuisances.

``Seed.run_bound`` marks a value that *describes the run it was seeded from*
rather than the physics the user is fitting: the applied field and the frequency
peak. When a form is carried from one run to another, a run-bound value is stale
by construction and is re-seeded from the new run, while a value the user typed
or fitted is kept.

Every key returned is a name in ``model.param_names``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.component_tags import ParameterKind
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.likelihood import gaussian_selection
from asymmetry.core.fitting.parameter_carry import ComponentParameter
from asymmetry.core.fitting.parameter_models import ParameterCompositeModel, suggest_trend_seeds
from asymmetry.core.fitting.parameters import ParamInfo, param_info_map, split_parameter_name
from asymmetry.core.fitting.spectral import (
    dataset_nyquist_mhz,
    field_gauss_to_frequency_mhz,
    seed_peak_parameters_from_dataset,
)

#: Base names seeded from the run's applied field.
_FIELD_SEED_BASE_NAMES: frozenset[str] = frozenset({"field", "B_L"})

#: Base name of the Larmor frequency seeded from the applied field (MHz).
_FREQUENCY_SEED_BASE_NAME = "frequency"

#: Trend parameters that read as a baseline (start at the series' mean), as a
#: slope/amplitude (start at its span), or as a characteristic x (start at half
#: the fitted range). Exact names for the first two — ``m``/``a``/``b``/``c`` are
#: whole parameter names in the trend components, never prefixes — and prefixes
#: for the third, so a repeated component's ``tau_2`` reads the same as ``tau``.
_TREND_BASELINE_NAMES: frozenset[str] = frozenset({"c", "b"})
_TREND_SPAN_NAMES: frozenset[str] = frozenset({"m", "a"})
_TREND_HALF_RANGE_PREFIXES: tuple[str, ...] = ("B0", "tau", "nu")

#: Parameters that start held whatever model they appear in. ``shape_factor_a``
#: is a switch, not a fitted quantity: ``0`` selects the Carrington-Manzano
#: interpolation and any positive value the generalized reduced-gap law, so a
#: fit must not wander across that boundary unless the user releases it.
_ALWAYS_FIXED_PARAM_NAMES: frozenset[str] = frozenset({"shape_factor_a"})


@dataclass(frozen=True)
class Seed:
    """One parameter's starting value, bounds, Fix state and provenance."""

    value: float
    fixed: bool = False
    min: float = -math.inf
    max: float = math.inf
    #: True when the value describes the run it came from (applied field,
    #: frequency peak) rather than a physics guess that travels with the form.
    run_bound: bool = False


@dataclass(frozen=True)
class SeedContext:
    """What the seeding layers know about the data being fitted.

    ``dataset`` is the single record a surface fits; ``datasets`` the members of
    a batch. ``field_gauss`` is the applied field the surface attributes to the
    fit — one run's field, or the mean across a batch's members — with ``None``
    (or zero) meaning "no applied field to seed from".
    """

    dataset: MuonDataset | None = None
    datasets: tuple[MuonDataset, ...] = ()
    field_gauss: float | None = None
    domain: str = "time"
    individual_groups: bool = False


def record_scale_window_counts(n_points: int) -> tuple[int, int]:
    """Return the (early, late) sample counts framing a record's scale estimate.

    Both windows are a fixed fraction of the record with a five-sample floor, so
    a short record still has something to average.
    """
    n = max(int(n_points), 1)
    return min(n, max(5, n // 20)), min(n, max(5, n // 10))


def phase_seed_from_sign(amplitude_delta: float) -> float:
    """0 if *amplitude_delta* is non-negative, else π.

    The one phase convention both the fit wizard's template seeding
    (``fit_wizard.py``'s ``phase_guess``) and the record-scale seeding layer
    use: a record whose early samples sit below its tail is 180° out of phase
    with a positive-amplitude cosine, so the sign lives in ``phase`` rather
    than in a negative amplitude the model's own convention does not carry.
    """
    return 0.0 if amplitude_delta >= 0.0 else math.pi


def record_scale_estimate(
    time: NDArray[np.float64], asymmetry: NDArray[np.float64]
) -> tuple[float, float]:
    """Return one record's ``(amplitude, tail)`` scale estimate.

    The tail is the mean of the late window and the amplitude the early
    window's mean above it — the crude but robust "how big is this signal and
    what does it settle to" reading that both the fit wizard's fingerprint and
    the record-scale seeding layer are built on.
    """
    early_count, late_count = record_scale_window_counts(len(time))
    y = np.asarray(asymmetry, dtype=float)
    tail = float(np.mean(y[-late_count:]))
    amplitude = float(np.mean(y[:early_count]) - tail)
    return amplitude, tail


def record_scale_samples(dataset: MuonDataset) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the time and asymmetry of the usable Gaussian observations."""
    mask = gaussian_selection(dataset).mask
    return np.asarray(dataset.time, dtype=float)[mask], dataset.asymmetry_percent[mask]


def seed_parameters(model: CompositeModel, context: SeedContext) -> dict[str, Seed]:
    """Return a starting :class:`~asymmetry.core.fitting.seeding.Seed` for every parameter of *model*.

    The layers are applied in the order documented at the top of this module;
    each one overrides the values of those before it.
    """
    seeds = _static_default_seeds(model, context)
    _apply_values(seeds, _record_scale_values(model, context), run_bound=False)
    _apply_values(seeds, _applied_field_values(model, context), run_bound=True)
    _apply_values(seeds, _larmor_frequency_values(model, context), run_bound=False)
    _apply_values(seeds, _frequency_peak_values(model, context), run_bound=True)
    _hold_at_zero(seeds, _individual_group_held_names(model, context))
    return seeds


#: A solved line amplitude above this multiple of the record's own excursion is
#: an artefact of nearly collinear columns, not a start.
_SEED_SCALE_LIMIT = 2.0


def line_amplitude_phase_values(
    model: CompositeModel, dataset: MuonDataset, values: dict[str, float]
) -> dict[str, float]:
    """Each precessing term's amplitude and phase, solved linearly at *values*' frequencies.

    At fixed frequencies and rates a term ``A cos(ωt + φ) g(t)`` is
    ``A cos φ · cos(ωt) g − A sin φ · sin(ωt) g``: linear in its two
    coefficients, so a weighted least-squares solve against the record (with a
    constant for the background) gives every line's ``A`` and ``φ`` at once.
    Two lines inside one FFT peak then start apart in phase and amplitude
    rather than both at the record-scale guess, where a fit collapses one of
    them onto the other.
    """
    mask = gaussian_selection(dataset).mask
    if not mask.any():
        return {}
    time = np.asarray(dataset.time, dtype=float)[mask]
    identities = model.parameter_identities()
    kinds = model.parameter_kinds()
    by_component: dict[int, dict[ParameterKind, str]] = {}
    # Only an Oscillatory term is A cos(2πft + φ): a Bessel's or a powder
    # average's phase does not split into a cosine and a sine column.
    for name, identity in identities.items():
        if (
            isinstance(identity, ComponentParameter)
            and model.components[identity.component].name == "Oscillatory"
        ):
            by_component.setdefault(identity.component, {})[kinds[name]] = name
    span = float(time[-1] - time[0])
    # A line completing under a cycle in the record is a slope the background
    # absorbs: it keeps its record-scale start and stays out of the solve.
    lines = [
        (names[ParameterKind.AMPLITUDE], names[ParameterKind.PHASE])
        for names in by_component.values()
        if ParameterKind.PHASE in names
        and ParameterKind.AMPLITUDE in names
        and ParameterKind.FREQUENCY in names
        and abs(values[names[ParameterKind.FREQUENCY]]) * span >= 1.0
    ]
    backgrounds = [name for name, kind in kinds.items() if kind == ParameterKind.BACKGROUND]
    if not lines or len(backgrounds) > 1:
        return {}
    silent = dict(values) | {amplitude: 0.0 for amplitude, _ in lines}
    silent |= {name: 0.0 for name in backgrounds}
    rest = model.function(time, **silent)
    columns = []
    for amplitude, phase in lines:
        for quadrature in (0.0, -math.pi / 2):
            columns.append(
                model.function(time, **(silent | {amplitude: 1.0, phase: quadrature})) - rest
            )
    if backgrounds:
        columns.append(np.ones_like(time))
    asymmetry = dataset.asymmetry_percent[mask]
    weights = 1.0 / dataset.error_percent[mask]
    solution, *_ = np.linalg.lstsq(
        np.column_stack(columns) * weights[:, None],
        (asymmetry - rest) * weights,
        rcond=None,
    )
    scale = float(np.max(np.abs(asymmetry - np.median(asymmetry))))
    amplitudes = np.hypot(solution[0 : 2 * len(lines) : 2], solution[1 : 2 * len(lines) : 2])
    # Columns that nearly cancel give amplitudes no record holds: keep the old starts.
    if np.any(amplitudes > _SEED_SCALE_LIMIT * scale):
        return {}
    seeded = {}
    for index, (amplitude, phase) in enumerate(lines):
        cosine, sine = solution[2 * index], solution[2 * index + 1]
        seeded[amplitude] = float(math.hypot(cosine, sine))
        seeded[phase] = float(math.atan2(-sine, cosine) % (2 * math.pi))
    if backgrounds:
        seeded[backgrounds[0]] = float(solution[-1])
    return seeded


def seed_trend_parameters(
    model: ParameterCompositeModel, x: NDArray[np.float64], y: NDArray[np.float64]
) -> dict[str, Seed]:
    """Return a starting :class:`~asymmetry.core.fitting.seeding.Seed` for every parameter of a trend model.

    Three layers, as for a fit model: static component defaults, then the
    series' own scale (``asymmetry.core.fitting.seeding._trend_scale_values`` — a baseline at the mean of
    ``y``, a slope/amplitude at its span, a characteristic x at half the fitted
    range), then
    :func:`~asymmetry.core.fitting.parameter_models.suggest_trend_seeds`, which
    is what makes a critical-temperature component converge without a hand
    reseed. A trend is fitted against a series rather than a run, so nothing
    here is run-bound.
    """
    seeds = _base_seeds(model.param_info, model.param_defaults, frozenset())
    _apply_values(seeds, _trend_scale_values(model, x, y), run_bound=False)
    _apply_values(seeds, suggest_trend_seeds(model, x, y), run_bound=False)
    return seeds


# ── layers ──────────────────────────────────────────────────────────────────


def _static_default_seeds(model: CompositeModel, context: SeedContext) -> dict[str, Seed]:
    """Layer 1: each component's declared defaults, lower bound and Fix state."""
    return _base_seeds(
        param_info_map(model.param_names), model.param_defaults, model.fixed_by_default_params()
    )


def _record_scale_values(model: CompositeModel, context: SeedContext) -> dict[str, float]:
    """Layer 2: amplitude, phase and background parameters from the record's own scale.

    Amplitude-role parameters always seed positive: the record's early-vs-tail
    sign is instead carried by ``phase`` (0 or π, :func:`phase_seed_from_sign`)
    — the fit wizard's own split — so a negative-amplitude start never fights
    a model whose amplitude is physically non-negative.
    """
    if context.domain != "time" or context.dataset is None:
        return {}
    time, asymmetry = record_scale_samples(context.dataset)
    if not time.size:
        return {}
    amplitude, tail = record_scale_estimate(time, asymmetry)
    phase = phase_seed_from_sign(amplitude)
    by_kind = {
        ParameterKind.BACKGROUND: tail,
        ParameterKind.AMPLITUDE: abs(amplitude),
        ParameterKind.PHASE: phase,
    }
    return {
        param_name: by_kind[kind]
        for param_name, kind in model.parameter_kinds().items()
        if kind in by_kind
    }


def _applied_field_values(model: CompositeModel, context: SeedContext) -> dict[str, float]:
    """Layer 3: ``field``/``B_L`` from the applied field."""
    field_gauss = context.field_gauss
    if field_gauss is None or field_gauss == 0.0:
        return {}
    return {
        param_name: float(field_gauss)
        for param_name in model.param_names
        if split_parameter_name(param_name)[0] in _FIELD_SEED_BASE_NAMES
    }


def _larmor_frequency_values(model: CompositeModel, context: SeedContext) -> dict[str, float]:
    """Layer 3: ``frequency`` (MHz) at the applied field's Larmor value.

    Only when a single dataset is bound, so its own Nyquist frequency can gate
    the seed — a Larmor value at or above it would alias, seeding a frequency
    the record cannot show rather than the one it can.
    """
    field_gauss = context.field_gauss
    if field_gauss is None or field_gauss == 0.0 or context.dataset is None:
        return {}
    larmor_mhz = field_gauss_to_frequency_mhz(abs(field_gauss))
    if larmor_mhz >= dataset_nyquist_mhz(context.dataset.time):
        return {}
    return {
        param_name: larmor_mhz
        for param_name in model.param_names
        if split_parameter_name(param_name)[0] == _FREQUENCY_SEED_BASE_NAME
    }


def _frequency_peak_values(model: CompositeModel, context: SeedContext) -> dict[str, float]:
    """Layer 4: peak height/centre/width/background read off the spectrum.

    A batch seeds from the per-parameter mean across its members, so one
    member's noisy spectrum cannot drag the whole series' start value.
    """
    if context.domain != "frequency":
        return {}
    if context.datasets:
        values_by_name: dict[str, list[float]] = {}
        for dataset in context.datasets:
            for name, value in seed_peak_parameters_from_dataset(dataset, model).items():
                values_by_name.setdefault(name, []).append(float(value))
        return {name: float(np.mean(values)) for name, values in values_by_name.items()}
    if context.dataset is None:
        return {}
    return {
        name: float(value)
        for name, value in seed_peak_parameters_from_dataset(context.dataset, model).items()
    }


def _trend_scale_values(
    model: ParameterCompositeModel, x: NDArray[np.float64], y: NDArray[np.float64]
) -> dict[str, float]:
    """The trend layer beneath :func:`suggest_trend_seeds`: the series' scale.

    A plain trend component knows nothing about the quantity it is fitted to,
    so its declared defaults are arbitrary numbers. These three readings put it
    in the data's neighbourhood instead: a constant/intercept starts at the mean
    of ``y``, a slope or amplitude at ``y``'s span, and a characteristic x
    (``B0``, ``tau``, ``nu``) at half the fitted x-range. A positive-definite
    decay constant (``D``) is only floored off zero. Names are matched by
    prefix, which is what makes the same reading apply to a repeated
    component's suffixed parameters.
    """
    y_values = np.asarray(y, dtype=float)
    x_values = np.asarray(x, dtype=float)
    finite_y = np.any(np.isfinite(y_values))
    y_mean = float(np.nanmean(y_values)) if finite_y else 0.0
    y_span = float(np.nanmax(y_values) - np.nanmin(y_values)) if finite_y else 1.0
    finite_x = np.any(np.isfinite(x_values))
    x_min = float(np.nanmin(x_values)) if finite_x else 0.0
    x_max = float(np.nanmax(x_values)) if finite_x else 1.0

    values: dict[str, float] = {}
    for param_name in model.param_names:
        default = float(model.param_defaults[param_name])
        if param_name in _TREND_BASELINE_NAMES:
            values[param_name] = y_mean
        elif param_name in _TREND_SPAN_NAMES:
            values[param_name] = y_span if y_span > 0.0 else default
        elif param_name.startswith(_TREND_HALF_RANGE_PREFIXES):
            values[param_name] = max(1e-6, (x_max - x_min) / 2.0)
        elif param_name.startswith("D"):
            values[param_name] = max(1e-6, default)
    from asymmetry.core.utils.constants import GAUSS_TO_TESLA, MUON_GYROMAGNETIC_RATIO_MHZ_PER_T

    for index, component in enumerate(model.components):
        if component.name == "Redfield":
            # The turnover scale is a frequency, not a field; λ(0)=D²/(2ν).
            fields = np.abs(x_values[np.isfinite(x_values) & (x_values != 0)])
            nu = (
                float(np.median(fields)) * GAUSS_TO_TESLA * MUON_GYROMAGNETIC_RATIO_MHZ_PER_T
                if fields.size
                else component.param_defaults["nu"]
            )
            values.update(
                {
                    model.component_param_name(index, "nu"): max(nu, 1e-6),
                    model.component_param_name(index, "D"): math.sqrt(
                        max(2 * nu * (float(np.nanmax(y_values)) if finite_y else 0.0), 1e-12)
                    ),
                    model.component_param_name(index, "m"): component.param_defaults["m"],
                }
            )
    return values


def _individual_group_held_names(model: CompositeModel, context: SeedContext) -> list[str]:
    """Layer 5: the parameters an individual-groups fit holds at zero.

    That fit gives every detector group its own background and its own absolute
    phase nuisance, so the shared model's background and ``phase`` would be
    degenerate with them.
    """
    if not context.individual_groups:
        return []
    return [
        param_name
        for param_name, kind in model.parameter_kinds().items()
        if kind in (ParameterKind.BACKGROUND, ParameterKind.PHASE)
    ]


# ── composition helpers ─────────────────────────────────────────────────────


def _base_seeds(
    param_info: dict[str, ParamInfo],
    param_defaults: dict[str, float],
    fixed_by_default: set[str],
) -> dict[str, Seed]:
    """Return the static seed of every named parameter."""
    fixed_names = set(fixed_by_default) | _ALWAYS_FIXED_PARAM_NAMES
    return {
        param_name: Seed(
            value=float(param_defaults[param_name]),
            fixed=param_name in fixed_names,
            min=-math.inf if info.default_min is None else float(info.default_min),
            max=math.inf,
        )
        for param_name, info in param_info.items()
    }


def _apply_values(seeds: dict[str, Seed], values: dict[str, float], *, run_bound: bool) -> None:
    """Overwrite the value (and run-boundness) of each seed a layer names."""
    for param_name, value in values.items():
        seeds[param_name] = replace(seeds[param_name], value=float(value), run_bound=run_bound)


def _hold_at_zero(seeds: dict[str, Seed], param_names: Iterable[str]) -> None:
    """Set each named seed to zero and Fix it."""
    for param_name in param_names:
        seeds[param_name] = replace(seeds[param_name], value=0.0, fixed=True, run_bound=False)


__all__ = [
    "Seed",
    "SeedContext",
    "line_amplitude_phase_values",
    "phase_seed_from_sign",
    "record_scale_estimate",
    "record_scale_samples",
    "record_scale_window_counts",
    "seed_parameters",
    "seed_trend_parameters",
]
