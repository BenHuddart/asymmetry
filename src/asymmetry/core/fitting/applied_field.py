"""How the fit wizards read the applied field: which parameters it holds, and at what value."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence

from asymmetry.core.fitting.component_tags import FieldGeometry
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.models import field_decoupling_threshold_gauss
from asymmetry.core.fitting.parameters import Parameter, split_parameter_name
from asymmetry.core.fitting.peak_detection import PeakAnalysis
from asymmetry.core.fitting.spectral import (
    field_gauss_to_frequency_mhz,
    frequency_mhz_to_field_gauss,
)

#: Largest recorded |field| still pinned as a *nulled* longitudinal component.
#:
#: The scope tolerance (2 G) offers ZF families; this tighter 0.1 G metadata
#: tolerance represents a nulled magnet. It does not switch the Gaussian kernel.
ZERO_LONGITUDINAL_FIELD_MAX_GAUSS: float = 0.1

#: A positive field seed avoids the zero derivative at B_L=0 of either KT family.
_FREE_B_L_SEED_DECOUPLING_FACTOR: float = 2.0

#: The local-field width parameters of the ``B_L`` carriers — ``a_L`` for the
#: Lorentzian Kubo-Toyabe shapes, ``Delta`` for the Gaussian ones. Their seeded
#: value sets the decoupling scale the free-``B_L`` seed has to clear.
LONGITUDINAL_WIDTH_BASES: frozenset[str] = frozenset({"a_L", "Delta"})


def pinned_longitudinal_field(
    field_gauss: float | None, geometry: FieldGeometry | None
) -> float | None:
    """The value ``B_L`` should be pinned at, or ``None`` to leave it free.

    ``B_L`` is the applied field *along the initial muon polarisation*, and on a
    real spectrometer that is recorded metadata, not a fitted quantity. The
    policy:

    - **ZF geometry** → ``0``, whatever magnitude the record carries. A "zero
      field" label means the magnet is nulled; a non-zero setpoint alongside it
      is a stale or nominal reading, not a longitudinal field.
    - **magnitude ≈ 0** (``<= ZERO_LONGITUDINAL_FIELD_MAX_GAUSS``) in *any* or
      unknown geometry → ``0``. A zero applied field has a zero longitudinal
      component whatever its orientation.
    - **LF geometry with a known setpoint** → the setpoint magnitude.
    - anything else (TF with a real field; an unrecorded field in unknown or LF
      geometry) → ``None``, i.e. left free. A TF setpoint says nothing about the
      longitudinal component beyond "small", and there is nothing to pin to when
      the field was never recorded.

    The LF pin is deliberately *hard* rather than a window around the setpoint:
    see ``docs/reference/fit_wizard.rst``.
    """
    if geometry is FieldGeometry.ZF:
        return 0.0
    if field_gauss is None:
        return None
    magnitude = abs(float(field_gauss))
    if magnitude <= ZERO_LONGITUDINAL_FIELD_MAX_GAUSS:
        return 0.0
    if geometry is FieldGeometry.LF:
        return magnitude
    return None


def recorded_longitudinal_field(
    field_gauss: float | None, geometry: FieldGeometry | None
) -> float | None:
    """``B_L`` as the run's metadata records it, pinned or not; ``None`` if unrecorded.

    Beyond the pin, a setpoint recorded without a geometry tag counts (seeded,
    free to move): such runs — LF decoupling series with no
    ``field_direction``/``field_state`` — are not known to be transverse, so the
    recorded magnitude is the best evidence for ``B_L``. A confirmed TF run's
    setpoint says only that its longitudinal component is small, so it does not.
    """
    pinned = pinned_longitudinal_field(field_gauss, geometry)
    if pinned is None and field_gauss is not None and geometry is not FieldGeometry.TF:
        return abs(float(field_gauss))
    return pinned


def free_longitudinal_field_seed(default: float, width_per_us: float) -> float:
    """Seed inside the bounds with useful field sensitivity.

    Both KT families are even in B_L and have zero derivative at zero.
    Twice the weak-field scale is a useful positive seed; retain a larger default.
    """
    return max(
        float(default),
        _FREE_B_L_SEED_DECOUPLING_FACTOR * field_decoupling_threshold_gauss(width_per_us),
    )


def precession_field_names(model: CompositeModel) -> tuple[str, ...]:
    """The fields the muon precesses in, which the fit measures (``OscillatoryField``)."""
    return tuple(
        name for name, local in model.knight_observable_params().items() if local == "field"
    )


def applied_field_names(model: CompositeModel, *base_names: str) -> frozenset[str]:
    """The ``base_names`` (``field``, ``B_L``) parameters that stand for the magnet's field."""
    return frozenset(
        name for name in model.param_names if split_parameter_name(name)[0] in base_names
    ) - set(precession_field_names(model))


def precession_field_seeds(
    names: Sequence[str], line_frequencies_mhz: Sequence[float], resolution_mhz: float
) -> dict[str, float]:
    """A starting field (G) per name: one measured line each, strongest first.

    Names beyond the last line step up from it by one resolution element. Two
    cosines started at the same frequency are interchangeable, so the fit has no
    gradient that separates them.
    """
    seeds = {}
    for index, name in enumerate(names):
        unmeasured = max(0, index - len(line_frequencies_mhz) + 1)
        line = line_frequencies_mhz[min(index, len(line_frequencies_mhz) - 1)]
        seeds[name] = frequency_mhz_to_field_gauss(line + unmeasured * resolution_mhz)
    return seeds


def fields_at_measured_lines(
    entered_gauss: Mapping[str, float], analysis: PeakAnalysis
) -> dict[str, float]:
    """Each entered field moved to its nearest measured line, one name per line.

    An entered field says which line a parameter stands for. It is one number for
    a whole series, and a cosine fit finds its line only from within about one
    resolution element, so the starting value itself comes from the run. A name
    left without a line keeps the entered value.
    """
    lines = [frequency_mhz_to_field_gauss(peak.frequency_mhz) for peak in analysis.peaks]
    fields = dict(entered_gauss)
    waiting = set(fields)
    for _distance, name, line in sorted(
        (abs(line - value), name, line) for name, value in entered_gauss.items() for line in lines
    ):
        if name in waiting and line in lines:
            fields[name] = line
            waiting.remove(name)
            lines.remove(line)
    return fields


def precession_lines(
    model: CompositeModel, parameters: Iterable[Parameter]
) -> Iterator[tuple[Parameter, float]]:
    """Each fitted line's parameter with its frequency (MHz), whichever unit it is fitted in."""
    fields = precession_field_names(model)
    for parameter in parameters:
        if split_parameter_name(parameter.name)[0] == "frequency":
            yield parameter, abs(float(parameter.value))
        elif parameter.name in fields:
            yield parameter, abs(field_gauss_to_frequency_mhz(parameter.value))
