"""Deadtime correction utilities for raw detector histograms.

Deadtime coefficients ``tau_us`` are stored in μs (typically ``0.005``–``0.03`` μs,
i.e. 5–30 ns on pulsed muon spectrometers) and applied to raw positron counts
per time bin.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from numbers import Real

import numpy as np

from asymmetry.core.data.dataset import Histogram
from asymmetry.core.transform.corrections import (
    CorrectionOutcome,
    CorrectionOutcomes,
    CorrectionStatus,
)
from asymmetry.core.transform.fb_counts import BinWindow
from asymmetry.core.utils.constants import MUON_LIFETIME_US
from asymmetry.core.utils.perf import perf_timer


@dataclass(frozen=True)
class DeadtimeDomain:
    """Original detector ordinals and disjoint inclusive raw-bin intervals."""

    observations: tuple[tuple[int, tuple[BinWindow, ...]], ...]

    @property
    def detector_indices(self) -> tuple[int, ...]:
        """Required ordinals, without compacting a coefficient table."""
        return tuple(index for index, _ in self.observations)

    def to_dict(self) -> dict:
        """Record raw coordinates beside the effective correction."""
        return {
            "raw_bin_ranges": {
                str(index): [[window.first, window.last] for window in windows]
                for index, windows in self.observations
            },
            "detector_index_base": 0,
        }


class DeadtimeCorrectionError(ValueError):
    """A correction outside its raw-count or inverse-model domain."""

    def __init__(self, reason, *, detector=None, bin_index=None, occupancy=None):
        self.detector = detector
        self.bin_index = bin_index
        self.occupancy = occupancy
        location = "" if detector is None else f" for detector {detector + 1}"
        super().__init__(f"Deadtime correction rejected{location}: {reason}")


def _deadtime_number(value, name, *, detector=None, positive=False) -> float:
    """Parse a finite calibration or normalisation scalar at an input boundary."""
    requirement = "finite and > 0" if positive else "finite"
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise DeadtimeCorrectionError(f"{name} must be {requirement}", detector=detector) from None
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(number) or (positive and number <= 0):
        raise DeadtimeCorrectionError(f"{name} must be {requirement}", detector=detector)
    return number


@dataclass(frozen=True)
class DeadtimeCorrection:
    """Finite signed detector coefficients with an explicit acquisition normalisation.

    Parameters
    ----------
    tau_us : tuple of float
        Per-detector deadtime coefficients in μs (1 μs = 1000 ns), one per
        histogram in 0-based detector order.
    good_frames : float or None
        Number of good accelerator frames (dimensionless); required and
        strictly positive whenever any coefficient is non-zero.
    """

    tau_us: tuple[float, ...]
    good_frames: float | None

    def __post_init__(self):
        coefficients = tuple(
            _deadtime_number(value, "deadtime coefficient (µs)", detector=i)
            for i, value in enumerate(self.tau_us)
        )
        object.__setattr__(self, "tau_us", coefficients)
        if any(value != 0 for value in coefficients):
            object.__setattr__(
                self,
                "good_frames",
                _deadtime_number(self.good_frames, "good frames", positive=True),
            )

    @classmethod
    def from_grouping(cls, grouping: dict, n_histograms: int) -> DeadtimeCorrection:
        return cls(tuple(grouping["dead_time_us"][:n_histograms]), grouping.get("good_frames"))


def deadtime_occupancy(
    counts, tau_us, bin_width_us, good_frames, *, detector=None, raw_bin_indices=None
):
    """Return dimensionless occupancy ``N·τ/(Δt·F)`` for valid raw counts.

    Parameters
    ----------
    counts : array_like
        1D array of shape ``(N,)`` with raw non-negative positron counts per bin.
    tau_us : float
        Deadtime coefficient in μs (e.g. ``0.015`` for 15 ns; may be signed).
    bin_width_us : float
        Time-bin width Δt in μs (must be ``> 0``).
    good_frames : float
        Number of good frames ``F`` (dimensionless, must be ``> 0``).
    detector : int or None, optional
        0-based detector index used only to contextualise error messages.
    raw_bin_indices : array_like or None, optional
        Optional 1D integer array of shape ``(N,)`` mapping local bins to
        original acquisition bin indices for error reporting.

    Returns
    -------
    numpy.ndarray
        1D float64 array of shape ``(N,)`` giving dimensionless occupancy per
        bin (strictly ``< 1`` everywhere).

    Raises
    ------
    DeadtimeCorrectionError
        If counts are invalid or any bin reaches occupancy ``>= 1``.
    """
    tau = _deadtime_number(tau_us, "deadtime coefficient (µs)", detector=detector)
    width = _deadtime_number(bin_width_us, "bin width (µs)", detector=detector, positive=True)
    frames = _deadtime_number(good_frames, "good frames", detector=detector, positive=True)
    try:
        raw = np.asarray(counts)
        n = raw.astype(np.float64) if not np.iscomplexobj(raw) else None
    except (TypeError, ValueError, OverflowError):
        n = None
    if n is None or n.ndim != 1 or not np.all(np.isfinite(n) & (n >= 0)):
        raise DeadtimeCorrectionError(
            "raw counts must be finite and non-negative", detector=detector
        )
    with np.errstate(over="ignore", invalid="ignore"):
        occupancy = (n / frames) * (tau / width)
    if not np.all(np.isfinite(occupancy)):
        raise DeadtimeCorrectionError("N·τ/(Δt·F) must be finite", detector=detector)
    saturated = occupancy >= 1
    if np.any(saturated):
        index = int(np.argmax(occupancy))
        peak = float(occupancy[index])
        index = index if raw_bin_indices is None else int(raw_bin_indices[index])
        raise DeadtimeCorrectionError(
            f"occupancy N·τ/(Δt·F) reaches {peak:.6g} at bin {index} "
            f"({np.count_nonzero(saturated)} bins at or above 1); "
            "the non-paralysable model requires < 1.",
            detector=detector,
            bin_index=index,
            occupancy=peak,
        )
    return occupancy


def apply_deadtime_correction(
    counts,
    tau_us: float,
    bin_width_us: float,
    *,
    num_good_frames: float,
    detector: int | None = None,
    raw_bin_indices=None,
):
    """Invert the non-paralysable model on every raw bin, rejecting ``N·τ/(Δt·F) ≥ 1``.

    Applies ``N_corr = N / (1 - N * tau / (dt * n_frames))``.

    Parameters
    ----------
    counts : array_like
        1D array of shape ``(N,)`` with raw non-negative positron counts per bin.
    tau_us : float
        Deadtime coefficient in μs (1 μs = 1000 ns; signed fit parameter).
    bin_width_us : float
        Time-bin width Δt in μs (must be ``> 0``).
    num_good_frames : float
        Number of good frames ``F`` (dimensionless, must be ``> 0``).
    detector : int or None, optional
        0-based detector index for error reporting.
    raw_bin_indices : array_like or None, optional
        Optional 1D integer array of shape ``(N,)`` giving raw bin indices for
        error reporting.

    Returns
    -------
    numpy.ndarray
        1D float64 array of shape ``(N,)`` with deadtime-corrected counts per bin.

    Raises
    ------
    DeadtimeCorrectionError
        If inputs are invalid or any bin saturates (occupancy ``>= 1``).
    """
    # ISIS calibration coefficients are signed fit parameters, in µs. A negative
    # coefficient reduces counts; it is not a negative physical recovery interval.
    occupancy = deadtime_occupancy(
        counts,
        tau_us,
        bin_width_us,
        num_good_frames,
        detector=detector,
        raw_bin_indices=raw_bin_indices,
    )
    with np.errstate(over="ignore"):
        corrected = np.asarray(counts, dtype=np.float64) / (1 - occupancy)
    if not np.all(np.isfinite(corrected)):
        raise DeadtimeCorrectionError("corrected counts must be finite", detector=detector)
    return corrected


def estimate_deadtime_from_histograms(
    histograms: list[Histogram],
    *,
    t_good_offset: int = 0,
    last_good_bin: int | None = None,
    num_good_frames: float,
    max_bins: int = 400,
    detector_t0_bins: list[int] | None = None,
) -> float | None:
    """Estimate a uniform deadtime value from early-time detector counts.

    Averages the independently fitted rational-model coefficients across
    detectors to produce a single deadtime in μs for broadcast across grouped
    histograms.

    Parameters
    ----------
    histograms : list of Histogram
        Raw per-detector histograms (counts per bin).
    t_good_offset : int, optional
        Number of bins after ``t0_bin`` at which to start the fit window.
    last_good_bin : int or None, optional
        Inclusive 0-based upper bin limit, or ``None`` for the full histogram.
    num_good_frames : float
        Number of good accelerator frames (dimensionless, ``> 0``).
    max_bins : int, optional
        Maximum number of early-time bins included in each detector fit.
    detector_t0_bins : list of int or None, optional
        Optional per-detector 0-based ``t0`` bin indices overriding each
        histogram's own ``t0_bin``.

    Returns
    -------
    float or None
        Mean deadtime coefficient in μs across all detectors, or ``None`` if
        any detector fit fails.
    """
    calibrated = calibrate_deadtime_from_histograms(
        histograms,
        t_good_offset=t_good_offset,
        last_good_bin=last_good_bin,
        num_good_frames=num_good_frames,
        max_bins=max_bins,
        detector_t0_bins=detector_t0_bins,
    )
    if not calibrated:
        return None
    return float(np.mean(calibrated))


def calibrate_deadtime_from_histograms(
    histograms: list[Histogram],
    *,
    t_good_offset: int = 0,
    last_good_bin: int | None = None,
    num_good_frames: float,
    max_bins: int = 400,
    detector_t0_bins: list[int] | None = None,
) -> list[float] | None:
    """Fit per-detector deadtime coefficients in μs from the rational decay model.

    Parameters
    ----------
    histograms : list of Histogram
        Raw per-detector histograms (counts per bin).
    t_good_offset : int, optional
        Number of bins after ``t0_bin`` at which to start the fit window.
    last_good_bin : int or None, optional
        Inclusive 0-based upper bin limit, or ``None`` for the full histogram.
    num_good_frames : float
        Number of good frames (dimensionless, ``> 0``).
    max_bins : int, optional
        Maximum number of early-time bins per detector fit.
    detector_t0_bins : list of int or None, optional
        Optional per-detector 0-based ``t0`` bin overrides.

    Returns
    -------
    list of float or None
        List of length ``len(histograms)`` with deadtime coefficients in μs,
        or ``None`` if any detector fit fails.
    """
    result = fit_deadtime_calibration(
        histograms,
        num_good_frames=num_good_frames,
        t_good_offset=t_good_offset,
        last_good_bin=last_good_bin,
        max_bins=max_bins,
        detector_t0_bins=detector_t0_bins,
    )
    return None if result is None else list(result.tau_us)


@dataclass(frozen=True)
class DeadtimeCalibration:
    """Total per-detector coefficients and uncertainties in µs, ready for promotion."""

    tau_us: tuple[float, ...]
    errors_us: tuple[float | None, ...]
    method: str
    source_run: int | None

    def __post_init__(self):
        if not self.tau_us or len(self.errors_us) != len(self.tau_us):
            raise ValueError("a calibration requires one coefficient and error per detector")
        if self.method not in {"count_fit", "calibrate", "estimate", "maxent_fit"}:
            raise ValueError("unknown deadtime calibration method")
        if self.source_run is not None and (
            not isinstance(self.source_run, (int, np.integer))
            or isinstance(self.source_run, (bool, np.bool_))
        ):
            raise ValueError("deadtime calibration source run must be an integer")
        coefficients = tuple(
            _deadtime_number(v, "deadtime coefficient (µs)", detector=i)
            for i, v in enumerate(self.tau_us)
        )
        errors = tuple(
            None if v is None else _deadtime_number(v, "deadtime error (µs)")
            for v in self.errors_us
        )
        if any(v is not None and v < 0 for v in errors):
            raise ValueError("deadtime calibration errors must be non-negative")
        object.__setattr__(self, "tau_us", coefficients)
        object.__setattr__(self, "errors_us", errors)
        if self.source_run is not None:
            object.__setattr__(self, "source_run", int(self.source_run))

    @classmethod
    def from_increment(
        cls,
        base: CorrectionOutcome,
        increment_us: float,
        *,
        n_histograms: int,
        detector_indices: list[int],
        error_us: float | None,
        source_run: int,
    ):
        """Compose the fitted residual with the exact table applied to its data."""
        CorrectionOutcomes(deadtime=base).require_complete()
        if base.status is CorrectionStatus.SKIPPED:
            raise ValueError("a skipped File correction cannot supply a complete calibration base")
        values = (
            list(base.effective["tau_us"])
            if base.status == CorrectionStatus.APPLIED
            else [0.0] * n_histograms
        )
        if len(values) != n_histograms or not detector_indices:
            raise ValueError(
                "deadtime calibration requires a complete base table and fitted detectors"
            )
        errors = [None] * n_histograms
        delta = _deadtime_number(increment_us, "deadtime increment (µs)")
        if len(set(detector_indices)) != len(detector_indices):
            raise ValueError("fitted deadtime detector indices must be unique")
        for i in detector_indices:
            if not 0 <= i < n_histograms:
                raise ValueError("fitted deadtime detector is outside the run")
            # A nonzero base has no recorded covariance with the residual fit.
            errors[i] = error_us if values[i] == 0 else None
            values[i] += delta
        return cls(tuple(values), tuple(errors), "count_fit", source_run)


@dataclass(frozen=True)
class DeadtimeCalibrationFailure:
    """Why a complete calibration is unavailable, with the first zero-based detector index."""

    detector_index: int | None
    reason: str


def fit_deadtime_calibration(
    histograms: list[Histogram],
    *,
    num_good_frames: float,
    t_good_offset: int = 0,
    last_good_bin: int | None = None,
    max_bins: int = 400,
    detector_t0_bins: list[int] | None = None,
    source_run: int | None = None,
    method: str = "calibrate",
    cancel_callback: Callable[[], bool] | None = None,
) -> DeadtimeCalibration | None:
    """Fit a complete signed deadtime calibration across all detectors.

    Parameters
    ----------
    histograms : list of Histogram
        Raw per-detector histograms (counts per bin).
    num_good_frames : float
        Number of good frames (dimensionless, ``> 0``).
    t_good_offset : int, optional
        Bins after ``t0_bin`` to start the early-time fit window.
    last_good_bin : int or None, optional
        Inclusive 0-based upper bin limit, or ``None``.
    max_bins : int, optional
        Maximum number of bins in the fit window.
    detector_t0_bins : list of int or None, optional
        Optional per-detector 0-based ``t0`` bin overrides.
    source_run : int or None, optional
        Optional run number recorded for provenance.
    method : str, optional
        Calibration mode: ``"calibrate"`` (per-detector) or ``"estimate"``
        (broadcast detector mean).
    cancel_callback : callable or None, optional
        Zero-argument cooperative cancellation predicate returning ``bool``.

    Returns
    -------
    DeadtimeCalibration or None
        Complete calibration (coefficients and 1σ errors in μs), or ``None``
        if any detector fit is unavailable.
    """
    result = diagnose_deadtime_calibration(
        histograms,
        num_good_frames=num_good_frames,
        t_good_offset=t_good_offset,
        last_good_bin=last_good_bin,
        max_bins=max_bins,
        detector_t0_bins=detector_t0_bins,
        source_run=source_run,
        method=method,
        cancel_callback=cancel_callback,
    )
    return result if isinstance(result, DeadtimeCalibration) else None


def diagnose_deadtime_calibration(
    histograms: list[Histogram],
    *,
    num_good_frames: float,
    t_good_offset: int = 0,
    last_good_bin: int | None = None,
    max_bins: int = 400,
    detector_t0_bins: list[int] | None = None,
    source_run: int | None = None,
    method: str = "calibrate",
    cancel_callback: Callable[[], bool] | None = None,
) -> DeadtimeCalibration | DeadtimeCalibrationFailure:
    """Fit independent signed deadtime coefficients using RUMDA (RAL-94-080), §4.

    Models observed counts as ``M = N / (1 + N d / (Δt F))``, where ``d`` and
    ``Δt`` are in μs and ``F`` is dimensionless. Uses raw-count Poisson
    standard deviations with the transformed linear regression supplying a
    signed starting point.

    Parameters
    ----------
    histograms : list of Histogram
        Raw per-detector histograms (counts per bin).
    num_good_frames : float
        Number of good frames ``F`` (dimensionless, ``> 0``).
    t_good_offset : int, optional
        Bins after ``t0_bin`` to start the fit window.
    last_good_bin : int or None, optional
        Inclusive 0-based upper bin limit, or ``None``.
    max_bins : int, optional
        Maximum number of bins per detector fit window.
    detector_t0_bins : list of int or None, optional
        Optional per-detector 0-based ``t0`` bin overrides.
    source_run : int or None, optional
        Optional run number recorded for provenance.
    method : str, optional
        ``"calibrate"`` (independent per-detector values) or ``"estimate"``
        (mean broadcast to all detectors).
    cancel_callback : callable or None, optional
        Zero-argument cooperative cancellation predicate returning ``bool``.

    Returns
    -------
    DeadtimeCalibration or DeadtimeCalibrationFailure
        Complete calibration with coefficients and 1σ errors in μs, or a
        failure record naming the first failing 0-based detector index.
    """
    frames = _deadtime_number(num_good_frames, "good frames", positive=True)
    if not histograms:
        return DeadtimeCalibrationFailure(None, "no detector histograms are available")
    offset, window_limit = int(t_good_offset), int(max_bins)
    if offset < 0 or window_limit < 3:
        raise ValueError(
            "deadtime calibration requires a non-negative offset and at least three bins"
        )
    if detector_t0_bins is not None and len(detector_t0_bins) != len(histograms):
        raise ValueError("deadtime calibration requires one t0 per detector")
    coefficients, errors = [], []
    for i, histogram in enumerate(histograms):
        if cancel_callback is not None and cancel_callback():
            raise CancelledError
        width = _deadtime_number(histogram.bin_width, "bin width (µs)", positive=True)
        counts = np.asarray(histogram.counts, dtype=float)
        if not np.all(np.isfinite(counts)) or np.any(counts < 0):
            raise DeadtimeCorrectionError(
                "calibration counts must be finite and non-negative", detector=i
            )
        t0 = histogram.t0_bin if detector_t0_bins is None else detector_t0_bins[i]
        start = max(0, int(t0) + offset)
        end = counts.size if last_good_bin is None else min(counts.size, int(last_good_bin) + 1)
        observed = counts[start : min(end, start + window_limit)]
        if observed.size < 3:
            return DeadtimeCalibrationFailure(
                i, f"at least 3 bins are required in the fit window (found {observed.size})"
            )
        positive_bins = np.count_nonzero(observed)
        if positive_bins < 3:
            return DeadtimeCalibrationFailure(
                i,
                f"only {positive_bins} of {observed.size} bins in the fit window "
                "have positive counts (at least 3 required)",
            )
        times = np.arange(observed.size, dtype=float) * width
        fitted = _fit_deadtime_tau(
            times,
            observed,
            np.sqrt(np.maximum(observed, 1.0)),
            frames * width,
            cancel_callback=cancel_callback,
        )
        if fitted is None:
            return DeadtimeCalibrationFailure(
                i, "the optimiser did not return a valid coefficient and uncertainty"
            )
        coefficient, error = fitted
        coefficients.append(coefficient)
        errors.append(error)
    if method == "estimate":
        mean = float(np.mean(coefficients))
        error = float(np.sqrt(np.sum(np.square(errors))) / len(errors))
        coefficients = [mean] * len(coefficients)
        errors = [error] * len(errors)
    return DeadtimeCalibration(tuple(coefficients), tuple(errors), method, source_run)


def _fit_deadtime_tau(times_us, observed, sigma, frame_scale, *, cancel_callback=None):
    """Fit the rational mean without a sign bound; invalid trial means cost infinity."""
    from iminuit import Minuit

    decay = np.exp(-times_us / MUON_LIFETIME_US)
    slope, amplitude = np.polyfit(observed, observed / decay, 1)
    coefficient = -slope * frame_scale / amplitude if amplitude > 0 else 0.0
    amplitude = amplitude if amplitude > 0 else float(np.max(observed))

    def objective(amplitude, tau_us):
        if cancel_callback is not None and cancel_callback():
            raise CancelledError
        true = amplitude * decay
        denominator = 1 + true * tau_us / frame_scale
        if np.any(denominator <= 0) or not np.all(np.isfinite(denominator)):
            return np.inf
        return float(np.sum(((observed - true / denominator) / sigma) ** 2))

    fit = Minuit(objective, amplitude=amplitude, tau_us=coefficient)
    fit.errordef = Minuit.LEAST_SQUARES
    fit.limits["amplitude"] = (0, None)
    fit.tol = 1e-8
    fit.migrad()
    fit.hesse()
    if not fit.valid:
        return None
    coefficient, error = float(fit.values["tau_us"]), float(fit.errors["tau_us"])
    if not np.isfinite([coefficient, error]).all() or error < 0:
        return None
    return coefficient, error


def parse_deadtime_calibration_text(text: str, *, n_histograms: int | None = None) -> list[float]:
    """Parse a WiMDA-style deadtime calibration text file.

    The accepted format is the simple line-oriented form written by WiMDA:

    - optional first line with the histogram count
    - subsequent lines of ``<index> <tau_us>`` (1-based detector index, value in μs)
    - optional trailing metadata lines such as ``Run 1234``

    Parameters
    ----------
    text : str
        Raw file text to parse.
    n_histograms : int or None, optional
        If provided, require the parsed table to match this detector count.

    Returns
    -------
    list of float
        Per-detector deadtime coefficients in μs (0-based detector order).
    """
    lines = [
        line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")
    ]
    if not lines:
        raise ValueError("Deadtime calibration file is empty.")

    expected_count = None
    start_index = 0
    first_tokens = lines[0].split()
    if len(first_tokens) == 1:
        try:
            expected_count = int(first_tokens[0])
            if expected_count > 0:
                start_index = 1
            else:
                expected_count = None
        except ValueError:
            expected_count = None

    indexed_values: dict[int, float] = {}
    sequential_values: list[float] = []
    for line in lines[start_index:]:
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0].lower() == "run":
            break
        if len(tokens) >= 2:
            try:
                detector_index = int(tokens[0])
            except ValueError:
                continue
            tau_us = _deadtime_number(
                tokens[1], "deadtime coefficient (µs)", detector=detector_index - 1
            )
            indexed_values[detector_index] = tau_us
            continue
        try:
            sequential_values.append(float(tokens[0]))
        except ValueError:
            continue

    if indexed_values:
        count = expected_count or max(indexed_values)
        values = [0.0] * count
        for detector_index, tau_us in indexed_values.items():
            if detector_index <= 0:
                continue
            if detector_index > len(values):
                values.extend([0.0] * (detector_index - len(values)))
            values[detector_index - 1] = tau_us
    else:
        values = sequential_values

    if expected_count is not None and len(values) != expected_count:
        raise ValueError(
            f"Deadtime calibration expected {expected_count} values but parsed {len(values)}."
        )
    if n_histograms is not None and len(values) != int(n_histograms):
        raise ValueError(
            f"Deadtime calibration provides {len(values)} values but the run has {int(n_histograms)} histograms."
        )
    return [
        _deadtime_number(value, "deadtime coefficient (µs)", detector=i)
        for i, value in enumerate(values)
    ]


def promote_deadtime_to_grouping(grouping: dict, calibration: DeadtimeCalibration) -> dict:
    """Write one validated total table atomically, enabling its manual correction."""
    grouping.setdefault("deadtime_file_us", list(file_deadtime_table(grouping)))
    old = grouping.get("dead_time_us", [])
    before = {i: old[i] if i < len(old) else 0.0 for i in range(len(calibration.tau_us))}
    grouping.update(
        {
            "dead_time_us": list(calibration.tau_us),
            "deadtime_correction": True,
            "deadtime_mode": "manual",
            "deadtime_method": calibration.method,
            "deadtime_errors_us": list(calibration.errors_us),
            "deadtime_reference_run": calibration.source_run,
        }
    )
    return {"before": before, "after": dict(enumerate(calibration.tau_us))}


def normalise_deadtime_mode(value: str) -> str:
    """Name each accepted request consistently while retaining unknown input for errors."""
    mode = str(value).strip().lower()
    if mode == "file":
        return "from_file"
    if mode not in {"from_file", "manual", "estimate", "off"}:
        raise ValueError(
            f"unknown deadtime correction mode {value!r}; use off, from_file, manual or estimate"
        )
    return mode


def deadtime_request_mode(grouping: dict, *, default: str = "from_file") -> str:
    """Parse current authored requests without using coefficient origin as a mode."""
    if "deadtime_loaded_us" in grouping:
        raise ValueError("Use dead_time_us for an authored deadtime table")
    origin = str(grouping.get("deadtime_method") or "file").strip().lower()
    if "deadtime_mode" not in grouping and origin not in {"file", "from_file"}:
        raise ValueError(
            "Set deadtime_mode explicitly; deadtime_method records coefficient provenance"
        )
    return normalise_deadtime_mode(grouping.get("deadtime_mode", default))


def file_deadtime_table(grouping: dict):
    """Read acquisition coefficients without borrowing an authored calibration."""
    if "deadtime_file_us" in grouping:
        return grouping["deadtime_file_us"]
    mode = normalise_deadtime_mode(grouping.get("deadtime_mode", "from_file"))
    origin = str(grouping.get("deadtime_method") or "file").strip().lower()
    return (
        grouping.get("dead_time_us", [])
        if mode in {"from_file", "off"} and origin in {"file", "from_file"}
        else []
    )


def resolve_deadtime(
    grouping: dict,
    n_histograms: int,
    use: bool,
    mode: str | None = None,
    *,
    domain: DeadtimeDomain | None = None,
) -> CorrectionOutcome:
    """Resolve one request without mutating its table or coefficient provenance."""
    if not use:
        return CorrectionOutcome("deadtime", "off", CorrectionStatus.OFF)
    raw_mode = mode if mode is not None else grouping.get("deadtime_mode", "from_file")
    requested = normalise_deadtime_mode(raw_mode)
    if requested not in {"off", "from_file", "manual", "estimate"}:
        raise ValueError(f"unknown deadtime correction mode {raw_mode!r}")
    if requested == "off":
        return CorrectionOutcome("deadtime", "off", CorrectionStatus.OFF)
    table = grouping.get("dead_time_us")
    if requested == "from_file":
        table = file_deadtime_table(grouping)
    required = tuple(range(n_histograms)) if domain is None else domain.detector_indices
    # Authored Manual settings remain a whole-table input contract. Optional
    # acquisition entries are needed only at the original requested ordinals.
    checked = required if requested == "from_file" else tuple(range(n_histograms))
    if (
        not isinstance(table, (list, tuple))
        or any(i >= len(table) for i in checked)
        or (
            requested == "from_file"
            and any(not isinstance(table[i], Real) or not np.isfinite(table[i]) for i in checked)
        )
    ):
        return CorrectionOutcome(
            "deadtime",
            requested,
            CorrectionStatus.SKIPPED if requested == "from_file" else CorrectionStatus.UNAVAILABLE,
            "a complete per-detector deadtime table is unavailable.",
        )
    if requested != "from_file":
        table = tuple(
            _deadtime_number(table[i], "deadtime coefficient (µs)", detector=i) for i in checked
        )
    else:
        for i in required:
            _deadtime_number(table[i], "deadtime coefficient (µs)", detector=i)
    coefficients = tuple(
        table[i]
        if i < len(table) and isinstance(table[i], Real) and np.isfinite(table[i])
        else None
        for i in range(n_histograms)
    )
    nonzero = any(coefficients[i] != 0 for i in required)
    frames = grouping.get("good_frames")
    if nonzero and frames is None:
        return CorrectionOutcome(
            "deadtime",
            requested,
            CorrectionStatus.UNAVAILABLE,
            "good frames must be finite and > 0; acquisition normalisation is unavailable",
        )
    if nonzero:
        frames = _deadtime_number(frames, "good frames", positive=True)

    return CorrectionOutcome(
        "deadtime",
        requested,
        CorrectionStatus.APPLIED,
        effective={
            "tau_us": coefficients,
            "good_frames": frames if nonzero else None,
            **({"scope": domain.to_dict()} if domain is not None else {}),
            "source": "file"
            if requested == "from_file"
            else str(grouping.get("deadtime_method") or requested).strip().lower(),
        },
        uncertainty="measured-count variance retained; coefficient and exposure uncertainty excluded",
    )


def deadtime_operation_inputs(
    inputs: list[tuple[list[Histogram], dict]],
    use: bool,
    mode: str | None = None,
    *,
    domains: list[DeadtimeDomain] | None = None,
) -> list[tuple[list[Histogram], dict]]:
    """Withhold File correction from every participant if any lacks coefficients.

    Only computation copies change; acquisition tables and authored settings
    remain intact. Fatal resolution outcomes keep their existing error paths.
    """
    outcomes = [
        resolve_deadtime(
            grouping,
            len(histograms),
            use,
            mode,
            domain=None if domains is None else domains[index],
        )
        for index, (histograms, grouping) in enumerate(inputs)
    ]
    if any(item.status == CorrectionStatus.SKIPPED for item in outcomes) and all(
        item.usable for item in outcomes
    ):
        return [
            (histograms, dict(grouping, deadtime_file_us=[])) for histograms, grouping in inputs
        ]
    return inputs


def prepare_histograms_with_deadtime(
    histograms: list[Histogram],
    grouping: dict,
    use_deadtime: bool,
    *,
    mode: str | None = None,
    allow_incomplete: bool = False,
) -> tuple[list[Histogram], CorrectionOutcome]:
    """Return prepared histograms and the exact requested/effective correction.

    Parameters
    ----------
    histograms : list of Histogram
        Raw per-detector histograms (counts per bin).
    grouping : dict of str to Any
        Grouping dictionary carrying ``dead_time_us`` (μs), ``good_frames``,
        and deadtime mode settings.
    use_deadtime : bool
        Whether deadtime correction is enabled.
    mode : str or None, optional
        Optional deadtime mode override (``"off"``, ``"from_file"``,
        ``"manual"``, ``"estimate"``).
    allow_incomplete : bool, optional
        When ``False`` (default), raise if a requested correction cannot be
        completed.

    Returns
    -------
    histograms_out : list of Histogram
        Deadtime-corrected histograms (retaining raw-count Poisson variance).
    outcome : CorrectionOutcome
        Provenance record of the requested and effective deadtime correction.
    """
    with perf_timer(
        "core.deadtime.prepare", n_detectors=len(histograms), use_deadtime=use_deadtime
    ) as perf:
        outcome = resolve_deadtime(grouping, len(histograms), use_deadtime, mode)
        if outcome.warning is not None:
            warnings.warn(outcome.warning, UserWarning, stacklevel=2)
        if not allow_incomplete:
            CorrectionOutcomes(deadtime=outcome).require_complete()
        perf.detail(applied=outcome.status == CorrectionStatus.APPLIED)
        if outcome.status != CorrectionStatus.APPLIED or not any(outcome.effective["tau_us"]):
            return list(histograms), outcome
        corrected = [
            replace(
                hist,
                counts=apply_deadtime_correction(
                    hist.counts,
                    tau_us,
                    hist.bin_width,
                    num_good_frames=outcome.effective["good_frames"],
                    detector=i,
                ),
                count_variance=hist.counts if hist.count_variance is None else hist.count_variance,
            )
            for i, (hist, tau_us) in enumerate(
                zip(histograms, outcome.effective["tau_us"], strict=True)
            )
        ]
        return corrected, outcome
