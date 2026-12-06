"""Background subtraction for grouped raw histograms.

Four modes are supported, selected by the ``background_mode`` grouping key
(with back-compatible derivation from the older keys when absent):

- ``"fixed"`` — subtract user-supplied per-group constants.
- ``"range"`` — the mean over an explicit observed interval, or an
  automatic pre-t0 default when that support exists.
- ``"tail_fit"`` — a pulsed-source background mode:
  a bin-integrated muon exponential plus a flat rate fitted to the late-time
  spectrum; the flat rate is subtracted. Asymmetry fits by Poisson maximum
  likelihood on native bins and reports the rate with an uncertainty.
- ``"reference_run"`` — WiMDA's File BG: subtract a designated reference
  run's grouped counts scaled by the good-frame ratio (sample holder /
  silver / laser-off references), with propagated sample and reference count
  uncertainties.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from asymmetry.core.instruments.source import beam_period_us
from asymmetry.core.instruments.source import resolve_facility as resolve_facility
from asymmetry.core.transform.corrections import CorrectionOutcome, CorrectionStatus
from asymmetry.core.transform.counting_noise import combine_noise
from asymmetry.core.transform.fb_counts import (
    BinWindow,
    GroupCounts,
    SharedComponent,
    validated_count_arrays,
)
from asymmetry.core.utils.constants import MUON_LIFETIME_US

BACKGROUND_MODES = ("none", "fixed", "range", "tail_fit", "reference_run")


@dataclass(frozen=True)
class BackgroundCorrectionResult:
    """Result of grouped background subtraction.

    Parameters
    ----------
    forward, backward : GroupCounts
        Background-subtracted forward and backward grouped counts (counts per
        bin, 1D arrays of shape ``(N,)``) carrying propagated variance.
    outcome : CorrectionOutcome
        Provenance record describing the requested and applied background step.
    """

    forward: GroupCounts
    backward: GroupCounts
    outcome: CorrectionOutcome


@dataclass(frozen=True)
class TailFitResult:
    """Late-time exponential + flat fit to one grouped count spectrum.

    Parameters
    ----------
    rate_per_us : float
        Fitted flat background rate in counts/μs (multiply by ``bin_width_us``
        for counts/bin).
    rate_error_per_us : float or None
        1σ uncertainty on ``rate_per_us`` in counts/μs, or ``None`` on failure.
    amplitude_per_us : float
        Muon-decay rate extrapolated to ``t0`` in counts/μs.
    window : tuple of (int, int)
        Inclusive 0-based ``(start_bin, end_bin)`` fitted window.
    n_bins : int
        Number of bins in ``window``.
    ok : bool
        Whether the Poisson maximum-likelihood fit converged with positive
        Fisher information.
    consistent_with_zero : bool
        ``True`` when the fitted rate is below two standard errors.
    message : str
        Failure reason when ``ok`` is ``False``.
    count_covariance : numpy.ndarray or None
        1D float64 array of shape ``(n_bins,)`` giving ``cov(raw count, fitted rate)``
        in counts²/μs on ``window``.
    expected_counts : numpy.ndarray or None
        1D float64 array of shape ``(n_bins,)`` giving fitted expected counts/bin.
    invalid_input : bool
        ``True`` when the failure was due to invalid inputs rather than
        insufficient tail statistics.
    """

    rate_per_us: float
    rate_error_per_us: float | None
    amplitude_per_us: float
    window: tuple[int, int]
    n_bins: int
    ok: bool
    consistent_with_zero: bool
    message: str = ""

    count_covariance: NDArray[np.float64] | None = None
    expected_counts: NDArray[np.float64] | None = None
    invalid_input: bool = False

    def __post_init__(self) -> None:
        if not self.ok:
            return
        if (
            self.rate_error_per_us is None
            or self.count_covariance is None
            or self.expected_counts is None
        ):
            raise ValueError(
                "a converged tail fit requires its Poisson information and influence row."
            )
        covariance, expected = validated_count_arrays(self.count_covariance, self.expected_counts)
        if (
            covariance.size != self.n_bins
            or np.any(expected <= 0)
            or not np.isfinite(self.rate_error_per_us)
            or self.rate_error_per_us <= 0
        ):
            raise ValueError("tail-fit uncertainty requires finite positive Poisson information.")
        for name, array in (("count_covariance", covariance), ("expected_counts", expected)):
            owned = np.array(array, copy=True)
            owned.setflags(write=False)
            object.__setattr__(self, name, owned)


def supports_background_correction(
    *,
    metadata: dict[str, Any] | None = None,
    source_file: str = "",
) -> bool:
    """Range estimation is available when an observed interval is supplied.

    Identity and filenames guide automatic defaults, not method access.
    Observation support is checked by :func:`grouped_background_ranges`.
    """
    return True


def available_background_modes(
    *,
    metadata: dict[str, Any] | None = None,
    source_file: str = "",
) -> tuple[str, ...]:
    """Methods offered independently of facility or filename conventions."""
    return ("range", "fixed", "tail_fit", "reference_run")


def resolve_background_mode(grouping: dict[str, Any] | None) -> str:
    """Resolve the active background mode from a grouping payload.

    An explicit ``background_mode`` wins; otherwise the pre-existing keys
    decide (fixed values → ``fixed``; anything else → ``range``, which is
    the historical behaviour of the single enable flag).
    """
    grouping = grouping if isinstance(grouping, dict) else {}
    explicit = str(grouping.get("background_mode", "")).strip().lower()
    if explicit in BACKGROUND_MODES:
        return explicit
    if fixed_background_values(grouping) is not None:
        return "fixed"
    return "range"


def fit_tail_background(
    counts: NDArray[np.float64] | GroupCounts,
    *,
    bin_width_us: float,
    t0_bin: int,
    first_good_bin: int | None = None,
    last_good_bin: int | None = None,
    fit_start_bin: int | None = None,
) -> TailFitResult:
    r"""Fit exponential + flat background to the late-time spectrum.

    The model is the muon exponential averaged across each bin plus a flat rate:

    .. math::

       \mu_i = \left[p_1 \, e^{-t_i/\tau_\mu} \frac{\sinh(w/2\tau_\mu)}{w/2\tau_\mu} + p_2\right] w

    with w the bin width and t_i the bin centre relative to t0. Estimation is
    by nonnegative Poisson maximum likelihood, profiling the total expected
    count and solving the remaining monotone mixture score on [0, 1].
    The rate uncertainty comes from the expected information for raw counts.
    With GroupCounts, propagate supplied variance through the estimator's
    linearised influence, including its covariance with the input bins.

    The default window is the late half of inclusive selected good support,
    on native bins. An omitted first good defaults to t0, clipped to observed
    support; an explicit fit start overrides the midpoint.

    Parameters
    ----------
    counts : numpy.ndarray or GroupCounts
        1D array of shape ``(N,)`` (or ``GroupCounts``) containing
        grouped positron counts per bin.
    bin_width_us : float
        Native bin width ``w`` in μs (must be ``> 0``).
    t0_bin : int
        0-based time-zero bin index.
    first_good_bin, last_good_bin : int or None, optional
        Inclusive 0-based good-bin bounds defining the late-half default window.
    fit_start_bin : int or None, optional
        Optional 0-based start bin overriding the late-half midpoint.

    Returns
    -------
    TailFitResult
        Fitted background rate (counts/μs), uncertainty, window, and
        count-estimator covariance.
    """
    from scipy.optimize import brentq

    source = GroupCounts.from_value(counts)
    n, supplied_variance = source.counts, source.variance
    width = float(bin_width_us)
    start, end = tail_background_window(
        n.size, t0_bin, last_good_bin, first_good_bin=first_good_bin, fit_start_bin=fit_start_bin
    )

    def _failure(message: str, *, invalid_input: bool = False) -> TailFitResult:
        return TailFitResult(
            rate_per_us=0.0,
            rate_error_per_us=None,
            amplitude_per_us=0.0,
            window=(start, end),
            n_bins=max(0, end - start + 1),
            ok=False,
            consistent_with_zero=True,
            message=message,
            invalid_input=invalid_input,
        )

    if not np.isfinite(width) or width <= 0.0:
        return _failure("Bin width must be finite and positive", invalid_input=True)
    if end - start + 1 < 5:
        return _failure("Tail-fit window has fewer than 5 bins")
    window = n[start : end + 1]
    if np.any(window < 0):
        return _failure(
            "Tail-fit window contains negative observations; Poisson estimation is unusable"
        )
    if float(np.sum(window)) <= 0.0:
        return _failure("Tail-fit window contains no counts")

    # Normalised component shapes remove the origin/amplitude scale. For
    # mu_i = T p_i(f), sum(p)=1 implies T_hat=sum(n); the mixture log
    # likelihood is concave, so its score root or an endpoint is the optimum.
    x = width / MUON_LIFETIME_US
    shape = np.exp(-np.arange(window.size, dtype=np.float64) * x)
    decay = shape / np.sum(shape)
    flat = np.full(window.size, 1.0 / window.size)
    delta = decay - flat
    total = float(np.sum(window))
    positive = window > 0

    def mixture_score(fraction: float) -> float:
        probability = (1.0 - fraction) * flat[positive] + fraction * decay[positive]
        return float(np.sum((window[positive] / total) * delta[positive] / probability))

    if mixture_score(0.0) <= 0.0:
        fraction = 0.0
    elif mixture_score(1.0) >= 0.0:
        fraction = 1.0
    else:
        fraction = brentq(mixture_score, 0.0, 1.0, xtol=1e-15)
    mu = total * ((1.0 - fraction) * flat + fraction * decay)
    if not np.all(np.isfinite(mu)) or np.any(mu <= 0.0):
        return _failure("Tail-fit expected counts must be finite and positive")
    p2 = total * (1.0 - fraction) / window.size / width
    # Restore the exponential rate at t0, including the bin-average factor.
    log_bin_factor = x / 2.0 + np.log(-np.expm1(-x) / x)
    p1 = 0.0
    if fraction > 0.0:
        log_amplitude = (
            np.log(total * fraction / np.sum(shape) / width)
            + (start - float(t0_bin)) * x
            - log_bin_factor
        )
        limits = np.finfo(float)
        if not np.log(limits.smallest_subnormal) <= log_amplitude <= np.log(limits.max):
            return _failure("Tail-fit amplitude at time zero is not representable")
        p1 = float(np.exp(log_amplitude))

    # Information in anchored counts/bin coordinates avoids origin and width
    # scaling in the rank check; convert the flat-count influence to counts/us.
    j1 = shape
    j2 = np.ones_like(mu)
    info = np.array(
        [
            [float(np.sum(j1 * j1 / mu)), float(np.sum(j1 * j2 / mu))],
            [float(np.sum(j1 * j2 / mu)), float(np.sum(j2 * j2 / mu))],
        ]
    )
    if np.linalg.matrix_rank(info) < 2:
        return _failure("Tail-fit information matrix is singular")
    try:
        covariance = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        return _failure("Tail-fit information matrix is singular")
    if not np.all(np.isfinite(covariance)) or covariance[1, 1] <= 0:
        return _failure("Tail-fit information matrix is not positive definite")
    rate_error = float(np.sqrt(covariance[1, 1])) / width
    count_covariance = (j1 * covariance[0, 1] + j2 * covariance[1, 1]) / width
    if supplied_variance is not None:
        influence = count_covariance / mu
        source_variance = supplied_variance[start : end + 1]
        count_covariance = source_variance * influence
        rate_error = float(np.sqrt(np.sum(source_variance * influence**2)))
        if not np.isfinite(rate_error) or rate_error <= 0:
            return _failure("Tail-fit propagated variance must be finite and positive")
    consistent = p2 < 2.0 * rate_error
    return TailFitResult(
        rate_per_us=p2,
        rate_error_per_us=rate_error,
        amplitude_per_us=p1,
        window=(start, end),
        n_bins=end - start + 1,
        ok=True,
        consistent_with_zero=consistent,
        count_covariance=count_covariance,
        expected_counts=mu,
    )


def subtract_scaled_counts(
    counts: NDArray[np.float64] | GroupCounts,
    reference_counts: NDArray[np.float64] | GroupCounts,
    scale: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Subtract a scaled reference spectrum with error propagation.

    Returns ``counts − scale·reference`` with variance ``v + scale²·v_ref``.
    Array inputs use the Poisson approximation; ``GroupCounts`` retain
    supplied independent variance.

    Parameters
    ----------
    counts : numpy.ndarray or GroupCounts
        1D sample grouped counts of shape ``(N,)`` (counts/bin).
    reference_counts : numpy.ndarray or GroupCounts
        1D reference-run grouped counts of shape ``(N,)`` (counts/bin).
    scale : float
        Dimensionless exposure scale factor (for example sample/reference
        good-frame ratio).

    Returns
    -------
    corrected : numpy.ndarray
        1D float64 array of shape ``(N,)`` giving background-subtracted
        counts/bin.
    variance : numpy.ndarray
        1D float64 array of shape ``(N,)`` giving propagated per-bin variance
        in counts²/bin².
    """
    sample, reference = (GroupCounts.from_value(value) for value in (counts, reference_counts))
    if sample.shared or reference.shared:
        raise ValueError("scaled count subtraction requires independent input counts")
    a, r = validated_count_arrays(sample.counts, reference.counts)
    s = float(scale)
    corrected = a - s * r
    variance = np.clip(sample.independent_variance, 0.0, None) + s * s * np.clip(
        reference.independent_variance, 0.0, None
    )
    return corrected, variance


def apply_grouped_background_correction(
    forward: NDArray[np.float64] | GroupCounts,
    backward: NDArray[np.float64] | GroupCounts,
    *,
    grouping: dict[str, Any] | None,
    t0_bin: int,
    acquisition_start_bin: int = 0,
    bin_width_us: float,
    facility: str | None = None,
    metadata: dict[str, Any] | None = None,
    first_good_bin: int | None = None,
    last_good_bin: int | None = None,
    reference_forward: NDArray[np.float64] | GroupCounts | None = None,
    reference_backward: NDArray[np.float64] | GroupCounts | None = None,
    reference_scale: float | None = None,
) -> BackgroundCorrectionResult:
    """Subtract background from grouped counts by the active mode.

    Parameters
    ----------
    forward, backward : numpy.ndarray or GroupCounts
        1D grouped forward and backward count arrays of shape ``(N,)`` in
        counts/bin, or ``GroupCounts`` carrying supplied independent
        variance. Background estimation requires independent inputs.
    grouping : dict of str to Any or None
        Grouping payload. ``background_mode`` selects the mode (see
        :func:`resolve_background_mode`); ``background_fixed_values`` supplies
        fixed counts/bin and ``background_ranges``/``background_range`` give
        inclusive 0-based bin ranges (matching musrfit).
    t0_bin : int
        0-based common time-zero bin index.
    acquisition_start_bin : int, optional
        0-based acquisition bin offset of index ``0`` in ``forward``/``backward``.
    bin_width_us : float
        Histogram bin width in μs.
    facility : str or None, optional
        Facility label. Automatic PSI/TRIUMF ``range`` defaults are shortened
        to an integer number of accelerator periods. ``None`` derives the label
        from ``metadata``/``grouping``; ``""`` opts out; any non-empty string
        overrides.
    metadata : dict of str to Any or None, optional
        Run metadata used to resolve ``facility`` when not provided.
    first_good_bin, last_good_bin : int or None, optional
        Inclusive 0-based good-bin bounds for the native ``tail_fit`` window.
    reference_forward, reference_backward : numpy.ndarray or GroupCounts or None, optional
        1D grouped reference-run counts of shape ``(N,)`` (counts/bin) for
        ``"reference_run"`` mode.
    reference_scale : float or None, optional
        Dimensionless good-frame ratio scaling the reference counts in
        ``"reference_run"`` mode.

    Returns
    -------
    BackgroundCorrectionResult
        Background-subtracted ``forward`` and ``backward`` ``GroupCounts``
        (counts/bin) together with the ``CorrectionOutcome`` provenance.
    """
    f_input, b_input = (GroupCounts.from_value(value) for value in (forward, backward))
    if f_input.shared or b_input.shared:
        raise ValueError("background estimation requires independent input counts")
    f, b = validated_count_arrays(f_input.counts, b_input.counts)
    vf, vb = f_input.independent_variance, b_input.independent_variance
    grouping = grouping if isinstance(grouping, dict) else {}
    if facility is None:
        facility = resolve_facility(metadata=metadata, grouping=grouping)
    mode = resolve_background_mode(grouping)

    if mode == "none":
        return _background_result(f_input, b_input, mode, status=CorrectionStatus.OFF)

    if mode == "tail_fit":
        forward_fit = fit_tail_background(
            f_input,
            bin_width_us=bin_width_us,
            t0_bin=t0_bin,
            first_good_bin=first_good_bin,
            last_good_bin=last_good_bin,
        )
        backward_fit = fit_tail_background(
            b_input,
            bin_width_us=bin_width_us,
            t0_bin=t0_bin,
            first_good_bin=first_good_bin,
            last_good_bin=last_good_bin,
        )
        if not forward_fit.ok or not backward_fit.ok:
            return _background_result(
                f_input,
                b_input,
                mode,
                status=(
                    CorrectionStatus.FAILED
                    if forward_fit.invalid_input or backward_fit.invalid_input
                    else CorrectionStatus.SKIPPED
                ),
                reason="; ".join(
                    f"{name}: {fit.message}"
                    for name, fit in (("forward", forward_fit), ("backward", backward_fit))
                    if not fit.ok
                ),
            )
        f_value = forward_fit.rate_per_us * bin_width_us
        b_value = backward_fit.rate_per_us * bin_width_us
        corrected = []
        for source, fitted, level in (
            (f_input, forward_fit, f_value),
            (b_input, backward_fit, b_value),
        ):
            raw = source.counts
            first, last = fitted.window
            independent_variance = source.independent_variance.copy()
            if source.variance is None:
                independent_variance[first : last + 1] = fitted.expected_counts
            covariance = np.zeros(raw.size)
            covariance[first : last + 1] = bin_width_us * fitted.count_covariance
            corrected.append(
                _estimated_background_group(
                    raw,
                    level,
                    (bin_width_us * fitted.rate_error_per_us) ** 2,
                    covariance,
                    independent_variance,
                    source.noise,
                )
            )
        return _background_result(
            forward=corrected[0],
            backward=corrected[1],
            mode=mode,
            values=(f_value, b_value),
            ranges=(forward_fit.window, backward_fit.window),
            details={
                "selection": "selected_good_tail",
                "acquisition_ranges": [
                    [bound + acquisition_start_bin for bound in fit.window]
                    for fit in (forward_fit, backward_fit)
                ],
                "forward_rate_per_us": forward_fit.rate_per_us,
                "forward_rate_error_per_us": forward_fit.rate_error_per_us,
                "backward_rate_per_us": backward_fit.rate_per_us,
                "backward_rate_error_per_us": backward_fit.rate_error_per_us,
                "forward_consistent_with_zero": forward_fit.consistent_with_zero,
                "backward_consistent_with_zero": backward_fit.consistent_with_zero,
            },
        )

    if mode == "reference_run":
        if reference_forward is None or reference_backward is None or reference_scale is None:
            return _background_result(
                f_input,
                b_input,
                mode,
                status=CorrectionStatus.UNAVAILABLE,
                reason="reference run is not loaded",
            )
        f_corr, f_var = subtract_scaled_counts(f_input, reference_forward, reference_scale)
        b_corr, b_var = subtract_scaled_counts(b_input, reference_backward, reference_scale)
        return _background_result(
            forward=GroupCounts(
                f_corr,
                f_var,
                noise=combine_noise(
                    f_input.noise, reference_forward.noise.scale(np.full(f.size, -reference_scale))
                )
                if f_input.noise is not None
                else None,
            ),
            backward=GroupCounts(
                b_corr,
                b_var,
                noise=combine_noise(
                    b_input.noise, reference_backward.noise.scale(np.full(b.size, -reference_scale))
                )
                if b_input.noise is not None
                else None,
            ),
            mode=mode,
            details={"scale": float(reference_scale)},
        )

    if mode == "fixed":
        fixed = fixed_background_values(grouping)
        if fixed is None:
            # An explicit fixed mode without usable values must not silently
            # degrade to a range estimate the user never asked for.
            return _background_result(
                f_input,
                b_input,
                mode,
                status=CorrectionStatus.UNAVAILABLE,
                reason="fixed background values are unavailable",
            )
        return _background_result(
            forward=GroupCounts(f - fixed[0], vf, noise=f_input.noise),
            backward=GroupCounts(b - fixed[1], vb, noise=b_input.noise),
            mode=mode,
            values=fixed,
            ranges=None,
        )

    f_range, b_range = grouped_background_ranges(
        grouping,
        t0_bin=t0_bin,
        acquisition_start_bin=acquisition_start_bin,
        length=f.size,
        bin_width_us=bin_width_us,
        facility=facility,
    )
    f_slice = f[f_range.slice]
    b_slice = b[b_range.slice]
    f_value = float(np.mean(f_slice))
    b_value = float(np.mean(b_slice))
    corrected = []
    for raw, variance, limits, level, source in (
        (f, vf, f_range, f_value, f_input),
        (b, vb, b_range, b_value, b_input),
    ):
        values = variance[limits.slice]
        covariance = np.zeros(raw.size)
        covariance[limits.slice] = values / values.size
        corrected.append(
            _estimated_background_group(
                raw,
                level,
                float(np.sum(values)) / values.size**2,
                covariance,
                variance,
                source.noise,
            )
        )
    return _background_result(
        forward=corrected[0],
        backward=corrected[1],
        mode=mode,
        values=(f_value, b_value),
        ranges=((f_range.first, f_range.last), (b_range.first, b_range.last)),
        details={
            "selection": "explicit" if background_range_is_explicit(grouping) else "automatic",
            "acquisition_ranges": [
                [window.first + acquisition_start_bin, window.last + acquisition_start_bin]
                for window in (f_range, b_range)
            ],
        },
    )


def tail_background_window(
    length: int,
    t0_bin: int,
    last_good_bin: int | None,
    *,
    first_good_bin: int | None = None,
    fit_start_bin: int | None = None,
) -> tuple[int, int]:
    """Inclusive late half of selected support; absent first good defaults to t0.

    An odd window retains its middle bin. Explicit fit starts override the half.
    """
    end = min(length - 1, int(last_good_bin) if last_good_bin is not None else length - 1)
    first = max(0, int(t0_bin) if first_good_bin is None else int(first_good_bin))
    start = int(fit_start_bin) if fit_start_bin is not None else first + (end - first + 1) // 2
    return max(start, 0), end


def grouped_background_ranges(
    grouping: dict,
    *,
    t0_bin: int,
    acquisition_start_bin: int,
    length: int,
    bin_width_us: float,
    facility: str,
) -> tuple[BinWindow, BinWindow]:
    """Map authored acquisition bounds exactly; adjust only automatic defaults."""
    ranges = resolve_background_ranges(grouping, int(t0_bin) + acquisition_start_bin)
    if not background_range_is_explicit(grouping) and any(
        value.first < acquisition_start_bin or value.last >= acquisition_start_bin + length
        for value in ranges
    ):
        raise ValueError(
            "Select an explicit background interval; the pre-t0 default is outside observed support."
        )
    local = tuple(
        BinWindow(
            value.first - acquisition_start_bin,
            value.last - acquisition_start_bin,
            label="background range",
        )
        for value in ranges
    )
    for window in local:
        window.validate_length(length, label="background range")
    if background_range_is_explicit(grouping):
        return local
    return tuple(
        _adjust_range_for_beam_period(window, bin_width_us=bin_width_us, facility=facility)
        for window in local
    )


def _background_result(
    forward,
    backward,
    mode,
    *,
    status=CorrectionStatus.APPLIED,
    reason=None,
    values=None,
    ranges=None,
    details=None,
):
    """Record the estimation inputs and uncertainty carried by the corrected counts."""
    effective = None
    uncertainty = None
    if status == CorrectionStatus.APPLIED:
        effective = {"method": "estimated" if mode == "range" else mode}
        if values is not None:
            effective["values"] = values
            effective["value_errors"] = [
                float(
                    np.sqrt(
                        sum(
                            component.variance
                            for component in group.shared
                            if component.name == "background"
                        )
                    )
                )
                for group in (forward, backward)
            ]
        if ranges is not None:
            effective["ranges"] = ranges
        if details is not None:
            effective["details"] = details
        uncertainty = {
            "fixed": "fixed background values treated as exact",
            "reference_run": "independent supplied sample and reference count variances",
            "range": "shared estimated levels with count-estimator covariance",
            "tail_fit": "shared fitted levels with count-estimator influence covariance",
        }[mode]
    return BackgroundCorrectionResult(
        forward,
        backward,
        CorrectionOutcome(
            "background",
            mode,
            status,
            reason,
            effective,
            uncertainty,
        ),
    )


def _estimated_background_group(
    raw: NDArray[np.float64],
    level: float,
    level_variance: float,
    count_covariance: NDArray[np.float64],
    independent_variance: NDArray[np.float64],
    noise=None,
) -> GroupCounts:
    """Keep independent Poisson noise separate from one shared subtracted level."""
    return GroupCounts(
        raw - level,
        independent_variance,
        noise=noise.subtract_estimate(
            np.divide(
                count_covariance,
                independent_variance,
                out=np.zeros(raw.size),
                where=independent_variance > 0,
            )
        )
        if noise is not None
        else None,
        shared=(
            SharedComponent(
                "background",
                level_variance,
                -np.ones(raw.size),
                count_covariance,
            ),
        ),
    )


def fixed_background_values(grouping: dict[str, Any]) -> tuple[float, float] | None:
    if {"background_fix", "bkg_fix"}.intersection(grouping):
        raise ValueError("Use background_fixed_values for authored fixed backgrounds")
    candidate = grouping.get("background_fixed_values")
    if candidate is None:
        return None
    if not isinstance(candidate, (list, tuple)) or len(candidate) != 2:
        raise ValueError("fixed background values must be two finite numbers")
    try:
        values = float(candidate[0]), float(candidate[1])
    except (TypeError, ValueError):
        raise ValueError("fixed background values must be two finite numbers") from None
    if not np.all(np.isfinite(values)):
        raise ValueError("fixed background values must be two finite numbers")
    return values


def background_window(value: object) -> BinWindow:
    """Validate two inclusive acquisition-bin endpoints at the input boundary."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("background range requires two integer bin indices.")
    return BinWindow(*value, label="background range")


def background_range_is_explicit(grouping: dict[str, Any]) -> bool:
    """Key presence preserves authorship, including values equal to defaults."""
    return any(
        key in grouping
        for key in (
            "background_ranges",
            "background_range",
            "background_forward_range",
            "background_backward_range",
        )
    )


def resolve_background_ranges(grouping: dict[str, Any], t0_bin: int) -> tuple[BinWindow, BinWindow]:
    """Resolve both inclusive background windows on the declared acquisition grid."""
    if "background_ranges" in grouping:
        value = grouping["background_ranges"]
        if isinstance(value, dict):
            return background_window(value.get("forward")), background_window(value.get("backward"))
        if isinstance(value, (list, tuple)) and len(value) == 2:
            if all(isinstance(item, (list, tuple)) for item in value):
                return background_window(value[0]), background_window(value[1])
        shared = background_window(value)
    elif "background_forward_range" in grouping or "background_backward_range" in grouping:
        return (
            background_window(grouping.get("background_forward_range")),
            background_window(grouping.get("background_backward_range")),
        )
    elif "background_range" in grouping:
        shared = background_window(grouping["background_range"])
    else:
        if t0_bin <= 0:
            raise ValueError(
                "Select an explicit background interval; no pre-t0 default is available."
            )
        shared = BinWindow(int(0.1 * t0_bin), int(0.6 * t0_bin))
    return shared, shared


def _adjust_range_for_beam_period(
    value: BinWindow, *, bin_width_us: float, facility: str
) -> BinWindow:
    period = beam_period_us(facility)
    if bin_width_us <= 0.0 or period <= 0.0:
        return value
    periods = int((value.last - value.first) * bin_width_us / period)
    bins = int(periods * period / bin_width_us)
    return value if bins == 0 else BinWindow(value.first, value.first + bins)
