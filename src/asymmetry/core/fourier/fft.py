"""FFT helpers for μSR asymmetry and grouped detector signals."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.data.time_window import time_window_mask
from asymmetry.core.fourier.apodisation import (
    ApodisationEarlySignalWarning,
    early_signal_apodisation_loss,
)
from asymmetry.core.fourier.sampling import _uniform_sample_interval
from asymmetry.core.fourier.window import apply_fft_filter, apply_window

_DISPLAY_ALIASES = {
    "(power)^1/2": "power_sqrt",
    "(power)1/2": "power_sqrt",
    "(power)½": "power_sqrt",
    "cos": "cos",
    "imaginary": "imaginary",
    "magnitude": "magnitude",
    "phase": "phase_corrected",
    "phase spectrum": "phase_spectrum",
    "phase_opt_real": "phase_opt_real",
    "phaseoptreal": "phase_opt_real",
    "power": "power",
    "real": "real",
    "real+imag": "real_imag",
    "real_imag": "real_imag",
    "resolution (burg)": "burg",
    "burg": "burg",
    "sin": "sin",
    "correlation": "correlation",
    "correlation (radical)": "correlation",
}
_DISPLAY_MODES = frozenset(_DISPLAY_ALIASES.values())


def canonical_fourier_display_mode(display: str) -> str:
    """Return the canonical Fourier display-mode key for *display*."""
    mode = _DISPLAY_ALIASES.get(str(display).strip().lower())
    if mode is None:
        raise ValueError(
            f"Unknown Fourier display mode {display!r}. Expected one of "
            "'(Power)^1/2', 'Phase Spectrum', 'Cos', 'Sin', 'Phase', 'phaseOptReal', "
            "or the legacy modes 'Real', 'Imaginary', 'Magnitude', 'Power'."
        )
    return mode


def fourier_mode_uses_phase_correction(display: str) -> bool:
    """Return whether *display* consumes the phase-corrected spectrum."""
    return canonical_fourier_display_mode(display) == "phase_corrected"


def fourier_mode_uses_phase_fit(display: str) -> bool:
    """Return whether *display* estimates the physical phase automatically."""
    return canonical_fourier_display_mode(display) == "phase_opt_real"


def _normalize_phase_degrees(value: float) -> float:
    """Wrap an angle into the half-open interval [-180, 180)."""
    wrapped = (float(value) + 180.0) % 360.0 - 180.0
    if np.isclose(wrapped, -180.0):
        return 180.0
    return wrapped


def finite_bin_mean_weights(
    signal: NDArray[np.float64],
    error: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Return normalised finite-bin weights (``1 / error`` where available).

    Parameters
    ----------
    signal : numpy.ndarray
        1D signal array of shape ``(N,)``.
    error : numpy.ndarray or None, optional
        Optional 1D 1σ uncertainty array of shape ``(N,)``.

    Returns
    -------
    numpy.ndarray
        1D float64 weights of shape ``(N,)`` summing to ``1.0`` (or zeros if
        no finite samples exist).
    """
    values = np.asarray(signal, dtype=np.float64)
    finite = np.isfinite(values)
    weights = np.zeros_like(values)
    if error is not None and error.shape == values.shape:
        valid = finite & np.isfinite(error) & (error > 0.0)
        weights[valid] = 1.0 / error[valid]
    if not np.any(weights):
        weights[finite] = 1.0
    total = float(np.sum(weights))
    return weights / total if total > 0.0 else weights


def _weighted_average_signal(
    signal: NDArray[np.float64],
    error: NDArray[np.float64] | None = None,
) -> float:
    """Return the finite-bin error-weighted mean, or NaN without finite bins."""
    values = np.asarray(signal, dtype=np.float64)
    weights = finite_bin_mean_weights(values, error)
    finite = np.isfinite(values)
    return float(np.sum(weights[finite] * values[finite])) if np.any(finite) else float("nan")


def _subtract_average_signal(
    signal: NDArray[np.float64],
    error: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Subtract the finite-bin error-weighted mean from ``signal``."""
    values = np.asarray(signal, dtype=np.float64).copy()
    finite_mask = np.isfinite(values)
    if not np.any(finite_mask):
        return values
    values[finite_mask] -= _weighted_average_signal(values, error)
    return values


# Cap polynomial detrending at cubic; higher orders absorb the oscillation itself.
_MAX_DETREND_ORDER = 3


def _detrend_baseline(
    time: NDArray[np.float64],
    signal: NDArray[np.float64],
    error: NDArray[np.float64] | None,
    detrend: int | Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    caller: str,
) -> NDArray[np.float64]:
    """Evaluate a polynomial (order ``0..3``, ``1/σ²`` weighted) or callable baseline."""
    times = np.asarray(time, dtype=np.float64)
    if callable(detrend):
        baseline = np.asarray(detrend(times), dtype=np.float64)
        if baseline.shape != signal.shape:
            raise ValueError(
                f"{caller}: the detrend callable returned shape {baseline.shape}, "
                f"but the cropped signal has shape {signal.shape}."
            )
        if not np.all(np.isfinite(baseline)):
            raise ValueError(
                f"{caller}: the detrend callable returned non-finite values (NaN or inf)."
            )
        return baseline

    if isinstance(detrend, bool) or not isinstance(detrend, (int, np.integer)):
        raise ValueError(
            f"{caller}: detrend must be None, an integer polynomial order, or a "
            f"callable f(time) -> baseline; got {detrend!r}."
        )
    order = int(detrend)
    if order < 0 or order > _MAX_DETREND_ORDER:
        raise ValueError(
            f"{caller}: detrend={order} is outside the supported polynomial "
            f"orders 0–{_MAX_DETREND_ORDER}. A higher-order polynomial fits the "
            "oscillation itself rather than the trend it rides on; crop the "
            "record or subtract a fitted model through the callable form instead."
        )

    usable = np.isfinite(times) & np.isfinite(signal)
    weights: NDArray[np.float64] | None = None
    if error is not None and error.shape == signal.shape:
        weighted = usable & np.isfinite(error) & (error > 0.0)
        if int(np.count_nonzero(weighted)) > order:
            usable = weighted
            weights = 1.0 / error[usable]
    if int(np.count_nonzero(usable)) <= order:
        raise ValueError(
            f"{caller}: detrend={order} needs more than {order} usable point(s); "
            f"the cropped signal has {int(np.count_nonzero(usable))}."
        )
    fitted = np.polynomial.Polynomial.fit(times[usable], signal[usable], deg=order, w=weights)
    return np.asarray(fitted(times), dtype=np.float64)


def _resolve_baseline_removal(
    subtract_average_signal: bool | None,
    detrend: int | Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
    *,
    caller: str,
) -> bool:
    """Resolve whether average subtraction runs; reject ``detrend`` + ``subtract_average_signal=True``."""
    if detrend is None:
        return True if subtract_average_signal is None else bool(subtract_average_signal)
    if subtract_average_signal:
        raise ValueError(
            f"{caller}: detrend= and subtract_average_signal=True are alternatives, "
            "not a sequence — a fitted baseline already removes the mean, and a "
            "callable baseline need not be mean-free. Pass detrend= alone (leave "
            "subtract_average_signal unset) or pass subtract_average_signal=False "
            "explicitly."
        )
    return False


@dataclass
class PreparedFFTSignal:
    """One prepared input and the exact linear window/mean/noise operators."""

    unwindowed_signal: NDArray[np.float64]
    window_weights: NDArray[np.float64]
    sample_errors: NDArray[np.float64] | None
    mean_weights: NDArray[np.float64] | None
    time_start_us: float
    dt: float
    fractional_baseline: float | None = None
    fractional_applied: bool = False

    @property
    def signal(self) -> NDArray[np.float64]:
        """Return the measured signal with its actual window applied."""
        return self.unwindowed_signal * self.window_weights

    @property
    def window_sum(self) -> float:
        """Return the unpadded coherent gain used for percent calibration."""
        return float(np.sum(self.window_weights, dtype=np.float64))

    @property
    def percent_scale(self) -> float:
        """Return ``100·2/Σw``, targeting an isolated fractional cosine line in percent."""
        return 100.0 * 2.0 / self.window_sum


def _validated_fft_arrays(
    time: NDArray[np.float64] | Sequence[float],
    asymmetry: NDArray[np.float64] | Sequence[float],
    error: NDArray[np.float64] | Sequence[float] | None,
    *,
    caller: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
    """Coerce ``(time, asymmetry, error)`` to finite 1D float64 arrays of equal length."""
    coerced: dict[str, NDArray[np.float64]] = {}
    named: list[tuple[str, object]] = [("time", time), ("asymmetry", asymmetry)]
    if error is not None:
        named.append(("error", error))
    for name, values in named:
        arr = np.asarray(values, dtype=np.float64)
        if name != "time" and arr.ndim != 1:
            raise ValueError(
                f"{caller}: {name} must be a one-dimensional array, got shape {arr.shape}."
            )
        coerced[name] = arr

    n_time = coerced["time"].size
    for name in ("asymmetry", "error"):
        arr = coerced.get(name)
        if arr is not None and arr.size != n_time:
            raise ValueError(
                f"{caller}: time, asymmetry and error must have the same length; "
                f"time has {n_time} point(s) but {name} has {arr.size}."
            )
    if n_time == 0:
        raise ValueError(f"{caller}: time and asymmetry are empty — nothing to transform.")

    for name, arr in coerced.items():
        n_bad = int(np.count_nonzero(~np.isfinite(arr)))
        if n_bad:
            raise ValueError(
                f"{caller}: {name} contains {n_bad} non-finite value(s) (NaN or inf). "
                "Drop or interpolate those points before transforming."
            )
    return coerced["time"], coerced["asymmetry"], coerced.get("error")


def _warn_on_early_signal_suppression(
    time: NDArray[np.float64],
    signal: NDArray[np.float64],
    weights: NDArray[np.float64],
    error: NDArray[np.float64] | None,
    *,
    window: str,
) -> None:
    """Emit :class:`ApodisationEarlySignalWarning` if a taper erases early signal."""
    loss = early_signal_apodisation_loss(time, signal, weights, error)
    if loss is None or not loss.triggered:
        return
    # ``triggered`` already implies the excess cleared the significance gate;
    # an unassessable record reports "insufficient_statistics" and stays quiet.
    measured = (
        "oscillatory (slow-baseline-removed)"
        if loss.measured_on == "oscillatory"
        else "error-weighted"
    )
    warnings.warn(
        f"Apodisation window {window!r} has deleted the early-time signal: "
        f"{loss.early_power_fraction:.1%} of this record's {measured} power above "
        f"the noise floor lies in its first {loss.early_window_fraction:.0%}, and "
        f"the window keeps only {loss.early_retained_fraction:.2%} of it. "
        "A symmetric taper is zero "
        "at t = 0, so a heavily damped oscillation can vanish entirely under it "
        "while being many-sigma without it. For early-time work use "
        'window="none" with a t_max crop, or the exponential filter '
        '(window="lorentzian", filter_time_constant_us ~ 1/lambda), which is '
        "weight-1 at the start and is the matched apodisation for a Lorentzian "
        "line.",
        ApodisationEarlySignalWarning,
        stacklevel=4,
    )


def _prepare_fft_core(
    time: NDArray[np.float64],
    asymmetry: NDArray[np.float64],
    error: NDArray[np.float64] | None,
    *,
    caller: str,
    t_min: float | None,
    t_max: float | None,
    window: str,
    subtract_average_signal: bool | None,
    filter_start_us: float,
    filter_time_constant_us: float,
    fractional: bool,
    detrend: int | Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
) -> PreparedFFTSignal:
    """Crop, validate sampling, and preprocess the shared FFT input."""
    times = np.asarray(time, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError(
            f"{caller}: time must be a one-dimensional array, got shape {times.shape}."
        )
    signal = np.asarray(asymmetry, dtype=np.float64)
    err = np.asarray(error, dtype=np.float64) if error is not None else None
    if t_min is not None or t_max is not None:
        mask = time_window_mask(times, t_min, t_max)
        times, signal = times[mask], signal[mask]
        err = None if err is None else err[mask]
    signal = signal.copy()
    dt = _uniform_sample_interval(times, caller=caller, t_min=t_min, t_max=t_max)
    subtract_average = _resolve_baseline_removal(subtract_average_signal, detrend, caller=caller)

    fractional_baseline: float | None = None
    fractional_applied = False
    if fractional:
        baseline = _weighted_average_signal(signal, err)
        if np.isfinite(baseline) and baseline > 0.0:
            signal = signal / baseline
            if err is not None:
                err = err / baseline
            fractional_baseline = float(baseline)
            fractional_applied = True
        # Degenerate baseline (empty/zero/negative mean): fall back to the raw
        # footing rather than dividing by ~0. The caller stamps a note.

    mean_weights = finite_bin_mean_weights(signal, err) if subtract_average else None
    if subtract_average:
        signal = _subtract_average_signal(signal, err)
    elif detrend is not None:
        signal = signal - _detrend_baseline(times, signal, err, detrend, caller=caller)

    window_key = str(window).strip().lower()
    if window_key in {"none", "gaussian", "lorentzian"}:
        weights = apply_fft_filter(
            np.ones_like(signal),
            times,
            mode=window_key,
            start_time_us=float(filter_start_us),
            time_constant_us=float(filter_time_constant_us),
        )
    else:
        weights = apply_window(np.ones_like(signal), window_key)
    _warn_on_early_signal_suppression(times, signal, weights, err, window=window_key)
    return PreparedFFTSignal(
        unwindowed_signal=signal,
        window_weights=weights,
        sample_errors=err,
        mean_weights=mean_weights,
        time_start_us=float(times[0]),
        dt=dt,
        fractional_baseline=fractional_baseline,
        fractional_applied=fractional_applied,
    )


def prepare_fft_time_signal(
    dataset: MuonDataset,
    *,
    window: str = "none",
    t_min: float | None = None,
    t_max: float | None = None,
    subtract_average_signal: bool | None = None,
    filter_start_us: float = 0.0,
    filter_time_constant_us: float = 1.5,
    fractional: bool = False,
    detrend: int | Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
) -> PreparedFFTSignal:
    """Return the preprocessed real time-domain signal and its calibration.

    Applies (in order) the time crop, optional fractional footing, the baseline
    removal (``subtract_average_signal`` or ``detrend``), and the apodisation
    filter/window — the exact preprocessing :func:`fft_complex_asymmetry` feeds
    to the FFT, so an all-poles (Burg) estimate can share the same input.

    ``window`` accepts the WiMDA *filters* (``"none"``, ``"gaussian"``,
    ``"lorentzian"`` — weight-1 at ``t = 0``) and the symmetric *tapers*
    (``"hann"``, ``"cosine"`` — zero at the record's ends). A taper deletes
    early-time signal and is for late-time / narrow-line work only; when it
    detects that a taper has erased a front-loaded signal this function raises
    :class:`~asymmetry.core.fourier.apodisation.ApodisationEarlySignalWarning`,
    which names the numbers and the two alternatives (no window with a crop, or
    the exponential filter at ``filter_time_constant_us ≈ 1/λ``). The warning is
    advisory: nothing about the returned value changes.

    To preprocess a bare ``(t, A, σ)`` triple with no dataset in hand, use
    :func:`prepare_fft_arrays`, which shares this function's entire implementation.

    With ``fractional``, signal and errors are divided by a finite-window
    1/σ-weighted level (an arithmetic mean without usable error weights).
    A finite positive level defines fractional footing; otherwise raw footing
    is retained. An oscillation's nonzero window mean can bias this estimate;
    neither lifetime correction nor this level calibrates absolute polarisation.

    Baseline removal
    ----------------
    ``subtract_average_signal`` removes a *constant* — WiMDA's error-weighted
    average. A signal that relaxes across the record does not ride on a
    constant, and the residual trend dumps power into the low-frequency bins,
    where it can swamp a genuine line. ``detrend`` removes a trend instead:

    * ``None`` (the default) — no detrend; ``subtract_average_signal`` behaves
      exactly as it always has.
    * an ``int`` ``n`` (``0 ≤ n ≤ 3``) — an **error-weighted least-squares
      polynomial** of order ``n`` is fitted to the cropped, post-fractional
      signal and subtracted. Keep the order low: a high-order polynomial fits
      the oscillation itself, so orders above 3 are rejected rather than
      silently deleting the line.
    * a **callable** ``f(time) -> baseline`` — subtracted as given, for
      removing a slow model fitted elsewhere. It receives the cropped time axis
      and must return an array of the same shape.

    ``detrend`` is applied **instead of** the average subtraction, not after it
    (a fitted polynomial already subsumes the mean). ``subtract_average_signal``
    therefore defaults to ``None``, meaning "the historical ``True``, unless
    ``detrend`` takes over"; passing ``detrend=`` together with an explicit
    ``subtract_average_signal=True`` raises :class:`ValueError` rather than
    guessing an order for the two.

    Raises
    ------
    ValueError
        If the cropped time grid has fewer than two samples, is not finite
        and increasing, or deviates from uniform sampling by more than 1e-6 intervals.
    """
    return _prepare_fft_core(
        dataset.time,
        dataset.asymmetry,
        dataset.error,
        caller="prepare_fft_time_signal",
        t_min=t_min,
        t_max=t_max,
        window=window,
        subtract_average_signal=subtract_average_signal,
        filter_start_us=filter_start_us,
        filter_time_constant_us=filter_time_constant_us,
        fractional=fractional,
        detrend=detrend,
    )


def prepare_fft_arrays(
    time: NDArray[np.float64] | Sequence[float],
    asymmetry: NDArray[np.float64] | Sequence[float],
    error: NDArray[np.float64] | Sequence[float] | None = None,
    *,
    window: str = "none",
    t_min: float | None = None,
    t_max: float | None = None,
    subtract_average_signal: bool | None = None,
    filter_start_us: float = 0.0,
    filter_time_constant_us: float = 1.5,
    fractional: bool = False,
    detrend: int | Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
) -> PreparedFFTSignal:
    """Preprocess a bare ``(t, A, σ)`` triple — no :class:`~asymmetry.core.data.dataset.MuonDataset` required.

    The array-taking front door onto the same preprocessing as
    :func:`prepare_fft_time_signal`: both crop through one seam and then run one
    shared internal core, so
    ``prepare_fft_arrays(ds.time, ds.asymmetry, ds.error, …)`` returns exactly
    what ``prepare_fft_time_signal(ds, …)`` returns.

    Parameters
    ----------
    time : array_like
        Time axis in microseconds, one dimension.
    asymmetry : array_like
        Signal values to transform. The FFT is scale-linear, so whatever scale
        goes in comes out: a percent-scale curve (the
        :class:`~asymmetry.core.data.dataset.MuonDataset` convention) yields a
        percent-scaled spectrum, a fraction-scale curve a fraction-scaled one.
        Nothing here rescales the input — see "Asymmetry units across the API".
    error : array_like, optional
        1σ uncertainty on ``asymmetry``, on the same scale. Used only for the
        error-weighted average subtraction and the fractional baseline; omit it
        (``None``) and those fall back to their unweighted forms.
    window, t_min, t_max, subtract_average_signal, filter_start_us, \
filter_time_constant_us, fractional, detrend
        Exactly as documented on :func:`prepare_fft_time_signal` (including its
        "Baseline removal" section for ``detrend``).
        ``t_min``/``t_max`` crop the arrays with the same inclusive bounds
        :meth:`~asymmetry.core.data.dataset.MuonDataset.time_range` applies.

    Raises
    ------
    ValueError
        When the arrays are not one-dimensional, have unequal lengths, are
        empty, or contain non-finite values. Both array and dataset entry points
        require at least two finite, increasing, uniformly sampled times after
        cropping, within 1e-6 sampling intervals of the uniform grid.
    """
    return _prepare_fft_arrays(
        time,
        asymmetry,
        error,
        caller="prepare_fft_arrays",
        window=window,
        t_min=t_min,
        t_max=t_max,
        subtract_average_signal=subtract_average_signal,
        filter_start_us=filter_start_us,
        filter_time_constant_us=filter_time_constant_us,
        fractional=fractional,
        detrend=detrend,
    )


def _prepare_fft_arrays(
    time: NDArray[np.float64] | Sequence[float],
    asymmetry: NDArray[np.float64] | Sequence[float],
    error: NDArray[np.float64] | Sequence[float] | None,
    *,
    caller: str,
    window: str,
    t_min: float | None,
    t_max: float | None,
    subtract_average_signal: bool | None,
    filter_start_us: float,
    filter_time_constant_us: float,
    fractional: bool,
    detrend: int | Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
) -> PreparedFFTSignal:
    """Validate, crop, and preprocess a bare triple under *caller*'s name."""
    time_arr, asym_arr, err_arr = _validated_fft_arrays(time, asymmetry, error, caller=caller)
    return _prepare_fft_core(
        time_arr,
        asym_arr,
        err_arr,
        caller=caller,
        t_min=t_min,
        t_max=t_max,
        window=window,
        subtract_average_signal=subtract_average_signal,
        filter_start_us=filter_start_us,
        filter_time_constant_us=filter_time_constant_us,
        fractional=fractional,
        detrend=detrend,
    )


def fft_complex_asymmetry(
    dataset: MuonDataset,
    window: str = "none",
    padding_factor: int = 1,
    t_min: float | None = None,
    t_max: float | None = None,
    phase_degrees: float = 0.0,
    t0_offset_us: float = 0.0,
    subtract_average_signal: bool | None = None,
    filter_start_us: float = 0.0,
    filter_time_constant_us: float = 1.5,
    fractional: bool = False,
    amplitude_calibration: bool = False,
    diagnostics: dict | None = None,
    detrend: int | Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Compute the phase-rotated complex FFT of the asymmetry signal.

    Parameters
    ----------
    dataset : MuonDataset
        Time-domain dataset with ``time`` in μs and ``asymmetry``/``error`` in ``%``.
    window : str, optional
        Apodisation window name (``"none"``, ``"gaussian"``, ``"lorentzian"``,
        ``"hann"``, ``"cosine"``). ``"gaussian"`` and ``"lorentzian"`` are
        WiMDA filters (weight 1 at ``t = 0``, decaying with
        ``filter_time_constant_us``); ``"hann"`` and ``"cosine"`` are symmetric
        tapers (zero at both ends, emitting
        :class:`~asymmetry.core.fourier.apodisation.ApodisationEarlySignalWarning`
        when they erase a front-loaded signal).
    padding_factor : int, optional
        Zero-pad length multiplier (transform length
        ``max(padding_factor, 1) * N``, where ``N`` is the number of retained
        samples after cropping).
    t_min, t_max : float or None, optional
        Inclusive time crop bounds in μs before transforming.
    phase_degrees : float, optional
        Manual phase correction in degrees (``°``); applies ``exp(-i φ)``.
    t0_offset_us : float, optional
        Additional time-zero offset in μs; applies ``exp(-i 2π f t0)``.
    subtract_average_signal : bool or None, optional
        Subtract error-weighted mean before windowing. Defaults to ``None``
        (``True`` unless ``detrend`` is supplied).
    filter_start_us : float, optional
        Filter start time in μs for ``"gaussian"`` and ``"lorentzian"`` modes.
    filter_time_constant_us : float, optional
        Filter time constant in μs for ``"gaussian"`` and ``"lorentzian"`` modes.
    fractional : bool, optional
        If ``True``, divide signal and error by the error-weighted mean before
        averaging and FFT (see :func:`prepare_fft_time_signal`).
    amplitude_calibration : bool, optional
        If ``True``, multiply the complex spectrum by ``100 · 2 / Σw``
        (``Σw`` the unpadded window sum). Targets a sampled peak height of
        ``100·A`` (``%``) for a resolved, isolated undamped fractional line
        away from DC and Nyquist, assuming the input is already fractional or
        was normalised via ``fractional=True``; off-grid peaks, damping,
        finite-window level estimates, and padding can alter sampled maxima.
    diagnostics : dict or None, optional
        Optional mutable dict populated with ``window_sum``,
        ``fractional_baseline``, ``fractional_applied``, and
        ``amplitude_calibrated``.
    detrend : int, callable, or None, optional
        Optional polynomial order (``0``–``3``) or ``f(time) -> baseline``
        callable applied instead of ``subtract_average_signal``.

    Returns
    -------
    frequencies : numpy.ndarray
        1D float64 frequency axis of shape ``(M,)`` in MHz, where
        ``M = max(padding_factor, 1) * N // 2 + 1`` and ``N`` is the number of
        retained samples after cropping.
    spectrum : numpy.ndarray
        1D complex128 phase-rotated spectrum of shape ``(M,)``.

    Raises
    ------
    ValueError
        If the cropped time grid has fewer than two samples, is non-finite or
        non-increasing, or deviates from uniform spacing by more than ``1e-6``
        intervals.
    """
    prepared = prepare_fft_time_signal(
        dataset,
        window=window,
        t_min=t_min,
        t_max=t_max,
        subtract_average_signal=subtract_average_signal,
        filter_start_us=filter_start_us,
        filter_time_constant_us=filter_time_constant_us,
        fractional=fractional,
        detrend=detrend,
    )
    return fft_complex_prepared(
        prepared,
        padding_factor=padding_factor,
        phase_degrees=phase_degrees,
        t0_offset_us=t0_offset_us,
        amplitude_calibration=amplitude_calibration,
        diagnostics=diagnostics,
    )


def fft_complex_prepared(
    prepared: PreparedFFTSignal,
    *,
    padding_factor: int = 1,
    phase_degrees: float = 0.0,
    t0_offset_us: float = 0.0,
    amplitude_calibration: bool = False,
    diagnostics: dict | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Transform an already-preprocessed signal into a calibrated complex spectrum.

    The one implementation behind :func:`fft_complex_asymmetry` and
    :func:`fft_complex_arrays`: everything downstream of
    :class:`PreparedFFTSignal` — padding, the coherent-gain calibration, the
    phase rotation, and the diagnostics stamp — lives here once.
    """
    signal, dt = prepared.signal, prepared.dt

    n = len(signal)
    n_padded = n * max(padding_factor, 1)

    spectrum = np.fft.rfft(signal, n=n_padded)
    freqs = np.fft.rfftfreq(n_padded, d=dt)  # MHz (since dt is in µs)

    # The positive scalar commutes with phase rotation; Σw uses only populated
    # samples. Padding refines the frequency grid and can move its sampled peak.
    # The factor of two targets isolated positive-frequency lines, not DC/Nyquist.
    if amplitude_calibration and prepared.window_sum > 0.0:
        spectrum = spectrum * prepared.percent_scale

    if phase_degrees or t0_offset_us:
        phase = np.deg2rad(float(phase_degrees)) + 2.0 * np.pi * freqs * float(t0_offset_us)
        spectrum = spectrum * np.exp(-1j * phase)

    if diagnostics is not None:
        diagnostics["window_sum"] = prepared.window_sum
        diagnostics["fractional_baseline"] = prepared.fractional_baseline
        diagnostics["fractional_applied"] = prepared.fractional_applied
        diagnostics["amplitude_calibrated"] = bool(amplitude_calibration)

    return freqs, spectrum


def fft_complex_arrays(
    time: NDArray[np.float64] | Sequence[float],
    asymmetry: NDArray[np.float64] | Sequence[float],
    error: NDArray[np.float64] | Sequence[float] | None = None,
    *,
    window: str = "none",
    padding_factor: int = 1,
    t_min: float | None = None,
    t_max: float | None = None,
    phase_degrees: float = 0.0,
    t0_offset_us: float = 0.0,
    subtract_average_signal: bool | None = None,
    filter_start_us: float = 0.0,
    filter_time_constant_us: float = 1.5,
    fractional: bool = False,
    amplitude_calibration: bool = False,
    diagnostics: dict | None = None,
    detrend: int | Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Complex FFT of a bare ``(t, A, σ)`` triple — no :class:`~asymmetry.core.data.dataset.MuonDataset` required.

    The array-taking front door onto the same transform as
    :func:`fft_complex_asymmetry`: both preprocess through one shared core and
    then run one shared spectral core, so
    ``fft_complex_arrays(ds.time, ds.asymmetry, ds.error, …)`` returns exactly
    the frequencies and spectrum ``fft_complex_asymmetry(ds, …)`` returns —
    equal bit for bit, with no tolerance. Use it for any curve that is not a
    dataset's default reduction (a custom detector pairing, a detrended or
    background-corrected export, a hand-built model curve) instead of
    synthesising a ``MuonDataset`` to carry it.

    Parameters
    ----------
    time, asymmetry, error
        As documented on :func:`prepare_fft_arrays`. The FFT is *scale-linear*:
        percent in, percent-scaled spectrum out.
    window, padding_factor, t_min, t_max, phase_degrees, t0_offset_us, \
subtract_average_signal, filter_start_us, filter_time_constant_us, fractional, \
amplitude_calibration, diagnostics, detrend
        Exactly as documented on :func:`fft_complex_asymmetry`, keyword-only
        here because ``error`` is optional.

    Raises
    ------
    ValueError
        As :func:`prepare_fft_arrays`.
        The retained time grid must also satisfy the sampling contract of
        :func:`prepare_fft_time_signal`.
    """
    return _fft_complex_arrays(
        time,
        asymmetry,
        error,
        caller="fft_complex_arrays",
        window=window,
        padding_factor=padding_factor,
        t_min=t_min,
        t_max=t_max,
        phase_degrees=phase_degrees,
        t0_offset_us=t0_offset_us,
        subtract_average_signal=subtract_average_signal,
        filter_start_us=filter_start_us,
        filter_time_constant_us=filter_time_constant_us,
        fractional=fractional,
        amplitude_calibration=amplitude_calibration,
        diagnostics=diagnostics,
        detrend=detrend,
    )


def _fft_complex_arrays(
    time: NDArray[np.float64] | Sequence[float],
    asymmetry: NDArray[np.float64] | Sequence[float],
    error: NDArray[np.float64] | Sequence[float] | None,
    *,
    caller: str,
    window: str,
    padding_factor: int,
    t_min: float | None,
    t_max: float | None,
    phase_degrees: float,
    t0_offset_us: float,
    subtract_average_signal: bool | None,
    filter_start_us: float,
    filter_time_constant_us: float,
    fractional: bool,
    amplitude_calibration: bool,
    diagnostics: dict | None,
    detrend: int | Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Transform a bare triple on behalf of *caller* (whose name the guards use)."""
    prepared = _prepare_fft_arrays(
        time,
        asymmetry,
        error,
        caller=caller,
        window=window,
        t_min=t_min,
        t_max=t_max,
        subtract_average_signal=subtract_average_signal,
        filter_start_us=filter_start_us,
        filter_time_constant_us=filter_time_constant_us,
        fractional=fractional,
        detrend=detrend,
    )
    return fft_complex_prepared(
        prepared,
        padding_factor=padding_factor,
        phase_degrees=phase_degrees,
        t0_offset_us=t0_offset_us,
        amplitude_calibration=amplitude_calibration,
        diagnostics=diagnostics,
    )


def fft_asymmetry(
    dataset: MuonDataset,
    window: str = "none",
    padding_factor: int = 1,
    t_min: float | None = None,
    t_max: float | None = None,
    phase_degrees: float = 0.0,
    t0_offset_us: float = 0.0,
    subtract_average_signal: bool | None = None,
    filter_start_us: float = 0.0,
    filter_time_constant_us: float = 1.5,
    fractional: bool = False,
    amplitude_calibration: bool = False,
    detrend: int | Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute the real and magnitude FFT spectra of a time-domain dataset.

    Applies the same preprocessing, apodisation, zero-padding, phase rotation
    (``°``), and ``t0_offset_us`` (μs) shift as :func:`fft_complex_asymmetry`,
    returning the real part and magnitude channels.

    Parameters
    ----------
    dataset : MuonDataset
        Time-domain dataset with ``time`` in μs and ``asymmetry``/``error`` in ``%``.
    window : str, optional
        Apodisation window name (see :func:`fft_complex_asymmetry`).
    padding_factor : int, optional
        Zero-pad length multiplier (transform length
        ``max(padding_factor, 1) * N``, where ``N`` is the number of retained
        samples after cropping).
    t_min, t_max : float or None, optional
        Inclusive time crop bounds in μs.
    phase_degrees : float, optional
        Manual phase correction in degrees (``°``).
    t0_offset_us : float, optional
        Time-zero phase offset in μs.
    subtract_average_signal : bool or None, optional
        Subtract error-weighted mean before windowing (``None`` → ``True``
        unless ``detrend`` is given).
    filter_start_us, filter_time_constant_us : float, optional
        Filter start time and decay constant in μs for ``"gaussian"`` /
        ``"lorentzian"`` modes.
    fractional : bool, optional
        Divide by error-weighted baseline before FFT.
    amplitude_calibration : bool, optional
        Apply ``100 · 2 / Σw`` coherent-gain scaling (see
        :func:`fft_complex_asymmetry` for fractional-input and peak-height
        assumptions).
    detrend : int, callable, or None, optional
        Polynomial order (``0``–``3``) or ``f(time) -> baseline`` callable.

    Returns
    -------
    frequencies : numpy.ndarray
        1D float64 frequency axis of shape ``(M,)`` in MHz
        (``M = max(padding_factor, 1) * N // 2 + 1`` for ``N`` retained samples).
    real_part : numpy.ndarray
        1D float64 real spectral channel of shape ``(M,)``.
    magnitude : numpy.ndarray
        1D float64 magnitude spectral channel of shape ``(M,)``.
    """
    freqs, spectrum = fft_complex_asymmetry(
        dataset,
        window=window,
        padding_factor=padding_factor,
        t_min=t_min,
        t_max=t_max,
        phase_degrees=phase_degrees,
        t0_offset_us=t0_offset_us,
        subtract_average_signal=subtract_average_signal,
        filter_start_us=filter_start_us,
        filter_time_constant_us=filter_time_constant_us,
        fractional=fractional,
        amplitude_calibration=amplitude_calibration,
        detrend=detrend,
    )

    return freqs, spectrum.real, np.abs(spectrum)


def fft_arrays(
    time: NDArray[np.float64] | Sequence[float],
    asymmetry: NDArray[np.float64] | Sequence[float],
    error: NDArray[np.float64] | Sequence[float] | None = None,
    *,
    window: str = "none",
    padding_factor: int = 1,
    t_min: float | None = None,
    t_max: float | None = None,
    phase_degrees: float = 0.0,
    t0_offset_us: float = 0.0,
    subtract_average_signal: bool | None = None,
    filter_start_us: float = 0.0,
    filter_time_constant_us: float = 1.5,
    fractional: bool = False,
    amplitude_calibration: bool = False,
    detrend: int | Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """FFT a bare ``(t, A, σ)`` triple — no :class:`~asymmetry.core.data.dataset.MuonDataset` required.

    The array-taking front door matching :func:`fft_asymmetry` kwarg for kwarg,
    running the same complex transform as :func:`fft_complex_arrays` and
    deriving the same two channels :func:`fft_asymmetry` derives from
    :func:`fft_complex_asymmetry`. ``fft_arrays(ds.time, ds.asymmetry,
    ds.error, …)`` returns exactly what ``fft_asymmetry(ds, …)`` returns — the
    same frequencies, real part and magnitude, bit for bit.

    Parameters
    ----------
    time, asymmetry, error
        As documented on :func:`prepare_fft_arrays`. The FFT is *scale-linear*:
        percent in, percent-scaled spectrum out.
    window, padding_factor, t_min, t_max, phase_degrees, t0_offset_us, \
subtract_average_signal, filter_start_us, filter_time_constant_us, fractional, \
amplitude_calibration, detrend
        Exactly as documented on :func:`fft_asymmetry`, keyword-only here
        because ``error`` is optional.

    Returns
    -------
    frequencies, real_part, magnitude
        Frequency axis (MHz) and the real and magnitude spectra.

    Raises
    ------
    ValueError
        As :func:`prepare_fft_arrays`.
        The retained time grid must also satisfy the sampling contract of
        :func:`prepare_fft_time_signal`.
    """
    freqs, spectrum = _fft_complex_arrays(
        time,
        asymmetry,
        error,
        caller="fft_arrays",
        window=window,
        padding_factor=padding_factor,
        t_min=t_min,
        t_max=t_max,
        phase_degrees=phase_degrees,
        t0_offset_us=t0_offset_us,
        subtract_average_signal=subtract_average_signal,
        filter_start_us=filter_start_us,
        filter_time_constant_us=filter_time_constant_us,
        fractional=fractional,
        amplitude_calibration=amplitude_calibration,
        diagnostics=None,
        detrend=detrend,
    )

    return freqs, spectrum.real, np.abs(spectrum)


def estimate_fft_phase(
    freqs: NDArray[np.float64],
    spectrum: NDArray[np.complex128],
    *,
    method: str = "peak",
    min_frequency: float = 0.0,
    max_frequency: float | None = None,
) -> float:
    """Estimate the phase, in degrees (``°``), that best projects a spectrum onto the real axis.

    Parameters
    ----------
    freqs : array_like
        1D frequency axis of shape ``(M,)`` in MHz.
    spectrum : array_like
        1D complex FFT spectrum of shape ``(M,)``.
    method : str, optional
        ``"peak"`` (dominant bin above ``min_frequency``) or ``"average"``
        (power-weighted circular mean).
    min_frequency : float, optional
        Exclusive lower frequency bound in MHz (defaults to ``0.0``).
    max_frequency : float or None, optional
        Optional inclusive upper frequency bound in MHz.

    Returns
    -------
    float
        Estimated phase angle in degrees wrapped to ``(-180, 180]``.
    """
    frequencies = np.asarray(freqs, dtype=float)
    values = np.asarray(spectrum, dtype=np.complex128)
    if frequencies.size == 0 or values.size == 0:
        return 0.0

    mask = np.isfinite(frequencies) & np.isfinite(values.real) & np.isfinite(values.imag)
    mask &= frequencies > float(min_frequency)
    if max_frequency is not None:
        mask &= frequencies <= float(max_frequency)
    if not np.any(mask):
        return 0.0

    selected = values[mask]
    method_key = str(method).strip().lower()
    if method_key == "peak":
        idx = int(np.argmax(np.abs(selected)))
        return _normalize_phase_degrees(np.rad2deg(np.angle(selected[idx])))
    if method_key == "average":
        weights = np.abs(selected) ** 2
        if not np.any(weights > 0.0):
            return 0.0
        phasor = np.sum(weights * np.exp(1j * np.angle(selected)))
        if np.isclose(np.abs(phasor), 0.0):
            return 0.0
        return _normalize_phase_degrees(np.rad2deg(np.angle(phasor)))

    raise ValueError(
        f"Unknown phase-estimation method {method!r}. Expected one of 'peak', 'average'."
    )


def fourier_display_values(
    spectrum: NDArray[np.complex128],
    *,
    display: str = "Real",
) -> NDArray[np.float64]:
    """Return a display channel, after any required physical phase correction."""
    values = np.asarray(spectrum, dtype=np.complex128)
    mode = canonical_fourier_display_mode(display)
    if mode in {"real", "cos", "phase_corrected", "phase_opt_real", "real_imag"}:
        return values.real.astype(np.float64, copy=False)
    if mode in {"imaginary", "sin"}:
        return values.imag.astype(np.float64, copy=False)
    magnitude = np.abs(values)
    if mode in {"magnitude", "power_sqrt"}:
        return magnitude.astype(np.float64, copy=False)
    if mode == "power":
        return np.square(magnitude, dtype=np.float64)

    phase = np.rad2deg(np.angle(values))
    phase = np.where(magnitude > 0.0, phase, 0.0)
    return phase.astype(np.float64, copy=False)


def exclude_frequency_ranges(
    freqs: NDArray[np.float64],
    values: NDArray[np.float64],
    exclusion_ranges: list[tuple[float, float]] | tuple[tuple[float, float], ...],
) -> NDArray[np.float64]:
    """Zero spectral values inside one or more symmetric exclusion ranges.

    Parameters
    ----------
    freqs : array_like
        1D frequency axis of shape ``(M,)`` in MHz.
    values : array_like
        1D real-valued Fourier display channel of shape ``(M,)``.
    exclusion_ranges : sequence of tuple of (float, float)
        Pairs ``(centre_mhz, half_width_mhz)`` in MHz.

    Returns
    -------
    numpy.ndarray
        1D float64 array of shape ``(M,)`` with excluded bins set to ``0.0``.
    """
    frequencies = np.asarray(freqs, dtype=float)
    filtered = np.asarray(values, dtype=float).copy()
    if frequencies.size == 0 or filtered.size == 0 or not exclusion_ranges:
        return filtered

    mask = np.zeros(frequencies.shape, dtype=bool)
    for center, half_width in exclusion_ranges:
        width = max(0.0, float(half_width))
        if width <= 0.0 or not np.isfinite(center):
            continue
        mask |= np.abs(frequencies - float(center)) <= width
    filtered[mask] = 0.0
    return filtered


def average_fourier_display_values(
    display_channels: list[NDArray[np.float64]] | tuple[NDArray[np.float64], ...],
    *,
    estimate_error: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Average real-valued Fourier display channels across detector groups.

    Parameters
    ----------
    display_channels : sequence of numpy.ndarray
        Sequence of ``G`` 1D float64 display arrays, each of shape ``(M,)``.
    estimate_error : bool, optional
        If ``True``, estimate per-bin uncertainty from the across-group spread.

    Returns
    -------
    averaged : numpy.ndarray
        1D float64 mean spectrum of shape ``(M,)``.
    error : numpy.ndarray
        1D float64 uncertainty array of shape ``(M,)`` (zeros when
        ``estimate_error=False`` or ``G <= 1``).
    """
    if not display_channels:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    stacked = np.asarray(display_channels, dtype=np.float64)
    averaged = np.mean(stacked, axis=0, dtype=np.float64)
    if not estimate_error or stacked.shape[0] <= 1:
        return averaged, np.zeros_like(averaged)

    mean_square = np.mean(np.square(stacked, dtype=np.float64), axis=0, dtype=np.float64)
    variance = np.clip(mean_square - np.square(averaged, dtype=np.float64), 0.0, None)
    error = np.sqrt(variance / float(stacked.shape[0]), dtype=np.float64)
    return averaged, error
