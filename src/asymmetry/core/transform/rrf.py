r"""Rotating-reference-frame (RRF) demodulation of the FB asymmetry.

A transverse-field precession signal :math:`A(t) = a(t)\cos(2\pi\nu t + \phi_d)`
collapses to its slow envelope when multiplied by the complex carrier
:math:`2 e^{-i(2\pi\nu_0 t + \phi)}`: the product contains the rotating-frame
signal :math:`a(t) e^{i(2\pi(\nu - \nu_0) t + \phi_d - \phi)}` plus an image at
:math:`\nu + \nu_0`, which a low-pass filter removes.  The real part is
the in-phase component, the imaginary part the quadrature, and the magnitude
the phase-free envelope (Blundell, De Renzi, Lancaster & Pratt, *Muon
Spectroscopy*, OUP 2022, the rotating-reference-frame section of the
time-domain-analysis chapter; T. M. Riseman and J. H. Brewer, Hyperfine
Interact. 65, 1107 (1991)).

Two methods are provided:

``"fir"``
    Complex demodulation followed by a zero-phase windowed-sinc FIR low-pass
    (Blackman window).  The image is suppressed by the filter's stopband
    (≤ −74 dB) rather than by hoping a smoothing null lands on it.  This is
    the display method.

``"wimda"``
    WiMDA-style real demodulation for comparison: multiply by
    2·cos(2πν₀t + φ) and box-average over a time window (default one image
    period), zeroing the output within half a window of either edge and
    *linearly* averaging the scaled errors, preserving its distinct
    error convention.

The demodulated curve is a **visualization**, not fit input: the low-pass
correlates neighbouring bins over the filter support (and the textbook warns
the filtering distorts lineshapes), so χ² against these points with their
per-point errors would be wrong.  Quantitative work fits the raw data — see
:mod:`asymmetry.core.fitting.rrf_offset` for fitting in the rotating frame
on the laboratory observations.

This module is Qt-free and operates on plain arrays; datasets are never
mutated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "RRFCurve",
    "default_bandwidth_mhz",
    "folded_image_frequency_mhz",
    "rrf_demodulate",
    "rrf_demodulate_values",
]

#: Minimum fraction of the filter-kernel mass that must fall on finite input
#: bins for an output bin to be flagged valid.
_MIN_KERNEL_COVERAGE = 0.5

_COMPONENTS = ("real", "imag", "magnitude")


@dataclass(frozen=True)
class RRFCurve:
    """A demodulated rotating-frame curve with per-point errors.

    ``real``/``imag`` are the in-phase and quadrature components with
    per-point standard deviations conditional on independent scalar input
    errors, propagated through the FIR demodulation and filter (the WiMDA
    comparison mode retains its linear-error convention). Neighbouring bins
    are **correlated** over roughly ``filter_taps`` bins;
    ``effective_independent_fraction`` (Σh²ₖ of the DC-normalised kernel) is the approximate fraction of output points that
    carry independent information. ``real_imag_covariance`` retains their
    signed same-bin covariance from shared input errors, in squared input-scale
    units. Unknown input temporal correlations cannot be recovered from marginal errors alone.

    Scale: every value here — ``real``, ``imag``, their errors,
    :attr:`~asymmetry.core.transform.rrf.RRFCurve.magnitude` and :attr:`~asymmetry.core.transform.rrf.RRFCurve.magnitude_error` — is **on the same asymmetry
    scale as the input curve**.  Demodulation is linear (a ×2 carrier product and
    a DC-normalised filter), so it neither introduces nor removes the ×100:
    demodulate ``ds.asymmetry`` and the components are percent; demodulate
    ``ds.asymmetry_fraction`` and they are a fraction.  See
    :mod:`asymmetry.core.transform.units`.
    """

    time: NDArray[np.float64]
    real: NDArray[np.float64]
    real_error: NDArray[np.float64]
    imag: NDArray[np.float64]
    imag_error: NDArray[np.float64]
    real_imag_covariance: NDArray[np.float64]
    #: False inside the filter edge region or where the kernel saw mostly
    #: non-finite input.
    valid: NDArray[np.bool_]
    frequency_mhz: float
    phase_deg: float
    method: str
    #: FIR cutoff (``"fir"``) in MHz; ``None`` for the WiMDA mode, whose
    #: width parameter is ``box width`` in µs (stored in ``filter_taps``).
    bandwidth_mhz: float | None
    filter_taps: int
    effective_independent_fraction: float

    @property
    def magnitude(self) -> NDArray[np.float64]:
        r"""The phase-free envelope :math:`|z|`; noise-biased where :math:`|z| \lesssim \sigma`."""
        return np.hypot(self.real, self.imag)

    def _magnitude_error_for(self, mag: NDArray[np.float64]) -> NDArray[np.float64]:
        floor = np.finfo(float).tiny
        safe = np.where(mag > floor, mag, 1.0)
        direction_re = self.real / safe
        direction_im = self.imag / safe
        marginal = np.square(direction_re * self.real_error) + np.square(
            direction_im * self.imag_error
        )
        cross = 2.0 * direction_re * direction_im * self.real_imag_covariance
        variance = marginal + cross
        # FFT convolution can leave absolute roundoff at the largest marginal
        # variance scale, including bins with negligible local noise. Only
        # cancellation at that accumulation scale may be clipped to zero.
        scale = np.maximum(
            marginal + np.abs(cross),
            np.max(np.square(self.real_error) + np.square(self.imag_error)),
        )
        if np.any(variance < -64.0 * np.finfo(float).eps * scale):
            raise RuntimeError("RRF magnitude variance violates the covariance invariant.")
        err = np.sqrt(np.maximum(variance, 0.0))
        # Where the magnitude vanishes the first-order expansion collapses;
        # fall back to the quadrature mean so the bar is not spuriously zero.
        fallback = np.sqrt(0.5 * (np.square(self.real_error) + np.square(self.imag_error)))
        return np.where(mag > floor, err, fallback)

    @property
    def magnitude_error(self) -> NDArray[np.float64]:
        r"""First-order error on :math:`|z|`; unreliable where :math:`|z| \lesssim \sigma` (magnitude bias)."""
        return self._magnitude_error_for(self.magnitude)

    def component(self, name: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(values, errors)`` for ``"real"``, ``"imag"`` or ``"magnitude"``."""
        key = str(name).strip().lower()
        if key == "real":
            return self.real, self.real_error
        if key == "imag":
            return self.imag, self.imag_error
        if key == "magnitude":
            mag = self.magnitude
            return mag, self._magnitude_error_for(mag)
        raise ValueError(f"Unknown RRF component {name!r}; expected one of {_COMPONENTS}.")

    def frame_label(self, component: str = "real") -> str:
        """A short self-describing frame annotation for plots and exports."""
        parts = [f"frame: ν₀ = {self.frequency_mhz:g} MHz"]
        if self.phase_deg:
            parts.append(f"φ = {self.phase_deg:g}°")
        key = str(component).strip().lower()
        if key != "real":
            parts.append({"imag": "quadrature", "magnitude": "magnitude"}.get(key, key))
        return ", ".join(parts)


def default_bandwidth_mhz(
    frequency_mhz: float,
    sample_rate_mhz: float | None = None,
) -> float:
    """Default single-sided FIR cutoff between the envelope and the image.

    The image sits at ν + ν₀ ≈ 2ν₀ for ν₀ tuned near the line, so ν₀/2 leaves
    generous room for the envelope and any deliberate detuning beat.  On a
    sampled signal the image *folds*: for 2ν₀ beyond Nyquist it aliases to
    \\|2ν₀ − k·fs\\| and can land back inside the baseband — common for
    high-TF data binned close to Nyquist.  Given the sample rate, the default
    therefore stays below 70% of the folded image frequency as well.  When
    the image folds onto DC (2ν₀ ≈ k·fs) no filter can separate it from the
    envelope; the default falls back to ν₀/2 and the curve will show the
    contamination — rebin differently or move ν₀.
    """
    freq = float(frequency_mhz)
    if not np.isfinite(freq) or freq <= 0.0:
        raise ValueError(f"frequency_mhz must be positive and finite, got {frequency_mhz!r}.")
    bandwidth = 0.5 * freq
    if sample_rate_mhz is not None:
        folded = folded_image_frequency_mhz(freq, sample_rate_mhz)
        if folded > 0.0:
            bandwidth = min(bandwidth, 0.7 * folded)
    return bandwidth


def folded_image_frequency_mhz(frequency_mhz: float, sample_rate_mhz: float) -> float:
    """Where the 2ν₀ demodulation image lands after folding about Nyquist."""
    fs = float(sample_rate_mhz)
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"sample_rate_mhz must be positive and finite, got {sample_rate_mhz!r}.")
    image = 2.0 * float(frequency_mhz)
    return float(abs(image - fs * np.round(image / fs)))


def _uniform_bin_width_us(time: NDArray[np.float64]) -> float:
    """Return the (assumed uniform) bin width, failing fast on a bad grid."""
    if time.size < 3:
        raise ValueError("RRF demodulation needs at least 3 time bins.")
    steps = np.diff(time)
    dt = float(np.median(steps))
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("Time axis must be increasing with a positive bin width.")
    return dt


def _fir_kernel(dt_us: float, bandwidth_mhz: float, n_bins: int) -> NDArray[np.float64]:
    """Design the DC-normalised Blackman windowed-sinc low-pass kernel.

    Blackman buys a −74 dB stopband (amplitude 2×10⁻⁴ — invisible against
    any real envelope) at the cost of a wider transition; the tap count
    follows the Blackman transition-width relation Δf ≈ 5.5·fs/N with the
    transition width set to half the cutoff, clamped to the data length
    (a clamped kernel keeps DC gain 1 but a degraded stopband — the valid
    range shrinks accordingly either way).  A cutoff at or above Nyquist
    degenerates to the identity kernel.
    """
    fs = 1.0 / dt_us  # MHz
    nyquist = 0.5 * fs
    if bandwidth_mhz >= nyquist:
        return np.ones(1)
    transition = 0.5 * bandwidth_mhz
    taps = int(np.ceil(5.5 * fs / transition))
    taps = min(taps, max(3, n_bins - (1 - n_bins % 2)))
    if taps % 2 == 0:
        taps += 1
    if taps < 3:
        return np.ones(1)
    from scipy.signal import firwin

    kernel = firwin(taps, bandwidth_mhz, window="blackman", fs=fs)
    return np.asarray(kernel, dtype=np.float64)


def _filtered(
    values: NDArray[np.float64],
    finite: NDArray[np.bool_],
    kernel: NDArray[np.float64],
    safe_coverage: NDArray[np.float64],
) -> NDArray[np.float64]:
    """One NaN-aware renormalised convolution pass (kernel already > 1 tap)."""
    from scipy.signal import fftconvolve

    return fftconvolve(np.where(finite, values, 0.0), kernel, mode="same") / safe_coverage


def rrf_demodulate(
    time: ArrayLike,
    asymmetry: ArrayLike,
    error: ArrayLike,
    *,
    frequency_mhz: float,
    phase_deg: float = 0.0,
    bandwidth_mhz: float | None = None,
    method: str = "fir",
    wimda_box_width_us: float | None = None,
) -> RRFCurve:
    r"""Demodulate an asymmetry curve into the rotating frame at :math:`\nu_0`.

    Parameters
    ----------
    time, asymmetry, error : array-like
        The curve in µs with per-bin standard deviations.  ``asymmetry``/``error``
        may be on **either** asymmetry scale — fraction or percent — and the
        output carries that same scale through unchanged.  Non-finite bins
        are excluded from the filter without poisoning their neighbourhood.
        Bins within one filter support of a non-finite hole keep a bounded
        bias (up to ~missing-bins/taps × twice the local amplitude): the
        kernel renormalisation restores the baseband mean but the hole
        impairs the image cancellation locally.
    frequency_mhz : float
        Frame frequency ν₀ (positive).  Gauss-entered values are converted by
        the caller through :mod:`asymmetry.core.fourier.units` — this module
        speaks MHz only.
    phase_deg : float
        Frame phase :math:`\phi` in degrees; the carrier is
        :math:`e^{-i(2\pi\nu_0 t + \phi)}`.
    bandwidth_mhz : float, optional
        Single-sided FIR cutoff; defaults to :func:`~asymmetry.core.transform.rrf.default_bandwidth_mhz`.
        Ignored by the WiMDA mode.
    method : str
        ``"fir"`` (complex demodulation, the display method) or ``"wimda"``
        (2·cos + box average, comparison only; see the module docstring).
    wimda_box_width_us : float, optional
        WiMDA-mode box width in µs; defaults to one image period 1/(2ν₀),
        WiMDA's own default when ν₀ sits at the applied field.

    Returns
    -------
    RRFCurve
        Complex curve **on the input's asymmetry scale**, with conditional per-point
        FIR error propagation for independent scalar observations and a validity
        mask covering filter edges and non-finite holes.  See the class notes on inter-bin correlation and
        scale.
    """
    t = np.asarray(time, dtype=np.float64)
    a = np.asarray(asymmetry, dtype=np.float64)
    e = np.asarray(error, dtype=np.float64)
    if not (t.shape == a.shape == e.shape):
        raise ValueError("time, asymmetry and error must have matching shapes.")
    freq = float(frequency_mhz)
    if not np.isfinite(freq) or freq <= 0.0:
        raise ValueError(f"frequency_mhz must be positive and finite, got {frequency_mhz!r}.")
    phase = float(phase_deg)
    dt = _uniform_bin_width_us(t)

    method_key = str(method).strip().lower()
    if method_key == "fir":
        return _demodulate_fir(t, a, e, dt, freq, phase, bandwidth_mhz)
    if method_key == "wimda":
        return _demodulate_wimda(t, a, e, dt, freq, phase, wimda_box_width_us)
    raise ValueError(f"Unknown RRF method {method!r}; expected 'fir' or 'wimda'.")


def rrf_demodulate_values(
    time: ArrayLike,
    values: ArrayLike,
    *,
    frequency_mhz: float,
    phase_deg: float = 0.0,
    bandwidth_mhz: float | None = None,
    method: str = "fir",
    wimda_box_width_us: float | None = None,
) -> RRFCurve:
    """Demodulate an error-free curve (e.g. a stored fit-curve overlay).

    The model curve drawn over RRF-displayed data must pass through the same
    pipeline as the data so their values and resolved bandwidth stay in step.

    ``values`` may be on **either** asymmetry scale and the returned
    :class:`RRFCurve` keeps it — so pass the curve on the *same* scale as the
    data it overlays (percent for a plotted ``MuonDataset``).
    """
    values_arr = np.asarray(values, dtype=np.float64)
    return rrf_demodulate(
        time,
        values_arr,
        np.zeros_like(values_arr),
        frequency_mhz=frequency_mhz,
        phase_deg=phase_deg,
        bandwidth_mhz=bandwidth_mhz,
        method=method,
        wimda_box_width_us=wimda_box_width_us,
    )


def _demodulate_fir(
    t: NDArray[np.float64],
    a: NDArray[np.float64],
    e: NDArray[np.float64],
    dt: float,
    freq: float,
    phase_deg: float,
    bandwidth_mhz: float | None,
) -> RRFCurve:
    bandwidth = (
        default_bandwidth_mhz(freq, sample_rate_mhz=1.0 / dt)
        if bandwidth_mhz is None
        else float(bandwidth_mhz)
    )
    if not np.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError(f"bandwidth_mhz must be positive and finite, got {bandwidth_mhz!r}.")

    theta = 2.0 * np.pi * freq * t + np.deg2rad(phase_deg)
    finite = np.isfinite(a) & np.isfinite(e) & np.isfinite(t)
    carrier = np.exp(-1j * theta)
    z = 2.0 * a * carrier
    # The two quadratures share each scalar observation. Their signed
    # coefficient product carries covariance in squared input-scale units.
    has_errors = bool(np.any(e[finite] != 0.0)) if np.any(finite) else False
    if has_errors:
        var_re = np.square(2.0 * e * carrier.real)
        var_im = np.square(2.0 * e * carrier.imag)
        cov_re_im = 4.0 * np.square(e) * carrier.real * carrier.imag

    kernel = _fir_kernel(dt, bandwidth, t.size)
    if kernel.size == 1:
        coverage = finite.astype(np.float64)
        z_f = np.where(finite, z, 0.0)
        var_re_f = np.where(finite, var_re, 0.0) if has_errors else np.zeros_like(t)
        var_im_f = np.where(finite, var_im, 0.0) if has_errors else np.zeros_like(t)
        cov_re_im_f = np.where(finite, cov_re_im, 0.0) if has_errors else np.zeros_like(t)
    else:
        from scipy.signal import fftconvolve

        coverage = np.clip(fftconvolve(finite.astype(np.float64), kernel, mode="same"), 0.0, None)
        safe = np.where(coverage > 1e-12, coverage, 1.0)
        z_f = _filtered(z.real, finite, kernel, safe) + 1j * _filtered(z.imag, finite, kernel, safe)
        if has_errors:
            kernel_sq = np.square(kernel)
            safe_sq = np.square(safe)
            var_re_f = np.clip(_filtered(var_re, finite, kernel_sq, safe_sq), 0.0, None)
            var_im_f = np.clip(_filtered(var_im, finite, kernel_sq, safe_sq), 0.0, None)
            cov_re_im_f = _filtered(cov_re_im, finite, kernel_sq, safe_sq)
        else:
            var_re_f = np.zeros_like(t)
            var_im_f = np.zeros_like(t)
            cov_re_im_f = np.zeros_like(t)

    half = kernel.size // 2
    valid = coverage >= _MIN_KERNEL_COVERAGE
    if half:
        valid[:half] = False
        valid[t.size - half :] = False
    eif = float(np.sum(np.square(kernel)))
    return RRFCurve(
        time=t,
        real=np.asarray(z_f.real, dtype=np.float64),
        real_error=np.sqrt(var_re_f),
        imag=np.asarray(z_f.imag, dtype=np.float64),
        imag_error=np.sqrt(var_im_f),
        real_imag_covariance=cov_re_im_f,
        valid=valid,
        frequency_mhz=freq,
        phase_deg=phase_deg,
        method="fir",
        bandwidth_mhz=bandwidth,
        filter_taps=int(kernel.size),
        effective_independent_fraction=min(eif, 1.0),
    )


def _demodulate_wimda(
    t: NDArray[np.float64],
    a: NDArray[np.float64],
    e: NDArray[np.float64],
    dt: float,
    freq: float,
    phase_deg: float,
    box_width_us: float | None,
) -> RRFCurve:
    """Real-cosine demodulation with the WiMDA comparison convention.

    Values and absolute scaled errors are box-averaged over in-range bins;
    edge values are zeroed while their averaged errors are retained.
    """
    box = 1.0 / (2.0 * freq) if box_width_us is None else float(box_width_us)
    if not np.isfinite(box) or box <= 0.0:
        raise ValueError(f"wimda_box_width_us must be positive and finite, got {box_width_us!r}.")

    theta = 2.0 * np.pi * freq * t + np.deg2rad(phase_deg)
    factor = 2.0 * np.cos(theta)
    finite = np.isfinite(a) & np.isfinite(e)
    values = np.where(finite, a * factor, 0.0)
    errors = np.where(finite, e * np.abs(factor), 0.0)

    n = t.size
    half = int(box / dt) // 2
    if half <= 0:
        smoothed = values.copy()
        smoothed_err = errors.copy()
        taps = 1
        valid = finite.copy()
    else:
        taps = 2 * half + 1
        # Running in-bounds windowed sums via cumulative sums; the count is
        # the number of in-bounds indices, exactly as WiMDA's loop counts.
        cum_v = np.concatenate(([0.0], np.cumsum(values)))
        cum_e = np.concatenate(([0.0], np.cumsum(errors)))
        idx = np.arange(n)
        lo = np.clip(idx - half, 0, n)
        hi = np.clip(idx + half + 1, 0, n)
        count = (hi - lo).astype(np.float64)
        smoothed = (cum_v[hi] - cum_v[lo]) / count
        smoothed_err = (cum_e[hi] - cum_e[lo]) / count
        interior = (idx >= half) & (idx <= n - half - 1)
        smoothed = np.where(interior, smoothed, 0.0)
        valid = interior & finite

    return RRFCurve(
        time=t,
        real=smoothed,
        real_error=smoothed_err,
        imag=np.zeros_like(smoothed),
        imag_error=np.zeros_like(smoothed),
        real_imag_covariance=np.zeros_like(smoothed),
        valid=valid,
        frequency_mhz=freq,
        phase_deg=phase_deg,
        method="wimda",
        bandwidth_mhz=None,
        filter_taps=taps,
        effective_independent_fraction=1.0 / float(taps),
    )
