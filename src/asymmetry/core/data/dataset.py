"""Core data containers for μSR measurements.

The data model mirrors the structure of a typical μSR experiment:

* **Histogram** — a single detector time histogram (counts vs time bin).
* **Run** — one measurement run containing multiple histograms plus metadata.
* **MuonDataset** — a processed view with time, asymmetry, and error arrays
  ready for plotting or fitting.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from asymmetry.core import computation
from asymmetry.core.data.acquisition import SourceBinding
from asymmetry.core.data.ratio_validity import RatioValidity
from asymmetry.core.data.reduction_recipe import EffectiveReductionRecipe
from asymmetry.core.data.time_window import time_window_mask
from asymmetry.core.instruments.source import SourceAssessment

if TYPE_CHECKING:
    from asymmetry.core.instruments.resolution import RecordedInstrumentChoice
    from asymmetry.core.transform.counting_noise import CountingNoise, CountingObservation
    from asymmetry.core.transform.preparation import HistogramObservation

UNRECORDED_FIELD_SOURCE = "unrecorded"


@dataclass
class Histogram:
    r"""Raw detector histogram.

    Parameters
    ----------
    counts : numpy.ndarray
        1D array of shape ``(N,)`` giving positron counts per time bin.
    bin_width : float
        Time-bin width in μs.
    t0_bin : int
        0-based bin index of *t* = 0 (muon implantation) — the bin that
        *contains* t0.
    good_bin_start : int
        First usable bin (0-based absolute bin index, not an offset from
        *t*\ :sub:`0`).
    good_bin_end : int
        Last usable bin (0-based absolute bin index, inclusive).
    t0_time_us : float or None
        Exact time of t0 in μs from the start of acquisition, on the *raw*
        axis where bin *k* spans ``[k·w, (k+1)·w)`` — ISIS ``time_zero``,
        MusrRoot ``(Time Zero Bin + 0.5)·w``. ``None`` when the file carries no
        sub-bin t0; see :attr:`t0_time_us_effective`.
    count_variance : numpy.ndarray or None
        1D array of shape ``(N,)`` giving independent counting variance (in
        counts²) on the same acquisition bins. ``None`` denotes the raw
        Poisson assumption. ``NaN`` explicitly records unknown noise on an
        acquisition bin; consumed unknown noise is an operation error.
        Prepared copies retain noise rather than infer it from corrected counts.
    """

    counts: NDArray[np.float64]
    bin_width: float
    t0_bin: int = 0
    good_bin_start: int = 0
    good_bin_end: int = -1
    t0_time_us: float | None = None
    count_variance: NDArray[np.float64] | None = None

    counting_observation: CountingObservation | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.count_variance is None:
            return
        variance = np.asarray(self.count_variance)
        if (
            variance.ndim != 1
            or variance.shape != np.shape(self.counts)
            or variance.dtype.kind not in "biuf"
            or np.any(np.isinf(variance))
            or np.any(variance < 0)
        ):
            raise ValueError(
                "count variance must be non-negative or unknown (NaN), with the count shape"
            )
        self.count_variance = np.array(variance, dtype=np.float64, copy=True)
        self.count_variance.setflags(write=False)

    @property
    def n_bins(self) -> int:
        """Number of time bins ``N`` in :attr:`counts` (``int``)."""
        return len(self.counts)

    @property
    def t0_time_us_effective(self) -> float:
        r"""Exact t0 in μs, falling back to the centre of :attr:`t0_bin`.

        The fallback ``(t0_bin + 0.5)·w`` reproduces the integer-bin stamps
        ``(k − t0_bin)·w`` exactly, so a file without an exact t0 keeps today's
        time axis to the last bit.

        Returns
        -------
        float
            Effective time zero in μs from the start of acquisition.
        """
        if self.t0_time_us is None:
            return (float(self.t0_bin) + 0.5) * float(self.bin_width)
        return float(self.t0_time_us)

    @property
    def time_axis(self) -> NDArray[np.float64]:
        r"""Time axis in μs, centred on *t*\ :sub:`0`.

        Bin *k* is stamped at its centre, ``(k + 0.5)·w − t0``, using the exact
        :attr:`t0_time_us_effective`. Written as the integer-bin axis plus the
        sub-bin residual so a histogram without an exact t0 keeps the
        ``(k − t0_bin)·w`` values bit for bit.

        Returns
        -------
        numpy.ndarray
            1D float64 array of shape ``(N,)`` with bin-centre times in μs.
        """
        bins = np.arange(self.n_bins)
        residual = (float(self.t0_bin) + 0.5) * float(self.bin_width) - self.t0_time_us_effective
        return (bins - self.t0_bin) * self.bin_width + residual


@dataclass
class Run:
    """A single μSR measurement run.

    Holds raw per-detector histograms, grouping definitions, and run metadata.

    Parameters
    ----------
    run_number : int, optional
        Facility run number (defaults to ``0``).
    histograms : list of Histogram, optional
        Raw detector histograms in 0-based detector order.
    metadata : dict of str to Any, optional
        Run metadata dictionary (for example ``title``, ``temperature`` in K,
        ``field`` in G, ``good_frames``, and facility-specific headers).
    grouping : dict of str to Any, optional
        Detector grouping and reduction parameters (for example ``groups``,
        ``alpha``, ``deadtime_mode``, ``background_mode``).
    source_file : str, optional
        Path to the source data file, or empty string for synthetic runs.
    source_binding : SourceBinding, optional
        Acquisition provenance binding for the source run.
    source_assessment : SourceAssessment or None, optional
        Facility/source timing assessment (pulsed vs continuous), if resolved.
    instrument_choice : RecordedInstrumentChoice or None, optional
        Matched instrument profile and layout selection, if resolved.
    """

    run_number: int = 0
    histograms: list[Histogram] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    grouping: dict[str, Any] = field(default_factory=dict)
    source_file: str = ""
    source_binding: SourceBinding = SourceBinding()
    source_assessment: SourceAssessment | None = None
    instrument_choice: RecordedInstrumentChoice | None = None

    # --- convenience accessors ------------------------------------------

    @property
    def title(self) -> str:
        """Run title from ``metadata["title"]``, or ``""`` when absent (``str``)."""
        return self.metadata.get("title", "")

    @property
    def temperature(self) -> float:
        """Sample setpoint or explicitly selected logged value, in K.

        A missing ``"temperature"`` key in :attr:`metadata` returns ``0.0``,
        whereas an explicit ``None`` (unrecorded/unknown value) returns
        ``float("nan")``. For trend workflows that distinguish absent metadata
        from ``0.0`` K, see :attr:`MuonDataset.temperature`.

        Returns
        -------
        float
            Temperature in K, ``0.0`` when the key is absent, or ``NaN`` when
            explicitly ``None``.
        """
        value = self.metadata.get("temperature", 0.0)
        return float(value) if value is not None else float("nan")

    @property
    def sample_temperature_logged(self) -> float | None:
        """Representative *logged* sample temperature in K, if recorded.

        The explicit selection, or the loader's sample-thermometer reading
        (a ``Temp_Sample`` NXlog or PSI header sensor 1).
        ``metadata["sample_temperature_log_source"]`` names its source.
        Without an explicit selection, :attr:`temperature` is the setpoint.

        Returns
        -------
        float or None
            Logged sample temperature in K, or ``None`` when the file holds no
            usable reading.
        """
        value = self.metadata.get("sample_temperature_logged")
        return None if value is None else float(value)

    @property
    def field(self) -> float:
        """Applied magnetic field in G.

        A missing ``"field"`` key in :attr:`metadata` returns ``0.0``, whereas
        an explicit ``None`` (unrecorded/unknown value) returns ``float("nan")``.

        Returns
        -------
        float
            Applied field in G, ``0.0`` when the key is absent, or ``NaN`` when
            explicitly ``None``.
        """
        value = self.metadata.get("field", 0.0)
        return float(value) if value is not None else float("nan")

    def summary(self) -> str:
        """Format a multi-line human-readable summary of the run.

        Returns
        -------
        str
            Formatted run header including number, title, temperature (K),
            field (G), histogram count, and bin width (μs).
        """
        lines = [
            f"Run #{self.run_number}  —  {self.title}",
            f"  File        : {self.source_file}",
            f"  Temperature : {self.temperature} K",
            f"  Field       : {self.field} G",
            f"  Histograms  : {len(self.histograms)}",
        ]
        if self.histograms:
            h = self.histograms[0]
            lines.append(f"  Bins        : {h.n_bins}  (Δt = {h.bin_width:.6f} µs)")
        for key in ("comment", "started", "stopped"):
            if key in self.metadata:
                lines.append(f"  {key.title():12s}: {self.metadata[key]}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"Run(number={self.run_number}, title={self.title!r}, "
            f"T={self.temperature} K, B={self.field} G)"
        )


@dataclass
class MuonDataset:
    """Processed asymmetry dataset ready for plotting / fitting.

    This is the primary object that users interact with after loading and
    reducing a run.

    Scale convention
    ----------------
    ``asymmetry`` and ``error`` are stored on the **percent** scale (the
    WiMDA-style convention the loaders and the time-domain fit models share —
    a 16 % asymmetry is stored as ``16.0``, not ``0.16``, and the built-in
    models default ``A0`` to ``25``). The low-level
    :func:`asymmetry.core.transform.asymmetry.compute_asymmetry` primitive instead
    returns the dimensionless **fraction**; the loaders
    multiply by 100 to populate these arrays. When a specific scale is needed,
    prefer the explicit :attr:`asymmetry_percent` / :attr:`asymmetry_fraction`
    (and :attr:`error_percent` / :attr:`error_fraction`) accessors so the two
    can never be silently confused — seeding a fit with fraction-scale
    amplitudes against this percent-scale data converges to the wrong minimum.

    Parameters
    ----------
    time : numpy.ndarray
        1D float64 array of shape ``(N,)`` with time-bin centres in μs (or
        frequency axis values in MHz for frequency-domain datasets).
    asymmetry : numpy.ndarray
        1D float64 array of shape ``(N,)`` storing time-domain asymmetry on
        the percent scale (``%``); for frequency-domain datasets, stores
        spectral values in the selected channel's units (for example ``°`` for
        phase, ``%²`` for power, or ``MHz⁻¹`` for unit-area density).
    error : numpy.ndarray
        1D float64 array of shape ``(N,)`` storing 1σ uncertainties on the
        percent scale (``%``) for time-domain datasets, or in the selected
        spectral channel's units for frequency-domain datasets.
    metadata : dict of str to Any, optional
        Run and reduction metadata (for example ``temperature`` in K,
        ``field`` in G, ``run_number``, ``run_label``).
    run : Run or None, optional
        Underlying raw :class:`Run`, if available.
    histogram_observation : HistogramObservation or None, optional
        Prepared grouped-count observation backing the reduced curve.
    ratio_validity : RatioValidity or None, optional
        Per-bin validity metadata for ratio-derived asymmetry bins.
    counting_noise : CountingNoise or None, optional
        Propagated counting-noise covariance model, when tracked.
    effective_recipe : EffectiveReductionRecipe or None, optional
        Canonical reduction recipe recording how this curve was produced.
    computation_revision : str or None, optional
        Internal computation revision tag for cache provenance.
    """

    time: NDArray[np.float64]
    asymmetry: NDArray[np.float64]
    error: NDArray[np.float64]
    metadata: dict[str, Any] = field(default_factory=dict)
    run: Run | None = None
    histogram_observation: HistogramObservation | None = field(
        default=None, repr=False, compare=False
    )

    ratio_validity: RatioValidity | None = field(default=None, repr=False, compare=False)

    counting_noise: CountingNoise | None = field(default=None, repr=False, compare=False)

    effective_recipe: EffectiveReductionRecipe | None = field(default=None, repr=False)
    computation_revision: str | None = None
    #: Literal centre crops on curves without a reduction recipe.
    _curve_time_windows: tuple[tuple[float | None, float | None], ...] = field(
        default=(), repr=False
    )

    _grouping_source_arrays_cache: tuple[NDArray, NDArray, NDArray] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    # Convenience -------------------------------------------------------

    @property
    def n_points(self) -> int:
        """Number of points ``N`` in :attr:`time` (``int``)."""
        return len(self.time)

    # Scale accessors ---------------------------------------------------
    #
    # Explicit percent/fraction views over the stored ``asymmetry``/``error``
    # arrays (which are percent — see the class docstring). These exist so
    # callers state the scale they want rather than guessing, removing the
    # percent-vs-fraction trap that otherwise corrupts fit seeds and trends.

    @property
    def asymmetry_percent(self) -> NDArray[np.float64]:
        """Asymmetry on the percent scale (``%``, 1D float64 array of shape ``(N,)``)."""
        return np.asarray(self.asymmetry, dtype=np.float64)

    @property
    def asymmetry_fraction(self) -> NDArray[np.float64]:
        r"""Asymmetry as a dimensionless fraction (percent / 100; 1D float64 array of shape ``(N,)``)."""
        return np.asarray(self.asymmetry, dtype=np.float64) / 100.0

    @property
    def error_percent(self) -> NDArray[np.float64]:
        """Asymmetry 1σ error on the percent scale (``%``, 1D float64 array of shape ``(N,)``)."""
        return np.asarray(self.error, dtype=np.float64)

    @property
    def error_fraction(self) -> NDArray[np.float64]:
        """Asymmetry 1σ error as a dimensionless fraction (percent / 100; 1D float64 array of shape ``(N,)``)."""
        return np.asarray(self.error, dtype=np.float64) / 100.0

    @property
    def run_number(self) -> int:
        """Facility run number from :attr:`run` or ``metadata["run_number"]`` (``int``)."""
        return self.run.run_number if self.run else self.metadata.get("run_number", 0)

    @property
    def temperature(self) -> float | None:
        """Sample setpoint or explicitly selected logged value in K, or ``None``.

        Unlike :attr:`Run.temperature` (which returns ``0.0`` when the key is
        absent and ``NaN`` when explicitly ``None``), this returns ``None``
        whenever no temperature was recorded so a trend point with genuinely
        missing metadata is marked off-axis rather than planted at 0 K.

        Returns
        -------
        float or None
            Temperature in K, or ``None`` when absent.
        """
        value = self.metadata.get("temperature")
        return None if value is None else float(value)

    @property
    def field(self) -> float | None:
        """Applied magnetic field in G (``metadata["field"]``), or ``None`` when absent.

        Returns
        -------
        float or None
            Applied field in G, or ``None`` when absent.
        """
        value = self.metadata.get("field")
        return None if value is None else float(value)

    @property
    def sample_temperature_logged(self) -> float | None:
        """Representative *logged* sample temperature in K, if recorded.

        The explicit selection, or the loader's sample-thermometer reading
        (a ``Temp_Sample`` NXlog or PSI header sensor 1).
        ``metadata["sample_temperature_log_source"]`` names its source.
        Without an explicit selection, :attr:`temperature` is the setpoint.

        Returns
        -------
        float or None
            Logged sample temperature in K, or ``None`` when the file holds no
            usable reading.
        """
        value = self.metadata.get("sample_temperature_logged")
        return None if value is None else float(value)

    @property
    def run_label(self) -> str:
        """Return a user-facing run label.

        For co-added datasets this prefers ``metadata['run_label']`` (for
        example ``"3039 + 3040"``) so UI text does not display internal
        negative combined IDs.

        Returns
        -------
        str
            Display label for this run or combined dataset.
        """
        label = self.metadata.get("run_label")
        if label is not None:
            text = str(label).strip()
            if text:
                return text
        return str(self.run_number)

    def fit_record(self) -> MuonDataset:
        """Return this dataset as a **fit record**: fitted arrays plus provenance, no counts.

        A fit record is what crosses a *process* boundary to be fitted. It
        carries the time/asymmetry/error arrays a fit reads and the run's
        scalar provenance — run number and label, temperature, field, geometry,
        ``metadata`` and ``grouping`` — but not the run's raw detector
        histograms, which no time-domain fit touches and which dominate the
        pickled size of a task payload: a run's counts are of the order of a
        detector count times a bin count, so a record whose fitted arrays are a
        fraction of a megabyte pickles to tens of megabytes while it still
        holds them.

        The copy shares fitted arrays and metadata. Its Run omits histograms
        and period-array caches, and its transient histogram observation is
        removed. Scalar grouping provenance is retained. A curve without a Run
        or histogram observation is returned unchanged.

        Count-domain fitting, β/α calibration and grouped time-domain fitting
        *do* read ``run.histograms``; they must be handed the full record, not
        a fit record.

        Returns
        -------
        MuonDataset
            Lightweight copy retaining fitted arrays and scalar provenance,
            with raw histograms and transient count observations stripped.
        """

        run = self.run
        if run is None and self.histogram_observation is None and self.counting_noise is None:
            return self
        if run is not None:
            run = replace(
                run,
                histograms=[],
                grouping={
                    k: v
                    for k, v in run.grouping.items()
                    if k not in {"period_histograms", "period_reduced", "period_inputs"}
                },
            )
        return replace(self, run=run, histogram_observation=None, counting_noise=None)

    def merge_curve_bins(self, factor: int) -> MuonDataset:
        r"""Merge curve bins by averaging values and propagating counting noise.

        This operation does not re-reduce raw histograms. Use counts-first reduction
        with a BinningSpec when raw histograms are available. The returned
        dataset shares this dataset's Run for provenance; it leaves the source
        arrays untouched. Use :meth:`fit_record` for worker-process transfers.

        Retained counting influences are propagated through the mean, preserving
        known shared acquisition and background-estimator noise. For independent
        inputs without retained noise, the error is sqrt(sum(error²))/factor.
        Unknown correlations cannot be recovered from marginal errors alone.
        Values and errors keep the input fraction or percent scale; timestamps
        are averaged. A factor of one copies the arrays, and a trailing partial
        group is dropped.

        Parameters
        ----------
        factor : int
            Number of adjacent curve bins to merge per output bin (must be
            ``>= 1``).

        Returns
        -------
        MuonDataset
            Rebinned dataset with 1D arrays of shape ``(N // factor,)`` on the
            same time (μs) and asymmetry (``%``) scales.
        """
        from asymmetry.core.transform.rebin import merge_curve_bins

        time, asymmetry, error = merge_curve_bins(self.time, self.asymmetry, self.error, factor)
        noise = None
        if self.counting_noise is not None:
            from asymmetry.core.transform.counting_noise import bin_matrix

            edges = np.arange(len(time) + 1) * factor
            noise = self.counting_noise.transform(bin_matrix(edges, self.n_points, mean=True))
            error = noise.error
        validity = None
        if self.ratio_validity is not None:
            from asymmetry.core.data.ratio_validity import RatioReason

            count = len(time)
            reasons = self.ratio_validity.reasons[: count * factor].reshape(count, factor)
            actual = self.ratio_validity.mathematical_error(self.error)[: count * factor]
            if noise is None:
                error = np.sqrt((actual.reshape(count, factor) ** 2).sum(axis=1)) / factor
            validity = RatioValidity.from_ratio(
                ~np.any(reasons == RatioReason.UNDEFINED, axis=1), error
            )
        return MuonDataset(
            computation_revision=computation.COMPUTATION_REVISION,
            _curve_time_windows=self._curve_time_windows if factor == 1 else (),
            effective_recipe=self.effective_recipe.curve_operation(
                "mean_curve_bins",
                factor=int(factor),
                input_points=self.n_points,
                output_points=len(time),
            )
            if self.effective_recipe is not None
            else None,
            ratio_validity=validity,
            counting_noise=noise,
            time=time,
            asymmetry=asymmetry,
            error=error,
            metadata=dict(self.metadata),
            run=self.run,
        )

    def window_mask(
        self,
        lower: float | None,
        upper: float | None,
        *,
        support_start: float | None = None,
        exact: bool = False,
    ) -> NDArray[np.bool_]:
        """Select bin centres within ``[lower, upper]`` or reconstruct exact support.

        Parameters
        ----------
        lower : float or None
            Inclusive lower bound in the dataset axis unit (μs for time-domain
            datasets, MHz for frequency-domain datasets), or ``None`` for no
            lower bound.
        upper : float or None
            Inclusive upper bound in the dataset axis unit, or ``None`` for no
            upper bound.
        support_start : float or None, optional
            Optional lower support origin in μs used to intersect recorded
            time-window cuts.
        exact : bool, optional
            When ``True``, apply plain ``>= lower`` / ``<= upper`` comparisons
            without recorded time-window intersection.

        Returns
        -------
        numpy.ndarray
            1D boolean mask of shape ``(N,)`` selecting points in the window.
        """
        time = np.asarray(self.time)
        if not exact and self.metadata.get("plot_domain") != "frequency":
            mask = time_window_mask(time, lower, upper, support_start=support_start)
            if support_start is not None:
                windows = (
                    self._curve_time_windows
                    if self.effective_recipe is None
                    else self.effective_recipe.selected_time_windows()
                )
                for bounds in windows:
                    mask &= time_window_mask(time, *bounds, support_start=support_start)
            return mask
        mask = np.ones(self.n_points, dtype=bool)
        if lower is not None:
            mask &= time >= lower
        if upper is not None:
            mask &= time <= upper
        return mask

    def time_range(self, t_min: float | None = None, t_max: float | None = None) -> MuonDataset:
        """Return a copy restricted to the inclusive range ``[t_min, t_max]``.

        Like :meth:`merge_curve_bins`, the copy shares this dataset's
        :class:`~asymmetry.core.data.dataset.Run` and so keeps its raw
        histograms: correct in-process, but a windowed copy pickles no smaller
        than the record it came from. Use :meth:`fit_record` for anything bound
        for a worker process.

        Parameters
        ----------
        t_min : float or None, optional
            Inclusive lower time bound in μs (or ``None`` for no lower bound).
        t_max : float or None, optional
            Inclusive upper time bound in μs (or ``None`` for no upper bound).

        Returns
        -------
        MuonDataset
            Windowed copy containing only bins within ``[t_min, t_max]`` on
            the same time (μs) and asymmetry (``%``) scales.
        """
        mask = self.window_mask(t_min, t_max)
        noise = None
        if self.counting_noise is not None:
            from scipy.sparse import eye

            noise = self.counting_noise.transform(eye(self.n_points, format="csr")[mask])
        return MuonDataset(
            computation_revision=self.computation_revision,
            _curve_time_windows=(*self._curve_time_windows, (t_min, t_max))
            if self.effective_recipe is None
            else (),
            effective_recipe=self.effective_recipe.curve_operation(
                "select_time_centres",
                t_min=t_min,
                t_max=t_max,
                first=int(np.flatnonzero(mask)[0]) if np.any(mask) else 0,
                stop=int(np.flatnonzero(mask)[-1]) + 1 if np.any(mask) else 0,
            )
            if self.effective_recipe is not None
            else None,
            counting_noise=noise,
            time=self.time[mask].copy(),
            asymmetry=self.asymmetry[mask].copy(),
            error=self.error[mask].copy(),
            metadata=dict(self.metadata),
            run=self.run,
            ratio_validity=self.ratio_validity.select(mask)
            if self.ratio_validity is not None
            else None,
            histogram_observation=(
                self.histogram_observation.select(mask)
                if self.histogram_observation is not None
                else None
            ),
        )

    def summary(self) -> str:
        """Format a multi-line human-readable summary of the dataset.

        Returns
        -------
        str
            Summary containing point count, embedded :meth:`Run.summary` (if
            present), time span (μs), and asymmetry range (``%``).
        """
        lines = [f"MuonDataset  ({self.n_points} points)"]
        if self.run:
            lines.append(self.run.summary())
        if self.n_points:
            lines.append(f"  Time range  : {self.time[0]:.4f} – {self.time[-1]:.4f} µs")
            lines.append(f"  Asymmetry   : {self.asymmetry.min():.4f} – {self.asymmetry.max():.4f}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"MuonDataset(n={self.n_points}, run={self.run_number})"
