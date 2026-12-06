Fourier analysis
================

.. py:module:: asymmetry.core.fourier

.. py:module:: asymmetry.core.maxent


.. currentmodule:: asymmetry.core.fourier

The Fourier subsystem exposes :mod:`asymmetry.core.fourier.fft` for
direct FFT-based spectra of any time-domain dataset *or* bare
``(t, A, σ)`` triple (using the WiMDA-compatible filter / apodisation
model documented in :doc:`/reference/fourier_analysis`),
:mod:`asymmetry.core.fourier.spectrum` for grouped-count average spectra,
:mod:`asymmetry.core.fourier.conditioning` for pulse compensation,
sigma-clipped baseline removal, and unit-area normalisation,
:mod:`asymmetry.core.fourier.burg` for Burg maximum-entropy / AR spectra,
:mod:`asymmetry.core.fourier.moments` for spectral moments,
:mod:`asymmetry.core.fourier.units` for MHz / Gauss / Tesla and ppm shift
conversions, :mod:`asymmetry.core.fourier.window` for windowing and filter
primitives, and :mod:`asymmetry.core.fourier.apodisation` for the
matched-filter suggester and early-signal guard. Full grouped-count
maximum-entropy reconstruction lives in :mod:`asymmetry.core.maxent`.

FFT
---

.. automodule:: asymmetry.core.fourier.fft
   :members:

Grouped average spectra
-----------------------

``GroupSpectrumConfig(pulse_compensation=False)`` leaves pulse settings unused.
Active compensation requires an explicit finite positive ``pulse_half_width_us``
(parabolic support half-width). ``pulse_n_pulses=0`` is the explicit identity;
``1`` consumes width only, and ``2`` also consumes a finite nonnegative
``pulse_separation_us``. No width is inferred from arbitrary run metadata.
Invalid consumed inputs raise :class:`~asymmetry.core.maxent.pulse.PulseRequestError`.
MaxEnt uses ``pulse_mode="ignore"``, ``"single"``, or ``"double"`` with the same
response. Applied result metadata retain the consumed settings and convention.

:func:`~asymmetry.core.fourier.spectrum.compute_average_group_spectrum`
resolves canonical display semantics before conditioning: amplitudes and
existing standard errors receive ``g = 1/R``; Power and its standard errors
receive ``g**2``. Phase angles receive no gain. The amplitude limit
``pulse_max_gain`` defaults to 25, so Power can receive up to 625. The first
positive frequency with ``R < 1/pulse_max_gain`` and all following bins are
omitted from the returned dataset, including its companion ``fourier_imag``
channel. Baseline estimation and unit-area normalisation use retained support.

.. automodule:: asymmetry.core.fourier.spectrum
   :members: UNIT_AREA_YLABEL, GroupSpectrumConfig, compute_average_group_spectrum, config_differences, fourier_display_ylabel, fourier_grouping_digest, precompute_group_fourier_inputs, reference_field_gauss

Spectrum conditioning
---------------------

Direct :func:`~asymmetry.core.fourier.conditioning.apply_spectrum_conditioning`
calls accept ``quantity="amplitude"`` (default), ``"power"``, or ``"angle"``;
unknown quantity tokens raise ``ValueError`` at this public input boundary.
Limits below unity or NaN retain the unity amplitude limit, which applied
metadata report. Ignore leaves that limit unused (recorded as ``None``). This
lower-level result preserves array shape, marking pulse-removed values and
errors as NaN and exposing the amplitude ``gain`` (zero for removed support).
Errors remain conditional on the supplied response and existing estimator; no
response uncertainty is added.

.. automodule:: asymmetry.core.fourier.conditioning
   :members: BASELINE_MODES, sigma_clip_baseline, pulse_compensation_gain, UnitAreaResult, unit_area_normalise, ConditioningResult, apply_spectrum_conditioning

Automatic phase estimation
--------------------------

The :class:`~asymmetry.core.fourier.spectrum.GroupSpectrumConfig` recipe
identifier ``phaseOptReal`` selects the GUI's **Auto Phase** display. Direct
estimators use the typed acquisition and result objects below.

.. automodule:: asymmetry.core.fourier.phase_fit
   :members: PhaseAcquisition, PhaseFitConfig, PhaseEstimate, PhaseRejection, PhaseFitCancelled, PhaseFitRejectedError, fit_fft_phase

Apodisation
-----------

.. automodule:: asymmetry.core.fourier.apodisation
   :members:

Windowing
---------

.. automodule:: asymmetry.core.fourier.window
   :members:

Burg autoregressive spectra
---------------------------

.. automodule:: asymmetry.core.fourier.burg
   :members: DEFAULT_ORDER_RANGE, burg_coefficients, ar_power_spectrum, fpe_order_scan, burg_spectrum

Spectral moments
----------------

.. automodule:: asymmetry.core.fourier.moments
   :members: UNCERTAINTY_METHODS, MomentsCancelledError, SpectrumMoments, spectrum_moments, moments_trend_row

Frequency and field units
-------------------------

.. automodule:: asymmetry.core.fourier.units
   :members: FieldUnit, mhz_to_gauss, gauss_to_mhz, mhz_to_tesla, tesla_to_mhz, gauss_to_tesla, tesla_to_gauss, convert, axis_label, PPM_SCALE, shift_from_reference, relative_shift_ppm, shift_axis_label, relative_shift_axis_label, frequency_resolution_mhz

Internal diagnostic observations
--------------------------------

These Qt-free helpers preserve uniform curves or prepare fixed native count
bins over a captured nonuniform observation's retained native support. They do
not change the fitted observation or the direct FFT sampling requirements.

.. automodule:: asymmetry.core.fourier.diagnostic
   :members: DiagnosticObservation, prepare_diagnostic_observation

Maximum entropy (compatibility wrapper)
---------------------------------------

.. warning::

   Two functions are named ``maxent``:

   * :func:`asymmetry.core.fourier.maxent.maxent` (below) is a thin
     compatibility wrapper that takes ``(dataset, n_freq=512, f_max=None)``
     and returns a bare ``(frequencies_mhz, spectrum)`` tuple.
   * :func:`asymmetry.core.maxent.engine.maxent` (in the next section, also
     re-exported as ``asymmetry.core.maxent.maxent``) is the full grouped-count
     MaxEnt engine accepting :class:`~asymmetry.core.maxent.engine.MaxEntConfig`
     and returning :class:`~asymmetry.core.maxent.engine.MaxEntResult` with
     diagnostics, reconstructed group signals, and provenance.

   Prefer :func:`asymmetry.core.maxent.engine.maxent` (or
   :func:`asymmetry.core.maxent.engine.maxent_from_counts`) for new code.

.. automodule:: asymmetry.core.fourier.maxent
   :members: maxent

Maximum entropy engine
----------------------

.. autoclass:: asymmetry.core.maxent.engine.MaxEntConfig
   :members:

.. autoclass:: asymmetry.core.maxent.engine.MaxEntInput
   :members:

.. autoclass:: asymmetry.core.maxent.engine.MaxEntResult
   :members:

.. autoclass:: asymmetry.core.maxent.engine.MaxEntDiagnostics
   :members:

.. autoclass:: asymmetry.core.maxent.engine.MaxEntGroupInput
   :members:

.. autoclass:: asymmetry.core.maxent.engine.MaxEntState
   :members:

.. autoclass:: asymmetry.core.maxent.engine.MaxEntWorkloadEstimate
   :members:

.. autoclass:: asymmetry.core.maxent.engine.ReconstructedGroup
   :members:

.. autoclass:: asymmetry.core.maxent.engine.MaxEntCancelledError
   :no-members:
   :no-special-members:

.. autofunction:: asymmetry.core.maxent.engine.maxent

.. autofunction:: asymmetry.core.maxent.engine.maxent_from_counts

.. autofunction:: asymmetry.core.maxent.engine.run_cycles

.. autofunction:: asymmetry.core.maxent.engine.build_maxent_input

.. autofunction:: asymmetry.core.maxent.engine.build_maxent_input_from_counts

.. autofunction:: asymmetry.core.maxent.engine.initialize_state

.. autofunction:: asymmetry.core.maxent.engine.default_n_spectrum_points

.. autofunction:: asymmetry.core.maxent.engine.estimate_maxent_workload

.. autofunction:: asymmetry.core.maxent.engine.resolve_maxent_auto_steering

.. autofunction:: asymmetry.core.maxent.engine.reconstruct_group_signals

.. autofunction:: asymmetry.core.maxent.engine.opus

.. autofunction:: asymmetry.core.maxent.engine.tropus

MaxEnt pulse, backend, background, and export helpers
-----------------------------------------------------

.. automodule:: asymmetry.core.maxent.pulse
   :members: PULSE_MODES, PulseRequestError, pulse_amplitude_phase, pulse_response

.. automodule:: asymmetry.core.maxent.backend
   :members: MaxEntBackendError, ProjectionBackend, resolve_backend

.. automodule:: asymmetry.core.maxent.specbg
   :members: apply_maxent_specbg, subtract_zero_frequency

.. automodule:: asymmetry.core.maxent.export
   :members: run_log_text, spectrum_to_text
