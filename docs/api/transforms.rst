Data transforms
===============

.. py:module:: asymmetry.core.transform


.. currentmodule:: asymmetry.core.transform

The transform layer is the sequence of operations applied to raw
per-detector histograms before any model fit sees them: deadtime
correction
(:mod:`~asymmetry.core.transform.deadtime`), background subtraction
(:mod:`~asymmetry.core.transform.background`), grouping into forward
and backward detector sums
(:func:`~asymmetry.core.transform.grouping.align_forward_backward`),
asymmetry calculation with the chosen :math:`\alpha` calibration constant
(:func:`~asymmetry.core.transform.asymmetry.compute_asymmetry`,
:func:`~asymmetry.core.transform.asymmetry.estimate_alpha`), and
count binning before the asymmetry ratio is formed
(:class:`~asymmetry.core.transform.rebin.BinningSpec`). The order is fixed:
deadtime → grouping → background → count binning → asymmetry. The user-facing
documentation of these steps and of Asymmetry's conventions (alpha
applied to the backward group; Mantid-style uncertainty handling at
zero denominator) is in :doc:`/reference/data_processing`.

Validated grouped counts
------------------------

:func:`~asymmetry.core.transform.grouping.align_forward_backward` aligns the
selected detectors and records their shifts and terminal crop in an
:class:`~asymmetry.core.transform.fb_counts.AlignmentCrop`.
:func:`~asymmetry.core.transform.reduce.corrected_grouped_counts` returns a
:class:`~asymmetry.core.transform.fb_counts.ForwardBackwardCounts` containing
both groups, their independent variances and shared components, an inclusive
:class:`~asymmetry.core.transform.fb_counts.BinWindow`, and the time grid.
Count arrays are owned, read-only snapshots. Background provenance records
constant levels; exported standard errors derive from the shared components.

.. automodule:: asymmetry.core.transform.fb_counts
   :members: BinWindow, GroupCounts, SharedComponent, AlignmentCrop, ForwardBackwardCounts, good_window, linear_combination_variance

.. code-block:: python

   from asymmetry.core.transform.rebin import binning_spec

   counts = corrected_grouped_counts(
       histograms=run.histograms, grouping=run.grouping,
       forward_idx=[0], backward_idx=[1],
       use_deadtime=False, deadtime_mode="off", use_background=False,
   )
   time, asymmetry, error = binned_fb_asymmetry(
       counts, binning=binning_spec(run.grouping), alpha=1.0,
   )

``time`` is in μs; ``asymmetry`` and ``error`` are fractions. The good-bin
window is selected before binning, and counts are summed before forming the
ratio. See :doc:`/reference/data_reduction/binning` for rejection messages.

Authored correction requests use ``deadtime_mode`` with ``"off"``,
``"from_file"``, ``"manual"``, or ``"estimate"``; the documented ``"file"``
input spelling is also accepted. ``deadtime_method`` records estimator or table
provenance and does not select the request. Authored coefficients require an
explicit request mode. File-table lookup retains acquired coefficient origin
separately from an authored calibration. Authored tables use ``dead_time_us``;
fixed background pairs use ``background_fixed_values``. Unsupported authored
aliases raise a contextual error. Released project spellings are interpreted by
project persistence before reduction, without changing correction mathematics.

Asymmetry calculation
---------------------

.. automodule:: asymmetry.core.transform.asymmetry
   :members:

Grouping
--------

.. automodule:: asymmetry.core.transform.grouping
   :members:

t0 determination and timing
---------------------------

.. automodule:: asymmetry.core.transform.t0
   :members: T0_TOLERANCE_BINS, EFFECTIVE_DETECTOR_T0_KEY, detector_t0_overrides, effective_detector_t0_bins, good_window_for_groups, run_t0_time_us, t0_reference_index, selected_t0_reference, common_t0_time_us, t0_stamp_residual_us, T0Estimate, RunT0Search, detector_t0_shifts, shift_statistics, source_is_pulsed, find_t0, find_t0_for_run, selected_t0_diagnostics, acquired_t0_sources, effective_t0_sources, require_selected_timing, resolve_selected_timing, tolerance_bins, T0Assessment, selected_pulse_peak, assess_t0, timing_requires_source

Background
----------

.. automodule:: asymmetry.core.transform.background
   :members:

Deadtime
--------

.. automodule:: asymmetry.core.transform.deadtime
   :members:

Rebinning
---------

Replay a selected histogram observation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The toolbar and scripts share
:func:`~asymmetry.core.transform.preparation.prepare_histogram_asymmetry`.
The caller supplies the selected run and resolves any live reference acquisition
before calling. The operation reads the run's grouping, preserves its base
binning, and merges complete output bins before forming the percent asymmetry.
It returns correction outcomes for each requested observation as well as the
arrays. G+R is one pooled prepared-count observation with group background once;
G−R differences separately reduced sets on common native support. Both use
one explicitly selected α/β. Final ratio usability follows the requested statistic.

``integrate_run`` honours Red, Green, pooled G+R, and G−R with retained
counting responses for both existing native-bin estimators. Extracted sets and mapped originals use the same
count preparation; held inspection clocks do not override acquired timing.

This synchronous operation consumes complete selected good-bin support. It does
not recover the provenance or selected membership of an existing processed curve.
Interactive callers retain worker, cancellation, and cache ownership; process
workers that only fit the resulting arrays can use
:meth:`~asymmetry.core.data.dataset.MuonDataset.fit_record` afterwards.

Known reduction producers attach a transient ``HistogramObservation`` to a
dataset. ``prepare_wizard_dataset`` composes complete-group merges with its
recorded selections; ``time_range`` retains crop membership. Capture owns read-only
copies of sample, held-period, and reference counts and supplied variances,
deduplicating repeated uses of the same array within that capture. Settings and
timing are copied too. Later writes through the caller's arrays or their aliases
do not alter the captured values or identity; the caller's arrays remain usable.
A fresh explicit capture uses the edited values and identifies that observation.
Unknown custom or historical curves have no such context and use independent means. Explicit
``merge_curve_bins`` drops histogram replay context. ``fit_record`` strips the
context and period arrays before candidate process fan-out. No recipe is inferred
from an attached Run or a median time step. Simulation reductions record the actual uncorrected settings and selected
period policies, including an implicit acquired-window policy when used.

.. automodule:: asymmetry.core.transform.preparation
   :members: prepare_histogram_asymmetry, histogram_observation, prepare_wizard_dataset, HistogramObservation

.. automodule:: asymmetry.core.transform.rebin
   :members:

Integrated observation status
-----------------------------

:func:`~asymmetry.core.transform.integral.reduce_period_integral` carries a
``ScalarObservation`` alongside value, mathematical error, and correction
outcomes. Its ``reason`` uses ``RatioReason``; ``report`` is an
``ObservationReport`` of the requested scalar or native mean support.
``reduce_integral_run`` retains the same status. Curve-only means have
``corrections=None`` (an empty correction map for the period coordinator).

The tuple convenience APIs ``integrate_asymmetry``, ``integrate_curve``, and
``integrate_run`` return mathematical errors: undefined count ratios give
``(nan, nan)``, and defined zero-variance ratios retain their value with zero
error. A mean with no usable observations raises ``ValueError``. Use the typed
coordinator for omission reports; never assign Gaussian weight to a defined
value solely because it can be displayed.

``FieldScan.observations`` retains per-point status. ``correlated_pairs`` records
pairs of point indices with known unsupported nonzero cross-point counting covariance, without serialising
large sparse response operators. ``FieldScan.select`` preserves these facts
through crops/reordering. The scan fit adapters apply one usable-observation
policy before seeding and weighting; legacy inputs retain their recorded
independent-source assumption. See :doc:`/reference/alc_mode` for the mathematics
and :doc:`/explanation/comparison` for reference-program qualifications.

Workflow integral scans ordered by run number retain source-run coordinates in
their effective recipe and JSON payload. Point recipes retain their selected
acquired periods independently of those displayed coordinates.


Condition-scan derivatives
--------------------------

.. autofunction:: asymmetry.core.transform.integral.differentiate_scan

Derivatives retain ``FieldScan.units`` as their asymmetry scale per selected
axis unit. They carry no new scalar-ratio classification. Independent source
pairs supply marginal errors; known dependent adjacent pairs have NaN error,
serialized as null. The original scan retains source classifications and
positional ``correlated_pairs``. Derivative identity survives ``select`` and
workflow payload restoration. The shared fit-input boundary rejects derivative
scans: fit original observations, since adjacent differences share inputs.

Corrections
-----------

.. autoclass:: asymmetry.core.transform.corrections.CorrectionOutcomes
   :members:

.. autoexception:: asymmetry.core.transform.corrections.CorrectionUnavailableError
   :no-members:
   :no-special-members:

Integral scans
--------------

.. autoclass:: asymmetry.core.transform.integral.IntegralReduction
   :no-members:
   :no-special-members:

.. autoclass:: asymmetry.core.transform.integral.FieldScan
   :no-members:
   :no-special-members:

.. autoclass:: asymmetry.core.transform.integral.FieldScanPoint
   :no-members:
   :no-special-members:

.. autofunction:: asymmetry.core.transform.integral.build_field_scan

.. autofunction:: asymmetry.core.transform.integral.integrate_asymmetry

.. autofunction:: asymmetry.core.transform.integral.integrate_curve

.. autofunction:: asymmetry.core.transform.integral.integrate_run

.. autofunction:: asymmetry.core.transform.integral.reduce_period_integral

Vector projections
------------------

.. autofunction:: asymmetry.core.transform.projections.reduce_selected_projections

Count reduction
---------------

.. autoclass:: asymmetry.core.transform.reduce.GroupedAsymmetryReduction
   :members:

.. autoclass:: asymmetry.core.transform.reduce.PeriodAsymmetryReduction
   :members:

.. autofunction:: asymmetry.core.transform.reduce.corrected_grouped_counts

.. autofunction:: asymmetry.core.transform.reduce.reduce_grouped_asymmetry

.. autofunction:: asymmetry.core.transform.reduce.reduce_period_asymmetry

Rotating-frame provenance
-------------------------

.. autoclass:: asymmetry.core.transform.rotating_frame.RotatingFrame
   :no-members:
   :no-special-members:

.. automethod:: asymmetry.core.transform.rotating_frame.RotatingFrame.typed_frequency

.. automethod:: asymmetry.core.transform.rotating_frame.RotatingFrame.with_values

.. automethod:: asymmetry.core.transform.rotating_frame.RotatingFrame.with_baseline

Rotating reference frames
-------------------------

.. autoclass:: asymmetry.core.transform.rrf.RRFCurve
   :members:

.. autofunction:: asymmetry.core.transform.rrf.rrf_demodulate

.. autofunction:: asymmetry.core.transform.rrf.rrf_demodulate_values

.. autofunction:: asymmetry.core.transform.rrf.default_bandwidth_mhz

Units
-----

.. py:module:: asymmetry.core.transform.units

.. autodata:: asymmetry.core.transform.units.ASYMMETRY_FRACTION
   :no-value:

.. autodata:: asymmetry.core.transform.units.ASYMMETRY_PERCENT
   :no-value:

.. autoclass:: asymmetry.core.transform.units.AsymmetryUnit
   :no-members:
   :no-special-members:

.. autofunction:: asymmetry.core.transform.units.convert_asymmetry

.. autofunction:: asymmetry.core.transform.units.to_fraction

.. autofunction:: asymmetry.core.transform.units.to_percent

.. py:attribute:: AsymmetryUnit.FRACTION
   :module: asymmetry.core.transform.units

.. py:attribute:: AsymmetryUnit.PERCENT
   :module: asymmetry.core.transform.units
