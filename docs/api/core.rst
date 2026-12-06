Core data structures
====================

.. py:module:: asymmetry.core


.. currentmodule:: asymmetry.core.data

The core data layer carries μSR measurements through the fit and
analysis pipeline. :class:`~asymmetry.core.data.dataset.MuonDataset` is
the working representation — a time axis, an asymmetry, and an
uncertainty, plus a metadata dictionary and a reference back to the
:class:`~asymmetry.core.data.dataset.Run` it was computed from. The
:class:`~asymmetry.core.data.dataset.Run` carries the raw per-detector
:class:`~asymmetry.core.data.dataset.Histogram` records and the
grouping payload (see :doc:`/reference/detector_grouping`) and is
what :func:`asymmetry.core.io.load` returns for raw-histogram files.
The :class:`~asymmetry.core.data.logbook.Logbook` collects multiple
runs into a searchable, tag-filterable run table (see
:doc:`/reference/logbook`). Instrument-geometry layouts and resolution
helpers live in :doc:`instruments`, high-level scripted workflow helpers
live in :doc:`workflow`, and synthetic-run simulation and pull
diagnostics live in :doc:`simulate`.

Dataset
-------

.. autoclass:: asymmetry.core.data.dataset.MuonDataset
   :members:
   :show-inheritance:

.. autoclass:: asymmetry.core.data.dataset.Run
   :members:
   :show-inheritance:

.. autoclass:: asymmetry.core.data.dataset.Histogram
   :members:
   :show-inheritance:

Effective reduction recipe
--------------------------

``MuonDataset.effective_recipe`` records the reduction provenance independently
of the transient ``histogram_observation`` count snapshot. Historical or
unsupported curves carry no captured raw provenance, and serialising a recipe
to JSON does not imply that raw histograms can be replayed or that covariances
can be reconstructed from the JSON alone.

The local recipe view retains source locators while excluding them from
numerical identity; :meth:`~asymmetry.core.data.reduction_recipe.EffectiveReductionRecipe.publishable`
returns a detached disclosure with nested local paths and diagnostic notes
stripped while preserving the same numerical identity. Work-directory and scan
codecs keep the local view, and project result metadata stores captured fit
history separately from recomputed curves. Because a recipe identity describes
how a curve was reduced rather than the exact array contents, a fit-input
digest separately records the sampled values, errors, and support.

.. autoclass:: asymmetry.core.data.reduction_recipe.EffectiveReductionRecipe
   :members: canonical_json, identity, to_dict, from_dict, publishable, scalar_units

Logbook
-------

.. autoclass:: asymmetry.core.data.logbook.LogbookEntry
   :members:
   :show-inheritance:

.. autoclass:: asymmetry.core.data.logbook.Logbook
   :members:
   :show-inheritance:

.. _physical-constants-api:

Physical constants
------------------

.. automodule:: asymmetry.core.utils.constants
   :members:
   :member-order: bysource

Run arithmetic
--------------

:func:`asymmetry.core.data.combine.combine_runs` combines runs with finite
signed ``scales``: the first input uses ``scales[0]`` and each subsequent input
uses ``sign * scales[i]``. Counts combine linearly while independent bin
variances combine with squared coefficients and are stored on
``Histogram.count_variance`` (``NaN`` marks an explicitly unknown bin variance,
which blocks preparation only if that bin is consumed). Zero-weight terms stay
in provenance but are omitted from the numerical domain; non-finite or all-zero
requests and direct self-reuse raise :class:`~asymmetry.core.data.combine.CombineError`.
Corresponding multi-period payloads receive the same coefficients, while mixed
or mismatched period payloads require explicit period selection.

``reduce_combined_run`` prepares each retained acquisition with its own
correction settings and resolved clock, pools them on their common observed
good support, applies shared group background once, and attaches an immutable
counts-first replay snapshot (the raw inspection sum alone does not authorise
reconstruction). Ordinary GUI co-adds remain unit-weighted, and weighted core
:class:`~asymmetry.core.data.dataset.Run` objects are transient in-memory
results. If a saved project definition cannot reproduce its original
coefficients or period selections, it preserves its stored observations or
unavailable status rather than fabricating counts. See
:doc:`/reference/run_arithmetic` for exposure and likelihood eligibility.

Calibration
-----------

.. autodata:: asymmetry.core.data.calibration.WEAK_TF_FIELD_RANGE_GAUSS
   :no-value:

.. autofunction:: asymmetry.core.data.calibration.classify_tf_calibration_run

Run combination
---------------

.. autoclass:: asymmetry.core.data.combine.CombineError
   :no-members:
   :no-special-members:

.. autofunction:: asymmetry.core.data.combine.combine_runs

Ratio validity
--------------

.. autoclass:: asymmetry.core.data.ratio_validity.RatioValidity
   :no-members:
   :no-special-members:

Global fit studies
------------------

.. autoclass:: asymmetry.core.representation.global_fit_study.GlobalFitStudy
   :no-members:
   :no-special-members:

.. autofunction:: asymmetry.core.representation.global_fit_study.compute_group_input_digest

Joint fit records
-----------------

.. autoclass:: asymmetry.core.representation.joint_fit.JointFit
   :no-members:
   :no-special-members:

Fit series
----------

.. autoclass:: asymmetry.core.representation.series.FitSeries
   :no-members:
   :no-special-members:

.. py:attribute:: FitSeries.member_run_numbers
   :module: asymmetry.core.representation.series

   Ordered integer member keys: run numbers or synthetic detector-group keys.

.. py:attribute:: FitSeries.member_source_run
   :module: asymmetry.core.representation.series

   Source acquisition for each member key in a detector-group series.
