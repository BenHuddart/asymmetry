Scriptable workflow façade
==========================

.. py:module:: asymmetry.core.workflow

:mod:`asymmetry.core.workflow` provides the high-level scriptable session API
that backs the :doc:`command-line interface <cli>`. Operations accept typed
inputs, mirror the desktop application's reduction and fitting steps, and
return typed domain objects or result dataclasses (such as
:class:`~asymmetry.core.data.dataset.MuonDataset`,
:class:`~asymmetry.core.transform.integral.FieldScan`, or
:class:`~asymmetry.core.workflow.series.SeriesOutcome`); JSON-serialisable
payloads are produced by dedicated helpers such as
:func:`~asymmetry.core.workflow.integral_scan.field_scan_payload` or each
outcome's ``to_dict()`` method where available.

Calibration and core reduction types
(:class:`~asymmetry.core.workflow.calibration.CalibrationOptions`,
:class:`~asymmetry.core.workflow.calibration_results.CalibrationOutcome`,
:class:`~asymmetry.core.workflow.calibration_results.QuickCalibrationResult`,
:func:`~asymmetry.core.workflow.calibration.calibrate_run`,
:class:`~asymmetry.core.workflow.reduction.ReductionSettings`,
:func:`~asymmetry.core.workflow.reduction.estimate_alpha_for_run`, and
:func:`~asymmetry.core.workflow.reduction.reduce_run`) are documented on
:doc:`fitting/calibration` and re-exported from :mod:`asymmetry.core.workflow`.

Grouping and temperature preparation
------------------------------------

See :ref:`preset-scripting-example` for synthetic loading, preset application,
calibration, and reduction, :doc:`/reference/detector_grouping` for grouping
policy, and :ref:`logged-temperature-selection` for channel, statistic, unit,
and failure semantics.

.. autofunction:: asymmetry.core.workflow.apply_grouping_preset

.. autofunction:: asymmetry.core.workflow.select_logged_temperature

Reduction helpers
-----------------

.. autodata:: asymmetry.core.workflow.reduction.BACKGROUND_MODES

.. autodata:: asymmetry.core.workflow.reduction.DEADTIME_MODES

.. autodata:: asymmetry.core.workflow.reduction.GREEN_MINUS_RED

.. autofunction:: asymmetry.core.workflow.reduction.load_reduction_source

.. autofunction:: asymmetry.core.workflow.reduction.reduction_source

.. autofunction:: asymmetry.core.workflow.reduction.resolve_reduction_grouping

Folder survey
-------------

.. automodule:: asymmetry.core.workflow.survey
   :members: LARMOR_FREQUENCY_TOLERANCE, PRECESSION_SNR_FLOOR, PRECESSION_STATES, ROW_GEOMETRY_SOURCES, AlphaStep, CalibrationCandidate, FolderSurvey, PrecessionEvidence, RunRow, ScanGroup, build_run_row, calibration_verdict, has_file_deadtime, precession_evidence, resolve_row_geometry, run_facility, run_geometry, survey_folder

Model screening
---------------

.. automodule:: asymmetry.core.workflow.screen
   :members: GEOMETRY_SOURCES, ScreenCandidate, ScreenResult, SurveyGeometry, resolve_geometry, screen_run

.. autodata:: asymmetry.core.workflow.screen.SCOPE_PRESETS
   :no-value:

Fit recipes
-----------

.. automodule:: asymmetry.core.workflow.recipe
   :members: FitRecipe, RecipeParameter

Single-run and series fitting
-----------------------------

.. automodule:: asymmetry.core.workflow.series
   :members: ORDER_KEYS, ScanAxis, SeriesBranch, SeriesOutcome, TrendTable, build_trend_table, fit_one, fit_series, group_axis, scan_axis, supplied_axis

Global and batch fitting
------------------------

.. automodule:: asymmetry.core.workflow.global_fit
   :members: BatchOutcome, GlobalFitOutcome, fit_global, fit_global_batch

Trend fitting
-------------

.. automodule:: asymmetry.core.workflow.trend_fit
   :members: TrendFitOutcome, fit_trend, fit_trend_table

Fourier and correlation spectra
-------------------------------

.. automodule:: asymmetry.core.workflow.fourier
   :members: CorrelationSettings, FourierOutcome, FourierSettings, correlation_spectrum, fourier_spectrum

Integral scans
--------------

.. automodule:: asymmetry.core.workflow.integral_scan
   :members: build_integral_scan, field_scan_payload, fit_integral_scan

Work directories
----------------

.. automodule:: asymmetry.core.workflow.workdir
   :members: SCHEMA, WORKDIR_NAME, ReducedEntry, RunSelection, StaleWorkDirError, WorkDir, WorkDirMismatchError, file_fingerprint, instrument_name, reduction_digest
