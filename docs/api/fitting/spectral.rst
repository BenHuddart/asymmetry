Frequency-domain helpers
========================

.. currentmodule:: asymmetry.core.fitting


.. automodule:: asymmetry.core.fitting.spectral
   :members:

Field scan
----------

For baseline fitting see
:func:`~asymmetry.core.fitting.field_scan.fit_scan_baseline` on
:doc:`parameter_models`.

.. autofunction:: asymmetry.core.fitting.field_scan.fit_rf_resonance

.. autofunction:: asymmetry.core.fitting.field_scan.fit_scan_model

.. autofunction:: asymmetry.core.fitting.field_scan.rf_resonance_seeds

.. py:data:: RF_RESONANCE_COMPONENT
   :module: asymmetry.core.fitting.field_scan

Rrf offset
----------

.. autofunction:: asymmetry.core.fitting.rrf_offset.apply_rrf_offsets

.. autofunction:: asymmetry.core.fitting.rrf_offset.rrf_frequency_offsets

.. autofunction:: asymmetry.core.fitting.rrf_offset.rrf_offset_model

.. autofunction:: asymmetry.core.fitting.rrf_offset.offset_model_function

Spectral window
---------------

.. autofunction:: asymmetry.core.fitting.spectral_window.effective_analysis_window
