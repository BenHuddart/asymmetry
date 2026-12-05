Instrument geometry
===================

Detector bank layouts, beam/view orientation geometry, numbering templates,
and instrument recognition helpers for the supported spectrometers. See
:doc:`/reference/detector_grouping` for grouping policies and
:doc:`/reference/instruments/index` for the generated instrument definitions.

Layouts and segments
--------------------

.. autoclass:: asymmetry.core.instrument.DetectorSegment
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: asymmetry.core.instrument.BankLayout
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: asymmetry.core.instrument.GroupDefinition
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: asymmetry.core.instrument.PresetGrouping
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: asymmetry.core.instrument.ReferenceArrow
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: asymmetry.core.instrument.InstrumentLayout
   :members:
   :undoc-members:
   :show-inheritance:

Beam projection and numbering
-----------------------------

.. autoclass:: asymmetry.core.instruments.geometry.BeamDirection
   :members:

.. autoclass:: asymmetry.core.instruments.geometry.ViewOrientation
   :members:

.. autoclass:: asymmetry.core.instruments.geometry.BeamProjection
   :members:

.. autofunction:: asymmetry.core.instruments.geometry.project_beam

.. autofunction:: asymmetry.core.instruments.numbering.numbering_template

.. autoclass:: asymmetry.core.instruments.numbering.NumberingSlot
   :members:

Resolution and selection
------------------------

.. autodata:: asymmetry.core.instrument.INSTRUMENT_NAMES
   :no-value:

.. autofunction:: asymmetry.core.instrument.instrument_choices_for

.. autofunction:: asymmetry.core.instrument.get_instrument_layout

.. autofunction:: asymmetry.core.instrument.detect_instrument

.. autofunction:: asymmetry.core.instruments.resolution.resolve_instrument

.. autoclass:: asymmetry.core.instruments.resolution.RecordedInstrumentChoice
   :members: to_dict, from_dict

.. autofunction:: asymmetry.core.instruments.resolution.choice_for_layout

.. autofunction:: asymmetry.core.project.profiles.choose_instrument_for_run
