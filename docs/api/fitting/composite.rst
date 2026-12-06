Composite models
================

.. currentmodule:: asymmetry.core.fitting


.. autoclass:: asymmetry.core.fitting.composite.ComponentDefinition
   :members:
   :show-inheritance:

.. autoclass:: asymmetry.core.fitting.composite.CompositeModel
   :exclude-members: __weakref__, staticMetaObject, missing_component_names
   :members:
   :show-inheritance:

.. note::

   The available time-domain component registry is exposed as
   ``asymmetry.core.fitting.composite.COMPONENTS``.

.. automodule:: asymmetry.core.fitting.diffusion
   :members:

Muon-fluorine models
--------------------

.. automodule:: asymmetry.core.fitting.muon_fluorine.dipolar
   :members:

.. automodule:: asymmetry.core.fitting.muon_fluorine.polarization
   :members:


Fixed time response
-------------------

.. autoclass:: asymmetry.core.fitting.time_response.TimeResponse
   :members:

The optional ``CompositeModel.time_response`` setting round-trips with the
model. :meth:`asymmetry.core.fitting.composite.CompositeModel.with_time_response` creates a new snapshot. See
:ref:`ordinary-time-response` for normalisation, origin, and conditional errors.

Composite
---------

.. py:attribute:: CompositeModel.components
   :module: asymmetry.core.fitting.composite

.. py:attribute:: CompositeModel.param_names
   :module: asymmetry.core.fitting.composite

.. py:attribute:: CompositeModel.fraction_groups
   :module: asymmetry.core.fitting.composite

.. py:attribute:: CompositeModel.missing_component_names
   :module: asymmetry.core.fitting.composite

   Tuple of component names referenced by a loaded expression that are not
   currently registered in ``COMPONENTS``.

Expression tree
---------------

.. autofunction:: asymmetry.core.fitting.expression_tree.build_expression_tree

User functions
--------------

See :doc:`/api/index` for the top-level plugin helpers
:func:`asymmetry.register_component` and :func:`asymmetry.load_user_functions`.

.. py:module:: asymmetry.core.fitting.user_functions

.. autofunction:: asymmetry.core.fitting.user_functions.register_parameter_component

.. autoclass:: asymmetry.core.fitting.user_functions.UserFunctionError
   :no-members:
   :no-special-members:

.. autoclass:: asymmetry.core.fitting.component_tags.PhysicsClass
   :members:

.. autoclass:: asymmetry.core.fitting.component_tags.ParameterKind
   :members:

.. autodata:: asymmetry.core.plugins.USER_FUNCTIONS_DIR
   :no-value:

.. autodata:: asymmetry.core.plugins.ENTRY_POINT_GROUP

.. autoclass:: asymmetry.core.plugins.UserFunctionLoadReport
   :members:

.. autofunction:: asymmetry.core.plugins.last_load_report
