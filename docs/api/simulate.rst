Simulation
==========

Synthetic-run generation and statistics degradation (see
:doc:`/reference/simulation`): Poisson draws of expected per-detector
counts from an instrument template — a loaded run or a built-in idealised
instrument — exact binomial thinning of measured runs, per-group amplitude
and phase simulation, and the promoted screenshot-archetype builders.

.. automodule:: asymmetry.core.simulate
   :members:
   :exclude-members: BUILTIN_TEMPLATES

.. autodata:: asymmetry.core.simulate.BUILTIN_TEMPLATES
   :no-value:

Archetype presets
-----------------

One-click textbook archetypes (generic Kubo–Toyabe, EuO T-scan, F-μ-F, YBCO)
that generate badged synthetic runs through the simulate pipeline.

.. automodule:: asymmetry.core.simulate_presets
   :members:
   :exclude-members: ARCHETYPE_PRESETS

.. autodata:: asymmetry.core.simulate_presets.ARCHETYPE_PRESETS
   :no-value:

Pull-distribution diagnostic
----------------------------

Simulate and refit under an explicit ideal-count experiment, retaining seeds,
outcomes, source/synthetic recipes, and descriptive usable-subset pulls.

.. automodule:: asymmetry.core.pull_diagnostic
   :members:
   :exclude-members: PullRequest, make_pull_request, pull_model_unavailable_reason

.. automodule:: asymmetry.core.pull_request
   :members: PullRequest, make_pull_request, pull_model_unavailable_reason

.. automodule:: asymmetry.core.pull_refit
   :members: EngineRefit, PullFitInput
