Grouped time-domain fitting
===========================

.. image:: /_generated/screenshots/grouped_fit_ybco_knight.png
   :alt: MultiGroupFitWindow on YBCO TF above Tc, Individual Groups domain, 4 detector groups
   :width: 100%

*Grouped time-domain Knight-shift workflow on a synthetic YBa₂Cu₃O₇₋δ*
*run in the normal state (T = 100 K, B = 200 G). The central plot is in*
*the* **Individual Groups** *domain so the lifetime-corrected counts*
*N_d(t)·exp(t/τ_μ) for each of the four detectors are shown as separate*
*subplots (zoomed to the first 1.5 μs so the ~2.72 MHz precession*
*resolves), and the fit dock has auto-engaged the* **Multi-Group Fit**
*window. The grouped fit of the damped-precession polarisation model*
``cos(gamma_mu*field*t + phase) * exp(-Lambda*t)`` *has*
*completed using* **Gaussian √N** *weighting, and each subplot*
*carries its fitted count curve. Per-group N₀, background, amplitude and*
*phase fit as local nuisance parameters while the field magnitude and*
*damping are shared — the canonical workflow for extracting the muon*
*Knight shift in the normal state of a superconductor* (Sonier, Rev. Mod.
Phys. **72**, 769 (2000)).

Grouped time-domain fitting is the right tool whenever the physically
meaningful quantity you are extracting depends on detector geometry, and
collapsing the raw counts onto a single forward/backward asymmetry would
average that geometry away. The canonical use is a paramagnetic
Knight-shift measurement, where a ppm-precision TF frequency shift is
recovered by sharing the Larmor frequency across every detector group
while letting per-group amplitudes and phases fit locally (Sonier,
Rev. Mod. Phys. **72**, 769 (2000)). Vortex-state second-moment analyses
benefit from the same machinery — per-group :math:`\sigma` values
expose calibration drifts in the vortex-lattice signal that a single
asymmetry would hide — and any time a shared-physics fit returns
inconsistent results across groups, the diagnosis is almost always a
calibration problem (alpha mismatch, per-detector time-zero drift) rather
than a model problem. For ordinary F-B asymmetry fits with no
geometry-sensitive observable, the regular single-fit panel is faster and
imposes no grouped overhead. For a full worked example on a rotated single
crystal, see :doc:`/workflows/knight_shift_angle`.

.. _grouped-count-model:

What this mode fits
-------------------

Grouped time-domain mode works on the detector groups defined in the
**Grouping** dialog for the active dataset. For each included group,
Asymmetry builds a lifetime-corrected grouped count trace of the form

.. math::

   N_{\mathrm{corr}}(t) = N(t) e^{t / \tau_\mu}

where :math:`\tau_\mu` is the fixed physical muon lifetime.

The fitted count-domain model is

.. math::

   N_{\mathrm{model}}(t) = N_0\left[1 + A\,P(t)\right] + B e^{t / \tau_\mu}

where:

* :math:`P(t)` is the shared physical polarisation function from the chosen fit function. For a :class:`~asymmetry.core.fitting.composite.CompositeModel`, :func:`~asymmetry.core.fitting.grouped_time_domain.validate_grouped_model_contract` requires each physics component amplitude fixed to ``1.0`` and physics backgrounds fixed to ``0.0`` so the per-group nuisance block owns the overall count scale and background (this fixes component scales rather than normalising an additive sum to :math:`P(0) = 1`)
* :math:`N_0` is the group normalisation
* :math:`A` (nuisance parameter ``amplitude``) is a **dimensionless scale factor** on :math:`P(t)` (matching the initial asymmetry fraction — for example ``0.2`` for 20% — when :math:`P(0) = 1`), not percent
* :math:`B` is the group background term
* the optional group ``relative_phase`` is added onto the model ``phase`` parameter when the model supports phase

The shared count-input boundary rejects active **Background run** subtraction,
including for Gaussian fits of lifetime-corrected traces. It reports
"reference-run subtraction is unsupported for grouped/raw count fitting."
Disable background correction or choose a non-reference mode to fit full
counts with the model's background term; inactive reference declarations remain
harmless. Loading a reference cannot enable subtraction in this workflow.
See :doc:`count_domain_fitting` for the complete diagnostic and
:doc:`data_reduction/backgrounds` for reference-subtracted asymmetry and additive
physical sample/holder models. The **Individual Groups** display shares this
count-input restriction. With an active reference request, **Individual Groups**
and **Raw Counts** replace the plot with the diagnostic and its supported
alternatives. No reference setting is changed; disabling the correction restores
the count traces. Grouped Fourier/MaxEnt reference preparation is a
separate supported workflow.

.. image:: /_generated/screenshots/count_reference_display.png
   :alt: Raw Counts displays the unsupported-reference diagnostic and alternatives instead of stale or fallback traces.
   :width: 100%

Current GUI workflow
--------------------

Single-run grouped fit
~~~~~~~~~~~~~~~~~~~~~~

1. Open a raw dataset in **FB Asymmetry**.
2. Configure detector groups in **Grouping**.
3. Select the dataset you want to fit.
4. In the central workspace, switch to **Individual Groups**.
5. Launch **Fit** — the fit dock switches to the **Multi-Group Fit** window.
6. Ensure the **Single** tab is selected.
7. Adjust the fit function with **Edit…** if needed.
8. Configure the two parameter blocks described below.
9. Click **Run grouped fit**.

The grouped plot view shows stacked lifetime-corrected grouped traces for the
active dataset. Switching back to the **FB Asymmetry** tab restores the regular
fit dock content. After the fit completes, each subplot receives its fitted
grouped count curve, and the result is saved as a ``FitSeries`` entry for
parameter trending.

Multi-run grouped batch fit
~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. Select two or more runs in the Data Browser.
2. Switch to **Individual Groups** in the central workspace.
3. Launch **Fit** — the **Batch** tab in the Multi-Group Fit window accepts a
   multi-run member list fed from the current selection.
4. Adjust the fit function and classify physics parameters (see below).
5. Click **Run grouped fit**.

The Batch tab fits each run's detector groups with the same polarisation model
and records the results as a single ``FitSeries``, making parameter
trending available across the run series. Individual runs' results can be
piped back to the **Single** tab for inspection.

The **Grouping** dialog now includes an **Include** checkbox per group. Only
checked groups appear in the **Individual Groups** viewer and in grouped
time-domain fitting. At least two groups must remain included for grouped
plotting and grouped fitting to stay available.

Parameter blocks
----------------

The grouped GUI mode separates parameters into two blocks.

Per-group (nuisance) parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These nuisance parameters are attached to each detector group and are
always estimated **independently per (run, group)**:

* ``N0``
* ``background``
* ``amplitude``
* ``relative_phase``

They do not appear in the physics-role table and are not trended.

Physics (fit-function) parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These are the parameters of the selected composite polarisation function.
Each can be classified as:

* **Global**: one shared value across all runs in the batch (cross-run shared)
* **Local**: one fitted value per run, shared across that run's detector groups
* **Fixed**: held constant at the table value

A fit is called a **global grouped fit** when at least one physics parameter
carries the **Global** role; otherwise it is a **batch grouped fit** (N
independent per-run fits recorded together). The relationship is derived
automatically from the parameter-role table — there is no separate scope
selector.

Mixed **Global** and **Local** physics roles are supported directly: any
physics parameter marked **Global** is shared across all runs and groups, while
any physics parameter marked **Local** is shared across each run's detector
groups but fitted independently per run (passed to
:func:`~asymmetry.core.fitting.grouped_time_domain.fit_grouped_series` via
``cross_run_local_params``). For large mixed fits, the engine can engage
alternating block minimisation (``block_separable=True``) so run-local
parameters and shared parameters scale linearly with run count.

Interaction with existing plot controls
---------------------------------------

Grouped time-domain mode follows the same GUI data-preparation conventions as
the existing fit path where practical:

* grouping definitions come from the active dataset's **Grouping** payload
* detector deadtime correction is applied to the requested cohort before summation
  when the grouping payload has it enabled
* grouped detector traces resolve the grouping's timing and good-window
  policies (or translate explicit scalar good-bin limits from the declared
  time-zero bin) on the selected cohort's aligned support, and apply the
  authored fixed bunching factor
* the active fit range still decides which part of the active dataset is sent to the grouped fitter

The toolbar stays available while **Individual groups** prepares a large run.
The plot shows **Preparing individual groups for run …** during preparation.
Choose another view to leave the grouped plot and show the new representation.
**Run grouped fit** and **Preview** prepare the counts within the fit range
and check the full traces used for the fit output. They display
**Preparing grouped fit observations…** during this step. Choose **Cancel**
to stop preparation. The first preparation fills empty per-group initial
values. Use **Reset to Estimates** in the per-group parameter section to
estimate them again.

**Raw counts** plots counts for each detector group, and **Individual groups**
plots lifetime-corrected counts. **Bunch:** combines the grouping's fixed bins
once for the display. The plotted points and export tables use the same bin
centres, summed counts and propagated errors. **Individual groups** scales
both the sums and errors by :math:`e^{t/\tau_\mu}` at each bin centre.
Fit previews and completed fit overlays follow the displayed binning. When
the display combines fitted bins, the overlay linearly interpolates the drawn
fit curve at their centres, sums the values on the raw count scale, and
applies the lifetime correction at the displayed centre. The **Bunch:**
control changes the plotted and exported overlay independently of the grouped
fit's input bins. A fit overlay covers a merged bin when the curve covers all
contributing fitted-bin centres.

.. image:: /_generated/screenshots/grouped_count_bunching.png
   :alt: Raw counts subplots for two detector groups at toolbar Bunch 2.
   :width: 100%

The grouped fit uses the active fit-range restricted dataset. Required native
bins follow merged-bin centres and fit exclusions, together with active
background dependencies.
If packing, time limits, or exclusions leave no complete fit bin, preparation
reports ``Grouped time-domain fitting produced fewer than two usable groups``
before unused corrections. Choose a smaller factor or a wider window; raw
inspection and the saved request remain available. See
:doc:`count_domain_fitting` for the shared input contract.

Missing required File coefficients leave the whole joint fit cohort uncorrected;
unused missing entries and inverse poles outside the required union do not
block it. Applied correction retains measured or supplied variance and original
detector/coefficient ordinals. See :ref:`comparison-deadtime-scope` for the
reference-program preparation differences.

.. _grouped-cross-run-global-api:

Cross-run global fits from the API
----------------------------------

Sharing fit-function (physics) parameters across **several runs** — for example
a global Keren fit that shares :math:`\Delta` and :math:`\nu` across a set of LF
fields measured at one temperature — is done programmatically with
:func:`~asymmetry.core.fitting.grouped_time_domain.fit_grouped_series`. This is
the count-domain path: Poisson fits take raw grouped **counts**, while
Gaussian fits may use lifetime-corrected counts. The raw expectation is the
model documented above multiplied by :math:`e^{-t/\tau_\mu}`. The API does
not fit ``.asymmetry`` arrays.

Build Poisson inputs for :func:`~asymmetry.core.fitting.grouped_time_domain.fit_grouped_time_domain`
and :func:`~asymmetry.core.fitting.grouped_time_domain.fit_grouped_series` with
``build_grouped_time_domain_groups(..., lifetime_corrected=False)``: both
functions default to ``cost="poisson"``, which rejects ``lifetime_corrected=True``
groups (the builder's default) with ``FitInputError``. Pass ``cost="gaussian"``
when fitting the builder's default ``lifetime_corrected=True`` traces. The
fitter never reconstructs raw counts by inverting a lifetime correction.
Composite models must satisfy
:func:`~asymmetry.core.fitting.grouped_time_domain.validate_grouped_model_contract`
(each physics component amplitude fixed to ``1.0`` and physics backgrounds fixed
to ``0.0``, rather than enforcing overall normalisation on additive sums), with
per-group ``amplitude`` seeded as a dimensionless scale factor on :math:`P(t)`
(the initial asymmetry fraction when :math:`P(0) = 1`). Poisson inputs
reject applied deadtime correction; use the raw-count DT₀ model or Gaussian
weighting as described in :doc:`count_domain_fitting`. Invalid Gaussian errors
use the shared :doc:`fitting` input requirements. Result cards and completion
logs name **Poisson deviance/ν** or **χ²/ν** from the recorded objective. Sparse
Poisson fits retain their statistic without a χ² quality verdict; see
:doc:`assessing_a_fit`.

The ``relationship`` argument selects the sharing mode. The valid values are
``GROUPED_SERIES_RELATIONSHIPS`` — ``("individual", "batch", "global")``:

* ``"individual"`` / ``"batch"`` — one independent grouped fit per run (recorded
  together for trending).
* ``"global"`` — shares the **physics** (fit-function) parameters in
  ``global_params`` across *all* runs at once, while ``local_params`` (the
  per-group nuisance parameters ``N0``, ``background``, ``amplitude``,
  ``relative_phase``) stay free per group.

Programmatic callers can use
:func:`~asymmetry.core.fitting.grouped_seeding.seed_group_background_and_n0`
for the same heuristic background, normalisation and amplitude starts as the
GUI. It takes lifetime-corrected counts and their time axis in microseconds.
:func:`~asymmetry.core.fitting.grouped_seeding.seed_group_absolute_phases`
takes grouped traces and returns their absolute FFT peak phases in radians;
the shared model phase stays fixed at zero. These are starting estimates,
not fitted observables.

Build each run's grouped count traces with
:func:`~asymmetry.core.fitting.grouped_time_domain.build_grouped_time_domain_groups`
(it returns a list of ``GroupedTimeDomainGroup`` objects per dataset), assemble
the ``members`` and ``initial_params`` maps keyed by a per-run id, then call
``fit_grouped_series``:

.. code-block:: python

   import numpy as np
   from asymmetry.core.io import load
   from asymmetry.core.fitting import Parameter, ParameterSet
   from asymmetry.core.fitting.grouped_time_domain import (
       build_grouped_time_domain_groups,
       fit_grouped_series,
       GROUP_NUISANCE_PARAMS,
   )

   # Shared physics polarization P(t; ...). First arg is time; the rest are the
   # fit-function parameters. The engine wraps it in N0[1 + A·P(t)] + B·e^(t/τ).
   def keren(t, Delta, nu):
       ...  # return the Keren polarization for these parameters

   # One LF field per run; the key is any per-run id (here the run number).
   runs = {44000: load("run_44000.nxs"), 44001: load("run_44001.nxs")}
   members = {
       run_id: build_grouped_time_domain_groups(
           ds, t_min=0.1, t_max=8.0, lifetime_corrected=False
       )
       for run_id, ds in runs.items()
   }

   def seed():
       return ParameterSet([
           Parameter("N0", 1000.0, min=0.0),
           Parameter("background", 0.0),
           Parameter("amplitude", 0.2, min=0.0),
           Parameter("relative_phase", 0.0),
           Parameter("Delta", 0.3, min=0.0),   # physics — shared below
           Parameter("nu", 0.5, min=0.0),      # physics — shared below
       ])

   initial_params = {
       run_id: {group.group_id: seed() for group in groups}
       for run_id, groups in members.items()
   }

   result = fit_grouped_series(
       "global",
       members,
       keren,
       global_params=["Delta", "nu"],            # shared across ALL runs
       local_params=list(GROUP_NUISANCE_PARAMS),  # per-group nuisance
       initial_params=initial_params,
       cost="poisson",
   )
   print(result.success, result.shared_parameters)

The returned ``GroupedSeriesFitResult`` carries the cross-run
``shared_parameters`` plus per-member ``member_results``. Each member's
diagnostic residual degree count subtracts every free parameter that affects
that member, including the shared parameters it uses. The full joint objective
counts each shared free parameter once, even when it affects several members.
A member with zero residual degrees of freedom retains its raw objective and
has no reduced statistic. Authored fixed values stay fixed in every solver.

.. note::

   **This API shares parameters in the count domain.** Its Poisson likelihood
   requires raw grouped counts. To share parameters across several
   ``.asymmetry`` traces in a single call instead, use the asymmetry-domain
   :func:`~asymmetry.core.fitting.asymmetry_global.fit_global` (Gaussian weighted least squares);
   see :doc:`asymmetry_domain_global_fit`. In the GUI, the asymmetry-domain
   shared-parameter workflow is the interactive :doc:`global_fit_wizard`.

Current limitations
-------------------

* The **Global Fit Wizard** is not available in grouped mode.
* The grouped plot shows group traces, not detector-by-detector traces.
* Detector phase tables and detector quadrature workflows are out of scope.
* The count-domain lifetime term is fixed to the physical muon lifetime.
* Grouped Poisson fits do not automatically incorporate the grouping's detector
  deadtime table into raw-count predictions. Use Gaussian weighting for
  deadtime-corrected observations. The scalar DT₀ model is a separate option,
  not an automatic replacement for a heterogeneous table; see
  :ref:`count-fit-deadtime-table-limit`.

Practical notes
---------------

* Choose an oscillatory model with a ``phase`` parameter if you want non-zero
  ``relative_phase`` values to matter.
* For non-phase models, keep ``relative_phase`` at zero.
* If grouped mode reports that no valid grouped traces are available, check the
  active dataset has raw histograms plus at least two detector groups defined in
  **Grouping**.

Compared with other programs
----------------------------

WiMDA 1.326 **All Grps**, Mantid 6.16.1 multidomain fitting, and musrfit 1.12.1
histogram fits provide ways to share physics while retaining group- or
detector-specific parameters. This general fitting capability is distinct from
automatically applying a detector deadtime table in the expected raw counts.
The examined routes and their objective differences are described in
:ref:`comparison-count-deadtime-models`.
