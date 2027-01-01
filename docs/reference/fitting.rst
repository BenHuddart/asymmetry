Fitting engine
==============

Asymmetry fits μSR data with an :mod:`iminuit`-based engine that exposes the
same machinery through the GUI fit panels and through the Python API. The
minimiser is MINUIT [1]: the engine minimises the least-squares cost
:math:`\chi^2 = \sum_i [(A_i - f(t_i))/\sigma_i]^2` with ``migrad``, and takes
its symmetric parameter uncertainties from the HESSE step that ``migrad`` runs
on convergence. This chapter documents the engine itself — the workflow, the
parameter and results objects, the statistics, the global-fit API, and the
conventions that apply across every model. The physical-model catalogue is
split out into dedicated chapters: see :doc:`composite_models` for the
expression grammar that drives the GUI builder, :doc:`fit_wizard` and
:doc:`global_fit_wizard` for the guided model-selection workflows, and the
per-function chapters for the depolarisation forms themselves
(:doc:`fit_functions/relaxation`, :doc:`fit_functions/oscillation`,
:doc:`fit_functions/muonium`, :doc:`fit_functions/kubo_toyabe`,
:doc:`fit_functions/nuclear_dipolar`, :doc:`fit_functions/frequency_domain`,
:doc:`diffusion_ballistic_lf`, :doc:`sc_penetration_depth`).

When fitting through the GUI, the plot panel's current bunch factor is
applied before the dataset is handed to the fitter. If the plot is showing
a rebinned dataset, the next GUI fit will use that rebinned dataset. To
fit the full-resolution data and only simplify the view afterwards, run
the fit with ``Bunch = 1`` and then increase the bunch factor; the fit
curve remains overlaid on the plot.

Basic workflow
--------------

The minimal end-to-end fit is a model from the ``MODELS`` registry, a
``ParameterSet`` of initial values and bounds, and a
``FitEngine`` call:

.. code-block:: python

   from asymmetry.core.fitting.engine import FitEngine
   from asymmetry.core.fitting.models import MODELS
   from asymmetry.core.fitting.parameters import Parameter, ParameterSet
   from asymmetry.core.io import load

   dataset = load("data.nxs")

   model = MODELS["ExponentialRelaxation"]
   params = ParameterSet([
       Parameter("A0", value=25.0, min=0.0),
       Parameter("Lambda", value=0.5, min=0.0),
       Parameter("baseline", value=0.0),
   ])

   result = FitEngine().fit(dataset, model.function, params)

   print(f"χ²ᵣ = {result.reduced_chi_squared:.3f}")
   for p in result.parameters:
       err = result.uncertainties.get(p.name, 0.0)
       print(f"  {p.name} = {p.value:.6f} ± {err:.6f}")

For anything richer than a single-component model — multiple amplitudes,
shared baselines across detector groups, multiplicative envelopes,
fraction-constrained additive groups — use the composite-model path in
:doc:`composite_models`. The ``MODELS`` registry is intentionally
short and contains only the standalone variants with explicit baselines;
composite expressions are the canonical way to assemble realistic μSR
models.

The ``A0`` seed above is ``25``, not ``0.25``, because a loaded dataset's
``asymmetry`` and every built-in model are on the **percent** scale, while the
low-level reduction primitives return the dimensionless fraction. Crossing the two
parks a fit at the wrong minimum, so :doc:`asymmetry_units` maps which scale each
part of the API speaks and how the engine's advisory guard catches the crossing.

.. _fitting-arrays-without-a-dataset:

Fitting arrays without a dataset
--------------------------------

``FitEngine.fit`` takes a :class:`~asymmetry.core.data.dataset.MuonDataset`, which
is the right front door for a run's own reduced curve. A custom detector pairing, a
background-corrected export, or any other :math:`(t, A, \sigma)` triple that is not
a dataset's default reduction goes through ``FitEngine.fit_arrays`` instead:

.. code-block:: python

   from asymmetry.core.transform import compute_asymmetry, to_percent

   asym, err = compute_asymmetry(forward_counts, backward_counts, alpha)

   result = FitEngine().fit_arrays(
       time, to_percent(asym), to_percent(err), model.function, params,
       t_min=0.1, t_max=8.0,
   )

``fit_arrays`` accepts the fitting options ``fit`` does — ``t_min`` /
``t_max``, ``method``, ``minos``, ``cost_factory``, ``migrad_kwargs``,
``frequency_offsets``, ``error_oversampling``, ``cancel_callback`` — and runs the
same internal engine, so the two paths cannot drift: fitting a dataset's own arrays
through ``fit_arrays`` returns a result identical to ``fit(dataset, …)`` down to the
last digit of every uncertainty.

Two differences are worth knowing. The arrays are **expected in percent**
(fraction × 100), matching the models' seeds, and nothing rescales them —
the reduction primitives return a fraction, hence the
:func:`~asymmetry.core.transform.units.to_percent` above; see
:doc:`asymmetry_units`. And because bare arrays carry no run metadata, the advisory
fixed-frequency guard — which compares a pinned frequency to :math:`\gamma_\mu B`
from the run's ``field`` — cannot run on this path, although the
percent-versus-fraction scale guard does.

Input requirements
------------------

Single, array, global and joint Gaussian fits use the same observation boundary.
It selects the requested fit window and requires non-empty, equally sized,
one-dimensional arrays. Times and values must be finite; stated uncertainties
must be finite and strictly positive. These Gaussian objectives treat the stated errors as independent and known; a
shared background contributes its marginal variance, without a full correlated
likelihood. Ordinary reduced errors condition on the selected alpha/beta; see
:ref:`conditional-calibration-errors`. Known histogram reductions first omit
undefined ratios and exactly zero propagated-variance observations; see
:ref:`asymmetry-error-fallback`.
Invalid points raise ``FitInputError``
(a ``ValueError``) before minimisation; no replacement weight is inserted.

.. list-table:: Likelihood inputs
   :header-rows: 1
   :widths: 25 75

   * - Input
     - Requirements
   * - ``GaussianObservations``
     - Finite times and values; finite positive stated standard deviations.
   * - ``PoissonCounts``
     - Finite times; finite, non-negative integer counts with ``CountSource.RAW``.

The error identifies the run, zero-based point index, and time. A zero error at
point 3 of run 7 produces: "run 7, point 3 (t = 0.300 µs): uncertainty 0 is not
finite and positive; Gaussian fits need finite positive errors".
``fit_arrays(..., run_number=7)`` supplies this context for bare arrays.

``FitResult.observation_report`` records ``used``, ``omitted``,
``undefined_ratio``, and ``zero_variance`` counts for a known histogram reduction.
The shared JSON summary exposes these under ``observation_report``; generic and
historical results without recorded classification use ``None``. The result's
``residual_time`` pairs each residual with the exact fitted timestamp. The fit
results card and CLI print, for example,
``Gaussian observations: used 2, omitted 3 (undefined ratio 1, zero variance 2).``
Valid signed values and corrected zeros with positive variance remain eligible.
Raw count-domain fits and TF alpha/beta calibration retain their own contracts.


``fit(dataset, ...)`` and ``fit_arrays`` are Gaussian entry points. For a
Poisson fit, construct ``PoissonCounts`` and pass it to
``FitEngine.fit_observations``. These values own read-only array copies, so
caller buffer changes cannot alter a fit's checked observations. Every
in-memory ``FitResult`` records its ``objective`` as ``Objective.GAUSSIAN`` or
``Objective.POISSON``. See :doc:`count_domain_fitting` for count eligibility.

Parameter control
-----------------

Bounds, fixing, and initial values are set on individual
``Parameter`` objects:

.. code-block:: python

   from asymmetry.core.fitting.parameters import Parameter

   p = Parameter(name="Lambda", value=0.5, min=0.0, max=10.0)

   # Hold a parameter constant during the fit
   p_fixed = Parameter(name="A0", value=25.0, fixed=True)

   # Or toggle later
   p_fixed.fixed = True

In the GUI parameter table, the **Fix** checkbox does the same job; bounds
are entered directly in the **Min** and **Max** columns. On the Single and
Batch tabs those two columns are shown or hidden together by the **Bounds**
chip above the table (off by default; each column is narrow, holding ``-inf``, ``1e6`` or the ±∞ glyphs),
and the **↗** button beside the rail pops the whole table — every column,
whatever the chips show — into its own window. Parameter metadata — symbol, unit, default lower bound, and physical
description — comes from the built-in parameter metadata table; symbols
and units displayed in the GUI, in fit reports, and in exported GLE
figures all derive from that source, so they are guaranteed to be
consistent with what the model function actually expects.

.. _fit-statistics:

Fit statistics
--------------

The ``FitResult`` exposes the standard goodness-of-fit numbers:

.. code-block:: python

   print(f"χ²  = {result.chi_squared:.4f}")
   print(f"χ²ᵣ = {result.reduced_chi_squared:.4f}")
   print(f"converged: {result.success}")
   print(f"message:   {result.message}")

A reduced :math:`\chi^2` near 1 is the usual target. Values much greater
than 1 indicate that either the model is missing physics, the parameter
errors on the input asymmetry are underestimated, or both. Values much
less than 1 generally mean the input errors are overestimated. Neither
case is automatically fatal — in the first, the next move is usually to
add or substitute a component motivated by the physics; in the second,
the parameter uncertainties on the fitted values will be inflated
correspondingly and should be re-derived against a calibrated error
model.

.. _fit-advisory-warnings:

Advisory warnings (``result.warnings``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Before it minimises, the engine runs two *advisory guards* that flag the setup
traps most likely to produce a converged-but-wrong fit, and carries their
messages on ``result.warnings`` (they are also emitted through the Python
:mod:`warnings` system). The guards never raise and never change the outcome:

- :class:`~asymmetry.core.fitting.engine.AsymmetryScaleWarning` — the data and the
  seeded model sit on different asymmetry scales (the percent-vs-fraction
  mix-up; a loaded ``MuonDataset.asymmetry`` is on the **percent** scale).
- :class:`~asymmetry.core.fitting.engine.FixedFrequencyFieldMismatchWarning` — a
  precession ``frequency`` held **fixed** more than ~2% from :math:`\gamma_\mu B`
  implied by the run's ``field``; the misfit then leaks into the damping term and
  inflates the fitted Gaussian ``sigma`` (the vortex-state transverse-field trap).

The GUI fit panel surfaces these beneath the converged summary (deduplicated for
a batch/global fit). The science and the fix for each are in the cookbook — see
:ref:`the transverse-field frequency entry <cookbook-tf-frequency>` and
:ref:`the asymmetry-scale entry <cookbook-asymmetry-scale>`.

.. _fit-bg-amplitude-tf:

A stuck χ² ≈ 200? Free the background amplitude (TF data)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A frequent cause of a huge, stubborn reduced :math:`\chi^2` (often
:math:`\chi^2_r \approx 200`) on **μSR transverse-field** data is a background
amplitude pinned at a non-physical zero lower bound. By default,
``A_bg`` and the standalone ``baseline`` are **unbounded**
(``default_min=None``) specifically because TF backgrounds are routinely
**negative** — commonly around :math:`-20` in percent-scale asymmetry — owing
to detector-pair imbalance and the asymmetry baseline convention. Adding an
explicit ``min=0.0`` floor (as used for positive-definite amplitudes and rates)
prevents the minimiser from reaching the true minimum and parks the fit at a
large :math:`\chi^2`.

Keep the background **unbounded** (or give it a percent-scale negative lower
bound) so it can go negative:

.. code-block:: python

   from asymmetry.core.fitting.parameters import Parameter

   # WRONG for TF data: a zero floor traps A_bg → χ²ᵣ stuck near 200
   bad = Parameter("A_bg", value=0.0, min=0.0)

   # RIGHT: leave it unbounded so the background can settle negative
   bg = Parameter("A_bg", value=0.0)              # min=-inf, max=+inf by default
   # ...or pin a generous negative floor (percent scale) if you want guard rails:
   bg = Parameter("A_bg", value=-5.0, min=-50.0, max=50.0)

If a script or GUI table entry sets a non-negative ``min`` on the background
row, clear the ``min`` cell (or set it negative) before fitting TF data. If a
TF fit converges with a glued-to-zero background and a :math:`\chi^2_r` in the
hundreds, this bound is the first thing to check.

Parameter values and Hessian uncertainties come from
``result.parameters`` and ``result.uncertainties``:

.. code-block:: python

   for p in result.parameters:
       err = result.uncertainties.get(p.name, 0.0)
       print(f"{p.name}: {p.value:.6f} ± {err:.6f}")

Hessian (HESSE) errors use a local quadratic approximation to the fitted
objective. Inverting the full curvature matrix includes parameter
correlations: correlation alone does not make the intervals asymmetric.
Near-degeneracy can make that inversion unstable. Nonlinear parameter
responses, nearby bounds, or competing minima can make symmetric errors
misleading even when minimisation converges. MINOS profiles the objective
while re-optimising the other free parameters and can reveal non-quadratic
intervals; it does not by itself establish coverage for an inadequate
likelihood or resolve separate minima [1]. See the `Minuit2 error definition
<https://root.cern.ch/doc/master/Minuit2Page.html>`_,
:ref:`minos-asymmetric-errors`, and :ref:`monte-carlo-errors`. For approximate
spectral weights, retain the limitations in :doc:`frequency_domain_fitting`.

.. _fit-residuals:

Residuals
---------

Inspecting the residual time series is the most reliable check that the
model is structurally appropriate:

.. code-block:: python

   import matplotlib.pyplot as plt

   fit_values = model.function(
       dataset.time, **{p.name: p.value for p in result.parameters}
   )
   residuals = (dataset.asymmetry - fit_values) / dataset.error

   plt.plot(dataset.time, residuals, "o", alpha=0.6)
   plt.axhline(0, color="k", linestyle="--")
   plt.xlabel("Time (μs)")
   plt.ylabel("Normalised residual (σ)")

A good fit produces residuals that scatter randomly around zero with most
points within :math:`\pm 2\sigma` and no systematic trend over time.
Persistent structure — a slow oscillation, a turn-up at long times, a
visible knee — almost always points at a missing component rather than at
noise.

Restricting the fit range
-------------------------

The ``t_min`` and ``t_max`` keyword arguments to ``FitEngine.fit``
restrict which time bins enter the cost function:

.. code-block:: python

   result = engine.fit(
       dataset, model.function, params, t_min=0.1, t_max=5.0,
   )

The time-domain **Fit range** includes bin centres on both bounds and up to
1e-12 μs outside either bound to allow for floating-point rounding. Asymmetry
keeps the requested bounds as entered. With a double-pulse time response,
only centres at or after the first arrival can be added by this margin.

In the GUI **Single** tab, changing the **Fit range** on the current run
(through the range fields or by dragging the plot's range guides, in either the
time or frequency domain) keeps the visible model and every parameter edit —
starting values, **Min** / **Max** bounds, **Fix** flags, links, and ties — in
place and passes the updated interval to the next **Fit**.

The two common reasons to clip the range are (a) early-time bins
contaminated by deadtime or finite-pulse-width effects, and (b)
late-time bins where the signal has decayed into the background and adds
only noise to the fit. The same range is honoured by the fit wizard and
the global-fit workflow.

.. _affine-ties:

Parameter ties (links and equal spacing)
----------------------------------------

A multi-line fit often shares a value across components, or constrains one
parameter to track another. Asymmetry offers two constraint kinds, both set on
the :class:`~asymmetry.core.fitting.parameters.Parameter` and both removing the
follower from the free-fit set:

**Equality link groups** force ``follower == main``. Tag the
members of a group with the same ``link_group`` id; the group's main is fitted
and every follower inherits its value (and propagated uncertainty). Use these
to share an amplitude, phase, or relaxation rate across lines::

   Parameter("Lambda_2", value=0.3, link_group=1)
   Parameter("Lambda_4", value=0.3, link_group=1)   # follower == Lambda_2

**Affine ties** express an *offset* or *scaled* relationship that equality
cannot — ``follower = scale·main + offset_scale·offset + const`` — where
``offset`` may be a free **auxiliary** parameter the model itself never
consumes. The canonical use is keeping muonium satellites **equally spaced**
about a central line: a central frequency ``f_c`` and a free half-splitting
``delta`` drive both satellites, so the three lines stay symmetric while only
two frequencies are fitted. This stabilises the satellite amplitudes (the third
free frequency would otherwise trade against them), which is what makes the
shallow-donor ionisation energy extractable:

.. code-block:: python

   from asymmetry.core.fitting import AffineTie, Parameter, ParameterSet
   from asymmetry.core.fitting.composite import CompositeModel
   from asymmetry.core.fitting.engine import FitEngine

   model = CompositeModel.from_expression(
       "Oscillatory*Exponential + Oscillatory*Exponential "
       "+ Oscillatory*Exponential + Constant"
   )
   ps = ParameterSet([
       Parameter("A_1", 8.0, min=0), Parameter("frequency_1", 1.39),
       # ... phases / relaxation shared via link_group as above ...
       # Satellites derived from the centre and a free half-splitting:
       Parameter("frequency_3", 1.27,
                 tie=AffineTie(main="frequency_1", offset="delta", offset_scale=-1.0)),
       Parameter("frequency_5", 1.51,
                 tie=AffineTie(main="frequency_1", offset="delta", offset_scale=+1.0)),
       Parameter("delta", 0.12, min=0.0),   # free auxiliary half-splitting
   ])
   result = FitEngine().fit(dataset, model.function, ps, t_min=0.1, t_max=8.0)
   # The hyperfine constant is the satellite splitting, 2·delta, with its
   # own (delta-method) uncertainty:
   fitted = {p.name: p.value for p in result.parameters}
   a_mu = 2.0 * fitted["delta"]

A constant offset (no auxiliary parameter) pins a *known* splitting:
``AffineTie(main="frequency_1", const=+0.12)``. Tie references must be free,
fixed, or link-group parameters — ties may not chain to other ties, and a
parameter cannot be both link-grouped and affinely tied. The relation is explicit
in the saved parameter definition. General *nonlinear*
expression constraints (``Parameter.expr``) remain reserved and are not yet
evaluated by the engine.

In the **GUI**, the single-fit parameter table has **Link** and **Tie**
columns, shown together by the **Links** rail chip above the table (off by
default; the **Bounds** and, on the Single tab, **Batch** chips control the
other column groups the same way, and the **↗** button pops out the full
eight-column table whatever the chips currently show). Click a row's **Tie**
button to open the tie editor and derive that parameter from the others in
the table (``main``, ``scale``, ``offset``, ``offset scale``, ``const``, with
a live formula preview). Setting a tie clears and disables that row's *Fix* and
*Link* controls. Because the editor references parameters that already have a
table row, equal spacing is expressed directly against existing lines — e.g. a
lower satellite ``f_lo = 2·f_c − f_hi`` (``main=f_c, scale=2, offset=f_hi,
offset_scale=-1``), which removes one free frequency exactly like the
auxiliary-``delta`` form. The free-auxiliary form above (a ``delta`` parameter
the model never consumes) is authored via the API; a project that uses it is
**preserved** intact when opened and re-saved in the GUI, even though the GUI
does not edit the auxiliary parameter directly. A linked or tied row keeps a
visible trace even while the **Links** chip is off: its Value cell paints a
small ``⇄2``-style badge for a link group or ``ƒ`` for an affine tie, with the
tie's formula on the cell's tooltip.

Affine ties are honoured by the single-run engine (``FitEngine.fit``). Global,
count-domain, and grouped/series fits raise ``NotImplementedError`` when a tie is
present rather than silently ignoring it — fit each run individually.

.. _global-fitting:

Global fitting
--------------

The global-fit interface accepts a list of datasets, the model function,
and explicit lists of parameter names to treat as global (shared across
all runs) or local (independent per run):

.. code-block:: python

   from asymmetry.core.fitting.engine import FitEngine
   from asymmetry.core.fitting.models import MODELS
   from asymmetry.core.fitting.parameters import Parameter, ParameterSet
   from asymmetry.core.io import load

   datasets = [load(f"run_{i}.nxs") for i in range(1, 4)]
   model = MODELS["ExponentialRelaxation"]
   engine = FitEngine()

   initial_params = {}
   for ds in datasets:
       ps = ParameterSet([
           Parameter("A0", value=25.0, min=0.0),
           Parameter("Lambda", value=0.5, min=0.0),
           Parameter("baseline", value=0.0),
       ])
       initial_params[ds.run_number] = ps

   results_dict, global_result = engine.global_fit(
       datasets=datasets,
       model_fn=model.function,
       global_params=["A0"],
       local_params=["Lambda", "baseline"],
       initial_params=initial_params,
       t_min=0.1,
       t_max=10.0,
   )

   for p in global_result:
       print(f"[global] {p.name} = {p.value:.6f}")
   for run_number, run_result in results_dict.items():
       print(f"run {run_number}: χ²ᵣ = {run_result.reduced_chi_squared:.3f}")

The GUI **Batch** tab automates the same workflow: select multiple
datasets, mark parameters as **Global** (shared across runs), **Per set**
(shared by similar runs, see :ref:`per-set-parameters`) or **Local**
(per-run) in the parameter table, and click **Run series** in the footer, which
stays in view while the page scrolls. A fit where
at least one parameter is **Global** is a global fit; otherwise each run, or
each set of runs, is fitted independently but the results are collected into one trendable series.
The classification table's **Min** and **Max** columns — the same pair the
Single tab shows — are hidden until the **Bounds** rail chip above the table
is switched on; the **↗** button pops the table out with every column shown.
Results land in the **Fit Parameters** panel where they can be browsed,
exported to TSV, or passed into the parameter-trending fit framework documented
in :doc:`parameter_trending`.

To share a value within sets of runs in a script, group the runs with
:func:`~asymmetry.core.fitting.run_sets.group_runs` and pass the result for each
such Local parameter:

.. code-block:: python

   from asymmetry.core.fitting.run_sets import group_runs, recorded_coordinates

   coordinates = {ds.run_number: recorded_coordinates(ds) for ds in datasets}
   sets = group_runs("temperature", 0.5, coordinates)  # kelvin
   results_dict, _ = engine.global_fit(
       datasets=datasets,
       model_fn=model.function,
       global_params=[],
       local_params=["A0", "Lambda", "baseline"],
       initial_params=initial_params,
       local_param_groups={"A0": sets},
   )

The same engine is also used in the Frequency workspace for displayed Fourier
spectra.  In that mode the Fit dock switches labels from ``A(t)`` to
``S(ν)``, uses MHz fit ranges, and offers peak/background components documented
in :doc:`frequency_domain_fitting`.

Global-fit symmetric errors are marginal local-quadratic errors over every
free Global and Local parameter. The profiled and sparse strategies recover
member covariance blocks, including Global–Local cross terms. They report
unavailable errors explicitly when curvature is unreliable. Fixed calibration
and other nuisance inputs remain fixed. See :ref:`global-marginal-errors` for
limits, MINOS support, saved history, and correlations between runs.

The :doc:`global_fit_wizard` automates model selection on ordered field or
temperature series; use that wizard before constructing a hand-built
global fit if you do not yet know which composite model the data prefer.

A Global parameter is still scoped to *this* series — one model, one run of
fits. When two series with **different** models need to share a quantity
(an initial asymmetry, a background, an instrumental phase) across a phase
transition or similar boundary, see :doc:`joint_fit`, which composes several
already-recorded series into one coupled fit with its own **Shared** scope
on top of Global and Local.

.. _monte-carlo-errors:

Monte Carlo error estimation
----------------------------

The example below checks how fitted parameters respond to additional noise in
the observed curve. It adds independent Gaussian noise with a standard deviation
equal to each recorded bin error, then refits each simulated curve. The resulting
spread measures sensitivity to this perturbation; it does not establish
confidence-interval coverage.

The replicas are centred on the observed curve, rather than drawn from the
fitted model as in a model-centred parametric bootstrap. They omit shared-count
covariance and uncertain calibration. Gaussian observation noise can still
produce a skewed parameter distribution through nonlinear fitting or bounds.
A small replica count adds sampling scatter; fix the seed for reproducibility,
and inspect fit failures before interpreting the spread. To check interval
coverage, generate independent acquisitions at known parameters and matched
statistics, then inspect the pull distribution (:ref:`pull-diagnostic`).

.. code-block:: python

   import numpy as np
   from asymmetry.core.data import MuonDataset

   rng = np.random.default_rng(0)
   n_bootstrap = 500
   bootstrap_results = []
   for _ in range(n_bootstrap):
       resampled = dataset.asymmetry + rng.standard_normal(len(dataset.asymmetry)) * dataset.error
       boot_dataset = MuonDataset(
           time=dataset.time, asymmetry=resampled, error=dataset.error,
       )
       bootstrap_results.append(engine.fit(boot_dataset, model.function, params))

   lambda_dist = np.array([
       next(p.value for p in r.parameters if p.name == "Lambda")
       for r in bootstrap_results
   ])
   print(f"Lambda = {lambda_dist.mean():.4f} ± {lambda_dist.std():.4f}")

For a *single* parameter whose likelihood is skewed, the engine's own
asymmetric MINOS interval (``FitEngine.fit(..., minos=True)``, reported in
``result.minos_errors``) is usually the cheaper and more direct check; see
:ref:`minos-asymmetric-errors`. The definitive test of whether the reported
uncertainties are calibrated is the pull diagnostic (:ref:`pull-diagnostic`).

Custom models
-------------

Any callable with signature ``f(t, **params) -> array`` is a valid model
function:

.. code-block:: python

   import numpy as np

   def my_model(t, amplitude, tau, frequency):
       return amplitude * np.exp(-t / tau) * np.sin(2 * np.pi * frequency * t)

   params = ParameterSet([
       Parameter("amplitude", value=20.0),
       Parameter("tau", value=1.0, min=0.0),
       Parameter("frequency", value=5.0, min=0.0),
   ])

   result = engine.fit(dataset, my_model, params)

Custom callables do not get the symbol/unit metadata that registered
components carry, so the GUI parameter table will show raw names and no
units. For anything used more than once, a proper component or
``ModelDefinition`` registration is preferable.

.. _ordinary-time-response:

Fixed double-pulse prediction
-----------------------------

For a two-pulse source, the populations have different muon ages at one
observation time. In **Edit…** → **Build Fit Function**, set **Time response**
to **Fixed double pulse** and supply **Pulse separation** in μs. **Off** is the
default. The tooltip describes “Two instantaneous pulses with equal incident
strengths and muon-survival weighting.” The supplied pulse midpoint is the
origin on the resolved observation clock; acquired time zero and good bounds
are unchanged. Separation is fixed, with no added fit parameter. Result labels and exports
include the consumed separation, midpoint, and weighting convention.

For supplied separation :math:`d`, births are :math:`b_j=\pm d/2` and live
ages are :math:`u_j=t-b_j\geq0`, including age zero. With equal incident
strengths, the normalised prediction is

.. math::

   P_{\mathrm{eff}}(t)=
   \frac{\sum_{j:u_j\geq0}\tfrac12 e^{-u_j/\tau_\mu}P(u_j)}
        {\sum_{j:u_j\geq0}\tfrac12 e^{-u_j/\tau_\mu}}.

In symbolic previews, :math:`\mathcal{D}_d` denotes this normalised operator.
The complete source expression is evaluated at each age. A product of an
envelope and an oscillation is transformed together, and an additive constant
remains once. After both arrivals the normalised weights are proportional to
:math:`e^{b_j/\tau_\mu}`. There is no extra common lifetime decay in the
asymmetry. For ideal calibrated counts
:math:`F=C\sum w_j(1+P_j)` and
:math:`B=C\sum w_j(1-\beta P_j)/\alpha`, the ratio
:math:`(F-\alpha B)/(\beta F+\alpha B)` gives this prediction for general
fixed :math:`\beta`. Ordinary fitting does not estimate calibration.

.. code-block:: python

   from asymmetry.core.fitting import CompositeModel, TimeResponse

   model = CompositeModel(
       ["Exponential", "Oscillatory", "Constant"],
       operators=["*", "+"],
       time_response=TimeResponse("double_delta", separation_us=0.324),
   )
   # Pass model.function and the usual parameter set to FitEngine.
   restored = CompositeModel.from_dict(model.to_dict())

``TimeResponse.compose(source)`` also wraps an explicit fractional or percent
callable without changing its scale. Composite models, previews, residuals,
wizard candidates, batch/global/joint fits, and restored recipes use the same
response. Bare component curves retain their component-display semantics;
leaves of a product need not sum to the complete transformed product.

Assumptions and limitations
~~~~~~~~~~~~~~~~~~~~~~~~~~~

This double-delta approximation has no finite source width or detector-resolution
model. It retains ordinary point evaluation at the actual retained times,
including merged-bin centres. A ratio of integrated counts across an arrival
is a different observation and can differ substantially; a good late-time fit
does not validate finite-pulse onset accuracy. Choose the fit window with this
approximation in mind. Fixed separation zero gives the single-source prediction
on nonnegative times; **Off** preserves the source model's existing domain.

Asymmetry also checks that active separation is finite and nonnegative and that
requested model points have a live source population. Points before the first
arrival receive a model/window diagnosis; inactive negative ages are never
evaluated. Dense overlays start at the first supported birth if a literal
window edge extends beyond the retained observation centres; this clips only
display extrapolation and never drops requested fit observations. These checks concern the requested fit, with no file-format or
facility restriction. Selected errors, masks, and objectives stay with the
observations. Parameter errors remain conditional on supplied pulse settings
and fixed calibration. The count-based **Diagnostic…** pull test is unavailable for
positive pulse separation because its generator does not model the two-birth
count population. **Off** and the zero-separation limit retain that diagnostic;
ordinary fitting and conditional fit errors remain available. This time response
applies to time-asymmetry source
models; it does not transform Fourier, field-scan, trend, or rotated display
curves. Lab-frame fitting with frequency offsets retains its lab-frame source
prediction.

Compared with other programs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The WiMDA author's overview lists simulation, without establishing a native
match to Asymmetry's double-pulse fitting or count generator here. In Mantid
6.16.1,
`DoublePulseFit v1 <https://docs.mantidproject.org/v6.16.1/algorithms/DoublePulseFit-v1.html>`_
uses supplied shifted functions and weights. Matching the late normalised model
requires the same origin and survival weights; arbitrary equal observed weights
or onset extrapolation need not match. An authored shifted-TF composition in
musrfit 1.12.1 provides a post-arrival model check, without establishing a generic
pulse switch, onset agreement, or equal uncertainties. See
:doc:`/explanation/comparison` for the qualified reference evidence.

A recorded supplied-error constant control compares Mantid 6.16.1 and musrfit
1.12.1 (``708f777b``, ROOT 6.40.04) on all three values 2, 4, 7 with errors
1, 2, 1. Independent normal equations give mean :math:`40/9`, standard error
:math:`2/3`, and chi-square :math:`113/9` with two degrees of freedom. Both
use absolute supplied errors without residual rescaling. The recorded statuses,
fit selections, rounded-output tolerances, and optional fresh execution are
qualified in :doc:`/explanation/comparison`. This scalar objective check does not
certify nonlinear uncertainty or interval coverage.

Execution compatibility of saved fits
-------------------------------------

Asymmetry also checks the captured scientific-computation revision alongside the
actual fitted observations and objective before verified saved-fit ranking,
automatic replacement, or current residuals. Old or unknown executions remain
available as historical parameter values and models. Run an explicit refit to
record a current result. Saving or exporting preserves the revision of a
historical result.
Saved-fit residuals evaluate the model at the verified fitted bin centres.
The displayed curve uses its own sampling grid and spans those centres.
This compatibility check changes neither the objective nor the statistical
meaning of its uncertainties. See :doc:`project_files` for saved history and
:doc:`cli` for persistent work-directory recomputation.

Source context and retained fits
--------------------------------

Automatic replacement of a saved single fit or series requires matching recorded
source context as well as observations and execution. Changed acquisition bytes
can produce identical sampled arrays; a new fit then retains the original result
separately. Historical curves remain inspectable, while current residuals and
verified rankings require matching input context. Unknown legacy input provenance
does not prevent an explicit new fit. Project source decisions are described in
:doc:`project_files`.

Series with changed, unavailable, or unknown source context report
``Historical source contents are different, unavailable, or unverified; results remain available.``
This is a currentness qualifier, not a prohibition on new fitting. A joint refit
with changed member source context records fresh member series and a fresh joint
record; the original members and joint summary remain intact.

See also
--------

- :doc:`composite_models` — composite-expression grammar, fraction groups,
  and the GUI **Build Fit Function** dialog.
- :doc:`fit_wizard` and :doc:`global_fit_wizard` — guided model selection
  for single and series-wide fits.
- :doc:`parameter_trending` — fitting extracted parameters as a function
  of field, temperature, or run number, including the field-dependent
  transport models in :doc:`diffusion_ballistic_lf` and the
  superconducting :math:`\sigma(T)` models in :doc:`sc_penetration_depth`.
- :doc:`grouped_time_domain_fitting` — multi-detector-group fits.

.. rubric:: References

- F\. James and M. Roos, Comput. Phys. Commun. **10**, 343 (1975).
- F\. L. Pratt, Physica B **289–290**, 710 (2000),
  `WiMDA <https://www.isis.stfc.ac.uk/Pages/wimda-paper.pdf>`_.
- Mantid 6.16.1, `DoublePulseFit v1
  <https://docs.mantidproject.org/v6.16.1/algorithms/DoublePulseFit-v1.html>`_.
