Count-domain fitting (α calibration & single histograms)
========================================================

Count-domain fitting works on raw detector counts rather than the reduced
asymmetry. Two modes are available from the **Fit target** selector at the top
of both pages of the **Multi-Group Fit** window, alongside the existing *All groups* grouped
fit:

* **Forward + Backward (free α)** — fit a forward and a backward count
  histogram simultaneously with α as a free
  fit parameter. This is the statistically proper way to obtain α from a
  transverse-field calibration run, superseding the grid estimators in the
  Grouping dialog.
* **Single group** — fit one detector histogram to the count model
  :math:`N_0 e^{-t/\tau_\mu}[1 + s\,A\,P(t)/100] + \mathrm{bg}`. This is the
  musrfit single-histogram
  (*fittype 0*) analogue, used for calibration and diagnostic work, and it is
  the natural mode for continuous-source data where a single detector already
  carries the full decay envelope.

A fresh count request prepares the retained acquired histograms with its current
grouping and corrections. A failed cached asymmetry curve does not block that
request after its grouping is repaired; the cached diagnosis remains history.
Current unavailable corrections, missing acquired observations, and unsupported
count likelihoods still receive their own diagnostics.

The grouping background preflight retains its typed decisions as
``count_background_preflight``. An unusable automatic tail is a warned skip,
coordinated over the count groups contributing to the fit. Count inputs retain
their full background: the joint count model still owns its background nuisance.
Fit warnings and saved summaries retain the preflight request, status, and
reason; an applied preflight records an available estimate, not subtraction
from the joint model's observations.

The shared scriptable TF calibration operation in
:doc:`data_reduction/alpha_calibration` chooses its objective from the resolved
deadtime outcome: raw Poisson for off/skipped correction, or weighted counts
with retained measured/supplied variance after an applied correction. It reuses
the same prepared banks and joint solver as the explicit count-fit targets.
Its automatic background terms retain the distinction above; grouping fixed
values and range/tail estimates do not constrain or seed the model terms.

Active **Background run** subtraction is unsupported for **Single group**,
**F + B (free α)**, and **All groups** count-fit inputs, for either cost.
The shared input boundary raises ``CorrectionUnavailableError`` with:

.. code-block:: text

   background correction requested (reference_run) but not applied: reference-run subtraction is unsupported for grouped/raw count fitting. Disable background correction or choose a non-reference background mode for count fitting; use an asymmetry fit for reference-subtracted data.

Loading the reference does not enable this workflow. Disable background
correction in **Grouping**, or select a non-reference mode when its preflight
is needed, and fit the full counts with the count model's background nuisance.
Inactive reference settings do not block a count fit. For a justified reference
subtraction, use the reduced asymmetry workflow described in
:doc:`data_reduction/backgrounds`. A difference of independent counts is not a
raw Poisson observation, even when its value is positive and integral.
Physical sample/holder polarisation belongs in the model; the flat count
nuisance describes accidental events.

.. image:: /_generated/screenshots/count_reference_unsupported.png
   :alt: Count-fit results card explains that reference-run subtraction is unsupported and gives the supported alternatives.
   :width: 100%

*When to use this.* Reach for the **free-α** fit whenever you need a defensible α from a
calibration measurement and want its uncertainty and — importantly — its
correlation with the signal amplitude. In a transverse field the count balance
can trade against the asymmetry amplitude, so α and A are strongly correlated;
the joint fit reports that correlation, which a grid estimate cannot. Reach for
the **single-histogram** fit when one detector is the object of study: a
continuous-source run where you want the bare envelope and background, or a
diagnostic check that one detector's N₀ and background behave as expected. For
ordinary physics extraction from balanced data, the regular F–B asymmetry fit
remains the faster path — count-domain fitting is a calibration and diagnostic
tool, not a replacement for asymmetry fitting.

.. image:: /_generated/screenshots/alpha_count_calibration.png
   :alt: The Multi-Group Fit window with the Fit target set to F + B (free α),
         the Count-fit options and Calibration sections expanded, and a completed
         forward/backward fit reporting α = 1.250(1).
   :width: 100%

*The Multi-Group Fit window in count-domain mode. The Fit target is "F + B
(free α)"; the "Count-fit options" section (the Cost selector, the skip window,
the nuisance toggles and the double-pulse field) and the "Calibration" section
(the Promote α / t₀ / background / DT₀ actions) are expanded. A Poisson
forward/backward fit of a transverse-field calibration run recovers the detector
balance α = 1.250(1) at χ²ᵣ ≈ 1.*

What these modes fit
--------------------

Both modes fit **raw counts**. Because Asymmetry's built-in time-domain physics
models express their asymmetry :math:`A\,P(t)` in **percent** (0–100), the
count-domain solver divides the model output by 100 internally before forming
the fractional modulation :math:`1 + s\,A\,P(t)/100`. The single-histogram
count model is

.. math::

   N(t) = N_0\, e^{-t/\tau_\mu}\left[1 + s\,\frac{A\,P(t)}{100}\right] + \mathrm{bg}

where :math:`A\,P(t)` is the chosen physics fit function in percent,
:math:`\tau_\mu =` |muon_lifetime_us| μs is the fixed physical muon lifetime
(unless freed via the API's optional ``tau`` parameter), and :math:`s` is a
sign that is ``+1`` for a forward (or ``"selected"``) histogram and ``-1`` for
a backward one. When baseline drift is enabled, :math:`A\,P(t)/100` is
multiplied by :math:`\exp[-(\lambda_{\mathrm{base}} t)^{\beta_{\mathrm{base}}}]`.

For the **free-α** fit (:func:`~asymmetry.core.fitting.count_domain.fit_fb_alpha`),
the forward and backward histograms share one normalisation split by the
detector efficiency balance :math:`\alpha = N_{0,F}/N_{0,B}`:

.. math::

   N_F(t) &= N_0\sqrt{\alpha}\,e^{-t/\tau_\mu}\left[1 + \frac{A\,P(t)}{100}\right] + \mathrm{bg}_F \\
   N_B(t) &= \frac{N_0}{\sqrt{\alpha}}\,e^{-t/\tau_\mu}\left[1 - \frac{A\,P(t)}{100}\right] + \mathrm{bg}_B

When ``estimate_beta=True`` is enabled to fit the backward-to-forward
asymmetry-amplitude ratio :math:`\beta = a_B / a_F` (the musrfit fit-type-2
:math:`\beta` balance; see :doc:`data_reduction/beta_calibration`), the forward
model is unchanged and :math:`\beta` multiplies only the backward polarisation
term:

.. math::

   N_B(t) = \frac{N_0}{\sqrt{\alpha}}\,e^{-t/\tau_\mu}\left[1 - \beta\,\frac{A\,P(t)}{100}\right] + \mathrm{bg}_B

(with :math:`\beta` identically equal to 1 when ``estimate_beta=False``). The
shared amplitude :math:`A`, the physics parameters, :math:`\alpha` (and
optionally :math:`\beta`) are fitted together; each side keeps its own
background. Forward and backward here are the two detector groups designated in
the **Grouping** dialog; sum multi-detector banks into those two groups
upstream.

.. _count-domain-asymmetry-units:

.. warning::

   **Asymmetry amplitude scale: percent in** ``fit_single_histogram`` **/**
   ``fit_fb_alpha``\ **, fraction in** ``fit_grouped_time_domain``\ **.**
   Seed and read the physics model's ``A`` / ``A0`` in **percent** (0–100) for
   single-histogram and free-:math:`\alpha` count fits — the ``/ 100`` factor
   is applied internally. By contrast, multi-group
   :func:`~asymmetry.core.fitting.grouped_time_domain.fit_grouped_time_domain`
   does not divide by ``100`` or auto-fix physics parameters: it fits a
   dimensionless fractional per-group ``amplitude`` directly in
   :math:`N_0[1 + \mathrm{amplitude}\,P(t)]`, and the caller must fix physics
   amplitudes to ``1.0`` and physics backgrounds to ``0.0`` as an input
   prerequisite
   (:func:`~asymmetry.core.fitting.grouped_time_domain.normalize_to_grouped_contract`
   only returns a value dictionary without marking parameters fixed, and
   :func:`~asymmetry.core.fitting.grouped_time_domain.validate_grouped_model_contract`
   only checks a caller-supplied ``fixed_params`` set; see
   :doc:`asymmetry_units` and :ref:`convention-traps`).

Raw-count preparation uses the requested groups, good-bin limits, bunching,
and fit masks. The selected groups are aligned onto a common time-zero
support over their detector union, resolving any carried time-zero policy
across every requested detector. When the grouping carries a good-window
policy (file bounds or manual offsets from time zero), preparation resolves
that policy on the selected cohort's aligned support—and uses the same
resolved cohort window for ``tail_fit`` background preflight—regardless of
which forward/backward pair is active for time-domain asymmetry. Without a
good-window policy, explicit scalar good-bin bounds are translated from the
declared ``t0_bin`` (when present) onto the cohort's aligned anchor so
elapsed-time offsets are preserved, and out-of-support bounds raise an error.
Every native bin contributing to a retained merged bin is
corrected before summation; incomplete terminal bunches and unconsumed excluded
bins add no dependency. Active background checks retain their estimator samples.
Fixed packing keeps the authored grouping factor, including when it exceeds
the selected window. Asymmetry also checks that the request leaves usable fit
bins after complete-group trimming, centre-based time limits, and exclusions.
A single/pair count request with none raises, for example,
``Count-domain group 1 produced no usable bins``; grouped fitting reports
``Grouped time-domain fitting produced fewer than two usable groups``.
This outcome precedes unused deadtime/background preflight. Reduce the factor
or widen the selected window to repair the request. Raw loading, inspection,
and saved settings remain available; no source observations are changed.
TF calibration uses this same fixed-packing boundary.

Explicit single-group fits remain available when that group is not included in
a multi-group fit.

Missing or incomplete required File deadtime coefficients produce a warned ``skipped``
outcome and leave the observations uncorrected by that operation. Count fits
continue under their existing count-source and background requirements;
the grouped count domain retains the requested and actual deadtime outcome.
A joint fit skips deadtime for its whole requested cohort.
When a residual DT₀ fit succeeds but unused File coefficients are unknown,
the fit remains usable and promotion is withheld. The result reports
"Deadtime promotion unavailable: coefficients are unknown for detector(s)
3, 4. Fit results remain usable." (with the actual detector numbers).
Promotion is also withheld after a skipped File correction. The warning is
"Deadtime promotion unavailable: File deadtime correction was skipped because
required coefficients are unavailable. Fit results remain usable."
An explicitly disabled correction retains its existing residual-fit calibration
behaviour. No unknown File value is replaced with zero to create a Manual table.
Invalid Manual settings, missing required exposure, and saturation remain
errors. See :doc:`detector_grouping` for the shared correction contract.

Scripts can compare four TF calibration envelopes through the same count solver
using :func:`~asymmetry.core.fitting.tf_calibration.select_tf_calibration`.
Undamped, exponential, Gaussian, and stretched candidates share one prepared
bank pair, correction/variance outcome, and fixed/free-beta intent. The usable
candidate with minimum summed objective is recommended, retaining all fits and
failures. This operation has no effect on this workspace's controls; see
:doc:`data_reduction/alpha_calibration` for its constraints and conditional errors.

Choosing the cost
-----------------

A **Cost** selector chooses how the counts are weighted:

* **Poisson** (default) — the Cash statistic [Cash1979]_, the correct treatment for the
  low-count bins at late time and on continuous-source data, where the count
  distribution is visibly skewed and a Gaussian σ underweights the constraint.
* **Gaussian √N** — ordinary least squares with σ = √N. Faster and adequate
  when every fitted bin has high counts; it matches the historical WiMDA
  weighting.

Poisson fits require finite, non-negative integer counts from the raw acquisition.
When the grouping applies a deadtime table, the fit still uses the raw counts and
carries the table in the model; see :ref:`count-fit-live-fraction`.
Lifetime-corrected, weighted, signed, and supplied-noise
counts are ineligible, even when a final value happens to be an integer.
Independent raw unit run sums retain the Poisson limit; see :doc:`run_arithmetic`.
The error for weighted runs, for example, is "Poisson likelihood needs raw counts;
these counts were retained-variance arithmetic or supplied noise. Use the Gaussian
cost." Select **Gaussian √N** for such observations. That Gaussian cost uses
:math:`\sigma=\sqrt{\max(v,1)}`, where :math:`v` is the grouped and binned
counting variance. For deadtime-corrected histograms this retains measured
count variance, or explicitly supplied independent variance, rather than
inferring it from corrected counts. For retained supplied/arithmetic variance,
Gaussian fits use :math:`\sigma=\sqrt{v}` without a floor, including :math:`v<1`;
nonpositive or nonfinite errors receive the typed fit-input diagnostic.
Lifetime correction scales σ and counts
by the same factor. Coefficient and exposure uncertainty are excluded.

The Poisson statistic is the deviance
:math:`D=2\sum_i[\mu_i-n_i+n_i\ln(n_i/\mu_i)]`, with the zero-count limit
:math:`D_i=2\mu_i`, including exactly zero at :math:`n_i=\mu_i=0`
[baker_cousins]_. It equals Cash's statistic up to a data-only constant.
The fit evaluates this deviance at every valid trial, including arbitrarily
small positive expectations in occupied bins. An occupied bin needs a strictly
positive expectation, and an empty bin permits zero. The optimiser substitutes a
restoring penalty for each finite invalid expectation and rejects nonfinite
trials. A fitted model outside the domain fails and identifies the affected bins.
The result is labelled **Poisson deviance/ν**, including the detailed results
window. Block-separable grouped-series fits report the deviance and residuals
evaluated with the final shared parameters and the fitted local parameters.
A χ² quality verdict is shown only when every fitted expected count is
at least five; sparse fits show the reason in the tooltip. This display
threshold is an approximation, not a calibrated goodness-of-fit test.
**Fit ✓** reports convergence. See :doc:`assessing_a_fit` for the assumptions.
Gaussian and Poisson fits approach agreement at high counts.

.. _count-fit-live-fraction:

Poisson fits with a deadtime table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With **Poisson** selected and the grouping's deadtime correction applied, the fit
compares raw counts with a model reduced by the fraction of events the detectors
recorded. For packed bin :math:`b`, with counts :math:`n_{ij}` in detector
:math:`i` and native bin :math:`j`, coefficient :math:`\tau_i`, native bin width
:math:`\Delta t`, and :math:`F` good frames,

.. math::

   n_b = \sum_{ij} n_{ij}, \qquad
   c_b = \sum_{ij} \frac{n_{ij}}{1 - n_{ij}\tau_i/(\Delta t\,F)}, \qquad
   \ell_b = \frac{n_b}{c_b}, \qquad
   \mu_b = \ell_b\, m(t_b).

Here :math:`c_b` is the corrected count that the reduction produces,
:math:`\ell_b` is the live fraction (one in an empty bin), and :math:`m` is the
count model. The deviance compares :math:`n_b` with :math:`\mu_b`. Detectors may
have different coefficients, including negative ones. A plain sum of runs corrects
each run with its own table and good frames before adding. The same method serves
single-group, forward/backward, grouped, and series fits.

Placing the deadtime loss in the expected counts of a Poisson model follows
[YuFessler2000]_, and estimating it from the recorded counts follows
[Kirchhoff2025]_. The method is approximate:

* The live fraction comes from the observed counts and is held fixed. Fit errors
  exclude its uncertainty and that of the deadtime table.
* The correction assumes a steady detection rate over one deadtime. This fails just
  after a pulse. Start the fit at least one deadtime after the pulse has fully
  arrived, and later when the losses are high.
* Recorded counts are not exactly Poisson after deadtime losses. In simulated
  events with detector coefficients of 10–50 ns, 16 ns bins, and about 20% peak
  loss, biases stayed below half a standard error and the scatter matched the
  quoted errors within 10% once the first four bins were excluded.

Fitted parameters, including N₀ and the background, describe the corrected counts,
so they compare directly with a Gaussian fit of the same run. Residuals and the
deviance are in raw counts, while plotted groups and fit curves show corrected
counts. The saved result records the table that entered as a live fraction.

A Poisson fit applies either the table or a fitted DT₀. Asking for both gives "The
grouping's deadtime table is already applied as a live fraction, so a Poisson fit
cannot also apply DT₀. Turn the table off to fit DT₀, or fix DT₀ at zero." The
**Gaussian √N** cost still accepts a residual DT₀ on top of an applied table. See
`Count loss and double pulse`_ for that model.

Seeding N₀, and the spurious minimum
------------------------------------

The right N₀ is a per-run count level, not a number a script can guess. Seeded
generically — 10⁴, say, against a run whose first-bin count is 10⁵ — the
forward/backward fit does not fail: it converges, cleanly and with credible
errors, on a *spurious* minimum at a tiny α with a compensating amplitude
balance. Nothing in the fit result distinguishes that from a real detector
balance.

So :func:`~asymmetry.core.fitting.count_domain.fit_fb_alpha` seeds N₀ from the
data by default. Omit the ``N0`` parameter, or supply it with the value
:data:`~asymmetry.core.fitting.count_domain.SEED_FROM_DATA` when you want to
state its bounds, and the seed becomes the forward window's first positive bin
lifted back to :math:`t = 0`. An explicit positive value is used as given, and a
*fixed* N₀ is never overruled. The GUI has always seeded from the loaded run, so
this matters most for scripts driving the core API directly — for instance to
free the muon lifetime, which the β-calibration wrapper does not expose.

A converged fit is also checked against the counts, because that spurious
minimum is a genuine minimum: the fitted α must sit within a factor of three of
the window's observed forward/backward count ratio, and the fitted forward scale
:math:`N_0\sqrt{\alpha}` within two decades of the observed count level at
:math:`t = 0`. A violation reports ``success=False`` with a message naming the
discrepancy — and repeats it in each group result's ``warnings`` — rather than
presenting the walk-off as a clean convergence. Neither check applies to a
parameter you fixed yourself.

Reading the result
-------------------

The result panel reports the fitted parameters with uncertainties — for
example a recovered balance of α = 1.250(1) — together with the per-degree
statistic. For the free-α fit, the forward result carries the full covariance,
so the α–amplitude correlation is available for inspection.

A successful fit also draws its model curve over the data in the
**Individual groups** plot — the single-histogram fit over its one group, the
free-α fit over both the forward and backward banks. The fit minimises a
raw-count model, but the plot shows lifetime-corrected counts, so the overlay
is scaled by exp(t/τ_μ) to land on the displayed data; a good fit traces the
group exactly, and a poor one shows where it departs.

Window and nuisance flexibility
-------------------------------

Three optional controls refine the fit window without splitting the run; each
is off by default and, when off, leaves the fit numerically unchanged.

* **Skip window (μs)** — drop an interior window of bins from the fit. Set the
  two fields so the upper bound exceeds the lower. Asymmetry drops bin centres
  inside the window, on its endpoints, and up to 1e-12 μs outside either bound
  to allow for floating-point rounding. Use it to reject a laser or RF artefact,
  a spike, or any localised corruption. The fitted parameters then match what
  the clean data alone would give, where leaving the artefact in pulls the
  amplitude. The label distinguishes this *drop* from the MaxEnt *de-weight* window of the same
  units (see :doc:`exclusions`).
* **Fit t₀ offset** — add a free time-zero offset that shifts the model time
  axis. Enable it when a small time-zero error is suspected; on clean data it
  recovers an offset consistent with zero and changes nothing else.
* **Fit baseline drift** — add a stretched-exponential damping
  exp(−(λ_b·t)^β_b) on the polarisation (β_b held at 1, simple exponential, by
  default), for a slowly relaxing non-precessing baseline.

  .. note::

     WiMDA applies its baseline drift only to a dedicated constant-offset
     component; Asymmetry has no single privileged offset parameter, so the
     drift multiplies the whole polarisation. The term is off by default.

* **Free muon lifetime** — the core API exposes an optional ``tau`` parameter
  that frees the muon lifetime (musrfit-style), defaulting to the physical value
  τ_μ = 2.197 μs. Free it to fit the bare decay of a single histogram or as a
  detector-time diagnostic; with it fixed the fit is byte-identical to the
  standard fixed-lifetime fit. It is not combined with the double-pulse model.

Count loss and double pulse
---------------------------

* **Fit deadtime DT₀** — fit the non-paralysable mean count model [Knoll]_:

  .. math::

     M_i = \frac{N_i}{1 + aN_i}, \qquad a = \frac{\mathrm{DT}_0}{\Delta t\,F}.

  Here :math:`N_i` and :math:`M_i` are true and observed counts for detector
  :math:`i`, :math:`F` is the good-frame count, and both DT₀ and the bin width
  :math:`\Delta t` are in microseconds. The formula is the exact algebraic
  inverse of the Grouping dialog's deadtime correction. Signed calibration
  coefficients are supported. Trial values with an undefined mean
  (:math:`1+aN_i\leq0`) receive infinite cost; counts are never clipped.
  Good frames must be finite and positive whenever DT₀ is supplied.

  Detectors in a group are assumed to share their time dependence:
  :math:`N_i=w_iN_G`, with :math:`\sum_iw_i=1`. Their means are summed
  individually. Shares are estimated from per-detector counts in the fit
  window, inverted at each trial DT₀. This accounts for unequal detector
  rates; a high-rate run is needed to determine DT₀. Bunching uses
  :math:`\Delta t_{\mathrm{eff}}=k\Delta t` for :math:`k` raw bins. Treating
  the rate as constant within a bunch is an approximation whose error is
  second order in its within-bunch variation. The count likelihood does not
  propagate uncertainty in the estimated shares or establish an acquisition
  variance model for deadtime losses.

  **Promote DT₀** adds the fitted increment to the table actually applied to
  the fitted counts. This composition is exact for the rational model:
  :math:`f_a(f_b(N))=f_{a+b}(N)`. The captured total table is independent of
  later edits to the live grouping. A forward/backward fit promotes both banks;
  a single-group fit adds its increment only to that group's detectors.
  For example: "Group 1 detectors: DT₀ +0.0012 µs added to the applied correction.
  Re-reduce the run to apply." The correction is enabled in Manual mode and
  records the ``count_fit`` method and source run. Promotion writes the captured
  total, so repeating it does not add the increment a second time.

  A successful residual fit does not guarantee a transferable total table.
  Skipped File correction or unknown unused-detector coefficients leave the
  fit usable with a warning and no calibration to promote; unknown values are
  never treated as zero. Explicit ``Off`` retains its supported zero-base
  residual calibration.

  When available, ``FitResult.deadtime_calibration`` holds the immutable total
  coefficients, errors in μs, method and source run. An error is unknown when a nonzero
  applied base has no recorded covariance with the residual fit; promotion
  does not invent a total uncertainty.

* **Double pulse (µs)** — supply a fixed separation; 0 selects the single-pulse
  count model. Equal incident double-delta pulses carry polarisation evaluated
  only at live ages t ± dpsep/2 ≥ 0, including age zero, with absolute
  muon survival. The clock origin
  is the midpoint of the two births on the resolved observation axis. Both
  single-histogram and F+B targets retain their established count objectives.
  F+B also supports detector beta, fixed or free, on the shared count path:
  beta scales only backward polarisation. Backgrounds occur once, and bins
  before either birth predict background only. This instantaneous-pulse
  approximation consumes no finite source width. Packed-bin expectations are
  evaluated at retained centres, with N0/background in counts per packed bin,
  without bin-edge integration. Onset-straddling bins can differ substantially
  from an integrated-rate model; no automatic onset or facility veto is applied.

  Separation estimation is unsupported. After both arrivals, a single TF line
  can absorb a different separation into amplitude, phase, and count scale;
  a sharp-gate simulator round trip does not establish separation recovery or
  finite-width onset-bin accuracy. Supply an independently established value.
  Errors are conditional on that fixed input.

  Asymmetry also checks that API ``dpsep`` parameters are fixed without following links or constraints, nonnegative,
  and finite, returning actionable input guidance before minimisation. A free
  parameter is never silently fixed. Recorded results remain history.

Compared with other programs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

WiMDA 1.326 provides a supplied **Double Pulse** setting. In Mantid 6.16.1,
`DoublePulseFit v1 <https://docs.mantidproject.org/v6.16.1/algorithms/DoublePulseFit-v1.html>`_
uses supplied ``PulseOffset`` and pulse weights. These are configured source
inputs, rather than evidence for free-separation estimation. Asymmetry uses
fixed equal incident strengths with survival weighting. The comparison does
not claim a fresh native WiMDA or full Mantid fit. musrfit 1.12.1 can represent
an explicit two-component post-arrival TF signal; that is not a verified
built-in pulse-response feature.

Promoting α, t₀ and the background
----------------------------------

The deadtime promote above is one of a family: the same suggest-only
Send-to-Group pattern promotes the other fitted calibrations into the grouping,
each reporting before/after and a *Re-reduce the run to apply* message. Like
deadtime, α and t₀ are per-sample, per-setup calibrations — α "needs to be
determined for each sample", and the analysis time-zero "is the beginning of
the spin dynamics" — so a value fitted from the run's own counts is a
legitimate calibration to persist.

* **Promote α** writes the free-α forward/backward balance into the grouping
  with ``alpha_method="count_fit"`` provenance. This is the statistically best
  of the four α routes — see :doc:`data_reduction/alpha_calibration`. Available
  after a *Forward + Backward (free α)* fit.
* **Promote t₀** converts the fitted continuous time-zero offset (μs) to the
  nearest integer ``t0_bin`` via the bin width and **discloses the sub-bin
  residual** the integer index cannot represent. The model evaluates
  ``t_eval = time + t0``, so a *positive* fitted t₀ means the data's stamps
  run early against the physics — the stored zero was too late — and the
  promotion moves it earlier: ``new_bin = current − round(t0 / w)``. The good
  window moves with it (``first_good_bin`` and any resolved per-detector
  offset shift by the same applied delta), so the offset from t0 is
  preserved. The fitted t₀ is per group but ``t0_bin`` is a single run-level
  index, so the promote applies the fitted group's value run-wide and says
  so. Available after a fit with **Fit t₀ offset** enabled.
* **Promote background** writes the fitted flat count background into the
  grouping's *fixed* background mode as a ``[forward, backward]`` pair. Because
  the count fit reads **raw counts**, this background term measures the *full*
  flat rate — if the grouping already corrects the background, the fit still
  sees it, so do not fix the fit's background to zero (the panel notes this when
  a grouping background correction is active).

Worked example — α from a TF calibration run
--------------------------------------------

1. Load the calibration run and open its **Grouping** dialog; confirm the
   forward and backward groups.
2. Open the **Multi-Group Fit** window and choose a transverse-field model
   (an oscillation with a free amplitude and frequency) in the model builder.
3. Set **Fit target** to *Forward + Backward (free α)* and leave **Cost** at
   *Poisson*.
4. Fit. The recovered α is the calibration balance; cross-check it against the
   Grouping dialog's diamagnetic / general / ΣF/ΣB estimators — they should
   agree to a few percent, with differences explained by the estimators
   flattening an asymmetry window while the fit weights the whole count trace.

Compared with other programs
----------------------------

WiMDA 1.326, Mantid 6.16.1, and musrfit 1.12.1 offer grouped or simultaneous
fitting. Each applies a detector deadtime table to the data before fitting, whereas
an Asymmetry Poisson fit keeps the raw counts and applies the table to the model.
The preparation, objectives, and numerical agreement are described in
:ref:`comparison-count-deadtime-models`.

Asymmetry uses required observations for grouped count preparation, preserving
measured or supplied count variance with fixed coefficients and exposure.
WiMDA traverses requested group/bin observations; the compared musrfit 1.12.1
path visits the selected histograms' raw arrays. Mantid 6.16.1 standard muon
preprocessing corrects before cropping. These are preparation conventions,
not agreement claims about each program's count-fit objective. See
:ref:`comparison-deadtime-scope` and :doc:`data_reduction/deadtime`.

The per-detector rational mean used by dedicated Estimate/Cal is algebraically
equivalent to the published ISIS regression :math:`M\exp(t/\tau_\mu)=N_0-N_0Md/(\Delta t F)`
([Kilcoyne1994]_, §4). It fits the rational mean to raw counts with
plug-in standard deviations :math:`\sqrt{\max(M_\mathrm{observed},1)}`,
using a one-count floor; it does not fit the transformed correlated observables.
This algebraic identity does not equate the estimators or their
errors. Estimate averages fitted detector coefficients, rather than fitting a
pooled spectrum. The dedicated calibration fixes the lifetime and has no
background or polarisation term; a count-domain fit instead uses its configured
physical model, objective, and fit window. A residual DT₀, its rational mean,
and a complete transferable calibration are distinct quantities. See
:doc:`data_reduction/deadtime` for dedicated source/window and conditional-error
assumptions, and :ref:`comparison-deadtime-calibration` for reference differences.

A recorded Mantid 6.16.1 ``CalMuonDeadTime`` v1 binary check used noiseless
coefficients −0.02, 0 and +0.02 μs, :math:`N_0=10000` counts/bin, lifetime
2.1969811 μs, one million frames, 0.016 μs bins with edges
:math:`0.496+k\times0.016` μs (:math:`k=0,\ldots,282`), and fit range
0.5–5 μs. Mantid recovered each coefficient within :math:`2\times10^{-12}` μs;
Asymmetry agrees within :math:`10^{-9}` μs. The weighting conventions differ
for noisy data, so this check establishes agreement on the noiseless mean,
not statistical equivalence of the estimators. See
:doc:`data_reduction/deadtime` for the primary ISIS report and
:doc:`/explanation/comparison` for the bounds of the program comparisons.

The core F/B result also exposes ``joint_fit``: one complete parameter and
covariance solution, including both backgrounds. Bank results remain projections
for plotting and existing consumers. Use the joint statistic/dof for a joint
fit-quality diagnostic; summing bank degrees of freedom counts shared parameters
twice. F/B fits explicitly evaluate HESSE before optional MINOS. The fixed/free
beta TF calibration API is described in :doc:`data_reduction/alpha_calibration`
and :doc:`/api/fitting/calibration`.

.. rubric:: References

.. [Cash1979] W\. Cash, Astrophys. J. **228**, 939 (1979).

.. [baker_cousins] S\. Baker and R. D. Cousins, Nucl. Instrum. Methods Phys. Res.
   **221**, 437 (1984), `doi:10.1016/0167-5087(84)90016-4
   <https://doi.org/10.1016/0167-5087(84)90016-4>`_.

.. [YuFessler2000] D\. F. Yu and J. A. Fessler, Phys. Med. Biol. **45**, 2043 (2000),
   `doi:10.1088/0031-9155/45/7/324 <https://doi.org/10.1088/0031-9155/45/7/324>`_.

.. [Kirchhoff2025] G\. J. Kirchhoff *et al.*, Appl. Opt. **64**, 4568 (2025),
   `doi:10.1364/AO.543305 <https://doi.org/10.1364/AO.543305>`_.

.. [Knoll] G\. F. Knoll, *Radiation Detection and Measurement*, 4th ed.
   (Wiley, Hoboken, 2010), Ch. 4.

.. [Kilcoyne1994] S\. H. Kilcoyne, RAL-94-080 (1994), Sec. 4, pp. 30–31.

- S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt,
  *Muon Spectroscopy: An Introduction* (Oxford University Press, Oxford, 2022).
- A\. Suter and B. M. Wojek, Phys. Procedia **30**, 69 (2012).
- F\. L. Pratt, Physica B **289–290**, 710 (2000).
