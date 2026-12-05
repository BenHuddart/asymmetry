.. _reduction-pipeline:
.. _count-reduction-and-transformed-signals:

From detector counts to an analysis result
==========================================

The curves used in μSR analysis begin as positron counts in detector time
bins. Follow the steps below to see how those counts become an asymmetry,
a frequency spectrum, or one value in a scan, and which assumptions enter
along the way.

Explore the route
-----------------

Choose a result to see how it is derived from detector counts. Select a
numbered step to read its explanation, or use **Previous step** and **Next
step** to follow the sequence. Open **Explore other steps** to read about
another branch. **Read all steps** shows the explanations together.

Use Tab to reach a step and Enter or Space to select it. Arrow keys, Home,
and End move between step buttons. On a narrow screen the steps stack
vertically. Printing and reading without JavaScript show every explanation.

Adding counts, taking a ratio, averaging ratios, transforming a signal, and
fitting a physical model answer different questions. Calibration supplies
values needed at several stages; it is not one extra step that every result
passes through.

.. include:: reduction_steps.inc

.. _detailed-operation-contracts:

The full reduction sequence
---------------------------

The diagram connects all the branches. The table below summarises the nine
stages of the standard count-to-asymmetry reduction in order, linking each
stage to its full reference specification, and the sections that follow explain
selected time intervals, uncertainties, and recorded settings in more detail.

.. list-table:: Nine-stage mathematical reduction summary
   :header-rows: 1
   :widths: 6 22 48 24

   * - Step
     - Stage
     - Operation and equation
     - Reference
   * - 1
     - Acquisition & selection
     - Select run histograms :math:`N_{d,k}` with native bin width :math:`w`,
       file time-zero :math:`n_d^{\mathrm{file}}` (and optional exact
       :math:`T_{0,d}^{\mathrm{file}}`), and independent variance
       :math:`v_{d,k}=N_{d,k}` (or supplied ``count_variance``).
     - :doc:`/reference/loading_data`
   * - 2
     - Period mapping
     - Resolve acquired periods into Red/Green sets with per-period exposure
       and facts retained, select the period operation, and establish common
       native support for combined modes (G+R pools prepared counts before
       Step 7; G−R prepares Red and Green separately through Step 9 and
       subtracts :math:`A_G - A_R` afterwards).
     - :doc:`/reference/data_reduction/period_mapping`
   * - 3
     - Detector exclusion
     - Remove excluded channel ordinals :math:`E` from authored groups
       :math:`F, B`; independent F/B pairs require disjoint non-empty
       :math:`F\setminus E` and :math:`B\setminus E`.
     - :doc:`/reference/data_reduction/detector_exclusion`
   * - 4
     - Time-zero & alignment
     - Resolve policy effective anchors :math:`n_i` (**From file**, **Manual**,
       or **Auto-detect**) over selected channels :math:`S` with
       :math:`c=\max_{i\in S}n_i`, leading crop
       :math:`L=\max(0,\max_{i\in S}(c-n_i))`, raw-to-local index
       :math:`r=k+c-n_i-L` (inverse :math:`k_i(r)=r-c+n_i+L`), and centre
       timestamp :math:`t_r=(r+\tfrac{1}{2})w - T_0`.
     - :doc:`/reference/data_reduction/t0_search`
   * - 5
     - Per-detector deadtime
     - Invert the non-paralysable model per required detector and raw bin,
       :math:`C_{d,k}=N_{d,k}/[1-N_{d,k}\tau_d/(wN_{\mathrm{frames}})]`
       (occupancy :math:`<1`), retaining measured/supplied variance
       :math:`v_{d,k}`.
     - :doc:`/reference/data_reduction/deadtime`
   * - 6
     - Detector grouping
     - Sum each detector's inverse-mapped raw bins
       :math:`k_d(r)=r-c+n_d+L` over common observed support:
       :math:`F_r=\sum_{d\in F\setminus E}C_{d,\,k_d(r)}`,
       :math:`V_{F,r}=\sum_{d\in F\setminus E}v_{d,\,k_d(r)}` (and identically
       for :math:`B_r, V_{B,r}`).
     - :doc:`/reference/detector_grouping`
   * - 7
     - Group background
     - Subtract one mutually exclusive mode on grouped counts to form prepared
       bin counts :math:`c_{F,r}` and independent bin variances :math:`v_{F,r}`
       (and :math:`c_{B,r}, v_{B,r}`): **Range average**
       (:math:`c_{F,r}=F_r-\bar{F}_W`, :math:`v_{F,r}=V_{F,r}`), **Tail fit**
       (:math:`c_{F,r}=F_r-w\hat{p}_2` via Poisson MLE, with
       :math:`v_{F,r}=\hat\mu_{F,r}` inside the fit window when raw Poisson
       variance is used), **Fixed values** (:math:`c_{F,r}=F_r-b_F`,
       :math:`v_{F,r}=V_{F,r}`), or **Background run**
       (:math:`c_{F,r}=F_r-sF_{\mathrm{ref},r}`,
       :math:`v_{F,r}=V_{F,r}+s^2V_{\mathrm{ref},r}`); range and tail modes also
       retain shared-level variance :math:`\sigma_{\theta,F}^2` and raw-bin
       covariance :math:`\kappa_{F,r}=\operatorname{cov}(F_r,\hat\theta_F)`.
     - :doc:`/reference/data_reduction/backgrounds`
   * - 8
     - Counts-first binning
     - Within the inclusive good-bin window, sum counts and full variance over
       each output bin :math:`I` of :math:`m` raw bins:
       :math:`F_I=\sum_{r\in I}c_{F,r}`,
       :math:`V_{F,I}=\sum_{r\in I}v_{F,r}+m^2\sigma_{\theta,F}^2-2m\sum_{r\in I}\kappa_{F,r}`
       (and identically for :math:`B_I,V_{B,I}`), stamped at the midpoint of
       contributing native centres.
     - :doc:`/reference/data_reduction/binning`
   * - 9
     - Asymmetry & α/β balance
     - Form :math:`A_I=(F_I-\alpha B_I)/(\beta F_I+\alpha B_I)` (×100 in
       percent APIs) with conditional variance
       :math:`\sigma_{A,I}^2=\alpha^2(1+\beta)^2(B_I^2V_{F,I}+F_I^2V_{B,I})/(\beta F_I+\alpha B_I)^4`;
       for G−R, subtract the two independently binned period ratios
       :math:`A_G - A_R` after this step.
     - :doc:`/reference/data_reduction/alpha_calibration`,
       :doc:`/reference/data_reduction/beta_calibration`

An explicitly selected :ref:`ordinary double-pulse time response
<ordinary-time-response>` acts on the fitted prediction after reduction. It
changes neither acquired counts nor this ratio/error pipeline. Ordinary fits
keep point predictions at retained times rather than integrating source counts
over an arrival-straddling bin.

.. figure:: /_static/reduction-pipeline.svg
   :figclass: reduction-pipeline
   :alt: Acquired counts are selected, detector-corrected, aligned, grouped,
      and background-treated. Separate branches form lifetime-corrected group
      signals for FFT or MaxEnt, and F/B ratios for laboratory fitting,
      two-projection rotation, or scalar filtered display. Native-window scan
      preparation branches into count integrals or explicit time means, period
      operations, condition scans, original-observable fits and derivative display.
      Full-count fits retain their own preparation.

   The observation determines the analysis branch. Solid arrows carry selected
   observations and retained uncertainty information; dashed lines identify
   alternative requests with their own preparation. Corrections act only when
   enabled. Grouped fits and integral observables retain their separate input
   contracts. A filtered scalar display does not feed a fit.
   The :ref:`condition-scan detail <condition-scan-observables>` expands the
   native-window scan branch. On narrow screens the figure can be scrolled horizontally.

Run co-add/subtraction retains original acquisitions behind its raw inspection
view. Each required original detector enters correction and whole-bin alignment
with its own facts before signed weighting and pooling on common observed good
support. Counts use the coefficient and independent variance its square.
The requested group background or shared reference is applied once after
pooling. See :doc:`/reference/run_arithmetic` for exposure and count-model limits.

Effective reduction recipes
---------------------------

Count-backed asymmetry, native count-integral/time-bin-mean results, and condition
scans carry a captured effective recipe. It records the actual detector membership
and exclusions, acquired constituents and signed coefficients, resolved timing and
good support, whole-bin alignment and residuals, applied alpha/beta and available
calibration records, correction outcomes, reference source/timing/scale, binning,
observable, units, and conditional uncertainty assumptions. Counting uncertainty
from estimated range/tail backgrounds remains propagated; applied calibration,
fixed correction coefficients, and reference scale remain conditional. The record is independent
of later edits to the source run or grouping.

Time crops retain their selected bin membership. Counts-first merges retain staged
selections and their actual aligned-bin edges; curve means record averaging instead.
Two-projection rotation records both inputs and the supplied frame. Native scalar
reductions distinguish a ratio of summed counts from a mean of native ratios; scan
selection and forward differences retain their operation and display-only derivative
restriction. These records do not add covariance or likelihood capabilities.
Run-ordered workflow scans retain source-run coordinates in the scan recipe;
the point recipes retain the acquired period selectors.

The small recipe is separate from the transient histogram replay snapshot. A
historical curve without captured provenance keeps an unknown recipe; a transform
of unknown inputs records those inputs as unknown. A recipe alone cannot recreate
raw counts, prove the identity of an acquisition file, or establish that a saved
result is compatible with current computation. Work-directory and scan codecs
retain captured recipes; projects retain result and fitted-input history without
restoring raw replay from that history. Publishable recipe fields omit nested local
locators and diagnostic prose. The uncorrected
``TimeFBAsymmetry`` representation records its actual fractional ratio without
applying grouping correction switches. Its held-period or combined inspection
inputs remain unsupported recipe cases because that raw operation does not
consume original constituent preparations. Group-only signals, Fourier spectra, MaxEnt
reconstructions, and unsupported transformed curves have no complete effective
reduction recipe; their operation-specific provenance retains its own contract.

Compared with other programs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

musrfit 1.12.1 declares sources, grouping, timing, packing, and calibration in its
explicit analysis configuration; see its `user manual
<https://lmu.pages.psi.ch/musrfit-docu/user-manual.html>`_. Mantid 6.16.1 records applied
algorithms and properties in workspace history and can `generate a Python script
<https://docs.mantidproject.org/v6.16.1/algorithms/GeneratePythonScript-v1.html>`_.
That operation record is distinct from saved processed data and from the availability
of external inputs needed for replay. WiMDA 1.326 annotates reduced exports with
grouping and correction settings; its `overview and manual
<https://shadow.nd.rl.ac.uk/wimda/>`_ describe the broader workflow. These are
configuration and annotation comparisons, without a claim of numerical equivalence
or identical identity guarantees. The Mantid comparison uses its public 6.16.1
history documentation, without a matched native execution.

Asymmetry also checks that its captured recipe has a stable canonical numerical
identity. Dictionary order, local source paths, and display labels do not affect
that identity; recorded acquisition references and effective numerical facts do.
Unknown acquisition content identity remains unknown.

Branches after count preparation
--------------------------------

The diagram is a map of alternative observables, not a mandatory sequence
through every transform. The same post-decoding scientific operations apply to
ISIS HDF4/HDF5 and PSI BIN/MDU/ROOT when the selected observations and settings
match. Source structure, measured timing, and geometry can guide settings;
facility labels guide defaults, and a file suffix does not determine physics.

* **Lifetime-corrected group signals** multiply prepared group counts and errors
  by :math:`\exp(t/\tau_\mu)`. Grouped FFT and MaxEnt each request uncentred
  signals, then apply their own window-level preparation. FFT uses a
  :math:`1/\sigma` fractional level and optional mean removal; MaxEnt uses an
  inverse-variance starting level and its own phase/amplitude reconstruction.
  Neither finite-window level nor FFT coherent-gain correction establishes an
  absolute polarisation calibration. See :doc:`/reference/fourier_analysis`
  for the selected-window, apodisation, padding, and endpoint limits.
* **F/B ratios** combine prepared F/B counts with α and β. They can be fitted
  in the laboratory frame or transformed as described below. The Fourier
  panel's **F−B asymmetry** source transforms a ratio rather than the default
  lifetime-corrected grouped signals; its correction contract is specified in
  :doc:`/reference/fourier_analysis`.
* **Two measured transverse projections** support pointwise rotation after
  explicit baseline, gain, sense, and phase adjustment. Retained shared
  acquisition/reference/background counting noise propagates through the
  coordinate transformation and packing. Calibration and frame quantities
  remain conditional assumptions. A group label or fitted phase is not proof
  of physical detector geometry. See :ref:`vector-geometry-assumptions` and
  :ref:`vector-rotation-counting-errors` for the authoritative geometry and
  covariance contracts; :doc:`/reference/rotating_frame_projection` also
  describes fitting a supported component.
* **One scalar ratio** supports complex demodulation and FIR low-pass display.
  Same-bin real/imaginary covariance enters first-order magnitude errors, but
  filtered bins remain correlated, low-signal magnitude is biased, and a
  correlated or anisotropic noise pair need not obey an exact Rician law.
  Fits retain the original laboratory observations, rather than treating the
  filtered display as independent data. See :ref:`scalar-rrf-magnitude-errors`.

For pooled G+R vector rotation, Asymmetry requires the Red and Green transverse
baselines to agree; an arithmetic mean is not generally the baseline of a
pooled count ratio. Unequal baselines make that operation unavailable while
Lab G+R, rotating Red, Green, and G−R remain supported. This safeguard does not
restrict decoding or unrelated reductions.

Grouped fits use the full-count model and their own nuisance backgrounds;
active reference-run subtraction is unsupported there, even though it is
supported in grouped Fourier/MaxEnt preparation. Their lifetime-corrected
Gaussian and raw-count Poisson objectives are separate choices. See
:ref:`grouped-count-model` and :doc:`/reference/count_domain_fitting`. Integral observables retain their own
window, balance, and estimator rather than integrating a displayed FFT or
filtered curve. All error statements remain conditional on the documented
calibration and correction assumptions. Correct marginal errors do not supply
a general cross-bin or joint-projection likelihood, or certify overlapping-group
MaxEnt. The operation-specific reference map is in
:ref:`comparison-spectral-conventions`.

From acquired counts to a ratio
-------------------------------

**Decode and select.** NeXus, PSI BIN/MDU, and supported PSI ROOT readers
preserve acquired histograms and resolve file timing and calibration facts.
NeXus physical good times become per-detector, per-period raw-bin intervals
at this boundary, before t0 subtraction; selection does not crop acquired arrays.
Choose the run, period, projection, groups, and exclusions. Selection identifies
observations; it does not add runs or periods together. A file suffix does not
choose pulsed- or continuous-source physics. The format-specific contract is
in :doc:`/reference/loading_data`.

**Prepare individual detectors.** Resolve the effective timing and requested
interval, and apply enabled deadtime correction to individual detector
histograms using the applicable calibration and exposure. The aligned interval
is resolved with the selected channels' common support at the grouping step;
file bounds and explicit windows are different inputs to that resolution.
A selected reference acquisition resolves its own period, timing, detector
preparation, and exposure. **Automatic** scale uses compatible evidenced exposure
ratios, visibly assuming one when exposure is unknown; **Manual** scale uses
the authored positive coefficient. Reference alignment requires compatible
native widths and enough observed support; it does not interpolate or pad counts.
See :doc:`/reference/detector_grouping` for correction assumptions and failures.

Mapped sets resolve these detector preparations against their original acquired
members, including their own coefficients, exposure, file-good bins, and t0.
Only selected members enter timing and correction domains. Missing required
File coefficients withhold correction from the entire requested result.

**Align, sum, and subtract group backgrounds.** Whole-bin shifts align the
selected detectors without interpolation. The maximum selected integer anchor
sets the reference, with acquired-channel ordinal breaking ties; its exact
origin supplies the time stamps. Fractional residuals record the approximation,
not a timing uncertainty. Only common observed support enters the group sums,
including across constituents of a mapped set. Counts and retained variances
pool before one ordinary background operation for that set.
Enabled range, tail-fit, fixed, or reference-run backgrounds then act on those
grouped counts, rather than independently on each raw detector. These are
alternative background modes. Reference subtraction retains both independent
counting variances with fixed scale; accidental levels and physical holder
polarisation are different quantities. See
:doc:`/reference/data_reduction/backgrounds`.

**Bin counts, then form asymmetry.** The good window selects the observations
for analysis bins. Counts and the full retained variance model, including shared
background-estimate components, are combined before the F/B ratio is formed.
Nonuniform targets use the actual left edge and nearest whole-bin membership,
with half-up ties and at least one acquisition bin. Timestamps are actual
contributing-bin midpoints with exact-t0 residuals. Base nonuniform support
retains a partial tail; fixed packing and additional merges trim only incomplete
groups. Averaging already formed ratios is a different operation. For example, with
unity balances, no corrections, and independent Poisson counts, adjacent pairs
(F, B) = (9, 1) and (1, 1) merge to (10, 2), giving asymmetry 2/3 rather than
the mean ratio 0.4. The
``reduce_grouped_asymmetry`` API reports asymmetry
and uncertainty in percent, and time in μs relative to the selected exact
origin. The lower-level :func:`~asymmetry.core.transform.rebin.binned_fb_asymmetry`
returns fractional asymmetry and uncertainty. See
:doc:`/reference/asymmetry_units` for API scales and
:doc:`/reference/data_reduction/binning` for bin edges, partial bins, and errors.

Single/global fit-wizard automatic merges replay the actual histogram
observation through these same numerical stages, preserving base and toolbar
merges and selected output-bin membership. Curves without resolved replay
context and rotated curves retain independent-curve means. Scores and rebuilt
curves refer to the prepared observation; historical saved scores are not refitted
on load. The internal wizard FFT diagnostic still requires uniform input sampling.

Each F/B consumer resolves alpha for its actual selected pair. Display binning,
F/B Fourier input and re-reduction retain that projection's coefficient while
the authored base alpha remains available as the fallback for other pairs.

File-good limits stay on acquired raw bins through timing edits; selected-channel
alignment maps them into the common observed interval. Manual window endpoints
are signed offsets from effective t0, with omitted endpoints retaining mapped
file limits. The resolved window also supplies finite-window calibration
integrals. See :ref:`comparison-file-manual-windows` and
:doc:`/reference/detector_grouping`.

**Fit physical signals.** The asymmetry model can add sample and holder
polarisation components with independent amplitudes and appropriate relaxation
or precession. This stage describes physical muon populations; it does not
subtract another accidental count level. Existing
:doc:`/reference/composite_models` supply these components. Exposure scaling of
an empty-holder run alone does not determine the holder contribution in the
sample acquisition.

Calibration dependencies
-------------------------

Calibration is not a single serial transformation of the counts. File or
chosen timing anchors control alignment; detector coefficients and exposure
control deadtime correction; background estimates or a reference spectrum
control subtraction. The balances α and β enter the asymmetry formula after
count binning. A requested estimate can itself depend on prepared counts.

Fixed and one-shot calibrated values remain stored when grouping changes.
An enabled automatic policy instead uses its current inputs. In particular,
``per_run_estimate`` α uses the current corrected, grouped counts and good
window; it does not repeat a diamagnetic fit. β has fixed and calibrated
policies, without an automatic integral-ratio policy. The owning contracts are
:doc:`/reference/data_reduction/alpha_calibration`,
:doc:`/reference/data_reduction/beta_calibration`, and
:doc:`/reference/grouping_calibration`.

Other observables and observation models
----------------------------------------

.. _condition-scan-observables:

Condition-scan observables
~~~~~~~~~~~~~~~~~~~~~~~~~~

The native-count preparation supplies :doc:`/reference/alc_mode`, including
enabled constant or reference-run background and retained shared counting
responses. Select whole native bins by inclusive time centres, using the good
window when bounds are omitted. Display bunching does not change this support.
The scan detail below separates count integrals from explicit time means.

.. figure:: /_static/condition-scan-pipeline.svg
   :figclass: reduction-pipeline
   :alt: Native prepared counts pool G+R before estimation. Count integrals
      sum counts then form period ratios and G−R; explicit means classify
      native ratios or G−R contrasts before averaging. Scalar results form
      a condition scan. Fits use original observations; a separate derivative
      branch supports display and export only.

   Native-window scan reduction. The two estimator paths share chosen α/β,
   period correction, selected support and conditional uncertainty assumptions.
   On narrow screens the diagram can be scrolled horizontally.

For two-period G+R, each acquired detector's correction and own-t0 whole-bin
alignment precede pooling on common observed support. Group background acts
once on the pooled counts, followed by the selected estimator. G−R prepares
both periods on common native support, then subtracts their ratios. For an
explicit mean, the pointwise contrast is classified before averaging. Retained
shared responses combine before variance contraction, rather than assuming
independent period errors. See :doc:`/reference/data_reduction/period_mapping`.

Original scalar values, mathematical status, conditional errors, correction
outcomes and positional source-sharing facts travel into the condition scan.
Fit selection omits unusable Gaussian observations and checks known covariance
in the actual selected window. Baseline/peak fits propagate the fitted baseline
with fixed regions/model. The derivative branch is display/export only: positive
adjacent steps give midpoint slopes, with no automatic gap rule. Its units are
the original fraction or percent per selected G/K/run unit. Known dependent
input pairs retain values with unavailable errors; marginal derivative errors
do not supply an independent likelihood. Original-observable fitting remains
available under its own selected-input contract.

Run arithmetic has its own compatibility and uncertainty requirements; selecting
runs at the start of the diagram does not authorise adding raw acquisitions
before nonlinear detector corrections. Raw-count likelihood fits and specialised
observation models require their own preparation and statistical assumptions;
they do not all pass through an F/B ratio. In particular, grouped/raw count-fit
inputs reject active reference-run subtraction for either cost. With background
correction disabled or a supported non-reference preflight, the count model
fits full counts and its own accidental-background nuisance. Poisson fitting
requires eligible raw observations, not signed reference differences. The
shared TF calibration follows this count-model branch. It uses Poisson deviance
when deadtime is off or skipped, and weighted corrected counts with retained
measured/supplied variance after an applied deadtime correction. Grouping
background settings retain their availability preflight; the two fitted model
backgrounds are neither subtracted nor replaced by grouping estimates. The
separate count-fit branch in the figure represents this preparation contract,
not a tap from the reference-subtracted counts. See
:doc:`/reference/count_domain_fitting`, :doc:`/reference/negative_muon_analysis`,
:doc:`/reference/run_arithmetic`, and :doc:`/reference/data_reduction/period_mapping`.

Compared with other programs
----------------------------

The operation-by-operation guide in :ref:`reviewed-count-reduction` links the
reviewed grouping, calibration-policy, timing, and loading comparisons. Whole-bin
alignment is closest to WiMDA/musrfit's fixed-bin workflows; Mantid also offers
coordinate-preserving and explicit common-grid operations. Unique membership
and independent disjoint pairs are Asymmetry conventions. Different default
windows are not equivalent requests, and matched count agreement does not
certify physical timing or every correction and uncertainty model.

Automatic timing resolves after effective channel selection and exclusions.
Each required estimated anchor belongs to that acquired channel and period;
run-wide consensus cannot supply a missing detector delay. Acquired file facts
remain separate from effective policy outcomes, including numerically equal
estimates. See :ref:`t0-search`.

Fresh explicit calibration uses TF calibration fit, with beta fixed at one unless
joint calibration is requested for a single pair. The GUI stages the selected
model and conditional errors until Apply; input changes invalidate pending work.
Automatic per-run ratio, manual coefficients, and loaded historical records keep
their own policies. A reduction without a calibration source never starts a TF fit.
Captured quick members and quick/TF exclusions describe the calibration source,
independently of later target regrouping. Missing legacy context stays unknown.

Combined condition labels
--------------------------

Run arithmetic retains the first ordered input's field, temperature, and
instrument identity, including display/log overrides. These labels are not
weighted estimates of a physical condition. Missing master values stay unknown;
finite active constituent ranges and signed coefficients remain provenance.
Known detector-role/order conflicts and evidenced implicit period permutations
are checked at the combination request boundary. Unknown correspondence keeps
recorded channel/data-order assumptions. See :doc:`/reference/run_arithmetic`
for the bounded reuse checks, reference comparisons, and repair paths.

.. rubric:: References

* S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt, *Muon Spectroscopy:
  An Introduction* (Oxford University Press, Oxford, 2022).
* F\. L. Pratt, Physica B **289–290**, 710 (2000),
  `WiMDA <https://shadow.nd.rl.ac.uk/wimda/>`_ (version 1.326; original manual v1.2, 2005).
* A\. Suter and B. M. Wojek, Phys. Procedia **30**, 69 (2012);
  musrfit 1.12.1 (executed build);
  `musrfit manual <https://lmu.pages.psi.ch/musrfit-docu/user-manual.html>`_
  (edition V1.10.0).
* Mantid 6.16.1, `GeneratePythonScript v1
  <https://docs.mantidproject.org/v6.16.1/algorithms/GeneratePythonScript-v1.html>`_;
  `Mantid v6.9.0 muon reduction tutorial
  <https://docs.mantidproject.org/v6.9.0/tutorials/muon_GUI_course/basics_of_data_reductions.html>`_.

Pulse response belongs to prediction
------------------------------------

A supplied count-fit separation selects a double-delta forward model with equal
incident strengths and muon-survival weighting; it consumes no finite width.
MaxEnt folds the parabolic-plus-pion response into prediction on the resolved
observation clock. Fourier compensation divides amplitude displays by the
response amplitude R and Power by R², scaling existing conditional standard
errors in the same units. Its sampled amplitude-gain limit removes bins from
output support before baseline and area normalisation; removed bins are not
measured zeros. This numerical cutoff depends on the grid and limit, and
amplitude compensation does not invert response phase. These operations
preserve raw counts, file t₀, and good bounds. Explicit Ignore/off is the identity;
active finite-width requests need a positive finite support half-width. Source
labels and ambiguous file width fields do not establish that input. See
:doc:`/reference/count_domain_fitting` and :doc:`/reference/fourier_analysis`.


Fixed supplied TF calibration response
--------------------------------------

TF calibration's supplied fixed double-delta response belongs to the predicted
F/B counts. Equal incident births at the supplied midpoint contribute only at
live ages, with absolute muon survival and each complete age-local polarisation;
flat count backgrounds are added once. This preserves the selected acquired
observations, correction eligibility, and raw-Poisson/applied-deadtime Gaussian
objective. Packed-bin means are evaluated at centres, without rate integration.
Selection compares the same four envelopes at the same supplied response.
Conditional fit errors exclude source/selection uncertainty. Apply transfers
coefficients and a frozen source record while retaining target timing and its
ordinary-fit/Fourier response; see :ref:`alpha-calibration`.

Persistence and reopening
-------------------------

Supported reductions retain the whole-file acquisition content identity
**when available at acquisition** alongside their effective recipes so that
saved ``.asymp`` projects can verify source inputs on reopen and handle changed
files explicitly; if content capture is unavailable at load (including a
built-in read whose stability could not be established), the reduction succeeds
with unknown source identity and reopens unverified. See
:doc:`/reference/project_files` for acquisition-content capture, publishable
recipe projections, and the reopening decision workflow, and :doc:`/api/io`
for explicit content comparison and cancellation.
