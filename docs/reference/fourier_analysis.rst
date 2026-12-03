Fourier analysis
================

Use a frequency spectrum to locate precession frequencies, compare lines, or
choose starting values for a time-domain fit. An FFT transforms a prepared time
signal; maximum entropy (MaxEnt) reconstructs a spectrum from grouped detector
counts. Their peaks depend on the observations and processing you choose.

Start with `GUI Fourier workflow`_ for an FFT, or `GUI workflow`_ for the
MaxEnt controls. `Choosing a spectral estimator: FFT, MaxEnt, or Burg`_ explains
the alternatives. To interpret a linewidth, read `Filter / apodisation`_ and
:doc:`frequency_domain_fitting` before treating a processed peak as an intrinsic
physical width.

.. image:: /_generated/screenshots/fourier_tf.png
   :alt: Frequency-domain Fourier spectrum of a YBCO vortex-lattice TF μSR signal
   :width: 100%

*Central plot in the* **Frequency** *domain showing the grouped Fourier*
*spectrum of a synthetic YBa₂Cu₃O₇₋δ vortex-state TF μSR run (TF = 200*
*mT, T = 10 K), zoomed to the Larmor peak at γ_μ·B_app ≈ 27.1 MHz. The*
*canonical asymmetric line shape — sharp low-field peak at the*
*saddle-point van Hove singularity, long high-field tail toward the*
*vortex cores — is the textbook signature of an isotropic triangular*
*vortex lattice (Brandt, Phys. Rev. B 37, 2349 (1988); Sonier et al.,*
*Rev. Mod. Phys. 72, 769 (2000)).*

.. _gui-fourier-workflow:

GUI Fourier workflow
--------------------

To see an FFT spectrum:

#. **Select the run** in the Data Browser. Selecting a run populates the
   Fourier panel's ``Groups`` table (``Group 1`` / ``Group 2`` …). With no run
   selected the ``Groups`` table — and therefore the spectrum — stays empty.
#. **Open the FFT view** — the toolbar ``FFT`` button raises the Fourier panel
   and switches the central plot to the **Frequency Domain** tab. If the run
   has never been transformed, the spectrum computes automatically at this
   point (behind the busy overlay); if it already has one, that spectrum is
   shown directly.
#. *(Optional)* **Tune the settings** — phase mode, apodisation, included
   groups, phases — using the controls described below.
#. **Click** ``Compute FFT`` in the panel's pinned action footer to apply any
   settings you changed. Auto-compute only fills a never-computed run, so this
   click is still how you re-run the transform with new parameters.

Before you click ``Compute FFT``, the docked Fourier panel lets you tune the
grouped FFT workflow directly:

* choose an ``FFT Phase Mode`` first. The ``Info`` button beside it opens an
  in-app explanation of the formulas and interpretation of each mode
* keep ``Subtract average signal`` enabled to remove the weighted pre-FFT
  baseline term before filtering and transformation; this is on by default
* grouped Fourier inputs are also corrected for the muon decay envelope before
  the later mean-subtraction and apodisation steps
* choose ``None``, ``Lorentzian``, or ``Gaussian`` apodisation, then tune the
  filter start and tau values for the intended time weighting
* include or exclude detector groups in the ``Groups`` table before computing
  the transform
* in ``Phase`` mode, either type a single manual phase or enable
  ``Use per-group phase table`` and edit the per-group values
* choose ``Auto method`` (``Peak`` or ``Average``), then press
  ``Fill Phase Estimates`` to estimate one phase per detector group for the
  current dataset
* for averaged grouped spectra, optionally estimate error bars from
  the spread across the selected group spectra

The default FFT leaves **Average errors** off. A peak fit in a window without
positive errors uses **Unit weights** for exploratory estimates. It reports the
**Residual sum of squares** in squared spectrum-amplitude units and omits
parameter errors and the χ² verdict. When the window contains positive errors,
the fit uses those bins with their stated errors and skips bins without positive
errors. A narrower window retains the stated errors on shared bins. The fit
result and exported report record the policy, the frequency span, and how many
bins entered the fit. See :doc:`frequency_domain_fitting` for interpreting a
fitted centre or width.

Automatic computation and overlays
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The FFT spectrum computes automatically the moment you look at it. Opening the
**Frequency Domain** tab — via the plot workspace's tab strip or the toolbar
``FFT`` button — for a run that has never been transformed synthesises a
recipe from the current Fourier panel settings and the run's own detector
grouping, then runs the transform off-thread behind a busy overlay
(*"Computing FFT for run <n>…"*) so the window stays responsive. Switching to
a different run while the Frequency-domain tab is showing does the same: each
never-computed run picks up a fresh spectrum as you select it. ``Compute FFT``,
pinned in the action footer at the bottom of the Fourier panel (always visible,
outside the scrolling settings area), remains the explicit way to re-run the
transform after you change a setting — auto-compute only ever fills a genuinely
empty spectrum, it never overwrites one you have already computed. The button
acts on the full Data-Browser selection and its label counts the scope (see
`Computing for a selection`_).

A **multi-run overlay** extends the same idea to a selection: toggling Overlay
with several runs selected auto-computes every member that has no spectrum yet,
in waves of 25 runs at a time (an overlay status of *"Computing FFT for <n>
run(s)…"*), re-rendering after each wave until every selected run is included.
Runs that cannot compute — no detector groups, or a transform that fails — are
skipped and reported in the status line: *"Overlaying <n> runs; <m> selected
run(s) could not be computed — check their detector grouping and the log."*

The overlay's legend takes its labels from the plot panel's own ``Label:``
combo — the same metadata-field picker the time-domain view uses — so a run
number, field, temperature, or comment identifies each trace. Choosing
``Temperature (K)``, for example, renders each entry as its value alone (for
example ``3.24 K``), which is the natural way to compare, say, an ordered run
against a paramagnetic one and read the line broadening between them directly
off the legend.

Once several spectra are overlaid, **Waterfall** stacks each one onto its own
vertical offset so nearby lines stay resolved instead of overlapping —
see :ref:`waterfall stacking <waterfall-stacking>` for the shared control (it
works the same way here as on the time-domain panel, except that a spectrum's
own baseline stands in for the time-domain hairline).

The first view is also **framed to where the physics is**. A narrow line at
high frequency — a 6 T Larmor line is ~13 G wide at 813 MHz — is framed
*around* (the line centred, the window a few dozen linewidths wide), because on a from-zero
axis it would be sub-pixel. Otherwise the plot frames from the data's lower
edge up to the highest-frequency line that clears the local noise baseline,
and — when the run carries an applied field — at least the expected Larmor
region γ\ :sub:`μ`\ ·B. The widest need wins: a second real line (AFM
satellites, muonium triplet lines, muoniated-radical pairs) is never framed
out, and a weak or low-field line that the peak detection cannot see still
gets a sensible window instead of the full Nyquist span. Spectra also default
to a **zero-pad factor of 4**, so line shapes arrive sinc-interpolated rather
than 2–3 bins wide. Zero padding adds no observations and can change the
sampled maximum. Padded spectral points are correlated. Diagonally weighted
fits and moment errors use heuristic scalar padding rescaling. Fit statistics
and effective degrees of freedom are adjusted, and parameter and moment errors
receive a square-root factor. The reported errors remain conditional on the
displayed spectrum and its processing. **Approximate errors** in the moment
readout and **Approximate spectral fit errors/statistics** in fit results
describe those limits. See :doc:`spectral_moments` and
:doc:`frequency_domain_fitting`. The zero-pad
factor goes up to 64. All of these are first-paint seeds only: your own zoom and settings
are never overridden.

Auto-compute needs detector groups to work from. A run with no groups (or with
every group excluded), or one whose transform genuinely fails, cannot seed a
recipe and instead shows a **centred prompt over the Frequency-domain plot** —
*"No FFT spectrum for this run. Spectra compute automatically when the run has
detector groups — check the grouping and the log, or click Compute FFT to
retry."* — instead of a blank tab. That prompt is the "cannot auto-compute"
state, not a broken transform, and it clears the moment a spectrum is computed.

While the Frequency-domain tab has no spectrum and cannot auto-compute one, the
plot shows the empty-state prompt above and the status line reads ``No FFT
computed for run <n>`` — check the run's detector grouping (and the log for a
failed transform), or click ``Compute FFT`` to retry.

Out-of-date indicator
~~~~~~~~~~~~~~~~~~~~~

A computed spectrum stays on screen when you keep working, so the panel tells
you when the display no longer matches the current settings. Editing any FFT
parameter, or changing the time-domain fit range the transform inherits,
raises an amber banner directly above the action footer::

   Spectrum out of date — <what changed>. Compute FFT to refresh.

The recorded identity includes each histogram's integer and exact time zero,
native bin width, and observed length. In-place edits to these acquisition
fields invalidate cached grouped-count views and mark recorded spectra out of
date, including when a range background's selected observations or automatic
period adjustment changes. Checking this identity reads scalar metadata and array
lengths; it does not scan count values or load acquisition files.

The banner names what changed (for example ``zero-pad factor, apodisation
changed``) and clears on the next ``Compute FFT``. Nothing recomputes
automatically for these two triggers — the displayed spectrum is never
replaced behind your back — and parameters that are inert in the active mode
never flag: a filter τ edit while apodisation is ``None`` does not mark the
spectrum out of date, and a time-range change already absorbed by the
good-statistics tail cap does not either.

Applying a new grouping — or a t0, deadtime, or background change through the
grouping dialog — is handled differently: the FFT spectrum "follows the data"
the same way the time-domain plot does. A spectrum computed under the old
grouping is not merely stale, it is wrong, so applying a regroup discards the
affected runs' FFT spectra and recipes outright (logged as *"Discarded <n> FFT
spectrum(s) computed under the previous grouping; they recompute on next
view."*) and, if the Frequency-domain tab is the active view, recomputes it
immediately rather than leaving the stale banner up. There is nothing to
refresh by hand here — the next view of the run gets a fresh spectrum against
the new grouping automatically.

Computing for a selection
~~~~~~~~~~~~~~~~~~~~~~~~~~

``Compute FFT`` is **selection-scoped**: it computes every run selected in
the Data Browser, or the active run alone when nothing else is selected. The
button's label shows that scope before you click — ``Compute FFT`` for a
single run, ``Compute FFT (3 runs)`` when three runs are in scope — and its
tooltip reads:

   Compute FFTs for every run selected in the Data Browser using the current
   settings. The Groups table's enabled groups apply to every run; phases
   stay per-run.

Every run in scope is recomputed from the CURRENT panel state — apodisation,
padding, display mode, phase mode, and conditioning. The ``Groups`` table's
**enabled groups apply to every run in the selection**, intersected with
each run's own available groups — a series computes with one consistent
group inclusion, and each target's stored ``Groups`` table is updated to
match, so visiting it later shows the propagated inclusion, in sync with its
spectrum. **Phases stay per-run**: each run's phase values come from its own
stored phase table (or defaults). A run whose groups have no overlap with
the enabled set — or that has no detector groups at all — is skipped and
reported in the status line (*"Computed <n> spectra (<m> skipped)."* — the
skipped count appears only when runs were skipped). The implicit
compute-on-view fill and the overlay auto-compute are unchanged: they keep
each run's own stored inclusion; only the explicit button propagates the
panel's. Computation runs off the GUI thread, and on completion the central
workspace switches to the Frequency-domain view and renders the result — the
active run's spectrum, or the full overlay when the Overlay toggle is on
with several runs selected.

This consolidation replaces an earlier **Apply to selection** affordance that
copied the active run's already-computed recipe onto the other selected runs
without reading the live panel state, so a setting changed after the last
``Compute FFT`` was silently left out, and did not re-render the view. That
compute-once-copy-around model is gone: ``Compute FFT`` always reads the
panel as it stands now and always acts on the scope its label names.

Because overlay members can be computed independently — one earlier under
different settings, one auto-filled by the overlay itself — they can drift
out of alignment with each other. When an active overlay mixes spectra
computed under different settings, the panel raises a second banner,
independent of the out-of-date indicator below::

   Overlaid spectra use different settings — Compute FFT to unify.

The comparison is cheap (stored recipe dictionaries only, no recomputation)
and only looks at the runs actually in the overlay; a ``Compute FFT`` with
the mismatched runs selected recomputes them all under one configuration and
clears the banner.

Fitting the displayed spectrum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Once a Fourier spectrum has been computed, the **Frequency** workspace can be
fit through the same **Fit** dock used for time-domain analysis.  The fit target
is the displayed real-valued spectrum.  V1 provides Gaussian and Lorentzian peak
components with constant or linear backgrounds; successful global frequency
fits send ``nu0`` and ``fwhm`` values, plus derived ``B0`` and ``Bwid`` field
equivalents, to the **Parameters** dock for trend analysis.  See
:doc:`frequency_domain_fitting` for the full workflow.

A single-run fit needs a single spectrum, so fitting is blocked while an
:ref:`overlay <gui-fourier-workflow>` is active: the Fit dock disables and reports
*"Multiple spectra overlaid — select a single run to fit in the frequency
domain."* Untick **Overlay** (or select just one run) to fit again.

Phase estimation workflow
~~~~~~~~~~~~~~~~~~~~~~~~~

Phase estimation in the GUI is explicit rather than always-on:

* estimates are only generated when you press ``Fill Phase Estimates``
* the selected ``Auto method`` determines how the single-group FFT phase is
  measured within the current phase-estimation window
* when a field value is available, that window is narrowed around the expected
  precession frequency; otherwise the positive-frequency FFT range is used
* the estimated values are written into the per-group phase table for the
  current dataset only

The phase colour cues in the table are also meaningful:

* blue: the phase value is currently active and will be used
* grey: the phase value is present but not currently active
* green: the phase value was auto-estimated for the current dataset via
  ``Fill Phase Estimates``

Asymmetry makes two explicit design decisions for this workflow, in the
default ``Grouped average`` `Signal source`_:

* Fourier transforms use grouped detector-count signals rather than the FB
  asymmetry trace as the input source. (The ``F−B asymmetry`` signal source is
  the deliberate exception — see `Signal source`_.)
* The frequency-domain plot shows the average of the currently included
  groups rather than separate per-group spectra.

The FFT therefore uses the current grouped/bunched data definition. The
grouped detector-count signal is rebuilt with the current bunching factor
before the transform, and that grouped count signal is lifetime-corrected
before the later subtract-average and filter stages. The FFT bandwidth and
frequency spacing therefore track the effective binned timestep in the same way
they do in WiMDA.

The Fourier panel is scrollable so these controls remain usable when the dock
is narrow.

Frequency-domain plot behaviour
-------------------------------

FFT output is shown on the dedicated ``Frequency Domain`` tab in the central
plot workspace. Spectra draw as **solid lines** — the convention of every
reference muSR package — with a shaded ±1σ band when the spectrum carries
per-point errors (enable ``Average errors`` to compute them), rather than the
time domain's error-bar points. GLE PDF and EPS exports draw a single spectrum's
uncertainty band as an opaque tint over white using the native renderer.
Multiple uncertainty bands on the same plot retain true transparency with Cairo,
as do SVG exports and their PDF preview companions. The scientific sidecars
retain the original values and uncertainties. When the run's applied field is known, a
subtle dashed marker sits at the expected Larmor position γ\ :sub:`μ`\ ·B on
the single-run view, answering "am I looking at the right place?" at a
glance; it is omitted on multi-run overlays and the correlation axis, and it
never appears in GLE/PDF exports (those draw from the data, not the screen).
Each loaded run keeps its own frequency-domain view state in
the session. Opening that tab for a run that has never been transformed
computes its spectrum automatically (see `GUI Fourier workflow`_); a run whose
spectrum cannot be auto-computed — no detector groups, or a failed transform —
shows the centred empty-state prompt on that tab instead — *"No FFT spectrum
for this run. Spectra compute automatically when the run has detector groups —
check the grouping and the log, or click Compute FFT to retry."* Entering the
Frequency-domain view **stays** on that tab whether it is computing, showing a
spectrum, or showing the prompt; it no longer silently falls back to the time
view, so the cue is always where you are looking. The current x-range is
preserved across the switch. (The MaxEnt spectrum tab is unchanged: it is
compute-on-demand, with its own *"No MaxEnt spectrum computed…"* prompt.)

The frequency viewer stores canonical FFT x-data in absolute MHz; the **X
Units** and **Axis:** selectors above the plot choose how it is displayed
(absolute, shift, or ppm — see `Shift axes`_). In the shift modes the plot,
the tick labels, and the x-limit boxes all share one reference-shifted scale.

Exporting the spectrum
~~~~~~~~~~~~~~~~~~~~~~~~

The plot toolbar's ``Export…`` menu offers ``Export to GLE…`` (a compiled
figure with editable ``.gle`` script and data sidecars) and ``Export plotted
data (text)…`` (the sidecar files alone). On the frequency tab both mirror what
is on screen rather than the time-domain idiom:

- **Display units and window.** The x column and the exported axis window are
  written in the current display mode — MHz, Field (G/T), a shift (``shift_G``…),
  or ``relative_shift_ppm`` — matching the on-screen axis. Real axis titles (for
  example ``Field shift B − B₀ (G)`` and ``FFT Magnitude (a.u.)``) replace the
  time-domain labels.
- **Line and band.** A spectrum draws as a solid piecewise-linear line plus a
  light shaded ±1σ band behind it, matching the screen (GLE has no fill
  transparency, so the band compiles as a light tint of the series colour);
  the band is omitted when the spectrum carries no per-point errors.
- **Self-describing sidecars.** Each ``.dat`` names its columns in the header
  (for example ``shift_G  amplitude  error  frequency_MHz``) and keeps the
  canonical ``frequency_MHz`` axis as a trailing column whenever the display
  differs from absolute MHz — including every shift/ppm export — so the raw
  spectrum is always recoverable. A ``START OF FOURIER INFORMATION`` block
  records the display mode, apodisation and zero-pad settings, the axis mode, and
  each spectrum's own reference field.

Implementation summary
----------------------

Asymmetry currently exposes two Fourier workflows:

* the core Python API can transform a supplied time-domain dataset directly
* the desktop GUI uses a WiMDA-style grouped-detector workflow that rebuilds a
  grouped count signal for each included detector group before taking the FFT

In the GUI, the frequency-domain plot transforms one of two signal sources
(see `Signal source`_): by default, the average of the currently included
groups rather than separate per-group spectra; or, for a single
forward/backward detector pair, the run's forward−backward asymmetry directly.
Each loaded dataset keeps its own Fourier phase-table state, so changing runs
restores the phase values, included groups, and auto-estimated markers
associated with that run.

Notation
--------

In this guide, frequency-domain quantities use standard symbols:

* :math:`A(t)` for asymmetry in the time domain
* :math:`\nu` for frequency (MHz)
* :math:`\lvert\mathcal{F}\rvert` for FFT magnitude

Fast Fourier transform (FFT)
-----------------------------

The FFT is the simplest, fastest route to a spectrum: a discrete Fourier
transform of the (real) apodised asymmetry, evaluated by the radix
Cooley–Tukey algorithm [1]_ through :func:`numpy.fft.rfft`. It is a *linear*
transform of the prepared signal. Its scale depends on the input observable,
normalisation, selected support, and window; quantitative interpretation requires
those assumptions to be matched (see `Normalisation`_). Asymmetry takes the
one-sided real transform and derives every display channel — magnitude, real, imaginary, phase — from that one complex
spectrum.

.. code-block:: python

   from asymmetry.core.fourier.fft import fft_asymmetry
   from asymmetry.core.io import load

   dataset = load("data.nxs")

   # Compute FFT — returns (frequencies, real_part, magnitude)
   frequencies, real_part, magnitude = fft_asymmetry(dataset)

   # Plot
   import matplotlib.pyplot as plt
   plt.plot(frequencies, magnitude)
   plt.xlabel(r"$\\nu$ (MHz)")
   plt.ylabel(r"$|\\mathcal{F}|$")
   plt.show()

.. _fft-arrays-without-a-dataset:

Arrays without a dataset
~~~~~~~~~~~~~~~~~~~~~~~~

Not every curve worth transforming is a dataset's default reduction. A custom
detector pairing, a background-corrected or detrended export, a residual, a
hand-assembled model curve — each is a bare :math:`(t, A, \sigma)` triple, and
building a :class:`~asymmetry.core.data.dataset.MuonDataset` around one just to
call ``fft_asymmetry`` puts every use one slip away from mismatched errors or
scales. Three array front doors take the triple directly, matching their
dataset counterparts keyword for keyword:

.. code-block:: python

   from asymmetry.core.fourier.fft import (
       fft_arrays,             # -> frequencies, real_part, magnitude
       fft_complex_arrays,     # -> frequencies, complex spectrum
       prepare_fft_arrays,     # -> the preprocessed time signal only
   )

   frequencies, real_part, magnitude = fft_arrays(
       time, asymmetry, error,
       window="none",
       t_min=0.0, t_max=0.06,
       padding_factor=8,
   )

``error`` is optional (omit it and the error-weighted average subtraction and
fractional baseline fall back to their unweighted forms); every other argument
is keyword-only. This is the frequency-domain counterpart of
:meth:`~asymmetry.core.fitting.engine.FitEngine.fit_arrays` on the fitting side
(:doc:`fitting`), and it shares its shape: the dataset and array paths run one
internal core, so ``fft_arrays(ds.time, ds.asymmetry, ds.error, …)`` returns
exactly what ``fft_asymmetry(ds, …)`` returns — the same frequencies, real part
and magnitude, equal bit for bit with no tolerance, across every window,
padding factor, crop, phase rotation and calibration setting.

The array path checks one-dimensional shape, equal lengths, nonempty inputs,
and finite signal/error values. Both dataset and array paths enforce the same
sampling-grid contract after the inclusive time crop; a refusal raises
``ValueError`` naming the entry point and the transform window.

Sampling grid
~~~~~~~~~~~~~

FFT and Burg spectra require at least two finite, increasing time samples in
the selected window. The DFT assigns physical frequencies to uniformly spaced
samples [15]_. The sampling interval is :math:`\Delta=\operatorname{mean}(\Delta t)`;
the retained positions must satisfy

.. math::

   \max_k |t_k-t_0-k\Delta| \le 10^{-6}\Delta.

This positional bound prevents small interval errors accumulating over a long
record and admits floating-point roundoff for nonzero origins and bin-centre
stamps. At Nyquist a displacement :math:`\delta` changes phase by
:math:`\pi\delta/\Delta`, so the bound limits the corresponding phase error
to about 3 μrad. Frequency assignment still uses the mean interval for every
accepted grid.

Irregular, duplicate, reversed, and undersized grids are refused. The transform
does not sort, interpolate, or silently choose another reduction. For example,
``time=[0,1,2,4]`` raises ``time is not uniformly sampled`` with the offending
sample, its displacement in intervals, and the tolerance. A crop retaining
fewer than two samples reports ``the FFT needs at least 2 to fix its sampling
interval.`` Use **Fixed** binning or resample explicitly before transforming.

Internal count-based diagnostics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fit-wizard fingerprints, FFT peak detection and workflow precession surveys
preserve an already uniform input curve. For a nonuniform **Variable** or
**Constant error** histogram observation, they prepare a separate counts-first
view with **Fixed** native bins: factor 1, merge 1. The captured base binning,
toolbar merges, centre-selected crop and later complete merges first resolve to
their actual native edges. Only that retained contiguous support is expanded
into native bins; discarded tails and bins outside the selected observation
are not restored. The source reduction and its displayed curve remain intact.

This view uses the captured detector pair and exclusions, periods/arithmetic,
alpha/beta, exact t0 and good bins, corrections, reference exposure and retained
variance. Its provenance records the source observation, fixed-bin policy,
effective recipe, actual interval/origin/support and transform window. Duration,
resolution and Nyquist describe this diagnostic grid. They do not certify the
adequacy of centre-point model evaluation on a coarsely binned fit.

A nonuniform curve without captured histogram context retains the sampling
refusal above. Attaching a Run or recipe to a custom curve does not grant
count replay; rotated and projected quantities need their own supported
observation context. Empty, singleton or undefined native ratio support does not
produce a substitute zero spectrum. Defined boundary ratios, including one empty
bank with a nonempty counterpart, retain the canonical values/display errors and
the same FFT support as Fixed controls. Gaussian zero-variance omission is a
separate fit rule; it does not ban those finite source-FFT samples. These limits concern the requested
diagnostic, not file loading or ordinary nonuniform reduction.

For residual spectra the same fitted model and parameters are evaluated on the
separate fixed count view. The fit objective, selected points, degrees of freedom,
parameters/covariance and stored residual times/errors remain those of the fitted
observations; RMS and runs use those original residuals. Nonuniform original
residuals have no acquisition-lag autocorrelation. A sampled-only detrend array
cannot be moved to new times: supply an evaluable model or a uniform curve.
There is no interpolation, gap filling or refit on the diagnostic grid, and no
new claim of calibrated spectral uncertainty or coverage.

.. note::

   **The FFT is scale-linear: percent in, percent-scaled spectrum out.**
   Nothing on the array path rescales the input, so the spectrum carries
   whatever asymmetry scale the curve did — the percent (0–100) convention
   :attr:`~asymmetry.core.data.dataset.MuonDataset.asymmetry` uses, or the
   dimensionless fraction :math:`A \in [-1, 1]` that
   :func:`~asymmetry.core.transform.asymmetry.compute_asymmetry` and
   :func:`~asymmetry.core.transform.rebin.binned_fb_asymmetry` return. The two differ
   by a factor of 100 in every amplitude and area you read off the result. See
   :doc:`asymmetry_units`. (``amplitude_calibration=True`` is the one place a
   scale is *asserted*: it targets the percent convention, so feed it a
   fractional-footing signal — see `Normalisation`_.)

.. _fft-baseline-removal:

Baseline removal: mean or trend
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``subtract_average_signal`` removes a **constant** — the inverse-standard-error
(:math:`1/\sigma`) weighted average of the cropped signal. A signal that *relaxes* across the record does
not ride on a constant, and the trend the mean leaves behind dumps power into
the low-frequency bins, where it can swamp a genuine line. ``detrend=`` removes
a trend instead, on both the dataset and the array front doors:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - ``detrend``
     - Effect
   * - ``None``
     - The default. No detrend; ``subtract_average_signal`` behaves as it
       always has.
   * - ``int`` :math:`n`
     - An **error-weighted least-squares polynomial** of order :math:`n` is
       fitted to the cropped, post-fractional signal and subtracted. Orders
       ``0``–``3`` only.
   * - callable
     - ``f(time) -> baseline``, subtracted verbatim, for removing a slow model
       fitted elsewhere. It receives the cropped time axis and must return an
       array of the same shape.

.. code-block:: python

   # A relaxing zero-field signal: remove the trend, not the mean.
   frequencies, real_part, magnitude = fft_arrays(time, asymmetry, error, detrend=2)

``detrend`` is applied **instead of** the average subtraction, never after it —
a fitted polynomial already subsumes the mean. ``subtract_average_signal``
therefore defaults to ``None``, meaning "the historical ``True``, unless
``detrend`` takes over"; passing ``detrend=`` together with an explicit
``subtract_average_signal=True`` raises ``ValueError`` rather than guessing an
order for the two.

.. warning::

   **Keep the polynomial order low.** A polynomial flexible enough to follow
   the oscillation will remove *it* rather than the trend it rides on — a cubic
   over half a cycle deletes the line almost entirely. Orders above 3 are
   rejected for that reason; if a cubic is not enough, crop the record or
   subtract a fitted model through the callable form.

Signal source
~~~~~~~~~~~~~

The Fourier panel's ``FFT Phase Mode`` section starts with a **Signal
source** choice — which time-domain signal is transformed, before any of the
apodisation or phase-mode controls below are applied:

* ``Grouped average`` (the default) — *"Average of each detector group's
  lifetime-corrected FFT."* This is the WiMDA-style workflow the rest of this
  page describes: rebuild each included group's signal, FFT it, and average
  the results.
* ``F−B asymmetry`` — *"FFT of the forward−backward asymmetry signal (as
  plotted in the time domain) — cleaner for a single detector pair."* Rather
  than averaging every group's own FFT, this transforms the single
  forward−backward asymmetry curve from the recorded grouping, α, and binning.
  This source requires a uniform retained time grid. Binning **Fixed** supplies
  one; unequal bins from **Variable** or **Constant error** are refused.
  The shared F/B preparation applies requested deadtime and background
  corrections before forming the ratio. This differs from transforming
  each group's lifetime-corrected count signal.

The sources transform different observations, with different baselines and
noise. Choose the source for the intended observable; no universal contrast
improvement or independence of overlapping detector groups follows.

Switching source flags the displayed spectrum out of date, and the ``Groups``
include/phase table becomes inert (and is disabled, not hidden, so the values
survive a switch back) in F−B mode, since a single already-combined curve is
being transformed — the per-group table cannot affect it. Grouping and α
changes still flag the spectrum out of date in F−B mode, because they change
the underlying forward−backward curve; the global ``Phase`` field and
``t0 Offset (μs)`` still apply in the phase-correcting display modes either
way. The two sources are also distinguished in overlays: a spectrum computed
from F−B asymmetry is labelled ``<run> F−B`` rather than ``<run> Average``, so
a multi-run overlay's legend (`GUI Fourier workflow`_) shows at a glance which
runs used which source.

Group-phase estimation and matched apodisation preparation honour worker
cancellation while resolving reference timing and between groups. A cancelled
job leaves the phase table or filter settings unchanged and clears its busy
status; it does not publish a partial suggestion.

Filter / apodisation
~~~~~~~~~~~~~~~~~~~~

Apodisation trades frequency resolution for reduced leakage. An exponential
(Lorentzian) window is matched to exponential relaxation, and a Gaussian
window to Gaussian broadening; both broaden the Fourier line. ``None`` is
appropriate when the
signal-to-noise is high enough that the line broadening from apodisation
would dominate the intrinsic widths. The panel starts with ``None``
selected — choose the filter matched to the expected lineshape rather
than leaving the default in place out of habit. **Auto Phase** estimates a
common phase through the actual sampling and apodisation of each detector
group. It retains the measured FFT and refuses estimates that are weak,
incompatible, or sensitive to processing choices. The manual per-group
phase table remains appropriate when component phases are known or a common
phase is not justified. Maximum entropy reconstruction (see `Maximum entropy
method`_ below) is an alternative when the usable time window is too short
for an FFT to resolve the required features.

.. note::

   **A processed linewidth includes the processing response.** Multiplying a
   time signal by an apodisation window convolves its complex Fourier transform
   with the window transform. Finite record length and the instrument timing
   response also affect line shapes. Taking the modulus or power, removing a
   baseline, or reconstructing with MaxEnt adds further estimator dependence;
   widths do not generally combine by simple subtraction.

   A Gaussian or Lorentzian fit to the displayed real spectrum measures that
   **processed peak**. The frequency-fit models do not automatically include
   the apodisation or instrument response and do not recover an intrinsic
   width simply by fitting (:doc:`frequency_domain_fitting`). Infer a physical
   width from a prediction that includes the relevant processing and response,
   or from an appropriate time-domain model. Check sensitivity to the usable
   time window and apodisation, and distinguish angular-frequency widths from
   cyclic-frequency FWHM [6]_.

.. image:: /_generated/screenshots/apodisation_comparison.png
   :alt: Apodisation comparison on a YBCO vortex-lattice TF FFT, showing
      None, Gaussian (Filter τ = 4.0 µs), and Lorentzian (Filter τ = 3.0 µs)
      apodisation side by side
   :width: 100%

*Same YBCO vortex-lattice run, same* **Compute FFT** *click, three*
**Apodisation** *settings from the Fourier panel's controls: the*
``None``/``Gaussian``/``Lorentzian`` *radios with* ``Filter τ (µs)`` *set*
*to 4.0 and 3.0 µs respectively. Going from left to right the Larmor peak*
*loses height and gains width — the resolution the filter trades away —*
*while the sidelobe ripple away from the peak flattens out, exactly the*
*resolution-for-leakage trade the processing-width note describes.*

The FFT panel exposes three apodisation modes. WiMDA's original manual,
Sec. 9, documents the same broad filter choices and a delayed start [4]_; it
does not establish identical filter equations or preprocessing defaults:


* ``None``
* ``Lorentzian``
* ``Gaussian``

along with:

* ``Filter start (µs)``
* ``Filter τ (µs)`` — the filter time constant

For a Lorentzian filter, Asymmetry uses two cases:

.. math::

   A_f(t) = e^{-t/\tau} A(t) \qquad \text{when } t_\mathrm{start} = 0

.. math::

   A_f(t) = \frac{1 + e^{-t_\mathrm{start}/\tau}}{1 + e^{(t - t_\mathrm{start})/\tau}} A(t)
   \qquad \text{when } t_\mathrm{start} > 0

The Gaussian mode uses the same softened start with squared arguments.
``Subtract average signal`` is applied before the filter (see `Baseline removal: mean or trend`_ for
the alternative when the signal relaxes).

.. _fft-early-time-apodisation:

Early-time work: never use a taper
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The three modes above are **filters**: with ``Filter start = 0`` they are
weight-1 at :math:`t = 0` and decay from there, so they leave the beginning of
the record intact. The core API additionally accepts the two legacy
whole-trace **tapers**, ``window="hann"`` and ``window="cosine"``, and these
behave completely differently — they are exactly zero at the first sample and
climb as :math:`(t/T)^2`, so they *delete* the first few percent of the record.

.. danger::

   **A symmetric taper deletes early-time signal, and a heavily damped
   oscillation lives entirely there.** When the envelope's lifetime is a small
   fraction of the record — :math:`\lambda \gg 1/T` — a Hann or cosine window
   multiplies the whole signal by ~0 and the line vanishes into the noise
   floor. The same data can be many standard deviations significant with no
   window at all. This is not a resolution/leakage trade: it is the signal
   being thrown away.

Tapers are for the opposite regime — late-time, narrow-line work, where the
oscillation survives the whole record and the truncation sidelobes are what
you are fighting. For a heavily damped line use one of:

* ``window="none"`` with a time crop (``t_max``) that ends where the signal
  does. Zero-pad (``padding_factor``) to interpolate the resulting short
  transform onto a readable grid;
* the exponential filter — ``window="lorentzian"`` with
  ``filter_time_constant_us`` :math:`\approx 1/\lambda` and
  ``filter_start_us = 0``. This is the **matched** apodisation for a
  Lorentzian-broadened line: weight-1 at the start, and it maximises the
  line's peak signal-to-noise (at roughly double its apparent width, so do not
  read a width off it — see the note at the top of this page).

Asymmetry checks for this case actively. After apodisation, the shared FFT
preprocessing measures how much of the error-weighted power **above the noise
floor** lies in the leading 15 % of the record and how much of that the window
keeps; when it is concentrated early (≥ 75 %) *and* the window removes most of
it (keeps ≤ 20 %), it raises
:class:`~asymmetry.core.fourier.apodisation.ApodisationEarlySignalWarning`
naming both numbers and both alternatives. The warning is advisory — nothing
about the returned spectrum changes — and it reaches the dataset and array
front doors alike, because it lives in the preprocessing they share. The
thresholds are calibrated so that ``window="none"`` and the exponential filter
(which keeps ~half the early power at the matched τ = 1/λ, and a third of it
even at τ = 0.5/λ) never trip it, and neither does a conventional
transverse-field record whose line is alive across the whole window.

That test is applied **twice**: once to the signal's own power, and once to the
power that remains after a slow baseline is subtracted. The second pass is the
one that matters in practice, because a real ordered-state record is never a
bare damped cosine — the oscillation rides on a slowly relaxing tail (the
powder tail), often of larger amplitude. No constant or low-order baseline
removal takes out that tail's residual curvature, so its power spreads across
the whole record and *dilutes* the concentration statistic: a record whose
taper had kept a ten-thousandth of the oscillatory content still read only 0.41
on the whole-signal measure, well under the trigger. Removing the slow
component first asks the question the guard means to ask — where does the
*oscillatory* power live, and how much of it survives? — and the same record
then reads 0.998.

.. note::

   The slow baseline is an error-weighted moving mean whose kernel spans the
   early window (15 % of the record), so it passes any oscillation with more
   than a handful of cycles across the record while tracking the tail. A very
   slow oscillation — fewer than about seven cycles — is partly absorbed into
   the baseline and so is less visible to that pass; the whole-signal pass
   still sees it, and a missed warning is the safe direction for an advisory
   check. The guard also stands down on a low signal-to-noise record: it
   measures a *time-domain* power concentration, which noise flattens. In
   testing it fires down to a per-bin peak signal-to-noise of roughly 3.5.

Measuring power *above the noise floor* rather than raw power is what makes the
check independent of binning. Raw :math:`|s/\sigma|^2` carries a contribution of
one per bin from noise alone, so the pedestal — and with it the dilution of the
concentration ratio — grew with however finely the record happened to be binned,
while a genuine signal's excess is unchanged by rebinning. The same data could
pass or fail on its binning alone. Subtracting the noise expectation removes
that dependence, and the verdict is now stable across a sixteenfold binning
range.

Because individual bins can fall below the noise expectation, the total excess
can come out consistent with zero. The guard then reports **insufficient
statistics** rather than a verdict: it declines to judge instead of reading a
concentration ratio off a sum that is indistinguishable from noise. That state
is distinct from a confident "this apodisation is fine", and is what keeps pure
noise from ever producing a warning at any binning.

.. warning::

   **The guard is a safety net, not a detector.** It works on the record's power
   profile in the *time* domain, which is a far blunter instrument than the FFT
   you are about to compute: the transform recovers a line by summing it
   coherently, gaining :math:`\sqrt{N}` on the noise, while a power statistic
   cannot. A weak, heavily damped line on a finely binned record can therefore be
   clearly visible in an unwindowed spectrum and still carry too little excess
   power for the guard to say anything — it will report insufficient statistics
   and stay silent. **Silence is not an assurance that your apodisation is
   safe.** For early-time work, choose the apodisation deliberately by the rules
   above rather than waiting to be warned.

Matched-filter suggestion
~~~~~~~~~~~~~~~~~~~~~~~~~

The Apodisation section's ``Suggest from data`` button estimates the matched
filter for the spectrum's dominant line and **fills the fields without
applying anything**: it selects the filter mode, writes the matched
``Filter τ (µs)`` (shown in the green auto-filled colour until you edit it),
and reports what it did in the status line —

   *Suggested Lorentzian τ = 2 µs, matched to the 2.7 MHz line — maximises
   peak S/N, ≈2× its apparent width.*

The out-of-date banner then flags the displayed spectrum, and your explicit
``Compute FFT`` applies the filter. Nothing is ever auto-applied: a matched
filter maximises the line's peak signal-to-noise at the cost of roughly
doubling its apparent width, which is a trade you should make knowingly —
never measure linewidths or moments from a spectrum filtered this way without
accounting for it (the spectral-moments readout shows a caveat on apodised
spectra for exactly this reason).

The estimate is made from the **unapodised** power spectrum, whatever the
current filter setting: the dominant line inside the field-narrowed search
window (the same window automatic phase estimation uses) is measured at half
maximum, and the matched time constant follows from the line shape —
``τ = 1/(πΓ)`` for a Lorentzian of power-spectrum FWHM ``Γ``, with the
equivalent (Dawson-corrected) relation for a Gaussian. If the ``Gaussian``
filter mode is selected the match is Gaussian; otherwise Lorentzian.

Detection is two-stage. A cheap check first looks for a line that already
towers over the raw spectrum's noise floor. A line that is genuinely present
but sits below that — for example an un-windowed, lifetime-corrected record
whose late-time noise is amplified by the deadtime/decay correction — can
still be invisible in the raw spectrum while remaining detectable: the
fallback search itself smooths the spectrum at a range of candidate
linewidths (anchored to the spectrum's real frequency resolution, not the
zero-padded display grid, so it cannot mistake padding-correlated noise for
a line), so a line buried in an un-apodised spectrum's noise floor is still
found. "No clear line" now means no line at any scanned width — only then,
or when the dominant line is resolution-limited (its width is the
transform's, not the sample's), does the status read *"No clear line to
match — leave apodisation off."* and nothing is filled.

.. caution::

   **The suggester reasons from the spectrum only, and cannot see a dead
   time-domain envelope.** If the spectrum it is given was itself computed
   under a taper that already deleted the early-time signal
   (`Early-time work: never use a taper`_), the line it is asked to match is
   simply not in the data it can see, and it will report "no clear line" on a
   record that is many-sigma without the taper. It never suggests a taper — the
   two kinds it returns are the weight-1-at-:math:`t = 0` filters, which are
   safe for early-time work — but it will not tell you that a taper is why it
   found nothing. That is what
   :class:`~asymmetry.core.fourier.apodisation.ApodisationEarlySignalWarning`
   is for.

How the GUI FFT is built
~~~~~~~~~~~~~~~~~~~~~~~~

The docked Fourier workflow in the desktop application is intentionally more
specific than the low-level API:

* by default (``Grouped average``) the FFT input is the grouped detector-count
  signal, not the forward/backward asymmetry trace; the ``F−B asymmetry``
  `Signal source`_ transforms that asymmetry trace instead
* the grouped signal is rebuilt from the current grouping and current bunching
  factor every time the transform is computed
* grouped-count inputs are corrected for the muon lifetime envelope before the
  later mean-subtraction and apodisation stages
* the active time-domain fit range is used as the FFT time window when a fit
  range is present
* zero padding is applied after the selected time window and preprocessing are
  fixed

This means the Fourier spectrum shown in the GUI is tied directly to the
current grouped analysis state, rather than being a generic transform of
whatever line is currently plotted in the time-domain view.

Background subtraction for the FFT input
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Because the FFT input is rebuilt from the current grouping, the background
mode you set in the grouping dialog applies to the transform too — there is no
separate FFT-only background control. A flat uncorrelated background matters
here more than anywhere else: the grouped signal is lifetime-corrected by
:math:`e^{t/\tau_\mu}` before the FFT, so a constant rate :math:`b` becomes a
*growing* :math:`b\,e^{t/\tau_\mu}` ramp that dumps spurious power into the
low-frequency bins. Subtracting :math:`b` at the count level, before the
lifetime correction, removes that ramp and flattens the baseline.

Which background option when:

* **None** — the default, and the right choice at a pulsed source whenever the
  flat rate is consistent with zero (the ISIS duty factor suppresses it to
  "virtually unmeasurable"; see Blundell *et al.*, *Muon Spectroscopy: An
  Introduction* (Oxford University Press, Oxford, 2022), §14.3). Start here.
* **Tail fit** — fits a muon exponential plus a flat rate to the late-time
  counts and subtracts the flat part. This is the option for **pulsed data**,
  when no suitable signal-free interval is available. The fitted observations
  are the late half of selected good-data support on native bins. Asymmetry fits it
  by Poisson maximum likelihood (correct for the few-count late-time bins) and
  flags a result below two standard errors as consistent with zero — at ISIS
  expect exactly that, with a significantly non-zero value being a diagnostic
  (dark counts, light leaks, surviving upstream decays).
* **Range average** — averages an explicitly selected signal-free interval. The natural estimate
  at a **continuous source**, where the muon arrives at a sharp prompt peak and
  the bins before it can measure the background directly. Explicit intervals
  remain available regardless of source identity; a zero-t0 acquisition requires
  an authored interval. Only automatic defaults receive native-bin period
  adjustment. Grouped Fourier translates the same acquisition bounds to its
  signal grid without changing observation membership.
* **Fixed** — subtracts a per-group constant you supply, for when the level is
  known independently.
* **Reference run** — subtracts a separately measured reference (sample holder,
  silver, laser-off) scaled by the good-frame ratio, for a *structured*
  background rather than a flat rate.

The same estimate is shared between the time-domain reduction and the FFT
input, so the value the grouping dialog previews is exactly what the transform
subtracts.

.. _fourier-phase-estimation:

FFT phase modes
~~~~~~~~~~~~~~~

A phase rotation separates the absorptive and dispersive quadratures of an
oscillatory signal. The displayed channels are:

* ``(Power)^1/2``: magnitude :math:`|F|`.
* ``Phase Spectrum``: raw spectral angle.
* ``Cos`` and ``Sin``: the uncorrected real and imaginary quadratures.
* ``Phase``: real projection using the manual phase and per-group phase table.
* ``Auto Phase``: real projection after fitting a common physical phase to
  each selected detector group separately.

Only ``Phase`` uses the manual ``Phase (deg):`` field, the phase table, and
``t0 offset (μs):``. ``Fill phases`` estimates manual table values using the
peak-bin or power-weighted circular-mean method selected by ``Auto method:``.
**Auto Phase settings** are separate from those manual estimates.

For a signal written as :math:`\cos(2\pi\nu t+\phi)`, time is in μs,
frequency in MHz, and model phase :math:`\phi` is in radians. The manual FFT
controls use degrees. The raw DFT starts at the first retained sample
:math:`t_s`, so an isolated line carries phase :math:`\phi+2\pi\nu t_s`.
Manual correction multiplies it by
:math:`\exp[-i(\phi_{\rm manual}+2\pi\nu\delta t_0)]`, with the degree value
converted to radians and the supplied offset :math:`\delta t_0` in μs.
**Auto Phase** explicitly accounts for :math:`t_s` relative to the resolved
t0; it does not fit a freely adjustable clock ramp. Moving the origin to
:math:`t'=t-\Delta` changes a cosine phase to :math:`\phi'=\phi+2\pi\nu\Delta`.
A source-response origin conversion is a further explicit convention, described
in the pulse-response discussion below. Group labels or a table of fitted
phases alone do not establish orthogonal physical detector axes.

Use **Auto Phase** for resolved oscillations whose spectral components share
one initial phase and have nonnegative amplitudes. Complex spectral fitting
[11]_ and separable least-squares optimisation [12]_ motivate the formulation;
the sampled response and the suitability checks are adaptations for this
workflow. The method does not assume that a broad magnetic distribution or
an asymmetric vortex line consists of one or two Lorentzians.

Select **Auto Phase**, then click **Compute FFT**. Each detector group is
phased before the corrected measured real channels are averaged, so opposing
detector phases do not cancel before estimation. The display uses the percent
amplitude convention described in `Normalisation`_. The fitted positive distribution is used to estimate phase;
it does not replace the measured FFT or remove its noise and wings.

.. image:: /_generated/screenshots/fourier_auto_phase.png
   :alt: Auto Phase settings and a completed phase-corrected FFT of synthetic detector counts
   :width: 100%

The **Auto Phase settings** controls are:

* ``Fit band min (MHz):`` and ``Fit band max (MHz):`` bound the positive
  frequency distribution used in the fit. ``Auto`` selects a neighbourhood
  of the dominant resolved oscillatory peak. A supplied bound restricts that
  search. Include the complete feature rather than clipping its shoulders.
* ``Phase tolerance (deg):`` bounds the conditional standard error and the
  change in estimated phase when the lattice, band, or window is varied.
  Its default is 5°. It is an analysis tolerance, not a confidence level.

The fit also uses measured native FFT bins outside the component band to
constrain finite-record leakage: a guard of three band widths on each side,
limited by DC and Nyquist. The report records both the component band and
this observation band. A strong neighbouring line in a guard can invalidate
a restricted component band; include it in the component band if it shares
the phase, or use a manual correction. Very broad component bands are
refused to keep the numerical work bounded.

The scripted grouped-spectrum API uses the same settings and checks:

.. code-block:: python

   from asymmetry.core.fourier.spectrum import (
       GroupSpectrumConfig, compute_average_group_spectrum,
   )

   config = GroupSpectrumConfig(
       display="phaseOptReal",  # Recipe identifier for Auto Phase.
       window="lorentzian", t_max_us=6.0,
   )
   spectrum = compute_average_group_spectrum(run, config)
   report = spectrum.metadata["fourier_phase_fit"]

The run supplies the current grouping, timing, and background assumptions.
All FFT display modes preserve the same resolved good-time interval. The
inclusive good-bin bounds are indices on the aligned counts at the run's
declared t0. Grouped FFTs align all named groups to one reference; if that
reference differs, the bounds and exact t0 move together by the reference
offset. The selected detector samples and their physical times are preserved,
including with a manual timing override. **Auto Phase** uses this shared
preparation, so changing the display mode preserves its input window.
The report retains the actual populated sample count, first sample time,
sample interval, component and observation bands, and each accepted estimate.
All named groups must have valid acquired-channel membership, including
auxiliary groups; see :doc:`detector_grouping` for the shared reference contract.

An empty, reversed, or unsupported requested interval raises an error; the FFT does not
replace it with the full signal. Missing or null declared t0 uses the resolved
selected anchor. Explicit bounds are translated once onto the cropped observed
grid, and absent endpoints select the corresponding observed limit.

Signal significance is the total fitted positive amplitude divided by its
conditional standard error, including covariance with the estimated phase.
The engineering threshold is eight; it is not a calibrated false-positive
probability after model selection. This contrast avoids diluting the signal
merely by adding empty observation guards.

The method also checks resolved oscillations, fitted edge mass, model
residuals, competing phase solutions, numerical conditioning, and
sensitivity to processing. Finite lattice resolution can also prevent a
noise-compatible fit. A rejection explains how to inspect the band or
signal model; it does not substitute an uncorrected curve or silently omit
a detector group. A small residual alone is insufficient evidence for a
meaningful phase. Weak relaxation signals, unresolved low frequencies,
signed components, and components with different initial phases can require
a different model or manual phasing. Acceptance concerns the recorded fit
and observation bands; applying that phase elsewhere in the FFT relies on
the common-phase assumption outside the fitted region.

Auto Phase also refuses a group before fitting when its samples or
uncertainties are not finite across the time window, or when ``Subtract
average signal`` is off: the response model has no constant term, so an
unsubtracted baseline would leak into the fitted bins. With several runs
selected, a refusal affects only its own run; the others are computed and
the status line names each refused run.

The summary reports each group's phase, conditional standard error, and
largest processing change. The statistical error propagates the supplied
independent sample errors through mean subtraction, apodisation, and the
FFT, retaining the resulting spectral correlations. It is a local
approximation conditional on the fitted positive distribution. It excludes
changes in the active coefficients, model misspecification, and systematic
uncertainty in timing or background subtraction; it is not a complete
confidence interval.

Estimation runs in the cancellable FFT worker. Saved automatic-phase recipes
retain their settings and result diagnostics; **Compute FFT** explicitly
regenerates the measured spectrum. Opening a project or changing plot views
does not start an expensive phase fit. Zero padding changes the displayed
interpolation; estimation uses the native Fourier grid.

.. dropdown:: Derivation: a common phase through the sampled response

   Write the real oscillation as

   .. math::

      y(t_k)=\sum_j a_j\cos(2\pi\nu_jt_k+\phi),\qquad a_j\geq0.

   The sample times :math:`t_k=t_s+k\Delta t`, window :math:`w_k`, and
   normalised mean-subtraction weights :math:`u_k` are recorded from the
   actual FFT preparation. Let :math:`m_j=\sum_k u_k e^{2\pi i\nu_jt_k}`
   (zero when mean subtraction is disabled), and define the relative-time
   window transform
   :math:`W(\nu)=\sum_k w_k e^{-2\pi i\nu k\Delta t}`. The complex response
   of one positive component is

   .. math::

      H_j(\nu,\phi)=\tfrac12\left[
      e^{i\phi}\left(e^{2\pi i\nu_jt_s}W(\nu-\nu_j)-m_jW(\nu)\right)
      +e^{-i\phi}\left(e^{-2\pi i\nu_jt_s}W(\nu+\nu_j)-m_j^*W(\nu)\right)
      \right].

   Both sidebands and the known constant subtraction therefore enter the
   fit. Nonnegative least squares eliminates :math:`a_j` for each trial
   :math:`\phi`; a deterministic circular search estimates the common phase.
   The component lattice is refined within a fixed work bound, and the
   component-band and window variants test its sensitivity. The displayed
   channel is the measured relative-time FFT :math:`S` rotated as

   .. math::

      R(\nu)=\operatorname{Re}\left[
      S(\nu)e^{-i(\phi+2\pi\nu t_s)}\right].

   The known sample-origin term is separate from the estimated phase;
   there is no freely fitted timing ramp or spectral baseline.

Compared with other programs
++++++++++++++++++++++++++++

Manual constant phase uses a negative complex rotation. A recorded musrview
1.12.1 (``708f777b``, ROOT 6.40.04) type-0 control at 0° and 37° checks that
relation on observed real/imaginary bins 0–493 within float32 storage precision;
its final bin 494 remains unrotated and is retained as a difference. Background
200000 counts, 0.01 μs sampling, t0 zero, packing one, 0.03–9.93 μs support,
no apodisation, and no requested padding define this bounded control. It does
not establish absolute Fourier scale or endpoint/error agreement. musrFT's
tested data-file dump and graphic phase options leave their exported values
unchanged. See :doc:`/explanation/comparison` for evidence classes and conditions.

Automatic phase methods need not optimise the same physical or numerical
criterion. The entropy method of Chen *et al.* [14]_ minimises a derivative
entropy with a negativity penalty. Sawall *et al.* [13]_ combine phase and
baseline estimation with a normalised multi-objective criterion.
**Auto Phase** fits the measured complex response with one common phase,
explicit sampling, and nonnegative component amplitudes. These are
comparisons of published formulations; they do not establish numerical
agreement with a particular release of another program. Manual phase-table
and maximum-entropy workflows remain separate analyses.

Required observations and prepared inputs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Grouped Fourier averages prepare the selected group cohort together, including
all raw bins consumed by background estimation and upstream conditioning,
normalisation, centring, and phase fitting. A final time or frequency display
exclusion does not automatically remove these dependencies. **F−B asymmetry**
uses the existing F/B reduction directly and ignores the group selector.

MaxEnt resolves selected groups and its effective time binning before preparation.
Endpoint time limits select merged-bin centres on the existing grid. Interior
exclusions still contribute to the weighted baseline before their errors are
inflated. Active background estimator samples remain required even outside the
selected time segment. Neither this scope nor the retained measured/supplied
variance introduces a new likelihood or a physical deadtime uncertainty model.

A missing required File coefficient skips correction for every participating
sample/reference input in the requested average or reconstruction. An unused
missing entry cannot suppress correction; a required inverse pole remains an
error. Prepared grouped products are bound to their source arrays, scope,
cohort, and correction settings, and reject reuse for a different request.
By default the common spectral t₀ retains the shared grid defined by all effective authored
groups; unselected timing metadata can define this grid without making those
counts or deadtime coefficients correction inputs.
External reference caches identify the requested run as well as the consumed
file's identity and modification metadata; edits to an unused loaded copy do not replace that source. This stat
contract cannot detect rewrites preserving all recorded metadata. Resumed
MaxEnt state also identifies its actual prepared observations.

The requested domain is described in :ref:`comparison-deadtime-scope`;
identical solver inputs or correction/selection order across reference programs
are not established here.

Normalisation
~~~~~~~~~~~~~

The grouped FFT uses a finite-window level estimate and a percent amplitude
convention. These make spectra easier to compare under matched preparation;
they do not establish an absolute polarisation calibration.

Let :math:`C_g(t)` be a group's aligned counts after the requested deadtime and
background operations. Lifetime correction gives
:math:`L_g(t)=C_g(t)\exp(t/\tau_\mu)` and multiplies its standard error by the
same factor. Removing this envelope does not determine detector efficiency,
a physical background, or the true population level. In particular, an
oscillation or relaxation can have a nonzero mean over a finite selected window.

The grouped FFT and MaxEnt workflows request an uncentred lifetime signal.
The grouped helper's optional arithmetic centring is not applied in either
workflow; each uses its own preparation:

* **Fractional FFT footing.** After the inclusive time crop, the level is
  :math:`\widehat L=\sum_k L_k/\sigma_k\,/\sum_k1/\sigma_k`, using positive
  finite supplied errors. With no usable error weights it is an arithmetic
  mean over finite samples. The signal and errors are divided by this level
  when it is finite and positive. Otherwise the spectrum retains raw footing,
  with the outcome recorded; its height must not be read as percent polarisation.
  Optional **Subtract average signal** then removes the :math:`1/\sigma`
  weighted mean before apodisation. Polynomial detrending instead uses
  inverse-variance least squares; it is a different operation.
* **FFT coherent-gain correction.** For amplitude displays the complex transform
  receives :math:`100\times2/\sum_k w_k`, with :math:`w_k` the actual filter
  weights on populated, unpadded samples [7]_. This compensates the window sum
  for a resolved isolated undamped positive-frequency line, away from DC and
  Nyquist, when opposite-frequency leakage is negligible. With a known or
  adequately estimated level and a sampled line frequency, the intended scale
  is :math:`100A` for fractional cosine amplitude :math:`A`. All canonical
  amplitude channels share this scale; **Power** is squared, in :math:`\%^2`.
* **MaxEnt starting level.** MaxEnt uses the inverse-variance level
  :math:`\widehat L_{\rm ME}=\sum_k L_k/\sigma_k^2\,/\sum_k1/\sigma_k^2`
  on its selected valid observations, preparing :math:`L/\widehat L_{\rm ME}-1`
  and scaled errors for its own forward model. Interior exclusions are
  de-weighted after this level is estimated. This is a starting normalisation,
  not an independent measurement of an oscillating run's true population.

Window length, off-grid frequency, damping, phase, noise, mean removal, and
leakage can all change the sampled maximum. The implementation applies the
same factor of two even at DC and Nyquist; the isolated-line amplitude
interpretation does not cover those endpoints. Zero padding leaves the
window sum fixed and samples the finite-record transform more finely. It adds
no observations or resolution and can move the sampled maximum. Neither a
universal conserved peak height nor a universal conserved magnitude area
follows from coherent-gain correction. For amplitudes or widths, use a model
whose preparation and response match the observations; spectral uncertainty
and moment interpretation retain the limits in :doc:`spectral_moments` and
:doc:`frequency_domain_fitting`.

Compared with other programs
++++++++++++++++++++++++++++

WiMDA's original manual, Sec. 9, describes grouped Fourier averaging, filters,
and padding [4]_. The musrfit FOURIER block describes MSR transform settings.
The musrFT CLI's ``-lc``/``--lifetimecorrection`` option supplies the scale
control used by the recorded 1.12.1 case. That result establishes its response
on the named inputs, without identifying an arithmetic-mean level estimator
or all Fourier paths. Mantid's `RemoveExpDecay v1
<https://docs.mantidproject.org/nightly/algorithms/RemoveExpDecay-v1.html>`_
(6.16 development documentation snapshot) divides lifetime-corrected data by a
fitted constant and subtracts one. Its documented formula does not establish
that fit's weights or a universal FFT amplitude convention.

Asymmetry's level equations above describe its own conventions. These method
pointers do not establish matched native FFT errors, absolute polarisation,
or MaxEnt reconstruction equivalence. A bounded native Mantid
6.16.1 point-data FFT control agrees with a direct DFT after matching its interval scaling and full-modulus output; this does not
verify PhaseQuad or MaxEnt. The standalone pulse-kernel
comparison below has its own narrower scope. See
:ref:`spectral conventions <comparison-spectral-conventions>` for the methods map.

Unit-area field distribution
++++++++++++++++++++++++++++

Ticking **Unit area (field distribution)** in *FFT settings* presents a
magnitude-family spectrum as a field distribution :math:`p(\nu)` that integrates
to one — the density of internal fields sampled by the muon [6]_. The noise
floor is fitted (a σ-clipped block median, tolerant of a slowly varying
continuum) and subtracted; the residual is integrated **unclipped** over the
full one-sided range — so the noise integrates to approximately zero and the
result is independent of where the frequency window is drawn — and the spectrum
is divided by that area so :math:`\int p\,\mathrm{d}\nu = 1` on the MHz grid. A
significance guard refuses the normalisation when the floor-subtracted area does
not exceed five times its noise scatter (a pure-noise spectrum keeps its
calibrated percent scale and is stamped with the reason). The option applies to
the ``Magnitude``, ``(Power)^1/2`` and ``Power`` displays only; on a phase or
real display it is ignored with a note.

The displayed density follows the x-axis unit: with the x axis in a field unit
the curve, its error band, and any fit overlay are rescaled by the constant
:math:`\mathrm{d}\nu/\mathrm{d}B` Jacobian, so the label reads
``Field distribution p(B) (1/G)`` (or ``(1/T)``) and the on-screen curve
integrates to one per displayed unit; the y view window converts with it.
Exports mirror the display, naming the y column per unit
(``density_per_MHz`` / ``density_per_G`` / ``density_per_T``) and recording it
in the sidecar header. The stored spectrum itself stays canonical —
:math:`p(\nu)` in ``1/MHz`` — and a dimensionless axis mode (such as a relative
shift in ppm, whose Jacobian would be per-dataset) falls back to the canonical
``(1/MHz)`` label with no rescaling.

Maximum entropy method
-----------------------

Maximum entropy (MaxEnt) reconstructs the frequency spectrum as the *least
committal* positive distribution consistent with the measured counts: it
maximises the spectral entropy subject to a :math:`\chi^2` constraint against
the data, weighting each bin by its own error [2]_ [3]_. Compared with the FFT
this can resolve sharper lines from short or noisy time windows, at the cost of
an iterative refinement that you drive cycle by cycle and watch converge.

Asymmetry follows the **MULTIMAX lineage** of grouped-count μSR MaxEnt [4]_
[5]_: one non-negative frequency spectrum is reconstructed *jointly* from every
detector group's raw count signal, carrying per-group phases, amplitudes, and
backgrounds through a forward model of the counts. The numerical kernel is a
deterministic entropy-regularised projected-gradient **V1** engine that shares
the forward/adjoint contract of the full three-direction Skilling–Bryan search
[2]_ but does not yet implement that search itself; it is available from both
the core Python API and the desktop GUI. A reduced asymmetry curve is not an
input to this implementation: it does not retain the separate detector-group
signals and count-domain errors required by the forward model.

.. _maxent-caution:

.. caution::

   **A MaxEnt spectrum is an estimate, not a measurement — do not over-read
   its line shapes or amplitudes.** Because the reconstruction chooses the
   maximum-entropy distribution consistent with the data, the recovered
   peak heights, widths, and the exact shape of a broad distribution depend on
   the estimator and its settings (spectrum points, cycle count, prior level,
   frequency window). Two runs to different cycle counts can give visibly
   different lines. Read a MaxEnt spectrum for **the number and rough positions
   of the lines and the qualitative shape of a field distribution**; when you
   need a calibrated amplitude, width, or field, fit the spectrum
   (:doc:`frequency_domain_fitting`) or fit the time domain directly. The
   time-domain reconstruction overlay (see `Reading the reconstruction
   overlay`_) is the check that the spectrum is consistent with the data, not a
   guarantee that its amplitudes are unique.

GUI workflow
~~~~~~~~~~~~

Select the run in **F-B asymmetry**, then click **MaxEnt** in the toolbar's
**Frequency domain** section. The inspector shows the **MaxEnt** controls even
when you switch directly from **Fit**. Click **FFT** to show the **Fourier**
controls, or **F-B asymmetry** to return to the time-domain inspector.

The panel groups its controls as follows:

* **Groups** table — include each detector group and set its per-group phase.
* **Spectrum** — number of spectrum points and the default level (the flat
  prior the reconstruction starts from).
* **Window** — ``Auto window from field`` (derive the frequency window from the
  applied field), ``Half width (G)``, or an explicit ``Min`` and ``Max``
  frequency.
* **Time** — ``Auto workload steering`` (size unset workload settings to the
  run — see below), ``Start`` / ``End`` (μs) of the fitted window, and a
  ``Binning`` factor.
* **Cycle Refinement** — ``Inner iterations``; ``χ² target / N``; toggles to
  ``Fit phases`` / ``amplitudes`` / ``backgrounds`` / ``constant background``;
  ``Seed phases from data`` (estimate each group's starting phase from the
  data rather than the Groups table — see below); and ``Use existing deadtime
  correction``.

The run controls sit in a footer pinned to the bottom of the panel, so they
stay reachable however far the settings above are scrolled:

* The **+1**, **+5**, and **+25** buttons set the maximum number of additional
  outer cycles. **Converge** requests a larger cycle budget with the same stop
  checks. **Restart** discards the current state. **Cancel** stops a running
  calculation.
* **Apply to selection** copies the current configuration to the other selected
  runs.
* A **Progress** bar shows the cycle in progress. The **Diagnostics** line
  reports the retained ``Cycle``, with its ``χ²``, ``TEST``, and ``entropy``.

After the first six cycles, a relative χ² change within 0.5% gives the status
**MaxEnt for run R stopped at the χ² plateau (cycle N).** A larger rise after
the warm-up, or a non-finite χ² at any cycle, gives
**MaxEnt diverged for run R at cycle N.** At that stop, the software keeps
the finite iterate with the smaller χ² from the attempted cycle and the
immediately preceding state. If the attempted cycle is rejected, the message
adds **Retained cycle K.** The spectrum, fitted group parameters, χ², and
time-domain reconstruction all use the retained cycle. The saved result
metadata records the stop reason, attempted cycle, and χ² values for the
preceding state and the attempt. When the attempted χ² is non-finite, the record
stores its name (such as ``inf`` or ``nan``).

.. important::

   After changing **any** configuration — the frequency window, spectrum
   points, time window, binning, or the fit toggles — click **Restart** before
   running more cycles. Continuing into a stale state fails with *"MaxEnt state
   is incompatible with the current configuration."* Restart discards the
   resumable state so the next cycle button rebuilds it from the new settings.

Engine API
~~~~~~~~~~

.. code-block:: python

   from asymmetry.core.io import load
   from asymmetry.core.maxent import maxent, MaxEntConfig

   dataset = load("data.nxs")

   config = MaxEntConfig(
       n_spectrum_points=2048,
       f_min_mhz=0.0,
       f_max_mhz=5.0,
       t_min_us=0.1,
       t_max_us=8.0,
   )
   result = maxent(dataset.run, config, cycles=10)

   import matplotlib.pyplot as plt
   plt.plot(result.frequencies_mhz, result.spectrum)
   plt.xlabel(r"$\nu$ (MHz)")
   plt.ylabel("MaxEnt amplitude")
   plt.show()

.. warning::

   **Pass** ``dataset.run``\ **, not the dataset.** ``maxent()`` operates on a
   :class:`~asymmetry.core.data.dataset.Run` — the raw-histogram object — *not* on the
   :class:`~asymmetry.core.data.dataset.MuonDataset` that ``load()`` returns.
   The dataset exposes the required ``Run`` as its ``.run`` attribute, so the
   call is ``maxent(dataset.run, config)``. Passing the ``MuonDataset`` itself
   raises a ``TypeError`` that names the fix (*"MaxEnt expects a Run … pass the
   dataset's .run"*).

.. warning::

   **This implementation requires grouped detector counts.** Its forward
   model carries a phase, amplitude, background and count-domain errors for
   each detector group. A reduced asymmetry curve does not retain those
   separate signals. For an asymmetry curve, use the FFT
   (:ref:`fft-arrays-without-a-dataset`) or a frequency-domain fit
   (:doc:`frequency_domain_fitting`).

   If you have **counts but no** ``Run`` to carry them — a re-grouped detector
   sum, a simulation, counts reconstructed from an export — use
   :func:`~asymmetry.core.maxent.engine.maxent_from_counts`
   (`Reconstructing from count arrays`_), which shares ``maxent``'s entire
   implementation.

.. warning::

   ``MaxEntConfig`` is a dataclass whose **first** positional field is
   ``n_spectrum_points`` — *not* ``f_min_mhz``. Always construct it with
   **keyword arguments**. A positional call such as ``MaxEntConfig(0.0, 5.0)``
   silently misconfigures the run, binding your intended frequency bounds to
   the wrong fields rather than raising an error. The time-window fields are
   ``t_min_us`` / ``t_max_us`` (microseconds), not ``t_min`` / ``t_max``.

``maxent(run, config, *, cycles=None, state=None, ...)`` returns a
``MaxEntResult`` with:

* ``frequencies_mhz`` — the frequency grid (MHz)
* ``spectrum`` — the reconstructed amplitudes on that grid
* ``diagnostics`` — metrics for accepted cycles (``chi2``, ``entropy``,
  ``test``, ``sconv``, and the fitted phases/amplitudes/backgrounds)
* ``state`` — a resumable state object whose ``cycle`` is the retained cycle
* ``stopping_cycle`` — the last attempted cycle
* ``stop_reason`` — ``"max_cycles"``, ``"plateau"``, or ``"diverged"``

A result with ``"plateau"`` has ``early_stopped=True`` and ``converged=False``.
``result.metadata["maxent_chi2"]`` reports the retained iterate's χ². The
exported spectrum and run log include the retained cycle, stopping cycle,
and stop reason. When a stop condition is reached, both exports include the
preceding and attempted χ². A signed relative change is reported when both
values are finite and the preceding χ² is positive.

``cycles`` sets how many outer refinement cycles to run. When ``cycles=None``
(the default) the engine runs ``config.outer_cycles`` cycles (``10`` by
default). Each call returns a usable spectrum; pass the returned ``result.state``
back in via ``state=`` to add further cycles incrementally rather than starting
over. Reusing a ``state`` after changing the configuration raises
``ValueError`` (``"MaxEnt state is incompatible with the current
configuration; restart."``) — build a fresh state for the new settings.

.. _maxent-from-counts:

Reconstructing from count arrays
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``maxent_from_counts`` is the entry point for counts that are not inside a
``Run``:

.. code-block:: python

   from asymmetry.core.maxent import MaxEntConfig, maxent_from_counts

   result = maxent_from_counts(
       {1: forward_counts, 2: backward_counts, 3: up_counts, 4: down_counts},
       MaxEntConfig(n_spectrum_points=2048, f_min_mhz=0.0, f_max_mhz=5.0),
       bin_width_us=0.016,
       t0_bin=310,
       field_gauss=200.0,
       cycles=10,
   )

``counts`` is a mapping ``{group_id: counts}`` or a plain sequence of arrays
(numbered ``1…n`` in order); every group must share one time axis. The keyword
arguments are exactly the count-domain calibration the algorithm cannot infer
from the arrays:

* ``bin_width_us`` — required; the counts alone carry no time axis.
* ``t0_bin`` — index of :math:`t = 0` within the supplied arrays (fractional
  values allowed); the axis is ``(bin − t0_bin) · bin_width_us``.
* ``field_gauss`` — used only for the field-centred automatic window and the
  binning auto-steer, exactly as ``run.metadata["field"]`` is on the ``Run``
  path.
* ``alpha`` — used only in ``mode="zf_lf"``. Without run metadata to designate
  the pair, **the order of** ``counts`` **decides**: the first group is forward
  (pinned to 0°), the second backward (180°).
* ``group_names``, ``run_number`` — labels only.

Everything else stays in ``MaxEntConfig`` — spectrum points, frequency window,
time window and exclusions, cycles and inner iterations, prior level, mode,
pulse shape, binning, backend — because that object is already the algorithm's
configuration and duplicating it here would only let the two drift.

These are **counts**, not an asymmetry: values must be finite and
non-negative, and the Poisson :math:`\sigma = \sqrt{N}` (floored at one count)
is derived from them. There is deliberately no way to supply your own errors —
a :math:`\sigma` that is not the counting error breaks the algorithm's premise.
Passing an asymmetry curve is caught by the non-negativity guard with a message
saying so.

``maxent_from_counts`` and ``maxent`` share one implementation: both build a
``MaxEntInput`` through the same core and run the same cycle loop, so the same
counts give the same spectrum, pinned bit for bit by test.

.. _maxent-gpu-acceleration:

GPU acceleration (optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MaxEnt's inner loop regenerates and projects through the time–frequency design
matrix every outer cycle, and that cost grows with both the time-bin count and
the spectrum resolution — a large joint reconstruction (many detector groups,
a fine frequency grid, an unbinned time window) can take a while on the CPU.
For a published release (see :doc:`/getting_started/installation`),
installing the optional ``gpu`` extra lets the same kernels run on an NVIDIA
GPU through `CuPy <https://cupy.dev/>`_:

.. code-block:: bash

   python -m pip install "asymmetry[gpu]"

This installs the CUDA-13 wheel (``cupy-cuda13x``); on a CUDA-12 system,
install Asymmetry without ``gpu`` and select ``cupy-cuda12x[ctk]>=13.0``
instead. Choose one CUDA variant; do not install both CuPy distributions.
See :ref:`external-programs-and-runtimes` for the commands and
`CuPy's installation guide <https://docs.cupy.dev/en/stable/install.html>`__
for hardware and driver requirements. CuPy is imported lazily on first use,
so the core package stays importable with no GPU, no CuPy, and no CUDA driver
present.

Select the backend with the ``backend`` field on ``MaxEntConfig``:

.. code-block:: python

   config = MaxEntConfig(
       n_spectrum_points=2048,
       f_max_mhz=5.0,
       t_min_us=0.1,
       t_max_us=8.0,
       backend="cuda",
   )
   result = maxent(dataset.run, config, cycles=10)

* ``"numpy"`` (the default) runs on the CPU.
* ``"cuda"`` requires a working GPU: if CuPy is missing or no CUDA device is
  found, ``maxent()`` raises ``MaxEntBackendError`` naming the ``gpu`` extra
  and the driver requirement.
* ``"auto"`` prefers CUDA but falls back to ``"numpy"`` silently when it is
  unavailable, so the same script runs unmodified on a workstation with a GPU
  and on a laptop or CI runner without one.

Everything on the GPU runs in float64 — there is no float32 path — so the
reconstructed spectrum agrees with the CPU result to solver tolerance. It is
not bit-for-bit identical, because a GPU reduction sums the same terms in a
different order. The backend is not part of a state's identity, so a state
produced with one backend resumes cleanly under another; switching
``backend`` between calls is safe and never invalidates a resumable state.

The speed-up scales with problem size: on an RTX 3080, the projection kernels
measured roughly 160× faster than NumPy at a large workload (16384 time bins
by :math:`2^{20}` spectrum points). At the smaller, interactive scale typical
of the GUI's default settings, the CPU path is already fast, which is why the
GUI does not expose this option. The ``backend`` field is scripting-API only:
a MaxEnt recompute driven from the GUI always runs the CPU backend and records
``backend: "numpy"`` in the stored recipe. A recipe authored with ``"cuda"`` or
``"auto"`` through the scripting API therefore keeps that setting only until a
GUI recompute overwrites it — the recipe faithfully records what produced the
stored spectrum.

Phase seeding
~~~~~~~~~~~~~

A joint multi-group reconstruction needs each group's phase to be roughly
right before the cycles begin: the per-cycle phase refinement only moves ±4°
per cycle, so it can never reach the large geometric offsets real detector
rings carry (MUSR's quadrant groups sit ~90° apart, HiFi's octants ~45°). A
group started far off phase either poisons χ² or fits its amplitude to zero
and drops out of the reconstruction.

With ``Seed phases from data`` ticked (the default), the engine estimates
every group's starting phase from the data itself — a weighted lock-in at the
strongest line inside the frequency window — and the Groups table is only a
fallback for groups with no coherent signal there. Untick it to seed from the
table instead; hand-editing a phase in the Groups table, or clicking **Use
fitted phases**, unticks it for you so the values you set actually drive the
next reconstruction.

Workload steering and the large-calculation warning
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Raw high-resolution data can make an unsteered reconstruction enormous: a
HiFi/HAL ``.mdu`` run arrives with ~0.02 ns bins (≈390 000 time points and a
20 GHz bandwidth), far beyond what any windowed reconstruction needs. With
``Auto workload steering`` ticked (the default), settings you leave unset are
sized to the run:

* a ``Binning`` left at 1 is raised until the post-binning Nyquist frequency
  still clears the top of the frequency window with a comfortable margin
  (this only applies when the window is known up front — from the applied
  field or explicit bounds — never on a zero-field run whose window is found
  from the data);
* an empty ``End`` time is capped on very large runs so the grid stays within
  a fixed per-group point budget, trimming the statistically weakest
  late-time tail first;
* the scripting API's default spectrum length stops growing with the raw bin
  count (the GUI always uses the explicit ``Spectrum points`` value).

Explicit values always win — steering never overrides a field you set. The
result records what was steered in its metadata (``auto_steer_applied``), and
the scripting API exposes the resolver directly as
``resolve_maxent_auto_steering(run, config)``.

Configurations that remain very large trigger the **Large MaxEnt calculation**
warning before launch, with a **Proceed anyway** / **Cancel** choice. In a
headless session (offscreen/minimal platform — CI, screenshot scenarios,
scripted driving) there is no user to dismiss a modal dialog, so the warning
is written to the log panel and the calculation proceeds; setting the
``ASYMMETRY_SUPPRESS_WORKLOAD_WARNING`` environment variable does the same for
scripted runs that drive a visible window.

Seeding a clean reconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MaxEnt rewards a tightly scoped problem. To resolve a clean precession line:

* **Narrow the frequency window.** Uncheck ``Auto window from field`` and set a
  ``Max frequency`` just above the line you expect, so the reconstruction does
  not spend amplitude on empty high-frequency bins.
* **Set a sensible time window.** Start after t\ :sub:`0` and end where the
  signal has decayed into noise.
* **Keep the spectrum points and cycle count modest.** Fewer points and fewer
  cycles are usually enough to bring a single line out; reach for more only
  when a feature is genuinely unresolved.
* **Watch the Diagnostics line.** The ``χ²`` should fall toward the target and
  settle. If it stops improving — or starts climbing again under continued
  refinement — the fit is over-iterating; **Restart** and run fewer cycles
  (or with fewer spectrum points) rather than pushing it further.

.. _cds-shallow-donor:

Finding shallow-muonium satellites in CdS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Does shallow muonium produce a pair of side peaks in CdS, and what
happens to them when the donor ionises? Compare the 100 G transverse-field EMU runs 20721
(logged 5.175 K) and 20729 (50 K) from the
:ref:`Rigi school data <rigi-school-data>`. At low temperature a muon can bind
an electron to form shallow neutral muonium (Mu\ :sup:`0`). Its weak hyperfine
interaction produces a pair of precession frequencies that flank the separate
diamagnetic Mu\ :sup:`+` Larmor line. The warm run provides a control with one
dominant line as shallow muonium ionises. [8]_ [9]_

Gil *et al.* measured an inner-pair spacing of 0.214(5) MHz and an outer-pair
spacing of 0.335(7) MHz in the Fourier spectrum of a CdS crystal at 2.1 K,
with 10 mT along the crystal's hexagonal axis. The two spacings reflect
different orientations of the same anisotropic hyperfine interaction. The
dotted lines in the example use their reported 1.38 MHz Larmor frequency plus
and minus half their inner-pair spacing. [8]_

.. figure:: /_generated/corpus_screenshots/corpus_cds_maxent_triplet.png
   :alt: CdS cold and warm spectra in grouped FFT and MaxEnt, with dotted
      literature guides and circles at prominent grid maxima. The cold
      spectra have side peaks around the central line. The warm spectra have
      one dominant line. The bottom panels show both groups' weighted MaxEnt
      residuals, with the largest departures early in the cold run.
   :width: 100%

   Matched spectra and MaxEnt residuals for the two CdS runs at 100 G. Each
   spectrum is scaled to its maximum in the plotted band. Circles mark grid
   maxima with prominence at least 20% of that maximum, keeping the taller
   peak when maxima are less than 0.03 MHz apart. Dotted lines are fixed
   literature guides. The residual panels report χ²/N with *N* equal to the
   number of included observations. Both runs show excess residual scatter,
   and the cold run has larger, structured deviations at early times.

The figure uses the Python API with the standard EMU forward/backward
groups for both runs. Use ``maxent`` from ``asymmetry.core.maxent`` for the
spectra, then pass each result's ``maxent_input`` and ``state`` to
``reconstruct_group_signals`` to obtain the per-group weighted residuals.

* The grouped FFT uses ``compute_average_group_spectrum`` with
  ``display="(Power)^1/2"``, ``subtract_average_signal=True``, a Lorentzian
  filter starting at 0 µs with τ = 6 µs, and a zero-pad factor of 4. The API
  explicitly selects 0–31 µs. With no filter, the cold spectrum retains side
  structure over 0–12 µs and 0–18 µs, although the maxima shift. At 31 µs
  without a filter, the noisy late bins have more influence and obscure the
  pattern. The warm FFT has weaker side structure on the shorter windows.
* The MaxEnt reconstruction uses 0.9–1.9 MHz, 128 spectrum points, the
  good-bin time range, and time binning by a factor of 4. Each run starts
  fresh with a single ``maxent(..., cycles=20)`` call. The engine can stop
  before 20 cycles. Repeating the calculation with 0.85–1.95 MHz at 128
  points or 0.9–1.9 MHz at 96 points retains three prominent regions in the
  cold spectrum and one dominant peak in the warm spectrum. The individual
  maxima and subsidiary lobes vary, and the residual structure persists.

Use the desktop controls to inspect these runs interactively.

#. Select EMU 20721 and 20729 in the Data Browser and open **FFT**.
   Choose **Grouped average**, **(Power)^1/2**, and **Lorentzian**. Set **Filter start (µs)** to 0, **Filter τ (µs)** to 6,
   and **Zero-pad factor** to 4, and enable **Subtract average signal**.
   Click **Compute FFT (2 runs)**. The **Fit range** in **Single** sets the requested
   window, and the sparse-count cutoff caps it at about 10.23 µs for both
   runs with the school files' default timing. Use the grouped FFT API to
   reproduce the longer windows in the figure and the sensitivity check.
#. Open **MaxEnt** with the cold run active and both runs selected. Untick
   **Auto window from field** and enter 0.9 and 1.9 in **Min frequency (MHz)**
   and **Max frequency (MHz)**. Use **Binning** 4 and **Spectrum points**
   128. Include both detector groups. Leave **Start (µs)** and **End (µs)**
   blank to use the available good bins. Leave **De-weight from (µs)** and
   **De-weight to (µs)** blank to retain the default count-error weights
   throughout the time window.
#. Start each run from a fresh state. Click **+25** once for the cold run.
   With both runs still selected and the cold run active, click **Apply to
   selection** to copy the computed run's settings. Activate the warm run and
   click **+25** once. Read the stop reason and retained cycle in each
   status message. Another cycle-button press resumes from the retained
   spectrum and group parameters.
#. Tick **Show time-domain reconstruction** and inspect both groups. The
   residual strip shows :math:`(d-m)/\sigma`. Look for oscillations or
   excursions over several bins. In the figure, the early cold residuals
   are structured, and the warm run also has larger excursions near the
   ends of the record. See `Reading the reconstruction overlay`_ for how
   to view the residuals by group. Use **Restart** after changing the
   window or grid for a sensitivity check.

On the 31 µs FFT the unpadded grid spacing is about 32 kHz, and a zero-pad
factor of 4 samples it about every 8 kHz. The MaxEnt grid in the figure is
also spaced by about 8 kHz. These increments describe where the spectra are
sampled. The usable signal duration, time weighting, and noise affect whether
neighbouring lines can be distinguished.

The cold–warm contrast supports a qualitative identification of the satellite
pair. The settings sensitivity and structured residuals limit what can be
inferred from its grid maxima. To report a splitting, fit justified line
components and give the run, time range, model assumptions, and uncertainty.
For fitted satellite centres, propagate their covariance to their difference.
For an equal-spacing :ref:`time-domain fit <affine-ties>`, report twice the
fitted half-splitting and twice its standard error. A frequency-domain fit
requires the uncertainty checks in :doc:`frequency_domain_fitting`.

Reading the reconstruction overlay
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The spectrum is what MaxEnt is *for*, but the **time-domain reconstruction** is
how you check it. MaxEnt works by forward-modelling the raw counts: it asks what
each detector group's signal would look like if the data really came from the
current spectrum, and adjusts the spectrum until those model signals match the
measurements. The reconstruction overlay shows that comparison directly — the
measured signal and the model the spectrum predicts, group by group, in time.

After a run, tick **Show time-domain reconstruction** in the MaxEnt panel. The
plot workspace switches to a stacked view: one panel per detector group with the
data and the reconstructed model on the same axes, and a residuals strip beneath
showing the weighted residual :math:`(d-m)/\sigma`. The χ² printed above the
plot is the same number the Diagnostics line reports — it is computed from these
very residuals, so the overlay and the convergence figure can never disagree.

Tick **Combine groups on one axis** to overlay every group's data and model on a
single colour-coded panel above one shared residuals strip, instead of the
per-group stack. The combined view is the quicker read when you only want to see
whether the whole fit holds together; the per-group stack is better for tracing
left-over structure to a particular detector. Both report the same total χ².
In both layouts the heading names the source run and counts the detector
groups, for example ``MaxEnt reconstruction — run 7301 · 2 detector groups``.
A single group is labelled ``1 detector group``. Selecting another run switches
the overlay to that run's cached reconstruction. If the run has none, the
workspace returns to the last available time-domain data view. When a Data
Browser group header is selected, the MaxEnt panel and reconstruction use the
current run if it belongs to the group, or the first run in that group.
With **Overlay** off, MaxEnt uses the same representative run as
**F-B asymmetry** for an ungrouped multi-run selection. Selecting **FFT**
returns to the Fourier spectrum heading.

.. image:: /_generated/screenshots/maxent_time_reconstruction.png
   :alt: Combined MaxEnt time-domain reconstruction with the source run and two detector groups in the heading.
   :width: 100%

This is the strongest single check of fit quality:

* **A good fit** sits on the data with residuals scattered evenly around zero
  and no left-over oscillation — the model has captured the precession.
* **Left-over structure in the residuals** (a coherent wiggle, a slow drift)
  means the spectrum is missing a line, has put it at the wrong frequency, or
  has the wrong phase for that group. Widen or re-centre the frequency window,
  re-seed the phases, and run again.
* **Residuals that blow up at early or late times** point at the time window or
  an instrumental artefact (deadtime at short times on a pulsed source; noise at
  long times) rather than at the spectrum itself.

The reconstruction uses the retained spectrum and group parameters.
The project stores the recipe for regenerating that iterate at its exact
cycle count. Regeneration attaches the recorded stop to a matching retained
spectrum. Other replays keep the recorded diagnostics separate from the
regenerated spectrum's diagnostics. Reopen the spectrum and run a cycle to
refresh the overlay in the desktop. If it cannot be generated, the status includes
**Time-domain reconstruction unavailable.** Untick the box or click the
**MaxEnt** domain button to return to the spectrum.

Pulsed sources: the pulse-shape response
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At a pulsed source (ISIS) the muons arrive spread over a finite pulse of order
tens of nanoseconds, so a precession signal that oscillates fast compared with
the pulse is averaged across the spread of arrival times and its amplitude is
suppressed. Above roughly 5 MHz this distorts the recovered spectrum: a real
line at high frequency comes out with too little weight. Continuous sources
(PSI, TRIUMF) do not have this limit, so the correction is off by default.

The **Pulse shape** controls fold the instrument response into the forward
model, where it belongs — MaxEnt then reconstructs the *true* spectral weight
rather than the attenuated one. Choose:

* **Ignore** — the identity response; available for any source.
* **Single pulse** — one proton pulse of the given **Half-width** (μs).
* **Double pulse** — the ISIS double-pulse structure, with the **Separation**
  (μs) between the two pulses.

The response is a normalised parabolic proton pulse convolved with causal
pion decay. **Half-width (µs):** names the support half-width w, with support
[-w, w] and FWHM = √2 w. **Separation (µs):** is fixed and consumed only for
**Double pulse**; incident strengths are equal and weights include muon
survival. The editable initial values, 0.05 µs and 0.324 µs, are supplied model
assumptions, not measurements from the loaded run.

Asymmetry also checks that an active width is finite and strictly positive and
that a consumed separation is finite and nonnegative. Invalid requests report
input guidance; they do not become an applied identity response. **Ignore**
leaves dormant width/separation fields unused. Raw loading, inspection, and
uncorrected analysis remain available independently of these settings.

The complex response is P_cos − i P_sin. A frequency contributes
P_cos cos(ωt + φ) + P_sin sin(ωt + φ), where t is the already resolved observation
clock. Its source origin is the single proton-pulse centre or double-pulse
midpoint. The causal pion delay is included in the response, without a shift to
file t₀ or good-bin bounds. The model describes the spectral response; it does
not certify early-bin finite-width count predictions or an acquired source shape.

For Fourier **Pulse-response compensation**, **Pulse half-width (µs):** requires
an explicit positive finite support half-width. Ambiguous ``pulse_width_us`` and
``pulse_fwhm_us`` file fields are not interpreted as parabolic widths; a bare
``pulse_half_width_us`` metadata key alone does not establish shape or source.
Disable compensation for the identity operation. MaxEnt and Fourier applied
metadata record consumed width, shape, units, source, origin, and assumptions.
For response amplitude R, amplitude displays (**Magnitude**, **(Power)^1/2**,
**Cos**, **Sin**, **Real**, **Imaginary**, **Real+Imag**, and **Phase**) receive
an inverse gain g = 1/R; **Power** receives g². Existing standard errors receive
the same multiplier as their displayed quantity. They remain conditional on the
fixed response and existing group-error estimator, without response-parameter
uncertainty, transform covariance, or baseline uncertainty. Missing/zero errors
do not acquire nonzero statistical information. **Phase Spectrum** angles receive
no pulse gain; **Auto Phase**, **Resolution (Burg)**, and **Correlation** retain
their separate supported operations. Scaling real/imaginary amplitudes does not
remove response phase and is not complex phase deconvolution.

For one selected group, with baseline, exclusions, and area normalisation off,
compensated Power equals compensated Magnitude squared. Across several groups,
Asymmetry averages each displayed quantity: mean(Power) generally differs from
mean(Magnitude)².

Asymmetry also checks amplification against an amplitude gain limit (default 25,
allowing a Power multiplier up to 625). On the sampled positive-frequency grid,
the first bin with R < 1/25 and all following bins are removed at the default
limit. The cutoff depends on the grid and chosen limit; it is a numerical
safeguard, not the analytic response node or proof that later lobes carry no
information. Removed bins are omitted from the output arrays and companion
quadrature, baseline estimate, area normalisation, fits, moments, and exports;
they are not measured zeros. Frequency exclusions keep their separate display
zeroing convention.

Applied metadata retain the quantity, gain exponent, amplitude limit, cutoff
policy, and sampled cutoff when reached. Recomputing uses the current rule;
saved historical fit curves and errors retain their recorded meaning. The
spectrum identity distinguishes computations made under a different conditioning
policy.

Compared with other programs
++++++++++++++++++++++++++++

In Mantid's standalone MaxEnt kernel (checkout
``1967ccb45164a21dc611f03361ee0251b46a0a94``), the phase origin
includes the mean pion arrival delay. Multiplying that response by
exp(−iωτ_π) converts it to Asymmetry's proton-centred origin. Kernel agreement
is checked with this explicit conversion: relative tolerance 10⁻⁹ for a single
pulse and 10⁻³ for double pulses (absolute 10⁻¹² and 10⁻⁶ respectively), the latter
allowing for the different muon-lifetime constants. This executes the standalone
kernel in a separate Python process, not a full installed MuonMaxent
reconstruction. The module ``scripts/Muon/MaxentTools/start.py`` is pinned to
SHA256 ``1f5b394ea9bd8473f8df159e73f711841b994151ed74052587260cee2e448562``.
The control uses 1000 points at 0.016 μs, 256 frequency channels, zero fine
offset, half-width 0.05 μs, separation 0.324 μs, and one or two pulses. Its
source lifetimes are 0.026 μs (pion) and 2.19704 μs (muon); the origin conversion
is explicit. This source identity is separate from installed Mantid 6.16.1. See
`MuonMaxent v1 <https://docs.mantidproject.org/nightly/algorithms/MuonMaxent-v1.html>`_.
WiMDA's original manual, version 1.2, Sec. 9, describes Gaussian Fourier
frequency-response compensation. That documented model differs from Asymmetry's
parabolic-plus-pion response; no matched native compensation result is claimed.
See :ref:`comparison-maxent` for the separate reconstruction methods and limits.

Excluding a time window
~~~~~~~~~~~~~~~~~~~~~~~~~

A laser flash, an RF burst, or a detector glitch can corrupt an interior stretch
of the histogram. Set **De-weight from / to** (μs) to down-weight that window in
the reconstruction. The points are *de-weighted* (their error bars are inflated
so they carry essentially no weight), not removed, so the time grid — and any
frequency resolution derived from it — is unchanged. This is why the control is
named for de-weighting rather than exclusion (contrast the count fit's hard
*Skip window*; see :doc:`exclusions`). Leave the fields blank to disable.

Field axis
~~~~~~~~~~~

A precession line at frequency ν corresponds to a local field B through
ν = γ_μ B / 2π, with γ_μ/2π = 135.5 MHz/T. The spectrum's **X Units** selector
(above the plot) switches the axis between frequency (MHz) and field (Gauss or
Tesla) without recomputing — handy when the science is a field distribution
(a vortex lattice, an internal-field spread) rather than a frequency.

Shift axes
~~~~~~~~~~~

Next to **X Units** is an **Axis:** selector with three modes that transform the
plotted spectrum itself (not just the axis labels):

- **Absolute** — the measured frequency/field, in the selected **X Units**.
- **Shift (x − x₀)** — each spectrum minus its reference field, shown in the
  selected unit (MHz, G, or T; the Larmor relation is linear, so a frequency
  shift is a field shift once unit-converted). The axis is labelled, for example,
  ``Field shift B − B₀ (G)``.
- **Relative shift (ppm)** — the dimensionless fractional shift
  (x − x₀)/x₀ × 10⁶, in parts per million (identical for frequency and field, so
  the **X Units** selector is inert here). The axis is labelled
  ``Relative shift (B − B₀)/B₀ (ppm)``.

The selector and its Gauss value stay together when the control row wraps.
The numeric field keeps two decimal places and its ``G`` unit.

The **Ref.:** selector (enabled in the shift modes) chooses the reference x₀:

- **Run field** (the default) — each spectrum uses **its own** applied field from
  the run/dataset metadata. This is the point of the feature: overlay several
  transverse-field runs measured at *different* applied fields and, in
  **Shift (x − x₀)**, every line snaps to zero shift so a paramagnetic or Knight
  shift between them reads at a glance. A run with no field metadata is drawn
  untransformed (at its absolute position) and a note is logged, rather than
  dropped.
- **Common** — every spectrum shifts by the single value in the Gauss box, seeded
  from the active run's field and freely overridable.

The reference field is not fitted here; the shift axes are a display transform for
reading and overlaying spectra.

Calibration: phases, deadtime, and ZF/LF mode
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MaxEnt needs one phase per detector group, and a good spectrum needs good
phases. The **Calibration** controls connect MaxEnt to the rest of the analysis.

**Phase exchange.** If you have already fitted the run with a grouped
time-domain fit, click **Use fitted phases** to fill the Groups table's phase
seeds from that fit (converted from radians to degrees). After MaxEnt completes
a reconstruction for the active run, click **Send phases to fit** to copy the
phases used in that reconstruction into the grouped fit. The transfer matches
group IDs and converts degrees to radians. Without a completed reconstruction,
the status reads **Reconstruct MaxEnt for this run before sending phases.**
A provenance line records the direction and time of the exchange.

.. note::

   **FFT and MaxEnt retain separate group-phase stores.** The manual FFT
   table and **Auto Phase** estimate describe a sampled Fourier projection.
   MaxEnt fits phases within its reconstruction model and exchanges them only
   with the grouped time-domain fit through **Use fitted phases** and
   **Send phases to fit**. Neither operation updates the FFT table, and FFT
   estimates do not seed MaxEnt automatically. Group identity alone does not
   make estimates interchangeable: timing origin, source response, correction
   recipe, observation window, and estimator must also match. A group phase
   is not a detector-geometry calibration.

**Deadtime.** At a pulsed source the detectors lose counts at early times where
the rate is highest, distorting the signal that carries the high-frequency
information. **Fit deadtime** estimates a per-detector deadtime from the
early-time count decay. Click **Apply to grouping** to save the coefficients as
a grouping override and re-reduce the active run with those values. The panel
reports the mean deadtime before and after the change. The project keeps the
fitted coefficients and their MaxEnt provenance when you save it. Changing
the active run clears the pending calibration.

**Apply to grouping** is available when **Fit deadtime** succeeds for every
detector. If calibration cannot finish, the panel gives the reason and identifies
the first detector that cannot be fitted, using the one-based numbering in
**Grouping**. The fit uses at least three bins and at least three bins with positive
counts per detector. Missing histograms, a shorter fit window, too few positive
bins, and an invalid fit each produce a specific message.

.. figure:: /_generated/screenshots/maxent_deadtime_failure.png
   :alt: MaxEnt Calibration showing a deadtime fit failure for detector 3 and a disabled Apply to grouping button.

   For this synthetic run, the panel reads **Deadtime fit failed for detector 3
   because only 0 of 400 bins in the fit window have positive counts (at least
   3 required).** **Apply to grouping** stays disabled.

**ZF/LF mode.** In zero or longitudinal field the two detectors (forward and
backward) measure the same relaxation with opposite phase. Select **ZF / LF
(two-group)** as the mode: include exactly two groups, and MaxEnt pins their
phases to 0° and 180° and ties their amplitudes through the run's α (the
detector-efficiency balance). The resulting spectrum is the **field
distribution** p(B) — for a static Gaussian Kubo–Toyabe relaxation it is broad
and centred near zero field rather than a sharp line. (The MaxEnt method is
tuned more for transverse-field rotation than for zero-field precession, so read
ZF spectra as distributions, not as resolved frequencies.)

**Zero-frequency background (SpecBG).** A ZF field distribution is dominated by
its strong central peak, which can bury weak satellite structure. Enable
**Zero-frequency background** (ZF/LF mode only) to subtract a zero-centred
pseudo-Voigt model of that central peak from the *displayed* spectrum — the
Gaussian and Lorentzian widths and the Lorentzian fraction shape the model. It
is display-only and never alters the reconstructed spectrum.

**Export.** **Export spectrum…** writes the spectrum as text (frequency MHz,
field G, density, with a parameter header); **Export log…** writes the per-cycle
convergence trace and the final per-group phases, amplitudes, and backgrounds.

.. _choosing-spectral-estimator:

Choosing a spectral estimator: FFT, MaxEnt, or Burg
---------------------------------------------------

Asymmetry offers three ways to turn a time-domain signal into a spectrum, and
they answer different questions. The first two are quantitative measurements;
the third is a diagnostic.

Use the **FFT** for **speed and linearity**:

* The signal-to-noise ratio is good
* Fast, one-shot computation is what you need
* You want a linear transform that maps directly onto the standard apodisation
  knobs, with amplitudes and areas you can trust

Use **MaxEnt** for **pulsed-source resolution and per-group phase handling**:

* The data is noisy or the usable time window is short, and you need to pull a
  weak line out at higher effective resolution
* You are at a pulsed source and want the finite-pulse response folded into the
  forward model (see `Pulsed sources: the pulse-shape response`_) rather than
  fighting the high-frequency rolloff afterwards
* You want one reconstruction that carries per-group phases and per-bin errors
  through to the spectrum (see `Calibration: phases, deadtime, and ZF/LF mode`_)
* You are willing to drive the iterative refinement and watch it converge

Use **Burg** (the *Resolution (Burg)* display mode) only as a **line-splitting
diagnostic**:

* You want to ask "is that one line or two?" — the all-poles estimate resolves
  close lines from a short window that collapse to a single FFT peak, and the
  pole count hints at how many components a fit should include
* You then read the count and rough positions and **measure** the lines with an
  FFT/MaxEnt spectrum or a frequency-domain fit — never off the Burg curve
  itself, whose peak heights are not amplitudes and which is prone to spurious
  splitting and noise-dependent position bias

The Burg method, its pole scan, and its pathologies are documented in
:doc:`frequency_finishers`. Once you have a spectrum from any estimator, fit it
quantitatively through :doc:`frequency_domain_fitting`.

The same line, two ways
-----------------------

The two quantitative estimators are most easily compared on one dataset. The
figures below show the transverse-field signal of a YBCO vortex lattice — whose
internal-field distribution :math:`P(B)` is intrinsically asymmetric, with a
sharp edge near the saddle-point field and a long tail towards the vortex cores
— reconstructed both ways.

.. image:: /_generated/screenshots/fourier_tf.png
   :alt: FFT spectrum of a YBCO vortex-lattice transverse-field signal
   :width: 100%

*The FFT: a fast, linear transform of the (optionally apodised) asymmetry,
framed on the precession line. The* **Fourier** *tab alongside holds the
transform's controls — the FFT phase mode, the* **Apodisation** *filter
(shown at its* ``None`` *default), and* **Compute FFT**.

.. image:: /_generated/screenshots/maxent_ybco.png
   :alt: MaxEnt reconstruction of the same YBCO vortex-lattice signal
   :width: 100%

*The maximum-entropy reconstruction of the same run. Switch the frequency-domain
workspace to* **MaxEnt** *and click* **Converge** *(or a* **+1** */* **+5** */*
**+25** *cycle button) on the* **MaxEnt** *tab alongside. The retained spectrum
appears when the calculation stops.*

Read on the same precession-frequency axis, the two are complementary: the FFT is
immediate and its areas map onto the apodisation settings, while the MaxEnt
reconstruction resolves the asymmetric line at higher effective resolution and
carries the per-group phases, the per-bin errors, and — at a pulsed source — the
pulse response through its forward model. Choose between them with the guidance
above.

.. _kappa-cl-high-field:

High-field FFT and MaxEnt on HAL data
-------------------------------------

What changes in the 6 T precession line of an organic antiferromagnet
when it orders? Compare the cold and warm FFTs on the same scales, then
use MaxEnt to check where the dominant low-temperature line lies relative
to the applied-field frequency. The material κ-(BEDT-TTF)\ :sub:`2`\ Cu[N(CN)\ :sub:`2`]Cl was
measured in transverse fields of 6 and 8 T on the HAL9500 spectrometer at
PSI [10]_. At 6 T the diamagnetic Larmor frequency is about 813 MHz, well
below the Nyquist frequency for the 0.0244 ns HAL ``.mdu`` bins. You can
analyse the precession directly in the laboratory frame. Find the raw HAL
runs in the :ref:`Rigi school data <rigi-school-data>`.

Open HAL runs 686 and 693. Their histogram labels ``MV, F1…F8`` match the
forward-ring readout and load with **Transverse (opposed pairs)**. In
**Grouping**, check that F1–F8 each have their own group and that MV is
excluded. The FFT uses **F−B asymmetry** with F1 as **Forward Group** and
F5 as **Backward Group**. MaxEnt uses all eight forward groups. Keep the
file timing and good-bin limits. For the FFT overlay, set the
**Fit range** in **Single** to 0–8 µs, within both runs' usable count
statistics. Select both runs and open **FFT**. Select
**F−B asymmetry**, **(Power)^1/2**, and **Lorentzian**, and set
**Filter τ (µs)** to 3. Click **Compute FFT (2 runs)**, then turn on
**Overlay** and select **Temperature (K)** under **Label**.

.. figure:: /_generated/corpus_screenshots/corpus_kappacl_tf_fft.png
   :alt: FFT overlay of two κ-Cl 6 T runs near 813.6 MHz. The central peak
      is lower at 3.24 K than at 50.66 K.
   :width: 100%

   Two 6 T runs overlaid with **Label** set to **Temperature (K)**. Both
   transforms use 0–8 µs, **F−B asymmetry**, **(Power)^1/2**, and
   **Lorentzian** apodisation with a 3 µs time constant. The peaks sit near 813.6 MHz, and
   the ordered run (3.24 K) has the lower central peak. The view is zoomed
   to the line so the two traces can be compared on the same scale.
   The lower central peak in the cold run is consistent with spectral
   weight spreading into the wings. The paper tracks the integrated
   weight of those wings through the transition [10]_.

In **MaxEnt**, choose **General (multi-group)** with all eight groups enabled,
set **Spectrum points** to 256, and enable **Auto window from field**. With
**Auto workload steering** enabled, leave **End** and **Binning** at their
defaults so the engine chooses the time range and binning for this run. The
result's ``auto_steer_applied`` metadata records those choices. Select
run 686 and click **Converge**. See
`Workload steering and the large-calculation warning`_.

.. figure:: /_generated/corpus_screenshots/corpus_kappacl_maxent.png
   :alt: MaxEnt spectrum of the ordered κ-Cl 6 T run 686, with its main
      peak near 813.6 MHz to the right of the applied-field marker.
   :width: 100%

   Run 686 (6 T, 3.24 K) reconstructed from the forward-ring histograms. The
   dominant peak lies near 813.6 MHz, above the :math:`\gamma_\mu \cdot B`
   marker. At cycle eight, the solver detects a χ² plateau, stops, and retains
   the spectrum from that cycle. To view the offset from the applied field,
   select **X Units** and **Axis:** as described in `Shift axes`_.

Practical example
-----------------

Complete workflow for frequency analysis:

.. code-block:: python

   from asymmetry.core.io import load
   from asymmetry.core.fourier.fft import fft_asymmetry
   import matplotlib.pyplot as plt

   # Load data
   dataset = load("data.nxs")

      # Compute FFT with WiMDA-style Gaussian apodisation and 4× zero-padding
   freq, real_part, magnitude = fft_asymmetry(
       dataset,
         window="gaussian",
         filter_start_us=0.2,
         filter_time_constant_us=1.5,
       padding_factor=4,
       t_min=0.1,
       t_max=10.0,
   )

   # Plot
   fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

   # Time domain
   ax1.errorbar(dataset.time, dataset.asymmetry, yerr=dataset.error, fmt='.')
   ax1.set_xlabel("Time (μs)")
   ax1.set_ylabel("Asymmetry")
   ax1.set_title("Time Domain")

   # Frequency domain
   ax2.plot(freq, magnitude)
   ax2.set_xlabel(r"$\\nu$ (MHz)")
   ax2.set_ylabel(r"$|\\mathcal{F}|$")
   ax2.set_title("Frequency Domain (FFT with Gaussian apodisation)")
   ax2.set_xlim(0, 50)  # Focus on 0–50 MHz

   plt.tight_layout()
   plt.show()

Correction outcomes and source changes
--------------------------------------

Grouped spectral inputs use the shared deadtime outcome contract. Missing or
incomplete File coefficients leave the whole operation unapplied with a
warning, including any reference background; valid spectral calculation
continues. FFT preparation reads its reference acquisition from the recorded
source file. With File correction enabled, file identity, size, and modification
time mark cached spectra out of date when
that source is rewritten, as do changes to the sample's calibration. Metadata
checks do not load counts or validate background settings. External tools that
preserve file identity, size, and modification time must explicitly invalidate
the spectrum; edits to an unused in-memory shadow are not FFT input changes.
Grouped signal and averaged-spectrum metadata record the requested
and actual decision as ``deadtime_outcome``. A supplied complete zero table
is identity. Exposure failures for a non-zero correction and saturated inverses
remain errors. Missing required exposure remains fatal with precomputed inputs.

Automatic tail background subtraction uses one decision for all groups selected
for a spectrum. If any selected tail is unusable, every contributing signal
remains background-unsubtracted, retaining valid deadtime correction. Unselected
groups do not affect that decision. F/B spectra also coordinate contributing
periods. Grouped signals, FFT spectra, and MaxEnt inputs/results retain the
requested mode, skipped status, and reason in ``correction_outcomes``; a skip
has no fitted background value. The completion status includes
"Automatic tail background subtraction skipped:" with the reason, and cached
results preserve the same warning. The inherited background hint names the
request; the result's outcomes say whether it was applied.

Deadtime calibration tasks
--------------------------

The MaxEnt deadtime calibration fits a signed rational coefficient for each
detector in the active run, using all its raw histograms rather than only the
selected MaxEnt groups. It passes effective detector t0 values, the post-t0
offset, and the inclusive last-good bound. The caller omits ``max_bins``, so
the API default limits each detector to 400 bins; scripted callers can supply
a different ``max_bins`` value. This differs from Grouping Cal/Estimate, which
uses stored t0 and the default unbounded end. It is a dedicated fixed-lifetime
decay fit with no fitted background or polarisation, not a fit of a residual
DT₀ in the MaxEnt reconstruction. Its errors are conditional Hessian errors.

The fit runs in a background task. While it runs, the panel displays
"Fitting deadtime…". A finite positive good-frame count is required. Applying
a calibration writes its total table in Manual mode with the ``maxent_fit``
method and source run. A result for another run, or an obsolete fit request,
cannot replace the active calibration. See :doc:`detector_grouping` for the
mean model and its domain.

References
----------

.. [1] J\. W. Cooley and J. W. Tukey, Math. Comput. **19**, 297 (1965).

.. [2] J\. Skilling and R. K. Bryan, Mon. Not. R. Astron. Soc. **211**, 111 (1984).

.. [3] B\. D. Rainford and G. J. Daniell, Hyperfine Interact. **87**, 1129 (1994).

.. [4] F\. L. Pratt, Physica B **289–290**, 710 (2000).

.. [5] T\. M. Riseman and E. M. Forgan, Physica B **289–290**, 718 (2000).

.. [6] S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt,
   *Muon Spectroscopy: An Introduction* (Oxford University Press, Oxford, 2022), §15.5.

.. [7] F\. J. Harris, Proc. IEEE **66**, 51 (1978).

.. [8] J\. M. Gil *et al.*, Phys. Rev. Lett. **83**, 5294 (1999).
   `DOI: 10.1103/PhysRevLett.83.5294 <https://doi.org/10.1103/PhysRevLett.83.5294>`_.

.. [9] J\. M. Gil *et al.*, Phys. Rev. B **64**, 075205 (2001).

.. [10] B\. M. Huddart, T. Lancaster, S. J. Blundell, Z. Guguchia, H. Taniguchi,
   S\. J. Clark, and F. L. Pratt, Phys. Rev. Research **5**, 013015 (2023).

.. [11] K\. S. Isaac, P. M. Le, T. Street, A. Wijerathna-Yapa, and S. Sokolenko,
   J\. Magn. Reson. **381**, 107991 (2025).
   `doi:10.1016/j.jmr.2025.107991 <https://doi.org/10.1016/j.jmr.2025.107991>`_.

.. [12] G\. Golub and V. Pereyra, Inverse Problems **19**, R1 (2003).
   `doi:10.1088/0266-5611/19/2/201 <https://doi.org/10.1088/0266-5611/19/2/201>`_.

.. [13] M\. Sawall, E. von Harbou, A. Moog, R. Behrens, H. Schröder,
   J\. Simoneau, E. Steimers, and K. Neymeyr, J. Magn. Reson. **289**, 132 (2018).
   `doi:10.1016/j.jmr.2018.02.012 <https://doi.org/10.1016/j.jmr.2018.02.012>`_.

.. [14] L\. Chen, Z. Weng, L. Y. Goh, and M. Garland,
   J\. Magn. Reson. **158**, 164 (2002).
   `doi:10.1016/S1090-7807(02)00069-1 <https://doi.org/10.1016/S1090-7807(02)00069-1>`_.


.. [15] A\. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*,
   3rd ed. (Pearson, 2009), ch. 8, The Discrete Fourier Transform.
   See also the `SciPy DFT sampling convention
   <https://docs.scipy.org/doc/scipy/tutorial/fft.html#fourier-series-and-the-dft>`_.
