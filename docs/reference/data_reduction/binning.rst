.. _binning-modes:

Histogram binning
=================

Binning combines counts from neighbouring time bins to improve statistical
precision at the cost of time detail.

Counts arrive on the acquisition time grid, whose bin width depends on the
instrument and configuration. This width is not itself the physical timing
resolution: at pulsed sources the arrival pulse also averages the signal;
at continuous sources the muon/positron detector response and timing system
matter. The `EMU specification <https://www.isis.stfc.ac.uk/instruments/emu/>`_
lists several time-to-digital converter (TDC) settings rather than one
universal ISIS bin width.

For independent Poisson counts with expectation
:math:`N(t)\propto e^{-t/\tau_\mu}`, the **absolute** count standard deviation
:math:`\sqrt{N(t)}` decreases as :math:`e^{-t/(2\tau_\mu)}`. The **relative**
count uncertainty :math:`1/\sqrt{N(t)}` grows as
:math:`e^{t/(2\tau_\mu)}`. The same inverse-square-root scaling approximates
asymmetry errors for slowly varying polarisation, fixed detector balance, and
negligible background. Corrections and background can change that scaling.
Three modes are offered in the grouping dialog's **Binning** control:

==================  =============================================================
Mode                Output bin width
==================  =============================================================
Fixed               bunching factor × raw width, everywhere
Variable            grows exponentially from *Initial bin* at t = 0 to
                    *Bin at 10 μs*
Constant error      grows as :math:`e^{t/\tau_\mu}` from *Initial bin* —
                    approximately equal counts for slowly varying signals
==================  =============================================================

The **Binning** selector and fixed factor share one row. **Variable** and
**Constant error** show **Initial bin** on an indented row below; **Variable**
also shows **Bin at 10 µs** on the following indented row. The extra fields do not widen
the settings column.

All three are display/fit-input transformations: the raw histograms are
never modified, and changing mode (or any width) is always reversible. In
all modes the *counts* are summed onto the output bins and the
asymmetry formed per output bin — at late times the raw bins hold zero
counts, where an asymmetry ratio per raw bin is undefined while summed
raw independent counts have additive Poisson variance. Deadtime-corrected
counts retain measured counting variance through the same bin sums; they are
not treated as fresh Poisson observations. Shared-background covariance is
propagated separately, including overlap with the estimation window.

Target widths and actual coordinates
------------------------------------

**Variable** and **Constant error** evaluate their target width at the actual
left edge of each output bin: the first contributing acquisition-bin centre
minus half the native width. The time is relative to the selected exact t0,
including its fractional-bin residual. Negative left-edge times use the width
at zero. The target is rounded to the nearest positive whole number of native
bins, with at least one bin. Half-integer targets round upward (half-up).
The comparison uses the fractional part of the floating-point width ratio,
without a tolerance that moves neighbouring representable values into a tie.
This tie convention is an Asymmetry choice.

The realised width can therefore be smaller or larger than the target. For
example, a 0.12 μs target on a 0.1 μs acquisition grid selects one observation;
a 0.25 μs target selects three. No acquisition bin is split or interpolated.
The timestamp is the midpoint of the actual first and last contributing native
centres, never the midpoint of a nominal requested interval.

The selected good-bin window is inclusive. Base nonuniform binning retains all
its observations, including a partial final bin. **Fixed** drops an incomplete
raw group and retains every complete group. An additional **Bunch:** merge
also drops its incomplete final group, even when its base mode is nonuniform.

.. image:: /_generated/screenshots/nonuniform_binning.png
   :alt: Fixed, Variable, and Constant error count reductions on a coarse synthetic grid.
   :width: 100%

.. _display-bunching:

Display bunching
----------------

Scripted TF calibration has its own ``CalibrationOptions.count_packing``
request, independent of ``ReductionSettings.rebin`` and display merging.
Omission inherits the source's fixed bunching factor; an explicit positive
integer replaces it, without composition. See :ref:`calibration-count-packing`
for the count-sum, trailing-bin, and time-window semantics and a scripting example.

The main toolbar's **Bunch:** control merges that many recorded output bins.
Its tooltip is ``Merge this many recorded output bins.`` The grouping dialog
sets the base binning; the toolbar composes with it. Fixed factor 4 and
**Bunch:** 2 therefore combine eight acquisition bins per displayed point.
In **F-B asymmetry**, each of the three :ref:`Saved views <gui-usage-saved-views>`
keeps its own display factor. Selecting an unused slot copies the current
factor and axis settings. The numbered buttons are available in **F-B
asymmetry**, and **Bunch:** also works in **Raw counts** and **Individual
groups**.

For histogram-backed F–B asymmetry, **Fixed**, **Variable** and **Constant error**
all merge counts and their shared-background uncertainty before forming the
ratio. G+R pools prepared counts and variances before background, binning, and
one ratio. G−R bins each separately prepared set on common native support, then
subtracts their asymmetries with independent marginal variances added.
**Raw counts** and **Individual groups** each sum the detector counts and
propagate their counting errors once at the combined fixed factor. Points are
placed at the centres of the complete bins. **Individual groups** applies the
lifetime correction to the sums and errors at those centres. A merge larger
than the record leaves no complete output point.
Curves without a resolved histogram observation and rotated projections use the
curve-bin mean described below.

**Bunch:** also sets the observations available to the next time-domain F–B
fit. The x-axis limits frame the plot, and the fit window selects the bin
centres used for fitting. If a run has too few recorded bins to complete a
merge, **Fit** is disabled and the status bar reports, for example,
``No complete bins at Bunch 32. Reduce Bunch.`` A fit window that excludes every
bin reports ``No bins in the fit window.`` Completed fits retain their original
input attribution. Follow the :ref:`EuO saved-view walkthrough
<euo-saved-views>` to compare fine and coarse views of one run.

Direct reduction, the workflow, CLI, and histogram toolbar honour the same
authored merge without a spectral peak veto. This permits deliberate averaging
of a known fast line. Inspect native-resolution data when choosing the width;
FFT and MaxEnt sampling checks apply when those operations are requested.

Good-bin window
---------------

The good-bin endpoints are inclusive, zero-based indices into the aligned
grouped counts. Both endpoints must be integers with
``0 <= first_good_bin <= last_good_bin < number_of_bins``. An absent first
endpoint selects bin 0; an absent last endpoint selects the final bin.
The selected window is applied before any binning mode.

A reversed window raises ``ValueError`` with, for example,
``good-bin window [7, 3] is reversed.`` An endpoint beyond a ten-bin record
raises ``good-bin window [3, 100] is outside 10 bins.`` Invalid windows are
rejected rather than clamped or replaced by the full record. A saved project
containing such a window still loads; reduction of the affected run raises
the error so the window can be corrected.

Forward and backward arrays must have equal one-dimensional shape. A
mismatch raises ``count arrays must have equal shape.`` Supplied count
variances must match that shape and be finite and non-negative; the
acquisition-bin width must be finite and positive. File-derived profile
windows use these same checks. Projects retain saved invalid windows when
loaded; reducing an affected dataset raises the named window error.

Uncertainty of merged counts
----------------------------

An estimated background level is shared by every raw bin. Merging m bins
therefore contributes m² times its level variance, together with the
covariance term for overlap with its estimation window. All binning modes
propagate these terms before forming the asymmetry ratio. Summing per-bin
error squares alone loses the shared contribution. See
:ref:`background-count-uncertainty` for the complete noise model.

Reduced-curve errors remain conditional on the applied alpha/beta, even when
the calibration record carries errors and covariance. Shared correction terms
in marginal point errors do not make an ordinary fit a correlated likelihood;
see :ref:`conditional-calibration-errors` and :ref:`asymmetry-counting-errors`.

Fixed
-----

The default. Every output bin merges the same number of raw bins.

*When to use this.* Oscillating (TF) data, Fourier analysis, and MaxEnt —
anything that needs uniform time sampling. Keep the bunching factor small
enough that the highest frequency of interest stays below the Nyquist limit
:math:`f_c = 1/(2\Delta t)`; rebinning is a low-pass filter, which can also
be used deliberately to suppress an unwanted high-frequency component.

Variable
--------

Width grows smoothly as

.. math::

   w(t) = w_0 \left( \frac{w_{10}}{w_0} \right)^{\max(t,0)/(10\,\mu\text{s})},

set by the width at t = 0 and the width at 10 μs (WiMDA's two-knob
convention; defaults 0.08 μs and 0.25 μs).

*When to use this.* Relaxation data where the early-time shape matters (a
fast front, a Kubo–Toyabe dip) but the tail evolves slowly — fine bins
where the physics is fast, coarse bins where only the level matters. The
growth is gentler than constant-error mode, so it preserves more late-time
structure at the cost of growing error bars.

Constant error
--------------

Width grows at exactly the muon decay rate,

.. math::

   w(t) = w_0\, e^{\max(t,0)/\tau_\mu},

so short bins contain approximately equal expected counts under pure muon
decay. Asymmetry errors are approximately flat when polarisation varies slowly;
finite widths, rounding, background, and corrections can change that. One knob: the
initial width sets the statistics level of every bin.

*When to use this.* Weak, slow relaxation followed to long times (20–32 μs
pulsed-source work): the late-time statistics are easier to inspect. Two
caveats: late output bins become microseconds wide, so any structure faster
than the local width is averaged away — check with fixed binning first that
nothing oscillates; and the final bin, truncated by the good-data window,
carries fewer counts than the rest.

Rebinning programmatically
--------------------------

A :class:`~asymmetry.core.transform.rebin.BinningSpec` selects the mode,
fixed factor and non-fixed widths. Its ``merge`` combines that many output
bins at the count level; a fixed factor of 4 with merge 2 equals factor 8.
An incomplete final group of output bins is dropped. Reduction records the
spec it used.

Cached reductions and wizard analyses carry the numerical binning identity.
An analysis from a different policy is not reused as current. Saved fit and
calibration results keep their recorded values; opening a project does not
run a new fit.

.. code-block:: python

   from dataclasses import replace
   from asymmetry.core.transform import binning_spec, reduce_grouped_asymmetry
   from asymmetry.core.transform import correction_flags_from_grouping

   grouping = run.grouping
   bins = replace(binning_spec(grouping), merge=4)
   flags = correction_flags_from_grouping(grouping)
   result = reduce_grouped_asymmetry(
       histograms=run.histograms, grouping=grouping, binning=bins,
       forward_idx=[0], backward_idx=[1], alpha=grouping["alpha"],
       use_deadtime=flags.use_deadtime, deadtime_mode=flags.deadtime_mode,
       use_background=flags.use_background, metadata=run.metadata,
   )

Choose the zero-based detector indices for the required pair. The returned
asymmetry and errors are in percent. The workflow and CLI ``reduce --rebin``
use the same count-level merge. For period sums and differences,
:func:`~asymmetry.core.transform.reduce.reduce_period_asymmetry` prepares
common observed native support before binning. G+R forms one ratio from pooled
prepared counts with background once; G−R differences separately reduced sets.
Incompatible widths or empty common support make that combination unavailable.

To replay the selected pair, calibration, period operation, corrections, and
base binning from an explicitly prepared run, use
:func:`~asymmetry.core.transform.preparation.prepare_histogram_asymmetry`:

.. code-block:: python

   from asymmetry.core.transform.preparation import prepare_histogram_asymmetry

   result = prepare_histogram_asymmetry(
       run, merge=4, facility=None, reference=None,
   )

Here ``facility=None`` uses the existing facility resolution from the run's
metadata and grouping; an empty string explicitly disables facility-specific
conventions. ``reference=None`` supplies no reference acquisition.
For reference subtraction, supply a resolved ``BackgroundReference`` with its own
timing and scaling. The operation adapts the reference exposure for each selected
period. It reads complete good-bin support from the run; it does not infer how an
existing curve was cropped, rotated, or merged. An extra merge is relative to
the run's base output bins. This is the same numerical operation used by the
histogram toolbar. The API is synchronous; interactive applications run expensive
preparation in their task infrastructure and can supply ``cancel_check``.

Absent binning keys use fixed factor 1 and widths 0.08/0.25 μs. Present invalid
values raise errors, for example
``binning mode 'Varaible' is not one of fixed, variable, constant_error.`` or
``bunching factor must be an integer >= 1; got 'abc'.`` Both widths must be
finite and positive. A saved invalid grouping payload can be loaded; consuming
it for a profile or reduction raises the named error. A non-positive width raises, for example,
``bin0_us must be finite and > 0; got -1.``

Curves without raw counts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`MuonDataset.merge_curve_bins <asymmetry.core.data.dataset.MuonDataset.merge_curve_bins>`
and :func:`~asymmetry.core.transform.rebin.merge_curve_bins` compute the
**unweighted arithmetic mean** (not an inverse-variance weighted mean) of
consecutive curve points. For each complete group of :math:`k` consecutive
points,

.. math::

   \bar{t}_I = \frac{1}{k}\sum_{j=1}^{k} t_j, \qquad
   \bar{A}_I = \frac{1}{k}\sum_{j=1}^{k} A_j, \qquad
   \sigma_{\bar{A},I} = \frac{1}{k}\sqrt{\sum_{j=1}^{k}\sigma_j^2},

where the error formula applies to independent inputs without retained counting
noise; when :meth:`~asymmetry.core.data.dataset.MuonDataset.merge_curve_bins`
carries retained counting influences, it propagates those influences through
the same :math:`1/k` unweighted mean, preserving known shared acquisition and
background-estimator noise. Because every point in a merged group receives
equal weight :math:`1/k` regardless of its uncertainty, unweighted curve
merging gives different values and uncertainties from both counts-first
reduction (which sums counts before forming the ratio) and an inverse-variance
weighted mean whenever counts are sparse, background-subtracted, or
heteroscedastic. Workdir-stored curves,
rotated-frame projections and unresolved custom/historical curves use this
explicitly named curve operation.
Single/global wizard merging instead uses counts-first preparation when the
actual histogram observation is recorded. Attached raw counts alone do not
establish that context. Cropping retains the selected output-bin membership
before a subsequent merge; base, toolbar, and wizard factors compose once.

.. code-block:: python

   coarse = dataset.merge_curve_bins(8)

A factor of one returns a copy. A trailing partial group is dropped. Unknown
correlations cannot be recovered from marginal errors alone. Values and
uncertainties retain the input's fraction or percent scale. The raw
acquisition record remains unchanged.

Notes
-----

Fourier and MaxEnt analyses require uniform sampling. Count fitting retains
its explicit fixed packing, even for a shorter selected window. If no complete
fit bin remains, the requested fit reports no usable input before preparing
unused corrections; see :doc:`/reference/count_domain_fitting`. Curve fits
evaluate the model at the prepared point timestamps, with each point's own error.
This centre-point approximation
does not account for signal averaging within wide bins: rapid oscillations can
lose amplitude and acquire a phase shift. Nyquist is a sampling limit, not a
guarantee of negligible bin averaging. Nonuniform weights alone do not make the
point-model expectation exact.

Compared with other programs
----------------------------

WiMDA 1.326 offers **Variable** and **Constant error** width controls. On a
controlled 0.1 μs acquisition grid with initial width 0.12 μs and Variable
width at 10 μs of 0.25 μs, nearest-width selection at the actual left edge
matches all eight Constant error point values and eleven shared Variable
point values within 0.0005 percentage points (ASCII export precision).
This is a bounded membership comparison, not universal output equality or a
measurement of WiMDA's tie policy.

The recorded WiMDA timestamps and terminal support differ from Asymmetry's
actual contributing-bin midpoints and inclusive nonuniform tail. Asymmetry
uses the literal 10 μs Variable law above. The value-only control does not
identify WiMDA's internal growth approximation or establish the same positive-,
sparse-, or corrected-count error treatment.

musrfit 1.12.1 (revision ``708f777b``, ROOT 6.40.04) uses integer packing for
ordinary count/asymmetry fits; this is not the same two-knob nonuniform law.
In controlled summed-count packing cases, all exported interior groups agree in
count sums and mean native centre timestamps (for example, all nine exported
packing-four groups starting at raw bin 20 match, while the tenth complete
group is not exported by that build). Separately, packed F/B ratios exhibit an
unresolved first-point difference (so recorded F/B equivalence is scoped to
``packing 1``); integer-t0 versus exact-t0 coordinates also follow each
program's own convention and must be matched separately. See the `musrfit
packing guide <https://musruser.psi.ch/Tutorial/Tutorial1.html>`_ and `musrfit
user manual <https://lmu.pages.psi.ch/musrfit-docu/user-manual.html>`_
(edition V1.10.0).

In Mantid 6.16.1, histogram `Rebunch v1
<https://docs.mantidproject.org/v6.16.1/algorithms/Rebunch-v1.html>`_ combines
whole bins and retains a partial final group; `Rebin v1
<https://docs.mantidproject.org/v6.16.1/algorithms/Rebin-v1.html>`_ can redistribute
fractional overlaps and offers ``FullBinsOnly``. Histogram-centre coordinates
identify the actual retained edges. These are distinct operations, not the
same Variable/Constant error controls. This comparison uses the Mantid 6.16.1
algorithm documentation; no matched native Variable or
Constant error comparison is claimed. The recorded fixed-packing/history control
in :doc:`/explanation/comparison` has a different scope. `Fit v1
<https://docs.mantidproject.org/v6.16.1/algorithms/Fit-v1.html>`_ defaults to
``CentrePoint`` and separately offers histogram evaluation for supported models.

The controls establish their stated count/bin membership, rather than identical
spectral or no-bin diagnostics across these programs. Asymmetry honours authored
binning without a spectral veto, retaining sampling guards on actual FFT requests.
See :ref:`comparison-binning` for the comparison scope.

Gaussian fitting support
------------------------

Counts-first preparation retains every contributing count, including bins whose
individual ratio is undefined or has zero first-order variance. Usability is
classified on each final requested output bin. Cropping retains the selected
bin membership before another merge; it does not remove unusable observations
before summing their counts. The full output time grid is retained for spectral
operations. Gaussian fitting alone selects the usable observations, as described
in :ref:`asymmetry-error-fallback`.

.. rubric:: References

- S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt, *Muon
  Spectroscopy: An Introduction* (Oxford University Press, Oxford, 2022) —
  rebinning schemes and counting statistics.
- F\. L. Pratt, Physica B **289–290**, 710 (2000);
  `WiMDA homepage and manual <https://shadow.nd.rl.ac.uk/wimda/>`_
  (version 1.326; original manual v1.2, 2005).
- A\. Suter and B. M. Wojek, Phys. Procedia **30**, 69 (2012);
  musrfit 1.12.1 (executed build);
  `musrfit user manual <https://lmu.pages.psi.ch/musrfit-docu/user-manual.html>`_
  (edition V1.10.0).
- Mantid 6.16.1, `Rebunch v1
  <https://docs.mantidproject.org/v6.16.1/algorithms/Rebunch-v1.html>`_,
  `Rebin v1 <https://docs.mantidproject.org/v6.16.1/algorithms/Rebin-v1.html>`_,
  and `Fit v1 <https://docs.mantidproject.org/v6.16.1/algorithms/Fit-v1.html>`_.
