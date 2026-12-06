.. _deadtime-correction:

Deadtime correction
===================

.. index:: !deadtime

The **Deadtime** card of the Grouping window's Corrections column (see
:doc:`../detector_grouping`) configures the profile's deadtime policy inline;
its header shows the live mode summary (e.g. "off", "manual (10.000 ns avg)")
even while the card is collapsed. Four modes are available:

* ``Off`` disables the correction.
* ``File`` uses per-detector deadtime values already present in a run file.
  This stays the default starting point for raw histogram formats, even when the currently selected run does not
  itself provide file deadtime values.
* ``Manual`` shows a per-detector value table, editable directly, and is
  also where calibrated values are stored.
* ``Estimate`` fits each source detector separately, takes the arithmetic mean
  of the fitted coefficients, and applies that one value to every detector.
  It does not fit an average detector spectrum.

File coefficients are stored internally in μs. The NeXus-v2 loader converts
explicit supported μs/ns declarations once, so 20 ns and 0.02 μs produce the
same correction. Missing or other declarations and legacy v1/HDF4 retain their
stored-value-as-μs convention; project coefficients are not reconverted.
This intentionally differs from the compared musrfit 1.12.1 path; see
:ref:`comparison-deadtime-units`.

A requested ``File`` correction uses the run's own coefficients for the required detectors,
including a genuinely supplied all-zero identity. Missing or incomplete required file
coefficients skip the entire deadtime operation; every histogram remains
uncorrected by that operation, including both periods of a period sum or
difference, and other enabled operations continue. The
preview accepts **Apply** and displays:
``File deadtime correction not applied: a complete per-detector deadtime table is unavailable. Continuing uncorrected.``
The request remains ``from_file`` with status ``skipped`` and no applied table.
**From file** remains selectable for an incomplete or absent acquisition table;
the preview resolves whether the selected groups have the required coefficients.
Its card says "The preview reports whether the selected groups have file deadtime values."
An authored Manual or Estimate table cannot supply missing file coefficients.
Invalid Manual settings, missing exposure for a non-zero correction, and
saturation remain errors. ``Off`` explicitly disables correction. Applied
outcomes record the actual table in original detector order, required raw-bin
intervals, frame count, coefficient source, and uncertainty convention.

.. image:: /_generated/screenshots/grouping_file_deadtime_warning.png
   :alt: Missing file deadtime warning with a usable preview and enabled Apply.
   :width: 100%

The section adapts to the selected mode, showing only the controls that mode
uses so the Corrections column stays readable without scrolling. ``Off`` shows the
mode radios and a **Deadtime correction is disabled.** note. ``Manual`` shows
the editable ``Per-detector values (ns)`` table with its **Fill all** and
**Cal** buttons, height-capped at six rows so larger detector counts scroll
inside the table rather than the column. ``File`` and ``Estimate`` collapse to a
one-line summary — the mean deadtime value times the detector count followed by
the maximum-correction figure (for example, ``10.000 ns × 4 detectors · max
correction at t=0: 1.2%``) — with a **Show per-detector values** disclosure that
reveals the read-only table on demand; ``Estimate`` also keeps its source-run
picker and **Estimate** button.

**Estimate** and **Cal** run in cancellable background tasks. Both require
finite positive good-frame exposure; a missing value raises
"Deadtime correction rejected: good frames must be finite and > 0".
For each detector they fit the rational forward mean [isis_deadtime]_

.. math::

   N(t)=N_0\exp(-t/\tau_\mu),\qquad
   M(t)=\frac{N(t)}{1+N(t)d/(\Delta t F)}.

The free parameters are a non-negative amplitude :math:`N_0` and a signed
coefficient :math:`d` in μs. The lifetime is fixed to the canonical muon
lifetime; there is no fitted count background or polarisation term. The
objective is the sum of squared raw-count residuals divided by
:math:`\max(M_\mathrm{observed},1)`. These plug-in Poisson weights do not use
``Histogram.count_variance``. Trial means outside the positive denominator
domain have infinite cost. The transformed ISIS regression supplies a starting
point, rather than the fitted objective.

``Cal`` retains the individual coefficients. ``Estimate`` takes their
unweighted arithmetic mean, regardless of detector rate or fitted precision,
and broadcasts it. Pooling counts before fitting is a different estimator:
the rational response is nonlinear, so these operations generally do not
commute, even for a common coefficient when detector rates differ.

The core ``fit_deadtime_calibration`` API returns an immutable
``DeadtimeCalibration`` with coefficients, conditional Minuit Hessian standard
errors, method, and source run. For ``method="estimate"`` the shared error is
:math:`\sqrt{\sum_i s_i^2}/n`, assuming independent detector fits. This is an
error on the arithmetic mean, not detector-to-detector scatter or uncertainty
from choosing a common coefficient. The errors condition on the fixed lifetime,
exposure, selected bins, and decay model. They exclude model mismatch, physical
deadtime correlations, and uncertainty in those fixed inputs; neither the mean
formula nor these errors establish confidence-interval coverage.
``calibrate_deadtime_from_histograms`` returns the coefficient list and
``estimate_deadtime_from_histograms`` returns its arithmetic mean. All three
require the ``num_good_frames`` keyword.

The Grouping dialog offers source runs from the current instrument fingerprint.
``Estimate`` uses its source-run picker; ``Cal`` uses the preview reference run,
falling back to the first candidate if it is absent. Both pass **all raw source
histograms**, including detectors outside the selected groups, and the source
run's exposure. Each fit starts at that histogram's stored integer t0 and uses
at most 400 bins, bounded by the array end. These buttons do not pass the
Grouping dialog's effective t0 overrides, post-t0 offset, or last-good bound.

Scripted callers can supply ``detector_t0_bins``, a non-negative
``t_good_offset``, an inclusive ``last_good_bin``, and ``max_bins``. The start
is the supplied or stored t0 plus the offset, bounded below by zero; the end
is limited by the inclusive bound, array end, and cap. Each detector's time
starts at zero at its first fitted bin, with amplitude free. Fewer than three
selected bins or nonzero samples, or an unsuccessful detector fit, returns no
calibration for the request. Cancellation leaves the existing values intact.
The Grouping dialog reports failure without replacing its table. These
one-shot source fits are distinct from automatic policy refresh and Manual
entries; see :ref:`comparison-calibration-policies`.

The **Cal** button fits each detector histogram in the reference source run
separately, produces a resolved per-detector deadtime table, and populates the
manual table with those calibrated values. The **Max correction at t=0** figure reports the largest
absolute fractional change at a detector's first good bin, including decreases from negative
coefficients. This summary helps assess the correction before applying it;
the F/B reduction checks the observations required by its output and active
background estimators, including estimator samples outside the good window.
The whole-table summary is advisory: a warning about an unused detector does
not reject the selected reduction. The current F/B preview determines whether
**Apply** can proceed.

When ``Off`` is selected, deadtime correction is disabled. In ``Estimate``
mode, press **Estimate** to fit the currently selected source run. Its shared
coefficient is applied to every run following the profile. ``Cal`` uses
the preview reference source run only, but calibrates one deadtime value per
detector instead of a single shared value. The resolved deadtime values are stored on
the profile's deadtime policy, so every run following the profile shares the
same manual, calibrated, or estimated deadtime values, just as they already
share alpha and grouping.

The non-paralysable inverse acts on accumulated raw counts :math:`N` per bin,
before grouping or background subtraction [isis_deadtime]_:

.. math::

   N_\mathrm{corr} =
   \frac{N}{1 - N\,t_\mathrm{dead}/(\Delta t\,N_\mathrm{frames})}

For ``File`` mode, ``t_dead`` comes from the run file when available. For
``Manual``, ``Cal``, and ``Estimate`` workflows, Asymmetry resolves the
deadtime values from the profile's policy before the correction is applied.
A non-zero coefficient requires a finite, positive bin width and good-frame
count :math:`N_\mathrm{frames}` from that dataset. A NeXus file without valid
frame metadata cannot be corrected. PSI BIN/MDU and MusrRoot/LEM ROOT use the
stored normalisation :math:`N_\mathrm{frames}=1`. This is the current
loader convention, not evidence that the pulsed-source count-loss model
physically describes a continuous-source acquisition. A coefficient used with
that normalisation must be supplied consistently; no alternative exposure is
inferred.
The scriptable ``apply_deadtime_correction`` function requires the
``num_good_frames`` keyword; it has no acquisition default.

PSI BIN/MDU and MusrRoot/LEM ROOT data usually do not ship NeXus-style file
deadtime constants. A requested ``File`` correction then continues uncorrected
with a warning. Those runs
can still use ``Manual`` or ``Estimate`` deadtime correction, with ``Cal``
available to populate per-detector manual values from the selected preview
run. Availability of those controls does not validate the physical correction
for PSI acquisition conditions. Stored ROOT banks can already be preprocessed;
non-negative values alone do not establish raw Poisson statistics. Nonzero
continuous-source calibration and corrected-bank statistics need
acquisition-specific evidence. The background correction path remains separate
and optional.

Domain of the correction
------------------------

File and manual tables, calibration-text imports, and promoted fit coefficients
preserve finite negative values. A fitted coefficient is an empirical count-rate
correction parameter, distinct from the positive physical recovery time of a
detector. A negative value reduces corrected counts; its sign alone is not a
reason to reject it. Non-finite coefficients are invalid. A table containing
only zeros is a no-op and does not require a frame count. The **Estimate** and
**Cal** fits use the rational forward model without a sign constraint.
Manual entries may have either sign or be zero; the validation message is
"Manual deadtime values must be finite for every detector."

For a signed coefficient define :math:`x=N t_\mathrm{dead}/(\Delta t
N_\mathrm{frames})`. F/B reduction first resolves the selected detector pair,
its integer alignment and inclusive good window. Binning drops incomplete terminal groups, and an
explicit output time range selects merged-bin centres without moving their
edges. It corrects only those consumed output
samples and the exact union of samples required by active range, tail-fit,
or reference backgrounds. Range samples retain exact explicit bounds; only automatic defaults receive beam-period trimming. Inactive
configured windows, unused detectors, excluded prefixes, and gaps between
required windows add no correction dependency. Fixed backgrounds add no
estimation samples. Dedicated timing searches and deadtime calibration fits
retain their raw inputs.

Asymmetry also checks that the required observations with non-zero correction
have finite non-negative raw counts, positive exposure and bin width, and
:math:`x<1` with a finite inverse. A required pole rejects the requested
calculation; acquired histograms remain available for inspection and editing.
No observations are clipped, zero-filled, or renumbered. A missing required
File coefficient instead skips correction for all participating sample/reference
periods or requested group cohort. An unused missing File entry cannot suppress correction. Manual tables
remain validated for every detector.

For example, 10 counts, a
0.1 μs coefficient, 1 μs bins and one frame produce:

   "Deadtime correction rejected for detector 1: occupancy N·τ/(Δt·F) reaches 1
   at bin 0 (1 bins at or above 1); the non-paralysable model requires < 1."

The detector number is one-based; the bin index is zero-based. The **Deadtime**
card displays the same rejection wording for its summary bin. Invalid frame
metadata produces "Deadtime correction rejected: good frames must be finite"
or "Deadtime correction rejected: good frames must be finite and > 0".
A rejected interactive apply preserves the run's arrays and grouping. A project
whose saved correction is rejected keeps the freshly loaded, uncorrected run
and logs the rejection with deadtime correction disabled.

Below the pole there is no arbitrary percentage cutoff. Differentiating the
inverse shows that the conditional delta method would amplify relative count
uncertainty by :math:`1/(1-x)`. A large positive correction is sensitive to
statistical and calibration errors. Asymmetry retains measured-count variance
instead of applying that derivative; its convention and limitations are below.
Deadtime must act before count subtraction: applying this nonlinear inverse to subtracted
counts is not an equivalent operation.

Count uncertainty conventions
-----------------------------

Correcting a count value does not make it a new independent Poisson observation.
The error convention must be specified separately from the inverse formula.
For measured counts :math:`M`, corrected counts :math:`C=M/(1-x)`, and fixed
calibration and exposure, three distinct conventions are

.. math::

   v_{\mathrm{measured}}=M,\qquad
   v_{\mathrm{corrected\ Poisson}}=C,\qquad
   v_{\mathrm{delta}}=\frac{M}{(1-x)^4}.

The last expression follows by differentiating the inverse and assuming
:math:`\operatorname{var}(M)=M`. That assumption is conditional: detector
deadtime can change the observation statistics [counting_uncertainty]_. None
of these expressions alone establishes coverage for a physical detector or
includes uncertainty in its calibration coefficient or frame exposure.

An executed **Mantid 6.16.1** comparison of **ApplyDeadTimeCorr** preserves the
workspace's supplied errors, including errors that differ from :math:`\sqrt{M}`.
With counts [100, 25], errors [10, 5], 1 μs bins, 100 frames, and a 0.2 μs
coefficient, the corrected values are [125, 26.315789473684212] and the errors
remain [10, 5]. The correction table supplies coefficients, without a
coefficient-error column [mantid_deadtime_errors]_.

An executed **musrfit 1.12.1** comparison (revision ``708f777b``, ROOT 6.40.04)
of single-histogram fitting gives a different error convention. For 100000
counts per 0.1 μs bin, 100000 frames, and a 0.02 μs coefficient, its exported
corrected count is 125000 and its error is 353.553, the rounded value of
:math:`\sqrt{125000}`. The check disables count-rate scaling and uses one raw
bin per output bin. Grouping unequal detectors and packing four bins retains
this corrected-Poisson convention. The six-significant-digit export is compared
at relative tolerance :math:`5\times10^{-6}`. These checks concern exported
single-histogram errors, not every musrfit fit or likelihood mode.

Asymmetry uses :math:`v_{\mathrm{measured}}`: the independent variance is the
measured count before correction, or a supplied ``Histogram.count_variance``.
For example, 100 measured counts, a 0.2 μs coefficient, 1 μs bins, and 100
frames give 125 corrected counts with counting error 10. This agrees with
Mantid's retention of supplied errors on the recorded inputs. The coefficient
and exposure are fixed; their uncertainties and physical deadtime-induced
correlations between acquisition bins are excluded. This conventional
approximation does not certify coverage near the inverse pole.

Deadtime preparation returns copies; the run retains its original acquisition
histograms. Alignment, grouping, background estimation, and binning carry the
variance alongside the corrected counts. Integral asymmetry, analytic count-ratio
α errors, Gaussian count fits, and grouped Fourier/MaxEnt inputs use the same
basis. Shared-background uncertainty remains separate. Fitters receive marginal
errors rather than a full covariance likelihood.
The array-level ``apply_deadtime_correction`` returns count values alone;
``prepare_histograms_with_deadtime`` retains its full-input contract and returns
histogram copies with their variance
and the correction outcome for uncertainty-aware scripted reduction.
See :doc:`/explanation/comparison` for the bounds of the program comparisons.

ISIS calibration and signed coefficients
----------------------------------------

The published ISIS procedure fits individual detectors in a high-statistics
silver run, using a fixed muon lifetime and negligible background
[isis_deadtime]_. With :math:`M` the measured accumulated counts, the
lifetime-corrected counts obey a line
:math:`M(t)\exp(t/\tau_\mu)=a+bM(t)`. Its inferred coefficient is
:math:`t_\mathrm{dead}=-b\Delta t N_\mathrm{frames}/a`. The instrument-upgrade
report describes a zero-field silver measurement [isis_silver]_; the WiMDA
manual describes cycle-dependent silver calibration and per-detector file
values [wimda_deadtime]_.

An unconstrained fitted slope can have either sign. Counting fluctuations or
departures from the assumed single exponential and background can therefore
produce a negative coefficient even when the physical recovery time is positive.
This explains possible mechanisms, not the cause of a particular file's values:
that requires its calibration inputs, uncertainties and fit diagnostics.

Compared with other programs
----------------------------

Missing File deadtimes give a warned whole-operation uncorrected result,
under Asymmetry's availability policy. musrfit 1.12.1 can correct
histograms with supplied coefficients while leaving others unchanged; Mantid
6.16.1 distinguishes its numerical algorithm, GUI validation, and loader paths.
Asymmetry also skips the whole operation for incomplete tables, including
participating periods and a reference background. It never borrows a reference
run's coefficients from the sample. Complete zero tables are identities.
See :ref:`comparison-deadtime-availability` for the availability comparison and
:ref:`comparison-deadtime-scope` for the deliberate observation choice.
Grouped raw-count fits, FFT, and MaxEnt resolve their actual requested group
cohort before preparation. A joint fit, selected Fourier average, or MaxEnt
reconstruction uses one atomic sample/reference decision. Single-group requests
need only that group. Prepared grouped counts carry their domain and source;
a subset cannot serve another group or a larger cohort. Standalone
``prepare_histograms_with_deadtime`` still corrects every supplied observation.

**Mantid 6.16.1**, run as a binary, accepts signed coefficients in
``ApplyDeadTimeCorr`` v1. For counts [5, 20], 1 μs bins and 10 good frames,
coefficients −0.1, 0 and +0.1 μs give [4.761904761904762, 16.666666666666668],
[5, 20] and [5.2631578947368425, 25], respectively. Asymmetry agrees with both
these outputs and the analytic inverse to relative tolerance :math:`10^{-12}`.
Mantid's ``CalMuonDeadTime`` v1 also returns signed fits: noiseless synthetic
inputs generated with coefficients −0.02, 0 and +0.02 μs recovered those
coefficients within :math:`2\times10^{-12}` μs. Those inputs used
:math:`N_0=10000` counts/bin, a 2.1969811 μs lifetime, 0.016 μs bins with edges
:math:`0.496+k\times0.016` μs (:math:`k=0,\ldots,282`), one million frames,
and a 0.5–5 μs fit range. Measured means were generated from the forward
non-paralysable model with Poisson standard deviations. Its published algorithm
examples include negative fitted values [mantid_deadtime]_. This establishes signed
behaviour, without implying that every fitted calibration is adequate.
Asymmetry's rational calibration agrees on these noiseless inputs within
:math:`10^{-9}` μs. It fits raw-count residuals with Poisson standard deviations;
Mantid fits the transformed regression, so noisy-data estimator equivalence is
not asserted.

**WiMDA** (original manual v1.2, Sec. 5.9 and Appendix B [wimda_deadtime]_)
describes per-detector file/manual deadtime correction, calibration-file
loading, and uniform and individual calibration workflows. Those manual
descriptions do not establish WiMDA 1.326's signed-coefficient acceptance,
detailed fitting objective, pooling rules, or binary numerical agreement. See
:doc:`/explanation/comparison` for the bounds of these comparisons and
:ref:`comparison-deadtime-calibration` for estimator and uncertainty
distinctions, including Mantid 6.16.1 and musrfit 1.12.1.

.. image:: /_generated/screenshots/signed_deadtime.png
   :alt: Deadtime card showing finite negative and positive manual coefficients
   :width: 620px

.. rubric:: References

.. [isis_deadtime] S\. H. Kilcoyne, RAL-94-080 (1994), Sec. 4, pp. 30–31,
   `ISIS report <https://epubs.stfc.ac.uk/manifestation/7175/RAL-94-080.pdf>`__.
.. [isis_silver] S\. Manolopoulos, RAL-TR-2004-013 (2004), p. 4,
   `instrument report <https://discovery.ucl.ac.uk/id/eprint/10081716/1/RAL-TR-2004-013%20mSR%20spectrometer%20upgrade.pdf>`__.
.. [wimda_deadtime] F\. L. Pratt, WiMDA Manual, v1.2 (2005), Sec. 5.9 and Appendix B,
   `author-hosted manual <https://shadow.nd.rl.ac.uk/wimda/WiMDA%20Manual.doc>`__
   (WiMDA 1.326 overview: `shadow.nd.rl.ac.uk/wimda/ <https://shadow.nd.rl.ac.uk/wimda/>`__).
.. [mantid_deadtime] Mantid 6.16.1 documentation,
   `ApplyDeadTimeCorr v1 <https://docs.mantidproject.org/v6.16.1/algorithms/ApplyDeadTimeCorr-v1.html>`__
   and `CalMuonDeadTime v1 <https://docs.mantidproject.org/v6.16.1/algorithms/CalMuonDeadTime-v1.html>`__.
.. [mantid_deadtime_errors] Mantid 6.16.1 documentation,
   `ApplyDeadTimeCorr v1 <https://docs.mantidproject.org/v6.16.1/algorithms/ApplyDeadTimeCorr-v1.html>`__.
.. [counting_uncertainty] S\. Pommé, R. Fitzgerald, and J. Keightley,
   Metrologia **52**, S3 (2015),
   `doi:10.1088/0026-1394/52/3/S3 <https://doi.org/10.1088/0026-1394/52/3/S3>`__.

- A\. Suter and B. M. Wojek, Phys. Procedia **30**, 69 (2012);
  musrfit 1.12.1 (executed build);
  `musrfit user manual <https://lmu.pages.psi.ch/musrfit-docu/user-manual.html>`_
  (edition V1.10.0).
