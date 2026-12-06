F–μ–F entangled states: measuring a bond length with muons
==========================================================

.. admonition:: Example data

   :ref:`Download the Rigi school data <rigi-school-data>` for the
   MuSR PTFE runs.

   Use your own zero-field fluoride spectra with sufficient time resolution to
   resolve the beating, plus an instrument calibration. The PTFE run numbers and
   bond-length fits below identify the demonstration. Check that an F–μ–F model
   is appropriate for your sample, then choose the time window and additional
   relaxation or background terms from your own data.

An implanted muon stopped between two fluorine neighbours in PTFE forms an
entangled three-spin F–μ–F state whose zero-field asymmetry beats with a
distinctive dip and partial recovery. Because the dipolar coupling scales as
:math:`r^{-3}`, fitting those beats with ``FmuF_Linear`` in **Fit** yields a
direct sub-ångström measurement of the muon–fluorine bond length. Always check
the fitted beats against the measured oscillations before interpreting the
distance or its uncertainty; see :ref:`fit-nuclear-dipolar` for the full model
family and assumptions.

Why PTFE hosts an entangled three-spin state
---------------------------------------------

PTFE has no double bonds and no unpaired electrons, so the implanted μ⁺ stays
**diamagnetic** — no muoniated radical forms. What it does instead is exploit
fluorine's extreme electronegativity: the muon sits between two F⁻ ions and pulls
them towards it into a nearly linear, hydrogen-bond-like **F⁻–μ⁺–F⁻** unit. The
muon (:math:`I = 1/2`) and the two ¹⁹F nuclei (:math:`I = 1/2`, 100% abundant,
no quadrupole) are coupled by the magnetic dipole–dipole interaction into a
closely bound three-spin system. In zero applied field the muon polarisation
does not simply relax; it oscillates in a characteristic non-exponential pattern
— a deep dip followed by a partial recovery and further beats — that is the
unmistakable fingerprint of the coupled centre.

The reason this measures a length is that the whole pattern is governed by one
frequency. The zero-field polarisation of the collinear centre beats at three
combination frequencies in the ratio :math:`(0.63, 1.73, 2.37)`, all scaled by a
single dipolar frequency

.. math::

   \nu_d = \frac{\mu_0\,\gamma_\mu\gamma_F\hbar}{8\pi^2\,r_{\mu F}^{3}},

which depends on nothing but the muon–fluorine distance :math:`r_{\mu F}`
(:math:`\gamma_\mu/2\pi = 135.5388095` MHz T⁻¹,
:math:`\gamma_F/2\pi \approx 40.06924` MHz T⁻¹).
The fluorine ratio uses the nuclear moment recommended by N. J. Stone,
INDC(NDS)-0794 (2019), p. 14, `doi:10.61092/iaea.yjpc-cns6
<https://doi.org/10.61092/iaea.yjpc-cns6>`_; the other constants follow
CODATA 2018 and the revised SI (:ref:`physical-constants-api`).
Because :math:`\nu_d \propto r_{\mu F}^{-3}`, fitting the beat frequency returns
the bond length directly. That is the deliverable of the classic muon-school
exercise on this dataset: *fit the F–μ–F relaxation function and derive the
dipolar coupling frequency* — and hence :math:`r_{\mu F}`.

The runs
--------

The Rigi school data include 30 MuSR runs collected on 22–23 April 2008 on a Teflon
sample. One is a transverse-field calibration run; the rest are a zero-field
temperature scan.

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Run(s)
     - Field / mode
     - Role
   * - ``17293``
     - TF 20 G (cooling)
     - Calibration run — its transverse precession fixes the detector balance
       :math:`\alpha` before any zero-field analysis.
   * - ``17294``–``17322``
     - ZF (0 G)
     - 29 zero-field runs spanning roughly 20–200 K. Run ``17294`` (20 K,
       41.6 MEv) is the highest-statistics base-temperature run and carries the
       cleanest F–μ–F beating in the set.

Every analysis run is zero-field: the F–μ–F coupling is nuclear and only weakly
temperature-dependent, so the physics is essentially the same across the scan,
and a single high-statistics base-temperature fit is the robust headline result.
The files are ISIS NeXus (HDF4) histograms, which the loader reads natively.

Step 1 — Calibrate α on the transverse-field run
------------------------------------------------

Every time-domain analysis starts from a balanced asymmetry, so the first job is
to calibrate :math:`\alpha`, the forward/backward detector normalisation, on the
one transverse-field run in the set. Load run ``17293`` and view it in the
time domain.

.. figure:: /_generated/corpus_screenshots/corpus_ptfe_tf_calibration.png
   :width: 100%
   :align: center
   :alt: The TF 20 G calibration run 17293 in the time domain, showing a slow
      transverse precession of about 0.27 MHz over the first 12 μs, with an
      advisory banner recommending the Transverse (Vector) grouping.

   The TF 20 G calibration run ``17293`` (Teflon, cooling), framed over the
   first 12 μs. The 20 G field drives a slow transverse precession —
   :math:`(\gamma_\mu / 2\pi) B \approx 0.27` MHz, a period of about 3.7 μs.
   An imbalance in detector response shifts the oscillation's baseline. The
   advisory banner (*"File tag: TF · If transverse, consider Transverse (Vector).
   Open Grouping…"*) points to the
   :doc:`/reference/grouping_calibration` dialog, where **Grouping** and the
   α estimate are performed; the plot is still at ``alpha = 1`` (uncalibrated)
   here. Past about 8 μs the forward and backward counts have run down and the
   raw asymmetry ratio grows noisy, which is normal for pulsed MuSR data and does
   not affect the estimate.

To estimate the detector balance for your analysis, open **Grouping**,
select run 17293 under **Calibration run**, and choose the method
appropriate for the observed transverse-field signal. Use **Estimate
calibration** and **Apply** to save the result in the grouping profile.
Reuse the profile across the zero-field runs if they share the detector
arrangement. The figures below use the on-file grouping and
:math:`\alpha=1`, with a constant offset in the fit.

Step 2 — Read the raw zero-field signature
------------------------------------------

Load zero-field run 17294 and select **F-B asymmetry**. Set the plot's
**X:** limits to 0–8 μs to inspect the dip and recovery.

.. figure:: /_generated/corpus_screenshots/corpus_ptfe_zf_signature.png
   :width: 100%
   :align: center
   :alt: The zero-field asymmetry of PTFE run 17294 at 20 K over the first 8 μs,
      showing a deep dip near 1.3 μs, a recovery bump near 2.2 μs, and decay into
      the baseline by about 4 μs.

   The raw zero-field asymmetry of run ``17294`` (20 K), framed over the first
   8 μs. This is the F–μ–F fingerprint: the polarisation falls from its ~15%
   initial value into a deep **dip** near 1.3 μs, **recovers** into a bump near
   2.2 μs, and beats once more before decaying into the baseline by about 4 μs.
   A simple relaxation — exponential or Gaussian — cannot produce the recovery;
   only a coherent, oscillating few-spin polarisation can. The non-monotonic
   dip-and-recovery is the direct time-domain evidence that the muon has formed a
   coupled F–μ–F centre, and its period sets the dipolar frequency the fit will
   quantify.

Step 3 — Fit the F–μ–F polarisation and read off the bond length
----------------------------------------------------------------

The dedicated model is ``FmuF_Linear`` — the analytic zero-field polarisation of
the collinear three-spin centre, parameterised **directly by** :math:`r_{\mu F}`
in ångström (see :ref:`fit-fmuf-linear`). Fitting it alone, however, fails: the
oscillation in real PTFE damps faster than the bare three-spin form predicts,
because each F–μ–F unit also feels weaker couplings to more distant fluorines
along the chain. Left uncompensated, the fit drives :math:`r_{\mu F}` to its
bound. The remedy is to multiply the polarisation by a **Gaussian** damping
envelope, which absorbs those distant-neighbour couplings, and add a flat
**Constant** background. The composite is entered as
``FmuF_Linear * Gaussian + Constant``, which Asymmetry assembles as

.. code-block:: text

   A(t): A_1*G_FmuF_linear(t,r_muF) exp(-(sigma*t)^2) + A_bg

.. dropdown:: The collinear F–μ–F polarisation and the frequency–distance relation

   For the symmetric linear centre — muon midway between two equivalent
   fluorines, the weak F–F coupling neglected — the zero-field polarisation has
   the closed form

   .. math::

      G_{F\mu F}(t)=\frac{1}{6}\Big[3 + \cos(\sqrt{3}\,\omega_d t)
      + \Big(1-\tfrac{1}{\sqrt{3}}\Big)
      \cos\big(\tfrac{3-\sqrt{3}}{2}\,\omega_d t\big)
      + \Big(1+\tfrac{1}{\sqrt{3}}\Big)
      \cos\big(\tfrac{3+\sqrt{3}}{2}\,\omega_d t\big)\Big],

   an oscillation at the three combination frequencies
   :math:`\tfrac{3-\sqrt{3}}{2}\,\omega_d`, :math:`\sqrt{3}\,\omega_d`, and
   :math:`\tfrac{3+\sqrt{3}}{2}\,\omega_d` — the :math:`(0.63, 1.73, 2.37)`
   ratio quoted above. The dipolar coupling
   :math:`\omega_d = (\mu_0/4\pi)\,\gamma_\mu\gamma_F\hbar\,r_{\mu F}^{-3}`
   carries the whole distance dependence, so the fit reports :math:`r_{\mu F}`
   rather than a frequency. The full model family — including the numerically
   powder-averaged variants — is documented at :ref:`fit-nuclear-dipolar`.

In **Fit → Single**, seed the amplitude at 14%, :math:`r_{\mu F}` at
1.15 Å, the Gaussian width at 0.35 μs⁻¹, and the offset at 0.5%. Use
**Bounds** to set the minima for the amplitude and the Gaussian width
to zero. Click **Fit** with the default good-time range.

.. figure:: /_generated/corpus_screenshots/corpus_ptfe_fmuf_fit.png
   :width: 100%
   :align: center
   :alt: The converged FmuF_Linear times Gaussian plus Constant fit on PTFE run
      17294, with the red fit curve tracing the dip and recovery. The
      parameter table shows r_μF = 1.297 Å, and the indicator beside Fit
      shows a reduced chi-squared of 1.44.

   The converged ``FmuF_Linear * Gaussian + Constant`` fit on run ``17294``,
   framed over the first 10 μs to show the beats and the fit overlay.
   The red **Fit** curve traces the dip and recovery. The
   **PARAMETERS** table reports the fitted amplitude :math:`A_1 = 14.67(5)\%`,
   the muon–fluorine distance :math:`r_{\mu F} = 1.297(1)` Å, the Gaussian
   damping :math:`\sigma = 0.396(3)` μs⁻¹, and a small residual background
   :math:`A_{bg} = 0.51(3)\%`. The **χ²ᵣ** indicator beside **Fit** shows
   1.44. The **RESULTS** card records ``ndof 1862 · npar 4``.

The fitted separation is about 1.30 Å. The 0.001 Å standard error
is conditional on the linear three-spin model and Gaussian envelope.
The residuals and **poor** quality rating limit the precision of a
structural interpretation. Brewer *et al.* found 1.172 Å in CaF₂, within
the 1.1–1.2 Å range reported for related systems.

.. note::

   The Rigi school exercise uses 2008 PTFE measurements. The 1.1–1.2 Å range
   comes from the literature on ionic fluorides and fluoropolymers and serves
   as a plausibility check for the fitted bond length.

Step 4 — The frequency-domain view
-----------------------------------

The same beating can be read as a spectrum. Switch to the **FFT** view; the
three combination lines of the F–μ–F centre sit sub-MHz, on the skirt of the
large zero-frequency (DC) term left by the decaying envelope. Because that DC
skirt dominates the raw transform, an apodisation filter matched to the beat's
coherence time is what makes the F–μ–F structure legible.

.. figure:: /_generated/corpus_screenshots/corpus_ptfe_fft.png
   :width: 100%
   :align: center
   :alt: The Fourier spectrum of PTFE run 17294 over 0 to 1.2 MHz, with a broad
      F–μ–F line cluster peaking near 0.47 MHz above the DC skirt, and the
      Fourier inspector showing a Lorentzian apodisation with a 4 μs time
      constant.

   The Fourier spectrum of run ``17294`` over 0–1.2 MHz. The broad
   sub-MHz **F–μ–F line cluster** peaks near 0.47 MHz — the frequency-domain
   image of the time-domain beating — riding on the DC skirt, which is framed to
   run off the top so the cluster stays legible. The **Fourier** inspector on the
   right carries the transform's own controls: the **Apodisation** section is set
   to a **Lorentzian** filter with **Filter τ (µs)** of 4.0, matched to the
   beat's coherence time to trim the noisy record tail, with **Suggest from
   data** available to choose it automatically; the signal source is
   **Grouped average** displayed as **(Power)^1/2**. The line cluster is broad
   under an ordinary FFT — sharpening it into the three resolved combination
   lines is the natural application of the MaxEnt estimator
   (:doc:`/reference/fourier_analysis`).

Assumptions and limitations
---------------------------

- **The fitted distance is biased high, and this is a model limitation.**
  ``FmuF_Linear`` assumes a *perfectly collinear, symmetric* centre with two
  equivalent fluorines at a single distance :math:`r_{\mu F}`. In PTFE the local
  geometry is neither exactly linear nor exactly symmetric, and forcing the
  collinear form onto a slightly bent unit — together with the Gaussian envelope
  absorbing part of the early-time curvature — pushes the fitted
  :math:`r_{\mu F}` upward, to ~1.30 Å against the 1.1–1.2 Å expectation. The
  refinement route is to relax the geometry: ``FmuF_General`` fits two
  inequivalent distances and a bond angle (:math:`r_1, r_2, \theta`), and
  ``FmuF_Triangle`` adds a third fluorine. Both are numerically powder-averaged
  and considerably slower than the analytic collinear form, so the collinear fit
  is the right *first* model and the excess distance is the signal to try the
  more general ones (see :ref:`fit-fmuf-general` and :ref:`fit-fmuf-triangle`).

- **Interpreting the "poor" χ² verdict.** A reduced :math:`\chi^2_\nu = 1.44`
  over 1862 degrees of freedom is a statistically significant excess over
  unity. A mismatch between the collinear model and a bent centre can
  contribute to the excess. Inspect the residuals for evidence of model
  mismatch before changing seeds.

- **The damping envelope is a modelling choice, not a prescribed term.** The
  guide names only "the FmuF relaxation function"; the Gaussian envelope is added
  because the bare centre over-oscillates. A Lorentzian (``Exponential``)
  envelope is the alternative used for cleaner F–μ–F powders, and the choice
  shifts the fitted :math:`r_{\mu F}` slightly. Neither the envelope nor the fit
  window is fixed by the physics.

- **One temperature, by design.** The F–μ–F coupling is nuclear and only weakly
  temperature-dependent, so a bond-length-versus-temperature trend would be
  nearly flat; the single high-statistics base-temperature fit is the robust
  deliverable. Fits at higher temperatures need warm-starting from the
  base-temperature result — from fixed guidance seeds alone, a warmer run can walk
  :math:`r_{\mu F}` into a bad local minimum at its bound. If instead the
  oscillation visibly *washes out* on warming because the muon begins to hop,
  ``DynamicFmuF`` (:ref:`fit-dynamic-fmuf`) is the model that turns that damping
  into a hop rate.

Cross-references
----------------

- :ref:`fit-nuclear-dipolar` — the full F–μ–F fit-function family: ``MuF``,
  ``FmuF_Linear``, ``FmuF_General``, ``FmuF_Triangle``, and ``DynamicFmuF``,
  with the dipolar Hamiltonian behind them.
- :doc:`/reference/grouping_calibration` — the grouping profile and α
  calibration used in Step 1.
- :doc:`/reference/fourier_analysis` and :doc:`/reference/maxent` — the FFT and MaxEnt frequency-domain views
  and the apodisation controls of Step 4.
- :doc:`/reference/composite_models` — building composite models such as
  ``FmuF_Linear * Gaussian + Constant``.
- :doc:`/reference/fit_wizard` — the Fit Wizard, which recognises muon-fluorine
  bonding and proposes an F–μ–F composite automatically.

.. rubric:: References

- J\. H. Brewer, S. R. Kreitzman, D. R. Noakes, E. J. Ansaldo, D. R. Harshman, and
  R\. Keitel, Phys. Rev. B **33**, 7813 (1986) — the discovery of the F–μ–F
  "hydrogen-bonded" centre in ionic fluorides, and the collinear three-spin
  polarisation function used here (:math:`r_{\mu F} = 1.172` Å in CaF₂).
- T\. Lancaster, F. L. Pratt, S. J. Blundell, I. McKenzie, and H. E. Assender, J.
  Phys.: Condens. Matter **21**, 346004 (2009) — muon–fluorine entanglement in
  fluoropolymers, the modern treatment of the F–μ–F state in PTFE and related
  materials.
- F\. L. Pratt, S. J. Blundell, I. M. Marshall, T. Lancaster, A. Husmann, C.
  Steer, W. Hayes, C. Fischmeister, R. E. Martin, and A. B. Holmes, Physica B
  **326**, 34 (2003) — μSR in polymers.
- K\. Nishiyama, S. W. Nishiyama, and W. Higemoto, Physica B **326**, 41 (2003) —
  the asymmetric F–μ–F interaction in polyfluorocarbons.
- S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt, *Muon Spectroscopy:
  An Introduction* (Oxford University Press, Oxford, 2022) — nuclear dipolar
  coupling and F–μ–F states.
