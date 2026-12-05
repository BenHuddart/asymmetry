Muon-spin spectroscopy: a primer
================================

.. note::

   This is a short, self-contained introduction, not a substitute for the
   literature — see the references at the foot of the page. For how Asymmetry
   relates to the established μSR programs, see :doc:`comparison`.

Muon-spin spectroscopy (μSR) has grown from a specialist method of particle
physics into a mainstream probe of condensed matter, where it is used to study
magnetism, superconductivity, and molecular and ionic dynamics. A spin-polarised
beam of positive muons is implanted into the sample, and the subsequent evolution
of the muon spin reports on the local magnetic field where each muon comes to
rest. This page summarises how that works and what the measured signal means; it
assumes undergraduate physics but no prior knowledge of the technique.

The muon as a local probe
-------------------------

The positive muon (μ⁺) is a spin-½ particle with charge :math:`+e`, a mass about
one-ninth that of the proton, and a mean lifetime of
:math:`\tau_\mu = 2.197` μs. Energy loss after implantation is usually much
faster than the lifetime and largely preserves the spin polarisation. The
measurement uses an initially polarised beam and the anisotropic muon decay
to follow its subsequent spin evolution [primer_blundell]_.

Some initial polarisation may be lost from the measured signal. For example,
the muon can capture an electron to form **muonium**, whose rapid spin motion
may be unresolved, or local fields can rotate its spin faster than the
instrument can measure. A muon may occupy an interstitial site, bind
chemically, or move between sites; its state and perturbation of the
surroundings depend on the material.

Spin precession
---------------

A muon in a local magnetic field :math:`B` precesses about that field at the
Larmor frequency

.. math::

   \omega = \gamma_\mu B,

where :math:`\gamma_\mu / 2\pi \approx 135.5` MHz/T is the muon gyromagnetic
ratio. Because :math:`\gamma_\mu` is known precisely, a measured precession
frequency is a direct measurement of the field at the muon site: a spontaneous
frequency in zero applied field, for instance, measures the internal field of a
magnetically ordered state, and its temperature dependence follows the magnetic
order parameter.

Measuring the polarisation
--------------------------

The muon decays to a positron (and two neutrinos), and the parity-violating weak
decay emits the positron preferentially along the direction of the muon spin at
that instant. Recording positrons in detectors placed around the sample —
typically a forward and a backward group, ahead of and behind the sample
relative to the initial spin — and histogramming their arrival times recovers the
time evolution of the spin polarisation as the **asymmetry** between the groups
(:doc:`/getting_started/key_concepts`). The asymmetry is proportional to the muon
spin polarisation function :math:`P(t)`, the quantity that carries the physics.

Measurements are made at either a **pulsed** or a **continuous (CW)** muon
source, which sets the usable time window and background behaviour:

* At a **pulsed source** (such as ISIS, operating at 50 Hz with a 20 ms
  period), an intense ~70 ns muon burst arrives every 20 ms (a beam-on duty
  factor of :math:`\sim 3.5\times10^{-6}` per single pulse, setting the
  high-frequency timing response), while the 32 μs data-acquisition gate gives
  a DAE gate duty factor of :math:`1.6\times10^{-3}` that suppresses stationary
  uncorrelated room/cosmic background far below continuous-source levels.
  Prompt target-strike radiation and beam positrons between proton impact and
  muon arrival can contaminate pre-:math:`t_0` bins, but the low uncorrelated
  background allows relaxation to be followed out to 20–32 μs.
* At a **continuous source** (such as PSI or TRIUMF), muons arrive one at a
  time and are timed individually with sub-nanosecond resolution. An electronic
  **pileup-rejection gate** (typically ~8–10 μs around each arrival) discards
  overlapping muon events, limiting the usable time window to ~8–10 μs while
  often leaving a flat pre-:math:`t_0` accidental background (evidenced legacy
  LEM/ROOT layouts separate raw pileup-rejected ``NPP`` banks from
  post-pileup-corrected ``PPC`` banks; see
  :doc:`/reference/data_reduction/backgrounds`).

Static and dynamic fields
-------------------------

The shape of :math:`P(t)` reflects the distribution of local fields and how it
evolves in time. A single well-defined internal field gives a coherent
oscillation; a spread of static fields dephases the ensemble and relaxes the
polarisation; fluctuating fields relax it differently again, and the distinction
between static and dynamic models can be tested with a longitudinal-field
series. Recovery with field alone does not uniquely establish static fields. Two limiting cases recur throughout this documentation:

* In a **transverse field**, applied perpendicular to the initial spin, the muon
  precesses at the total field; the precession amplitude and its damping measure,
  for example, the field distribution of the vortex lattice in a superconductor.
* In **zero field**, a static, isotropic Gaussian local-field distribution
  produces the Gaussian Kubo–Toyabe relaxation function — the characteristic dip and recovery whose
  width measures the width of the static field distribution
  (:doc:`/reference/fit_functions/kubo_toyabe`).

Asymmetry provides polarisation functions for these and many other static and
dynamic field distributions; they are catalogued in
:doc:`/reference/fit_functions/index`.

Relation to other probes
------------------------

As a local probe of magnetism, μSR yields information similar to nuclear magnetic
resonance (NMR), electron spin resonance (ESR), or Mössbauer spectroscopy, but
with two distinctions: no resonant electromagnetic field is required, since the
precessing muon is followed directly in the time domain; and the muon is a
sensitive probe of local fields in many materials. Its usable time and field
range depend on the source pulse, detector timing, background, and sample
environment. A missing early-time signal does not by itself determine a
magnetic volume fraction.

A note of caution
-----------------

The muon's chief limitation is the mirror image of its strength: because it is an
implanted, positively charged interstitial, its stopping site is not known a
priori, and it can perturb its local environment. Quantitative interpretation
therefore often rests on a calculation of the stopping site and the distortion it
induces. This is an active area, and results should be checked against the
primary literature and, where possible, an established analysis tool
(:doc:`comparison`).

Beyond this primer, this account is deliberately confined to the time-domain
picture that underlies every μSR measurement; the specialist topics each have a
home in the reference manual — muonium and muoniated radicals in
:doc:`/reference/fit_functions/muonium`, avoided level crossings in
:doc:`/reference/alc_mode` (with the terms defined in :doc:`glossary`), the
Knight shift in transverse-field work, and the rotating-reference-frame view for
high-field precession in :doc:`/reference/rotating_frame`, while the
frequency-domain counterpart to this time-domain account is introduced in
:doc:`/reference/fourier_analysis`.

References
----------

.. [primer_blundell] S\. J. Blundell, Contemp. Phys. **40**, 175 (1999),
   `author manuscript <https://arxiv.org/abs/cond-mat/0207699>`_, sections 3–5.

- S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt,
  *Muon Spectroscopy: An Introduction* (Oxford University Press, Oxford, 2022).
- A\. Yaouanc and P. Dalmas de Réotier, *Muon Spin Rotation, Relaxation, and
  Resonance: Applications to Condensed Matter* (Oxford University Press, Oxford,
  2011).
