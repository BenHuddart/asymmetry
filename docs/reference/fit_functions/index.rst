.. _fit-functions:

Fit functions
=============

This chapter documents every fit function (component) available in the
fit-function builder. The pages mirror the submenus of the builder's
component picker exactly, so the section a function is documented under is
the submenu it lives under in the GUI:

.. toctree::
   :maxdepth: 2

   relaxation
   oscillation
   kubo_toyabe
   muonium
   nuclear_dipolar
   background
   frequency_domain

Components are *building blocks*: each evaluates its defined shape, with the
amplitude convention stated in its section, and a fittable model is assembled by
combining components with ``+``, ``-``, ``*``, ``/`` and fraction groups in
the builder (see :doc:`../composite_models`). The two canonical patterns are
an additive background,

.. code-block:: text

   StaticGKT_ZF + Constant

and a multiplicative relaxation envelope on an oscillating or entangled-state
signal,

.. code-block:: text

   FmuF_Linear * Exponential + Constant

A small number of single-channel models (with an explicit ``baseline``
parameter) are also exposed through the Python ``MODELS`` registry for
scripted fits; these are noted on the relevant component sections.

Conventions
-----------

Time is measured in μs, frequencies in MHz, fields in Gauss, distances in Å,
and relaxation rates in μs⁻¹; phases are in radians. The muon gyromagnetic
ratio is :math:`\gamma_\mu/(2\pi) \approx` |muon_gamma_over_2pi_mhz_per_t_3dp|
MHz/T. Component notation is kept
consistent with Blundell, De Renzi, Lancaster and Pratt, *Muon Spectroscopy:
An Introduction* (Oxford University Press, Oxford, 2022); each function's section
cites the literature supporting its physical assumptions. Elementary envelopes,
spectral peaks and backgrounds are mathematical definitions; their equations
and units specify the convention without assigning an original discovery paper.
An empirical fit shape does not by itself establish a physical mechanism.

Source support for a family is distinct from evidence for an implemented
variant. Width averaging, selected transition pairs, detector filtering and
powder approximations carry the limits stated on the owning page. Numerical
checks apply to their tested parameters and observable, rather than certifying
an entire physical family; see :doc:`/explanation/numerical_accuracy`.

The builder only offers components belonging to the analysis domain being
fitted: time-domain representations see the time-domain categories
(:doc:`relaxation`, :doc:`oscillation`, :doc:`kubo_toyabe`, :doc:`muonium`,
:doc:`nuclear_dipolar`, :doc:`background`), while Fourier spectra are fitted
with the :doc:`frequency_domain` components.

.. _fit-functions-convention-traps:

Literature and software convention traps
----------------------------------------

Before porting parameters between Asymmetry's interfaces, other μSR packages,
or published tables, check these seven recurring convention traps (see also
:ref:`convention-traps`):

.. list-table::
   :header-rows: 1
   :widths: 18 36 28 18

   * - Trap
     - Asymmetry convention
     - Common mismatch / factor
     - Owning warnings
   * - 1. ``%`` vs fraction
     - Time-domain datasets, ``COMPONENTS``/``MODELS``, ``fit_single_histogram``
       / ``fit_fb_alpha`` (internal ``/100``), time-domain CLI, and the entire
       GUI (including ALC) use **percent**; ``core.transform`` primitives,
       ``FieldScan`` / ``integral-scan`` CLI, and ``fit_grouped_time_domain``
       nuisance ``amplitude`` use **fraction**.
     - Silent factor of :math:`100` when mixing ``core.transform`` or
       ``FieldScan`` arrays with percent-seeded models.
     - :ref:`Asymmetry units <asymmetry-units-trap>`,
       :ref:`Count-domain units <count-domain-asymmetry-units>`
   * - 2. Gaussian :math:`\sigma` & Hayano's :math:`\sqrt{5}`
     - ``Gaussian`` is :math:`e^{-(\sigma t)^2}` (no :math:`1/2`);
       ``StaticGKT_ZF`` uses per-component :math:`\Delta = \gamma_\mu B_c`
       (:math:`1 - \Delta^2 t^2 + \dots`).
     - ``musrfit`` ``simpleGss`` / WiMDA ``Gau2`` use :math:`e^{-\sigma_2^2 t^2/2}`
       (:math:`\sigma_2 = \sqrt{2}\,\sigma`). Static nuclear dipolar ZF/TF Van
       Vleck ratio has Hayano's **"5 effect"** (non-secular :math:`5/2 \times`
       geometric :math:`2`): :math:`\Delta_{\mathrm{ZF}}/\sigma_G^{\mathrm{TF}} = \sqrt{5}`,
       :math:`\Delta_{\mathrm{ZF}}/\sigma_2^{\mathrm{TF}} = \sqrt{5/2}`
       (vs isotropic classical :math:`\sqrt{2}`).
     - :ref:`Gaussian σ <gaussian-sigma-convention-trap>`,
       :ref:`ZF/TF KT ratio <kt-van-vleck-trap>`
   * - 3. Fluctuation ``nu`` & transport ``A`` (:math:`2\pi`)
     - Time-domain ``nu`` is :math:`1/\tau_c` in **μs⁻¹**; ``Redfield``
       ``nu`` is **cyclic MHz** (:math:`1/\tau_c = 2\pi\nu`);
       ``DiffusionLF_*`` / ``BallisticLF_*`` ``A`` is **angular**
       :math:`2\pi|A_{\mathrm{hf}}|` in **μs⁻¹**.
     - Factor of :math:`2\pi` between time-domain ``nu`` and ``Redfield``
       ``nu``, and between transport ``A`` and cyclic MHz couplings
       (``Muonium*``, ``MuRepolarisation``, ``RFResonanceMuP``).
     - :ref:`KT ν <kt-nu-units-trap>`,
       :ref:`Relaxation ν <relaxation-nu-units-trap>`,
       :ref:`Redfield ν <redfield-nu-units-trap>`,
       :ref:`Transport A <transport-coupling-units-trap>`
   * - 4. Isotope-reduced :math:`A'_\mu`
     - Radical correlation, ``RFResonanceMuP``, and ALC :math:`\Delta_1`
       report the **raw** muon hyperfine coupling :math:`A_\mu` (MHz).
     - Chemistry / EPR tables often quote isotope-reduced
       :math:`A'_\mu = (\gamma_p/\gamma_\mu) A_\mu \approx`
       |proton_over_muon_gamma_4dp| :math:`A_\mu` — a factor of
       :math:`\gamma_\mu/\gamma_p \approx` |muon_over_proton_gamma_4dp|.
     - :ref:`Radical A_μ <radical-isotope-reduced-coupling>`,
       :ref:`ALC/RF A_μ <alc-isotope-reduced-coupling>`,
       :ref:`Muonium kinetics <muonium-kinetics-isotope-trap>`
   * - 5. SC kernels, Brandt low-:math:`b`, & ``Bc2`` (T)
     - ``SC_*`` uses the **clean-limit** local London BCS kernel;
       ``SC_Brandt_*`` and ``VortexLattice*`` take applied field in **G** and
       ``Bc2`` in **T**.
     - Dirty-limit s-wave BCS differs from clean-limit; Brandt Eq. (13) breaks
       down below :math:`b \approx 0.25/\kappa^{1.3}` (near :math:`B_{c1}`);
       entering ``Bc2`` in G is a :math:`10^4\times` error.
     - :ref:`Clean vs dirty BCS <sc-clean-vs-dirty-trap>`,
       :ref:`Brandt domain & units <sc-brandt-domain-units-trap>`,
       :ref:`VortexLattice units <vortex-lattice-brandt-units-trap>`
   * - 6. Uemura :math:`\sqrt{t}` & Brewer :math:`2 r_{\mu\mathrm{F}}`
     - ``DynamicLorentzianKT`` is strong-collision (saturates at
       :math:`e^{-4 a_L t/3}`, no motional narrowing); F–μ–F ``r_muF`` /
       ``r1``, ``r2`` are the **half-bond** μ–F distances.
     - Dilute spin-glass :math:`\sqrt{t}` relaxation
       (:math:`e^{-\sqrt{\lambda_d t}}`, :math:`\lambda_d = 4a_L^2/\nu`) is
       ``StretchedExponential`` (:math:`\beta = 1/2`), not ``DynamicLorentzianKT``;
       entering Brewer's F–F separation :math:`2 r_{\mu\mathrm{F}}` shifts
       :math:`\omega_d \propto r^{-3}` by a factor of :math:`8`.
     - :ref:`DynamicLorentzianKT <dlkt-uemura-trap>`,
       :ref:`StretchedExponential <stretched-exp-uemura-trap>`,
       :ref:`F–μ–F r_μF <fmuf-half-bond-warning>`
   * - 7. Phase & angle units (``rad`` / ``°`` / cycles)
     - Time-domain oscillation & muonium ``phase`` are **radians**; FFT/MaxEnt
       phases and geometric/crystal angles (``FmuF_General`` ``theta``,
       ``FmuF_Triangle`` ``phi3``, ``HelicalCrystal`` ``theta_h``/``phi_h``,
       Knight-angle models) are **degrees**; ``Fit & subtract`` ``phase`` is
       **cycles** ``[-1, 1]``.
     - ``musrfit`` and WiMDA use degrees for time-domain phases; mixing
       radians, degrees (:math:`\pi/180`), and cycles (:math:`2\pi`) misphases
       oscillations and distorts bond geometries.
     - :ref:`Oscillation phase <oscillation-phase-units-trap>`,
       :ref:`Fit & subtract <diamag-phase-cycles>`,
       :ref:`F–μ–F angles <nuclear-dipolar-angle-units>`,
       :ref:`FFT phase <fourier-phase-units>`,
       :ref:`MaxEnt phase <maxent-phase-units>`

.. _fit-function-doc-policy:

Documentation policy
--------------------

Every fit component must be documented in the page of this chapter that
corresponds to its category in the component picker, in the same pedagogical
style: the mathematical form (rendered with LaTeX), parameter table, practical
fitting guidance, physical assumptions and APS-style references where relevant.
User-defined functions remain the responsibility of their authors.

Migrating from WiMDA
--------------------

The time-domain pages define the available oscillation, relaxation, muonium
and dipolar components and their parameter conventions. See the
:doc:`scoped comparisons </explanation/comparison>` for named reference-program
methods and observations. Mathematical identities and independent Hamiltonian
checks are distinct from executing another program.

Some scaled or shared-parameter forms can be expressed using constraints rather
than separate components:

**Scaled frequency rotation** (``otScaledFRotation``) — a cosine at
``frequency × scale``. Use ``Oscillatory`` and tie the frequency with an
**affine tie** (:ref:`affine-ties`), e.g. for a component locked to 1.2× the
first component's frequency::

   from asymmetry.core.fitting import AffineTie, Parameter

   Parameter("frequency_2", value=..., tie=AffineTie(main="frequency_1", scale=1.2))

or use a link group when the ratio is exactly 1.

**Frequency-normalised stretched exponential** (``rtFstr``) — a stretched
exponential whose rate scales with the component's precession frequency
(``Lambda = 2π·c·frequency``). This couples *two* fitted parameters
multiplicatively, so it is **not** an affine tie; it needs the general
expression constraint (``Parameter.expr``), which is reserved but not yet
evaluated by the engine. Until then, fit ``Lambda`` directly, or fix
``frequency`` and use an :ref:`affine tie <affine-ties>`
``AffineTie(main="frequency", scale=2*pi*c)`` for a known ``c``.

**Gaussian variants** (``rtGau2``, ``rtSig2``) — reparameterisations of
``Gaussian`` :math:`e^{-(\sigma t)^2}`: WiMDA's ``Gau2``
:math:`e^{-(\sigma' t)^2/2}` corresponds to :math:`\sigma = \sigma'/\sqrt{2}`
(the transverse-field envelope convention :math:`e^{-\Delta^2 t^2/2}`),
and ``Sig2`` fits :math:`s_2 = \sigma^2` directly.

**RIKEN BeCu pressure cell** (``BeCu ZF``) — exactly the composite::

   StaticGKT_ZF + Exponential

with the amplitude split between the two terms. The companion empirical
``BeCu LF 110G`` calibration curve (a polynomial λ(T) for one cell at one
field) is instrument calibration data rather than a fit function and was not
ported.

.. rubric:: References

- R\. S. Hayano, Y. J. Uemura, J. Imazato, N. Nishida, T. Yamazaki, and
  R\. Kubo, Phys. Rev. B **20**, 850 (1979).
- Y\. J. Uemura, T. Yamazaki, D. R. Harshman, M. Senba, and E. J. Ansaldo,
  Phys. Rev. B **31**, 546 (1985).
- J\. H. Brewer *et al.*, Phys. Rev. B **33**, 7813 (1986).
- E\. Roduner, *The Positive Muon as a Probe in Free Radical Chemistry*,
  Lecture Notes in Chemistry Vol. 49 (Springer, Berlin, 1988).
- M\. Tinkham, *Introduction to Superconductivity*, 2nd ed. (McGraw-Hill,
  New York, 1996).
- E\. H. Brandt, Phys. Rev. B **68**, 054506 (2003).
- R\. Prozorov and R. W. Giannetta, Supercond. Sci. Technol. **19**, R41 (2006).
- S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt,
  *Muon Spectroscopy: An Introduction* (Oxford University Press, Oxford, 2022).
