.. list-table::
   :header-rows: 1
   :widths: 18 36 28 18

   * - Trap
     - Asymmetry convention
     - Common mismatch / factor
     - Owning warnings
   * - 1. ``%`` vs fraction
     - Time-domain datasets, ``reduce_grouped_asymmetry``,
       ``COMPONENTS``/``MODELS``, ``fit_single_histogram`` / ``fit_fb_alpha``
       (internal ``/100``), time-domain CLI, and GUI asymmetry curves,
       single/global time-domain fits, and **Integral scan (ALC)** use
       **percent**; count-to-fraction primitives (``compute_asymmetry``,
       ``binned_fb_asymmetry``, ``integrate_asymmetry``), ``FieldScan`` /
       ``integral-scan`` CLI, and per-group nuisance ``amplitude`` in
       ``fit_grouped_time_domain``, **Multi-Group Fit** (*All groups*), and
       **Generate Multi-Group Run** use **fraction** (``integrate_curve``
       preserves input scale).
     - Silent factor of :math:`100` when mixing those fraction-returning
       primitives or ``FieldScan`` arrays with percent-seeded models.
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
       (vs untruncated isotropic classical
       :math:`\Delta_{\mathrm{ZF}}/\sigma_G^{\mathrm{TF}} = \sqrt{2}` and
       :math:`\Delta_{\mathrm{ZF}}/\sigma_2^{\mathrm{TF}} = 1`).
     - :ref:`Gaussian σ <gaussian-sigma-convention-trap>`,
       :ref:`ZF/TF KT ratio <kt-van-vleck-trap>`
   * - 3. Fluctuation ``nu`` & transport ``A`` (:math:`2\pi`)
     - Time-domain ``nu`` is :math:`1/\tau_c` in **μs⁻¹**; ``Redfield``
       ``nu`` is a **cyclic MHz** frequency scale (for :math:`m = 2`,
       :math:`1/\tau_c = 2\pi\nu`; other :math:`m` values are empirical);
       ``DiffusionLF_*`` / ``BallisticLF_*`` ``A`` is **angular**
       :math:`2\pi|A_{\mathrm{hf}}|` in **μs⁻¹**.
     - Factor of :math:`2\pi` between time-domain ``nu`` and ``Redfield``
       ``nu`` (for :math:`m = 2`, where :math:`1/\tau_c = 2\pi\nu`), and
       between transport ``A`` and cyclic MHz couplings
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
       ``SC_Brandt_*`` and ``VortexLattice*`` take applied field in **G**
       (used as a proxy for Brandt's mean induction :math:`\langle B \rangle`)
       and ``Bc2`` in **T**.
     - Dirty-limit s-wave BCS biases clean-limit ``gap_ratio`` upward; Brandt
       Eq. (13) breaks down below
       :math:`b = \langle B \rangle / B_{c2} \approx 0.25/\kappa^{1.3}` (near
       :math:`B_{c1}`, where :math:`\langle B \rangle < B` so the applied
       field overestimates :math:`b`); entering ``Bc2`` in G is a
       :math:`10^4\times` error.
     - :ref:`Clean vs dirty BCS <sc-clean-vs-dirty-trap>`,
       :ref:`Brandt domain & units <sc-brandt-domain-units-trap>`,
       :ref:`VortexLattice units <vortex-lattice-brandt-units-trap>`
   * - 6. Uemura :math:`\sqrt{t}` & Brewer :math:`2 r_{\mu\mathrm{F}}`
     - ``DynamicLorentzianKT`` is strong-collision (saturates at
       :math:`e^{-4 a_L t/3}`, no motional narrowing); all muon–fluorine models
       take **muon–fluorine** distances (``r_muF``; ``r1``, ``r2`` in
       ``FmuF_General``; ``r3`` in ``FmuF_Triangle``).
     - Dilute spin-glass :math:`\sqrt{t}` relaxation
       (:math:`e^{-\sqrt{\lambda_d t}}`, :math:`\lambda_d = 4a_L^2/\nu`) is
       ``StretchedExponential`` (:math:`\beta = 1/2`), not ``DynamicLorentzianKT``;
       for a symmetric collinear F–μ–F pair (``FmuF_Linear``, ``DynamicFmuF``,
       ``FmuF_Triangle`` pair, or equal-distance collinear ``FmuF_General``),
       entering Brewer's F–F separation :math:`2 r_{\mu\mathrm{F}}` instead of
       the half-bond :math:`r_{\mu\mathrm{F}}` shifts
       :math:`\omega_d \propto r^{-3}` by a factor of :math:`8`.
     - :ref:`DynamicLorentzianKT <dlkt-uemura-trap>`,
       :ref:`StretchedExponential <stretched-exp-uemura-trap>`,
       :ref:`F–μ–F r_μF <fmuf-half-bond-warning>`
   * - 7. Phase & angle units (``rad`` / ``°`` / cycles)
     - Time-domain oscillation & muonium ``phase`` and grouped
       ``relative_phase`` are **radians**; FFT/MaxEnt phases and
       geometric/crystal angles (``FmuF_General`` ``theta``,
       ``FmuF_Triangle`` ``phi3``, ``HelicalCrystal`` ``theta_h``/``phi_h``,
       Knight-angle models) are **degrees**; ``Fit & subtract`` ``phase`` is
       **cycles** ``[-1, 1]``.
     - ``musrfit`` and WiMDA use degrees for time-domain phases; mixing
       radians, degrees (:math:`\pi/180`), and cycles (:math:`2\pi`) misphases
       oscillations and distorts bond geometries.
     - :ref:`Oscillation phase <oscillation-phase-units-trap>`,
       :ref:`Muonium phase <muonium-phase-units-trap>`,
       :ref:`Fit & subtract <diamag-phase-cycles>`,
       :ref:`F–μ–F angles <nuclear-dipolar-angle-units>`,
       :ref:`FFT phase <fourier-phase-units>`,
       :ref:`MaxEnt phase <maxent-phase-units>`
