Conventions and implementation notes
====================================

This page records the conventions Asymmetry follows, so that a number read off
a fit, a plot, or an exported file can be interpreted unambiguously.

Units
-----

Unless a page states otherwise, Asymmetry uses these units throughout the
interface, the fitted parameters, and the exported data:

.. list-table::
   :header-rows: 1
   :widths: 28 22 50

   * - Quantity
     - Unit
     - Used for
   * - Time
     - μs
     - histogram bins, fit ranges, lifetimes
   * - Frequency
     - MHz
     - precession and oscillation frequencies
   * - Magnetic field
     - Gauss (G)
     - applied and internal fields
   * - Distance
     - Å
     - muon–nucleus distances in dipolar models
   * - Relaxation rate
     - µs⁻¹
     - relaxation rates, angular field-distribution widths, and angular coupling rates (radians omitted)
   * - Phase
     - radians
     - oscillation phases

The muon gyromagnetic ratio is taken as
:math:`\gamma_\mu / (2\pi) =` |muon_gamma_over_2pi_mhz_per_t| MHz/T
(CODATA 2018) and the muon lifetime as
:math:`\tau_\mu =` |muon_lifetime_us| μs (PDG 2024), both defined in
:mod:`asymmetry.core.utils.constants`.

.. _bin-number-conventions:

Bin numbers
-----------

The **Grouping** window uses the file's bin numbering in its controls,
counts preview and time-zero diagnostics. The first acquisition bin is 1
for ISIS NeXus files and 0 for PSI and ROOT files. A bin offset, such as
**t_good Offset**, counts the distance between bins.

The Python API and saved projects use zero-based bin indices. Both ends of a
good-data bin window are inclusive.

Physical constants
------------------

The :ref:`physical constants API <physical-constants-api>` gives
values, units, uncertainties, and sources. Exact defining values follow the
2019 SI; magnetic constants follow CODATA 2018, lifetimes follow PDG 2024,
the fluorine-19 ratio follows Stone’s recommended 2019 nuclear moment,
and the vacuum muonium hyperfine starting value follows Liu et al. (1999).
Derived SI constants use the defining values directly. This fixed reference set
keeps calculations independent of the SciPy version installed.

The fluorine ratio is calculated from the recommended nuclear moment and
CODATA 2018 nuclear magneton using :math:`\gamma_F/(2\pi)=2\mu_F/h` for spin
:math:`I=1/2`. Its standard uncertainty is given in the API alongside the other
measured constants. The pion lifetime is rounded to three decimal places in μs,
and the proton gyromagnetic ratio is truncated to the stated precision.

.. _gaussian-width-conventions:

Gaussian widths
---------------

The width :math:`\Delta=\gamma_\mu B_c` is an angular-frequency width (μs⁻¹),
where :math:`B_c` is the standard deviation of one Cartesian component of an
isotropic, zero-mean Gaussian field. Its total vector second moment is
:math:`\langle|\mathbf B|^2\rangle=3B_c^2`. A transverse-field Gaussian
frequency distribution and the early-time zero-field polarisation use different
mappings to the ``Gaussian`` component:

.. list-table::
   :header-rows: 1
   :widths: 27 73

   * - Model
     - Width convention and relevant limit
   * - ``Gaussian``
     - :math:`e^{-\sigma^2t^2}`. Transverse-field envelope:
       :math:`\sigma=\gamma_\mu B_c/\sqrt{2}`; zero-field early-time match:
       :math:`\sigma=\gamma_\mu B_c`.
   * - ``StaticGKT_ZF``
     - :math:`\Delta=\gamma_\mu B_c`; starts as :math:`1-\Delta^2t^2`
       and includes the static dip and :math:`1/3` tail.
   * - ``LongitudinalFieldKT``
     - The same per-component :math:`\Delta`; its zero-field limit is
       ``StaticGKT_ZF``.
   * - ``DynamicGaussianKT``
     - The same per-component :math:`\Delta`; vanishing fluctuation rate
       recovers the static KT response.
   * - ``Abragam``
     - Static transverse-field limit :math:`e^{-\Delta^2t^2/2}`;
       ``Gaussian`` at :math:`\sigma=\Delta/\sqrt{2}`.
   * - ``Keren``
     - At zero applied field and vanishing fluctuation rate,
       :math:`e^{-\Delta^2t^2}`; ``Gaussian`` at :math:`\sigma=\Delta`.
       This limit matches the early-time KT curvature, not its full static tail.

   * - Temperature-dependent ``SC_*``
     - Width parameters inherit the convention of the input trend;
       normalised :math:`\rho_s(T)` is unchanged by constant width rescaling.
   * - ``SC_Brandt_*`` and σ ↔ λ helpers
     - Second-moment width :math:`\sigma_2=\gamma_\mu B_\mathrm{rms}` for
       :math:`e^{-\sigma_2^2t^2/2}`. Helpers require ``width=`` to select
       :math:`\sigma_2` or :math:`\sigma_G=\sigma_2/\sqrt{2}`.
   * - ``VortexLattice`` and ``VortexLatticePowder``
     - The field distribution is calibrated to the Brandt second moment;
       the time signal is its characteristic function, without a Gaussian-width
       substitution. See :ref:`sc-width-convention`.

Known Gaussian-component trend sources require an explicit ``sqrt(2)*x``
conversion before a Brandt field fit; ordinary temperature laws inherit the
input convention. Source-unknown tables remain unknown and usable. See
:ref:`trend-width-inputs` for the request check and historical-data behaviour.

The Gaussian and zero-field KT functions first differ at fourth order:
:math:`G_{\mathrm{KT}}(t)-e^{-\Delta^2t^2}=-\Delta^4t^4/12+O(t^6)`.
See :ref:`fit-gaussian` and :ref:`fit-static-gkt-zf` for applicability.

The asymmetry convention
------------------------

The asymmetry of a forward group :math:`F(t)` and a backward group :math:`B(t)`
is

.. math::

   A(t) = \frac{F(t) - \alpha B(t)}{\beta F(t) + \alpha B(t)},

with the calibration constant :math:`\alpha` applied to the **backward** group
and the optional intrinsic-asymmetry balance
:math:`\beta = A_{0,b}/A_{0,f}` (default 1, giving the familiar
:math:`(F - \alpha B)/(F + \alpha B)`) applied to the forward group in the
denominator — the musrfit asymmetry-fit (fit type 2) correction pair, set in
the Grouping window's Corrections column. :math:`\beta` is entered as a
fixed scalar or measured from a weak-TF calibration run's precession fit;
see :doc:`/reference/data_reduction/beta_calibration`.
This convention is used consistently across the interface, the loaders, the
grouping tools, and the fitting inputs. Some other programs place :math:`\alpha`
on the forward group instead. In musrfit type 2,
:math:`\alpha_{\mathrm{musrfit}}=1/\alpha`; :math:`\beta` is numerically
identical after this conversion. See :ref:`comparison-asymmetry-errors` for
the distinction between corrected curves and raw fitting coordinates.
Count-to-ratio primitives return fractions; datasets and time-domain models use
percent. Convert errors by the same factor; see :doc:`/reference/asymmetry_units`.
Signed corrected counts or general :math:`\beta` can give estimates outside
:math:`[-1,1]`; that range is not a universal validity condition.
The standard count-based F/B path applies enabled detector deadtime correction
before alignment and grouping, then enabled group background subtraction.
Counts are binned before asymmetry is formed. The operation order and
calibration dependencies are described in :doc:`reduction_pipeline`.

.. _asymmetry-counting-errors:

Errors
------

For fixed :math:`\alpha,\beta`, Asymmetry uses first-order propagation through
:math:`A=(F-\alpha B)/D`, where :math:`D=\beta F+\alpha B`. For independent
forward/backward groups with retained count variances :math:`V_F,V_B`,

.. math::

   \frac{\partial A}{\partial F}=\frac{\alpha(1+\beta)B}{D^2},\qquad
   \frac{\partial A}{\partial B}=-\frac{\alpha(1+\beta)F}{D^2},

   \operatorname{var}(A)\simeq
   \frac{\alpha^2(1+\beta)^2(B^2V_F+F^2V_B)}{D^4}.

This retains the covariance between numerator and denominator. For raw Poisson
counts, :math:`V_F=F,V_B=B`; at unity balances it reduces to
:math:`\operatorname{var}(A)\simeq(1-A^2)/(F+B)`. For example, 6000 forward
and 4000 backward counts give 20 % asymmetry with a standard error of
0.979795897 percentage points. This is a local approximation, not an exact
finite-count variance or confidence interval; sparse counts and cancellation
can make the Gaussian approximation poor. The uncertainty framework is the
first-order law in `JCGM 100:2008, sections 5.1–5.2
<https://doi.org/10.59161/JCGM100-2008E>`_.

Corrected count means are not new Poisson observations. Corrections retain
measured or supplied variances; count merging includes shared-background and
estimation-window overlap terms as described in
:ref:`background-count-uncertainty`. Ordinary Gaussian fits use marginal point
errors, not the full between-bin covariance of those corrections.

.. _conditional-calibration-errors:

Calibration conditioning
~~~~~~~~~~~~~~~~~~~~~~~~

Ordinary reduced errors condition on the chosen :math:`\alpha,\beta`.
Available calibration errors and covariance remain in the calibration record;
they are not added independently to each reduced point or propagated as a full
reduced-bin/run covariance into the ordinary fit. A common calibration shifts
many observations together. Reusing the same counts for calibration also
introduces count–calibration covariance. Fitting calibration coefficients within
a count model is a separate treatment; see
:doc:`/reference/data_reduction/alpha_calibration` and
:doc:`/reference/data_reduction/beta_calibration`.

.. _asymmetry-error-fallback:

Undefined and degenerate bins
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a zero denominator the count-to-ratio display returns a fallback value of
zero and error of one fraction (100 percentage points). A defined ratio with
zero first-order variance also receives that display error; raw one-sided
Poisson counts are an example. These software values are not measured zero
asymmetries or calibrated uncertainties.

Asymmetry also checks the mathematical usability of known histogram reductions
before assigning display fallbacks. Gaussian fits omit undefined ratios and
exactly zero propagated-variance observations, reporting used and omitted counts
with the reasons ``undefined ratio`` and ``zero variance``. The objective,
degrees of freedom, information criteria, and residuals use the same selected
observations within the requested fit window. Empty or insufficient usable
support produces an explicit fit failure, without rejecting the file. Empty
support raises ``FitInputError``; insufficient support returns an unsuccessful
fit result so a wizard can still assess simpler candidates.

Full grids and contributing counts remain available for counts-first merging
and spectral operations. G+R usability is classified after count pooling, so
an individually undefined ratio can contribute to a usable pooled result.
G−R requires defined constituent ratios; a defined zero-variance term may
contribute to a final difference with positive variance. No new cutoff, error floor, positivity gate,
automatic packing, or likelihood switch is applied. Custom, rotated, and legacy
curves without verified histogram classification keep strict Gaussian input
validation; bare arrays do not acquire classification from sentinel values.

.. note::

   **Direct** ``FitEngine.fit_arrays`` **callers:** the low-level primitives
   :func:`~asymmetry.core.transform.asymmetry.compute_asymmetry` and
   :func:`~asymmetry.core.transform.asymmetry.compute_asymmetry_with_count_errors`
   return bare NumPy arrays without ``RatioValidity`` metadata, assigning the
   placeholder error of ``1.0`` fraction (``100`` percentage points after
   scaling to percent) to zero-denominator and zero-first-order-variance bins.
   Passed directly to :meth:`~asymmetry.core.fitting.engine.FitEngine.fit_arrays`,
   those placeholder points still carry finite Gaussian weight
   (:math:`1/100^2` in percent units).
   :func:`~asymmetry.core.transform.asymmetry.ratio_with_count_errors` returns
   full-length arrays alongside a ``RatioValidity`` object without dropping
   invalid bins, and ``FitEngine.fit_arrays`` accepts no validity argument.
   Direct ``fit_arrays`` callers must therefore mask ``time``, ``asymmetry``,
   and ``error`` explicitly with ``validity.reasons == RatioReason.USABLE``
   before fitting. Wrapping bare arrays in a
   :class:`~asymmetry.core.data.dataset.MuonDataset` leaves
   ``ratio_validity=None``, so placeholders would still enter Gaussian fits;
   automatic omission requires either using a histogram-reduction path that
   populates ``ratio_validity`` or attaching the returned ``RatioValidity``
   explicitly to the ``MuonDataset``.

A corrected zero group count can retain positive variance and a usable error.
For raw :math:`F=5,B=10` with a fixed forward background of 10, the corrected
counts are :math:`-5,10` with variances :math:`5,10`, giving :math:`A=-3` and
:math:`\sigma_A=\sqrt{4.8}` in fractions. Finite small denominators are retained,
and values are not clipped to :math:`[-1,1]`. Neither :math:`A=0` nor an error
of 100 percentage points alone diagnoses an unusable observation. See
:doc:`/reference/count_domain_fitting` for supported count-fitting alternatives.

Fit functions
-------------

A fit component evaluates a normalised polarisation or relaxation shape scaled by
an amplitude, and a fittable model is assembled by combining components with
arithmetic and fraction groups. Component notation follows Blundell *et al.*
(2022), and each function cites the original literature for its form. The full
catalogue, with the naming and parameter conventions, is
:doc:`/reference/fit_functions/index`.

.. _convention-traps:

Literature and software convention traps
----------------------------------------

Seven recurring convention differences separate Asymmetry's interfaces from one
another or from other μSR programs and primary papers. Each row summarises
Asymmetry's rule and links to the owning warnings:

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

Where the behaviour lives
-------------------------

The analysis engine is pure Python and free of any interface code, so every
convention above is exercised identically from the GUI and from a script. The
relevant packages are :mod:`asymmetry.core.transform` (grouping, asymmetry,
deadtime, background), :mod:`asymmetry.core.fitting` (models and engines),
:mod:`asymmetry.core.fourier` (frequency-domain tools), and
:mod:`asymmetry.core.io` (loaders). The API reference is :doc:`/api/index`.


.. rubric:: References

- R\. S. Hayano, Y. J. Uemura, J. Imazato, N. Nishida, T. Yamazaki, and
  R\. Kubo, Phys. Rev. B **20**, 850 (1979).
- Y\. J. Uemura, T. Yamazaki, D. R. Harshman, M. Senba, and E. J. Ansaldo,
  Phys. Rev. B **31**, 546 (1985).
- J\. H. Brewer *et al.*, Phys. Rev. B **33**, 7813 (1986).
- E\. Roduner, *The Positive Muon as a Probe in Free Radical Chemistry*,
  Lecture Notes in Chemistry Vol. 49 (Springer, Berlin, 1988).
- A\. Abragam, *The Principles of Nuclear Magnetism* (Clarendon Press,
  Oxford, 1961).
- A\. Keren, Phys. Rev. B **50**, 10039 (1994).
- M\. Tinkham, *Introduction to Superconductivity*, 2nd ed. (McGraw-Hill,
  New York, 1996).
- E\. H. Brandt, Phys. Rev. B **68**, 054506 (2003).
- R\. Prozorov and R. W. Giannetta, Supercond. Sci. Technol. **19**, R41 (2006).
- S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt,
  *Muon Spectroscopy: An Introduction* (Oxford University Press, Oxford, 2022).
