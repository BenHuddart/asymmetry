.. _fit-relaxation:

Relaxation
==========

Relaxation components describe the decay of the muon-spin polarisation
without coherent oscillation. They are used standalone for zero- and
longitudinal-field relaxation, and multiplicatively as damping envelopes on
oscillating components (``Oscillatory * Exponential``,
``FmuF_Linear * Exponential``, …). This page covers the simple envelopes
(``Exponential``, ``Gaussian``, ``StretchedExponential``), the
dynamic-crossover functions (``Abragam``, ``Keren``), and the
1D-transport function ``RischKehr``. Relaxation from *static field
distributions* with the characteristic :math:`1/3` tail lives under
:doc:`kubo_toyabe`.

.. _fit-exponential:

Exponential
-----------

.. math::

   A(t) = A\,e^{-\lambda t}

The workhorse depolarisation function for any system in which the muon
experiences a rapidly fluctuating local field. It is the Redfield
motional-narrowing limit of slower-relaxation forms: when the fluctuation
rate :math:`\nu` of the local field is large compared with its static second
moment :math:`\Delta`, the depolarisation collapses from a Kubo–Toyabe shape
onto a pure exponential with rate :math:`\lambda \simeq 2\Delta^2/\nu`. In
practice this covers paramagnetic spin fluctuations, electronic relaxation in
metals and semiconductors where coherent dynamics are absent, and the
high-temperature regime of essentially every diffusive system once the
correlation time has dropped below the muon precession scale. The same shape
also arises from a *static but dilute* (Lorentzian) field distribution in
transverse field.

==========  ===============  =====  ===========================================
Name        Symbol           Unit   Description
==========  ===============  =====  ===========================================
``A``       :math:`A`        %      Component asymmetry amplitude.
``Lambda``  :math:`\lambda`  μs⁻¹   Exponential relaxation rate.
==========  ===============  =====  ===========================================

Both parameters are constrained non-negative by default. For a paramagnetic
salt at room temperature :math:`\lambda \sim 0.1{-}1\;\mu s^{-1}` is typical;
above roughly :math:`\lambda \sim 10\;\mu s^{-1}` the relaxation occurs
almost entirely inside the instrumental deadtime window and ``Lambda``
becomes ill-conditioned — in that regime the signal is better described as
missing initial asymmetry than as a fast exponential. When :math:`\lambda` is
recovered alongside a slow Gaussian or Kubo–Toyabe channel, expect
correlation between the two rates; LF-decoupling data on the same sample is
usually the cleanest way to break the degeneracy.

A standalone ``ExponentialRelaxation`` model (with explicit ``baseline``) is
available in the Python ``MODELS`` registry for scripted single-channel fits.

**References**

- A\. Yaouanc and P. Dalmas de Réotier, *Muon Spin Rotation, Relaxation, and
  Resonance: Applications to Condensed Matter* (Oxford University Press,
  Oxford, 2011).

.. _fit-gaussian:

Gaussian
--------

.. math::

   A(t) = A\,e^{-(\sigma t)^2}

For static Gaussian frequency broadening of a transverse-field precession line,
the envelope is :math:`\exp(-\Delta^2t^2/2)`, so this component uses
:math:`\sigma=\Delta/\sqrt{2}`. Here :math:`\Delta=\gamma_\mu B_c`, where
:math:`B_c` is the standard deviation of the field component parallel to the
applied field and :math:`\gamma_\mu` is the angular gyromagnetic ratio. For an
isotropic field distribution this is the high-field envelope, with transverse
field components small compared with the applied field.

In **zero field**, the static Gaussian Kubo–Toyabe function
(:ref:`fit-static-gkt-zf`) instead has the short-time expansion

.. math::

   G_{\mathrm{KT}}(t)=1-\Delta^2t^2+\frac{5}{12}\Delta^4t^4+O(t^6).

Its early-time match to :math:`e^{-(\sigma t)^2}` is therefore
:math:`\sigma=\Delta`. The finite-time difference is
:math:`G_{\mathrm{KT}}(t)-e^{-\Delta^2t^2}=-\Delta^4t^4/12+O(t^6)`;
the Gaussian does not reproduce the full dip and recovery. In this isotropic
zero-field model, :math:`B_c=\Delta/\gamma_\mu` is the width of **one Cartesian
component**, and :math:`\langle|\mathbf B|^2\rangle=3B_c^2`. See
:ref:`gaussian-width-conventions` for the conventions across related models.

.. _gaussian-sigma-convention-trap:

.. warning::

   **Factor of √2 versus ``musrfit`` ``simpleGss`` and Hayano's √5 ZF/TF
   nuclear Van Vleck ratio ("5 effect").**
   Asymmetry's ``Gaussian`` omits the :math:`1/2` in the exponent
   (:math:`e^{-(\sigma t)^2}`), whereas ``musrfit`` ``simpleGss`` (and WiMDA
   ``Gau2``) use :math:`e^{-\sigma_2^2 t^2/2}`, so
   :math:`\sigma_2 = \sqrt{2}\,\sigma`. For **static nuclear dipolar** fields
   in a polycrystal, truncating the non-secular dipolar terms in high
   transverse field (a factor of :math:`5/2` per axis) together with the
   two-component versus one-component ZF/TF geometry (a factor of :math:`2`)
   gives Hayano's **"5 effect"** in the Van Vleck second-moment ratio
   :math:`M_2^{\mathrm{ZF}}/M_2^{\mathrm{TF}} = 5` (Hayano *et al.*,
   Phys. Rev. B **20**, 850 (1979)): in Asymmetry's parameters,
   :math:`\Delta_{\mathrm{ZF}}/\sigma_G^{\mathrm{TF}} = \sqrt{5} \approx 2.236`
   (:math:`\Delta_{\mathrm{ZF}}/\sigma_2^{\mathrm{TF}} = \sqrt{5/2} \approx 1.581`),
   rather than the purely geometric :math:`\sqrt{2}` of an untruncated
   isotropic classical field (see :ref:`convention-traps`).

=========  ===============  =====  ===========================================
Name       Symbol           Unit   Description
=========  ===============  =====  ===========================================
``A``      :math:`A`        %      Component asymmetry amplitude.
``sigma``  :math:`\sigma`   μs⁻¹   Gaussian relaxation rate.
=========  ===============  =====  ===========================================

For polycrystalline samples with only nuclear moments, typical values lie in
the range :math:`\sigma \sim 0.1{-}0.5\;\mu s^{-1}`, up to about
:math:`1\;\mu s^{-1}` when light, high-moment nuclei such as :sup:`1`\ H or
:sup:`19`\ F are dense at the muon site. Larger widths can reflect short muon–nucleus distances, several inequivalent
sites, or electronic moments. Resolved coupled F–μ–F oscillations call for the
dedicated components in :doc:`nuclear_dipolar`. The :math:`1/3` tail is a feature
of the full static isotropic **zero-field** response, not of a transverse-field
envelope. Use ``StaticGKT_ZF`` when the time window includes its dip and
recovery; additional relaxation channels can modify the tail.

A standalone ``GaussianRelaxation`` model is available in the ``MODELS``
registry.

**References**

- R\. S. Hayano, Y. J. Uemura, J. Imazato, N. Nishida, T. Yamazaki, and
  R\. Kubo, Phys. Rev. B **20**, 850 (1979).

.. _fit-stretched-exponential:

StretchedExponential
--------------------

.. math::

   A(t) = A\,e^{-(\lambda t)^{\beta}}

The Kohlrausch–Williams–Watts form, interpolating continuously between a
simple exponential (:math:`\beta = 1`) and a Gaussian (:math:`\beta = 2`). It
is an empirical envelope used for spin glasses, disordered magnets and other
systems with nonexponential relaxation. For :math:`0<\beta\leq1` it admits
a positive distribution of exponential decay rates. For :math:`\beta>1` it
is a compressed envelope, including the Gaussian at :math:`\beta=2`, and
does not have that positive-rate-mixture interpretation. The fitted shape
alone does not identify a microscopic mechanism.

Within the positive-rate-mixture interpretation, :math:`\beta=1` is a single
rate and :math:`\beta<1` gives a broader distribution. Connecting an exponent
to magnetic disorder or glassy dynamics requires additional physical evidence.
The Gaussian envelope at :math:`\beta=2` has no zero-field Kubo–Toyabe dip or
:math:`1/3` recovery; the transverse-field and zero-field responses remain
distinct.

.. _stretched-exp-uemura-trap:

.. note::

   **Dilute spin-glass √t relaxation (β = 1/2) versus ``DynamicLorentzianKT``.**
   In a dilute spin glass above :math:`T_g`, spatial averaging of locally
   motionally narrowed exponentials over dilute sites produces Uemura's
   root-exponential form :math:`\exp(-\sqrt{\lambda_d t})` with
   :math:`\lambda_d = 4 a_L^2 / \nu` (Uemura *et al.*, Phys. Rev. B **31**, 546
   (1985)) — ``StretchedExponential`` with :math:`\beta = 1/2`. This is
   physically distinct from the strong-collision ``DynamicLorentzianKT`` model
   (:ref:`DynamicLorentzianKT warning <dlkt-uemura-trap>`), whose
   fast-fluctuation limit saturates at the simple exponential
   :math:`\exp(-\tfrac{4}{3}a_L t)` without motional narrowing (see
   :ref:`convention-traps`).

==========  ===============  =====  ==========================================
Name        Symbol           Unit   Description
==========  ===============  =====  ==========================================
``A``       :math:`A`        %      Component asymmetry amplitude.
``Lambda``  :math:`\lambda`  μs⁻¹   Relaxation rate scale.
``beta``    :math:`\beta`    —      Stretching exponent.
==========  ===============  =====  ==========================================

Constrain :math:`\beta` away from 0 (``min=0.1`` or similar) and cap it at 2.
:math:`\lambda` and :math:`\beta` are strongly correlated: changing
:math:`\beta` rescales the effective rate, so the marginal uncertainty on
:math:`\lambda` from the Hessian usually understates the truth. Where this
matters, fix :math:`\beta` at a physically motivated value or quote the joint
covariance. A standalone ``StretchedExponential`` model is available in the
``MODELS`` registry.

**References**

- R\. E. Walstedt and L. R. Walker, Phys. Rev. B **9**, 4857 (1974).
- Y\. J. Uemura, T. Yamazaki, D. R. Harshman, M. Senba, and E. J. Ansaldo,
  Phys. Rev. B **31**, 546 (1985).
- I\. A. Campbell *et al.*, Phys. Rev. Lett. **72**, 1291 (1994).

.. _fit-abragam:

Abragam
-------

.. math::

   A(t) = A\,\exp\!\left[-\frac{\Delta^2}{\nu^2}
   \left(e^{-\nu t} - 1 + \nu t\right)\right]

The Gaussian-to-exponential crossover function: a Gaussian static width
:math:`\Delta` fluctuating at rate :math:`\nu`, with the limits
:math:`\nu \to 0:\ \exp(-\Delta^2 t^2/2)` (static transverse-field Gaussian, equal to ``Gaussian`` at
:math:`\sigma=\Delta/\sqrt{2}`) and
:math:`\nu \gg \Delta:\ \exp(-(\Delta^2/\nu)\,t)` (motionally narrowed
exponential). It is the classic model for extracting a hop or correlation
rate from a transverse-field line shape — the textbook example being the
Gaussian-to-Lorentzian change of the Cu line shape as muon diffusion sets in
on warming. Numerically, the exponent is evaluated as
:math:`\Delta^2|t|^2\varphi_2(-\nu|t|)`, where
:math:`\varphi_2(z)=(e^z-1-z)/z^2` and :math:`\varphi_2(0)=1/2`
(Hochbruck and Ostermann, 2010). A Taylor expansion around the origin avoids
cancellation without substituting a static function below an absolute rate.
The rate must be finite and non-negative; negative or non-finite values raise
``ValueError``.

=========  ===============  =====  ===========================================
Name       Symbol           Unit   Description
=========  ===============  =====  ===========================================
``A``      :math:`A`        %      Component asymmetry amplitude.
``Delta``  :math:`\Delta`   μs⁻¹   Static Gaussian field-distribution width.
``nu``     :math:`\nu`      μs⁻¹   Fluctuation (hop) rate.
=========  ===============  =====  ===========================================

.. _relaxation-nu-units-trap:

.. note::

   **Fluctuation rate ``nu`` is 1/τ_c in μs⁻¹, not cyclic MHz.**
   Both ``Abragam`` and ``Keren`` (like the dynamic Kubo–Toyabe components)
   take ``nu`` as an inverse correlation time :math:`\nu = 1/\tau_c` in μs⁻¹.
   By contrast, the parameter-trending ``Redfield`` model
   (:ref:`derived-redfield-convention`) stores a cyclic frequency scale ``nu``
   in MHz for every exponent ``m``, with the exponential-correlation relation
   :math:`1/\tau_c = 2\pi\nu` holding specifically for :math:`m = 2` (other
   ``m`` values are empirical) — a factor of :math:`2\pi` when comparing rates
   (see :ref:`convention-traps`).

**References**

- A\. Abragam, *The Principles of Nuclear Magnetism* (Clarendon Press,
  Oxford, 1961), Ch. X.
- M\. Hochbruck and A. Ostermann, Acta Numerica **19**, 209 (2010),
  https://doi.org/10.1017/S0962492910000048.

.. _fit-keren:

Keren
-----

.. math::

   A(t) = A\,e^{-\Gamma(t)},\qquad
   \Gamma(t)=\frac{2\Delta^2}{(\omega_0^2+\nu^2)^2}
   \Big[(\omega_0^2+\nu^2)\,\nu t
   +(\omega_0^2-\nu^2)(1-e^{-\nu t}\cos\omega_0 t)
   -2\nu\omega_0 e^{-\nu t}\sin\omega_0 t\Big]

with :math:`\omega_0 = \gamma_\mu B_L`. This is the exponent
:math:`\Gamma(t)t` in Keren's Eq. (4). His perturbative generalisation of the
Abragam function is an expansion in :math:`\Delta/\nu`, expected to approximate
the dynamic result when :math:`\Delta/\nu<1`, or at sufficiently early times.
It does not reproduce the static Kubo–Toyabe recovery. Prefer the full
:ref:`fit-dynamic-gaussian-kt` for slow fluctuations or a static :math:`1/3` tail.
At :math:`B_L=0`, its exponent is **twice** the transverse-field Abragam
exponent, because both transverse field components contribute in longitudinal
geometry.

The numerically equivalent expression is
:math:`\Gamma(t)=2\Delta^2|t|^2\operatorname{Re}\varphi_2[-(\nu+i\omega_0)|t|]`.
It remains continuous at zero rate and field and is even in time and field.
At :math:`\nu=B_L=0` it gives :math:`\exp(-\Delta^2t^2)`; at zero rate with
finite field it gives
:math:`\exp[-2\Delta^2(1-\cos\omega_0t)/\omega_0^2]`.
These numerical limits do not extend the perturbative model's physical validity.
Negative or non-finite rates raise ``ValueError``.

.. dropdown:: Numerical validation grid (70-digit reference checks)

   For unit amplitude, independent 70-digit exponential/trigonometric checks give
   absolute polarisation differences below :math:`10^{-14}` on a grid spanning rates from zero
   to :math:`10^4` μs⁻¹, widths 0.04–4 μs⁻¹, fields from zero to 100 G, and times
   0–8 μs, including rates immediately around :math:`10^{-9}` μs⁻¹. These are
   analytic checks, rather than measured agreement with another program.

=========  ===============  =====  ===========================================
Name       Symbol           Unit   Description
=========  ===============  =====  ===========================================
``A``      :math:`A`        %      Component asymmetry amplitude.
``Delta``  :math:`\Delta`   μs⁻¹   Static Gaussian field-distribution width.
``nu``     :math:`\nu`      μs⁻¹   Fluctuation (hop) rate.
``B_L``    :math:`B_L`      G      Applied longitudinal field.
=========  ===============  =====  ===========================================

**References**

- A\. Keren, Phys. Rev. B **50**, 10039 (1994), Eq. (4),
  https://doi.org/10.1103/PhysRevB.50.10039.
- M\. Hochbruck and A. Ostermann, Acta Numerica **19**, 209 (2010),
  https://doi.org/10.1017/S0962492910000048.

.. _fit-risch-kehr:

RischKehr
---------

.. math::

   A(t) = A\, e^{\Gamma t}\,\mathrm{erfc}\!\left(\sqrt{\Gamma t}\right)

Relaxation of the muon (or muonium) polarisation by a spin carrier diffusing
in **one dimension** — a polaron moving along a conducting-polymer chain, or
an excitation confined to a structural channel. The 1D random walk keeps
returning the carrier to the muon, so instead of an exponential the
polarisation acquires a :math:`(\pi\Gamma t)^{-1/2}` long-time tail.
The equation defines a reduced relaxation form. Relating :math:`\Gamma`
to an intrachain diffusion rate also requires assumptions about hyperfine
coupling, electron spin flips and the applied field; the curve alone does
not establish one-dimensional transport. Telling and Kilcoyne give this
form explicitly for finite-field fits in Eq. (2), with a spin-flip timescale
short compared with the measurement window.

=========  ===============  =====  ===========================================
Name       Symbol           Unit   Description
=========  ===============  =====  ===========================================
``A``      :math:`A`        %      Component asymmetry amplitude.
``Gamma``  :math:`\Gamma`   μs⁻¹   Risch–Kehr relaxation rate.
=========  ===============  =====  ===========================================

:math:`\Gamma` is constrained non-negative. The implementation evaluates the
scaled complementary error function (``erfcx``), which is numerically stable
for all :math:`\Gamma t` — there is no asymptotic-branch switch (WiMDA
changes form at :math:`\Gamma t = 20`), and WiMDA's mirrored branch for
negative rates is intentionally not reproduced.

**References**

- R\. Risch and K. W. Kehr, Phys. Rev. B **46**, 5246 (1992).
- M\. T. F. Telling and S. H. Kilcoyne, J. Phys.: Condens. Matter **19**,
  026221 (2007), Eq. (2), https://doi.org/10.1088/0953-8984/19/2/026221.
