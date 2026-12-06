Superconducting penetration depth models
========================================

.. image:: /_generated/screenshots/parameter_trending_mgb2.png
   :alt: Fit Parameters trending panel with the two-gap SC_TwoGap_SS fit on MgB₂ σ(T)
   :width: 100%

*The Fit Parameters trending panel showing synthetic MgB₂ σ(T) data*
*(Tc = 36 K) fitted with the two-gap ``SC_TwoGap_SS`` superconductor model*
*(the smooth trend curve). The σ(T) curve maps onto the London penetration*
*depth via ρ_s(T) ∝ 1/λ²(T) and the relation σ ∝ 1/λ², making μSR one of*
*the few bulk probes of the superfluid density in unconventional*
*superconductors (Sonier et al., Rev. Mod. Phys. 72, 769 (2000)).*

For an end-to-end walk-through that exercises every model on this
page, see :doc:`/workflows/superconductor_penetration_depth`.

This page documents the superconducting sigma(T) models used for
transverse-field (TF) μSR vortex-state analysis and interleaves the core theory with the API for each
model family.

Scope and terminology
---------------------

In this context, ``lambda`` denotes the London penetration depth
:math:`\lambda_L(T)`, not the time-domain relaxation-rate symbol ``Lambda``
used in asymmetry models for :math:`A(t)`.

The superconducting workflow is:

1. Fit each TF-μSR run in the time domain to extract the ``Gaussian`` width
   :math:`\sigma_G(T_i)` in :math:`\exp(-\sigma_G^2t^2)`.
2. Fit the resulting :math:`\sigma(T)` trend with superconducting gap models.
3. Interpret the fitted model in terms of :math:`\rho_s(T)` and optionally
   convert to :math:`\lambda_L(T)`.

.. _sc-width-convention:

Gaussian width convention
-------------------------

The field-distribution second-moment width is
:math:`\sigma_2=\gamma_\mu\langle\Delta B^2\rangle^{1/2}`. Its Gaussian
transverse-field envelope is :math:`\exp(-\sigma_2^2t^2/2)`, whereas the
``Gaussian`` component uses :math:`\exp(-\sigma_G^2t^2)`. Therefore
:math:`\sigma_2=\sqrt{2}\sigma_G`.

The temperature-dependent ``SC_*`` laws inherit the convention of the trended
width: their fitted ``sigma_0``, ``sigma_bg``, ``sigma_sc``, and ``sigma_nm``
use that same convention. The normalised density :math:`\rho_s(T)` is unchanged
by a constant rescaling of every width and its uncertainty.

The ``SC_Brandt_*`` field models and the penetration-depth conversion scale use
:math:`\sigma_2`. A ``Gaussian`` width must be converted before fitting these
field models. In the **Fit Parameters** card, click **ƒ** → **Custom…**; in
**Custom Y transform**, enter ``sqrt(2)*x`` beside **Expression in x:**.
This transforms the values and their errors. The expression variable remains
``x`` for a Y transform.

Known Gaussian-component inputs are refused at Brandt trend fits until the
explicit conversion is supplied; see :ref:`trend-width-inputs`. This applies
only to declared second-moment consumers on additive, subtractive, or quadrature
branches. An arbitrary product/ratio branch is not assigned an absolute width
convention. Temperature laws continue inheriting their
input convention, and source-unknown tables remain the analyst's responsibility.

The conversion helpers require a :class:`~asymmetry.core.fitting.sc.GaussianWidth`
argument; select the convention of the supplied or requested width explicitly:

.. code-block:: python

   from asymmetry.core.fitting.sc import GaussianWidth, sigma_to_lambda_nm

   lambda_nm = sigma_to_lambda_nm(
       sigma_gaussian, width=GaussianWidth.GAUSSIAN_COMPONENT
   )

Use ``GaussianWidth.SECOND_MOMENT`` for :math:`\sigma_2`. The reverse helper
``lambda_nm_to_sigma_us`` requires the same ``width=`` choice for its output.
Subtract the non-superconducting contribution before converting to penetration
depth. A width-convention conversion does not account for vortex-lattice
asymmetry, disorder, or anisotropic powder geometry.

Both helpers operate elementwise on scalar and array inputs. For positive
finite inputs, the London relation gives :math:`\sigma\propto\lambda^{-2}`
([5]_, Eq. (11)). Zero width maps to :math:`\lambda=+\infty`, and that depth
maps back to zero width. NaN inputs remain NaN. Negative or infinite widths
and zero or negative depths, including :math:`-\infty`, are outside the
conversion domain and give NaN at the corresponding positions. Extremely
small positive depths can give widths larger than floating point can represent,
which return :math:`+\infty`.

.. _derived-sc-field-width:

Field-width domain
------------------

The Brandt field-width models use the triangular-lattice second moment and
its reduced-field correction; their independent limits and width-conversion
checks concern :math:`\sigma_2`, not an entire time-domain field distribution.
The powder conversion :math:`\lambda_\mathrm{eff}=3^{1/4}\lambda_{ab}`
therefore reduces the width by :math:`\sqrt3` in its high-anisotropy London
approximation. It does not integrate arbitrary crystallite orientations or
vortex disorder. The full time-envelope models have separate accuracy and
shape assumptions in :doc:`fit_functions/oscillation`.

Core equations
--------------

In the London limit for a triangular vortex lattice,

.. math::

   \sigma_{sc}(T) \propto \lambda_L^{-2}(T) \propto \rho_s(T),

with normalised superfluid density

.. math::

   \rho_s(T) = \left[\frac{\lambda(0)}{\lambda(T)}\right]^2.

The code returns ``sigma(T)`` through either

.. math::

   \sigma(T) = \sigma_0\,\rho_s(T) + \sigma_{bg}

or the quadrature convention

.. math::

   \sigma^2(T) = \sigma_{sc}^2\,\rho_s^2(T) + \sigma_{nm}^2.

The quadrature form is motivated when superconducting and non-superconducting
linewidth channels are treated as statistically independent Gaussian
contributions to the field-distribution second moment [3]_.

The gap is factorised as

.. math::

   \Delta(T,\mathbf{k}) = \Delta_0\,\delta(T/T_c)\,g(\mathbf{k}),

with the normalised superfluid density :math:`\rho_s(T)` obtained from the
semiclassical response integral and the reduced-gap temperature law
:math:`\delta(T/T_c)`. The derivation-level detail of both — the response
tensor and the per-symmetry gap-amplitude constants used by each model — is
collapsed below; the practical starting point for most users is the
model-selection table that follows.

.. image:: /_generated/screenshots/sc_gap_component_info.png
   :alt: Component Info for SC_NonmonotonicD, showing Model Expression and Parameters
   :width: 100%

.. _derived-sc-definitions:

Gap-basis and interpretation limits
-----------------------------------

The gap coefficient :math:`\Delta_0` multiplies the declared basis
:math:`g(\mathbf{k})`; it is a maximum gap only when
:math:`\max|g|=1`. A change of basis normalisation requires a corresponding
change of gap coefficient and, for the generalised interpolation, its shape
factor. The angular thermal kernel tests numerical integration of the declared
basis; they do not establish a pairing symmetry from a fit alone.

``SC_NonmonotonicD`` defines
:math:`g_\beta=\beta\cos2\phi+(1-\beta)\cos6\phi`, with the declared
:math:`a=4/3` temperature interpolation. The example on p. 5 of Prozorov and
Giannetta [1]_ prints :math:`1.43\cos2\phi+0.43\cos6\phi`, gap ratio 1.19
and :math:`a=0.38`. The literal printed angular expression equals :math:`1.86g_\beta` at
:math:`\beta=1.43/1.86`. Matching that complete example would require a gap
coefficient scaled by 1.86 and :math:`a=1.86^2\times0.38=1.314648`;
the component's fixed :math:`4/3` is a fitting convention, not that exact example.
The review also describes a unit-maximum basis, whereas its printed plus-form
has value 1.86 at zero angle. This comparison follows the literal expression;
it does not resolve that source-normalisation discrepancy or infer a sign change.

``SC_PWaveAxial`` uses a two-dimensional :math:`\cos\phi` magnitude example,
not a full three-dimensional axial response tensor. ``SC_ExtendedS`` and
``SC_DWave`` can have identical thermal responses where their gap magnitudes
coincide: this kernel does not measure the sign of the order parameter.
Two-gap weights define a linear mixture of the component densities; an inferred
band assignment needs independent evidence.

Model selection at a glance
---------------------------

.. list-table:: Physical Appropriateness Guide
   :header-rows: 1

   * - Model
     - Node Structure
     - Typical Low-T Trend
     - Use When
   * - ``SC_SWave``
     - Fully gapped
     - Activated/exponential
     - Baseline nodeless BCS scenario
   * - ``SC_DWave``
     - Line nodes
     - Approximately linear (clean)
     - Cuprate-like nodal behaviour is expected
   * - ``SC_AnisotropicS_Cos4``
     - Nodeless for :math:`|a|<1`
     - Weaker than nodal d-wave
     - Fourfold anisotropy without committed nodal symmetry
   * - ``SC_SPlusG``
     - Strong anisotropy, can be near-nodal
     - Intermediate between simple s and d
     - Anisotropic singlet systems not captured by pure d-wave
   * - ``SC_NonmonotonicD``
     - Mixed cos2φ/cos6φ; nodes and maxima depend on β
     - Depends on the chosen basis and interpolation
     - Defined harmonic-mixture comparison; not the source's full material example
   * - ``SC_TwoGap_SS``
     - Two nodeless gaps
     - Curvature from two energy scales
     - MgB2-style multiband superconductivity [2]_
   * - ``SC_TwoGap_SD``
     - Mixed nodal and nodeless
     - Interpolates between s and d signatures
     - One band appears nodal and another appears nodeless

.. dropdown:: Mathematical detail: the normalised superfluid-density integral

   The semiclassical response tensor form used in the literature is [1]_

   .. math::

      R_{ij}(T) = \frac{e^2}{4\pi^3\hbar c}
      \int_{FS} dS_k\,\frac{v_{Fi}v_{Fj}}{|v_F|}
      \left[
      1 + 2\int_{\Delta(\mathbf{k},T)}^{\infty}
      \frac{\partial f}{\partial E}
      \frac{E\,dE}{\sqrt{E^2-\Delta^2(\mathbf{k},T)}}
      \right].

   With :math:`\rho_{ii}(T)=R_{ii}(T)/R_{ii}(0)`, the practical fitting form is

   .. math::

      \rho_s(T)=1+2\left\langle
      \int_{\Delta(T,\mathbf{k})}^{\infty}
      \frac{\partial f}{\partial E}
      \frac{E\,dE}{\sqrt{E^2-\Delta^2(T,\mathbf{k})}}
      \right\rangle_{FS}.

   The :ref:`thermal kernel <sc-kernel-accuracy>` uses a nonsingular
   dimensionless integration variable. The limits are :math:`\rho_s(0)=1`
   and :math:`\rho_s(T\ge T_c)=0`.

.. dropdown:: Mathematical detail: gap-amplitude approximations per symmetry

   The implementation does not apply one temperature-amplitude law to every
   symmetry.

   For isotropic s-wave-derived channels, the reduced gap uses the
   Carrington-Manzano interpolation [2]_

   .. math::

       \delta_{CM}(t)=\tanh\left(1.82[1.018(1/t-1)]^{0.51}\right),\quad t=T/T_c,

   while models with tabulated symmetry-dependent weak-coupling shape factors
   use the generalised Gross-style form discussed in the review literature [1]_

   .. math::

       \delta_{gen}(t)=\tanh\left[
       \frac{\pi}{\Delta_0(0)/(k_B T_c)}\sqrt{a\left(\frac{1}{t}-1\right)}
       \right],\quad t=T/T_c.

   This reduced form is algebraically equivalent to the review expression once
   energies are written in units of :math:`k_B T_c`.

   The current code paths are:

   - Isotropic s-wave, alpha model, and s-wave channels in two-gap models:
     use :math:`\Delta_0(0)/(k_B T_c)=1.764`, following Carrington-Manzano.
   - d-wave and nonmonotonic d-wave channels:
     default :math:`\Delta_0(0)/(k_B T_c)=2.14`, generalised form with
     :math:`a=4/3`.
   - extended s-wave channel with :math:`g(\phi)=\cos(2\phi)` or
     :math:`|\cos(2\phi)|`:
     default :math:`\Delta_0(0)/(k_B T_c)=2.14`, generalised form with
     :math:`a=4/3`.
   - s+g channel:
     default :math:`\Delta_0(0)/(k_B T_c)=2.77`, generalised form with
     :math:`a=2`.
   - Anisotropic s-wave and p-wave examples:
     model-dependent gap ratio; use the generalised form only when the user
     supplies a positive ``shape_factor_a``. Otherwise these channels fall back
     to the Carrington-Manzano interpolation.

   In the GUI, ``shape_factor_a`` may be left at ``0`` to indicate that no
   symmetry-specific weak-coupling value is being supplied. A positive fixed
   value uses the generalised amplitude law directly, while a positive free
   value allows the fit to determine :math:`a`.

Superconducting gap models
--------------------------

Isotropic s-wave
^^^^^^^^^^^^^^^^

.. math::

   g(\phi)=1,\qquad \Delta_0(0)/(k_B T_c)\approx 1.764.

Use when low-T behaviour is exponentially activated and no nodal signatures are
required [1]_.

.. autofunction:: asymmetry.core.fitting.sc.models.rho_s_wave
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.sc_s_wave
   :noindex:

d_{x^2-y^2} d-wave
^^^^^^^^^^^^^^^^^^

.. math::

   g(\phi)=\cos(2\phi),\qquad \Delta_0(0)/(k_B T_c)\approx 2.14.

Use when line nodes are physically expected (for example cuprate-like systems)
and low-T data are inconsistent with activated behaviour [1]_.

.. autofunction:: asymmetry.core.fitting.sc.models.rho_d_wave
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.sc_d_wave
   :noindex:

Anisotropic s-wave (cos4)
^^^^^^^^^^^^^^^^^^^^^^^^^

.. math::

   g(\phi)=1+a\cos(4\phi).

Use when an s-wave baseline is too rigid but a strict nodal d-wave model is
not yet justified. For :math:`|a|<1` the model remains nodeless. If
``shape_factor_a`` is left at ``0``, the model uses the Carrington-Manzano
temperature dependence; if ``shape_factor_a > 0``, it switches to the
generalised weak-coupling reduced-gap law with that value.

.. autofunction:: asymmetry.core.fitting.sc.models.rho_anisotropic_s_cos4
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.sc_anisotropic_s_cos4
   :noindex:

s+g anisotropic singlet
^^^^^^^^^^^^^^^^^^^^^^^

.. math::

   g(\theta,\phi)=\frac{1-\sin^4\theta\cos(4\phi)}{2}.

Use when strong anisotropy is indicated but pure
:math:`d_{x^2-y^2}` does not capture the observed shape [1]_.

.. autofunction:: asymmetry.core.fitting.sc.models.rho_s_plus_g
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.sc_s_plus_g
   :noindex:

Nonmonotonic d-wave
^^^^^^^^^^^^^^^^^^^

.. math::

   g(\phi)=\beta\cos(2\phi)+(1-\beta)\cos(6\phi).

This component compares a defined mixture of second and sixth angular
harmonics. Nodes and extrema depend on β; the default β=0.8 is monotonic
between an antinode and the adjacent node. The name does not establish a
nonmonotonic material gap. See :ref:`derived-sc-definitions` for the basis
normalisation and temperature-interpolation limits of comparison with [1]_.

.. autofunction:: asymmetry.core.fitting.sc.models.rho_nonmonotonic_d
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.sc_nonmonotonic_d
   :noindex:

Extended s-wave
^^^^^^^^^^^^^^^

The extended-s channel is implemented from the :math:`\cos(2\phi)` basis
(:math:`\cos(2\phi)` or :math:`|\cos(2\phi)|`) and uses the generalised
weak-coupling reduced-gap form with :math:`a=4/3`, consistent with the same
angular basis used for the d-wave tabulation in Ref. [1]_.

.. autofunction:: asymmetry.core.fitting.sc.models.rho_extended_s
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.sc_extended_s
   :noindex:

p-wave examples
^^^^^^^^^^^^^^^

These are phenomenological alternatives for anisotropic or unconventional
scenarios when domain-specific theory suggests them. If ``shape_factor_a`` is
left at ``0``, the model uses the Carrington-Manzano temperature dependence; if
``shape_factor_a > 0``, it switches to the generalised weak-coupling
reduced-gap law with that value.

.. autofunction:: asymmetry.core.fitting.sc.models.rho_p_wave_axial
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.sc_p_wave_axial
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.rho_p_wave_polar_3d
   :noindex:

MgB2-style two-gap weighted sums
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The standard multiband weighted-sum form [2]_, also widely used in
iron-pnictide penetration-depth studies [4]_, is

.. math::

   \rho_{tot}(T)=w\rho_1(T)+(1-w)\rho_2(T),\qquad 0\le w\le 1.

For ``SC_TwoGap_SS`` both channels are isotropic s-wave. For ``SC_TwoGap_SD``
one channel is isotropic s-wave and one is d-wave.

.. autofunction:: asymmetry.core.fitting.sc.models.sc_two_gap_ss
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.sc_two_gap_sd
   :noindex:

Alpha-model and quadrature conventions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``SC_AlphaModel`` rescales the weak-coupling s-wave ratio,
:math:`\Delta_0/(k_B T_c)=\alpha_{sc}\times 1.764`.

``SC_SWave_Q`` and ``SC_DWave_Q`` use

.. math::

   \sigma(T)=\sqrt{(\sigma_{sc}\rho_s(T))^2+\sigma_{nm}^2}.

Use quadrature models when the non-superconducting linewidth contribution is
best represented as an independent Gaussian channel that combines at the
second-moment level rather than by direct addition.

.. autofunction:: asymmetry.core.fitting.sc.models.sc_alpha_model
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.sc_s_wave_q
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.sc_d_wave_q
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.sc_s_plus_g_q
   :noindex:

Field-dependent vortex-lattice line width (Brandt)
--------------------------------------------------

The models above fit the line width as a function of **temperature** at fixed
field. The complementary measurement sweeps the **applied field** at fixed
(low) temperature: in a type-II superconductor the vortex-lattice
field-distribution second moment depends on field through Brandt's
Ginzburg-Landau result [5]_, and fitting it yields the absolute penetration
depth :math:`\lambda` and the upper critical field :math:`B_{c2}` directly.

For an ideal triangular flux-line lattice (:math:`\kappa \gg 1`) the
second-moment width is

.. math::

   \sigma(B_0) = \sigma_0(\lambda)\,\frac{(1-b)\,[1 + 1.21\,(1-\sqrt{b})^3]}
   {1 + 1.21},\qquad b = \frac{B_0}{B_{c2}},

where :math:`\sigma_0(\lambda)=\gamma_\mu\,C_B\,\Phi_0/\lambda^2` is the
field-independent London limit (the :math:`b\to 0` maximum, the same scale used
by :func:`asymmetry.core.fitting.sc.constants.lambda_nm_to_sigma_us`). The
field factor is normalised so that :math:`\sigma(b\to0)=\sigma_0(\lambda)` and
:math:`\sigma(b\ge1)=0`. Equivalently, with the implemented
``BRANDT_COEFFICIENT = 0.0609``, the single-crystal form is
:math:`\sigma\,[\mu s^{-1}] \approx 4.85\times10^{4}\,(1-b)[1+1.21
(1-\sqrt{b})^3]\,\lambda^{-2}\,[\mathrm{nm}^{-2}]`
(:math:`\sigma_0(1\,\mathrm{nm})/2.21 = 4.853\times10^{4}`; the rounded
literature numerator :math:`1.07379\times10^{5}/2.21` gives
:math:`4.86\times10^{4}`) [6]_.

Here :math:`\sigma=\sigma_2`, so the field width is
:math:`B_{\mathrm{rms}}=\sigma_2/\gamma_\mu=\sqrt{2}\sigma_G/\gamma_\mu`.
Convert a time-domain ``Gaussian`` width using the :ref:`width convention
<sc-width-convention>` before fitting a Brandt field model. An optional
field-independent nuclear/background channel ``sigma_bg``
adds in quadrature, :math:`\sigma=\sqrt{\sigma_{VL}^2+\sigma_{bg}^2}` (Pratt
*et al.* Eq. (2) [6]_).

These are **field-scope** components (they appear for field-trend fits, not
temperature trends). ``x`` is the applied field in **gauss**; ``Bc2`` is a
parameter in **tesla**; ``lambda_ab`` is in **nm**.

.. _sc-brandt-domain-units-trap:

.. warning::

   **Brandt Eq. (13) low-field breakdown (b = ⟨B⟩/B_c2 < 0.25/κ^1.3) and mixed
   field units (``B0`` in G, ``Bc2`` in T).**
   Brandt's approximation [5]_ (Eq. (13)) applies to an ideal triangular vortex
   lattice with :math:`\kappa \ge 5` over the reduced **mean internal
   induction** interval :math:`0.25/\kappa^{1.3} \lesssim b \le 1` where
   :math:`b = \langle B \rangle / B_{c2}`. Asymmetry evaluates the formula
   using the applied field :math:`B_0` (abscissa ``x``) as a proxy for
   :math:`\langle B \rangle`: reasonable well above :math:`B_{c1}` where
   :math:`\langle B \rangle \approx B_0`, but near first flux entry
   :math:`\langle B \rangle` falls below :math:`B_0`, so checking the applied
   field alone can overestimate :math:`b`. Below :math:`0.25/\kappa^{1.3}`
   (approaching :math:`B_{c1}`, where vortices become isolated), the true
   vortex-lattice second moment falls toward zero whereas ``SC_Brandt_*``
   approaches the finite London plateau :math:`\sigma_0(\lambda)`, biasing
   :math:`\lambda` upward if low-field points are included. Note also that the
   abscissa ``x`` (:math:`B_0`) is in **gauss** while ``Bc2`` is in **tesla**
   (converted internally by :math:`1\;\mathrm{G} = 10^{-4}\;\mathrm{T}`);
   entering ``Bc2`` in gauss pins :math:`b \to 0` (see :ref:`convention-traps`).

The field-width models take positive penetration depths. A depth of
:math:`+\infty` leaves only the background width. Missing and nonpositive
depths give NaN across the field range. The default fit lower bound of 1 nm
keeps the optimiser away from the singularity of :math:`\lambda^{-2}` at zero.

``SC_Brandt_VortexLattice``
   Single-crystal Brandt :math:`\sigma(B_0)` for a type-II superconductor.

``SC_Brandt_VortexLattice_Powder``
   Polycrystalline variant applying the :math:`3^{1/4}` ab-plane powder
   average (so the line width is the single-crystal value divided by
   :math:`\sqrt{3}`, Pratt Eq. (3) [6]_). Use this for powder samples — a
   single-crystal fit of powder data under-estimates :math:`\lambda_{ab}` by a
   factor :math:`3^{1/4}=1.316`.

.. autofunction:: asymmetry.core.fitting.sc.models.brandt_field_width_sigma
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.brandt_field_factor
   :noindex:

Worked example: extract lambda from sigma(B0)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Fit a field sweep (line widths already extracted per run in the time domain) of
a powder type-II superconductor, recovering :math:`\lambda_{ab}` in nm:

.. code-block:: python

   import numpy as np
   from asymmetry.core.fitting import Parameter, ParameterSet, ParameterCompositeModel
   from asymmetry.core.fitting.parameter_models import fit_parameter_model

   # Applied field in gauss; second-moment sigma in us^-1 (one point per run).
   B0 = np.array([100.0, 200.0, 800.0, 1600.0, 3200.0, 4000.0, 6000.0])
   model = ParameterCompositeModel(["SC_Brandt_VortexLattice_Powder"])

   params = ParameterSet([
       Parameter("lambda_ab", value=200.0, min=0.0),  # nm
       Parameter("Bc2", value=20.0, min=0.0),          # tesla
       Parameter("sigma_bg", value=0.0, min=0.0, fixed=True),
   ])

   sigma = model.function(B0, lambda_ab=195.0, Bc2=25.0, sigma_bg=0.0)
   sigma_err = np.full_like(B0, 0.02)
   result = fit_parameter_model(B0, sigma, sigma_err, model, params)
   # result.parameters -> lambda_ab ~ 195 nm; B_rms = sigma / gamma_mu.

Shared parameter semantics
--------------------------

For temperature laws the width parameters below inherit the convention of the
input trend. For ``SC_Brandt_*``, ``sigma_bg`` is a second-moment width.

``sigma_0``
   Additive superconducting scale in :math:`\mu s^{-1}`.

``sigma_bg``
   Additive background term in :math:`\mu s^{-1}`.

``sigma_sc``, ``sigma_nm``
   Superconducting and normal/nuclear terms in the quadrature convention.

``Tc``
   Critical temperature in K.

``lambda_ab``
   Magnetic (ab-plane) penetration depth in nm, fitted directly by the Brandt
   field-dependence models.

``Bc2``
   Upper critical field in tesla, setting the reduced field :math:`b=B_0/B_{c2}`
   in the Brandt vortex-lattice line width.

``gap_ratio``, ``gap_ratio_*``
   Dimensionless :math:`\Delta_0/(k_B T_c)` values.

``weight``
   Band weight constrained to :math:`0\le w\le 1`.

``a_anis``, ``beta_nm``
   Angular anisotropy controls for anisotropic-s and nonmonotonic-d models.

``shape_factor_a``
   Optional weak-coupling shape-factor parameter for anisotropic-s and p-wave
   channels. In the GUI, ``0`` means "not supplied" and keeps the
   Carrington-Manzano fallback; any positive fixed or free value enables the
   generalised reduced-gap law.

``alpha_sc``
   Scaling factor multiplying the weak-coupling s-wave ratio.

``signed_gap``
   Extended-s convention control (signed versus magnitude form).

Info helpers for trend components
---------------------------------

Each model component shown in parameter-trend fitting (for example
``SC_SWave``, ``SC_DWave``, ``SC_SPlusG``, ``SC_TwoGap_SS``) has a concise
physics summary in
:data:`asymmetry.core.fitting.parameter_models.PARAMETER_MODEL_COMPONENTS` via
the ``description`` field. Parameter-level helper text is provided by
:func:`asymmetry.core.fitting.parameters.get_param_info`.

.. _sc-kernel-accuracy:

Numerical evaluation of the thermal kernel
------------------------------------------

The thermal response in Prozorov and Giannetta [1]_, Eq. (16), can be evaluated
without the density-of-states endpoint singularity. With
:math:`u=\sqrt{E^2-\Delta^2}/(k_BT)` and :math:`d=\Delta/(k_BT)`, its integral
is

.. math::

   I(d)=-\int_0^\infty
   \frac{du}{4\cosh^2(\sqrt{u^2+d^2}/2)},
   \qquad \rho_s=1+2\langle I(d)\rangle_{FS}.

The integrand is even and smooth through a gap node. A fixed trapezoid rule
uses 73 nodes, spacing :math:`1/2`, and upper bound 36, with half weight at each
endpoint. The nearest complex poles are at
:math:`u=\pm i\sqrt{\pi^2+d^2}`; the corresponding trapezoid error is below
:math:`2\times10^{-15}` and the truncated tail contributes less than
:math:`2.4\times10^{-16}`. Floating-point round-off remains in addition to
these discretisation bounds.

.. dropdown:: Bound on the thermal quadrature error

   Writing :math:`\psi(z)=[4\cosh^2(z/2)]^{-1}`, for real :math:`d` and
   strip height :math:`a<\pi` the complex integrand obeys
   :math:`|\psi(\sqrt{(x+ia)^2+d^2})|\le[2(\cosh x+\cos a)]^{-1}`.
   The integral of this bound over the real line is :math:`a/\sin a`.
   Evenness then bounds the half-line trapezoid error by
   :math:`(a/\sin a)/(e^{2\pi a/h}-1)`; taking :math:`a=3` and :math:`h=1/2`
   gives less than :math:`10^{-15}`. The omitted trapezoid tail is bounded by
   :math:`(h/2)\coth(h/2)e^{-U}`, below :math:`2.4\times10^{-16}` at
   :math:`U=36`. These follow from the dimensionless thermal response, without
   a small-gap substitution or a fitted numerical cutoff.

Independent adaptive integration and a modified-Bessel series verify the
thermal kernel across :math:`0\le d\le80`. The zero-gap value is
:math:`I(0)=-1/2`. The small-gap limit is
:math:`\rho_s/d^2\to7\zeta(3)/(4\pi^2)`; the low-temperature leading term is
:math:`1-\rho_s\sim\sqrt{2\pi d}e^{-d}` [1]_, Eq. (20).
The default s-wave curve agrees with independent integration of its stated
Carrington–Manzano gap interpolation to :math:`10^{-10}` on the tested grid.
This verifies evaluation of the interpolation; its physical approximation is
separate from numerical quadrature accuracy.

Angular averages use each gap form's declared period of :math:`|g|` and
mirror symmetry about the equator. A nested periodic trapezoid integrates the
azimuth; Gauss–Legendre quadrature integrates :math:`\cos\theta` on a sphere.
Both coordinates refine until the sum of twice their successive differences
is at most :math:`10^{-7}`. A thermal-scale resolution requirement prevents
coarse grids from accepting an unresolved nodal contribution. Independent
angular integration checks the registered models to :math:`10^{-8}` on the
reference grid, including :math:`T/T_c=0.005`.

Angular quadrature supports :math:`T/T_c\ge0.005`. Lower positive temperatures,
or failure to converge within 16,384 nodes per coordinate, raise ``ValueError``
naming the gap form and reduced temperature. Azimuth-independent cylindrical
gaps require no angular quadrature and support every positive temperature.
Zero temperature and :math:`T\ge T_c` use analytic limits. Values are not clipped.
The density helpers choose their resolution; they have no ``n_phi`` or
``n_theta`` arguments.

For angular integration, a cached cubic Hermite table of :math:`I(d)` uses
analytically integrated derivatives, with absolute interpolation error below
:math:`10^{-11}` on :math:`0\le d\le80`. Beyond 80 the bound
:math:`|I(d)|\le dK_1(d)<3\times10^{-33}` permits zero. The isotropic
cylindrical calculation uses the thermal quadrature directly.

Assumptions and limitations
---------------------------

The current implementation is intended for practical experimental fitting and
follows standard approximations:

- London-limit treatment.
- Clean-limit-like thermal kernel without explicit impurity self-energy.
- Isotropic angular weighting by default.
- No explicit field-dependent nonlinear Meissner corrections.

Treat fitted parameters accordingly when comparing strongly disordered,
strongly anisotropic, or very low-field datasets.

.. _sc-clean-vs-dirty-trap:

.. warning::

   **Clean-limit versus dirty-limit BCS thermal kernels.** Every temperature-dependent
   ``SC_*`` model evaluates the **clean-limit** local London response
   :math:`\rho_s(T) = 1 + 2\langle\int_\Delta^\infty (\partial f/\partial E) E(E^2-\Delta^2)^{-1/2}\,\mathrm{d}E\rangle_{\mathrm{FS}}`
   [1]_. In the **dirty limit** (:math:`\ell \ll \xi_0`), an isotropic s-wave
   superconductor instead follows the Tinkham / Mattis–Bardeen form
   :math:`\rho_s^{\mathrm{dirty}}(T) = [\Delta(T)/\Delta(0)]\tanh[\Delta(T)/(2 k_B T)]`
   [7]_, which stays higher across intermediate temperatures and drops more
   steeply near :math:`T_c`
   (:math:`\mathrm{d}\rho_s/\mathrm{d}(T/T_c)|_{T_c} \approx -2.66` at weak
   coupling versus :math:`-2` in the clean limit). Fitting a dirty-limit
   s-wave material with the clean-limit ``SC_SWave`` kernel therefore biases
   ``gap_ratio`` upward, mimicking enhanced strong-coupling behaviour (for
   example :math:`\Delta(0)/(k_B T_c) \approx 1.764 \to 2.05`; see
   :ref:`convention-traps`).

Working with lambda(T) and lambda^{-2}(T)
------------------------------------------

The same :math:`\rho_s(T)` can be mapped to penetration-depth observables:

.. math::

   \lambda^{-2}(T)=\rho_s(T)\lambda^{-2}(0),\qquad
   \lambda(T)=\frac{\lambda(0)}{\sqrt{\rho_s(T)}}.

.. autofunction:: asymmetry.core.fitting.sc.models.rho_to_lambda_inv_sq
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.rho_to_lambda
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.lambda_inv_sq_from_model
   :noindex:

.. autofunction:: asymmetry.core.fitting.sc.models.lambda_from_model
   :noindex:

Example: Fit sigma(T) with an s-wave model
------------------------------------------

.. code-block:: python

   import numpy as np
   from asymmetry.core.fitting import Parameter, ParameterSet, ParameterCompositeModel
   from asymmetry.core.fitting.parameter_models import fit_parameter_model

   T = np.linspace(1.0, 25.0, 20)
   model = ParameterCompositeModel(["SC_SWave"])

   params = ParameterSet([
       Parameter("sigma_0", value=1.0, min=0.0),
       Parameter("Tc", value=24.0, min=0.0),
       Parameter("gap_ratio", value=1.764, min=0.0),
       Parameter("sigma_bg", value=0.0, min=0.0),
   ])

   y = model.function(T, sigma_0=1.2, Tc=24.0, gap_ratio=1.9, sigma_bg=0.03)
   yerr = np.full_like(T, 0.02)
   result = fit_parameter_model(T, y, yerr, model, params)

.. rubric:: References

.. [1] R\. Prozorov and R. W. Giannetta, Supercond. Sci. Technol. **19**, R41 (2006).

.. [2] A\. Carrington and F. Manzano, Physica C **385**, 205 (2003).

.. [3] J\. E. Sonier, J. H. Brewer, and R. F. Kiefl, Rev. Mod. Phys. **72**, 769 (2000).

.. [4] R\. Prozorov, M. A. Tanatar, R. T. Gordon, C. Martin, H. Kim, V. G. Kogan,
   N\. Ni, M. E. Tillman, S. L. Bud'ko, and P. C. Canfield, Physica C **469**, 582
   (2009).

.. [5] E\. H. Brandt, Phys. Rev. B **37**, 2349 (1988); Phys. Rev. B **68**, 054506 (2003).

.. [6] F\. L. Pratt, P. J. Baker, S. J. Blundell, T. Lancaster, H. J. Lewtas,
   P\. Adamson, M. J. Pitcher, D. R. Parker, and S. J. Clarke, Phys. Rev. B **79**,
   052508 (2009).

.. [7] M\. Tinkham, *Introduction to Superconductivity*, 2nd ed.
   (McGraw-Hill, New York, 1996).
