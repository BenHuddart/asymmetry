.. _diffusion-ballistic-lf:

Field-dependent transport models (DiffusionLF / BallisticLF)
============================================================

When muon-spin relaxation is dominated by motion of the muon (or its host
spin environment) rather than by a static field distribution, the diagnostic
observable is the *field* dependence of the relaxation rate rather than the
detailed shape of any single :math:`A(t)`. The standard workflow is
two-stage: fit each longitudinal-field (LF) decoupled run to an empirical relaxation form to
extract :math:`\lambda(B_{LF})`, then fit the resulting
:math:`\lambda` versus :math:`B_{LF}` curve with a transport model whose
parameters carry direct physical meaning — a diffusion rate, a hopping
rate, the dimensionality of the motion. Asymmetry implements two families
of such models, both consumed by the parameter-trending framework documented
in :doc:`parameter_trending`:

- **DiffusionLF_1D / 2D / 3D** for incoherent random-walk transport, in
  one, two, or three spatial dimensions.
- **BallisticLF_1D / 2D / 3D** for coherent ballistic transport at the
  same set of dimensionalities.

.. _derived-transport-definitions:

These components define separable lattice return correlations. Independent
Brillouin-zone averages check the classical random-walk probability and the
squared coherent-hopping amplitude; spectral quadrature and asymptotic tests
check the stated transforms. This supports the declared lattice kernels,
not every physical process called diffusion or ballistic transport. Extracted
rates depend on the lattice, coupling and spectral-density conventions, and a
successful field fit alone does not determine a unique transport mechanism.

Both families share a common construction: an autocorrelation function
:math:`S(t)` of the fluctuating local field is built from the appropriate
transport propagator, its one-sided cosine transform gives the spectral
density,

.. math::

   J(\omega) \;=\; 2\int_0^{\infty} S(t)\,\cos(\omega t)\,dt,

and the muon relaxation rate is read out at the longitudinal Larmor
frequency,

.. math::

   \lambda(B_{LF}) \;=\; \frac{A^2}{4}\,J(\omega_e),
   \qquad \omega_e = \gamma_e B_{LF}.

The amplitude :math:`A` is the angular-frequency hyperfine coupling magnitude,
:math:`A = \omega_{\mathrm{hf}} = 2\pi |A_{\mathrm{hf}}^{(\mathrm{MHz})}|`,
reported in ``µs⁻¹`` (radians omitted) — there is no extra :math:`(2\pi)^2`
factor in :math:`(A^2/4)\,J(\omega_e)`, which depends only on :math:`A^2` and
therefore identifies only the coupling magnitude (:math:`A \ge 0` by
convention; divide :math:`|A|` by :math:`2\pi` to obtain
:math:`|A_{\mathrm{hf}}|` in MHz). The spectral density
is evaluated solely at the electron angular Larmor frequency
:math:`\omega_e = \gamma_e B_{LF}` (not the muon frequency
:math:`\omega_\mu = \gamma_\mu B_{LF}`, which is smaller by a factor of
:math:`\gamma_e/\gamma_\mu \approx` |electron_over_muon_gamma_2dp|): these components assume
**contact-dominated** electronic hyperfine coupling
(:math:`A^2 \gg D_{\mathrm{dip}}^2`), where muon–electron flip-flop transitions
probe :math:`\omega_e` and any subleading non-secular dipolar weight at
:math:`\omega_e` is absorbed into :math:`A`, whereas predominantly dipolar
electronic coupling (or nuclear-moment diffusion) also contributes at
:math:`\omega_\mu` (Pratt *et al.* [2]_).

.. _transport-coupling-units-trap:

.. warning::

   **Angular ``A`` (μs⁻¹) versus cyclic hyperfine MHz and ``Redfield``
   ``nu``.** ``DiffusionLF_*`` and ``BallisticLF_*`` take ``A`` as the
   **angular** hyperfine coupling magnitude
   :math:`A = 2\pi|A_{\mathrm{hf}}|` in μs⁻¹ (radians omitted, :math:`A \ge 0`),
   so divide by :math:`2\pi` to compare with cyclic MHz couplings in
   ``Muonium*``, ``MuRepolarisation``, ``RFResonanceMuP``, or the radical
   correlation spectrum. In combined fits with ``Redfield``, note also that
   ``Redfield`` stores ``nu`` as a cyclic MHz frequency scale for every
   exponent ``m`` (:math:`1/\tau_c = 2\pi\nu` specifically for :math:`m = 2`;
   other ``m`` values are empirical), whereas time-domain ``nu`` is
   :math:`1/\tau_c` in μs⁻¹ (see :ref:`convention-traps`).

Choosing between the two families is a physics question, not a fitting
question: are you describing a random walk (diffusion) or coherent motion
along well-defined channels (ballistic)? In a strongly disordered or
strongly scattered system the random-walk picture is correct and the
``DiffusionLF_*`` models apply; in a clean, low-dimensional conductor with
long mean free path the coherent-transport picture is correct and the
``BallisticLF_*`` models apply. Dimensionality is the other axis of choice
and is usually fixed by the crystal structure of the host: one-dimensional
chains, two-dimensional layers, or three-dimensional bulk.

Diffusive transport (DiffusionLF_*)
------------------------------------

The autocorrelation for incoherent diffusion in :math:`n` accessible
dimensions, following Butler *et al.* [4]_ and Pratt *et al.* [2]_, is

.. math::

   S_{nD}(t) \;=\; \bigl[e^{-2 D_{nD} t}\,I_0(2 D_{nD} t)\bigr]^{n}
                 \,\bigl[e^{-2 D_\perp t}\,I_0(2 D_\perp t)\bigr]^{3-n},
   \quad n \in \{1,2,3\},

with :math:`I_0` the modified Bessel function of the first kind.
:math:`D_{nD}` is the in-plane (or in-chain) diffusion rate;
:math:`D_\perp` allows for a slower perpendicular diffusion channel and may
be fixed to zero in genuinely low-dimensional cases. Substituting into the
spectral-density expression above gives the field-dependent rate
:math:`\lambda_{nD}^{\mathrm{diff}}(B_{LF})`, as applied to diffusive 1D
spin-chain relaxation by Pratt *et al.* [6]_ (for 1D diffusive relaxation in
the time domain, see also Risch and Kehr [5]_ and :ref:`fit-risch-kehr`).

Numerically, the cosine transform is evaluated along a ray in the complex time
plane. :math:`S_{nD}(t)` falls only as :math:`t^{-n/2}` when
:math:`D_\perp = 0`, so an integral stopped at a finite time would carry an
oscillating error that can exceed :math:`J(\omega)` itself. Because
:math:`e^{-z} I_0(z)` is analytic and bounded for :math:`\mathrm{Re}\,z \ge 0`,
the same integral can be taken along :math:`t = r\,e^{i\pi/4}`,

.. math::

   J(\omega) \;=\; 2\,\mathrm{Re}\int_0^{\infty} S(t)\,e^{i\omega t}\,dt
             \;=\; 2\,\mathrm{Re}\left[e^{i\pi/4}\int_0^{\infty}
                 S(r e^{i\pi/4})\,e^{i\omega r e^{i\pi/4}}\,dr\right],

where the integrand decays exponentially and does not oscillate rapidly. The
integral uses the trapezoidal rule in :math:`\ln r`, after an exponential with
the same initial slope as :math:`S(t)` has been transformed exactly.

The result is checked against two references that contain no time integral: the
one-dimensional closed form

.. math::

   J_{1D}(\omega) \;=\; 2\,\mathrm{Re}\,\frac{1}{\sqrt{s}\,\sqrt{s + 4 D_{1D}}},
   \qquad s = i\omega,\quad D_\perp = 0,

and, for every dimensionality with and without :math:`D_\perp`, the
Brillouin-zone average of the lattice modes. The relative error in
:math:`J(\omega)` is below :math:`10^{-8}` for fields from 1 G to 10 kG at rates
from 0.1 to 1000 μs⁻¹, and for :math:`\omega/D_{1D}` from :math:`10^{-8}` to
:math:`10^{6}` in the one-dimensional closed form. At larger ratios the rounding
error grows in proportion to :math:`\omega/D`. The rate is positive and falls
monotonically with field, as the average over decaying modes requires.
:math:`J(0)` is reported as infinite for every dimensionality, so leave a
zero-field point out of a ``DiffusionLF_*`` fit.

Building on the two-term (:math:`\lambda_{2D} + \lambda_{0D}`) analysis of
Pratt *et al.* [1]_, the full parameter-trending expression introduced by
Wu *et al.* [7]_ for a layered quantum spin liquid is a sum of four physically
distinct contributions,

.. math::

   \lambda(B_{LF})
   \;=\; \lambda_{nD}^{\mathrm{diff}}(B_{LF})
       + \lambda_{0D}(B_{LF})
       + \lambda_{BG}
       + \lambda_{LCR}(B_{LF}),

a dynamic transport term (``DiffusionLF_2D``), a local (0D) dynamic term (the
``Redfield`` component in :doc:`parameter_trending`, which stores ``D`` and
``nu`` in cyclic ``MHz`` via :math:`f_\mu/\nu` with
:math:`f_\mu = (\gamma_\mu/2\pi)|B|`; see :ref:`derived-redfield-convention`),
a field-independent background (``Lambda_bg``), and an optional
level-crossing-resonance Gaussian (``GaussianLCR``). Asymmetry exposes each of
these as a separate basis function in the parameter-model builder so the user
can include only the terms motivated by their data.

Parameters
~~~~~~~~~~

==============  ==================  ===========  ===================================================
Name            Symbol              Unit         Description
==============  ==================  ===========  ===================================================
``A``           :math:`A`           μs⁻¹         Hyperfine coupling magnitude (angular, :math:`2\pi |A_{\mathrm{hf}}|`; :math:`A \ge 0`).
``D_2D``        :math:`D_{nD}`      μs⁻¹         In-plane / in-chain diffusion rate (parameter name is ``D_2D`` in 1D, 2D, and 3D).
``D_perp``      :math:`D_\perp`     μs⁻¹         Perpendicular diffusion rate.
``B_LF``        :math:`B_{LF}`      G            Longitudinal field (independent variable).
==============  ==================  ===========  ===================================================

The dimensionality is encoded in the choice of component (1D, 2D, or 3D)
rather than as a fit parameter. ``D_perp`` may be fixed at zero for cleanly
low-dimensional systems; freeing it lets the fit accommodate weak
inter-chain or inter-layer leakage.

Ballistic transport (BallisticLF_*)
-----------------------------------

For coherent propagation, the autocorrelation in :math:`n` dimensions
follows the Bessel-function form derived in *Muon Spectroscopy: An Introduction*
[3]_ (Ch. 8; its 1D low-field logarithmic limit models ballistic spin-chain
LF-μSR, as in Huddart *et al.* [8]_),

.. math::

   S_{nD}^{\mathrm{ball}}(t)
   \;=\; \bigl[J_0(2 D_{\mathrm{hop}}\,t)\bigr]^{2n},
   \quad n \in \{1,2,3\},

with :math:`J_0` the zeroth-order Bessel function of the first kind and
:math:`D_{\mathrm{hop}}` the ballistic hopping rate. The spectral-density
construction is identical to the diffusive case, and the field-dependent
rate is again

.. math::

   \lambda_{nD}^{\mathrm{ball}}(B_{LF})
   \;=\; \frac{A^2}{4}\,J(\omega_e),
   \quad \omega_e = \gamma_e B_{LF}.

In one dimension the transform is a complete elliptic integral of the first
kind :math:`K(m)`, with parameter :math:`m`:

.. math::

   J_{1D}(\omega) \;=\; \frac{1}{\pi D_{\mathrm{hop}}}\,
      K\!\left[1 - \left(\frac{\omega}{4 D_{\mathrm{hop}}}\right)^{2}\right],
   \quad 0 < \omega < 4 D_{\mathrm{hop}}.

At low frequency it has the logarithmic asymptotic form

.. math::

   J_{1D}(\omega) \;\approx\; \frac{1}{\pi D_{\mathrm{hop}}}
                         \,\ln\!\left(\frac{16 D_{\mathrm{hop}}}{\omega}\right),

so that :math:`\lambda` plotted against :math:`\log B_{LF}` is expected to
be close to linear over the low-frequency window. The logarithm alone is 1.0%
below the exact value at :math:`\omega = D_{\mathrm{hop}}` and 3.6% below at
:math:`\omega = 2 D_{\mathrm{hop}}`. Curvature relative
to that prediction is usually the cleanest indicator that motion is not
strictly one-dimensional or not strictly ballistic.

In two and three dimensions the spectrum follows from the one-dimensional one by
convolution, because :math:`S_{nD}` is a product of one-dimensional factors:

.. math::

   J_{nD}(\omega) \;=\; \frac{1}{2\pi}\int_{-\infty}^{\infty}
      J_{(n-1)D}(\omega')\,J_{1D}(\omega - \omega')\,d\omega'.

The spectrum has a sharp upper limit, the band edge at
:math:`\omega_e = 4 n D_{\mathrm{hop}}`, and the rate is exactly zero at higher
fields. In 1D it falls to zero in a step from
:math:`J = 1/(2 D_{\mathrm{hop}})`; in 2D and 3D it reaches zero continuously. A
measured rate above the band edge therefore needs another term, such as
``Lambda_bg``. In a 1D fit, :math:`\chi^2` jumps whenever a change in
:math:`D_{\mathrm{hop}}` moves the band edge past a measured field, so check the
fit from more than one starting value if the edge lies within the data.

Asymmetry evaluates the 1D formula directly. For 2D and 3D it tabulates
:math:`D_{\mathrm{hop}} J`, which depends only on
:math:`\omega_e / D_{\mathrm{hop}}`, once per session and interpolates it. For
:math:`\omega_e / D_{\mathrm{hop}}` from :math:`10^{-6}` to 13, and at zero field in
2D and 3D, tests compare :math:`D_{\mathrm{hop}} J` with an independent evaluation of the time integral
that does not truncate it, and require agreement within :math:`2\times10^{-8}`
in every dimension. The rate is never negative and never rises with field. At
zero field the 1D rate is infinite.

Parameters
~~~~~~~~~~

============  ========================  ===========  ===================================================
Name          Symbol                    Unit         Description
============  ========================  ===========  ===================================================
``A``         :math:`A`                 μs⁻¹         Hyperfine coupling magnitude (angular, :math:`2\pi |A_{\mathrm{hf}}|`; :math:`A \ge 0`).
``D_hop``     :math:`D_{\mathrm{hop}}`  μs⁻¹         Ballistic hopping rate.
``B_LF``      :math:`B_{LF}`            G            Longitudinal field (independent variable).
============  ========================  ===========  ===================================================

Choosing dimensionality
-----------------------

The dimensionality choice should be made from the crystallography and any
prior transport measurements on the same compound, not from comparing fit
qualities across the three options.

- ``*LF_1D`` for transport along chains (e.g. organic conductor stacks) or
  other strongly one-dimensional pathways.
- ``*LF_2D`` for layered systems with in-plane mobility (e.g. cuprates,
  intercalates, transition-metal dichalcogenides).
- ``*LF_3D`` when the transport is bulk-like and isotropic on the muon
  time scale.

A fit that selects ``BallisticLF_1D`` over ``DiffusionLF_2D`` purely on
:math:`\chi^2` is rarely conclusive on its own: the field dependence over
any realistic experimental window is similar enough between dimensionalities
that the choice usually rests on the physics. Where the data genuinely
support discrimination, the model-selection workflow in the
parameter-trending fits (AIC / BIC) will report it; treat that as
confirmation rather than as a primary tool.

Using these components
----------------------

These components live in the parameter-model registry
(``PARAMETER_MODEL_COMPONENTS``)
and are applied to a :math:`\lambda` versus :math:`B_{LF}` series extracted
from a previous round of time-domain fits. The end-to-end workflow is
documented in :doc:`parameter_trending`; the call signature for direct
evaluation is

.. code-block:: python

   import numpy as np
   from asymmetry.core.fitting.parameter_models import PARAMETER_MODEL_COMPONENTS

   b_lf = np.linspace(10.0, 3000.0, 60)  # Gauss

   diff = PARAMETER_MODEL_COMPONENTS["DiffusionLF_2D"]
   lam_diff = diff.function(b_lf, A=0.8, D_2D=2.0, D_perp=0.0)

   ball = PARAMETER_MODEL_COMPONENTS["BallisticLF_1D"]
   lam_ball = ball.function(b_lf, A=80.0, D_hop=2.0e4)  # band edge at 4543 G

In a composite parameter model, combine the transport term with the
field-independent background and (if needed) the level-crossing-resonance
term:

.. code-block:: python

   from asymmetry.core.fitting.parameter_models import ParameterCompositeModel

   model = ParameterCompositeModel(
       ["DiffusionLF_2D", "Lambda_bg"], operators=["+"]
   )

The GUI parameter-model builder filters the available components by the
selected x-axis so that field-only components are not offered for
temperature trends, and vice versa.

Assumptions and limitations
---------------------------

Both families are idealised transport propagators, and the fitted parameters
should be read with the following caveats in mind:

- **Each model describes one limiting regime.** ``DiffusionLF_*`` assumes purely
  *incoherent* random-walk motion and ``BallisticLF_*`` assumes purely
  *coherent* propagation; a real system that sits between the two — or crosses
  over between them as temperature or field changes — is not captured exactly by
  either, and a good fit to one form does not by itself establish that regime.
- **A single dominant, contact-dominated fluctuating coupling is assumed.** The
  amplitude :math:`A` collapses the whole coupling to one number and the Larmor
  frequency is taken from :math:`\gamma_e` because contact-dominated coupling to
  an unpaired host electron spin is assumed; systems with predominantly dipolar
  electronic coupling (which also probes :math:`\omega_\mu`), several comparable
  couplings, or nuclear-moment diffusion need a different construction.
- **Disorder, trapping, and finite-size effects break the ideal propagators.**
  Both autocorrelation forms assume an unbounded, homogeneous lattice with a
  fixed dimensionality; carrier trapping, strong quenched disorder, or motion on
  a finite cluster all modify :math:`S(t)` in ways the closed forms do not
  represent.
- **The dimensionality is an input, not an output.** As noted above, the field
  dependence over a realistic experimental window is often too similar between
  dimensionalities (and between the diffusive and ballistic families) for
  :math:`\chi^2` to discriminate them reliably; fix the dimensionality from the
  crystallography.
- **The 1D ballistic log-form is a low-frequency approximation.** The
  :math:`\lambda \propto \ln B_{LF}` linearity holds only over the field window
  where :math:`\omega \ll 16 D_{\mathrm{hop}}`; ``BallisticLF_1D`` uses the full
  spectral density at every field.

.. rubric:: References

.. [1] F\. L. Pratt, F. Lang, W. Steinhardt, S. Haravifard, and S. J.
   Blundell, Phys. Rev. B **106**, L060401 (2022) — two-term
   (:math:`\lambda_{2D} + \lambda_{0D}`) dynamic-relaxation analysis of
   YbZnGaO\ :sub:`4`.

.. [2] F\. L. Pratt, F. Lang, S. J. Blundell, W. Steinhardt, S. Haravifard,
   S\. Mañas-Valero, E. Coronado, B. M. Huddart, and T. Lancaster,
   J\. Phys.: Conf. Ser. **2462**, 012038 (2023) — autocorrelation forms
   and probe-frequency regimes for one-, two-, and three-dimensional
   diffusion.

.. [3] S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt,
   *Muon Spectroscopy: An Introduction* (Oxford University Press, Oxford,
   2022), Ch. 8 — derivation of the ballistic Bessel-function
   autocorrelation.

.. [4] M\. A. Butler, L. R. Walker, and Z. G. Soos, J. Chem. Phys. **64**,
   3592 (1976) — anisotropic diffusive spin-correlation functions and
   spectral densities.

.. [5] R\. Risch and K. W. Kehr, Phys. Rev. B **46**, 5246 (1992) —
   one-dimensional spin-diffusion relaxation in longitudinal-field μSR.

.. [6] F\. L. Pratt, S. J. Blundell, T. Lancaster, C. Baines, and
   S\. Takagi, Phys. Rev. Lett. **96**, 247203 (2006) — diffusive
   one-dimensional spin-transport relaxation in a Heisenberg spin chain.

.. [7] H\. C. H. Wu, F. L. Pratt, B. M. Huddart, D. Chatterjee, P. A.
   Goddard, J. Singleton, D. Prabhakaran, and S. J. Blundell,
   Phys. Rev. Lett. **135**, 046704 (2025) — four-term
   (:math:`\lambda_{2D} + \lambda_{0D} + \lambda_{BG} + \lambda_{LCR}`)
   decomposition for the layered quantum spin liquid YbZn\ :sub:`2`\ GaO\ :sub:`5`.

.. [8] B\. M. Huddart, M. Gomilšek, T. J. Hicken, F. L. Pratt, S. J.
   Blundell, P. A. Goddard, S. J. Kaech, J. L. Manson, and T. Lancaster,
   Phys. Rev. B **103**, L060405 (2021) — ballistic spin-chain LF-μSR in
   the 1D logarithmic regime.
