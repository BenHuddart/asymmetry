Muon diffusion in copper: Kubo–Toyabe, Abragam, and QLCR
========================================================

.. admonition:: Example data

   :ref:`Download the Rigi school data <rigi-school-data>` for the
   EMU and ARGUS copper runs.

   Use your own temperature series with the field geometries you want to study,
   plus the instrument calibration. The copper run numbers and fitted values below
   belong to the demonstration. For another sample, establish its low-temperature
   static width and suitable models from its own spectra; do not copy the copper
   width or fit starting values without checking them.

Copper is the textbook arena for following muon diffusion across three
regimes: static nuclear-dipolar dephasing at intermediate temperatures,
thermally activated hopping on warming, and quantum tunnelling below 40 K. At
low mobility a muon stays near one octahedral site and dephases in the static
nuclear fields of nearby copper atoms; hopping modulates that field and
narrows the relaxation. This walkthrough compares zero-field spectra, extracts
the fluctuation rate :math:`\nu(T)` with dynamic Kubo–Toyabe fits in **Fit**,
and cross-checks it against transverse-field Abragam damping and a
longitudinal-field quadrupolar level-crossing resonance.

This worked example follows the WiMDA muon-school copper set through the three
field geometries the guide prescribes, using the Rigi school data at every step:

- **zero field (ZF)** — the static Gaussian Kubo–Toyabe dip at 40 K, and its
  departure at base temperature that signals low-temperature quantum diffusion;
- **zero field, warmed** — the *dynamic* Kubo–Toyabe fit that extracts the hop
  rate :math:`\nu(T)`, whose temperature dependence resolves a mobility minimum
  and an activation energy;
- **transverse field (TF)** — the Abragam line shape that measures the same hop
  rate a second way, as an independent cross-check;
- **longitudinal field (LF)** — the quadrupolar level-crossing resonance (QLCR),
  a resonance unique to the muon sitting next to a quadrupolar nucleus.

The experiment and the runs
---------------------------

The Rigi school example (*Nuclear magnetism and ionic motion → Muon diffusion and
QLCR in copper*, ``Data/``) contains 74 NeXus ``.nxs`` runs from two campaigns: a
2010 **EMU** set (runs 20882–20917) and a 2024 **ARGUS** set (runs
76924–76961), both pulsed ISIS instruments. Between them they cover all three
geometries.

Load EMU runs 20882–20917 with **File → Load Run Range…**
(:ref:`loading-a-run-range`).

.. list-table::
   :header-rows: 1
   :widths: 26 20 54

   * - Runs
     - Field / mode
     - Role in this workflow
   * - ``20886`` (40 K), ``20887`` (~5 K)
     - ZF
     - The static-KT signature and the low-temperature contrast that opens the
       quantum-diffusion question (EMU).
   * - ``20886``, ``20901``–``20917`` (+ ``20887``)
     - ZF, 5–200 K
     - The dense ZF temperature scan fitted with the dynamic Kubo–Toyabe to
       build :math:`\nu(T)` (EMU).
   * - ``20883``–``20885``
     - TF 100 G
     - The transverse-field line shape, fitted with the Abragam envelope to
       cross-check the hop rate (EMU).
   * - ``20888``–``20900``
     - LF 40–120 G, 40 K
     - The quadrupolar level-crossing field scan, densely sampled around the
       resonance (EMU).
   * - ``76935``
     - ZF 40 K
     - The highest-statistics single 40 K run, used for the clean static-KT
       render (ARGUS).

Set up the detector grouping as in :doc:`calibration_grouping_emu` — the EMU
**Longitudinal** preset for the ZF and LF runs; :math:`\alpha` is not critical
for a ZF relaxation shape but matters for the TF precession amplitude. The EMU
loader reads each run's applied field and setpoint temperature from the file
header, so the **B (G)** and **T (K)** columns of the **Data Browser** are
populated automatically — the field axis of the QLCR scan below comes straight
from that metadata.

The static Kubo–Toyabe signature
--------------------------------

At 40 K the muon is effectively static on the μSR timescale: it sits in one
interstitial site for far longer than the microseconds over which its spin
relaxes. A static, dense, isotropic distribution of local fields produces the
**static Gaussian Kubo–Toyabe** relaxation, whose zero-field shape is
unmistakable — an early Gaussian dip to a minimum, a partial recovery, and then
a flat tail at one third of the initial asymmetry. The ⅓ tail is the
zero-field fingerprint of *static* disorder: one third of the muons find their
local field pointing along their initial spin and do not depolarise.

.. figure:: /_generated/corpus_screenshots/corpus_cu_zf_static_kt.png
   :width: 100%
   :align: center
   :alt: Static Gaussian Kubo–Toyabe fit to the ARGUS 40 K zero-field copper run
      76935, showing the Gaussian dip to a minimum near 4.5 μs, recovery to a
      flat ⅓ tail, and the red fit overlay, with Δ = 0.394 μs⁻¹ in the
      parameters table.

   The **StaticGKT_ZF + Constant** fit to the ARGUS 40 K zero-field run
   ``76935`` in the **Single** fit tab. The red **Fit** curve traces the
   Gaussian dip to its minimum near 4.5 μs and the recovery to the flat ⅓ tail —
   the signature static Kubo–Toyabe. The **PARAMETERS** table reports
   :math:`A_1 = 21.5\%`, a static width :math:`\Delta = 0.394` μs⁻¹, and a
   background :math:`A_{bg} = 5.5\%`. That width lands squarely on the
   literature anchor for octahedral muons in copper,
   :math:`\Delta \approx 0.38`–:math:`0.39` μs⁻¹. The **χ²ᵣ** indicator
   beside **Fit** shows 1.45. The **RESULTS** card rates the fit **poor**
   because the reduced χ² exceeds the expected band for 1599 degrees of
   freedom. The plot shows the first 13 μs. The noise fan at the right widens
   as the denominator of the forward/backward asymmetry ratio falls.

The width :math:`\Delta` is a property of the *lattice* — the geometry and
magnitude of the ⁶³Cu/⁶⁵Cu dipolar fields at the muon site — not of temperature,
so it serves as a fixed anchor for the dynamic fits that follow. The Rigi school
guide states no target value for it; the :math:`0.38`–:math:`0.39`
μs⁻¹ figure is a literature sanity anchor (a zero-field measurement gives
:math:`0.389(3)` μs⁻¹), used here only to confirm the fit is physical.

.. dropdown:: The static Gaussian Kubo–Toyabe function

   For a static, isotropic Gaussian distribution of local fields with
   root-mean-square width :math:`\Delta/\gamma_\mu` along each axis, the
   zero-field muon polarisation is

   .. math::

      G^{\mathrm{stat}}_{\mathrm{KT}}(t) = \frac{1}{3}
      + \frac{2}{3}\,(1 - \Delta^2 t^2)\,\exp\!\left(-\tfrac{1}{2}\Delta^2 t^2\right).

   The :math:`\tfrac{2}{3}` transverse component gives the Gaussian dip and
   recovery; the :math:`\tfrac{1}{3}` longitudinal component is the flat tail.
   The full component, its longitudinal-field generalisation, and its
   zero-field early-time relation to ``Gaussian`` are on the
   :ref:`Kubo–Toyabe reference page <fit-static-gkt-zf>`.

Low-temperature quantum diffusion
---------------------------------

The guide poses two linked questions: at 40 K, is the zero-field relaxation the
signature Kubo–Toyabe you expect? And at base temperature, how does the spectrum
differ — and why? Overlaying the two ZF runs answers both at once.

.. figure:: /_generated/corpus_screenshots/corpus_cu_zf_quantum_diffusion.png
   :width: 100%
   :align: center
   :alt: EMU zero-field copper runs 20886 (40 K) and 20887 (~5 K) overlaid over
      0–12 μs. Both show the Kubo–Toyabe dip; at late times the 40 K trace sits
      higher on its ⅓ tail while the ~5 K trace relaxes below it.

   The EMU zero-field runs ``20886`` (40 K, blue) and ``20887`` (~5 K, orange)
   loaded into one data group and drawn with **Overlay** enabled, the bins
   bunched 8× so the late-time contrast reads through the zero-field noise. The
   early-time Kubo–Toyabe dip is common to both — the field-*width* the muon
   sees is temperature-independent. The difference is in the tail: at 40 K
   (blue) the polarisation recovers to a **flat** ⅓ plateau, the static-KT
   expectation; at ~5 K (orange) that tail **relaxes** further, drifting below
   the 40 K trace past about 6 μs.

A relaxing ⅓ tail is the tell-tale of a field that is not quite static: the
distribution is being partly averaged by motion. The counter-intuitive part is
that this happens on *cooling*. Classically the muon should freeze ever more
firmly into its site as thermal energy is removed, and the tail should become
*more* flat, not less. Instead the hop rate turns back up at low temperature —
the muon delocalises and moves by **coherent quantum tunnelling** rather than by
thermal activation over the site-to-site barrier. This is the low-temperature
branch of quantum diffusion, seen directly in copper by Luke *et al.*, Phys.
Rev. B **43**, 3284 (1991), who tracked the hop rate rising again below ~1 K
while the static width stayed fixed at :math:`\approx 0.39` μs⁻¹.

.. note::

   The base-temperature run ``20887`` is set to 1 K but its thermometer reads
   5.8 K (a known low-temperature read-back artefact); either way it is the
   coldest, most weakly dynamic point in the ZF series, and the qualitative
   story — a relaxing ⅓ tail below the static-KT plateau — is unchanged.

The dynamic Kubo–Toyabe fit and the hop rate
--------------------------------------------

Set **Bunch:** in the main toolbar back to 1 before fitting. GUI fits use
the plot's current bunch factor (:doc:`/reference/fitting`).

Between the static 40 K limit and the fast-hopping high-temperature limit, the
relaxation is described by the **dynamic Gaussian Kubo–Toyabe** function. It is
the strong-collision generalisation of the static form: a muon samples one field
from the Gaussian distribution, then at random intervals set by the fluctuation
rate :math:`\nu` jumps to a fresh, uncorrelated field. As :math:`\nu` rises the
Kubo–Toyabe minimum fills in and the ⅓ tail lifts and then relaxes; once
:math:`\nu \gg \Delta` the relaxation **motionally narrows** toward a simple
exponential :math:`\exp(-2\Delta^2 t/\nu)`. The rate :math:`\nu` *is* the muon
hop rate, so fitting it at each temperature is the measurement.

In **Fit → Single**, use ``DynamicGaussianKT + Constant``. The parameters are the amplitude ``A_1`` (%), the static width ``Delta``
(:math:`\mu\mathrm{s}^{-1}`), the fluctuation rate ``nu`` (μs⁻¹), a longitudinal
field ``B_L`` (G) held at zero, and the background ``A_bg`` (%). Two settings
matter:

- **Fix** ``B_L = 0``. The runs are zero-field; the ⅓ tail belongs to the KT
  function itself, and a spurious field would compete with it.
- **Fix** ``Delta`` at its static value (0.37–0.39 μs⁻¹ from the low-temperature
  reference) and **float** ``nu`` — because :math:`\Delta` and :math:`\nu` are
  strongly correlated and floating both is degenerate, the fit trading width
  against rate at essentially the same :math:`\chi^2`.

.. list-table::
   :header-rows: 1
   :widths: 20 14 22 44

   * - Parameter
     - Seed
     - Setting
     - Meaning
   * - ``A_1`` (%)
     - 20
     - free
     - Asymmetry amplitude
   * - ``Delta`` (μs⁻¹)
     - 0.37
     - **fixed**
     - Static Gaussian width, from the low-:math:`T` reference
   * - ``nu`` (μs⁻¹)
     - 1.0
     - free
     - Field-fluctuation / hop rate — the quantity of interest
   * - ``B_L`` (G)
     - 0.0
     - **fixed**
     - Longitudinal field, zero here
   * - ``A_bg`` (%)
     - 0.0
     - free
     - Flat background

To isolate the hop rate in run 20917 (200 K), the script uses
``FitEngine.fit`` with the static width and the baseline fixed. The
separate temperature-series figure lets both vary. For another sample,
determine the fixed width from its own static reference.

The script uses the core model's parameter names, ``A0`` and ``baseline``, for
the quantities the **Fit** panel calls ``A_1`` and ``A_bg``.

.. code-block:: python

   from asymmetry.core.io import load
   from asymmetry.core.fitting.engine import FitEngine
   from asymmetry.core.fitting.models import MODELS
   from asymmetry.core.fitting.parameters import Parameter, ParameterSet

   ds = load("EMU00020917.nxs")

   model = MODELS["DynamicGaussianKT"]
   params = ParameterSet([
       Parameter("A0", value=20.0, min=0.0),
       Parameter("Delta", value=0.37, fixed=True),   # static width, held
       Parameter("nu", value=1.0, min=0.0),           # the parameter of interest
       Parameter("B_L", value=0.0, fixed=True),
       Parameter("baseline", value=0.0, fixed=True),  # ZF: no free offset
   ])
   result = FitEngine().fit(ds, model.function, params)

   fitted = {p.name: p.value for p in result.parameters}
   print(round(fitted["nu"], 2))                       # demonstration: 2.40 µs^-1

The fit converges with :math:`A_0 \approx 21.7\,\%` and

.. math::

   \nu \approx 2.40\;\mu\mathrm{s}^{-1} \quad (\text{reduced } \chi^2 \approx 0.94),

a clear sign the muon is hopping rapidly at 200 K. Releasing :math:`\Delta` lands
at :math:`\Delta \approx 0.31\;\mu\mathrm{s}^{-1}`,
:math:`\nu \approx 1.6\;\mu\mathrm{s}^{-1}` at the *same* :math:`\chi^2` — the
:math:`\Delta`–:math:`\nu` degeneracy that motivates holding :math:`\Delta`
fixed.

The hop-rate curve and the mobility minimum
-------------------------------------------

Select EMU runs 20886, 20887, and 20901–20917 and choose
``DynamicGaussianKT + Constant`` in **Fit → Batch**. In **Parameter
Classification**, set ``B_L`` to 0 G and mark it **Fixed**. Mark the
remaining parameters **Local** and use **Bounds** to enter their limits.

.. list-table::
   :header-rows: 1

   * - Parameter
     - Initial seed
     - Bounds
   * - ``A_1`` (%)
     - 20
     - 0 to 40
   * - ``Delta`` (μs⁻¹)
     - 0.38
     - 0.1 to 0.8
   * - ``nu`` (μs⁻¹)
     - 0.05
     - 0 to 20
   * - ``A_bg`` (%)
     - 0
     - −10 to 20

Under **Seeding**, choose **Chain from previous run** and click **Run
series** to fit in temperature order. Check the sensitivity to ``Delta``
using the fixed-width fit above.

Open **View → Show Fit Parameters** and plot ``ν (µs⁻¹)`` against
``𝑇 (K)``. On the rate card, use **Fit…** to fit ``Arrhenius + Constant``
over 90–200 K, with **Column (stabilised errors)** under **Errors**.
Read the activation energy from the fitted ``Ea`` parameter in meV.

.. figure:: /_generated/corpus_screenshots/corpus_cu_hop_rate_arrhenius.png
   :width: 90%
   :align: center
   :alt: The muon hop rate ν(T) in copper from ZF dynamic-KT fits, plotted on a
      log-y axis from 5 to 200 K. A point near 5 K sits elevated, the curve dips
      to a minimum around 60 K, then rises steeply, with an Arrhenius model fit
      overlaid on the 90–200 K branch.

   The :math:`\nu(T)` trend in the parameter-trending panel, with the **log**
   toggle on the :math:`\nu` axis enabled so the two-decade span reads in one
   frame. The rate falls from :math:`\approx 0.10` μs⁻¹ at ~5 K to a **minimum**
   of :math:`\approx 0.02` μs⁻¹ near 60 K — the mobility minimum — and then climbs
   steeply to :math:`\approx 2.3` μs⁻¹ at 200 K. The blue curve is the
   ``Arrhenius + Constant`` fit to the rates against temperature over
   90–200 K. Its fitted ``Ea`` is about 74 meV. The logarithmic y axis
   is for display.

Two regimes meet at the minimum. Above it, hopping is **thermally activated** —
the muon climbs over the site-to-site barrier, and the rate follows an Arrhenius
law :math:`\nu(T) = a\,e^{-E_a/k_B T} + c`. Below it, the rate turns *up* again
on cooling, as seen in the 5 K and 40 K comparison. The activation
energy depends on the lower bound of the fitted interval. Moving that
bound shifts the result by several meV. The WiMDA reference fit gives
about 62 meV over a slightly different window.

.. warning::

   **The low-temperature upturn is resolved but not fully mapped.** There is only
   one sub-40 K zero-field run per instrument (EMU ``20887`` at ~5 K) and no
   sub-kelvin data, so the mobility *minimum* is clear — the ~5 K rate
   (:math:`\approx 0.10` μs⁻¹) sits well above the ~60 K minimum
   (:math:`\approx 0.02` μs⁻¹) — but the full coherent-tunnelling upturn that
   Luke *et al.* traced below ~1 K is out of range. Read the low-T side as
   "minimum plus a single elevated point", not as a complete quantum-diffusion
   curve.

Cross-check: the transverse-field Abragam line shape
----------------------------------------------------

The same hop rate can be measured a second, independent way, in transverse
field. Applying a field perpendicular to the initial muon spin makes the muons
precess at their Larmor frequency :math:`f = (\gamma_\mu / 2\pi) B`
(:math:`\gamma_\mu / (2\pi) \approx` |muon_gamma_over_2pi_mhz_per_t_3dp| MHz T⁻¹); the nuclear-dipolar dephasing then shows up
as a *damping envelope* on the precession. As the muon starts to hop, that
envelope changes shape — Gaussian at low temperature where the field is static,
crossing over to exponential at high temperature as motion narrows it. The
**Abragam** relaxation function is exactly this Gaussian-to-exponential crossover
envelope, carrying the same :math:`\Delta` and :math:`\nu` as the Kubo–Toyabe
family. Building the model as the multiplicative composite
``Oscillatory × Abragam + Constant`` gives the assembled form

.. code-block:: text

   A(t): A_1*cos(2*pi*f*t + phi) * G_Abragam(Delta, nu) + A_bg

— a precession damped by the Abragam envelope, with a flat background. Asymmetry
de-duplicates the shared amplitude and baseline of the two multiplied
components, so the composite collapses to a single amplitude
:math:`A_1\cos(2\pi f t + \varphi)\,G_{\mathrm{Abragam}}(\Delta,\nu)` plus
``A_bg``.

.. figure:: /_generated/corpus_screenshots/corpus_cu_tf_abragam.png
   :width: 100%
   :align: center
   :alt: Abragam fit to the EMU 100 G transverse-field copper run 20885 at 100 K,
      showing about eight precession cycles over 0–6 μs under a decaying
      envelope, with the red fit overlay and Δ = 0.385 μs⁻¹, ν = 0.267 μs⁻¹ in
      the parameters table.

   The ``Oscillatory × Abragam + Constant`` fit to the EMU 100 G transverse-field
   run ``20885`` (100 K), framed to the first 6 μs so the ~1.4 MHz precession and
   its damping envelope are both resolved. The **PARAMETERS** table reports
   :math:`f = 1.395` MHz (near the expected Larmor frequency at 100 G),
   :math:`\varphi = 0.22` rad, a width :math:`\Delta = 0.385` μs⁻¹, and a hop
   rate :math:`\nu = 0.267` μs⁻¹. The **χ²ᵣ** indicator beside **Fit** shows
   1.12. The fitted width cross-checks the zero-field static width to within
   a few percent — the same nuclear-dipolar distribution, seen in a different
   geometry — and the transverse-field hop rate is consistent with the ZF
   dynamic-KT rate at the same temperature, the consistency the guide asks for.

Quadrupolar level-crossing resonance (QLCR)
-------------------------------------------

The longitudinal-field runs probe a different piece of physics entirely. The
positive muon distorts its interstitial cage and sets up an electric-field
gradient at the neighbouring Cu nuclei; those nuclei (spin :math:`I = 3/2`) carry
an electric quadrupole moment, so the field gradient splits their spin levels. In
an applied longitudinal field the muon Zeeman levels and these quadrupolar-split
nuclear levels shift at different rates, and at one particular field they
**cross**. The muon–nucleus dipolar coupling turns the crossing into an *avoided*
crossing: muon and nuclear spin become resonantly mixed, opening a fast
relaxation channel. The result is a **quadrupolar level-crossing resonance
(QLCR)** — a dip in the time-integrated muon asymmetry as the field is stepped
through the crossing.

Select runs 20888–20900 in the Data Browser and click **Integral scan**.
Set **Integration window** to 0.1–31.75 μs and click **Build Scan**.
Each point shows one run's integral asymmetry at its applied field.
Look for the minimum in that scan.

.. figure:: /_generated/corpus_screenshots/corpus_cu_qlcr_scan.png
   :width: 100%
   :align: center
   :alt: Integral-scan view of the EMU 40 K longitudinal-field copper runs
      20888–20900, plotting integral asymmetry against field from 40 to 120 G. A
      clear dip reaches its minimum near 78 G on a gently rising baseline, with
      the integration-window strip beneath and the Baseline/Peaks panel to the
      right.

   The QLCR field scan: the 13 EMU 40 K longitudinal-field runs ``20888``–
   ``20900`` reduced to one integral-asymmetry value each and plotted against the
   **B (G)** field axis in the **Integral scan** view. The scan dips to a clear
   minimum near **78 G** — the level-crossing field — on a gently rising
   baseline, the reason the **Baseline** model is set to **Linear**. The slim
   **Integration window** strip beneath the scan shows the 0.1–31.75 μs window
   over which each run was integrated, and the **Parameters** dock carries the
   **Baseline**, **Peaks** (**+ Gaussian** / **+ Lorentzian**), and **RF
   resonance (A_μ, A_p)** sections used to fit the dip. The densest sampling sits
   at 75–90 G, deliberately concentrated to pin the resonance field.

The Rigi school exercise asks for the resonance field to be
located from the dip. The dense 75–90 G sampling and the minimum near 78 G are
consistent with the known copper QLCR, first reported by Kreitzman *et al.*,
Phys. Rev. Lett. **56**, 181 (1986). The same resonance can also be extracted by
fitting a longitudinal-field relaxation function to each spectrum and plotting
the *rate* against field — where the integral dip becomes a rate peak — the
second method the guide names.

.. dropdown:: The level-crossing condition

   A level crossing occurs when the muon Zeeman splitting matches an energy gap
   of the coupled muon–nucleus system:

   .. math::

      \hbar\,\gamma_\mu B_{\mathrm{res}} \approx \Delta E_{\mu\text{-}N},

   where :math:`\Delta E_{\mu\text{-}N}` is set by the nuclear quadrupole
   coupling (the electric-field gradient the muon induces at the Cu site) and,
   more weakly, by the muon–nucleus dipolar interaction that mixes the states and
   gives the resonance its width. Because the gap is fixed by the local
   electronic and lattice environment, the resonance field :math:`B_{\mathrm{res}}`
   is a fingerprint of the muon site and its neighbours; its temperature and
   motional narrowing report on muon dynamics near the site. See
   :doc:`/reference/alc_mode` for the integral-asymmetry observable and the
   baseline/peak fitting workflow, and Kreitzman *et al.* for the
   copper-specific analysis.

Assumptions and limitations
---------------------------

- **Δ is anchored, not measured per run.** The dynamic-KT hop rate depends on
  holding :math:`\Delta` fixed at its static value; :math:`\Delta` and
  :math:`\nu` are degenerate in a single spectrum. The static width is taken from
  the low-temperature ZF fit (0.37–0.39 μs⁻¹), and the extracted :math:`\nu`
  inherits any error in that anchor. Above ~100 K a free-:math:`\Delta` fit
  drifts lower (motional narrowing), which is expected but also a reminder that
  the fixed value is an approximation there.

- **The activation energy is window-dependent.** :math:`E_a \approx 74` meV comes
  from an Arrhenius fit to the :math:`T \ge 90` K branch; a different low-T cut-off
  shifts it by several meV (WiMDA obtained ~62 meV over a nearby
  window). Quote it with the fit window, not as a hard number, and note the
  guide states no target value — :math:`E_a` is a deliverable.

- **The low-temperature quantum-diffusion branch is under-sampled.** With one
  sub-40 K ZF run and no sub-kelvin data, the mobility minimum resolves but the
  coherent-tunnelling upturn is not mapped. The 5 K point also carries a
  thermometer read-back ambiguity (set 1 K, read 5.8 K).

- **The QLCR resonance field is read off the scan, not fitted here.** The
  integral-counting dip locates the resonance near 78 G; a baseline-plus-peak fit
  (or the relaxation-rate method) would return a resonance field and width with
  uncertainties. The scan also rides a sloping baseline, so a **Linear**
  baseline must be fitted before the dip depth is meaningful.

- **ν units differ across conventions.** In Asymmetry's time-domain
  Kubo–Toyabe and Abragam components, :math:`\nu = 1/\tau_c` is an inverse
  correlation time in μs⁻¹ (whereas some literature labels the same numerical
  value "MHz" or defines a cyclic frequency differing by :math:`2\pi`, and the
  parameter-trending ``Redfield`` component uses cyclic MHz). Check the
  definition before comparing numbers across sources.

Cross-references
----------------

- :doc:`calibration_grouping_emu` — the EMU grouping profile and α calibration
  that front-ends every fit here.
- :ref:`fit-static-gkt-zf` — the static Gaussian Kubo–Toyabe reference, used to
  anchor :math:`\Delta`.
- :ref:`fit-dynamic-gaussian-kt` — the dynamic Gaussian Kubo–Toyabe reference and
  its motional-narrowing limit.
- :ref:`fit-abragam` — the Abragam relaxation reference, the transverse-field
  crossover envelope.
- :doc:`/reference/alc_mode` — the Integral scan (ALC) mode used for the QLCR
  field scan.
- :doc:`/reference/parameter_trending` — the trending panel, log axes, and the
  Arrhenius-on-a-plateau recipe used for :math:`\nu(T)`.
- :doc:`lf_decoupling_dynamics` — longitudinal-field decoupling worked on real
  Ca₃Co₂O₆ (HiFi) data with a static Re₆Zr (MuSR) contrast, covering the
  static-versus-dynamic Kubo–Toyabe formalism and Redfield linearisation.
- :doc:`global_fit_ionic_motion` — the same dynamic-relaxation trending workflow
  applied to Li⁺ ionic motion, via a global fit across fields.

.. rubric:: References

- R\. S. Hayano, Y. J. Uemura, J. Imazato, N. Nishida, T. Yamazaki, and R. Kubo,
  Phys. Rev. B **20**, 850 (1979) — the dynamic Kubo–Toyabe strong-collision
  theory used for the ZF hop-rate fits.
- R\. Kubo and T. Toyabe, in *Magnetic Resonance and Relaxation*, edited by
  R\. Blinc (North-Holland, Amsterdam, 1967), p. 810 — the original Kubo–Toyabe
  zero-field relaxation function.
- A\. Abragam, *The Principles of Nuclear Magnetism* (Clarendon Press,
  Oxford, 1961) — the Gaussian-to-exponential crossover envelope used on the
  transverse-field line shape.
- G\. M. Luke, J. H. Brewer, S. R. Kreitzman, D. R. Noakes, M. Celio, R. Kadono,
  and E. J. Ansaldo, Phys. Rev. B **43**, 3284 (1991) — muon diffusion and spin
  dynamics in copper, including the low-temperature quantum-diffusion upturn.
- S\. R. Kreitzman, J. H. Brewer, D. R. Harshman, R. Keitel, and D. Ll. Williams,
  Phys. Rev. Lett. **56**, 181 (1986) — the quadrupolar level-crossing resonance
  of the muon in copper.
- S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt, *Muon
  Spectroscopy: An Introduction* (Oxford University Press, Oxford, 2022), Ch. 5–6
  — Kubo–Toyabe relaxation, dynamics, and level-crossing resonance.
