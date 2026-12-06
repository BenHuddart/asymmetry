Angle-dependent Knight shift
============================

This chapter is a worked example of an angle-resolved Knight-shift
measurement: rotating a single crystal in a transverse field and following
the muon Knight shift :math:`K(\theta)` of each site as the orientation
changes. It is the most direct μSR route to the muon stopping site, because
the anisotropy of :math:`K(\theta)` is fixed by the dipolar coupling tensor
at the site (Amato & Morenzoni 2024, Ch. 5). The data here are synthetic, but
the workflow — per-orientation fitting, conversion to the Knight shift, and a
joint :math:`K(\theta)` fit through frequency crossings — is the same one
used on measured data. See :ref:`knight-shift` for the analysis controls.

Using your own measurements
---------------------------

This chapter illustrates the method with synthetic spectra. For a measured
angle scan, use transverse-field runs with known crystal orientations, a
reference frequency or field calibration, and consistent temperature and
instrument settings. Replace the example angles and component starting values
with your own. Check how components are identified through crossings before
interpreting a fitted tensor as evidence for a stopping site.

Physical motivation
-------------------

A muon in an applied field :math:`B` precesses at a frequency shifted from the
bare Larmor value by the local hyperfine field. The fractional shift is the
muon Knight shift,

.. math::

   K = \frac{\nu - \nu_{\mathrm{ref}}}{\nu_{\mathrm{ref}}},

the muon analogue of the NMR Knight shift (Knight 1949). It splits into an
isotropic contact term and a traceless dipolar term; for a crystal rotated
about a principal axis the latter carries the orientation dependence,

.. math::

   K(\theta) = K_{\mathrm{iso}} + K_{\mathrm{ax}}\,\frac{3\cos^2\theta - 1}{2}.

The contact part :math:`K_{\mathrm{iso}}` reports the local spin
susceptibility; the axial part :math:`K_{\mathrm{ax}}` and its sign report the
dipolar geometry, and so pin down where in the unit cell the muon sits. The
axial factor :math:`(3\cos^2\theta - 1)/2` vanishes at the magic angle
(:math:`\theta \approx 54.7^\circ`, and again at :math:`125.3^\circ`), where
every site shows only its contact shift — which is exactly where two sites'
branches can cross and their labels become ambiguous.

The data
--------

The preset contains 12 synthetic transverse-field runs at 2000 G, from
:math:`\theta = 0^\circ` to :math:`165^\circ` in :math:`15^\circ` steps.
Each run uses the ideal continuous forward/backward template with 1 ns bins
and an expected signal budget of 80 million muon decays before truncating the
time window. The Poisson seeds run from 73 to 84.

Both sites have the same contact shift (:math:`K_{\mathrm{iso}} = 0.40\%`)
and opposite axial shifts (:math:`K_{\mathrm{ax}} = \mp 0.30\%`). Their
frequencies cross between 45° and 60° and between 120° and 135°. The sites
have different amplitudes and exponential relaxation rates, which let the
time-domain fit keep the site labels through the crossings.

Walkthrough
-----------

#. **Generate and tag the orientations.** Choose **File → Simulate Preset →
   Generic — two-site Knight shift angle scan**. In the Data Browser, open
   the column header rail's **+** menu and choose **Angle (°)**. Double-click
   each cell in that column and enter the number of degrees from the run's
   title (0, 15, …, 165). Select all 12 runs, right-click and choose
   **Form Data Group**. Name it ``Two-site angle scan``.

#. **Fit the two frequencies at each orientation.** Keep **F-B asymmetry**
   with **Bunch:** set to 1. Right-click the group and choose **Fit this
   group…**. In **Batch**, click **Edit…**, then **Edit as text**. Replace
   the expression with ``Oscillatory * Exponential + Oscillatory * Exponential``
   and click **OK**. Set **Fit range** to 0–9 μs and **Seeding** to
   **Independent seeds**. Enable **Bounds** to show the **Min** and **Max**
   columns, then enter these values in the parameter table.

   .. list-table::
      :header-rows: 1

      * - Parameter
        - Seed
        - Type
        - Min
        - Max
      * - **A_1 (%)**
        - 16
        - **Fixed**
        -
        -
      * - **f_1 (MHz)**
        - 27.21
        - **Local**
        - 27
        - 27.5
      * - **φ_1 (rad)**
        - 0
        - **Fixed**
        -
        -
      * - **λ_2 (µs⁻¹)**
        - 0.03
        - **Fixed**
        -
        -
      * - **A_3 (%)**
        - 8
        - **Fixed**
        -
        -
      * - **f_3 (MHz)**
        - 27.22
        - **Local**
        - 27
        - 27.5
      * - **φ_3 (rad)**
        - 0
        - **Fixed**
        -
        -
      * - **λ_4 (µs⁻¹)**
        - 0.30
        - **Fixed**
        -
        -

   Click **Run series**. The same frequency seeds are used at every angle.
   The fit errors are conditional on the amplitudes, phases, and rates fixed
   to their preset values. On measured data those quantities must be
   calibrated or fitted, with their uncertainties accounted for.

#. **Convert to the Knight shift.** Right-click the group and choose
   **Show series from this group**. In **Fit Parameters**, set **x** to
   **Angle (°)**. Choose **Analysis → Knight shift analysis…**. In
   **Conversion**, select **Applied field (γ_µ·B)** and set **Unit** to
   **percent**. Each frequency becomes a branch in **Branches**. Use
   **Crossing markers** to see where the order of the two frequencies
   changes before fitting the angular model. Leave **Lorentz/demag correction**
   off for these simulated runs.

#. **Fit the angular dependence.** Under **Model fit**, choose
   **KnightAnisotropy** and click **Run joint K(θ) fit**. The fit assigns
   the two observations at each angle to separate curves and iterates
   between assignment and curve fitting. Each curve also has its own
   :math:`\theta_0`, the offset between the marked zero and the crystal's
   principal axis. For this scan the time-domain fits retain their site
   labels, so the angular fit keeps their assignments through both crossings.

#. **Publish or plan another measurement.** Click **Send K columns to trend
   table** to publish the converted shifts for plotting or export. To
   explore where another run would improve the fitted parameters, expand
   **Suggest next angle**, keep **Mode** on **Refine parameters** and
   **Target** on **All parameters (D-optimal)**, then click **Suggest**.
   The reference describes the other suggestion modes and the **Fold 180°**
   view for longer scans (:ref:`knight-shift`).

.. figure:: /_generated/screenshots/knight_shift_window.png
   :width: 100%
   :align: center
   :alt: The Knight shift analysis window with a completed joint fit to two
      frequency branches and a suggested next angle of 105°.

   The joint fit to the preset's 12 runs. **Branches** counts two flags in
   each of the two crossing intervals. The frequency gap changes sign, and
   following the nearest frequency across the interval would swap the
   component labels. **Model fit** shows the recovered shifts.
   **Suggest next angle** shows the **Refine parameters** suggestion and its
   utility band.

Reading the result
------------------

With **Scale errors by √χ²ᵣ** off, the joint fit gives
:math:`K_{\mathrm{iso}} = 0.39989(9)\%` and
:math:`K_{\mathrm{ax}} = -0.30000(14)\%` for the first site, and
:math:`K_{\mathrm{iso}} = 0.39984(46)\%` and
:math:`K_{\mathrm{ax}} = +0.29988(74)\%` for the second. The
quoted uncertainties are one standard error. The generating shifts are
within two standard errors of the recovered values. A plot ordered by
frequency alone would follow the upper and lower envelopes and exchange
sites at each crossing. The fitted curves keep the site identities, giving
opposite signs of the dipolar anisotropy.

For the absolute shift, note that the conversion by itself yields the directly
measured :math:`K_{\mathrm{exp}}`; recovering the intrinsic :math:`K_\mu` needs
enabling **Lorentz/demag correction** and supplying the sample geometry and
bulk susceptibility. For a rotating sample that is not itself spheroidal,
remember that the correction assumes a fixed demagnetisation factor :math:`N`
along the field — exact for a sphere, an approximation as the sample turns
otherwise. To turn a :math:`K`–:math:`\chi` pair into a hyperfine coupling, see
the Clogston–Jaccarino discussion at :ref:`knight-shift`.

See also
--------

- :ref:`knight-shift` — the full Knight-shift reference: the two references,
  component crossings, the joint fit, all three angular basis models
  (``KnightAnisotropy``, ``AngularCos2``, and ``AngularFourier2``), and
  *Suggest next angle*.
- :doc:`/reference/suggest_next_point` — the same Bayesian-experimental-design
  acquisition, for a scalar trend rather than a joint angular fit.
- :doc:`/reference/simulation` — the preset gallery and synthetic run settings.
- :doc:`temperature_scan_magnetism` — the companion trend workflow, fitting a
  power law to a frequency trend rather than an anisotropy to a shift.

.. rubric:: References

1. A\. Amato and E. Morenzoni, *Introduction to Muon Spin Spectroscopy:
   Applications to Solid State and Material Sciences*, Lecture Notes in Physics
   Vol. 961 (Springer, Cham, 2024).
2. W\. D. Knight, Phys. Rev. **76**, 1259 (1949).
