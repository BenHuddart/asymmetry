ALC field scan in TCNQ
======================

.. admonition:: Example data

   :ref:`Download the Rigi school data <rigi-school-data>` for the
   TCNQ and corannulene scans.

   Use a field-stepped series at a controlled temperature, with applied-field
   metadata and the calibration for your instrument. The TCNQ run numbers, field
   windows, and initial fit values below belong to the demonstration. Select your
   own scan, inspect its resonance and non-resonant regions, and choose the
   baseline windows and resonance model to match it.

Near an avoided level crossing (ALC), resonant spin relaxation between the
muon and a coupled electron or nuclear spin reduces the time-integral
asymmetry. Sweeping the longitudinal field maps that dip directly, and its
fitted centre gives the hyperfine coupling of the muoniated TCNQ radical and
its temperature dependence. The corannulene example uses the same observable
to distinguish four radical sites and follow their motional narrowing on
warming.

The **Integral scan** mode is Asymmetry's home for this analysis: it reduces
every run to one integral-asymmetry value and plots it against the swept field,
then lets you fit a baseline and resonance peaks to the resulting curve. For the
full feature reference — the differential view, project persistence, and the
scripting entry points — see :doc:`/reference/alc_mode`; this page is the
worked walkthrough on real data.

The runs
--------

The Rigi school *Chemistry → ALC resonance in TCNQ* set is a longitudinal-field study
of a muoniated TCNQ radical — the muonium adduct formed when muonium adds to
tetracyanoquinodimethane, an organic electron acceptor — measured on EMU at the
ISIS pulsed muon source. The muon is proposed to sit on the nitrogen of a cyano
group, and the object of the experiment is its hyperfine coupling and how motion
averages it.

The folder holds **128 EMU** ``.nxs`` **runs** (``emu00019485``–``emu00019612``).
The walkthrough uses four field scans, each **31 runs stepped from 2000 to
5000 G in 100 G steps**, at setpoint temperatures **350 / 100 / 50 / 10 K**. It
builds the 350 K scan first (runs ``19489``–``19519``), then
overlays all four. Each run's swept field is read from its metadata, so the Data
Browser resolves a **B (G)** column automatically and the scan's field axis needs
no hand entry.

.. note::

   The instrument stores the *setpoint* temperature; the cryostat drifts a
   little from it (the 350 K scan measures ≈ 338–343 K, and the first two 10 K
   runs are still settling at ≈ 10–11 K). Scans are labelled by setpoint
   throughout, with the measured temperature logged per run.

Building the integral scan
--------------------------

1. **Load the scan and select it.** Load runs 19489–19519 of the 350 K scan
   with **File → Load Run Range…** (:ref:`loading-a-run-range`). In the
   **Data Browser**, click the first run and Shift-click the last to select
   all 31. **Build Scan** uses the selected runs even when a **Batch** series
   is open.
2. **Enter the Integral scan representation.** Click **Integral scan** in the
   **Time domain** cluster of the main toolbar. The central plot area switches to
   the scan view; the fit dock's **ALC scan** tab shows the **Integral scan
   (ALC)** build panel, and its **Parameters** tab shows the **Baseline**,
   **Peaks**, and **RF resonance (A_µ, A_p)** sections.

   .. note::

      **Integral scan** is always available — the two-or-more-runs requirement
      is checked when you build the scan, not on the toolbar button.

3. **Set the integration window and build.** The **Integration window** is the
   time window each run's asymmetry is integrated over. Set it to
   0.105–31.75 μs for the 350 K example by dragging the shaded window or
   typing the limits into the spinboxes. Click **Build Scan** to display
   one point for each selected run. Choose **B (G)** in the **x:** selector
   to plot against the applied field.

.. figure:: /_generated/corpus_screenshots/corpus_tcnq_integral_scan.png
   :width: 100%
   :align: center
   :alt: The Integral scan view on the 350 K TCNQ scan: 31 EMU runs reduced to
      integral asymmetry versus longitudinal field, with a clear dip near 3100 G
      out of a flat ~25% baseline, the integration-window strip beneath, and the
      empty Baseline and Peaks panels awaiting input.

   The raw 350 K scan, freshly built. The 31 selected runs
   (``19489``–``19519``) have each been reduced to one integral-asymmetry value
   and plotted against **B (G)**: a flat ≈ 25% baseline off resonance collapses
   into a clean **D1 dip near 3100 G**. The provenance line reads *31 runs in
   scan* and the log confirms *Built integral scan 'Integral scan 1' (31
   points)*. The integration-window strip below shows this scan taken over the
   full good-time window (:math:`0.105 \le t \le 31.75` μs) of run ``19519``; the
   **Baseline** and **Peaks** panels on the right are still empty, because the
   scan is the model-free observable and the fitting comes next.

.. note::

   The integral here is the WiMDA **count integral** — forward and backward
   counts are summed over the window *before* the asymmetry ratio is formed, so
   the value is Poisson-weighted across the whole window and is invariant to the
   display bunching. The teaching guide reaches the same scan by setting a bunch
   factor of 500 (≈ 4 μs display bins); that is a WiMDA display convenience and
   does not change the summed-count integral.

Fitting the resonance
---------------------

With the scan built, the two-step ALC fit lives in the **Parameters** tab. A
resonance sits on a smoothly varying non-resonant background, so it is fitted in
two stages — subtract the baseline, then fit the peak on what remains.

1. **Fit a baseline.** In the **Baseline** section choose the **Model** —
   **Cubic** here, the curved WiMDA/Mantid ALC background a straight line cannot
   match — then press **+ region** twice and enter the two non-resonant windows
   that bracket the dip, ``2000``–``2600`` G and ``3400``–``5000`` G (type them,
   or drag the shaded region edges on the plot). Press **Fit baseline**.
2. **Fit the resonance peak.** In the **Peaks** section press **+ Lorentzian** to
   add a peak. Enter 3050 G for **B0 (G)**, 140 G for **B_wid (G)** and −5%
   for **Amp (%)**, then press **Fit peaks**. The 140 G seed is the Lorentzian
   half width at half maximum (HWHM). The plot overlays the sum of the baseline
   and peak, and the readout below the table gives the fitted resonance field,
   full width at half maximum (FWHM), and amplitude.

.. figure:: /_generated/corpus_screenshots/corpus_tcnq_alc_fit.png
   :width: 100%
   :align: center
   :alt: The converged Cubic-background plus Lorentzian ALC fit on the 350 K TCNQ
      scan. The red baseline tracks the two shaded non-resonant regions, the blue
      total fit traces the dip, a green dashed line marks the resonance centre at
      3104 G, and the readout reports B₀ = 3104 ± 0.89 G, FWHM = 325.2 ± 1.6 G,
      amp = -6.01 ± 0.03%.

   The converged fit. The **Cubic** baseline (red) is fitted over the two shaded
   non-resonant regions and the **Lorentzian** (blue total) traces the D1 dip.
   The green dashed line marks the fitted centre. The readout is
   ``Peak 1 (Lorentzian): B₀ = 3104 ± 0.89 G, FWHM = 325.2 ± 1.6 G, amp = -6.01 ± 0.03 %``.
   The Lorentzian slightly over-peaks the very bottom of the dip — the true line
   is a touch rounder — but the centre is pinned to better than a gauss, which is
   what the hyperfine coupling depends on.

.. note::

   The teaching guide names a *two*-Lorentzian model, but only a single genuine
   D1 resonance sits in this window; the second line is a template default and,
   left in, would be unconstrained. Fitting one Lorentzian is the physically
   correct choice and gives the well-determined centre above. A truly overlapping
   pair of resonances *does* need a joint fit — that case appears in the
   corannulene section below.

From resonance field to hyperfine coupling
------------------------------------------

The dip is the **D1** (:math:`\Delta M = \pm 1`) avoided-level crossing of the
muon–electron system. Its field is set by the muon hyperfine coupling
:math:`A_\mu` through

.. math::

   B_\mathrm{res} = \pi A_\mu\left(\frac{1}{\gamma_\mu} - \frac{1}{\gamma_e}\right)
   = \frac{A_\mu}{2}\left(\frac{1}{\gamma_\mu / 2\pi} - \frac{1}{\gamma_e / 2\pi}\right),

where :math:`\gamma_\mu` and :math:`\gamma_e` are the angular muon and electron
gyromagnetic ratios (and :math:`\gamma_\mu / (2\pi) \approx`
|muon_gamma_over_2pi_mhz_per_g_6dp| MHz G⁻¹, :math:`\gamma_e / (2\pi) \approx`
|electron_gamma_over_2pi_mhz_per_g_4dp| MHz G⁻¹ are the cyclic ratios).
Inverting it turns the fitted centre straight into the headline number: with
:math:`2\pi/\gamma_\mu - 2\pi/\gamma_e \approx` |alc_d1_g_per_mhz_2dp| G MHz⁻¹,

.. math::

   A_\mu\,[\mathrm{MHz}] \approx \frac{B_\mathrm{res}\,[\mathrm{G}]}{36.71},

so the 350 K resonance at :math:`B_\mathrm{res} = 3104` G gives

.. math::

   A_\mu \approx 84.6\;\mathrm{MHz}.

The guide sets the radical up to sit *near* :math:`A_\mu \approx 80` MHz — a
resonance near :math:`B_\mathrm{res} \approx 2937` G — and that is the value to
sanity-check against, the "expected neighbourhood" rather than an answer key. The
fitted 84.6 MHz is the deliverable: the precise coupling is read off the fit, and
it lands within a few percent of the nominal target, closing on it as the sample
cools (the 10 K scan gives 81.9 MHz).

.. dropdown:: Why the resonance sits at :math:`B_\mathrm{res} = \pi A_\mu(\gamma_\mu^{-1}-\gamma_e^{-1})`

   In a muoniated radical the muon (spin :math:`I_\mu`) and the unpaired electron
   (spin :math:`S`) are coupled by an isotropic hyperfine interaction
   :math:`A_\mu\,\mathbf{I}_\mu\!\cdot\!\mathbf{S}` (in cyclic frequency units,
   MHz), and both precess in the applied longitudinal field :math:`B`. At high
   field the good quantum numbers are the Zeeman projections :math:`m_\mu` and
   :math:`m_S`. The **D1** (:math:`\Delta M = \pm 1`) crossing occurs between the
   pure state :math:`|1\rangle = |\alpha_e\alpha_\mu\rangle` and the mixed
   Breit–Rabi state :math:`|2\rangle` (predominantly :math:`|\alpha_e\beta_\mu\rangle`
   at high field), which differ by a muon spin flip (:math:`\Delta m_\mu = \pm 1`,
   :math:`\Delta m_S = 0`).

   Setting the two exact Breit–Rabi energies equal,

   .. math::

      \frac{1}{2}\left(\frac{\gamma_e}{2\pi} - \frac{\gamma_\mu}{2\pi}\right)B_\mathrm{res}
      + \frac{A_\mu}{4}
      = -\frac{A_\mu}{4} + \frac{1}{2}\sqrt{A_\mu^2
        + \left(\frac{\gamma_e + \gamma_\mu}{2\pi}\right)^2 B_\mathrm{res}^2},

   squares and simplifies directly to the resonance condition above,
   :math:`B_\mathrm{res} = \pi A_\mu(\gamma_\mu^{-1} - \gamma_e^{-1})`. The
   isotropic (hyperfine) part of the coupling therefore fixes *where* the
   crossing is (hence :math:`A_\mu`), while the anisotropic (dipolar) part is
   what actually **mixes** the two levels — turns the true crossing into an
   *avoided* crossing — and so sets the *width* of the dip. That is why the same
   scan yields two physical numbers: the centre for :math:`A_\mu` and the width
   for the dipolar coupling :math:`D_\mu`, taken up next. For the D1 line with
   axial dipolar symmetry the guide relates the two by
   :math:`\mathrm{FWHM}\,[\mathrm{G}] \approx 68\,D_\mu\,[\mathrm{MHz}]`.

The temperature series: motional narrowing
------------------------------------------

Fit one scan at each setpoint to see how the resonance changes with
temperature. For each additional temperature, load and select its runs and press
**New Scan**, which copies the baseline regions and the peak. Enter the starting
values from above in the **Peaks** table again, then press **Fit baseline** and
**Fit peaks**. The project keeps every scan (see
:ref:`several scans in one project <alc-several-scans>`). Right-click a scan's
chip and choose **Rename…** to label it with its temperature.

.. list-table::
   :header-rows: 1

   * - Setpoint (K)
     - EMU runs, inclusive
   * - 350
     - 19489–19519
   * - 100
     - 19520–19550
   * - 50
     - 19582–19612
   * - 10
     - 19551–19581

**Shift+click** the other three chips to overlay the scans, then press **Trend
peaks** at the top of the **Parameters** tab. Next to **y**, choose **FWHM (G)**.

.. figure:: /_generated/corpus_screenshots/corpus_tcnq_temperature.png
   :width: 100%
   :align: center
   :alt: The four TCNQ ALC scans (350/100/50/10 K) overlaid in the Integral scan
      view, each with its fitted curve, beside the trend of the peak's
      FWHM against temperature. The 350 K dip is deepest and
      narrowest; the cold scans are shallow and broad.

   The four field scans with their fitted Lorentzian-plus-cubic curves, and the
   FWHM trend of ``Peak 1``. The D1 dip **deepens and narrows** from 2.2% and 431 G at
   10 K to 6.0% and 325 G at 350 K.
   A narrowing resonance with rising temperature is the signature of
   **motional averaging**: as molecular motion speeds up it averages the
   anisotropic (dipolar) part of the hyperfine tensor towards zero, so the line
   the muon sees narrows.

.. list-table:: Fitted D1 width in the **Trends** panel
   :header-rows: 1

   * - Temperature (K)
     - **FWHM (G)**
   * - 350
     - 325
   * - 100
     - 396
   * - 50
     - 448
   * - 10
     - 431

The width converts to the muon dipolar coupling through the guide's D1 relation,
:math:`D_\mu\,[\mathrm{MHz}] = \mathrm{FWHM}\,[\mathrm{G}]/68`. Trending
:math:`A_\mu(T)` and :math:`D_\mu(T)` together is the hyperfine deliverable of
the whole experiment.

Download the :download:`ALC example script <alc_scan_examples.py>` to make the
conversion, and run it with the directory containing the TCNQ ``emu000*.nxs``
files. It uses Asymmetry's NeXus loaders and Matplotlib. See
:doc:`/getting_started/installation` for the GUI and file-format extras,
including HDF4 for the older HiFi files.

.. code-block:: bash

   python alc_scan_examples.py tcnq path/to/tcnq/Data

The script repeats the four fits with the baseline regions and starting values
above, integrating each run over its full good-time interval, and prints each
setpoint's centre, FWHM, depth and derived couplings. The figure below
corresponds to ``alc-figures/tcnq_couplings.png``. Pass ``--output DIRECTORY`` to
choose another folder.

.. figure:: /_generated/corpus_screenshots/corpus_tcnq_dmu_trend.png
   :width: 90%
   :align: center
   :alt: Two stacked panels versus temperature on a log axis. Top: the muon
      hyperfine coupling A_μ rises from 81.9 MHz at 10 K to 84.6 MHz at 350 K,
      just above a dashed 80 MHz target line. Bottom: the dipolar coupling
      D_μ = FWHM/68 falls from about 6.3 MHz at 10 K to 4.8 MHz at 350 K.

   The script plots the hyperfine parameters against the four setpoints.
   The muon coupling :math:`A_\mu(T)` (top) stays close to the ≈ 80 MHz
   target across the whole range, edging up from 81.9 MHz at 10 K to 84.6 MHz
   at 350 K. The dipolar coupling :math:`D_\mu(T)` (bottom) **falls as the sample warms**, from
   ≈ 6.3 MHz cold to 4.8 MHz at 350 K — the dipolar tensor being motionally
   averaged as molecular motion grows, the answer to the guide's question about
   what dynamics the radical undergoes. The trend is cleanest above 50 K; the
   10 K point breaks strict monotonicity, consistent with its first runs still
   settling in temperature.

Advanced: a four-resonance μLCR spectrum
----------------------------------------

Which corannulene resonances narrow as the molecules start to rotate?
First separate the four dips from the field-dependent background in the
40 K scan, then compare their line shapes after warming. The Rigi school archive contains the runs analysed by Gaboardi
*et al.*, *Carbon* **155**, 432 (2019). Corannulene, C₂₀H₁₀, is a cup-shaped polycyclic
aromatic hydrocarbon — roughly one third of a C₆₀ ball — that chemisorbs muonium
to form **four** long-lived muoniated-radical adducts, R1–R4, each with its own
muon hyperfine coupling and so its own μLCR resonance.

The wide corannulene field scan
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The measurement is a **μLCR** (muon level-crossing resonance) field scan on the
HiFi spectrometer, run at two temperatures whose measured sample values are the
paper's **40 K** (setpoint 50 K) and **410 K** (setpoint 420 K). The 40 K wide
scan contains **158 runs stepped from 0.5 to 3.0 T**. Load runs 118259–118416
with **File → Load Run Range…** (:ref:`loading-a-run-range`). Select them
in the **Data Browser** and switch to **Integral scan**.
Keep the default **Integration window** covering the full good-bin interval
(displayed as approximately 0.096–32.736 μs). Click **Build Scan** and plot
against **B (G)**. The corannulene script commands use period 1,
each run's full good-bin interval, and the loader's calibration of
:math:`\alpha = 1` for these files.

.. figure:: /_generated/corpus_screenshots/corpus_corannulene_ulcr_scan.png
   :width: 100%
   :align: center
   :alt: The Integral scan view on the 158-run 40 K corannulene μLCR scan,
      spanning 5000 to 30000 G. Four resonance dips sit on a broad
      repolarisation background that climbs towards high field.

   The 40 K corannulene scan in the Integral scan view: 158 HiFi runs
   (``118259``–``118416``) reduced to integral asymmetry against longitudinal
   field over 0.5–3.0 T. The broad longitudinal-field *repolarisation* envelope
   of muonium climbs towards high field. Four resonance dips sit on this
   envelope, with **R4** near 7000 G, the strong **R3** near 15300 G (1.53 T),
   **R2** near 18000 G, and **R1** near 24400 G. This example uses a **Quartic**
   baseline to model the curved off-resonance signal.

Four resonances, four hyperfine couplings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Subtracting the repolarisation background and fitting the four :math:`\Delta M =
\pm 1` dips turns the spectrum into four hyperfine couplings. Each fitted
resonance field inverts through the same relation as before,
:math:`A_\mu\,[\mathrm{MHz}] = B_\mathrm{r}\,[\mathrm{G}]/36.713`.

On the full 40 K scan, choose **Quartic** under **Baseline**, use
**+ region** four times, and enter 5000–6200, 9000–13500, 20200–22800,
and 26500–30000 G. Click **Fit baseline**.

The example script makes three fits to the baseline-subtracted scan for
the figure. It fits the outer lines R4 and R1 in their own field windows.
The overlapping R3 and R2 wings form a shoulder, so the script fits both
Gaussians in one minimisation over 13000–20000 G. The table gives the starting
values, with Gaussian width expressed as the standard deviation.

.. list-table::
   :header-rows: 1

   * - Line
     - Fit window (G)
     - **B0 (G)**
     - **B_wid (G)**
     - **Amp (%)**
   * - R4
     - 6000–9000
     - 7000
     - 500
     - −0.5
   * - R3
     - 13000–20000 (joint)
     - 15300
     - 600
     - −1.8
   * - R2
     - 13000–20000 (joint)
     - 18000
     - 800
     - −0.8
   * - R1
     - 22800–26500
     - 24400
     - 1000
     - −0.8

To explore the doublet in the GUI, add two components with **+ Gaussian**
under **Peaks**, enter the R3 and R2 starts, and click **Fit peaks**. This
fits both peaks over the full active scan. To reproduce the three windowed
fits in the figure, point the script at the directory containing the
corannulene ``HIFI00*.nxs`` files from the
Rigi school archive or the `ISIS data record <https://doi.org/10.5286/ISIS.E.86390140>`__.

.. code-block:: bash

   python alc_scan_examples.py corannulene-resonances path/to/corannulene/data

The script treats the fitted quartic as fixed during the peak fits and
weights the fits using the original counting errors. It prints the fitted
fields and couplings and saves their summed Gaussian curve in
``alc-figures/corannulene_resonances.png``.
The comparison uses the uncertainties in the paper's Table 1.

.. figure:: /_generated/corpus_screenshots/corpus_corannulene_resonance_fit.png
   :width: 100%
   :align: center
   :alt: The background-subtracted 40 K corannulene spectrum with four Gaussian
      resonance dips fitted. Marked resonance fields give A_μ = 190, 418, 485,
      667 MHz for R4/R3/R2/R1, each annotated against the paper's 192, 419, 484,
      665 MHz.

   The background-subtracted 40 K spectrum (Δα) with the four
   :math:`\Delta M = \pm 1` resonances fitted as Gaussian lines. Reading the
   coupling off each fitted centre gives :math:`A_\mu = 190 / 418 / 485 / 667`
   MHz for R4 / R3 / R2 / R1 — set against the paper's Table 1 values of
   192(11) / 419(10) / 484(20) / 665(15) MHz, **every one lands inside the
   published 1σ uncertainty**.

Molecular dynamics: what warming does to the lines
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use runs ``118259``–``118416`` at 40 K and
``118417``–``118515`` at 410 K for the wide-field comparison. Build the
second with **New Scan** and **Shift+click** the first one's chip to overlay the
two as measured. To overlay the baseline-subtracted traces with an offset, run
the script on the same HiFi files.

.. code-block:: bash

   python alc_scan_examples.py corannulene-overlay path/to/corannulene/data

The script crops both scans to their common field range of 5000–24600 G
before fitting. The 40 K quartic uses the first three of the four regions
listed above. The 410 K quartic uses 5000–6200, 9000–13500, and
20000–22600 G. It subtracts each baseline and offsets the 40 K curve up by
2.4 percentage points for display. The output is
``alc-figures/corannulene_overlay.png``.

.. figure:: /_generated/corpus_screenshots/corpus_corannulene_temperature.png
   :width: 100%
   :align: center
   :alt: The 40 K and 410 K corannulene μLCR scans overlaid with a vertical
      offset. At 410 K the low-field R4 and R3 dips narrow into sharp needles
      while the higher-field R1 all but vanishes and R2 weakens.

   The 40 K (blue, offset up) and 410 K (vermillion) scans overlaid, in the
   style of the paper's Fig. 4. On warming, the two low-field lines **R4**
   (0.7 T) and **R3** (≈ 1.5 T) narrow into sharp needles — R4's width drops by
   roughly a factor of four — while the higher-field **R1** (2.44 T) all but
   vanishes and **R2** weakens and broadens. The narrowing is the signature of
   **fast molecular rotation** switching on (a pre-melting state): rotation about
   the five-fold symmetry axis averages the dipolar tensor of the sites whose
   coupling lies along it, sharpening R3 and R4, while the less favourably
   oriented R1/R2 sites broaden instead.

Half recovery in the low-field scans
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To inspect the low-field points, open one project tab per temperature
with **File → New Project**. In each tab, load and select the corresponding
block in the **Data Browser** and switch to **Integral scan**. Keep the
default **Integration window** covering the full HiFi good-bin interval
(displayed as approximately 0.096–32.736 μs). Click **Build Scan** and plot
against **B (G)**. Use runs
``118242``–``118259`` at 40 K and ``118204``–``118221`` at
410 K, both covering 0–5000 G. Click **Data table…** to inspect the run
number, field, integral asymmetry, and counting error in **ALC scan data**.

Compute half recovery from the full-precision count integrals by running
the example script on the same HiFi files. It selects just the low-field
blocks, uses the default grouping and calibration and each run's full
good-bin interval, and writes ``alc-figures/corannulene_recovery.png``.

.. code-block:: bash

   python alc_scan_examples.py corannulene-recovery path/to/corannulene/data

Each point is the integral asymmetry :math:`A(B)` at longitudinal field
:math:`B`. As the field decouples the muon and electron spins, more of the
muon polarisation is recovered.

The figure script averages the integral asymmetry over 0–3 G for the low-field
reference :math:`A_\mathrm{low}` and over 1000–2500 G for the high-field
reference :math:`A_\mathrm{high}`, using each scan's own measurements. The
high-field interval samples the shoulder near the top of the recovery. The
integral asymmetry falls at 3500 and 5000 G in both scans. The script plots
the normalised recovery

.. math::

   R(B) = \frac{A(B)-A_\mathrm{low}}{A_\mathrm{high}-A_\mathrm{low}}.

To find :math:`B_{1/2}`, the script interpolates linearly in field between
the two adjacent measurements that bracket :math:`R(B)=0.5` on the rise
(54–100 G at 40 K and 180–300 G at 410 K). With the low-field mean fixed,
using the 1000, 1800, and 2500 G measurements in turn as the high-field
reference gives a span of about 4 G at 40 K and 25 G at 410 K. For the
counting-only check, the script draws 10,000 replicas per temperature with a
NumPy random generator seeded with 777. Each replica adds independent Gaussian
noise with the per-point counting errors as standard deviations and recomputes
both reference means. The central 68% interval has a half-width of about
1 G at 40 K and 2 G at 410 K.

.. figure:: /_generated/corpus_screenshots/corpus_corannulene_repolarisation.png
   :width: 90%
   :align: center
   :alt: Normalised integral asymmetry at 40 K and 410 K on a logarithmic field
      axis. A horizontal line at 0.5 marks half recovery. Vertical lines mark
      about 100 G at 40 K and 220 G at 410 K. Both curves decline beyond the
      high-field shoulder.

   Half of the rise between the reference levels is reached at about **100 G
   at 40 K** and **220 G at 410 K**. The zero-field measurement contributes
   to the low-field reference and is omitted from the logarithmic axis.

Rescaling assigns the same unit height and midpoint to steps of the same
shape even when their original heights differ. Estimating the absolute
muonium fraction requires an independently calibrated full-polarisation
sample asymmetry, corrections for detector balance and background, and a
model of how much polarisation the muonium component recovers between the
reference fields. The four hyperfine couplings come from the fitted resonance
centres in the wide-field scan above.

Assumptions and limitations
---------------------------

- **The fitted coupling is the deliverable, not the nominal target.** The TCNQ
  guide's ≈ 80 MHz (≈ 2937 G) is the expected neighbourhood the radical is set up
  to occupy; the precise :math:`A_\mu` is read off the fitted resonance centre.
  The fitted 82–85 MHz across the four scans is a legitimate result, not a miss.

- **The number of genuine resonances is a physics judgement.** A template may
  name more lines than the data support (TCNQ's "two Lorentzians"), or fewer than
  overlap demands (corannulene's merged R2/R3). Fit the resonances the data
  actually resolve, and fit overlapping ones jointly.

- **The baseline model is a choice.** A curved non-resonant background needs a
  polynomial baseline (Cubic for TCNQ, Quartic for the steep corannulene
  repolarisation envelope); too low an order leaves residual curvature under the
  peaks, and too high an order can overshoot between resonances. The four
  corannulene dip positions are robust to a small over-shoot of the Quartic
  between R1 and R2, but a precise depth or area would not be.

- **Resonance amplitudes.** The corannulene paper plots the μLCR spectra in
  arbitrary units with the two temperatures offset. Compare the fitted
  centres and the changes in linewidth across temperatures.

- **Field geometry labelling.** These scans are longitudinal-field sweeps, though
  the corannulene NeXus metadata mislabels the field state; the applied-field
  *magnitude* used for the scan axis is reliable.

Cross-references
----------------

- :doc:`/reference/alc_mode` — full Integral scan (ALC) reference: the baseline
  and peak fitters, the differential **dA/dB** view, the RF-resonance
  (Green − Red) observable, the multi-resonance fitting API, and project
  persistence.
- :doc:`calibration_grouping_emu` — the grouping and :math:`\alpha` setup shared
  by every run in a scan.
- :doc:`/reference/parameter_trending` — the complementary route for a smooth
  repolarisation curve, fitting a ``MuRepolarisation`` model for the hyperfine
  constant directly.
- :doc:`/reference/composite_models` — building the composite Gaussian /
  Lorentzian-plus-polynomial models a multi-resonance scan is fitted with.

.. rubric:: References

- M\. Gaboardi, F. L. Pratt, C. Milanese, J. Taylor, J. Siegel, and
  F\. Fernandez-Alonso, Carbon **155**, 432 (2019) — the study of corannulene's
  four muoniated-radical hyperfine couplings and their motional narrowing.
  `DOI <https://doi.org/10.1016/j.carbon.2019.08.087>`__.
- F\. L. Pratt *et al.*, Magn. Reson. Chem. **38**, S27 (2000) — muonium addition
  to TCNQ and the muoniated radical.
- R\. M. Macrae, Magn. Reson. Chem. **38**, S33 (2000) — the *ab initio*
  assignment of the muon addition site on TCNQ.
- E\. Roduner, Chem. Soc. Rev. **22**, 337 (1993) — the ALC-μSR technique and the
  D1 resonance condition.
- F\. L. Pratt, Physica B **289–290**, 710 (2000) — WiMDA, whose count-integral
  ALC the Integral scan mode follows.
- S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt, *Muon
  Spectroscopy: An Introduction* (Oxford University Press, Oxford, 2022), Ch. 6 —
  muonium, radicals, and avoided-level-crossing spectroscopy.
