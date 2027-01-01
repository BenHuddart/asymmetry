Photo-μSR in silicon: carrier recombination from period-mode runs
=================================================================

.. admonition:: Example data

   :ref:`Download the Rigi school data <rigi-school-data>` for the
   two-period HiFi silicon runs. The school guide supplies the injected
   densities and laser delays. For another experiment, use its period labels,
   timing log and density calibration.

In photoexcited μSR, a synchronised laser pulse injects electron–hole pairs
into a semiconductor, and spin-exchange scattering with those excess carriers
relaxes the bound electron of muonium. At fixed field and temperature,
calibrating the illuminated relaxation rate :math:`\lambda` against the
injected carrier density :math:`\Delta n` turns a laser-to-muon delay scan into
a direct measurement of the carrier recombination lifetime in intrinsic
silicon.

The school runs
---------------

Runs 103277–103299 were taken on HiFi under ISIS proposal RB1520457.
The recombination data are from an intrinsic silicon wafer at 291 K in a
longitudinal field of 100 G (10 mT). Yokoyama *et al.* report this experiment
in `Phys. Rev. Lett. 119, 226601 <https://doi.org/10.1103/PhysRevLett.119.226601>`__.

- Runs 103277–103286 form the injection calibration. The school run table
  gives :math:`\Delta n` from :math:`8.9 \times 10^{13}` to
  :math:`9.3 \times 10^{12}\;\mathrm{cm^{-3}}` at a fixed, near-coincident
  laser and muon arrival.
- Runs 103287–103298 form the delay scan. At fixed injection, the muons probe
  the remaining carriers :math:`\Delta T = 0.1` to 70 μs after the laser pulse.
- Run 103299 is a transverse-field detector-balance run at 20 G. The figures
  use the file grouping, timing and good bins with detector balance
  :math:`\alpha_{\mathrm{det}} = 1`. Use the transverse-field calibration
  workflow in :doc:`calibration_grouping_emu` to estimate detector balance
  for your own analysis. Its uncertainty is outside the fit errors reported here.

The NeXus field-state tag for run 103277 reads ``TF``, so Asymmetry displays
a transverse-grouping advisory. The school guide and Yokoyama *et al.* give
the 100 G measurements as longitudinal. Keep the file's forward–backward
grouping for these fits.

The calibration densities are supplied by the school guide. In the paper they
come from an optical estimate based on absorption of the 1064 nm light in the
wafer and the carrier density at its centre. Laser pulse energy controls the
injection. The school table gives densities in :math:`\mathrm{cm^{-3}}`, with
no per-run density or timing error estimates.

Select the laser periods
------------------------

The 25 Hz laser illuminates the sample on alternating muon pulses. The HiFi
acquisition stores the illuminated and dark histograms as two periods in each
NeXus file.

The school NeXus files use HDF4. For the GUI and the script replay, install
``asymmetry[gui,hdf4]`` in the Python environment you will use. The
:doc:`installation guide </getting_started/installation>` describes the
platform-specific HDF4 dependencies.

Open ``HIFI00103277.nxs`` with **File → Open Data File(s)…**, select the run
in the Data Browser, and click **Grouping** on the main toolbar. The run
loads with **Red** selected by default. Use the **Periods** shortcut at the
bottom of **Grouping and timing** if **RG Mode** is below view. In the
**RG Mode** row, select **Green** for the laser-OFF period and click
**Apply**. Reopen **Grouping**, select **Red** in the same row, and click
**Apply** to inspect the laser-ON period. Check the period assignment against
the experiment log. With these data, period 1 (**Red**) shows the stronger
early-time relaxation and period 2 (**Green**) gives the dark spectrum.
The fits below use the individually reduced period spectra.

.. figure:: /_generated/corpus_screenshots/corpus_si_grouping_rg.png
   :alt: The Grouping dialog for HiFi run 103277 showing Red, Green, G minus R
         and G plus R in the RG Mode row.
   :width: 100%

   **Grouping** on run 103277. The **RG Mode** row selects which period
   enters the reduction. **G minus R** subtracts the independently reduced
   asymmetries. **G plus R** pools their counts before computing asymmetry.
   See :ref:`selecting-periods` for the reduction conventions.

To inspect both periods in a script, use :func:`~asymmetry.core.io.periods.select_period`.
Both returned datasets retain the file timing and the corresponding period's
good-frame normaliser and dead-time information.

.. code-block:: python

   from asymmetry.core.io import load, select_period

   run = load("HIFI00103277.nxs")
   light_on = select_period(run, "red")
   light_off = select_period(run, "green")

**RG Mode** switches the reduction of the selected run in place. To see both
periods on a common time axis, right-click run 103277 in the Data Browser,
choose **Select Both Periods**, and tick **Overlay** in the plot toolbar. The
run expands into the rows ``103277/1`` (**Red**) and ``103277/2`` (**Green**),
which a saved project reopens on the same periods. The
:ref:`script replay <silicon-script-replay>` with ``--data-dir`` and ``--plots``
writes the same comparison to ``silicon-periods.png``.

.. figure:: /_generated/corpus_screenshots/corpus_si_on_off_overlay.png
   :alt: The Red and Green rows of run 103277 selected in the Data Browser and
         overlaid on the main plot. The laser-ON trace relaxes more rapidly.
   :width: 100%

   The separately reduced **Red** (filled) and **Green** (open) periods of run
   103277. The illuminated relaxation rate is the measured observable for this
   walkthrough.

Fit the dark amplitude, then the illuminated rates
--------------------------------------------------

The muon’s initial asymmetry is set by the sample, the detectors and their
balance, which stay the same throughout the scan. All 22 dark periods can
therefore share one amplitude. Two **Batch** fits use this: the first finds the
shared dark amplitude, and the second holds it while fitting each illuminated
rate.

#. Open runs 103277–103298 with **File → Open Data File(s)…**, and leave out
   the calibration run 103299. Set **BUNCH** to 1 on the main toolbar.
#. Right-click a run in the Data Browser and choose **Select Green in All
   Runs**.
#. Open **Analysis → Fit** and choose **Batch**. In **Model**, click
   **Edit… → Edit as text**, replace the whole expression with
   ``Exponential``, and click **Apply** and then **OK**. Set **Fit range** to
   0–1 μs.
#. This model is :math:`A(t)=A_1 e^{-\lambda t}`. In **Parameter
   Classification**, set :math:`A_1` to **Global** and leave :math:`\lambda`
   as **Local**. Click **Run series**. When the fit finishes, the
   **Parameters** tab comes to the front. Click the **Fit** tab to return to
   **Batch**, where the **Value** column now shows the fitted amplitude.
#. Right-click a run again and choose **Select Red in All Runs**. In the hint
   above the model, click **New series from selection**. The new series keeps
   the model, the fit range and the fitted amplitude.
#. Set :math:`A_1` to **Fixed** and click **Run series**.

The second series holds the 22 illuminated rates, which the **Parameters** tab
plots against run number.

.. figure:: /_generated/corpus_screenshots/corpus_si_lambda_fit.png
   :alt: The Red period of run 103277 with its fitted exponential over the
         first microsecond, beside the illuminated rates of all 22 runs.
   :width: 100%

   The Red series, with run 103277 on the main plot and the illuminated rate
   of every run in **Fit Parameters**. The shared dark amplitude is
   :math:`15.53 \pm 0.04\%`, and run 103277 has an illuminated rate of
   :math:`1.268 \pm 0.021\;\mathrm{\mu s^{-1}}`. The file's good bins in
   the nominal 0–1 μs window span approximately 0.108–0.988 μs. The
   illuminated exponential has :math:`\chi^2/\nu \approx 2.66`. Departures
   from the exponential are outside the formal rate error.

Check that one amplitude describes the dark periods before sharing it. Fitted
separately, they give amplitudes of 15.0–15.9%, each with a standard error of
about 0.18%. Their scatter about the shared value has
:math:`\chi^2/\nu \approx 1.28`, which is consistent with a constant
amplitude. If the amplitude drifts in your own data, for example because the
sample or the detector balance changed, fit each group of like runs
separately.

The rate errors come from the illuminated fits alone, with the amplitude held.
The amplitude error is common to every run: moving :math:`A_1` by one standard
error moves the rate of run 103277 by about
:math:`0.005\;\mathrm{\mu s^{-1}}` and the final lifetime by less than
0.01 μs. An amplitude taken from a single dark period would instead add an
independent error of about :math:`0.024\;\mathrm{\mu s^{-1}}` to that rate,
as large as its quoted error. Any error in detector balance is also outside
these errors.

The method assumes that illumination leaves the initial amplitude unchanged.
Leave the Red periods out of the shared amplitude: a single exponential
describes the strongly illuminated data poorly, and fitting run 103277’s Red
period with a free amplitude gives :math:`13.8 \pm 0.3\%`, well below the
dark value.

The paper also fits the first microsecond. A single rate in that window
approximates the carrier density as constant. A lifetime of about 10 μs
implies about a 9% density drop over 1 μs, so the fit yields an effective
early-time rate.
The rate can also approach the dark relaxation when the carrier density is low.

Fit and invert the rate calibration
------------------------------------

The script pairs each calibration rate with the corresponding school
injection density and plots
:math:`x=\Delta n/\Delta n_0`, where
:math:`\Delta n_0=8.9 \times 10^{13}\;\mathrm{cm^{-3}}` is a fixed
reference density. Fit **PowerLaw** :math:`\lambda=a x^n+c`, with
:math:`c=0` fixed as in Yokoyama *et al.*, Fig. 1(d). Weight each rate
by its supplied standard error in :math:`\mathrm{\mu s^{-1}}`. The script
writes the curve and data to ``silicon-calibration.png``, with log axes for
display.

.. figure:: /_generated/corpus_screenshots/corpus_si_lambda_vs_dn.png
   :alt: Illuminated relaxation rate versus normalised injected density on
         log axes, with the weighted zero-offset power law and rate errors.
   :width: 100%

   The calibration gives :math:`a=1.322\;\mathrm{\mu s^{-1}}` and
   :math:`n=0.682`. The paper reports :math:`\beta=1.46(4)\;\mathrm{\mu s^{-1}}`
   and :math:`\alpha=0.68(4)` in its notation. The vertical bars come from
   the fixed-amplitude rate fits. The injected-density errors are unavailable.
   The reduced :math:`\chi^2` is 1.94, indicating some scatter beyond these
   rate errors under the power law.

Use the fitted :math:`a`, :math:`n` and :math:`c` to invert each delay rate.
Propagation of its rate standard error :math:`\sigma_\lambda`, with the
calibration held fixed, gives

.. math::

   \Delta n = \Delta n_0 \left(\frac{\lambda-c}{a}\right)^{1/n},
   \qquad
   \sigma_{\Delta n\mid a,n,c}
     = \frac{\Delta n}{n(\lambda-c)}\,\sigma_\lambda.

This inversion requires :math:`\lambda > c`. A positive inferred density can
still fall outside the supported calibration range. Long delays bring the
illuminated rate close to the dark rate, where extrapolating the zero-offset
curve also maps dark relaxation to a positive density.

Inspect the inversion in Fit Parameters
----------------------------------------

Open **View → Show Fit Parameters** (or **Analysis → Fit Parameters**) and
select the Red series. In the Data Browser, choose **+ Column → Custom column…** and
enter a name such as ``Laser delay (µs)`` in **Column name:**. Click **OK**.
Double-click the cells of runs ``103287`` to ``103298`` to enter each delay in
μs from the school table. Their Red and Green rows take the same values. Leave
the calibration runs blank.
Select the new column in the **x** picker and show the :math:`\lambda` card.

On the :math:`\lambda` card, choose **ƒ → Custom…**. Copy the expression
from the **Custom Y transform** line printed by the
:ref:`script replay <silicon-script-replay>`. In **Custom Y transform**,
paste it into **Expression in x:** and click **OK**. Here ``x`` in the
expression means the original rate.
The custom column places each run at its laser delay. The transformed card
values and bars should agree with the script's delay table in units of
:math:`10^{13}\;\mathrm{cm^{-3}}`, with the errors propagated at fixed
calibration.

Fit the carrier lifetime
------------------------

Fit **ExponentialDecay** with :math:`c=0` fixed to the inferred densities
over 0.1–20 μs. The model
:math:`\Delta n(\Delta T)=\Delta n(0)e^{-\Delta T/\tau}` gives the carrier
lifetime :math:`\tau`. These six points lie within the range of
calibration densities. All points from 25 μs onward fall below that range and
are displayed as extrapolations outside the fit. At 70 μs the illuminated rate
is about 0.072 μs⁻¹ and the dark rate is about 0.086 μs⁻¹.

.. figure:: /_generated/corpus_screenshots/corpus_si_tau_decay.png
   :alt: Inferred excess carrier density in units of 10¹³ per cubic centimetre
         versus laser delay in microseconds. The exponential curve fits the
         first six points through 20 microseconds.
   :width: 100%

   The script writes all twelve delay points to ``silicon-decay.png``.
   The bars propagate each illuminated rate error with the calibration
   held fixed. The curve through 20 μs gives :math:`\tau=10.78\;\mathrm{\mu s}`
   and :math:`\Delta n(0)=9.48 \times 10^{13}\;\mathrm{cm^{-3}}`.
   The fit curve stops at 20 μs, before the late-delay extrapolations.

The script uses the same weighting as **Column (stabilised errors)** in
**Fit Parameters**. This raises small input errors to half the median of
the included errors for weighting. The plotted bars show the supplied
standard errors. The rate-only lifetime standard error is 0.22 μs.
With the stabilised weights, the sum of squared weighted residuals
per degree of freedom is 4.2.

All delay points share the same calibration. To estimate its effect on the
lifetime, shift the prefactor :math:`a` and exponent :math:`n` together by
one standard deviation in both directions along each principal direction of
their fitted covariance, in coordinate order :math:`(a,n)`. Invert all rates
and refit :math:`\tau` after each shift. Half of each paired difference,
combined in quadrature, gives a separate calibration sensitivity of 0.18 μs.
This calculation keeps the offset fixed and treats the nominal injection
densities as given.

Fitting only 3–20 μs gives 10.11 μs, a change of about 0.7 μs when the first point
is omitted. The main estimate is 0.3 μs below the paper's
:math:`11.1(9)\;\mathrm{\mu s}` in Fig. 1(e). The endpoint sensitivity,
short-window approximation, shared dark amplitude and unavailable injection
errors limit the precision of that comparison.

.. _silicon-script-replay:

Replay from the NeXus files or exported rates
---------------------------------------------

Download :download:`silicon_lifetime.py <silicon_lifetime.py>` and run it with
the ``asymmetry[gui,hdf4]`` installation above. The ``gui`` extra supplies
Matplotlib for ``--plots``. Pass the directory containing
``HIFI00103277.nxs`` through ``HIFI00103298.nxs``.

.. code-block:: console

   python silicon_lifetime.py school-rates.tsv --data-dir "path/to/Data" --plots silicon-figures

The script loads both periods of every run and fits the Green periods together
over 0–1 μs, with one shared amplitude and a rate for each run. It then fits
each Red rate over the same range with the amplitude held at that value. It
writes the 22 illuminated rates and their conditional standard errors to
``school-rates.tsv``, then reads it to fit the calibration and lifetime. With
``--plots``, it writes the three plot PNGs to ``silicon-figures``. The printed output includes the shared dark
amplitude, the calibration covariance, the conditional lifetime error, and both
lifetime sensitivity checks.

To use the rates from your own Batch fits, select the Red series in **Fit
Parameters** and choose **⋯ → Export TSV…**. Copy the ``Run``,
``Lambda (µs⁻¹)`` and ``err_Lambda (µs⁻¹)`` columns into a tab-separated
``school-rates.tsv`` with the following header and one row per run. Write each
run without its ``/1`` period suffix, and leave out the comment lines.

.. code-block:: text

   run    lambda_per_us    sigma_lambda_per_us

Separate the three column names and each row’s three values with literal
Tab characters.

If a rate has no reported standard error, resolve the fit before adding its
row. Omit ``--data-dir`` to replay the exported rates and regenerate the
calibration and lifetime figures.

.. code-block:: console

   python silicon_lifetime.py school-rates.tsv --plots silicon-figures

See also
--------

- :doc:`/reference/detector_grouping` for detector grouping and timing.
- :doc:`/reference/parameter_trending` for fitting and viewing parameter trends.
- :doc:`/reference/fit_functions/relaxation` for the exponential model.
- :doc:`/reference/fit_functions/muonium` for muonium dynamics.

.. rubric:: References

- K. Yokoyama *et al.*, `Phys. Rev. Lett. 119, 226601 (2017)
  <https://doi.org/10.1103/PhysRevLett.119.226601>`__.
