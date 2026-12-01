.. _assessing-a-fit:

Assessing a Fit
===============

A converged fit is not yet a trustworthy one. Three checks, in increasing
strength, tell you whether to believe a result — and they answer different
questions. This page is the entry point that ties them together; each step
links to where it is documented and driven in full.

1. Is the χ² in its band?
-------------------------

For independent Gaussian observations with fixed, correctly stated errors and a
linear model, the minimized :math:`\chi^2` has :math:`\nu=N-N_\mathrm{free}`
degrees of freedom. Nonlinear or bounded fits use this law approximately;
the tooltip states "χ² laws are approximate for nonlinear or bounded fits."
Asymmetry reports a two-sided band at confidence :math:`R` (99.9 % by default).

* **good** — the reduced statistic lies inside the band;
* **poor** — it lies in the upper tail;
* **overdone** — it lies in the lower tail, often indicating overestimated
  errors or excess model flexibility.

When a near-unity reduced statistic exceeds the upper limit of the selected
band, the amber verdict reads "poor (near 1 at high ν)". At fixed confidence
the band narrows as :math:`\nu` increases, so even a small departure from
1 can fall in the upper tail. The tooltip gives the band, confidence and
degrees of freedom, and prompts you to inspect the residuals for systematic
deviations and check the error estimates. The recorded verdict is **poor**.

A Poisson fit reports **Poisson deviance/ν**, not a Gaussian χ² statistic.
Its likelihood-ratio distribution approaches a χ² law at large expected
counts [pdg_statistics]_. As a display policy, a χ² quality verdict is shown
only when every fitted expected bin count is at least five. This threshold
does not guarantee an exact χ² law. For coupled fits, the minimum includes
all members of the minimized objective. With a sparse fitted bin, the tooltip
says "Poisson deviance has no χ² quality verdict when any fitted expected count
is below 5." If expected counts are unknown, it says "Poisson expected counts
were not recorded; no χ² quality verdict is available." The deviance and
convergence status remain visible. **Fit ✓** denotes convergence, independently
of whether a quality verdict is available.

The reduced statistic is unavailable when :math:`\nu \leq 0`, including when
the raw objective is exactly zero. The fit results retain the estimates and
raw objective, and the result chip and exported report show ``unavailable``
for the reduced statistic. The result tooltip explains that "A χ² quality
verdict requires positive residual degrees of freedom."

.. image:: /_generated/screenshots/fit_zero_residual_degrees.png
   :alt: Result card for a converged single-point fit, showing zero degrees of freedom, raw χ² of 1600 and an unavailable reduced statistic
   :width: 480px

See :ref:`fit-statistics` for residual checks. Unit weights or scatter-estimated
errors do not supply an independent Gaussian quality test; see
:doc:`parameter_trending`. Coherent residual structure still signals a missing
component even when the scalar statistic looks acceptable.

2. Is the objective recorded and consistent across the series?
--------------------------------------------------------------

Fit summaries record the objective (``gaussian`` or ``poisson``), total and
reduced statistic, residual degrees of freedom, fitted parameters and
uncertainties. A saved degree count of zero records a fit with no residual
degrees of freedom. A missing count is unknown unless the two recorded
statistics unambiguously recover it. The reported reduced statistic is
unavailable for an unknown degree count. Projects retain any historical numeric
value separately from the reported statistic. Poisson summaries also
record the minimum fitted expected count needed by the display policy. A
missing quality verdict carries a ``quality_reason``. Run-batch and grouped
series use the same summary format; comparisons require the same likelihood
and data. A mixed-objective series is labelled "Mixed fit objectives." rather
than assigned one averaged statistic.

An unknown saved objective is explicitly ``null``: it has no χ² verdict and
is labelled "Fit objective was not recorded." Known Gaussian producers retain
their objective when loaded. A likelihood cannot be inferred from a numeric
field named ``chi_squared`` alone. See :doc:`project_files` for saved results.

For displayed frequency spectra, **Approximate spectral fit errors/statistics**
qualifies the numeric errors and verdicts. Diagonal spectral-bin weights and
scalar padding rescaling do not recover FFT covariance or the uncertainty in
same-data phase estimation, calibration/background, or MaxEnt reconstruction.
A small statistic, model ranking, or MINOS interval does not establish coverage
under those omissions. Central fits and trend weights retain their existing
numerical definitions; see :doc:`frequency_domain_fitting`.

3. What does a conditional pull experiment show?
------------------------------------------------

The :ref:`pull diagnostic <pull-diagnostic>` simulates ideal independent Poisson
detector counts at fitted plug-in values, refits each copy, and forms
:math:`(\hat\theta-\theta_{\mathrm{gen}})/s_{\hat\theta}`. Its mean standardised
residual and sample width describe the common usable subset. They do not
establish estimator unbiasedness, interval coverage, model correctness, or
uncertainty from omitted acquisition effects. Failures, selection, boundaries,
and skewness matter even when a width is near one. The display retains counts,
reasons, seed ranges, assumptions, and explicit partial-stop status. Normal
reference SEs assume independent standard-normal pulls. See the
`PDG Statistics review (2025), Secs. 40.2 and 40.4
<https://pdg.lbl.gov/2025/reviews/rpp2025-rev-statistics.pdf>`_.

ALC fits that subtract an estimated baseline have two uncertainty levels.
Conditional errors hold that baseline fixed. Baseline-propagated errors include
its fitted uncertainty and its correlation with the scan points; **Fit peaks**
and ``integral-scan --baseline`` report these propagated errors. Their validity
still requires a suitable baseline model and non-resonant fitting regions.
See :doc:`alc_mode` for the covariance construction and its first-order limits.

Before the full pull diagnostic, a quick read on a *single* parameter's error is
its :ref:`MINOS asymmetric interval <minos-asymmetric-errors>`: when the upper
and lower excursions differ markedly, the symmetric Hessian error is already
suspect — the likelihood is skewed or the parameter is against a bound — and the
pull diagnostic is worth running.

Use the three together: the χ² band is a fast triage, the recorded verdict
tracks quality across a series, and the pull diagnostic explores error behaviour under its stated simulated
conditions.

See also
--------

* :ref:`fit-statistics` — reading χ², reduced χ², and residuals.
* :doc:`parameter_trending` — the recorded per-fit summary and how it feeds
  trending, including the χ² quality band's confidence level.
* :ref:`pull-diagnostic` — conditional simulation, failed refits, and pull summaries.
* :doc:`fit_wizard` — choosing a starting model when the χ² says the current
  one is wrong.

Model-selection criteria
-------------------------

Information-criterion comparisons require the same data and likelihood.
AICc is unavailable when its sample-size correction is undefined; a smaller
AIC value cannot replace it in an AICc ranking. See :doc:`fit_wizard` for
formulas, availability and assumptions, and :doc:`global_fit_wizard` for
series totals and partition BIC.

.. [pdg_statistics] G\. Cowan and L. Lista, "Statistics", Particle Data Group
   (2025), sections 40.2 and 40.3.3.1,
   `Statistics review <https://pdg.lbl.gov/2025/reviews/rpp2025-rev-statistics.pdf>`_.

Saved-fit information-criterion comparisons require both the same recorded
data selection and the same recorded objective. Gaussian and Poisson fits
rank in separate groups; a fit without a recorded objective receives no
comparison delta or weight.
