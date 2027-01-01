Parameter trending
==================

Trend a fitted parameter to see how it changes with temperature, field, angle,
or another measured quantity. For example, you can follow a precession frequency
through a magnetic transition or fit a relaxation rate across a field scan.
The **Fit Parameters** panel displays these values and fits models to their
variation. It uses the results of your run fits, so check those fits first with
:doc:`assessing_a_fit`.

Plot and fit a parameter
------------------------

#. Select the recorded fit series in the **Fit Parameters** panel. A series
   collects the fitted values for the runs in an analysis.
#. Choose the horizontal quantity on the **x** rail, then check the parameter
   on the **y** rail. `Panel layout`_ explains the controls.
#. Inspect the points and their uncertainties. Check the source of the
   temperature or field in `How the T / B abscissa is sourced`_; use
   `Axis transforms`_ when a physical relation calls for a transformed axis.
#. Click **Fit…** on the parameter's card, choose a model and suitable range,
   and inspect the preview before fitting. See `Fitting a trend model`_.
#. Inspect the fitted parameters, residuals, and error assumptions before
   interpreting the trend. `Weighting and error modes`_ and
   `Accounting for x uncertainty`_ describe the choices.

For several series, see `Overlaying several series`_ and `Cross-group fitting`_.
For physical width conversions, use :ref:`trend-width-inputs`; shared-fit
uncertainties are discussed in `Uncertainties after a shared fit`_.
:doc:`sc_penetration_depth` explains the penetration-depth interpretation, while
:ref:`knight-shift` covers frequency shifts and crystal orientation.

.. image:: /_generated/screenshots/parameter_trending_mgb2.png
   :alt: Fit Parameters trending panel showing MgB₂ σ(T) points with the fitted two-gap SC_TwoGap_SS curve
   :width: 100%

*The Fit Parameters panel with synthetic MgB₂ σ(T) data (Tc = 36 K) loaded as*
*the* ``σ(T) — MgB₂`` *series and the* ``σ (µs⁻¹)`` *chip checked on the y*
*rail, opening its card. The smooth trend curve is a* ``SC_TwoGap_SS`` *two-gap*
*fit (the card's* **Fit ✓** *button), an MgB₂ alpha-model decomposition (small*
*and large gap ratios; Niedermayer et al. Phys. Rev. B 65, 094512, 2002),*
*recovering σ₀ ≈ 1.24 μs⁻¹ and Tc ≈ 35.8 K; the card's* ``χ²ᵣ`` *chip grades*
*it and opens the full results. The σ(T) → λ(T) inversion that follows from*
*this fit is discussed in* :doc:`sc_penetration_depth`.

Collect a shared Batch parameter
--------------------------------

#. Fit at least two F–B **Batch** series with a common parameter classified
   **Global**. Each fitted series needs one file temperature setpoint shared
   by all of its fitted runs, and the selected series need distinct acquisitions.
#. In **Fit Parameters**, open **+ → Trend shared Batch parameter…**. Check
   the source series, choose their **Shared parameter**, and click
   **Create trend**. The new series has one row per source fit, with its file
   setpoint in kelvin, fitted value, and standard error.
#. Inspect the rows in **Table** or click **Fit…** on the parameter card to
   fit a model to the trend.

This trend uses setpoints from NeXus headers with a recognised temperature
unit. Fit Parameters reports unavailable or conflicting setpoints and names
the source series. A saved project retains the rows and source fit
publications. The trend becomes stale if a source fit is replaced or its
inputs become unavailable. Collect the trend again to use the new fit
results. Run an older Batch series again to capture file setpoints.

.. _per-set-trends:

Trend a value shared within sets of runs
----------------------------------------

A **Per set** Batch parameter (see :ref:`per-set-parameters`) has one fitted
value for several runs, so its card shows **one point per set**. The point sits
at the mean temperature, field, run number or custom-column value of the set's
runs that have one, and a trend model counts it once. The other cards keep one point per run.

* If a **Per set** parameter is plotted against a parameter fitted for each run,
  the point uses the mean of that parameter, with the error of the mean.
* A derived parameter also has one point per set if it depends only on values
  that the whole set shares.
* **Exclude from trend** on a shared point excludes every run in its set.
  Excluding a single run on another card moves the shared point to the mean of
  the runs that remain; its fitted value does not change.
* **Table** and ``Export TSV…`` keep one row per run and repeat the shared
  value. The TSV names the shared parameters and lists the sets in a comment.
  ``Export figure…``, ``Export GLE (PDF)…`` and ``Export GLE (EPS)…`` plot each
  shared value once.

.. _trend-panel-layout:

Panel layout
------------

The panel fits the default **Parameters** inspector width so the trend plot
and rail actions (**Table**, **⋯**, **+**, **Subplots**, **Overlay**) remain
visible without scrolling the dock horizontally. A single-row **chip rail**
lists the active representation's recorded series as compact pills, scrolling
horizontally within the rail itself (including via mouse wheel, and scrolling
the active chip into view automatically) when many series are loaded so long
lists never push the controls or plot off-screen. Data-group, phase, and
joint-fit sections with two or more series appear inline on that same row
with their colour swatch and section header separated by subtle dividers; a
single-series data-group section collapses onto its chip (carrying the group's
colour swatch directly), and a lone group-less "Standalone" section hides its
header.

An auto-named series that is the sole chip in a named data group uses the
group or scan name directly on its chip (e.g. ``Scan 100 K`` or ``B = 60 G``).
Standalone auto-named series and chips inside multi-chip sections use their
compact member run range (``1234–1250``, ``2960``, ``1234, 1240``, or
``1234…1250 (7)`` for non-contiguous sets; colliding chips in the same visible
scope append the period, run range, fit window, model, or ordinal and keep
distinct visible captions even after elision). Custom-named series display
their label, elided in the middle when long so distinguishing suffixes
survive. Hover any chip to read its full series name, **Group** (when a
custom-renamed chip collapses from a named group), **Model**, recorded
**Fit range** (when available, or ``varies`` when members differ), and
included **Runs** with their range and physical count (e.g.
``Runs: 2001–2003 (3)``; **Sources** for shared Batch parameter trends), plus
any stale-series warning and the selection hint. Click a chip to
make it the active series; **Shift+click** a second to overlay it
(`Overlaying Several Series`_), leaving the active chip visually distinct from
overlaid chips; double-click to jump straight to **Open in Batch tab**, the
same action a right-click's chip menu leads with: **Open in Batch tab**,
**Duplicate…**, **Rename…**, **Select members in browser**, **Show fit
overlay** (the menu's way to make a series active without pressing its chip —
ticked and disabled when it already is), and **Delete series…**, which removes
only that series and its trend — other series and single fits on the same runs
are untouched.

.. image:: /_generated/screenshots/parameter_trending_narrow_strip.png
   :alt: Default-width Parameters inspector with 13 series in a single horizontally scrollable chip row, and five y choices wrapping above the actions and plot
   :width: 340px

The **x rail** carries the abscissa: the **x** picker (temperature, field,
run number, angle, a fitted parameter, or a custom logbook column), an
auto-axis / skipped-row note that elides when space is tight, the **ƒ**
transform button (`Axis Transforms`_), and a **log** axis-scale checkbox. When
Angle is the x-axis, **Fold:** appears on its own compact row directly below
the x rail.

The **y rail** carries one checkable chip per trendable parameter — checking
one opens that parameter's card — and ends with the **+** menu (``Derived
parameter…``, ``Trend shared Batch parameter…``, and ``Knight shift window…``
when the active series has a Knight-convertible component). The chips have the
width of the panel to themselves and wrap as they overflow.

The row below holds the **Subplots │ Overlay** toggle and, on the right,
**Table** (opens the pop-out below) and **⋯** (``Export figure…``,
``Export TSV…``, ``Export GLE (PDF)…``, ``Export GLE (EPS)…``, checkable
``Show components``, and the unconditional ``Knight shift window…``). When two or
more series are overlaid, or when three or more parameters share a single
*Overlay* axis, a compact wrapping **legend strip** appears directly beneath
that row above the plot area so legends never obscure plotted points or
compress the axes.

*Subplots* (the default) stacks one **card** per checked chip. Each card's
header uses two compact rows: the title row carries the disclosure arrow,
colour swatch, parameter name, optional ``derived`` tag, focus button (**⤢**,
grows the card to fill the stack — the rest collapse beneath it and are
restored on exit), and drag grip (**⠿**, reorders the stack); beneath it, the
controls row carries the **Fit…** button (`Fitting a Trend Model`_), the
**χ²ᵣ** verdict chip once fitted, the **log** checkbox, and the card's own
**ƒ** transform button (`Axis Transforms`_). Collapsing a card (its disclosure
arrow, or a click anywhere on the header) hides the controls row and replaces
the figure with a small sparkline in the title row. Right-click a derived
parameter's header for **Edit derived…** (composite parameters only) and
**Remove**. *Overlay* instead draws every checked parameter on one shared
canvas (a twin y-axis for exactly two — see `Overlaying Several Series`_).

Once a parameter carries a converged model fit, a **χ²ᵣ chip** (``χ²ᵣ 0.89``)
appears in its card header beside the **Fit** button, coloured by the same
quality verdict the Model Fit window reports. Green marks *good*, red marks
*poor*, and blue marks *overdone*. A marginal *poor* verdict is amber. Neutral
grey indicates an unavailable verdict, for example when an error floor changes
the weights or there are no residual degrees of freedom.
See :ref:`assessing a fit <assessing-a-fit>`.
Hovering it names the verdict, its target band and confidence, and each fitted parameter in the
parenthesised-uncertainty convention (``T꜀ = 35.8(5) K`` is 35.8 ± 0.5 K).

Clicking the chip opens that parameter's **Fit results** window (titled, for
example, ``Fit results — λ (µs⁻¹)``): the model and verdict chips over a
read-only ``Parameter`` / ``Value`` / ``Unit`` table — one row per fitted
parameter, with any parameters held fixed listed after them — the trend
provenance, the x axis, fitted range and error mode, and **Copy** (the table
as tab-separated text), **Edit model fit…** (reopens the Model Fit window)
and **Close**. The window is non-modal, updates itself whenever the fit
changes, and a fit with several ranges gets one section per range.

Every plot — each card's figure and the Overlay canvas alike — carries the
same right-click menu for text labels. Over bare axes it offers **Add label
here…**, which prompts for the text and drops the label where you clicked;
over an existing label it offers **Edit label…** and **Remove label**; and
**Clear labels** appears whenever the plot holds any. Drag a label to move it,
or double-click it to change its text. Right-clicking near a trend point adds
that point's **Exclude from trend** / **Include in trend** action (and its
quality flags) to the same menu. Hover a flagged point to see why it was flagged.

The footer has two rows. The first names the series on screen in full — the
long name the pills no longer carry, or ``2 series`` (the names on its
tooltip) while an overlay is selected. The second reports trend provenance on
the left (``4/4 members in trend``) and, on the right, notes any Global
(shared) parameter held constant and so excluded from the y rail, with the fix
in its tooltip.

**Table** opens a non-modal **Fitted parameters** window holding the live
parameter table (a **Trend** checkbox and a χ²ᵣ flag per row — see
:ref:`assessing a fit <assessing-a-fit>`), the shared Global parameter values
above it, and **Copy TSV** / **Export…** below. File-role values carry the
``(file)`` suffix with no uncertainty column in the table and TSV. Hover a row
to ring that run's point on each expanded card in Subplots and on both axes
of a twin-axis Overlay.

.. _trend-abscissa-coordinate:

How the T / B abscissa is sourced
---------------------------------

When a series is recorded, each member run's temperature and field are stamped
into its summary so the trend plots every point at the right coordinate even
after the dataset leaves the browser or the project is saved and reopened. That
coordinate is the value the **Data Browser displays** for the run — not, in
general, the raw header scalar.

For a co-added row the first ordered input supplies the condition labels,
including its displayed log value. A missing master condition stays off that
axis; other constituents do not supply a replacement or a weighted mean. The
active constituent range is provenance rather than an x-error bar. Saved fit
coordinates retain their recorded meaning when sources are rebuilt.

This matters for *parked-setpoint* series. If a scan was run with the cryostat
setpoint left at a single value (e.g. every run logged as 1 K) while the true
sample temperature drifted, the header temperature is identical for every run
and a temperature trend would collapse onto one abscissa point. Enabling
**Options → Use temperature from log** switches the T column to the logged
sample temperature, and the trend X-axis and TSV export now follow: each point
is placed at its logged temperature, so a :math:`T`-trend (or Arrhenius fit)
becomes possible. The field axis behaves the same way under the analogous
*use field from log* option, and per-dataset overrides (set from a single run's
Get Info) are honoured too.

With both toggles off (the default) the abscissa is the header setpoint exactly
as before. A run with no recorded temperature or field stays *off that axis*
(plotted as NaN), never planted at 0. Series recorded before this behaviour
existed re-plot against the browser's currently displayed value when their
runs are still loaded.

Beyond temperature, field, and run number, the x rail's abscissa picker also
offers any fitted parameter (parameter-vs-parameter trending) and any **custom data-browser
column** (:ref:`logbook-columns`). Custom columns hold free-form text, so when
one is the x-axis each value is coerced to a number and runs whose value is empty
or non-numeric are dropped, with a note reporting how many were skipped.

.. _trend-axis-transforms:

Axis transforms
---------------

Some of the most common μSR presentations are *linearisations* of a curved
trend: the **Redfield** analysis plots :math:`1/\lambda` against
:math:`(\mu_0 H)^2` so a straight line's slope and intercept give the
fluctuation rate and field width under the chosen
:ref:`frequency convention <derived-redfield-convention>`; the **Arrhenius** analysis plots
:math:`\ln\lambda` against :math:`1/T` so the slope is an activation energy.
The **ƒ** button applies such a transform to an axis: one sits on the x rail,
beside the abscissa picker, and one sits on every parameter card's header.
The x lens is shared — one abscissa carries every trace — while the y lens
belongs to each card's own parameter, so :math:`1/\lambda` and a raw
:math:`\beta` can sit in cards side by side without one parameter's
linearisation distorting the other.

.. image:: /_generated/screenshots/parameter_trending_redfield.png
   :alt: The trending panel showing a Redfield linearisation — 1/λ versus B² with a straight-line Linear fit
   :width: 100%

*A Redfield linearisation of a longitudinal-field* :math:`\lambda(B)` *scan:*
:math:`\lambda`\ *'s card ƒ button set to* ``1/y  (reciprocal)`` *(reading*
``1/y``\ *) and the x rail's ƒ button set to* ``x²  (square)`` *(reading*
``x²``\ *) turn the three-regime* :math:`\lambda(B)` *falloff into a straight*
*line, and a* ``Linear`` *model fit on the transformed plateau gives the*
*Redfield slope and intercept. The high-field saturated point is excluded*
*from the trend, so it sits off the line.*

Clicking **ƒ** pops a menu of presets — ``None``, ``1/x  (reciprocal)``,
``x²  (square)``, ``ln x``, ``log₁₀ x``, ``√x`` and ``Custom…`` — named in
*y* on a card (``1/y  (reciprocal)``, ``y²  (square)``, ``ln y``, …) with the
active choice ticked. The button itself shows the result: **ƒ** at rest
(identity, no transform), or the transform's own notation once one is set
(``1/x``, ``x²``, ``ln y``, …). The x rail's button sets the shared abscissa
lens; a card's button sets that one parameter's own lens and nothing else's.

Choosing ``Custom…`` opens a small **Custom X transform** / **Custom Y
transform** dialog with one field, *Expression in x:* (placeholder
``e.g. 1000/x``); the expression is validated live and previewed on a
representative data value. Long captions end in an ellipsis when space is
limited, leaving room for the parameter title, axis buttons and **⋯** export
menu. Hover over a transform button to read the full caption, or choose
``Custom…`` again to read or edit the expression in **Expression in x:**.
The last-used custom expression is remembered separately for the abscissa
and each y parameter.

.. image:: /_generated/screenshots/parameter_trending_custom_transforms.png
   :alt: Narrow Parameters inspector with shortened custom transform captions and the export menu button in view
   :width: 400px

The transform is applied at the point where the panel assembles its data, so it
governs the plotted points, the propagated error bars **and the trend fit**:
fitting a ``Linear`` model with the axes transformed to :math:`1/\lambda`
versus :math:`(\mu_0 H)^2` *is* the Redfield line, and its slope/intercept are
read straight from the :ref:`model-fit dialog <trend-model-fit-dialog>`. A point
whose transform is undefined (``1/0``, ``ln`` of a non-positive value) is dropped,
and the count surfaces on the trend-provenance line beneath the plot
("⚠ 1 dropped by transform"). Changing a transform strands an existing trend fit
in the fitted coordinates. The curve is hidden and its card shows **Fit ⚠**
until you restore those transforms or fit under the new axes. Each fit keeps
its coordinates when you switch series or reopen a project. Saved fits whose
coordinates were never recorded remain available to inspect or refit. The
curve appears after a fit in the current coordinates. An ordinate
transform on :math:`\lambda` leaves :math:`\beta`'s fit alone, while an
abscissa transform affects every parameter.
In *Overlay* mode with three or more parameters on one axis, the axis reads
``Parameter value`` and each entry in the legend strip above the plot names
that parameter's lens (``1/λ (µs)`` beside a raw ``β``), matching the GLE
export legend.

The **field** axis is labelled in gauss (the loaders' native field unit), so a
transform squares or inverts that unit accordingly (``B² (G²)``); a dataset held
in tesla should be trended via a custom column carrying its own unit.

A transform is distinct from the **log** axis-scale checkbox next to the x
rail's abscissa picker (and each card's own **log** checkbox): those change
the axis *tick spacing* while leaving the numbers alone, whereas the transform
changes the plotted values (which is what a straight-line Arrhenius fit
needs). To keep the two from compounding, selecting ``ln x`` / ``log₁₀ x``
disables the matching **log** checkbox — the x rail's, or that card's own —
until the transform is cleared.

.. note::

   **Arrhenius on a plateau needs the baseline subtracted first.** A rate that
   plateaus at low :math:`T` and only activates above some threshold — e.g. a
   hop rate :math:`\nu(T) = \nu_0\,e^{-E_a/k_BT} + c` with a residual :math:`c`
   — is *not* linearised by the plain ``ln`` preset, because
   :math:`\ln(\nu_0 e^{-E_a/k_BT}+c)` is not linear in :math:`1/T`; fitting it
   returns an activation energy biased low. Subtract the plateau first with a
   ``Custom…`` expression, e.g. ``log(x - 0.274)`` with the plateau value read
   off the low-:math:`T` end, so :math:`\ln(\nu-c)` is straight. (The plainer
   route is to skip the linearisation and fit an ``Arrhenius`` model in raw
   coordinates directly.)

.. note::

   Error bars in transformed space are propagated to **first order**
   (:math:`\sigma_{f(x)} \approx |f'(x)|\,\sigma_x`) and drawn symmetric. This is
   standard and accurate when the relative error is small; where it is large
   (a low-signal point under ``ln`` or ``1/x``) the true interval is
   asymmetric, so read such error bars as indicative.

.. _trend-export-figure:

**Exporting a figure.** ``Export figure…`` in the rail's **⋯** menu draws the trend
with matplotlib and writes a folder that redraws it, as it does for
:ref:`the main plot <export-figure>`:

.. code-block:: text

   lambda_vs_t.mplplot/
     lambda_vs_t.py        the script that draws the figure
     lambda_vs_t.dat       the table of trend values
     lambda_vs_t.fit       one file for each fitted range, with its fit record
     lambda_vs_t.pdf       the figure

The figure shows the plots as they stand: **Subplots** or **Overlay**, with two
parameters on separate y axes, logarithmic and transformed axes, horizontal and
vertical errors, fitted ranges, ``Show components``, phase shading and annotations. A
collapsed plot is left out. Only the active series is drawn, and a message says so
when others are overlaid.

Runs excluded from the trend are drawn in grey, and the ``excluded`` column of the
table marks them. Warning diamonds are not drawn; the table's ``Quality flags``
comments name those runs. A value of zero or less has no place on a logarithmic axis: the
table keeps it, and a ``drawn_…`` column marks it ``nan`` so that it is not drawn. With ``Show components``, each ``.fit`` file also has a
column for every component.

.. image:: /_generated/screenshots/trend_figure_preview.png
   :alt: Figure Preview showing an exported trend with two parameters on separate y axes and a fitted line
   :width: 100%

**Exports under a transform.** The rail's **⋯** menu's ``Export TSV…`` keeps
every raw column (the durable record) and *appends* the transformed columns
that match the on-screen axes, with a ``# X transform`` provenance comment and
one ``# Y transform [<parameter>]`` comment per transformed parameter; with
several series overlaid it gains a leading ``Series`` column and writes every
selected series. ``Export GLE (PDF)…`` / ``Export GLE (EPS)…`` likewise append
transformed columns (and point the plot and fitted curve at them, so the
figure matches the screen), as does ``Export figure…``, but they write only the **active** series —
they warn and name that series; export the others separately, or use TSV.
Each ``.dat`` and ``.fit`` file of a figure or GLE export names the exporting Asymmetry version, and the
table lists whether each parameter was ``global``, ``per set``, ``local`` or
``fixed`` in the run fits, or ``derived`` from them. A trend-model ``.fit`` file
gives its model, coefficients, statistic, range and the Asymmetry version that
made the fit, in the coordinate that was fitted (see :ref:`the curve-file header <export-fit-provenance>`).
TSV, figure and GLE data comments record ``Computation revision`` separately for each
series and run. ``unknown`` identifies errors with no captured execution
revision; exporting never upgrades historical errors to current marginals.

**Member quality flags in exports.** ``Export figure…``, ``Export TSV…``, ``Export GLE (PDF)…``
and ``Export GLE (EPS)…`` include a ``Quality flags`` comment for each
flagged member, identified by run. A converged fit keeps its fitted values
and errors alongside these flags.

**Fitted trends in TSV.** The ``# Trend fit`` comments in ``Export TSV…``
describe each successful fit range on the exported x-axis for the active series.
They give the recorded model expression, the fitted x and y coordinates,
the included x intervals, and the fitted coefficients with available units
and uncertainties. A single-component model also gives its formula.
The comments also record the effective weighting mode and the available
fit statistics. These can be χ², an effective-variance objective when x
errors enter the weights, or residual sums and mean squares for unit
weights. An older fit with unknown weighting reports a fit objective. For
fits with shared parameters, a series reports its contribution to the
joint objective.
Stored transforms determine the reported coordinates even if the display
transforms have changed. If a saved fit lacks coordinate information, its
coordinate labels read ``unknown``. Angle fit comments use degrees as the
base unit and give the fold used for fitting: a period such as ``360°``,
``none``, or ``unknown`` if the saved fit does not record it. The table
beneath the comments holds the per-run observations or shared Batch summaries.

.. _trend-series-overlay:

Overlaying several series
-------------------------

The series buttons above the plot are multi-select: **Shift+click** a second
series to overlay it on the first (the same selection also arms a joint
`Cross-Group Fitting`_). Overlaid series are distinguished by colour in a
compact wrapping legend strip directly above the plot area — the natural way
to compare, say, :math:`\sigma(T)` measured at two applied fields, or the same
observable across two samples. Each series entry uses its compact chip label
(preserving the chip strip's disambiguated labels, with full name, **Model**,
**Fit range**, and **Runs** / **Sources** on hover) and flags the active
series with ``(active)``. When more than one parameter is also selected in
*Overlay* mode, the legend strip factors into two groups separated by a
hairline — colour swatches for the overlaid series above and neutral marker
shapes for each selected parameter below (showing its symbol or active y-axis
lens) — so colour stays free to encode the series; the twin-axis layout is
used only for a single series. When many series are overlaid, the legend strip
caps its height and scrolls vertically within itself so the plotted axes keep
their full width and usable height. Model-fit trend curves are drawn for the
active (last-clicked) series — flagged ``(active)`` in the legend strip —
which retains ownership of the parameter table, composites, and the model-fit
controls.

.. image:: /_generated/screenshots/parameter_trending_overlay.png
   :alt: The trending panel overlaying σ(T) at 400 G and 200 G as two colour-coded series with a legend strip above the card
   :width: 100%

*Two synthetic* :math:`\sigma(T)` *series at 400 G and 200 G*
*overlaid on the* ``σ (µs⁻¹)`` *card. Colour encodes the series (compact*
*legend strip above the card, the active series flagged* ``(active)``\ *);*
*with two series pills selected, the footer reads* ``2 series`` *and the*
*card's Fit button reads* **Global fit ×2…** *— see* `Cross-Group Fitting`_
*below.*

.. image:: /_generated/screenshots/parameter_trending_overlay_factored.png
   :alt: Default-width Parameters inspector overlaying four series and two parameters with a wrapping two-group colour-and-shape legend strip above the plot
   :width: 340px

*Default-width* **Parameters** *inspector in* **Overlay** *mode with four*
*synthetic series and two parameters (*\ ``λ`` *and* ``β``\ *). The wrapping*
*legend strip above the canvas separates series colours from neutral parameter*
*marker shapes with a hairline while the plotted axes keep their full width.*

.. _trend-phase-owned-series:

Phase-owned series
-------------------

.. image:: /_generated/screenshots/parameter_trending_phase.png
   :alt: Trending panel showing a phase series with its range shaded and a dashed boundary line
   :width: 100%

*A phase-owned series: the swatch on the short series pill (its run range;*
*the footer names the series in full) matches the plotted curve's colour,*
*the phase's own run range is shaded beneath the points, and*
*its upper boundary is drawn as a dashed line with a fainter uncertainty band.*

A series recorded for one phase of a Global Fit Wizard partition (see
:ref:`global-fit-wizard-transitions` in :doc:`global_fit_wizard` and
:ref:`phases-within-a-group` in :doc:`gui_usage`) carries its phase's identity
into the trending panel. Its series button carries a small colour swatch, and
when it is the active series its plotted curve uses the phase's own colour
instead of the ordinary series cycle — the same colour the Data Browser's
phase stripe and the wizard's per-phase strip use, so a phase reads
identically everywhere it appears.

When the active series belongs to a phase **and** the plotted X axis is that
phase's own sweep axis, in its raw (untransformed, linear) form, the plot adds
two further decorations: the phase's run range is shaded beneath the data
(a soft tint of the phase colour), and each boundary the wizard estimated for
it is drawn as a dashed vertical line at the estimate with a fainter shaded
band spanning its ``± half_gap`` uncertainty — a series end with no boundary
on that side simply draws none. Switching to a log X axis, or applying an
:ref:`axis transform <trend-axis-transforms>` (Redfield, Arrhenius, a custom
expression), moves the axis away from the coordinates the range and boundaries
were computed in, so the shading and lines are withheld until you switch back
— the swatch stays either way, since it is only an identity marker.
``Export figure…`` and the GLE exports mirror both the range shading and the boundary lines and
bands on the exported plot; the plain TSV export is unaffected, since the
decoration is a plot annotation rather than a data column. In an EPS figure, component
stacks hide the :ref:`shading behind them <export-figure>`. GLE's PDF and EPS draw a
single component stack as opaque colours over white, with phase shading behind
it. Independent fit ranges or component stacks sharing the same plot, including
dual-y plots, retain true transparency and use Cairo; stacks on separate subplots
can use the native renderer.

.. _trend-joint-fit-series:

Joint-fit series
-----------------

A series stamped as a member of a :doc:`joint fit <joint_fit>` is pulled out
of its data-group section in the chip rail and grouped instead under its own
section, titled with the joint fit's label — a joint fit can compose series
that carry different models or belong to different data groups, so it earns
a section of its own rather than sitting under either member's group. The
section header's tooltip lists every member's full name, one per line — the
joint fit's own label is built from short member names (see
:doc:`joint_fit`), so the full picture is one hover away.

A parameter the joint fit shares across members is, in every contributing
series, still a **Global** one: it gets no chip and no card, and is never
plotted as a per-run trend, exactly like any other Global parameter. It is
still named by the footer's "held constant" note, and for a shared parameter
that note's entry gains a suffix naming the joint fit: "*<name>* — shared
across joint fit "*<label>*"". Joining a joint fit does not change a
parameter's Global-role behaviour; it only adds that one clause to the hint
for the column the joint fit actually shares.

Representation-aware trending
------------------------------

The Fit Parameters panel automatically tracks which *representation* is active
in the central workspace.  The **Showing:** row at the top of the panel
indicates the current representation — ``F-B Asymmetry``, ``Detector Groups``,
``FFT``, or ``MaxEnt`` — and the panel's series buttons below show only the fit
series that belong to that representation.

Switching the central workspace view (e.g. from **F-B asymmetry** to
**Individual Groups**) refreshes the panel instantly to show the grouped-fit
series instead of the asymmetry ones.  Switching back restores the asymmetry
series.  Each representation maintains its own independent set of series, x-axis
selection, and derived composite parameters, so there is no risk of cross-
contamination between a time-domain and a frequency-domain analysis.

When a series button is selected, the **Data Browser** highlights (in amber) the
runs that belong to that series, making it easy to trace which runs contributed
to the current trend.

Typical use cases include extracting the ordering temperature :math:`T_c` and
the critical exponent :math:`\beta` of a magnetic order parameter by fitting a
spontaneous precession frequency :math:`\nu(T)` (or internal field) from a
zero-field (ZF) series with an ``OrderParameter`` form (see `Magnetic Order Parameter`_ below
and :doc:`/workflows/temperature_scan_magnetism`); locating a critical
temperature where a relaxation rate *diverges* with a ``CriticalDivergence``
form; inverting the transverse-field (TF)
second-moment :math:`\sigma(T)` into a London penetration depth using one
of the ``SC_*`` gap models (:doc:`/workflows/superconductor_penetration_depth`
and :doc:`sc_penetration_depth`); fitting an Arrhenius form to
:math:`\lambda(T)` across a temperature scan for motional narrowing;
and field sweeps in either longitudinal-field (LF) or TF geometry, where the trending panel
handles parameter-vs-:math:`B` identically to parameter-vs-:math:`T`. The
GUI panel is the right tool for interactive exploration and quick model
selection; exporting to a Python script (the snippets below) is the right
tool for reproducible, publication-grade analyses and for unusual
parametric models that are not in the built-in registry.

.. _trend-model-fit-dialog:

Fitting a trend model
---------------------

Selecting a model, seeding it sensibly, and deciding which points it should see
is the slow, error-prone part of trend analysis: a power law seeded far from the
data walks into a bad minimum, and a critical divergence contaminated by the very
region it cannot describe reports a meaningless :math:`T_c`. The **model-fit
dialog** exists to make those decisions visible while you make them. It fits one
parametric model through the selected "parameter versus X" points and shows the
candidate curve against the data as you set it up, so a converging fit is
apparent before you commit to it.

Open it from the **Fit Parameters** panel: choose the abscissa on the **x**
rail (temperature, field, run number, angle, a fitted parameter, or a custom
logbook column), check the trended quantity's chip on the **y** rail, and
click **Fit…** on its card. The button's label tracks the card's fit state:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - State
     - Button text
   * - No active fit
     - ``Fit…``
   * - Active fit with a successful curve
     - ``Fit ✓``
   * - Fit computed under an axis transform or Angle **Fold** since changed (curve hidden)
     - ``Fit ⚠``
   * - Two or more series pills selected
     - ``Global fit ×N…`` (see `Cross-Group Fitting`_)

Each state's tooltip carries the longer explanation. The panel hands the
dialog the included trend points for that parameter — a point excluded from
the trend (via its context menu or the include checkbox) stays visible on the
plot but does not pull the fit — together with their propagated errors and,
when the abscissa is a fitted parameter, its per-point x-uncertainty.
The range card shows the fitted x-coordinate's unit, for example **K⁻¹** for
reciprocal temperature. Axis-derived coefficient units follow the fitted
coordinates where the units are known and use generic labels otherwise.

.. image:: /_generated/screenshots/trend_model_fit_dialog.png
   :alt: The trend model-fit dialog reporting the fitted minimum of a cubic steering scan
   :width: 100%

*The model-fit dialog fitting a* ``Cubic`` *model to synthetic steering data.
The fit result gives the minimum in amperes with its standard error. The
live preview shows the fitted curve alongside the retained observations.*

.. _trend-polynomial-extrema:

Fitted polynomial extrema
~~~~~~~~~~~~~~~~~~~~~~~~~

After **Run Fit**, the result shows **Fitted minimum at** or **Fitted maximum
at** for each interior extremum of a successful single-component
``Quadratic``, ``Cubic``, ``Quartic``, ``Quintic``, ``Sextic`` or ``Polynomial``
model. The derivative of the fitted curve must change sign there. Locations
are ordered by increasing x and lie strictly between the first and last
usable observations in an included interval. Excluded gaps, endpoints and
stationary inflections do not appear. The fit uses the stored transformed x
coordinate and its unit, when known. Angle fits name their fold separately
from the degree unit. Display-only log scales do not change the location.
Use **Run Fit** again after editing fitted coordinates or reopening a project.
An archived fit retains its coefficients, with the extrema readout available
after a solve captures the observations that support it.

The optional :math:`\pm` term is a first-order standard error for x in the
same units. At a simple root :math:`x_*` of the derivative, implicit
differentiation gives
:math:`g_k = -k x_*^{k-1} / p''(x_*)` for coefficient :math:`c_k` with
:math:`k > 0`, and :math:`g_0=0`. The delta method gives
:math:`\sigma_x = \sqrt{g^\mathsf{T} \Sigma g}`, where :math:`\Sigma` is
the fit's named coefficient covariance with its original weighting and
off-diagonal terms. Fixed coefficients contribute zero variance.
See Gary W. Oehlert, *A Note on the Delta Method*, The American Statistician
46(1), 27–29 (1992), `doi:10.1080/00031305.1992.10475842
<https://doi.org/10.1080/00031305.1992.10475842>`_.

The approximation assumes small coefficient perturbations around an isolated
root with appreciable curvature. A flat extremum, a coefficient contributing
to the derivative pinned at a bound, assumed or unknown weights, or unavailable
covariance leaves the location without a standard error. An independent
closed-form cubic check resolves the synthetic −0.06 A minimum within
:math:`10^{-9}` A. Seeded sampling of the full coefficient covariance checks
the standard error within 5% for that well-conditioned case.

The model catalogue
~~~~~~~~~~~~~~~~~~~~

The dialog offers only the basis models that make sense for the current
abscissa: the pool is drawn from ``component_names_for_x`` and filtered by each
component's declared scope, so a temperature axis never lists a field-only form
and vice versa. The registry (grouped by the context that offers them) is:

* **Any axis** (``common``) — ``Constant``, ``Linear``, ``Quadratic``
  (:math:`c_0 + c_1 x + c_2 x^2`, the plain parabola — e.g. a steering-curve
  minimum), and the general fifth-order ``Polynomial``; ``PowerLaw`` and its
  quadrature-background variant ``PowerLawQuadBG``; and ``ExponentialDecay``.
* **Temperature axis** — ``Arrhenius`` (thermal activation), ``OrderParameter``
  (a magnetic order parameter vanishing at :math:`T_c`), ``CriticalDivergence``
  (a rate diverging at :math:`T_c`), ``FermiStep`` (a smooth step between two
  plateaus, such as the weak-transverse-field asymmetry through an ordering
  transition; see `Transition step`_), and the superconducting gap models
  ``SC_SWave``, ``SC_DWave``, the anisotropic and non-monotonic forms
  (``SC_AnisotropicS_Cos4``, ``SC_NonmonotonicD``, ``SC_PWaveAxial``,
  ``SC_ExtendedS``, ``SC_SPlusG``), the phenomenological ``SC_AlphaModel``, the
  two-gap ``SC_TwoGap_SS`` / ``SC_TwoGap_SD``, and their :math:`q`-weighted
  ``_Q`` counterparts. These feed the :math:`\sigma(T) \to \lambda(T)` inversion
  of :doc:`sc_penetration_depth`.
* **Field axis** — degree-fixed baselines ``Cubic`` / ``Quartic`` / ``Quintic``
  / ``Sextic`` (each a fixed-order restriction of ``Polynomial``, for
  resonance backgrounds of increasing curvature); ``Redfield``; the resonance
  lineshapes ``Lorentzian``, ``GaussianLCR``, ``LorentzianLCR``, and the
  differential (red/green) pair ``LorentzianLCRPair`` (:doc:`alc_mode`); the
  muonium repolarisation curve ``MuRepolarisation`` and the exact-diagonalisation RF
  resonance ``RFResonanceMuP``; the longitudinal-field diffusion and ballistic
  transport forms ``DiffusionLF_1D/2D/3D`` and ``BallisticLF_1D/2D/3D`` with the
  ``Lambda_bg`` background (:doc:`diffusion_ballistic_lf`); and the Brandt
  vortex-lattice second-moment models ``SC_Brandt_VortexLattice`` and its powder
  average.
* **Angle axis** — ``KnightAnisotropy``, ``AngularCos2``, and
  ``AngularFourier2`` for a Knight shift mapped out by rotating a single
  crystal (:ref:`knight-shift`).

Any of these can be combined into a composite via **Edit Model**, which opens the
same two-panel builder used for time-domain functions (see `Build a Parameter
Composite Model`_ and the quadrature combinator ``⊕``). A fresh range normally
starts with ``Linear``, including for rates such as the dynamic Kubo–Toyabe hop
rate :math:`\nu`. For a precession frequency or internal field versus temperature,
it starts with ``OrderParameter``. The linear slope and intercept use the fitted
axis units when known. On an untransformed y axis, a local parameter from a
global fit uses its source component's unit when available. Other observables
use the parameter registry. Power-law prefactors depend on the exponent and
the x unit. For products and ratios, the overall y unit does not determine
the units of individual factors.

The live preview
~~~~~~~~~~~~~~~~

The right-hand pane redraws as you edit: the data points with their propagated
error bars, the in-fit points against the greyed-out excluded
ones, and the candidate model curve. The preview follows the trend plot's **log**
axis settings. The preview displays positive coordinates on each log axis
and breaks the candidate curve at samples outside that domain. Changing a
display scale preserves the fit observations and their values.
Curve sampling runs off the GUI thread, with debounced requests and stale
results discarded. The **Show residuals** toggle adds a
:math:`(\text{data} - \text{model})/\sigma` strip with a :math:`\pm 1\sigma` guide
band beneath the plot. Residuals use the same points and uncertainties as the
objective, including effective variance when you account for x uncertainty.
On a narrow window the preview auto-collapses behind a
**Show preview** toggle so the controls stay usable.

The interactive fit region
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every fit is restricted to a **fit region** — the set of x-intervals a point must
fall inside to enter the fit. A range is defined by a **range card** (a colour
swatch matching its span on the plot, a χ²ᵣ status chip, and its compact bounds)
with **Run Fit** and **Edit Model** actions; **Add Range** adds another. The
region is sculpted, not assembled: it starts as one interval spanning the data
and you *carve gaps out of it* with **Exclude region…** (or by right-dragging
across the plot), leaving a list of included intervals shown in the **Selected
range** editor. This is the natural way to exclude a contaminated critical region
— fit ``CriticalDivergence`` on both sides of a transition while dropping the
points nearest :math:`T_c` — while keeping one consistent model across the gap
(the fitted curve is drawn continuously through it). Directly on the preview you
can drag an interval edge, drag on empty space to add a new range, click a span
to select it, and right-drag to exclude a region.

Adding a second *range* is different from excluding a gap: separate ranges fit
*independent* models to different parts of the abscissa (piecewise modelling),
whereas the intervals of one range OR-combine into the mask of a *single* fit.
Internally the two-or-more-interval case is stored as fit windows and the
single-interval case as a plain range, so a fit region that carves down to one
interval collapses back automatically and saved projects are unaffected.

Seeding and running
~~~~~~~~~~~~~~~~~~~

The left-hand pane orders the controls in workflow order under **Fit ranges**:
the active range card (carrying **Run Fit** and **Edit Model**) and **Add
Range** at the top, followed by the **Selected range** **Fit region** editor
(with **Exclude region…** beside the region label), the active model formula,
**Guess seeds**, and the editable coefficient table. After the table come the
fit status/result box and, below it, the optional **Suggest next point** and
**Compare against** measurement-planning controls (:doc:`suggest_next_point`).
Keeping the editable coefficient table directly beneath the selected range and
model ensures both **Run Fit** and the parameter rows are immediately reachable
when the dialog opens.

The coefficient table sits directly below the selected range and model,
showing up to six parameter rows without inner scrolling (larger composite
models scroll inside the table). It lists each model parameter with its
**Value**, **Min**, **Max**, **Fixed** toggle, and fitted **Error**. You can type bounds to constrain the fit. The
lower bounds follow the domain declared by each component. For example,
``Redfield`` requires a positive exponent :math:`m`, and the slope of a
``Linear`` trend is unbounded by default. **Parameter limits adjusted** names
any parameters whose bounds or starts were adjusted when you run the fit.
Starting values are chosen data-aware where it matters: the critical-temperature
components take :math:`T_c` and amplitude seeds derived from the actual x/y data,
so an ``OrderParameter`` default lands close to the transition rather than at a
generic guess. **Guess seeds** re-derives data-aware starts for the selected
range's *free* parameters on demand (fixed parameters are never touched), running
off the GUI thread. The fit itself is a bounded least-squares minimisation via
iminuit, and the dialog runs it from four extra deterministic starts in addition
to your own seed, keeping the run reproducible while making a bad local minimum
much less likely; when a parameter converges hard against a bound, or a
data-aware restart beats your seed, the dialog says so inline.

The **Errors** selector (`Weighting and Error Modes`_) controls how each point is
weighted, and after a successful fit the result box tints green and reports
:math:`\chi^2`, :math:`\chi^2_r`, and the two-sided quality verdict
(`χ² Quality Verdict`_); the same verdict appears as the range card's status
chip.

Where the fit lands
~~~~~~~~~~~~~~~~~~~

Accepting the dialog with **OK** writes the fit back into the panel: the fitted
curve overlays the trend plot (and any GLE/TSV export of it), the fitted
parameters and uncertainties become readable, and the whole fit is stored with
the project's trend series — the dialog remembers the last-used model per
``(parameter, x-axis)`` within that project, so reopening it restores your
choice. The fit's own outputs are also recorded as a new, trendable results
series (**Model fit (single) · <parameter> vs <x>**): each fit *range*
contributes one row of its fitted parameters and :math:`\chi^2_r`, indexed by the
centre of its fitted x-window, so a multi-range fit is immediately trendable in
turn (see `Recursive Trending (Model-Fit Results as a Series)`_). **Remove Fit**
discards the fit and drops that series.

**Cancel** leaves the saved fit in place. When you reopen a fit on different
axes, the preview shows the model seeds until a new fit succeeds. Changing
the x-axis quantity or transform starts each range at the current x data
extent. **Fit results** labels the ranges with the saved x coordinates. If
the trend data changes while the dialog is open, reopen the fit for the
updated series.

For jointly fitting several detector groups or samples with shared and local
parameters, the panel routes two or more selected group series to a cross-group
variant of the same dialog — same catalogue, live preview, error modes, and fit
region, described under `Cross-Group Fitting`_.

Trending one parameter against another
--------------------------------------

The x-axis need not be a run-level quantity. Below the fixed ``Auto`` / ``B`` /
``T`` / ``Run`` entries, the x rail's abscissa picker lists every fitted
parameter in the active series, so any parameter can be trended against any
other — for example a relaxation rate :math:`\lambda` against a precession frequency
:math:`\nu`, both extracted per run. Internally the choice is the key
``param:<name>``; the core fit functions are x-agnostic, so no API change is
needed — pass the chosen parameter's values as ``x``:

.. code-block:: python

   result = fit_parameter_model(nu_values, lambda_values, lambda_errors,
                                model, params)

When the x-axis is a fitted parameter the field/temperature *scope* no longer
applies (the abscissa is no longer a sample condition), so the component picker
degrades to the **common** basis set — the same components offered for a
run-index x. Field- and temperature-specific forms (penetration-depth gap
models, order parameters) are hidden, because they describe a dependence on a
physical control variable, not on another fitted quantity.

*When to use this.* Reach for parameter-vs-parameter trending when you suspect
a *relationship* between two fitted quantities rather than a dependence on the
external control — correlating a rate with an amplitude across a series, or
plotting an internal field against a measured frequency to check a linear
gyromagnetic relation. For the ordinary "property versus temperature or field"
analysis, keep the ``B`` / ``T`` axes.

Accounting for x uncertainty
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When the abscissa is a fitted parameter it carries its own per-point
uncertainty, which an ordinary least-squares fit (x exact) ignores. Tick
**Account for x uncertainty** in the model-fit dialog — offered only for a
parameter-vs-parameter x — to weight the fit by the *effective variance*

.. math::

   \sigma^2_{\mathrm{eff},i} = \sigma_{y,i}^2
       + \left(\left.\frac{\partial f}{\partial x}\right|_{x_i}\right)^2
         \sigma_{x,i}^2 ,

the first-order errors-in-variables treatment of Orear and York. The slope is
evaluated by a central finite difference, so it needs no analytic derivative,
and because the minimiser re-evaluates the weighting at every step it is
self-consistent at the minimum with no outer iteration. With
:math:`\sigma_x = 0` it reduces exactly to ordinary least squares, so the
toggle is off by default and never changes a field/temperature/run fit.
Programmatically, pass ``xerr``:

.. code-block:: python

   result = fit_parameter_model(nu_values, lambda_values, lambda_errors,
                                model, params, xerr=nu_errors)

The trend plot draws horizontal error bars from :math:`\sigma_x` whenever the
x-axis is a fitted parameter, independent of the toggle, so the spread is
visible even when the fit treats x as exact.

*When to use this.* Switch it on when the x-parameter's relative error is not
small compared with the y-error divided by the local slope; otherwise the
correction is negligible and the simpler exact-x fit suffices. The estimator is
a first-order approximation: it inflates the parameter errors (correctly) and
shifts the estimates slightly — the intended errors-in-variables behaviour.

.. note::

   WiMDA's Model layer treats the x-column as exact and has no x-error concept;
   the effective-variance option is an Asymmetry addition for physical
   correctness in parameter-vs-parameter fits. Total least squares (orthogonal
   distance regression) was considered and rejected: it offers no box
   constraints, and Asymmetry's parameter models rely on bounds.

Available basis components
--------------------------

.. code-block:: python

   from asymmetry.core.fitting import component_names_for_x

   print(component_names_for_x("field"))
   print(component_names_for_x("temperature"))

Build a parameter composite model
---------------------------------

In the GUI parameter-trending workflow, the **Edit Model** action opens the
same two-panel builder used for time-domain composite functions: a searchable
basis-model library on the left and the model as structured, reorderable rows
on the right. Each basis model becomes a single row, joined by ``+``, ``-``,
``*``, ``/``, or the quadrature combinator ``⊕`` (below); parentheses group
sub-expressions. The library's ⓘ **Info** button reports the documentation
for the currently selected basis model, including superconducting gap-model
details when relevant. Fraction groups are a time-domain-only concept and are
not offered here — ``⊕`` is the parameter-grammar's dedicated combinator for
sharing a width-like budget between terms.

The builder validates the expression in real time, and the Model Fit dialog
shows the expanded ``y(x)`` preview above the parameter table as you edit.

.. code-block:: python

   from asymmetry.core.fitting import ParameterCompositeModel

   model = ParameterCompositeModel(
       component_names=["DiffusionLF_2D", "Redfield", "Lambda_bg"],
       operators=["+", "+"],
   )
   print(model.formula_string())

Grouped expressions are also supported programmatically and in the GUI, for
example ``Linear + (Arrhenius * Constant)``.

Quadrature combinator (``⊕``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The parameter-vs-x builder adds one operator beyond ordinary arithmetic: the
*quadrature combinator*

.. math::

   f \oplus g = \sqrt{f^2 + g^2},

which composes two components as the square root of the sum of their squares.
It is the natural composition rule for width-like quantities — relaxation
rates, linewidths, second moments — where independent broadening channels add
in quadrature rather than linearly. ``⊕`` is binary, commutative, and
associative (``a ⊕ b ⊕ c`` :math:`= \sqrt{a^2 + b^2 + c^2}`); it binds at the
same precedence as ``+`` and ``-``, so ``a ⊕ b * c`` evaluates the product
first and ``a ⊕ b + c`` reads as :math:`\sqrt{a^2 + b^2} + c`. Use parentheses
to override the default grouping.

.. code-block:: python

   from asymmetry.core.fitting import ParameterCompositeModel

   model = ParameterCompositeModel.from_expression("PowerLaw ⊕ Constant")
   print(model.formula_string())

The identity ``PowerLaw ⊕ Constant`` :math:`\equiv` ``PowerLawQuadBG`` is exact —
the operator generalises the fixed
:ref:`quadrature-background <quadrature-background>` component to any pair of
basis models. The parameter mapping is direct: the composite's dedicated
parameters are ``a``, ``n``, ``c_1`` (the power law's own additive constant) and
``c_2`` (the constant term), so the monolith's ``BG`` maps to ``c_2`` while
``c_1`` must be **fixed at 0** for the equivalence to hold — the
``PowerLawQuadBG`` inner term carries no additive offset.

*When to use this.* Reach for ``⊕`` whenever a fitted quantity is the quadrature
sum of two contributions — most often a signal of interest riding on an
incoherent background floor (a residual linewidth, an instrumental second
moment). When the background is instead a genuine additive offset of the
observable, use ``+`` with a ``Constant``.

.. note::

   ``⊕`` is a parameter-grammar operator only; the time-domain composite
   function builder does not offer it (quadrature of two time-domain muon
   components has no established meaning). In displayed formulae and GLE exports
   the operator is shown as the ``⊕`` glyph rather than expanded to a square
   root. WiMDA has no general quadrature operator — only the fixed
   ``PowerLawQuadBG``-style model — so this is an Asymmetry generalisation.

Single-Series Fit
-----------------

.. code-block:: python

   import numpy as np
   from asymmetry.core.fitting import Parameter, ParameterSet, fit_parameter_model

   field = np.array([20.0, 50.0, 100.0, 200.0, 400.0, 800.0])
   values = np.array([2.7, 2.2, 1.6, 1.1, 0.7, 0.5])
   errors = np.full_like(values, 0.1)

   params = ParameterSet([
       Parameter("A", value=3.0, min=0.0),
       Parameter("D_2D", value=0.7, min=0.0),
       Parameter("D_perp", value=0.0, min=0.0),
       Parameter("D", value=10.0, min=0.0),
       Parameter("nu", value=10.0, min=0.0),
       Parameter("m", value=2.0, min=0.0),
       Parameter("lambda_BG", value=0.0, min=0.0),
   ])

   result = fit_parameter_model(field, values, errors, model, params)
   print(result.success, result.reduced_chi_squared)

Weighting and error modes
-------------------------

**Column (propagated errors)**, the default in the **Errors** selector, weights
each point by the inverse square of its supplied standard deviation. Both Column
modes omit points whose uncertainty is missing, infinite, zero or negative.
Use **None (unit weights)** or **Estimate from scatter** to include points
whose uncertainties are unavailable. The single-series and cross-group dialogs
offer the same alternatives:

- **Column (stabilised errors)** — raise small errors to half the median
  positive error of the points entering the fit. Each group uses its own
  retained points to calculate the floor. This is useful for checking sensitivity
  to very small error bars, for example when a high-field point dominates a fit.
  The parameter uncertainties are conditional on the floored errors when this
  changes the weights. The saved result records the policy and whether it changed
  any weight.
- **Percent of y** — :math:`\sigma_i = (p/100)\,|y_i|`. Points with
  :math:`y_i = 0` carry no error information and are excluded from the fit.
- **Absolute** — one constant :math:`\sigma` for every point.
- **None (unit weights)** — the fitted parameters are the unweighted
  least-squares solution. The sum of squared residuals scales with the square
  of the units conversion factor when you express the same observations in
  different units.
- **Estimate from scatter** — an unweighted fit whose parameter
  uncertainties are rescaled by :math:`\sqrt{\chi^2/\nu}` afterwards. This
  is the standard way to quote errors when the only information about the
  noise is the scatter of the points themselves. It is exactly the
  converged limit of WiMDA's *Estimate* mode (which rescales its constant
  :math:`\sigma` by :math:`\sqrt{\chi^2_r}` after each fit until
  :math:`\chi^2_r = 1`): because a uniform error rescale never moves the
  minimum, the iteration lands on the same answer in one step.

If ``fit_parameter_model`` receives ``yerr=None`` in either Column mode, it assumes
unit y errors and records that assumption separately from the requested mode.
Supplied x errors can still contribute through effective variance. Parameter
uncertainties in that case are conditional on the assumed y scale. Select
``error_mode="column_stabilized"`` to apply the half-median floor from a script.

Saved fits retain their parameters and uncertainties. A fit marked historical
because of its computation revision must be fitted again before it can supply a
new derived trend or a comparison that requires current results.

.. image:: /_generated/screenshots/trend_model_fit_stabilised.png
   :alt: EuO trend fit with Column (stabilised errors) selected, weighted residuals and an explanation of the active column error floor
   :width: 100%

.. code-block:: python

   result = fit_parameter_model(
       field, values, None, model, params, error_mode="scatter"
   )

Fit windows (union multi-range)
-------------------------------

A fit range may be restricted to a union of (min, max) windows: a point
enters the fit if it falls in *any* window, and a single model is fitted
across all of them. Use **+ Window** on a range row in the model-fit dialog,
or pass ``windows`` to ``fit_parameter_model``. The fitted curve is drawn
continuously through the excluded gaps.

The canonical use is excluding a critical region: a relaxation rate
:math:`\lambda(T)` diverging at :math:`T_c` is well described by
``CriticalDivergence`` on both sides of the transition, but the points
nearest :math:`T_c` are dominated by physics the power law does not capture
(and by the singularity itself). Fitting the union
:math:`[T_{\min}, T_c - \delta] \cup [T_c + \delta, T_{\max}]` keeps one
consistent model with the contaminated region excluded:

.. code-block:: python

   result = fit_parameter_model(
       temperature, rate, rate_errors, model, params,
       windows=[(40.0, 64.0), (74.0, 100.0)],
   )

This differs from adding a second *range* in the dialog: separate ranges fit
independent models (piecewise modelling), whereas windows OR-combine into
the mask of one model.

χ² quality verdict
------------------

After a successful fit with an applicable error model, the dialog reports the
quality verdict and reference band alongside :math:`\chi^2_r`. At the default
setting, the band is labelled "99.9 % confidence".
For a correct model with correct error bars, :math:`\chi^2`
follows the chi-squared distribution with :math:`\nu = N - N_{\mathrm{free}}`
degrees of freedom, so at 95% confidence a good fit's :math:`\chi^2_r`
falls inside a band around 1 that tightens as :math:`\nu` grows (for
:math:`\nu = 10` the band is 0.32–2.05; for :math:`\nu = 50`, 0.65–1.43).
The verdict is two-sided:

- **good** — :math:`\chi^2_r` inside the band.
- **poor** — above the band: the model misses real structure, or the errors
  are underestimated.
- **overdone** — below the band: the fit reproduces the data *better* than
  the errors allow, which usually means overestimated errors or too many
  free parameters soaking up noise.

The verdict requires an applicable error model and positive residual degrees of
freedom. The dialog shows an explanation for Column fits with assumed unit y errors
or an active error floor, unit-weight fits and scatter-estimated fits. The result
and its curve export retain the raw objective and fitted
parameters. If :math:`\nu \leq 0`, ``reduced chi2`` reads ``unavailable``.
For a Column fit without error columns the result says "No χ² quality verdict
is available with assumed unit y errors. Parameter uncertainties are
conditional on the assumed y scale."
The programmatic result method ``assess_quality()`` returns the verdict and
band when available, and ``quality_reason`` describes an inapplicable result.

.. image:: /_generated/screenshots/trend_model_fit_unit_weights.png
   :alt: EuO trend fit with Column selected and no supplied y errors, showing the explanation in the result box
   :width: 100%

Cross-group fitting
-------------------

For jointly fitting multiple groups with shared and local parameters, use
``global_fit_parameter_model`` with ``ParameterGroupData`` entries.

.. code-block:: python

   from asymmetry.core.fitting.parameter_models import (
       ParameterGroupData,
       global_fit_parameter_model,
   )

   groups = [
       ParameterGroupData(
           group_id="g1",
           group_name="Sample A",
           x=field,
           y=values,
           yerr=errors,
           group_variable_value=5.0,
       ),
       ParameterGroupData(
           group_id="g2",
           group_name="Sample B",
           x=field,
           y=values * 1.1,
           yerr=errors,
           group_variable_value=15.0,
       ),
   ]

   result = global_fit_parameter_model(
       groups=groups,
       model=model,
       global_params=["D_2D", "D", "nu", "m"],
       local_params=["A", "lambda_BG"],
       fixed_params={"D_perp": 0.0},
   )
   print(result.success)

A recorded cross-group configuration can be replayed without the desktop:

.. code-block:: python

   from asymmetry.core.fitting.cross_group import run_cross_group_fit_from_config

   run = run_cross_group_fit_from_config(groups, recorded_config)
   print(run.result.success)

The configuration contains the model, parameter rows (initial value, bounds and
Global/Local/Fixed type), shared range or window union, error mode and x-error
choice. The desktop dialog and **Refit** use the same preparation. For separate
preparation and execution, call
:func:`~asymmetry.core.fitting.cross_group.prepare_cross_group_fit` and
:func:`~asymmetry.core.fitting.cross_group.run_cross_group_fit`. Prepared arrays
and configuration attribution are detached from subsequent editor changes.

At the configuration boundary, rows for removed parameters are discarded and
missing model parameters start as Global with the model default and open
bounds. Existing rows retain their roles, initial values and bounds; the first
row for a duplicate name wins. ``run.config`` carries the resolved configuration
and preserves extra attribution keys. Groups retaining fewer than two points
inside the selected range or window union are omitted; at least two groups
must remain. A solver result that does not converge is returned with
``success=False`` so the caller can inspect it.

The cross-group fit honours the same **error modes** and **fit windows** as a
single-series fit. The cross-group dialog now shows the **Errors** selector and
**+ Window** controls, and ``global_fit_parameter_model`` accepts the matching
``error_mode``, ``error_value``, and ``windows`` arguments; the chosen mode and
window union apply to every group. In *Estimate from scatter* mode the
:math:`\sqrt{\chi^2/\nu}` rescale is applied to **both** the shared global
uncertainties and every group's local uncertainties.

.. code-block:: python

   result = global_fit_parameter_model(
       groups=groups, model=model,
       global_params=["m"], local_params=["b"], fixed_params={},
       error_mode="scatter", windows=[(0.0, 40.0), (60.0, 100.0)],
   )

When the cross-group abscissa is itself a fitted parameter, the same
**effective-variance** x-uncertainty treatment used for single-series fits
(`Accounting for x Uncertainty`_) is available here too. Tick **Account for x
uncertainty** in the cross-group dialog, or pass per-group :math:`\sigma_x`
arrays as ``xerr`` (keyed by ``group_id``); each group's points are weighted by
:math:`\sigma_{y}^2 + (\partial f/\partial x)^2\,\sigma_x^2` with the *same*
estimator as the single-series path. It is off by default, reduces exactly to
ordinary least squares when :math:`\sigma_x = 0`, and is ignored under the
*None* / *Estimate from scatter* modes (whose unit weights carry no scale to
combine with :math:`\sigma_x`).

.. code-block:: python

   result = global_fit_parameter_model(
       groups=groups, model=model,
       global_params=["m"], local_params=["b"], fixed_params={},
       xerr={"g1": nu_errors_g1, "g2": nu_errors_g2},
   )

In the cross-group Results window, **Residuals** displays each group's
normalised residuals over the fitted observations. Their squared sum is the
group's contribution to the joint objective. The fitted model shown on each
original group in Fit Parameters retains its windows and weighting. When
parameters are shared, assess fit quality for the entire study.

Recursive trending (model-fit results as a series)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A successful cross-group fit is itself recorded as a new trend series, named
**Model fit: <parameter> vs <x>**, alongside the original fit series in the Fit
Parameters panel. Each selected group contributes one row carrying that group's
*local* parameters (with the shared *global* parameters as constant columns),
indexed by the group's orthogonal coordinate — temperature for a field fit, and
vice versa; a final ``globals`` row carries the shared parameters and
:math:`\chi^2_r`. Because this results series is an ordinary trend series, it
can be trended *again* — fit the per-group local rate against temperature, for
instance — so the analysis recurses naturally. This supersedes WiMDA's separate
second-level *Model Fit Table*, which only stored the rows for inspection.

Re-running the same cross-group fit (same parameter, x-axis, and group set)
*replaces* its results series rather than accumulating duplicates.

**Single-fit ranges.** A single-series fit is recorded the same way: each fit
*range* contributes one row to a **Model fit (single) · <parameter> vs <x>**
series. The row carries the fitted parameters, :math:`\chi^2_r`, and the centre
of the fitted x-window in ``range_center``. The series name shows the fitted
coordinate, such as **1/T (K⁻¹)** for reciprocal temperature. A transformed
centre is available through ``range_center`` and leaves the physical field and
temperature columns blank. Plot a fitted coefficient against the window centre
to compare fits across ranges.

**Trending shared globals across fits.** Every successful cross-group fit also
appends one row to a persistent **Global summary** series, carrying that fit's
shared *global* parameters, :math:`\chi^2_r`, and a monotonic ``fit_index``.
Because the globals from successive fits accumulate in one series, they can be
trended against each other or against ``fit_index`` — the natural way to follow a
shared parameter as you sweep a model choice, a fixed value, or a group set
across a sequence of joint fits. Re-running a given fit updates its row in place
(keyed by the same parameter / x-axis / group set), so the series records one row
per *distinct* fit. These rows sit off the physical field/temperature axes;
select ``fit_index`` or a global parameter as the x-axis (see
`Trending One Parameter Against Another`_) to trend them.

Magnetic order parameter
------------------------

For a second-order magnetic transition, the spontaneous muon precession
frequency, the internal field, or an ordered-moment-like asymmetry follows an
order-parameter temperature dependence that rises continuously from zero at the
ordering temperature :math:`T_c` to a saturated value :math:`y_0` at
:math:`T = 0`. The ``OrderParameter`` basis model captures this with a
generalised two-exponent form:

.. math::

   y(T) = y_0 \left[1 - \left(\frac{T}{T_c}\right)^{\alpha}\right]^{\beta}
   \quad (0 \le T < T_c), \qquad y(T) = 0 \quad (T \ge T_c).

Here :math:`y_0` carries the unit of the trended observable (MHz for
:math:`\nu(T)`, G or T for an internal field, % for an asymmetry), :math:`\beta`
is the critical exponent that dominates the near-:math:`T_c` shape (typically
0.33–0.37 for 3D Heisenberg/Ising magnets, 0.5 for mean field), and the shape
exponent :math:`\alpha` controls the departure from a pure power law away from
:math:`T_c`. Fixing :math:`\alpha = 1` recovers the simple near-:math:`T_c`
power law :math:`y_0 (1 - T/T_c)^{\beta}`. The model is exactly zero above
:math:`T_c`, so include the ordered-phase points and let :math:`T_c` fall inside
the fitted range. Use ``CriticalDivergence`` instead for quantities that
*diverge* at :math:`T_c` (such as a relaxation rate), not for an order
parameter that vanishes there.

.. code-block:: python

   import numpy as np
   from asymmetry.core.fitting import (
       Parameter,
       ParameterSet,
       ParameterCompositeModel,
       fit_parameter_model,
   )

   # Spontaneous precession frequency nu(T) through Tc.
   temperature = np.array([1.5, 20.0, 40.0, 55.0, 62.0, 66.0, 68.0])
   nu = np.array([29.9, 29.1, 26.0, 20.6, 15.4, 9.6, 5.7])
   errors = np.full_like(nu, 0.3)

   model = ParameterCompositeModel(["OrderParameter"], operators=[])
   params = ParameterSet([
       Parameter("y0", value=30.0, min=0.0),
       Parameter("Tc", value=69.0, min=0.0),
       Parameter("beta", value=0.36, min=0.0),
       Parameter("alpha", value=1.0, min=0.0),  # fix to fit the near-Tc power law
   ])

   result = fit_parameter_model(temperature, nu, errors, model, params)
   print(result.success, result.reduced_chi_squared)
   for p in result.parameters:
       print(p.name, p.value, result.uncertainties.get(p.name))

Transition step
---------------

Not every observable across a magnetic transition behaves like an order
parameter. In a weak transverse field (wTF), only muons in paramagnetic regions
precess coherently in the applied field; muons in ordered regions are dephased by
the large, broadly distributed internal field. The wTF oscillation amplitude
therefore falls on cooling from the full paramagnetic asymmetry to the
background, and the size of the drop measures the magnetic volume fraction. In
zero field, a polycrystalline magnet loses the rapidly dephased 2/3 of its
sample asymmetry below the ordering temperature, leaving the 1/3 tail. Both
trends are steps between two plateaus rather than a power law, and the
μSR literature models them with a Fermi-function (logistic) step. The
``FermiStep`` basis model is

.. math::

   y(T) = A_2 + \frac{A_1 - A_2}{e^{(T - T_c)/\Delta T} + 1}.

:math:`A_1` and :math:`A_2` are the low- and high-temperature plateaus, in the
unit of the trended observable. Either may be the larger, so the same form fits
the rising wTF asymmetry and a falling zero-field tail without a sign change.
:math:`T_c` is the midpoint, where :math:`y` lies halfway between the plateaus,
and :math:`\Delta T` is the width: the 10–90% rise spans
:math:`2\ln 9\,\Delta T \approx 4.4\,\Delta T`. When the low-temperature plateau
is pure background, the magnetic volume fraction follows as
:math:`f_\mathrm{m}(T) = [A_2 - y(T)]/(A_2 - A_1)`; for a zero-field tail, scale
the lost asymmetry by 3/2 to account for the unobserved 2/3 component
[Frandsen2016]_.

A broad :math:`\Delta T` is best read as a distribution of local transition
temperatures across the sample, not as critical behaviour. The logistic step
corresponds to a logistic distribution with standard deviation
:math:`\pi\Delta T/\sqrt{3} \approx 1.8\,\Delta T`; a Gaussian distribution
gives the closely similar error-function step, which differs mainly in the
tails. The midpoint need not coincide with the ordering temperature: Steele
*et al.* place :math:`T_N` near :math:`T_c - \Delta T` because the relaxation
rate peaks just above the transition [Steele2011]_. The fit seeds itself from the data —
the plateaus from the coldest and warmest fifth of the points, :math:`T_c` from
the half-step crossing, and :math:`\Delta T` from the 10–90% crossings — so it
converges without a hand reseed. :math:`\Delta T` has a small positive lower
bound (:math:`10^{-6}` K), because a zero width is undefined at :math:`T = T_c`.

Published forms of the same step use different names and sign conventions:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Published form
     - ``FermiStep`` equivalent
   * - :math:`A_s(0)/(1 + e^{(T_N - T)/\Delta T_N}) + A_\mathrm{bg}(0)` [Khasanov2020]_
     - :math:`A_1 = A_\mathrm{bg}(0)`, :math:`A_2 = A_s(0) + A_\mathrm{bg}(0)`,
       :math:`T_c = T_N`, :math:`\Delta T = \Delta T_N`.
   * - :math:`A_2 + (A_1 - A_2)/(e^{(T - T_\mathrm{mid})/w} + 1)` [Steele2011]_
     - Identical, with :math:`T_c = T_\mathrm{mid}` and :math:`\Delta T = w`.
   * - Mantid ``SmoothTransition``
     - ``A1`` → :math:`A_1`, ``A2`` → :math:`A_2`, ``Midpoint`` → :math:`T_c`,
       ``GrowthRate`` → :math:`\Delta T`.
   * - :math:`A_H \tanh[k_H (T - T_0)] + c_H`
     - :math:`A_1 = c_H - A_H`, :math:`A_2 = c_H + A_H`, :math:`T_c = T_0`,
       :math:`\Delta T = 1/(2 k_H)`.

.. code-block:: python

   import numpy as np
   from asymmetry.core.fitting import (
       Parameter,
       ParameterSet,
       ParameterCompositeModel,
       fit_parameter_model,
   )
   from asymmetry.core.fitting.parameter_models import suggest_trend_seeds

   # wTF initial asymmetry through a Néel transition at 50 K.
   rng = np.random.default_rng(1)
   temperature = np.arange(40.0, 61.0, 1.0)
   a0 = 0.112 + 0.111 / (1.0 + np.exp((50.0 - temperature) / 0.8))
   a0 += rng.normal(0.0, 0.002, temperature.size)
   errors = np.full_like(a0, 0.002)

   model = ParameterCompositeModel(["FermiStep"])
   seeds = suggest_trend_seeds(model, temperature, a0)
   params = ParameterSet([
       Parameter("A1", value=seeds["A1"]),
       Parameter("A2", value=seeds["A2"]),
       Parameter("Tc", value=seeds["Tc"], min=0.0),
       Parameter("dT", value=seeds["dT"], min=1e-6),
   ])

   result = fit_parameter_model(temperature, a0, errors, model, params)
   for p in result.parameters:
       print(p.name, p.value, result.uncertainties.get(p.name))

Polynomial trends
-----------------

``Polynomial`` fits an empirical trend or background up to fifth order,

.. math::

   y(x) = c_0 + c_1 x + c_2 x^2 + c_3 x^3 + c_4 x^4 + c_5 x^5,

with all six coefficients available as fit parameters. Fix the unused
high-order coefficients at 0 to fit lower orders — for a quadratic
background, free :math:`c_0`–:math:`c_2` and fix :math:`c_3`–:math:`c_5`.
Use it when no physical model is available, or as the smooth background
under resonance lineshapes (see the LCR recipe below). Two cautions apply
to any polynomial fit: the coefficients are only meaningful inside the
fitted window (polynomials extrapolate badly), and the order should be the
lowest the residuals support — a freed high-order term that the data does
not constrain will soak up noise and inflate the uncertainties of every
other coefficient.

.. _quadrature-background:

Power law with quadrature background
------------------------------------

``PowerLawQuadBG`` combines a power law with a constant background *in
quadrature*,

.. math::

   y(x) = \sqrt{\left(a\,|x|^{n}\right)^2 + \mathrm{BG}^2},

which is the natural composition rule for width-like quantities —
relaxation rates, linewidths, second moments — where independent broadening
channels add as squares. At small :math:`x` the curve saturates smoothly at
:math:`\mathrm{BG}` instead of falling linearly onto an offset; at large
:math:`x` it approaches the bare power law. Use the plain ``PowerLaw``
(with its additive constant) when the background is a genuine offset of
the observable itself rather than an independent broadening channel.

This fixed component is the special case ``PowerLaw ⊕ Constant`` of the general
quadrature combinator (above); reach for ``⊕`` when either side of the
quadrature sum is a richer model than a bare power law or constant.

.. _muonium-repolarisation:

Muonium repolarisation
----------------------

``MuRepolarisation`` measures a muonium hyperfine constant from a
longitudinal-field scan, without resolving any precession. In an applied
field :math:`B` along the initial muon polarisation, the only muonium
transition that mixes the muon spin states is suppressed as the field
decouples the muon and electron spins; time-averaging the unresolved fast
oscillation leaves the repolarisation curve

.. math::

   y(B) = a_{\mathrm{Mu}}\,
   \frac{\tfrac{1}{2} + (B/B_0)^2}{1 + (B/B_0)^2} + a_{\mathrm{Dia}},
   \qquad B_0 = \frac{A_{\mathrm{hf}}}{g_e + g_\mu},

rising from half the muonium amplitude at :math:`B = 0` (the other half is
lost to the unobserved oscillation) to the full amplitude once
:math:`B \gg B_0`, on top of a field-independent diamagnetic baseline
:math:`a_{\mathrm{Dia}}`. The component is parameterised directly by the
hyperfine constant :math:`A_{\mathrm{hf}}` (MHz) — the quantity the
experiment is designed to extract — with :math:`B_0` derived internally
from CODATA gyromagnetic ratios, with cyclic :math:`g=\gamma/(2\pi)` in
MHz/G. For vacuum muonium
(:math:`A_{\mathrm{hf}} = 4463\;\mathrm{MHz}`), :math:`B_0 \approx 1585` G,
and the curve reaches three quarters of the muonium amplitude at exactly
:math:`B = B_0`.

Fit it to an initial-asymmetry or integral-asymmetry LF scan (built with
the integral-asymmetry observable, :doc:`/reference/alc_mode`, x-axis
in G). It is the standard method when the hyperfine coupling is too large
for the precession to be resolved directly. The model assumes an isotropic
(vacuum-like) hyperfine interaction observed in time average: anisotropic
muonium, rapid chemical reaction, or spin exchange distort the curve, and
any missing fraction appears as a reduced :math:`a_{\mathrm{Mu}}`.

A radical repolarisation curve that keeps rising past where one isotropic
term saturates is not evidence against this model, only against a *single*
term: a muoniated radical whose coupled nuclei each decouple at their own
field is fitted as a sum of ``MuRepolarisation`` terms, one per resolvable
half-rise, each contributing its own :math:`a_{\mathrm{Mu}}` and
:math:`A_{\mathrm{hf}}`; only the lowest-:math:`B_0` term's
:math:`a_{\mathrm{Dia}}` should be left free; the shared low-field
diamagnetic plateau the curve starts from cannot be resolved into a separate
baseline per term, and the model sums every term's own. ``asymmetry
integral-scan --model`` (:doc:`cli`) seeds each term from a
successive half-rise in the data — the field at which the curve has covered
half its rise *is* that term's :math:`B_0`, by the identity above — the way
``LorentzianLCR`` terms are seeded from successive resonances. A genuinely
anisotropic or multi-nucleus radical, where the transitions do not separate
into independent half-rises this way, needs a model this workflow does not
yet have.

.. code-block:: python

   import numpy as np
   from asymmetry.core.fitting import (
       Parameter,
       ParameterSet,
       ParameterCompositeModel,
       fit_parameter_model,
   )

   field_G = np.array([0.0, 50.0, 150.0, 400.0, 1000.0, 2500.0, 6000.0, 15000.0])
   asym = np.array([12.6, 12.7, 13.1, 14.2, 16.4, 19.0, 21.0, 21.9])
   errors = np.full_like(asym, 0.2)

   model = ParameterCompositeModel(["MuRepolarisation"])
   params = ParameterSet([
       Parameter("a_Mu", value=10.0),
       Parameter("A_hf", value=4000.0, min=1.0),
       Parameter("a_Dia", value=5.0),
   ])

   result = fit_parameter_model(field_G, asym, errors, model, params)
   print({p.name: p.value for p in result.parameters})

.. _derived-empirical-definitions:

Definitions and physical interpretation
---------------------------------------

``Constant``, ``Linear``, the polynomial components, ``PowerLaw``,
``PowerLawQuadBG``, ``ExponentialDecay``, ``Arrhenius``, ``CriticalDivergence``,
``OrderParameter`` and ``FermiStep`` define trend shapes. Their independent
landmarks establish polynomial coefficients, plateaus, widths and limiting
values; fitting one does not establish a microscopic mechanism. In particular,
a fitted step is a volume fraction only after background and missing-asymmetry
calibration. ``Lambda_bg`` is an additive constant. Quadrature combines variances
only when the corresponding independent Gaussian broadening assumptions apply;
it is not a general rule for adding relaxation rates.

``Lorentzian``, ``GaussianLCR``, ``LorentzianLCR`` and ``LorentzianLCRPair``
are defined peak shapes and a shifted difference of peaks. ALC literature
motivates their use, but does not make these shapes exact solutions of a
quadrupolar spin Hamiltonian or identify the broadening mechanism from width
alone. The paired component uses the declared field-step sign and separation.

``KnightAnisotropy`` and ``AngularCos2`` define second-harmonic angle laws;
``AngularFourier2`` adds a first harmonic. Angles are degrees. Orthogonal
Fourier projections check those coefficients, but a first harmonic alone does
not uniquely establish sample misalignment. Interpretation requires a tensor,
rotation geometry and other possible angle-dependent contributions.

.. image:: /_generated/screenshots/redfield_component_info.png
   :alt: Component Info for Redfield, showing Model Expression and Parameters
   :width: 100%

.. _derived-redfield-convention:

Redfield frequency convention
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Redfield`` defines

.. math::

   \lambda(B)=\frac{D^2}{2\nu}\,
   \frac{1}{1+(f_\mu/\nu)^m},\qquad
   f_\mu=(\gamma_\mu/2\pi)|B|.

Here :math:`D` and :math:`\nu` are stored frequency scales in MHz and field is
in Gauss. The denominator uses cyclic frequency, not angular frequency.
For :math:`m=2`, compare the exponential angular-frequency correlation
:math:`C(t)=\Delta^2 e^{-rt}`:

.. math::

   2\int_0^\infty C(t)\cos(\omega_\mu t)\,dt
   =\frac{2\Delta^2r}{r^2+\omega_\mu^2},\qquad
   r=2\pi\nu,\quad \Delta=\sqrt{\pi/2}\,D.

Thus the physical correlation time is :math:`1/(2\pi\nu)`, not
:math:`1/\nu`. Keren, Phys. Rev. B **50**, 10039 (1994), Eqs. (2),(5),
uses angular :math:`\omega_\mu`, inverse-time :math:`r` and the
motional-narrowing limit. The independent cosine-transform check establishes
the parameter conversion; it does not validate Redfield theory outside that
limit. Other :math:`m` values are empirical denominator exponents.

.. _redfield-nu-units-trap:

.. warning::

   **``Redfield`` ``nu`` is a cyclic MHz frequency scale (1/τ_c = 2πν for
   m = 2), unlike time-domain ``nu`` (μs⁻¹) and transport ``A`` (angular
   μs⁻¹).**
   Time-domain dynamic models (``DynamicGaussianKT``, ``DynamicLorentzianKT``,
   ``Abragam``, ``Keren``, ``DynamicFmuF``) define ``nu`` directly as
   :math:`1/\tau_c` in μs⁻¹, whereas ``Redfield`` uses a cyclic MHz frequency
   scale (:math:`f_\mu / \nu`) for every exponent ``m`` — giving
   :math:`1/\tau_c = 2\pi\nu` specifically for :math:`m = 2` (other ``m``
   values are empirical). Conversely, ``DiffusionLF_*`` and ``BallisticLF_*``
   (:ref:`transport coupling units <transport-coupling-units-trap>`) store
   ``A`` as the angular coupling :math:`2\pi|A_{\mathrm{hf}}|` in μs⁻¹ rather
   than cyclic MHz (see :ref:`convention-traps`).

RF-μSR resonance (muon + electron + proton)
-------------------------------------------

``RFResonanceMuP`` fits a **field-swept RF-μSR resonance scan** of a muoniated
radical — muon plus electron plus one dominant proton, such as the
cyclohexadienyl radical C₆H₆Mu formed in benzene — and extracts the **muon and
proton hyperfine couplings** :math:`A_\mu` and :math:`A_p` simultaneously. The model uses an isotropic three-spin Hamiltonian and a declared two-branch
resonance selection.

At a fixed applied RF frequency :math:`\nu_{\mathrm{RF}}`, the static field is
swept and the (Red − Green) integral asymmetry shows two resonance features.
A resonance occurs where an RF-driven muon-spin-flip transition of the
three-spin Hamiltonian

.. math::

   H/h = A_\mu\,\mathbf{S}_e\!\cdot\!\mathbf{S}_\mu
     + A_p\,\mathbf{S}_e\!\cdot\!\mathbf{S}_p
     + (g_e S_{e,z} - g_\mu S_{\mu,z} - g_p S_{p,z})\,B

has an energy difference divided by :math:`h` equal to :math:`\nu_{\mathrm{RF}}`.
Hyperfine coefficients are cyclic frequencies in MHz. The Zeeman coefficients
are cyclic :math:`g=\gamma/(2\pi)` in MHz/G, with field in Gauss. The two resonance fields :math:`B_1, B_2` are
found by **exact diagonalisation** of the 8×8 Hamiltonian (the high-field-limit
linear relation :math:`B_\mathrm{res} = (\nu_{\mathrm{RF}} \pm \tfrac{1}{2}A_\mu)/g_\mu`
is inaccurate at the few-hundred-G fields these scans use), and the model is two
Lorentzians on a flat background:

.. math::

   y(B) = \mathrm{BG}
     + \sum_{i=1,2} \mathrm{ampl}_i\,
       \frac{\mathrm{wid}_i^2}{\mathrm{wid}_i^2 + (B - B_i)^2}.

.. image:: /_generated/screenshots/rf_resonance_component_info.png
   :alt: Component Info for RFResonanceMuP, showing Model Expression and Parameters
   :width: 100%

.. _derived-rf-branches:

The implementation selects the sorted energy gaps :math:`(E_7-E_5)/h` and
:math:`(E_8-E_6)/h` (one-based labels). These are definitions of the fitted
branches, not a calculation of RF matrix elements, state populations, linewidths
or all visible transitions. Branch identities can change near level crossings;
use the two-line interpretation only where those selected gaps describe the
observed resonances. Independent equal-coupling, zero-field multiplets check
the three-spin Hamiltonian; the decoupled-proton check is a composition check
against the two-spin implementation. Neither proves visibility of both branches
throughout the root-search interval.

For a first-order comparison, the Python helper
``analytic_rf_transition_freqs(field, A_mu, A_p)`` treats the proton as a
spectator with projection :math:`m_p=\pm\tfrac12`. It returns signed gaps from
the aligned electron-muon state :math:`|\uparrow\uparrow\rangle` to the higher
mixed :math:`m_z=0` state, with the :math:`+\tfrac12` proton sector first.
Writing :math:`Z=(g_e+g_\mu)B` and :math:`R=\sqrt{A_\mu^2+Z^2}`, their centre
and half-splitting are

.. math::

   c = \frac{A_\mu+(g_e-g_\mu)B-R}{2},\qquad
   d = \frac{A_p}{4}\left(1-\frac{Z}{R}\right),\qquad
   (f_+,f_-)=(c+d,c-d).

The proton Zeeman shift cancels within each transition. Field is in Gauss and
couplings and gaps are in MHz. The higher mixed state defines the branch for
either sign of :math:`A_\mu`; at :math:`A_\mu=B=0`, the helper uses the
:math:`B=0, A_\mu\to0^+` triplet continuation, setting :math:`Z/R=0`.
Independent spin-matrix expectations check these diagonal first-order shifts
to :math:`2\times10^{-12}` MHz absolute error in the tested cases, which include
positive, negative, and zero fields and muon couplings. They do not establish
the physical accuracy of first-order perturbation theory, resolve degeneracies,
or predict visibility.
``RFResonanceMuP`` uses the exact three-spin gaps rather than this approximation.

The resonance **mean** tracks :math:`A_\mu` and the **splitting** tracks
:math:`A_p`. Set the amplitudes negative to fit resonance dips (the usual
Red − Green observable); hold :math:`\nu_{\mathrm{RF}}` fixed at the applied
frequency and give :math:`A_\mu, A_p` starting values near the expected couplings
— the resonance condition is nonlinear, so the field-swept curve only constrains
the fit once the trial resonances fall inside the scanned window. :math:`A_\mu`
(the mean) is well determined; :math:`A_p` (the splitting) is the weaker axis and
benefits from a complementary avoided-level-crossing (ALC) measurement.

.. code-block:: python

   import numpy as np
   from asymmetry.core.fitting import (
       Parameter,
       ParameterSet,
       ParameterCompositeModel,
       fit_parameter_model,
   )

   field_G = np.array([580.0, 700.0, 780.0, 820.0, 870.0, 950.0, 1060.0])
   asym = np.array([-1.6, -3.0, -16.0, -10.5, -17.0, -3.2, -1.5])  # Red-Green ×10⁻³
   errors = np.full_like(asym, 0.3)

   model = ParameterCompositeModel(["RFResonanceMuP"])
   params = ParameterSet([
       Parameter("A_mu", value=515.0, min=300.0, max=700.0),
       Parameter("A_p", value=124.0, min=40.0, max=250.0),
       Parameter("nu_RF", value=218.5, fixed=True),
       Parameter("ampl1", value=-18.0), Parameter("wid1", value=25.0, min=1.0),
       Parameter("ampl2", value=-18.0), Parameter("wid2", value=25.0, min=1.0),
       Parameter("BG", value=-1.5),
   ])

   result = fit_parameter_model(field_G, asym, errors, model, params)
   print({p.name: p.value for p in result.parameters})

Compared with other programs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Closed-form identities, typed numerical anchors, and synthetic fit round-trips
check the parameter-model equations and parameter conventions below. They are
analytic checks, not recorded WiMDA execution. The bounded supplied-error
constant control against Mantid 6.16.1 and musrfit 1.12.1 checks a separate
three-point Gaussian objective; it does not certify the complete model library.
See :doc:`/explanation/comparison` for versions, settings, and limits.

.. _trending-data-model:

The trending data model
-----------------------

Everything trendable is a **FitSeries**. Whatever produced the numbers — a
batch of single-run fits, a grouped multi-detector fit, a global cross-fit, a
frequency-domain peak fit — the result lands in one container type, stored in
the project's batch collection. A FitSeries holds the per-run fit summaries
(:ref:`assessing-a-fit`: success, χ², reduced χ², parameter values and
uncertainties) keyed by run, and that is exactly the structure the
parameter-trending tools consume. There is no separate "trend object": to trend
a quantity is to read a parameter out of a FitSeries across its runs.

Two distinct paths *write* into this one container, by design:

* **Results recursion** records the per-group rows of a model fit — each fitted
  group's parameters become a row, so the series carries a parameter-versus-run
  (or versus-group) curve ready to trend.
* **The global summary** accumulates one row per fit from a cross-group or
  global fit — the shared (global) parameters of each fit, gathered across a
  run series.

Both write FitSeries instances into the same collection; they differ only in
*what* each row represents (per-group values versus per-fit global values), not
in the container. This is why a grouped fit and a global fit both appear as
selectable series in the panel and trend through identical machinery.

The **Global Parameter Fit window** is a *view onto persisted studies*, not a
third container. Each cross-group fit is a named **study** (a
``GlobalFitStudy``) kept in a project-level registry, so several can sit side by
side — rename, duplicate, or delete them from the window's studies sidebar, and
select one to display it. A study records the group snapshot it was fit against
and detects when the live trend data has drifted from it (a *stale* badge, with
a **Refit** action). It also records the :ref:`axis transforms <trend-axis-transforms>`
it was fitted through. Its labels name the fitted coordinate, such as
**1/T (K⁻¹)**, and a refit uses the same transforms even if the trend now shows
others. The **Fold** of an Angle axis is kept in the same way, as in
**Angle (°) (folded 180°)**. The group variable is never transformed. A study from a project that did
not record its transforms shows *axis transforms not recorded* beside its
statistics; refitting it uses and records the transforms the trend shows.
The window's *decorations* (the per-parameter local model
fits and free-floating plot annotations you add in the window) are stored inside
the FitSeries it is viewing — keyed by batch id, in the series' ``extra`` —
rather than under a separate project key. They
therefore travel with the data they annotate and reappear whenever the window
shows that fit again, including across a project save/reload, and can no longer
be orphaned when the fit is re-run. View *preferences* (log axes, plot mode,
show-components) are not decorations: they are remembered per window, not per
fit. Opening a project restores both without opening the window; open a study from
**Analysis ▸ Global parameter fits**. Projects saved by earlier releases keep
loading transparently. Both of its plots can be exported as figures with their data:
see :ref:`global-fit-exports`.

.. _group-bound-series-staleness:

Group-bound series and staleness
---------------------------------

A run-membered FitSeries produced by a batch or global fit belongs to a Data
Browser group: either the group the fit was launched from (via **Fit this
group…**), or a group auto-created from the ad-hoc run selection. The group
is the batch vehicle — its membership drives the series, not the other way
round. A series' *effective* membership is derived live as the owning group's
members minus any runs the series itself has excluded (untick a run in the
Batch tab's member list without removing it from the group), so the same
group can carry more than one analysis — a field scan fit with one model and,
separately, a subset of it re-fit with another — without duplicating the run
collection.

Because membership is live-derived, adding a run to the group or excluding
one from the series does not retroactively change already-recorded results:
those stay a snapshot of what was actually fit. When the group's current
effective membership no longer matches that snapshot, the series is *stale*,
and its chip grows a **⚠** with the tooltip "Membership changed since last
fit — re-run to refresh."; opening it in the Batch tab
(:ref:`batch-tab-groups` in :doc:`gui_usage`) and clicking **Run series**
refreshes the snapshot and clears the marker.

The Batch tab is a *series editor*: it always has one series open, and a run
either replaces that series' results or records a new one, never both at
once. An identical re-run — the same model, parameters, fit range, seeding
and effective members as what is already recorded — replaces the series'
results in place, under its existing name; changing anything first, a wider
window, a different model, a run ticked back in, records the run as a
**new** series instead and leaves the one you opened alone. The check looks
at the series open in the Batch tab first, then the representation's active
series, then the newest series already describing the same analysis, so a
truly identical re-run replaces its series wherever it lives — which also
keeps the Global Fit Wizard's per-phase re-applies from stacking a fresh
series on every pass. A series with no owning group (a legacy analysis, or
one kept as a standalone record after its group was deleted) is never
stale — its membership is a fixed snapshot, exactly as before this
distinction existed. See :doc:`project_files` for the persisted ``recipe``,
``group_id`` / ``excluded_run_numbers`` / ``last_fitted_members`` fields and
:doc:`gui_usage` for the Data Browser and Batch tab controls that drive them.

.. _trend-width-inputs:

Gaussian widths at second-moment consumers
------------------------------------------

Asymmetry also checks the captured source of widths passed to
``SC_Brandt_VortexLattice`` and ``SC_Brandt_VortexLattice_Powder``, including
cross-group fits and composite branches connected to the output by addition,
subtraction, or quadrature. A bare Brandt term beside a product background is
still checked. A component inside an arbitrary product or ratio has no declared
absolute output-width contract, so that branch remains unclassified. A known ``Gaussian`` component uses
:math:`\exp(-\sigma_G^2t^2)`; these field laws require the second-moment
width in :math:`\exp(-\sigma_2^2t^2/2)`. An unconverted ``sigma`` column
therefore produces this explanation:

.. code-block:: text

   Column 'sigma' contains Gaussian-component width in exp(-sigma^2*t^2); SC_Brandt_VortexLattice expects second-moment width in exp(-sigma^2*t^2/2). Apply Custom Y transform sqrt(2)*x to Gaussian-component values and errors before fitting; mixed conventions require separate conversion.

Choose **ƒ** → **Custom…** on that parameter's card, then enter
``sqrt(2)*x`` in **Custom Y transform**, beside **Expression in x:**.
The real fit receives transformed values and errors. Parentheses and whitespace
are immaterial; ``x*sqrt(2)`` is also recognised. A rounded numerical multiplier
or an arbitrary nonlinear expression does not declare a physical width
conversion. Known second-moment input uses **None** (or Custom ``x``), and
must not receive another factor. Mixed known conventions need separate
conversion before combination.

.. figure:: /_generated/screenshots/trend_gaussian_width_conversion.png
   :alt: Brandt field fit after explicit Gaussian-width conversion, recovering 220 nm
   :width: 100%

   Synthetic single-crystal widths after explicit conversion, fitted with
   ``SC_Brandt_VortexLattice`` at fixed ``Bc2`` and ``sigma_bg``.

Source identity follows each captured component parameter, including repeated
components and aliases; display labels do not establish it. A literal derived
copy retains its source; ``sqrt(2)*parameter`` (or reversed operands) records an
explicit conversion through the existing **Derived parameter…** expression
boundary. Other derived expressions remain unclassified rather than being
certified as physical widths.

Temperature-dependent ``SC_*`` laws, and the same-Y-unit ``Constant.c`` and
``Linear.b`` outputs, inherit the input convention in additive models. Their width outputs retain the known
conventions of the observations that actually entered the fit. Other derived
quantities do not acquire a certified width convention. Width outputs from an
unverified transform of a known width retain that origin; a later factor cannot
certify it. For example:

.. code-block:: text

   Column 'sigma_0' has an unverified transform of a known width (x*x); a second-moment fit requires an explicitly established width conversion.

For already second-moment input, applying another transform produces:

.. code-block:: text

   Column 'sigma_0' already has second-moment width; use untransformed values and errors for a second-moment model.

A saved Gaussian model supplies captured source identity even when a separate
convention field is absent. Generic/manual tables and historical records without
captured source attribution remain usable with convention not recorded. Inspect their provenance and choose the
conversion explicitly. Unknown provenance is not treated as a known mismatch.
Unknown convention alone does not prevent a new fit; existing execution and
source-availability checks still apply. Loading preserves saved numbers and
never fits or rescales them. Plotting and exporting apply selected transforms
without rewriting the recorded source values. Saved fit context retains its execution transform; changing the displayed
Y transform hides an incompatible historical fit overlay and fit export.
See :ref:`sc-width-convention` for background, covariance, and geometry limits.

Uncertainties after a shared fit
--------------------------------

Global-fit parameter errors are marginal over every free shared and local
parameter. Shared parameters also correlate local estimates across runs.
Ordinary weighted trend fits use the individual marginal errors and approximate
runs as independent; they do not use a full covariance between runs. See
:ref:`global-marginal-errors` for covariance propagation and fixed nuisance
assumptions.

Frequency-domain global fits use the same panel.  Peak centres and widths from
Fourier spectra appear as ``nu0`` and ``fwhm`` in MHz, with derived field
equivalents ``B0`` and ``Bwid`` for plotting or fitting spectral shifts and
broadening directly against field, temperature, or run number.

Model recipes and parameter conventions
---------------------------------------

The following recipes define Asymmetry compositions. Agreement with a
closed-form identity does not establish agreement with an independently
executed program.

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Shape
     - Components
     - Convention
   * - Polynomial through fifth order
     - ``Polynomial``
     - Coefficients c₀–c₅ multiply powers of the absolute coordinate.
   * - Power law with independent Gaussian background
     - ``PowerLawQuadBG``
     - Square root of the sum of squared power-law and background terms.
   * - Two peaks plus cubic background
     - ``LorentzianLCR + LorentzianLCR + Polynomial``
     - Fix :math:`c_4,c_5=0`. A background centred on a peak requires a
       coefficient translation; copying centred coefficients is not equivalent.
   * - Two activated contributions
     - ``Arrhenius + Arrhenius``
     - Activation energies are meV; convert energies supplied in eV by 1000.
   * - Ordered-phase signal plus baseline
     - ``OrderParameter + Constant``
     - The ordered contribution vanishes above :math:`T_c`.
   * - Critical divergence
     - ``CriticalDivergence``
     - Exclude the singular point from the fit domain.
   * - Isotropic muonium repolarisation
     - ``MuRepolarisation``
     - :math:`B_0=A_{\mathrm{hf}}/(g_e+g_\mu)`, with cyclic
       :math:`g=\gamma/(2\pi)` in MHz/G and :math:`A_{\mathrm{hf}}` in MHz.
   * - Selected radical RF branches
     - ``RFResonanceMuP``
     - Couplings and applied RF frequency are MHz; the two fitted peaks
       follow the declared sorted-energy gaps, with separate heights and widths.

Composite parameters in the Fit Parameters panel
------------------------------------------------

In the GUI Fit Parameters panel, you can define a derived parameter from
existing fitted parameters via the y rail's **+** menu → **Derived
parameter…**, which opens the **Create Composite Parameter** expression
builder.

A derived parameter's chip and card carry a ``derived`` tag; right-click the
card's header for **Edit derived…** (reopens the builder, retitled **Edit
Composite Parameter**) and **Remove**.

The expression builder supports:

- Arithmetic: ``+``, ``-``, ``*``, ``/``, ``^``
- Parentheses and numeric constants
- Built-in constants: ``pi``, ``e``
- Built-in functions: ``sin``, ``cos``, ``tan``, ``asin``, ``acos``,
  ``atan``, ``sinh``, ``cosh``, ``tanh``, ``exp``, ``log``, ``log10``,
  ``sqrt``, ``abs``

Expressions are parsed safely (no arbitrary code execution) and validated in
real time against available fitted parameter names.

Derived parameters are integrated into the same workflow as ordinary fit
parameters:

- They appear as a chip on the y rail and a row in the fitted-parameter table.
- They can be plotted and used with parameter-model fitting.
- They are saved/restored with project state.
- They are recomputed automatically when source fit parameters change.

The first-order variance follows the
`NIST law of propagation of uncertainty <https://physics.nist.gov/cuu/Uncertainty/combination.html>`_.

.. math::

    \sigma_f^2 = J\,\Sigma\,J^T

Here :math:`J` is the gradient of the expression with respect to the source
parameters. Asymmetry uses valid covariance diagonals or recorded marginal
errors for the variances in :math:`\Sigma`. Missing cross-covariances are
treated as zero. Fixed parameters and inputs with a zero derivative
contribute zero first-order variance. When a required variance is unavailable
or an active derivative is singular, the central estimate still appears. The
preview ends with ``(error unavailable)``, the plot has a marker without an error
bar, and the TSV error cell is blank.

.. figure:: /_generated/screenshots/composite_parameter_uncertainty.png
   :alt: Edit Composite Parameter with a preview that reads 0.1 (error unavailable).

   The frequency difference is 0.1 MHz for fitted frequencies of 5.1 and
   5.0 MHz. The reference frequency has no recorded uncertainty.

.. _knight-shift:

Knight shift
------------

A muon in a metal or paramagnet precesses not at the bare Larmor frequency of the
applied field but at a frequency shifted by the local hyperfine field — the
field-induced polarisation of the conduction electrons (Fermi contact) together
with the dipolar and RKKY-mediated contact fields of any local moments. That
fractional shift is the muon **Knight shift**, the muon analogue of the NMR Knight
shift and a direct, site-resolved probe of the local magnetic response. The panel
converts a fitted precession frequency :math:`\nu` to

.. math::

   K = \frac{\nu - \nu_{\mathrm{ref}}}{\nu_{\mathrm{ref}}}

against one of two references.

The **Knight shift analysis** window is the recommended way to set this up:
it is a non-modal window dedicated to the conversion, so the reference,
unit, and component choices, the resulting branches, and the scan's
crossings are all visible together while you edit them, and nothing is
written back to the trend table until you ask for it. **Analysis → Knight
shift analysis…** is the unconditional entry point, always available
regardless of the active series; the Fit Parameters panel's **⋯** menu
carries the same unconditional **Knight shift window…** action. The **+**
menu's own **Knight shift window…** is narrower: it appears only when
the active series' fitted model has at least one
Knight-convertible component (a local precession frequency or field, as
opposed to an applied-field muonium term) — opening it on an unrelated fit
would have nothing to convert. Its sidebar reads top to bottom as the
pipeline:

* **Source** — the fitted series supplying the frequencies (run count,
  component count, and scan axis), with a **Refresh from trend** button that
  rebuilds the snapshot from the trend panel's current rows after a refit or a
  series change.
* **Conversion** — the reference (**Applied field (γ_µ·B)** or **Designated
  component**, with a combo box for the chosen component when the latter is
  selected), the display **Unit** (**Auto (ppm / %)**, **ppm**, **percent**, or
  **fraction**), a checkbox per convertible component to include or exclude it
  from the conversion, and the **Lorentz/demag correction** checkbox with its
  **Shape** combo, **N** field, and **χ (SI)** field (described below) that
  turns the measured shift into the intrinsic :math:`K_\mu`.
* **Branches** — one converted :math:`K` trace per included component, each
  named :math:`K_n` and coloured to match its curve on the plot, together with
  a count of the crossings flagged along the scan (see *Component identity and
  crossings* below).
* **Model fit** — the joint :math:`K(\theta)` fit that resolves those
  crossings (see *Component identity and crossings*, below). The **Info…**
  button beside the model selector opens the shared component-information
  dialog for the selected :math:`K(\theta)` model — its formula, parameters,
  and applicability. Fitted parameters are presented per branch in a table,
  each value quoted to the precision its uncertainty supports, with a **Scale
  errors by √χ²ᵣ** checkbox that inflates the quoted uncertainties when a
  fit's reduced :math:`\chi^2` exceeds one.
* **Suggest next angle** — an optional section, collapsed by default, that
  plans the *next* scan angle from the fit above: see *Suggest next angle*,
  below.

The plot area has two view toggles, **Fold 180°** (overlay symmetry-equivalent
orientations onto one period, for an angle scan — a display choice local to
the window, independent of the trend panel's own **Fold** control described
below) and **Crossing markers** (draw a dashed vertical line at each flagged
crossing; on by default). Every control change re-derives the branches and
redraws immediately, so a bad reference choice or an accidentally excluded
component is visible before anything is published. The footer's **Send K
columns to trend table** button writes the current configuration back to the
trend panel as :math:`K[\ldots]` columns so they can be plotted and exported
alongside the fitted parameters. Until that button is pressed the trend table
is untouched.

.. figure:: /_generated/screenshots/knight_shift_window.png
   :width: 100%
   :align: center
   :alt: The Knight shift analysis window, with the Applied field reference
      selected, two frequency branches converted, a completed joint K(theta)
      fit in the Model fit section, the Suggest next angle section expanded
      with a computed D-optimal refine suggestion, and the fitted curves
      plus the suggestion's utility band overlaid on the K(theta) plot.

   The Knight shift analysis window on a two-site angle scan: **Source**,
   **Conversion**, **Branches**, **Model fit**, and **Suggest next angle** in
   the sidebar — *Model fit* showing a completed joint :math:`K(\theta)` fit
   and *Suggest next angle* a computed **Refine parameters** / **All
   parameters (D-optimal)** suggestion — and the converted branches with
   their fitted curves, **Crossing markers**, and the suggestion's utility
   band overlaid in the plot area.

The window's configuration and view-toggle state — including any joint fit —
persist with the project under the ``knight_shift_analysis_state`` key (the
point snapshot itself is always rebuilt from the source series on load, so a
saved project can never carry stale fitted values). Projects saved by earlier
releases keep loading transparently, carrying over any legacy joint fit's
run-keyed branch assignments with its curves marked stale until re-run.

* **Applied field** — the precession is referenced to the bare applied field. For
  a frequency-parameterised component (MHz) the reference is the free-muon Larmor
  frequency :math:`\nu_{\mathrm{ref}} = (\gamma_\mu/2\pi) B`
  (:math:`\gamma_\mu/2\pi = 135.5\ \mathrm{MHz\,T^{-1}}`); for a component
  parameterised directly by the local field :math:`B_\mu` (Gauss, as in the
  ``OscillatoryField`` family) the reference is the applied field itself, giving
  the most direct form :math:`K = (B_\mu - B)/B`. This needs no reference line and
  is the default; use it whenever a separate unshifted signal is absent (a
  low-background sample) and the applied field is known.
* **Designated component** — :math:`\nu_{\mathrm{ref}}` is the fitted frequency of
  a chosen oscillation component, such as a co-measured diamagnetic line. Because
  :math:`\nu` and :math:`\nu_{\mathrm{ref}}` then come from the same fit, their
  covariance is carried through the error propagation. A component explicitly
  fixed in the source fit is treated as exact, as is the applied field.
  If a required variance is unavailable from either a covariance diagonal or
  a recorded marginal error, the plot retains the central value without an
  error bar and TSV export leaves the error cell blank.

K is dimensionless. It is stored internally as a fraction and shown in a unit you
select, with an **Auto** mode that reads parts per million for a diamagnet
(typically tens of ppm) and per cent for a paramagnet (up to a few per cent). The
conversion itself yields the directly measured shift :math:`K_{\mathrm{exp}}`; the
window's **Lorentz/demag correction** (below) recovers the intrinsic :math:`K_\mu`
from it given the sample geometry and bulk susceptibility.

**Lorentz/demagnetising correction.** The measured shift :math:`K_{\mathrm{exp}}`
includes the Lorentz cavity field and the sample's own demagnetising field, both
of which depend on the sample shape rather than the local hyperfine coupling. The
**Lorentz/demag correction** checkbox in the *Conversion* section removes them,

.. math::

   K_\mu = K_{\mathrm{exp}} - \left(\frac{1}{3} - N\right)\chi
   \qquad\text{(Amato \& Morenzoni Eq. 5.60)}

with :math:`N` the demagnetisation factor along the applied field (SI convention,
:math:`\sum N = 1` over the three principal axes) and :math:`\chi` the sample's
*volume* susceptibility, also SI dimensionless — multiply a CGS value in
emu cm\ :sup:`-3` by :math:`4\pi` before entering it. The **Shape** combo sets
:math:`N` from the sample geometry — **Sphere (N = 1/3)**, for which the
correction vanishes exactly (the Lorentz and demagnetising fields cancel);
**Thin plate, B ∥ plane (N = 0)**; **Thin plate, B ⊥ plane (N = 1)**; **Long
cylinder, B ∥ axis (N = 0)**; **Long cylinder, B ⊥ axis (N = 1/2)**; or
**Custom N**, which enables the **N** field for a value outside these standard
shapes — and **χ (SI)** takes the volume susceptibility. The correction is a
constant offset applied equally to every
branch, so it shifts K but never reorders branches or moves a crossing. It is
exact for an ellipsoidal sample whose orientation relative to the field is fixed;
for a rotating non-spheroidal sample :math:`N` itself varies with angle, which
this scalar form does not capture — a caveat worth remembering for an angle-scan
correction with a non-sphere shape. The K uncertainties reported by the window do
not include a :math:`\chi` uncertainty.

**Angle dependence.** Rotating a single crystal in the applied field maps out
:math:`K(\theta)`. The contact term is isotropic, while the dipolar term carries
the full angular dependence through the dipolar coupling tensor, so :math:`K(\theta)`
constrains the muon stopping site. Add an **Angle (°)** column
(:ref:`logbook-columns`), fit each orientation, and select **Angle (°)** as the
trend x-axis to plot each component's shift against orientation. Because the
dependence is periodic (the dipolar term goes as :math:`\cos^2\theta`, period
180°), the **Fold** control next to the x-axis selector folds the angle into one
period (180° or 360°) so equivalent orientations from a wide or wrap-around scan
overlay — doubling the effective angular sampling and exposing the periodic shape
for a model fit. Folding is a display/analysis choice; the stored angles are
untouched. A model fit keeps the fold it was made with, and its curve is hidden
while the trend shows another one. Return to that fold to see it again, or fit
again under the new one. A fit from a project that did not record the fold stays
visible under any fold.

**Component identity and crossings.** Across an orientation (or temperature, or
field) scan, each oscillation component keeps its stable label (``frequency``,
``frequency_2``, …) and is converted independently, so the trend follows one
component through the scan. Where two component frequencies approach or cross, that
identification becomes ambiguous — the fit is free to interchange the two — and the
converted trace can jump. The panel detects these points (a frequency crossing, or
a relabelling that better preserves continuity than the raw label order) and marks
them on the trend; it does not silently reassign the components, leaving the
judgement to you. Seeding each fit from its neighbour (chained batch seeding) keeps
the labelling stable through an ordered scan and minimises such crossings in the
first place.

To *resolve* a crossing rather than just flag it, open the Knight shift
analysis window (with at least two branches and **Angle** as the scan axis)
and use the **Model fit** section of its sidebar: choose a **Model**
(``KnightAnisotropy``, ``AngularCos2``, or ``AngularFourier2`` — the same
angular basis models described below) and a **Max iterations** bound, then
press the footer's
**Run joint K(θ) fit** button. The fit runs off-thread — the button reports
progress and re-enables when it finishes — and fits one K(θ) curve per
branch simultaneously, assigning each angle's component points one-to-one to
the curve they best fit (a Hungarian matching) and iterating fit ↔
reassignment to convergence. The plotted branches are realigned so each
follows one physical curve continuously through the crossings, the fitted
model curves overlay in the branch colours, and dashed vertical markers flag
the angles where the assignment swaps (the crossings the fit actually
resolved, a firmer signal than the raw proximity flags). The sidebar reports
each curve's fitted parameters and reduced :math:`\chi^2` beneath the
controls; **Clear fit** discards the fit and returns the branches to their
raw component labels. Changing the display unit or the Lorentz/demag
correction only marks the fitted curves stale (their parameters shift with
either — the assignment does not, since a common offset or scale cannot
reorder branches) — re-run the fit to refresh them. The **Scale errors by
√χ²ᵣ** checkbox inflates every quoted parameter uncertainty by
:math:`\sqrt{\chi^2_r}` when that curve's reduced :math:`\chi^2` exceeds one
(a fit that is already better than the noise is left alone); it is
display-only — the stored fit itself is unchanged, and toggling it appends or
removes an "(errors ×√χ²ᵣ)" note next to the affected curve. The fit
(assignment and per-curve parameters) is saved with the project and restored
on reload, and stays applicable across a **Refresh from trend** as long as
the branch count is unchanged; a different component selection invalidates
it.

In the trend panel, right-click a ``K[...]`` card's header and choose
**Remove** to delete it: the backing component is dropped from the conversion
(via ``set_knight_shift_config``, so the trace does not regenerate). Removing
every component turns the conversion off.

**Fitting the anisotropy** :math:`K(\theta)`. With **Angle (°)** as the trend
x-axis, the model-fit builder offers three angle-only basis models alongside
the usual ones:

.. math::

   K(\theta) = K_{\mathrm{iso}} + K_{\mathrm{ax}}\,\frac{3\cos^2(\theta - \theta_0) - 1}{2}
   \qquad\text{(}\texttt{KnightAnisotropy}\text{)}

for the axial dipolar form — the isotropic contact term :math:`K_{\mathrm{iso}}`
plus the traceless dipolar anisotropy :math:`K_{\mathrm{ax}}` — the general
two-fold modulation

.. math::

   K(\theta) = K_{\mathrm{avg}} + K_{\mathrm{amp}}\cos 2(\theta - \theta_0)
   \qquad\text{(}\texttt{AngularCos2}\text{)}

for a crystal rotated in a plane — algebraically the same curve family as
``KnightAnisotropy`` (:math:`K_{\mathrm{iso}} + K_{\mathrm{ax}}/4 =
K_{\mathrm{avg}}`, :math:`3K_{\mathrm{ax}}/4 = K_{\mathrm{amp}}`, sharing
:math:`\theta_0`) — and a misalignment-sensitive extension

.. math::

   K(\theta) = K_{\mathrm{avg}} + K_1\cos(\theta - \theta_1) + K_{\mathrm{amp}}\cos 2(\theta - \theta_2)
   \qquad\text{(}\texttt{AngularFourier2}\text{)}

which adds a first-harmonic term to ``AngularCos2``. A tilted rotation axis
can introduce this harmonic, but so can other angle-dependent contributions.
The fit compares Fourier descriptions; it does not uniquely identify a tilt
or solve its physical angle. With five free parameters it needs at least five
shared angles per curve. See *Suggest next angle* below for comparing the
alternative against a second-harmonic model.

``KnightAnisotropy`` and ``AngularCos2`` both carry a :math:`\theta_0` term —
the goniometer/mount misalignment between the zero of the angle scale and the
crystal's principal axis, since a real mount is never perfectly aligned;
without it, that misalignment would otherwise bias :math:`K_{\mathrm{iso}}`
and :math:`K_{\mathrm{ax}}` (or :math:`K_{\mathrm{avg}}` and
:math:`K_{\mathrm{amp}}`) directly. Both forms are invariant under a
:math:`90^\circ` shift of :math:`\theta_0` together with a sign flip of the
anisotropic amplitude, so the joint fit canonicalises the fitted
:math:`\theta_0` into :math:`(-45^\circ, 45^\circ]` — folding to the
small-:math:`|\theta_0|` representation so a mount that is nearly aligned
reads with a small offset and a physically sensible amplitude sign, rather
than an equally valid but larger-offset relabelling of the same curve.
``AngularFourier2``'s second-harmonic phase :math:`\theta_2` folds the same
way; its first-harmonic phase :math:`\theta_1` folds independently, over the
full :math:`360^\circ` period a first harmonic repeats on, into
:math:`(-90^\circ, 90^\circ]` with a sign flip of :math:`K_1`. Every fold is
an exact linear reparameterisation, so the fitted covariance is carried
through it exactly (:math:`\Sigma' = J\Sigma J^{\mathsf{T}}`) rather than
approximated — the quoted uncertainties, and anything downstream that
consumes the covariance (such as *Suggest next angle*, below), see the same
figure a refit started directly in the canonical branch would have produced.
All three models take :math:`\theta` in degrees, so they fit directly against
the Angle axis (folded or not). The diagonal dipolar-tensor components
recovered for rotations about the crystal axes constrain the muon stopping
site. For a worked example end to end, see :doc:`/workflows/knight_shift_angle`.

**Clogston–Jaccarino** (:math:`K` vs :math:`\chi`). Plotting the Knight shift
against the bulk susceptibility with temperature as the implicit parameter gives
a straight line whose slope :math:`\mathrm{d}K/\mathrm{d}\chi` measures the muon
hyperfine coupling and whose intercept is the :math:`\chi`-independent shift. The
muon experiment does not itself measure :math:`\chi`, so this is **API-only** —
pair the exported Knight shift with an independent susceptibility:

.. code-block:: python

   from asymmetry.core.fitting.knight_shift import clogston_jaccarino_fit

   result = clogston_jaccarino_fit(chi, knight, sigma_knight)  # χ, K, σ_K per T
   print(result.slope, result.slope_err)   # dK/dχ ∝ hyperfine coupling
   print(result.intercept, result.intercept_err)  # χ-independent shift

Supply ``sigma_knight`` as absolute standard errors in the same units as
``knight``. Inverse-variance weighting then gives coefficient standard errors
even for two distinct usable points. Without ``sigma_knight``, ordinary least
squares estimates the common shift variance from the sum of squared residuals
divided by :math:`n - 2`, where :math:`n` is the number of usable points. Two
points determine the fitted line but leave no residual degrees of freedom, so
``slope_err`` and ``intercept_err`` are both ``nan``. For a fixed susceptibility
unit, expressing the shift in ppm multiplies the slope, intercept, and their
standard errors by :math:`10^6` relative to expressing it as a fraction.
See the `NIST least-squares reference
<https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd431.htm>`_.

*When to use this.* Convert to the Knight shift whenever the quantity of interest
is the *shift* of a precession frequency from the applied-field value — tracking a
local susceptibility, determining a muon site from :math:`K(\theta)`, or building a
Clogston–Jaccarino :math:`K`–:math:`\chi` plot. Keep the raw frequency trend when
the absolute precession frequency itself is the observable (an internal field, a
magnetic order parameter).

Suggest next angle
~~~~~~~~~~~~~~~~~~

Once the joint :math:`K(\theta)` fit above has converged, the collapsible
**Suggest next angle** section beneath *Model fit* answers the question
:doc:`suggest_next_point` already answers for a scalar trend — where should
the *next* measurement go? — with three angle-specific flavours, chosen from
a **Mode** selector: **Refine parameters**, **Test misalignment**, and
**Resolve assignment**. All three share one **Candidate range** (seeded from
the measured angle span; widen it to allow an extrapolated suggestion) and
one **Suggest** button, and reuse the Laplace/Fisher acquisition machinery
described on that page rather than a separate derivation — what is genuinely
new here is specific to a rotation scan: one new run yields a value for
*every* curve at once, and which measured value belongs to which physical
curve is itself something the joint fit had to work out.

The section stays inactive, with a muted hint explaining why, until every
prerequisite is met: no joint fit ("Run the joint K(θ) fit first."), one
that no longer matches the branches or predates the current unit/correction
("Re-run the joint K(θ) fit — it no longer matches the branches." / "…the
display unit or correction changed."), or — for a fit saved before this
feature shipped — a missing stored covariance ("Re-run the joint K(θ) fit to
store fit covariance."): the run-keyed assignment of a legacy fit survives a
project reload, but its per-curve covariance was never recorded, so a
next-angle suggestion needs one re-run before it becomes available.

**Refine parameters** sums the expected information gain over every curve —
one new run adds a datum to each of them, so their information gains add.
**Target** chooses what to refine: **All parameters (D-optimal)** shrinks
every curve's whole parameter covariance at once, or pick one curve's
parameter from the list for a c-optimal solve, which enables **Precision
goal** and the **Typical run (Mevents)** / **Rate (Mevents/h)** conversion —
exactly as in :doc:`suggest_next_point`, down to the result line's phrasing:

.. code-block:: text

   Measure at θ = 48.2° × 0.6 of a typical run's statistics
   → σ ≈ 0.018 (approximate)

**Test misalignment** compares the second-harmonic fit with a description
that includes a first harmonic; a preferred first harmonic does not uniquely
identify its physical cause. On **Suggest** it fits the ``AngularFourier2``
alternative (above) automatically, off-thread — cached against the joint fit's model, unit, and
Lorentz/demag correction, so repeat clicks do not refit — and ranks candidate
angles by the disagreement between the current model and that alternative,
summed over every branch (the same model-discrimination utility
:doc:`suggest_next_point`'s **Compare against** uses for a scalar trend). The
result line names the currently preferred model and its Akaike weight, e.g.

.. code-block:: text

   Measure at θ = 71.5°; prefers AngularFourier2 (Akaike weight 0.86, evidence ratio 6.1)

and when the two models already agree within noise everywhere in the
candidate range, the section reports that instead of pointing at an
arbitrary angle.

**Resolve assignment** targets the labelling itself rather than either
model's parameters. Near a crossing, the joint fit's classification-EM step
can settle on more than one near-equally-good assignment of which measured
component belongs to which physical curve; this mode ranks candidate angles
by how well a new, unlabelled run there would separate the winning
assignment from its near-degenerate runners-up — a minimum-cost matching
between the two labellings' predicted value sets, zero exactly at a crossing
(where the competing labellings coincide by construction) and largest where
they imply genuinely different curves. The runners-up are kept only in
memory from the last fit run, so if the stored fit came from a project load,
**Suggest** re-runs the joint fit off-thread first to recover them; with
none to compare against, the section reports "No near-degenerate assignments
to discriminate."

**Overlay and risk shading.** A computed suggestion draws the same utility
band used by :doc:`suggest_next_point`, anchored beneath the
:math:`K(\theta)` plot with the best angle marked and any extrapolated
candidates shown at reduced opacity. Refine and Test-misalignment
suggestions can additionally shade a candidate span with a muted hatched
band where two curves' predicted values sit close enough (within about
:math:`2\sigma` of each other) that a new, unlabelled run there risks being
fitted onto the wrong curve — exactly the crossing risk the joint fit's own
Hungarian assignment exists to resolve. A suggested angle that falls inside
a shaded span should be read with that caveat in mind rather than acted on
blindly.

*When to use this.* Reach for **Refine parameters** while extending an
otherwise routine scan; reach for **Test misalignment** once a fit already
looks good but you want to actively rule out a tilted mount rather than
assume alignment; reach for **Resolve assignment** specifically when a
crossing has left two labellings within reach of each other and the next run
should settle which is real.

Runnable example
----------------

See ``examples/parameter_trending.py`` for a complete executable script.

Downstream trend models
-----------------------

The trend framework feeds several physical models that consume a fitted
parameter series: for TF-μSR superconducting penetration-depth analysis via a
temperature-dependent :math:`\sigma(T)`, see :doc:`sc_penetration_depth`; for
muonium reaction kinetics from relaxation rates linear in reactant
concentration, see :doc:`muonium_kinetics`; and for the field-dependent
transport models fitted to :math:`\lambda(B_\mathrm{LF})`, see
:doc:`diffusion_ballistic_lf`.

Information criteria for role suggestions
-----------------------------------------

**Suggest roles…** compares the Global/Local partitions on the same data and
under the same weighting convention. Column, Absolute, and Percent errors use
:math:`\chi^2` as :math:`-2\ln L` up to a data-only constant. With stabilisation,
the ranking is conditional on the floored uncertainties. None and Scatter
profile a common unknown variance, using :math:`n\ln(\mathrm{RSS}/n)` and one
additional fitted parameter for that variance. Scaling all ordinates by a
common factor therefore preserves the criterion differences between models.
A zero residual variance gives an unbounded unknown-variance likelihood and
cannot be ranked by a finite criterion.

Effective-variance fits with x errors omit a parameter-dependent likelihood
normalisation term, so information criteria are unavailable for those fits.
AICc is unavailable when :math:`n-k-1\leq0`; the role search excludes that
partition under AICc and never substitutes AIC. See :doc:`fit_wizard` for the
formulas, assumptions, and primary references. If no converged candidate has
a defined AICc, the message is "No candidate can be ranked by AICC; roles left
unchanged."

The rationale panel lists excluded partitions under "Not ranked (AICc):"
(or the selected metric) with each reason. The two-study comparison uses the
same likelihood calculation. Undefined criteria show "—" with a reason in
the tooltip, and their differences also show "—". Differences require the
same fitted data snapshot, point count, and error mode.

.. rubric:: References

.. [Khasanov2020] R\. Khasanov, G. Simutis, Y. G. Pashkevich, T. Shevtsova,
   W. R. Meier, M. Xu, S. L. Bud'ko, V. G. Kogan, and P. C. Canfield, Phys.
   Rev. B **102**, 094504 (2020).

.. [Steele2011] A\. J. Steele, T. Lancaster, S. J. Blundell, P. J. Baker, F. L.
   Pratt, C. Baines, M. M. Conner, H. I. Southerland, J. L. Manson, and J. A.
   Schlueter, Phys. Rev. B **84**, 064412 (2011).

.. [Frandsen2016] B\. A. Frandsen *et al.*, Nat. Commun. **7**, 12519 (2016).

- S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt, *Muon
  Spectroscopy: An Introduction* (Oxford University Press, Oxford, 2022).
- A\. Amato and E. Morenzoni, *Introduction to Muon Spin Spectroscopy:
  Applications to Solid State and Material Sciences*, Lecture Notes in Physics
  Vol. 961 (Springer, Cham, 2024).
- B\. D. Patterson, Rev. Mod. Phys. **60**, 69 (1988).
- J\. Orear, Am. J. Phys. **50**, 912 (1982).
- D\. York, N. M. Evensen, M. L. Martínez, and J. De Basabe Delgado, Am. J.
  Phys. **72**, 367 (2004).
- I\. McKenzie, R. Scheuermann, S. P. Cottrell, J. S. Lord, and I. M. Tucker,
  J\. Phys. Chem. B **117**, 13614 (2013).
- E\. Roduner, *The Positive Muon as a Probe in Free Radical Chemistry*,
  Lecture Notes in Chemistry Vol. 49 (Springer, Berlin, 1988).
- W\. D. Knight, Phys. Rev. **76**, 1259 (1949).
- A\. M. Clogston, V. Jaccarino, and Y. Yafet, Phys. Rev. **134**, A650 (1964).
