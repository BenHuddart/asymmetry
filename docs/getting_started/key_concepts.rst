Key concepts
============

.. tip::

   **New to μSR?** Start with :doc:`/explanation/musr_primer` for the physical
   background — muon implantation, Larmor precession, local-field
   distributions, and why the forward–backward count ratio isolates the spin
   polarisation.

Asymmetry organises an analysis around a small number of objects. They map onto
the physics of a muon experiment rather than onto files or windows, and the same
objects appear whether you drive the program from the graphical interface or
script against the :mod:`asymmetry.core` API. This page introduces them once, so
that the rest of the documentation can refer to them without ceremony. For a
first analysis with one ISIS run, follow :doc:`quickstart`.

Runs and datasets
-----------------

A **run** is the raw output of one measurement: a set of per-detector time
histograms together with the metadata that describes how they were collected —
temperature, applied field, detector geometry, time-zero, the good-bin range, and
so on. Loading a file with :func:`~asymmetry.core.io.load` returns a **dataset**
(a :class:`~asymmetry.core.data.dataset.MuonDataset`), which wraps the run and
carries the reduction choices applied to it; the raw histograms themselves live
on ``ds.run``. By default, single-period and two-period files return one
dataset; the
two-period dataset retains both acquired periods. Files with three or more
periods return a list. Select an acquired period explicitly with
``load(path, period=1)`` or ``select_period(loaded, 1)`` to obtain one dataset
before accessing ``.run``; see :ref:`selecting-periods`. Provenance travels with
the dataset — every correction is recorded rather
than baked into the histograms, so a saved analysis reproduces the same numbers
when it is reopened with the required source files and compatible recorded
settings.

Detector grouping
-----------------

The individual detectors are rarely analysed one at a time. **Grouping** combines
them into a few channels — most often a *forward* and a *backward* group on
opposite sides of the initial muon spin — by summing the histograms of the
detectors assigned to each group. The grouping is a property of the analysis, not
of the data: detectors can be regrouped, excluded, or arranged into the named
groups a particular instrument expects, and the raw histograms are never altered.
See :doc:`/reference/detector_grouping`.

The asymmetry
-------------

The quantity of interest is the **asymmetry**, the normalised difference between
two opposed groups. For a forward count :math:`F(t)` and a backward count
:math:`B(t)`,

.. math::

   A(t) = \frac{F(t) - \alpha B(t)}{F(t) + \alpha B(t)},

where :math:`\alpha` is a calibration constant that corrects for the unequal
counting efficiency and solid angle of the two groups. Forming the asymmetry divides out
the exponential muon decay and leaves the time evolution of the muon spin
polarisation — the signal that every downstream fit and transform works on.
:math:`\alpha` is usually calibrated once, from a transverse-field run in which
the asymmetry is known to oscillate symmetrically about zero; see
:doc:`/reference/grouping_calibration`.

The reduction order
-------------------

The standard count-based forward/backward path applies **detector deadtime
correction → alignment and grouping → group background subtraction → count
binning → asymmetry**. Enabled deadtime correction acts on individual detector
histograms using the applicable calibration and exposure. Selected channels
are then aligned and summed, and enabled background correction acts on the
grouped counts. Counts and their uncertainty information are combined into
analysis bins before the ratio is formed. A file format alone does not decide
which corrections are needed or enabled. See :doc:`/explanation/reduction_pipeline`
for the operation order, calibration dependencies, and specialised-path limits.

Representations
---------------

Most μSR experiments examine the same measurement in more than one physical
view: as a forward–backward time-domain asymmetry (**F-B asymmetry**), as
individual detector-group traces (**Individual groups**), or as a frequency
or internal-field spectrum (**FFT** or **MaxEnt**). In Asymmetry each of these
distinct analysis domains is called a **representation**. Representations are
first-class — a fit, its parameters, and any resulting trend all belong to the
representation they were made in, and switching representation switches the
analysis that goes with it (for example, fits and trends made in **FFT** stay
separate from those made in **F-B asymmetry** or **MaxEnt**). Some workspace
views share an underlying representation: **Integral scan** integrates the
forward–backward asymmetry and shares the **F-B asymmetry** representation,
while the diagnostic **Raw counts** view shares **Individual groups**. The
**Parameters** dock shows the series for whichever representation is active.

Fits, models, and components
----------------------------

A **fit** describes a representation with a **model** and a set of fitted
parameters. Models are assembled from **components** — normalised building blocks
such as ``Exponential``, ``Gaussian``, or an oscillation — combined with
arithmetic and fraction groups in an expression like
``Gaussian * Exponential + Constant``. Component names are the ones used inside
expressions; the standalone single-component models in the ``MODELS`` registry
carry longer names, a distinction that matters mainly when scripting and is
spelled out in the :doc:`/reference/cookbook`. Fitting is covered in
:doc:`/reference/fitting`.

Trends and series
-----------------

Fitting the same model across a series of runs — a temperature scan, a field
sweep, an angular rotation — produces a **trend**: a fitted parameter followed as
a function of an external variable and recorded as a
:class:`~asymmetry.core.representation.series.FitSeries`. A trend is itself fittable, so the
order parameter of a magnetic transition or the penetration depth of a
superconductor is extracted by fitting a model to the trend rather than to any
single spectrum. See :doc:`/reference/parameter_trending`.

A run-membered series belongs to a **data group** — the named run collection
you organise in the Data Browser — rather than owning a frozen list of run
numbers of its own: the group is the batch vehicle, and the series' effective
membership tracks the group's live membership (minus any run the series has
individually excluded). A run may sit in more than one group at once, and a
group may carry more than one series (the same scan fit two different ways).
See :doc:`/reference/gui_usage` for the Data Browser's grouping controls.

Projects
--------

A complete session — the loaded datasets, their grouping and reduction choices,
the fits, the trends, and the state of the browser and plot — saves to a single
``.asymp`` **project** file. Source detector arrays are not embedded: keep the
raw acquisition and any reference files available when reopening or sharing the
project. Missing sources limit restoration and re-reduction; saved fit records
do not reconstruct their observations. See :doc:`/reference/project_files` for
source relocation, verification, and partial restoration.
