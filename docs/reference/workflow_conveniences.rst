Workflow conveniences
=====================

A handful of beamline-honed conveniences that make the browser-and-plot loop
faster: run-quality columns, field read from the data log, a log-count
diagnostic, plain-text export, and a measuring cursor. Each is described below
with the question it answers.

Run-quality columns
-------------------

The Data Browser shows **Run**, **Title**, **T**, and **B** by default. Right-click
any column header and choose **Add column…** to add a run-quality column; the
chosen set is remembered with the project. Two are worth knowing:

- **Good Events (MEv)** — raw counts in the selected forward/backward
  observations, using their aligned good-bin window and selected held period.
  This is the same uncorrected sum written as ``events_grouped`` in exports.
  For combined G±R views the display does not report Good Events; inspect a
  selected Red or Green set for its raw event total. Events/frame is also
  undetermined in combined views. Unavailable selections leave Good
  Events undetermined; acquired total counts
  remain available.
- **Events/frame** — Good Events divided by the selected acquisition period's frame count, a
  rate-independent measure of how much beam each run collected. Use it to spot a
  short or beam-starved run in a temperature series before you trust its fit.

Removing a column is the same menu (**Remove from Data Browser**).

Field from the data log
-----------------------

A run's **B** value normally comes from the file header — the setpoint. When the
magnet is ramping or drifting, the *logged* field is the honest one. **Options →
Use field from log** replaces the B column with the mean of the magnetic-field log
channel, exactly as **Use temperature from log** does for T. Log-sourced cells are
tinted and read-only (editing a measured mean is meaningless); turn the option off
to return to the header value and the editable cell.

The choice can be made per run from the run-information dialog, and for a co-added
run the field follows the first ordered source (the master), as does temperature.
Finite active constituent ranges remain provenance. When a master carries no
field log, the header value stands — there is no silent substitution.

As with temperature, the displayed B value is what a batch parameter trend plots
and exports: a field trend follows the logged field when this option is on
(see :ref:`trend-abscissa-coordinate`).

Log-count diagnostic
--------------------

Switch the time view to **Raw Counts** and tick **Log scale**. A pure muon-decay
histogram is

.. math::

   N(t) = N_0\,e^{-t/\tau_\mu} + b,

so on a logarithmic count axis it is a **straight line of slope**
:math:`-1/\tau_\mu`. That makes three faults jump out that are invisible on a linear
axis:

- a **mis-placed** :math:`t_0` kinks the line at early time;
- a **wrong background** :math:`b` bends the tail upward as the exponential dies and
  the constant takes over;
- **deadtime** at high instantaneous rate flattens the earliest bins.

None of these need a fit to see — the log-count view is the standard first look at a
freshly grouped run. Empty bins (zero counts) have no logarithm and are simply
dropped from the plot.

Plain-text data export
----------------------

The plot's **Export…** menu offers **Export figure…** for a figure with its
:ref:`matplotlib script and data <export-figure>`, **Export to GLE…** for a ``.gleplot``
package and **Export plotted data (text)…** for tables to load into other programs.

- **Data only** writes one data table per displayed dataset.
- **Data + fit** writes each data table and a ``.fit`` sidecar for every
  fit shown on that dataset. A dataset with all fits hidden still exports
  its data table.
- **Fit only** writes the shown fit curves. If all fits are hidden,
  **Nothing written** reports “No files were written because no fit is shown on the plot.”

**Export figure…** and **Export to GLE…** also include the fits shown by the plot's **Fits** menu.
A dataset with one visible fit uses the dataset's filename stem for its
``.fit`` file. With several visible fits the stems include the curve labels,
separated by ``__``, for example ``run__model_a.fit``. If labels give the
same filename, numeric suffixes such as ``_2`` keep the files distinct.

Tick **Limit to current x-range** to export only the window you are looking at. Every
file carries the same commented provenance header as the GLE sidecars.
The grouping block states ``Context: source settings at export capture``;
these settings can differ from those used for a retained result.
``Captured result settings: effective_recipe`` identifies the frozen execution
record, or ``Captured result settings: unknown`` when no record is available.
Data sidecars also retain the displayed result's effective recipe when known,
with the actual written units, row selection, and any baked waterfall offset.
GLE script offsets remain distinct from offsets applied to written values.
GLE references the annotated data sidecars directly. Their filenames are
lowercase, with distinct suffixes when labels differ only by case, so each
curve retains its own values and captured recipe.
Nested local source locators and diagnostic prose are omitted from these new
recipe fields; existing user titles and comments are not anonymised. Unsupported
outputs retain their operation-specific metadata with an unknown complete recipe.
After project-source replacement, current exports describe newly computed
observations; retained historical fit summaries keep their original source context.
Byte verification alone does not certify historical arrays or old execution.
Exporting one curve prompts for a filename; exporting several prompts for a folder.

A measuring cursor
------------------

Hovering over a plotted curve snaps the cursor to the nearest data point and reports,
in the status bar:

- the point itself, :math:`t` and :math:`A`;
- the **signal-to-noise** :math:`|A/\sigma|` there — a quick "is this feature real?"
  before you commit to a fit;
- a **parabolic peak**: the sub-bin position and height of a local maximum, fitted
  from the point and its two neighbours. This reads a line in an FFT or MaxEnt
  spectrum, or an avoided-level-crossing (ALC) resonance centre, to better than the bin spacing without
  setting up a fit;
- a **windowed average** :math:`\langle A\rangle \pm \sigma` over the visible
  x-range — the level of a baseline, an asymmetry plateau, or an ALC/repolarisation
  step, with the same error-on-the-mean a time-integral would give.

The readouts appear only on a single-curve view, where the snap is unambiguous; on
stacked subplots the cursor reports its raw position.
