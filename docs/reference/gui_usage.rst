GUI usage
=========

Use this page to find a desktop control or a route through the main window.
For a complete first analysis, follow the :doc:`/getting_started/quickstart`;
for the scientific choices behind a measurement, use :doc:`/workflows/index`.
This reference keeps the detailed controls below the common tasks.

Find your task
--------------

* `Loading data`_ and `Data Browser features`_ — open files, select runs, and
  organise a series.
* `Grouping and bunching`_ — reach the grouping controls; the
  :doc:`grouping walkthrough <grouping_calibration>` explains calibration.
* `Fitting panel`_ — fit one run or a series; :doc:`assessing_a_fit` explains
  how to check a result.
* :doc:`fourier_analysis` — compute and interpret frequency spectra.
* `Fit Parameters panel`_ — plot fitted values across a scan; use
  :doc:`parameter_trending` for the trend controls and model choices.
* `Main plot labels and export`_ and `Exporting data`_ — save a plot or a
  parameter table.
* `Saving and reopening projects`_ — keep an analysis with its source files.

Launching the GUI
-----------------

From the command line:

.. code-block:: bash

   asymmetry-gui
   asymmetry-gui project.asymp
   asymmetry-gui first.asymp second.asymp

Or from Python:

.. code-block:: python

   from asymmetry.gui.app import main
   main()

Pass one or more ``.asymp`` project paths to open them directly on startup,
each in its own tab without leaving an empty **Untitled** tab behind. Duplicate
paths are opened once in order; use ``--`` before a filename that starts with
``-``. Missing, directory, or unreadable paths print an error and exit with
status ``1`` before starting the window.

The splash screen displays **Loading analysis tools...** while Asymmetry
prepares the project window. Click the splash to dismiss it while loading
continues. It also closes when the first project window opens. You can use
the window while Asymmetry loads the fitting solvers in the background.

The first launch after installation takes slightly longer because Asymmetry
lists the available plot fonts. Later launches reuse that list.

Plot titles and axis labels use a bundled font. It covers Latin, Greek and
Cyrillic letters, basic Hebrew and Arabic, units, superscripts and mathematical
text. Characters outside it, such as Chinese, Japanese and Korean, appear as
empty boxes. Legends use a different bundled font that also lacks Hebrew.

Launching Asymmetry again brings the existing window forward and restores it
if minimised. With no project paths, the open project tabs and selected tab
stay as they are. When project paths are given to a running instance, each
file opens in the current tab if it is untouched or in a new tab, and any
project already open is focused instead of opening a duplicate tab. To work
on another project alongside the current one, choose **File → New Project**
and switch between projects using their tabs.

.. _gui-diagnostic-logs:

Diagnostic logs
---------------

Choose **Help → Open Log Folder** to open the logs under the platform's
application-data directory. When an unexpected error reaches the window,
**Unexpected Error** shows the exception and the path to the log. The message
reads “The traceback is in the application log.” and “Use Help → Open Log Folder
to find the log.”

* ``asymmetry.log`` records the application and runtime versions, Python
  tracebacks, Qt warnings and errors, and the messages shown in the **Log
  Panel**. These messages can include local file paths and diagnostic summaries.
  Asymmetry rotates this file as it grows.
* ``native-crash.log`` records the start of each session and any Python thread
  stacks that can be captured after a native crash.

Attach the relevant log files to a bug report opened through **Help → Report an
Issue…**. Review the local file paths and diagnostic summaries, such as
reported reduced χ² values, before sharing.

Main window layout
------------------

.. image:: /_generated/screenshots/main_window.png
   :alt: Asymmetry main window with an EuO temperature scan loaded
   :width: 100%

*Synthetic EuO ferromagnet temperature scan crossing the Curie point at*
*Tc=69 K — six zero-field runs from 30 K up to 90 K (cf. Blundell et al.,*
*Muon Spectroscopy: An Introduction, Oxford University Press, Oxford, 2022,*
*Fig. 6.6). The selected run at 65 K is just inside the ordered phase where*
*the spontaneous-field precession is at its slowest and the critical damping*
*is largest.*

The main window has four main areas:

1. **Data Browser** (left): Table of loaded datasets
2. **Plot Panel** (centre): Interactive plot display
3. **Analysis Panels** (right): Fit and Fourier controls
4. **Log Panel** (bottom) shows status messages and command history. It is
   folded until you click **Show log** in the status bar or choose
   **View → Show Log**, and opens with room for six lines. Problems are marked
   ``[WARNING]`` or ``[ERROR]``. The log follows new messages while it is at the
   bottom. While reading an earlier entry, click **↓ Latest** to resume
   following. With focus in the log, use **Ctrl+Home** or **Ctrl+End** to go to
   either end, and hold **Shift** while navigating to select text.
   Opening a project logs one source-check summary, for example
   ``Project sources: 4 matched, 1 missing.`` Changed, missing, and unreadable
   sources also get an individual message with their role and any known run
   number.

The main window reopens at the size it had when you last quit, maximised if it
was maximised, and in the same position where the desktop allows applications to
place their windows. Most Wayland desktops do not. A window last used on a
screen that is no longer connected opens on an available one. The size and
position are a personal preference and are not saved in projects. Panel sizes
are not remembered.

**View → Reset layout** re-docks every panel, restores the default sizes and
folds the log.
A panel's **↗** button floats it or docks it again. Drag the divider above
the **Log Panel** to adjust its height.

The permanent status bar shows the run selection and the active view. It
also shows the statistic for the open **Single** fit when the fit still
matches the active run and representation. The label identifies the objective,
for example ``χ²/ν`` or ``Residual sum of squares``. For a time-domain χ² fit
with zero residual degrees of freedom, the label reads ``χ²/ν = unavailable``.
Switching to an unfitted run or changing **Bunch** so the fit becomes
**Historical** clears the statistic. Returning to matching data restores it.
In a frequency view the statistic clears when there is no spectrum or when
the plot overlays multiple runs.
Batch completion summaries appear in the log and transient status messages.

**Show log**, at the right of the status bar, counts the messages logged since
the log was last open, for example **Show log (3)**. An unread warning or error
changes it to **⚠ Show log (1 warning)** or **⚠ Show log (2 errors)**; errors take
precedence, and the tooltip lists both counts. Opening the log clears the count,
and the button then reads **Hide log**. Ordinary messages from start-up are not
counted, but start-up warnings and errors are.

.. image:: /_generated/screenshots/single_fit_status.png
   :alt: Permanent status bar showing a fit statistic for the fitted run and an empty statistic for the unfitted run
   :width: 100%

Analysis workflows
------------------

Basic analysis
~~~~~~~~~~~~~~

1. Load your files and select a run in the **Data Browser**.
2. Check metadata, grouping, timing, and corrections with
   :doc:`grouping_calibration`.
3. Inspect the plot, fit a model, and check its residuals and uncertainties.
4. Save the project and keep the source files with it. The
   :doc:`/getting_started/quickstart` walks through this complete route.

Comparing runs
~~~~~~~~~~~~~~

1. Filter by temperature or field, then select the runs to compare.
2. Use **Overlay** or `Waterfall stacking`_ to inspect their differences.
3. If you need to combine compatible measurements, follow :doc:`run_arithmetic`
   and its acquisition and calibration requirements.

Temperature series
~~~~~~~~~~~~~~~~~~

1. Sort by temperature column
2. Step through runs in order
3. Filter by field to isolate specific conditions

Field series
~~~~~~~~~~~~

1. Sort by field column
2. Step through runs in order
3. Filter by temperature for isothermal scans

Loading data
------------

Multiple file selection
~~~~~~~~~~~~~~~~~~~~~~~

1. Choose **File → Open Data File(s)…** or use the toolbar's **Open** button.
2. Select one or more supported data files using Ctrl+Click or Shift+Click.
3. Check the **LOG** for files that could not be loaded, including
   :ref:`run-number-conflicts`.

The **LOG** reports missing run-number intervals when at least three distinct
run numbers load successfully and the sequence has gaps. Two successful
runs can be nonconsecutive without a gap warning. Duplicate run numbers and
files that fail to load do not add to the count.

The data browser shows:

* Run number
* Title
* Temperature (K)
* Magnetic field (G)

The title column narrows to keep the other three in view. A title too long for
it is shortened in the middle, so that the end, which often tells the runs of a
scan apart, stays visible. Hover over it to read it in full.

**+ Column** above the table adds a column of your own; see
:ref:`logbook-columns`.

Use **Options → Use temperature from log** to switch the fixed temperature
column from the scalar/header temperature to the average of the sample
temperature log when a supported log is available. The menu option applies the
same choice to every loaded run and clears any per-run overrides. Temperature
cells whose value comes from a log are shown with red text. Untick the option
to return the column to the scalar/header value.

The value shown here is also the one a batch parameter trend plots against and
exports to TSV: with the option on, a temperature trend uses each run's logged
temperature rather than its parked setpoint — see
:ref:`trend-abscissa-coordinate`.

Data Browser features
---------------------

Sorting
~~~~~~~

Click any column header to sort by that field:

* **Left-click**: Toggle between ascending and descending order
* Numeric columns (Run, T(K), B(G)) sort numerically
* Text columns (Title) sort alphabetically

The sorting is robust and works correctly even after filtering.

.. _data-browser-filters:

Filtering
~~~~~~~~~

Type in the **Filter by run or title** field above the table to find runs. A run
is shown if its number and title together contain every word you type, in any
order and in upper or lower case. The table follows when you pause or press
Return.

To filter by the values of a column, right-click its header; see
:ref:`data-browser-column-filters`. A run must pass the text filter and every
column filter to be shown.

While any filter is active:

* The line below the table says so, for example "Showing 3 of 14 runs, filtered
  by text, T (K)", and **Clear** appears beside the field. **Clear** removes the
  text filter and every column filter.
* A group stays in the browser while any of its runs matches, collapsed or not.
  Its header counts the matches beside its size, such as "3 of 12 runs".
* Groups keep all their runs, and **Fit this group…** still fits the whole group.
* Plots and actions on the selection, including **Remove Selected Entries**, use
  only the selected runs that are shown. A selected group header stands for its
  matching runs, but not for a run of which only a Red or Green row matches.
  Hidden runs stay selected and count again when you clear the filter.

Column filters are saved with the project. The text filter is not.

.. _data-browser-column-filters:

Column filters
~~~~~~~~~~~~~~

.. image:: /_generated/screenshots/data_browser_filter.png
   :alt: Data browser showing three of six runs of an EuO scan, with Clear above the table, beside the T(K) column filter dialog
   :width: 100%

*Right-click filter dialog applied to the T(K) column of the EuO ZF*
*temperature scan, with the three runs at or below Tc=69 K selected to*
*isolate the ordered ferromagnetic phase.*

Right-click any column header to open an Excel-style filter dialog:

1. **Right-click** a column header (Run, Title, T(K), or B(G))
2. A dialog appears showing all unique values in that column
3. **Check/uncheck** values to show/hide rows with those values
4. Use **Select All** / **Deselect All** for quick control
5. Click **OK** to apply the filter, or **Cancel** to abort

Features:

* Multiple columns can be filtered simultaneously
* Filters persist while you work with other data
* The dialog lists the values of the runs in collapsed groups too
* Remove one filter with **Clear Filter** in its dialog, or every filter with
  **Clear** above the table
* Works seamlessly with sorting

Multi-selection
~~~~~~~~~~~~~~~

* Click a row to select it
* Ctrl+Click to add/remove from selection
* Shift+Click to select a range

When more than one dataset is selected, the main plot overlays all selected
runs on the same axes when **Overlay** is ticked in the plot toolbar. See
:ref:`overlay-colours` for the colours and markers.

If **Overlay** is disabled, only the most recently selected dataset is shown.
For a single selected Data Group, Asymmetry keeps the most recently displayed
dataset if it belongs to that group; otherwise it shows the first dataset in
the group.

Viewing data
~~~~~~~~~~~~

Click any dataset row to plot it in the main panel.

Context menu
~~~~~~~~~~~~

Right-click any dataset row to access options:

* **Co-add Selected** (appears when 2+ datasets selected): Pool corrected detector
  counts from the selected datasets into one combined dataset (see
  :doc:`run_arithmetic`)
* **Subtract Selected (signed)…** (appears when 2+ datasets selected): Open
  the **Subtract Selected Runs** dialog (listing the selected runs sorted by
  run number) and subtract every other selected run from the run you choose in
  **Sample (positive) run:** at unit weight in count space
* **Subtract Reference Run…**: Subtract a reference run with automatic exposure
  scaling
* **Separate Combined** (appears when a combined dataset is selected): Break
  apart a combined dataset back into its source datasets
* **Remove Entry** or **Remove Selected Entries**: Delete the selected
  dataset(s)

These options appear contextually based on your current selection.

Data groups
~~~~~~~~~~~

.. image:: /_generated/screenshots/data_browser_groups.png
   :alt: Data browser with a blue user group and a red-grey auto group sharing a marked duplicate row
   :width: 100%

*A user group (blue, "T < Tc — EuO") and an auto-created group (red-grey,*
*"Runs 3003–3005", named the way an ad-hoc batch fit would mint one*
*automatically) sharing run 3003. The shared run renders under its primary*
*(user-group) row and again as a marked copy row under the auto group.*

Selected runs have a stronger blue background and a solid blue marker at the
left edge. A right-pointing arrow beside the run number identifies the current
selected run, which also has a darker background and a wider edge marker.
Other selected runs remain clearly marked when several runs are selected.
Selection stays visible when focus moves to another control. Group headers and
indented run numbers retain group membership, and selected comments use dark text.

A **data group** is a named, ordered collection of runs — a temperature scan,
a field sweep, or any set of runs you want to treat together. Groups organise
the Data Browser *and* drive batch and global fitting: a group is the vehicle
a batch fit runs over, and its owned fit series stay attached to it (see
:ref:`group-bound-series-staleness` in :doc:`parameter_trending`).

Select two or more loaded runs, right-click, and choose **Form Data Group** to
create one; a **Group name:** prompt asks for its display name. Groups appear
as headers in the browser with their member runs nested beneath. A header runs
across the whole width of the table, and its right end stays in view while you
scroll sideways. It gives the group's name, the range that its runs cover and
how many there are, such as ``▾ Cold runs    2 – 50 K  12 runs``. Click the
arrow, or double-click the header, to collapse or expand the group. Runs selected
in a group are selected again when you expand it, unless you have selected
something else since. Double-clicking also selects the group itself.

The range is of the temperatures or fields shown in the **T (K)** and **B (G)**
columns, whichever varies:

* If both vary, it is the quantity the group is ordered by, or both for a group
  ordered by run number.
* If neither varies, or the lowest and highest values read the same in the
  column, no range is given.
* Runs without a value are left out.

The range follows an edited field and a change of temperature or field source.
In a narrow panel the range is dropped first, and then the end of the name.
Hover over the header to read all of it.

A group's context menu (right-click its header) offers:

* **Collapse Group** / **Expand Group** — hide or show its member rows.
* **Rename Group** — change the display name.
* **Ungroup** — dissolve the group. If it owns no fit series this happens
  silently; if it does, a dialog asks whether to **Keep fits** (the owned
  series become standalone, frozen analyses with their last-fitted membership
  as a fixed snapshot) or **Delete fits** (remove the group and its series
  together), with **Cancel** to back out.
* **Fit this group…** — bind the fit dock's Batch tab to this group so the
  recorded series stays attached to it; see :ref:`batch-tab-groups` below.
* **Show series from this group** — filter the Fit Parameters panel to this
  group's series.

Right-click a selection of ungrouped (or already-grouped) runs and choose
**Send to Group** to add them to an existing group — this always *adds* a
membership rather than moving the run out of any group it already belongs to,
so one run can belong to several groups at once (a run in both a field scan
and a temperature scan, say). A run with more than one membership renders
once per group: its entry in every group but the first (its *primary*
membership) carries a small circled-digit marker (①, ② …), and hovering the
marker shows an **Also in:** tooltip naming its other groups. Selecting any
of a run's rows reaches the same underlying dataset, so plotting, fitting, and
co-add never double-count it. **Remove from Group** (or **Remove from
Groups**, for a multi-row selection) removes just the clicked membership;
removing a run's primary membership promotes its earliest remaining copy to
primary.

Two further markers relate to detector grouping (see
:doc:`detector_grouping`): a run released from its grouping profile carries a
trailing **⊗** with an amber run number, and when a run's instrument has
several grouping profiles in the project (one per sample, say) each run's
number is coloured with its assigned profile's identity colour — the same
colour the Grouping window uses for that profile, with runs on the ★
default profile staying plain black — and the tooltip
"Grouping profile: <name>" names it. Right-clicking a run selection then
offers **Assign Grouping Profile** to move the runs to another of the
instrument's profiles.

Batch and global fits over an ad-hoc run selection (not bound to a group)
automatically create — or, for an identical run set, reuse — a group for the
fit, so every recorded batch series always has an owning group. These
**auto-created** groups are named from their run range (e.g. "Runs
1001–1010") and paint in a red-grey tint distinct from the blue used for
groups you name yourself, so the two are easy to tell apart at a glance;
renaming an auto-created group promotes it to an ordinary (blue) group.

.. _phases-within-a-group:

Phases within a group
~~~~~~~~~~~~~~~~~~~~~~

.. image:: /_generated/screenshots/data_browser_phases.png
   :alt: Data browser showing a temperature-scan group split into two coloured phases with one excluded run
   :width: 100%

*A temperature-scan group the Global Fit Wizard has partitioned into two*
*phases, plus one run at the top end the partition left out of both.*

When you **Apply phases** from the Global Fit Wizard's Phases step (see
:ref:`global-fit-wizard-transitions` in :doc:`global_fit_wizard`), the series
group gains one nested sub-group per phase — a contiguous run of the series
sharing one template and one Global/Local assignment. A phase renders as a
sub-header beneath its parent group, indented one level deeper than an
ordinary group header: a collapse chevron, a stripe and name in the phase's
colour, and at the right its range, run count and an ⓘ indicator
(``▾ Phase I    1.8 – 16.0 K  3 runs ⓘ``). The range is the one recorded when
the phase was defined, in the coordinate the phases were ordered by; it does not
follow later edits. Phase names are Roman
numerals in sweep order — Phase I is the coldest (or lowest-field) phase —
and each phase keeps a stable identity colour from a five-colour, cold-to-hot
palette that cycles for a sixth phase and beyond.

A phase's member rows sit beneath its sub-header, each carrying a 4 px stripe
in the phase's colour down its left edge (never a background tint, which
would fight with row selection and filtering). Phase membership is a
*refinement* of the parent group's membership, not a second, independent one
— a run in a phase never renders twice and never carries the ①-style
"also in" marker a genuine multi-group membership does. A run the partition
did not assign to any phase renders after the phases, as a direct member of
the series group again: italic, with a hatched grey stripe in place of a
phase colour, and a Title-column badge reading "excluded · looks like a
different phase". Selecting the series header's row selects every run,
phases and excluded members alike; selecting a phase header selects just that
phase's runs.

Right-click a phase header for **Collapse Phase** / **Expand Phase**,
**Rename Phase**, **Fit this phase…** (bind the fit dock's Batch tab to this
phase), **Show series from this phase** (filter the Fit Parameters panel to
its series), and **Ungroup**, which dissolves every phase of the partition at
once (the same keep-fits/delete-fits choice as an ordinary group). Right-click
a run inside a partitioned series for **Move to phase ▸** — a submenu listing
every phase (with its swatch and a check mark on the run's current phase) plus
**Exclude from phases** — the manual override for a boundary the wizard placed
one run off; moving a run marks both the losing and gaining phases' series
stale (see :ref:`group-bound-series-staleness` in :doc:`parameter_trending`).

Click a phase header's ⓘ for what its compact header leaves out: the
template it was fitted with (**Model**), how that fit went (**Global fit**,
e.g. ``converged · 1.04 · high``), which parameters are shared across the
phase (**Shared**), the estimated break at each end of the phase
(**Boundaries**), and when and how the partition found it (**Found by**, e.g.
``2026-09-06T09:00:00 · 1 breaks · gains 12.4``) — plus the same **Fit this
phase…** / **Show series** / **Rename** actions as the context menu. The
series header's own ⓘ instead summarises the whole partition — how many
phases and transitions it has (``2 phases · 1 transition``) and when each
phase was found — since "how is this scan split?" is a different question
from "what happened in this phase?".

.. _period-rows:

Red and Green periods of a run
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: /_generated/screenshots/data_browser_periods.png
   :alt: A two-period run expanded into a Red and a Green row, with both periods overlaid on the main plot
   :width: 100%

*Both periods of one simulated silicon run, selected in the Data Browser and*
*overlaid on the main plot.*

A run that holds two periods has one row, which follows the run's
:ref:`RG Mode <two-period-rg-mode>`. Click the ``▸`` beside its run number to
show two more rows beneath it, each held to one period: ``103277/1`` with a red
**R** chip and ``103277/2`` with a green **G** chip. Click ``▾`` to hide them
again.

Right-click a two-period run or either of its period rows for:

* **Select Both Periods**: show and select the Red and Green rows of each
  selected run
* **Select Red in All Runs** and **Select Green in All Runs**: show and select
  that period of every two-period run in view, leaving out runs that a filter
  or a collapsed group hides

Tick **Overlay** in the plot toolbar to draw the selected periods together.

A period row takes the run's grouping profile, or a copy of its override, when
it is first shown. It can then be fitted, grouped and exported like any other
row. Changing **RG Mode** changes only the run's own row, and editing the
grouping from a period row leaves the profile's **RG Mode** as it was. On a trend
or integral scan plotted against run number, both periods sit at the run's own
number. A value typed on the run in a :doc:`custom column <logbook>` also applies
to both period rows, unless a period row has its own.

Removing the run removes its period rows. Loading its file again cuts them
from the new counts and keeps them in their groups, with any custom-column values
of their own. Combining the run with others sets its period rows aside
until **Separate Combined** restores the run. A row records its original run and
period, so a saved project reopens each row on the same period.

Each period row holds a run number of its own, normally the run's number followed
by ``001`` or ``002``. If you load a run that has that number, the period row
moves to a free one. A period row that a fit, spectrum or group uses keeps its
number, and the file is refused with a message in the log.

A set made with **Map periods…** expands in the same way. Its rows are labelled
``77/Red`` and ``77/Green``, since each can pool several acquired periods. The
separate rows of a run with three or more periods do not expand.

Co-adding and subtracting datasets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To pool detector counts across repeated measurements:

1. Select 2 or more datasets (Ctrl+Click or Shift+Click)
2. Right-click any selected row and choose **Co-add Selected**
3. A new combined dataset appears at the position of the first selected dataset
4. Display shows run numbers combined: ``3077 + 3076``

**Co-add Selected** calls ``combine_dataset_runs``
to **pool corrected, aligned detector counts** and their retained variances
before applying group background once, binning counts, and forming one combined
asymmetry ratio — it does *not* average separately reduced asymmetry arrays.
Each source retains its own timing, exposure, and file deadtime coefficients;
the selected datasets must share compatible authored grouping intent, or
co-adding is refused and the source rows stay unchanged. Right-click also offers
**Subtract Selected (signed)…** and **Subtract Reference Run…**; see
:doc:`run_arithmetic` for the count-space arithmetic, compatibility checks, and
uncertainty propagation.

Separating combined data
~~~~~~~~~~~~~~~~~~~~~~~~

To restore a combined dataset's constituents:

1. Select the combined dataset (display shows combined run numbers)
2. Right-click and choose **Separate Combined**
3. The combined entry is replaced by its source datasets at the same position,
   retaining the combined row's active grouping settings

Grouping a combined dataset edits its hidden source datasets behind the scenes,
then rebuilds the combined row from those updated sources.

Deleting datasets
~~~~~~~~~~~~~~~~~

To remove a dataset from the browser:

1. Select one or more datasets
2. Right-click and choose "Remove Entry" or "Remove Selected Entries"
3. Alternatively, press the **Delete** key

This removes the datasets from the browser. Reload them with
**File → Open Data File(s)…**.

Exporting the logbook
~~~~~~~~~~~~~~~~~~~~~

Use the **Export logbook** toolbar button (immediately after **Open**) to write
the current Data Browser contents to a file.

Export behaviour:

* Exports the currently active Data Browser columns, including dynamic columns
   added from **Run Info**.
* Preserves data-group organisation by writing a section header for each group.
* Includes datasets hidden by filters and collapsed groups.
* Writes section headers and data rows with a consistent column count so header
   labels and values align cleanly.

Formats:

* **TSV (recommended, default)**: Fastest export path and best choice for large
   logbooks. Opens directly in spreadsheet tools with clear column alignment.
* **RTF**: Rich text output with italicised **T** and **B** header labels.
   Useful for report-style sharing, but slower than TSV for large tables.

Default filename:

* If the current project has a name (for example ``My_Project.asymp``), the
   default export filename is ``My_Project_logbook.tsv``.
* If no project name is available, the default is ``logbook.tsv``.

Plot panel controls
-------------------

The plot panel displays the selected dataset(s) with error bars.

.. _gui-usage-axis-limits:

Axis limits
~~~~~~~~~~~

Each axis — X and Y — is independently either **Auto** (it follows the data
on every redraw: a run switch, a recomputed spectrum, a view-mode change) or
**Held** (it keeps its value while the displayed quantity stays the same).
Browsing holds the window by default, so you can compare the same window
across a run series. Use **Auto X** or **Auto Y** to follow the data.

* **X min/max**: Time axis range (μs)
* **Y min/max**: Asymmetry axis range
* Press **Enter** after editing any limit value to apply immediately —
  typing a value holds that axis and turns off its **Auto X** / **Auto Y**
  button
* Click **Auto X** to make the X axis follow the data; click **Auto Y** to do
  the same for Y
* **Pan** and **Zoom** are the four-way-arrow and magnifier icon buttons at
  the right end of the second toolbar row (hover for their names); click one
  to drag the view or drag a box to zoom, and click it again to stop

Auto-Y uses points inside the currently selected X range and prefers reliable
foreground points (excluding undefined/low-confidence bins when available). On
the Frequency-domain plot, **Auto X** frames the spectrum sensibly — the
dominant line, or the field-derived Larmor window — rather than the full
Nyquist span. The very first plot in a new session has nothing held yet, so
it frames from the data even with both Auto buttons off — an axis with
nothing held simply takes the data's frame, no toggle needed.

Held Y limits also avoid recalculating the statistical Y bounds when browsing
or redrawing dense spectra, including overlays and subplots. Bounds are
prepared when **Auto Y** is enabled, an axis first receives data, or the
displayed quantity changes, such as switching from asymmetry to raw counts,
or from a **MaxEnt** to an **FFT** spectrum.

A **Zoom** or **Pan** gesture holds only the axis (or axes) it actually
moved: a horizontal-only zoom leaves **Auto Y** exactly as it was, and a
vertical-only pan leaves **Auto X** alone. Re-enable either button at any
time to release that axis back to following the data.

Default limits automatically adjust to fit the data including error bars,
with 5% padding.

A blank canvas preserves the held ranges. When data returns, a held axis
keeps its range for the same quantity and reframes when the quantity changes.
Closing a project or starting a new one resets held limits. Reopening a
project restores each axis's Auto/Held state, held range, and quantity. The
first spectrum reframes a held Y axis when its saved ordinate or density
scale differs, including when the project records only the density factor.

.. _gui-usage-saved-views:

Saved views
~~~~~~~~~~~

At the right of the main toolbar, **SAVED VIEWS** and **BUNCH** sit above
their controls. If the window is too narrow, use the overflow button at
the right edge to reveal the hidden controls.

In **F-B asymmetry**, the **SAVED VIEWS** buttons **1**,
**2**, and **3** switch between three views in the current project. The
first visit to a slot starts with the current view. Changes to **BUNCH**,
axis limits, **Auto X**, and **Auto Y** are kept in the selected slot as
you work. Axis limits retain their subplot when several projections are
displayed.

On a run change, a held axis keeps its range and an automatic axis follows
the new data. Saving the project keeps all three slots and the current
selection. The fit window and the run's recorded grouping are independent
of the saved view.

The numbered buttons are disabled in other representations. **BUNCH**
is also available in **Individual groups** and **Raw counts**.

Connecting data points
~~~~~~~~~~~~~~~~~~~~~~

Fast oscillations can be easier to follow with **View → Plot display → Connect
data points** enabled. Thin short-dashed segments join neighbouring samples
as a guide to the eye; points and error bars remain visible above the stronger
solid fit curves. Fits have explicit ``Fit:`` legend labels, and each data
legend glyph includes its marker, error bar, and connector.

The setting applies to **F-B asymmetry** and **Individual groups**, including
projections, overlays, and waterfall plots. It is unavailable for **Raw counts**,
integral scans, frequency spectra, and reconstruction diagnostics. Each project
saves its own setting; new projects and older files start with it off.

.. image:: /_generated/screenshots/data_connectors.png
   :alt: Short-dashed data connectors and a stronger solid fit to synthetic EuO precession
   :width: 100%

*Synthetic EuO precession at 30 K, with a weighted oscillatory fit. The
straight sample-to-sample guide and smooth fit remain distinct.*

Connectors never cross non-finite or excluded samples, confidence-category
boundaries, or different traces. A time reset or a step exceeding 1.5 times
the median positive source time step breaks the guide at a sampling gap.
Only straight display segments are added; no observations are smoothed,
created, or extrapolated.

Dense-data display (decimation)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Very dense traces (e.g. high-resolution ROOT histograms or many-point
spectra) are *display-decimated*: only a bounded number of points is
rendered so panning, zooming, and switching runs stay responsive. A small
corner chip — for example ``4.0k of 1.2M pts`` — counts the observation
markers and error bars when they are decimated, and disappears once you zoom
in far enough that every visible point is drawn. Connector geometry has a
separate display-resolution budget.

Decimation affects the display only. Fits, transforms (FFT, MaxEnt,
moments), and numerical exports always use the full-resolution data.

Time-domain scatter is decimated by uniform sampling, which is an unbiased
visual sample of noisy data. Frequency-domain spectra instead keep the
minimum and maximum of each display bucket, so a narrow spectral peak can
never vanish from the screen.

Data connectors use a separate selection from the source, with two horizontal
buckets per physical pixel. Each uninterrupted bucket retains the first, last,
minimum, and maximum samples in source order (`M4 selection
<https://www.vldb.org/pvldb/vol7/p797-jugel.pdf>`_). Zooming, panning,
resizing, or changing display scale selects again from that source; close
zooms draw every eligible sample and retain a clipping neighbour at each edge.
The uniformly sampled marker subset is never used to construct connectors.

At unresolved scales the connector shows a dense range, rather than suggesting
a slow oscillation. The short-dashed overview can look lighter or less noisy
than the full path because omitted wiggles change stroke density and dash
placement. M4's binary-line guarantee does not imply pixel-identical dashed,
antialiased output. The overview does not establish the number or phase of unresolved cycles;
zoom in to inspect them. Disabling **Options → Enable plot decimation** draws
the full visible source path as well as all visible markers and error bars.

Raster figure exports select connector geometry at the output pixel resolution.
Vector and GLE figure exports draw the full visible connector path. **Export figure…**
joins every bin in the exported data, in each of its formats. All keep the
selected short-dashed style, with points, error bars, and solid fits; numerical
exports add no interpolated samples. GLE uses its native short-dash pattern
and opaque strokes, with a combined line/marker legend glyph; error bars remain
in the plot. Its scientific data tables retain the original observations,
separately from the gapped display paths and script-level waterfall offsets.
Published plot arrays and their artists
are reused for viewport changes; changing data, grouping, bunching, projections,
frames, labels, annotations, or fits publishes a new view.

Legend label field
~~~~~~~~~~~~~~~~~~

Use the **Label** dropdown (left side of toolbar row 2) to choose how each selected run
is labelled in the legend:

* **Run** (default)
* **Field (G)**
* **Temperature (K)**
* **Comment**

The same **Label** dropdown is available on the frequency (FFT / MaxEnt)
toolbar and labels the overlaid spectra there, including custom columns such
as an **Angle (°)** field. The time-domain and frequency views keep their own
independent **Label** selection.

If the selected metadata value is unavailable for a run, Asymmetry
automatically falls back to the run label.

**Overlay** (to the right of **Label**) controls whether multi-selection and
group selections are drawn together on one set of axes, or reduced to one
dataset view as described above in **Multi-Selection**.

For single-dataset views, the main plot also shows the active grouping
``alpha`` value above the canvas when one is available. The overlay is hidden
for multi-dataset comparisons.

.. _waterfall-stacking:

Waterfall stacking
~~~~~~~~~~~~~~~~~~

.. image:: /_generated/screenshots/waterfall_overlay.png
   :alt: Waterfall-stacked time-domain overlay of a generic LF decoupling series
   :width: 100%

*A five-field synthetic LF Kubo–Toyabe decoupling series (illustrating the*
*longitudinal-field decoupling regime explored on real data in*
:doc:`/workflows/lf_decoupling_dynamics` *), with*
**Waterfall** *enabled. Each field's trace sits on its own shifted baseline.*
*Every export reproduces these vertical offsets.*

An overlay of several runs is easiest to compare when every trace shares one
baseline, but that is exactly what makes closely-spaced curves hard to read
apart. **Waterfall** (next to **Overlay**, both on both the time-domain and
frequency-domain plot panels) resolves this by shifting each trace vertically
by a uniform per-trace offset :math:`i \cdot \Delta`, so an *n*-run overlay
reads as *n* cleanly separated curves stacked bottom to top in selection
order.

Waterfall only makes sense once there is more than one trace to separate, so
its checkbox tracks **Overlay**: it stays disabled and unchecked until Overlay
is on, and switching Overlay off unchecks it again. Stacked-subplot views —
Individual Groups and other multi-axis layouts — are unaffected; waterfall
only ever modifies the single-axis overlay.

The spacing Δ is automatic by default: 1.4× the median robust span (98th minus
2nd percentile of the finite samples, which ignores a handful of
saturation/outlier bins) across the traces about to be drawn, measured over
the displayed x-range rather than the full arrays — an FFT magnitude spectrum
keeps a long near-zero tail beyond the framed peak region that would otherwise
shrink Δ to a fraction of the visible spans. Neighbouring curves therefore
clear each other with a little breathing room without any tuning; zooming
afterwards does not re-space an already-drawn stack.
To fix Δ manually instead, type a value into the field that appears beside
the checkbox while **Waterfall** is on — its placeholder reads ``Auto``, and
clearing the field (leaving it blank) returns to automatic spacing.

In the time domain, each stacked trace also gets a faint horizontal hairline
at its own shifted zero, so a curve's depolarisation or oscillation reads
against its own reference rather than the axis origin. Frequency-domain
waterfalls stack the same way but skip the hairline, since a spectrum already
sits on its own zero baseline.

In both plot panels, **Export plotted data (text)…** adds the displayed
vertical offset to the data and fit values. With **Data + fit**, the
``.dat`` and ``.fit`` files for a trace carry the same shift. Frequency or
time coordinates and uncertainties retain their original values. **Limit to
current x-range** selects rows within the visible window.

**Export figure…** applies the vertical offsets in its Python script and draws
each trace's shifted zero. Its ``.dat`` and ``.fit`` files hold the unshifted values.

**Export to GLE…** applies the vertical offsets in the script with GLE
``let`` statements. The ``.dat`` and ``.fit`` sidecars hold the unshifted
values. In every export, the ``waterfall offset:`` header records each
nonzero shift.

The waterfall setting — on/off and the manual Δ (or automatic, if left
blank) — is saved per plot panel in the project file and restored on reopen.

Run Info and metadata columns
-----------------------------

Use **Get Info** (context menu on a run) to open the Run Info window.

Primary Run Info table
~~~~~~~~~~~~~~~~~~~~~~

The primary table shows key run parameters in four columns:

* **Include in Data Browser** (checkbox)
* **Field**
* **Value**
* **Log Plot**

Ticking a checkbox adds that field as a dynamic column in the Data Browser.
Unticking removes it.

Known summary fields use friendly Data Browser headers rather than raw metadata
paths. For example, ``run_info.points`` appears as **Points**, and
``nexus_fields.sample.shape`` appears as **Orientation**.

For parameters backed by time-series NeXus logs, a **Plot** button appears in
the right column and opens the full log trace. NeXus sample-temperature logs
follow the same Data Browser rule as PSI and ROOT logs: the fixed
**Temperature (K)** column uses the scalar/header temperature by default, and
switches to the log mean while **Options → Use temperature from log** is
enabled. The menu option applies to every loaded run. The **Temperature (K)**
include checkbox in Get Info overrides only the run whose Get Info window is
open, so it can be used to make per-dataset exceptions after setting the global
option. Temperature values shown in red are using log averages.

PSI-BIN ``.mon`` temperature logs are exposed through the same time-series
path. When a matching sidecar is loaded, the summary **Temperature (K)** row
gets a **Plot** button and the individual channels are listed in Advanced as
``nexus_time_series.psi_temperature/Temp_<channel>.mean`` rows.

MusrRoot ROOT slow-control histograms are handled in the same way. If the file
contains ``histos/SCAnaModule/hSampleTemperature``, Get Info shows the average
temperature from that histogram, provides a **Plot** button, and lets the
**Temperature (K)** checkbox replace the Data Browser's default header
temperature with the log mean for that run only. FLAME ROOT files can store the
same information under sensor names such as ``SAM_ts_value``; when the header
temperature references that sensor, the **Temperature (K)** row uses it for
the log plot.

Advanced subwindow
~~~~~~~~~~~~~~~~~~

Click **Advanced** to open a separate, scrollable subwindow containing a full
metadata table with the same include-checkbox and log-plot behaviour.

This allows promoting any advanced NeXus field into the Data Browser without
leaving the Run Info workflow.

For PSI-BIN temperature sidecars, Advanced also lists ``psi_temperature_log``
provenance fields, including the source ``.mon`` path and the
``Mantid LoadPSIMuonBin-compatible`` reader provenance.

For MusrRoot slow-control logs, Advanced lists ``musrroot_slow_control_log``
provenance fields and ``nexus_time_series.musrroot_slow_control/...`` summary
rows.

The Advanced window now includes a search box, so you can filter the metadata
table by field name or rendered value before adding a column or opening a log
trace.

Grouping and bunching
~~~~~~~~~~~~~~~~~~~~~

Grouping configuration is opened from **Grouping** (toolbar/menu). Supported
raw data runs use the full **Grouping** dialog, seeded with detector labels
and per-detector ``t0`` values from the file when those metadata are available.

This keeps fit inputs consistent with the run grouping settings and project
state.

When you open the Grouping dialog from a run selection, the currently selected
datasets are pre-ticked in the dialog. When loading new runs into an existing
project, Asymmetry reuses the grouping payload from the highest run number
with a well-defined grouping in the Data Browser. This template applies only
when the incoming run has the same resolved instrument and detector
configuration. Otherwise, the incoming run keeps its file grouping and the
**Log** reports why, as in this example.

.. code-block:: text

   Run 17294: skipped project grouping because the instrument or detector configuration does not match the template.

If Asymmetry cannot reduce the selected run because its grouping is invalid,
the plot displays the grouping error.

Full Grouping dialog
~~~~~~~~~~~~~~~~~~~~

The **Grouping** window (**Grouping** toolbar button or **Analysis → Grouping…**)
splits into **Grouping and timing** (detector groups, preset, :math:`t_0`, good
bins, binning, **Exclude Detectors**, and period controls) and **Corrections**
(collapsible **Deadtime**, **Background**, **α (detector balance)**, and
**β (asymmetry balance)** cards) above a live asymmetry preview. Changing
binning or corrections refreshes both the displayed curve and the dataset
passed to the fitting panel. See :doc:`grouping_calibration` for the guided
walkthrough and :doc:`detector_grouping` for the full profile, timing,
deadtime, background, and calibration reference.

Detector Layout editor
~~~~~~~~~~~~~~~~~~~~~~

Click **Detector Layout…** in the Grouping window to open the visual detector
schematic editor for supported instrument layouts (ISIS **HiFi**, **MuSR**,
**EMU**, and PSI **FLAME**, **GPS**, **HAL-9500**, among others — see
:doc:`instruments/index` and :doc:`detector_grouping`). Instrument recognition
uses saved instrument state, run metadata, recognised detector labels, or
filename tokens; **detector count alone does not identify an instrument** (for
example, both ISIS MuSR and HiFi have 64 detectors, so an unidentified
64-detector file uses a generic layout until you choose an instrument in the
dropdown).

When vector-polarisation grouping is active (six canonical groups
``Pz Forward`` / ``Pz Backward``, ``Py Top`` / ``Py Bottom``, ``Px Left`` /
``Px Right``), the main plot header shows a **Polarization** dropdown (**x**,
**y**, **z**, or **All** stacked subplots), and the Grouping window's
**α (detector balance)** card shows per-axis ``alpha_x`` / ``alpha_y`` /
``alpha_z`` controls with individual **Estimate α** buttons and an
**Estimate All α** button. The main-plot Y limits are remembered separately
for each axis (read-only in **All** mode, where the header hides the single α
readout; saving a project with **All** active restores all three subplots on
reopen). See :doc:`vector_polarization` for the full vector workflow.

.. _two-period-rg-mode:

Two-period RG mode
~~~~~~~~~~~~~~~~~~

For two-period runs, the Grouping window's **RG Mode** row offers **Red**,
**Green**, **G minus R** (difference in asymmetry space), and **G plus R**
(pooled counts before asymmetry); multi-period runs also show **Map periods…**
(see :doc:`data_reduction/period_mapping` and :ref:`selecting-periods`). To see
both periods at once, show the run's :ref:`Red and Green rows <period-rows>`.

.. _overlay-colours:

Overlay colours and markers
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Colour names the run and the marker names the period:

* One run on its own is drawn in its period's colour: red, green, blue for
  **G minus R** or purple for **G plus R**. An overlay of both its periods is
  therefore red and green.
* Two to eight runs each take one colour. None of these is the red or green of a
  period, so several runs in the same period stay distinguishable.
* More than eight runs take steps from dark to light in the order in which
  they are overlaid.
* Detector groups or projections of one run overlaid on the same axes take
  separate colours, as runs do.
* When an overlay shows different periods, filled circles mark **Red**, open
  circles mark **Green** and crosses mark **G minus R** or **G plus R**.
  Frequency spectra and fit curves use a solid line for **Red**, a dashed line
  for **Green** and a dotted line for the two combinations.

Exported figures of an overlay use the same colours, markers and line styles.

Low-count tail display
~~~~~~~~~~~~~~~~~~~~~~

At late times, grouped counts can become very small. Asymmetry bins with a
non-positive denominator :math:`F + \alpha B` are treated as undefined and are
not drawn in the main plot.

Bins with very small but positive denominator may still show large
point-to-point variation (including values near :math:`\pm 100\%`), which is
expected for low-statistics tails.

Main plot labels and export
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The main plot supports interactive labels, and exports the displayed dataset or
overlay as a figure or as text.

For full detector schematics and vector grouping reference material, see
:doc:`detector_grouping` and :doc:`vector_polarization`.

**Interactive labels**

* Click **Add Annotation**, then click on the plot to place text at that data
   coordinate.
* Drag a label with the mouse to reposition it.
* Double-click a label to edit its text.
* Right-click a label to delete it.

**Exporting plots and plotted data**

Main-plot export is driven directly from the plot toolbar, using:

* **Export…** menu button offering **Export figure…**, **Export to GLE…** and
  **Export plotted data (text)…**
* **Format:** dropdown (``PDF`` or ``EPS``) for compiled GLE output only

.. _export-figure:

**Export figure…** draws the plot with matplotlib and writes a ``<name>.mplplot``
folder that redraws it. Nothing else needs to be installed. Choose PDF, SVG, PNG
or EPS in the save dialog's list of file types.

.. code-block:: text

   lf_series.mplplot/
     lf_series.py          the script that draws the figure
     run_5201_main.dat     observations, with their reduction header
     run_5201_main.fit     the fit curve, with its fit record
     lf_series.pdf         the figure

To change the figure, edit the script and run it with Python. It needs only
matplotlib 3.8 or later and NumPy, so the folder can be sent to someone who does not
have Asymmetry. The settings at the top of the script control fonts, ticks and line
widths, and there is one line for each series below them.

EPS has no transparency, so the script of an EPS figure draws each translucent fill
as its colour over white. This affects uncertainty bands, component stacks and phase
shading. Where these fills overlap, the one drawn last hides the others; choose PDF,
SVG or PNG to see them through each other. The **Figure Preview** shows the colours of
the EPS. To get an EPS of a figure saved in another format, export it again as EPS
rather than changing the file name in the script.

The figure shows what the plot shows: single runs, overlays, **Waterfall** stacks,
projections, **Raw counts** with **Log scale**, **Individual groups**, spectra with
their uncertainty bands, the fits chosen in the **Fits** menu, and annotations. Axis
limits and labels are those of the plot. A single run is drawn in black with a red
fit. The fit-range shading and the field marker of a spectrum are left out.

The ``! columns:`` line of each data file names its columns. Two are added when the
figure needs them:

* ``low_count`` is 1 for bins drawn in grey because they hold few counts.
* ``segment`` numbers the runs of bins that **Connect data points** joins. It is -1
  for a bin that is not drawn.

The files keep every bin of the plotted data. A bin whose error is not a finite number
is left out of the figure, as it is on screen.

If the folder already exists and is not empty, **Replace figure folder?** asks before
replacing it. The earlier folder moves to the system trash once the new one is
complete. If it cannot be moved there, it is kept beside the new one and the
preview names it. A failed or cancelled export leaves the earlier folder as it was.

The **Figure Preview** window shows the result. It has the same controls as the
**GLE Plot Preview** described below. If the figure could not be drawn, **Details**
shows why.

.. image:: /_generated/screenshots/figure_preview.png
   :alt: Figure Preview window with a waterfall of four synthetic runs and their fits
   :width: 100%

**Export to GLE…** writes a self-contained ``<name>.gleplot`` folder by default. That
folder contains the ``.gle`` script plus the per-dataset sidecar files for the
currently displayed datasets. This works for:

* Single-dataset views
* Multi-selection overlays (all selected datasets currently plotted)
* **Raw counts** and **Individual groups** subplots

What is exported:

* Data as markers with error bars (no connecting lines unless **Connect data points** is enabled)
* Fit curves as lines when a fit overlay is available
* User plot labels/annotations (same text and coordinates)

Output files and naming inside ``<name>.gleplot``:

* ``<name>.gle`` for the exported script
* ``<label>.dat`` for each exported dataset (coordinates, observations, errors)
* ``<label>.fit`` for each exported fit curve when present
* file stems use the detector group name for grouped counts and the selected
  **Label** field value for other plots. The stems are sanitised, lowercased,
  and given distinct suffixes for duplicates. Projections add ``_px``, ``_py``
  or ``_pz``, and rotated ones ``_px_rotated`` or ``_py_rotated``.

A projection keeps its y label and limits from the plot, whether it is shown
alone or with others, in the laboratory or the rotating frame.

The data and fit files of **Export figure…** use the same names and headers, with names
shortened if the label is very long. The ``.dat`` sidecar includes structured comment headers describing the run
and source settings captured for export, including run number,
title/comment timestamps when available, histogram/binning information,
forward/backward grouping, alpha, good-bin limits, bunching, and deadtime
correction state.

For **Raw counts** and **Individual groups**, **Export plotted data (text)…**
and **Export to GLE…** write one data table per detector group. The
headers identify the source run, detector group, effective display bunching
factor, time in microseconds, and the quantity (**Counts** or
**Lifetime-corrected counts**). They also report the grouped reduction's
deadtime correction outcome. GLE uses the same quantity on each y-axis.
When the plot combines fitted bins, the fit file describes the interpolation
used to draw the count overlay at that resolution.

The grouping block states ``Context: source settings at export capture``.
Its editable source settings are separate from the result's immutable
``effective_recipe``. ``Captured result settings: effective_recipe`` identifies
that authority. The ``.dat`` files from **Export plotted data (text)…** and the
``.dat`` sidecars from **Export to GLE…** add **Effective reduction**
comments with recorded instrument, F/B detector groups, α, t0, good bins,
deadtime, background and bunching. F/B group entries are zero-based slots in
the histograms concatenated in constituent order. The Grouping window uses
one-based detector channel numbers. Aligned t0 and good-bin limits are
zero-based bins on the aligned native grid, whose origin can shift when
subtracting a reference run.

The comments give base bunching and later bunching selections separately.
Each selection's zero-based, half-open bounds index the bins entering that
step after any earlier selections. Period and constituent labels identify
settings that apply to specific inputs. If the recorded instrument disagrees
with a constituent or a constituent's instrument is unavailable, known
instruments appear with their constituent labels. For a single direct
acquisition, the comment can report the recorded ``grouping profile`` as
instrument provenance. The comments carry no source paths.
The ``! effective_recipe:`` JSON also records the export range and any baked
offset. Rotating-frame parameters appear in ``! display_transform:`` when recorded.
``Captured result settings: unknown`` identifies results with no captured recipe.

.. _export-fit-provenance:

Every ``.dat`` and ``.fit`` file names the Asymmetry version that exported it.
The ``.fit`` header also describes the saved fit that the curve was drawn from:

.. code-block:: text

   ! Exported by Asymmetry 0.31.0
   ! Fitted by: Asymmetry 0.30.0 (computation revision 33)
   ! Model: A_1*exp(-Lambda*t) + A_bg
   ! Fitted range: 0 to 8 µs
   ! chi^2 = 508.59847
   ! chi^2/nu = 1.0662 (nu = 477)
   ! Parameters:
   !   A_1    = 24.117238 +/- 0.1963 %       local
   !   Lambda = 0.38767627 +/- 0.00279 µs⁻¹  global
   !   A_bg   = 10 %                         fixed

* The statistic carries the name of the quantity that was minimised, such as
  ``Poisson deviance`` for a fit to counts.
* The last column gives the role of a parameter in a series or grouped fit:
  ``global``, ``per set``, ``local`` or ``fixed``. A parameter shared through a
  joint fit reads ``shared as`` and the shared name. A fixed parameter has no
  error.
* The curve of a parameter trend marks each coefficient of a cross-group fit as
  ``global``, ``local`` or ``fixed``. ``role not recorded`` means that the project was
  saved by a version that did not keep this. Refit the groups to add it.
* The fitted range of a trend has the unit of the x axis it was fitted on, such as
  ``K⁻¹`` for a fit against 1/T. It has no unit when the axis has none, or when the
  unit does not follow from the transform, as for ln T.
* The block is the same before a project is saved and after the fit is reopened.
* ``not recorded`` marks a fact that the fit does not hold, which can happen for
  fits made by older versions.
* A curve drawn with **Preview** gives its model and ``Preview: not fitted``.

Compilation behaviour:

* If ``gle`` is available, Asymmetry compiles the ``.gle`` inside the export
  folder to the selected format from the **Format** dropdown.
* If ``gle`` is not available, Asymmetry still saves the ``.gle`` and sidecar
  files so you can compile later.
* If ``gleplot`` regenerates matching ``.dat`` files while saving, Asymmetry
  rewrites the metadata-rich sidecars afterwards so those headers are retained.

Exports use gleplot 6.1.1. Curves join samples with straight segments rather
than spline smoothing. PDF, EPS, PNG and JPG exports draw a single uncertainty
band or a single model's component stack as opaque colours over white. These
figures use GLE's native renderer and default font. Phase shading sits behind
fills and data, with bands and boundary lines spanning the full plot height,
including logarithmic and dual-y plots, without setting the y-axis range.

Independent uncertainty bands or component stacks sharing a plot retain true
transparency because their fills can overlap. SVG also retains transparency,
including its PDF preview companion. Figures requiring transparency use Cairo
and the compatible Computer Modern Typewriter font (``texcmtt``), preserving
literal punctuation such as ``|F|``. EPS cannot retain true transparency;
Cairo may rasterise those translucent regions. Script-only exports use the
same backdrop policy as the selected format.

The **GLE Plot Preview** window displays the compiled vector figure. Use
**Fit to window**, **Zoom in**, **Zoom out**, and **100%** to inspect the plot.
Drag with the middle mouse button to pan. **Details** shows the saved files.
The window is non-modal. EPS exports include
a PDF companion used for the preview. The configured **Setup ▸ GLE Setup…**
compiler is used. Generation and compilation run in the background; **Close**
cancels an active export. Without GLE, the script and sidecars are still saved.

.. image:: /_generated/screenshots/gle_plot_preview.png
   :alt: Zoomable vector preview of synthetic observations and parameter-model components
   :width: 100%

Fitting panel
-------------

.. image:: /_generated/screenshots/fit_wizard_gkt.png
   :alt: Single-dataset fit with a converged Gaussian Kubo–Toyabe model on generic fields
   :width: 100%

*Converged static Gaussian Kubo–Toyabe fit on a synthetic ZF Gaussian-field*
*dataset with an illustrative Δ ≈ 0.39 μs⁻¹. The model assumes static,*
*isotropically distributed Gaussian local fields; no material is specified.*

The fitting panel provides an interactive interface for fitting models to your data.
It is located in the right dock area next to the plot panel, with a **Single**
tab for one dataset and a **Batch** tab for several — both built from the same
model row, Parameters rail, Results card and footer described below.

The footer stays in view under each tab while the rest of the page scrolls. It
holds the run buttons, **Stop** and a progress bar while a fit runs, and a short
verdict on the last one. When the Results card reports something other than that
verdict, such as **Error**, **Stale** or **Preview**, the footer shows the same
tag: hover over it for the reason, or click it to scroll to the card.

If you change the setup after a fit, **Edited** takes the verdict's place until
you refit or undo the change. **Historical** does so when the run's data no
longer match the saved fit, for example after changing **Bunch**. Clicking either
opens what the verdict would have opened, or scrolls to the card.

The project window opens with its fitting controls and registered user
functions ready. Specialised solvers load when an analysis first needs them.

The fit function is shown as :math:`A(t)` and is built from components using
the **Edit…** button beside it. A **Wizard…** button opens the
model-recommendation wizard for the active tab — :doc:`fit_wizard` on the
Single tab, the Global Fit Wizard (:doc:`global_fit_wizard`) on the Batch tab.

**Single dataset fitting**
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The "Single" tab fits one composite model to the currently selected dataset.
By default, the function is:

.. math::

   A(t) = A_1 e^{-\lambda t} + A_{\mathrm{bg}}

where ``A_bg`` is an explicit constant background term. A free background
absorbs part of the initial asymmetry on a run where it should not be there
to absorb — for example a light-OFF :math:`A_0` calibration run — splitting
the fitted amplitude between the background and the relaxation term; remove
``A_bg`` in the function editor (delete the ``Constant`` component) to fit
the full :math:`A_0` with a single relaxation term instead.

To edit the model:

1. Click **Edit…**
2. Add/remove components and choose operators (``+``, ``-``, ``*``, ``/``)
3. Confirm with **OK**

The full component catalogue, expression grammar, and amplitude/parameter
naming rules live in :doc:`fit_functions/index` and :doc:`composite_models`
(the **Oscillatory** component is pure cosine by default — multiply it by an
envelope such as ``Exponential`` or ``Gaussian`` for a damped precession).
See :doc:`fitting` for the fitting engine, fit statistics, and parameter ties.

Editing the function keeps your values
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Adding, removing, moving, or duplicating a component in the builder does not
throw away the table you have already filled in. Every parameter belonging to
a component that is still in the function afterwards keeps its value, Fix
state, bounds, links, and ties — whatever the parameter happens to be called
once you confirm the edit. Inserting a component before an existing
``Exponential`` renames its ``Lambda`` to ``Lambda_1``, but the value you set
for it survives, because the table follows the *component*, not the name it
is currently spelled with. A component that is genuinely new to the function
starts from seeded defaults instead. Confirming the dialog with **OK** when
you have not changed the structure is therefore a no-op on the table — every
value, bound, and role is exactly as it was. Click **Reset** on the "Single"
tab to discard the current values instead and put every parameter back to its
default.

Typing the expression directly (**Edit as text**) matches the components you
type against the ones already in the function by name, preserving order, so a
retyped expression carries values the same way — a component whose name is
unchanged keeps its values, one that is renamed, reordered past a name match,
or newly introduced is treated as new and reseeded.

This carrying-forward is not specific to the Single tab: the same rule holds
wherever a function-builder edit rebuilds a parameter table — the Batch tab's
run table and its grouped physics tables, the **Individual Groups** tables,
the parameter-trend model editor, and the Simulate dialog.

Fitting workflow:

1. **Select a dataset** in the data browser (it will be plotted)
2. **Adjust parameters** in the table, below the **Parameters** section
   header. Three chips beside the header show or hide a pair of columns
   each: **Bounds** (**Min**/**Max**), **Links** (**Link**/
   **Tie**, the equality-group selector and the affine-tie editor described
   in :doc:`fitting`) and **Batch** (a read-only role a piped-back batch fit
   classified this parameter as). All three are off until you turn them on, and
   each choice is remembered. Hiding a column never loses what it says —
   a linked or tied parameter still paints a small ``⇄2``/``ƒ`` badge in its
   Value cell. The **↗** button beside the chips pops the whole eight-column
   table out into its own window, with **Copy TSV** to copy it to the
   clipboard and **Close** to bring the table back.

   Column widths behave as they do in a spreadsheet: drag any column's right
   edge to resize it, and the columns to its right move along (the table
   scrolls sideways once they run past its edge). Whatever width the other
   columns leave over goes to **Value**, so the table never ends in a band of
   empty grid — narrow **Name** and **Value** grows by the same amount.

   * **Value**: Initial guess for the parameter. Every value starts as a
     *seed* read off the data you are fitting — an amplitude and background
     from the record's own scale, ``field`` and ``B_L`` from the run's applied
     field, and a frequency-domain peak's position, height and width from the
     displayed spectrum. A seed follows the data: select another run, or
     change a batch's members, and it is derived again for what you are now
     fitting. As soon as you type a value, or a fit writes one back, it is
     yours and stays put until you **Reset**.
   * **Fix**: Check to hold the parameter constant during fit
   * **Min/Max**: Set bounds (leave empty for no bounds) — shown when
     **Bounds** is checked

3. **Click "Fit"** to execute the fitting

   The fit uses the dataset currently shown in the plot panel. Grouping and
   bunching are configured from the Grouping dialog and applied before fitting.
   Fits run asynchronously — **Fit** becomes **Stop** while one is running,
   and stopping it records nothing.

4. **Review results:**

   * Fit curve appears on the plot in red
   * A **χ²ᵣ** verdict chip appears beside **Fit**, coloured by the fit's
     quality band; click it to open a window with the full parameter
     read-out for this fit
   * The Results card in the page above carries the same outcome as a tag — **Fit ✓**
     for a clean convergence, **Fit ⚠** for a converged-but-flagged fit,
     **Error** on failure — plus :math:`\chi^2/\nu`, an ``ndof``/``npar``
     read-out, and any advisory warnings
   * Log panel shows summary message

The Results card's footer holds this run's hand-offs as buttons:
**Diagnostic…** opens the pull-distribution diagnostic (:ref:`pull-diagnostic`)
for the last converged fit; **Add to series…** adds this run's fit to an
existing trend series; **Send to Batch →** copies the current model, its seed
values and bounds into the Batch tab to start a batch fit over the selected
runs. **Send to Batch →** copies the function rather than a result, so it
needs no fit and is always enabled; the other two need a completed fit for
the run currently shown.

**Tips for Good Fits:**

* Start with reasonable initial parameter values
* Use bounds to prevent unphysical values (e.g., negative amplitudes)
* Fix parameters you know precisely
* Look for χ²ᵣ ≈ 1 (good fit); >> 1 (poor fit); << 1 (overestimated errors)
* If fit fails to converge, try different initial values or tighter bounds

.. _saved-single-fits:

**Saving and comparing single fits**
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Deciding between two descriptions of one run — a simple exponential against a
stretched one, one oscillating component against two, a fit from 0.1 μs against
one that skips the first half-microsecond — means having both fits in hand at
once. The Single tab therefore keeps every distinct fit you run on a run, in the
same way a batch keeps every distinct series, and lets you overlay and rank
them.

.. image:: /_generated/screenshots/single_fit_saved_fits.png
   :alt: The reopened project's Single tab showing its 0.5–6 μs fit and range,
      with Compare saved fits ranking the two fits over 0.05–8 μs by AICc
   :width: 100%

*A reopened project with one synthetic ZF Gaussian-field run (Δ ≈ 0.39 μs⁻¹).*
*The Single tab shows the open 0.5–6 μs fit and its range. The Compare*
*window ranks the two fits over 0.05–8 μs against each other and lists*
*the Kubo–Toyabe fit over 0.5–6 μs without a Δ, because it saw different data.*
*The static Gaussian Kubo–Toyabe fit (A) is set against a Gaussian relaxation*
*(B). The Gaussian's residuals show its missing recovery towards 1/3 after*
*the dip near t = √3/Δ ≈ 4.4 μs.*

**Recording is automatic.** Every **Fit** on the Single tab is saved on the run
it fitted, for the view and projection it was taken in. What happens to the
fits already there depends on what the form describes:

* Fitting again on verified matching observations with the same function, fit
  range, fixed values, links, and ties replaces the open fit, keeping its name. Seed values and bounds
  do not count, so iterating on starting guesses or tightening a bound refines
  one fit instead of growing the list.
* Anything else saves a new fit beside the others, and it becomes the open
  one. Returning to a setup replaces its fit only when captured observations
  also match; changed or unknown input histories stay separate.

Reopening a project restores the Single tab's **Fit range** from the active
plot. A refit uses that window and **Analysis → Export fit report…** lists it
with the fit. If you saved a project after editing the range without fitting,
the **Edited** hint still describes what the next **Fit** will do.

**The Saved fits row.** The **Saved fits** section above **Model** names the
open fit after its function and window (for example
``Exponential + Constant · 0.1–10 µs``), with the number of fits in the header
("2 on this run"). A second fit that would read exactly like the first is
named with a ``(2)`` suffix. Once the form no longer describes the open fit, a
line under the name says what **Fit** will do: "Edited: the next Fit is saved
as a new fit.", or "Edited: the next Fit replaces “*name*”." when the form
matches another saved fit. The **Fit** button stays in place when the hint
appears. Hover a shortened hint to read the full text. The buttons below act
on the run's fits:

* Click the name to open another fit; its menu lists every fit on the run
  with its χ²ᵣ and the time it was fitted (``χ²ᵣ 1.024 · 14:32``), the open
  one ticked. Opening a fit restores its function, parameter table and
  results card, sets the fit range to its window, and draws its curve. When
  the saved inputs still match, **Fit** uses the same time bins even if the
  displayed bounds are rounded. Edit either **Fit range** bound to change the
  window.
* **New fit** keeps the open fit and saves the next **Fit** beside it even
  when nothing has changed ("New fit: the next Fit is saved beside this run's
  other fits.") — the way to keep a second minimum of the same function
  found from different starting values.
* **⋯ → Rename…** names the open fit; clearing the name restores the default.
* **⋯ → Delete…** asks first ("Removes this saved fit from the run. The run's
  other fits and every series are kept.") and then opens the newest
  remaining fit.
* **⋯ → Compare…** opens the comparison window described below. It needs two
  fits on the run.

On the plot, the open fit is the run's single fit as before. Each other saved
fit is listed in the toolbar's **Fits** menu as ``Single fit ·`` *name*, after
any series covering the run (see `Batch fitting`_); tick it to overlay its
curve in a trace colour with its name in the legend. When the fitted observations
match the current data, the curve includes centres retained by time-bound rounding.

**Comparing saved fits.** **Compare…** opens the **Compare saved fits** window
for the run. It uses the comparison panel the Fit Wizard uses for its
candidates (see :ref:`fit-wizard-compare`): saved fits are listed best first
on a **Ranking metric** — ``AICc`` by default, or ``AIC`` or ``BIC`` — each
with a bar for its difference Δ from the best fit, its evidence weight
:math:`w_i \propto \exp(-\Delta_i/2)`, and its χ²ᵣ. The criteria are computed
from each fit's stored χ², counting :math:`k` as its free parameters and
:math:`n` as the points it fitted, with the definitions given in
:ref:`the Fit Wizard's ranking metrics <fit-wizard-ranking-metrics>`. Click a row to make it **A** and **Pin as
B** on another to set it beside A. The overlay draws the run's
:ref:`usable observations <asymmetry-error-fallback>` with A solid and B dashed
above their normalised residuals. The table shows A's parameter values alongside
B's. **Open A in the Single tab** opens A as the run's open fit.

An information criterion compares descriptions of *the same data*. Asymmetry
also checks captured sampled coordinates, values, retained errors, usable
support, interpretation, and objective before pooling rankings. Equal dimensions,
run labels, or recipe identities alone do not establish that match. Δ and weights
are calculated within each verified group, with the open fit's group first.
Unknown historical inputs and fits without a matching partner remain listed
with Δ "—" and no weight. Historical parameter values remain available.
Historical curves draw over the supported portion of the recorded window.
When that window falls wholly before the first pulse arrival, the comparison
shows "The saved fit window is outside the model's supported range."
Residuals are drawn only against verified matching current data.
The caption explains: "Fits with verified matching observations, objectives, and computation revisions
are ranked together." A changed or unverified input also receives a historical-fit
hint in the **Saved fits** row; re-fitting keeps the historical result separately.

Saved fits are written into the project file, and **Analysis ▸ Export fit report…**
lists every saved fit by name with the Asymmetry version that produced it. A fit
with no recorded producer shows ``Asymmetry version: unknown``. A fit of a rotated
projection (``P′_x``, ``P′_y``) records the rotating frame it was fitted in; once
that frame changes, its menu entry carries ⚠ and the line under its name reads
"Fitted in a different rotating frame — re-run the fit to update it." (see
:doc:`rotating_frame_projection`).

**Carrying a model forward between runs**
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Selecting a different run in the Data Browser does not always blank the
Single tab's form. A run that already carries a **recorded fit result** —
its own open saved fit (see `Saving and comparing single fits`_), or, lacking
that, the result the representation's *active* series recorded for it — is
*protected*: selecting it always restores exactly that fitted state, so it is
never silently overwritten. A
single fit never joins or alters a series (batch and global fits stopped
writing to a member's own fit slot); it is only ever a fallback read, so
fitting the run yourself on the Single tab afterwards is what actually
becomes its own protected result. Every other run is *refreshable*: selecting it
loads the composite model and parameter setup of the most recently fitted
function in the session (superseding anything it was showing before,
including a hand-edited form you never fitted — the protection trigger is
"did you commit by fitting", not "did you touch the form").

The values that *described the run the form came from* are re-derived for the
run it lands on: ``field`` and ``B_L`` from the newly-selected run's applied
field, and a frequency-domain peak's position, height and width from that
run's spectrum. Everything else is a starting guess about the physics rather
than about a particular run, so a rate, an amplitude or a phase you typed —
or that a fit wrote back — is carried across unchanged and kept until you
click **Reset**. While a refreshed or carried form is showing, the Results
card carries a **seeds from** *N* tag in place of a fit outcome — hover it
for the full explanation, "Model carried from run *N* — not fitted for this
run" — so it is never mistaken for an actual fit of the displayed run. Only
when nothing has been fitted anywhere in the session yet does the form fall
back to carrying forward whatever was last *displayed*, tagged **carried
seeds** instead of naming a run.

When the recorded applied fields differ, the tag shows the source and
destination in gauss, for example **seeds from 5201 · 20 G → 0 G**. Its
tooltip adds "Recorded applied field changed from 20 G to 0 G." Check the
starting values before fitting at the new field. A recorded 0 G and an
explicit **B (G)** edit in the Data Browser both count as readings.
When you combine runs, Asymmetry takes the field from the master run,
including a finite logged field selected for that run. Saving the project
preserves that combined field. A fit keeps the field it started with even if
you edit the run's field during or after fitting. Applying Wizard results
uses the recorded fields at analysis time, including when applying phases.
If either field is unavailable or the difference falls within the grouping
tolerance (0.001 G absolute or 0.0001 relative), the ordinary tag
**seeds from 5201** appears.

.. figure:: /_generated/screenshots/single_fit_cross_field_carry.png
   :alt: Single fit Results card with the tag seeds from 5201, 20 G to 0 G

   A form fitted on a 20 G run supplies the starting values for a 0 G run.

.. _batch-tab-groups:

**Batch fitting**
~~~~~~~~~~~~~~~~~

The **Batch** tab fits multiple datasets simultaneously with shared and
per-dataset parameters. It is also a *series editor*: it always has one
recorded series or draft **open**, and everything below the **Series**
section — model, parameter table, fit range, seeding, co-add — is that
series' recipe. The **Series** section sits above **Model**, with a selector
button naming what is open (``<group or Standalone> · <model> · <range>``,
or ``Draft`` before the first run) and a status tag beside the **Series**
heading (``Fitted n/n · HH:MM``, ``Edited · results show last run`` once you
change something, or ``Draft``). Clicking the selector opens a menu of every
series on the active representation, sectioned by owning data group, plus
**New series from browser selection**; **New series ▾** offers the same
**From browser selection**, a **From data group…** submenu, and **Copy of
current** (an untouched duplicate of what is open). **Duplicate**,
**Rename…** and **Delete…**, in the **⋯** menu beside it, act on the open
series itself. Selecting a
different run or group in the Data Browser never rewrites an open series —
it raises a hint instead: "You selected runs *<range>*, but this tab is
editing *<series>*. The series keeps its members until you say otherwise.",
with **New series from selection**, **Open a series for these runs ▾** and
**Keep editing**. The fit range fields edit the *open series'* own window
(the plot's range guides follow it while the Batch tab is visible); the
Single tab keeps the plot-owned, project-wide range, since a single fit is
exploration and a batch is production. A fresh draft with no prior series
inherits the project's current range once.

A draft fits what the plot's fit target shows. On a grouping with several
projections, clicking another subplot moves the draft's members to that
projection — including the rotated ``P′_x`` and ``P′_y`` of the
:doc:`rotating-frame projection <rotating_frame_projection>`, where runs
without a frame count as unavailable. A recorded series keeps the projection it
was fitted on.

1. **Select multiple datasets** in the data browser (Ctrl+Click or Shift+Click)
2. Switch to the **Batch** tab in the fit panel
3. Optionally click **Edit…** to customise the composite :math:`A(t)`
4. **Set parameter type** in the table for each parameter:

   * **Global**: shared value across all selected datasets
   * **Per set**: one value for each set of similar runs
     (see :ref:`per-set-parameters`)
   * **Local**: separate value per dataset
   * **Fixed**: held constant at the specified value
   * **File**: fixed at the per-dataset value read from the run metadata
     (for example ``B_L`` is set to the applied field in Gauss from the loaded
     file). Behaves like **Fixed** for the fit itself, but the value
     differs automatically for each selected dataset.

   The **ⓘ** button beside the **Parameter Classification** title ("What
   Global, Per set, Local, Fixed and File mean") opens a small window naming the
   same roles at a glance: "Global — one value shared by every run", "Per set —
   one value shared by each set of similar runs", "Local — fitted separately for each run", "Fixed — held at its seed value", "File —
   taken from each run's metadata (field, temperature)". Clicking anywhere
   else closes it again. A **Bounds** chip beside it (off by default) shows
   the same **Min**/**Max** pair the Single tab has; the **↗** button pops the
   table out with every column shown.

5. Set each run's starting values under **Seeding**: the combo chooses how a
   run is seeded — independent seeds for every run, or each run chained from
   the previous one's converged fit, which suits an ordered temperature or
   field scan — and **Per-run seeds…** opens a dialog to edit individual
   runs' values of the **Local** parameters. A **Global** or
   **Fixed** parameter starts at, or is held at, its table value for every run.
6. **Click "Run series"**

   The Results card and the footer's progress bar update to "Fitting run n of N" after each run finishes
   when its parameters are fitted separately, and after each set when some are
   **Per set**. A fit with a free **Global**
   parameter uses one shared minimisation and shows
   "Fitting… This may take a moment for many datasets." throughout.

   Batch/global fitting follows the same rule: current grouped/bunched
   dataset settings are applied to each selected dataset before fitting.
   Once a run completes, the footer's outcome chip counts the runs that
   converged cleanly (✓), converged with a warning (⚠) and failed (✗) — for
   example ``3 ✓ 1 ⚠ 2 ✗`` — with the full sentence on its tooltip.

After a batch or global fit completes:

* Fit curves appear on the plot for the converged datasets. A run that already
  carried another fit — its own single fit, or its place in a different series —
  is covered by the plot toolbar's **Fits** button, which reads ``Fits · 2``
  for a run holding two fits and opens a menu listing them all — active
  series first (marked ``●``), the run's own **Single fit** last. Tick an
  entry to draw its curve, untick it to hide it (``Tick = show · ● = active
  series``). The menu never changes which series is active: that is chosen
  on the Batch tab or by pressing a chip in the Parameters panel.
  The button reads plain **Fits** for a run holding one fit, and is hidden
  while the run has none, so an empty plot row is no wider than before.
* The Results card carries a **Batch ✓**/**Batch ⚠** tag, an "*N* of *M*
  converged" headline, and one verdict chip per run (for example
  ``3001 ✓ 0.98``, coloured by that run's own fit quality). Failed runs (✗)
  come first, then flagged runs (⚠), then the rest; this order does not affect
  how the series is fitted. Flagged runs still count as converged. A series of
  more than 12 runs shows the first 12 chips, and **Show all** *N* opens the
  rest. The card counts failures by reason and spells out the three commonest.
  Long lists of run numbers are cut short, with every run on the hover text or
  its own chip. Hover over a failed run's chip for its reason, or click a
  converged run's chip to open its fitted-parameter window.
* The card keeps this outcome beside **Saved as a new series:**
  after a first recording, or **Re-ran** *<name>* **— results replaced.**
  after an identical rerun. If every run fails, the card shows **0 of**
  *M* **converged** and the reasons, and no series is recorded. A different
  Batch draft or saved series opened during the fit keeps its own setup and
  Results card, including a draft that follows the plot to another projection.
  A fit that finishes after another saved series becomes active leaves that
  series active on the plot and in the parameter trends. FFT and MaxEnt
  fits retain their recorded results when the browser selection changes.
  Switching between FFT and MaxEnt loads that view's fit inputs. Fit reports
  mark spectral Batch results historical when the source projection differs
  or is unrecorded. For a shared fit, this applies to every member.
  See :ref:`group-bound-series-staleness` in :doc:`parameter_trending`.
* **Use as seeds** — enabled when the batch's own diagnostics find a cleaner
  descending-frequency ordering across the runs that fitted well — fills the
  per-run seed table with values interpolated from that ordering and re-runs
  the series; **Trends →** brings the Parameters panel to the front with
  this series already selected
* The **Global Parameter Fit** window opens automatically when the fit has at
  least one **Global** parameter (see below)
* The log panel reports how many runs converged, how many of those are
  flagged, and the average reduced statistic when available.
  If any fit fails, the log and status bar name each failed run and give its
  reason, for example
  ``Batch fit completed: 2 of 3 runs; run 11 failed: call limit reached, invalid parameters``.
  The log retains the full message after the status message clears.
  Only converged runs enter the recorded series, the parameter trends and
  **Export TSV…**, with their quality flags retained.
* The results are recorded onto the open series — the one named in the
  **Series** selector — and that series becomes the *active* one for this
  representation, so its overlay is what the plot draws by default on every
  run it covers (see `Data groups`_ above and
  :ref:`group-bound-series-staleness` in :doc:`parameter_trending`)

.. image:: /_generated/screenshots/plot_fits_on_run.png
   :alt: A run in two series, with both shown and the plot toolbar's Fits
      button reading Fits dot 2
   :width: 100%

*A run belonging to two series — a real 0.5–5 μs and 0–6 μs batch fit over*
*the same EuO group, zoomed to resolve the ~22 MHz precession — with the*
*toolbar's* **Fits · 2** *button flagging both and both curves drawn. The*
*active series (the wider window, opened most recently) draws in the fit*
*accent colour; the other takes a trace colour, though the two agree*
*closely enough over their shared window that one mostly hides the other —*
*a fitted curve is never extrapolated past its own recorded range, so only*
*the wider series draws before 0.5 μs, the one visible difference at this*
*zoom. The button's menu would untick either curve to hide it without*
*discarding it.*

**Export plotted data (text)…** and **Export to GLE…** use the same fit
selection as the plot. See :doc:`workflow_conveniences` for the export
options and filenames.

Fitting a group directly
^^^^^^^^^^^^^^^^^^^^^^^^^

.. image:: /_generated/screenshots/batch_tab_group_binding.png
   :alt: Batch tab bound to a data group, showing the Series section reading
      Draft and one member excluded on the Batch members line
   :width: 100%

*The Batch tab bound to the "T scan — EuO" group via* **Fit this group…***,*
*before its first run: the* **Series** *section reads* **Draft** *(no*
*series recorded yet), and the* **Batch members** *line counts the 69 K run*
*as excluded from this analysis. It stays in the group.*

Choosing **Fit this group…** from a data group's context menu (rather than
just selecting its runs) binds the Batch tab to that group, whose name appears
beside the **Batch members** heading. The line below counts the runs that are
included, excluded and unavailable, for example ``3 included, 1 excluded``.
**Choose…** opens the **Choose batch members** window with a checkbox for each
run; a run that cannot be fitted is greyed out with its reason. Untick a run to
exclude it from *this* analysis without removing it from the group. **OK**
applies the choice, and **Cancel** changes nothing. The exclusion is recorded on the fit series, not the group,
so the same group can still be fit a second time with a different model over
its full membership. When the group already owns a series, the draft is
seeded from its newest one's recipe, so the natural next run is either an
identical re-run or a deliberate variation; a group with none falls back to
the tab's own defaults, as above. An ordinary run selection (rather than
**Fit this group…**) never touches an open series — it raises the "selection
differs" hint described above instead.

.. image:: /_generated/screenshots/batch_tab_series_menu.png
   :alt: Batch tab with a recorded series open, after a second was recorded
      on the same group
   :width: 100%

*The same group after two real batch fits, both converging on the same*
*injected precession (χ²ᵣ ≈ 1 for all four runs): widening the fit range*
*from* ``0.5–5 µs`` *to* ``0–6 µs`` *before the second run is a recipe*
*change, so it records a* **second** *series rather than replacing the*
*first — the group now owns two, and the newer (wider) one is open, its*
**Series** *status tag reading* ``Fitted 4/4`` *and its Results card*
*replaying the recorded outcome. Re-running this same setup unchanged*
*would instead replace it in place; see* :ref:`group-bound-series-staleness`
*in* :doc:`parameter_trending`.

.. _per-set-parameters:

Sharing a value within sets of runs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Some parameters should agree between a few runs but differ across the series:
the amplitude of the Red and Green periods of one run, or the damping of
several fields measured at each temperature. Set such a parameter's type to
**Per set**. A line under the parameter table then says which runs belong
together, and every **Per set** parameter in the series uses it:

* **Per set: runs with the same** **run number** shares a value between the
  period rows of each run (see :ref:`selecting-periods`).
* **temperature** and **field** share a value between runs measured at the same
  temperature or field, **within** a tolerance that starts at 0.5 K or 1 G.
  The highest and lowest values in a set never differ by more than the
  tolerance, so a slow drift through a long scan cannot join everything into
  one set. Asymmetry uses the values shown in the Data Browser, whether logged
  or recorded.

.. image:: /_generated/screenshots/batch_tab_per_set.png
   :alt: Batch tab with A_1 set to Per set, runs grouped by temperature within
      0.5 K, and a summary reading 4 sets of 3 runs
   :width: 100%

*Twelve synthetic runs at four temperatures and three fields. The temperature*
*drifts slightly between fields, and the amplitude is shared within 0.5 K. In*
**Fit Parameters** *the amplitude has one point per temperature, and the*
*relaxation rate has one per run.*

The text below the line counts the sets, for example "4 sets of 3 runs". Hover
over it to list the runs in each, and check them before fitting. "No two runs
share a value." means that the choice joins nothing. If a run has no recorded
temperature or field, the text names it and the fit does not start: untick the
run, or group by something else.

Each set is fitted together, so the shared value and its error use all of the
set's runs. Without a **Global** parameter the sets are independent of each
other, and **Seeding** applies from set to set: a chained set starts from the
previous set's shared values, and each run from the run at the same field or
temperature, or the same period, in the previous set. In **Fit Parameters**, a **Per set** parameter has one point per set
(see :ref:`per-set-trends`). A :doc:`joint fit <joint_fit>` keeps the sets of
each of its series.

**Per set** is available for ordinary **Batch** fits, not for **Individual
groups**.

**Grouped time-domain fitting**
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Asymmetry supports grouped count and lifetime-corrected fitting across the
detector groups of one run (or a series of runs). The main toolbar switches the
active representation between **Time domain** (**F-B asymmetry**,
**Individual groups**, **Integral scan**) and **Frequency domain** (**FFT**,
**MaxEnt**), with **View → Diagnostics → Raw counts** available as a diagnostic
view.

To launch grouped fitting, click **Individual groups** on the main toolbar and
open the **Fit** dock (**Analysis → Fit**). The plot switches to stacked
per-group subplots and the dock displays the grouped **Single** and **Batch**
tabs (sharing the same model row, Parameters rail, **Send to Batch →**,
**Use as seeds**, and **Trends →** actions as the F-B fit dock). Switching back
to **F-B asymmetry** restores the standard asymmetry fit dock. See
:doc:`grouped_time_domain_fitting` and :doc:`count_domain_fitting` for the full
grouped and raw-count fitting workflows.

Global parameter fit window
---------------------------

Running a global parameter fit opens this window. Opening a project does not: its
fits are listed under **Analysis ▸ Global parameter fits**, where picking one
shows it and **Show window** brings back the window, on the most recently updated
fit if it has not been opened yet. The window's display settings are saved in the
project.

.. image:: /_generated/screenshots/global_fit_lfkt.png
   :alt: Batch Results card showing all four LF fits converged with warnings,
      beside the notice that a new series was saved
   :width: 100%

*Recorded global fit of a synthetic LF-KT decoupling series with B_L = 0,*
*10, 25 and 50 G and shared Δ ≈ 0.39 μs⁻¹. The longitudinal field decouples*
*the nuclear dipolar broadening as γ_μB_L/Δ grows past unity (Hayano et al.,*
*Phys. Rev. B 20, 850 (1979); cf. Blundell et al. 2022, Fig. 5.6).*

The global-fit result window is split into two synchronised views:

* **Left: fit overlays per selected dataset**
* **Right: local-parameter trends vs the complementary sweep axis**

Left pane controls
~~~~~~~~~~~~~~~~~~

* **Show components**: stack additive fit components under the total fit curve
* **Log X / Log Y**: toggle axis scaling for dataset fit overlays
* **Share X Axis**: render one aligned x-axis across all group subplots
* **Add Label**: place draggable text labels directly on the plot

Right pane controls
~~~~~~~~~~~~~~~~~~~

* **Single Axes / Subplots**: choose one combined axis or one axis per local parameter
* **Log X**: log scaling for the local-parameter x-axis
* **Per-parameter Log Y**: enable from the selector table for individual local parameters
* **Add Label**: place draggable labels on local-parameter plots

Plot labels and annotations
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Left-click and drag to reposition labels
* Double-click an existing label to edit text
* Right-click a label to remove it
* Automatic group labels can be hidden per subplot by right-clicking them

All label positions and text are saved in the project file and restored when the
project is reopened.

Joint fits
----------

**Analysis ▸ New joint fit…** opens an undocked window that couples several
already-recorded series — potentially carrying different models — by holding
named parameters equal across them. **Analysis ▸ Joint fits** is a submenu
listing every recorded joint fit (a stale one suffixed " (stale)"); picking
one reopens it in the same window. Opening a project lists its joint fits there
without opening the window. See :doc:`joint_fit` for the full walk-through —
setting up the shared table, reading the results, staleness, and deleting.

Fit Parameters panel
--------------------

Open the **Parameters** dock via **View → Show Fit Parameters** (or
**Analysis → Fit Parameters**) to follow varying fitted parameters across a
series. Click **Table** on the rail to pop out the non-modal **Fitted
parameters** window, pick an **x** variable and **y** chips, toggle **log**
axes, enable **⋯ → Show components** (which forces a linear y-axis with a zero
baseline), or right-click any trend canvas for **Add label here…**,
**Edit label…**, **Remove label**, and **Clear labels**. See
:doc:`parameter_trending` for the full series strip, axis transforms, and
parameter-model fitting reference.

Exporting data
~~~~~~~~~~~~~~

The rail's **⋯** menu offers:

**Export figure…**: Draw the trend with matplotlib and save it with the script and
data that redraw it. No other program is needed. See
:ref:`Exporting a figure <trend-export-figure>`.

**Export TSV…**: Save the parameter table to a tab-separated (``.tsv``) file for
use in spreadsheets or other analysis software. A comment header records the
fitted model and the shared global-parameter values, and per-run reduced χ² and
χ² columns are appended after the parameter columns.

**Export GLE (PDF)…** / **Export GLE (EPS)…**: Draw the selected
parameters, including any whose plot is collapsed, using the `GLE Graphics Layout Engine <http://glx.sourceforge.io/>`_
via the ``gleplot`` Python library:

1. Click **"Export GLE (PDF)…"** or **"Export GLE (EPS)…"** for the format you want
2. Choose a name for the ``.gleplot`` export folder
3. The export creates the named ``.gleplot`` folder and writes:

   * A ``<name>.gle`` script for the selected plot
   * A ``.dat`` data file with column headers and the globally shared
     parameters recorded as comments at the top of the file
   * Any optional ``.fit`` sidecars needed for active model overlays

4. If GLE is installed, the script is compiled and shown in **GLE Plot Preview**.
   EPS exports also write a PDF companion for previewing.
5. Without GLE, the script and data are saved for later compilation with
   ``gle -d pdf <name>.gle`` inside the export folder. Add ``-cairo`` for
   translucent fills (``gle -cairo -d pdf <name>.gle``).

With **Show components**, automatic GLE ranges include every displayed
observation and its complete finite uncertainty, the total fitted curve, and
the nonnegative component stack. Negative observations and total-model values
remain visible below the stack's zero baseline. Each y-axis is ranged in its
own displayed units, including axis transforms; secondary-axis fills align
with their own component edges. Explicit axis endpoints remain fixed.
Logarithmic ranges use positive eligible observations and curve values;
uncertainty endpoints at or below zero cannot appear on a logarithmic axis.
The exported scientific data and fitted values keep their original sidecar
columns and provenance. Secondary-component fill ``.dat`` tables store primary
y-axis drawing coordinates; their component-edge tables retain secondary-axis
units.

.. note::

   Install the external `GLE program <https://glx.sourceforge.io/>`__ to enable
   automatic compilation. Asymmetry's ``gle`` extra supplies script generation
   (``python -m pip install "asymmetry[gle]"`` for a published release).
   See :ref:`external-programs-and-runtimes` for source installation and
   runtime requirements.

.. _global-fit-exports:

Global-fit exports
~~~~~~~~~~~~~~~~~~

The Global Parameter Fit window has two export menus:

* **Export fits** (left pane): the data and fits of the groups that are shown
* **Export plot(s)** (right pane): the selected local parameters against the group
  variable, with their model fits

Each offers **Export figure…**, which writes a folder with a matplotlib script and its
data as :ref:`for the main plot <export-figure>`, and **Export to GLE…**, which shows the
compiled figure in **GLE Plot Preview**. **Format:** applies to GLE only.

Group fits are stacked in one column with the ratio set in **Aspect (W:H):**, whatever
the number of columns on screen. Residuals, a shared y axis and the χ²ᵣ labels are not
exported. With **Show components**, each ``.fit`` file of a figure has a column for every
component. Annotations, group labels and logarithmic axes are as on screen.

.. image:: /_generated/screenshots/global_figure_preview.png
   :alt: Figure Preview showing an exported global fit with stacked components for three temperatures
   :width: 100%

For local parameters, both exports also write:

* A ``*_local_parameters.dat`` table with units and an explicit column map. It
  has one row per group, including groups at the same temperature or field. The
  ``group`` column numbers the groups, and the header lists their names. A figure's table
  also has a ``drawn_…`` column for a parameter with values that a logarithmic axis cannot
  show: it is ``nan`` for those and 1 for the others.
* Optional ``*_local_<parameter>.fit`` files for any active local model fit overlays,
  with the model, range, statistic and coefficients of each fitted range

Each per-group ``.fit`` file lists the global and fixed parameters of the
cross-group fit and the local parameters of its own group. The statistics apply
to all groups together. See :ref:`the curve-file header <export-fit-provenance>`.

Axis labels in these files match the window, including a custom group variable, and the
fitted range has the unit of its axis. Files of a fit whose project did not record its
transforms have the line ``axis transforms: not recorded`` and give the range no unit.
Groups with similar names, such as ``A/B`` and ``A B``, get separate files.

Both global-fit export buttons use the same foldered layout, so the exported
``.gle`` file, compiled output, and sidecars stay together in one bundle.

Both global and local export dialogs remember the last export directory and use
it as the default location next time.

Display scaling
---------------

The interface follows the operating system's display scaling through Qt.
The plot's **Zoom** control changes the visible axis range.

Fourier **X Units:**, **Axis:**, and **Ref.:** controls wrap as labelled groups
when the plot is narrow. The reference field retains its two decimal places and
``G`` unit. Compact numeric limits, including spectral-moment bounds, reserve
space using the numeric font metrics.
The **Fit range** bounds also wrap when the inspector is narrow; the coordinate
and unit stay beside the upper bound, with the displayed precision retained.

Keyboard shortcuts
------------------

* **Ctrl+Shift+O** runs **Open Data File(s)…**.
* **Ctrl+N** runs **New Project**.
* **Ctrl+O** runs **Open Project…**.
* **Ctrl+S** runs **Save Project**.
* **Ctrl+Shift+S** runs **Save Project As…**.
* **Ctrl+Return** opens the **Fit** panel, like choosing **Analysis → Fit**.
* **Ctrl+W** runs **Close Project**. Windows also supports **Ctrl+F4**, and
  macOS also supports **Command+F4**.
* **Ctrl+Q** quits Asymmetry.

On macOS, use Command in place of Ctrl.

Tips and tricks
---------------

* Double-click column borders to auto-resize
* Type part of a run number or title above the Data Browser table to find runs
* Co-add replicate measurements to pool counts and improve statistics
* Check the unbunched Fourier spectrum before increasing **Bunch**: bunching
  lowers the Nyquist frequency and can attenuate or alias fast precession
* Right-click on plot to save figure (via matplotlib toolbar)

Saving and reopening projects
------------------------------

A project file (``.asymp``) records analysis settings and results while referring
to external acquisition files. Save it to resume an analysis or keep several
independent analyses in separate tabs. See :doc:`project_files` for the stored
content and restoration rules.

Creating and saving
~~~~~~~~~~~~~~~~~~~~

* **File → New Project** (``Ctrl+N``) always opens a new, empty project tab;
   existing tabs are left exactly as they were.
* **File → Save Project** (``Ctrl+S``) saves the active tab to its project file.
   If no project file is open yet, you will be prompted to choose a location.
* **File → Save Project As…** (``Ctrl+Shift+S``) always asks for a new filename
   for the active tab.

.. _unsaved-changes-guard:

Unsaved-changes guard
~~~~~~~~~~~~~~~~~~~~~~

A ``*`` on a project's tab and window title marks unsaved work, including
loaded or removed data, changed settings, completed fits, and edited trends.
Closing that tab with **File → Close Project** or its **×** asks you to
**Save**, **Discard**, or **Cancel**. **Save** writes the project before
closing; **Cancel** keeps the tab open.

When you choose **File → Exit**, or **Asymmetry → Quit Asymmetry** on macOS,
Asymmetry selects each modified tab in order and names the project in the
**Unsaved Changes** dialog. For an unsaved project without a filename, the
dialog uses the tab position, for example ``Untitled (tab 3)``. Choose **Save**
or **Discard** for the selected project. When several projects still need a
decision, **Discard All** skips the remaining prompts and exits. **Cancel**,
including cancellation of **Save Project As**, stops the exit and leaves every
tab open.

.. image:: /_generated/screenshots/project_quit_prompt.png
   :alt: Unsaved Changes dialog naming an untitled project by tab position, with Save, Discard, Discard All, and Cancel.

**New Project**, **Open Project…**, and **Recent Projects** retain your other
work by using a new or untouched empty tab. See `Working with several projects`_
for the tab controls.

Opening a project
~~~~~~~~~~~~~~~~~~

* **File → Open Project…** opens with **All files (*)** selected. Choose
   **Asymmetry projects (\*.asymp)** to show only project files.
* **File → Recent Projects** lists up to the 10 most recently opened projects
   for one-click access.
* From the command line, run ``asymmetry-gui project.asymp`` (or pass several
   project paths) to open saved projects on startup or forward them to an
   already-running window.

If the requested project is already open in a tab, Asymmetry focuses that tab
instead of opening a duplicate. Otherwise it opens the project into the current
tab when that tab is an untouched, empty project — no datasets loaded, no
unsaved changes, never saved — and into a new tab when the current tab has
existing work, leaving that tab untouched.

The project opens in its saved view. The F-B asymmetry and individual-groups
views show the **Parameters** tab in front when they have fitted trends, and
otherwise the **Fit** tab, titled **Multi-Group Fit** for individual groups.
Frequency views show their **Fourier** or **MaxEnt** tab. A **Fit** or
**Parameters** tab closed beforehand reappears only if the view has results to
show in it. See :doc:`alc_mode` for integral scans.

Export save dialogs start in the last export folder, and **Open Project…** and
**Save Project As…** start in the last folder where you opened or saved a project.

Keep the acquisition files and any reference-background files with the project.
The :doc:`project-file reference <project_files>` explains the source search,
content-verification, and missing-input rules. It explains **Locate Data
Directory**, decisions for changed files, and partially restored projects.
A matching filename alone does not establish that a source is unchanged.

Working with several projects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Several ``.asymp`` projects can be open at once in the same window, switched
with a tab strip that sits on the menu-bar row, to the right of the menus.

Each tab is a fully independent project: its own data browser, plot, fit
panel, Fit Parameters panel, grouping profiles, saved views, and
unsaved-changes state. Projects share nothing with each other — there is no
cross-project import of series or grouping profiles, and no shared loaded
runs — so comparing two projects means viewing them side-by-side or exporting
tables from each.

A tab's label is the project file's stem (``Untitled`` for a new, unsaved
project), with a trailing ``*`` while that project has unsaved changes;
hovering over a tab shows its full path. The window title continues to show
the active project, as it does today.

* **New Project** always opens another tab, so you never lose an
   in-progress analysis by starting a new one.
* **Open Project…** and **Recent Projects** reuse the current tab only when
   it is untouched and empty; otherwise they open a new tab. Because of this,
   opening a project never raises the unsaved-changes prompt.
* **Save Project** and **Save Project As…** act on the active tab.
  Cancelling **Save Project As…** leaves the open tabs in place.
* **Close Project** (``Ctrl+W``) and a tab's ``×`` close that project,
   running its **Save / Discard / Cancel** prompt if it has unsaved changes.
   Closing the last remaining tab leaves one empty ``Untitled`` tab open
   rather than quitting.
* The quit shortcut and the window's close button both run the
   :ref:`unsaved-changes guard <unsaved-changes-guard>` for modified tabs.
* All project tabs use the same interface density.
* Only one bulk file load can run at a time across the whole window. Starting
   a load in a second tab while another is still loading is refused, with the
   status bar reporting "Another project is loading files — wait for it to
   finish."
* A fit started in one tab keeps running when you switch to another tab, and
   reports its result back into the tab it was started from.

The project and quit shortcuts also work when a modeless window such as
**Fitted parameters** has focus. **Open Project…**, **Save Project**,
**Save Project As…**, and **Close Project** select that window's project tab
before acting, even if another tab was visible. Modal dialogs block these
shortcuts until the dialog closes.

What is saved
~~~~~~~~~~~~~

* All loaded datasets (stored as file paths, not raw arrays)
* Co-added ("combined") dataset groups
* Data Browser sort column, sort order, column filters, selected rows, and
   dynamic metadata columns (including Run Info selections)
* Plot axis limits (X/Y), fit range, current run, overlay mode, and the
   waterfall stacking setting (on/off and manual Δ, or automatic)
* Grouping settings per run (groups, forward/backward selection, alpha,
   good-bin range, bunching, deadtime toggle)
* Most-recently-displayed fit overlay curve(s)
* Main plot labels/annotations
* Single-fit and global-fit model selection, parameter values, fixed/free
   flags, and bounds
* Fit results text (χ², χ²ᵣ, best-fit values with uncertainties)
* Active fit panel tab (**Single** or **Batch**)
* Fit Parameters panel rows, axis settings, plot mode, component-display
   toggle, and plot labels
* Fourier panel state, including apodisation settings, phase mode, per-run
  group phase tables, included groups, and phase-estimation settings

What is **not** saved
~~~~~~~~~~~~~~~~~~~~~

* Raw data arrays (always reloaded from the original files)
* Fourier transform output arrays
* Log panel messages

Schema versioning
~~~~~~~~~~~~~~~~~

The :doc:`project-file reference <project_files>` explains the schema compatibility
rules. Supported older files migrate on opening; a schema newer than the
installed application is rejected with an error rather than partially read.
