Logbook workflows
=================

.. image:: /_generated/screenshots/logbook_view.png
   :alt: Data-browser logbook view of a synthetic EuO temperature scan sorted by T (K) with illustrative Steering current (A) and Angle (°) custom columns scrolled beside the pinned Run column
   :width: 100%

*Illustrative logbook view of a synthetic EuO temperature scan sorted by*
**T (K)** *with synthetic* **Steering current (A)** *and* **Angle (°)** *custom*
*columns scrolled into view while* **Run** *stays pinned at the left edge.*
*The Data Browser exposes* **Run**, **Title**, **T (K)**, *and* **B (G)**
*directly, and additional metadata or custom columns can be added through the*
*header* **Add column…** *menu or the* **+** *button on the right rail.*

The Data Browser doubles as the run logbook in the Asymmetry GUI: a
searchable, filterable, sortable run table that drives every downstream
analysis. The :class:`~asymmetry.core.data.logbook.Logbook` Python class
exposes the same machinery for scripted use — tagging runs with
user-defined labels (``zf-cooled`` vs ``fc``, ``sample-A`` vs
``reference``), grouping them into named collections, free-text
searching across titles, comments, and tags, and exporting to TSV for
further processing or RTF to paste directly into a manuscript. Every
case study under :doc:`/workflows/index` begins with a logbook step to
set up the run series.

.. _logbook-columns:

Columns: metadata and custom
----------------------------

Beyond the fixed **Run**, **Title**, **T (K)**, and **B (G)** columns, the Data
Browser shows two kinds of *extra* column. Both are managed the same way — a
right-click on any extra-column header offers **Rename…** and a remove action,
and both are saved with the project.

**Metadata columns** surface a value read from each run's metadata (a NeXus
field or a derived run-quality quantity). They are read-only. Add one in either
of two ways:

* **Get Info → "Include in Data Browser".** Right-click a run and choose *Get
  Info* (or use the toolbar), then tick a field's *Include in Data Browser* box —
  in the summary table or under *Advanced* for the full NeXus tree. The field
  becomes a column for every run.
* **Right-click a header → Add column…** for the built-in run-quality fields
  (points, histograms, counts, events/frame, …).

**Custom columns** are yours to fill in. Click the **+** button on the
top-right rail of the browser and choose **Custom column…** to append an empty,
editable column of free-form text — a label like ``annealed`` / ``as-grown``, a
steering current, a sample batch, anything — or choose **Angle (°)** for the
built-in sample-orientation field, which accepts finite numeric degrees (or
blank to clear) and rejects non-numeric input. Double-click any cell to type a
value for that run; all custom-column values are empty by default, entered per
run, and saved with the project.

Loading a file that is already open and answering **Yes** or **Yes to All** to
the **Data File Already Loaded** prompt replaces its counts and keeps the values
typed for its runs, matched by run number. A run that the file no longer holds is
removed along with its values.

The :ref:`Red and Green rows <period-rows>` of a two-period run show the values
entered on the run itself, whether you typed them before or after showing the
periods. Type in a period row's own cell where a quantity differs between the
periods; that value then stays when the run's changes. Clear the cell to return
to the run's value.

Pinned Run column while scrolling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When extra metadata or custom columns overflow the Data Browser horizontally,
the **Run** column stays pinned at the left edge separated by a subtle vertical
divider while the remaining columns scroll horizontally beside it. You can
always identify which run you are editing in a rightmost column such as
**Steering current (A)** or **Angle (°)** without widening the panel. If the
panel is narrowed too far to leave usable scrolling space beside **Run**,
pinning suspends automatically (falling back to normal full-table horizontal
scrolling) and resumes when you widen the panel.

* **Sorting, filtering, and resizing:** Click the pinned **Run** header to sort
  by run number, right-click it for **Filter…** or **Add column…**, or drag its
  right edge to resize the **Run** column.
* **Groups and phases:** Group and phase headers remain aligned with the pinned
  **Run** column while scrolled, and clicking a header's chevron collapses or
  expands it in place.
* **Keyboard navigation:** Clicking a pinned **Run** cell leaves keyboard focus
  in the Data Browser table. Moving left with the Left arrow or ``Shift+Tab`` —
  or opening an inline editor on a cell tucked behind the pinned edge — scrolls
  the target column cleanly into view to the right of **Run**.

Renaming and the underlying field
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Right-click any extra-column header and choose **Rename…** to change the
gui-facing name. For a metadata column the rename only changes the *display*
label — the underlying NeXus/metadata field is retained, so the column keeps
showing the same data and still round-trips correctly. Hover the header to see a
tooltip naming the source field (e.g. *From metadata field:
nexus_fields.sample.shape*). This is the recommended way to give a cryptic
advanced NeXus parameter a readable, manuscript-friendly name.

Using columns as the plot label and the trend x-axis
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A custom column can drive two downstream surfaces:

* **Plot legend label.** Pick the column from the **Label:** selector above the
  main plot to label each curve by your custom value (falling back to the run
  number for any run you left blank).
* **Parameter-trend x-axis.** In the parameter trending panel, choose the custom
  column from the **X:** selector to plot fitted parameters against it.

Because custom values are free text, the trend x-axis coerces each one to a
number on demand. Runs whose value is **empty or non-numeric are dropped** from
the trend (they cannot be placed on a numeric axis), and a small note beside the
selector reports how many were skipped — e.g. *⚠ 2/8 skipped (empty/non-numeric)*.
Fill those runs in (or pick a different axis) to include them.

Basic usage
-----------

.. code-block:: python

   from asymmetry.core.data.logbook import Logbook
   from asymmetry.core.io import load

   logbook = Logbook()
   dataset = load("run_3101.nxs")
   logbook.add(dataset, tags=["zf", "sample-a"])

   print(logbook.run_numbers)
   print(logbook.get_entry(dataset.run_number))

Filtering and search
--------------------

.. code-block:: python

   # Exact metadata filtering
   entries = logbook.filter(temperature=5.0, field=30.0)

   # Free-text search across title, comment, and tags
   matches = logbook.search("baseline")

   # Access the dataset for plotting/fitting
   if matches:
       ds = logbook.get_dataset(matches[0].run_number)
       print(ds.n_points)

Collections
-----------

Collections are named groups of run numbers that are useful for repeated
analysis sets.

.. code-block:: python

   logbook.create_collection("LF series", [3102, 3103, 3104])
   print(logbook.collections)
   print(logbook.get_collection("LF series"))

Persistence
-----------

The logbook stores metadata and collection definitions in JSON.

.. code-block:: python

   logbook.save("my_logbook.json")

   restored = Logbook()
   restored.load_metadata("my_logbook.json")
   print(restored.run_numbers)

.. note::

   ``load_metadata`` restores logbook entries and collections, not raw datasets.
   Reload source data files and re-add datasets when needed.

GUI export
----------

From the GUI Data Browser, use **Export logbook** on the main toolbar to export
the browser logbook.

* **TSV** is the default and recommended format for speed and column alignment.
* **RTF** is also available for rich-text sharing.
* Export uses active Data Browser columns and preserves data-group sections.
* Hidden datasets (filtered/collapsed) are still included in the export file.

Runnable example
----------------

See ``examples/logbook_usage.py`` for a complete executable script.
