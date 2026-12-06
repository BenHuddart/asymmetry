Grouping and calibration walkthrough
====================================

A grouping profile keeps the detector groups and calibration choices used by
runs of one instrument. Use the **Grouping** window to check which detectors
form the forward and backward signals, how they are balanced, and which
corrections apply before fitting. The live preview shows the effect of your
choices on the selected run.

For a first analysis of one ISIS run, start with the
:doc:`/getting_started/quickstart`. The
:doc:`interactive reduction guide </explanation/reduction_pipeline>` explains
the operation order; :doc:`detector_grouping` describes the profile settings,
corrections, and file formats in detail. The
:doc:`EMU demonstration </workflows/calibration_grouping_emu>` shows these
choices on teaching measurements and explains the inputs to supply yourself.

Prepare a run
-------------

#. Load and select a run, then open **Grouping** on the main toolbar or
   **Analysis → Grouping…**.
#. Check the **Instrument**, profile, and selected run. The editing-target
   strip tells you whether a change affects a shared profile or one run.
#. Review the **Forward Group** and **Backward Group**. Use the
   :ref:`detector layout editor <grouping-layout-editor>` to inspect or change
   their detector membership.
#. Check timing, good bins, and the deadtime and background choices against
   the acquisition. If you need a new detector-balance calibration, use a
   suitable reference run and **Estimate calibration**; see
   :doc:`data_reduction/alpha_calibration` for the method choices.
#. Inspect the preview and status rows, then click **Apply** to apply your
   changes. `Scope: following, releasing, and assigning`_ explains how to keep
   a run-specific exception separate from the shared profile.

The sections below describe the controls, profile scope, a worked calibration,
and the equivalent Python operations.

The Grouping window
--------------------

.. figure:: /_generated/screenshots/grouping_window_profile_editor.png
   :width: 100%
   :alt: The Grouping window profile editor, with its scope panel, status
      rows, and the live forward/backward asymmetry preview.

   The Grouping window: the scope panel (the selector) on the left, the
   :math:`\alpha`/deadtime/background status rows in the centre, and the live
   forward/backward asymmetry preview along the bottom. Two sample profiles
   are in concurrent use, with one run following each.

The illustrated Sample A profile uses the existing ``per_run_estimate`` alpha
policy. Its label reads **per-run integral ratio · see preview**; the completed
preview supplies the coefficient for the selected run. Group edits keep that
policy. Editing the alpha number explicitly replaces it with a fixed value;
**Estimate calibration** fills the draft spinboxes and updates the preview;
**Apply** commits the captured coefficients and their source context.

During refresh the plot reads **Computing preview…** and **Apply** waits for
the current result. A failed estimate reads **Preview unavailable:** followed
by its reason. Repair the grouping or correction inputs, or explicitly choose
a fixed value, to recover. Raw histograms and saved profile choices remain
available. A superseded preview cannot enable **Apply**.

Open it with the **Grouping** button on the main toolbar (or
**Analysis → Grouping…**). It edits one **profile** at a time — the named,
shareable calibration for the loaded run's instrument — rather than pushing
settings out to whichever runs happen to be checked:

* **Profile selector** — which saved profile you are editing, with **New…**
  and **Duplicate…** to start fresh or branch from the current settings.
  For a project with more than one instrument loaded, an **Instrument**
  switcher beside it chooses which instrument's profile the window edits.
* **Scope panel — the selector.** Headed **Runs of this instrument**, it lists
  every run of the selected instrument, each tagged **follows <profile>** or
  **override**. The run you *select* here is the one the form previews and
  edits: selecting a run shows its effective settings, drives the live preview,
  and seeds the rows with its own per-run facts (:math:`t_0`, good-bin
  window, file deadtime). **Release from profile** / **Reattach to profile**
  move a run between following the profile and carrying its own override (see
  `Scope: following, releasing, and assigning`_ below).
* **Editing-target strip** — a strip above the form that always names what your
  edits currently apply to: "Editing profile '<name>' — applies to N runs"
  while a following run is selected, or "Editing override for run N — this
  run only" while an overridden run is selected. The same tint highlights the
  selected scope row, so the two editing modes are never confused.
* **Forward Group** / **Backward Group** — the two groups that enter the
  asymmetry. Pick them from the detector groups defined in the layout editor.
* **Preset dropdown** — an instrument-aware starting arrangement. The dropdown
  shows the preset the groups match, and reads "Custom" once you edit a group
  or swap the forward/backward pair by hand.
* **t0 Bin**, **t_good Offset**, **Last Good Bin**, **Binning** — the
  time-zero bin (with a **From file** / **Manual** / **Auto-detect** mode
  selector and **Find t0**), the first-good-bin offset after t\ :sub:`0`, the
  last good bin, and the binning mode/factor applied before analysis. These
  are per-run facts seeded from the selected run, not part of the profile.
* **Corrections column** — four collapsible cards whose headers show the live
  status summary:

  * **Deadtime** — inline controls for **Off** / **From file** / **Manual** /
    **Estimate from run** modes, per-detector table, **Estimate**, **Fill all**,
    and **Cal**.
  * **Background** — inline controls for **None** / **Range average** /
    **Tail fit (late-time)** / **Background run…** / **Fixed values**, with
    **Edit intervals…** and **Choose run…**.
  * **α (detector balance)** — **TF calibration fit** is the fresh explicit
    default. **Estimate calibration** compares four count envelopes and
    displays the selected model. **Calibrate β** is available only for TF in a
    single-pair layout; vector projections retain beta one (and provide
    per-axis **Estimate α** and **Estimate All α** buttons). **Diamagnetic**,
    **Decay balance**, and **Count ratio ΣF/ΣB** remain quick choices. **Stop**
    cancels pending work at cooperative numerical boundaries and restores
    **No calibration result**; completed values update the draft spinboxes and
    preview immediately, and their method labels return to ``manual`` on a
    coefficient edit. **Apply** commits the draft results and their full source
    context.
  * **β (asymmetry balance)** — manual **β value** entry and staleness banner
    (joint α/β calibration lives in **α (detector balance)** via **Calibrate β**).
* **Live asymmetry preview** — updates automatically as you edit groups,
  :math:`\alpha`, binning, deadtime, or background, so the balancing effect of
  a change is visible immediately rather than only after Apply.
  The vertical limits frame the usable observations and their uncertainties.
  The α comparison uses the same observations for its weighted residual baseline.
  Undefined and zero-variance bins remain in the preview trace for checking
  the good-bin window. If every ratio is unusable, the limits frame the
  diagnostic values.

The editing target simply **follows the selected run**: pick a following run
and your edits go to the profile draft; pick a released run and they go to that
run's own override draft, which profile edits never touch. Override drafts
**accumulate** across the session — switching selection between the profile and
several overrides never prompts, and each keeps its own in-progress edits.

Press **Apply** to commit the pending edits in one pass. Each override
re-reduces its own run. A profile edit re-reduces that profile's followers.
When the edits affect one override, the button reads **"Apply (1 override)"**.
When the edits affect the profile and two overrides, it reads
**"Apply (profile + 2 overrides)"**. The **LOG** reports which runs were updated.

The only guard is closing the window with uncommitted changes, which prompts
and lists exactly what would be lost. For the full editing model — the
per-target draft accumulation and the close guard — see
:doc:`detector_grouping`.

Scope: following, releasing, and assigning
-------------------------------------------

Every run of a matching instrument either **follows** its assigned profile
(newly loaded runs join the instrument's ★ default profile) or carries its own
**override** (marked with a trailing **⊗** in the Data Browser). Use the scope
panel's **Release from profile** button when one run needs a one-off exception
(such as a masked detector), **Reattach to profile** to return it to the shared
profile, and **Assign to ▸** (or the Data Browser's **Assign Grouping Profile**
context menu) to move runs between profiles. Released overrides are edited in
place when selected, accumulate independently across the session, and commit
together on **Apply**; see :doc:`detector_grouping` for the full profile and
draft model.

.. _grouping-layout-editor:

The Detector Layout editor
---------------------------

Click **Detector Layout…** in the Grouping window to open the visual detector
schematic editor: choose an instrument **Preset** (such as **Longitudinal** or
**Vector Polarization**), click individual detector segments to toggle their
membership in up to eight named groups (a detector may belong to more than one
group), and click **Apply Grouping** to return to the Grouping window before
calibrating :math:`\alpha`. See :doc:`detector_grouping` for the instrument
schematics, group table, and per-format grouping rules.

Worked example: EMU silver calibration
---------------------------------------

A standard calibration uses a transverse-field run on a silver sample to fix
:math:`\alpha` for the experiment. Here we use the 96-detector ISIS EMU 100 G
transverse-field silver run ``EMU00018854`` (Forward channels 1–48, Backward
channels 49–96; see :doc:`/workflows/calibration_grouping_emu` for the full
teaching walkthrough, including the separate 64-detector MuSR grouping run
``MUSR00044989``).

#. **Load the TF calibration run** (``EMU00018854.nxs``) and select it in the
   Data Browser.
#. **Open the Grouping window** from the toolbar (or **Analysis → Grouping…**)
   and confirm the EMU profile uses the **Longitudinal** preset (Forward
   channels 1–48, Backward channels 49–96).
#. **Expand the α (detector balance) card** in **Corrections**. Select run
   **18854** in **Calibration run** (pre-selected automatically because its
   recorded transverse field sits in the weak-TF window). For this quick
   cross-check choose **Diamagnetic** and click **Estimate calibration**
   (**TF calibration fit** is the fresh explicit default and a different
   estimator). With the good-bin window 21–1999, **Diamagnetic** returns
   :math:`\alpha = 0.88487` — the value that balances the forward and backward
   precession signals about zero (trust the fit for your own sample and
   geometry, not a fixed number). The live preview shows the precession
   becoming symmetric about zero as :math:`\alpha` updates.
#. **Click Apply.** The **Log** records the profile name and how many runs it
   reached, and the **F-B asymmetry** view now oscillates symmetrically about
   zero.

Loading additional EMU runs from the same experiment into the project assigns
them to that default profile automatically — carrying the grouping,
forward/backward pair, and :math:`\alpha` across the whole series (see the next
section).

Inheritance across a series
------------------------------

Once a project has a default profile for an instrument, runs you load
afterwards are assigned to it automatically. The **Log** reports the totals
when a project grouping template is offered to incoming runs.

.. code-block:: text

   Auto-applied existing project grouping to 1 dataset(s); skipped 0.

Runs with a different instrument or detector configuration count as skipped.
The **Log** names each such run.

.. code-block:: text

   Run 17294: skipped project grouping because the instrument or detector configuration does not match the template.

This is exactly what you want for a temperature or field series measured on
one sample: calibrate once, then load the rest of the series and have every
run share the same profile. If a later edit changes the profile — a
recalibrated :math:`\alpha`, a different deadtime mode — every following run
picks up the change the next time it is displayed or reduced, with no
broadcast step required.

.. warning::

   A profile's :math:`\alpha` is carried onto **every** run of the same
   instrument assigned to it. Runs on a *different sample* are better kept
   on their own profile — assign each sample's runs to its own profile so
   the calibration never leaks across samples (see :doc:`detector_grouping`).
   :math:`\alpha` is a property of the sample-plus-geometry, not a universal
   constant, so when you switch to a new sample you should start (or switch
   to) a **different profile** and **re-Calibrate α** on a reference run for
   that sample before trusting the asymmetry. The inherited value is a
   convenience, not a measurement of the new sample.

Check calibration inputs
------------------------

Calibration preparation uses the same unique acquired-channel membership and
exclusions as reduction. Invalid or missing members and required groups emptied
by exclusions, or shared effective channels within an independent F/B pair,
make the request unavailable; select a matching preset or edit
the groups before estimating. See :doc:`detector_grouping` for the membership
contract and its comparisons with other programs.

Recomputing asymmetry from the API (custom grouping and α)
----------------------------------------------------------

Everything the Grouping window does is also reachable from the core API, so a
custom forward/backward grouping, an estimated :math:`\alpha`, and the
recomputed asymmetry can all be produced in a script without the GUI. The
pieces live in a few modules; this section is the map.

.. warning::

   **The default** :math:`\alpha = 1.0` **is wrong for most instruments.**
   Reading ``dataset.asymmetry`` straight off a freshly loaded run uses
   :math:`\alpha = 1.0` — every current loader (PSI-BIN, MusrRoot, and ISIS
   NeXus) defaults its own reduction this way by design, leaving calibration
   explicit — which only holds when the forward and backward groups
   are already perfectly balanced. On MUSR, EMU, and the PSI spectrometers it
   is not, so any *quantitative* asymmetry needs an explicit :math:`\alpha`
   estimate and a recompute. (For reference, the 100 G TF silver run
   ``EMU00018854`` groups detectors **1–48 as Forward** and **49–96 as
   Backward**, giving :math:`\alpha = 0.88487` with **Diamagnetic** over good
   bins 21–1999.)

Where each function lives
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~asymmetry.core.transform.asymmetry.estimate_alpha` /
  :func:`~asymmetry.core.transform.asymmetry.estimate_alpha_detailed`
  (``asymmetry.core.transform``) — estimate :math:`\alpha` from grouped counts.
  The simple form is a count-ratio (:math:`\sum F / \sum B`, Mantid
  ``AlphaCalc``); the **detailed** form (``method="diamagnetic"`` by default)
  returns an :class:`~asymmetry.core.transform.asymmetry.AlphaEstimate` and is the one
  to use for the diamagnetic (TF balance) method. Diamagnetic and General
  return no added uncertainty; the ratio reports first-order propagation.
  The simple form raises ``CorrectionUnavailableError`` for empty inputs,
  nonpositive integrals or an unrepresentable ratio; it has no default result.
* :func:`~asymmetry.core.transform.grouping.group_forward_backward`
  (``asymmetry.core.transform``) — resolves effective detector membership and
  aligns the selected pair on common support. For already compatible synthetic
  histograms, ``apply_grouping_aligned(histograms, group_indices)`` sums a group
  using **0-based** histogram indices. Use the workflow API for a full reduction.
* :func:`~asymmetry.core.transform.asymmetry.compute_asymmetry`
  (``asymmetry.core.transform``) — the standard fixed-width pair asymmetry
  :math:`(F - \alpha B)/(F + \alpha B)` with a chosen :math:`\alpha`; returns
  ``(asymmetry, error)``.
* ``binned_fb_asymmetry`` (``asymmetry.core.transform.rebin``) — bins
  grouped counts before forming the ratio, for fixed, variable, or
  constant-error binning.
* ``prepare_histograms_with_deadtime`` (``asymmetry.core.transform.deadtime``)
  — apply signed deadtime coefficients before grouping; invalid inputs or a
  singular inverse raise ``DeadtimeCorrectionError``.
* :func:`~asymmetry.core.transform.reduce.reduce_grouped_asymmetry`
  (``asymmetry.core.transform.reduce``) — the single reduction chokepoint the
  GUI and the Grouping window's live preview both call: deadtime, grouping,
  optional grouped background, count binning, then asymmetry, in one function.
* :func:`~asymmetry.core.project.profiles.resolve_effective_grouping`
  (``asymmetry.core.project.profiles``) — merge a
  :class:`~asymmetry.core.project.profiles.GroupingProfile` with a run to
  produce the same grouping payload shape the functions above consume; the
  scriptable equivalent of a run following a profile in the GUI.

Minimal workflow
~~~~~~~~~~~~~~~~~

The :doc:`API cookbook <cookbook>` provides the runnable **Load a run, calibrate α,
and reduce** recipe. It selects an acquired period, estimates the detector
balance, and returns time, asymmetry, and error arrays through the workflow API.
Supply your own suitable calibration file and choose corrections for that
acquisition. For the correction settings and uncertainty model, see
:doc:`data_processing`.

Compared with other programs
----------------------------

.. note::

   **Coming from WiMDA?** Asymmetry has no "edit detector list" text box. The
   visual **Detector Layout** editor — concentric detector rings you click to
   build groups, seeded by instrument presets — is its replacement. See
   `The Detector Layout editor`_.

Calibration preparation enforces Asymmetry's independent-pair uncertainty model.
Native Mantid 6.16.1 rejects the tested identical pair lists but accepts partial
overlap; native musrfit 1.12.1 accepts the tested overlaps. WiMDA permits a
histogram to contribute to both selected groups. Asymmetry requires disjoint
effective channels before preparing an independent F/B calibration. These
grouping-input conventions do not establish calibration-estimator agreement.
WiMDA retains its stored grouping alpha during ordinary regrouping; **Estimate**
is an explicit action. Its enabled background processing runs when groups are
rebuilt. Asymmetry similarly distinguishes stored coefficients from reduction
operations, and additionally supports an explicit per-run integral-ratio policy.
See :doc:`detector_grouping` and :doc:`/explanation/comparison` for sources,
settings and limits.

See also
--------

* :doc:`detector_grouping` — the grouping-profile model, the stored payload,
  deadtime/background maths, and per-format (PSI / ROOT) grouping details.
* :doc:`loading_data` — getting runs into the session in the first place.
* :doc:`data_processing` — the grouping and asymmetry APIs behind this window.
* :doc:`vector_polarization` — building :math:`P_x` / :math:`P_y` / :math:`P_z`
  groups in the layout editor.
* :doc:`project_files` — how a profile is saved and restored with a project.

Calibration provenance in projects
----------------------------------

The core grouping-profile application API preserves an applied TF fit or model
selection as a frozen record shared by its alpha and beta policies. Captured
fit assumptions, resolved channel membership and exclusions, and conditional
uncertainty survive save/load without source
files or recalibration. Manual policies replace the active coefficient link;
the captured record remains history. A manually edited projection carries its
new value without the old method, error or reference-run fields. See
:doc:`project_files` and
:doc:`/api/fitting/calibration` for the persistence API.

Shared calibration controls
---------------------------

.. figure:: /_generated/screenshots/alpha_calibration_dialog.png
   :width: 100%
   :alt: TF calibration fit with selected model, conditional errors, and beta fixed at one.

   Fresh TF calibration with beta fixed at one; Apply commits the displayed result.

.. figure:: /_generated/screenshots/calibration_free_beta.png
   :width: 100%
   :alt: TF calibration with Calibrate beta checked and joint coefficient errors.

   Joint alpha and beta calibration uses the same count fit.

.. figure:: /_generated/screenshots/calibration_decay_balance.png
   :width: 100%
   :alt: Decay balance with the Calibrate beta checkbox disabled.

   Decay balance retains its quick error policy and beta fixed at one.

.. figure:: /_generated/screenshots/calibration_vector.png
   :width: 100%
   :alt: Per-projection calibration with beta fixed at one.

   Vector results retain each projection's source pair.


Fixed supplied TF calibration response
--------------------------------------

The shared TF calibration section offers **Time response**, default **Off**.
**Fixed double pulse** consumes the supplied **Pulse separation** in μs for
all four envelopes, including vector alpha projections. **Calibrate β** remains
available only on a single F/B pair. Diamagnetic and Decay balance leave these
TF-only controls inactive. Source-setting changes invalidate pending results;
**Apply** commits coefficients and their captured calibration without changing
target timing or response. See :ref:`alpha-calibration` for source and bin-mean
approximations.
